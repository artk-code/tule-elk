//! Immutable, device-local storage for an idle worker's canonical checkpoint.
use super::{consume_readback, device_error, host_weights, invalid, memory_headroom, VulkanBackend};
use std::{io, num::NonZeroU64, sync::{Arc, atomic::{AtomicU64, Ordering}}};

const CHUNK: u64 = 32 << 20;

#[derive(Clone)]
pub(crate) struct InklingDeviceArchive(Arc<Storage>);

struct Storage {
    buffers: Vec<wgpu::Buffer>,
    len: u64,
    charged: u64,
    owner: Arc<AtomicU64>,
}

impl Drop for Storage {
    fn drop(&mut self) {
        self.owner.fetch_sub(self.charged, Ordering::Relaxed);
    }
}

impl InklingDeviceArchive {
    pub(crate) fn bytes(&self) -> u64 { self.0.charged }
    pub(crate) fn len(&self) -> u64 { self.0.len }
}

impl VulkanBackend {
    /// Refuse a placement that would displace live weights, KV, or driver headroom.
    pub(crate) fn archive_inkling_bytes(&self, parts: &[&[u8]]) -> io::Result<Option<InklingDeviceArchive>> {
        let len = parts.iter().try_fold(0u64, |n, part| n.checked_add(part.len() as u64))
            .ok_or_else(|| invalid("Inkling archive length overflow"))?;
        let padded = len.checked_next_multiple_of(4).ok_or_else(|| invalid("Inkling archive padding overflow"))?;
        let inner = self.lock()?;
        let (available, _) = host_weights::heap_limits(&inner.device)?;
        let staging = CHUNK.min(padded);
        let physical = available.saturating_sub(staging);
        let target = inner.memory_target.map_or(u64::MAX, |target| target
            .saturating_sub(memory_headroom(target))
            .saturating_sub(inner.stats.weight_bytes)
            .saturating_sub(inner.kv_bytes.load(Ordering::Relaxed))
            .saturating_sub(inner.workspace_bytes())
            .saturating_sub(staging));
        let room = physical.min(target);
        if padded > room || staging > inner.device.limits().max_buffer_size { return Ok(None) }
        let mut store = Storage { buffers: Vec::new(), len, charged: 0, owner: inner.kv_bytes.clone() };
        let count = usize::try_from(padded.div_ceil(CHUNK)).map_err(io::Error::other)?;
        store.buffers.try_reserve_exact(count).map_err(io::Error::other)?;
        let mut sources = parts.iter().copied().filter(|p| !p.is_empty());
        let mut source = sources.next().unwrap_or_default();
        for i in 0..count {
            let size = CHUNK.min(padded - i as u64 * CHUNK);
            let Some((buffer, bytes)) = host_weights::archive_buffer(&inner.device, size, room - store.charged)? else {
                return Ok(None)
            };
            store.owner.fetch_add(bytes, Ordering::Relaxed);
            store.charged += bytes;
            // Bound queued staging memory to one chunk; no intermediate host archive.
            let mut upload = inner.queue.write_buffer_with(&buffer, 0, NonZeroU64::new(size).unwrap())
                .ok_or_else(|| device_error("Vulkan archive staging allocation failed"))?;
            let mut pos = 0;
            while !source.is_empty() && pos < size as usize {
                let n = source.len().min(size as usize - pos);
                upload.slice(pos..pos + n).copy_from_slice(&source[..n]);
                pos += n;
                source = &source[n..];
                if source.is_empty() { source = sources.next().unwrap_or_default(); }
            }
            if pos < size as usize { upload.slice(pos..).fill(0); }
            drop(upload);
            inner.submit_checked(None)?;
            inner.wait_for_queue()?;
            store.buffers.push(buffer);
        }
        Ok(Some(InklingDeviceArchive(Arc::new(store))))
    }

    pub(crate) fn restore_inkling_archive_range(&self, archive: &InklingDeviceArchive, offset: u64, len: usize)
        -> io::Result<Vec<u8>> {
        let mut output = Vec::new();
        self.visit_archive_range(archive, offset, len, |mapped| {
            if output.is_empty() { output.try_reserve_exact(len).map_err(io::Error::other)?; }
            output.extend_from_slice(mapped);
            Ok(())
        })?;
        Ok(output)
    }

    /// Decode a bounded group of canonical pages directly from Vulkan staging.
    /// The backend lock remains held through the callback. Do not reenter it.
    pub(crate) fn with_inkling_archive_range(&self, archive: &InklingDeviceArchive, offset: u64, len: usize,
        visit: impl FnOnce(&[u8]) -> io::Result<()>) -> io::Result<()> {
        if (len as u64).saturating_add(offset & 3) > CHUNK {
            return Err(invalid("Inkling borrowed archive range exceeds staging limit"))
        }
        let mut visit = Some(visit);
        self.visit_archive_range(archive, offset, len, |mapped| {
            visit.take().expect("bounded archive range maps once")(mapped)
        })
    }

    fn visit_archive_range(&self, archive: &InklingDeviceArchive, offset: u64, len: usize,
        mut visit: impl FnMut(&[u8]) -> io::Result<()>) -> io::Result<()> {
        let end = offset.checked_add(len as u64).filter(|&n| n <= archive.len())
            .ok_or_else(|| invalid("Inkling archive restore exceeds logical range"))?;
        let inner = self.lock()?;
        if !Arc::ptr_eq(&archive.0.owner, &inner.kv_bytes) {
            return Err(invalid("Inkling archive belongs to a different Vulkan device"))
        }
        if len == 0 { return visit(&[]) }
        let first = offset & !3;
        let last = end.next_multiple_of(4);
        let capacity = CHUNK.min(last - first);
        let oom = inner.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let staging = inner.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Inkling worker archive restore staging"),
            size: capacity, usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        if let Some(error) = pollster::block_on(oom.pop()) {
            return Err(device_error(format!("Vulkan archive readback allocation failed: {error}")))
        }
        let mut pos = first;
        while pos < last {
            let size = capacity.min(last - pos);
            let mut enc = inner.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            let mut copied = 0;
            while copied < size {
                let at = pos + copied;
                let page = &archive.0.buffers[(at / CHUNK) as usize];
                let local = at % CHUNK;
                let n = (size - copied).min(page.size() - local);
                enc.copy_buffer_to_buffer(page, local, &staging, copied, n);
                copied += n;
            }
            inner.submit_checked(Some(enc))?;
            consume_readback(&inner.device, &inner.device_failed, &staging, size, None, |mapped| {
                let from = offset.saturating_sub(pos) as usize;
                let to = (end.min(pos + size) - pos) as usize;
                visit(&mapped[from..to])
            })?;
            pos += size;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a Vulkan device-local heap"]
    fn device_archive_roundtrips_across_pages_and_releases_once() {
        let gpu = VulkanBackend::new().unwrap();
        let bytes: Vec<u8> = (0..CHUNK as usize + 17).map(|i| (i.wrapping_mul(71) >> 3) as u8).collect();
        let before = gpu.stats().unwrap().device_kv_bytes;
        let parts = [&bytes[..3], &[], &bytes[3..17], &bytes[17..]];
        let start = std::time::Instant::now();
        let archive = gpu.archive_inkling_bytes(&parts).unwrap().unwrap();
        let save = start.elapsed();
        assert_eq!(archive.len(), bytes.len() as u64);
        assert!(archive.bytes() >= archive.len());
        assert_eq!(gpu.stats().unwrap().device_kv_bytes, before + archive.bytes());
        let second = archive.clone();
        drop(archive);
        let start = std::time::Instant::now();
        assert_eq!(gpu.restore_inkling_archive_range(&second, 0, bytes.len()).unwrap(), bytes);
        eprintln!("{} archive bytes, save {save:?}, restore {:?}", second.bytes(), start.elapsed());
        for (offset, n) in [(1, 7), (CHUNK - 5, 13), (CHUNK + 17, 0), (CHUNK + 16, 1)] {
            assert_eq!(gpu.restore_inkling_archive_range(&second, offset, n).unwrap(), bytes[offset as usize..offset as usize+n]);
        }
        gpu.with_inkling_archive_range(&second, CHUNK - 5, 13, |mapped| {
            assert_eq!(mapped, &bytes[CHUNK as usize - 5..CHUNK as usize + 8]);
            Ok(())
        }).unwrap();
        assert!(gpu.with_inkling_archive_range(&second, 1, CHUNK as usize, |_| Ok(())).is_err());
        let error = gpu.with_inkling_archive_range(&second, 0, 1, |_| Err(io::Error::other("decoder declined")));
        assert_eq!(error.unwrap_err().to_string(), "decoder declined");
        assert!(gpu.restore_inkling_archive_range(&second, CHUNK+16, 2).is_err());
        assert!(gpu.restore_inkling_archive_range(&second, u64::MAX, 3).is_err());
        drop(second);
        assert_eq!(gpu.stats().unwrap().device_kv_bytes, before);
        let empty = gpu.archive_inkling_bytes(&[]).unwrap().unwrap();
        assert_eq!(empty.len(), 0);
        assert!(gpu.restore_inkling_archive_range(&empty, 0, 0).unwrap().is_empty());
        gpu.set_memory_target((256 << 20) + 4096).unwrap();
        assert!(gpu.archive_inkling_bytes(&parts).unwrap().is_none());
        assert_eq!(gpu.stats().unwrap().device_kv_bytes, before);
    }
}
