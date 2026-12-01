//! Immutable, layer-major host snapshots of divergent resident KV rows.
//! Only fork switching transfers snapshots. The steady-state decoder never maps them.
use super::{Inner, MlaCache, invalid};
use super::super::{checked_device_call, consume_readback};
use std::{io, sync::{Arc, atomic::{AtomicU64, Ordering}}};

const TRANSFER_CHUNK: usize = 16 << 20;

struct Allocation {
    bytes: Vec<u8>,
    used: Arc<AtomicU64>,
    reserved: u64,
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // Other threads can reserve as soon as the credit becomes visible.
        drop(std::mem::take(&mut self.bytes));
        self.used.fetch_sub(self.reserved, Ordering::Relaxed);
    }
}

#[derive(Clone)]
pub(super) struct HostTail {
    data: Arc<Allocation>,
    row_bytes: usize,
    layer_stride: usize,
}

// Logical transfer space uses only the requested rows of each layer. A nested
// fork may read fewer rows per layer than the original host snapshot saved.
fn segments(mut offset: usize, len: usize, layer_bytes: usize,
            mut visit: impl FnMut(usize, usize, usize, usize)) {
    let mut local = 0;
    while local < len {
        let layer = offset / layer_bytes;
        let within = offset % layer_bytes;
        let n = (len - local).min(layer_bytes - within);
        visit(layer, within, local, n);
        offset += n;
        local += n;
    }
}

impl HostTail {
    pub(super) fn charge(&self, seen: &mut std::collections::HashSet<usize>) -> usize {
        if seen.insert(Arc::as_ptr(&self.data) as usize) { self.data.bytes.len() } else { 0 }
    }

    pub(super) fn capture(inner: &mut Inner, kv: &[MlaCache], from: usize, rows: usize) -> io::Result<Option<Self>> {
        let width = kv.first().and_then(|l| l.storage.as_ref()).ok_or_else(|| invalid("Qwen host snapshot has no source"))?.row_bytes as usize;
        let stride = rows.checked_mul(width).ok_or_else(|| invalid("Qwen host snapshot size overflow"))?;
        let total = stride.checked_mul(kv.len()).ok_or_else(|| invalid("Qwen host snapshot size overflow"))?;
        let first = from.checked_mul(width).ok_or_else(|| invalid("Qwen host snapshot offset overflow"))?;
        let end = first.checked_add(stride).ok_or_else(|| invalid("Qwen host snapshot offset overflow"))?;
        if total == 0 || kv.iter().any(|l| l.storage.as_ref().is_none_or(|s| s.row_bytes != width as u64 || s.buffer.size() < end as u64)) {
            return Err(invalid("Qwen host snapshot exceeds its source rows"));
        }
        // Reservations run under the device lock. A concurrent last-owner drop
        // can only increase the remaining headroom between this check and add.
        let used = inner.qwen_host_kv_bytes.load(Ordering::Relaxed);
        let requested = total as u64;
        if requested > inner.qwen_host_kv_limit.saturating_sub(used) { return Ok(None); }
        // A configured cap is an upper bound. Recheck system and cgroup room
        // on cold switches so a tightening host limit can keep the tail on GPU.
        #[cfg(target_os = "linux")]
        if let Some(available) = crate::memory_probe::host_memory().and_then(|domains| domains.into_iter().map(|d| d.available).min()) {
            if requested.saturating_add(TRANSFER_CHUNK as u64) > available.saturating_sub(256 << 20) { return Ok(None); }
        }
        let prior = inner.qwen_host_kv_bytes.fetch_add(requested, Ordering::Relaxed);
        inner.stats.qwen_kv_host_peak_bytes = inner.stats.qwen_kv_host_peak_bytes.max(prior + requested);
        let mut allocation = Allocation { bytes: Vec::new(), used: inner.qwen_host_kv_bytes.clone(), reserved: total as u64 };
        if allocation.bytes.try_reserve_exact(total).is_err() { return Ok(None); }
        allocation.bytes.resize(total, 0);
        let chunk = TRANSFER_CHUNK.min(total);
        let scope = inner.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let staging = inner.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Qwen cold KV snapshot staging"), size: chunk as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ, mapped_at_creation: false,
        });
        if pollster::block_on(scope.pop()).is_some() { return Ok(None); }
        for (index, destination) in allocation.bytes.chunks_mut(chunk).enumerate() {
            let mut encoder = inner.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
            segments(index * chunk, destination.len(), stride, |layer, within, local, n| {
                let buffer = &kv[layer].storage.as_ref().unwrap().buffer;
                encoder.copy_buffer_to_buffer(buffer, (first + within) as u64, &staging, local as u64, n as u64);
            });
            inner.submit_checked(Some(encoder))?;
            consume_readback(&inner.device, &inner.device_failed, &staging, destination.len() as u64, None, |mapped| {
                destination.copy_from_slice(mapped);
                Ok(())
            })?;
            inner.stats.qwen_kv_transfer_submissions += 1;
            inner.stats.qwen_kv_transfer_bytes += destination.len() as u64;
            inner.stats.qwen_kv_host_readback_bytes += destination.len() as u64;
        }
        inner.stats.qwen_kv_host_saves += 1;
        Ok(Some(Self { data: Arc::new(allocation), row_bytes: width, layer_stride: stride }))
    }

    pub(super) fn restore(&self, inner: &mut Inner, dst: &mut [MlaCache], to: usize,
                          rows: usize, overhead: u64) -> io::Result<bool> {
        if rows == 0 { return Ok(false); }
        let width = self.row_bytes;
        let stride = rows.checked_mul(width).ok_or_else(|| invalid("Qwen host restore size overflow"))?;
        if stride > self.layer_stride || dst.len() != self.data.bytes.len() / self.layer_stride {
            return Err(invalid("Qwen host restore exceeds its saved rows"));
        }
        let total = stride * dst.len();
        let end = to.checked_add(rows).ok_or_else(|| invalid("Qwen host restore offset overflow"))?;
        let mut grown = Vec::with_capacity(dst.len());
        let mut prefix = inner.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let mut preserved = 0;
        for layer in dst.iter() {
            let new = layer.grow_rows(inner, width as u64, to, end, end, overhead)?;
            if let (true, Some(target)) = (to != 0, &new) {
                let old = layer.storage.as_ref().ok_or_else(|| invalid("Qwen restore missing bank prefix"))?;
                prefix.copy_buffer_to_buffer(&old.buffer, 0, &target.buffer, 0, (to * width) as u64);
                preserved += (to * width) as u64;
            }
            grown.push(new);
        }
        if preserved != 0 {
            inner.submit_checked(Some(prefix))?;
            inner.stats.qwen_kv_transfer_submissions += 1;
            inner.stats.qwen_kv_transfer_bytes += preserved;
        }
        // Bound staging for a large snapshot. The final upload is ordered on
        // the same GPU queue as inference and can overlap its host preparation.
        for offset in (0..total).step_by(TRANSFER_CHUNK) {
            let n = (total - offset).min(TRANSFER_CHUNK);
            checked_device_call(&inner.device_failed, "Qwen cold KV upload", || {
                segments(offset, n, stride, |layer, within, _, count| {
                    let target = grown[layer].as_ref().or(dst[layer].storage.as_ref()).unwrap();
                    let start = layer * self.layer_stride + within;
                    inner.queue.write_buffer(&target.buffer, (to * width + within) as u64, &self.data.bytes[start..start + count]);
                });
            })?;
            inner.submit_checked(None)?;
            if offset + n < total { inner.wait_for_queue()?; }
            inner.stats.qwen_kv_transfer_submissions += 1;
            inner.stats.qwen_kv_transfer_bytes += n as u64;
            inner.stats.qwen_kv_host_upload_bytes += n as u64;
        }
        let replaced = grown.iter().any(Option::is_some);
        for (layer, new) in dst.iter_mut().zip(grown) {
            if new.is_some() { layer.storage = new; }
        }
        inner.stats.qwen_kv_host_restores += 1;
        Ok(replaced)
    }
}

#[cfg(test)]
mod tests {
    use super::segments;

    #[test]
    fn transfer_chunks_cover_partial_first_and_last_layers() {
        let mut slices = Vec::new();
        segments(5, 17, 7, |layer, offset, local, size| slices.push((layer, offset, local, size)));
        assert_eq!(slices, [(0, 5, 0, 2), (1, 0, 2, 7), (2, 0, 9, 7), (3, 0, 16, 1)]);
    }
}
