//! Retire upload staging in batches before a resident model becomes ready.
use super::{
    checked_device_call, device_error, Inner, MatrixDescriptor, VulkanBackend, WeightSource,
};
use std::{io, num::NonZeroU64, sync::Arc};

// The full GLM uploader also uses a 256 MiB window. Split even individual
// matrices larger than the window. A vocabulary head can be hundreds of MiB.
const STAGING_LIMIT: usize = 256 << 20;

#[derive(Default)]
struct Staging<const LIMIT: usize> {
    pending: usize,
    peak: usize,
    submissions: usize,
}

impl<const LIMIT: usize> Staging<LIMIT> {
    fn flush(&mut self, finish: impl FnOnce() -> io::Result<()>) -> io::Result<()> {
        finish()?;
        self.pending = 0;
        self.submissions += 1;
        Ok(())
    }

    fn stage(
        &mut self,
        size: usize,
        data: &[u8],
        mut finish: impl FnMut() -> io::Result<()>,
        mut write: impl FnMut(usize, usize, &[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut offset = 0;
        while offset < size {
            if self.pending == LIMIT {
                self.flush(&mut finish)?;
            }
            let len = (size - offset).min(LIMIT - self.pending);
            // Both the destination and the window are four-byte aligned.
            let end = offset + len;
            let encoded = &data[offset..end.min(data.len())];
            write(offset, len, encoded)?;
            self.pending += len;
            self.peak = self.peak.max(self.pending);
            offset = end;
        }
        Ok(())
    }

    fn buffer(&mut self, inner: &Inner, size: usize, data: &[u8]) -> io::Result<wgpu::Buffer> {
        let buffer = checked_device_call(&inner.device_failed, "preload allocation", || {
            inner.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Tule Elk immutable original encoded matrix"),
                size: size as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        })?;
        self.write_at(inner, &buffer, 0, size, data)?;
        Ok(buffer)
    }

    fn write_at(&mut self, inner: &Inner, buffer: &wgpu::Buffer, start: u64, size: usize, data: &[u8]) -> io::Result<()> {
        self.stage(
            size,
            data,
            || inner.finish_weight_queue(),
            |offset, len, encoded| {
                checked_device_call(&inner.device_failed, "weight staging", || {
                    let mut view = inner
                        .queue
                        .write_buffer_with(
                            buffer,
                            start + offset as u64,
                            NonZeroU64::new(len as u64).unwrap(),
                        )
                        .ok_or_else(|| device_error("could not stage Vulkan model weights"))?;
                    view.slice(..encoded.len()).copy_from_slice(encoded);
                    view.slice(encoded.len()..).fill(0);
                    Ok::<_, io::Error>(())
                })?
            },
        )
    }
}

impl Inner {
    pub(super) fn finish_weight_queue(&self) -> io::Result<()> {
        self.submit_checked(None)?;
        self.wait_for_queue()
    }

    pub(super) fn preload(
        &mut self,
        matrices: impl IntoIterator<Item = MatrixDescriptor>,
        weights: &Arc<dyn WeightSource>,
        protected: impl Fn(&MatrixDescriptor) -> bool,
    ) -> io::Result<()> {
        let mut staging = Staging::<STAGING_LIMIT>::default();
        let result = matrices.into_iter().try_for_each(|m| {
            self.upload_with(m, weights, &protected, |inner, size, data| {
                staging.buffer(inner, size, data)
            })
        });
        // Also retire successful earlier transfers after a source read error.
        let finished = staging.flush(|| self.finish_weight_queue());
        result.and(finished)?;
        if staging.peak > 0 {
            eprintln!(
                "Vulkan weight preload completed in {} submissions with {} peak staged bytes",
                staging.submissions, staging.peak
            );
        }
        Ok(())
    }
}

impl Inner {
    // A split placement accounts and evicts individual matrices. Release whole
    // expert allocations when switching from full residency to that mode.
    pub(super) fn release_inkling_planes(&mut self) {
        if let Some(Some(program)) = self.inkling_prefill.get_mut() { program.release_bridge(); }
        if !self.matrices.values().any(|m| m.plane_offset.is_some()) { return; }
        if let Some(workspace) = &mut self.workspace {
            workspace.inkling_banks.clear();
            workspace.inkling_prefill_banks.clear();
        }
        self.matrices.retain(|_, m| {
            if m.plane_offset.is_none() { return true; }
            self.stats.weight_bytes -= m.bytes;
            self.stats.evictions += 1;
            false
        });
        self.stats.matrices = self.matrices.len();
    }
}

impl VulkanBackend {
    pub(crate) fn preload_inkling_planes(
        &self,
        banks: impl IntoIterator<Item = (MatrixDescriptor, usize)>,
        count: usize,
        weights: &Arc<impl WeightSource + 'static>,
    ) -> io::Result<()> {
        if count != 128 || (self.info.vendor, self.info.device) != (0x1002, 0x1586)
            || !self.info.driver.eq_ignore_ascii_case("radv") {
            return Ok(());
        }
        let mut inner = self.lock()?;
        if inner.weight_budget().is_some() || !inner.host_placement.is_empty()
            || inner.routed_matvec.is_none() || inner.full.is_some() || inner.dense.is_some() {
            return Ok(());
        }
        let weights: Arc<dyn WeightSource> = weights.clone();
        if inner.source.as_ref().is_some_and(|s| !Arc::ptr_eq(s, &weights)) {
            return Err(super::invalid("Vulkan backend is already bound to different model bytes"));
        }
        let mut staging = Staging::<STAGING_LIMIT>::default();
        let mut scratch = Vec::new();
        let result = banks.into_iter().try_for_each(|(tensor, encoded_bytes)| -> io::Result<()> {
            if !matches!(tensor.kind, 8 | 20) || tensor.height == 0 || !tensor.height.is_multiple_of(count)
                || tensor.width == 0 || tensor.width > u32::MAX as usize || tensor.height > u32::MAX as usize
                || encoded_bytes as u64 > inner.max_matrix_bytes || tensor.offset.checked_add(encoded_bytes).is_none() {
                return Ok(());
            }
            let row_bytes = tensor.encoded_row_bytes()?;
            let height = tensor.height / count;
            if row_bytes.checked_mul(tensor.height) != Some(encoded_bytes) { return Ok(()); }
            let stride = row_bytes * height;
            if stride == 0 || !(stride as u64).is_multiple_of(inner.storage_alignment) {
                return Ok(());
            }
            let plane = |index| MatrixDescriptor { offset: tensor.offset + index * stride, height, ..tensor };
            // Keep any previously resident planes. The standard preload fills gaps independently.
            if (0..count).any(|i| inner.matrices.contains_key(&plane(i))) { return Ok(()); }
            let oom = inner.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let buffer = checked_device_call(&inner.device_failed, "expert bank allocation", || {
                inner.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Tule Elk resident expert planes"), size: encoded_bytes as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            });
            let exhausted = pollster::block_on(oom.pop()).is_some();
            let buffer = buffer?;
            if exhausted {
                return Ok(());
            }
            // Stream the original bytes through a small reusable host allocation.
            // The staging window and storage offsets remain four-byte aligned.
            let chunk = encoded_bytes.min(4 << 20);
            scratch.try_reserve(chunk.saturating_sub(scratch.len()))
                .map_err(|error| io::Error::new(io::ErrorKind::OutOfMemory, error))?;
            scratch.resize(chunk, 0);
            for offset in (0..encoded_bytes).step_by(chunk) {
                let len = chunk.min(encoded_bytes - offset);
                weights.read_into(tensor.offset + offset, &mut scratch[..len])?;
                staging.write_at(&inner, &buffer, offset as u64, len, &scratch[..len])?;
            }
            // Publish and charge the full allocation only after every plane has been staged.
            for i in 0..count {
                inner.clock = inner.clock.saturating_add(1);
                let last_use = inner.clock;
                inner.matrices.insert(plane(i), super::ResidentMatrix {
                    plane_offset: Some((i * stride) as u64), buffer: buffer.clone(), row_bytes, bytes: stride as u64,
                    last_use, host_visible: false,
                });
            }
            inner.stats.weight_bytes += encoded_bytes as u64;
            inner.stats.matrices = inner.matrices.len();
            inner.stats.uploads += count as u64;
            inner.source = Some(Arc::clone(&weights));
            Ok(())
        });
        if staging.pending == 0 { return result; }
        let finished = staging.flush(|| inner.finish_weight_queue());
        result.and(finished)
    }

    pub(crate) fn preload(
        &self,
        matrices: impl IntoIterator<Item = MatrixDescriptor>,
        weights: &Arc<impl WeightSource + 'static>,
    ) -> io::Result<()> {
        let weights: Arc<dyn WeightSource> = weights.clone();
        self.lock()?.preload(matrices, &weights, |_| false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stages_small_and_oversized_matrices_within_one_shared_limit() {
        let mut staging = Staging::<16>::default();
        let mut waits = 0;
        let mut finish = || {
            waits += 1;
            Ok(())
        };
        for data in [vec![7; 7], (0..35).collect(), vec![4; 4]] {
            let size = data.len().next_multiple_of(4);
            let mut recovered = Vec::new();
            staging
                .stage(size, &data, &mut finish, |offset, len, encoded| {
                    assert_eq!(recovered.len(), offset);
                    assert_eq!(offset % 4, 0);
                    assert_eq!(len % 4, 0);
                    recovered.extend_from_slice(encoded);
                    recovered.resize(offset + len, 0);
                    Ok(())
                })
                .unwrap();
            assert_eq!(&recovered[..data.len()], data);
            assert!(recovered[data.len()..].iter().all(|&b| b == 0));
        }
        assert_eq!(
            (staging.submissions, staging.pending, staging.peak),
            (2, 16, 16)
        );
        staging.flush(&mut finish).unwrap();
        assert_eq!((waits, staging.pending), (3, 0));
    }

    #[test]
    fn failed_drain_keeps_the_window_charged_and_stops_the_next_copy() {
        let mut staging = Staging::<4>::default();
        let mut writes = 0;
        let failure = staging
            .stage(
                8,
                &[1; 8],
                || Err(io::Error::other("device lost")),
                |_, _, _| {
                    writes += 1;
                    Ok(())
                },
            )
            .unwrap_err();
        assert_eq!(failure.to_string(), "device lost");
        assert_eq!((writes, staging.pending, staging.submissions), (1, 4, 0));
    }

    #[test]
    #[ignore = "requires a Vulkan compute device"]
    fn split_quantized_weights_are_ready_and_cached_after_preload() {
        let gpu = VulkanBackend::new().unwrap();
        // Two 18-byte Q4_0 rows each need two bytes of buffer padding.
        let weights = Arc::new(
            [0u8, 60]
                .into_iter()
                .chain([0x99; 16])
                .chain([0, 64])
                .chain([0x99; 16])
                .collect::<Vec<_>>(),
        );
        let source: Arc<dyn WeightSource> = weights.clone();
        let a = MatrixDescriptor {
            offset: 0,
            kind: 2,
            width: 32,
            height: 1,
        };
        let b = MatrixDescriptor { offset: 18, ..a };
        {
            let mut inner = gpu.lock().unwrap();
            let mut staging = Staging::<16>::default();
            for m in [a, a, b] {
                inner
                    .upload_with(
                        m,
                        &source,
                        |_| false,
                        |inner, size, data| staging.buffer(inner, size, data),
                    )
                    .unwrap();
            }
            staging.flush(|| inner.finish_weight_queue()).unwrap();
            assert_eq!((staging.submissions, staging.peak), (3, 16));
        }
        for (matrix, expected) in [(a, 32.), (b, 64.)] {
            let mut output = [f32::NAN];
            gpu.multiply(matrix, &weights, &[1.; 32], 1, &mut output)
                .unwrap();
            assert_eq!(output, [expected]);
        }
        let stats = gpu.stats().unwrap();
        assert_eq!(
            (stats.uploads, stats.weight_bytes, stats.evictions),
            (2, 36, 0)
        );
    }
    #[test]
    #[ignore = "requires the Radeon 8060S RADV resident expert path"]
    fn coalesced_expert_planes_preserve_offsets_partial_preload_and_budget() {
        const COUNT: usize = 128;
        const ROWS: usize = 1024;
        const STRIDE: usize = ROWS * 34;
        let tensor = MatrixDescriptor { offset: 0, kind: 8, width: 32, height: COUNT * ROWS };
        let plane = |i| MatrixDescriptor { offset: i * STRIDE, height: ROWS, ..tensor };
        let bytes = COUNT * STRIDE;
        let mut data = Vec::with_capacity(bytes);
        for expert in 0..COUNT {
            for _ in 0..ROWS {
                data.extend_from_slice(&[0, 60]);
                data.extend_from_slice(&[(expert % 29 + 1) as u8; 32]);
            }
        }
        let source = Arc::new(data);
        let gpu = VulkanBackend::new().unwrap();
        let bad = Arc::new(vec![0u8; 4 << 20]);
        assert!(gpu.preload_inkling_planes([(tensor, bytes)], COUNT, &bad).is_err());
        assert_eq!(gpu.stats().unwrap().weight_bytes, 0);
        let invalid = MatrixDescriptor { offset: usize::MAX - 1, ..tensor };
        gpu.preload_inkling_planes([(invalid, bytes), (tensor, bytes - 4)], COUNT, &source).unwrap();
        assert_eq!(gpu.stats().unwrap().uploads, 0);
        for _ in 0..2 {
            gpu.preload_inkling_planes([(tensor, bytes)], COUNT, &source).unwrap();
            gpu.preload((0..COUNT).map(plane), &source).unwrap();
        }
        let resident = gpu.stats().unwrap();
        assert_eq!((resident.uploads, resident.weight_bytes), (COUNT as u64, bytes as u64));
        {
            let inner = gpu.lock().unwrap();
            let lhs = &inner.matrices[&plane(0)];
            let rhs = &inner.matrices[&plane(127)];
            assert_eq!(lhs.buffer, rhs.buffer);
            assert_eq!(rhs.plane_offset, Some(127 * STRIDE as u64));
        }
        for expert in [0, 47, 127] {
            let mut out = vec![0.; ROWS];
            gpu.multiply(plane(expert), &source, &[1.; 32], 1, &mut out).unwrap();
            assert!(out.iter().all(|&y| y == (expert % 29 + 1) as f32 * 32.0));
        }
        gpu.set_weight_budget(Some(STRIDE as u64)).unwrap();
        assert_eq!(gpu.stats().unwrap().weight_bytes, 0);
        gpu.preload_inkling_planes([(tensor, bytes)], COUNT, &source).unwrap();
        assert_eq!(gpu.stats().unwrap().weight_bytes, 0);
        let mut output = vec![0.; ROWS];
        gpu.multiply(plane(7), &source, &[1.; 32], 1, &mut output).unwrap();
        assert_eq!(output, vec![256.; ROWS]);
        gpu.set_weight_budget(None).unwrap();
        gpu.preload_inkling_planes([(tensor, bytes)], COUNT, &source).unwrap();
        assert_eq!(gpu.stats().unwrap().weight_bytes, STRIDE as u64);
        gpu.preload((0..COUNT).map(plane), &source).unwrap();
        assert!(gpu.lock().unwrap().matrices.values().all(|m| m.plane_offset.is_none()));
        assert_eq!(gpu.stats().unwrap().weight_bytes, bytes as u64);
    }

}
