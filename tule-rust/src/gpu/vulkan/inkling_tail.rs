//! Single-token expert reduction, causal convolution and residual update.
use super::{buffer_range, invalid, optional_pipeline, DispatchSink, Inner};
use std::{borrow::Cow, collections::VecDeque, io, num::NonZeroU64, sync::Arc};
use wgpu::{util::DeviceExt, Buffer, ComputePipeline};

fn little_endian_floats(rows: &[f32]) -> Cow<'_, [u8]> {
    #[cfg(target_endian = "little")]
    {
        Cow::Borrowed(bytemuck::cast_slice(rows))
    }
    #[cfg(target_endian = "big")]
    {
        Cow::Owned(rows.iter().flat_map(|v| v.to_le_bytes()).collect())
    }
}

impl Inner {
    pub(super) fn release_inkling_tail_weights(&mut self) {
        for (_, weights) in self.inkling_tail_weights.drain().chain(self.inkling_mix_weights.drain()) {
            self.stats.weight_bytes -= weights.size();
            self.stats.evictions += 1;
        }
    }
}

pub(crate) struct InklingTail<'a> {
    pub layer: (u64, usize),
    pub residual: &'a [f32],
    pub weights: &'a [f32],
    pub history: &'a VecDeque<Arc<[f32]>>,
}

pub(super) struct TailDispatch<'a> {
    offset: u64,
    tail: &'a InklingTail<'a>,
    bytes: u64,
    header: [u32; 5],
    weights: Buffer,
    pipeline: ComputePipeline,
    width: usize,
}

impl<'a> TailDispatch<'a> {
    pub(super) fn prepare(
        inner: &mut Inner,
        tail: &'a InklingTail<'a>,
        width: usize,
        ranks: usize,
        input_end: u64,
    ) -> io::Result<Option<Self>> {
        if width == 0
            || tail.residual.len() != width
            || tail.weights.is_empty()
            || !tail.weights.len().is_multiple_of(width)
            || tail.history.iter().any(|row| row.len() != width)
        {
            return Err(invalid(
                "invalid Inkling residual or convolution dimensions",
            ));
        }
        let taps = tail.weights.len() / width;
        if tail.history.len() >= taps {
            return Err(invalid("invalid Inkling convolution history"));
        }
        let offset = input_end.next_multiple_of(inner.storage_alignment);
        let words = 5 + width * (1 + tail.history.len());
        if inner.weight_budget().is_some()
            || offset.saturating_add(words as u64 * 4) > inner.max_matrix_bytes
            || (tail.weights.len() as u64 * 4) > inner.max_matrix_bytes
        {
            return Ok(None);
        }
        let pipeline = inner.inkling_tail.get_or_init(|| {
            optional_pipeline(&inner.device, "Inkling expert residual", || {
                let module = inner
                    .device
                    .create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("Inkling expert residual"),
                        source: wgpu::ShaderSource::Wgsl(include_str!("inkling_tail.wgsl").into()),
                    });
                inner
                    .device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("Inkling expert residual"),
                        layout: None,
                        module: &module,
                        entry_point: Some("combine_residual"),
                        compilation_options: Default::default(),
                        cache: None,
                    })
            })
        });
        let Some(pipeline) = pipeline else {
            return Ok(None);
        };
        let header = [
            width as u32,
            ranks as u32,
            taps as u32,
            tail.history.len() as u32,
            (1.0 + taps as f32).sqrt().recip().to_bits(),
        ];
        let weights = inner
            .inkling_tail_weights
            .entry(tail.layer)
            .or_insert_with(|| {
                let buffer = inner
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("Inkling post-expert convolution weights"),
                        contents: &little_endian_floats(tail.weights),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
                inner.stats.weight_bytes += buffer.size();
                inner.stats.uploads += 1;
                buffer
            })
            .clone();
        Ok(Some(Self {
            offset,
            bytes: words as u64 * 4,
            header,
            weights,
            tail,
            pipeline: pipeline.clone(),
            width,
        }))
    }

    pub(super) fn end(&self) -> u64 {
        self.offset + self.bytes
    }
    pub(super) fn uploaded_bytes(&self) -> u64 {
        self.bytes
    }
    pub(super) fn record(
        &self,
        inner: &Inner,
        pass: &mut impl DispatchSink,
        input: &Buffer,
        weighted: &Buffer,
        output: &Buffer,
    ) -> io::Result<()> {
        {
            let mut target = inner
                .queue
                .write_buffer_with(input, self.offset, NonZeroU64::new(self.bytes).unwrap())
                .ok_or_else(|| super::device_error("Inkling residual staging allocation failed"))?;
            target
                .slice(..20)
                .copy_from_slice(bytemuck::cast_slice(&self.header.map(u32::to_le)));
            let mut offset = 20;
            for row in std::iter::once(self.tail.residual)
                .chain(self.tail.history.iter().map(AsRef::as_ref))
            {
                let data = little_endian_floats(row);
                target
                    .slice(offset..offset + data.len())
                    .copy_from_slice(&data);
                offset += data.len();
            }
        }
        inner.dispatch_resources(
            pass,
            &self.pipeline,
            [
                (0, weighted.as_entire_binding()),
                (1, buffer_range(input, self.offset, self.uploaded_bytes())),
                (2, output.as_entire_binding()),
                (3, self.weights.as_entire_binding()),
            ],
            [self.width.div_ceil(128) as u32, 1, 1],
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::VulkanBackend;

    #[test]
    #[ignore = "requires a hardware Vulkan adapter"]
    fn expert_tail_preserves_rank_and_causal_order() {
        let gpu = VulkanBackend::new().unwrap();
        let mut inner = gpu.lock().unwrap();
        let width = 149;
        let ranks = 8;
        let taps = 4;
        let rows = |n, seed| {
            (0..n)
                .map(|i| (((i * 23 + seed) % 47) as f32 - 23.0) / 16.0)
                .collect::<Vec<_>>()
        };
        let weighted = rows(width * ranks, 9);
        let weights = rows(width * taps, 5);
        let residual = rows(width, 7);
        let size = (width * ranks * 4) as u64;
        let out_size = (width * 8) as u64;
        for n in 0..taps {
            let history: VecDeque<Arc<[f32]>> =
                (0..n).map(|i| rows(width, 20 + i).into()).collect();
            let tail = InklingTail {
                layer: (5, 7),
                residual: &residual,
                weights: &weights,
                history: &history,
            };
            let plan = TailDispatch::prepare(&mut inner, &tail, width, ranks, size)
                .unwrap()
                .unwrap();
            inner.workspace(plan.end(), out_size, out_size, [0, 0]);
            let w = inner.workspace.as_ref().unwrap();
            super::super::write_rows(&inner.queue, &w.input, size, weighted.iter().copied())
                .unwrap();
            let mut enc = inner.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                plan.record(&inner, &mut pass, &w.input, &w.input, &w.output)
                    .unwrap();
            }
            enc.copy_buffer_to_buffer(&w.output, 0, &w.readback, 0, out_size);
            inner.submit_checked(Some(enc)).unwrap();
            let mut actual = vec![0.; 2 * width];
            inner.readback(&w.readback, out_size, &mut actual).unwrap();
            for c in 0..width {
                let raw: f32 = (0..ranks).map(|r| weighted[r * width + c]).sum();
                let mut expected = raw * weights[(taps - 1) * width + c];
                for (i, row) in history.iter().enumerate() {
                    expected += row[c] * weights[(taps - 1 - n + i) * width + c];
                }
                expected = residual[c] + (expected + raw) * (1. + taps as f32).sqrt().recip();
                assert!((actual[c] - expected).abs() < 2e-6);
                assert_eq!(actual[width + c], raw);
            }
        }
        assert_eq!(inner.stats.uploads, 1);
        assert_eq!(inner.stats.weight_bytes, (taps * width * 4) as u64);
        drop(inner);
        gpu.set_weight_budget(Some(4096)).unwrap();
        let mut inner = gpu.lock().unwrap();
        assert_eq!(inner.stats.weight_bytes, 0);
        let history = VecDeque::new();
        let tail = InklingTail {
            layer: (5, 7),
            weights: &weights,
            residual: &residual,
            history: &history,
        };
        assert!(TailDispatch::prepare(&mut inner, &tail, width, ranks, size)
            .unwrap()
            .is_none());
    }
}
