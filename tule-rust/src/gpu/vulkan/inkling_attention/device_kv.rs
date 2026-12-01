//! Apply the two causal convolutions, clip K, normalize V, and pack canonical f16 rows.
use super::{DIM, invalid, optional_pipeline};
use std::{collections::HashMap, io};
use wgpu::{Buffer, BufferUsages, CommandEncoder, Device, Queue};

const HEADER: usize = 12;

pub(super) struct DeviceKv {
    pipeline: wgpu::ComputePipeline,
    weights: HashMap<(u64, usize), Buffer>,
    metadata: Option<Buffer>,
}

impl DeviceKv {
    pub(super) fn new(device: &Device) -> Option<Self> {
        optional_pipeline(device, "Inkling K/V convolution and packing", || {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Inkling K/V convolution and packing"),
                source: wgpu::ShaderSource::Wgsl(
                    concat!(
                        include_str!("precise_math.wgsl"),
                        "\n",
                        include_str!("device_kv.wgsl")
                    )
                    .into(),
                ),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Inkling K/V preprocessing"),
                layout: None,
                module: &shader,
                entry_point: Some("preprocess"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            });
            Self {
                pipeline,
                weights: HashMap::new(),
                metadata: None,
            }
        })
    }

    pub(super) fn bytes(&self) -> u64 {
        self.weights.values().map(Buffer::size).sum::<u64>()
            + self.metadata.as_ref().map_or(0, Buffer::size)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn encode(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        projected: &Buffer,
        offsets: [u64; 4],
        packed: &Buffer,
        layer: (u64, usize),
        heads: usize,
        batch: usize,
        weights: [&[f32]; 2],
        history: [&[&[f32]]; 2],
        dynamic: bool,
        key_clip: f32,
        eps: f32,
    ) -> io::Result<u64> {
        let limit = device.limits();
        let groups = limit.max_compute_workgroups_per_dimension as usize;
        let width = heads
            .checked_mul(DIM)
            .ok_or_else(|| invalid("Inkling KV width overflow"))?;
        if heads == 0
            || heads > groups
            || batch == 0
            || batch > groups
            || weights[0].is_empty()
            || weights[0].len() != weights[1].len()
            || weights[0].len() % width != 0
        {
            return Err(invalid("invalid Inkling resident K/V convolution shape"));
        }
        let taps = weights[0].len() / width;
        let history_len = history[0].len();
        if history_len >= taps
            || history[1].len() != history_len
            || history
                .iter()
                .flat_map(|h| h.iter())
                .any(|r| r.len() != width)
        {
            return Err(invalid("invalid Inkling resident K/V convolution history"));
        }
        let max_bytes = u64::from(limit.max_storage_buffer_binding_size);
        let bytes = |items: usize| -> io::Result<u64> {
            items
                .checked_mul(4)
                .map(|n| n as u64)
                .filter(|&n| n > 0 && n <= max_bytes)
                .ok_or_else(|| invalid("Inkling resident K/V storage exceeds binding limit"))
        };
        let checked_product = |a: usize, b: usize| {
            a.checked_mul(b)
                .ok_or_else(|| invalid("Inkling resident K/V size overflow"))
        };
        let packed_bytes = bytes(checked_product(batch, width)?)?;
        let weight_bytes = bytes(checked_product(2, weights[0].len())?)?;
        let dyn_bytes = if dynamic {
            bytes(checked_product(checked_product(batch, heads)?, taps)?)?
        } else {
            0
        };
        let mut projection_bytes = 0;
        let mut meta = [0u32; HEADER];
        for (idx, (&off, size)) in offsets
            .iter()
            .zip([packed_bytes, packed_bytes, dyn_bytes, dyn_bytes])
            .enumerate()
        {
            if size == 0 {
                continue;
            }
            let end = off
                .checked_add(size)
                .filter(|&e| e <= projected.size() && e <= max_bytes)
                .ok_or_else(|| invalid("Inkling projected K/V plane outside buffer"))?;
            if off % 4 != 0 {
                return Err(invalid("unaligned Inkling K/V plane"));
            }
            projection_bytes = projection_bytes.max(end);
            meta[idx] = (off / 4) as u32;
        }
        if packed_bytes > packed.size() {
            return Err(invalid("Inkling packed K/V buffer too small"));
        }
        let meta_words = checked_product(checked_product(2, history_len)?, width)?
            .checked_add(HEADER)
            .ok_or_else(|| invalid("Inkling K/V metadata size overflow"))?;
        let meta_bytes = bytes(meta_words)?;
        let scale = (1.0 + if dynamic { 2 * taps } else { taps } as f32)
            .sqrt()
            .recip();
        meta[4..10].copy_from_slice(&[
            taps as u32,
            history_len as u32,
            u32::from(dynamic),
            scale.to_bits(),
            key_clip.to_bits(),
            eps.to_bits(),
        ]);
        let make = |label, size| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let mut uploaded = meta_bytes;
        let immutable = self.weights.entry(layer).or_insert_with(|| {
            let storage = make("Inkling K/V convolution weights", weight_bytes);
            let plane_bytes = weight_bytes / 2;
            for (i, values) in weights.iter().enumerate() {
                queue.write_buffer(
                    &storage,
                    i as u64 * plane_bytes,
                    bytemuck::cast_slice(values),
                );
            }
            uploaded += weight_bytes;
            storage
        });
        if immutable.size() != weight_bytes {
            return Err(invalid("Inkling K/V layer dimensions changed"));
        }
        if self.metadata.as_ref().is_none_or(|b| b.size() < meta_bytes) {
            self.metadata = Some(make("Inkling K/V convolution history", meta_bytes));
        }
        let metadata = self.metadata.as_ref().unwrap();
        queue.write_buffer(metadata, 0, bytemuck::cast_slice(&meta));
        let mut at = (HEADER * 4) as u64;
        for row in history.into_iter().flatten() {
            queue.write_buffer(metadata, at, bytemuck::cast_slice(row));
            at += width as u64 * 4;
        }
        let range = super::super::buffer_range;
        let bindings = [
            range(projected, 0, projection_bytes),
            immutable.as_entire_binding(),
            range(metadata, 0, meta_bytes),
            range(packed, 0, packed_bytes),
        ];
        let entries: Vec<_> = bindings
            .into_iter()
            .enumerate()
            .map(|(i, resource)| wgpu::BindGroupEntry {
                binding: i as u32,
                resource,
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Inkling K/V preprocessing"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(heads as u32, batch as u32, 2);
        Ok(uploaded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::VulkanBackend;
    use half::f16;

    #[test]
    #[ignore = "requires a hardware Vulkan adapter"]
    fn device_kv_convolution_and_packing_match_half_rows() -> io::Result<()> {
        let gpu = VulkanBackend::new()?;
        let inner = gpu.lock()?;
        let dev = &inner.device;
        let mut kernel = DeviceKv::new(dev).expect("K/V packing pipeline");
        let heads = 3;
        let w = heads * DIM;
        let limit = 2.1733f32;
        let eps = 1.13e-6f32;
        for (case, (taps, prior, n, dynamic)) in [
            (1, 0, 1, false),
            (3, 1, 5, false),
            (4, 3, 1, true),
            (4, 0, 17, true),
            (4, 3, 19, false),
        ]
        .into_iter()
        .enumerate()
        {
            let wave = |i: usize, phase: usize| {
                let a = (23 * i + phase * 37 + i % 17) % 391;
                (a as f32 - 195.) * [0., 0.000031, 0.00317, 0.037, 1.21][i % 5]
            };
            let weights: [Vec<f32>; 2] =
                std::array::from_fn(|p| (0..taps * w).map(|i| wave(i, 5 + p) * 0.0071).collect());
            let source: [Vec<f32>; 2] =
                std::array::from_fn(|p| (0..(n + prior) * w).map(|i| wave(i, 13 + p)).collect());
            let dynamic_taps: [Vec<f32>; 2] = std::array::from_fn(|p| {
                (0..n * heads * taps)
                    .map(|i| wave(i, 17 + p) * 0.0097)
                    .collect()
            });
            let history = source
                .each_ref()
                .map(|s| s[..prior * w].chunks_exact(w).collect::<Vec<_>>());
            let inputs = [
                &source[0][prior * w..],
                &source[1][prior * w..],
                &dynamic_taps[0],
                &dynamic_taps[1],
            ];
            let mut projections = vec![175.; 32];
            let offsets = inputs.map(|v| {
                let offset = projections.len() * 4;
                projections.extend(v);
                projections.extend([555.; 7]);
                offset as u64
            });
            let buffer = |size, usage| {
                dev.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size,
                    usage,
                    mapped_at_creation: false,
                })
            };
            let src = buffer(
                projections.len() as u64 * 4,
                BufferUsages::STORAGE | BufferUsages::COPY_DST,
            );
            let size = n as u64 * w as u64 * 4;
            let out = buffer(size, BufferUsages::STORAGE | BufferUsages::COPY_SRC);
            let read = buffer(size, BufferUsages::MAP_READ | BufferUsages::COPY_DST);
            inner
                .queue
                .write_buffer(&src, 0, bytemuck::cast_slice(&projections));
            let mut enc = dev.create_command_encoder(&Default::default());
            let cost = kernel.encode(
                dev,
                &inner.queue,
                &mut enc,
                &src,
                offsets,
                &out,
                (1, case),
                heads,
                n,
                weights.each_ref().map(Vec::as_slice),
                history.each_ref().map(Vec::as_slice),
                dynamic,
                limit,
                eps,
            )?;
            assert_eq!(cost, (HEADER + 2 * w * (prior + taps)) as u64 * 4);
            enc.copy_buffer_to_buffer(&out, 0, &read, 0, size);
            inner.submit_checked(Some(enc))?;
            let mut words = vec![0f32; n * w];
            inner.readback(&read, size, &mut words)?;
            let bits: &[u16] = bytemuck::cast_slice(&words);
            let mut expected = Vec::with_capacity(2 * n * w);
            let conv_scale = (1.0 + if dynamic { 2 * taps } else { taps } as f32)
                .sqrt()
                .recip();
            for p in 0..2 {
                for t in 0..n {
                    let pos = prior + t;
                    for h in 0..heads {
                        let mut row = [0f32; DIM];
                        for (col, value) in row.iter_mut().enumerate() {
                            let c = h * DIM + col;
                            let x = source[p][pos * w + c];
                            let last = (taps - 1) * w + c;
                            let mut sum = x * weights[p][last];
                            let keep = pos.min(taps - 1);
                            for age in (1..=keep).rev() {
                                sum += source[p][(pos - age) * w + c] * weights[p][last - age * w];
                            }
                            sum += x;
                            if dynamic {
                                let d = (t * heads + h) * taps;
                                for age in 0..=keep {
                                    sum +=
                                        source[p][(pos - age) * w + c] * dynamic_taps[p][d + age];
                                }
                            }
                            *value = sum * conv_scale;
                        }
                        let square_sum: f32 = row.iter().map(|v| v * v).sum();
                        let factor = if p == 0 {
                            (limit / (square_sum.sqrt() + 1e-6)).min(1.)
                        } else {
                            (square_sum / DIM as f32 + eps).sqrt().recip()
                        };
                        expected
                            .extend(row.into_iter().map(|v| f16::from_f32(v * factor).to_bits()));
                    }
                }
            }
            let differences: Vec<_> = bits
                .iter()
                .zip(&expected)
                .enumerate()
                .filter(|(_, (a, b))| a != b)
                .collect();
            assert!(
                differences.is_empty(),
                "case {case}: {}/{} f16 results differ, first {:?}",
                differences.len(),
                bits.len(),
                differences.first()
            );
        }
        Ok(())
    }
}
