//! Apply the learned query gains and per-head norm limits to resident projections.
use super::{invalid, optional_pipeline, DIM, REL};
use std::{collections::HashMap, io};
use wgpu::{Buffer, BufferUsages, CommandEncoder, Device, Queue};

pub(super) struct Clip {
    pipeline: wgpu::ComputePipeline,
    // Gains and limits are immutable for a physical layer in a loaded model.
    parameters: HashMap<(u64, usize), Buffer>,
}

impl Clip {
    pub(super) fn new(device: &Device) -> Option<Self> {
        optional_pipeline(device, "Inkling attention clipping", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Inkling gain and clip"),
                source: wgpu::ShaderSource::Wgsl(
                    concat!(include_str!("precise_math.wgsl"), include_str!("clip.wgsl")).into(),
                ),
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Inkling gain and clip"),
                layout: None,
                module: &module,
                entry_point: Some("clip_heads"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: false,
                    ..Default::default()
                },
                cache: None,
            });
            Self {
                pipeline,
                parameters: HashMap::new(),
            }
        })
    }

    pub(super) fn bytes(&self) -> u64 {
        self.parameters.values().map(Buffer::size).sum()
    }

    pub(super) fn encode(
        &mut self,
        device: &Device,
        queue: &Queue,
        encoder: &mut CommandEncoder,
        buffer: &Buffer,
        layer: (u64, usize),
        heads: usize,
        batch: usize,
        qgain: &[f32],
        rgain: &[f32],
        qlimit: f32,
        rlimit: f32,
    ) -> io::Result<()> {
        let limits = device.limits();
        let max_groups = limits.max_compute_workgroups_per_dimension as usize;
        if heads == 0
            || batch == 0
            || heads > max_groups
            || batch > max_groups
            || heads.checked_mul(DIM) != Some(qgain.len())
            || heads.checked_mul(REL) != Some(rgain.len())
        {
            return Err(invalid("invalid Inkling attention clipping dimensions"));
        }
        let gain_count = heads as u64 * (DIM + REL) as u64;
        let params_bytes = (gain_count + 2) * 4;
        let rows_bytes = (gain_count * 4)
            .checked_mul(batch as u64)
            .ok_or_else(|| invalid("Inkling attention clipping size overflow"))?;
        let binding_limit = u64::from(limits.max_storage_buffer_binding_size);
        if rows_bytes > buffer.size() || rows_bytes > binding_limit || params_bytes > binding_limit
        {
            return Err(invalid(
                "Inkling attention clipping buffer is too small or exceeds device limits",
            ));
        }
        let params = self.parameters.entry(layer).or_insert_with(|| {
            let storage = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Inkling attention gains and limits"),
                size: params_bytes,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let values: Vec<u8> = [qlimit, rlimit]
                .into_iter()
                .chain(qgain.iter().copied())
                .chain(rgain.iter().copied())
                .flat_map(f32::to_le_bytes)
                .collect();
            queue.write_buffer(&storage, 0, &values);
            storage
        });
        if params.size() != params_bytes {
            return Err(invalid(
                "inconsistent Inkling attention clipping layer dimensions",
            ));
        }
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Inkling attention clipping bindings"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: super::super::buffer_range(buffer, 0, rows_bytes),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: params.as_entire_binding(),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(heads as u32, batch as u32, 2);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::VulkanBackend;

    #[test]
    #[ignore = "requires a hardware Vulkan adapter"]
    fn resident_query_clipping_matches_scalar_and_preserves_other_planes() -> io::Result<()> {
        let gpu = VulkanBackend::new()?;
        let inner = gpu.lock()?;
        let mut clip = Clip::new(&inner.device).expect("clipping pipeline");
        let heads = 3;
        let qgain: Vec<f32> = (0..heads * DIM)
            .map(|i| (i % 31) as f32 / 9. - 1.5)
            .collect();
        let rgain: Vec<f32> = (0..heads * REL)
            .map(|i| (i % 11) as f32 / 3. - 1.75)
            .collect();
        for batch in [1, 5, 64] {
            let rows = batch * heads;
            let count = rows * (DIM + REL + 1 + DIM);
            let mut rng = 7u32;
            let input: Vec<f32> = (0..count)
                .map(|i| {
                    if batch < 64 {
                        return ((i * 13 % 71) as f32 - 35.) * [0.0, 0.0003, 0.31][(i / 16) % 3];
                    }
                    rng ^= rng << 13;
                    rng ^= rng >> 17;
                    rng ^= rng << 5;
                    ((rng >> 8) as f32 / 8388608. - 1.) * [0.0, 0.001, 0.9, 17.][(i / DIM) % 4]
                })
                .collect();
            let mut expected = input.clone();
            let (queries, rest) = expected.split_at_mut(rows * DIM);
            let relatives = &mut rest[..rows * REL];
            for (plane, width, gain, limit) in [
                (queries, DIM, qgain.as_slice(), 2.3f32),
                (relatives, REL, rgain.as_slice(), 3.1f32),
            ] {
                for (row, values) in plane.chunks_exact_mut(width).enumerate() {
                    let start = (row % heads) * width;
                    for (v, g) in values.iter_mut().zip(&gain[start..]) {
                        *v *= g;
                    }
                    let sum: f32 = values.iter().map(|v| v * v).sum();
                    let factor = (limit / (sum.sqrt() + 1e-6)).min(1.0);
                    for v in values {
                        *v *= factor;
                    }
                }
            }
            let size = (count * 4) as u64;
            let buffer = inner.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let staged = inner.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bytes: Vec<_> = input.iter().copied().flat_map(f32::to_le_bytes).collect();
            inner.queue.write_buffer(&buffer, 0, &bytes);
            let mut encoder = inner.device.create_command_encoder(&Default::default());
            clip.encode(
                &inner.device,
                &inner.queue,
                &mut encoder,
                &buffer,
                (1, 3),
                heads,
                batch,
                &qgain,
                &rgain,
                2.3,
                3.1,
            )?;
            encoder.copy_buffer_to_buffer(&buffer, 0, &staged, 0, size);
            inner.submit_checked(Some(encoder))?;
            let mut actual = vec![0.; count];
            inner.readback(&staged, size, &mut actual)?;
            let tail = rows * (DIM + REL);
            assert_eq!(&actual[tail..], &input[tail..]);
            for (i, (a, e)) in actual[..tail].iter().zip(&expected[..tail]).enumerate() {
                assert_eq!(a.to_bits(), e.to_bits(), "index {i}: GPU {a}, scalar {e}");
            }
            assert_eq!(clip.bytes(), (2 + qgain.len() + rgain.len()) as u64 * 4);
        }
        Ok(())
    }
}
