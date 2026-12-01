//! Project the expert slots for a single token in parallel.
use super::{buffer_range, routed::RoutedLayout, ExpertDispatch, Inner, MatvecPipelines};
use std::{io, num::NonZeroU32};

const SLOTS: usize = 8;
const WEIGHT_BINDINGS: usize = SLOTS * 2;
const ENTRY_BYTES: usize = 7 * 4;
const PARAMETER_BYTES: usize = WEIGHT_BINDINGS * ENTRY_BYTES;

pub(super) struct RoutedMatvec {
    gate: MatvecPipelines,
    down: MatvecPipelines,
    parameters: [wgpu::Buffer; 2],
}

impl RoutedMatvec {
    pub(super) const FEATURES: wgpu::Features = wgpu::Features::BUFFER_BINDING_ARRAY
        .union(wgpu::Features::STORAGE_RESOURCE_BINDING_ARRAY)
        .union(wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);

    pub(super) fn supported(adapter: &wgpu::Adapter) -> bool {
        adapter.features().contains(Self::FEATURES)
            && adapter.limits().max_storage_buffers_per_shader_stage as usize >= WEIGHT_BINDINGS + 3
    }

    pub(super) fn new(device: &wgpu::Device) -> Self {
        let storage = |binding, read_only, count| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count,
        };
        let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("GLM decode expert slot bindings"),
            entries: &[
                storage(0, true, NonZeroU32::new(WEIGHT_BINDINGS as u32)),
                storage(1, true, None),
                storage(2, false, None),
                storage(3, true, None),
            ],
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("GLM decode expert slot layout"),
            bind_group_layouts: &[Some(&group)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("GLM grouped encoded expert matvec"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("routed_matvec.wgsl"),
                    include_str!("quant_dot.wgsl")
                )
                .into(),
            ),
        });
        let gate = MatvecPipelines::new(device, &shader, Some(&layout), "gate_and_up");
        let down = MatvecPipelines::new(device, &shader, Some(&layout), "project_experts");
        let parameters = std::array::from_fn(|_| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("GLM grouped expert projection shapes"),
                size: PARAMETER_BYTES as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        Self {
            gate,
            down,
            parameters,
        }
    }

    pub(super) fn bytes(&self) -> u64 {
        2 * PARAMETER_BYTES as u64
    }
}

impl Inner {
    pub(super) fn try_routed_matvec(
        &mut self,
        groups: &[ExpertDispatch],
        layout: &RoutedLayout,
        padded_output: u64,
        inputs: &[f32],
        outputs: &mut [f32],
    ) -> io::Result<bool> {
        let first = &groups[0];
        let intermediate = first.projections[0].matrix.height;
        let rows = [intermediate, outputs.len()];
        if !layout.is_single_token() || self.routed_matvec.is_none()
            || groups.len() > SLOTS
            || groups
                .iter()
                .any(|group| group.batch != 1 || group.projections[0].matrix.height != intermediate)
            || rows
                .iter()
                .any(|rows| rows.div_ceil(4) > self.max_workgroups as usize)
        {
            return Ok(false);
        }
        let Ok(scratch) = self.activation_bytes(intermediate, groups.len()) else {
            return Ok(false);
        };
        let output_bytes = first.output_bytes;
        self.workspace(first.input_bytes, padded_output, output_bytes, [scratch, 0]);
        let matvec = self
            .routed_matvec
            .as_ref()
            .expect("expert matvec available");
        let routed = self.routed.as_ref().expect("validated routed layout");
        let w = self
            .workspace
            .as_ref()
            .expect("grouped workspace allocated");
        let [source, _, combine, output] = &routed.buffers;
        routed.upload(&self.queue, layout, inputs)?;
        let gated = w.scratch[0].as_ref().expect("grouped SwiGLU scratch");
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Tule Elk grouped decode projections"),
            });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        let project = |pass: &mut wgpu::ComputePass<'_>, down: bool, input, output| {
            let mut parameters = [0; PARAMETER_BYTES];
            let mut bindings = Vec::with_capacity(WEIGHT_BINDINGS);
            let projections: &[usize] = if down { &[2] } else { &[0, 1] };
            let kind = groups[0].projections[projections[0]].matrix.kind;
            let mut homogeneous = true;
            for (bank, &projection) in projections.iter().enumerate() {
                for (slot, group) in groups.iter().enumerate() {
                    let matrix = group.projections[projection].matrix;
                    let resident = &self.matrices[&matrix];
                    let offset = (slot * intermediate) as u32;
                    let values = [
                        matrix.kind,
                        matrix.width as u32,
                        resident.row_bytes as u32,
                        matrix.height as u32,
                        if down { offset } else { 0 },
                        if down {
                            (group.output_offset / 4) as u32
                        } else {
                            offset
                        },
                        layout.single_token_weight(slot),
                    ];
                    let start = (bank * SLOTS + slot) * ENTRY_BYTES;
                    let entry = &mut parameters[start..start + ENTRY_BYTES];
                    for (bytes, value) in entry.chunks_exact_mut(4).zip(values) {
                        bytes.copy_from_slice(&value.to_le_bytes());
                    }
                    bindings.push(resident.buffer_binding());
                    homogeneous &= matrix.kind == kind;
                }
                bindings.resize((bank + 1) * SLOTS, bindings[0].clone());
            }
            bindings.resize(WEIGHT_BINDINGS, bindings[0].clone());
            let phase = usize::from(down);
            let shape = &matvec.parameters[phase];
            let pipelines = if down { &matvec.down } else { &matvec.gate };
            let pipeline = if homogeneous {
                pipelines.select(kind)
            } else {
                &pipelines.generic
            };
            self.queue.write_buffer(shape, 0, &parameters);
            self.dispatch_bindings(
                pass,
                pipeline,
                &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::BufferArray(&bindings),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: input,
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: output,
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: shape.as_entire_binding(),
                    },
                ],
                [rows[phase].div_ceil(4) as u32, 1, groups.len() as u32],
            );
        };
        project(
            &mut pass,
            false,
            source.as_entire_binding(),
            buffer_range(gated, 0, scratch),
        );
        project(
            &mut pass,
            true,
            buffer_range(gated, 0, scratch),
            w.output.as_entire_binding(),
        );
        self.dispatch_buffers(
            &mut pass,
            &routed.combine,
            &[
                (0, &w.output),
                (1, combine),
                (2, output),
                (3, &routed.parameters),
            ],
            layout.combine_groups(),
        );
        drop(pass);
        encoder.copy_buffer_to_buffer(output, 0, &w.readback, 0, output_bytes);
        self.queue.submit(Some(encoder.finish()));
        self.readback(&w.readback, output_bytes, outputs)?;
        self.stats.dispatches += 3;
        self.stats.routed_gpu_steps += 1;
        self.stats.readbacks += 1;
        self.stats.activation_upload_bytes += layout.upload_bytes();
        self.stats.activation_readback_bytes += output_bytes;
        Ok(true)
    }
}
