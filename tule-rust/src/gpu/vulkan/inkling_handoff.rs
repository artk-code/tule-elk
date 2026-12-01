//! Own a single decode residual until the next attention consumes it.
//! The model session owns each handle, so concurrent branches cannot alias it.
use super::{buffer_range, optional_pipeline, DispatchSink, Inner, VulkanBackend};
use std::{
    cell::RefCell,
    io,
    ops::Range,
    sync::{Arc, Mutex},
};
use wgpu::{util::DeviceExt, Buffer, BufferUsages};

pub(crate) struct InklingHandoff {
    pub(super) buffer: Buffer,
    spare: Arc<Mutex<Option<Buffer>>>,
}
impl InklingHandoff {
    pub(super) fn supported(inner: &Inner, width: usize) -> bool {
        cfg!(all(target_arch = "x86_64", target_env = "gnu", target_endian = "little"))
            && width <= 3072
            && inner.device.features().contains(wgpu::Features::SHADER_F64)
            && inner.device.limits().max_compute_workgroup_storage_size >= 25 * 1024
    }
    pub(super) fn bytes(&self) -> u64 {
        self.buffer.size()
    }
    pub(super) fn reserve(inner: &Inner, size: u64) -> Self {
        let spare = inner.inkling_handoff_spare.clone();
        let reusable = spare
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
            .filter(|buffer| buffer.size() == size);
        let buffer = reusable.unwrap_or_else(|| {
            inner.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Inkling deferred expert residual and history"),
                size,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        });
        Self { buffer, spare }
    }
    pub(crate) fn finish(&self, gpu: &VulkanBackend) -> io::Result<Vec<f32>> {
        let mut inner = gpu.lock()?;
        let size = self.bytes();
        let buf = inner.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Inkling deferred residual fallback"),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = inner.device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(&self.buffer, 0, &buf, 0, size);
        inner.submit_checked(Some(encoder))?;
        let mut out = vec![0.; (size / 4) as usize];
        inner.readback(&buf, size, &mut out)?;
        inner.stats.readbacks += 1;
        inner.stats.activation_readback_bytes += size;
        Ok(out)
    }
}

impl Drop for InklingHandoff {
    fn drop(&mut self) {
        if let Ok(mut slot) = self.spare.lock() {
            *slot = Some(self.buffer.clone());
        }
    }
}

pub(crate) struct InklingMix<'a> {
    pub prior: &'a InklingHandoff,
    pub blocks: Vec<Arc<Vec<f32>>>,
    pub workspace: &'a InklingMixWorkspace,
    pub layer: (u64, usize),
    pub query: &'a [f32],
    pub gain: &'a [f32],
    pub eps: f32,
}

#[derive(Default)]
pub(crate) struct InklingMixWorkspace(RefCell<Option<Buffers>>);

struct Buffers {
    blocks: Buffer,
    meta: Buffer,
    owners: Vec<Arc<Vec<f32>>>,
}

pub(super) struct Prepared {
    blocks: Buffer,
    meta: Buffer,
    pipeline: wgpu::ComputePipeline,
    data: Buffer,
}

impl InklingMix<'_> {
    pub(super) fn prepare(&self, inner: &mut Inner) -> io::Result<Option<Prepared>> {
        let width = self.query.len();
        if !InklingHandoff::supported(inner, width)
            || self.prior.bytes() != width as u64 * 8
            || self.gain.len() != width
            || self.blocks.len() >= 32
            || self.blocks.iter().any(|b| b.len() != width)
        {
            return Ok(None);
        }
        let Some(pipeline) = inner
            .inkling_handoff
            .get_or_init(|| {
                optional_pipeline(&inner.device, "Inkling resident residual consumer", || {
                    let module = inner
                        .device
                        .create_shader_module(wgpu::ShaderModuleDescriptor {
                            label: Some("Inkling resident residual consumer"),
                            source: wgpu::ShaderSource::Wgsl(
                                concat!(
                                    include_str!("inkling_attention/precise_math.wgsl"),
                                    include_str!("inkling_host_exp.wgsl"),
                                    include_str!("inkling_handoff.wgsl")
                                )
                                .into(),
                            ),
                        });
                    inner
                        .device
                        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some("Inkling resident residual consumer"),
                            layout: None,
                            module: &module,
                            entry_point: Some("mix"),
                            compilation_options: wgpu::PipelineCompilationOptions {
                                constants: &[("fused_products", f64::from(
                                    crate::inkling::expert_handoff() == crate::inkling::ExpertHandoff::Fused,
                                ))],
                                ..Default::default()
                            },
                            cache: None,
                        })
                })
            })
            .clone()
        else {
            return Ok(None);
        };
        let buffer = |size: u64, label: &'static str| {
            inner.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let mut cached = self.workspace.0.borrow_mut();
        let buffers = cached.get_or_insert_with(|| Buffers {
            blocks: buffer(width as u64 * 4 * 32, "Inkling residual blocks"),
            meta: buffer((5 + 32) * 4, "Inkling residual block scores"),
            owners: Vec::new(),
        });
        let data = inner
            .inkling_mix_weights
            .entry(self.layer)
            .or_insert_with(|| {
                let mut packed = Vec::with_capacity(2 * width);
                packed.extend_from_slice(self.query);
                packed.extend_from_slice(self.gain);
                let weights = inner
                    .device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("Inkling residual query and normalization gain"),
                        contents: bytemuck::cast_slice(&packed),
                        usage: BufferUsages::STORAGE,
                    });
                inner.stats.uploads += 1;
                inner.stats.weight_bytes += weights.size();
                weights
            });
        let scale = (width as f32).sqrt().recip();
        let mut meta = vec![
            width as u32,
            self.blocks.len() as u32,
            self.eps.to_bits(),
            scale.to_bits(),
            0,
        ];
        for (i, block) in self.blocks.iter().enumerate() {
            if buffers
                .owners
                .get(i)
                .is_none_or(|owner| !Arc::ptr_eq(owner, block))
            {
                inner.queue.write_buffer(
                    &buffers.blocks,
                    (i * width * 4) as u64,
                    bytemuck::cast_slice(block),
                );
                inner.stats.activation_upload_bytes += (width * 4) as u64;
            }
        }
        buffers.owners.clone_from(&self.blocks);
        // Immutable block scores are independent of the outstanding expert dispatch.
        // Match the CPU residual summation and send them in checkpoint scoring order.
        for row in self.blocks.iter().rev() {
            let dot: f32 = row.iter().zip(self.query).map(|(a, b)| a * b).sum();
            meta.push((dot * scale).to_bits());
        }
        inner
            .queue
            .write_buffer(&buffers.meta, 0, bytemuck::cast_slice(&meta));
        inner.stats.activation_upload_bytes += (meta.len() * 4) as u64;
        Ok(Some(Prepared {
            data: data.clone(),
            meta: buffers.meta.clone(),
            blocks: buffers.blocks.clone(),
            pipeline,
        }))
    }
}

impl Prepared {
    pub(super) fn record(
        &self,
        inner: &Inner,
        pass: &mut impl DispatchSink,
        prior: &InklingHandoff,
        output: &Buffer,
        range: &Range<u64>,
    ) {
        inner.dispatch_resources(
            pass,
            &self.pipeline,
            [
                (0, prior.buffer.as_entire_binding()),
                (1, self.data.as_entire_binding()),
                (
                    3,
                    buffer_range(output, range.start, range.end - range.start),
                ),
                (4, self.blocks.as_entire_binding()),
                (5, self.meta.as_entire_binding()),
            ],
            [1, 1, 1],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires hardware Vulkan with TULEELK_INKLING_EXPERT_HANDOFF=1"]
    fn mixed_projection_inputs_match_host_after_replacing_residual_blocks() {
        let gpu = VulkanBackend::new().unwrap();
        let mut inner = gpu.lock().unwrap();
        let width = 2079;
        let row = |seed: usize| -> Vec<f32> {
            (0..width)
                .map(|i| ((i * 113 + seed * 41) % 8911) as f32 / 4096. - 1.)
                .collect()
        };
        let normalize = |mut values: Vec<f32>, eps: f32| {
            let sum = values.iter().map(|v| v * v).sum::<f32>();
            let scale = (sum / width as f32 + eps).sqrt().recip();
            for value in &mut values {
                *value *= scale;
            }
            values
        };
        let raw = row(31);
        let gain = row(4);
        let query = row(13);
        let norm = normalize(raw.clone(), 1e-6);
        let prior = InklingHandoff {
            spare: Default::default(),
            buffer: inner
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    contents: bytemuck::cast_slice(&[raw.clone(), row(7)].concat()),
                    label: None,
                    usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                }),
        };
        let bytes = width as u64 * 4;
        let workspace = InklingMixWorkspace::default();
        let mut blocks = vec![];
        for seed in [None, Some(91), Some(47), Some(119)] {
            if let Some(seed) = seed {
                if seed == 119 {
                    blocks.pop();
                }
                blocks.push(Arc::new(normalize(row(seed), 1e-6)));
            }
            let mix = InklingMix {
                prior: &prior,
                query: &query,
                gain: &gain,
                eps: 1e-5,
                blocks: blocks.clone(),
                workspace: &workspace,
                layer: (1, 2),
            };
            let plan = mix.prepare(&mut inner).unwrap().unwrap();
            inner.workspace(4, bytes, bytes, [0, 0]);
            let io = inner.workspace.as_ref().unwrap();
            let mut enc = inner.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                plan.record(&inner, &mut pass, &prior, &io.output, &(0..bytes));
            }
            enc.copy_buffer_to_buffer(&io.output, 0, &io.readback, 0, bytes);
            inner.submit_checked(Some(enc)).unwrap();
            let mut actual = vec![0.; width];
            inner.readback(&io.readback, bytes, &mut actual).unwrap();
            let states = || {
                blocks
                    .iter()
                    .rev()
                    .map(|b| b.as_slice())
                    .chain([norm.as_slice()])
            };
            let mut scores: Vec<_> = states()
                .map(|row| {
                    row.iter().zip(&query).map(|(a, b)| a * b).sum::<f32>()
                        * (width as f32).sqrt().recip()
                })
                .collect();
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            scores.iter_mut().for_each(|s| *s = (*s - peak).exp());
            let inv = scores.iter().sum::<f32>().recip();
            let mut mixed = vec![0.; width];
            for (row, score) in states().zip(scores) {
                for (x, &v) in mixed.iter_mut().zip(row) {
                    *x += (score * inv) * v;
                }
            }
            for (i, (value, reference)) in actual.iter().zip(normalize(mixed, 1e-5)).enumerate() {
                assert_eq!(
                    value.to_bits(),
                    (reference * gain[i]).to_bits(),
                    "seed {seed:?}, index {i}"
                );
            }
        }
    }
}
