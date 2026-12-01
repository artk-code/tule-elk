//! Retain normalized controller outputs across the Vulkan feedback/attention and feedback/expert boundaries.
use super::{Inner, MatrixDescriptor, PairInput, VulkanBackend, WeightSource, invalid};
use crate::gpu::vulkan::{
    checked_device_call, consume_readback, copy_readback_rows,
    inkling_attention::prompt_result::{Output, OutputPool},
    optional_pipeline,
};
use std::{
    collections::HashMap,
    io,
    sync::{Arc, OnceLock},
};
use wgpu::{Buffer, ComputePipeline, Device, util::DeviceExt};

#[derive(Default)]
pub(in crate::gpu::vulkan) struct Cache {
    kernels: [OnceLock<Option<ComputePipeline>>; 2],
    gains: HashMap<(u64, usize, u32, usize), Buffer>,
    pool: Arc<OutputPool>,
}

impl Cache {
    pub(in crate::gpu::vulkan) fn bytes(&self) -> u64 {
        self.gains.values().map(Buffer::size).sum::<u64>() + self.pool.bytes()
    }
}

pub(crate) struct InklingPromptFeedback {
    output: Output,
    plane_bytes: u64,
    planes: usize,
}

impl InklingPromptFeedback {
    pub(in crate::gpu::vulkan) fn buffer(&self) -> &Buffer {
        self.output.buffer()
    }

    pub(in crate::gpu::vulkan) fn plane_bytes(&self) -> u64 {
        self.plane_bytes
    }

    pub(in crate::gpu::vulkan) fn planes(&self) -> usize {
        self.planes
    }

    /// If a consumer declines before submitting, recover exactly the same
    /// already-normalized inputs. This copy is queued behind the producing graph.
    pub(crate) fn finish(self, gpu: &VulkanBackend, rows: &mut [Vec<f32>]) -> io::Result<()> {
        if rows.len() != self.planes {
            return Err(invalid("wrong number of Inkling feedback fallback planes"));
        }
        let size = self.planes as u64 * self.plane_bytes;
        let mut inner = gpu.lock()?;
        let device = inner.device.clone();
        let failed = inner.device_failed.clone();
        let map = inner.detached_readbacks.acquire(&device, size);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_buffer_to_buffer(self.buffer(), 0, &map.buffer, 0, size);
        let submission = checked_device_call(&failed, "feedback fallback submit", || {
            inner.queue.submit(Some(encoder.finish()))
        })?;
        inner.stats.activation_readback_bytes += size;
        inner.stats.readbacks += 1;
        drop(inner);
        for row in &mut *rows {
            row.resize((self.plane_bytes / 4) as usize, 0.0);
        }
        let mut slices: Vec<_> = rows.iter_mut().map(Vec::as_mut_slice).collect();
        consume_readback(
            &device,
            &failed,
            &map.buffer,
            size,
            Some(submission),
            |mapped| copy_readback_rows(mapped, &mut slices),
        )?;
        gpu.lock()?.detached_readbacks.recycle(map);
        Ok(())
    }
}

pub(super) struct Prepared {
    pub(super) result: InklingPromptFeedback,
    pub(super) gains: Buffer,
    pub(super) kernel: ComputePipeline,
}

fn pipeline(device: &Device, planes: usize) -> Option<ComputePipeline> {
    optional_pipeline(device, "Inkling post-feedback normalization", || {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Inkling ordered post-feedback normalization"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("../inkling_attention/precise_math.wgsl"),
                    include_str!("prompt.wgsl")
                )
                .replace("PLANE_COUNT", if planes == 3 { "3u" } else { "1u" })
                .into(),
            ),
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Inkling ordered post-feedback normalization"),
            layout: None,
            module: &shader,
            entry_point: Some("normalize"),
            compilation_options: Default::default(),
            cache: None,
        })
    })
}

impl Inner {
    fn prepare_feedback_prompt(
        &mut self,
        gains: &[&[f32]],
        eps: f32,
        layer: (u64, usize),
        width: usize,
        rows: usize,
    ) -> Option<Prepared> {
        let plane_bytes = u64::try_from(width.checked_mul(rows)?)
            .ok()?
            .checked_mul(4)?;
        let planes = gains.len();
        let total = plane_bytes.checked_mul(planes as u64)?;
        // One packed binding spans all three blend outputs. The normal graph aligns
        // each plane separately, so require the two representations to coincide.
        if width == 0
            || width > 3072
            || !(2..=crate::inkling::MAX_PREFILL_BATCH).contains(&rows)
            || (planes > 1 && !plane_bytes.is_multiple_of(self.storage_alignment))
            || total > self.max_matrix_bytes
            || total > self.device.limits().max_buffer_size
            || self.device.limits().max_compute_workgroup_storage_size < 3072 * 4 + 4
            || gains.iter().any(|g| g.len() != width)
        {
            return None;
        }
        let cache = &mut self.inkling_feedback_prompt;
        let kernel = cache.kernels[usize::from(planes == 3)]
            .get_or_init(|| pipeline(&self.device, planes))
            .as_ref()?
            .clone();
        let key = (layer.0, layer.1, eps.to_bits(), planes);
        if let std::collections::hash_map::Entry::Vacant(entry) = cache.gains.entry(key) {
            let mut packed = Vec::with_capacity(planes * width + 1);
            for g in gains {
                packed.extend_from_slice(g);
            }
            packed.push(eps);
            let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let buffer = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("Inkling per-layer feedback gains and epsilon"),
                    contents: bytemuck::cast_slice(&packed),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            if pollster::block_on(scope.pop()).is_some() {
                return None;
            }
            self.stats.activation_upload_bytes += buffer.size();
            entry.insert(buffer);
        }
        let output = cache.pool.acquire(&self.device, total)?;
        Some(Prepared {
            result: InklingPromptFeedback {
                output,
                plane_bytes,
                planes,
            },
            gains: cache.gains[&key].clone(),
            kernel,
        })
    }
}

impl VulkanBackend {
    pub(crate) fn try_inkling_feedback_attention(
        &self,
        matrices: &[[MatrixDescriptor; 3]],
        scales: &[Vec<f32>],
        current: &[Vec<f32>],
        messages: &[Vec<f32>],
        source: &Arc<impl WeightSource + 'static>,
        gains: [&[f32]; 3],
        eps: f32,
        layer: (u64, usize),
    ) -> io::Result<Option<InklingPromptFeedback>> {
        self.try_inkling_feedback_prompt(
            matrices, scales, current, messages, source, &gains, eps, layer,
        )
    }

    pub(crate) fn try_inkling_feedback_ffn(
        &self,
        matrices: &[[MatrixDescriptor; 3]],
        scales: &[Vec<f32>],
        current: &[Vec<f32>],
        messages: &[Vec<f32>],
        source: &Arc<impl WeightSource + 'static>,
        gain: &[f32],
        eps: f32,
        layer: (u64, usize),
    ) -> io::Result<Option<InklingPromptFeedback>> {
        self.try_inkling_feedback_prompt(
            matrices,
            scales,
            current,
            messages,
            source,
            &[gain],
            eps,
            layer,
        )
    }

    fn try_inkling_feedback_prompt(
        &self,
        matrices: &[[MatrixDescriptor; 3]],
        scales: &[Vec<f32>],
        current: &[Vec<f32>],
        messages: &[Vec<f32>],
        source: &Arc<impl WeightSource + 'static>,
        gains: &[&[f32]],
        eps: f32,
        layer: (u64, usize),
    ) -> io::Result<Option<InklingPromptFeedback>> {
        let shared = matrices.len() == 3 && current.len() == 1;
        if matrices.len() != gains.len() || (!shared && current.len() != gains.len()) {
            return Ok(None);
        }
        let width = matrices[0][1].height;
        if width == 0 || current[0].len() % width != 0 {
            return Ok(None);
        }
        let mut inner = self.lock()?;
        let Some(prepared) =
            inner.prepare_feedback_prompt(gains, eps, layer, width, current[0].len() / width)
        else {
            return Ok(None);
        };
        let lengths: Vec<_> = if shared { vec![current[0].len();3] } else { current.iter().map(Vec::len).collect() };
        let source: Arc<dyn WeightSource> = source.clone();
        let submitted = inner.submit_inkling_feedback(
            matrices,
            if shared { PairInput::SharedCurrentScales(scales) } else { PairInput::Scales(scales) },
            Some((current, messages)),
            &source,
            &lengths,
            Some(&prepared),
        )?;
        Ok(submitted.map(|_| prepared.result))
    }
}
