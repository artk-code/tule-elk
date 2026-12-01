//! Move a retained prompt attention projection through the residual mixer into routed experts.
use super::{optional_pipeline, pipeline, Buffer, BufferUsages, ComputePipeline, Device, Inner};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, OnceLock, Weak},
};
use wgpu::{util::DeviceExt, BindingResource, Queue};

pub(crate) struct InklingPromptTail<'a> {
    pub weights: &'a [f32],
    pub history: &'a VecDeque<Arc<[f32]>>,
    pub ranges: &'a [std::ops::Range<usize>],
}

pub(crate) struct InklingPromptBridge<'a> {
    pub attention: &'a crate::gpu::InklingPromptAttention,
    pub residual: Option<&'a [f32]>,
    pub blocks: Vec<Arc<Vec<f32>>>,
    pub query: &'a [f32],
    pub gain: &'a [f32],
    pub weights: &'a [f32],
    pub history: &'a VecDeque<Arc<[f32]>>,
    pub tail: Option<InklingPromptTail<'a>>,
    pub epsilon: f32,
    pub layer: (u64, usize),
}

#[derive(Default)]
pub(super) struct Cache {
    kernels: OnceLock<Option<[ComputePipeline; 4]>>,
    weights: HashMap<(u64, usize), Buffer>,
    tail_weights: HashMap<(u64, usize), Buffer>,
    scratch: Option<Scratch>,
}

struct Scratch {
    meta: Buffer,
    prior: Buffer,
    blocks: Buffer,
    residual: Buffer,
    scores: Buffer,
    block_stride: u64,
    owners: Vec<Weak<Vec<f32>>>,
}

pub(super) struct Prepared {
    kernels: [ComputePipeline; 4],
    meta: Buffer,
    prior: Buffer,
    weights: Buffer,
    blocks: Buffer,
    pub residual: Buffer,
    scores: Buffer,
    tail_weights: Option<Buffer>,
    rows: u32,
    ranks: u32,
    pub upload_bytes: u64,
}

fn allocate(device: &Device, create: impl FnOnce() -> Buffer) -> Option<Buffer> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let buffer = create();
    pollster::block_on(scope.pop()).is_none().then_some(buffer)
}

fn storage(device: &Device, label: &str, size: u64, extra: BufferUsages) -> Option<Buffer> {
    allocate(device, || {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(4),
            usage: BufferUsages::STORAGE | extra,
            mapped_at_creation: false,
        })
    })
}

fn bridge_pipelines(device: &Device) -> Option<[ComputePipeline; 4]> {
    optional_pipeline(device, "Inkling prompt residual bridge", || {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Inkling prompt residual bridge"),
            source: wgpu::ShaderSource::Wgsl(
                concat!(
                    include_str!("../inkling_attention/precise_math.wgsl"),
                    include_str!("../inkling_host_exp.wgsl"),
                    include_str!("prompt_bridge.wgsl"),
                )
                .into(),
            ),
        });
        ["convolve", "score", "mix", "expert_tail"]
            .map(|entry| pipeline(device, &shader, None, entry, None))
    })
}

impl Cache {
    pub(super) fn bytes(&self) -> u64 {
        self.weights
            .values()
            .chain(self.tail_weights.values())
            .map(Buffer::size)
            .sum::<u64>()
            + self.scratch.as_ref().map_or(0, |s| {
                s.meta.size()
                    + s.prior.size()
                    + s.blocks.size()
                    + s.residual.size()
                    + s.scores.size()
            })
    }

    pub(super) fn prepare(
        &mut self,
        device: &Device,
        queue: &Queue,
        bridge: &InklingPromptBridge<'_>,
        width: usize,
        rows: usize,
    ) -> Option<Prepared> {
        let count = width.checked_mul(rows)?;
        let bytes = u64::try_from(count).ok()?.checked_mul(4)?;
        let block_bytes = bytes.checked_mul(bridge.blocks.len() as u64)?;
        let tail_rows = bridge.tail.as_ref().map_or(0, |t| t.history.len());
        let prior_bytes = ((3usize.checked_add(tail_rows)?)
            .checked_mul(width)?
            .checked_add(bridge.residual.map_or(0, |r| r.len()))?
            as u64)
            .checked_mul(4)?;
        let score_bytes = (rows * (bridge.blocks.len() + 1) * 4) as u64;
        let limit = device.limits();
        if !cfg!(all(
            target_arch = "x86_64",
            target_env = "gnu",
            target_endian = "little"
        )) || !(2..=crate::inkling::MAX_PREFILL_BATCH).contains(&rows)
            || width == 0
            || width > 3072
            || bridge.blocks.len() >= 32
            || !device.features().contains(wgpu::Features::SHADER_F64)
            || limit.max_compute_workgroup_storage_size < 3072 * 4 + 32 * 4 + 4
            || block_bytes.max(prior_bytes).max(score_bytes).max(bytes)
                > u64::from(limit.max_storage_buffer_binding_size).min(limit.max_buffer_size)
            || bridge.attention.bytes() != bytes
            || bridge.query.len() != width
            || bridge.gain.len() != width
            || bridge.weights.len() != 4 * width
            || bridge.residual.is_some_and(|r| r.len() != count)
            || bridge.blocks.iter().any(|v| v.len() != count)
            || bridge.history.len() > 3
            || bridge.history.iter().any(|r| r.len() != width)
            || bridge.tail.as_ref().is_some_and(|tail| {
                tail.weights.len() != 4 * width
                    || tail.history.len() > 3
                    || tail.history.iter().any(|r| r.len() != width)
                    || tail.ranges.is_empty()
                    || tail
                        .ranges
                        .iter()
                        .any(|r| r.is_empty() || r.end > rows || r.len() > 3)
                    || tail
                        .ranges
                        .windows(2)
                        .any(|pair| pair[0].end > pair[1].start)
            })
        {
            return None;
        }

        let kernels = self
            .kernels
            .get_or_init(|| bridge_pipelines(device))
            .as_ref()?
            .clone();

        fn immutable(device: &Device, label: &str, data: &[f32]) -> Option<Buffer> {
            allocate(device, || {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytemuck::cast_slice(data),
                    usage: BufferUsages::STORAGE,
                })
            })
        }
        if let std::collections::hash_map::Entry::Vacant(slot) = self.weights.entry(bridge.layer) {
            let values = [bridge.weights, bridge.query, bridge.gain].concat();
            slot.insert(immutable(
                device,
                "Inkling prompt convolution, query and FFN gain",
                &values,
            )?);
        }
        let weights = self.weights.get(&bridge.layer)?;
        let tail_weights = if let Some(tail) = &bridge.tail {
            if let std::collections::hash_map::Entry::Vacant(slot) =
                self.tail_weights.entry(bridge.layer)
            {
                slot.insert(immutable(
                    device,
                    "Inkling prompt expert convolution weights",
                    tail.weights,
                )?);
            }
            self.tail_weights.get(&bridge.layer).cloned()
        } else {
            None
        };
        let upload = BufferUsages::COPY_DST;
        if self.scratch.is_none() {
            self.scratch = Some(Scratch {
                meta: storage(device, "Inkling prompt bridge parameters", 10 * 4, upload)?,
                prior: storage(
                    device,
                    "Inkling prompt bridge history and residual input",
                    prior_bytes,
                    upload,
                )?,
                blocks: storage(
                    device,
                    "Inkling immutable prompt blocks",
                    block_bytes,
                    upload,
                )?,
                residual: storage(
                    device,
                    "Inkling prompt post-attention residual",
                    bytes,
                    BufferUsages::COPY_SRC,
                )?,
                scores: storage(
                    device,
                    "Inkling prompt residual scores",
                    score_bytes,
                    BufferUsages::empty(),
                )?,
                block_stride: bytes,
                owners: Vec::new(),
            });
        }
        let scratch = self.scratch.as_mut()?;
        if scratch.prior.size() < prior_bytes {
            scratch.prior = storage(
                device,
                "Inkling prompt bridge history and residual input",
                prior_bytes,
                upload,
            )?;
        }
        if scratch.residual.size() < bytes {
            scratch.residual = storage(
                device,
                "Inkling prompt post-attention residual",
                bytes,
                BufferUsages::COPY_SRC,
            )?;
        }
        if scratch.scores.size() < score_bytes {
            scratch.scores = storage(
                device,
                "Inkling prompt residual scores",
                score_bytes,
                BufferUsages::empty(),
            )?;
        }
        if scratch.blocks.size() < block_bytes {
            scratch.blocks = storage(
                device,
                "Inkling immutable prompt blocks",
                block_bytes,
                upload,
            )?;
            scratch.owners.clear();
        }
        if scratch.block_stride != bytes {
            scratch.block_stride = bytes;
            scratch.owners.clear();
        }

        let params = [
            width as u32,
            rows as u32,
            bridge.history.len() as u32,
            bridge.blocks.len() as u32,
            u32::from(bridge.residual.is_some()),
            bridge.epsilon.to_bits(),
            5f32.sqrt().recip().to_bits(),
            (width as f32).sqrt().recip().to_bits(),
            0,
            tail_rows as u32,
        ];
        queue.write_buffer(&scratch.meta, 0, bytemuck::cast_slice(&params));
        let mut upload_bytes = std::mem::size_of_val(&params) as u64;
        if let Some(residual) = bridge.residual {
            queue.write_buffer(
                &scratch.prior,
                (3 * width * 4) as u64,
                bytemuck::cast_slice(residual),
            );
            upload_bytes += bytes;
        }
        for (i, row) in bridge.history.iter().enumerate() {
            queue.write_buffer(
                &scratch.prior,
                (i * width * 4) as u64,
                bytemuck::cast_slice(row),
            );
            upload_bytes += (width * 4) as u64;
        }
        if let Some(tail) = &bridge.tail {
            let offset = 3 * width + bridge.residual.map_or(0, |r| r.len());
            for (i, row) in tail.history.iter().enumerate() {
                queue.write_buffer(
                    &scratch.prior,
                    ((offset + i * width) * 4) as u64,
                    bytemuck::cast_slice(row),
                );
                upload_bytes += (width * 4) as u64;
            }
        }
        // Queue writes and submission are serialized by the backend mutex. Weak
        // identities detect replacement across branches without retaining host data.
        for (i, block) in bridge.blocks.iter().enumerate() {
            let owner = Arc::downgrade(block);
            if scratch
                .owners
                .get(i)
                .is_some_and(|prior| prior.ptr_eq(&owner))
            {
                continue;
            }
            queue.write_buffer(
                &scratch.blocks,
                i as u64 * bytes,
                bytemuck::cast_slice(block),
            );
            upload_bytes += bytes;
            if let Some(slot) = scratch.owners.get_mut(i) {
                *slot = owner;
            } else {
                scratch.owners.push(owner);
            }
        }
        scratch.owners.truncate(bridge.blocks.len());
        Some(Prepared {
            kernels,
            tail_weights,
            meta: scratch.meta.clone(),
            prior: scratch.prior.clone(),
            weights: weights.clone(),
            blocks: scratch.blocks.clone(),
            residual: scratch.residual.clone(),
            scores: scratch.scores.clone(),
            rows: rows as u32,
            ranks: bridge.blocks.len() as u32 + 1,
            upload_bytes,
        })
    }
}

impl Prepared {
    pub(super) fn record(
        &self,
        inner: &Inner,
        pass: &mut wgpu::ComputePass<'_>,
        raw: BindingResource<'_>,
        ffn: &Buffer,
        timer: &mut super::super::inkling_times::Recorder<'_>,
    ) {
        inner.dispatch_resources(
            pass,
            &self.kernels[0],
            [
                (0, raw),
                (1, self.meta.as_entire_binding()),
                (2, self.prior.as_entire_binding()),
                (3, self.weights.as_entire_binding()),
                (5, self.residual.as_entire_binding()),
                (6, ffn.as_entire_binding()),
            ],
            [self.rows, 1, 1],
        );
        timer.mark(pass);
        inner.dispatch_buffers(
            pass,
            &self.kernels[1],
            &[
                (1, &self.meta),
                (3, &self.weights),
                (4, &self.blocks),
                (6, ffn),
                (7, &self.scores),
            ],
            [self.rows, self.ranks, 1],
        );
        timer.mark(pass);
        inner.dispatch_buffers(
            pass,
            &self.kernels[2],
            &[
                (1, &self.meta),
                (3, &self.weights),
                (4, &self.blocks),
                (6, ffn),
                (7, &self.scores),
            ],
            [self.rows, 1, 1],
        );
        timer.mark(pass);
    }

    pub(super) fn record_tail(
        &self,
        inner: &Inner,
        pass: &mut wgpu::ComputePass<'_>,
        experts: &Buffer,
    ) {
        let weights = self.tail_weights.as_ref().expect("prepared prompt tail");
        inner.dispatch_buffers(
            pass,
            &self.kernels[3],
            &[
                (0, experts),
                (1, &self.meta),
                (2, &self.prior),
                (3, weights),
                (5, &self.residual),
            ],
            [self.rows, 1, 1],
        );
    }
}

#[cfg(test)]
#[path = "prompt_bridge_tests.rs"]
mod tests;
