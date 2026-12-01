//! Native Inkling grouped-query attention. CPU f16 rows remain authoritative for
//! prefix copies. Logical layer visits own independent, demand-allocated mirrors.
mod clip;
mod device_kv;
mod full_kv_io;
pub(super) mod prompt_result;
pub(crate) use prompt_result::InklingPromptAttention;
pub(crate) use full_kv_io::{InklingDeviceKvInput, InklingDeviceKvOutput};

use super::{
    device_error, invalid, memory_headroom, optional_pipeline, write_rows, Inner, VulkanBackend,
};
use crate::{gpu::MatrixDescriptor, weight_source::WeightSource};
#[cfg(test)]
use half::f16;
use std::{
    collections::HashMap,
    io,
    num::NonZeroU64,
    ops::Range,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
};

const DIM: usize = 128;
const REL: usize = 16;
const TILE: usize = 64;
const QUERY_TILE: usize = 4;

pub(crate) struct InklingAttention<'a> {
    pub layer: (u64, usize),
    pub heads: usize,
    pub kv_heads: usize,
    pub start: usize,
    pub window: Option<usize>,
    pub log_alpha: f32,
    pub log_floor: f32,
    pub q: &'a [f32],
    pub r: &'a [f32],
    pub sink: &'a [f32],
    pub bias: &'a [f32],
    pub k: crate::inkling::kv::View<'a>,
    pub v: crate::inkling::kv::View<'a>,
}

struct Storage {
    keys: wgpu::Buffer,
    values: wgpu::Buffer,
    owner: Arc<AtomicU64>,
    capacity: usize,
}

impl Storage {
    /// The same absolute token can have different offsets in two sliding rings.
    fn copy_rows_to(
        &self,
        dst: &Self,
        inner: &Inner,
        rows: Range<usize>,
        row_bytes: u64,
    ) -> io::Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let mut encoder = inner
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Grow Inkling KV mirror"),
            });
        let mut pos = rows.start;
        while pos < rows.end {
            let src_row = pos % self.capacity;
            let dst_row = pos % dst.capacity;
            let count = (rows.end - pos)
                .min(self.capacity - src_row)
                .min(dst.capacity - dst_row);
            for (source, target) in [(&self.keys, &dst.keys), (&self.values, &dst.values)] {
                encoder.copy_buffer_to_buffer(
                    source,
                    src_row as u64 * row_bytes,
                    target,
                    dst_row as u64 * row_bytes,
                    count as u64 * row_bytes,
                );
            }
            pos += count;
        }
        inner.submit_checked(Some(encoder))
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        self.owner
            .fetch_sub(self.keys.size() + self.values.size(), Ordering::Relaxed);
    }
}

#[derive(Default)]
pub(crate) struct InklingKv {
    storage: Option<Storage>,
    valid: Range<usize>,
    matrix_floor: u64,
    max_context: usize,
}

impl InklingKv {
    pub(crate) fn new(matrix_floor: u64, max_context: usize) -> Self {
        Self {
            matrix_floor,
            max_context,
            ..Self::default()
        }
    }

    pub(crate) fn capacity_bytes(&self) -> usize {
        self.storage.as_ref().map_or(0, |s| {
            usize::try_from(s.keys.size().saturating_add(s.values.size())).unwrap_or(usize::MAX)
        })
    }

    pub(crate) fn empty_for(&self, max_context: usize) -> Self {
        Self::new(self.matrix_floor, max_context)
    }

    pub(crate) fn release_mirror(&mut self) {
        self.storage = None;
        self.invalidate();
    }

    pub(crate) fn rewind(&mut self, checkpoint: usize) {
        // Rows at or beyond the checkpoint will be regenerated from host history.
        // The ring's absolute lower bound already excludes overwritten positions.
        self.valid.end = self.valid.end.min(checkpoint);
        if self.valid.is_empty() {
            self.invalidate();
        }
    }

    fn invalidate(&mut self) {
        self.valid = 0..0;
    }

    fn allows_mirror(&mut self, budget: Option<u64>) -> bool {
        // The max-system profile reserves room only for the largest matrix.
        if budget.is_some_and(|bytes| bytes <= self.matrix_floor) {
            self.release_mirror();
            return false;
        }
        true
    }

    fn reserve(
        &mut self,
        inner: &Inner,
        first: usize,
        end: usize,
        input: &InklingAttention<'_>,
    ) -> io::Result<bool> {
        let required = end - first;
        // Each query in this batch needs its own causal sliding window. The
        // 128-row floor preserves the existing allocation for short requests.
        let batch_room = (end - input.start).max(crate::inkling::DEFAULT_PREFILL_BATCH);
        let row_bytes = input.kv_heads as u64 * DIM as u64 * 2;
        let budget = inner.stats.weight_budget_bytes;
        if let Some(old) = &self.storage {
            if !Arc::ptr_eq(&old.owner, &inner.kv_bytes)
                || old.keys.size() != old.capacity as u64 * row_bytes
            {
                self.storage = None;
                self.invalidate();
            }
        }
        let old_rows = self.storage.as_ref().map_or(0, |s| s.capacity);
        if old_rows >= required {
            return Ok(true);
        }
        let allocated = inner.kv_bytes.load(Ordering::Relaxed);
        let max_rows_with_live = |resident_kv| {
            let profile_room = budget.map_or(u64::MAX, |bytes| {
                bytes
                    .saturating_sub(self.matrix_floor)
                    .saturating_sub(resident_kv)
            });
            let target_room = inner.memory_target.map_or(u64::MAX, |target| {
                target
                    .saturating_sub(memory_headroom(target))
                    .saturating_sub(inner.stats.weight_bytes.max(self.matrix_floor))
                    .saturating_sub(resident_kv)
            });
            (inner.max_matrix_bytes / row_bytes)
                .min(self.max_context as u64)
                .min(profile_room.min(target_room) / (2 * row_bytes))
                .min(
                    input
                        .window
                        .map_or(u64::MAX, |win| win.saturating_add(batch_room - 1) as u64),
                )
        };
        let mut max_rows = max_rows_with_live(allocated);
        if max_rows < required as u64 && old_rows > 0 {
            // If the old and new mirrors cannot coexist, the canonical host rows can
            // repopulate the replacement without exceeding the selected memory limit.
            max_rows = max_rows_with_live(allocated - old_rows as u64 * row_bytes * 2);
            self.storage = None;
            self.invalidate();
        }
        if max_rows < required as u64 {
            return Ok(false);
        }
        let capacity = required
            .max(128)
            .max(old_rows.saturating_mul(2))
            .min(max_rows as usize);
        let scope = inner
            .device
            .push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let make = |label| {
            inner.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: capacity as u64 * row_bytes,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };
        let keys = make("Inkling f16 keys");
        let values = make("Inkling f16 values");
        if pollster::block_on(scope.pop()).is_some() {
            return Ok(false);
        }
        inner
            .kv_bytes
            .fetch_add(keys.size() + values.size(), Ordering::Relaxed);
        let storage = Storage {
            keys,
            values,
            capacity,
            owner: inner.kv_bytes.clone(),
        };
        let prefix = self.valid.start.max(first)..self.valid.end.min(input.start);
        let valid = if let Some(old) = self.storage.as_ref().filter(|_| !prefix.is_empty()) {
            old.copy_rows_to(&storage, inner, prefix.clone(), row_bytes)?;
            prefix
        } else {
            0..0
        };
        self.storage = Some(storage);
        self.valid = valid;
        Ok(true)
    }

    fn upload(
        &mut self,
        inner: &Inner,
        input: &InklingAttention<'_>,
        first: usize,
        end: usize,
    ) -> io::Result<u64> {
        let storage = self.storage.as_ref().expect("reserved Inkling KV");
        let stride = input.kv_heads * DIM;
        let covered = self.valid.start <= first && self.valid.end >= first;
        let mut uploaded = 0;
        for range in missing_rows(first..end, &self.valid, input.start) {
            uploaded += range.len();
            let mut pos = range.start;
            while pos < range.end {
                let at = pos % storage.capacity;
                let count = (range.end - pos)
                    .min(storage.capacity - at)
                    .min(input.k.contiguous(pos * stride) / stride);
                let offset = (at * stride * 2) as u64;
                let elements = pos * stride..(pos + count) * stride;
                for (buffer, rows) in [(&storage.keys, input.k), (&storage.values, input.v)] {
                    let bytes = NonZeroU64::new((count * stride * 2) as u64).unwrap();
                    let mut upload = inner
                        .queue
                        .write_buffer_with(buffer, offset, bytes)
                        .ok_or_else(|| device_error("Inkling KV staging allocation failed"))?;
                    let (halves, _) = upload.slice(..).into_chunks::<2>();
                    for (dest, value) in halves.into_iter().zip(&rows[elements.clone()]) {
                        dest.write(value.to_le_bytes());
                    }
                }
                pos += count;
            }
        }
        let earliest = if covered { self.valid.start } else { first };
        self.valid = earliest.max(end.saturating_sub(storage.capacity))..end;
        Ok((uploaded * stride * 4) as u64)
    }
}

// A rewind on a wrapped ring can have missing rows on both sides of the
// still-valid interval. Never reuse current-batch rows from an earlier forward.
fn missing_rows(requested: Range<usize>, valid: &Range<usize>, start: usize) -> [Range<usize>; 2] {
    let lo = requested.start.max(valid.start);
    let hi = requested.end.min(valid.end).min(start);
    if lo < hi {
        [requested.start..lo, hi..requested.end]
    } else {
        [requested, 0..0]
    }
}

pub(super) struct Program {
    prompt_outputs: Arc<prompt_result::OutputPool>,
    decode: wgpu::ComputePipeline,
    sliding: OnceLock<Option<wgpu::ComputePipeline>>,
    prefill: wgpu::ComputePipeline,
    wide: OnceLock<Option<wgpu::ComputePipeline>>,
    prefill_preload: OnceLock<Option<wgpu::ComputePipeline>>,
    reduce: wgpu::ComputePipeline,
    module: wgpu::ShaderModule,
    reduce_wave: OnceLock<Option<wgpu::ComputePipeline>>,
    reduce16: OnceLock<Option<wgpu::ComputePipeline>>,
    parameters: wgpu::Buffer,
    clip: OnceLock<Option<clip::Clip>>,
    kv_program: OnceLock<Option<device_kv::DeviceKv>>,
    // Physical layers share a learned bias across all logical visits and sessions.
    bias: HashMap<(u64, usize), wgpu::Buffer>,
}

impl Program {
    fn pipeline(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        entry: &'static str,
        constants: &[(&str, f64)],
    ) -> wgpu::ComputePipeline {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants,
                zero_initialize_workgroup_memory: false,
            },
            cache: None,
        })
    }

    fn cooperative_reduce(&self, device: &wgpu::Device, shards: usize) -> Option<&wgpu::ComputePipeline> {
        let cache = if shards == 16 { &self.reduce16 } else { &self.reduce_wave };
        cache.get_or_init(|| optional_pipeline(device, "Inkling cooperative reduction", || {
            Self::pipeline(device, &self.module, "combine_wave", &[("SIXTEEN_SHARDS", f64::from(shards == 16))])
        })).as_ref()
    }

    fn prefill_preload(&self, device: &wgpu::Device) -> &wgpu::ComputePipeline {
        self.prefill_preload.get_or_init(|| optional_pipeline(device, "Inkling prefill value preload", || {
            Self::pipeline(device, &self.module, "attend", &[("GROUP_TOKENS", 1.), ("PRELOAD_VALUES", 1.)])
        })).as_ref().unwrap_or(&self.prefill)
    }

    fn wide_prefill(&self, device: &wgpu::Device) -> Option<&wgpu::ComputePipeline> {
        self.wide.get_or_init(|| optional_pipeline(device, "Inkling eight-query global prefill", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Inkling eight-query global prefill"),
                source: wgpu::ShaderSource::Wgsl(concat!(
                    include_str!("inkling_attention/parameters.wgsl"),
                    include_str!("inkling_attention.wgsl"),
                    include_str!("inkling_attention/eight.wgsl")
                ).into()),
            });
            Self::pipeline(device, &module, "attend_eight", &[])
        })).as_ref()
    }

    fn sliding_decode(&self, device: &wgpu::Device) -> Option<&wgpu::ComputePipeline> {
        self.sliding.get_or_init(|| optional_pipeline(device, "Inkling sliding decode", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Inkling sliding decode"),
                source: wgpu::ShaderSource::Wgsl(concat!(
                    include_str!("inkling_attention/parameters.wgsl"),
                    include_str!("inkling_attention/sliding.wgsl")
                ).into()),
            });
            Self::pipeline(device, &module, "attend_sliding", &[])
        })).as_ref()
    }

    fn new(device: &wgpu::Device) -> Option<Self> {
        optional_pipeline(device, "Inkling attention", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Inkling hybrid attention"),
                source: wgpu::ShaderSource::Wgsl(concat!(include_str!("inkling_attention/parameters.wgsl"), include_str!("inkling_attention.wgsl")).into()),
            });
            Self {
                prompt_outputs: Default::default(),
                sliding: Default::default(),
                decode: Self::pipeline(device, &module, "attend", &[("GROUP_TOKENS", 0.)]),
                wide: Default::default(),
                prefill_preload: Default::default(),
                prefill: Self::pipeline(device, &module, "attend", &[("GROUP_TOKENS", 1.)]),
                reduce16: Default::default(),
                reduce_wave: Default::default(),
                reduce: Self::pipeline(device, &module, "combine", &[]),
                module,
                parameters: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("Inkling attention parameters"),
                    size: 64,
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                clip: Default::default(),
                kv_program: Default::default(),
                bias: HashMap::new(),
            }
        })
    }

    pub(super) fn bytes(&self) -> u64 {
        self.kv_program
            .get()
            .and_then(Option::as_ref)
            .map_or(0, device_kv::DeviceKv::bytes)
            + self
                .clip
                .get()
                .and_then(Option::as_ref)
                .map_or(0, clip::Clip::bytes)
            + self.prompt_outputs.bytes()
            + self.parameters.size()
            + self.bias.values().map(wgpu::Buffer::size).sum::<u64>()
    }
}

pub(crate) struct InklingQueryProjections<'a> {
    pub matrices: [MatrixDescriptor; 4],
    pub source: &'a [f32],
    pub batch: usize,
    pub query_gain: &'a [f32],
    pub relative_gain: &'a [f32],
    pub limits: [f32; 2],
}

struct OutputProjection<'a> {
    matrix: MatrixDescriptor,
    weights: Arc<dyn WeightSource>,
    values: &'a mut Vec<f32>,
}

impl VulkanBackend {
    pub(crate) fn inkling_attention(
        &self,
        cache: &mut InklingKv,
        input: &InklingAttention<'_>,
        gate: &mut [f32],
    ) -> io::Result<bool> {
        self.execute_inkling_attention(cache, input, gate, None, None, None, None, None, None)
    }

    pub(crate) fn inkling_attention_projected(
        &self,
        cache: &mut InklingKv,
        input: &InklingAttention<'_>,
        gate: &mut [f32],
        matrix: MatrixDescriptor,
        weights: &Arc<impl WeightSource + 'static>,
        values: &mut Vec<f32>,
    ) -> io::Result<bool> {
        self.execute_inkling_attention(
            cache,
            input,
            gate,
            Some(OutputProjection {
                matrix,
                weights: weights.clone(),
                values,
            }),
            None,
            None,
            None, None, None,
        )
    }

    pub(crate) fn inkling_attention_resident(
        &self,
        cache: &mut InklingKv,
        input: &InklingAttention<'_>,
        query: &InklingQueryProjections<'_>,
        matrix: MatrixDescriptor,
        weights: &Arc<impl WeightSource + 'static>,
        values: &mut Vec<f32>,
    ) -> io::Result<bool> {
        self.execute_inkling_attention(
            cache,
            input,
            &mut [],
            Some(OutputProjection {
                matrix,
                weights: weights.clone(),
                values,
            }),
            Some(query),
            None,
            None, None, None,
        )
    }

    pub(crate) fn inkling_attention_full(
        &self, cache: &mut InklingKv, input: &InklingAttention<'_>, query: &InklingQueryProjections<'_>,
        kv: &InklingDeviceKvInput<'_>, matrix: MatrixDescriptor, weights: &Arc<impl WeightSource + 'static>,
        values: &mut Vec<f32>, host: &mut InklingDeviceKvOutput, handoff: Option<&crate::gpu::InklingMix<'_>>,
    ) -> io::Result<bool> {
        self.execute_inkling_attention(
            cache, input, &mut [],
            Some(OutputProjection { matrix, weights: weights.clone(), values }),
            Some(query), Some((kv, host)), handoff, None, None,
        )
    }

    pub(crate) fn inkling_attention_full_from_feedback(
        &self, cache: &mut InklingKv, input: &InklingAttention<'_>, query: &InklingQueryProjections<'_>,
        kv: &InklingDeviceKvInput<'_>, matrix: MatrixDescriptor, weights: &Arc<impl WeightSource + 'static>,
        values: &mut Vec<f32>, host: &mut InklingDeviceKvOutput, feedback: &crate::gpu::InklingPromptFeedback,
    ) -> io::Result<bool> {
        if feedback.planes() != 3 { return Ok(false); }
        self.execute_inkling_attention(
            cache, input, &mut [],
            Some(OutputProjection { matrix, weights: weights.clone(), values }),
            Some(query), Some((kv, host)), None, None, Some((feedback.buffer(), feedback.plane_bytes())),
        )
    }

    pub(crate) fn inkling_attention_prefill_deferred(
        &self, cache: &mut InklingKv, input: &InklingAttention<'_>, query: &InklingQueryProjections<'_>,
        kv: &InklingDeviceKvInput<'_>, matrix: MatrixDescriptor, weights: &Arc<impl WeightSource + 'static>,
    ) -> io::Result<Option<InklingPromptAttention>> {
        if query.batch < 2 { return Ok(None); }
        let mut pending = None;
        self.execute_inkling_attention(
            cache, input, &mut [],
            Some(OutputProjection { matrix, weights: weights.clone(), values: &mut Vec::new() }),
            Some(query), Some((kv, &mut InklingDeviceKvOutput::default())), None, Some(&mut pending), None,
        )?;
        Ok(pending)
    }

    fn execute_inkling_attention(
        &self,
        cache: &mut InklingKv,
        input: &InklingAttention<'_>,
        gate: &mut [f32],
        mut projection: Option<OutputProjection<'_>>,
        query: Option<&InklingQueryProjections<'_>>,
        full: Option<(&InklingDeviceKvInput<'_>, &mut InklingDeviceKvOutput)>,
        handoff: Option<&crate::gpu::InklingMix<'_>>,
        deferred: Option<&mut Option<InklingPromptAttention>>,
        feedback: Option<(&wgpu::Buffer, u64)>,
    ) -> io::Result<bool> {
        let mut guard = self.lock()?;
        let inner = &mut *guard;
        let (heads, kv_heads) = (input.heads, input.kv_heads);
        if !inner.subgroup_matvec || heads == 0 || kv_heads == 0 || heads % kv_heads != 0 {
            return Ok(false);
        }
        let batch = query.map_or_else(|| input.sink.len() / heads, |q| q.batch);
        let rows = batch * heads;
        let gate_len = rows * DIM;
        if let Some((buffer, plane)) = feedback {
            if batch < 2 || plane == 0 || !plane.is_multiple_of(inner.storage_alignment)
                || plane.checked_mul(3).is_none_or(|total| total > buffer.size())
                || plane > inner.max_matrix_bytes {
                return Ok(false);
            }
        }
        let feedback_elements = feedback.map(|(_, plane)| (plane / 4) as usize);
        if let Some(q) = query {
            // Constrained placement and nonresident matrices use the existing path.
            if inner.weight_budget().is_some()
                || !q.matrices.iter().all(|m| inner.matrices.contains_key(m))
                || !q
                    .matrices
                    .iter()
                    .zip([heads * DIM, heads * REL, heads, heads * DIM])
                    .all(|(m, h)| {
                        m.height == h && m.width.checked_mul(batch) == Some(feedback_elements.unwrap_or(q.source.len()))
                    })
            {
                return Ok(false);
            }
        } else if rows != input.sink.len()
            || gate_len != gate.len()
            || input.q.len() != gate_len
            || input.r.len() != rows * REL
        {
            return Err(invalid("invalid Inkling attention inputs"));
        }
        let end = input
            .start
            .checked_add(batch)
            .ok_or_else(|| invalid("Inkling position overflow"))?;
        let stride = kv_heads
            .checked_mul(DIM)
            .ok_or_else(|| invalid("Inkling KV width overflow"))?;
        let device_kv = full.as_ref().map(|(args, _)| *args);
        let host_end = if device_kv.is_some() {
            input.start
        } else {
            end
        };
        if !(1..=crate::inkling::MAX_PREFILL_BATCH).contains(&batch)
            || host_end.checked_mul(stride) != Some(input.k.len())
            || input.k.len() != input.v.len()
            || input.bias.is_empty()
            || input.bias.len() % REL != 0
            || input.window == Some(0)
        {
            return Err(invalid("invalid Inkling attention rows"));
        }
        let first = input
            .window
            .map_or(0, |window| (input.start + 1).saturating_sub(window));
        let keys = end - first;
        let prefill = batch >= QUERY_TILE;
        let groups_y = if prefill {
            heads
        } else {
            kv_heads * (heads / kv_heads).div_ceil(QUERY_TILE)
        };
        let groups_z = if prefill {
            batch.div_ceil(QUERY_TILE)
        } else {
            batch
        };
        // Most prefill parallelism comes from query rows. Limit partial KV reductions
        // to bound scratch independently of the length of a long global context.
        let max_shards = if prefill { 8 } else { 128 };
        let span = keys.div_ceil(max_shards).div_ceil(TILE) * TILE;
        let shards = keys.div_ceil(span);
        let Some(full_kv_io::ProjectionPlan {
            input_bytes,
            ranges,
            source_ranges,
            source_bytes,
            jobs,
            kv_layout,
        }) = full_kv_io::ProjectionPlan::new(inner, batch, input.start, heads, kv_heads, query, device_kv, feedback_elements)?
        else {
            return Ok(false);
        };
        let gated_bytes = (gate_len * 4) as u64;
        let output_bytes = if let Some(out) = &projection {
            if out.matrix.width != heads * DIM {
                return Err(invalid("invalid Inkling output projection shape"));
            }
            inner.activation_bytes(out.matrix.height, batch)?
        } else {
            gated_bytes
        };
        let scratch = if shards == 1 {
            4
        } else {
            (rows * shards * (DIM + 2) * 4) as u64
        };
        let mix_start = inner.inkling_times.as_ref().and_then(|_| handoff.map(|_| std::time::Instant::now()));
        let mix = if let Some(handoff) = handoff {
            if batch != 1 || full.is_none() || source_ranges.len() != 1 { return Ok(false); }
            let Some(prepared) = handoff.prepare(inner)? else { return Ok(false); };
            Some(prepared)
        } else { None };
        let mix_prepare_us = mix_start.map(|start| start.elapsed().as_secs_f64() * 1e6);
        let handoff_bytes = handoff.map_or(0, |h| h.prior.bytes());
        let output_read_bytes = if deferred.is_some() {
            let args = device_kv.expect("deferred full attention");
            let tail_rows: usize = args.tails.iter().map(|r| r.len()).sum();
            tail_rows as u64 * (output_bytes / batch as u64)
        } else { output_bytes };
        let readback_bytes = output_read_bytes + handoff_bytes
            + kv_layout
                .as_ref()
                .map_or(0, full_kv_io::KvLayout::extra_bytes);
        let scratch = scratch.max(
            kv_layout
                .as_ref()
                .map_or(0, |layout| 2 * layout.plane_bytes),
        );
        let desk = inner.max_matrix_bytes.min(u64::from(u32::MAX));
        if [
            input_bytes,
            output_bytes,
            scratch,
            readback_bytes,
            source_bytes,
            (input.bias.len() * 4) as u64,
        ]
        .into_iter()
        .any(|n| n > desk)
            || end > u32::MAX as usize
            || rows > inner.max_workgroups as usize
            || groups_y > inner.max_workgroups as usize
            || groups_z > inner.max_workgroups as usize
        {
            return Ok(false);
        }
        if !cache.allows_mirror(inner.stats.weight_budget_bytes) {
            return Ok(false);
        }
        let device = inner.device.clone();
        if inner
            .inkling_attention
            .get_or_init(|| Program::new(&device))
            .is_none()
        {
            return Ok(false);
        }
        if query.is_some()
            && inner
                .inkling_attention
                .get()
                .unwrap()
                .as_ref()
                .unwrap()
                .clip
                .get_or_init(|| clip::Clip::new(&device))
                .is_none()
        {
            return Ok(false);
        }
        if device_kv.is_some()
            && inner
                .inkling_attention
                .get()
                .unwrap()
                .as_ref()
                .unwrap()
                .kv_program
                .get_or_init(|| device_kv::DeviceKv::new(&device))
                .is_none()
        {
            return Ok(false);
        }
        // A request-local buffer prevents another session's workspace reuse from
        // overwriting raw O between the attention and expert submissions.
        let owned_projection = if deferred.is_some() {
            let pool = &inner.inkling_attention.get().unwrap().as_ref().unwrap().prompt_outputs;
            let Some(output) = pool.acquire(&device, output_bytes) else { return Ok(false); };
            Some(output)
        } else { None };
        // A rejected optional program always takes the CPU path. Allocate KV
        // only after this device has a working attention program.
        if !cache.reserve(&inner, first, end, input)? {
            return Ok(false);
        }
        if let Some(out) = projection.as_mut().filter(|_| deferred.is_none()) {
            let elements = output_bytes as usize / 4;
            out.values
                .try_reserve(elements.saturating_sub(out.values.len()))
                .map_err(io::Error::other)?;
            out.values.resize(elements, 0.);
        }
        let mut upload = cache.upload(inner, input, first, host_end)?;
        let kv = cache.storage.as_ref().unwrap();
        let needs_bias = !inner
            .inkling_attention
            .get()
            .unwrap()
            .as_ref()
            .unwrap()
            .bias
            .contains_key(&input.layer);
        if needs_bias {
            let bytes = (input.bias.len() * 4) as u64;
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Inkling learned relative bias"),
                size: bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            write_rows(&inner.queue, &buffer, bytes, input.bias.iter().copied())?;
            upload += bytes;
            inner
                .inkling_attention
                .get_mut()
                .unwrap()
                .as_mut()
                .unwrap()
                .bias
                .insert(input.layer, buffer);
        }
        let projected = if let Some(out) = &projection {
            let dispatch = inner.dispatch(super::Projection::dense(out.matrix), batch)?;
            inner.upload(out.matrix, &out.weights, |_| false)?;
            Some((out.matrix, dispatch))
        } else {
            None
        };
        let gated_scratch = if projected.is_some() { gated_bytes } else { 0 };
        let mut query_dispatches = Vec::new();
        if query.is_some() {
            let mut uniforms = Vec::new();
            for &(m, _) in &jobs {
                query_dispatches.push(super::full::BoundProjection::prepare(
                    inner,
                    &mut uniforms,
                    super::Projection::dense(m),
                    batch,
                )?);
            }
            inner.reserve_grouped_uniforms(uniforms.len() as u64);
            inner
                .queue
                .write_buffer(inner.grouped_parameters.as_ref().unwrap(), 0, &uniforms);
        }
        inner.workspace(
            input_bytes,
            output_bytes.max(source_bytes),
            if deferred.is_some() { 4 } else { readback_bytes },
            [scratch, gated_scratch],
        );
        let joined_capacity = deferred.as_ref().and_then(|_| {
            prompt_result::joined_capacity(readback_bytes, output_bytes, inner.device.limits().max_buffer_size)
        });
        let detached = if deferred.is_some() || (batch == 1 && full.is_some() && self.inkling_decoders_overlap() && inner.inkling_times.is_none()) {
            Some(inner.detached_readbacks.acquire(&inner.device, joined_capacity.unwrap_or(readback_bytes)))
        } else { None };
        let program = inner.inkling_attention.get().unwrap().as_ref().unwrap();
        let io = inner.workspace.as_ref().unwrap();
        let destination = detached.as_ref().map_or(&io.readback, |d| &d.buffer);
        let fields = [
            input.start as u32,
            batch as u32,
            heads as u32,
            kv_heads as u32,
            input.window.unwrap_or(0).min(u32::MAX as usize) as u32,
            (input.bias.len() / REL) as u32,
            kv.capacity as u32,
            shards as u32,
            span as u32,
            first as u32,
            u32::from(end > kv.capacity),
            (ranges[3].start / 4) as u32,
            input.log_alpha.to_bits(),
            input.log_floor.to_bits(),
            (ranges[1].start / 4) as u32,
            (ranges[2].start / 4) as u32,
        ];
        let mut uniform = [0u8; 64];
        for (dst, value) in uniform.chunks_exact_mut(4).zip(fields) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
        inner.queue.write_buffer(&program.parameters, 0, &uniform);
        if mix.is_some() {
            // The resident producer writes the projection source below.
        } else if query.is_some() {
            for (source, range) in &source_ranges {
                inner
                    .queue
                    .write_buffer(&io.output, range.start, bytemuck::cast_slice(source));
            }
        } else {
            write_rows(
                &inner.queue,
                &io.input,
                input_bytes,
                [input.q, input.r, input.sink, gate]
                    .into_iter()
                    .flatten()
                    .copied(),
            )?;
        }
        let partial = io.scratch[0].as_ref().unwrap();
        let gated = if projected.is_some() {
            io.scratch[1].as_ref().unwrap()
        } else {
            &io.output
        };
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Inkling hybrid attention"),
        });
        let mut timer =
            super::inkling_times::Recorder::new(inner.inkling_times.as_ref(), jobs.len() + 4 + usize::from(mix.is_some()));
        if let Some(q) = query {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            if let (Some(mix), Some(handoff)) = (&mix, handoff) {
                timer.mark(&mut pass);
                mix.record(inner, &mut pass, handoff.prior, &io.output, &source_ranges[0].1);
            }
            timer.mark(&mut pass);
            for ((p, range), (_, index)) in query_dispatches.iter().zip(&ranges).zip(&jobs) {
                let source = if let Some((buffer, size)) = feedback {
                    super::buffer_range(buffer, *index as u64 * size, size)
                } else {
                    let range = &source_ranges[*index].1;
                    super::buffer_range(&io.output, range.start, range.end - range.start)
                };
                inner.dispatch_resources(
                    &mut pass,
                    &p.dispatch.pipeline,
                    [
                        (0, inner.matrices[&p.matrix].binding()),
                        (1, source),
                        (
                            2,
                            super::buffer_range(&io.input, range.start, range.end - range.start),
                        ),
                        (3, p.parameters(inner.grouped_parameters.as_ref().unwrap())),
                    ],
                    p.dispatch.groups,
                );
                timer.mark(&mut pass);
            }
            drop(pass);
            let clip = inner
                .inkling_attention
                .get_mut()
                .unwrap()
                .as_mut()
                .unwrap()
                .clip
                .get_mut()
                .unwrap()
                .as_mut()
                .unwrap();
            clip.encode(
                &device,
                &inner.queue,
                &mut encoder,
                &io.input,
                input.layer,
                heads,
                batch,
                q.query_gain,
                q.relative_gain,
                q.limits[0],
                q.limits[1],
            )?;
        }
        if let (Some(args), Some(layout)) = (device_kv, kv_layout.as_ref()) {
            let kv_program = inner
                .inkling_attention
                .get_mut()
                .unwrap()
                .as_mut()
                .unwrap()
                .kv_program
                .get_mut()
                .unwrap()
                .as_mut()
                .unwrap();
            let history = args
                .history
                .map(|h| h.iter().map(|r| r.as_ref()).collect::<Vec<_>>());
            let offsets = std::array::from_fn(|j| ranges[4 + j].start);
            upload += kv_program.encode(
                &device,
                &inner.queue,
                &mut encoder,
                &io.input,
                offsets,
                partial,
                input.layer,
                kv_heads,
                batch,
                args.weights,
                [&history[0], &history[1]],
                args.dynamic.is_some(),
                args.limit,
                args.epsilon,
            )?;
            layout.stage(
                &mut encoder,
                kv,
                input.start,
                batch,
                partial,
                &io.input,
                [offsets[0], offsets[1]],
                args.tails,
                destination,
                output_read_bytes,
            );
        }
        let program = inner.inkling_attention.get().unwrap().as_ref().unwrap();
        // The fast paths use whole 32- or 64-lane subgroups in each workgroup.
        let full_subgroups = inner.max_subgroup_size <= 64;
        let sliding = if full_subgroups && batch == 1 && input.window == Some(1024) && keys == 1024
            && span == TILE && heads == 24 && kv_heads == 8 && input.bias.len() / REL >= 1024
        {
            program.sliding_decode(&inner.device)
        } else { None };
        let sliding_used = sliding.is_some();
        static WIDE: OnceLock<bool> = OnceLock::new();
        let radv_8060s = (self.info.vendor, self.info.device) == (0x1002, 0x1586)
            && self.info.driver.eq_ignore_ascii_case("radv");
        let wide = if radv_8060s && prefill && shards > 1 && input.start >= 4096 && input.window.is_none()
            && *WIDE.get_or_init(|| std::env::var_os("TULEELK_INKLING_GLOBAL_EIGHT").is_some_and(|v| v == "1")) {
            program.wide_prefill(&inner.device)
        } else { None };
        let groups_z = if wide.is_some() { batch.div_ceil(8) } else { groups_z };
        let core = if let Some(pipeline) = wide { pipeline } else if prefill {
            if radv_8060s {
                program.prefill_preload(&inner.device)
            } else {
                &program.prefill
            }
        } else {
            sliding.unwrap_or(&program.decode)
        };
        let prefill_preloaded = prefill && !std::ptr::eq(core, &program.prefill);
        let cooperative = if full_subgroups && (shards == 16 || (batch == 1 && shards > 16)) {
            program.cooperative_reduce(&inner.device, shards)
        } else { None };
        let cooperative_used = cooperative.is_some();
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            timer.mark(&mut pass);
            let buffers = [
                (0, &io.input),
                (1, &kv.keys),
                (2, &kv.values),
                (3, &program.bias[&input.layer]),
                (4, partial),
                (6, &program.parameters),
                (5, gated),
            ];
            // The specialized core always emits partials. The reducer applies the gate.
            let buffers = if sliding_used || wide.is_some() { &buffers[..6] } else { &buffers[..] };
            inner.dispatch_buffers(&mut pass, core, buffers, [shards as u32, groups_y as u32, groups_z as u32]);
            timer.mark(&mut pass);
            if shards > 1 {
                inner.dispatch_buffers(
                    &mut pass,
                    cooperative.unwrap_or(&program.reduce),
                    &[
                        (0, &io.input),
                        (4, partial),
                        (5, gated),
                        (6, &program.parameters),
                    ],
                    [rows as u32, 1, 1],
                );
                timer.mark(&mut pass);
            }
            if let Some((matrix, dispatch)) = &projected {
                inner
                    .queue
                    .write_buffer(&io.parameters[0], 0, &dispatch.parameters);
                inner.dispatch_resources(
                    &mut pass,
                    &dispatch.pipeline,
                    [
                        (0, inner.matrices[matrix].binding()),
                        (1, gated.as_entire_binding()),
                        (2, owned_projection.as_ref().map_or_else(|| io.output.as_entire_binding(), |out| out.binding())),
                        (3, io.parameters[0].as_entire_binding()),
                    ],
                    dispatch.groups,
                );
                timer.mark(&mut pass);
            }
        }
        if let Some(h) = handoff {
            encoder.copy_buffer_to_buffer(&h.prior.buffer, 0, destination, readback_bytes - handoff_bytes, handoff_bytes);
        }
        timer.resolve(&mut encoder);
        if let Some(out) = &owned_projection {
            let row_bytes = output_bytes / batch as u64;
            let mut offset = 0;
            for range in device_kv.unwrap().tails.iter().filter(|r| !r.is_empty()) {
                let bytes = range.len() as u64 * row_bytes;
                encoder.copy_buffer_to_buffer(out.buffer(), range.start as u64 * row_bytes, destination, offset, bytes);
                offset += bytes;
            }
        } else {
            encoder.copy_buffer_to_buffer(&io.output, 0, destination, 0, output_bytes);
        }
        let valid = full.is_some().then(|| cache.valid.start.max(end.saturating_sub(kv.capacity))..end);
        let output = projection.map_or(gate, |out| out.values.as_mut_slice());
        let consume = |mapped: &[u8]| {
            if let (Some((_, host)), Some(layout)) = (full, kv_layout.as_ref()) {
                host.prior_expert.resize((handoff_bytes / 4) as usize, 0.);
                layout.unpack(mapped, output, host)
            } else {
                super::copy_readback_rows(mapped, &mut [output])
            }
        };
        let map_now = deferred.is_none();
        let owned_read = if let Some(slot) = deferred {
            let submission = super::checked_device_call(&inner.device_failed, "prompt attention queue submit", || {
                inner.queue.submit(Some(encoder.finish()))
            })?;
            *slot = Some(InklingPromptAttention {
                output: owned_projection.unwrap(), checkpoints: detached.unwrap(), submission,
                o_tail_bytes: output_read_bytes, layout: kv_layout.as_ref().unwrap().clone(),
                joined_capacity, joined: Default::default(),
            });
            None
        } else if let Some(buffer) = detached {
            let submission = super::checked_device_call(&inner.device_failed, "attention queue submit", || {
                inner.queue.submit(Some(encoder.finish()))
            })?;
            Some((buffer, submission, consume))
        } else {
            inner.submit_checked(Some(encoder))?;
            inner.with_readback(&io.readback, readback_bytes, consume)?;
            None
        };
        timer.report(inner, &[], || {
            let mut stages = Vec::new();
            if mix.is_some() { stages.push("prior_expert_handoff"); }
            if query.is_some() {
                stages.extend(["attn_q", "attn_rel", "attn_sink_proj", "attn_gate"]);
                if let Some(args) = device_kv {
                    stages.extend(["attn_k", "attn_v"]);
                    if args.dynamic.is_some() {
                        stages.extend(["attn_k_conv_proj", "attn_v_conv_proj"]);
                    }
                    stages.push("clip_kv_and_pass_transitions");
                } else {
                    stages.push("clip_and_pass_transitions");
                }
            }
            stages.push("attention");
            if shards > 1 {
                stages.push("reduce");
            }
            if projected.is_some() {
                stages.push("out");
            }
            serde_json::json!({"op":"attention", "batch":batch, "start":input.start,
                "layer":input.layer, "window":input.window, "keys":keys, "shards":shards,
                "wide_eight":wide.is_some(), "sliding_specialized":sliding_used, "prefill_preloaded":prefill_preloaded,
                "cooperative_reduce":cooperative_used,
                "stages":stages,  "mix_prepare_us":mix_prepare_us})
        })?;
        if query.is_some() {
            inner.stats.inkling_resident_attention_steps += 1;
            inner.stats.dispatches += jobs.len() as u64 + 1 + u64::from(device_kv.is_some()) + u64::from(mix.is_some());
        }
        inner.stats.dispatches += 1 + u64::from(shards > 1) + u64::from(projected.is_some());
        inner.stats.readbacks += u64::from(map_now);
        inner.stats.activation_upload_bytes += if mix.is_some() {
            0
        } else if query.is_some() {
            source_bytes
        } else {
            input_bytes
        };
        inner.stats.activation_upload_bytes += upload + 64;
        inner.stats.activation_readback_bytes += readback_bytes;
        if let Some((buffer, submission, consume)) = owned_read {
            let failed = inner.device_failed.clone();
            drop(guard);
            super::consume_readback(&device, &failed, &buffer.buffer, readback_bytes, Some(submission), consume)?;
            self.lock()?.detached_readbacks.recycle(buffer);
        }
        if let Some(valid) = valid { cache.valid = valid; }
        Ok(true)
    }
}

#[cfg(test)]
mod fallback_tests {
    use super::*;

    impl VulkanBackend {
        // Stand in for the upstream feedback kernel with three known normalized planes.
        pub(crate) fn test_feedback_attention(
            &self, cache: &mut InklingKv, input: &InklingAttention<'_>, query: &InklingQueryProjections<'_>,
            kv: &InklingDeviceKvInput<'_>, matrix: MatrixDescriptor, weights: &Arc<impl WeightSource + 'static>,
            values: &mut Vec<f32>, host: &mut InklingDeviceKvOutput,
        ) -> io::Result<bool> {
            use wgpu::util::DeviceExt;
            let planes = [query.source, kv.sources[0], kv.sources[1]].concat();
            let plane = std::mem::size_of_val(query.source) as u64;
            let buffer = self.lock()?.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("test feedback Q/K/V planes"), contents: bytemuck::cast_slice(&planes),
                usage: wgpu::BufferUsages::STORAGE,
            });
            // Empty host slices guarantee every projection reads from its device plane.
            let q = InklingQueryProjections { source: &[], ..*query };
            let kv = InklingDeviceKvInput { sources: [&[], &[]], ..*kv };
            self.execute_inkling_attention(
                cache, input, &mut [], Some(OutputProjection { matrix, weights: weights.clone(), values }),
                Some(&q), Some((&kv, host)), None, None, Some((&buffer, plane)),
            )
        }
    }

    #[test]
    #[ignore = "requires the Radeon 8060S RADV Vulkan adapter"]
    fn value_preload_compiles_and_falls_back_to_the_original_prefill() {
        let gpu = VulkanBackend::new().unwrap();
        let inner = gpu.lock().unwrap();
        let program = Program::new(&inner.device).unwrap();
        assert_ne!(program.prefill_preload(&inner.device), &program.prefill);
        assert!(program.wide_prefill(&inner.device).is_some());
        let fallback = Program::new(&inner.device).unwrap();
        assert!(fallback.prefill_preload.set(None).is_ok());
        assert!(fallback.wide.set(None).is_ok());
        assert!(fallback.wide_prefill(&inner.device).is_none());
        assert_eq!(fallback.prefill_preload(&inner.device), &fallback.prefill);
    }

    #[test]
    fn rewind_preserves_only_complete_rows_still_in_the_ring() {
        let mut cache = InklingKv::new(0, 4096);
        cache.valid = 200..300;
        cache.rewind(256);
        assert_eq!(cache.valid, 200..256);
        assert_eq!(missing_rows(160..259, &cache.valid, 256), [160..200, 256..259]);
        assert_eq!(missing_rows(217..256, &cache.valid, 256), [217..217, 256..256]);
        cache.rewind(128);
        assert!(cache.valid.is_empty());
        assert_eq!(missing_rows(64..130, &cache.valid, 128), [64..130, 0..0]);
        cache.valid = 0..1024;
        cache.rewind(1010);
        assert_eq!(missing_rows(0..1020, &cache.valid, 1000), [0..0, 1000..1020]);
    }

    #[test]
    fn max_system_budget_invalidates_the_mirror_before_shader_selection() {
        let mut cache = InklingKv::new(16 << 20, 1024);
        cache.valid = 128..512;
        assert!(cache.allows_mirror(Some(32 << 20)));
        assert_eq!(cache.valid, 128..512);
        assert!(!cache.allows_mirror(Some(16 << 20)));
        assert_eq!(cache.valid, 0..0);
    }

    #[test]
    #[ignore = "requires a hardware Vulkan adapter with subgroups"]
    fn unavailable_attention_program_does_not_allocate_device_kv() {
        let gpu = VulkanBackend::new().unwrap();
        {
            let inner = gpu.lock().unwrap();
            assert!(inner.subgroup_matvec);
            assert!(inner.inkling_attention.set(None).is_ok());
        }
        let mut cache = InklingKv::new(16 << 20, 128);
        let keys = [f16::ZERO; DIM];
        let frame = InklingAttention {
            layer: (0, 0),
            heads: 1,
            kv_heads: 1,
            start: 0,
            window: None,
            log_alpha: 0.,
            log_floor: 1.,
            q: &[0.; DIM],
            r: &[0.; REL],
            sink: &[0.],
            bias: &[0.; REL],
            k: crate::inkling::kv::View::Slice(&keys),
            v: crate::inkling::kv::View::Slice(&keys),
        };
        let mut gate = [123.; DIM];
        assert!(!gpu
            .inkling_attention(&mut cache, &frame, &mut gate)
            .unwrap());
        assert_eq!(gpu.stats().unwrap().device_kv_bytes, 0);
        assert!(cache.storage.is_none());
        assert_eq!(gate, [123.; DIM]);
    }

    #[test]
    #[ignore = "requires a hardware Vulkan subgroup adapter"]
    fn declined_fast_pipelines_retain_generic_vulkan_attention() {
        let gpu = VulkanBackend::new().unwrap();
        {
            let inner = gpu.lock().unwrap();
            let program = inner.inkling_attention.get_or_init(|| Program::new(&inner.device))
                .as_ref().unwrap();
            assert!(program.sliding.set(None).is_ok());
            assert!(program.reduce16.set(None).is_ok());
            assert!(program.reduce_wave.set(None).is_ok());
        }
        for (tokens, window) in [(1024, Some(1024)), (4097, None)] {
            let keys = vec![f16::ZERO; tokens * 8 * DIM];
            let values = vec![f16::ONE; keys.len()];
            let frame = InklingAttention {
                layer: (0, 0), heads: 24, kv_heads: 8, start: tokens - 1, window,
                log_alpha: 0.0, log_floor: 1.0, q: &[0.; 24 * DIM], r: &[0.; 24 * REL],
                sink: &[0.; 24], bias: &[0.; 1024 * REL],
                k: crate::inkling::kv::View::Slice(&keys), v: crate::inkling::kv::View::Slice(&values),
            };
            let mut gate = [0.; 24 * DIM];
            let mut cache = InklingKv::new(0, tokens);
            assert!(gpu.inkling_attention(&mut cache, &frame, &mut gate).unwrap());
            let expected = 0.5 * tokens as f32 / (tokens + 1) as f32;
            assert!(gate.iter().all(|x| (x - expected).abs() < 1e-6));
        }
    }
}
