//! A resident GLM graph with bounded Vulkan submissions for long prefill.
mod kernels;
pub(super) mod profile;
pub(super) mod rotary;
use super::{
    buffer_range, device_error, encode_dispatch, invalid, memory_headroom,
    mla::{MlaBindings, MlaGrid, MlaKvFormat, MlaWorkspace, ShortDecode, LONG_DECODE_SHARDS},
    Dispatch, DispatchGroups, DispatchSink, Inner, MlaCache, MlaLayer, MlaStep, Projection, RecordedCommands, RecordedDispatch,
    ResidentMatrix, SubmissionCompletion, VulkanBackend,
};
use crate::{glm::Config, gpu::MatrixDescriptor, weight_source::WeightSource};
use kernels::{Experts, Kernels};
use profile::{AttentionProjectionShape, DecodePlanProfile, Profile, ProfiledPass};
use rotary::{ROTARY_ROWS, RotaryWindow};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    io,
    num::NonZeroU64,
    ops::Range,
    sync::{Arc, Mutex, Weak, atomic::AtomicBool},
    time::{Duration, Instant},
};
use wgpu::{Buffer, BufferUsages as Usage};

const LARGE_PREFILL_PAIRS: usize = 64 * 4096;
const PREFILL_LAYERS_PER_SUBMISSION: usize = 12;
const COMPACT_LOGIT_CAPACITY: usize = 4096;
const COMPACT_LOGIT_BYTES: u64 = ((COMPACT_LOGIT_CAPACITY + 1) * 8) as u64;

pub(super) fn profiling_requested() -> bool {
    std::env::var_os("TULEELK_VULKAN_PROFILE").is_some_and(|value| value == "1")
}

pub(crate) struct FullLayer<'a> {
    pub attention: MlaLayer<'a>,
    pub ffn_gain: &'a [f32],
    pub ffn: FullFfn<'a>,
}

pub(crate) enum FullFfn<'a> {
    Dense([MatrixDescriptor; 3]),
    Routed {
        router: MatrixDescriptor,
        shared: [MatrixDescriptor; 3],
        banks: [MatrixDescriptor; 3],
        bias: &'a [f32],
    },
}

pub(crate) enum FullOutput<'a> {
    None,
    Embedding(&'a mut [f32]),
    Logits(&'a mut [f32], Option<&'a mut [f32]>),
    CompactLogits(&'a mut [f32], f32),
    Greedy(&'a mut u32),
    GreedyQueued { index: usize, feedback: bool },
}

pub(crate) struct FullSession {
    device: wgpu::Device,
    device_failed: Arc<AtomicBool>,
    status: Buffer,
    token: Buffer,
    next_token: Option<u32>,
    latent: Vec<MlaCache>,
    decode_plan: Arc<DecodeCache>,
    pending_submission: Option<SubmissionCompletion>,
    reset_status: bool,
    compact_retry_at: usize,
}

type DecodeCache = Mutex<Option<DecodePlan>>;

struct DecodePlan {
    shards: u32,
    short_decode: ShortDecode,
    operations: Vec<RecordedDispatch>,
}

impl DecodePlan {
    fn matches(&self, grid: &MlaGrid, reuse_shards: bool) -> bool {
        self.short_decode == grid.short_decode
            && if reuse_shards {
                // A single shard writes the context directly. Split attention
                // writes partials and adds a merge dispatch.
                (self.shards > 1) == (grid.shards > 1)
            } else {
                self.shards == grid.shards
            }
    }
}

#[cfg(test)]
mod decode_plan_tests {
    use super::*;

    #[test]
    fn recorded_decode_changes_pipeline_at_the_paired_short_boundary() {
        for (target_tiles, last_per_head) in [(2, 480), (4, 448)] {
            let grid = |keys| MlaGrid::new_with_tiles(1, 20, keys, target_tiles)
                .with_attention_shape(512, 64, 256, true);
            let before = grid(last_per_head);
            let after = grid(last_per_head + 1);
            assert_eq!(before.short_decode, ShortDecode::PerHead);
            assert_eq!(after.short_decode, ShortDecode::Paired);
            let plan = DecodePlan {
                shards: before.shards,
                short_decode: before.short_decode,
                operations: Vec::new(),
            };
            assert!(plan.matches(&before, true));
            assert!(!plan.matches(&after, true));
        }
    }

    #[test]
    fn cached_decode_can_change_the_shard_count_within_the_split_layout() {
        let grid = |keys| MlaGrid::new(1, 20, keys).with_attention_shape(512, 64, 256, true);
        let split = grid(65);
        let plan = DecodePlan {
            shards: split.shards,
            short_decode: split.short_decode,
            operations: Vec::new(),
        };
        let next = grid(129);
        assert_eq!([split.shards, next.shards], [2, 3]);
        assert!(plan.matches(&next, true));
        assert!(!plan.matches(&next, false));
        assert!(!plan.matches(&grid(64), true));
        assert!(!plan.matches(
            &MlaGrid { short_decode: ShortDecode::Disabled, ..next },
            true,
        ));

        let attention = DispatchGroups::CausalAttention([split.rows, split.shards, 1]);
        assert_eq!(attention.resolve(None), [20, 2, 1]);
        assert_eq!(attention.resolve(Some(3)), [20, 3, 1]);
        let merge = DispatchGroups::Fixed([20, 1, 1]);
        assert_eq!(merge.resolve(Some(3)), [20, 1, 1]);
    }
}

impl FullSession {
    pub(crate) fn rewind(&mut self) {
        self.next_token = None;
        self.compact_retry_at = 0;
    }

    pub(crate) fn compact_logits_allowed(&self, position: usize) -> bool {
        position >= self.compact_retry_at
    }

    pub(crate) fn kv_bytes(&self) -> usize {
        self.latent.iter().map(MlaCache::bytes).sum()
    }
}

impl VulkanBackend {
    pub(crate) fn copy_full_prefix(
        &self, source: &FullSession, destination: &mut FullSession, positions: usize, capacity: usize,
    ) -> io::Result<()> {
        self.copy_mla_prefix(&source.latent, &mut destination.latent, positions, capacity)
    }
}

impl Drop for FullSession {
    fn drop(&mut self) {
        if let Some(pending) = self.pending_submission.take() {
            // Cancelled outputless prefill can still be using these buffers.
            // Retire it before dropping their charge to the memory target.
            let _ = pending.wait(&self.device, &self.device_failed);
        }
    }
}

enum ResidentFfn {
    Dense([MatrixDescriptor; 3]),
    Routed {
        router: MatrixDescriptor,
        bias: Buffer,
        gate: Experts,
        down: Experts,
    },
}

struct Layer {
    projections: [Projection; 6],
    gains: Buffer,
    ffn: ResidentFfn,
}

pub(super) fn buffer(inner: &Inner, label: &str, size: u64, usage: Usage) -> io::Result<Buffer> {
    let allocation_scope = inner.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
    let buffer = inner.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    });
    if let Some(error) = pollster::block_on(allocation_scope.pop()) {
        return Err(device_error(format!("failed to allocate {label}: {error}")));
    }
    Ok(buffer)
}

pub(super) fn write_words(queue: &wgpu::Queue, buf: &Buffer, offset: u64, words: &[u32]) -> io::Result<()> {
    let size =
        NonZeroU64::new(words.len() as u64 * 4).ok_or_else(|| invalid("empty GLM upload"))?;
    let mut view = queue
        .write_buffer_with(buf, offset, size)
        .ok_or_else(|| device_error("could not stage GLM graph inputs"))?;
    let (slots, _) = view.slice(..).into_chunks::<4>();
    for (dst, word) in slots.into_iter().zip(words) {
        dst.write(word.to_le_bytes());
    }
    Ok(())
}

pub(super) fn data_buffer(inner: &Inner, label: &str, data: &[u8], usage: Usage) -> io::Result<Buffer> {
    let size = data.len().div_ceil(4) as u64 * 4;
    let output = buffer(inner, label, size, usage | Usage::COPY_DST)?;
    let mut staging = inner
        .queue
        .write_buffer_with(&output, 0, NonZeroU64::new(size).unwrap())
        .ok_or_else(|| device_error(format!("could not stage {label}")))?;
    staging.slice(..data.len()).copy_from_slice(data);
    staging.slice(data.len()..).fill(0);
    drop(staging);
    Ok(output)
}

fn upload_weights(
    inner: &Inner,
    matrices: &[MatrixDescriptor],
    weights: &dyn WeightSource,
    shared: &HashSet<MatrixDescriptor>,
) -> io::Result<HashMap<MatrixDescriptor, ResidentMatrix>> {
    // Bound upload staging even when each GGUF expert bank is large.
    const STAGING_LIMIT: u64 = 256 << 20;
    let mut in_flight = 0;
    let flush = || {
        inner.submit_checked(None)?;
        inner.wait_for_queue()
    };
    let result = (|| {
        let mut resident = HashMap::new();
        // wgpu exposes write-only GPU mappings. Stream the file through one
        // bounded host allocation that can be reused for every weight bank.
        let mut staging = Vec::new();
        for &matrix in matrices {
            let row_bytes = matrix.encoded_row_bytes()?;
            let bytes = row_bytes
                .checked_mul(matrix.height)
                .ok_or_else(|| invalid("GLM weight bank size overflow"))?;
            let host_visible = shared.contains(&matrix);
            if !host_visible && in_flight + bytes as u64 > STAGING_LIMIT && in_flight != 0 {
                flush()?;
                in_flight = 0;
            }
            let size = bytes.div_ceil(4) as u64 * 4;
            let mut load = |target: wgpu::WriteOnly<'_, [u8]>| super::host_weights::fill_from_weights(
                weights, matrix.offset, bytes, &mut staging, target);
            let buffer = if host_visible {
                super::host_weights::buffer(&inner.device, bytes, load)?
            } else {
                in_flight += bytes as u64;
                let buffer = buffer(inner, "GLM device-resident quantized weights", size,
                    Usage::STORAGE | Usage::COPY_DST)?;
                let mut mapped = inner.queue.write_buffer_with(&buffer, 0,
                    NonZeroU64::new(size).expect("nonempty weight bank"))
                    .ok_or_else(|| device_error("could not stage GLM device-resident weights"))?;
                load(mapped.slice(..))?;
                drop(mapped);
                buffer
            };
            resident.insert(
                matrix,
                ResidentMatrix {
                    plane_offset: None,
                    buffer,
                    row_bytes,
                    bytes: bytes as u64,
                    last_use: 0,
                    host_visible,
                },
            );
        }
        Ok(resident)
    })();
    let finished = flush();
    result.and_then(|resident| finished.map(|()| resident))
}

pub(super) fn f32_bytes(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
    values.into_iter().flat_map(f32::to_le_bytes).collect()
}

pub(super) struct BoundProjection {
    pub(super) matrix: MatrixDescriptor,
    pub(super) dispatch: Dispatch,
    uniform: u64,
}

impl BoundProjection {
    pub(super) fn prepare(
        inner: &Inner,
        uniforms: &mut Vec<u8>,
        projection: Projection,
        batch: usize,
    ) -> io::Result<Self> {
        let dispatch = inner.dispatch(projection, batch)?;
        let offset =
            (uniforms.len() as u64).div_ceil(inner.uniform_alignment) * inner.uniform_alignment;
        uniforms.resize(offset as usize, 0);
        uniforms.extend(dispatch.parameters);
        Ok(Self { matrix: projection.matrix, dispatch, uniform: offset })
    }

    pub(super) fn parameters<'a>(&self, uniforms: &'a Buffer) -> wgpu::BindingResource<'a> {
        buffer_range(uniforms, self.uniform, 32)
    }

    fn encode(
        &self,
        inner: &Inner,
        pass: &mut impl DispatchSink,
        plan: &BatchPlan,
        input: &Buffer,
        output: &Buffer,
    ) {
        self.encode_with_uniforms(inner, pass, &plan.uniforms, input, output);
    }

    pub(super) fn encode_with_uniforms(
        &self,
        inner: &Inner,
        pass: &mut impl DispatchSink,
        uniforms: &Buffer,
        input: &Buffer,
        output: &Buffer,
    ) {
        inner.dispatch_resources(
            pass,
            &self.dispatch.pipeline,
            [
                (0, inner.matrices[&self.matrix].binding()),
                (1, input.as_entire_binding()),
                (2, output.as_entire_binding()),
                (3, self.parameters(uniforms)),
            ],
            self.dispatch.groups,
        );
    }
}

struct LayerPlan {
    attention: Vec<BoundProjection>,
    ffn: Vec<BoundProjection>,
}

struct BatchPlan {
    batch: usize,
    layers: Vec<LayerPlan>,
    uniforms: Buffer,
    shape: Buffer,
    embed: BoundProjection,
    output: BoundProjection,
    attention_shapes: Option<Vec<[AttentionProjectionShape; 6]>>,
}

impl BatchPlan {
    fn new(inner: &Inner, graph: &FullGraph, batch: usize) -> io::Result<Self> {
        let mut uniforms = Vec::new();
        let mut prepare = |projection, batch| {
            BoundProjection::prepare(inner, &mut uniforms, projection, batch)
        };
        let embed = prepare(Projection::dense(graph.embed), batch)?;
        let output = prepare(Projection::dense(graph.output), 1)?;
        let mut layers = Vec::with_capacity(graph.layers.len());
        let mut attention_shapes = graph.profile.as_ref().is_some_and(|profile| profile.detailed_attention)
            .then(|| Vec::with_capacity(graph.layers.len()));
        for layer in &graph.layers {
            let attention: Vec<_> = layer
                .projections
                .into_iter()
                .map(|p| prepare(p, batch))
                .collect::<io::Result<_>>()?;
            if let Some(shapes) = &mut attention_shapes {
                shapes.push(std::array::from_fn(|index| {
                    AttentionProjectionShape::new(layer.projections[index], &attention[index].dispatch)
                }));
            }
            let matrices: &[_] = match &layer.ffn {
                ResidentFfn::Dense(m) => m,
                ResidentFfn::Routed { router, .. } => std::slice::from_ref(router),
            };
            let ffn = matrices
                .iter()
                .map(|&m| prepare(Projection::dense(m), batch))
                .collect::<io::Result<_>>()?;
            layers.push(LayerPlan { attention, ffn });
        }
        let c = &graph.config;
        let shape = [
            c.embedding_length as u32,
            batch as u32,
            c.expert_count as u32,
            c.experts_used as u32,
            u32::from(c.expert_weights_norm),
            c.vocabulary_size as u32,
            c.expert_weight_scale.to_bits(),
            c.rms_epsilon.to_bits(),
        ];
        Ok(Self {
            batch,
            layers,
            output,
            embed,
            attention_shapes,
            uniforms: data_buffer(inner, "GLM projection uniforms", &uniforms, Usage::UNIFORM)?,
            shape: data_buffer(
                inner,
                "GLM full graph batch geometry",
                &shape
                    .into_iter()
                    .flat_map(u32::to_le_bytes)
                    .collect::<Vec<_>>(),
                Usage::UNIFORM,
            )?,
        })
    }

    fn bind(&self, offset: u64) -> wgpu::BindingResource<'_> {
        buffer_range(&self.uniforms, offset, 32)
    }

    fn bytes(&self) -> u64 {
        self.uniforms.size() + self.shape.size()
    }
}

struct Scratch {
    tokens: Buffer,
    hidden: Buffer,
    attention: Buffer,
    gate: Buffer,
    up: Buffer,
    down: Buffer,
    picks: Buffer,
    logits: Buffer,
    embedding: Buffer,
    candidates: Buffer,
    download: Buffer,
    grouped_routes: Buffer,
    grouped_arguments: Buffer,
    compact_logits: Buffer,
}

impl Scratch {
    fn reserve(inner: &Inner, old: Option<&Self>, sizes: [u64; 14]) -> io::Result<Self> {
        let storage = Usage::STORAGE;
        let transfer = storage | Usage::COPY_SRC;
        let output = |old: Option<&Buffer>, label, index: usize, usage| match old
            .filter(|b| b.size() >= sizes[index])
        {
            Some(b) => Ok(b.clone()),
            None => buffer(inner, label, sizes[index], usage),
        };
        Ok(Self {
            tokens: output(
                old.map(|w| &w.tokens),
                "GLM prompt token IDs",
                0,
                storage | Usage::COPY_DST,
            )?,
            hidden: output(old.map(|w| &w.hidden), "GLM residual rows", 1, storage)?,
            attention: output(
                old.map(|w| &w.attention),
                "GLM attention output",
                2,
                storage,
            )?,
            gate: output(old.map(|w| &w.gate), "GLM SwiGLU gate scratch", 3, storage)?,
            up: output(old.map(|w| &w.up), "GLM dense FFN up scratch", 4, storage)?,
            down: output(old.map(|w| &w.down), "GLM FFN output", 5, storage)?,
            picks: output(old.map(|w| &w.picks), "GLM expert picks", 6, storage)?,
            logits: output(old.map(|w| &w.logits), "GLM vocabulary logits", 7, transfer)?,
            embedding: output(
                old.map(|w| &w.embedding),
                "GLM final embedding",
                8,
                transfer,
            )?,
            candidates: output(
                old.map(|w| &w.candidates),
                "GLM vocabulary reduction",
                9,
                storage,
            )?,
            download: output(
                old.map(|w| &w.download),
                "GLM requested result",
                10,
                Usage::MAP_READ | Usage::COPY_DST,
            )?,
            grouped_routes: output(old.map(|w| &w.grouped_routes), "GLM grouped routes", 11, storage)?,
            grouped_arguments: output(
                old.map(|w| &w.grouped_arguments),
                "GLM grouped expert dispatch arguments",
                12,
                storage | Usage::INDIRECT,
            )?,
            compact_logits: output(
                old.map(|w| &w.compact_logits),
                "GLM compact vocabulary logits",
                13,
                transfer | Usage::COPY_DST,
            )?,
        })
    }

    fn sizes(&self) -> [u64; 14] {
        [
            &self.tokens,
            &self.hidden,
            &self.attention,
            &self.gate,
            &self.up,
            &self.down,
            &self.picks,
            &self.logits,
            &self.embedding,
            &self.candidates,
            &self.download,
            &self.grouped_routes,
            &self.grouped_arguments,
            &self.compact_logits,
        ]
        .map(Buffer::size)
    }

    fn bytes(&self) -> u64 {
        self.sizes().into_iter().sum()
    }
}

pub(super) struct FullGraph {
    config: Config,
    max_context: usize,
    layers: Vec<Layer>,
    embed: MatrixDescriptor,
    output: MatrixDescriptor,
    output_gain: Buffer,
    factors: RotaryWindow,
    step: Buffer,
    kernels: Kernels,
    mla: MlaWorkspace,
    workspace: Option<Scratch>,
    plans: [Option<BatchPlan>; 2],
    static_bytes: u64,
    weight_bytes: u64,
    active_decode: Weak<DecodeCache>,
    pending_prefill: VecDeque<SubmissionCompletion>,
    decode_tiles: usize,
    long_decode_shards: usize,
    reuse_decode_shards: bool,
    profile_decode_host: bool,
    profile: Option<Profile>,
}

impl VulkanBackend {
    pub(crate) fn prepare_full(
        &self,
        config: &Config,
        max_context: usize,
        layout: Vec<FullLayer<'_>>,
        embedding: MatrixDescriptor,
        output: MatrixDescriptor,
        output_gain: &[f32],
        inverse: &[f32],
        weights: &Arc<impl WeightSource + 'static>,
        host_budget: Option<u64>,
        include_other_weights: bool,
    ) -> io::Result<()> {
        let mut inner = self.lock()?;
        if inner.source.is_some() || !inner.host_placement.is_empty() {
            return Err(invalid(
                "select full GLM before uploading weights or choosing host placement",
            ));
        }
        let (graph, matrices, shared) = FullGraph::new(
            &inner,
            config,
            max_context,
            layout,
            embedding,
            output,
            output_gain,
            inverse,
            host_budget,
            include_other_weights,
        )?;
        let resident = upload_weights(&inner, &matrices, weights.as_ref(), &shared)?;
        inner.stats.uploads += resident.len() as u64;
        inner.stats.matrices = resident.len();
        inner.stats.weight_bytes = graph.weight_bytes;
        inner.stats.host_weight_bytes = resident.values()
            .filter(|bank| bank.host_visible).map(|bank| bank.buffer.size()).sum();
        inner.stats.host_weight_budget_bytes = host_budget;
        inner.host_placement = shared;
        inner.matrices = resident;
        inner.source = Some(weights.clone());
        inner.full = Some(graph);
        Ok(())
    }

    pub(crate) fn new_full_session(&self, max_context: usize) -> io::Result<FullSession> {
        let inner = self.lock()?;
        inner.check_device()?;
        let graph = inner
            .full
            .as_ref()
            .ok_or_else(|| invalid("resident GLM graph is not prepared"))?;
        if max_context > graph.max_context {
            return Err(invalid("GLM session exceeds the GPU graph context"));
        }
        Ok(FullSession {
            device: inner.device.clone(),
            device_failed: inner.device_failed.clone(),
            status: buffer(
                &inner,
                "GLM graph status",
                4,
                Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            )?,
            token: buffer(
                &inner,
                "GLM selected token",
                4,
                Usage::STORAGE | Usage::COPY_SRC,
            )?,
            latent: (0..graph.layers.len())
                .map(|_| self.new_mla_cache())
                .collect(),
            next_token: None,
            decode_plan: Arc::new(Mutex::new(None)),
            pending_submission: None,
            reset_status: false,
            compact_retry_at: 0,
        })
    }

    /// A short request can leave a longer prefix resident when its entire KV
    /// fits and the existing graph scratch can serve every batch it may use.
    pub(crate) fn reserve_full_guest(
        &self,
        session: &mut FullSession,
        context: usize,
        prompt_batch: usize,
    ) -> io::Result<bool> {
        let mut inner = self.lock()?;
        inner.check_device()?;
        let graph = inner
            .full
            .as_ref()
            .ok_or_else(|| invalid("resident GLM graph is not prepared"))?;
        if prompt_batch == 0
            || prompt_batch > context
            || context > graph.max_context
            || session.latent.iter().any(|cache| cache.storage.is_some())
        {
            return Ok(false);
        }
        let c = &graph.config;
        let mut grid = MlaGrid::new(prompt_batch, c.head_count, context);
        // This upper bound covers split scratch for every prefill and decode
        // position in the request, including head-dependent shard rounding.
        grid.shards = context.div_ceil(16).div_ceil(graph.decode_tiles) as u32;
        let (scratch, mla) = graph.workspace_sizes(&inner, &grid)?;
        if graph.workspace_growth(scratch, mla) != 0 {
            return Ok(false);
        }
        let row_bytes = graph.mla.kv_row_bytes(c.latent_width()) as u64;
        let Some(plan_bytes) = graph.plans.iter().flatten().map(BatchPlan::bytes).max() else {
            return Ok(false);
        };
        let reserved_bytes = graph.required_bytes() + plan_bytes + 8;
        let guest_bytes = row_bytes * context as u64 * session.latent.len() as u64;
        if inner.memory_target.is_some_and(|target| {
            reserved_bytes.saturating_add(guest_bytes)
                > target.saturating_sub(
                    memory_headroom(target)
                        + inner.kv_bytes.load(std::sync::atomic::Ordering::Relaxed),
                )
        }) {
            return Ok(false);
        }
        let step = MlaStep {
            batch: context,
            heads: c.head_count,
            head_dim: c.head_dim,
            rank: c.kv_rank,
            rope_dim: c.rope_dim,
            start: 0,
            max_context: context,
            epsilon: c.rms_epsilon,
            factors: &[],
        };
        let allocated = session
            .latent
            .iter()
            .map(|cache| cache.grow(&mut inner, row_bytes, &step, reserved_bytes))
            .collect::<io::Result<Vec<_>>>()?;
        for (cache, storage) in session.latent.iter_mut().zip(allocated) {
            cache.storage = storage;
        }
        Ok(true)
    }

    /// Allocate the known prefill extent once. Decode can still grow the
    /// session on demand. Refuse an eager reservation if KV, copy overlap,
    /// and the known prefill/decode scratch would exceed the device budget.
    pub(crate) fn reserve_full_prefill(
        &self, session: &mut FullSession, start: usize, prompt: usize,
        capacity: usize, context: usize, batch: usize,
    ) -> io::Result<()> {
        let mut inner = self.lock()?;
        inner.check_device()?;
        let graph = inner.full.as_ref().ok_or_else(|| invalid("resident GLM graph is not prepared"))?;
        let row_bytes = graph.mla.kv_row_bytes(graph.config.latent_width());
        let rows = capacity.next_multiple_of(64).min(context);
        if rows > graph.max_context || rows as u64 > inner.max_matrix_bytes / row_bytes as u64 {
            return Ok(());
        }
        let changes = session.latent.iter().filter(|cache| cache.bytes() < rows * row_bytes).count();
        if changes == 0 {
            return Ok(());
        }
        let scratch_growth = |grid: MlaGrid| -> io::Result<u64> {
            let (scratch, mla) = graph.workspace_sizes(&inner, &grid)?;
            Ok(graph.workspace_growth(scratch, mla))
        };
        let overhead = graph.required_bytes()
            + scratch_growth(graph.attention_grid(batch, prompt))?
            + scratch_growth(graph.attention_grid(1, rows))?
                .max(scratch_growth(graph.attention_grid(1, rows.min(64 * LONG_DECODE_SHARDS)))?);
        let allocation = (changes * rows * row_bytes) as u64;
        if inner.memory_target.is_some_and(|target| {
            allocation.saturating_add(overhead)
                > target.saturating_sub(memory_headroom(target)
                    + inner.kv_bytes.load(std::sync::atomic::Ordering::Relaxed))
        }) {
            return Ok(());
        }
        let grown = session.latent.iter()
            .map(|cache| cache.grow_rows(&mut inner, row_bytes as u64, start, rows, rows, overhead))
            .collect::<io::Result<Vec<_>>>();
        let Ok(grown) = grown else {
            // This reservation is optional. All temporary charges have been
            // released, so the request can retry with demand allocation.
            inner.check_device()?;
            return Ok(());
        };
        if start != 0 {
            let mut encoder = inner.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Tule Elk prefill KV reservation"),
            });
            for (cache, next) in session.latent.iter().zip(&grown) {
                if let (Some(old), Some(new)) = (&cache.storage, next) {
                    encoder.copy_buffer_to_buffer(&old.buffer, 0, &new.buffer, 0, (start * row_bytes) as u64);
                }
            }
            inner.submit_checked(Some(encoder))?;
            inner.wait_for_queue()?;
        }
        *session.decode_plan.lock().map_err(|_| device_error("GLM decode plan lock poisoned"))? = None;
        for (cache, next) in session.latent.iter_mut().zip(grown) {
            if let Some(next) = next {
                cache.storage = Some(next);
            }
        }
        Ok(())
    }

    pub(crate) fn run_full(
        &self,
        session: &mut FullSession,
        start: usize,
        max_context: usize,
        tokens: &[u32],
        output: FullOutput<'_>,
    ) -> io::Result<()> {
        self.with_full_graph(session, |graph, inner, session| {
            graph.execute(inner, session, start, max_context, tokens, output)
        })
    }

    pub(crate) fn run_full_greedy_burst(
        &self,
        session: &mut FullSession,
        start: usize,
        context: usize,
        input: u32,
        predictions: &mut [u32],
    ) -> io::Result<usize> {
        self.with_full_graph(session, |graph, inner, session| {
            graph.greedy_burst(inner, session, start, context, input, predictions)
        })
    }

    fn with_full_graph<T>(
        &self,
        session: &mut FullSession,
        execute: impl FnOnce(&mut FullGraph, &mut Inner, &mut FullSession) -> io::Result<T>,
    ) -> io::Result<T> {
        let mut inner = self.lock()?;
        inner.check_device()?;
        let mut graph = inner
            .full
            .take()
            .ok_or_else(|| invalid("resident GLM graph is not prepared"))?;
        let result = execute(&mut graph, &mut inner, session);
        if result.is_err() {
            if let Ok(mut plan) = session.decode_plan.lock() {
                *plan = None;
            }
        }
        inner.full = Some(graph);
        result
    }
}

impl FullGraph {
    fn greedy_burst(
        &mut self,
        inner: &mut Inner,
        session: &mut FullSession,
        start: usize,
        context: usize,
        input: u32,
        predictions: &mut [u32],
    ) -> io::Result<usize> {
        if start >= context || predictions.is_empty() {
            return Err(invalid("GLM greedy burst exceeds context or has no output slot"));
        }
        let c = &self.config;
        let row_bytes = self.mla.kv_row_bytes(c.latent_width());
        let capacity = session.latent.iter().map(|cache| cache.bytes() / row_bytes)
            .min().unwrap_or(0);
        let candidates = predictions.len().min(8).min(context - start);
        let first_grid = self.attention_grid(1, start + 1);
        // Keep speculation inside allocated KV and a single scratch geometry.
        let count = (0..candidates.min(capacity.saturating_sub(start)))
            .take_while(|index| {
                let grid = self.attention_grid(1, start + index + 1);
                grid.shards == first_grid.shards && grid.short_decode == first_grid.short_decode
            })
            .count().max(1);
        if count == 1 || self.profile.is_some() || self.profile_decode_host {
            self.execute(inner, session, start, context, &[input], FullOutput::Greedy(&mut predictions[0]))?;
            return Ok(1);
        }
        for index in 0..count {
            self.execute(
                inner, session, start + index, context, &[input],
                FullOutput::GreedyQueued { index, feedback: index != 0 },
            )?;
        }
        let dest = &self.workspace.as_ref().expect("greedy graph workspace").download;
        let bytes = (count * 4) as u64;
        inner.with_readback(dest, bytes, |mapped| {
            for (output, word) in predictions[..count].iter_mut().zip(mapped.chunks_exact(4)) {
                *output = u32::from_le_bytes(word.try_into().expect("four-byte token"));
            }
            Ok(())
        })?;
        session.pending_submission = None;
        self.pending_prefill.clear();
        let vocab = self.config.vocabulary_size;
        // A stop may discard predictions after a valid token. Clear a fault
        // from that discarded suffix if the accepted prefix is later reused.
        session.reset_status = predictions[..count].iter().any(|&token| token as usize >= vocab);
        session.next_token = Some(predictions[count - 1]).filter(|&token| (token as usize) < vocab);
        inner.stats.readbacks += 1;
        inner.stats.activation_readback_bytes += bytes;
        Ok(count)
    }

    fn new(
        inner: &Inner,
        c: &Config,
        max_context: usize,
        layout: Vec<FullLayer<'_>>,
        embed: MatrixDescriptor,
        output: MatrixDescriptor,
        output_gain: &[f32],
        inverse: &[f32],
        host_budget: Option<u64>,
        include_other_weights: bool,
    ) -> io::Result<(Self, Vec<MatrixDescriptor>, HashSet<MatrixDescriptor>)> {
        if c.expert_count > 256 || c.kv_rank > 1024 || c.latent_width() > 2048 {
            return Err(invalid(
                "GLM checkpoint exceeds the full Vulkan expert or attention dimensions",
            ));
        }
        if max_context == 0
            || max_context > c.context_length
            || max_context > u32::MAX as usize / c.latent_width()
            || inverse.len() != c.rope_dim / 2
            || output_gain.len() != c.embedding_length
            || layout.len() != c.n_layer
        {
            return Err(invalid("invalid full GLM model dimensions or context"));
        }
        // Projection descriptors are checked against the GPU binding limit
        // before staging any checkpoint bytes.
        let mut matrices = vec![embed, output];
        let mut shared_banks = HashSet::new();
        let mut host_weight_bytes = 0u64;
        let mut needs_grouped_exact_down = false;
        if host_budget.is_some_and(|budget| {
            budget == 0 || !super::host_weights::supported(&inner.device)
        }) {
            return Err(invalid("shared GLM expert banks need a positive budget and mappable Vulkan storage"));
        }
        let rotary_bytes = inner.activation_bytes(c.rope_dim, max_context.min(ROTARY_ROWS))?;
        let mut static_bytes = (4 * output_gain.len()) as u64 + 64;
        for layer in &layout {
            matrices.extend(layer.attention.matrices);
            static_bytes += (4
                * (layer.attention.gains.iter().map(|g| g.len()).sum::<usize>()
                    + layer.ffn_gain.len())) as u64;
            match layer.ffn {
                FullFfn::Dense(dense) => matrices.extend(dense),
                FullFfn::Routed {
                    router,
                    shared,
                    banks,
                    bias,
                } => {
                    matrices.push(router);
                    matrices.extend(shared);
                    matrices.extend(banks);
                    needs_grouped_exact_down |= Experts::grouped_exact_down([shared[2], banks[2]]);
                    if let Some(limit) = host_budget {
                        let new: Vec<_> = banks[..2]
                            .iter()
                            .enumerate()
                            .filter(|(index, bank)| {
                                !shared_banks.contains(*bank) && !banks[..*index].contains(bank)
                            })
                            .map(|(_, bank)| *bank)
                            .collect();
                        let bytes = new.iter().try_fold(0u64, |total, matrix| {
                            Inner::encoded_bytes([matrix]).map(|n| total + n.div_ceil(4) * 4)
                        })?;
                        if host_weight_bytes.saturating_add(bytes) <= limit {
                            shared_banks.extend(new);
                            host_weight_bytes += bytes;
                        }
                    }
                    static_bytes += (4 * bias.len()) as u64 + 160;
                }
            }
        }
        let mut unique = HashSet::new();
        matrices.retain(|m| unique.insert(*m));
        let mut weight_bytes = 0u64;
        for matrix in &matrices {
            let bytes = Inner::encoded_bytes([matrix])?;
            let aligned = bytes.div_ceil(4) * 4;
            if aligned == 0 || aligned > inner.max_matrix_bytes || bytes > u64::from(u32::MAX) {
                return Err(invalid(
                    "a GLM weight bank exceeds the Vulkan storage binding limit",
                ));
            }
            if !shared_banks.contains(matrix) {
                if include_other_weights && host_budget.is_some_and(|limit| aligned <= limit.saturating_sub(host_weight_bytes)) {
                    shared_banks.insert(*matrix);
                    host_weight_bytes += aligned;
                } else {
                    weight_bytes = weight_bytes
                        .checked_add(aligned)
                        .ok_or_else(|| invalid("full GLM weight size overflow"))?;
                }
            }
        }
        if inner
            .stats
            .weight_budget_bytes
            .is_some_and(|limit| weight_bytes > limit)
        {
            return Err(invalid(format!(
                "full GLM requires {weight_bytes} bytes of resident device weights"
            )));
        }
        if inner.memory_target.is_some_and(|target| {
            static_bytes + rotary_bytes + weight_bytes
                > target.saturating_sub(
                    memory_headroom(target)
                        + inner.kv_bytes.load(std::sync::atomic::Ordering::Relaxed),
                )
        }) {
            return Err(invalid(format!(
                "full GLM requires {} MiB of GPU weights and model buffers before KV and workspace",
                (static_bytes + rotary_bytes + weight_bytes).div_ceil(1 << 20)
            )));
        }

        let kernels = Kernels::new(inner, c, needs_grouped_exact_down)?;
        let kv_format = MlaKvFormat::requested(c.kv_rank, c.rope_dim);
        let mla = MlaWorkspace::new(
            inner,
            [4; 8],
            4,
            kv_format,
        )?;
        let long_decode_shards = if mla.has_fast_decode()
            && (c.kv_rank, c.rope_dim, c.head_dim, c.head_count) == (512, 64, 256, 20)
            && std::env::var_os("TULEELK_MLA_LONG_DECODE").map_or(
                kv_format == MlaKvFormat::F32, |value| value == "1",
            )
        {
            LONG_DECODE_SHARDS
        } else {
            0
        };
        let output_gain = data_buffer(
            inner,
            "GLM output RMS gains",
            &f32_bytes(output_gain.iter().copied()),
            Usage::STORAGE,
        )?;
        let factors = RotaryWindow::new(inner, inverse, max_context, rotary_bytes)?;
        let step = buffer(
            inner,
            "GLM per-batch position control",
            64,
            Usage::UNIFORM | Usage::STORAGE | Usage::COPY_DST,
        )?;
        let layers = layout
            .into_iter()
            .map(|layer| {
                let [qa, qb, kva, kb, vb, output] = layer.attention.matrices;
                let projections = [
                    Projection::dense(qa),
                    Projection::dense(qb),
                    Projection::dense(kva),
                    Projection::grouped(kb, c.head_count, c.head_dim)?,
                    Projection::grouped(vb, c.head_count, c.kv_rank)?,
                    Projection::dense(output),
                ];
                let gains = f32_bytes(
                    layer
                        .attention
                        .gains
                        .into_iter()
                        .flatten()
                        .chain(layer.ffn_gain)
                        .copied(),
                );
                let gains = data_buffer(
                    inner,
                    "GLM resident layer RMS gains",
                    &gains,
                    Usage::STORAGE,
                )?;
                let ffn = match layer.ffn {
                    FullFfn::Dense(matrices) => ResidentFfn::Dense(matrices),
                    FullFfn::Routed {
                        router,
                        shared,
                        banks,
                        bias,
                    } => {
                        let [gate, up, down] = shared;
                        let [gate_bank, up_bank, down_bank] = banks;
                        ResidentFfn::Routed {
                            router,
                            bias: data_buffer(
                                inner,
                                "GLM expert router bias",
                                &f32_bytes(bias.iter().copied()),
                                Usage::STORAGE,
                            )?,
                            gate: Experts::new(inner, c, [gate, gate_bank, up, up_bank], false)?,
                            down: Experts::new(inner, c, [down, down_bank, down, down_bank], true)?,
                        }
                    }
                };
                Ok(Layer {
                    projections,
                    gains,
                    ffn,
                })
            })
            .collect::<io::Result<_>>()?;
        Ok((
            Self {
                config: c.clone(),
                max_context,
                layers,
                embed,
                output,
                output_gain,
                factors,
                step,
                kernels,
                mla,
                workspace: None,
                plans: [None, None],
                weight_bytes,
                static_bytes,
                active_decode: Weak::new(),
                pending_prefill: VecDeque::new(),
                decode_tiles: std::env::var("TULEELK_MLA_DECODE_TILES")
                    .ok()
                    .and_then(|value| value.parse::<usize>().ok())
                    .filter(|count| (1..=4).contains(count))
                    .unwrap_or(if inner.subgroup_matvec
                        && (c.kv_rank, c.rope_dim, c.head_dim, c.head_count) == (512, 64, 256, 20)
                    { 2 } else { 4 }),
                long_decode_shards,
                reuse_decode_shards: std::env::var_os("TULEELK_DECODE_SHARDS")
                    .is_none_or(|value| value != "static"),
                profile_decode_host: std::env::var_os("TULEELK_VULKAN_PROFILE")
                    .is_some_and(|value| value == "host"),
                profile: profiling_requested().then(|| Profile::glm(inner, c.n_layer)).transpose()?,
            },
            matrices,
            shared_banks,
        ))
    }

    pub(super) fn workspace_bytes(&self) -> u64 {
        self.static_bytes
            + self.factors.buffer.size()
            + self.mla.bytes()
            + self.profile.as_ref().map_or(0, Profile::bytes)
            + self.workspace.as_ref().map_or(0, Scratch::bytes)
            + self
                .plans
                .iter()
                .flatten()
                .map(BatchPlan::bytes)
                .sum::<u64>()
    }

    pub(super) fn required_bytes(&self) -> u64 {
        self.weight_bytes + self.workspace_bytes()
    }

    fn attention_grid(&self, batch: usize, keys: usize) -> MlaGrid {
        let c = &self.config;
        let target = if batch == 1 { self.decode_tiles } else { 4 };
        MlaGrid::new_with_tiles(batch, c.head_count, keys, target)
            .with_long_decode(keys, self.long_decode_shards)
            .with_attention_shape(c.kv_rank, c.rope_dim, c.head_dim, self.long_decode_shards == 0 && self.mla.has_paired_short())
    }

    fn workspace_sizes(&self, inner: &Inner, grid: &MlaGrid) -> io::Result<([u64; 14], [u64; 8])> {
        let c = &self.config;
        let batch = grid.batch as usize;
        let rows = grid.rows as usize;
        let slots = c.experts_used + 1;
        let width = c.embedding_length;
        let rank = c.kv_rank;
        let expert_work = c
            .expert_width
            .checked_mul(c.shared_experts)
            .and_then(|width| width.checked_mul(slots))
            .ok_or_else(|| invalid("GLM expert scratch overflow"))?;
        let group_limit = inner.max_workgroups as usize;
        if (width * batch).div_ceil(128) > group_limit
            || (c.expert_width * c.shared_experts).div_ceil(4) > group_limit
            || c.feed_forward_length.saturating_mul(batch).div_ceil(128) > group_limit
            || slots > group_limit
            || width.div_ceil(4) > group_limit
        {
            return Err(invalid("GLM full graph exceeds the Vulkan dispatch limits"));
        }
        let vocab = inner.activation_bytes(c.vocabulary_size, 1)?;
        let hidden = inner.activation_bytes(width, batch)?;
        let readback = (vocab + 4 * width as u64 + 4).max(COMPACT_LOGIT_BYTES);
        let sizes = [
            (batch * 4) as u64,
            hidden,
            hidden,
            inner.activation_bytes(c.feed_forward_length.max(expert_work), batch)?,
            inner.activation_bytes(c.feed_forward_length.max(self.kernels.indexed_scratch_words(c)), batch)?,
            inner.activation_bytes(width * slots, batch)?,
            inner.activation_bytes(slots * 2, batch)?,
            vocab,
            4 * width as u64,
            inner.activation_bytes(c.vocabulary_size.div_ceil(1024) * 2, 1)?,
            readback,
            if self.kernels.grouped_for(c, grid.batch) {
                inner.activation_bytes(self.kernels.grouped_route_words(c, batch, slots), 1)?
            } else {
                4
            },
            kernels::GROUPED_ARGUMENT_BYTES,
            COMPACT_LOGIT_BYTES,
        ];
        let mla_sizes = [
            inner.activation_bytes(width.max(c.q_rank), batch)?,
            inner.activation_bytes(c.q_rank, batch)?,
            inner.activation_bytes(c.head_count * c.head_dim.max(c.value_dim), batch)?,
            inner.activation_bytes(c.latent_width(), batch)?,
            inner.activation_bytes(rank, rows)?,
            inner.activation_bytes(rank, rows)?,
            if grid.shards > 1 {
                inner.activation_bytes(rank + 2, rows * grid.shards as usize)?
            } else {
                4
            },
            inner.activation_bytes(c.expert_count, batch)?,
        ];
        Ok((sizes, mla_sizes))
    }

    fn workspace_growth(&self, sizes: [u64; 14], mla_sizes: [u64; 8]) -> u64 {
        let allocated = self.workspace.as_ref().map_or([0; 14], Scratch::sizes);
        let allocated_mla = self.mla.storage.each_ref().map(Buffer::size);
        sizes
            .into_iter()
            .chain(mla_sizes)
            .zip(allocated.into_iter().chain(allocated_mla))
            .filter_map(|(new, old)| (new > old).then_some(new))
            .sum()
    }

    fn reserve(&mut self, inner: &Inner, grid: &MlaGrid) -> io::Result<bool> {
        let (sizes, mla_sizes) = self.workspace_sizes(inner, grid)?;
        let growth_bytes = self.workspace_growth(sizes, mla_sizes);
        if inner.memory_target.is_some_and(|target| {
            self.required_bytes().saturating_add(growth_bytes)
                > target.saturating_sub(
                    memory_headroom(target)
                        + inner.kv_bytes.load(std::sync::atomic::Ordering::Relaxed),
                )
        }) {
            return Err(invalid("GLM graph workspace exceeds the GPU VRAM target"));
        }
        if growth_bytes != 0 {
            let workspace = Scratch::reserve(inner, self.workspace.as_ref(), sizes)?;
            self.mla.reserve(&inner.device, mla_sizes, 4);
            self.workspace = Some(workspace);
        }
        Ok(growth_bytes != 0)
    }

    fn execute(
        &mut self,
        inner: &mut Inner,
        session: &mut FullSession,
        start: usize,
        context: usize,
        tokens: &[u32],
        output: FullOutput<'_>,
    ) -> io::Result<()> {
        let batch = tokens.len();
        let profile_gpu = self.profile.is_some() && (batch > 1 || start % 16 == 0);
        let profile_host = self.profile_decode_host && batch == 1;
        let profile_start = (profile_gpu || profile_host).then(Instant::now);
        let heads = self.config.head_count;
        let keys = start
            .checked_add(batch)
            .ok_or_else(|| invalid("GLM token position overflow"))?;
        if batch == 0
            || batch * heads > inner.max_workgroups as usize
            || keys > context
            || context > self.max_context
            || self.layers.len() != session.latent.len()
        {
            return Err(invalid("invalid full GLM graph batch or context"));
        }
        let grid = self.attention_grid(batch, keys);
        let plan_slot = usize::from(batch > 1);
        if self.plans[plan_slot]
            .as_ref()
            .is_none_or(|plan| plan.batch != batch)
        {
            self.plans[plan_slot] = Some(BatchPlan::new(inner, self, batch)?);
        }
        // Only the active session can keep bindings to the shared scratch.
        // The backend's weak reference never keeps a dropped session's KV alive.
        let current = Arc::downgrade(&session.decode_plan);
        let same_session = self.active_decode.ptr_eq(&current);
        if !same_session {
            if let Some(old) = self.active_decode.upgrade() {
                *old.lock()
                    .map_err(|_| device_error("GLM decode plan lock poisoned"))? = None;
            }
            self.active_decode = current;
        }
        let workspace_changed = self.reserve(inner, &grid)?;
        let graph_bytes = self.required_bytes();
        let rotary = self.factors.cover(inner, start..keys, graph_bytes)?;
        let workspace_changed = workspace_changed || rotary.binding_changed;
        let c = &self.config;
        let vocab = c.vocabulary_size;
        let embedding = c.embedding_length;
        let workspace = self.workspace.as_ref().unwrap();
        let plan = self.plans[plan_slot].as_ref().unwrap();
        let kv_row_bytes = self.mla.kv_row_bytes(c.latent_width());
        let grow_count = session
            .latent
            .iter()
            .filter(|cache| cache.bytes() < keys * kv_row_bytes)
            .count();
        let mut decode_plan = session
            .decode_plan
            .lock()
            .map_err(|_| device_error("GLM decode plan lock poisoned"))?;
        if workspace_changed || grow_count != 0 {
            *decode_plan = None;
        }
        let mut cache_limit = context;
        if let Some(target) = inner.memory_target {
            let available = target.saturating_sub(
                memory_headroom(target) + inner.kv_bytes.load(std::sync::atomic::Ordering::Relaxed),
            );
            if available < self.required_bytes() {
                return Err(invalid("resident GLM graph exceeds the GPU VRAM target"));
            }
            if grow_count > 0 {
                let maximum = (available - self.required_bytes()) as usize
                    / (grow_count * kv_row_bytes);
                cache_limit = context.min(maximum);
                if cache_limit < keys {
                    return Err(invalid(
                        "GLM full graph KV growth exceeds the GPU VRAM target",
                    ));
                }
            }
        }
        let step = MlaStep {
            batch,
            heads,
            head_dim: c.head_dim,
            rank: c.kv_rank,
            rope_dim: c.rope_dim,
            start,
            max_context: cache_limit,
            epsilon: c.rms_epsilon,
            factors: &[],
        };
        let grown = session
            .latent
            .iter()
            .map(|cache| {
                cache.grow(
                    inner,
                    kv_row_bytes as u64,
                    &step,
                    self.required_bytes(),
                )
            })
            .collect::<io::Result<Vec<_>>>()?;

        let queued = matches!(&output, FullOutput::GreedyQueued { .. });
        let compact_temperature = match &output {
            FullOutput::CompactLogits(_, temperature) => Some(*temperature),
            _ => None,
        };
        let device_feedback = matches!(&output, FullOutput::GreedyQueued { feedback: true, .. });
        let use_previous_token = batch == 1 && (device_feedback || session.next_token.take() == Some(tokens[0]));
        session.next_token = None;
        let input = if use_previous_token {
            &session.token
        } else {
            write_words(&inner.queue, &workspace.tokens, 0, tokens)?;
            &workspace.tokens
        };
        let use_previous_step = use_previous_token && same_session
            && rotary.uploaded_bytes == 0 && compact_temperature.is_none();
        if !use_previous_step {
            let mut control = grid.uniform(&step, embedding, c.q_rank, rotary.offset);
            control[13] = self.decode_tiles as u32;
            control[14] = self.long_decode_shards as u32;
            control[15] = compact_temperature.unwrap_or(0.0).to_bits();
            write_words(&inner.queue, &self.step, 0, &control)?;
        }
        let mut encoder = inner
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Tule Elk full GPU GLM graph"),
            });
        if session.reset_status {
            encoder.clear_buffer(&session.status, 0, None);
            session.reset_status = false;
        }
        if compact_temperature.is_some() {
            encoder.clear_buffer(&workspace.compact_logits, 0, Some(4));
        }
        for (cache, new) in session.latent.iter().zip(&grown) {
            if let (Some(old), Some(new)) = (&cache.storage, new) {
                if start != 0 {
                    encoder.copy_buffer_to_buffer(
                        &old.buffer,
                        0,
                        &new.buffer,
                        0,
                        (start * kv_row_bytes) as u64,
                    );
                }
            }
        }
        let profile = self.profile.as_ref().filter(|_| profile_gpu);
        let mut pass = ProfiledPass::new(
            encoder.begin_compute_pass(&Default::default()), profile, Vec::new(),
        );
        pass.stage("embedding");
        inner.dispatch_resources(
            &mut pass,
            &self.kernels.embed,
            [
                (0, inner.matrices[&self.embed].binding()),
                (2, workspace.hidden.as_entire_binding()),
                (3, plan.bind(plan.embed.uniform)),
                (4, input.as_entire_binding()),
            ],
            [(embedding as u32).div_ceil(128), grid.batch, 1],
        );
        let mut dispatches = 1;
        let mut submissions = 1;
        let mut queue_wait = Duration::ZERO;
        let layers_per_submission =
            (PREFILL_LAYERS_PER_SUBMISSION * 128 / batch).clamp(1, PREFILL_LAYERS_PER_SUBMISSION);
        let split_prefill = batch > 1 && batch.saturating_mul(keys) >= LARGE_PREFILL_PAIRS
            && self.layers.len() > layers_per_submission;
        let cache_only = batch > 1 && matches!(&output, FullOutput::None);
        let mut decode_profile = None;
        if batch == 1 {
            let rebuild = decode_plan
                .as_ref()
                .is_none_or(|plan| !plan.matches(&grid, self.reuse_decode_shards));
            if rebuild {
                let mut commands = RecordedCommands {
                    operations: Vec::with_capacity(self.layers.len() * 17),
                    ..Default::default()
                };
                self.encode_layers(
                    inner,
                    &mut commands,
                    workspace,
                    plan,
                    &grid,
                    session,
                    &grown,
                    0..self.layers.len(),
                    false,
                );
                *decode_plan = Some(DecodePlan {
                    shards: grid.shards,
                    short_decode: grid.short_decode,
                    operations: commands.operations,
                });
            }
            let cached = decode_plan.as_ref().unwrap();
            if profile_start.is_some() {
                decode_profile = Some(DecodePlanProfile {
                    rebuilt: rebuild,
                    cached_shards: cached.shards,
                    dispatched_shards: grid.shards,
                    new_layer_bindings: if rebuild { cached.operations.len() } else { 0 },
                });
            }
            for op in &cached.operations {
                pass.emit(op, grid.shards);
            }
            dispatches += cached.operations.len() as u64;
        } else if split_prefill {
            for start in (0..self.layers.len()).step_by(layers_per_submission) {
                let end = (start + layers_per_submission).min(self.layers.len());
                dispatches += self.encode_layers(
                    inner, &mut pass, workspace, plan, &grid, session, &grown, start..end, cache_only,
                );
                if end < self.layers.len() {
                    // Give the inter-submission wait its own timestamp interval.
                    pass.stage("submission boundary");
                    let marks = pass.pause();
                    let waiting = Instant::now();
                    inner.submit_checked(Some(encoder))?;
                    inner.wait_for_queue()?;
                    queue_wait += waiting.elapsed();
                    submissions += 1;
                    encoder = inner.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("Tule Elk long prefill layers"),
                    });
                    pass = ProfiledPass::new(encoder.begin_compute_pass(&Default::default()), profile, marks);
                }
            }
        } else {
            dispatches += self.encode_layers(
                inner, &mut pass, workspace, plan, &grid, session, &grown, 0..self.layers.len(), cache_only,
            );
        }
        drop(decode_plan);
        let greedy = matches!(&output, FullOutput::Greedy(_) | FullOutput::GreedyQueued { .. });
        let logits = greedy || compact_temperature.is_some() || matches!(&output, FullOutput::Logits(..));
        if !matches!(&output, FullOutput::None) {
            pass.stage("output norm");
            inner.dispatch_buffers(
                &mut pass,
                &self.kernels.normalize_last,
                &[
                    (0, &plan.shape),
                    (1, &workspace.hidden),
                    (2, &self.output_gain),
                    (3, &workspace.embedding),
                    (5, &session.status),
                ],
                [1, 1, 1],
            );
            dispatches += 1;
        }
        if logits {
            pass.stage("output projection");
            plan.output.encode(
                inner,
                &mut pass,
                plan,
                &workspace.embedding,
                &workspace.logits,
            );
            dispatches += 1;
        }
        if greedy || compact_temperature.is_some() {
            pass.stage("greedy");
            inner.dispatch_buffers(
                &mut pass,
                &self.kernels.best_logits,
                &[
                    (0, &plan.shape),
                    (1, &workspace.logits),
                    (5, &session.status),
                    (6, &workspace.candidates),
                ],
                [vocab.div_ceil(1024) as u32, 1, 1],
            );
            inner.dispatch_buffers(
                &mut pass,
                &self.kernels.finish_greedy,
                &[
                    (0, &plan.shape),
                    (5, &session.status),
                    (6, &workspace.candidates),
                    (7, &session.token),
                    (8, &self.step),
                ],
                [1, 1, 1],
            );
            dispatches += 2;
        }
        if compact_temperature.is_some() {
            pass.stage("compact logits");
            inner.dispatch_buffers(
                &mut pass,
                &self.kernels.compact_logits,
                &[
                    (0, &plan.shape),
                    (1, &workspace.logits),
                    (7, &session.token),
                    (8, &self.step),
                    (9, &workspace.compact_logits),
                ],
                [vocab.div_ceil(128) as u32, 1, 1],
            );
            dispatches += 1;
        }
        let marks = pass.finish();

        let dest = &workspace.download;
        let copy = |encoder: &mut wgpu::CommandEncoder, src, offset, size| {
            encoder.copy_buffer_to_buffer(src, 0, dest, offset, size);
        };
        let bytes = match &output {
            FullOutput::None => 0,
            FullOutput::Greedy(_) => {
                copy(&mut encoder, &session.token, 0, 4);
                4
            }
            FullOutput::GreedyQueued { index, .. } => {
                copy(&mut encoder, &session.token, (*index * 4) as u64, 4);
                4
            }
            FullOutput::Embedding(_) => {
                copy(&mut encoder, &session.status, 0, 4);
                copy(
                    &mut encoder,
                    &workspace.embedding,
                    4,
                    (embedding * 4) as u64,
                );
                (4 + embedding * 4) as u64
            }
            FullOutput::Logits(_, last) => {
                copy(&mut encoder, &session.status, 0, 4);
                copy(&mut encoder, &workspace.logits, 4, (vocab * 4) as u64);
                if last.is_some() {
                    copy(
                        &mut encoder,
                        &workspace.embedding,
                        (4 + vocab * 4) as u64,
                        (embedding * 4) as u64,
                    );
                }
                (4 + (vocab + embedding * usize::from(last.is_some())) * 4) as u64
            }
            FullOutput::CompactLogits(..) => {
                copy(&mut encoder, &workspace.compact_logits, 0, COMPACT_LOGIT_BYTES);
                COMPACT_LOGIT_BYTES
            }
        };
        let encode_ms = profile_start.map_or(0.0, |began| {
            began.elapsed().saturating_sub(queue_wait).as_secs_f64() * 1000.0
        });
        if let Some(profile) = profile {
            profile.resolve(&mut encoder, &marks);
        }
        inner.submit_checked(Some(encoder))?;
        if split_prefill {
            inner.wait_for_queue()?;
        }
        let mut readbacks = u64::from(bytes != 0 && !queued);
        let mut transferred = bytes;
        if bytes == 0 || queued {
            let replaces_kv = session
                .latent
                .iter()
                .zip(&grown)
                .any(|(old, new)| old.storage.is_some() && new.is_some());
            if replaces_kv || split_prefill {
                // The GPU still owns the old cache buffers until this copy
                // finishes. Keep their bytes charged to the VRAM target.
                if !split_prefill {
                    inner.wait_for_queue()?;
                }
                session.pending_submission = None;
                self.pending_prefill.clear();
            } else {
                // Overlap recording with prefill and bound queued work.
                let pending = SubmissionCompletion::track(&inner.queue);
                session.pending_submission = Some(pending.clone());
                self.pending_prefill.push_back(pending);
                if self.pending_prefill.len() > 2 {
                    let oldest = self.pending_prefill.pop_front().expect("queued prefill");
                    oldest.wait(&inner.device, &inner.device_failed)?;
                }
            }
        } else if let FullOutput::CompactLogits(values, _) = output {
            self.pending_prefill.clear();
            let word = |bytes: &[u8]| u32::from_le_bytes(bytes.try_into().expect("four-byte chunk"));
            let count = inner.with_readback(dest, bytes, |mapped| {
                let count = word(&mapped[..4]) as usize;
                if count == 0 {
                    return Err(device_error("nonfinite hidden state, router or logits in the full GLM graph"));
                }
                if count <= COMPACT_LOGIT_CAPACITY {
                    values.fill(f32::NEG_INFINITY);
                    for record in mapped[8..8 + count * 8].chunks_exact(8) {
                        let id = word(&record[..4]) as usize;
                        let value = values.get_mut(id).ok_or_else(|| device_error("invalid compact logit token ID"))?;
                        *value = f32::from_bits(word(&record[4..]));
                    }
                }
                Ok(count)
            })?;
            inner.stats.compact_logit_readbacks += 1;
            if count > COMPACT_LOGIT_CAPACITY {
                let full_bytes = (vocab * 4) as u64;
                let mut fallback = inner.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("Tule Elk full vocabulary fallback"),
                });
                copy(&mut fallback, &workspace.logits, 0, full_bytes);
                inner.submit_checked(Some(fallback))?;
                inner.with_readback(dest, full_bytes, |mapped| {
                    for (value, bytes) in values.iter_mut().zip(mapped.chunks_exact(4)) {
                        *value = f32::from_bits(word(bytes));
                    }
                    Ok(())
                })?;
                inner.stats.compact_logit_overflows += 1;
                // Broad distributions often stay broad for nearby tokens.
                // Probe again after eight inputs to keep the fallback cheap.
                session.compact_retry_at = keys.saturating_add(8);
                submissions += 1;
                readbacks += 1;
                transferred += full_bytes;
            }
            session.pending_submission = None;
        } else {
            self.pending_prefill.clear();
            inner.with_readback(dest, bytes, |mapped| {
                let word =
                    |bytes: &[u8]| u32::from_le_bytes(bytes.try_into().expect("four-byte chunk"));
                let first = word(&mapped[..4]);
                let mut floats = mapped[4..]
                    .chunks_exact(4)
                    .map(|bytes| f32::from_bits(word(bytes)));
                let copy_floats = |dst: &mut [f32], source: &mut dyn Iterator<Item = f32>| {
                    for (dest, value) in dst.iter_mut().zip(source) {
                        *dest = value;
                    }
                };
                match output {
                    FullOutput::Greedy(token) if (first as usize) < vocab => {
                        *token = first;
                        session.next_token = Some(first);
                    }
                    FullOutput::Embedding(values) if first == 0 => copy_floats(values, &mut floats),
                    FullOutput::Logits(values, last) if first == 0 => {
                        copy_floats(values, &mut floats);
                        if let Some(last) = last {
                            copy_floats(last, &mut floats);
                        }
                    }
                    _ => {
                        return Err(device_error(
                            "nonfinite hidden state, router or logits in the full GLM graph",
                        ))
                    }
                }
                Ok(())
            })?;
            session.pending_submission = None;
        }
        if let (Some(profile), Some(began)) = (profile, profile_start) {
            profile.report(
                inner, &marks, start, batch, began, encode_ms, decode_profile,
                plan.attention_shapes.as_deref().map(|shapes| (shapes, cache_only)),
            )?;
        } else if let Some(began) = profile_start {
            eprintln!(
                "Tule Elk Vulkan decode host {}",
                serde_json::json!({
                    "start": start, "encode_ms": encode_ms,
                    "wall_ms": began.elapsed().as_secs_f64() * 1000.0,
                    "decode_plan": decode_profile,
                })
            );
        }
        for (cache, new) in session.latent.iter_mut().zip(grown) {
            if let Some(new) = new {
                cache.storage = Some(new);
            }
        }
        inner.stats.dispatches += dispatches;
        inner.stats.readbacks += readbacks;
        inner.stats.mla_steps += self.layers.len() as u64;
        inner.stats.full_graph_submissions += submissions;
        inner.stats.device_token_reuses += u64::from(use_previous_token);
        if !use_previous_step {
            inner.stats.graph_control_upload_bytes += self.step.size();
        }
        let routed_layers = self.layers.len() - c.dense_layers;
        inner.stats.routed_gpu_steps += routed_layers.saturating_sub(usize::from(cache_only)) as u64;
        inner.stats.activation_upload_bytes += rotary.uploaded_bytes + if use_previous_token {
            0
        } else {
            (batch * 4) as u64
        };
        if !queued {
            inner.stats.activation_readback_bytes += transferred;
        }
        Ok(())
    }

    fn encode_layers(
        &self,
        inner: &Inner,
        pass: &mut impl DispatchSink,
        w: &Scratch,
        plan: &BatchPlan,
        grid: &MlaGrid,
        session: &FullSession,
        grown: &[Option<super::mla::KvStorage>],
        layers: Range<usize>,
        cache_only: bool,
    ) -> u64 {
        let c = &self.config;
        let width = c.embedding_length as u32;
        let slots = (c.experts_used + 1) as u32;
        let batch = [grid.batch, 1, 1];
        let [normalized, .., router_logits] = &self.mla.storage;
        let ops = &self.kernels;
        let mut dispatches = 0;
        for index in layers {
            let layer = &self.layers[index];
            let projection = &plan.layers[index];
            let cache = grown[index]
                .as_ref()
                .or(session.latent[index].storage.as_ref())
                .expect("allocated KV");
            // A prompt-only batch has no consumer for the final hidden rows.
            let cache_only_layer = cache_only && index + 1 == self.layers.len();
            dispatches += self.mla.encode(
                inner,
                pass,
                grid,
                MlaBindings {
                    input: w.hidden.as_entire_binding(),
                    gains: layer.gains.as_entire_binding(),
                    factors: self.factors.buffer.as_entire_binding(),
                    parameters: self.step.as_entire_binding(),
                    cache: &cache.buffer,
                    output: (!cache_only_layer).then_some(&w.attention),
                },
                plan.attention_shapes.is_some(),
                |pass, i, input, output| {
                    projection.attention[i].encode(inner, pass, plan, input, output)
                },
            );
            if cache_only_layer {
                continue;
            }
            pass.stage("FFN norm");
            inner.dispatch_buffers(
                pass,
                &self.mla.normalize_ffn,
                &[
                    (0, &w.hidden),
                    (1, &layer.gains),
                    (3, normalized),
                    (4, &self.step),
                    (5, &w.attention),
                ],
                batch,
            );
            dispatches += 1;
            match &layer.ffn {
                ResidentFfn::Dense(matrices) => {
                    pass.stage("expert gate/up");
                    projection.ffn[0].encode(inner, pass, plan, normalized, &w.gate);
                    projection.ffn[1].encode(inner, pass, plan, normalized, &w.up);
                    inner.dispatch_resources(
                        pass,
                        &inner.swiglu_pipeline,
                        [
                            (1, w.up.as_entire_binding()),
                            (2, w.gate.as_entire_binding()),
                            (3, plan.bind(projection.ffn[0].uniform)),
                        ],
                        [
                            ((matrices[0].height as u32) * grid.batch).div_ceil(128),
                            1,
                            1,
                        ],
                    );
                    pass.stage("expert down");
                    projection.ffn[2].encode(inner, pass, plan, &w.gate, &w.down);
                    pass.stage("residual");
                    inner.dispatch_buffers(
                        pass,
                        &ops.add_dense,
                        &[
                            (0, &plan.shape),
                            (1, &w.attention),
                            (2, &w.down),
                            (3, &w.hidden),
                            (5, &session.status),
                        ],
                        [(width * grid.batch).div_ceil(128), 1, 1],
                    );
                }
                ResidentFfn::Routed {
                    bias, gate, down, ..
                } => {
                    pass.stage("router projection");
                    projection.ffn[0].encode(inner, pass, plan, normalized, router_logits);
                    pass.stage("router top-k");
                    inner.dispatch_buffers(
                        pass,
                        ops.route(c, grid.batch),
                        &[
                            (0, &plan.shape),
                            (1, router_logits),
                            (2, bias),
                            (4, &w.picks),
                            (5, &session.status),
                        ],
                        batch,
                    );
                    pass.stage("expert gate/up");
                    let grouped = gate.encode_grouped(
                        inner,
                        pass,
                        ops,
                        c,
                        grid.batch,
                        &plan.shape,
                        normalized,
                        &w.up,
                        &w.gate,
                        &w.picks,
                        &w.grouped_routes,
                        &w.grouped_arguments,
                    );
                    if grouped {
                        dispatches += 1 + u64::from(ops.indexed_experts());
                    } else {
                        gate.encode(
                            inner,
                            pass,
                            ops,
                            false,
                            normalized,
                            &w.gate,
                            &w.picks,
                            [
                                ((c.expert_width * c.shared_experts) as u32).div_ceil(4),
                                grid.batch,
                                slots,
                            ],
                        );
                    }
                    pass.stage("expert down");
                    let grouped_down = grouped.then(|| down.encode_grouped_down(
                        inner,
                        pass,
                        ops,
                        grid.batch,
                        slots,
                        &w.gate,
                        &w.up,
                        &w.down,
                        &w.picks,
                        &w.grouped_routes,
                        &w.grouped_arguments,
                    )).flatten();
                    if let Some(extra_dispatches) = grouped_down {
                        dispatches += extra_dispatches;
                    } else {
                        down.encode(
                            inner,
                            pass,
                            ops,
                            true,
                            &w.gate,
                            &w.down,
                            &w.picks,
                            [width.div_ceil(4), grid.batch, slots],
                        );
                    }
                    pass.stage("residual");
                    inner.dispatch_buffers(
                        pass,
                        &ops.add_experts,
                        &[
                            (0, &plan.shape),
                            (1, &w.attention),
                            (2, &w.down),
                            (3, &w.hidden),
                            (5, &session.status),
                        ],
                        [width.div_ceil(128), grid.batch, 1],
                    );
                }
            }
            dispatches += 5;
        }
        dispatches
    }
}
