//! Resident decoder graph for dense models and Qwen3 MoE. KV allocations belong to each session;
//! weights and activation scratch are shared under the Vulkan backend lock.

use super::{
    device_error, invalid, DispatchGroups, DispatchSink, Inner, MatrixDescriptor, MlaCache, Projection,
    RecordedCommands,
    VulkanBackend, dense_q4::DenseQuant,
    full::{
        BoundProjection, buffer, data_buffer, f32_bytes, profiling_requested, write_words,
        profile::{Profile, ProfiledPass},
        rotary::{ROTARY_ROWS, RotaryWindow},
    },
};
mod qwen_moe;
mod qwen_fork;
mod qwen_host_tail;
mod qwen_projection;
mod host_time;
mod native_graph;
mod placement;
use qwen_moe::{ExpertBanks, ExpertKernels, ExpertScratch};
use crate::{model::Config, weight_source::WeightSource};
use std::{io, sync::{atomic::{AtomicU64, Ordering}, Arc, Mutex, MutexGuard, Weak}, time::Instant};
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline};

#[derive(Clone, Copy)]
pub(super) enum GemmPrecision {
    Refined,
    Half,
}

pub(crate) struct DenseLayer<'a> {
    pub projections: Vec<MatrixDescriptor>,
    pub expert_banks: Option<[MatrixDescriptor; 3]>,
    pub gains: [&'a [f32]; 2],
    pub qkv_bias: [Option<&'a [f32]>; 3],
    pub qk_norm: [Option<&'a [f32]>; 2],
}

static NEXT_SESSION_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) struct DenseSession {
    // Logical session identity remains stable when fork siblings share physical bindings.
    session_id: u64,
    pub(crate) batch_limit: usize,
    pub(crate) kv_row_bytes: usize,
    model_id: u64,
    kv: Vec<MlaCache>,
    decode_plan: Arc<QwenDecodeCache>,
    share_forks: bool,
    fork: Option<qwen_fork::Fork>,
    /// Shared by all leaves that can replay the same physical KV bindings.
    kv_binding_generation: Arc<AtomicU64>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct DecodeLayout {
    kv_binding_generation: u64,
    subgroup_attention: bool,
    long_attention: bool,
    split: bool,
    logits: bool,
}

struct QwenDecodePlan {
    layout: DecodeLayout,
    commands: Arc<RecordedCommands>,
    native: Option<Arc<native_graph::Secondary>>,
}

type QwenDecodeCache = Mutex<Option<QwenDecodePlan>>;

fn use_native_replay(
    supported: bool, validated: bool,
    native_mode: Option<&std::ffi::OsStr>, plan_mode: Option<&std::ffi::OsStr>,
) -> bool {
    supported && match native_mode {
        Some(value) => value == "1",
        None => validated && plan_mode.is_none_or(|value| value != "0"),
    }
}

struct CompletedToken {
    next_position: usize,
    thread: std::thread::ThreadId,
    session_id: u64,
    clock: host_time::Clock,
}

pub(super) fn cooperative_projections<const N: usize>(
    device: &wgpu::Device,
    kinds: [u32; N],
    refined: bool,
) -> Option<[ComputePipeline; N]> {
    build_cooperative_projections(device, kinds, refined, 1, 65536.0)
}

pub(super) fn wide_q8_projection(device: &wgpu::Device) -> Option<ComputePipeline> {
    build_cooperative_projections(device, [8], false, 2, 65536.0).map(|[pipeline]| pipeline)
}

fn build_cooperative_projections<const N: usize>(
    device: &wgpu::Device,
    kinds: [u32; N],
    refined: bool,
    output_tiles: u32,
    residual_scale: f64,
) -> Option<[ComputePipeline; N]> {
    // Only the unrefined Q8 path maintains a second output panel.
    debug_assert!(output_tiles == 1 || (output_tiles == 2 && kinds.as_slice() == [8] && !refined));
    super::optional_pipeline(device, "cooperative GEMM", || {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Encoded cooperative GEMM"),
            source: wgpu::ShaderSource::Wgsl(format!(
                "enable f16; enable wgpu_cooperative_matrix; requires packed_4x8_integer_dot_product;\nconst OUTPUT_TILES: u32 = {}u;\n{}",
                output_tiles,
                concat!(
                    include_str!("dense_gemm.wgsl"), include_str!("quant_dot.wgsl"),
                    include_str!("quant_k_words.wgsl"),
                )
            ).into()),
        });
        kinds.map(|kind| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Encoded cooperative projection"),
            layout: None,
            module: &module,
            entry_point: Some("cooperative_gemm"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("KIND", f64::from(kind)), ("REFINED", f64::from(refined)), ("RESIDUAL_SCALE", residual_scale)],
                ..Default::default()
            },
            cache: None,
        }))
    })
}

impl DenseSession {
    fn activate_decode_plan(&self, active: &mut Weak<QwenDecodeCache>) -> MutexGuard<'_, Option<QwenDecodePlan>> {
        let current = Arc::downgrade(&self.decode_plan);
        if !active.ptr_eq(&current) {
            if let Some(previous) = active.upgrade() {
                previous.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).take();
            }
            *active = current;
        }
        self.decode_plan.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn discard_decode_plan(&self) {
        self.decode_plan.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).take();
    }

    pub(crate) fn binding_generation(&self) -> u64 { self.kv_binding_generation.load(Ordering::Relaxed) }
    pub(crate) fn invalidate_kv_bindings(&mut self) {
        self.kv_binding_generation.fetch_add(1, Ordering::Relaxed);
        self.discard_decode_plan();
    }
    pub(crate) fn truncate(&self, position: usize) {
        if let Some(fork) = &self.fork { fork.truncate(position); }
    }
    fn detach_decode_plan(&mut self) {
        self.kv_binding_generation = Arc::new(AtomicU64::new(self.binding_generation().wrapping_add(1)));
        self.decode_plan = Arc::new(Mutex::new(None));
    }
    pub(crate) fn kv_bytes(&self) -> usize {
        self.kv_bytes_unique(&mut Default::default())
    }
    pub(crate) fn kv_bytes_unique(&self, seen: &mut std::collections::HashSet<usize>) -> usize {
        self.retained_bytes(seen).1
    }
    pub(crate) fn retained_bytes(&self, seen: &mut std::collections::HashSet<usize>) -> (usize, usize) {
        let (host, device) = self.fork.as_ref().map_or((0, 0), |fork| fork.bytes(seen));
        (host, device + self.kv.iter().map(MlaCache::bytes).sum::<usize>())
    }
    pub(crate) fn reclaimable_bytes(&self) -> usize {
        self.kv.iter().map(MlaCache::bytes).sum::<usize>()
            + self.fork.as_ref().map_or(0, qwen_fork::Fork::reclaimable)
    }
}

impl VulkanBackend {
    pub(crate) fn copy_dense_prefix(
        &self, source: &DenseSession, destination: &mut DenseSession, positions: usize, capacity: usize,
    ) -> io::Result<()> {
        if source.fork.is_some() {
            return self.copy_shared_qwen_prefix(source, destination, positions);
        }
        self.copy_mla_prefix(&source.kv, &mut destination.kv, positions, capacity)
    }
}

struct Layer {
    projections: Vec<MatrixDescriptor>,
    expert_banks: Option<ExpertBanks>,
    norms: [Buffer; 2],
    qwen_transform: Option<Buffer>,
}

struct Plan {
    batch: usize,
    layers: Vec<Vec<BoundProjection>>,
    embed: BoundProjection,
    output: BoundProjection,
    uniforms: Buffer,
}

impl Plan {
    fn new(inner: &Inner, graph: &DenseGraph, batch: usize) -> io::Result<Self> {
        let mut bytes = Vec::new();
        let mut prepare = |matrix, batch, attention| {
            let mut projection = BoundProjection::prepare(
                inner, &mut bytes, Projection::dense(matrix), batch,
            )?;
            let qwen_decode = batch == 1 && graph.head_norm && graph.c.embedding_length == 1024
                && graph.c.head_count == 16 && graph.c.head_count_kv == 8 && graph.c.head_dim == 128
                && matrix.kind == 12 && matches!(matrix.width, 1024 | 2048) && matrix.height.is_multiple_of(2)
                && matrix.height / 2 <= inner.max_workgroups as usize;
            if let Some(pipelines) = inner.glm_decode.as_ref().filter(|_| qwen_decode).and_then(|k| k.qwen_q4.as_ref()) {
                projection.dispatch.pipeline = pipelines[usize::from(matrix.width == 2048)].clone();
                projection.dispatch.groups = [(matrix.height / 2) as u32, 1, 1];
            } else if let Some((pipeline, groups)) = graph.qwen_projection.as_ref()
                .filter(|_| attention).and_then(|kernels| kernels.for_matrix(matrix, batch))
            {
                projection.dispatch.pipeline = pipeline.clone();
                projection.dispatch.groups = groups;
            } else if let Some(pipeline) = graph.kernels.gemm(matrix, batch) {
                projection.dispatch.pipeline = pipeline.clone();
                projection.dispatch.groups = [matrix.height.div_ceil(32) as u32, batch.div_ceil(32) as u32, 1];
            }
            Ok::<_, io::Error>(projection)
        };
        let embed = prepare(graph.embed, batch, false)?;
        let output = prepare(graph.output, 1, false)?;
        let layers = graph.layers.iter().map(|layer| {
            layer.projections.iter().enumerate()
                .map(|(index, &matrix)| prepare(matrix, batch, index < 4)).collect()
        }).collect::<io::Result<_>>()?;
        let uniforms = data_buffer(inner, "Llama projection arguments", &bytes, Usage::UNIFORM)?;
        Ok(Self { batch, layers, embed, output, uniforms })
    }
}

struct Scratch {
    tokens: Buffer,
    hidden: Buffer,
    norm: Buffer,
    packed_input: Option<Buffer>,
    experts: Option<ExpertScratch>,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    context: Buffer,
    projection: Buffer,
    gate: Buffer,
    up: Buffer,
    partials: Buffer,
    logits: Buffer,
    readback: Buffer,
}

impl Scratch {
    fn new(inner: &Inner, c: &Config, batch: usize, quant: Option<&DenseQuant>, experts: Option<&ExpertKernels>, tiled: bool, decode_shards: usize) -> io::Result<Self> {
        let bytes = |width| inner.activation_bytes(width, batch);
        let e = bytes(c.embedding_length)?;
        let query_width = c.head_count * c.head_dim;
        let q = bytes(query_width)?;
        let kv = bytes(c.head_count_kv * c.head_dim)?;
        let ffn = bytes(c.feed_forward_length)?;
        let logits_bytes = inner.activation_bytes(c.vocabulary_size, 1)?;
        let storage = Usage::STORAGE;
        let partial_rows = if tiled { decode_shards.max(batch * 8) } else { decode_shards };
        let partials = inner.activation_bytes(c.head_count * (c.head_dim + 2), partial_rows)?;
        Ok(Self {
            experts: experts.map(|e| ExpertScratch::new(inner, c, batch, e.indexed())).transpose()?,
            tokens: buffer(inner, "Llama input tokens", batch as u64 * 4, storage | Usage::COPY_DST)?,
            hidden: buffer(inner, "Llama residuals", e, storage)?,
            norm: buffer(inner, "Llama normalized activations", e, storage | Usage::COPY_SRC)?,
            packed_input: quant.filter(|kernel| kernel.needs_scratch(batch)).map(|_| {
                let width = DenseQuant::packed_width(c.embedding_length.max(c.feed_forward_length).max(query_width));
                buffer(inner, "Llama packed projection inputs", bytes(width)?, storage)
            }).transpose()?,
            q: buffer(inner, "Llama query rows", q, storage)?,
            k: buffer(inner, "Llama key projections", kv, storage)?,
            v: buffer(inner, "Llama value projections", kv, storage)?,
            context: buffer(inner, "Llama attention context", q, storage)?,
            projection: buffer(inner, "Llama residual projection", e, storage)?,
            gate: buffer(inner, "Llama gate activation", ffn, storage)?,
            up: buffer(inner, "Llama up activation", ffn, storage)?,
            partials: buffer(inner, "Llama split attention scratch", partials, storage)?,
            logits: buffer(inner, "Llama logits", logits_bytes, storage | Usage::COPY_SRC)?,
            readback: buffer(inner, "Llama terminal readback", logits_bytes + c.embedding_length as u64 * 4,
                             Usage::MAP_READ | Usage::COPY_DST)?,
        })
    }

    fn bytes(&self) -> u64 {
        [&self.tokens, &self.hidden, &self.norm, &self.q, &self.k, &self.v, &self.context,
         &self.projection, &self.gate, &self.up, &self.partials, &self.logits, &self.readback]
            .into_iter().map(Buffer::size).sum::<u64>()
                + self.experts.as_ref().map_or(0, ExpertScratch::bytes) + self.packed_input.as_ref().map_or(0, Buffer::size)
    }
}

// Keep the storage element type identical in the append, decode and prefill shaders.
fn kv_module(device: &wgpu::Device, label: &str, half: bool, cooperative: bool, source: &str) -> wgpu::ShaderModule {
    let f16_feature = if half || cooperative { "enable f16;\n" } else { "" };
    let matrix_feature = if cooperative { "enable wgpu_cooperative_matrix;\n" } else { "" };
    let element = if half { "f16" } else { "f32" };
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(format!("{f16_feature}{matrix_feature}alias KvScalar = {element};\n{source}").into()),
    })
}

struct Kernels {
    embed: ComputePipeline,
    normalize: ComputePipeline,
    normalize_last: ComputePipeline,
    append: ComputePipeline,
    attend: ComputePipeline,
    attend_decode: Option<ComputePipeline>,
    qwen_decode: Option<[ComputePipeline; 2]>,
    merge: ComputePipeline,
    residual: ComputePipeline,
    swiglu: ComputePipeline,
    cooperative: Option<[ComputePipeline; 3]>,
    quant: Option<DenseQuant>,
}

impl Kernels {
    fn new(inner: &Inner, tuned_projections: bool, qwen_prefill: bool, split_rope: bool, half_kv: bool) -> io::Result<Self> {
        let device = &inner.device;
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let ops = kv_module(device, "dense decoder", half_kv, false, include_str!("dense.wgsl"));
        let matrix = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Llama encoded embedding"),
            source: wgpu::ShaderSource::Wgsl(concat!(
                include_str!("../quant_matmul.wgsl"), include_str!("quant_dot.wgsl")
            ).into()),
        });
        let make = |module: &wgpu::ShaderModule, name: &str| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(name),
            layout: None, module,
            entry_point: Some(name), compilation_options: Default::default(), cache: None,
        });
        let mut kernels = Self {
            embed: make(&matrix, "embedding_rows"),
            normalize: make(&ops, "normalize"),
            normalize_last: make(&ops, "normalize_last"),
            append: make(&ops, if split_rope { "qwen_rotate_and_append" } else { "rotate_and_append" }),
            attend: make(&ops, "attend"),
            attend_decode: None,
            qwen_decode: None,
            merge: make(&ops, "merge_attention"),
            residual: make(&ops, "residual"),
            swiglu: make(&ops, "swiglu_dense"),
            cooperative: None,
            quant: None,
        };
        if let Some(error) = pollster::block_on(scope.pop()) {
            return Err(device_error(format!("Vulkan dense graph compilation failed: {error}")));
        }
        if let Some(precision) = inner.dense_gemm.filter(|precision| tuned_projections || (qwen_prefill && matches!(precision, GemmPrecision::Refined))) {
            let refined = matches!(precision, GemmPrecision::Refined);
            // A smaller power-of-two correction scale gives Qwen activation residuals
            // headroom before conversion to FP16. Accumulation and rescaling stay FP32.
            kernels.cooperative = build_cooperative_projections(device, [8, 12, 14], refined, 1,
                if qwen_prefill { 256.0 } else { 65536.0 });
            if kernels.cooperative.is_some() {
                eprintln!("Tule Elk selected cooperative dense GEMM, refined={refined}");
            }
        }
        let qwen_subgroup = qwen_prefill
            && std::env::var_os("TULEELK_QWEN_SUBGROUP_ATTENTION").is_none_or(|v| v != "0");
        if (inner.dense_q4_enabled || qwen_subgroup) && inner.subgroup_matvec {
            let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
            let module = kv_module(device, "Llama subgroup decode attention", half_kv, false,
                concat!(include_str!("dense.wgsl"), include_str!("dense_decode_attention.wgsl")));
            let pipeline = make(&module, "attend_decode");
            let internal = pollster::block_on(internal.pop());
            let validation = pollster::block_on(validation.pop());
            if let Some(error) = internal.or(validation) {
                eprintln!("Vulkan dense subgroup decode attention unavailable ({error})");
            } else {
                eprintln!("Tule Elk selected subgroup decode attention");
                kernels.attend_decode = Some(pipeline);
            }
            if half_kv {
                kernels.qwen_decode = super::optional_pipeline(device, "Qwen eight-head decode attention", || {
                    let shader = kv_module(device, "Qwen eight-head decode", true, false,
                        include_str!("dense/qwen_moe_decode.wgsl"));
                    [make(&shader, "attend_eight"), make(&shader, "merge_eight")]
                });
            }
        }
        if tuned_projections && inner.dense_q4_enabled {
            kernels.quant = DenseQuant::new(inner);
        }
        Ok(kernels)
    }

    fn gemm(&self, matrix: MatrixDescriptor, batch: usize) -> Option<&ComputePipeline> {
        let pipelines = self.cooperative.as_ref()?;
        if batch < 16 || !matrix.height.is_multiple_of(16) || !matrix.width.is_multiple_of(64) {
            return None;
        }
        let index = match matrix.kind {
            8 => 0,
            12 => 1,
            14 => 2,
            _ => return None,
        };
        Some(&pipelines[index])
    }
}

pub(super) struct DenseGraph {
    model_id: u64,
    c: Config,
    layers: Vec<Layer>,
    head_norm: bool,
    embed: MatrixDescriptor,
    output: MatrixDescriptor,
    output_norm: Buffer,
    step: Buffer,
    rotary: RotaryWindow,
    kernels: Kernels,
    experts: Option<ExpertKernels>,
    tiled_attention: Option<qwen_moe::Attention>,
    qwen_projection: Option<qwen_projection::QwenProjection>,
    half_kv: bool,
    plans: [Option<Plan>; 2],
    scratch: Option<Scratch>,
    batch_capacity: usize,
    profile: Option<Profile>,
    cache_qwen_decode: bool,
    native_qwen_decode: bool,
    indirect_workgroup_limit: Option<u32>,
    replayed_native: bool,
    profile_qwen_decode_host: bool,
    trace_qwen_decode_host: bool,
    share_prefixes: bool,
    previous_profiled_token: Option<CompletedToken>,
    active_decode: Weak<QwenDecodeCache>,
}

impl VulkanBackend {
    pub(crate) fn prepare_dense(
        &self,
        model_id: u64,
        c: &Config,
        layout: &[DenseLayer<'_>],
        embed: MatrixDescriptor,
        output: MatrixDescriptor,
        output_norm: &[f32],
        inverse: &[f32],
        split_rope: bool,
        weights: Arc<impl WeightSource + 'static>,
        mapped_budget: Option<u64>,
    ) -> io::Result<bool> {
        if !matches!(c.head_dim, 64 | 128) || c.head_count_kv == 0
            || !c.head_count.is_multiple_of(c.head_count_kv)
            || !(1..=8).contains(&(c.head_count / c.head_count_kv))
            || std::env::var_os("TULEELK_DENSE_GPU").is_some_and(|v| v == "matrix")
        {
            return Ok(false);
        }
        let mut inner = self.lock()?;
        inner.check_device()?;
        if let Some(dense) = &inner.dense {
            if dense.model_id == model_id { return Ok(true); }
            return Err(invalid("Vulkan device already has another dense model"));
        }
        // The signed activation and cooperative GEMM paths were tuned for the
        // original dense Llama profile. Keep the mixed/half precision choices
        // off newly supported shapes until each has a separate accuracy gate.
        let routed = layout[0].expert_banks.is_some();
        let tuned = !split_rope && c.head_dim == 128 && matches!(c.head_count / c.head_count_kv, 1 | 2 | 4);
        let qualified = (self.info.vendor, self.info.device) == (0x1002, 0x1586)
            && self.info.driver.eq_ignore_ascii_case("radv")
            && ((routed && inner.subgroup_matvec) || matches!(
                (split_rope, c.head_dim, c.head_count, c.head_count_kv, c.embedding_length),
                (false, 64, 32, 8, 2048) | (true, 64, 14, 2, 896) | (true, 128, 16, 8, 1024)
            ));
        if routed && !qualified { return Ok(false); }
        if !tuned && !qualified
            && !std::env::var_os("TULEELK_DENSE_GPU").is_some_and(|mode| mode == "extended")
        {
            return Ok(false);
        }
        let source: Arc<dyn WeightSource> = weights;
        let matrices: Vec<_> = [embed, output].into_iter().chain(layout.iter().flat_map(|l| l.projections.iter().copied().chain(l.expert_banks.into_iter().flatten()))).collect();
        let mapped = if let Some(device_cap) = inner.weight_budget() {
            let host_cap = mapped_budget.unwrap_or(0);
            let banks = layout.iter().flat_map(|l| l.expert_banks.into_iter().flatten());
            let Some(mapped) = placement::plan(banks.chain(matrices.iter().copied()), device_cap, host_cap)? else {
                return Ok(false);
            };
            if !mapped.is_empty() && !super::host_weights::supported(&inner.device) {
                return Ok(false);
            }
            mapped
        } else { Default::default() };
        let qwen_prefill = qualified && split_rope && c.head_dim == 128
            && (c.embedding_length == 1024 || routed) && layout.iter().all(|l| l.projections[0].kind == 12)
            && std::env::var_os("TULEELK_QWEN_REFINED_PREFILL").is_none_or(|v| v != "0");
        let experts = if routed {
            let Some(kernels) = ExpertKernels::new(&inner) else { return Ok(false); };
            Some(kernels)
        } else { None };
        let half_kv = routed && inner.device.features().contains(wgpu::Features::SHADER_F16)
            && std::env::var_os("TULEELK_QWEN_MOE_KV").is_none_or(|v| v != "f32");
        let tiled_attention = (routed && c.head_dim == 128 && c.head_count / c.head_count_kv == 8)
            .then(|| qwen_moe::tiled_attention(&inner, half_kv)).flatten();
        let kernels = Kernels::new(&inner, tuned, qwen_prefill, split_rope, half_kv)?;
        if !mapped.is_empty() {
            if inner.source.is_some() {
                return Err(invalid("mixed resident placement must be selected before weight upload"));
            }
            inner.host_placement = mapped;
            inner.stats.host_weight_budget_bytes = mapped_budget;
        }
        inner.preload(matrices.iter().copied(), &source, |m| matrices.contains(m))?;
        let norm = |label, values: &[f32]| {
            data_buffer(&inner, label, &f32_bytes(values.iter().copied()), Usage::STORAGE)
        };
        let head_norm = layout[0].qk_norm[0].is_some();
        let layers = layout.iter().map(|layer| {
            let qwen_transform = if split_rope {
                let q = c.head_count * c.head_dim;
                let kv = c.head_count_kv * c.head_dim;
                let mut data = Vec::new();
                for (bias, width) in layer.qkv_bias.into_iter().zip([q, kv, kv]) {
                    match bias {
                        Some(values) => data.extend_from_slice(values),
                        None => data.resize(data.len() + width, 0.0),
                    }
                }
                for gain in layer.qk_norm.into_iter().flatten() { data.extend_from_slice(gain); }
                Some(norm("Qwen attention biases and head gains", &data)?)
            } else {
                None
            };
            Ok(Layer {
                qwen_transform,
                projections: layer.projections.clone(),
                expert_banks: layer.expert_banks.map(|matrices| ExpertBanks::new(&inner, c, matrices)).transpose()?,
                norms: [norm("Llama attention norm", layer.gains[0])?, norm("Llama FFN norm", layer.gains[1])?],
            })
        }).collect::<io::Result<_>>()?;
        let profile = profiling_requested().then(|| Profile::new(&inner, c.n_layer)).transpose()?;
        let rotary = RotaryWindow::new(
            &inner, inverse, c.context_length,
            inner.activation_bytes(c.head_dim, c.context_length.min(ROTARY_ROWS))?,
        )?;
        let qwen_projection = if routed && qwen_prefill
            && (c.embedding_length, c.head_count, c.head_count_kv) == (2048, 32, 4)
        {
            qwen_projection::QwenProjection::new(&inner)
        } else { None };
        let qualified_dense_qwen = !routed && qualified && split_rope && matches!(
            (c.head_dim, c.head_count, c.head_count_kv, c.embedding_length),
            (64, 14, 2, 896) | (128, 16, 8, 1024)
        );
        let replay_supported = routed || qualified_dense_qwen;
        let native_mode = std::env::var_os("TULEELK_QWEN_NATIVE_GRAPH");
        let plan_mode = std::env::var_os("TULEELK_QWEN_DECODE_PLAN");
        let host_trace = std::env::var_os("TULEELK_QWEN_DECODE_HOST_PROFILE");
        let supported = cfg!(target_os = "linux") && qualified && split_rope && replay_supported;
        let qualified_moe = routed && c.n_layer == 48 && (c.embedding_length, c.feed_forward_length,
            c.head_count, c.head_count_kv, c.head_dim) == (2048, 768, 32, 4, 128);
        let native_qwen_decode = use_native_replay(supported, qualified_dense_qwen || qualified_moe,
            native_mode.as_deref(), plan_mode.as_deref());
        let indirect_workgroup_limit = (native_qwen_decode
            && std::env::var_os("TULEELK_QWEN_NATIVE_INDIRECT").is_some_and(|v| v == "1"))
            .then(|| inner.device.limits().max_compute_workgroups_per_dimension);
        // Share the existing per-token upload. The shader uniform occupies the first 64 bytes.
        let (step_size, step_usage) = if indirect_workgroup_limit.is_some() {
            (80, Usage::UNIFORM | Usage::COPY_DST | Usage::INDIRECT)
        } else { (64, Usage::UNIFORM | Usage::COPY_DST) };
        let graph = DenseGraph {
            model_id, c: c.clone(), layers, head_norm, embed, output,
            output_norm: norm("Llama output norm", output_norm)?,
            step: buffer(&inner, "Llama graph step", step_size, step_usage)?,
            rotary, kernels, experts, tiled_attention, qwen_projection, half_kv, plans: [None, None], scratch: None,
            batch_capacity: 0, profile,
            cache_qwen_decode: native_qwen_decode || (replay_supported && plan_mode.is_some_and(|v| v == "1")),
            native_qwen_decode, indirect_workgroup_limit,
            replayed_native: false,
            profile_qwen_decode_host: replay_supported && host_trace.as_ref().is_some_and(|v| v == "1" || v == "summary"),
            trace_qwen_decode_host: host_trace.as_ref().is_some_and(|v| v == "1"),
            share_prefixes: (routed && c.n_layer == 48 && c.embedding_length == 2048) || qualified_dense_qwen,
            previous_profiled_token: None,
            active_decode: Weak::new(),
        };
        // Norms and the initial rotary window are queued after the weights.
        inner.finish_weight_queue()?;
        inner.dense = Some(graph);
        eprintln!("Tule Elk prepared resident {} Vulkan graph", if routed { "Qwen MoE" } else { "dense" });
        Ok(true)
    }

    pub(crate) fn decoder_batch_limit(&self, model_id: u64) -> Option<usize> {
        let inner = self.lock().ok()?;
        inner.dense.as_ref().filter(|g| g.model_id == model_id).map(DenseGraph::batch_limit)
    }

    pub(crate) fn has_dense_graph(&self, model_id: u64) -> bool {
        self.lock().is_ok_and(|inner| inner.dense.as_ref().is_some_and(|graph| graph.model_id == model_id))
    }

    pub(crate) fn new_dense_session(&self, model_id: u64) -> io::Result<Option<DenseSession>> {
        let inner = self.lock()?;
        Ok(inner.dense.as_ref().filter(|g| g.model_id == model_id).map(|g| DenseSession {
            model_id, batch_limit: g.batch_limit(), session_id: NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed),
            share_forks: g.share_prefixes
                && std::env::var_os("TULEELK_QWEN_SHARED_KV").is_none_or(|v| v != "0"),
            fork: None,
            kv_binding_generation: Arc::new(AtomicU64::new(0)),
            kv_row_bytes: g.layers.len() * g.c.head_count_kv * g.c.head_dim * if g.half_kv { 4 } else { 8 },
            kv: g.layers.iter().map(|_| self.new_mla_cache()).collect(),
            decode_plan: Arc::new(Mutex::new(None)),
        }))
    }

    pub(crate) fn dense_step(
        &self, session: &mut DenseSession, start: usize, limit: usize, tokens: &[u32],
        embedding: &mut [f32], logits: Option<&mut [f32]>,
    ) -> io::Result<()> {
        let mut inner = self.lock()?;
        inner.check_device()?;
        let mut graph = inner.dense.take().ok_or_else(|| invalid("dense Vulkan graph unavailable"))?;
        let result = self.step_with_qwen_bank(session, &mut inner, &mut graph, start, limit, tokens, embedding, logits);
        if result.is_err() { session.invalidate_kv_bindings(); }
        inner.dense = Some(graph);
        result
    }
}

impl DenseGraph {
    fn step_with_fallback(&mut self, inner: &mut Inner, session: &mut DenseSession, start: usize, limit: usize,
                          tokens: &[u32], embedding: &mut [f32], mut logits: Option<&mut [f32]>) -> io::Result<()> {
        let graph = self;
        let mut result = graph.step(inner, session, start, limit, tokens, embedding, logits.as_deref_mut());
        if graph.replayed_native && result.as_ref().is_err_and(|err| {
            matches!(err.kind(), io::ErrorKind::InvalidData | io::ErrorKind::Unsupported)
        }) {
            session.discard_decode_plan();
            graph.native_qwen_decode = false;
            eprintln!("Tule Elk retried Qwen native replay with the portable resident graph");
            result = graph.step(inner, session, start, limit, tokens, embedding, logits.as_deref_mut());
        }
        if result.as_ref().is_err_and(|error| error.kind() == io::ErrorKind::InvalidData)
            && (graph.kernels.quant.is_some() || graph.kernels.attend_decode.is_some()
                || graph.tiled_attention.is_some())
        {
            graph.tiled_attention = None;
            graph.kernels.quant = None;
            graph.kernels.attend_decode = None;
            session.invalidate_kv_bindings();
            eprintln!("Tule Elk retried a nonfinite dense Vulkan result with resident fallback kernels");
            result = graph.step(inner, session, start, limit, tokens, embedding, logits.as_deref_mut());
        }
        if result.as_ref().is_err_and(|error| error.kind() == io::ErrorKind::InvalidData)
            && (graph.kernels.cooperative.is_some() || graph.qwen_projection.is_some())
        {
            // Only the uncommitted suffix was written. Rebuild the projection
            // plan with F32 kernels if the half operands exceeded their range.
            graph.kernels.cooperative = None;
            graph.qwen_projection = None;
            graph.plans = [None, None];
            session.invalidate_kv_bindings();
            eprintln!("Tule Elk selected scalar dense GEMM after a nonfinite matrix result");
            result = graph.step(inner, session, start, limit, tokens, embedding, logits);
        }
        result
    }
}

impl DenseGraph {
    fn batch_limit(&self) -> usize {
        if self.experts.is_some() { 512 } else { 128 }
    }

    pub(super) fn workspace_bytes(&self) -> u64 {
        self.scratch.as_ref().map_or(0, Scratch::bytes)
            + self.rotary.buffer.size() + self.step.size() + self.output_norm.size()
            + self.profile.as_ref().map_or(0, Profile::bytes)
            + self.plans.iter().flatten().map(|plan| plan.uniforms.size()).sum::<u64>()
            + self.layers.iter().flat_map(|layer| &layer.norms).map(Buffer::size).sum::<u64>()
            + self.layers.iter().filter_map(|layer| layer.qwen_transform.as_ref()).map(Buffer::size).sum::<u64>()
            + self.layers.iter().filter_map(|layer| layer.expert_banks.as_ref()).map(ExpertBanks::bytes).sum::<u64>()
    }

    fn step(
        &mut self, inner: &mut Inner, session: &mut DenseSession, start: usize, limit: usize,
        tokens: &[u32], embedding: &mut [f32], mut logits: Option<&mut [f32]>,
    ) -> io::Result<()> {
        let began = Instant::now();
        self.replayed_native = false;
        let c = &self.c;
        let batch = tokens.len();
        let host_profile = self.profile_qwen_decode_host && batch == 1;
        if batch != 1 { self.previous_profiled_token = None; }
        let trace_host = host_profile && self.trace_qwen_decode_host;
        let graph_start = host_profile.then(host_time::Clock::now);
        let active = start.checked_add(batch).ok_or_else(|| invalid("Llama token position overflow"))?;
        if batch == 0 || batch > session.batch_limit || active > limit || limit > c.context_length
            || session.model_id != self.model_id || embedding.len() != c.embedding_length
            || logits.as_ref().is_some_and(|l| l.len() != c.vocabulary_size)
            || tokens.iter().any(|&token| token as usize >= c.vocabulary_size)
        {
            return Err(invalid("invalid dense Vulkan graph inputs"));
        }
        let kv_width = c.head_count_kv * c.head_dim;
        let query_width = c.head_count * c.head_dim;
        let row_bytes = (kv_width * 2 * if self.half_kv { 2 } else { 4 }) as u64;
        // Each decode subgroup pass handles at most 64 keys. Long worker
        // turns can reuse the prompt's partials buffer to retain this kernel.
        let max_decode_shards = if self.experts.is_some() { c.context_length.div_ceil(64).clamp(64, 512) } else { 64 };
        let decode_attention = self.kernels.attend_decode.as_ref()
            .filter(|_| batch == 1 && active <= max_decode_shards * 64 && (!self.head_norm || active >= 128));
        let long_decode = self.kernels.qwen_decode.as_ref().filter(|_| decode_attention.is_some() && active > 4096);
        let tiled = self.tiled_attention.as_ref().filter(|_| batch >= 16);
        let shard_size = if tiled.is_some() {
            // At most eight FP32 partials per query, with key ranges aligned to a tile.
            active.div_ceil(8).max(256).next_multiple_of(32)
        } else if decode_attention.is_some() && active > 4096 {
            64
        } else if batch == 1 {
            let granularity = if decode_attention.is_some() { 32 } else { 128 };
            active.div_ceil(64).next_multiple_of(granularity)
        } else {
            active
        };
        let shards = active.div_ceil(shard_size);
        let attention_grid = if let Some(t) = tiled {
            [batch.div_ceil(t.positions) as u32, shards as u32, c.head_count_kv as u32]
        } else if long_decode.is_some() {
            [c.head_count_kv as u32, shards as u32, 1]
        } else {
            [(batch * c.head_count_kv) as u32, shards as u32, (c.head_count / c.head_count_kv).div_ceil(4) as u32]
        };
        // Keep captured bindings in the owning session. A graph switch drops
        // the old plan so cached conversations cannot pin shared scratch or
        // refer to another conversation's KV buffers.
        let mut decode_cache = if self.cache_qwen_decode {
            let mut cache = session.activate_decode_plan(&mut self.active_decode);
            if batch > self.batch_capacity {
                cache.take();
            }
            Some(cache)
        } else { None };
        let slot = usize::from(batch > 1);
        if self.plans[slot].as_ref().is_none_or(|plan| plan.batch != batch) {
            self.plans[slot] = Some(Plan::new(inner, self, batch)?);
        }
        if batch > self.batch_capacity {
            let scratch = Scratch::new(inner, c, batch, self.kernels.quant.as_ref(), self.experts.as_ref(), self.tiled_attention.is_some(), max_decode_shards)?;
            self.scratch = Some(scratch);
            self.batch_capacity = batch;
        }
        let graph_bytes = inner.stats.weight_bytes + self.workspace_bytes();
        let rotary = self.rotary.cover(inner, start..active, graph_bytes)?;
        if rotary.binding_changed {
            if let Some(cache) = decode_cache.as_deref_mut() {
                cache.take();
            }
        }
        let mut grown = Vec::with_capacity(session.kv.len());
        for cache in &session.kv {
            grown.push(cache.grow_rows(inner, row_bytes, start, active, limit, graph_bytes)?);
        }
        let replaced_kv = grown.iter().any(Option::is_some);
        let binding_generation = session.binding_generation().wrapping_add(u64::from(replaced_kv));
        let layout = DecodeLayout {
            kv_binding_generation: binding_generation,
            subgroup_attention: decode_attention.is_some(), long_attention: long_decode.is_some(),
            split: shards > 1, logits: logits.is_some(),
        };
        if let Some(cache) = decode_cache.as_deref_mut() {
            if replaced_kv
                || (batch == 1 && cache.as_ref().is_some_and(|p| p.layout != layout))
            {
                cache.take();
            }
        }
        let w = self.scratch.as_ref().expect("dense scratch initialized");
        let plan = self.plans[slot].as_ref().expect("dense batch plan initialized");
        let k = &self.kernels;
        let step = &self.step;
        let indirect_limit = self.indirect_workgroup_limit.filter(|_| self.native_qwen_decode && batch == 1);
        if indirect_limit.is_some_and(|limit| attention_grid.iter().any(|&n| n > limit)) {
            return Err(invalid("Qwen indirect attention exceeds the device workgroup limit"));
        }
        let indirect = indirect_limit.is_some();
        write_words(&inner.queue, &w.tokens, 0, tokens)?;
        let step_words = [
            batch as u32, start as u32, c.embedding_length as u32, kv_width as u32,
            c.head_count as u32, c.head_count_kv as u32, c.head_dim as u32, c.feed_forward_length as u32,
            rotary.offset, shards as u32, shard_size as u32, c.rms_epsilon.to_bits(),
            (c.head_dim as f32).sqrt().recip().to_bits(), u32::from(self.head_norm), 0, 0,
            attention_grid[0], attention_grid[1], attention_grid[2], 0,
        ];
        let words = if indirect { &step_words[..] } else { &step_words[..16] };
        write_words(&inner.queue, step, 0, words)?;
        let mut encoder = inner.device.create_command_encoder(&Default::default());
        for (cache, new) in session.kv.iter().zip(&grown) {
            if start != 0 {
                if let (Some(old), Some(new)) = (&cache.storage, new) {
                    encoder.copy_buffer_to_buffer(&old.buffer, 0, &new.buffer, 0, start as u64 * row_bytes);
                }
            }
        }
        let profile = self.profile.as_ref().filter(|_| batch > 1 || start % 32 == 0);
        let mut pass = ProfiledPass::new(encoder.begin_compute_pass(&Default::default()), profile, Vec::new());
        let embedding_bytes = (embedding.len() * 4) as u64;
        let logit_bytes = logits.as_ref().map_or(0, |l| (l.len() * 4) as u64);
        let mut submissions = 1;
        let mut dispatches = 1;
        let cached = decode_cache.as_deref().and_then(Option::as_ref).filter(|_| batch == 1);
        let plan_hit = cached.is_some();
        // GPU timestamp instrumentation needs individual dispatch boundaries.
        let native_eligible = self.native_qwen_decode && batch == 1 && profile.is_none();
        let native = cached.and_then(|plan| plan.native.as_ref().map(|n| (n, &plan.commands)))
            .filter(|(plan, _)| native_eligible && plan.accepts(shards as u32));
        let encode_start = trace_host.then(host_time::Clock::now);
        if let Some((_, commands)) = native {
            dispatches = commands.operations.len() as u64;
        } else if let Some(cached) = cached {
            for operation in &cached.commands.operations {
                pass.emit(operation, shards as u32);
            }
            dispatches = cached.commands.operations.len() as u64;
        } else {
            if batch == 1 && decode_cache.is_some() {
                pass.begin_recording(2 + self.layers.len() * 18);
            }
            pass.stage("embedding");
            inner.dispatch_resources(
                &mut pass, &k.embed,
                [(0, inner.matrices[&self.embed].binding()),
                 (2, w.hidden.as_entire_binding()), (3, plan.embed.parameters(&plan.uniforms)),
                 (4, w.tokens.as_entire_binding())],
                [c.embedding_length.div_ceil(128) as u32, batch as u32, 1],
            );
            let rows = [batch as u32, 1, 1];
            let columns = [(c.embedding_length * batch).div_ceil(128) as u32, 1, 1];
            let split_prefill = batch > 1 && batch.saturating_mul(active) >= 1 << 19;
            for (index, ((layer, projects), (cache, updated))) in self.layers.iter().zip(&plan.layers)
                .zip(session.kv.iter().zip(&grown)).enumerate()
            {
                let storage = &updated.as_ref().or(cache.storage.as_ref()).expect("KV allocated").buffer;
                pass.stage("attention projections");
                inner.dispatch_buffers(&mut pass, &k.normalize,
                    &[(0, step), (1, &w.hidden), (2, &layer.norms[0]), (3, &w.norm)], rows);
                let signed = k.quant.as_ref().zip(w.packed_input.as_ref());
                let packed_qkv = signed.filter(|_| {
                    projects[..3].iter().any(|p| DenseQuant::accepts_attention(p.matrix, batch))
                });
                if let Some((kernel, packed)) = packed_qkv {
                    kernel.encode_pack(inner, &mut pass, &w.norm, packed, c.embedding_length, batch);
                    dispatches += 1;
                }
                for (projection, dest) in projects[..3].iter().zip([&w.q, &w.k, &w.v]) {
                    if let Some((kernel, packed)) = packed_qkv.filter(|_| DenseQuant::accepts_attention(projection.matrix, batch)) {
                        kernel.encode_projection(inner, &mut pass, projection, &plan.uniforms, packed, dest, batch);
                    } else {
                        projection.encode_with_uniforms(inner, &mut pass, &plan.uniforms, &w.norm, dest);
                    }
                }
                if let Some(transform) = &layer.qwen_transform {
                    inner.dispatch_buffers(&mut pass, &k.append,
                        &[(0, step), (2, &self.rotary.buffer), (4, &w.q), (5, &w.k), (6, &w.v),
                          (7, storage), (9, transform)],
                        [c.head_count as u32, batch as u32, 1]);
                } else {
                    inner.dispatch_buffers(&mut pass, &k.append,
                        &[(0, step), (2, &self.rotary.buffer), (4, &w.q), (5, &w.k), (6, &w.v), (7, storage)],
                        [query_width.div_ceil(256) as u32, batch as u32, 1]);
                }
                pass.stage("causal attention");
                let target = if shards > 1 { &w.partials } else { &w.context };
                let attend = tiled.map(|t| &t.kernel).or(long_decode.map(|p| &p[0])).or(decode_attention).unwrap_or(&k.attend);
                let [output_binding, kv_binding] = tiled.map_or([3, 7], |t| t.output_kv_bindings);
                inner.dispatch_buffers(&mut pass, attend,
                    &[(0, step), (1, &w.q), (output_binding, target), (kv_binding, storage)],
                    DispatchGroups::CausalAttention(attention_grid));
                if shards > 1 {
                    pass.stage("attention merge");
                    inner.dispatch_buffers(&mut pass, long_decode.map_or(&k.merge, |p| &p[1]),
                        &[(0, step), (3, &w.context), (8, &w.partials)], [(batch * c.head_count) as u32, 1, 1]);
                }
                pass.stage("attention output");
                let output = &projects[3];
                if let Some((kernel, packed)) = signed.filter(|_| DenseQuant::accepts_attention(output.matrix, batch)) {
                    kernel.encode_pack(inner, &mut pass, &w.context, packed, query_width, batch);
                    kernel.encode_projection(inner, &mut pass, output, &plan.uniforms, packed, &w.projection, batch);
                    dispatches += 1;
                } else {
                    output.encode_with_uniforms(inner, &mut pass, &plan.uniforms, &w.context, &w.projection);
                }
                inner.dispatch_buffers(&mut pass, &k.residual, &[(0, step), (1, &w.projection), (3, &w.hidden)], columns);
                pass.stage("FFN gate/up");
                inner.dispatch_buffers(&mut pass, &k.normalize,
                    &[(0, step), (1, &w.hidden), (2, &layer.norms[1]), (3, &w.norm)], rows);
                if let (Some(banks), Some(experts), Some(scratch)) = (&layer.expert_banks, &self.experts, &w.experts) {
                    projects[4].encode_with_uniforms(inner, &mut pass, &plan.uniforms, &w.norm, &scratch.logits);
                    dispatches += experts.encode(inner, &mut pass, banks, scratch, step, &w.norm, &w.hidden, batch as u32);
                    dispatches += 10 + u64::from(shards > 1);
                } else {
                    let integer_gate = signed.filter(|(kernel, _)| {
                        layer.projections[4..6].iter().all(|&matrix| kernel.accepts_gate(matrix, batch))
                    });
                    if let Some((kernel, packed)) = integer_gate {
                        kernel.encode_pack(inner, &mut pass, &w.norm, packed, c.embedding_length, batch);
                        for (projection, dest) in projects[4..6].iter().zip([&w.gate, &w.up]) {
                            kernel.encode_projection(inner, &mut pass, projection, &plan.uniforms, packed, dest, batch);
                        }
                        dispatches += 1;
                    } else {
                        for (projection, dest) in projects[4..6].iter().zip([&w.gate, &w.up]) {
                            projection.encode_with_uniforms(inner, &mut pass, &plan.uniforms, &w.norm, dest);
                        }
                    }
                    inner.dispatch_buffers(&mut pass, &k.swiglu, &[(0, step), (1, &w.up), (3, &w.gate)],
                        [(c.feed_forward_length * batch).div_ceil(128) as u32, 1, 1]);
                    pass.stage("FFN down");
                    let down = &projects[6];
                    let integer_down = signed.filter(|(kernel, _)| kernel.accepts_down(down.matrix, batch));
                    if let Some((kernel, packed)) = integer_down {
                        kernel.encode_pack(inner, &mut pass, &w.gate, packed, c.feed_forward_length, batch);
                        kernel.encode_projection(inner, &mut pass, down, &plan.uniforms, packed, &w.projection, batch);
                        dispatches += 1;
                    } else {
                        down.encode_with_uniforms(inner, &mut pass, &plan.uniforms, &w.gate, &w.projection);
                    }
                    inner.dispatch_buffers(&mut pass, &k.residual, &[(0, step), (1, &w.projection), (3, &w.hidden)], columns);
                    dispatches += 14 + u64::from(shards > 1);
                }
                if split_prefill && (index + 1) % 8 == 0 && index + 1 < self.layers.len() {
                    let marks = pass.pause();
                    inner.submit_checked(Some(encoder))?;
                    inner.wait_for_queue()?;
                    encoder = inner.device.create_command_encoder(&Default::default());
                    pass = ProfiledPass::new(encoder.begin_compute_pass(&Default::default()), profile, marks);
                    submissions += 1;
                }
            }
            pass.stage("output");
            inner.dispatch_buffers(&mut pass, &k.normalize_last,
                &[(0, step), (1, &w.hidden), (2, &self.output_norm), (3, &w.norm)], [1, 1, 1]);
            dispatches += 1;
            if logit_bytes != 0 {
                plan.output.encode_with_uniforms(inner, &mut pass, &plan.uniforms, &w.norm, &w.logits);
                dispatches += 1;
            }
        }
        let recording = pass.take_recording();
        let dispatch_encode = encode_start.map(host_time::Clock::elapsed);
        let finish_start = trace_host.then(host_time::Clock::now);
        let marks = pass.finish();
        let pass_finish = finish_start.map(host_time::Clock::elapsed);
        encoder.copy_buffer_to_buffer(&w.norm, 0, &w.readback, 0, embedding_bytes);
        if logit_bytes != 0 {
            encoder.copy_buffer_to_buffer(&w.logits, 0, &w.readback, embedding_bytes, logit_bytes);
        }
        if let Some(profile) = profile { profile.resolve(&mut encoder, &marks); }
        let encode_ms = began.elapsed().as_secs_f64() * 1000.0;
        let submit_start = trace_host.then(host_time::Clock::now);
        let captured = if let Some((bundle, commands)) = native {
            self.replayed_native = true;
            bundle.replay(inner, commands, encoder)?;
            None
        } else if native_eligible {
            // Compare actual HAL dispatch count against the recorded operations
            // whose bindings will be retained through the submission.
            let commands = recording.as_ref().or_else(|| cached.map(|p| p.commands.as_ref()));
            let arguments = indirect.then_some((step, attention_grid));
            let captured = native_graph::Secondary::capture(inner, encoder, commands, shards as u32, arguments)?;
            if captured.is_none() { self.native_qwen_decode = false; }
            captured
        } else {
            inner.submit_checked(Some(encoder))?;
            None
        };
        let submission = submit_start.map(host_time::Clock::elapsed);
        let read_start = trace_host.then(host_time::Clock::now);
        let read_f32 = |bytes: &[u8], destination: &mut [f32]| -> io::Result<()> {
            for (word, dst) in bytes.chunks_exact(4).zip(destination) {
                let value = f32::from_le_bytes(word.try_into().expect("four-byte f32"));
                if !value.is_finite() {
                    return Err(io::Error::new(io::ErrorKind::InvalidData, "nonfinite dense Vulkan output"));
                }
                *dst = value;
            }
            Ok(())
        };
        inner.with_readback(&w.readback, embedding_bytes + logit_bytes, |bytes| {
            let (hidden, output) = bytes.split_at(embedding_bytes as usize);
            read_f32(hidden, embedding)?;
            if let Some(destination) = logits.take() { read_f32(output, destination)?; }
            Ok(())
        })?;
        if let Some(graph) = graph_start {
            let graph = graph.elapsed();
            let completed = CompletedToken { next_position: active, thread: std::thread::current().id(),
                session_id: session.session_id, clock: host_time::Clock::now() };
            let between_tokens = self.previous_profiled_token.as_ref().filter(|p| p.next_position == start
                && p.thread == completed.thread && p.session_id == completed.session_id)
                .and_then(|p| completed.clock.thread_ms_since(&p.clock));
            self.previous_profiled_token = Some(completed);
            if let Some(ms) = between_tokens {
                inner.stats.decode_token_intervals += 1;
                inner.stats.decode_interval_thread_cpu_ns += (ms * 1_000_000.0).round() as u64;
            }
            if let Some(ms) = graph.thread_ms {
                inner.stats.profiled_decode_steps += 1;
                inner.stats.decode_graph_thread_cpu_ns += (ms * 1_000_000.0).round() as u64;
            }
            if let (Some(commands), Some(finish), Some(submit), Some(read_start)) =
                (dispatch_encode, pass_finish, submission, read_start)
            {
                let readback = read_start.elapsed();
                eprintln!("Tule Elk Qwen decode host {}", serde_json::json!({
                    "start": start, "plan_enabled": self.cache_qwen_decode, "plan_hit": plan_hit,
                    "native_enabled": self.native_qwen_decode, "native_hit": native.is_some(),
                    "native_dynamic_shards": native.is_some_and(|(n, _)| n.dynamic_shards())
                        || captured.as_ref().is_some_and(|n| n.dynamic_shards()),
                    "native_captured": captured.is_some(),
                    "host_recorded_dispatches": if native.is_some() { 0 } else { dispatches },
                    "dispatches": dispatches, "new_bind_groups": if plan_hit { 0 } else { dispatches },
                    "dispatch_encode_ms": commands.wall_ms, "dispatch_thread_cpu_ms": commands.thread_ms,
                    "pass_finish_ms": finish.wall_ms, "pass_finish_thread_cpu_ms": finish.thread_ms,
                    "encode_ms": encode_ms, "submit_ms": submit.wall_ms, "submit_thread_cpu_ms": submit.thread_ms,
                    "readback_ms": readback.wall_ms, "readback_thread_cpu_ms": readback.thread_ms,
                    "wall_ms": graph.wall_ms, "graph_thread_cpu_ms": graph.thread_ms,
                    "between_tokens_thread_cpu_ms": between_tokens,
                    "queue_submits": submissions,
                }));
            }
        }
        if let Some(profile) = profile { profile.report(inner, &marks, start, batch, began, encode_ms, None, None)?; }
        if batch == 1 {
            inner.stats.resident_decode_steps += 1;
            inner.stats.resident_decode_plan_hits += u64::from(plan_hit);
            inner.stats.resident_decode_native_replays += u64::from(native.is_some());
            inner.stats.resident_decode_native_captures += u64::from(captured.is_some());
            inner.stats.resident_decode_submissions += submissions;
        }
        if let Some(cache) = decode_cache.as_deref_mut() {
            if let Some(commands) = recording {
                *cache = Some(QwenDecodePlan { layout, commands: Arc::new(commands), native: captured });
            } else if let (Some(plan), Some(new)) = (cache.as_mut(), captured) {
                plan.native = Some(new);
            }
        }
        drop(decode_cache);
        session.kv_binding_generation.store(binding_generation, Ordering::Relaxed);
        for (old, new) in session.kv.iter_mut().zip(grown) {
            if let Some(storage) = new { old.storage = Some(storage); }
        }
        inner.stats.dispatches += dispatches;
        if let Some(experts) = &self.experts {
            inner.stats.routed_gpu_steps += self.layers.len() as u64;
            if experts.uses_matrix(batch) {
                inner.stats.qwen_cooperative_expert_dispatches += 2 * self.layers.len() as u64;
            }
        }
        inner.stats.readbacks += 1;
        inner.stats.full_graph_submissions += submissions;
        inner.stats.activation_upload_bytes += batch as u64 * 4;
        inner.stats.activation_readback_bytes += embedding_bytes + logit_bytes;
        inner.stats.graph_control_upload_bytes += 64 + rotary.uploaded_bytes;
        Ok(())
    }
}

#[cfg(test)]
mod qwen_decode_plan_tests {
    use super::*;

    #[test]
    fn native_decode_requires_supported_hardware_and_respects_overrides() {
        use std::ffi::OsStr;
        let off = Some(OsStr::new("0"));
        let on = Some(OsStr::new("1"));
        assert!(use_native_replay(true, true, None, None));
        assert!(!use_native_replay(true, true, off, on));
        assert!(!use_native_replay(true, true, None, off));
        assert!(!use_native_replay(true, false, None, on));
        assert!(use_native_replay(true, false, on, None));
        assert!(!use_native_replay(false, true, on, None));
        assert!(!use_native_replay(true, true, Some(OsStr::new("invalid")), None));
    }

    #[test]
    fn a_fork_cannot_reuse_the_parent_bindings_or_keep_them_resident() {
        let session = || DenseSession {
            session_id: NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed),
            model_id: 1, batch_limit: 1, kv_row_bytes: 0, kv: Vec::new(),
            share_forks: false, fork: None, kv_binding_generation: Arc::new(AtomicU64::new(0)),
            decode_plan: Arc::new(Mutex::new(None)),
        };
        let parent = session();
        let child = session();
        let mut active = Weak::new();
        *parent.activate_decode_plan(&mut active) = Some(QwenDecodePlan {
            layout: DecodeLayout { kv_binding_generation: 0, subgroup_attention: true, long_attention: true, split: true, logits: true },
            commands: Arc::new(RecordedCommands::default()), native: None,
        });
        assert!(parent.activate_decode_plan(&mut active).is_some());
        assert!(child.activate_decode_plan(&mut active).is_none());
        assert!(parent.decode_plan.lock().unwrap().is_none());
        drop(child);
        assert!(active.upgrade().is_none());
    }

    #[test]
    fn dynamic_attention_shards_keep_qwens_query_head_groups() {
        let attention = DispatchGroups::CausalAttention([4, 64, 2]);
        assert_eq!(attention.resolve(None), [4, 64, 2]);
        assert_eq!(attention.resolve(Some(65)), [4, 65, 2]);
    }
}
