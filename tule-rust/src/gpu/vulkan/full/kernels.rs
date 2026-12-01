//! Kernels and immutable bindings for the resident GLM expert banks.
use super::super::{DispatchGroups, MatvecPipelines};
use super::{data_buffer, device_error, Config, DispatchSink, Inner, MatrixDescriptor};
use std::io;
use wgpu::{Buffer, BufferUsages as Usage, ComputePipeline};

const Q4_K: u32 = 12;
const Q6_K: u32 = 14;
const GROUPED_DISPATCH_BYTES: u64 = 3 * std::mem::size_of::<u32>() as u64;
const WIDE_DOWN_DISPATCH_OFFSET: u64 = 3 * GROUPED_DISPATCH_BYTES;
const EXACT_DOWN_DISPATCH_OFFSET: u64 = 4 * GROUPED_DISPATCH_BYTES;
pub(super) const GROUPED_ARGUMENT_BYTES: u64 = EXACT_DOWN_DISPATCH_OFFSET + GROUPED_DISPATCH_BYTES;
const WIDE_GATE_DISPATCH_OFFSET: u64 = 2 * GROUPED_DISPATCH_BYTES;
const WIDE_GATE_TILE_ROWS: usize = 8;
const WIDE_GATE_MIN_BATCH: u32 = 64;

pub(super) struct Experts {
    matrices: [MatrixDescriptor; 4],
    parameters: Buffer,
    kind: u32,
}

struct PackedExperts {
    gate: ComputePipeline,
    down: ComputePipeline,
    prefill: bool,
    rows: u32,
}

struct GroupedExperts {
    routes: ComputePipeline,
    gate: ComputePipeline,
    wide_gate: Option<ComputePipeline>,
    down_q6: Option<ComputePipeline>,
    down_exact: Option<ExactDown>,
    indexed: Option<IndexedGemm>,
}

struct IndexedGemm {
    pack: ComputePipeline,
    words_per_group: usize,
}

struct ExactDown {
    projection: ComputePipeline,
    wide: bool,
}

impl GroupedExperts {
    fn activations<'a>(
        &self,
        inner: &Inner,
        pass: &mut impl DispatchSink,
        input: &'a Buffer,
        staging: &'a Buffer,
        width: u32,
        rows: u32,
    ) -> &'a Buffer {
        let Some(indexed) = &self.indexed else { return input; };
        debug_assert_eq!(width % 512, 0);
        inner.dispatch_buffers(
            pass,
            &indexed.pack,
            &[(0, input), (1, staging)],
            [width / 512, rows, 1],
        );
        staging
    }
}

pub(super) struct Kernels {
    pub(super) embed: ComputePipeline,
    route: ComputePipeline,
    route_64: Option<ComputePipeline>,
    pub(super) add_dense: ComputePipeline,
    pub(super) add_experts: ComputePipeline,
    pub(super) normalize_last: ComputePipeline,
    pub(super) best_logits: ComputePipeline,
    pub(super) finish_greedy: ComputePipeline,
    pub(super) compact_logits: ComputePipeline,
    pub(super) gate: MatvecPipelines,
    pub(super) down: MatvecPipelines,
    pub(super) expert_arrays: bool,
    packed: Option<PackedExperts>,
    grouped: Option<GroupedExperts>,
}

impl Kernels {
    fn grouped_shape(config: &Config) -> bool {
        config.expert_count == 64
            && config.experts_used == 4
            && config.shared_experts == 1
            && config.expert_width == 1536
            && config.embedding_length == 2048
    }

    pub(super) fn grouped_for(&self, config: &Config, batch: u32) -> bool {
        self.grouped.is_some() && batch >= 16 && Self::grouped_shape(config)
    }

    pub(super) fn grouped_route_words(&self, config: &Config, batch: usize, slots: usize) -> usize {
        let experts = config.expert_count + 1;
        // A partially full tile adds at most one record per expert.
        let routed = batch * slots;
        let words = 1 + experts * batch + 5 * (routed.div_ceil(4) + experts);
        if self.grouped.as_ref().is_some_and(|grouped| {
            grouped.wide_gate.is_some() || grouped.down_exact.as_ref().is_some_and(|down| down.wide)
        }) {
            words + (WIDE_GATE_TILE_ROWS + 1) * (routed.div_ceil(WIDE_GATE_TILE_ROWS) + experts)
        } else {
            words
        }
    }

    pub(super) fn indexed_experts(&self) -> bool {
        self.grouped.as_ref().is_some_and(|grouped| grouped.indexed.is_some())
    }

    pub(super) fn indexed_scratch_words(&self, config: &Config) -> usize {
        self.grouped.as_ref().and_then(|grouped| grouped.indexed.as_ref())
            .map_or(0, |indexed| {
                let input = config.embedding_length;
                let intermediate = (config.experts_used + 1) * config.expert_width;
                input.max(intermediate) / 32 * indexed.words_per_group
            })
    }

    pub(super) fn new(inner: &Inner, config: &Config, needs_grouped_exact_down: bool) -> io::Result<Self> {
        let device = &inner.device;
        let kernel_validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = |name, source: &str| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
        };
        let pipeline = |module: &wgpu::ShaderModule, name: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module,
                entry_point: Some(name),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let matrix = shader(
            "GLM token embedding",
            concat!(
                include_str!("../../quant_matmul.wgsl"),
                include_str!("../quant_dot.wgsl")
            ),
        );
        let operation_source = if inner.subgroup_matvec {
            concat!(
                include_str!("../full_ops.wgsl"),
                include_str!("../full_route_subgroup.wgsl"),
                include_str!("../full_route_64.wgsl"),
            )
        } else {
            include_str!("../full_ops.wgsl")
        };
        let ops = shader("GLM full graph operations", operation_source);
        let expert_code = if inner.subgroup_matvec {
            concat!(
                include_str!("../full_expert_layout.wgsl"),
                include_str!("../full_experts.wgsl"),
                include_str!("../quant_dot.wgsl"),
                include_str!("../full_experts_subgroup.wgsl")
            )
        } else {
            concat!(
                include_str!("../full_expert_layout.wgsl"),
                include_str!("../full_experts.wgsl"),
                include_str!("../quant_dot.wgsl")
            )
        };
        let expert_arrays = inner
            .device
            .features()
            .contains(super::super::routed_matvec::RoutedMatvec::FEATURES);
        let weights = if expert_arrays {
            include_str!("../full_expert_array.wgsl")
        } else {
            include_str!("../full_expert_buffers.wgsl")
        };
        let binding_extension = if expert_arrays { "enable wgpu_binding_array;\n" } else { "" };
        let experts = shader("GLM resident experts", &format!("{binding_extension}{expert_code}\n{weights}"));
        let expert_layout = |grouped| {
            expert_arrays.then(|| {
                let entry = |binding, read_only, count| wgpu::BindGroupLayoutEntry {
                    binding,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count,
                };
                let mut entries = vec![
                    entry(0, true, std::num::NonZeroU32::new(4)),
                    entry(4, true, None),
                    entry(5, false, None),
                    entry(6, true, None),
                    entry(7, true, None),
                ];
                if grouped {
                    entries.push(entry(8, true, None));
                }
                let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                    label: Some("GLM expert-bank bindings"),
                    entries: &entries,
                });
                device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                    label: Some("GLM expert-bank layout"),
                    bind_group_layouts: &[Some(&group)],
                    immediate_size: 0,
                })
            })
        };
        let layout = expert_layout(false);
        let (gate, down) = if inner.subgroup_matvec {
            ("resident_gate_subgroup", "resident_down_subgroup")
        } else {
            ("resident_gate", "resident_down")
        };
        let packed_enabled =
            std::env::var_os("TULEELK_EXPERT_GEMV").is_none_or(|value| value != "generic");
        let packed = (packed_enabled && expert_arrays && inner.subgroup_matvec).then(|| {
            let workgroup = super::super::tuned_workgroup(device, inner.max_subgroup_size, "TULEELK_EXPERT_THREADS");
            let constants = [("packed_workgroup_size", f64::from(workgroup))];
            let module = shader(
                "GLM packed expert decode",
                concat!(
                    "enable wgpu_binding_array;\n",
                    include_str!("../full_expert_layout.wgsl"),
                    include_str!("../full_expert_array.wgsl"),
                    include_str!("../packed_q4_k.wgsl"),
                    include_str!("../full_experts_packed.wgsl"),
                ),
            );
            let packed_pipeline = |name| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: layout.as_ref(),
                    module: &module,
                    entry_point: Some(name),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &constants,
                        ..Default::default()
                    },
                    cache: None,
                })
            };
            PackedExperts {
                gate: packed_pipeline("packed_gate"),
                down: packed_pipeline("packed_down_q4"),
                prefill: std::env::var_os("TULEELK_EXPERT_PREFILL")
                    .is_some_and(|value| value == "packed"),
                rows: workgroup / 16,
            }
        });
        let grouped = if expert_arrays
            && inner.subgroup_matvec
            && device.limits().max_storage_buffers_per_shader_stage >= 9
            && Self::grouped_shape(config)
            && std::env::var_os("TULEELK_EXPERT_PREFILL")
                .is_none_or(|value| value != "generic" && value != "packed")
        {
            let internal_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
            let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let routes = shader(
                "GLM batched expert assignment",
                include_str!("../full_grouped_routes.wgsl"),
            );
            let module = shader(
                "GLM grouped expert prefill",
                &format!(
                    "{binding_extension}{expert_code}\n{weights}\n{}\n{}\n{}",
                    include_str!("../full_grouped_experts.wgsl"),
                    include_str!("../full_grouped_down.wgsl"),
                    include_str!("../full_grouped_wide_down.wgsl"),
                ),
            );
            let layout = expert_layout(true);
            let grouped_pipeline = |module: &wgpu::ShaderModule, name: &str| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout: layout.as_ref(),
                    module,
                    entry_point: Some(name),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            let planes = match std::env::var("TULEELK_EXPERT_PREFILL").as_deref() {
                Ok("indexed-q8") => Some(1),
                Ok("indexed-q16") => Some(2),
                Ok("indexed" | "matrix") => Some(3),
                Err(std::env::VarError::NotPresent) if inner.accelerated_packed_dot => Some(3),
                _ => None,
            };
            let indexed = planes.filter(|planes| {
                device.limits().max_compute_workgroup_storage_size >= 4 * 64 * (3 + 8 * *planes as u32) * 4
            }).and_then(|planes| {
                let internal_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
                let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                // Declare this independent override before the indexed module's dependent WGSL overrides.
                let indexed_module = shader(
                    "GLM indexed integer expert GEMM",
                    &format!(
                        "requires packed_4x8_integer_dot_product;\n{binding_extension}override GATE_CHANNEL_GROUPS: u32 = 1u;\n{expert_code}\n{weights}\n{}\n{}\n{}",
                        include_str!("../quant_k_words.wgsl"),
                        include_str!("../full_indexed_gemm.wgsl"),
                        include_str!("../full_indexed_gate_vector.wgsl")
                    ),
                );
                let pack = shader("GLM pack expert activations", include_str!("../pack_expert_activations.wgsl"));
                let limits = device.limits();
                let max_threads = limits.max_compute_workgroup_size_x
                    .min(limits.max_compute_invocations_per_workgroup);
                let configured_threads = |name| {
                    std::env::var(name).ok()
                        .and_then(|value| value.parse::<u32>().ok())
                        .filter(|&n| matches!(n, 64 | 128 | 256 | 512)
                            && n >= inner.max_subgroup_size && n <= max_threads)
                };
                let gate_override = configured_threads("TULEELK_INDEXED_THREADS");
                let gate_threads = gate_override
                    .unwrap_or(if max_threads >= 256 { 256 } else { 128 });
                let adapter = device.adapter_info();
                let strix_halo = (adapter.vendor, adapter.device) == (0x1002, 0x1586);
                // Strix Halo benefits from more output rows per Q6 workgroup.
                let default_down_threads = if gate_override.is_none() && max_threads >= 512 && strix_halo {
                    512
                } else {
                    gate_threads
                };
                let down_threads = configured_threads("TULEELK_INDEXED_DOWN_THREADS")
                    .unwrap_or(default_down_threads);
                let pack_constants = [("PLANES", planes as f64)];
                let gemm_constants = |threads| [("PLANES", planes as f64), ("LANES", f64::from(threads))];
                let indexed_pipeline = |module: &wgpu::ShaderModule, name: &str,
                                        layout: Option<&wgpu::PipelineLayout>, constants: &[(&str, f64)]| {
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(name), layout, module,
                        entry_point: Some(name),
                        compilation_options: wgpu::PipelineCompilationOptions { constants, ..Default::default() },
                        cache: None,
                    })
                };
                let pack = indexed_pipeline(&pack, "pack_expert_activations", None, &pack_constants);
                let indexed_gate = indexed_pipeline(
                    &indexed_module, "indexed_gate_up", layout.as_ref(), &gemm_constants(gate_threads),
                );
                let [down_planes, down_lanes] = gemm_constants(down_threads);
                let indexed_down = indexed_pipeline(
                    &indexed_module, "indexed_down", layout.as_ref(),
                    &[down_planes, down_lanes, ("FIXED_Q6_DOWN", f64::from(u32::from(strix_halo)))],
                );
                let q6_pair_requested = strix_halo && planes == 3 && std::env::var_os("TULEELK_INDEXED_Q6")
                    .is_none_or(|mode| mode == "paired-rows");
                let paired_down = q6_pair_requested.then(|| {
                    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
                    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let pipeline = indexed_pipeline(
                        &indexed_module, "indexed_q6_paired_rows", layout.as_ref(),
                        &[down_planes, down_lanes, ("INDEXED_PANEL_GROUPS", 48.0)],
                    );
                    let validation = pollster::block_on(validation.pop());
                    let internal = pollster::block_on(internal.pop());
                    if let Some(error) = validation.or(internal) {
                        eprintln!("Vulkan paired Q6 expert down unavailable ({error})");
                        None
                    } else {
                        eprintln!("Vulkan paired Q6 expert down selected");
                        Some(pipeline)
                    }
                }).flatten();
                let down_row_groups = if paired_down.is_some() { 2 } else { 1 };
                let indexed_down = paired_down.unwrap_or(indexed_down);
                let down_mode = std::env::var("TULEELK_EXPERT_DOWN").ok();
                let exact_down_enabled = down_mode.as_deref()
                    .map_or(strix_halo, |mode| matches!(mode, "grouped-exact" | "grouped-exact-wide"));
                let down_exact = (needs_grouped_exact_down && exact_down_enabled).then(|| {
                    let exact = |wide| {
                        let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
                        let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
                        let entry = if wide { "grouped_down_wide" } else { "grouped_down_q6" };
                        let threads = ("GROUPED_DOWN_THREADS", f64::from(down_threads));
                        let constants = [threads, ("GROUPED_DOWN_MIXED", 1.)];
                        let kernel = indexed_pipeline(
                            &module, entry, layout.as_ref(),
                            if wide { &constants[..1] } else { &constants },
                        );
                        let validation = pollster::block_on(validation.pop());
                        let internal = pollster::block_on(internal.pop());
                        if let Some(error) = validation.or(internal) {
                            eprintln!("Vulkan exact grouped Q4_K/Q6_K expert down unavailable ({error})");
                            None
                        } else {
                            eprintln!("Vulkan exact grouped Q4_K/Q6_K expert down selected, eight slots: {wide}");
                            Some(ExactDown { projection: kernel, wide })
                        }
                    };
                    let prefer_wide = down_mode.as_deref() == Some("grouped-exact-wide");
                    prefer_wide.then(|| exact(true)).flatten().or_else(|| exact(false))
                }).flatten();
                let exact_rows = if down_exact.as_ref().is_some_and(|down| !down.wide) { down_threads / 32 } else { 0 };
                let wide_down_rows = if down_exact.as_ref().is_some_and(|down| down.wide) { down_threads / 32 } else { 0 };
                let mut wide_gate_rows = 0;
                let wide_entry = match std::env::var("TULEELK_EXPERT_GATE").as_deref() {
                    Ok("wide") => Some(("indexed_gate_wide", 1u32)),
                    Ok("wide-vector") => Some(("indexed_gate_wide_vector", 1)),
                    Ok("wide-vector-two-rows") => Some(("indexed_gate_wide_vector", 2)),
                    Ok("wide-vector-four-rows") => Some(("indexed_gate_wide_vector", 4)),
                    Err(std::env::VarError::NotPresent) if strix_halo => Some(("indexed_gate_wide_vector", 4)),
                    _ => None,
                };
                let wide_gate = wide_entry.filter(|_| {
                    planes == 3 && limits.max_compute_workgroup_storage_size >= 2 * 64 * 27 * 16
                }).and_then(|(entry, row_groups)| {
                    let wide_internal_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
                    let wide_validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let threads = configured_threads("TULEELK_INDEXED_WIDE_GATE_THREADS")
                        .unwrap_or(if max_threads >= 512 { 512 } else { gate_threads });
                    let constants = [("PLANES", 3.0), ("PANELS", 2.0), ("LANES", f64::from(threads)),
                        ("GATE_CHANNEL_GROUPS", f64::from(row_groups))];
                    let constants = if entry == "indexed_gate_wide_vector" { &constants[..] } else { &constants[..3] };
                    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("GLM eight-slot indexed expert gate/up"),
                        layout: layout.as_ref(),
                        module: &indexed_module,
                        entry_point: Some(entry),
                        compilation_options: wgpu::PipelineCompilationOptions {
                            constants,
                            // stage_rows writes all elements consumed by either panel.
                            zero_initialize_workgroup_memory: false,
                        },
                        cache: None,
                    });
                    let validation = pollster::block_on(wide_validation_scope.pop());
                    let internal = pollster::block_on(wide_internal_scope.pop());
                    if let Some(error) = validation.or(internal) {
                        eprintln!("Vulkan eight-slot indexed expert gate/up unavailable ({error})");
                        None
                    } else {
                        wide_gate_rows = row_groups * (threads / 16);
                        eprintln!("Vulkan eight-slot indexed expert gate/up selected with {threads} threads ({entry}, {row_groups} channel groups)");
                        Some(pipeline)
                    }
                });
                let indexed_routes = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("GLM indexed expert routes and dispatch"),
                    layout: None,
                    module: &routes,
                    entry_point: Some("group_experts"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &[
                            ("GATE_PROJECTION_ROWS", f64::from(gate_threads / 8)),
                            ("DOWN_PROJECTION_ROWS", f64::from(down_row_groups * (down_threads / 8))),
                            ("EXACT_DOWN_PROJECTION_ROWS", f64::from(exact_rows)),
                            ("WIDE_GATE_PROJECTION_ROWS", f64::from(wide_gate_rows)),
                            ("WIDE_DOWN_PROJECTION_ROWS", f64::from(wide_down_rows)),
                        ],
                        ..Default::default()
                    },
                    cache: None,
                });
                let validation = pollster::block_on(validation_scope.pop());
                let internal = pollster::block_on(internal_scope.pop());
                if let Some(error) = validation.or(internal) {
                    eprintln!("Vulkan indexed integer expert GEMM unavailable ({error})");
                    None
                } else {
                    eprintln!("Vulkan indexed integer expert GEMM selected with {planes} activation byte plane(s), {gate_threads} gate/up threads and {down_threads} down threads");
                    let down_q6 = std::env::var_os("TULEELK_EXPERT_DOWN")
                        .is_none_or(|value| value != "generic").then_some(indexed_down);
                    if strix_halo && down_q6.is_some() {
                        eprintln!("Vulkan fixed geometry indexed Q6_K expert down selected");
                    }
                    Some(GroupedExperts {
                        routes: indexed_routes,
                        gate: indexed_gate,
                        wide_gate,
                        down_q6,
                        down_exact,
                        indexed: Some(IndexedGemm { pack, words_per_group: 2 + 8 * planes }),
                    })
                }
            });
            let routes = pipeline(&routes, "group_experts");
            let gate = grouped_pipeline(&module, "grouped_gate");
            let validation = pollster::block_on(validation_scope.pop());
            let internal = pollster::block_on(internal_scope.pop());
            if indexed.is_some() {
                indexed
            } else if let Some(error) = validation.or(internal) {
                eprintln!("Vulkan grouped expert prefill unavailable ({error})");
                None
            } else {
                let down_q6 = if std::env::var_os("TULEELK_EXPERT_DOWN")
                    .is_none_or(|value| value != "generic")
                {
                    let down_internal_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
                    let down_validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                    let down = grouped_pipeline(&module, "grouped_down_q6");
                    let validation = pollster::block_on(down_validation_scope.pop());
                    let internal = pollster::block_on(down_internal_scope.pop());
                    if let Some(error) = validation.or(internal) {
                        eprintln!("Vulkan grouped expert down unavailable ({error})");
                        None
                    } else {
                        Some(down)
                    }
                } else {
                    None
                };
                Some(GroupedExperts {
                    routes, gate, wide_gate: None, down_q6, down_exact: None, indexed: None,
                })
            }
        } else {
            None
        };
        let kernels = Self {
            embed: pipeline(&matrix, "embedding_rows"),
            route: pipeline(
                &ops,
                if inner.subgroup_matvec {
                    "route_subgroup"
                } else {
                    "route"
                },
            ),
            route_64: inner
                .router_vector
                .as_ref()
                .map(|_| pipeline(&ops, "route_64")),
            add_dense: pipeline(&ops, "add_dense"),
            add_experts: pipeline(&ops, "add_experts"),
            normalize_last: pipeline(&ops, "normalize_last"),
            best_logits: pipeline(&ops, "best_logits"),
            finish_greedy: pipeline(&ops, "finish_greedy"),
            compact_logits: pipeline(&ops, "compact_logits"),
            gate: MatvecPipelines::new(device, &experts, layout.as_ref(), gate),
            down: MatvecPipelines::new(device, &experts, layout.as_ref(), down),
            expert_arrays,
            packed,
            grouped,
        };
        if let Some(error) = pollster::block_on(kernel_validation_scope.pop()) {
            return Err(device_error(format!(
                "Vulkan full GLM graph compilation failed: {error}"
            )));
        }
        Ok(kernels)
    }

    pub(super) fn route(&self, config: &Config, batch: u32) -> &ComputePipeline {
        if batch == 1
            && config.embedding_length == 2048
            && config.expert_count == 64
            && config.experts_used == 4
        {
            return self.route_64.as_ref().unwrap_or(&self.route);
        }
        &self.route
    }
}

impl Experts {
    pub(super) fn grouped_exact_down(matrices: [MatrixDescriptor; 2]) -> bool {
        let kinds = matrices.map(|matrix| matrix.kind);
        kinds.contains(&Q4_K) && kinds.iter().all(|&kind| matches!(kind, Q4_K | Q6_K))
    }

    pub(super) fn encode_grouped(
        &self,
        inner: &Inner,
        pass: &mut impl DispatchSink,
        kernels: &Kernels,
        config: &Config,
        batch: u32,
        shape: &Buffer,
        input: &Buffer,
        packed: &Buffer,
        output: &Buffer,
        picks: &Buffer,
        routes: &Buffer,
        arguments: &Buffer,
    ) -> bool {
        let Some(grouped) = kernels
            .grouped
            .as_ref()
            .filter(|_| self.kind == Q4_K && kernels.grouped_for(config, batch))
        else {
            return false;
        };
        inner.dispatch_buffers(
            pass,
            &grouped.routes,
            &[(0, shape), (1, picks), (2, routes), (3, arguments)],
            [1, 1, 1],
        );
        let activations = grouped.activations(inner, pass, input, packed, config.embedding_length as u32, batch);
        let (gate, offset) = match grouped.wide_gate.as_ref().filter(|_| batch >= WIDE_GATE_MIN_BATCH) {
            Some(gate) => (gate, WIDE_GATE_DISPATCH_OFFSET),
            None => (&grouped.gate, 0),
        };
        self.encode_grouped_projection(
            inner, pass, gate, activations, output, picks, routes, arguments, offset,
        );
        true
    }

    /// Reuse the route map from grouped gate/up, returning the extra dispatch count.
    pub(super) fn encode_grouped_down(
        &self,
        inner: &Inner,
        pass: &mut impl DispatchSink,
        kernels: &Kernels,
        batch: u32,
        slots: u32,
        input: &Buffer,
        packed: &Buffer,
        output: &Buffer,
        picks: &Buffer,
        routes: &Buffer,
        arguments: &Buffer,
    ) -> Option<u64> {
        let grouped = kernels.grouped.as_ref()?;
        if self.kind != Q6_K {
            let down = grouped.down_exact.as_ref()
                .filter(|_| Self::grouped_exact_down([self.matrices[0], self.matrices[1]]))?;
            let offset = if down.wide { WIDE_DOWN_DISPATCH_OFFSET } else { EXACT_DOWN_DISPATCH_OFFSET };
            self.encode_grouped_projection(
                inner, pass, &down.projection, input, output, picks, routes, arguments, offset,
            );
            return Some(0);
        }
        let down = grouped.down_q6.as_ref()?;
        let width = self.matrices[0].width as u32;
        let activations = grouped.activations(inner, pass, input, packed, width, batch * slots);
        self.encode_grouped_projection(
            inner, pass, down, activations, output, picks, routes, arguments, GROUPED_DISPATCH_BYTES,
        );
        Some(u64::from(grouped.indexed.is_some()))
    }

    fn encode_grouped_projection(
        &self,
        inner: &Inner,
        pass: &mut impl DispatchSink,
        pipeline: &ComputePipeline,
        input: &Buffer,
        output: &Buffer,
        picks: &Buffer,
        routes: &Buffer,
        arguments: &Buffer,
        offset: u64,
    ) {
        let weights = self
            .matrices
            .map(|matrix| inner.matrices[&matrix].buffer_binding());
        let data = [
            (4, input),
            (5, output),
            (6, picks),
            (7, &self.parameters),
            (8, routes),
        ];
        inner.dispatch_resources(
            pass,
            pipeline,
            std::iter::once((0, wgpu::BindingResource::BufferArray(&weights)))
                .chain(data.map(|(i, buffer)| (i, buffer.as_entire_binding()))),
            DispatchGroups::Indirect { arguments: arguments.clone(), offset },
        );
    }

    pub(super) fn new(
        inner: &Inner,
        config: &Config,
        matrices: [MatrixDescriptor; 4],
        down: bool,
    ) -> io::Result<Self> {
        let mut fields = Vec::with_capacity(20);
        for (index, matrix) in matrices.iter().enumerate() {
            let count = if index % 2 == 0 {
                1
            } else {
                config.expert_count
            };
            let row = matrix.encoded_row_bytes()?;
            fields.extend([
                matrix.width as u32,
                (matrix.height / count) as u32,
                row as u32,
                matrix.kind,
            ]);
        }
        fields.extend([
            (config.experts_used + 1) as u32,
            (config.expert_width * config.shared_experts) as u32,
            config.embedding_length as u32,
            0,
        ]);
        let parameters = data_buffer(
            inner,
            "GLM immutable expert bank geometry",
            &fields
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
            Usage::STORAGE,
        )?;
        let used = if down { &matrices[..2] } else { &matrices[..] };
        let kind = used[0].kind;
        Ok(Self {
            matrices,
            parameters,
            kind: if used.iter().all(|p| p.kind == kind) {
                kind
            } else {
                u32::MAX
            },
        })
    }

    pub(super) fn encode(
        &self,
        inner: &Inner,
        pass: &mut impl DispatchSink,
        kernels: &Kernels,
        down: bool,
        input: &Buffer,
        output: &Buffer,
        picks: &Buffer,
        groups: [u32; 3],
    ) {
        let weights = self.matrices.map(|m| &inner.matrices[&m]);
        // Complete Q4_K blocks also guarantee vec4-aligned input rows.
        let shared = self.matrices[0];
        let tuned_prefill = groups[1] >= 16
            && matches!(
                (down, shared.width, shared.height),
                (false, 2048, 1536) | (true, 1536, 2048)
            );
        let packed = kernels
            .packed
            .as_ref()
            .filter(|packed| {
                (groups[1] == 1 || packed.prefill && tuned_prefill) && self.kind == Q4_K
            })
            .map(|pipelines| {
                (
                    if down {
                        &pipelines.down
                    } else {
                        &pipelines.gate
                    },
                    pipelines.rows,
                )
            });
        let (pipeline, groups) = match packed {
            Some((pipeline, rows)) => (
                pipeline,
                [groups[0].div_ceil(rows / 4), groups[1], groups[2]],
            ),
            None => (
                if down { &kernels.down } else { &kernels.gate }.select(self.kind),
                groups,
            ),
        };
        let activations = [(4, input), (5, output), (6, picks), (7, &self.parameters)];
        if kernels.expert_arrays {
            let weights = weights.map(|matrix| matrix.buffer_binding());
            inner.dispatch_resources(
                pass,
                pipeline,
                std::iter::once((0, wgpu::BindingResource::BufferArray(&weights)))
                    .chain(activations.map(|(i, b)| (i, b.as_entire_binding()))),
                groups,
            );
        } else {
            inner.dispatch_resources(
                pass,
                pipeline,
                weights
                    .into_iter()
                    .enumerate()
                    .map(|(i, matrix)| (i as u32, matrix.binding()))
                    .chain(activations.map(|(i, b)| (i, b.as_entire_binding()))),
                groups,
            );
        }
    }
}
