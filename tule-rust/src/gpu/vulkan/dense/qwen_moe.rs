//! Resident Qwen3 MoE FFN. Keep the selected slots on-device and reuse the
//! native GGUF expert kernels used by the GLM graph. Qwen has no shared slot.
use super::{buffer, data_buffer, Buffer, ComputePipeline, Inner, MatrixDescriptor, Usage};
use crate::gpu::vulkan::full::profile::ProfiledPass;
use crate::gpu::vulkan::{optional_pipeline, DispatchGroups, DispatchSink, ResidentMatrix};
use crate::model::Config;
use std::io;

const EXPERTS: usize = 128;
const TOP: usize = 8;
const MATRIX_SLOTS: usize = 32;

pub(super) struct Attention {
    pub(super) kernel: ComputePipeline,
    pub(super) positions: usize,
    pub(super) output_kv_bindings: [u32; 2],
}

#[allow(unsafe_code)]
fn row_attention(inner: &Inner) -> Option<Attention> {
    let device = &inner.device;
    let limits = device.limits();
    if !device.features().contains(wgpu::Features::PASSTHROUGH_SHADERS)
        || limits.max_compute_workgroup_storage_size < 32 * 1024
        || limits.max_compute_invocations_per_workgroup < 256
        || limits.max_compute_workgroup_size_x < 256
    {
        return None;
    }

    let kernel = optional_pipeline(device, "Qwen subgroup prefill attention", || {
        // Native SPIR-V uses contiguous descriptor numbers. The portable
        // shader uses the same step, query, output and history buffers.
        let entries = [0, 1, 2, 3].map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: match binding {
                    0 => wgpu::BufferBindingType::Uniform,
                    2 => wgpu::BufferBindingType::Storage { read_only: false },
                    _ => wgpu::BufferBindingType::Storage { read_only: true },
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        });
        let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Qwen attention buffers"), entries: &entries,
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Qwen attention layout"), bind_group_layouts: &[Some(&group)], immediate_size: 0,
        });
        // The resident graph qualifies 8:1 GQA, head width 128 and FP16 KV.
        // Device setup checks the FP16/F32 cooperative shape and subgroup size.
        let module = unsafe {
            device.create_shader_module_passthrough(wgpu::include_spirv_raw!("qwen_moe/row_attention.spv"))
        };
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Qwen subgroup prefill attention"), layout: Some(&layout),
            module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None,
        })
    })?;
    eprintln!("Tule Elk selected subgroup Qwen prefill attention");
    Some(Attention { kernel, positions: 8, output_kv_bindings: [2, 3] })
}

pub(super) fn tiled_attention(inner: &Inner, half_kv: bool) -> Option<Attention> {
    if inner.dense_gemm.is_none()
        || std::env::var_os("TULEELK_QWEN_MOE_ATTENTION").is_some_and(|v| v == "f32")
    {
        return None;
    }
    if half_kv && std::env::var_os("TULEELK_QWEN_MOE_ATTENTION").is_none_or(|v| v == "row") {
        if let Some(attention) = row_attention(inner) { return Some(attention); }
    }
    portable_tiled_attention(inner, half_kv)
}

fn portable_tiled_attention(inner: &Inner, half_kv: bool) -> Option<Attention> {
    let device = &inner.device;
    let limits = device.limits();
    let tiles = if limits.max_compute_invocations_per_workgroup >= 256
        && limits.max_compute_workgroup_size_x >= 256
        && limits.max_compute_workgroup_storage_size >= 44_544
        && std::env::var_os("TULEELK_QWEN_MOE_ATTENTION").is_none_or(|v| v != "narrow")
    {
        2
    } else {
        1
    };
    optional_pipeline(device, "Qwen MoE tiled prefill attention", || {
        let module = super::kv_module(
            device,
            "Qwen MoE tiled attention",
            half_kv,
            true,
            include_str!("qwen_moe_attention.wgsl"),
        );
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Qwen tiled causal attention"),
            layout: None,
            module: &module,
            entry_point: Some("attend_qwen_moe"),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &[("QUERY_TILES", tiles as f64)],
                ..Default::default()
            },
            cache: None,
        })
    })
    .map(|kernel| Attention {
        kernel,
        positions: 2 * tiles,
        output_kv_bindings: [3, 7],
    })
}

pub(super) struct ExpertBanks {
    gate: MatrixDescriptor,
    down: MatrixDescriptor,
    // These handles preserve the buffer and its exact mapped range. Expert
    // selection uses an index inside each permanent bank on the GPU.
    resident: [ResidentMatrix; 3],
    gate_shape: Buffer,
    down_shape: Buffer,
}

impl ExpertBanks {
    pub(super) fn bytes(&self) -> u64 {
        self.gate_shape.size() + self.down_shape.size()
    }

    pub(super) fn new(
        inner: &Inner,
        c: &Config,
        [gate, up, down]: [MatrixDescriptor; 3],
    ) -> io::Result<Self> {
        let resident = |matrix| inner.matrices.get(&matrix).cloned()
            .ok_or_else(|| io::Error::other("Qwen expert bank missing after resident preload"));
        let geometry = |first: MatrixDescriptor, second: MatrixDescriptor| {
            let mut fields = Vec::with_capacity(20);
            // The common kernels accept two gate and two up banks. Both slot
            // classes reference the same original tensor in the Qwen layout.
            for m in [first, first, second, second] {
                fields.extend([
                    m.width as u32,
                    (m.height / EXPERTS) as u32,
                    m.encoded_row_bytes()? as u32,
                    m.kind,
                ]);
            }
            fields.extend([
                TOP as u32,
                c.feed_forward_length as u32,
                c.embedding_length as u32,
                0,
            ]);
            data_buffer(
                inner,
                "Qwen expert bank geometry",
                bytemuck::cast_slice(&fields),
                Usage::STORAGE,
            )
        };
        Ok(Self {
            gate,
            down,
            resident: [resident(gate)?, resident(up)?, resident(down)?],
            gate_shape: geometry(gate, up)?,
            down_shape: geometry(down, down)?,
        })
    }
}

pub(super) struct ExpertScratch {
    pub(super) logits: Buffer,
    picks: Buffer,
    routes: Buffer,
    arguments: Buffer,
    gate: Buffer,
    down: Buffer,
    packed: Option<Buffer>,
}

impl ExpertScratch {
    pub(super) fn new(inner: &Inner, c: &Config, batch: usize, indexed: bool) -> io::Result<Self> {
        let slots = batch * TOP;
        let map_words = |size| (size + 1) * (slots.div_ceil(size) + EXPERTS);
        let tile_words = map_words(4).max(map_words(MATRIX_SLOTS));
        let alloc = |name, width, rows| {
            buffer(
                inner,
                name,
                inner.activation_bytes(width, rows)?,
                Usage::STORAGE,
            )
        };
        Ok(Self {
            packed: indexed
                .then(|| {
                    alloc(
                        "Qwen packed expert activations",
                        c.embedding_length.max(c.feed_forward_length * TOP) / 32 * PACK_WORDS,
                        batch,
                    )
                })
                .transpose()?,
            logits: alloc("Qwen router scores", EXPERTS, batch)?,
            picks: alloc("Qwen selected IDs and weights", 2, slots)?,
            routes: alloc(
                "Qwen grouped expert slots",
                1 + EXPERTS * batch + tile_words,
                1,
            )?,
            arguments: buffer(
                inner,
                "Qwen grouped dispatch sizes",
                24,
                Usage::STORAGE | Usage::INDIRECT,
            )?,
            gate: alloc("Qwen expert SwiGLU", c.feed_forward_length, slots)?,
            down: alloc("Qwen weighted expert outputs", c.embedding_length, slots)?,
        })
    }

    pub(super) fn bytes(&self) -> u64 {
        [
            &self.logits,
            &self.picks,
            &self.routes,
            &self.arguments,
            &self.gate,
            &self.down,
        ]
        .iter()
        .map(|b| b.size())
        .sum::<u64>()
            + self.packed.as_ref().map_or(0, Buffer::size)
    }
}

const PACK_PLANES: usize = 3;
const PACK_WORDS: usize = 2 + 8 * PACK_PLANES;

struct Indexed {
    pack: ComputePipeline,
    matrix: Option<MatrixKernels>,
    gate: ComputePipeline,
    down_q4: ComputePipeline,
    down_q6: ComputePipeline,
}

const MATRIX_PLANES: usize = 2;

struct MatrixKernels {
    pack: ComputePipeline,
    group: ComputePipeline,
    gate: ComputePipeline,
    down_q4: ComputePipeline,
    down_q6: ComputePipeline,
}

const WGSL_BINDINGS: [u32; 7] = [0, 1, 4, 5, 6, 7, 8];
// Native SPIR-V bypasses wgpu's WGSL descriptor remapping. Contiguous
// binding numbers keep Rust and the Vulkan shader layout identical.
const NATIVE_BINDINGS: [u32; 7] = [0, 1, 2, 3, 4, 5, 6];

fn projection_layout(dev: &wgpu::Device, binding_ids: [u32; 7]) -> wgpu::PipelineLayout {
    let entries = binding_ids.map(|binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage {
                read_only: binding != binding_ids[3],
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    });
    let bindings = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Qwen expert projections"),
        entries: &entries,
    });
    dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Qwen expert projection layout"),
        bind_group_layouts: &[Some(&bindings)],
        immediate_size: 0,
    })
}

impl MatrixKernels {
    #[allow(unsafe_code)]
    fn new(inner: &Inner, ops: &wgpu::ShaderModule) -> Option<Self> {
        if !inner.qwen_expert_matrix { return None; }
        let dev = &inner.device;
        optional_pipeline(dev, "Qwen signed INT8 expert matrices", || {
            let layout = projection_layout(dev, NATIVE_BINDINGS);
            let build = |name, shader| {
                // The adapter query verifies signed 16x16x16 support, subgroup
                // width and LDS limits. The graph restricts matrix types and
                // dimensions and the grouping pass pads every sparse tile.
                let module = unsafe { dev.create_shader_module_passthrough(shader) };
                dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name), layout: Some(&layout), module: &module, entry_point: Some("main"),
                    compilation_options: Default::default(), cache: None,
                })
            };
            let pack = dev.create_shader_module(wgpu::include_wgsl!("../pack_expert_activations.wgsl"));
            Self {
                pack: dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("Qwen matrix activation packing"), layout: None, module: &pack,
                    entry_point: Some("pack_expert_activations"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &[("PLANES", MATRIX_PLANES as f64)], ..Default::default()
                    }, cache: None,
                }),
                group: dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("Qwen cooperative expert groups"), layout: None, module: ops,
                    entry_point: Some("group_routes"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &[("TILE_SLOTS", MATRIX_SLOTS as f64), ("GATE_ROWS", 32.), ("DOWN_ROWS", 64.)],
                        ..Default::default()
                    }, cache: None,
                }),
                gate: build("Qwen matrix Q4_K gate/up", wgpu::include_spirv_raw!("qwen_moe/gate.spv")),
                down_q4: build("Qwen matrix Q4_K down", wgpu::include_spirv_raw!("qwen_moe/down_q4.spv")),
                down_q6: build("Qwen matrix Q6_K down", wgpu::include_spirv_raw!("qwen_moe/down_q6.spv")),
            }
        })
    }
}

pub(super) struct ExpertKernels {
    indexed: Option<Indexed>,
    select: ComputePipeline,
    group: ComputePipeline,
    gate: ComputePipeline,
    down_q4: ComputePipeline,
    down_q6: ComputePipeline,
    grouped_gate: ComputePipeline,
    grouped_down: ComputePipeline,
    add: ComputePipeline,
}

impl ExpertKernels {
    pub(super) fn indexed(&self) -> bool {
        self.indexed.is_some()
    }

    fn matrix(&self, batch: usize) -> Option<&MatrixKernels> {
        self.indexed.as_ref()?.matrix.as_ref().filter(|_| batch >= 256)
    }

    pub(super) fn uses_matrix(&self, batch: usize) -> bool {
        self.matrix(batch).is_some()
    }

    pub(super) fn new(inner: &Inner) -> Option<Self> {
        let dev = &inner.device;
        optional_pipeline(dev, "resident Qwen experts", || {
            let ops = dev.create_shader_module(wgpu::include_wgsl!("qwen_moe.wgsl"));
            macro_rules! expert_source {
                ($prefix:literal, $($extra:expr),*) => {concat!(
                    $prefix,
                    "@group(0) @binding(0) var<storage, read> weights: array<u32>;\n",
                    "@group(0) @binding(1) var<storage, read> up: array<u32>;\n",
                    "fn weight_word(bank: u32, index: u32) -> u32 { if bank < 2u { return weights[index]; } return up[index]; }\n",
                    include_str!("../full_expert_layout.wgsl"),
                    include_str!("../full_experts.wgsl"),
                    include_str!("../quant_dot.wgsl"),
                    include_str!("../full_experts_subgroup.wgsl"),
                    include_str!("../packed_q4_k.wgsl"),
                    include_str!("../full_experts_packed.wgsl"),
                    $($extra),*
                )}
            }
            let experts = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Qwen expert GGUF projections"),
                source: wgpu::ShaderSource::Wgsl(
                    expert_source!(
                        "",
                        include_str!("../full_grouped_experts.wgsl"),
                        include_str!("../full_grouped_down.wgsl")
                    )
                    .into(),
                ),
            });
            let layout = projection_layout(dev, WGSL_BINDINGS);
            let pipeline = |module, layout, name, constants| {
                dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(name),
                    layout,
                    module,
                    entry_point: Some(name),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants,
                        ..Default::default()
                    },
                    cache: None,
                })
            };
            let indexed = (inner.accelerated_packed_dot
                && dev.limits().max_compute_workgroup_storage_size
                    >= (64 * (PACK_WORDS + 1) * 16) as u32
                && std::env::var_os("TULEELK_QWEN_MOE_EXPERTS").is_none_or(|v| v != "f32"))
            .then(|| {
                optional_pipeline(dev, "Qwen indexed expert GEMM", || {
                    let mat = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("Qwen indexed expert GEMM"),
                        source: wgpu::ShaderSource::Wgsl(
                            expert_source!(
                                "requires packed_4x8_integer_dot_product;\n",
                                include_str!("../quant_k_words.wgsl"),
                                include_str!("../full_indexed_gemm.wgsl")
                            )
                            .into(),
                        ),
                    });
                    let pack = dev.create_shader_module(wgpu::include_wgsl!(
                        "../pack_expert_activations.wgsl"
                    ));
                    let build = |module, layout, name, constants: &[(&str, f64)]| {
                        dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                            label: Some(name),
                            layout,
                            module,
                            entry_point: Some(name),
                            compilation_options: wgpu::PipelineCompilationOptions {
                                constants,
                                ..Default::default()
                            },
                            cache: None,
                        })
                    };
                    let planes = ("PLANES", PACK_PLANES as f64);
                    let lanes = ("LANES", 256.);
                    let down_width = ("INDEXED_PANEL_GROUPS", 24.);
                    Indexed {
                        pack: build(&pack, None, "pack_expert_activations", &[planes]),
                        matrix: MatrixKernels::new(inner, &ops),
                        gate: build(&mat, Some(&layout), "indexed_gate_up", &[planes, lanes]),
                        down_q4: build(
                            &mat,
                            Some(&layout),
                            "indexed_down",
                            &[planes, lanes, down_width, ("Q4_DOWN", 1.)],
                        ),
                        down_q6: build(
                            &mat,
                            Some(&layout),
                            "indexed_down",
                            &[planes, lanes, down_width],
                        ),
                    }
                })
            })
            .flatten();
            let projection_rows = if indexed.is_some() { 32.0 } else { 4.0 };
            let group = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Qwen expert grouping"),
                layout: None,
                module: &ops,
                entry_point: Some("group_routes"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[
                        ("GATE_ROWS", projection_rows),
                        ("DOWN_ROWS", projection_rows),
                    ],
                    ..Default::default()
                },
                cache: None,
            });
            Self {
                select: pipeline(&ops, None, "top_eight", &[]),
                group,
                indexed,
                add: pipeline(&ops, None, "add_routed", &[]),
                gate: pipeline(&experts, Some(&layout), "packed_gate", &[]),
                down_q4: pipeline(&experts, Some(&layout), "packed_down_q4", &[]),
                down_q6: pipeline(
                    &experts,
                    Some(&layout),
                    "resident_down_subgroup",
                    &[("projection_kind", 14.)],
                ),
                grouped_gate: pipeline(&experts, Some(&layout), "grouped_gate", &[]),
                grouped_down: pipeline(
                    &experts,
                    Some(&layout),
                    "grouped_down_q6",
                    &[("GROUPED_DOWN_MIXED", 1.)],
                ),
            }
        })
    }

    pub(super) fn encode(
        &self,
        inner: &Inner,
        pass: &mut ProfiledPass<'_, '_>,
        banks: &ExpertBanks,
        w: &ExpertScratch,
        step: &Buffer,
        norm: &Buffer,
        hidden: &Buffer,
        batch: u32,
    ) -> u64 {
        pass.stage("router top-k");
        inner.dispatch_buffers(
            pass,
            &self.select,
            &[(1, &w.logits), (2, &w.picks)],
            [batch, 1, 1],
        );
        let grouped = batch >= 16;
        let matrix = self.matrix(batch as usize);
        if grouped {
            inner.dispatch_buffers(
                pass,
                matrix.map_or(&self.group, |m| &m.group),
                &[(0, step), (2, &w.picks), (3, &w.routes), (4, &w.arguments)],
                [1, 1, 1],
            );
        }
        let projection = |pass: &mut ProfiledPass<'_, '_>,
                          pipeline: &ComputePipeline,
                          weights: [&ResidentMatrix; 2],
                          shape: &Buffer,
                          input: &Buffer,
                          output: &Buffer,
                          groups: DispatchGroups| {
            let ids = if matrix.is_some() { NATIVE_BINDINGS } else { WGSL_BINDINGS };
            inner.dispatch_resources(
                pass,
                pipeline,
                [
                    (ids[0], weights[0].binding()),
                    (ids[1], weights[1].binding()),
                    (ids[2], input.as_entire_binding()),
                    (ids[3], output.as_entire_binding()),
                    (ids[4], w.picks.as_entire_binding()),
                    (ids[5], shape.as_entire_binding()),
                    (ids[6], w.routes.as_entire_binding()),
                ],
                groups,
            );
        };
        let groups = |rows: usize, offset| {
            if grouped {
                DispatchGroups::Indirect {
                    arguments: w.arguments.clone(),
                    offset,
                }
            } else {
                [rows as u32, batch, TOP as u32].into()
            }
        };
        let indexed = self
            .indexed
            .as_ref()
            .zip(w.packed.as_ref())
            .filter(|_| grouped);
        pass.stage("expert gate/up");
        let (gate, input) = if let Some((kernels, packed)) = indexed {
            inner.dispatch_buffers(
                pass,
                matrix.map_or(&kernels.pack, |m| &m.pack),
                &[(0, norm), (1, packed)],
                [(banks.gate.width / 512) as u32, batch, 1],
            );
            (matrix.map_or(&kernels.gate, |m| &m.gate), packed)
        } else if grouped {
            (&self.grouped_gate, norm)
        } else {
            (&self.gate, norm)
        };
        projection(
            pass,
            gate,
            [&banks.resident[0], &banks.resident[1]],
            &banks.gate_shape,
            input,
            &w.gate,
            groups(banks.gate.height / EXPERTS / 8, 0),
        );
        pass.stage("expert down");
        let (down, rows, input) = if let Some((kernels, packed)) = indexed {
            // Treat all eight slots as a contiguous row. This also packs
            // 768-column activations, whose individual row is 1.5 workgroups.
            inner.dispatch_buffers(
                pass,
                matrix.map_or(&kernels.pack, |m| &m.pack),
                &[(0, &w.gate), (1, packed)],
                [(banks.down.width * TOP / 512) as u32, batch, 1],
            );
            (
                if banks.down.kind == 12 {
                    matrix.map_or(&kernels.down_q4, |m| &m.down_q4)
                } else {
                    matrix.map_or(&kernels.down_q6, |m| &m.down_q6)
                },
                32,
                packed,
            )
        } else if grouped {
            (&self.grouped_down, 4, &w.gate)
        } else if banks.down.kind == 12 {
            (&self.down_q4, 8, &w.gate)
        } else {
            (&self.down_q6, 4, &w.gate)
        };
        projection(
            pass,
            down,
            [&banks.resident[2]; 2],
            &banks.down_shape,
            input,
            &w.down,
            groups(banks.down.height / EXPERTS / rows, 12),
        );
        inner.dispatch_buffers(
            pass,
            &self.add,
            &[(0, step), (5, &w.down), (6, hidden)],
            [(banks.down.height / EXPERTS).div_ceil(128) as u32, batch, 1],
        );
        4 + u64::from(grouped) + 2 * u64::from(indexed.is_some())
    }
}

#[cfg(test)]
mod tests;
