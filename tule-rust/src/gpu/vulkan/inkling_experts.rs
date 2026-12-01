//! Execute selected Inkling expert rows together while the intermediate activations stay on-device.
use super::{
    Inner, MatrixDescriptor, VulkanBackend, WeightSource, buffer_range, invalid, optional_pipeline,
    write_rows,
};
use std::{
    collections::{HashMap, HashSet},
    io,
    num::NonZeroU32,
    ops::Range,
    sync::Arc,
};
use wgpu::{Buffer, BufferUsages, ComputePipeline, Device, PipelineLayout, ShaderModule};

pub(super) mod prefill;
pub(super) mod prompt_bridge;
pub(super) mod resident;
#[cfg(test)]
mod tests;

const BANKS: usize = 16;
const HEADER_WORDS: usize = 12;
const TILE_TOKENS: usize = 8;
const BASE_SHADER: &str = concat!(
    "enable wgpu_binding_array; const BANK_COUNT = 16u;\n",
    include_str!("inkling_experts.wgsl"),
    include_str!("quant_dot.wgsl")
);
macro_rules! router_shader {
    ($entry:literal, $($math:literal),+) => {
        concat!($(include_str!($math),)+ include_str!("inkling_experts/router.wgsl"), include_str!($entry))
    };
}
const SELECT_SHADER: &str = router_shader!("inkling_experts/select.wgsl", "inkling_experts/router_native.wgsl");
const COMPACT_SHADER: &str = router_shader!("inkling_experts/compact.wgsl", "inkling_experts/router_native.wgsl");
const DETERMINISTIC_SELECT_SHADER: &str = router_shader!(
    "inkling_experts/select.wgsl", "inkling_host_exp.wgsl", "inkling_experts/router_deterministic.wgsl"
);
const DETERMINISTIC_COMPACT_SHADER: &str = router_shader!(
    "inkling_experts/compact.wgsl", "inkling_host_exp.wgsl", "inkling_experts/router_deterministic.wgsl"
);

fn router_math_supported(device: &Device) -> bool {
    !crate::inkling::deterministic_router() || device.features().contains(wgpu::Features::SHADER_F64)
}
type Expert<'a> = ([MatrixDescriptor; 2], &'a [(usize, usize, f32)]);

struct Chunk {
    banks: Range<usize>,
    offset: u64,
    size: u64,
    rows: u32,
    tiled: bool,
}

struct Plan {
    chunks: Vec<Chunk>,
    metadata: Vec<u8>,
}

impl Plan {
    fn new(
        experts: &[Expert<'_>],
        used: usize,
        beta: [f32; 2],
        tokens: usize,
        alignment: usize,
        max_workgroups: usize,
        max_bytes: u64,
        tile_rows: usize,
    ) -> io::Result<Option<Self>> {
        let [up, down] = experts[0].0;
        let slots = tokens
            .checked_mul(used)
            .ok_or_else(|| invalid("Inkling route count overflow"))?;
        if slots > u32::MAX as usize
            || tokens > max_workgroups
            || down.width.div_ceil(4) > max_workgroups
            || up.width.div_ceil(4) > max_workgroups
        {
            return Ok(None);
        }
        let mut seen = vec![false; slots];
        let header = [
            up.width as u32,
            down.width as u32,
            up.kind,
            up.encoded_row_bytes()? as u32,
            down.kind,
            down.encoded_row_bytes()? as u32,
            beta[0].to_bits(),
            beta[1].to_bits(),
            used as u32,
            tokens as u32,
            0,
            0,
        ];
        let mut plan = Self {
            chunks: Vec::new(),
            metadata: Vec::new(),
        };
        for (chunk_index, banks) in experts.chunks(BANKS).enumerate() {
            let rows = banks.iter().map(|(_, routes)| routes.len()).sum::<usize>();
            let padded: usize = if tile_rows != 0
                && up.kind == down.kind
                && matches!(up.kind, 8 | 20)
                && tokens > 1
            {
                banks
                    .iter()
                    .map(|(_, routes)| routes.len().next_multiple_of(tile_rows))
                    .sum()
            } else {
                0
            };
            // At half occupancy, four or more token products share each decoded weight.
            let tiled = padded != 0 && rows.saturating_mul(2) >= padded;
            let packed = if tiled { padded } else { rows };
            let groups = if tiled { padded / tile_rows } else { rows };
            if groups == 0 || groups > max_workgroups {
                return Ok(None);
            }
            let start = plan.metadata.len().next_multiple_of(alignment);
            let size = (HEADER_WORDS + 4 * packed) * 4;
            if (start + size) as u64 > max_bytes {
                return Ok(None);
            }
            plan.metadata.resize(start, 0);
            plan.metadata
                .extend(header.into_iter().flat_map(u32::to_le_bytes));
            for (bank, ([gate, proj], routes)) in banks.iter().enumerate() {
                if (gate.width, gate.height, gate.kind) != (up.width, up.height, up.kind)
                    || (proj.width, proj.height, proj.kind) != (down.width, down.height, down.kind)
                {
                    return Ok(None);
                }
                for &(token, rank, weight) in *routes {
                    if token >= tokens || rank >= used {
                        return Err(invalid("invalid Inkling expert route"));
                    }
                    let slot = token * used + rank;
                    if std::mem::replace(&mut seen[slot], true) {
                        return Err(invalid("duplicate Inkling token/expert rank"));
                    }
                    plan.metadata.extend(
                        [bank as u32, token as u32, slot as u32, weight.to_bits()]
                            .into_iter()
                            .flat_map(u32::to_le_bytes),
                    );
                }
                if tiled {
                    for _ in routes.len()..routes.len().next_multiple_of(tile_rows) {
                        plan.metadata.extend(
                            [bank as u32, u32::MAX, 0, 0]
                                .into_iter()
                                .flat_map(u32::to_le_bytes),
                        );
                    }
                }
            }
            let first = chunk_index * BANKS;
            plan.chunks.push(Chunk {
                banks: first..first + banks.len(),
                offset: start as u64,
                size: size as u64,
                rows: groups as u32,
                tiled,
            });
        }
        if seen.contains(&false) {
            return Err(invalid("missing Inkling token/expert rank"));
        }
        Ok(Some(plan))
    }
}

pub(super) struct Kernels {
    shader: ShaderModule,
    layout: PipelineLayout,
    combine: ComputePipeline,
    projections: HashMap<([u32; 2], bool), Option<[ComputePipeline; 2]>>,
    matrix_tiles: MatrixTiles,
    metadata: Buffer,
}

fn metadata_buffer(device: &Device, size: u64) -> Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Inkling routed expert rows"),
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn pipeline(
    device: &Device,
    shader: &ShaderModule,
    layout: Option<&PipelineLayout>,
    name: &str,
    kind: Option<u32>,
) -> ComputePipeline {
    let constants = kind.map(|k| ("projection_kind", f64::from(k)));
    pipeline_with_constants(device, shader, layout, name, constants.as_slice())
}

fn pipeline_with_constants(
    device: &Device,
    shader: &ShaderModule,
    layout: Option<&PipelineLayout>,
    name: &str,
    constants: &[(&str, f64)],
) -> ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(name),
        layout,
        module: shader,
        entry_point: Some(name),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants,
            ..Default::default()
        },
        cache: None,
    })
}

fn bank_layout(device: &Device, banks: u32) -> PipelineLayout {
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
    let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Inkling encoded expert bank layout"),
        entries: &[
            entry(0, true, NonZeroU32::new(banks)),
            entry(1, true, None),
            entry(2, false, None),
            entry(3, true, None),
        ],
    });
    device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("Inkling expert projections"),
        bind_group_layouts: &[Some(&group)],
        immediate_size: 0,
    })
}

type MatrixTiles = HashMap<(usize, u32), Option<[ComputePipeline; 2]>>;

fn prepare_matrix(
    tiles: &mut MatrixTiles,
    device: &Device,
    layout: &PipelineLayout,
    banks: usize,
    rows: usize,
    kind: u32,
) -> bool {
    tiles.entry((rows, kind)).or_insert_with(|| {
        optional_pipeline(device, "Inkling cooperative expert tile", || {
            let stride = if kind == 20 && rows >= 16 { 17 } else { 18 };
            let source = format!(
                "enable f16; enable wgpu_cooperative_matrix; enable wgpu_binding_array; const BANK_COUNT = {banks}u; const STRIDE = {stride}u; const STORAGE_ROWS = {}u;\n{}{}{}",
                rows.max(16), include_str!("inkling_experts.wgsl"),
                include_str!("quant_dot.wgsl"),
                include_str!("inkling_expert_matrix.wgsl"),
            );
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Inkling cooperative expert tile"),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            ["gate_up_tile", "down_tile"].map(|name| {
                pipeline_with_constants(device, &shader, Some(layout), name, &[
                    ("TILE_ROWS", rows as f64),
                    ("projection_kind", f64::from(kind)),
                ])
            })
        })
    }).is_some()
}

impl Kernels {
    fn new(device: &Device) -> Self {
        let layout = bank_layout(device, BANKS as u32);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Inkling routed SITU experts"),
            source: wgpu::ShaderSource::Wgsl(BASE_SHADER.into()),
        });
        let combine = pipeline(device, &shader, None, "combine_ranks", None);
        Self {
            shader,
            layout,
            combine,
            projections: HashMap::new(),
            matrix_tiles: HashMap::new(),
            metadata: metadata_buffer(device, 64),
        }
    }

    fn prepare(&mut self, device: &Device, kinds: [u32; 2], tiled: bool) -> bool {
        let pipelines = self.projections.entry((kinds, tiled)).or_insert_with(|| {
            optional_pipeline(device, "Inkling SITU projections", || {
                let tile_shader = tiled.then(|| {
                    let tile_source = if kinds == [8, 8] {
                        include_str!("inkling_q8_tile.wgsl")
                    } else {
                        include_str!("inkling_expert_tile.wgsl")
                    };
                    device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("Inkling indexed expert tile"),
                        source: wgpu::ShaderSource::Wgsl(
                            format!("{BASE_SHADER}{tile_source}").into(),
                        ),
                    })
                });
                let names = if tiled {
                    ["gate_up_tile", "down_tile"]
                } else {
                    ["gate_up_situ", "weighted_down"]
                };
                [0, 1].map(|i| {
                    pipeline(
                        device,
                        tile_shader.as_ref().unwrap_or(&self.shader),
                        Some(&self.layout),
                        names[i],
                        (!tiled).then_some(kinds[i]),
                    )
                })
            })
        });
        pipelines.is_some()
    }

    pub(super) fn bytes(&self) -> u64 {
        self.metadata.size()
    }
}

impl VulkanBackend {
    pub(crate) fn try_inkling_situ(
        &self,
        experts: &[Expert<'_>],
        used: usize,
        beta: [f32; 2],
        weights: &Arc<impl WeightSource + 'static>,
        inputs: &[f32],
        outputs: &mut [f32],
    ) -> io::Result<bool> {
        let source: Arc<dyn WeightSource> = weights.clone();
        self.lock()?
            .execute_inkling_situ(experts, used, beta, &source, inputs, outputs)
    }
}

impl Inner {
    fn execute_inkling_situ(
        &mut self,
        experts: &[Expert<'_>],
        used: usize,
        beta: [f32; 2],
        source: &Arc<dyn WeightSource>,
        inputs: &[f32],
        outputs: &mut [f32],
    ) -> io::Result<bool> {
        // The existing bound-array projection backend negotiates these features.
        if self.routed_matvec.is_none() {
            return Ok(false);
        }
        let Some(([up, down], _)) = experts.first() else {
            return Ok(false);
        };
        if up.width == 0
            || down.width == 0
            || down.height != up.width
            || down.width.checked_mul(2) != Some(up.height)
            || used == 0
            || inputs.is_empty()
            || !inputs.len().is_multiple_of(up.width)
            || outputs.len() != inputs.len()
        {
            return Err(invalid("invalid Inkling SITU projection shapes"));
        }
        let tokens = inputs.len() / up.width;
        let Some(rows) = tokens.checked_mul(used) else {
            return Ok(false);
        };
        let (Ok(input_bytes), Ok(gate_bytes), Ok(weighted_bytes)) = (
            self.activation_bytes(up.width, tokens),
            self.activation_bytes(down.width, rows),
            self.activation_bytes(up.width, rows),
        ) else {
            return Ok(false);
        };
        let protected: HashSet<_> = experts
            .iter()
            .flat_map(|(matrices, _)| matrices.iter().copied())
            .collect();
        if let Some(budget) = self.weight_budget() {
            let total = Self::encoded_bytes(
                protected
                    .iter()
                    .filter(|m| !self.host_placement.contains(m)),
            )?;
            if total > budget {
                return Ok(false);
            }
        }
        static TILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let allow_tile = *TILE
            .get_or_init(|| std::env::var_os("TULEELK_INKLING_SITU_TILE").is_none_or(|v| v != "0"));
        let kinds = [up.kind, down.kind];
        self.inkling_situ.get_or_init(|| {
            optional_pipeline(&self.device, "Inkling routed expert kernel", || {
                Kernels::new(&self.device)
            })
        });
        let Some(kernels) = self.inkling_situ.get_mut().and_then(Option::as_mut) else {
            return Ok(false);
        };
        let candidate_rows = if tokens >= 256 { 16 } else { TILE_TOKENS };
        let matrix = allow_tile
            && self.inkling_iq4_matrix
            && tokens >= 64
            && (kinds == [20, 20] || kinds == [8, 8])
            && prepare_matrix(&mut kernels.matrix_tiles, &self.device, &kernels.layout, BANKS, candidate_rows, up.kind);
        let rows = if matrix {
            candidate_rows
        } else if !allow_tile || (kinds == [8, 8] && tokens < 64) {
            0
        } else if kinds == [8, 8] {
            4
        } else {
            TILE_TOKENS
        };
        let make_plan = |tile| {
            Plan::new(
                experts,
                used,
                beta,
                tokens,
                self.storage_alignment as usize,
                self.max_workgroups as usize,
                self.max_matrix_bytes,
                tile,
            )
        };
        let Some(mut plan) = make_plan(rows)? else {
            return Ok(false);
        };
        if !matrix
            && plan.chunks.iter().any(|chunk| chunk.tiled)
            && !kernels.prepare(&self.device, kinds, true)
        {
            let Some(fallback) = make_plan(0)? else {
                return Ok(false);
            };
            plan = fallback;
        }
        if plan.chunks.iter().any(|chunk| !chunk.tiled)
            && !kernels.prepare(&self.device, kinds, false)
        {
            return Ok(false);
        }
        let metadata_bytes = plan.metadata.len() as u64;
        if kernels.metadata.size() < metadata_bytes {
            kernels.metadata = metadata_buffer(&self.device, metadata_bytes);
        }
        for (matrices, _) in experts {
            for &m in matrices {
                self.upload(m, source, |m| protected.contains(m))?;
            }
        }
        self.workspace(
            input_bytes,
            input_bytes,
            input_bytes,
            [gate_bytes, weighted_bytes],
        );
        let w = self.workspace.as_ref().unwrap();
        let gated = w.scratch[0].as_ref().unwrap();
        let weighted = w.scratch[1].as_ref().unwrap();
        let k = self.inkling_situ.get().and_then(Option::as_ref).unwrap();
        write_rows(&self.queue, &w.input, input_bytes, inputs.iter().copied())?;
        self.queue.write_buffer(&k.metadata, 0, &plan.metadata);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Inkling fused routed SITU"),
            });
        let mut timer = super::inkling_times::Recorder::new(self.inkling_times.as_ref(), 3);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        timer.mark(&mut pass);
        for (phase, (src, dst, height)) in
            [(&w.input, gated, down.width), (gated, weighted, up.width)]
                .into_iter()
                .enumerate()
        {
            for part in &plan.chunks {
                let kernels = if matrix && part.tiled {
                    &k.matrix_tiles[&(rows, up.kind)]
                } else {
                    &k.projections[&(kinds, part.tiled)]
                }
                .as_ref()
                .unwrap();
                let mut banks: Vec<_> = experts[part.banks.clone()]
                    .iter()
                    .map(|(matrices, _)| {
                        self.matrices[&matrices[phase]].buffer_binding()
                    })
                    .collect();
                banks.resize(BANKS, banks[0].clone());
                let columns = if phase == 1 && matrix && part.tiled && rows == 16 && up.kind == 20 {
                    64
                } else if part.tiled && (matrix || kinds != [8, 8]) {
                    32
                } else {
                    4
                };
                self.dispatch_resources(
                    &mut pass,
                    &kernels[phase],
                    [
                        (0, wgpu::BindingResource::BufferArray(&banks)),
                        (1, src.as_entire_binding()),
                        (2, dst.as_entire_binding()),
                        (3, buffer_range(&k.metadata, part.offset, part.size)),
                    ],
                    [
                        height.div_ceil(columns) as u32,
                        part.rows,
                        1,
                    ],
                );
            }
            timer.mark(&mut pass);
        }
        let first = &plan.chunks[0];
        self.dispatch_resources(
            &mut pass,
            &k.combine,
            [
                (1, weighted.as_entire_binding()),
                (2, w.output.as_entire_binding()),
                (3, buffer_range(&k.metadata, first.offset, first.size)),
            ],
            [up.width.div_ceil(128) as u32, tokens as u32, 1],
        );
        timer.mark(&mut pass);
        drop(pass);
        timer.resolve(&mut encoder);
        encoder.copy_buffer_to_buffer(&w.output, 0, &w.readback, 0, input_bytes);
        self.submit_checked(Some(encoder))?;
        self.readback(&w.readback, input_bytes, outputs)?;
        timer.report(self, &["gate_up_us", "down_us", "combine_us"], || serde_json::json!({
            "kind": "host_routed_experts", "weight_kind": up.kind, "tokens": tokens,
        }))?;
        self.stats.dispatches += (2 * plan.chunks.len() + 1) as u64;
        self.stats.readbacks += 1;
        self.stats.activation_upload_bytes += input_bytes + plan.metadata.len() as u64;
        self.stats.activation_readback_bytes += input_bytes;
        Ok(true)
    }
}

#[cfg(test)]
mod router_tests;

#[cfg(test)]
mod router_score_sweep;
