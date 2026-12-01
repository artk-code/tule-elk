//! Route a whole Inkling prompt batch and compact its expert tiles on Vulkan.
use super::*;

const EXPERTS: usize = 128;
const USED: usize = 8;
const MAX_ROWS: usize = crate::inkling::MAX_PREFILL_BATCH;
const MAX_SLOTS: usize = MAX_ROWS * USED;
const CONTROL_BYTES: u64 = (48 + 16 * (MAX_SLOTS + EXPERTS * 31)) as u64;
const ROUTE_COUNT_BYTES: u64 = 4 * EXPERTS as u64;
const PLAN_BYTES: u64 = (12 * EXPERTS + 16 * MAX_SLOTS) as u64;
const SHADER: &str = concat!(
    "enable wgpu_binding_array; const BANK_COUNT = 128u;\n",
    include_str!("../inkling_experts.wgsl"),
    include_str!("../quant_dot.wgsl"),
    include_str!("../inkling_expert_tile.wgsl")
);

pub(in crate::gpu::vulkan) struct Prefill {
    matrix_layout: PipelineLayout,
    pub(super) matrix_tiles: MatrixTiles,
    choose: ComputePipeline,
    layout: ComputePipeline,
    scatter: ComputePipeline,
    combine: ComputePipeline,
    tile: [ComputePipeline; 2],
    sparse: [ComputePipeline; 2],
    controls: Buffer,
    plan: Buffer,
    indirect: Buffer,
    bridge: prompt_bridge::Cache,
}

impl Prefill {
    pub(in crate::gpu::vulkan) fn release_bridge(&mut self) {
        self.bridge = Default::default();
    }

    pub(in crate::gpu::vulkan) fn bytes(&self) -> u64 {
        self.controls.size() + self.plan.size() + self.indirect.size() + self.bridge.bytes()
    }

    fn new(device: &Device) -> Self {
        let layout = bank_layout(device, EXPERTS as u32);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Inkling GPU-routed prompt experts"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let compact = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Inkling GPU route compaction"),
            source: wgpu::ShaderSource::Wgsl(if crate::inkling::deterministic_router() {
                DETERMINISTIC_COMPACT_SHADER
            } else {
                COMPACT_SHADER
            }.into()),
        });
        Self {
            choose: pipeline(device, &compact, None, "choose", None),
            layout: pipeline(device, &compact, None, "layout_tiles", None),
            scatter: pipeline(device, &compact, None, "scatter", None),
            combine: pipeline(device, &shader, None, "combine_ranks", None),
            tile: ["gate_up_tile", "down_tile"]
                .map(|name| pipeline(device, &shader, Some(&layout), name, None)),
            sparse: ["gate_up_situ", "weighted_down"]
                .map(|name| pipeline(device, &shader, Some(&layout), name, Some(8))),
            matrix_layout: layout,
            bridge: Default::default(),
            matrix_tiles: HashMap::new(),
            controls: metadata_buffer(device, CONTROL_BYTES),
            plan: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Inkling prompt routing plan"),
                size: PLAN_BYTES,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            indirect: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Inkling compacted tile dispatch dimensions"),
                size: 24,
                usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
                mapped_at_creation: false,
            }),
        }
    }
}

enum PromptInput<'a> {
    Host(&'a [f32]),
    Feedback(&'a crate::gpu::InklingPromptFeedback),
    Bridge(&'a super::prompt_bridge::InklingPromptBridge<'a>, &'a mut [f32]),
}

impl VulkanBackend {
    pub(crate) fn try_inkling_prefill(
        &self,
        router: MatrixDescriptor,
        banks: &[[MatrixDescriptor; 2]],
        bias: &[f32],
        beta: [f32; 2],
        scale: f32,
        input: &[f32],
        out: &mut [f32],
    ) -> io::Result<bool> {
        self.inkling_prefill_input(router, banks, bias, beta, scale, PromptInput::Host(input), out)
    }

    pub(crate) fn try_inkling_prefill_from_feedback(
        &self, router: MatrixDescriptor, banks: &[[MatrixDescriptor; 2]],
        bias: &[f32], beta: [f32; 2], scale: f32, feedback: &crate::gpu::InklingPromptFeedback,
        expert_out: &mut [f32],
    ) -> io::Result<bool> {
        self.inkling_prefill_input(router, banks, bias, beta, scale, PromptInput::Feedback(feedback), expert_out)
    }

    pub(crate) fn try_inkling_prefill_bridge(
        &self, router: MatrixDescriptor, banks: &[[MatrixDescriptor; 2]],
        bias: &[f32], beta: [f32; 2], scale: f32, bridge: &prompt_bridge::InklingPromptBridge<'_>,
        residual_out: &mut [f32], expert_out: &mut [f32],
    ) -> io::Result<bool> {
        self.inkling_prefill_input(router, banks, bias, beta, scale, PromptInput::Bridge(bridge, residual_out), expert_out)
    }

    fn inkling_prefill_input(
        &self, router: MatrixDescriptor, banks: &[[MatrixDescriptor; 2]],
        bias: &[f32], beta: [f32; 2], scale: f32, input: PromptInput<'_>, out: &mut [f32],
    ) -> io::Result<bool> {
        let mut guard = self.lock()?;
        let inner = &mut *guard;
        if !router_math_supported(&inner.device)
            || banks.len() != EXPERTS
            || bias.len() != EXPERTS
            || inner.weight_budget().is_some()
            || inner.routed_matvec.is_none()
            || !inner.matrices.contains_key(&router)
            || inner.device.limits().max_storage_buffers_per_shader_stage < EXPERTS as u32 + 3
        {
            return Ok(false);
        }
        let [up, down] = banks[0];
        let (values, tail) = match &input {
            PromptInput::Host(values) => (values.len(), None),
            PromptInput::Feedback(feedback) => {
                if feedback.planes() != 1 || feedback.plane_bytes() != std::mem::size_of_val(out) as u64 { return Ok(false); }
                (out.len(), None)
            }
            PromptInput::Bridge(args, residual) => (residual.len(), args.tail.as_ref()),
        };
        let output_len = if let Some(tail) = tail {
            tail.ranges.iter().try_fold(0usize, |n, r| n.checked_add(r.len()))
                .and_then(|rows| rows.checked_mul(up.width))
        } else { Some(values) };
        if up.width == 0 || values % up.width != 0 || output_len != Some(out.len())
            || up.kind != down.kind
            || !matches!(up.kind, 8 | 20)
            || router.width != up.width
            || router.height != EXPERTS
            || down.height != up.width
            || up.height != 2 * down.width
        {
            return Ok(false);
        }
        let n = values / up.width;
        if !(2..=MAX_ROWS).contains(&n) {
            return Ok(false);
        }
        let slots = n * USED;
        if [slots, up.width.div_ceil(4), down.width.div_ceil(4)]
            .into_iter()
            .max()
            .unwrap()
            > inner.max_workgroups as usize
        {
            return Ok(false);
        }
        let (Ok(Some(router_dispatch)), Ok(bytes), Ok(logits), Ok(gated), Ok(weighted)) = (
            inner.inkling_router_dispatch(router, n),
            inner.activation_bytes(up.width, n),
            inner.activation_bytes(EXPERTS, n),
            inner.activation_bytes(down.width, slots),
            inner.activation_bytes(up.width, slots),
        ) else {
            return Ok(false);
        };
        inner.inkling_prefill.get_or_init(|| {
            optional_pipeline(&inner.device, "Inkling resident prompt routing", || {
                Prefill::new(&inner.device)
            })
        });
        let Some(program) = inner.inkling_prefill.get_mut().and_then(Option::as_mut) else {
            return Ok(false);
        };
        let standard_rows = if n >= 256 { 16 } else { TILE_TOKENS };
        let dual_rows = n >= 512
            && up.kind == 20
            && (self.info.vendor, self.info.device) == (0x1002, 0x1586)
            && self.info.driver.eq_ignore_ascii_case("radv");
        let mut prepare = |rows| {
            inner.inkling_iq4_matrix && n >= 64 && prepare_matrix(
                &mut program.matrix_tiles, &inner.device, &program.matrix_layout,
                EXPERTS, rows, up.kind,
            )
        };
        let matrix_rows = if dual_rows && prepare(32) {
            Some(32)
        } else if prepare(standard_rows) {
            Some(standard_rows)
        } else { None };
        let tile_rows = matrix_rows.unwrap_or(if up.kind == 20 { TILE_TOKENS } else { 0 });
        let tiled = tile_rows > 0;
        // The compaction shader already maintains one count per expert. Append it
        // to the usual activation readback only for an explicitly requested trace.
        static COUNTS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let expert_bytes = std::mem::size_of_val(out) as u64;
        let output_bytes = if matches!(input, PromptInput::Bridge(..)) { bytes + expert_bytes } else { bytes };
        if output_bytes > inner.device.limits().max_buffer_size { return Ok(false); }
        let counts = tiled && output_bytes <= inner.device.limits().max_buffer_size.saturating_sub(ROUTE_COUNT_BYTES)
            && inner.inkling_times.is_some() && *COUNTS.get_or_init(|| {
            std::env::var_os("TULEELK_INKLING_ROUTE_COUNTS").is_some_and(|v| v == "1")
        });
        let read_bytes = output_bytes + if counts { ROUTE_COUNT_BYTES } else { 0 };
        let bridge = match &input {
            PromptInput::Bridge(args, _) => {
                let Some(prepared) = program.bridge.prepare(&inner.device, &inner.queue, args, up.width, n)
                else { return Ok(false); };
                Some(prepared)
            }
            PromptInput::Host(_) | PromptInput::Feedback(_) => None,
        };
        let attention = match &input {
            PromptInput::Bridge(args, _) => Some(args.attention),
            PromptInput::Host(_) | PromptInput::Feedback(_) => None,
        };
        let joined = attention.and_then(|a| a.joined_readback(read_bytes));
        let workspace_read_bytes = if joined.is_some() { 4 } else { read_bytes };
        inner.workspace(bytes, bytes.max(logits), workspace_read_bytes, [gated, weighted]);
        let w = inner.workspace.as_ref().unwrap();
        let program = inner.inkling_prefill.get().unwrap().as_ref().unwrap();
        let projections = if let Some(rows) = matrix_rows {
            program.matrix_tiles[&(rows, up.kind)].as_ref().unwrap()
        } else if tiled {
            &program.tile
        } else {
            &program.sparse
        };
        if !w.inkling_prefill_banks.contains_key(&banks[0]) {
            if !banks
                .iter()
                .flatten()
                .all(|m| inner.matrices.contains_key(m))
            {
                return Ok(false);
            }
            let groups = std::array::from_fn(|phase| {
                let planes: Vec<_> = banks
                    .iter()
                    .map(|pair| {
                        inner.matrices[&pair[phase]].buffer_binding()
                    })
                    .collect();
                let gated = w.scratch[0].as_ref().unwrap();
                let (src, dst) =
                    [(&w.input, gated), (gated, w.scratch[1].as_ref().unwrap())][phase];
                let entries: Vec<_> = [
                    wgpu::BindingResource::BufferArray(&planes),
                    src.as_entire_binding(),
                    dst.as_entire_binding(),
                    program.controls.as_entire_binding(),
                ]
                .into_iter()
                .enumerate()
                .map(|(i, resource)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource,
                })
                .collect();
                inner.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Inkling prompt expert planes"),
                    layout: &projections[phase].get_bind_group_layout(0),
                    entries: &entries,
                })
            });
            inner
                .workspace
                .as_mut()
                .unwrap()
                .inkling_prefill_banks
                .insert(banks[0], groups);
        }
        let w = inner.workspace.as_ref().unwrap();
        let header = [
            up.width as u32,
            down.width as u32,
            up.kind,
            inner.matrices[&up].row_bytes as u32,
            down.kind,
            inner.matrices[&down].row_bytes as u32,
            beta[0].to_bits(),
            beta[1].to_bits(),
            USED as u32,
            n as u32,
            scale.to_bits(),
            tile_rows as u32,
        ];
        inner
            .queue
            .write_buffer(&program.controls, 0, &header.map(u32::to_le_bytes).concat());
        write_rows(
            &inner.queue,
            &program.plan,
            4 * EXPERTS as u64,
            bias.iter().copied(),
        )?;
        if let PromptInput::Host(values) = &input {
            write_rows(&inner.queue, &w.input, bytes, values.iter().copied())?;
        }
        inner
            .queue
            .write_buffer(&w.parameters[0], 0, &router_dispatch.parameters);
        let mut encoder = inner
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Inkling GPU-routed prompt"),
            });
        if let PromptInput::Feedback(feedback) = &input {
            encoder.copy_buffer_to_buffer(feedback.buffer(), 0, &w.input, 0, bytes);
        }
        let from_feedback = matches!(input, PromptInput::Feedback(_));
        if tiled {
            encoder.clear_buffer(&program.plan, 4 * EXPERTS as u64, Some(4 * EXPERTS as u64));
        }
        let stages: &'static [&'static str] = if tail.is_some() {
            &["bridge_convolve_us","bridge_score_us","bridge_mix_us","route_us","gate_up_us","down_us","combine_us","expert_tail_us"]
        } else if bridge.is_some() {
            &["bridge_convolve_us","bridge_score_us","bridge_mix_us","route_us","gate_up_us","down_us","combine_us"]
        } else { &["route_us","gate_up_us","down_us","combine_us"] };
        let mut timer = super::super::inkling_times::Recorder::new(inner.inkling_times.as_ref(), stages.len());
        let mut pass = encoder.begin_compute_pass(&Default::default());
        timer.mark(&mut pass);
        if let (Some(prepared), PromptInput::Bridge(args, _)) = (&bridge, &input) {
            prepared.record(inner, &mut pass, args.attention.binding(), &w.input, &mut timer);
        }
        inner.dispatch_resources(
            &mut pass,
            &router_dispatch.pipeline,
            [
                (0, inner.matrices[&router].binding()),
                (1, w.input.as_entire_binding()),
                (2, w.output.as_entire_binding()),
                (3, w.parameters[0].as_entire_binding()),
            ],
            router_dispatch.groups,
        );
        inner.dispatch_buffers(
            &mut pass,
            &program.choose,
            &[(0, &w.output), (1, &program.controls), (2, &program.plan)],
            [n as u32, 1, 1],
        );
        if tiled {
            inner.dispatch_buffers(
                &mut pass,
                &program.layout,
                &[
                    (1, &program.controls),
                    (2, &program.plan),
                    (3, &program.indirect),
                ],
                [1, 1, 1],
            );
            inner.dispatch_buffers(
                &mut pass,
                &program.scatter,
                &[(1, &program.controls), (2, &program.plan)],
                [slots.div_ceil(128) as u32, 1, 1],
            );
        }
        timer.mark(&mut pass);
        for (phase, height) in [down.width, up.width].into_iter().enumerate() {
            pass.set_pipeline(&projections[phase]);
            pass.set_bind_group(0, &w.inkling_prefill_banks[&banks[0]][phase], &[]);
            if tiled {
                pass.dispatch_workgroups_indirect(&program.indirect, 12 * phase as u64);
            } else {
                pass.dispatch_workgroups(height.div_ceil(4) as u32, slots as u32, 1);
            }
            timer.mark(&mut pass);
        }
        inner.dispatch_buffers(
            &mut pass,
            &program.combine,
            &[
                (1, w.scratch[1].as_ref().unwrap()),
                (2, &w.output),
                (3, &program.controls),
            ],
            [up.width.div_ceil(128) as u32, n as u32, 1],
        );
        timer.mark(&mut pass);
        if let (Some(prepared), Some(_)) = (&bridge, tail) {
            prepared.record_tail(inner, &mut pass, &w.output);
            timer.mark(&mut pass);
        }
        drop(pass);
        timer.resolve(&mut encoder);
        let (destination, prefix) = joined.unwrap_or((&w.readback, 0));
        if let Some(tail) = tail {
            let stride = up.width as u64 * 4;
            let mut offset = 0;
            for r in tail.ranges {
                let length = r.len() as u64 * stride;
                encoder.copy_buffer_to_buffer(&w.output, r.start as u64 * stride, destination, prefix + offset, length);
                offset += length;
            }
        } else {
            encoder.copy_buffer_to_buffer(&w.output, 0, destination, prefix, bytes);
        }
        if let Some(prepared) = &bridge {
            encoder.copy_buffer_to_buffer(&prepared.residual, 0, destination, prefix + expert_bytes, bytes);
        }
        if counts {
            encoder.copy_buffer_to_buffer(
                &program.plan, ROUTE_COUNT_BYTES, destination, prefix + output_bytes, ROUTE_COUNT_BYTES,
            );
        }
        inner.submit_checked(Some(encoder))?;
        let route_counts = if counts || bridge.is_some() {
            inner.with_readback(destination, prefix + read_bytes, |mapped| {
                let (checkpoints, mapped) = mapped.split_at(prefix as usize);
                if joined.is_some() {
                    attention.expect("joined prompt attention").accept_joined(checkpoints)?;
                }
                let (output, histogram) = mapped.split_at(output_bytes as usize);
                match input {
                    PromptInput::Bridge(_, residual) => super::super::copy_readback_rows(output, &mut [out, residual])?,
                    PromptInput::Host(_) | PromptInput::Feedback(_) => super::super::copy_readback_rows(output, &mut [out])?,
                }
                Ok(counts.then(|| histogram.chunks_exact(4)
                    .map(|v| u32::from_le_bytes(v.try_into().unwrap())).collect::<Vec<_>>()))
            })?
        } else {
            inner.readback(&w.readback, bytes, out)?;
            None
        };
        timer.report(inner, stages, || serde_json::json!({
            "kind": "gpu_routed_experts", "weight_kind": up.kind, "tokens": n,
            "router_offset": router.offset, "tile_rows": tile_rows, "route_counts": route_counts,
        }))?;
        inner.stats.dispatches += if tiled { 7 } else { 5 };
        inner.stats.readbacks += 1;
        inner.stats.routed_gpu_steps += 1;
        inner.stats.activation_upload_bytes += 48 + 4 * EXPERTS as u64;
        if let Some(prepared) = bridge {
            inner.stats.inkling_prompt_bridge_calls += 1;
            inner.stats.dispatches += 3 + u64::from(stages.len() == 8);
            inner.stats.activation_upload_bytes += prepared.upload_bytes;
        } else if from_feedback {
            inner.stats.inkling_prompt_feedback_expert_calls += 1;
        } else {
            inner.stats.activation_upload_bytes += bytes;
        }
        inner.stats.activation_readback_bytes += read_bytes;
        Ok(true)
    }
}
