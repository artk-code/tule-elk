//! Single-token routing directly into indexed, already resident expert planes.
use super::*;

const EXPERTS: usize = 128;
const USED: usize = 8;
const BIAS_OFFSET: u64 = 48 + 16 * USED as u64;
const CONTROL_BYTES: u64 = BIAS_OFFSET + 4 * EXPERTS as u64;
const SHADER: &str = concat!(
    "enable wgpu_binding_array; const BANK_COUNT = 128u;\n",
    include_str!("../inkling_experts.wgsl"),
    include_str!("../quant_dot.wgsl")
);

pub(in crate::gpu::vulkan) struct Resident {
    select: ComputePipeline,
    combine: ComputePipeline,
    projections: HashMap<u32, [ComputePipeline; 2]>,
    controls: Buffer,
}

pub(super) fn packed_iq4_enabled() -> bool {
    std::env::var_os("TULEELK_INKLING_IQ4_DECODE").is_some_and(|mode| mode == "packed")
}

impl Resident {
    pub(in crate::gpu::vulkan) fn bytes(&self) -> u64 {
        self.controls.size()
    }

    fn new(device: &Device, paired_iq4: bool) -> Self {
        let layout = bank_layout(device, EXPERTS as u32);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Inkling resident expert bank"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let selector = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Inkling biased top-eight selection"),
            source: wgpu::ShaderSource::Wgsl(if crate::inkling::deterministic_router() {
                DETERMINISTIC_SELECT_SHADER
            } else {
                SELECT_SHADER
            }.into()),
        });
        let packed = packed_iq4_enabled();
        let projections = [8, 20]
            .into_iter()
            .map(|kind| {
                let projections = ["gate_up_situ", "weighted_down"].map(|entry| {
                    let constants = [
                        ("projection_kind", f64::from(kind)),
                        ("packed_iq4", f64::from(packed && kind == 20)),
                        ("paired_iq4", f64::from(paired_iq4 && kind == 20)),
                    ];
                    pipeline_with_constants(device, &shader, Some(&layout), entry, &constants)
                });
                (kind, projections)
            })
            .collect();
        Self {
            select: pipeline(device, &selector, None, "select_experts", None),
            combine: pipeline(device, &shader, None, "combine_ranks", None),
            controls: metadata_buffer(device, CONTROL_BYTES),
            projections,
        }
    }
}

impl VulkanBackend {
    #[cfg(test)]
    pub(crate) fn try_inkling_resident(
        &self,
        router: MatrixDescriptor,
        banks: &[[MatrixDescriptor; 2]],
        bias: &[f32],
        beta: [f32; 2],
        scale: f32,
        input: &[f32],
        tail: Option<&crate::gpu::InklingTail>,
        out: &mut [f32],
    ) -> io::Result<bool> {
        self.try_inkling_resident_handoff(router, banks, bias, beta, scale, input, tail, out, None)
    }

    pub(crate) fn try_inkling_resident_handoff(
        &self, router: MatrixDescriptor, banks: &[[MatrixDescriptor; 2]], bias: &[f32],
        beta: [f32; 2], scale: f32, input: &[f32], tail: Option<&crate::gpu::InklingTail>,
        out: &mut [f32], pending: Option<&mut Option<crate::gpu::InklingHandoff>>,
    ) -> io::Result<bool> {
        let mut guard = self.lock()?;
        let inner = &mut *guard;
        let pending = pending.filter(|_| tail.is_some() && crate::gpu::InklingHandoff::supported(inner, input.len()));
        let timed_start = inner.inkling_times.as_ref().map(|_| std::time::Instant::now());
        if !router_math_supported(&inner.device)
            || banks.len() != EXPERTS
            || bias.len() != EXPERTS
            || inner.weight_budget().is_some()
            || inner.routed_matvec.is_none()
            || inner.device.limits().max_storage_buffers_per_shader_stage < EXPERTS as u32 + 3
            || !inner.matrices.contains_key(&router)
        {
            return Ok(false);
        }
        let [up, down] = banks[0];
        if !matches!(up.kind, 8 | 20)
            || !matches!(down.kind, 8 | 20)
            || input.len() != up.width
            || out.len() != input.len() * if tail.is_some() { 2 } else { 1 }
            || up.width.div_ceil(4) > inner.max_workgroups as usize
            || down.width.div_ceil(4) > inner.max_workgroups as usize
            || router.width != up.width
            || router.height != EXPERTS
            || down.height != up.width
            || up.height != 2 * down.width
        {
            return Ok(false);
        }
        inner.inkling_resident.get_or_init(|| {
            optional_pipeline(
                &inner.device,
                "Inkling resident router and expert banks",
                || {
                    let paired = (self.info.vendor, self.info.device) == (0x1002, 0x1586)
                        && self.info.driver.eq_ignore_ascii_case("radv")
                        && std::env::var_os("TULEELK_INKLING_IQ4_DECODE").is_none();
                    Resident::new(&inner.device, paired)
                },
            )
        });
        if inner.inkling_resident.get().unwrap().is_none() {
            return Ok(false);
        }
        let Some(dispatch) = inner.inkling_router_dispatch(router, 1)? else { return Ok(false) };
        let bytes = inner.activation_bytes(up.width, 1)?;
        let gated_bytes = inner.activation_bytes(down.width, USED)?;
        let weighted_bytes = inner.activation_bytes(up.width, USED)?;
        let tail = if let Some(t) = tail {
            let Some(plan) = crate::gpu::vulkan::inkling_tail::TailDispatch::prepare(
                inner, t, up.width, USED, bytes,
            )?
            else {
                return Ok(false);
            };
            Some(plan)
        } else {
            None
        };
        let returned_bytes = out.len() as u64 * 4;
        inner.workspace(
            tail.as_ref().map_or(bytes, |plan| plan.end()),
            returned_bytes.max(4 * EXPERTS as u64),
            returned_bytes,
            [gated_bytes, weighted_bytes],
        );
        if !inner
            .workspace
            .as_ref()
            .unwrap()
            .inkling_banks
            .contains_key(&banks[0])
        {
            if !banks
                .iter()
                .flatten()
                .all(|m| inner.matrices.contains_key(m))
            {
                return Ok(false);
            }
            let w = inner.workspace.as_ref().unwrap();
            let k = inner.inkling_resident.get().unwrap().as_ref().unwrap();
            let gated = w.scratch[0].as_ref().unwrap();
            let weighted = w.scratch[1].as_ref().unwrap();
            let groups = std::array::from_fn(|phase| {
                let (src, dst, kind) =
                    [(&w.input, gated, up.kind), (gated, weighted, down.kind)][phase];
                let bound: Vec<_> = banks
                    .iter()
                    .map(|pair| {
                        inner.matrices[&pair[phase]].buffer_binding()
                    })
                    .collect();
                let resources = [
                    wgpu::BindingResource::BufferArray(&bound),
                    src.as_entire_binding(),
                    dst.as_entire_binding(),
                    k.controls.as_entire_binding(),
                ];
                let entries: Vec<_> = resources
                    .into_iter()
                    .enumerate()
                    .map(|(i, resource)| wgpu::BindGroupEntry {
                        binding: i as u32,
                        resource,
                    })
                    .collect();
                inner.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("Inkling resident expert planes"),
                    layout: &k.projections[&kind][phase].get_bind_group_layout(0),
                    entries: &entries,
                })
            });
            inner
                .workspace
                .as_mut()
                .unwrap()
                .inkling_banks
                .insert(banks[0], groups);
        }
        // Own the map destination until unmap. All device scratch writes and
        // the copy are enqueued under the backend lock before another submit.
        let detached = if self.inkling_decoders_overlap() && pending.is_none() && inner.inkling_times.is_none() {
            Some(inner.detached_readbacks.acquire(&inner.device, returned_bytes))
        } else { None };
        let w = inner.workspace.as_ref().unwrap();
        let kernels = inner.inkling_resident.get().unwrap().as_ref().unwrap();
        let weighted = w.scratch[1].as_ref().unwrap();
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
            1,
            scale.to_bits(),
            0,
        ];
        inner
            .queue
            .write_buffer(&kernels.controls, 0, &header.map(u32::to_le_bytes).concat());
        inner.queue.write_buffer(
            &kernels.controls,
            BIAS_OFFSET,
            &bias
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>(),
        );
        write_rows(&inner.queue, &w.input, bytes, input.iter().copied())?;
        inner
            .queue
            .write_buffer(&w.parameters[0], 0, &dispatch.parameters);
        let mut encoder = inner
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Inkling resident decode expert graph"),
            });
        let handle = pending.as_ref().map(|_| crate::gpu::InklingHandoff::reserve(inner, returned_bytes));
        let mut timer = super::super::inkling_times::Recorder::new(inner.inkling_times.as_ref(), 5);
        let mut pass = encoder.begin_compute_pass(&Default::default());
        timer.mark(&mut pass);
        inner.dispatch_resources(
            &mut pass,
            &dispatch.pipeline,
            [
                (0, inner.matrices[&router].binding()),
                (1, w.input.as_entire_binding()),
                (2, w.output.as_entire_binding()),
                (3, w.parameters[0].as_entire_binding()),
            ],
            dispatch.groups,
        );
        timer.mark(&mut pass);
        inner.dispatch_buffers(
            &mut pass,
            &kernels.select,
            &[(0, &w.output), (1, &kernels.controls)],
            [1, 1, 1],
        );
        timer.mark(&mut pass);
        for (phase, (height, kind)) in [(down.width, up.kind), (up.width, down.kind)]
            .into_iter()
            .enumerate()
        {
            pass.set_pipeline(&kernels.projections[&kind][phase]);
            pass.set_bind_group(0, &w.inkling_banks[&banks[0]][phase], &[]);
            pass.dispatch_workgroups(height.div_ceil(4) as u32, USED as u32, 1);
            timer.mark(&mut pass);
        }
        if let Some(plan) = &tail {
            plan.record(&inner, &mut pass, &w.input, weighted, handle.as_ref().map_or(&w.output, |h| &h.buffer))?;
        } else {
            inner.dispatch_buffers(
                &mut pass,
                &kernels.combine,
                &[(1, weighted), (2, &w.output), (3, &kernels.controls)],
                [up.width.div_ceil(128) as u32, 1, 1],
            );
        }
        timer.mark(&mut pass);
        drop(pass);
        timer.resolve(&mut encoder);
        let deferred = pending.is_some();
        let mut owned_read = None;
        if let Some(slot) = pending {
            inner.submit_checked(Some(encoder))?;
            *slot = handle;
        } else if let Some(buffer) = detached {
            encoder.copy_buffer_to_buffer(&w.output, 0, &buffer.buffer, 0, returned_bytes);
            let submission = super::super::checked_device_call(&inner.device_failed, "queue submit", || {
                inner.queue.submit(Some(encoder.finish()))
            })?;
            owned_read = Some((buffer, submission));
        } else {
            encoder.copy_buffer_to_buffer(&w.output, 0, &w.readback, 0, returned_bytes);
            inner.submit_checked(Some(encoder))?;
            inner.readback(&w.readback, returned_bytes, out)?;
        }
        let host_us = timed_start.map(|start| start.elapsed().as_secs_f64() * 1e6);
        timer.report(inner, &["router_us", "select_us", "gate_up_us", "down_us", "tail_us"], || serde_json::json!({
            "kind": "resident_decode_experts", "weight_kind": up.kind,
            "backend_wall_us": host_us,
        }))?;
        inner.stats.dispatches += 5;
        inner.stats.readbacks += u64::from(!deferred);
        inner.stats.routed_gpu_steps += 1;
        inner.stats.activation_upload_bytes +=
            bytes + 48 + 4 * EXPERTS as u64 + tail.as_ref().map_or(0, |plan| plan.uploaded_bytes());
        if !deferred { inner.stats.activation_readback_bytes += returned_bytes; }
        if let Some((buffer, submission)) = owned_read {
            let device = inner.device.clone();
            let failed = inner.device_failed.clone();
            drop(guard);
            super::super::consume_readback(&device, &failed, &buffer.buffer, returned_bytes, Some(submission), |mapped| {
                super::super::copy_readback_rows(mapped, &mut [out])
            })?;
            let mut inner = self.lock()?;
            inner.detached_readbacks.recycle(buffer);
        }
        Ok(true)
    }
}
