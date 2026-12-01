//! Each Inkling controller projects a normalized input pair to a narrow gate.
//! Gain and forget both consume that same gate without an intervening CPU read.
use super::{
    buffer_range, device_error, full::BoundProjection, invalid, projection_groups::append_range,
    Inner, MatrixDescriptor, Projection, VulkanBackend, WeightSource,
};
use std::{collections::HashSet, io, num::NonZeroU64, ops::Range, sync::Arc};

pub(super) mod prompt;

/// Write disjoint staging pages in parallel on the same UMA allocation. The
/// queue view stays alive until every worker has finished its exclusive chunk.
#[cfg(target_endian = "little")]
fn copy_feedback_input(mut target: wgpu::WriteOnly<'_, [u8]>, bytes: &[u8]) {
    const BLOCK: usize = 256 * 1024;
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // A model caller can hold the backend lock while its own Rayon pool is
    // saturated by requests waiting for that lock. Copy workers never submit
    // model work or acquire any backend lock and belong to a separate pool.
    static COPY_POOL: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    let enabled = bytes.len() >= 4 * BLOCK
        && *ENABLED.get_or_init(|| {
            std::env::var_os("TULEELK_INKLING_PARALLEL_FEEDBACK_UPLOAD").is_some_and(|v| v == "1")
        })
        // Rayon may run work from its current registry while waiting for an
        // in-place scope in another registry. Never wait this way on a caller
        // pool worker while holding the submission lock.
        && rayon::current_thread_index().is_none()
        && rayon::current_num_threads() > 1;
    let pool = enabled.then(|| COPY_POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(rayon::current_num_threads().min(8))
            .thread_name(|i| format!("inkling-upload-{i}"))
            .build()
            .ok()
    }).as_ref()).flatten();
    let Some(pool) = pool else {
        target.copy_from_slice(bytes);
        return;
    };
    let (blocks, mut remaining) = target.into_chunks::<BLOCK>();
    let mut source = bytes.chunks_exact(BLOCK);
    remaining.copy_from_slice(source.remainder());
    pool.in_place_scope(|scope| {
        for (target, data) in blocks.into_iter().zip(&mut source) {
            scope.spawn(move |_| {
                let mut target: wgpu::WriteOnly<[u8]> = target.into();
                target.copy_from_slice(data);
            });
        }
    });
}

enum PairInput<'a> {
    Rows(&'a [Vec<f32>]),
    Scales(&'a [Vec<f32>]),
    SharedCurrentScales(&'a [Vec<f32>]),
}

struct BlendLayout {
    pair: Range<u64>,
    output: Range<u64>,
}
struct Layout {
    pair: Range<u64>,
    gate: Range<u64>,
    gains: [Range<u64>; 2],
    blend: Option<BlendLayout>,
    scales: Option<Range<u64>>,
}

impl VulkanBackend {
    pub(crate) fn try_inkling_feedback(
        &self,
        matrices: &[[MatrixDescriptor; 3]],
        normalized: &[Vec<f32>],
        source: &Arc<impl WeightSource + 'static>,
        outputs: &mut [&mut [f32]],
    ) -> io::Result<bool> {
        let source: Arc<dyn WeightSource> = source.clone();
        self.lock()?.inkling_feedback(
            matrices,
            PairInput::Rows(normalized),
            None,
            &source,
            outputs,
        )
    }
    pub(crate) fn try_inkling_feedback_scaled_in_place(
        &self,
        matrices: &[[MatrixDescriptor; 3]],
        scales: &[Vec<f32>],
        current: &mut [Vec<f32>],
        messages: &[Vec<f32>],
        source: &Arc<impl WeightSource + 'static>,
    ) -> io::Result<bool> {
        let source: Arc<dyn WeightSource> = source.clone();
        let mut inner = self.lock()?;
        let lengths: Vec<_> = current.iter().map(Vec::len).collect();
        let Some(bytes) = inner.submit_inkling_feedback(
            matrices, PairInput::Scales(scales), Some((current, messages)), &source, &lengths, None,
        )? else {
            return Ok(false);
        };
        // Input staging is complete. Mapping succeeds before any current row is overwritten.
        let mut outputs: Vec<_> = current.iter_mut().map(Vec::as_mut_slice).collect();
        inner.finish_inkling_feedback(bytes, &mut outputs)?;
        Ok(true)
    }
    pub(crate) fn try_inkling_feedback_blend(
        &self,
        matrices: &[[MatrixDescriptor; 3]],
        normalized: &[Vec<f32>],
        current: &[Vec<f32>],
        messages: &[Vec<f32>],
        source: &Arc<impl WeightSource + 'static>,
        outputs: &mut [&mut [f32]],
    ) -> io::Result<bool> {
        let source: Arc<dyn WeightSource> = source.clone();
        self.lock()?.inkling_feedback(
            matrices,
            PairInput::Rows(normalized),
            Some((current, messages)),
            &source,
            outputs,
        )
    }
}

impl Inner {
    fn inkling_feedback(
        &mut self,
        matrices: &[[MatrixDescriptor; 3]],
        input: PairInput,
        raw: Option<(&[Vec<f32>], &[Vec<f32>])>,
        source: &Arc<dyn WeightSource>,
        outputs: &mut [&mut [f32]],
    ) -> io::Result<bool> {
        let lengths: Vec<_> = outputs.iter().map(|row| row.len()).collect();
        let Some(bytes) = self.submit_inkling_feedback(matrices, input, raw, source, &lengths, None)? else {
            return Ok(false);
        };
        self.finish_inkling_feedback(bytes, outputs)?;
        Ok(true)
    }

    fn finish_inkling_feedback(&mut self, bytes: u64, outputs: &mut [&mut [f32]]) -> io::Result<()> {
        self.readback_rows(&self.workspace.as_ref().unwrap().readback, bytes, outputs)?;
        self.stats.readbacks += 1;
        self.stats.activation_readback_bytes += bytes;
        Ok(())
    }

    fn submit_inkling_feedback(
        &mut self,
        matrices: &[[MatrixDescriptor; 3]],
        input: PairInput,
        raw: Option<(&[Vec<f32>], &[Vec<f32>])>,
        source: &Arc<dyn WeightSource>,
        output_lengths: &[usize],
        prompt: Option<&prompt::Prepared>,
    ) -> io::Result<Option<u64>> {
        let shared = matches!(input, PairInput::SharedCurrentScales(_));
        let (host_rows, scaled) = match input {
            PairInput::Rows(rows) => (rows, false),
            PairInput::Scales(scales) | PairInput::SharedCurrentScales(scales) => (scales, true),
        };
        let count = matrices.len();
        let outputs_per_controller = if raw.is_some() { 1 } else { 2 };
        if !(1..=3).contains(&count)
            || host_rows.len() != count
            || output_lengths.len() != outputs_per_controller * count
            || raw.is_some_and(|(a, b)| a.len() != if shared { 1 } else { count } || b.len() != count)
        {
            return Err(invalid("invalid Inkling controller group"));
        }
        let input_width = matrices[0][0].width;
        let host_width = if scaled { 2 } else { input_width };
        if input_width == 0 || host_rows[0].is_empty() || host_rows[0].len() % host_width != 0 {
            return Err(invalid("invalid Inkling controller input"));
        }
        let batch = host_rows[0].len() / host_width;
        let mut normalized_end = 0;
        let mut layout = Vec::with_capacity(count);
        let (mut gate_end, mut out_end, mut read_bytes) = (0, 0, 0_u64);
        let mut blend_end = 0;
        let shared_bytes = if shared { self.activation_bytes(matrices[0][1].height, batch)? } else { 0 };
        let mut input_end = shared_bytes;
        for (i, &[down, gain, forget]) in matrices.iter().enumerate() {
            let output_len = output_lengths[i * outputs_per_controller];
            if input_width != down.width
                || host_width.checked_mul(batch) != Some(host_rows[i].len())
                || gain.height.checked_mul(2) != Some(input_width)
                || gain.width != down.height
                || forget.width != down.height
                || forget.height != gain.height
                || gain.height.checked_mul(batch) != Some(output_len)
                || output_lengths[(i + 1) * outputs_per_controller - 1] != output_len
                || raw.is_some_and(|(a, b)| a[if shared { 0 } else { i }].len() != output_len || b[i].len() != output_len)
            {
                return Err(invalid("incompatible Inkling controller matrices"));
            }
            let pair_bytes = self.activation_bytes(down.width, batch)?;
            let gate_bytes = self.activation_bytes(down.height, batch)?;
            let gain_bytes = self.activation_bytes(gain.height, batch)?;
            if raw.is_some()
                && (output_len * if scaled { 2 } else { 1 }).div_ceil(128)
                    > self.max_workgroups as usize
            {
                return Ok(None);
            }
            layout.push(Layout {
                pair: append_range(
                    if scaled {
                        &mut normalized_end
                    } else {
                        &mut input_end
                    },
                    pair_bytes,
                    self.storage_alignment,
                )?,
                scales: if scaled {
                    Some(append_range(
                        &mut input_end,
                        self.activation_bytes(2, batch)?,
                        self.storage_alignment,
                    )?)
                } else {
                    None
                },
                gate: append_range(&mut gate_end, gate_bytes, self.storage_alignment)?,
                gains: [
                    append_range(&mut out_end, gain_bytes, self.storage_alignment)?,
                    append_range(&mut out_end, gain_bytes, self.storage_alignment)?,
                ],
                blend: if raw.is_some() {
                    Some(BlendLayout {
                        pair: append_range(&mut input_end, if shared { gain_bytes } else { pair_bytes }, self.storage_alignment)?,
                        output: append_range(&mut blend_end, gain_bytes, self.storage_alignment)?,
                    })
                } else {
                    None
                },
            });
            read_bytes += outputs_per_controller as u64 * gain_bytes;
        }
        let protected: HashSet<_> = matrices.iter().flatten().copied().collect();
        let required = Self::encoded_bytes(
            protected
                .iter()
                .filter(|m| !self.host_placement.contains(m)),
        )?;
        let uniform_bytes = self.uniform_alignment * (3 * count) as u64;
        if self.weight_budget().is_some_and(|limit| required > limit)
            || [
                input_end,
                gate_end,
                out_end,
                blend_end,
                normalized_end,
                uniform_bytes,
            ]
            .into_iter()
            .any(|n| n > self.max_matrix_bytes)
        {
            return Ok(None);
        }
        let norm_cache = if shared { &self.inkling_feedback_norm_shared } else { &self.inkling_feedback_norm };
        if scaled
            && norm_cache
                .get_or_init(|| {
                    super::optional_pipeline(&self.device, "Inkling feedback normalization", || {
                        let module =
                            self.device
                                .create_shader_module(wgpu::ShaderModuleDescriptor {
                                    label: Some("Inkling feedback normalization"),
                                    source: wgpu::ShaderSource::Wgsl(
                                        if shared { include_str!("inkling_feedback_norm_shared.wgsl") } else { include_str!("inkling_feedback_norm.wgsl") }.into(),
                                    ),
                                });
                        self.device
                            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                                label: Some("Inkling feedback normalization"),
                                layout: None,
                                module: &module,
                                entry_point: Some("normalize"),
                                compilation_options: Default::default(),
                                cache: None,
                            })
                    })
                })
                .is_none()
        {
            return Ok(None);
        }
        // The published rank-64 FP32 branches can share a gate tile and write
        // the blended residual directly. Other shapes follow the existing graph.
        let expand_cache = if shared { &self.inkling_feedback_expand_shared } else { &self.inkling_feedback_expand };
        let fused_expand = self.inkling_tiles
            && raw.is_some()
            && batch >= 16
            && matrices.iter().all(|&[_, gain, forget]| {
                gain.kind == 0 && forget.kind == 0 && gain.width == 64 && gain.height == 2304
            })
            && self.device.limits().max_compute_workgroup_storage_size >= 21_760
            && expand_cache.get_or_init(|| {
                super::optional_pipeline(&self.device, "Inkling fused feedback expansion", || {
                    let shader = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
                        label: Some("Inkling feedback projection and blend"),
                        source: wgpu::ShaderSource::Wgsl(if shared {
                            concat!(include_str!("inkling_feedback/shared_input.wgsl"), include_str!("inkling_feedback_expand.wgsl"))
                        } else {
                            concat!(include_str!("inkling_feedback/paired_input.wgsl"), include_str!("inkling_feedback_expand.wgsl"))
                        }.into()),
                    });
                    self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some("Inkling feedback projection and blend"),
                        layout: None,
                        module: &shader,
                        entry_point: Some("expand"),
                        compilation_options: Default::default(),
                        cache: None,
                    })
                })
            }).is_some();
        if shared && !fused_expand { return Ok(None); }
        let bind = |inner: &mut Self, uniforms: &mut Vec<u8>, matrix| {
            inner.upload(matrix, source, |m| protected.contains(m))?;
            BoundProjection::prepare(inner, uniforms, Projection::dense(matrix), batch)
        };
        let mut uniforms = Vec::new();
        let mut plans = Vec::with_capacity(count);
        for &[down, gain, forget] in matrices {
            plans.push([
                bind(self, &mut uniforms, down)?,
                bind(self, &mut uniforms, gain)?,
                bind(self, &mut uniforms, forget)?,
            ]);
        }
        if raw.is_some() && !fused_expand && self.inkling_feedback_blend.is_none() {
            let module = self
                .device
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("Inkling feedback blend"),
                    source: wgpu::ShaderSource::Wgsl(
                        include_str!("inkling_feedback_blend.wgsl").into(),
                    ),
                });
            self.inkling_feedback_blend = Some(self.device.create_compute_pipeline(
                &wgpu::ComputePipelineDescriptor {
                    label: Some("Inkling gain and forget residual blend"),
                    layout: None,
                    module: &module,
                    entry_point: Some("blend"),
                    compilation_options: Default::default(),
                    cache: None,
                },
            ));
        }
        if raw.is_some() {
            self.workspace(
                input_end,
                blend_end.max(normalized_end),
                if prompt.is_some() { 4 } else { read_bytes },
                [gate_end, if fused_expand { 0 } else { out_end }],
            );
        } else {
            self.workspace(input_end, out_end, read_bytes, [gate_end, 0]);
        }
        self.reserve_grouped_uniforms(uniform_bytes);
        let parameters = self
            .grouped_parameters
            .as_ref()
            .expect("reserved grouped uniforms");
        let workspace = self
            .workspace
            .as_ref()
            .expect("reserved feedback workspace");
        let gates = workspace.scratch[0]
            .as_ref()
            .expect("reserved gate scratch");
        self.queue.write_buffer(parameters, 0, &uniforms);
        let mut upload = self
            .queue
            .write_buffer_with(&workspace.input, 0, NonZeroU64::new(input_end).unwrap())
            .ok_or_else(|| device_error("Vulkan feedback input staging allocation failed"))?;
        let mut write = |start: u64, data: &[f32]| {
            let a = start as usize;
            let target = upload.slice(a..a + 4 * data.len());
            #[cfg(target_endian = "little")]
            copy_feedback_input(target, bytemuck::cast_slice(data));
            #[cfg(target_endian = "big")]
            for (dst, src) in target.into_chunks::<4>().0.into_iter().zip(data) {
                dst.write(src.to_le_bytes());
            }
        };
        if shared { write(0, &raw.expect("shared feedback source").0[0]); }
        for (i, l) in layout.iter().enumerate() {
            write(l.scales.as_ref().unwrap_or(&l.pair).start, &host_rows[i]);
            if let (Some((a, b)), Some(blend)) = (raw, &l.blend) {
                if shared {
                    write(blend.pair.start, &b[i]);
                } else {
                    write(blend.pair.start, &a[i]);
                    write(blend.pair.start + (a[i].len() * 4) as u64, &b[i]);
                }
            }
        }
        drop(upload);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Inkling feedback controllers"),
            });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        if scaled {
            let pipeline = (if shared { &self.inkling_feedback_norm_shared } else { &self.inkling_feedback_norm })
                .get()
                .and_then(Option::as_ref)
                .expect("initialized normalization");
            for l in &layout {
                let r = &l.blend.as_ref().expect("raw feedback pair").pair;
                let scale = l.scales.as_ref().expect("feedback scale pair");
                if shared {
                    self.dispatch_resources(&mut pass, pipeline, [
                        (0, buffer_range(&workspace.input, r.start, shared_bytes)),
                        (1, buffer_range(&workspace.input, scale.start, scale.end-scale.start)),
                        (2, buffer_range(&workspace.output, l.pair.start, l.pair.end-l.pair.start)),
                        (3, buffer_range(&workspace.input, 0, shared_bytes)),
                    ], [((l.pair.end - l.pair.start) / 4).div_ceil(128) as u32, 1, 1]);
                    continue;
                }
                self.dispatch_resources(
                    &mut pass,
                    pipeline,
                    [
                        (0, buffer_range(&workspace.input, r.start, r.end - r.start)),
                        (
                            1,
                            buffer_range(&workspace.input, scale.start, scale.end - scale.start),
                        ),
                        (
                            2,
                            buffer_range(
                                &workspace.output,
                                l.pair.start,
                                l.pair.end - l.pair.start,
                            ),
                        ),
                    ],
                    [((r.end - r.start) / 4).div_ceil(128) as u32, 1, 1],
                );
            }
        }
        let pair_buffer = if scaled {
            &workspace.output
        } else {
            &workspace.input
        };
        let mut dispatch = |p: &BoundProjection,
                            input: &wgpu::Buffer,
                            i: &Range<u64>,
                            output: &wgpu::Buffer,
                            o: &Range<u64>| {
            self.dispatch_resources(
                &mut pass,
                &p.dispatch.pipeline,
                [
                    (0, self.matrices[&p.matrix].binding()),
                    (1, buffer_range(input, i.start, i.end - i.start)),
                    (2, buffer_range(output, o.start, o.end - o.start)),
                    (3, p.parameters(parameters)),
                ],
                p.dispatch.groups,
            );
        };
        for (plan, l) in plans.iter().zip(&layout) {
            dispatch(&plan[0], pair_buffer, &l.pair, gates, &l.gate);
        }
        if fused_expand {
            let pipeline = (if shared { &self.inkling_feedback_expand_shared } else { &self.inkling_feedback_expand }).get().unwrap().as_ref().unwrap();
            for (&[_, gain, forget], l) in matrices.iter().zip(&layout) {
                let blend = l.blend.as_ref().unwrap();
                let binding = |b, r: &Range<u64>| buffer_range(b, r.start, r.end - r.start);
                if shared {
                    self.dispatch_resources(&mut pass, pipeline, [
                        (0, self.matrices[&gain].binding()),
                        (1, self.matrices[&forget].binding()),
                        (2, binding(gates, &l.gate)),
                        (3, binding(&workspace.input, &blend.pair)),
                        (4, binding(&workspace.output, &blend.output)),
                        (5, buffer_range(&workspace.input, 0, shared_bytes)),
                    ], [gain.height.div_ceil(32) as u32, batch.div_ceil(16) as u32, 1]);
                    continue;
                }
                self.dispatch_resources(&mut pass, pipeline, [
                    (0, self.matrices[&gain].binding()),
                    (1, self.matrices[&forget].binding()),
                    (2, binding(gates, &l.gate)),
                    (3, binding(&workspace.input, &blend.pair)),
                    (4, binding(&workspace.output, &blend.output)),
                ], [gain.height.div_ceil(32) as u32, batch.div_ceil(16) as u32, 1]);
            }
        } else {
            let branches = if raw.is_some() {
                workspace.scratch[1]
                    .as_ref()
                    .expect("reserved feedback branches")
            } else {
                &workspace.output
            };
            for (plan, l) in plans.iter().zip(&layout) {
                for (p, o) in plan[1..].iter().zip(&l.gains) {
                    dispatch(p, gates, &l.gate, branches, o);
                }
            }
            if raw.is_some() {
                let pipeline = self
                    .inkling_feedback_blend
                    .as_ref()
                    .expect("initialized feedback blend");
                for l in &layout {
                    let blend = l.blend.as_ref().expect("allocated blend layout");
                    let out = &blend.output;
                    let binding = |b, r: &Range<u64>| buffer_range(b, r.start, r.end - r.start);
                    self.dispatch_resources(
                        &mut pass,
                        pipeline,
                        [
                            (0, binding(&workspace.input, &blend.pair)),
                            (1, binding(branches, &l.gains[0])),
                            (2, binding(branches, &l.gains[1])),
                            (3, binding(&workspace.output, out)),
                        ],
                        [((out.end - out.start) / 4).div_ceil(128) as u32, 1, 1],
                    );
                }
            }
        }
        if let Some(p) = prompt {
            self.dispatch_resources(&mut pass, &p.kernel, [
                (0, buffer_range(&workspace.output, 0, read_bytes)),
                (1, p.gains.as_entire_binding()),
                (2, buffer_range(p.result.buffer(), 0, read_bytes)),
            ], [batch as u32, count as u32, 1]);
        }
        drop(pass);
        if prompt.is_none() {
            let mut packed = 0;
            for output in layout.iter().flat_map(|l| match &l.blend {
                Some(blend) => std::slice::from_ref(&blend.output),
                None => &l.gains[..],
            }) {
                let bytes = output.end - output.start;
                encoder.copy_buffer_to_buffer(
                    &workspace.output,
                    output.start,
                    &workspace.readback,
                    packed,
                    bytes,
                );
                packed += bytes;
            }
        }
        self.submit_checked(Some(encoder))?;
        if prompt.is_some() {
            self.stats.dispatches += 1;
            if count == 1 {
                self.stats.inkling_feedback_ffn_bridge_calls += 1;
            } else {
                self.stats.inkling_feedback_attention_bridge_calls += 1;
            }
        }
        let projections_and_blend = if fused_expand { 2 } else { 3 + u64::from(raw.is_some()) };
        self.stats.dispatches += (projections_and_blend + u64::from(scaled)) * count as u64;
        self.stats.activation_upload_bytes += input_end;
        Ok(Some(read_bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_endian = "little")]
    #[test]
    fn feedback_upload_handles_partial_pages_and_callers_in_nested_pools() {
        use rayon::prelude::*;
        let source: Vec<u8> = (0..1_200_091).map(|i| (i % 251) as u8).collect();
        // The normal OS submission thread takes the dedicated-pool path. A
        // caller that already runs on a Rayon worker must take the serial path.
        let mut external = vec![0u8; source.len()];
        copy_feedback_input(wgpu::WriteOnly::from(external.as_mut_slice()), &source);
        assert_eq!(external, source);
        for workers in [1, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build().unwrap();
            let lock = std::sync::Mutex::new(());
            let verify = || {
                let _backend_guard = lock.lock().unwrap();
                let mut dest = vec![0u8; source.len()];
                copy_feedback_input(wgpu::WriteOnly::from(dest.as_mut_slice()), &source);
                assert_eq!(dest, source);
            };
            pool.install(|| {
                (0..workers).into_par_iter().for_each(|_| { rayon::join(verify, verify); });
            });
        }
    }

    #[test]
    #[ignore = "requires a Vulkan compute device"]
    fn controller_graph_preserves_both_branches_and_falls_back_before_allocating() {
        check_controller_graph(13, 7, &[1, 17]);
        check_controller_graph(2304, 64, &[33]);
    }

    fn check_controller_graph(emb: usize, rank: usize, batches: &[usize]) {
        let gpu = VulkanBackend::with_device(None).unwrap();
        let mut data = Vec::new();
        let mut matrix = |width, height| {
            let offset = data.len();
            for i in 0..width * height {
                let value = ((offset / 4 + i * 31) % 47) as f32 * 0.015625 - 0.35;
                data.extend_from_slice(&value.to_le_bytes());
            }
            MatrixDescriptor {
                offset,
                width,
                height,
                kind: 0,
            }
        };
        let controls: Vec<_> = (0..3)
            .map(|_| [matrix(2 * emb, rank), matrix(rank, emb), matrix(rank, emb)])
            .collect();
        let weights = Arc::new(data);
        for &batch in batches {
            let pairs: Vec<Vec<f32>> = (0..3)
                .map(|c| {
                    (0..2 * emb * batch)
                        .map(|i| ((i + c * 5) % 23) as f32 / 16. - 0.72)
                        .collect()
                })
                .collect();
            for count in [1, 3] {
                let mut expected = Vec::new();
                for (&[down, gain, forget], input) in controls[..count].iter().zip(&pairs) {
                    let mut gate = vec![0.; rank * batch];
                    gpu.multiply(down, &weights, input, batch, &mut gate)
                        .unwrap();
                    let mut a = vec![0.; emb * batch];
                    let mut b = a.clone();
                    gpu.multiply_groups(
                        &[(gain, &gate), (forget, &gate)],
                        &weights,
                        &mut [&mut a, &mut b],
                    )
                    .unwrap();
                    expected.extend([a, b]);
                }
                let mut output = vec![vec![0.; emb * batch]; 2 * count];
                let mut slices: Vec<_> = output.iter_mut().map(Vec::as_mut_slice).collect();
                let before = gpu.stats().unwrap();
                assert!(gpu
                    .try_inkling_feedback(
                        &controls[..count],
                        &pairs[..count],
                        &weights,
                        &mut slices
                    )
                    .unwrap());
                let after = gpu.stats().unwrap();
                assert_eq!(after.dispatches - before.dispatches, (3 * count) as u64);
                assert_eq!(after.readbacks - before.readbacks, 1);
                assert_eq!(output, expected);
                let current: Vec<Vec<f32>> = pairs[..count]
                    .iter()
                    .map(|p| p[..emb * batch].to_vec())
                    .collect();
                let messages: Vec<Vec<f32>> = pairs[..count]
                    .iter()
                    .map(|p| p[emb * batch..].to_vec())
                    .collect();
                let mut blended = vec![vec![0.; emb * batch]; count];
                let mut slices: Vec<_> = blended.iter_mut().map(Vec::as_mut_slice).collect();
                assert!(gpu
                    .try_inkling_feedback_blend(
                        &controls[..count],
                        &pairs[..count],
                        &current,
                        &messages,
                        &weights,
                        &mut slices
                    )
                    .unwrap());
                let after_blend = gpu.stats().unwrap();
                assert_eq!(after_blend.readbacks - after.readbacks, 1);
                let fast = gpu.lock().unwrap().inkling_feedback_expand.get()
                    .is_some_and(Option::is_some);
                assert_eq!(
                    after_blend.dispatches - after.dispatches,
                    (if fast { 2 } else { 4 } * count) as u64
                );
                assert_eq!(
                    after_blend.activation_readback_bytes - after.activation_readback_bytes,
                    (4 * emb * batch * count) as u64
                );
                // Compare device normalization with the explicit Rust multiply on unequal
                // current/message scales, irregular width and multiple interleaved tokens.
                let scales: Vec<Vec<f32>> = (0..count)
                    .map(|i| {
                        (0..2 * batch)
                            .map(|j| 0.23 + (j + i) as f32 / 37.)
                            .collect()
                    })
                    .collect();
                let host_pairs: Vec<Vec<f32>> = (0..count)
                    .map(|i| {
                        let mut pair = Vec::new();
                        for t in 0..batch {
                            for (side, plane) in [&current[i], &messages[i]].iter().enumerate() {
                                pair.extend(
                                    plane[t * emb..(t + 1) * emb]
                                        .iter()
                                        .map(|v| v * scales[i][2 * t + side]),
                                );
                            }
                        }
                        pair
                    })
                    .collect();
                let mut host = vec![vec![0.; emb * batch]; count];
                let mut device = current.clone();
                assert!(
                    gpu.try_inkling_feedback_blend(
                        &controls[..count],
                        &host_pairs,
                        &current,
                        &messages,
                        &weights,
                        &mut host.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>()
                    )
                    .unwrap()
                );
                assert!(
                    gpu.try_inkling_feedback_scaled_in_place(
                        &controls[..count],
                        &scales,
                        &mut device,
                        &messages,
                        &weights
                    )
                    .unwrap()
                );
                assert_eq!(host, device);
                if count == 1 && emb == 2304 {
                    let gain: Vec<_> = (0..emb).map(|i| 1.31 - (i % 23) as f32 / 29.).collect();
                    let epsilon = 1e-5;
                    let before = gpu.stats().unwrap();
                    let ffn = gpu.try_inkling_feedback_ffn(
                        &controls[..1], &scales, &current, &messages, &weights, &gain, epsilon, (1, 2),
                    ).unwrap().expect("supported one-plane FFN feedback");
                    assert_eq!(ffn.planes(), 1);
                    let after = gpu.stats().unwrap();
                    assert_eq!(after.readbacks, before.readbacks);
                    assert_eq!(after.inkling_feedback_ffn_bridge_calls - before.inkling_feedback_ffn_bridge_calls, 1);
                    let mut actual = [Vec::new()];
                    ffn.finish(&gpu, &mut actual).unwrap();
                    for row in host[0].chunks_exact_mut(emb) {
                        let scale = (row.iter().map(|x| x*x).sum::<f32>() / emb as f32 + epsilon).sqrt().recip();
                        for (x, &gain) in row.iter_mut().zip(&gain) { *x = (*x * scale) * gain; }
                    }
                    assert_eq!(actual[0], host[0], "post-feedback FFN plane");
                }
                if count == 3 && emb == 2304 {
                    let gains: [Vec<f32>; 3] = std::array::from_fn(|side| {
                        (0..emb).map(|i| 0.87 + ((i + side) % 19) as f32 / 11.).collect()
                    });
                    let gains = gains.each_ref().map(Vec::as_slice);
                    let epsilon = 1e-5;
                    let before = gpu.stats().unwrap();
                    let produce = |inputs: &[Vec<f32>]| gpu.try_inkling_feedback_attention(
                        &controls, &scales, inputs, &messages, &weights, gains, epsilon, (1, 2),
                    ).unwrap().expect("supported post-feedback normalization");
                    let first = produce(&current);
                    let second = produce(&messages);
                    let after = gpu.stats().unwrap();
                    assert_eq!(after.readbacks, before.readbacks);
                    assert_eq!(after.inkling_feedback_attention_bridge_calls - before.inkling_feedback_attention_bridge_calls, 2);
                    let mut values = vec![Vec::new(); 3];
                    first.finish(&gpu, &mut values).unwrap();
                    let mut other = vec![Vec::new(); 3];
                    second.finish(&gpu, &mut other).unwrap();
                    assert_ne!(values, other);
                    if fast {
                        let repeated = vec![current[0].clone(); 3];
                        let before = gpu.stats().unwrap();
                        let legacy = produce(&repeated);
                        let middle = gpu.stats().unwrap();
                        let shared = produce(&current[..1]);
                        let after = gpu.stats().unwrap();
                        assert_eq!(
                            (middle.activation_upload_bytes - before.activation_upload_bytes)
                                - (after.activation_upload_bytes - middle.activation_upload_bytes),
                            (2 * emb * batch * 4) as u64
                        );
                        let mut legacy_values = [Vec::new(), Vec::new(), Vec::new()];
                        let mut shared_values = [Vec::new(), Vec::new(), Vec::new()];
                        legacy.finish(&gpu, &mut legacy_values).unwrap();
                        shared.finish(&gpu, &mut shared_values).unwrap();
                        assert_eq!(shared_values, legacy_values);
                    }
                    for (i, plane) in host.iter_mut().enumerate() {
                        for row in plane.chunks_exact_mut(emb) {
                            let norm = (row.iter().map(|x| x*x).sum::<f32>() / emb as f32 + epsilon).sqrt().recip();
                            for (x, gain) in row.iter_mut().zip(gains[i]) { *x = (*x * norm) * gain; }
                        }
                        assert_eq!(values[i], *plane, "post-feedback plane {i}");
                    }
                }
                for (i, computed) in blended.iter().enumerate() {
                    for (k, &x) in computed.iter().enumerate() {
                        let cur = current[i][k];
                        let reference = (cur - expected[2 * i + 1][k].tanh() * cur)
                            + expected[2 * i][k].tanh() * messages[i][k];
                        assert!((x - reference).abs() < 2e-6, "{x} != {reference}");
                    }
                }
            }
        }
        // Only one matrix can reside in this budget. The original sequential path can run.
        let budget = (2 * emb * rank * 4) as u64;
        gpu.set_weight_budget(Some(budget)).unwrap();
        let before = gpu.stats().unwrap();
        let pairs = vec![vec![0.3; 2 * emb]];
        let mut a = vec![0.; emb];
        let mut b = a.clone();
        assert!(!gpu
            .try_inkling_feedback(&controls[..1], &pairs, &weights, &mut [&mut a, &mut b])
            .unwrap());
        let mut current = vec![vec![1.; emb]];
        let message = vec![vec![0.; emb]];
        assert!(!gpu
            .try_inkling_feedback_blend(
                &controls[..1],
                &pairs,
                &current,
                &message,
                &weights,
                &mut [&mut a]
            )
            .unwrap());
        let original = current.clone();
        assert!(!gpu.try_inkling_feedback_scaled_in_place(
            &controls[..1], &[vec![1.; 2]], &mut current, &message, &weights,
        ).unwrap());
        assert_eq!(current, original);
        let after = gpu.stats().unwrap();
        assert_eq!(after.uploads, before.uploads);
        assert_eq!(after.dispatches, before.dispatches);
        let [down, gain, forget] = controls[0];
        let mut gate = vec![0.; rank];
        gpu.multiply(down, &weights, &pairs[0], 1, &mut gate)
            .unwrap();
        gpu.multiply_groups(
            &[(gain, &gate), (forget, &gate)],
            &weights,
            &mut [&mut a, &mut b],
        )
        .unwrap();
        assert!(gpu.stats().unwrap().weight_bytes <= budget);
        assert!(a.iter().chain(&b).all(|v| v.is_finite()));
    }
}

#[cfg(test)]
mod probe;
