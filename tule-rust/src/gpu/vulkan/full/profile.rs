//! Opt-in GPU timestamps for the resident graph. Reported intervals include
//! device barriers between the marked groups of dispatches.
use super::{
    buffer, encode_dispatch, invalid, Dispatch, DispatchGroups, DispatchSink, Inner, Projection,
    RecordedCommands, RecordedDispatch,
};
use std::{collections::BTreeMap, io, time::Instant};
use wgpu::{Buffer, BufferUsages as Usage, ComputePass, QuerySet};

pub(in crate::gpu::vulkan) struct Profile {
    queries: QuerySet,
    resolved: Buffer,
    mapped: Buffer,
    count: u32,
    pub(super) detailed_attention: bool,
}

pub(in crate::gpu::vulkan) const ATTENTION_PROJECTION_LABELS: [&str; 6] = [
    "attention query A",
    "attention query B",
    "attention KV projection",
    "attention key heads",
    "attention value expansion",
    "attention final projection",
];

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd, serde::Serialize)]
pub(in crate::gpu::vulkan) struct AttentionProjectionShape {
    input_width: usize,
    output_rows: usize,
    head_count: usize,
    rows_per_head: usize,
    input_stride: usize,
    head_stride: usize,
    ggml_kind: u32,
    encoding: &'static str,
    kernel: &'static str,
    workgroups: [u32; 3],
}

impl AttentionProjectionShape {
    pub(super) fn new(projection: Projection, dispatch: &Dispatch) -> Self {
        let matrix = projection.matrix;
        let encoding = match matrix.kind {
            0 => "F32",
            1 => "F16",
            2 => "Q4_0",
            3 => "Q4_1",
            6 => "Q5_0",
            7 => "Q5_1",
            8 => "Q8_0",
            12 => "Q4_K",
            13 => "Q5_K",
            14 => "Q6_K",
            _ => "unknown",
        };
        Self {
            input_width: matrix.width,
            output_rows: matrix.height,
            head_count: projection.heads,
            rows_per_head: matrix.height / projection.heads,
            input_stride: projection.input_stride,
            head_stride: projection.head_stride,
            ggml_kind: matrix.kind,
            encoding,
            kernel: dispatch.kernel,
            workgroups: dispatch.groups,
        }
    }
}

#[derive(serde::Serialize)]
pub(in crate::gpu::vulkan) struct DecodePlanProfile {
    pub(in crate::gpu::vulkan) rebuilt: bool,
    pub(in crate::gpu::vulkan) cached_shards: u32,
    pub(in crate::gpu::vulkan) dispatched_shards: u32,
    pub(in crate::gpu::vulkan) new_layer_bindings: usize,
}

impl Profile {
    pub(in crate::gpu::vulkan) fn new(inner: &Inner, layers: usize) -> io::Result<Self> {
        Self::allocate(inner, layers, false)
    }

    pub(super) fn glm(inner: &Inner, layers: usize) -> io::Result<Self> {
        let detailed = std::env::var_os("TULEELK_VULKAN_PROFILE_ATTENTION")
            .is_some_and(|value| value == "1");
        Self::allocate(inner, layers, detailed)
    }

    fn allocate(inner: &Inner, layers: usize, detailed_attention: bool) -> io::Result<Self> {
        let stages_per_layer = if detailed_attention { 20 } else { 13 };
        let count = layers
            .checked_mul(stages_per_layer)
            .and_then(|n| n.checked_add(8))
            .filter(|&n| n <= wgpu::QUERY_SET_MAX_QUERIES as usize)
            .ok_or_else(|| invalid("the Vulkan graph has too many stages to timestamp"))?
            as u32;
        let queries = inner.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("GLM Vulkan graph timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count,
        });
        let bytes = u64::from(count) * 8;
        Ok(Self {
            queries,
            count,
            detailed_attention,
            resolved: buffer(
                inner,
                "GLM resolved query timestamps",
                bytes,
                Usage::QUERY_RESOLVE | Usage::COPY_SRC,
            )?,
            mapped: buffer(
                inner,
                "GLM mapped query timestamps",
                bytes,
                Usage::MAP_READ | Usage::COPY_DST,
            )?,
        })
    }

    pub(in crate::gpu::vulkan) fn bytes(&self) -> u64 {
        self.resolved.size() + self.mapped.size()
    }

    pub(in crate::gpu::vulkan) fn resolve(&self, encoder: &mut wgpu::CommandEncoder, marks: &[&str]) {
        let count = marks.len() as u32;
        encoder.resolve_query_set(&self.queries, 0..count, &self.resolved, 0);
        encoder.copy_buffer_to_buffer(&self.resolved, 0, &self.mapped, 0, u64::from(count) * 8);
    }

    pub(in crate::gpu::vulkan) fn report(
        &self,
        inner: &Inner,
        marks: &[&str],
        start: usize,
        batch: usize,
        began: Instant,
        encode_ms: f64,
        decode: Option<DecodePlanProfile>,
        attention: Option<(&[[AttentionProjectionShape; 6]], bool)>,
    ) -> io::Result<()> {
        let period = f64::from(inner.queue.get_timestamp_period()) / 1e6;
        inner.with_readback(&self.mapped, marks.len() as u64 * 8, |bytes| {
            let timestamps: Vec<_> = bytes
                .chunks_exact(8)
                .map(|w| u64::from_le_bytes(w.try_into().expect("eight-byte timestamp")))
                .collect();
            let mut stages = BTreeMap::<_, f64>::new();
            let mut projection_times = BTreeMap::<_, (usize, f64)>::new();
            let mut projection_layers = [0; ATTENTION_PROJECTION_LABELS.len()];
            for (name, pair) in marks.iter().zip(timestamps.windows(2)) {
                let elapsed = pair[1].saturating_sub(pair[0]) as f64 * period;
                *stages.entry(*name).or_default() += elapsed;
                if let Some((layers, _)) = attention {
                    if let Some(index) = ATTENTION_PROJECTION_LABELS.iter().position(|label| label == name) {
                        let layer = projection_layers[index];
                        let shape = layers.get(layer)
                            .ok_or_else(|| invalid("too many attention projection timestamps"))?[index];
                        let (count, time) = projection_times.entry((*name, shape)).or_default();
                        *count += 1;
                        *time += elapsed;
                        projection_layers[index] += 1;
                    }
                }
            }
            let gpu_ms: f64 = stages.values().sum();
            let mut report = serde_json::json!({
                "start": start, "batch": batch, "encode_ms": encode_ms, "gpu_ms": gpu_ms,
                "wall_ms": began.elapsed().as_secs_f64() * 1000.0, "stages_ms": stages,
                "decode_plan": decode,
            });
            if let Some((layers, terminal_cache_only)) = attention {
                let expected = ATTENTION_PROJECTION_LABELS.map(|name| {
                    let skipped = terminal_cache_only && name != "attention KV projection";
                    layers.len().saturating_sub(usize::from(skipped))
                });
                if projection_layers != expected {
                    return Err(invalid("incomplete attention projection timestamps"));
                }
                let details: Vec<_> = projection_times.into_iter().map(|((stage, shape), (calls, gpu_ms))| {
                    serde_json::json!({ "stage": stage, "shape": shape, "calls": calls, "gpu_ms": gpu_ms })
                }).collect();
                report["attention_projection_times"] = details.into();
            }
            eprintln!("Tule Elk Vulkan profile {report}");
            Ok(())
        })
    }
}

pub(in crate::gpu::vulkan) struct ProfiledPass<'a, 'p> {
    pass: ComputePass<'a>,
    profile: Option<&'p Profile>,
    marks: Vec<&'static str>,
    recording: Option<RecordedCommands>,
}

impl<'a, 'p> ProfiledPass<'a, 'p> {
    pub(in crate::gpu::vulkan) fn new(
        pass: ComputePass<'a>,
        profile: Option<&'p Profile>,
        marks: Vec<&'static str>,
    ) -> Self {
        Self {
            pass,
            profile,
            marks,
            recording: None,
        }
    }

    pub(in crate::gpu::vulkan) fn pause(self) -> Vec<&'static str> {
        self.marks
    }

    pub(in crate::gpu::vulkan) fn finish(mut self) -> Vec<&'static str> {
        self.stage("end");
        self.marks
    }

    pub(in crate::gpu::vulkan) fn emit(&mut self, operation: &RecordedDispatch, shards: u32) {
        self.stage(operation.stage);
        encode_dispatch(
            &mut self.pass,
            &operation.pipeline,
            &operation.binding,
            &operation.groups,
            Some(shards),
        );
    }

    pub(in crate::gpu::vulkan) fn begin_recording(&mut self, capacity: usize) {
        self.recording = Some(RecordedCommands {
            operations: Vec::with_capacity(capacity),
            ..Default::default()
        });
    }

    pub(in crate::gpu::vulkan) fn take_recording(&mut self) -> Option<RecordedCommands> {
        self.recording.take()
    }
}

impl DispatchSink for ProfiledPass<'_, '_> {
    fn stage(&mut self, name: &'static str) {
        if let Some(recording) = &mut self.recording {
            recording.stage(name);
        }
        if let Some(profile) = self.profile {
            if self.marks.last().copied() != Some(name) && (self.marks.len() as u32) < profile.count
            {
                self.pass
                    .write_timestamp(&profile.queries, self.marks.len() as u32);
                self.marks.push(name);
            }
        }
    }

    fn record(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        binding: wgpu::BindGroup,
        groups: DispatchGroups,
    ) {
        encode_dispatch(&mut self.pass, pipeline, &binding, &groups, None);
        if let Some(recording) = &mut self.recording {
            recording.record(pipeline, binding, groups);
        }
    }
}
