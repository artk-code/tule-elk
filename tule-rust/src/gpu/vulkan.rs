//! Vulkan compute backend and device-resident inference graphs.
mod host_weights;
pub(crate) mod inkling_archive;
pub(super) mod inkling_attention;
mod dense;
mod detached_readback;
mod dense_q4;
mod mla;
mod routed;
mod routed_matvec;
mod inkling_feedback;
pub(crate) use inkling_feedback::prompt::InklingPromptFeedback;
mod inkling_times;
pub(super) mod inkling_tail;
pub(super) mod inkling_handoff;
mod projection_groups;
mod inkling_experts;
pub(crate) use inkling_experts::prompt_bridge::{InklingPromptBridge, InklingPromptTail};
mod preload;
mod full;
pub(crate) use dense::{DenseLayer, DenseSession};
pub(crate) use full::{FullFfn, FullLayer, FullOutput, FullSession};
pub(crate) use mla::{MlaCache, MlaLayer, MlaRouter, MlaStep};

use super::{DeviceInfo, MatrixDescriptor, ResidentStats};
use crate::weight_source::WeightSource;
use std::{
    collections::{HashMap, HashSet},
    io,
    num::NonZeroU64,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering}, Arc, Mutex},
    time::{Duration, Instant},
};
use wgpu::util::DeviceExt;
// The isolated opt-in uses wgpu's capability-checked cooperative matrix API.
#[allow(unsafe_code)]
fn enable_experimental_cooperative_matrix() -> wgpu::ExperimentalFeatures {
    unsafe { wgpu::ExperimentalFeatures::enabled() }
}

#[allow(unsafe_code)]
fn accelerated_packed_dot(adapter: &wgpu::Adapter) -> bool {
    use ash::vk;
    // These queries only read the physical device pinned by the guard.
    let Some(hal) = (unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() }) else {
        return false;
    };
    let shared = hal.shared_instance();
    if shared.instance_api_version() < vk::API_VERSION_1_1 {
        return false;
    }
    let instance = shared.raw_instance();
    let physical = hal.raw_physical_device();
    let base = unsafe { instance.get_physical_device_properties(physical) };
    if base.api_version < vk::API_VERSION_1_3 {
        return false;
    }
    let mut dot = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default().push_next(&mut dot);
    unsafe { instance.get_physical_device_properties2(physical, &mut properties) };
    dot.integer_dot_product4x8_bit_packed_signed_accelerated == vk::TRUE
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}
fn device_error(message: impl Into<String>) -> io::Error {
    io::Error::other(message.into())
}

fn check_device_health(failed: &AtomicBool) -> io::Result<()> {
    if failed.load(Ordering::Acquire) {
        return Err(device_error("Vulkan device is unavailable"));
    }
    Ok(())
}

fn checked_device_call<T>(
    failed: &AtomicBool,
    operation: &str,
    call: impl FnOnce() -> T,
) -> io::Result<T> {
    check_device_health(failed)?;
    // wgpu can panic while reporting a native device error. Keep that
    // unwind inside the call so the resident graph and its lock survive.
    let value = catch_unwind(AssertUnwindSafe(call)).map_err(|_| {
        failed.store(true, Ordering::Release);
        device_error(format!("Vulkan {operation} failed"))
    })?;
    check_device_health(failed)?;
    Ok(value)
}

fn wait_for_device<T>(
    device: &wgpu::Device,
    failed: &AtomicBool,
    operation: &str,
    poll_interval: Option<Duration>,
    submission: Option<wgpu::SubmissionIndex>,
    mut completed: impl FnMut(wgpu::PollStatus) -> Option<T>,
) -> io::Result<T> {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            // The driver may still own in-flight buffers. Disable further use
            // of this backend before allowing their logical charge to drop.
            failed.store(true, Ordering::Release);
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                format!("Vulkan {operation} did not complete in 30 seconds"),
            ));
        }
        // A readback follows the current submission under the backend lock. A
        // bounded native fence wait lets its mapping callback wake us immediately.
        // Independently tracked submissions may finish before later work in the queue.
        let mode = match poll_interval {
            None => wgpu::PollType::Wait { submission_index: submission.clone(), timeout: Some(remaining) },
            Some(_) => wgpu::PollType::Poll,
        };
        match checked_device_call(failed, operation, || device.poll(mode))? {
            Ok(status) => {
                if let Some(value) = completed(status) {
                    return Ok(value);
                }
            }
            Err(wgpu::PollError::Timeout) => continue,
            Err(error) => {
                failed.store(true, Ordering::Release);
                return Err(device_error(format!("Vulkan {operation} failed: {error}")));
            }
        }
        if let Some(interval) = poll_interval {
            std::thread::sleep(interval.min(deadline.saturating_duration_since(Instant::now())));
        }
    }
}

#[derive(Clone)]
struct SubmissionCompletion(Arc<AtomicBool>);

impl SubmissionCompletion {
    fn track(queue: &wgpu::Queue) -> Self {
        let pending = Self(Arc::new(AtomicBool::new(false)));
        let done = pending.0.clone();
        queue.on_submitted_work_done(move || done.store(true, Ordering::Release));
        pending
    }

    fn wait(&self, device: &wgpu::Device, failed: &AtomicBool) -> io::Result<()> {
        if self.0.load(Ordering::Acquire) {
            return Ok(());
        }
        wait_for_device(
            device, failed, "submission", Some(Duration::from_millis(1)), None,
            |_| self.0.load(Ordering::Acquire).then_some(()),
        )
    }
}

#[cfg(test)]
mod device_health_tests {
    use super::*;

    #[test]
    fn native_call_panic_quarantines_device_and_skips_later_calls() {
        let failed = AtomicBool::new(false);
        let result = checked_device_call(&failed, "test poll", || panic!("native poll failed"));
        assert!(result.is_err());
        assert!(failed.load(Ordering::Acquire));

        let mut called = false;
        assert!(checked_device_call(&failed, "test submit", || called = true).is_err());
        assert!(!called);
    }

    #[test]
    fn loss_callback_during_driver_call_returns_error() {
        let failed = AtomicBool::new(false);
        let result = checked_device_call(&failed, "test map", || failed.store(true, Ordering::Release));
        assert!(result.is_err());
    }
}

impl ResidentMatrix {
    fn buffer_binding(&self) -> wgpu::BufferBinding<'_> {
        match self.plane_offset {
            Some(offset) => wgpu::BufferBinding { buffer: &self.buffer, offset,
                size: std::num::NonZeroU64::new(self.bytes) },
            None => self.buffer.as_entire_buffer_binding(),
        }
    }

    fn binding(&self) -> wgpu::BindingResource<'_> {
        wgpu::BindingResource::Buffer(self.buffer_binding())
    }
}

#[derive(Clone)]
struct ResidentMatrix {
    plane_offset: Option<u64>,
    buffer: wgpu::Buffer,
    row_bytes: usize,
    bytes: u64,
    last_use: u64,
    host_visible: bool,
}
struct Workspace {
    inkling_banks: HashMap<[MatrixDescriptor; 2], [wgpu::BindGroup; 2]>,
    inkling_prefill_banks: HashMap<[MatrixDescriptor; 2], [wgpu::BindGroup; 2]>,
    input: wgpu::Buffer,
    output: wgpu::Buffer,
    readback: wgpu::Buffer,
    parameters: [wgpu::Buffer; 3],
    scratch: [Option<wgpu::Buffer>; 2],
    input_bytes: u64,
    output_bytes: u64,
    readback_bytes: u64,
    scratch_bytes: [u64; 2],
}
struct GlmWaveTile {
    pipeline: wgpu::ComputePipeline,
    rows: usize,
    tokens: usize,
}

struct Inner {
    inkling_times: Option<inkling_times::Queries>,
    detached_readbacks: detached_readback::DetachedMaps,
    device: wgpu::Device,
    queue: wgpu::Queue,
    device_failed: Arc<AtomicBool>,
    pipeline: wgpu::ComputePipeline,
    matmul_wide: Option<wgpu::ComputePipeline>,
    inkling_tiles: bool,
    inkling_q8_gemm: Option<wgpu::ComputePipeline>,
    inkling_q8_wide: Option<wgpu::ComputePipeline>,
    matmul_glm_wide: Option<[wgpu::ComputePipeline; 4]>,
    glm_register: Option<[wgpu::ComputePipeline; 2]>,
    glm_router_tile: Option<wgpu::ComputePipeline>,
    inkling_ordered_router: Option<wgpu::ComputePipeline>,
    inkling_ordered_single: Option<wgpu::ComputePipeline>,
    glm_wave: Option<[GlmWaveTile; 4]>,
    glm_decode: Option<GlmDecodeMatvec>,
    matvec: MatvecPipelines,
    router_matvec: Option<wgpu::ComputePipeline>,
    router_vector: Option<wgpu::ComputePipeline>,
    q8_packed_matvec: Option<wgpu::ComputePipeline>,
    q8_rows: usize,
    swiglu_pipeline: wgpu::ComputePipeline,
    matrices: HashMap<MatrixDescriptor, ResidentMatrix>,
    host_placement: HashSet<MatrixDescriptor>,
    workspace: Option<Workspace>,
    mapped_weight_staging: Vec<u8>,
    grouped_parameters: Option<wgpu::Buffer>,
    inkling_attention: std::sync::OnceLock<Option<inkling_attention::Program>>,
    inkling_feedback_prompt: inkling_feedback::prompt::Cache,
    inkling_feedback_expand: std::sync::OnceLock<Option<wgpu::ComputePipeline>>,
    inkling_feedback_expand_shared: std::sync::OnceLock<Option<wgpu::ComputePipeline>>,
    inkling_feedback_blend: Option<wgpu::ComputePipeline>,
    inkling_feedback_norm: std::sync::OnceLock<Option<wgpu::ComputePipeline>>,
    inkling_feedback_norm_shared: std::sync::OnceLock<Option<wgpu::ComputePipeline>>,
    mla: Option<mla::MlaWorkspace>,
    routed: Option<routed::RoutedWorkspace>,
    routed_matvec: Option<routed_matvec::RoutedMatvec>,
    inkling_handoff: std::sync::OnceLock<Option<wgpu::ComputePipeline>>,
    inkling_mix_weights: HashMap<(u64, usize), wgpu::Buffer>,
    inkling_handoff_spare: Arc<Mutex<Option<wgpu::Buffer>>>,
    inkling_tail: std::sync::OnceLock<Option<wgpu::ComputePipeline>>,
    inkling_tail_weights: HashMap<(u64, usize), wgpu::Buffer>,
    inkling_situ: std::sync::OnceLock<Option<inkling_experts::Kernels>>,
    inkling_resident: std::sync::OnceLock<Option<inkling_experts::resident::Resident>>,
    inkling_prefill: std::sync::OnceLock<Option<inkling_experts::prefill::Prefill>>,
    full: Option<full::FullGraph>,
    dense: Option<dense::DenseGraph>,
    dense_gemm: Option<dense::GemmPrecision>,
    inkling_iq4_matrix: bool,
    dense_q4_enabled: bool,
    qwen_expert_matrix: bool,
    fragment_mla: bool,
    subgroup_matvec: bool,
    accelerated_packed_dot: bool,
    max_subgroup_size: u32,
    kv_bytes: Arc<AtomicU64>,
    qwen_host_kv_bytes: Arc<AtomicU64>,
    qwen_host_kv_limit: u64,
    memory_target: Option<u64>,
    storage_alignment: u64,
    uniform_alignment: u64,
    source: Option<Arc<dyn WeightSource>>,
    stats: ResidentStats,
    max_matrix_bytes: u64,
    max_workgroups: u32,
    clock: u64,
}

#[derive(Clone, Copy)]
struct Projection {
    matrix: MatrixDescriptor,
    heads: usize,
    head_stride: usize,
    input_stride: usize,
    ordered_router: bool,
}

impl Projection {
    fn dense(matrix: MatrixDescriptor) -> Self {
        Self { matrix, heads: 1, head_stride: 0, input_stride: matrix.width, ordered_router: false }
    }

    fn grouped(matrix: MatrixDescriptor, heads: usize, stride: usize) -> io::Result<Self> {
        if heads == 0 || matrix.height % heads != 0 || stride < matrix.width {
            return Err(invalid("invalid grouped projection shape"));
        }
        let input_stride = heads.checked_mul(stride)
            .ok_or_else(|| invalid("grouped projection input size overflow"))?;
        Ok(Self { matrix, heads, head_stride: stride, input_stride, ordered_router: false })
    }
}

enum Program {
    Single(Projection),
    Chain(Projection, Projection),
    SwiGlu(Projection, Projection, Projection),
}

struct Dispatch {
    pipeline: wgpu::ComputePipeline,
    groups: [u32; 3],
    parameters: [u8; 32],
    kernel: &'static str,
}

struct RecordedDispatch {
    pipeline: wgpu::ComputePipeline,
    binding: wgpu::BindGroup,
    groups: DispatchGroups,
    stage: &'static str,
}

#[derive(Clone)]
enum DispatchGroups {
    Fixed([u32; 3]),
    CausalAttention([u32; 3]),
    Indirect { arguments: wgpu::Buffer, offset: u64 },
}

impl From<[u32; 3]> for DispatchGroups {
    fn from(groups: [u32; 3]) -> Self {
        Self::Fixed(groups)
    }
}

impl DispatchGroups {
    fn resolve(&self, decode_shards: Option<u32>) -> [u32; 3] {
        match self {
            Self::Fixed(groups) => *groups,
            Self::CausalAttention([x, shards, z]) => [*x, decode_shards.unwrap_or(*shards), *z],
            Self::Indirect { .. } => unreachable!("indirect dispatch resolves on the device"),
        }
    }
}

#[derive(Default)]
struct RecordedCommands {
    operations: Vec<RecordedDispatch>,
    stage: &'static str,
}

trait DispatchSink {
    fn stage(&mut self, _name: &'static str) {}
    fn record(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        binding: wgpu::BindGroup,
        groups: DispatchGroups,
    );
}

fn encode_dispatch(
    pass: &mut wgpu::ComputePass<'_>, pipeline: &wgpu::ComputePipeline,
    binding: &wgpu::BindGroup, groups: &DispatchGroups, decode_shards: Option<u32>,
) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, binding, &[]);
    if let DispatchGroups::Indirect { arguments, offset } = groups {
        pass.dispatch_workgroups_indirect(arguments, *offset);
    } else {
        let [x, y, z] = groups.resolve(decode_shards);
        pass.dispatch_workgroups(x, y, z);
    }
}

impl DispatchSink for wgpu::ComputePass<'_> {
    fn record(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        binding: wgpu::BindGroup,
        groups: DispatchGroups,
    ) {
        encode_dispatch(self, pipeline, &binding, &groups, None);
    }
}

impl DispatchSink for RecordedCommands {
    fn stage(&mut self, name: &'static str) {
        self.stage = name;
    }

    fn record(
        &mut self,
        pipeline: &wgpu::ComputePipeline,
        binding: wgpu::BindGroup,
        groups: DispatchGroups,
    ) {
        self.operations.push(RecordedDispatch { pipeline: pipeline.clone(), binding, groups, stage: self.stage });
    }
}

struct GlmDecodeMatvec {
    q4_output: wgpu::ComputePipeline,
    qwen_q4: Option<[wgpu::ComputePipeline; 2]>,
    q8: Option<[wgpu::ComputePipeline; 2]>,
}

impl GlmDecodeMatvec {
    fn select(&self, proj: Projection) -> Option<(&wgpu::ComputePipeline, usize, &'static str)> {
        let m = proj.matrix;
        match (m.kind, m.width, m.height / proj.heads, proj.heads, proj.head_stride) {
            (12, 5120, 2048, 1, 0) => Some((&self.q4_output, 2, "matvec_glm_q4_output")),
            (8, 2048, 576 | 768, 1, 0) => Some((&self.q8.as_ref()?[0], 1, "matvec_glm_q8_shuffle")),
            (8, 2304, 3072 | 1024 | 384, 1, 0) | (8, 3072, 2304, 1, 0)
            | (8, 768, 5120, 1, 0) | (8, 192, 512, 20, 256) | (8, 512, 256, 20, 512) => {
                Some((&self.q8.as_ref()?[1], 2, "matvec_glm_q8_shuffle"))
            }
            _ => None,
        }
    }
}

struct MatvecPipelines {
    generic: wgpu::ComputePipeline,
    specialized: [wgpu::ComputePipeline; 6],
}

impl MatvecPipelines {
    fn new(
        device: &wgpu::Device,
        shader: &wgpu::ShaderModule,
        layout: Option<&wgpu::PipelineLayout>,
        entry_point: &str,
    ) -> Self {
        let pipeline = |kind: Option<u32>| {
            let constants = kind.map(|kind| ("projection_kind", f64::from(kind)));
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry_point),
                layout,
                module: shader,
                entry_point: Some(entry_point),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: constants.as_slice(),
                    ..Default::default()
                },
                cache: None,
            })
        };
        Self {
            generic: pipeline(None),
            specialized: [0, 8, 12, 13, 14, 20].map(|kind| pipeline(Some(kind))),
        }
    }

    fn select(&self, kind: u32) -> &wgpu::ComputePipeline {
        match kind {
            0 => &self.specialized[0],
            8 => &self.specialized[1],
            12..=14 => &self.specialized[(kind - 10) as usize],
            20 => &self.specialized[5],
            _ => &self.generic,
        }
    }
}

struct ExpertDispatch {
    projections: [Projection; 3],
    batch: usize,
    input_offset: u64,
    output_offset: u64,
    input_bytes: u64,
    output_bytes: u64,
    scratch_bytes: u64,
}

fn buffer_range(buffer: &wgpu::Buffer, offset: u64, size: u64) -> wgpu::BindingResource<'_> {
    wgpu::BindingResource::Buffer(wgpu::BufferBinding {
        buffer,
        offset,
        size: NonZeroU64::new(size),
    })
}

fn consume_readback<T>(
    device: &wgpu::Device,
    failed: &AtomicBool,
    buffer: &wgpu::Buffer,
    output_bytes: u64,
    submission: Option<wgpu::SubmissionIndex>,
    consume: impl FnOnce(&[u8]) -> io::Result<T>,
) -> io::Result<T> {
    use std::sync::mpsc::{TryRecvError, sync_channel};
    let slice = buffer.slice(..output_bytes);
    let (sender, receiver) = sync_channel(1);
    checked_device_call(failed, "readback mapping", || {
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = sender.send(result);
        });
    })?;
    wait_for_device(
        device, failed, "readback", None, submission,
        |_| match receiver.try_recv() {
            Ok(result) => Some(result.map_err(|error| {
                device_error(format!("Vulkan readback mapping failed: {error}"))
            })),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                failed.store(true, Ordering::Release);
                Some(Err(device_error("Vulkan readback callback disconnected")))
            }
        },
    )??;
    let result = {
        let mapped = checked_device_call(failed, "readback view", || {
            slice.get_mapped_range()
        })?.map_err(|error| device_error(format!("Vulkan readback view failed: {error}")));
        mapped.and_then(|mapped| consume(&mapped))
    };
    checked_device_call(failed, "readback unmap", || buffer.unmap())?;
    result
}

fn copy_readback_rows(mut mapped: &[u8], outputs: &mut [&mut [f32]]) -> io::Result<()> {
    let bytes = outputs.iter().map(|row| std::mem::size_of_val(&**row))
        .try_fold(0usize, usize::checked_add);
    if bytes != Some(mapped.len()) {
        return Err(invalid("Vulkan readback size differs from destination rows"));
    }
    for row in outputs {
        let (source, rest) = mapped.split_at(std::mem::size_of_val(&**row));
        #[cfg(target_endian = "little")]
        bytemuck::cast_slice_mut::<f32, u8>(row).copy_from_slice(source);
        #[cfg(target_endian = "big")]
        for (value, word) in row.iter_mut().zip(source.chunks_exact(4)) {
            *value = f32::from_le_bytes(word.try_into().expect("four-byte chunk"));
        }
        mapped = rest;
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn readback_copies_unaligned_packed_rows_and_rejects_length_mismatches() {
    let bits = [0x80000000_u32, 0x7fc01234, 0x00800001];
    let mut packed = vec![0_u8];
    packed.extend(bits.into_iter().flat_map(u32::to_le_bytes));
    let (mut first, mut last) = ([0.0; 2], [0.0]);
    copy_readback_rows(&packed[1..], &mut [&mut first, &mut [], &mut last]).unwrap();
    assert_eq!(first.map(f32::to_bits), [bits[0], bits[1]]);
    assert_eq!(last[0].to_bits(), bits[2]);
    for wrong_bytes in [&packed[2..], &packed[..]] {
        assert!(copy_readback_rows(wrong_bytes, &mut [&mut first, &mut last]).is_err());
        assert_eq!(first.map(f32::to_bits), [bits[0], bits[1]]);
        assert_eq!(last[0].to_bits(), bits[2]);
    }
}

fn write_rows(
    queue: &wgpu::Queue,
    buffer: &wgpu::Buffer,
    bytes: u64,
    values: impl IntoIterator<Item = f32>,
) -> io::Result<()> {
    let size = NonZeroU64::new(bytes).ok_or_else(|| invalid("empty Vulkan F32 upload"))?;
    let mut upload = queue.write_buffer_with(buffer, 0, size)
        .ok_or_else(|| device_error("Vulkan F32 staging allocation failed"))?;
    let (words, _) = upload.slice(..).into_chunks::<4>();
    for (output, value) in words.into_iter().zip(values) {
        output.write(value.to_le_bytes());
    }
    Ok(())
}

// Kernel compilation is driver-dependent even on adapters advertising the same
// features. Keep older pipelines usable when the driver rejects a specialization.
fn optional_pipeline<T>(device: &wgpu::Device, label: &str, build: impl FnOnce() -> T) -> Option<T> {
    let internal = device.push_error_scope(wgpu::ErrorFilter::Internal);
    let validation = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let pipeline = build();
    let validation = pollster::block_on(validation.pop());
    let internal = pollster::block_on(internal.pop());
    if let Some(error) = validation.or(internal) {
        eprintln!("Vulkan {label} unavailable: {error}");
        None
    } else {
        Some(pipeline)
    }
}

/// One real Vulkan device. Calls serialize reuse of the staging buffers.
/// A backend retains an Arc to one immutable model byte array. The retained owner
/// prevents mutation and address recycling while device matrices are cached.
pub struct VulkanBackend {
    active_inkling_decoders: AtomicUsize,
    info: DeviceInfo,
    kv_bytes: Arc<AtomicU64>,
    inner: Mutex<Inner>,
}

impl Drop for VulkanBackend {
    fn drop(&mut self) {
        let Ok(inner) = self.inner.get_mut() else { return };
        let Some(queries) = &inner.inkling_times else { return };
        if let Err(error) = queries.flush(inner) {
            eprintln!("Could not drain buffered Inkling timestamps on shutdown: {error}");
        }
    }
}

struct DecodeActivity<'a>(&'a AtomicUsize);

impl Drop for DecodeActivity<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

impl VulkanBackend {
    pub(crate) fn enter_inkling_decode(&self) -> impl Drop + '_ {
        self.active_inkling_decoders.fetch_add(1, Ordering::AcqRel);
        DecodeActivity(&self.active_inkling_decoders)
    }

    fn inkling_decoders_overlap(&self) -> bool {
        self.active_inkling_decoders.load(Ordering::Acquire) > 1
    }

    pub fn new() -> io::Result<Self> {
        Self::with_device(None)
    }

    /// Select a hardware Vulkan adapter by its enumeration index. Software
    /// adapters are excluded, so a successful GPU test cannot be a CPU fallback.
    pub fn with_device(index: Option<usize>) -> io::Result<Self> {
        Self::with_device_features(index, false)
    }

    pub(super) fn with_dense_device(index: Option<usize>) -> io::Result<Self> {
        Self::with_device_features(index, true)
    }

    fn with_device_features(index: Option<usize>, dense_default: bool) -> io::Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let mut adapters: Vec<_> = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN))
            .into_iter()
            .filter(|adapter| adapter.get_info().device_type != wgpu::DeviceType::Cpu)
            .collect();
        if adapters.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                "no hardware Vulkan compute adapter; no CPU fallback was selected",
            ));
        }
        let index = index.unwrap_or_else(|| {
            adapters
                .iter()
                .position(|a| a.get_info().device_type == wgpu::DeviceType::DiscreteGpu)
                .unwrap_or(0)
        });
        if index >= adapters.len() {
            return Err(invalid("Vulkan adapter index is out of range"));
        }
        let adapter = adapters.swap_remove(index);
        let limits = adapter.limits();
        let max_matrix_bytes = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        let max_workgroups = limits.max_compute_workgroups_per_dimension;
        let storage_alignment = u64::from(limits.min_storage_buffer_offset_alignment).max(4);
        let uniform_alignment = u64::from(limits.min_uniform_buffer_offset_alignment).max(32);
        let adapter_info = adapter.get_info();
        let host_mapping = wgpu::Features::MAPPABLE_PRIMARY_BUFFERS;
        let mut required_features = if adapter_info.device_type == wgpu::DeviceType::IntegratedGpu {
            adapter.features() & host_mapping
        } else {
            wgpu::Features::empty()
        };
        if crate::inkling::deterministic_router()
            || crate::inkling::expert_handoff() != crate::inkling::ExpertHandoff::Disabled
            || std::env::var_os("TULEELK_INKLING_PROMPT_BRIDGE").is_some_and(|v| v == "1")
        {
            required_features |= adapter.features() & wgpu::Features::SHADER_F64;
        }
        // The shader divides subgroups into complete 32-lane rows.
        let max_subgroup_size = adapter_info.subgroup_max_size;
        let subgroup_matvec = adapter_info.subgroup_min_size >= 32
            && max_subgroup_size <= 128
            && adapter.features().contains(wgpu::Features::SUBGROUP);
        if subgroup_matvec {
            required_features |= wgpu::Features::SUBGROUP;
        }
        let accelerated_packed_dot = subgroup_matvec && accelerated_packed_dot(&adapter);
        let routed_matvec = subgroup_matvec && routed_matvec::RoutedMatvec::supported(&adapter);
        if routed_matvec {
            required_features |= routed_matvec::RoutedMatvec::FEATURES;
        }
        let cooperative_features = wgpu::Features::SHADER_F16
            | wgpu::Features::EXPERIMENTAL_COOPERATIVE_MATRIX;
        let dense_precision = match std::env::var("TULEELK_DENSE_GEMM").as_deref() {
            Ok("refined") => Some(dense::GemmPrecision::Refined),
            Ok("half") => Some(dense::GemmPrecision::Half),
            Err(std::env::VarError::NotPresent) if dense_default => Some(dense::GemmPrecision::Refined),
            _ => None,
        };
        let inkling_iq4_matrix = std::env::var_os("TULEELK_INKLING_IQ4_PREFILL")
            .is_some_and(|value| value == "matrix");
        let matrix_requested = inkling_iq4_matrix
            || std::env::var_os("TULEELK_MLA_PREFILL").is_some_and(|value| value == "matrix")
            || dense_precision.is_some();
        let cooperative_kernels = matrix_requested
            && subgroup_matvec
            && matches!(max_subgroup_size, 32 | 64)
            && matches!(adapter_info.subgroup_min_size, 32 | 64)
            && limits.max_compute_workgroup_storage_size >= 30 * 1024
            && adapter.features().contains(cooperative_features)
            && adapter.cooperative_matrix_properties().iter().any(|property| {
                (property.m_size, property.n_size, property.k_size) == (16, 16, 16)
                    && property.ab_type == wgpu::CooperativeScalarType::F16
                    && property.cr_type == wgpu::CooperativeScalarType::F32
            });
        let qwen_native = dense_default
            && (adapter_info.vendor, adapter_info.device) == (0x1002, 0x1586)
            && adapter_info.driver.eq_ignore_ascii_case("radv");
        let qwen_matrix_requested = qwen_native
            && std::env::var_os("TULEELK_QWEN_MOE_EXPERTS").is_none_or(|v| v == "matrix");
        let signed_matrix = (qwen_matrix_requested || dense_q4::requested())
            && dense_precision.is_some() && cooperative_kernels && dense_q4::supported(&adapter);
        let dense_q4_enabled = dense_q4::requested() && signed_matrix;
        let qwen_expert_matrix = qwen_matrix_requested && signed_matrix;
        // Two or four subgroups share each 128-lane block in the native MLA kernel.
        let fragment_mla = (adapter_info.vendor, adapter_info.device) == (0x1002, 0x1586)
            && cooperative_kernels
            && std::env::var_os("TULEELK_MLA_PREFILL").is_some_and(|v| v == "matrix")
            && std::env::var_os("TULEELK_MLA_KV").is_some_and(|v| v == "f16")
            && std::env::var_os("TULEELK_MLA_FRAGMENT").is_none_or(|v| v == "1")
            && adapter.features().contains(wgpu::Features::PASSTHROUGH_SHADERS);
        // The Qwen FP16 projection and attention kernels are independent of the
        // signed expert kernels. All three can use native SPIR-V on this adapter.
        let qwen_fp16_native = qwen_native && cooperative_kernels
            && adapter.features().contains(wgpu::Features::PASSTHROUGH_SHADERS);
        if signed_matrix || fragment_mla || qwen_fp16_native {
            required_features |= wgpu::Features::PASSTHROUGH_SHADERS;
        }
        let experimental_features = if cooperative_kernels {
            required_features |= cooperative_features;
            enable_experimental_cooperative_matrix()
        } else {
            wgpu::ExperimentalFeatures::disabled()
        };
        let timestamp_mode = std::env::var("TULEELK_INKLING_GPU_TIMESTAMPS").unwrap_or_default();
        let inkling_timestamps = matches!(timestamp_mode.as_str(), "1" | "buffered");
        if full::profiling_requested() || inkling_timestamps {
            let timestamp_features = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
            if !adapter.features().contains(timestamp_features) {
                return Err(invalid("this Vulkan device does not support profiling timestamps"));
            }
            required_features |= timestamp_features;
        }
        let info = DeviceInfo {
            name: adapter_info.name,
            vendor: adapter_info.vendor,
            device: adapter_info.device,
            driver: adapter_info.driver,
            driver_info: adapter_info.driver_info,
            backend: "vulkan",
            device_type: format!("{:?}", adapter_info.device_type),
            max_matrix_bytes,
        };
        let (device, queue) = pollster::block_on(adapter.request_device(
            &wgpu::DeviceDescriptor {
                label: Some("Tule Elk native Vulkan"),
                required_features,
                required_limits: limits,
                memory_hints: wgpu::MemoryHints::MemoryUsage,
                experimental_features,
                ..Default::default()
            },
        ))
        .map_err(|error| device_error(format!("Vulkan device creation failed: {error}")))?;
        let kernel_validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Tule Elk original encoded-weight GEMM"),
            source: wgpu::ShaderSource::Wgsl(concat!(
                include_str!("quant_matmul.wgsl"),
                include_str!("vulkan/glm_register.wgsl"),
                include_str!("vulkan/glm_router_tile.wgsl"),
                include_str!("vulkan/quant_dot.wgsl"),
            ).into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Tule Elk quantized tiled GEMM"),
            layout: None,
            module: &shader,
            entry_point: Some("matmul"),
            compilation_options: Default::default(),
            cache: None,
        });
        let matmul_wide = (device.limits().max_compute_workgroup_storage_size >= (32 + 16) * 33 * 4).then(|| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Tule Elk quantized wide tiled GEMM"),
                layout: None,
                module: &shader,
                entry_point: Some("matmul_wide"),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        // The Strix kernels below only dispatch for the measured GLM shapes.
        let projection_mode = std::env::var_os("TULEELK_GLM_PROJECTION_TILES");
        let strix = (info.vendor, info.device) == (0x1002, 0x1586);
        let projection_tiles = strix && projection_mode.as_deref().is_none_or(|value| {
            value == "register" || value == "wide"
        });
        let build_tile = |module: &wgpu::ShaderModule, entry: &str, constants: &[(&str, f64)]| {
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
        };
        let storage = device.limits().max_compute_workgroup_storage_size;
        let matmul_glm_wide = (projection_tiles && storage >= 16 * 1024).then(|| optional_pipeline(&device, "GLM wide tiles", || {
            [12.0, 14.0, 8.0, 0.0].map(|kind| build_tile(&shader, "matmul_glm_wide", &[("GLM_WIDE_WEIGHT_KIND", kind)]))
        })).flatten();
        let register = projection_tiles && projection_mode.as_deref().is_none_or(|mode| mode == "register");
        let glm_register = (register && storage >= 32 * 1024).then(|| optional_pipeline(&device, "GLM register tiles", || {
            [12.0, 8.0].map(|kind| build_tile(&shader, "matmul_glm_register64", &[("GLM_REGISTER_KIND", kind)]))
        })).flatten();
        let inkling_ordered_router = (crate::inkling::deterministic_router() && storage >= 2 * 8 * 33 * 16)
            .then(|| optional_pipeline(&device, "ordered Inkling F32 router", || {
                build_tile(&shader, "matmul_glm_router_tile", &[("ORDERED_ROUTER_FMA", 1.)])
            })).flatten();
        let inkling_ordered_single = (inkling_ordered_router.is_some()
            && (info.vendor, info.device) == (0x1002, 0x1586)
            && info.driver.eq_ignore_ascii_case("radv")
            && std::env::var_os("TULEELK_INKLING_ORDERED_ROUTER_ROW").is_none_or(|v| v != "0"))
            .then(|| optional_pipeline(&device, "single-token ordered Inkling router", || {
                build_tile(&shader, "inkling_ordered_single", &[("ORDERED_ROUTER_FMA", 1.)])
            })).flatten();
        let glm_router_tile = (register && storage >= 2 * 8 * 33 * 16).then(|| optional_pipeline(&device, "GLM router tile", || build_tile(&shader, "matmul_glm_router_tile", &[]))).flatten();
        let glm_wave = (register && subgroup_matvec && max_subgroup_size <= 64).then(|| {
            optional_pipeline(&device, "GLM wave projections", || {
                let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("Tule Elk GLM wave projections"),
                    source: wgpu::ShaderSource::Wgsl(concat!(
                        include_str!("quant_matmul.wgsl"),
                        include_str!("vulkan/quant_dot.wgsl"),
                        include_str!("vulkan/glm_wave.wgsl"),
                    ).into()),
                });
                // Measured independently for output, query A, KV and query B.
                [(12.0, 128, 16), (8.0, 32, 8), (8.0, 64, 8), (8.0, 128, 16)]
                    .map(|(kind, rows, tokens)| GlmWaveTile {
                        rows, tokens,
                        pipeline: build_tile(&module, "matmul_glm_wave32", &[
                            ("GLM_WAVE_KIND", kind),
                            ("GLM_WAVE_ROWS", (rows / 32) as f64),
                            ("GLM_WAVE_TOKENS", tokens as f64),
                        ]),
                    })
            })
        }).flatten();
        let matvec_shader = subgroup_matvec.then(|| {
            let code = concat!(
                include_str!("quant_matmul.wgsl"),
                include_str!("vulkan/quant_dot.wgsl"),
                include_str!("vulkan/matvec_subgroup.wgsl"),
                include_str!("vulkan/matvec_router_vector.wgsl"),
                include_str!("vulkan/matvec_q8_packed.wgsl"),
            );
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Tule Elk subgroup matvec"),
                source: wgpu::ShaderSource::Wgsl(code.into()),
            })
        });
        let matvec = MatvecPipelines::new(
            &device,
            matvec_shader.as_ref().unwrap_or(&shader),
            None,
            if subgroup_matvec { "matvec_subgroup" } else { "matvec" },
        );
        let router_matvec = matvec_shader.as_ref().map(|module| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Tule Elk single-row F32 matvec"),
                layout: None, module, entry_point: Some("matvec_router"),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &[("projection_kind", 0.0)],
                    ..Default::default()
                },
                cache: None,
            })
        });
        let router_vector = matvec_shader
            .as_ref()
            .filter(|_| std::env::var_os("TULEELK_ROUTER").is_none_or(|value| value != "scalar"))
            .map(|module| device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("Tule Elk vectorized F32 router"),
                layout: None,
                module,
                entry_point: Some("matvec_router_vector"),
                compilation_options: Default::default(),
                cache: None,
            }));
        let q8_workgroup = tuned_workgroup(&device, max_subgroup_size, "TULEELK_Q8_THREADS");
        let q8_packed_matvec = matvec_shader
            .as_ref()
            .filter(|_| std::env::var_os("TULEELK_Q8_MATVEC").is_none_or(|value| value != "generic"))
            .map(|module| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("Tule Elk packed Q8_0 matvec"),
                    layout: None,
                    module,
                    entry_point: Some("matvec_q8_packed"),
                    compilation_options: wgpu::PipelineCompilationOptions {
                        constants: &[("q8_workgroup_size", f64::from(q8_workgroup))],
                        ..Default::default()
                    },
                    cache: None,
                })
            });
        let glm_decode = (strix && subgroup_matvec && max_subgroup_size <= 64
            && std::env::var_os("TULEELK_GLM_DECODE_PROJECTIONS").is_none_or(|v| v != "0")
        ).then(|| optional_pipeline(&device, "GLM decode projections", || {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("Tule Elk GLM decode projections"),
                source: wgpu::ShaderSource::Wgsl(concat!(
                    include_str!("quant_matmul.wgsl"),
                    include_str!("vulkan/quant_dot.wgsl"),
                    include_str!("vulkan/matvec_subgroup.wgsl"),
                    include_str!("vulkan/matvec_glm_decode.wgsl"),
                ).into()),
            });
            let q8 = (q8_packed_matvec.is_some() && std::env::var_os("TULEELK_Q8_THREADS").is_none())
                .then(|| [32.0, 64.0].map(|threads| {
                    build_tile(&module, "matvec_glm_q8_shuffle", &[("glm_q8_threads", threads)])
                }));
            let qwen_q4 = (dense_default && info.driver.eq_ignore_ascii_case("radv")
                && std::env::var_os("TULEELK_QWEN_Q4_DECODE").is_none_or(|v| v != "0"))
                .then(|| [4.0, 8.0].map(|blocks| build_tile(&module, "matvec_glm_q4_output", &[("q4_blocks", blocks)])));
            GlmDecodeMatvec { qwen_q4, q4_output: build_tile(&module, "matvec_glm_q4_output", &[]), q8 }
        })).flatten();
        let swiglu_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Tule Elk GPU SwiGLU"),
            layout: None,
            module: &shader,
            entry_point: Some("swiglu"),
            compilation_options: Default::default(),
            cache: None,
        });
        let routed_matvec = routed_matvec.then(|| routed_matvec::RoutedMatvec::new(&device));
        if let Some(error) = pollster::block_on(kernel_validation_scope.pop()) {
            return Err(device_error(format!(
                "Vulkan kernel compilation failed: {error}"
            )));
        }
        let inkling_q8_gemm = if cooperative_kernels && inkling_iq4_matrix
            && std::env::var_os("TULEELK_INKLING_Q8_GEMM").is_some_and(|value| value == "1")
        {
            dense::cooperative_projections(&device, [8], false).map(|[q8]| q8)
        } else {
            None
        };
        let inkling_q8_wide = if inkling_q8_gemm.is_some()
            && (info.vendor, info.device) == (0x1002, 0x1586)
            && info.driver.eq_ignore_ascii_case("radv")
            && std::env::var_os("TULEELK_INKLING_Q8_WIDE").is_some_and(|value| value == "1")
        {
            dense::wide_q8_projection(&device)
        } else {
            None
        };
        let kv_bytes = Arc::new(AtomicU64::new(0));
        let device_failed = Arc::new(AtomicBool::new(false));
        let failed = device_failed.clone();
        device.set_device_lost_callback(move |reason, message| {
            failed.store(true, Ordering::Release);
            if reason == wgpu::DeviceLostReason::Unknown {
                eprintln!("Tule Elk Vulkan device lost ({message})");
            }
        });
        Ok(Self {
            active_inkling_decoders: AtomicUsize::new(0),
            info,
            kv_bytes: kv_bytes.clone(),
            inner: Mutex::new(Inner {
                detached_readbacks: Default::default(),
                inkling_times: inkling_timestamps.then(|| inkling_times::Queries::new(&device, timestamp_mode == "buffered")),
                device,
                queue,
                device_failed,
                pipeline,
                matmul_wide,
                inkling_q8_gemm,
                inkling_q8_wide,
                inkling_tiles: std::env::var_os("TULEELK_INKLING_PROJECTION_TILES").is_none_or(|v| v != "0"),
                matmul_glm_wide,
                glm_register,
                glm_router_tile,
                inkling_ordered_router,
                inkling_ordered_single,
                glm_wave,
                glm_decode,
                matvec,
                router_matvec,
                router_vector,
                q8_packed_matvec,
                q8_rows: q8_workgroup as usize / 32,
                swiglu_pipeline,
                matrices: HashMap::new(),
                host_placement: HashSet::new(),
                workspace: None,
                mapped_weight_staging: Vec::new(),
                grouped_parameters: None,
                inkling_attention: std::sync::OnceLock::new(),
                inkling_feedback_expand: std::sync::OnceLock::new(),
                inkling_feedback_expand_shared: std::sync::OnceLock::new(),
                inkling_feedback_prompt: Default::default(),
                inkling_feedback_blend: None,
                inkling_feedback_norm: std::sync::OnceLock::new(),
                inkling_feedback_norm_shared: std::sync::OnceLock::new(),
                mla: None,
                routed: None,
                routed_matvec,
                inkling_handoff: std::sync::OnceLock::new(),
                inkling_mix_weights: HashMap::new(),
                inkling_handoff_spare: Default::default(),
                inkling_tail: std::sync::OnceLock::new(),
                inkling_tail_weights: HashMap::new(),
                inkling_situ: std::sync::OnceLock::new(),
                inkling_resident: std::sync::OnceLock::new(),
                inkling_prefill: std::sync::OnceLock::new(),
                full: None,
                dense: None,
                inkling_iq4_matrix: inkling_iq4_matrix && cooperative_kernels,
                dense_gemm: dense_precision.filter(|_| cooperative_kernels && adapter_info.subgroup_min_size == 32),
                dense_q4_enabled,
                qwen_expert_matrix,
                fragment_mla,
                subgroup_matvec,
                accelerated_packed_dot,
                max_subgroup_size,
                kv_bytes,
                qwen_host_kv_bytes: Arc::new(AtomicU64::new(0)),
                qwen_host_kv_limit: std::env::var("TULEELK_QWEN_HOST_KV_MIB").ok()
                    .and_then(|s| s.parse::<u64>().ok()).unwrap_or(1024).saturating_mul(1 << 20),
                memory_target: None,
                storage_alignment,
                uniform_alignment,
                source: None,
                stats: ResidentStats::default(),
                max_matrix_bytes,
                max_workgroups,
                clock: 0,
            }),
        })
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    pub(crate) fn supports_host_weights(&self) -> io::Result<bool> {
        Ok(host_weights::supported(&self.lock()?.device))
    }

    pub fn weight_heap_limits(&self) -> io::Result<(u64, u64)> {
        host_weights::heap_limits(&self.lock()?.device)
    }

    pub fn stats(&self) -> io::Result<ResidentStats> {
        let inner = self.lock()?;
        let mut stats = inner.stats;
        stats.device_kv_bytes = self.kv_bytes.load(Ordering::Relaxed);
        stats.qwen_kv_host_bytes = inner.qwen_host_kv_bytes.load(Ordering::Relaxed);
        stats.qwen_kv_host_limit_bytes = inner.qwen_host_kv_limit;
        stats.weight_budget_bytes = inner.weight_budget();
        stats.memory_target_bytes = inner.memory_target;
        stats.memory_headroom_bytes = inner.memory_target.map(memory_headroom);
        if let Some(timestamps) = &inner.inkling_times {
            timestamps.flush(&inner)?;
        }
        stats.workspace_bytes = inner.workspace_bytes();
        Ok(stats)
    }

    pub(crate) fn set_memory_target(&self, bytes: u64) -> io::Result<()> {
        let mut inner = self.lock()?;
        if inner.full.as_ref().is_some_and(|graph| {
            bytes.saturating_sub(memory_headroom(bytes) + inner.kv_bytes.load(Ordering::Relaxed))
                < graph.required_bytes()
        }) {
            return Err(invalid("GPU VRAM target is smaller than the resident GLM graph"));
        }
        if inner.dense.as_ref().is_some_and(|graph| {
            bytes.saturating_sub(memory_headroom(bytes) + inner.kv_bytes.load(Ordering::Relaxed))
                < inner.stats.weight_bytes + graph.workspace_bytes()
        }) {
            return Err(invalid("GPU VRAM target is smaller than the resident Llama graph"));
        }
        if bytes <= memory_headroom(bytes) + inner.kv_bytes.load(Ordering::Relaxed) {
            return Err(invalid("GPU VRAM target leaves no weight-cache space after live KV and driver headroom"));
        }
        inner.release_inkling_planes();
        inner.release_inkling_tail_weights();
        inner.memory_target = Some(bytes);
        inner.evict_until(0, |_| false);
        Ok(())
    }

    pub fn set_weight_budget(&self, bytes: Option<u64>) -> io::Result<()> {
        if bytes == Some(0) {
            return Err(invalid("GPU weight budget must be nonzero"));
        }
        let mut inner = self.lock()?;
        if (inner.full.is_some() || inner.dense.is_some())
            && bytes.is_some_and(|limit| limit < inner.stats.weight_bytes) {
            return Err(invalid("GPU weight budget is smaller than the resident GLM graph"));
        }
        if bytes.is_some() { inner.release_inkling_planes(); inner.release_inkling_tail_weights(); }
        inner.stats.weight_budget_bytes = bytes;
        inner.evict_until(0, |_| false);
        Ok(())
    }

    fn lock(&self) -> io::Result<std::sync::MutexGuard<'_, Inner>> {
        self.inner
            .lock()
            .map_err(|_| device_error("Vulkan execution lock poisoned"))
    }

    pub(crate) fn place_host_weights(
        &self,
        matrices: &[MatrixDescriptor],
        budget: u64,
    ) -> io::Result<()> {
        let mut inner = self.lock()?;
        if !host_weights::supported(&inner.device) {
            return Err(invalid(
                "host expert weights require mappable storage on an integrated Vulkan GPU",
            ));
        }
        if inner.source.is_some() {
            return Err(invalid(
                "choose host expert placement before uploading model weights",
            ));
        }
        let placement: HashSet<_> = matrices.iter().copied().collect();
        let encoded = Inner::encoded_bytes(placement.iter())?;
        if encoded == 0 || encoded > budget {
            return Err(invalid(
                "selected host expert matrices do not fit the host weight budget",
            ));
        }
        inner.host_placement = placement;
        inner.stats.host_weight_budget_bytes = Some(budget);
        Ok(())
    }

    pub fn upload(&self, matrix: MatrixDescriptor, weights: &Arc<impl WeightSource + 'static>) -> io::Result<()> {
        let weights: Arc<dyn WeightSource> = weights.clone();
        self.lock()?.upload(matrix, &weights, |_| false)
    }

    /// `inputs` and `outputs` are token-major. Every input has `width` values;
    /// every corresponding output has `height` values. Batch one is a matvec.
    /// Outputs are changed only after validation and a successful GPU readback.
    pub fn multiply(
        &self,
        matrix: MatrixDescriptor,
        weights: &Arc<impl WeightSource + 'static>,
        inputs: &[f32],
        batch: usize,
        outputs: &mut [f32],
    ) -> io::Result<()> {
        let weights: Arc<dyn WeightSource> = weights.clone();
        self.lock()?.execute(Program::Single(Projection::dense(matrix)), &weights, inputs, batch, outputs)
    }

    /// Project all attention heads in one dispatch. An optional output projection
    /// consumes the head outputs on the GPU in the same command buffer.
    pub(crate) fn project_heads(
        &self,
        matrix: MatrixDescriptor,
        heads: usize,
        head_stride: usize,
        output: Option<MatrixDescriptor>,
        weights: &Arc<impl WeightSource + 'static>,
        inputs: &[f32],
        batch: usize,
        outputs: &mut [f32],
    ) -> io::Result<()> {
        let projection = Projection::grouped(matrix, heads, head_stride)?;
        let program = if let Some(output) = output {
            if output.width != matrix.height {
                return Err(invalid("attention output projection shape mismatch"));
            }
            Program::Chain(projection, Projection::dense(output))
        } else {
            Program::Single(projection)
        };
        let weights: Arc<dyn WeightSource> = weights.clone();
        self.lock()?.execute(program, &weights, inputs, batch, outputs)
    }

    /// Execute gate and up projections, SwiGLU, and the down projection with
    /// one activation upload and one readback.
    pub(crate) fn swiglu(
        &self,
        [gate, up, down]: [MatrixDescriptor; 3],
        weights: &Arc<impl WeightSource + 'static>,
        inputs: &[f32],
        batch: usize,
        outputs: &mut [f32],
    ) -> io::Result<()> {
        if gate.width != up.width || gate.height != up.height || gate.height != down.width {
            return Err(invalid("SwiGLU matrix shape mismatch"));
        }
        let weights: Arc<dyn WeightSource> = weights.clone();
        self.lock()?.execute(
            Program::SwiGlu(Projection::dense(gate), Projection::dense(up), Projection::dense(down)),
            &weights, inputs, batch, outputs,
        )
    }

    /// Packed, token-major groups in shared-then-routed order. Each group
    /// uses the same projections as swiglu, with one readback for the layer
    /// when the working set fits.
    pub(crate) fn swiglu_groups(
        &self,
        matrices: &[[MatrixDescriptor; 3]],
        weights: &Arc<impl WeightSource + 'static>,
        batches: &[usize],
        inputs: &[f32],
        outputs: &mut [f32],
    ) -> io::Result<()> {
        let weights: Arc<dyn WeightSource> = weights.clone();
        self.lock()?.execute_swiglu_groups(matrices, &weights, batches, inputs, outputs, None)?;
        Ok(())
    }

    /// Packed expert rows with no shared-expert convention. A budget that fits
    /// an individual projection but not its whole SwiGLU triple stays on the
    /// caller's original one-matrix-at-a-time path.
    pub(crate) fn try_independent_swiglu_groups(
        &self,
        matrices: &[[MatrixDescriptor; 3]],
        weights: &Arc<impl WeightSource + 'static>,
        batches: &[usize],
        inputs: &[f32],
        outputs: &mut [f32],
    ) -> io::Result<bool> {
        let mut inner = self.lock()?;
        for (group, &batch) in matrices.iter().zip(batches) {
            let [gate, _, down] = *group;
            if let Some(budget) = inner.weight_budget() {
                let required = Inner::encoded_bytes(group.iter().enumerate()
                    .filter(|(i, m)| !group[..*i].contains(m) && !inner.host_placement.contains(m))
                    .map(|(_, m)| m))?;
                if required > budget { return Ok(false); }
            }
            let (Ok(_), Ok(scratch), Ok(_)) = (
                inner.activation_bytes(gate.width, batch),
                inner.activation_bytes(gate.height, batch),
                inner.activation_bytes(down.height, batch),
            ) else { return Ok(false) };
            if batch > inner.max_workgroups as usize || (scratch / 4).div_ceil(128) > u64::from(inner.max_workgroups) {
                return Ok(false);
            }
        }
        let weights: Arc<dyn WeightSource> = weights.clone();
        inner.execute_swiglu_groups(matrices, &weights, batches, inputs, outputs, None)
    }

    pub(crate) fn try_swiglu_routed(
        &self,
        matrices: &[[MatrixDescriptor; 3]],
        weights: &Arc<impl WeightSource + 'static>,
        batches: &[usize],
        routes: &[&[(usize, f32)]],
        input: &[f32],
        output: &mut [f32],
    ) -> io::Result<bool> {
        let weights: Arc<dyn WeightSource> = weights.clone();
        self.lock()?.execute_swiglu_groups(matrices, &weights, batches, input, output, Some(routed::Routing::Shared(routes)))
    }

    pub(crate) fn try_swiglu_ranked(
        &self, matrices: &[[MatrixDescriptor; 3]], weights: &Arc<impl WeightSource + 'static>,
        slots: &[&[usize]], routes: &[(usize, f32)], used: usize, input: &[f32], output: &mut [f32],
    ) -> io::Result<bool> {
        let weights: Arc<dyn WeightSource> = weights.clone();
        let batches: Vec<_> = slots.iter().map(|s| s.len()).collect();
        self.lock()?.execute_swiglu_groups(matrices, &weights, &batches, input, output,
            Some(routed::Routing::Ranked { slots, routes, used }))
    }

}

// Account for staging and driver allocation overhead without making the
// 3.5 GiB allowance on Strix the minimum target on smaller devices.
fn memory_headroom(target: u64) -> u64 {
    (target / 2).clamp(256 << 20, 3584 << 20)
}

fn tuned_workgroup(device: &wgpu::Device, max_subgroup_size: u32, setting: &str) -> u32 {
    let limits = device.limits();
    std::env::var(setting).ok()
        .and_then(|value| value.parse::<u32>().ok())
        .filter(|&n| matches!(n, 64 | 128 | 256)
            && n >= max_subgroup_size
            && n <= limits.max_compute_invocations_per_workgroup
            && n <= limits.max_compute_workgroup_size_x)
        .unwrap_or(128)
}

impl Inner {
    fn workspace_bytes(&self) -> u64 {
        let mut bytes = self.stats.workspace_bytes + self.detached_readbacks.bytes() + self.inkling_feedback_prompt.bytes();
        if let Some(timestamps) = &self.inkling_times {
            bytes += timestamps.bytes();
        }
        if let Some(Some(program)) = self.inkling_attention.get() {
            bytes += program.bytes();
        }
        if let Some(mla) = &self.mla {
            bytes += mla.bytes();
        }
        if let Some(routed) = &self.routed {
            bytes += routed.bytes();
        }
        if let Some(grouped) = &self.routed_matvec {
            bytes += grouped.bytes();
        }
        if let Some(Some(experts)) = self.inkling_prefill.get() { bytes += experts.bytes(); }
        if let Some(Some(experts)) = self.inkling_resident.get() {
            bytes += experts.bytes();
        }
        if let Some(Some(situ)) = self.inkling_situ.get() {
            bytes += situ.bytes();
        }
        if let Some(full) = &self.full {
            bytes += full.workspace_bytes();
        }
        if let Some(dense) = &self.dense {
            bytes += dense.workspace_bytes();
        }
        bytes
    }

    fn check_device(&self) -> io::Result<()> {
        check_device_health(&self.device_failed)
    }

    fn submit_checked(&self, encoder: Option<wgpu::CommandEncoder>) -> io::Result<()> {
        checked_device_call(&self.device_failed, "queue submit", || {
            self.queue.submit(encoder.map(wgpu::CommandEncoder::finish));
        })
    }

    fn wait_for_queue(&self) -> io::Result<()> {
        wait_for_device(
            &self.device, &self.device_failed, "queue wait", Some(Duration::from_millis(1)), None,
            |status| status.is_queue_empty().then_some(()),
        )
    }

    fn weight_budget(&self) -> Option<u64> {
        let target = self.memory_target.map(|bytes| {
            bytes.saturating_sub(memory_headroom(bytes) + self.kv_bytes.load(Ordering::Relaxed))
        });
        match (target, self.stats.weight_budget_bytes) {
            (Some(target), Some(manual)) => Some(target.min(manual)),
            (target, manual) => target.or(manual),
        }
    }

    fn encoded_bytes<'a>(matrices: impl IntoIterator<Item = &'a MatrixDescriptor>) -> io::Result<u64> {
        matrices.into_iter().try_fold(0u64, |total, matrix| {
            let size = matrix.encoded_row_bytes()?
                .checked_mul(matrix.height)
                .ok_or_else(|| invalid("encoded matrix size overflow"))?;
            total
                .checked_add(size as u64)
                .ok_or_else(|| invalid("GPU program weight size overflow"))
        })
    }

    fn activation_bytes(&self, elements: usize, batch: usize) -> io::Result<u64> {
        elements.checked_mul(batch).and_then(|n| n.checked_mul(4))
            .filter(|&n| n > 0 && n <= u32::MAX as usize && n as u64 <= self.max_matrix_bytes)
            .map(|n| n as u64)
            .ok_or_else(|| invalid("Vulkan activation exceeds device storage-buffer range"))
    }

    // Only Inkling router weights use this path. Other matrices with the same shape retain
    // their usual batch-specific dispatch. An unsupported layout falls back to the host oracle.
    fn inkling_router_dispatch(&self, matrix: MatrixDescriptor, batch: usize) -> io::Result<Option<Dispatch>> {
        let ordered = crate::inkling::deterministic_router();
        if ordered && (self.inkling_ordered_router.is_none() || matrix.kind != 0
            || matrix.width % 128 != 0 || matrix.height % 8 != 0) {
            return Ok(None);
        }
        self.dispatch(Projection { ordered_router: ordered, ..Projection::dense(matrix) }, batch).map(Some)
    }

    fn dispatch(&self, projection: Projection, batch: usize) -> io::Result<Dispatch> {
        self.dispatch_for_batch(projection, batch, false)
    }

    fn dispatch_for_batch(&self, projection: Projection, batch: usize, narrow_expert: bool) -> io::Result<Dispatch> {
        let matrix = projection.matrix;
        let rows = matrix.height / projection.heads;
        let limit = self.max_workgroups as usize;
        let glm_wide = self.matmul_glm_wide.as_ref().filter(|_| {
            batch >= 32 && projection.input_stride % 4 == 0 && projection.head_stride % 4 == 0
        })
            .and_then(|pipeline| match (matrix.kind, matrix.width, rows, projection.heads) {
                (12, 2048, 10240, 1) | (12, 5120, 2048, 1) => Some(&pipeline[0]),
                (14, 10240, 2048, 1) => Some(&pipeline[1]),
                (8, 2048, 768 | 576, 1) | (8, 768, 5120, 1)
                | (8, 192, 512, 20) | (8, 512, 256, 20) => Some(&pipeline[2]),
                (0, 2048, 64, 1) => Some(&pipeline[3]),
                _ => None,
            });
        // These Strix FP32 tiles cover the measured Inkling attention and controller shapes.
        let inkling = (self.inkling_tiles && batch >= 32 && projection.input_stride == matrix.width
            && projection.head_stride == 0 && projection.heads == 1).then(|| {
            if let Some(pipeline) = self.inkling_q8_wide.as_ref().filter(|_| {
                batch >= 128 && matches!((matrix.kind, matrix.width, rows), (8, 2304, 3072) | (8, 3072, 2304))
            }) {
                return Some((pipeline, 64, 32, "matmul_inkling_q8_wide"));
            }
            if let Some(pipeline) = self.inkling_q8_gemm.as_ref().filter(|_| {
                matches!((matrix.kind, matrix.width, rows), (8, 2304, 3072 | 1024 | 384) | (8, 3072, 2304))
            }) {
                return Some((pipeline, 32, 32, "matmul_inkling_q8_cooperative"));
            }
            match (matrix.kind, matrix.width, rows) {
                (8, 2304, 3072) | (8, 3072, 2304) =>
                    Some((&self.glm_register.as_ref()?[1], 64, 64, "matmul_inkling_q8_register")),
                (8, 2304, 1024 | 384) => {
                    let wave = &self.glm_wave.as_ref()?[1];
                    Some((&wave.pipeline, wave.rows, wave.tokens, "matmul_inkling_q8_wave"))
                }
                (0, 4608, 64) | (0, 2304, 128) =>
                    Some((self.glm_router_tile.as_ref()?, 8, 8, "matmul_inkling_f32_router")),
                _ => None,
            }
        }).flatten();
        let decode = self.glm_decode.as_ref().filter(|_| batch == 1)
            .and_then(|kernels| kernels.select(projection))
            .filter(|(_, tile, _)| rows.div_ceil(*tile) <= limit);
        let (pipeline, rows_per_tile, tokens_per_tile, kernel) = if projection.ordered_router {
            let single = self.inkling_ordered_single.as_ref().filter(|_| {
                batch == 1 && matrix.width == 2304 && rows == 128 && projection.heads == 1
            });
            if let Some(pipeline) = single {
                (pipeline, 1, 1, "inkling_ordered_single")
            } else {
                (self.inkling_ordered_router.as_ref().ok_or_else(|| invalid("ordered Inkling router unavailable"))?,
                    8, 8, "matmul_inkling_ordered_router")
            }
        } else if let Some((pipeline, tile, name)) = decode {
            (pipeline, tile, 1, name)
        } else if (batch <= 4 || (narrow_expert && batch <= 32)) && rows.div_ceil(4) <= limit {
            let router_vector = self.router_vector.as_ref().filter(|_| {
                matrix.kind == 0 && matrix.width == 2048 && rows == 64
                    && projection.heads == 1 && batch == 1 && rows <= limit
            });
            let router = self.router_matvec.as_ref().filter(|_| {
                matrix.kind == 0 && (32..=128).contains(&rows) && rows <= limit
            });
            if let Some(router) = router_vector.or(router) {
                let name = if router_vector.is_some() { "matvec_router_vector" } else { "matvec_router" };
                (router, 1, 1, name)
            } else {
                let packed_q8 = self.q8_packed_matvec.as_ref().filter(|_| {
                    matrix.kind == 8
                        && projection.input_stride % 4 == 0
                        && projection.head_stride % 4 == 0
                        && rows.div_ceil(self.q8_rows) <= limit
                });
                match packed_q8 {
                    Some(packed) => (packed, self.q8_rows, 1, "matvec_q8_packed"),
                    None => {
                        let name = if self.subgroup_matvec { "matvec_subgroup" } else { "matvec" };
                        (self.matvec.select(matrix.kind), 4, 1, name)
                    }
                }
            }
        } else if let Some(tile) = inkling {
            tile
        } else if let Some(tile) = self.glm_router_tile.as_ref().filter(|_| {
            glm_wide.is_some() && matrix.kind == 0 && projection.input_stride == matrix.width && projection.head_stride == 0
        }) {
            (tile, 8, 8, "matmul_glm_router_tile")
        } else if let Some(wave) = self.glm_wave.as_ref().filter(|_| glm_wide.is_some()).and_then(|tiles| {
            match (matrix.kind, matrix.width, rows, projection.heads) {
                (12, 5120, 2048, 1) => Some(&tiles[0]),
                (8, 2048, 768, 1) => Some(&tiles[1]),
                (8, 2048, 576, 1) => Some(&tiles[2]),
                (8, 768, 5120, 1) => Some(&tiles[3]),
                _ => None,
            }
        }) {
            (&wave.pipeline, wave.rows, wave.tokens, "matmul_glm_wave32")
        } else if let Some(register) = self.glm_register.as_ref().filter(|_| glm_wide.is_some()).and_then(|tiles| {
            match (matrix.kind, matrix.width, rows, projection.heads) {
                (12, 5120, 2048, 1) => Some(&tiles[0]),
                (8, _, _, _) => Some(&tiles[1]),
                _ => None,
            }
        }) {
            (register, 64, 64, "matmul_glm_register64")
        } else if let Some(wide) = glm_wide {
            (wide, 32, 32, "matmul_glm_wide_vec")
        } else if let Some(wide) = self.matmul_wide.as_ref().filter(|_| batch >= 16) {
            (wide, 32, 16, "matmul_wide")
        } else {
            (&self.pipeline, 16, 8, "matmul")
        };
        let groups = [
            rows.div_ceil(rows_per_tile),
            batch.div_ceil(tokens_per_tile),
            projection.heads,
        ];
        if groups.iter().any(|&n| n == 0 || n > limit) {
            return Err(invalid("Vulkan projection exceeds device dispatch limits"));
        }
        let row_bytes = self.matrices[&matrix].row_bytes;
        let fields = [
            matrix.width, matrix.height, batch, matrix.kind as usize,
            row_bytes, rows, projection.input_stride, projection.head_stride,
        ];
        let mut parameters = [0; 32];
        for (dst, field) in parameters.chunks_exact_mut(4).zip(fields) {
            let field = u32::try_from(field)
                .map_err(|_| invalid("Vulkan projection exceeds 32-bit index range"))?;
            dst.copy_from_slice(&field.to_le_bytes());
        }
        Ok(Dispatch { pipeline: pipeline.clone(), groups: groups.map(|n| n as u32), parameters, kernel })
    }

    fn dispatch_buffers(
        &self,
        pass: &mut impl DispatchSink,
        pipeline: &wgpu::ComputePipeline,
        buffers: &[(u32, &wgpu::Buffer)],
        groups: impl Into<DispatchGroups>,
    ) {
        let resources = buffers.iter().map(|&(binding, buffer)| (binding, buffer.as_entire_binding()));
        self.dispatch_resources(pass, pipeline, resources, groups);
    }

    fn dispatch_resources<'a>(
        &self,
        pass: &mut impl DispatchSink,
        pipeline: &wgpu::ComputePipeline,
        resources: impl IntoIterator<Item = (u32, wgpu::BindingResource<'a>)>,
        groups: impl Into<DispatchGroups>,
    ) {
        let entries: Vec<_> = resources.into_iter().map(|(binding, resource)| wgpu::BindGroupEntry {
            binding, resource,
        }).collect();
        self.dispatch_bindings(pass, pipeline, &entries, groups);
    }

    fn dispatch_bindings(
        &self,
        pass: &mut impl DispatchSink,
        pipeline: &wgpu::ComputePipeline,
        entries: &[wgpu::BindGroupEntry<'_>],
        groups: impl Into<DispatchGroups>,
    ) {
        let binding = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Tule Elk Vulkan arguments"),
            layout: &pipeline.get_bind_group_layout(0),
            entries,
        });
        pass.record(pipeline, binding, groups.into());
    }

    fn execute(
        &mut self,
        program: Program,
        weights: &Arc<dyn WeightSource>,
        inputs: &[f32],
        batch: usize,
        outputs: &mut [f32],
    ) -> io::Result<()> {
        let projections = match program {
            Program::Single(a) => vec![a],
            Program::Chain(a, b) => vec![a, b],
            Program::SwiGlu(a, b, c) => vec![a, b, c],
        };
        let first = projections[0];
        let last = projections[projections.len() - 1];
        let input_bytes = self.activation_bytes(first.input_stride, batch)?;
        let output_bytes = self.activation_bytes(last.matrix.height, batch)?;
        if input_bytes / 4 != inputs.len() as u64 || output_bytes / 4 != outputs.len() as u64 {
            return Err(invalid("Vulkan matrix/batch shape mismatch"));
        }
        let mut scratch_bytes = [0; 2];
        for (size, projection) in scratch_bytes.iter_mut().zip(&projections[..projections.len()-1]) {
            *size = self.activation_bytes(projection.matrix.height, batch)?;
        }
        let swiglu_groups = (scratch_bytes[0] / 4).div_ceil(128);
        if matches!(program, Program::SwiGlu(..)) && swiglu_groups > u64::from(self.max_workgroups) {
            return Err(invalid("SwiGLU exceeds device dispatch limits"));
        }
        let matrices: Vec<_> = projections.iter().map(|p| p.matrix).collect();
        if let Some(budget) = self.weight_budget() {
            let bytes = Self::encoded_bytes(matrices.iter().enumerate()
                .filter(|(i, matrix)| !matrices[..*i].contains(matrix) && !self.host_placement.contains(matrix))
                .map(|(_, matrix)| matrix))?;
            if bytes > budget {
                return Err(invalid("encoded matrices for one GPU program exceed the weight-cache budget"));
            }
        }
        for &matrix in &matrices {
            self.upload(matrix, weights, |matrix| matrices.contains(matrix))?;
        }
        let dispatches = projections.iter().map(|&projection| self.dispatch(projection, batch))
            .collect::<io::Result<Vec<_>>>()?;
        self.workspace(input_bytes, output_bytes, output_bytes, scratch_bytes);
        let w = self.workspace.as_ref().expect("workspace just created");
        let mut upload = self.queue.write_buffer_with(
            &w.input, 0, std::num::NonZeroU64::new(input_bytes).expect("checked input size"),
        ).ok_or_else(|| device_error("Vulkan activation staging allocation failed"))?;
        let (words, _) = upload.slice(..).into_chunks::<4>();
        for (dst, value) in words.into_iter().zip(inputs) {
            dst.write(value.to_le_bytes());
        }
        drop(upload);
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Tule Elk device-resident projection program"),
        });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        let mut multiply = |i: usize, input: &wgpu::Buffer, output: &wgpu::Buffer| {
            let dispatch = &dispatches[i];
            let parameters = &w.parameters[i];
            self.queue.write_buffer(parameters, 0, &dispatch.parameters);
            self.dispatch_resources(&mut pass, &dispatch.pipeline, [
                (0, self.matrices[&matrices[i]].binding()), (1, input.as_entire_binding()), (2, output.as_entire_binding()), (3, parameters.as_entire_binding()),
            ], dispatch.groups);
        };
        let count = match program {
            Program::Single(_) => {
                multiply(0, &w.input, &w.output);
                1
            }
            Program::Chain(..) => {
                let scratch = w.scratch[0].as_ref().expect("chain scratch");
                multiply(0, &w.input, scratch);
                multiply(1, scratch, &w.output);
                2
            }
            Program::SwiGlu(..) => {
                let gate = w.scratch[0].as_ref().expect("gate scratch");
                let up = w.scratch[1].as_ref().expect("up scratch");
                multiply(0, &w.input, gate);
                multiply(1, &w.input, up);
                self.dispatch_buffers(&mut pass, &self.swiglu_pipeline, &[
                    (1, up), (2, gate), (3, &w.parameters[0]),
                ], [swiglu_groups as u32, 1, 1]);
                let down = &dispatches[2];
                self.queue.write_buffer(&w.parameters[2], 0, &down.parameters);
                self.dispatch_resources(&mut pass, &down.pipeline, [
                    (0, self.matrices[&matrices[2]].binding()), (1, gate.as_entire_binding()),
                    (2, w.output.as_entire_binding()), (3, w.parameters[2].as_entire_binding()),
                ], down.groups);
                4
            }
        };
        drop(pass);
        encoder.copy_buffer_to_buffer(&w.output, 0, &w.readback, 0, output_bytes);
        self.queue.submit(Some(encoder.finish()));
        self.readback(&w.readback, output_bytes, outputs)?;
        self.stats.dispatches += count;
        self.stats.readbacks += 1;
        self.stats.activation_upload_bytes += input_bytes;
        self.stats.activation_readback_bytes += output_bytes;
        Ok(())
    }

    fn readback(
        &self,
        buffer: &wgpu::Buffer,
        output_bytes: u64,
        outputs: &mut [f32],
    ) -> io::Result<()> {
        self.readback_rows(buffer, output_bytes, &mut [outputs])
    }

    fn readback_rows(
        &self,
        buffer: &wgpu::Buffer,
        output_bytes: u64,
        outputs: &mut [&mut [f32]],
    ) -> io::Result<()> {
        self.with_readback(buffer, output_bytes, |mapped| copy_readback_rows(mapped, outputs))
    }

    fn with_readback<T>(
        &self,
        buffer: &wgpu::Buffer,
        output_bytes: u64,
        consume: impl FnOnce(&[u8]) -> io::Result<T>,
    ) -> io::Result<T> {
        consume_readback(&self.device, &self.device_failed, buffer, output_bytes, None, consume)
    }

    fn execute_swiglu_groups(
        &mut self,
        matrices: &[[MatrixDescriptor; 3]],
        weights: &Arc<dyn WeightSource>,
        batches: &[usize],
        inputs: &[f32],
        outputs: &mut [f32],
        routes: Option<routed::Routing<'_>>,
    ) -> io::Result<bool> {
        if matrices.is_empty() || matrices.len() != batches.len() {
            return Err(invalid("invalid Vulkan expert group count"));
        }
        let mut groups = Vec::with_capacity(matrices.len());
        let (mut packed_input, mut packed_output, mut padded_input, mut padded_output) =
            (0u64, 0u64, 0u64, 0u64);
        let mut largest_scratch = 0;
        let advance = |offset, amount| {
            u64::checked_add(offset, amount)
                .ok_or_else(|| invalid("grouped Vulkan activation size overflow"))
        };
        let align = |offset: u64| {
            offset
                .div_ceil(self.storage_alignment)
                .checked_mul(self.storage_alignment)
                .ok_or_else(|| invalid("grouped Vulkan activation alignment overflow"))
        };
        for (&[gate, up, down], &batch) in matrices.iter().zip(batches) {
            if gate.width != up.width || gate.height != up.height || gate.height != down.width {
                return Err(invalid("SwiGLU matrix shape mismatch"));
            }
            let input_bytes = self.activation_bytes(gate.width, batch)?;
            let output_bytes = self.activation_bytes(down.height, batch)?;
            let scratch_bytes = self.activation_bytes(gate.height, batch)?;
            if (scratch_bytes / 4).div_ceil(128) > u64::from(self.max_workgroups) {
                return Err(invalid("SwiGLU exceeds device dispatch limits"));
            }
            packed_input = advance(packed_input, input_bytes)?;
            packed_output = advance(packed_output, output_bytes)?;
            let input_offset = align(padded_input)?;
            let output_offset = align(padded_output)?;
            padded_input = advance(input_offset, input_bytes)?;
            padded_output = advance(output_offset, output_bytes)?;
            largest_scratch = largest_scratch.max(scratch_bytes);
            groups.push(ExpertDispatch {
                projections: [gate, up, down].map(Projection::dense),
                batch,
                input_offset,
                output_offset,
                input_bytes,
                output_bytes,
                scratch_bytes,
            });
        }
        if matches!(&routes, Some(routed::Routing::Shared(picks)) if picks.len() + 1 != groups.len()) {
            return Err(invalid("Vulkan route count does not match expert groups"));
        }
        let (input_bytes, output_bytes) = if let Some(routed::Routing::Ranked { routes, used, .. }) = &routes {
            let tokens = routes.len().checked_div(*used).ok_or_else(|| invalid("empty top-k"))?;
            (self.activation_bytes(matrices[0][0].width, tokens)?, self.activation_bytes(matrices[0][2].height, tokens)?)
        } else if routes.is_some() {
            (groups[0].input_bytes, groups[0].output_bytes)
        } else {
            (packed_input, packed_output)
        };
        if input_bytes / 4 != inputs.len() as u64 || output_bytes / 4 != outputs.len() as u64 {
            return Err(invalid("packed Vulkan expert activation size mismatch"));
        }
        let protected: HashSet<_> = matrices.iter().flatten().copied().collect();
        let weight_bytes = Self::encoded_bytes(protected.iter()
            .filter(|matrix| !self.host_placement.contains(matrix)))?;
        let parameter_bytes = (groups.len() as u64)
            .checked_mul(3 * self.uniform_alignment)
            .ok_or_else(|| invalid("grouped Vulkan uniform size overflow"))?;
        if groups.len() == 1
            || padded_input > self.max_matrix_bytes
            || padded_output > self.max_matrix_bytes
            || parameter_bytes > self.max_matrix_bytes
            || self
                .weight_budget()
                .is_some_and(|budget| weight_bytes > budget)
        {
            if routes.is_some() {
                return Ok(false);
            }
            let (mut input_end, mut output_end) = (0, 0);
            for group in groups {
                let [gate, up, down] = group.projections;
                let next_input = input_end + (group.input_bytes / 4) as usize;
                let next_output = output_end + (group.output_bytes / 4) as usize;
                self.execute(
                    Program::SwiGlu(gate, up, down),
                    weights,
                    &inputs[input_end..next_input],
                    group.batch,
                    &mut outputs[output_end..next_output],
                )?;
                input_end = next_input;
                output_end = next_output;
            }
            return Ok(true);
        }
        let ranked = matches!(&routes, Some(routed::Routing::Ranked { .. }));
        let layout = routes.map(|routing| match routing {
            routed::Routing::Shared(routes) => routed::RoutedLayout::new(&groups, routes),
            routed::Routing::Ranked { slots, routes, used } => routed::RoutedLayout::ranked(&groups, slots, routes, used),
        }).transpose()?;
        if let Some(layout) = &layout {
            let limits = layout.gather_groups().into_iter()
                .chain(layout.scale_groups()).chain(layout.combine_groups());
            if limits.into_iter().any(|size| size > self.max_workgroups)
                || layout.sizes().into_iter().any(|size| size > self.max_matrix_bytes)
            {
                return Ok(false);
            }
            if let Some(workspace) = &mut self.routed {
                workspace.reserve(&self.device, layout.sizes());
            } else {
                self.routed = Some(routed::RoutedWorkspace::new(&self.device, layout.sizes())?);
            }
        }
        // Walk the model's original group order deterministically and keep
        // every referenced weight resident until the layer completes.
        for &matrix in matrices.iter().flatten() {
            self.upload(matrix, weights, |matrix| protected.contains(matrix))?;
        }
        if let Some(layout) = &layout {
            if self.try_routed_matvec(&groups, layout, padded_output, inputs, outputs)? {
                return Ok(true);
            }
        }
        static THIN_EXPERTS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let narrow = ranked && *THIN_EXPERTS.get_or_init(||
            std::env::var_os("TULEELK_QWEN_EXPERT_MATVEC").is_none_or(|v| v != "0"));
        let dispatches: Vec<[Dispatch; 3]> = groups
            .iter()
            .map(|group| {
                let [gate, up, down] = group.projections;
                Ok([
                    self.dispatch_for_batch(gate, group.batch, narrow)?,
                    self.dispatch_for_batch(up, group.batch, narrow)?,
                    self.dispatch_for_batch(down, group.batch, narrow)?,
                ])
            })
            .collect::<io::Result<_>>()?;

        self.workspace(padded_input, padded_output, output_bytes, [largest_scratch; 2]);
        self.reserve_grouped_uniforms(parameter_bytes);
        let parameters = self
            .grouped_parameters
            .as_ref()
            .expect("grouped uniforms allocated");
        let w = self
            .workspace
            .as_ref()
            .expect("grouped workspace allocated");
        let routed = layout.as_ref().zip(self.routed.as_ref());
        if let Some((layout, workspace)) = routed {
            workspace.upload(&self.queue, layout, inputs)?;
        } else {
            let mut upload = self
                .queue
                .write_buffer_with(&w.input, 0, NonZeroU64::new(padded_input).unwrap())
                .ok_or_else(|| device_error("Vulkan grouped activation staging allocation failed"))?;
            let mut packed = inputs.iter();
            for group in &groups {
                let first = group.input_offset as usize;
                let last = first + group.input_bytes as usize;
                let (words, _) = upload.slice(first..last).into_chunks::<4>();
                for (dst, value) in words.into_iter().zip(&mut packed) {
                    dst.write(value.to_le_bytes());
                }
            }
            drop(upload);
        }
        let mut uniforms = self
            .queue
            .write_buffer_with(parameters, 0, NonZeroU64::new(parameter_bytes).unwrap())
            .ok_or_else(|| device_error("Vulkan grouped uniform staging allocation failed"))?;
        for (index, dispatch) in dispatches.iter().flatten().enumerate() {
            let first = index * self.uniform_alignment as usize;
            uniforms.slice(first..first + 32).copy_from_slice(&dispatch.parameters);
        }
        drop(uniforms);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Tule Elk shared and routed expert layer"),
            });
        let mut pass = encoder.begin_compute_pass(&Default::default());
        if let Some((layout, workspace)) = routed {
            let [source, gather, _, _] = &workspace.buffers;
            self.dispatch_buffers(&mut pass, &workspace.gather, &[
                (0, source), (1, gather), (2, &w.input), (3, &workspace.parameters),
            ], layout.gather_groups());
        }
        let gate = w.scratch[0].as_ref().expect("grouped gate scratch");
        let up = w.scratch[1].as_ref().expect("grouped up scratch");
        for (index, (group, dispatch)) in groups.iter().zip(&dispatches).enumerate() {
            let uniform = |projection| {
                buffer_range(
                    parameters,
                    (index * 3 + projection) as u64 * self.uniform_alignment,
                    32,
                )
            };
            let multiply = |pass: &mut wgpu::ComputePass<'_>, projection: usize, input, output| {
                let matrix = &self.matrices[&group.projections[projection].matrix];
                self.dispatch_bindings(
                    pass,
                    &dispatch[projection].pipeline,
                    &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: matrix.binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: input,
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: output,
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: uniform(projection),
                        },
                    ],
                    dispatch[projection].groups,
                );
            };
            let input = || buffer_range(&w.input, group.input_offset, group.input_bytes);
            multiply(
                &mut pass,
                0,
                input(),
                buffer_range(gate, 0, group.scratch_bytes),
            );
            multiply(
                &mut pass,
                1,
                input(),
                buffer_range(up, 0, group.scratch_bytes),
            );
            self.dispatch_bindings(
                &mut pass,
                &self.swiglu_pipeline,
                &[
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: buffer_range(up, 0, group.scratch_bytes),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: buffer_range(gate, 0, group.scratch_bytes),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: uniform(0),
                    },
                ],
                [(group.scratch_bytes / 4).div_ceil(128) as u32, 1, 1],
            );
            multiply(
                &mut pass,
                2,
                buffer_range(gate, 0, group.scratch_bytes),
                buffer_range(&w.output, group.output_offset, group.output_bytes),
            );
        }
        if let Some((layout, workspace)) = routed {
            let [_, gather, combine, output] = &workspace.buffers;
            self.dispatch_buffers(
                &mut pass, &workspace.scale,
                &[(1, gather), (2, &w.output), (3, &workspace.parameters)],
                layout.scale_groups(),
            );
            self.dispatch_buffers(&mut pass, &workspace.combine, &[
                (0, &w.output), (1, combine), (2, output), (3, &workspace.parameters),
            ], layout.combine_groups());
            drop(pass);
            encoder.copy_buffer_to_buffer(output, 0, &w.readback, 0, output_bytes);
        } else {
            drop(pass);
            let mut readback_offset = 0;
            for group in &groups {
                encoder.copy_buffer_to_buffer(
                    &w.output, group.output_offset, &w.readback, readback_offset, group.output_bytes,
                );
                readback_offset += group.output_bytes;
            }
        }
        self.queue.submit(Some(encoder.finish()));
        self.readback(&w.readback, output_bytes, outputs)?;
        self.stats.dispatches += 4 * groups.len() as u64 + 3 * u64::from(routed.is_some());
        self.stats.routed_gpu_steps += u64::from(routed.is_some());
        self.stats.readbacks += 1;
        self.stats.activation_upload_bytes += layout.as_ref().map_or(padded_input, routed::RoutedLayout::upload_bytes);
        self.stats.activation_readback_bytes += output_bytes;
        Ok(true)
    }

    fn upload(&mut self, matrix: MatrixDescriptor, weights: &Arc<dyn WeightSource>, protected: impl Fn(&MatrixDescriptor) -> bool) -> io::Result<()> {
        self.upload_with(matrix, weights, protected, |inner, _, data| {
            Ok(inner.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("Tule Elk immutable original encoded matrix"),
                contents: data,
                usage: wgpu::BufferUsages::STORAGE,
            }))
        })
    }

    fn upload_with(
        &mut self,
        matrix: MatrixDescriptor,
        weights: &Arc<dyn WeightSource>,
        protected: impl Fn(&MatrixDescriptor) -> bool,
        device_buffer: impl FnOnce(&Inner, usize, &[u8]) -> io::Result<wgpu::Buffer>,
    ) -> io::Result<()> {
        if matrix.width == 0 || matrix.height == 0 {
            return Err(invalid("Vulkan matrix dimensions must be nonzero"));
        }
        let row_bytes = matrix.encoded_row_bytes()?;
        let bytes = row_bytes
            .checked_mul(matrix.height)
            .ok_or_else(|| invalid("Vulkan encoded matrix size overflow"))?;
        let aligned_bytes = bytes
            .checked_add(3)
            .map(|n| n & !3)
            .ok_or_else(|| invalid("Vulkan matrix alignment overflow"))?;
        if aligned_bytes as u64 > self.max_matrix_bytes
            || bytes > u32::MAX as usize
            || matrix.width > u32::MAX as usize
            || matrix.height > u32::MAX as usize
        {
            return Err(invalid(
                "Vulkan encoded matrix exceeds device storage-buffer range",
            ));
        }
        if self
            .source
            .as_ref()
            .is_some_and(|source| !Arc::ptr_eq(source, weights))
        {
            return Err(invalid(
                "Vulkan backend is already bound to different model bytes",
            ));
        }
        self.clock = self.clock.saturating_add(1);
        if let Some(resident) = self.matrices.get_mut(&matrix) {
            resident.last_use = self.clock;
            return Ok(());
        }
        if self.full.is_some() || self.dense.is_some() {
            return Err(invalid("matrix is outside the resident Vulkan graph"));
        }
        let host_visible = self.host_placement.contains(&matrix);
        if !host_visible && self.weight_budget().is_some_and(|limit| bytes as u64 > limit) {
            return Err(invalid("one encoded matrix exceeds the GPU weight-cache budget"));
        }
        let buffer = if host_visible {
            host_weights::buffer(&self.device, bytes, |target| {
                host_weights::fill_from_weights(weights.as_ref(), matrix.offset, bytes,
                    &mut self.mapped_weight_staging, target)
            })?
        } else {
            let data = weights.read_range(matrix.offset, bytes)?;
            if data.len() != bytes {
                return Err(invalid("Vulkan weight source returned a short matrix"));
            }
            self.evict_until(bytes as u64, protected);
            device_buffer(self, aligned_bytes, &data)?
        };
        self.matrices.insert(
            matrix,
            ResidentMatrix {
                plane_offset: None,
                buffer,
                row_bytes,
                bytes: bytes as u64,
                last_use: self.clock,
                host_visible,
            },
        );
        self.source = Some(Arc::clone(weights));
        if host_visible {
            self.stats.host_weight_bytes += bytes as u64;
        } else {
            self.stats.weight_bytes += bytes as u64;
        }
        self.stats.matrices = self.matrices.len();
        self.stats.uploads += 1;
        Ok(())
    }

    fn evict_until(&mut self, additional: u64, protected: impl Fn(&MatrixDescriptor) -> bool) {
        let Some(limit) = self.weight_budget() else {
            return;
        };
        while self.stats.weight_bytes.saturating_add(additional) > limit {
            let Some(key) = self
                .matrices
                .iter()
                .filter(|(key, matrix)| !matrix.host_visible && !protected(key))
                .min_by_key(|(_, matrix)| matrix.last_use)
                .map(|(key, _)| *key)
            else {
                break;
            };
            if let Some(w) = &mut self.workspace { w.inkling_banks.clear(); w.inkling_prefill_banks.clear(); }
            let removed = self.matrices.remove(&key).expect("existing LRU key");
            self.stats.weight_bytes -= removed.bytes;
            self.stats.evictions += 1;
        }
        self.stats.matrices = self.matrices.len();
    }

    fn workspace(&mut self, input_bytes: u64, output_bytes: u64, readback_bytes: u64, mut scratch_bytes: [u64; 2]) {
        if self
            .workspace
            .as_ref()
            .is_some_and(|w| w.input_bytes >= input_bytes && w.output_bytes >= output_bytes
                && w.readback_bytes >= readback_bytes
                && w.scratch_bytes.iter().zip(scratch_bytes).all(|(&a,b)| a >= b))
        {
            return;
        }
        let (input_bytes, output_bytes, readback_bytes) = if let Some(w) = self.workspace.take() {
            for (size, prior) in scratch_bytes.iter_mut().zip(w.scratch_bytes) {
                *size = (*size).max(prior);
            }
            (input_bytes.max(w.input_bytes), output_bytes.max(w.output_bytes), readback_bytes.max(w.readback_bytes))
        } else {
            (input_bytes, output_bytes, readback_bytes)
        };
        let make = |label, size, usage| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        self.workspace = Some(Workspace {
            inkling_banks: HashMap::new(),
            inkling_prefill_banks: HashMap::new(),
            input: make(
                "Tule Elk reusable input batch",
                input_bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            ),
            output: make(
                "Tule Elk reusable output batch",
                output_bytes,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            ),
            readback: make(
                "Tule Elk reusable readback",
                readback_bytes,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            ),
            parameters: std::array::from_fn(|_| make(
                "Tule Elk matrix parameters",
                32,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            )),
            scratch: scratch_bytes.map(|size| (size > 0).then(||
                make("Tule Elk device-resident intermediate", size, wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC))),
            input_bytes,
            output_bytes,
            readback_bytes,
            scratch_bytes,
        });
        self.stats.workspace_bytes = input_bytes + output_bytes + readback_bytes + 96 + scratch_bytes.iter().sum::<u64>()
            + self.grouped_parameters.as_ref().map_or(0, wgpu::Buffer::size);
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires a Vulkan device and TULEELK_INKLING_DETERMINISTIC_ROUTER=1"]
fn ordered_inkling_router_projection_matches_fused_host_dot_at_every_batch_size() {
    assert!(crate::inkling::deterministic_router());
    let gpu = VulkanBackend::new().unwrap();
    let mut inner = gpu.lock().unwrap();
    if (gpu.info.vendor, gpu.info.device) == (0x1002, 0x1586)
        && gpu.info.driver.eq_ignore_ascii_case("radv")
    {
        let enabled = std::env::var_os("TULEELK_INKLING_ORDERED_ROUTER_ROW").is_none_or(|v| v != "0");
        assert_eq!(inner.inkling_ordered_single.is_some(), enabled);
    }
    let matrix = MatrixDescriptor {
        width: 2304,
        height: 128,
        offset: 0,
        kind: 0,
    };
    let mut rng = 7u32;
    let mut number = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        (rng >> 8) as f32 * (2. / 16777216.) - 1.
    };
    let weight_values: Vec<f32> = (0..matrix.width * matrix.height)
        .map(|_| number())
        .collect();
    let weights: Arc<dyn WeightSource> = Arc::new(bytemuck::cast_slice(&weight_values).to_vec());
    let input: Vec<f32> = (0..7 * matrix.width).map(|_| number()).collect();
    let expected: Vec<f32> = input
        .chunks_exact(matrix.width)
        .flat_map(|x| {
            weight_values.chunks_exact(matrix.width).map(move |w| {
                w.iter()
                    .zip(x)
                    .fold(0.0f32, |sum, (&a, &b)| a.mul_add(b, sum))
            })
        })
        .collect();
    let projection = Projection {
        ordered_router: true,
        ..Projection::dense(matrix)
    };
    for batch in [1, 2, 7, 8, 16, 32, 128, 512, 1024] {
        let mut rows = Vec::with_capacity(batch * matrix.width);
        for i in 0..batch {
            let src = ((batch + 3 * i) % 7) * matrix.width;
            rows.extend_from_slice(&input[src..src + matrix.width]);
        }
        let mut out = vec![0.; batch * matrix.height];
        inner
            .execute(
                Program::Single(projection),
                &weights,
                &rows,
                batch,
                &mut out,
            )
            .unwrap();
        let actual_dispatch = inner
            .inkling_router_dispatch(matrix, batch)
            .unwrap()
            .unwrap();
        let expected_kernel = if batch == 1 && inner.inkling_ordered_single.is_some() {
            "inkling_ordered_single"
        } else {
            "matmul_inkling_ordered_router"
        };
        assert_eq!(actual_dispatch.kernel, expected_kernel);
        if batch == 1 {
            if let Some(single) = inner.inkling_ordered_single.take() {
                let fallback = inner.inkling_router_dispatch(matrix, batch).unwrap().unwrap();
                assert_eq!(fallback.kernel, "matmul_inkling_ordered_router");
                let mut reference = vec![0.; matrix.height];
                inner.execute(Program::Single(projection), &weights, &rows, batch, &mut reference).unwrap();
                inner.inkling_ordered_single = Some(single);
                assert_eq!(bytemuck::cast_slice::<f32,u32>(&out), bytemuck::cast_slice::<f32,u32>(&reference));
            }
        }
        for (i, result) in out.chunks_exact(matrix.height).enumerate() {
            let src = ((batch + 3 * i) % 7) * matrix.height;
            assert_eq!(
                bytemuck::cast_slice::<f32, u32>(result),
                bytemuck::cast_slice::<f32, u32>(&expected[src..src + matrix.height]),
                "router projection at batch {batch}, row {i}"
            );
        }
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires Radeon 8060S, Q8 GEMM, matrix prefill and TULEELK_INKLING_Q8_WIDE=1"]
fn wide_inkling_q8_projection_matches_narrow_at_partial_token_tiles() {
    let gpu = VulkanBackend::new().unwrap();
    let mut inner = gpu.lock().unwrap();
    let mut wide = inner.inkling_q8_wide.take();
    assert!(wide.is_some(), "wide cooperative shader unavailable");
    let mut rng = 7651u32;
    let mut next = || {
        rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
        rng
    };
    let blocks = 2304 * 3072 / 32;
    let mut bytes = Vec::with_capacity(blocks * 34);
    for _ in 0..blocks {
        let scale = 0x2000u16 | ((next() as u16) & 0x0fff);
        bytes.extend_from_slice(&scale.to_le_bytes());
        bytes.extend((0..32).map(|_| next() as u8));
    }
    let weights: Arc<dyn WeightSource> = Arc::new(bytes);
    for (width, height) in [(2304, 3072), (3072, 2304)] {
        let matrix = MatrixDescriptor {
            offset: 0,
            kind: 8,
            width,
            height,
        };
        let input: Vec<_> = (0..129 * width)
            .map(|_| (next() >> 8) as f32 / 8_388_608. - 1.)
            .collect();
        let projection = Projection::dense(matrix);
        for batch in [127, 128, 129] {
            let input = &input[..batch * width];
            let mut reference = vec![0.; batch * height];
            inner
                .execute(
                    Program::Single(projection),
                    &weights,
                    input,
                    batch,
                    &mut reference,
                )
                .unwrap();
            assert_eq!(
                inner.dispatch(projection, batch).unwrap().kernel,
                "matmul_inkling_q8_cooperative"
            );
            inner.inkling_q8_wide = wide.take();
            let expected = if batch < 128 {
                "matmul_inkling_q8_cooperative"
            } else {
                "matmul_inkling_q8_wide"
            };
            assert_eq!(inner.dispatch(projection, batch).unwrap().kernel, expected);
            let mut result = vec![0.; batch * height];
            inner
                .execute(
                    Program::Single(projection),
                    &weights,
                    input,
                    batch,
                    &mut result,
                )
                .unwrap();
            wide = inner.inkling_q8_wide.take();
            assert!(
                result
                    .iter()
                    .zip(&reference)
                    .all(|(x, y)| x.to_bits() == y.to_bits()),
                "{width}x{height}, batch {batch}"
            );
        }
    }
}
