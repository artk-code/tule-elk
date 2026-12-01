//! Native GPU providers. Providers never substitute a different backend after an error.
use serde::Serialize;
use std::{io, sync::Arc};
use crate::weight_source::WeightSource;

#[cfg(feature = "gpu-vulkan")]
mod vulkan;
#[cfg(feature = "gpu-vulkan")]
pub use vulkan::VulkanBackend;
#[cfg(feature = "gpu-vulkan")]
pub(crate) use vulkan::inkling_archive::InklingDeviceArchive;
#[cfg(feature = "gpu-vulkan")]
pub(crate) use vulkan::inkling_tail::InklingTail;
#[cfg(feature = "gpu-vulkan")]
pub(crate) use vulkan::{InklingPromptBridge, InklingPromptFeedback, InklingPromptTail};
#[cfg(feature = "gpu-vulkan")]
pub(crate) use vulkan::inkling_handoff::{InklingHandoff, InklingMix, InklingMixWorkspace};
#[cfg(feature = "gpu-vulkan")]
pub(crate) use vulkan::inkling_attention::{InklingAttention, InklingKv, InklingQueryProjections, InklingDeviceKvInput, InklingDeviceKvOutput, InklingPromptAttention};
#[cfg(feature = "gpu-vulkan")]
pub(crate) use vulkan::{DenseLayer, DenseSession, FullFfn, FullLayer, FullOutput, FullSession, MlaCache, MlaLayer, MlaRouter, MlaStep};
#[cfg(feature = "gpu-drivers")]
mod driver;
#[cfg(feature = "gpu-drivers")]
pub use driver::{DriverBackend, DriverKind};

/// An immutable view of one matrix in the model's original encoded byte array.
/// `offset` can identify a single expert or attention head inside a rank-3 tensor.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct MatrixDescriptor {
    pub offset: usize,
    pub kind: u32,
    pub width: usize,
    pub height: usize,
}

impl MatrixDescriptor {
    pub(crate) fn encoded_row_bytes(self) -> io::Result<usize> {
        crate::quant::row_bytes(self.kind, self.width)
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct DeviceInfo {
    pub name: String,
    pub vendor: u32,
    pub device: u32,
    pub driver: String,
    pub driver_info: String,
    pub backend: &'static str,
    pub device_type: String,
    pub max_matrix_bytes: u64,
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct ResidentStats {
    /// Encoded device-cache bytes, excluding per-view alignment.
    pub weight_bytes: u64,
    pub matrices: usize,
    pub uploads: u64,
    pub dispatches: u64,
    /// Synchronous activation readbacks. Several Vulkan dispatches can share one.
    pub readbacks: u64,
    pub evictions: u64,
    /// Optional cap on resident encoded weight bytes. Activations and driver
    /// allocation alignment/metadata are separate from this cache budget.
    pub weight_budget_bytes: Option<u64>,
    /// Encoded weights mapped directly from CPU-writable GPU storage buffers.
    pub host_weight_bytes: u64,
    pub host_weight_budget_bytes: Option<u64>,
    /// Allocated capacity of live Vulkan attention caches.
    pub device_kv_bytes: u64,
    pub memory_target_bytes: Option<u64>,
    pub memory_headroom_bytes: Option<u64>,
    pub mla_steps: u64,
    pub routed_gpu_steps: u64,
    /// Submitted Qwen gate/up and down dispatches using signed cooperative matrices.
    pub qwen_cooperative_expert_dispatches: u64,
    pub resident_decode_steps: u64,
    pub resident_decode_plan_hits: u64,
    pub resident_decode_native_captures: u64,
    pub resident_decode_native_replays: u64,
    pub resident_decode_submissions: u64,
    /// CPU of the inference thread within a profiled single-token graph, including readback handling.
    pub profiled_decode_steps: u64,
    pub decode_graph_thread_cpu_ns: u64,
    /// Completion-to-completion intervals for adjacent tokens of one request on one thread.
    pub decode_token_intervals: u64,
    pub decode_interval_thread_cpu_ns: u64,
    pub qwen_kv_forks: u64,
    pub qwen_shared_kv_rows: u64,
    pub qwen_kv_switches: u64,
    pub qwen_kv_switch_plan_hits: u64,
    pub qwen_kv_host_bytes: u64,
    pub qwen_kv_host_peak_bytes: u64,
    pub qwen_kv_host_limit_bytes: u64,
    pub qwen_kv_host_saves: u64,
    pub qwen_kv_host_restores: u64,
    pub qwen_kv_host_readback_bytes: u64,
    pub qwen_kv_host_upload_bytes: u64,
    pub qwen_kv_host_fallbacks: u64,
    pub qwen_kv_transfer_bytes: u64,
    pub qwen_kv_transfer_submissions: u64,
    pub inkling_prompt_bridge_calls: u64,
    pub inkling_prompt_feedback_expert_calls: u64,
    pub inkling_feedback_attention_bridge_calls: u64,
    pub inkling_feedback_ffn_bridge_calls: u64,
    /// Inkling layer visits consuming device-resident query and gate projections.
    pub inkling_resident_attention_steps: u64,
    pub activation_upload_bytes: u64,
    pub activation_readback_bytes: u64,
    pub compact_logit_readbacks: u64,
    pub compact_logit_overflows: u64,
    /// Whole-model GPU submissions and device-produced tokens reused as input.
    pub full_graph_submissions: u64,
    pub device_token_reuses: u64,
    pub graph_control_upload_bytes: u64,
    /// Device buffers for reusable input, output, readback and parameters.
    pub workspace_bytes: u64,
}

/// Explicit hardware provider, shared by dense and mixture-of-experts handlers.
/// Its first upload retains the exact Arc owner supplied by the model. Clones of
/// that owner are accepted; other owners are rejected even with identical bytes.
pub enum GpuBackend {
    #[cfg(feature = "gpu-vulkan")]
    Vulkan(VulkanBackend),
    #[cfg(feature = "gpu-drivers")]
    Driver(DriverBackend),
}
impl GpuBackend {
    #[cfg(feature = "gpu-vulkan")]
    pub fn new() -> io::Result<Self> {
        Self::new_vulkan(None)
    }
    #[cfg(feature = "gpu-vulkan")]
    pub fn new_vulkan(index: Option<usize>) -> io::Result<Self> {
        Ok(Self::Vulkan(VulkanBackend::with_device(index)?))
    }
    /// Initialize a Vulkan device for a resident dense Llama graph.
    #[cfg(feature = "gpu-vulkan")]
    pub fn new_vulkan_dense(index: Option<usize>) -> io::Result<Self> {
        Ok(Self::Vulkan(VulkanBackend::with_dense_device(index)?))
    }
    #[cfg(feature = "gpu-drivers")]
    pub fn new_cuda(index: usize) -> io::Result<Self> {
        Ok(Self::Driver(DriverBackend::new(DriverKind::Cuda, index)?))
    }
    #[cfg(feature = "gpu-drivers")]
    pub fn new_rocm(index: usize) -> io::Result<Self> {
        Ok(Self::Driver(DriverBackend::new(DriverKind::Rocm, index)?))
    }
    pub fn info(&self) -> &DeviceInfo {
        match self {
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(backend) => backend.info(),
            #[cfg(feature = "gpu-drivers")]
            Self::Driver(backend) => backend.info(),
        }
    }
    pub fn stats(&self) -> io::Result<ResidentStats> {
        match self {
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(backend) => backend.stats(),
            #[cfg(feature = "gpu-drivers")]
            Self::Driver(backend) => backend.stats(),
        }
    }
    pub fn set_weight_budget(&self, bytes: Option<u64>) -> io::Result<()> {
        match self {
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(backend) => backend.set_weight_budget(bytes),
            #[cfg(feature = "gpu-drivers")]
            Self::Driver(backend) => backend.set_weight_budget(bytes),
        }
    }
    pub fn upload(&self, matrix: MatrixDescriptor, weights: &Arc<impl WeightSource + 'static>) -> io::Result<()> {
        match self {
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(backend) => backend.upload(matrix, weights),
            #[cfg(feature = "gpu-drivers")]
            Self::Driver(backend) => backend.upload(matrix, weights),
        }
    }
    /// Finish all startup weight transfers before exposing a prepared model.
    pub(crate) fn preload(
        &self,
        matrices: impl IntoIterator<Item = MatrixDescriptor>,
        weights: &Arc<impl WeightSource + 'static>,
    ) -> io::Result<()> {
        match self {
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(backend) => backend.preload(matrices, weights),
            #[cfg(feature = "gpu-drivers")]
            Self::Driver(backend) => matrices.into_iter().try_for_each(|m| backend.upload(m, weights)),
        }
    }
    pub fn multiply(
        &self,
        matrix: MatrixDescriptor,
        weights: &Arc<impl WeightSource + 'static>,
        inputs: &[f32],
        batch: usize,
        outputs: &mut [f32],
    ) -> io::Result<()> {
        match self {
            #[cfg(feature = "gpu-vulkan")]
            Self::Vulkan(backend) => backend.multiply(matrix, weights, inputs, batch, outputs),
            #[cfg(feature = "gpu-drivers")]
            Self::Driver(backend) => backend.multiply(matrix, weights, inputs, batch, outputs),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gpu_providers_can_be_shared_between_sessions() {
        fn send_sync<T: Send + Sync>() {}
        send_sync::<GpuBackend>();
    }
}

#[cfg(test)]
mod matrix_format_tests {
    use super::*;

    #[test]
    fn iq4_nl_uses_complete_eighteen_byte_blocks() {
        let matrix = MatrixDescriptor { offset: 0, kind: 20, width: 32, height: 1 };
        assert_eq!(matrix.encoded_row_bytes().unwrap(), 18);
        assert!(MatrixDescriptor { width: 31, ..matrix }.encoded_row_bytes().is_err());
    }
}
