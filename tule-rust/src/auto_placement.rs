use std::io;
use tule_rust::{engine::Model, gpu::DeviceInfo};

struct Budget {
    device_bytes: u64,
    host_expert_bytes: Option<u64>,
}

pub(super) fn preset_limits(gpu: &tule_rust::gpu::VulkanBackend) -> io::Result<(u64, u64)> {
    let (device, host) = gpu.weight_heap_limits()?;
    let native = detect(gpu.info());
    let device = native.as_ref().map_or(device, |b| device.min(b.device_bytes));
    #[cfg(target_os = "linux")]
    let host = host_available_bytes().map_or(host, |available| host.min(available));
    let host = host.saturating_sub((host / 8).min(2 << 30));
    Ok((device, native.and_then(|b| b.host_expert_bytes).map_or(host, |limit| host.min(limit))))
}

pub(super) fn configure(model: &mut Model, context: usize) -> io::Result<bool> {
    let Model::Glm(model) = model else {
        return Ok(false);
    };
    let Some(gpu) = model.batched_vulkan() else {
        return Ok(false);
    };
    let Some(budget) = detect(gpu.info()) else {
        return Ok(false);
    };
    let host_budget =
        if budget.host_expert_bytes.is_some() && model.supports_vulkan_shared_weights()? {
            budget.host_expert_bytes
        } else {
            None
        };

    model.set_vulkan_memory_target(budget.device_bytes)?;
    match model.set_vulkan_full_with_shared(context, host_budget) {
        Ok(()) => {
            let stats = model.full_vulkan().expect("prepared Vulkan graph").stats()?;
            eprintln!(
                "Automatic Vulkan selected a resident GLM graph with {} MiB of VRAM weights and {} MiB of shared expert weights",
                stats.weight_bytes.div_ceil(1 << 20),
                stats.host_weight_bytes.div_ceil(1 << 20),
            );
        }
        Err(error) => {
            // Full preparation is transactional. Keep the measured device cap
            // and populate the projection cache on demand.
            let mode = if model.set_vulkan_fused().is_ok() {
                "fused"
            } else {
                "batched"
            };
            eprintln!(
                "Automatic Vulkan selected budgeted {mode} GLM after resident preparation failed ({error})"
            );
        }
    }
    Ok(true)
}

#[cfg(not(target_os = "linux"))]
fn detect(_device: &DeviceInfo) -> Option<Budget> {
    None
}

#[cfg(target_os = "linux")]
fn detect(device: &DeviceInfo) -> Option<Budget> {
    use tule_rust::memory_probe::{drm_memory, matching_amd_card};
    let path = matching_amd_card(device.vendor, device.device)?;
    let device_bytes = drm_memory(&path, "vram")?.available;
    let host_expert_bytes = (device.device_type == "IntegratedGpu")
        .then(|| {
            let shared = drm_memory(&path, "gtt")?.available.min(host_available_bytes()?);
            // Preserve working room for model staging and the host process.
            Some(shared.saturating_sub(2 << 30))
        })
        .flatten()
        .filter(|&bytes| bytes != 0);
    Some(Budget {
        device_bytes,
        host_expert_bytes,
    })
}

#[cfg(target_os = "linux")]
fn host_available_bytes() -> Option<u64> {
    tule_rust::memory_probe::host_memory()?.iter().map(|m| m.available).min()
}
