//! Projection scheduling for independent Inkling matrices with distinct or shared input views.
use super::super::{Matrix, Model};
use std::io;

pub(super) fn group_size(model: &Model, active: usize) -> usize {
    #[cfg(feature = "gpu-vulkan")]
    if vulkan(model).is_some() {
        return active.max(1);
    }
    let _ = (model, active);
    1
}

pub(super) fn project<I: AsRef<[f32]>>(
    model: &Model,
    jobs: &[(Matrix, I)],
) -> io::Result<Vec<Vec<f32>>> {
    #[cfg(feature = "gpu-vulkan")]
    if jobs.len() > 1 {
        if let Some(device) = vulkan(model) {
            let requests: Vec<_> = jobs
                .iter()
                .map(|(m, data)| (m.descriptor(), data.as_ref()))
                .collect();
            let mut rows = jobs
                .iter()
                .map(|(m, data)| super::zeros(super::product(data.as_ref().len() / m.w, m.h)?))
                .collect::<io::Result<Vec<_>>>()?;
            let mut slices = rows.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>();
            device.multiply_groups(&requests, &model.weights, &mut slices)?;
            return Ok(rows);
        }
    }
    jobs.iter()
        .map(|(matrix, data)| matrix.project(model, data.as_ref()))
        .collect()
}

#[cfg(feature = "gpu-vulkan")]
pub(super) fn vulkan(model: &Model) -> Option<&crate::gpu::VulkanBackend> {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !ENABLED
        .get_or_init(|| std::env::var_os("TULEELK_INKLING_GROUPED_PROJECTIONS").is_none_or(|value| value != "0"))
    {
        return None;
    }
    match model.gpu.as_deref()? {
        crate::gpu::GpuBackend::Vulkan(device) => Some(device),
        #[cfg(feature = "gpu-drivers")]
        crate::gpu::GpuBackend::Driver(_) => None,
    }
}
