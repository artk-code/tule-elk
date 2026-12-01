//! Admission for GPU-first idle history placement. Transient device headroom is
//! checked before an upload; the cache applies its independent retention limits
//! after ownership moves to the device.
use super::Runtime;
use crate::engine::Model;
#[cfg(any(feature = "gpu-vulkan", test))]
use crate::placement::MemoryProfile;
use serde::Serialize;
#[cfg(feature = "gpu-vulkan")]
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
enum ArchiveMode {
    Host,
    Mixed,
    GpuFirst,
}

#[derive(Serialize)]
pub(super) struct ArchivePlacement {
    mode: ArchiveMode,
    reason: &'static str,
    pub(super) implicit_split_budget: bool,
    #[serde(skip)]
    pub(super) configured: bool,
    #[cfg(feature = "gpu-vulkan")]
    #[serde(skip)]
    uploads: Mutex<()>,
    #[cfg(feature = "gpu-vulkan")]
    probe: Option<Mutex<Admission>>,
}

#[cfg(feature = "gpu-vulkan")]
#[derive(Serialize)]
struct Admission {
    #[serde(skip)]
    memory: super::auto_cache::AutoCache,
    available_device_bytes: u64,
    requested_bytes: u64,
}

impl Default for ArchivePlacement {
    fn default() -> Self {
        Self {
            mode: ArchiveMode::Host,
            reason: "host_backend",
            implicit_split_budget: false,
            configured: false,
            #[cfg(feature = "gpu-vulkan")]
            uploads: Mutex::new(()),
            #[cfg(feature = "gpu-vulkan")]
            probe: None,
        }
    }
}

#[cfg(any(feature = "gpu-vulkan", test))]
fn select(
    profile: Option<MemoryProfile>,
    measured: bool,
    split: bool,
) -> (ArchiveMode, &'static str) {
    match profile {
        Some(MemoryProfile::MaxSystem) => (ArchiveMode::Host, "max_system_profile"),
        Some(MemoryProfile::Balanced) => (ArchiveMode::Mixed, "balanced_profile"),
        Some(MemoryProfile::MaxVram) if measured => (ArchiveMode::GpuFirst, "max_vram_profile"),
        None if split => (ArchiveMode::GpuFirst, "confirmed_large_radeon_carveout"),
        _ => (ArchiveMode::Mixed, "conservative_vulkan_placement"),
    }
}

impl Runtime {
    /// Apply archive placement after model weights, prefill batch and manual
    /// limits are configured. CPU, balanced and max-system keep canonical host pages.
    pub fn configure_inkling_archive_placement(&mut self) {
        if self.archive_placement.implicit_split_budget {
            let cache = self
                .prefix_cache
                .get_mut()
                .unwrap_or_else(|p| p.into_inner());
            cache.auto_cache = None;
            cache.secondary_total_limit = None;
        }
        self.archive_placement = ArchivePlacement {
            configured: true,
            ..Default::default()
        };
        let Model::Inkling(_model) = &self.model else {
            // Resident dense and routed graphs keep canonical KV on the
            // device. Use measured idle capacity on a verified large carveout.
            #[cfg(feature = "gpu-vulkan")]
            if let Some(crate::gpu::GpuBackend::Vulkan(gpu)) = self.gpu.as_deref() {
                let resident = match &self.model {
                    Model::Llama(m) => gpu.has_dense_graph(m.identity()),
                    Model::Glm(m) => m.full_vulkan().is_some(),
                    Model::Inkling(_) => false,
                };
                let cache = self.prefix_cache.get_mut().unwrap_or_else(|p| p.into_inner());
                if resident && cache.secondary_total_limit.is_none() && cache.secondary_host_limit.is_none()
                    && matches!(self.memory_profile, None | Some(MemoryProfile::MaxVram)) {
                    let info = gpu.info();
                    let reserve = self.cache_working_reserve();
                    let mut memory = super::auto_cache::AutoCache::new(
                        Some((info.vendor, info.device)), info.driver.eq_ignore_ascii_case("radv"), reserve);
                    memory.refresh(0, 0);
                    if memory.split_device_budget_bytes.is_some() {
                        self.configure_auto_cache(reserve);
                        self.archive_placement.implicit_split_budget = true;
                    }
                }
            }
            return;
        };
        #[cfg(feature = "gpu-vulkan")]
        if let Some(crate::gpu::GpuBackend::Vulkan(gpu)) = self.gpu.as_deref() {
            let info = gpu.info();
            let reserve = _model.prefix_working_reserve(self.prefill_batch().min(self.context));
            let mut memory = super::auto_cache::AutoCache::new(
                Some((info.vendor, info.device)),
                info.driver.eq_ignore_ascii_case("radv"),
                reserve,
            );
            let available = memory.archive_room();
            let split = memory.split_device_budget_bytes.is_some();
            let (mode, reason) = select(self.memory_profile, memory.measured(), split);
            let cache = self
                .prefix_cache
                .get_mut()
                .unwrap_or_else(|p| p.into_inner());
            let implicit_split_budget = mode == ArchiveMode::GpuFirst
                && split
                && cache.secondary_total_limit.is_none()
                && cache.secondary_host_limit.is_none();
            self.archive_placement = ArchivePlacement {
                mode,
                reason,
                implicit_split_budget,
                configured: true,
                uploads: Mutex::new(()),
                probe: (mode == ArchiveMode::GpuFirst).then(|| {
                    Mutex::new(Admission {
                        memory,
                        available_device_bytes: available,
                        requested_bytes: 0,
                    })
                }),
            };
            if implicit_split_budget {
                self.configure_auto_cache(reserve);
            }
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn with_inkling_archive_gpu<T>(
        &self,
        estimated_bytes: u64,
        upload: impl FnOnce(&crate::gpu::VulkanBackend) -> std::io::Result<Option<T>>,
    ) -> std::io::Result<Option<T>> {
        let Some(crate::gpu::GpuBackend::Vulkan(gpu)) = self.gpu.as_deref() else {
            return Ok(None);
        };
        let Some(probe) = &self.archive_placement.probe else {
            return Ok(None);
        };
        let _transfer = self
            .archive_placement
            .uploads
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        {
            let mut probe = probe.lock().unwrap_or_else(|p| p.into_inner());
            probe.available_device_bytes = probe.memory.archive_room();
            probe.requested_bytes = estimated_bytes;
            if estimated_bytes == 0 || estimated_bytes > probe.available_device_bytes {
                return Ok(None);
            }
        }
        upload(gpu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "gpu-vulkan")]
    #[test]
    #[ignore = "requires a Linux AMD Vulkan device with measured admission headroom"]
    fn archive_uploads_serialize_while_capabilities_remain_available() {
        use std::{
            path::Path,
            sync::{mpsc, Arc},
            thread,
            time::Duration,
        };
        let model = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/native-decoders/inkling2-serving.gguf");
        let mut runtime = Runtime::load(&model, 128, "gate".into()).unwrap();
        runtime.set_gpu(Arc::new(crate::gpu::GpuBackend::new_vulkan(None).unwrap()));
        runtime.model.prepare_gpu().unwrap();
        runtime.memory_profile = Some(MemoryProfile::MaxVram);
        runtime.configure_inkling_archive_placement();
        let denied =
            runtime.with_inkling_archive_gpu::<()>(u64::MAX, |_| panic!("over-budget upload"));
        assert_eq!(denied.unwrap(), None);
        let runtime = &runtime;
        thread::scope(|scope| {
            let (first_tx, first_rx) = mpsc::channel();
            let (release_tx, release_rx) = mpsc::channel();
            let first = scope.spawn(move || {
                runtime.with_inkling_archive_gpu(4096, |_| {
                    first_tx.send(()).unwrap();
                    release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
                    Ok(Some(1))
                })
            });
            first_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            let (attempt_tx, attempt_rx) = mpsc::channel();
            let (second_tx, second_rx) = mpsc::channel();
            let second = scope.spawn(move || {
                attempt_tx.send(()).unwrap();
                runtime.with_inkling_archive_gpu(4096, |_| {
                    second_tx.send(()).unwrap();
                    Ok(Some(2))
                })
            });
            attempt_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            let (cap_tx, cap_rx) = mpsc::channel();
            scope.spawn(move || cap_tx.send(runtime.prefix_cache_details()).unwrap());
            let caps = cap_rx.recv_timeout(Duration::from_secs(2));
            let overlapped = second_rx.recv_timeout(Duration::from_millis(50)).is_ok();
            release_tx.send(()).unwrap();
            assert_eq!(
                caps.unwrap()["archive_placement"]["probe"]["requested_bytes"],
                4096
            );
            assert!(!overlapped);
            assert_eq!(first.join().unwrap().unwrap(), Some(1));
            assert_eq!(second.join().unwrap().unwrap(), Some(2));
        });
    }

    #[test]
    fn archive_policy_keeps_manual_profiles_and_requires_identified_headroom() {
        assert_eq!(select(None, true, true).0, ArchiveMode::GpuFirst);
        assert_eq!(select(None, true, false).0, ArchiveMode::Mixed);
        assert_eq!(
            select(Some(MemoryProfile::MaxVram), true, false).0,
            ArchiveMode::GpuFirst
        );
        assert_eq!(
            select(Some(MemoryProfile::MaxVram), false, false).0,
            ArchiveMode::Mixed
        );
        assert_eq!(
            select(Some(MemoryProfile::MaxSystem), true, true).0,
            ArchiveMode::Host
        );
        assert_eq!(
            select(Some(MemoryProfile::Balanced), true, true).0,
            ArchiveMode::Mixed
        );
    }
}
