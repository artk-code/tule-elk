//! Recompute the idle secondary allowance at return boundaries. The primary,
//! in-flight sessions, weights and external users already reduce measured free bytes.
use serde::Serialize;
use std::path::PathBuf;

const TARGET_PERCENT: u8 = 85;
#[cfg(target_os = "linux")]
use crate::memory_probe::{cache_host_memory, drm_memory, matching_amd_card, MemoryDomain};

#[derive(Debug, Serialize)]
pub(super) struct AutoCache {
    target_percent: u8,
    working_reserve_bytes: u64,
    device_required: bool,
    #[serde(skip)]
    radv_1586: bool,
    pool_policy: &'static str,
    pub(super) split_host_budget_bytes: Option<u64>,
    pub(super) split_device_budget_bytes: Option<u64>,
    #[serde(skip)]
    card: Option<PathBuf>,
    #[cfg(target_os = "linux")]
    host: Vec<MemoryDomain>,
    #[cfg(target_os = "linux")]
    device: Option<MemoryDomain>,
    secondary_host_credit_bytes: u64,
    secondary_device_credit_bytes: u64,
    computed_budget_bytes: u64,
    status: &'static str,
}

impl AutoCache {
    pub(super) fn new(device: Option<(u32, u32)>, radv: bool, reserve: u64) -> Self {
        #[cfg(target_os = "linux")]
        let card = device.and_then(|(vendor, id)| matching_amd_card(vendor, id));
        #[cfg(not(target_os = "linux"))]
        let card = None;
        Self {
            target_percent: TARGET_PERCENT,
            working_reserve_bytes: reserve,
            device_required: device.is_some(),
            radv_1586: radv && device == Some((0x1002, 0x1586)),
            pool_policy: "conservative_combined",
            split_host_budget_bytes: None,
            split_device_budget_bytes: None,
            card,
            secondary_host_credit_bytes: 0,
            secondary_device_credit_bytes: 0,
            #[cfg(target_os = "linux")]
            host: vec![],
            #[cfg(target_os = "linux")]
            device: None,
            computed_budget_bytes: 0,
            status: "unsampled",
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    pub(super) fn archive_room(&mut self) -> u64 {
        let combined = self.refresh(0, 0);
        self.split_device_budget_bytes.unwrap_or(combined)
    }

    #[cfg(feature = "gpu-vulkan")]
    pub(super) fn measured(&self) -> bool {
        self.status == "measured"
    }

    pub(super) fn refresh(&mut self, host_credit: u64, device_credit: u64) -> u64 {
        self.secondary_host_credit_bytes = host_credit;
        self.secondary_device_credit_bytes = device_credit;
        self.computed_budget_bytes = 0;
        self.status = "telemetry_unavailable";
        self.pool_policy = "conservative_combined";
        self.split_host_budget_bytes = None;
        self.split_device_budget_bytes = None;
        #[cfg(target_os = "linux")]
        {
            self.host = cache_host_memory().unwrap_or_default();
            self.device = self.card.as_deref().and_then(|p| drm_memory(p, "vram"));
            let headroom = |m: &MemoryDomain, credit| {
                allowance(m.total, m.used, credit, self.working_reserve_bytes)
            };
            if let Some(host) = self.host.iter().map(|m| headroom(m, host_credit)).min() {
                let budget = if self.device_required {
                    self.device.as_ref().map(|m| {
                        let device = headroom(m, device_credit);
                        // On this RADV APU the firmware carveout is larger than
                        // all RAM Linux can address. Cgroup totals cannot prove this.
                        if split_carveout(self.radv_1586, self.host[0].total, m.total) {
                            self.pool_policy = "separate_host_and_vram";
                            self.split_host_budget_bytes = Some(host);
                            self.split_device_budget_bytes = Some(device);
                            host.saturating_add(device)
                        } else {
                            host.min(device)
                        }
                    })
                } else {
                    Some(host)
                };
                if let Some(bytes) = budget {
                    self.computed_budget_bytes = bytes;
                    self.status = "measured";
                }
            }
        }
        self.computed_budget_bytes
    }
}

#[cfg(any(target_os = "linux", test))]
fn split_carveout(radv_1586: bool, system_total: u64, vram_total: u64) -> bool {
    radv_1586 && system_total > 0 && vram_total > system_total
}

#[cfg(any(target_os = "linux", test))]
fn allowance(total: u64, used: u64, credited: u64, working: u64) -> u64 {
    let reserve = (u128::from(total) * u128::from(100 - TARGET_PERCENT)).div_ceil(100) as u64;
    total
        .saturating_sub(reserve)
        .saturating_sub(working)
        .saturating_sub(used.saturating_sub(credited))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn missing_selected_device_telemetry_disables_secondary_allowance() {
        let mut policy = AutoCache::new(Some((0, 0)), false, 0);
        assert_eq!(policy.refresh(u64::MAX, u64::MAX), 0);
        assert_eq!(policy.status, "telemetry_unavailable");
    }

    #[test]
    fn split_carveout_requires_verified_device_and_physical_system_total() {
        assert!(split_carveout(true, 31, 96));
        assert!(!split_carveout(true, 96, 96));
        assert!(!split_carveout(true, 128, 96));
        assert!(!split_carveout(false, 31, 96));
        assert!(!split_carveout(true, 0, 96));
    }

    #[test]
    fn capacity_counts_live_charges_once_and_withholds_fifteen_percent() {
        assert_eq!(allowance(100, 20, 0, 10), 55);
        assert_eq!(allowance(100, 40, 20, 10), 55);
        assert_eq!(allowance(100, 95, 8, 10), 0);
        assert_eq!(allowance(100, 120, 40, 0), 5);
        assert_eq!(allowance(100, 95, 40, 10), 20);
        assert_eq!(allowance(101, 0, 0, 0), 85);
        assert_eq!(allowance(100, 10, u64::MAX, 10), 75);
    }
}
