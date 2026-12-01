//! Linux host, cgroup-v2 and uniquely identified AMD DRM memory counters.
use serde::Serialize;
use std::{
    fs,
    path::{Component, Path, PathBuf},
};

#[derive(Clone, Debug, Serialize)]
pub struct MemoryDomain {
    pub source: String,
    pub total: u64,
    pub available: u64,
    pub used: u64,
}

pub fn matching_amd_card(vendor: u32, device: u32) -> Option<PathBuf> {
    if vendor != 0x1002 {
        return None;
    }
    let hex = |path| {
        let value = fs::read_to_string(path).ok()?;
        u32::from_str_radix(value.trim().strip_prefix("0x")?, 16).ok()
    };
    let mut matches = fs::read_dir("/sys/class/drm")
        .ok()?
        .filter_map(Result::ok)
        .filter(|entry| {
            entry
                .file_name()
                .to_str()
                .and_then(|n| n.strip_prefix("card"))
                .is_some_and(|s| !s.is_empty() && s.bytes().all(|c| c.is_ascii_digit()))
        })
        .map(|e| e.path().join("device"))
        .filter(|p| hex(p.join("vendor")) == Some(vendor) && hex(p.join("device")) == Some(device));
    let first = matches.next()?;
    matches.next().is_none().then_some(first)
}

pub fn drm_memory(path: &Path, arena: &str) -> Option<MemoryDomain> {
    let read = |kind| {
        fs::read_to_string(path.join(format!("mem_info_{arena}_{kind}")))
            .ok()?
            .trim()
            .parse::<u64>()
            .ok()
    };
    let total = read("total")?;
    let used = read("used")?;
    (total > 0).then_some(MemoryDomain {
        source: format!("{}/{arena}", path.display()),
        total,
        available: total.saturating_sub(used),
        used,
    })
}

pub(crate) fn cache_host_memory() -> Option<Vec<MemoryDomain>> {
    // A subtree bind mount hides ancestor limits. Fail closed when the standard
    // path is ambiguous, shadowed, or does not expose a v2 hierarchy root.
    let mounts = fs::read_to_string("/proc/self/mountinfo").ok()?;
    if !full_cgroup_mount(&mounts) {
        return None;
    }
    host_memory()
}

fn full_cgroup_mount(mounts: &str) -> bool {
    let mut found = mounts.lines().filter_map(|line| {
        let (before, after) = line.split_once(" - ")?;
        let mut mount = before.split_ascii_whitespace().skip(3);
        let root = mount.next()?;
        (mount.next()? == "/sys/fs/cgroup")
            .then_some(root == "/" && after.split_ascii_whitespace().next() == Some("cgroup2"))
    });
    found.next() == Some(true) && found.next().is_none()
}

pub fn host_memory() -> Option<Vec<MemoryDomain>> {
    let meminfo = fs::read_to_string("/proc/meminfo").ok()?;
    let membership = fs::read_to_string("/proc/self/cgroup").ok()?;
    host_domains(&meminfo, &membership, Path::new("/sys/fs/cgroup"))
}

fn host_domains(meminfo: &str, membership: &str, root: &Path) -> Option<Vec<MemoryDomain>> {
    let kib = |field| {
        let mut words = meminfo
            .lines()
            .find_map(|l| l.strip_prefix(field))?
            .split_ascii_whitespace();
        let kib = words.next()?.parse::<u64>().ok()?;
        (words.next()? == "kB")
            .then(|| kib.checked_mul(1024))
            .flatten()
    };
    let total = kib("MemTotal:")?;
    let available = kib("MemAvailable:")?.min(total);
    let mut domains = vec![MemoryDomain {
        source: "system".into(),
        total,
        available,
        used: total - available,
    }];
    if membership.lines().any(|l| {
        l.split(':')
            .nth(1)
            .is_some_and(|s| s.split(',').any(|s| s == "memory"))
    }) {
        return None;
    }
    let group = Path::new(membership.lines().find_map(|l| l.strip_prefix("0::/"))?);
    if !group
        .components()
        .all(|part| matches!(part, Component::Normal(_)))
    {
        return None;
    }
    let directory = root.join(group);
    if !directory.is_dir() {
        return None;
    }
    for (depth, parent) in directory
        .ancestors()
        .take_while(|p| p.starts_with(root))
        .enumerate()
    {
        for key in ["memory.max", "memory.high"] {
            match fs::read_to_string(parent.join(key)) {
                Ok(limit) if limit.trim() == "max" => (),
                Ok(limit) => {
                    let total = limit.trim().parse::<u64>().ok()?;
                    let used = fs::read_to_string(parent.join("memory.current"))
                        .ok()?
                        .trim()
                        .parse::<u64>()
                        .ok()?;
                    domains.push(MemoryDomain {
                        source: format!("cgroup[ancestor={depth}]/{key}"),
                        total,
                        available: total.saturating_sub(used),
                        used,
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                Err(_) => return None,
            }
        }
    }
    Some(domains)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incomplete_or_ambiguous_mount_cannot_authorize_host_wide_headroom() {
        let full = "48 46 0:30 / /sys/fs/cgroup ro - cgroup2 cgroup2 ro";
        let subtree = full.replace(" / ", " /user.slice ");
        assert!(full_cgroup_mount(full));
        assert!(!full_cgroup_mount(&subtree));
        assert!(!full_cgroup_mount(&full.replace("cgroup2", "tmpfs")));
        assert!(!full_cgroup_mount(&format!("{full}\n{subtree}")));
    }

    #[test]
    fn enclosing_cgroup_keeps_raw_current_above_high() {
        let root = std::env::temp_dir().join(format!("tuleelk-memory-{}", uuid::Uuid::new_v4()));
        let child = root.join("parent/child");
        fs::create_dir_all(&child).unwrap();
        fs::write(root.join("parent/memory.high"), "100").unwrap();
        fs::write(root.join("parent/memory.current"), "120").unwrap();
        fs::write(child.join("memory.max"), "max").unwrap();
        let meminfo = "MemTotal: 1024 kB\nMemAvailable: 900 kB\n";
        let found = host_domains(meminfo, "0::/parent/child", &root).unwrap();
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].used, 124 * 1024);
        assert_eq!(
            (found[1].total, found[1].used, found[1].available),
            (100, 120, 0)
        );
        assert!(host_domains(meminfo, "0::/../escape", &root).is_none());
        assert!(host_domains(meminfo, "1:memory:/legacy", &root).is_none());
        fs::remove_dir_all(root).unwrap();
    }
}
