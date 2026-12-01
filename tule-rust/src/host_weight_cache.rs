//! Bounded host copies of repeatedly used file-backed matrices. The operating
//! system still owns the page cache. GPU-resident matrices bypass this cache.
use std::{
    collections::HashMap,
    io,
    sync::Arc,
    time::{Duration, Instant},
};

type Range = (usize, usize);
const MIB: usize = 1 << 20;
const AGE_INTERVAL: usize = 4096;
// Bound indexing overhead separately from retained payload bytes.
const MAX_RETAINED_RANGES: usize = 4096;

pub(crate) struct HostWeightCache {
    maximum: usize,
    limit: usize,
    next_probe: Instant,
    used: usize,
    accesses: usize,
    frequency: HashMap<Range, u16>,
    retained: HashMap<Range, Arc<Vec<u8>>>,
}

impl HostWeightCache {
    pub(crate) fn new(maximum: usize) -> Self {
        Self {
            maximum,
            limit: 0,
            next_probe: Instant::now(),
            used: 0,
            accesses: 0,
            frequency: HashMap::new(),
            retained: HashMap::new(),
        }
    }

    #[cfg(test)]
    pub(super) fn with_test_limit(maximum: usize) -> Self {
        let mut cache = Self::new(maximum);
        cache.limit = maximum;
        cache.next_probe += Duration::from_secs(60);
        cache
    }

    pub(crate) fn configured_maximum(auto_enabled: bool) -> io::Result<usize> {
        let automatic = if auto_enabled { 512 * MIB } else { 0 };
        match std::env::var("TULEELK_HOST_WEIGHT_CACHE_MIB") {
            Err(std::env::VarError::NotPresent) => Ok(automatic),
            Ok(value) if value == "auto" => Ok(automatic),
            Ok(value) => value
                .parse::<usize>()
                .ok()
                .and_then(|v| v.checked_mul(MIB))
                .ok_or_else(|| io::Error::other("invalid TULEELK_HOST_WEIGHT_CACHE_MIB")),
            Err(error) => Err(io::Error::other(error)),
        }
    }

    // Cap the *additional* resident CPU allocation against the most constrained
    // host/cgroup domain. Preserve a reserve and leave most headroom for sessions.
    pub(crate) fn refresh(&mut self) {
        if self.maximum == 0 {
            return;
        }
        let now = Instant::now();
        if now < self.next_probe {
            return;
        }
        self.next_probe = now + Duration::from_secs(1);
        #[cfg(target_os = "linux")]
        let headroom = crate::memory_probe::cache_host_memory().and_then(|domains| {
            domains.iter()
                .map(|d| d.available.saturating_sub((d.total / 8).min(1 << 30)))
                .min()
        });
        #[cfg(not(target_os = "linux"))]
        let headroom: Option<u64> = None;
        self.apply_headroom(headroom);
    }

    fn apply_headroom(&mut self, headroom: Option<u64>) {
        self.limit = match headroom {
            Some(0) | None => 0,
            Some(bytes) => {
                let available = usize::try_from(bytes).unwrap_or(usize::MAX);
                self.maximum.min(self.used.saturating_add(available) / 8)
            }
        };
        if self.limit < self.used {
            self.retained.clear();
            self.used = 0;
        }
    }

    pub(crate) fn lookup(&mut self, key: Range) -> Option<Arc<Vec<u8>>> {
        self.refresh();
        if key.1 == 0 || key.1 > self.limit {
            return None;
        }
        self.accesses += 1;
        if self.accesses == AGE_INTERVAL {
            self.frequency.retain(|_, value| {
                *value /= 2;
                *value > 0
            });
            self.accesses = 0;
        }
        let count = self.frequency.entry(key).or_default();
        *count = count.saturating_add(1);
        self.retained.get(&key).cloned()
    }

    // Requiring a second touch avoids retaining a full one-shot prefill scan.
    // Under a cyclic scan pure LRU repeatedly evicts the next token's matrices.
    // Only replace entries when the incoming range has a strictly higher reuse count.
    pub(crate) fn retain(&mut self, key: Range, bytes: &Arc<Vec<u8>>) {
        let hits = self.frequency.get(&key).copied().unwrap_or(0);
        let cost = bytes.capacity();
        if hits < 2 || self.retained.contains_key(&key) || cost > self.limit {
            return;
        }
        let mut needed = cost.saturating_sub(self.limit - self.used);
        if self.retained.len() >= MAX_RETAINED_RANGES {
            needed = needed.max(1);
        }
        if needed > 0 {
            let mut victims: Vec<_> = self.retained.iter().filter_map(|(&range, data)| {
                let prior = self.frequency.get(&range).copied().unwrap_or(0);
                (prior < hits && Arc::strong_count(data) == 1).then_some((prior, range, data.capacity()))
            }).collect();
            victims.sort_unstable();
            let mut freed = 0;
            let mut count = 0;
            for (_, _, size) in &victims {
                freed += size;
                count += 1;
                if freed >= needed {
                    break;
                }
            }
            if freed < needed {
                return;
            }
            for (_, range, _) in &victims[..count] {
                self.retained.remove(range);
            }
            self.used -= freed;
        }
        self.used += cost;
        self.retained.insert(key, bytes.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn second_touch_admission_prefers_hotter_unleased_ranges() {
        let mut cache = HostWeightCache::with_test_limit(4);
        let bytes = Arc::new(vec![0; 4]);
        let a = (0, 4);
        let b = (4, 4);
        cache.lookup(a);
        cache.retain(a, &bytes);
        assert!(cache.retained.is_empty());
        cache.lookup(a);
        cache.retain(a, &bytes);
        for _ in 0..3 {
            cache.lookup(b);
        }
        cache.retain(b, &bytes);
        assert!(cache.retained.contains_key(&a)); // a concurrent reader still holds bytes
        drop(bytes);
        cache.retain(b, &Arc::new(vec![1; 4]));
        assert_eq!(cache.used, 4);
        assert_eq!(cache.lookup(b).unwrap().as_slice(), &[1; 4]);
        cache.apply_headroom(Some(0));
        assert_eq!(cache.used, 0);
        assert!(cache.lookup(b).is_none());
    }
}
