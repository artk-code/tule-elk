//! Plan immutable placements before any weights are uploaded. Descriptors can
//! recur for tied matrices. The caller lists expert banks first so those banks
//! can stay bound throughout inference even when part of the model lives in GTT.
use super::{Inner, MatrixDescriptor};
use std::{collections::HashSet, io};

pub(super) fn plan(
    matrices: impl IntoIterator<Item = MatrixDescriptor>,
    device_cap: u64,
    host_cap: u64,
) -> io::Result<Option<HashSet<MatrixDescriptor>>> {
    let mut unique = HashSet::new();
    let mut sizes = Vec::new();
    for m in matrices {
        if unique.insert(m) {
            sizes.push((m, Inner::encoded_bytes([&m])?));
        }
    }
    let needed = Inner::encoded_bytes(unique.iter())?.saturating_sub(device_cap);
    let mut mapped = HashSet::new();
    if needed > host_cap {
        return Ok(None);
    }
    let mut bytes = 0;
    for &(matrix, size) in &sizes {
        if bytes >= needed { break; }
        if size <= host_cap - bytes {
            mapped.insert(matrix);
            bytes += size;
        }
    }
    if bytes >= needed { return Ok(Some(mapped)); }

    // Repair a stranded greedy placement by solving the whole-matrix subset
    // sum in units of the GGUF matrices' common byte alignment. Bound the
    // startup cost even for custom dense layouts with many coprime widths.
    sizes.retain(|(_, size)| *size > 0 && *size <= host_cap);
    let Some(unit) = sizes.iter().map(|(_, size)| *size).reduce(gcd) else { return Ok(None); };
    let limit = host_cap / unit;
    let target = needed.div_ceil(unit);
    if target > limit || limit > (1 << 20) || limit.saturating_mul(sizes.len() as u64) > 64 << 20 {
        return Ok(None);
    }
    let limit = limit as usize;
    let mut previous = vec![usize::MAX; limit + 1];
    previous[0] = sizes.len();
    for (index, (_, bytes)) in sizes.iter().enumerate() {
        let step = (bytes / unit) as usize;
        for sum in (step..=limit).rev() {
            if previous[sum] != usize::MAX || previous[sum - step] == usize::MAX { continue; }
            previous[sum] = index;
            if sum >= target as usize {
                mapped.clear();
                let mut remaining = sum;
                while remaining > 0 {
                    let (matrix, size) = sizes[previous[remaining]];
                    mapped.insert(matrix);
                    remaining -= (size / unit) as usize;
                }
                return Ok(Some(mapped));
            }
        }
    }
    Ok(None)
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 { (a, b) = (b, a % b); }
    a
}

#[cfg(test)]
mod tests {
    use super::*;
    fn matrix(offset: usize, width: usize) -> MatrixDescriptor {
        MatrixDescriptor { offset, width, height: 1, kind: 0 }
    }
    #[test]
    fn exact_fit_deduplicates_tied_weights_and_preserves_heap_limits() {
        let a = matrix(0, 8);
        let b = matrix(32, 2);
        let c = matrix(40, 2);
        let inventory = [a, b, c, a];
        assert!(plan(inventory, 48, 0).unwrap().unwrap().is_empty());
        assert_eq!(plan(inventory, 16, 32).unwrap().unwrap(), HashSet::from([a]));
        assert_eq!(plan(inventory, 32, 16).unwrap().unwrap(), HashSet::from([b, c]));
        assert!(plan(inventory, 16, 31).unwrap().is_none());
        let awkward = [matrix(0, 8), matrix(32, 6), matrix(56, 4)];
        // Mapping the first bank would leave two floats of unusable host room.
        assert_eq!(plan(awkward, 32, 40).unwrap().unwrap(), HashSet::from([awkward[1], awkward[2]]));
    }
}
