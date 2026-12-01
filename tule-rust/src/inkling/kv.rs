//! Shared host KV pages aligned to convolution checkpoints. A fork shares even
//! its last partial page until a branch appends to it.
use half::{f16, slice::HalfFloatSliceExt};
use std::{collections::HashSet, io, ops::{Index, Range}, sync::Arc};

#[derive(Default)]
pub(crate) struct Pages {
    pub(super) pages: Vec<Arc<Vec<f16>>>,
    pub(super) len: usize,
    pub(super) page_size: usize,
}

/// A mapped Vulkan plane, split at the same absolute token boundaries as Pages.
/// Only the first fragment may extend a page already owned by a session.
#[cfg(feature = "gpu-vulkan")]
#[derive(Debug, Default, PartialEq)]
pub(crate) struct PackedPlane {
    start: usize,
    leading: Vec<f16>,
    pages: Vec<Arc<Vec<f16>>>,
}

#[cfg(feature = "gpu-vulkan")]
impl PackedPlane {
    pub(crate) fn from_mapped(src: &[u8], stride: usize, start: usize) -> io::Result<Self> {
        let row_bytes = stride.checked_mul(2).filter(|&n| n > 0)
            .ok_or_else(|| io::Error::other("invalid device KV row width"))?;
        if src.len() % row_bytes != 0 {
            return Err(io::Error::other("incomplete device KV row"));
        }
        let page_bytes = row_bytes.checked_mul(super::session::CHECKPOINT)
            .ok_or_else(|| io::Error::other("KV page size overflow"))?;
        let first_row = start % super::session::CHECKPOINT;
        let leading_bytes = if first_row == 0 { 0 } else {
            src.len().min(page_bytes - first_row * row_bytes)
        };
        let (leading, rest) = src.split_at(leading_bytes);
        fn decode(part: &[u8]) -> io::Result<Vec<f16>> {
            let mut words = Vec::new();
            words.try_reserve_exact(part.len() / 2).map_err(io::Error::other)?;
            #[cfg(target_endian = "little")]
            if let Ok(bits) = bytemuck::try_cast_slice::<u8, u16>(part) {
                use half::slice::HalfBitsSliceExt;
                words.extend_from_slice(bits.reinterpret_cast::<f16>());
                return Ok(words);
            }
            words.extend(part.chunks_exact(2).map(|v| f16::from_le_bytes([v[0], v[1]])));
            Ok(words)
        }
        let mut pages = Vec::new();
        pages.try_reserve_exact(rest.len().div_ceil(page_bytes)).map_err(io::Error::other)?;
        for page in rest.chunks(page_bytes) {
            pages.push(Arc::new(decode(page)?));
        }
        Ok(Self { start, leading: decode(leading)?, pages })
    }

    pub(super) fn len(&self) -> usize {
        self.leading.len() + self.pages.iter().map(|p| p.len()).sum::<usize>()
    }
}

/// All fallible allocations and shape checks precede changes to either KV plane.
#[cfg(feature = "gpu-vulkan")]
pub(super) struct PackedAppend {
    page_size: usize,
    end: usize,
    leading: Vec<f16>,
    shared_tail: Option<Arc<Vec<f16>>>,
    pages: Vec<Arc<Vec<f16>>>,
}

impl Pages {
    pub(super) fn append(&mut self, stride: usize, values: &[f32]) -> io::Result<()> {
        self.append_rows(stride, values.len(), |dst, range| dst.convert_from_f32_slice(&values[range]))
    }

    #[cfg(feature = "gpu-vulkan")]
    pub(super) fn prepare_packed(&mut self, stride: usize, start: usize, incoming: PackedPlane)
        -> io::Result<PackedAppend> {
        let page_size = stride.checked_mul(super::session::CHECKPOINT)
            .filter(|&n| n > 0).ok_or_else(|| io::Error::other("invalid KV page size"))?;
        let words = incoming.len();
        let end = self.len.checked_add(words).ok_or_else(|| io::Error::other("KV length overflow"))?;
        let offset = self.len % page_size;
        let leading_len = if offset == 0 { 0 } else { words.min(page_size - offset) };
        if incoming.start != start || start.checked_mul(stride) != Some(self.len)
            || (self.len != 0 && self.page_size != page_size)
            || incoming.leading.len() != leading_len {
            return Err(io::Error::other("device KV page origin mismatch"));
        }
        self.pages.try_reserve(incoming.pages.len()).map_err(io::Error::other)?;
        let mut shared_tail = None;
        if leading_len > 0 {
            let old = self.pages.last_mut().expect("existing partial KV page");
            let required = offset + leading_len;
            if let Some(unique) = Arc::get_mut(old) {
                if required > unique.capacity() {
                    let capacity = required.max(unique.capacity().saturating_mul(2)).min(page_size);
                    unique.try_reserve_exact(capacity - unique.len()).map_err(io::Error::other)?;
                }
            } else {
                let mut replacement = Vec::new();
                replacement.try_reserve_exact(required).map_err(io::Error::other)?;
                replacement.extend_from_slice(&old[..offset]);
                replacement.extend_from_slice(&incoming.leading);
                shared_tail = Some(Arc::new(replacement));
            }
        }
        Ok(PackedAppend { page_size, end, leading: incoming.leading, shared_tail, pages: incoming.pages })
    }

    #[cfg(feature = "gpu-vulkan")]
    pub(super) fn commit_packed(&mut self, mut prepared: PackedAppend) {
        self.page_size = prepared.page_size;
        if let Some(shared_tail) = prepared.shared_tail {
            *self.pages.last_mut().unwrap() = shared_tail;
        } else if !prepared.leading.is_empty() {
            let tail = Arc::get_mut(self.pages.last_mut().unwrap()).expect("prepared private KV page");
            tail.truncate(self.len % self.page_size);
            tail.extend_from_slice(&prepared.leading);
        }
        self.pages.append(&mut prepared.pages);
        self.len = prepared.end;
    }

    fn append_rows(&mut self, stride: usize, len: usize, copy: impl Fn(&mut [f16], Range<usize>)) -> io::Result<()> {
        self.page_size = stride.checked_mul(super::session::CHECKPOINT)
            .ok_or_else(|| io::Error::other("KV page size overflow"))?;
        let mut pos = 0;
        while pos < len {
            let offset = self.len % self.page_size;
            if offset == 0 {
                self.pages.try_reserve(1).map_err(io::Error::other)?;
                self.pages.push(Arc::new(Vec::new()));
            }
            let entry = self.pages.last_mut().unwrap();
            let count = (len - pos).min(self.page_size - offset);
            if Arc::get_mut(entry).is_none() {
                let mut copy = Vec::new();
                copy.try_reserve_exact(offset + count).map_err(io::Error::other)?;
                copy.extend_from_slice(&entry[..offset]);
                *entry = Arc::new(copy);
            }
            let page = Arc::get_mut(entry).unwrap();
            page.truncate(offset);
            let required = offset + count;
            if required > page.capacity() {
                let capacity = required.max(page.capacity().saturating_mul(2)).min(self.page_size);
                page.try_reserve_exact(capacity - offset).map_err(io::Error::other)?;
            }
            page.resize(required, f16::ZERO);
            copy(&mut page[offset..], pos..pos + count);
            self.len += count;
            pos += count;
        }
        Ok(())
    }

    fn page_count(&self, len: usize) -> usize {
        assert!(len <= self.len);
        len.div_ceil(self.page_size.max(1))
    }

    pub(super) fn prefix(&self, len: usize) -> Self {
        Self { pages: self.pages[..self.page_count(len)].to_vec(), len, page_size: self.page_size }
    }

    pub(super) fn truncate(&mut self, len: usize) {
        self.pages.truncate(self.page_count(len));
        self.len = len;
    }

    pub(super) fn bytes(&self, seen: &mut HashSet<usize>) -> usize {
        self.pages.iter().filter(|page| seen.insert(Arc::as_ptr(page) as usize))
            .map(|page| page.capacity() * size_of::<f16>()).sum::<usize>()
            + self.pages.capacity() * size_of::<Arc<Vec<f16>>>()
    }
}

#[derive(Clone, Copy)]
pub(crate) enum View<'a> {
    Paged(&'a Pages),
    #[cfg(test)]
    Slice(&'a [f16]),
}

impl View<'_> {
    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn len(self) -> usize {
        match self {
            Self::Paged(p) => p.len,
            #[cfg(test)]
            Self::Slice(s) => s.len(),
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn contiguous(self, offset: usize) -> usize {
        match self {
            Self::Paged(p) => (p.page_size - offset % p.page_size).min(p.len - offset),
            #[cfg(test)]
            Self::Slice(s) => s.len() - offset,
        }
    }
}

impl Index<Range<usize>> for View<'_> {
    type Output = [f16];
    fn index(&self, r: Range<usize>) -> &[f16] {
        match self {
            Self::Paged(p) => {
                assert!(r.end <= p.len);
                let offset = r.start % p.page_size;
                &p.pages[r.start / p.page_size][offset..offset + r.len()]
            }
            #[cfg(test)]
            Self::Slice(s) => &s[r],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "gpu-vulkan")]
    #[test]
    fn packed_half_rows_preserve_bits_across_a_shared_page_boundary() {
        let mut original = Pages::default();
        original.append(1, &vec![1.; super::super::session::CHECKPOINT]).unwrap();
        let mut fork = original.prefix(super::super::session::CHECKPOINT - 1);
        // A signed zero and a noncanonical NaN retain their device bit patterns.
        let rows = PackedPlane::from_mapped(&[0x00, 0x80, 0x55, 0x7e], 1, 127).unwrap();
        let update = fork.prepare_packed(1, 127, rows).unwrap();
        fork.commit_packed(update);
        assert_eq!(View::Paged(&fork)[127..128][0].to_bits(), 0x8000);
        assert_eq!(View::Paged(&fork)[128..129][0].to_bits(), 0x7e55);
        assert_eq!(View::Paged(&original)[127..128], [f16::ONE]);
    }

    #[cfg(feature = "gpu-vulkan")]
    #[test]
    fn mapped_pages_adopt_storage_and_splice_after_a_partial_rewind() {
        let stride = 3;
        let mut source = Pages::default();
        source.append(stride, &vec![1.0; 140 * stride]).unwrap();
        let reference = source.prefix(140 * stride);
        source.truncate(126 * stride);
        let bits: Vec<u16> = (0..(2 + 128 + 5) * stride).map(|i| [0x8000, 0x7e55, 0x3220][i % 3]).collect();
        let bytes: Vec<_> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let batch = PackedPlane::from_mapped(&bytes, stride, 126).unwrap();
        assert_eq!(batch.leading.len(), 2 * stride);
        let adopted: Vec<_> = batch.pages.iter().map(Arc::as_ptr).collect();
        let prepared = source.prepare_packed(stride, 126, batch).unwrap();
        source.commit_packed(prepared);
        assert_eq!(source.pages[1..].iter().map(Arc::as_ptr).collect::<Vec<_>>(), adopted);
        assert_eq!(View::Paged(&reference)[126 * stride..127 * stride], [f16::ONE; 3]);
        for (i, &word) in bits.iter().enumerate() {
            let at = 126 * stride + i;
            assert_eq!(View::Paged(&source)[at..at + 1][0].to_bits(), word);
        }
        let branch = source.prefix(258 * stride);
        assert!(Arc::ptr_eq(&branch.pages[1], &source.pages[1]));
    }

    #[cfg(feature = "gpu-vulkan")]
    #[test]
    fn invalid_mapped_append_leaves_shared_history_intact() {
        let mut source = Pages::default();
        source.append(2, &[1.; 20]).unwrap();
        let fork = source.prefix(20);
        let malformed = PackedPlane::from_mapped(&[0; 128 * 4], 2, 0).unwrap();
        assert!(source.prepare_packed(2, 10, malformed).is_err());
        let wrong_start = PackedPlane::from_mapped(&[0; 4], 2, 9).unwrap();
        assert!(source.prepare_packed(2, 10, wrong_start).is_err());
        let wrong_destination = PackedPlane::from_mapped(&[0; 4], 2, 9).unwrap();
        assert!(source.prepare_packed(2, 9, wrong_destination).is_err());
        assert!(PackedPlane::from_mapped(&[0; 3], 2, 10).is_err());
        assert!(PackedPlane::from_mapped(&[], usize::MAX, 0).is_err());
        assert!(PackedPlane::from_mapped(&[], 0, 0).is_err());
        assert_eq!(source.len, 20);
        assert!(Arc::ptr_eq(&source.pages[0], &fork.pages[0]));
        assert_eq!(View::Paged(&source)[0..20], [f16::ONE; 20]);
    }

    #[test]
    fn forks_copy_only_the_page_they_overwrite() {
        let mut source = Pages::default();
        source.append(2, &vec![1.; 700]).unwrap();
        let mut fork = source.prefix(400);
        assert!(Arc::ptr_eq(&source.pages[0], &fork.pages[0]));
        assert!(Arc::ptr_eq(&source.pages[1], &fork.pages[1]));
        let mut seen = HashSet::new();
        source.bytes(&mut seen);
        assert_eq!(fork.bytes(&mut seen), fork.pages.capacity() * size_of::<Arc<Vec<f16>>>());
        fork.append(2, &[2.; 16]).unwrap();
        assert!(Arc::ptr_eq(&source.pages[0], &fork.pages[0]));
        assert!(!Arc::ptr_eq(&source.pages[1], &fork.pages[1]));
        assert!(View::Paged(&source)[400..416].iter().all(|v| *v == f16::ONE));
        assert!(View::Paged(&fork)[400..416].iter().all(|v| v.to_f32() == 2.));
        source.truncate(256);
        source.append(2, &[3.; 2]).unwrap();
        assert_eq!(View::Paged(&fork)[256..258], [f16::ONE; 2]);
    }
}
