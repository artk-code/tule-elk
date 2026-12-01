//! Layout for projection inputs, KV mirror writes, and the canonical host cache.
use super::{DIM, Inner, MatrixDescriptor, Storage, invalid};
use std::{collections::VecDeque, io, ops::Range, sync::Arc};
use wgpu::{Buffer, CommandEncoder};

pub(crate) struct InklingDeviceKvInput<'a> {
    pub matrices: [MatrixDescriptor; 2],
    pub dynamic: Option<[MatrixDescriptor; 2]>,
    pub sources: [&'a [f32]; 2],
    pub weights: [&'a [f32]; 2],
    pub history: [&'a VecDeque<Arc<[f32]>>; 2],
    pub limit: f32,
    pub epsilon: f32,
    pub tails: &'a [Range<usize>],
}

#[derive(Default)]
pub(crate) struct InklingDeviceKvOutput {
    pub prior_expert: Vec<f32>,
    pub packed: [crate::inkling::kv::PackedPlane; 2],
    pub raw_tails: [Vec<f32>; 2],
}

#[derive(Clone)]
pub(super) struct KvLayout {
    // Both packed planes and selected raw convolution rows share the output readback.
    pub plane_bytes: u64,
    pub tail_bytes: u64,
    pub row_bytes: u64,
    start: usize,
}
impl KvLayout {
    pub fn new(input: &InklingDeviceKvInput<'_>, heads: usize, batch: usize, start: usize) -> io::Result<Self> {
        let mut last = 0;
        let mut tail_rows = 0;
        for range in input.tails {
            if range.start < last || range.start > range.end || range.end > batch {
                return Err(invalid("invalid Inkling convolution checkpoint rows"));
            }
            last = range.end;
            tail_rows += range.len();
        }
        let overflow = || invalid("invalid Inkling KV checkpoint size");
        let row_bytes = heads.checked_mul(DIM * 2).filter(|&n| n > 0).ok_or_else(overflow)?;
        let plane_bytes = row_bytes.checked_mul(batch).ok_or_else(overflow)?;
        let tail_bytes = row_bytes.checked_mul(tail_rows).and_then(|n| n.checked_mul(2)).ok_or_else(overflow)?;
        plane_bytes.checked_add(tail_bytes).and_then(|n| n.checked_mul(2)).ok_or_else(overflow)?;
        Ok(Self { row_bytes: row_bytes as u64, start, plane_bytes: plane_bytes as u64, tail_bytes: tail_bytes as u64 })
    }

    pub fn extra_bytes(&self) -> u64 {
        2 * (self.plane_bytes + self.tail_bytes)
    }

    pub fn stage(
        &self,
        encoder: &mut CommandEncoder,
        kv: &Storage,
        start: usize,
        batch: usize,
        packed: &Buffer,
        projected: &Buffer,
        raw: [u64; 2],
        tails: &[Range<usize>],
        readback: &Buffer,
        output_bytes: u64,
    ) {
        encoder.copy_buffer_to_buffer(packed, 0, readback, output_bytes, 2 * self.plane_bytes);
        for (lane, destination) in [&kv.keys, &kv.values].into_iter().enumerate() {
            let mut pos = 0;
            while pos < batch {
                let at = (start + pos) % kv.capacity;
                let count = (batch - pos).min(kv.capacity - at);
                encoder.copy_buffer_to_buffer(
                    packed,
                    lane as u64 * self.plane_bytes + pos as u64 * self.row_bytes,
                    destination,
                    at as u64 * self.row_bytes,
                    count as u64 * self.row_bytes,
                );
                pos += count;
            }
            let mut dst = output_bytes + 2 * self.plane_bytes + lane as u64 * self.tail_bytes;
            for range in tails.iter().filter(|r| !r.is_empty()) {
                let bytes = range.len() as u64 * self.row_bytes * 2;
                encoder.copy_buffer_to_buffer(
                    projected,
                    raw[lane] + range.start as u64 * self.row_bytes * 2,
                    readback,
                    dst,
                    bytes,
                );
                dst += bytes;
            }
        }
    }

    pub fn unpack(
        &self,
        mapped: &[u8],
        out: &mut [f32],
        host: &mut InklingDeviceKvOutput,
    ) -> io::Result<()> {
        let bytes = std::mem::size_of_val(out);
        if mapped.len() != bytes + self.extra_bytes() as usize + 4 * host.prior_expert.len() {
            return Err(invalid("invalid packed attention readback size"));
        }
        let (output, mut remaining) = mapped.split_at(bytes);
        for (dst, src) in out.iter_mut().zip(output.chunks_exact(4)) {
            *dst = f32::from_le_bytes(src.try_into().unwrap());
        }
        for plane in &mut host.packed {
            let (src, rest) = remaining.split_at(self.plane_bytes as usize);
            *plane = crate::inkling::kv::PackedPlane::from_mapped(src, self.row_bytes as usize / 2, self.start)?;
            remaining = rest;
        }
        for tail in &mut host.raw_tails {
            let (src, rest) = remaining.split_at(self.tail_bytes as usize);
            tail.clear();
            tail.extend(
                src.chunks_exact(4)
                    .map(|v| f32::from_le_bytes(v.try_into().unwrap())),
            );
            remaining = rest;
        }
        for (dest, word) in host.prior_expert.iter_mut().zip(remaining.chunks_exact(4)) {
            *dest = f32::from_le_bytes(word.try_into().unwrap());
        }
        Ok(())
    }
}

pub(super) struct ProjectionPlan<'a> {
    pub input_bytes: u64,
    pub ranges: [Range<u64>; 8],
    pub source_ranges: Vec<(&'a [f32], Range<u64>)>,
    pub source_bytes: u64,
    pub jobs: Vec<(MatrixDescriptor, usize)>,
    pub kv_layout: Option<KvLayout>,
}

impl<'a> ProjectionPlan<'a> {
    pub(super) fn new(
        inner: &Inner,
        batch: usize,
        start: usize,
        heads: usize,
        kv_heads: usize,
        query: Option<&super::InklingQueryProjections<'a>>,
        device_kv: Option<&InklingDeviceKvInput<'a>>,
        feedback_elements: Option<usize>,
    ) -> io::Result<Option<Self>> {
        let rows = batch * heads;
        let gate_len = rows * DIM;
        let stride = kv_heads * DIM;
        let mut input_bytes = 0;
        let alignment = if query.is_some() {
            inner.storage_alignment
        } else {
            4
        };
        let mut ranges: [Range<u64>; 8] = std::array::from_fn(|_| 0..0);
        for (range, elements) in
            ranges
                .iter_mut()
                .zip([gate_len, rows * super::REL, rows, gate_len])
        {
            *range = super::super::projection_groups::append_range(
                &mut input_bytes,
                (elements * 4) as u64,
                alignment,
            )?;
        }
        // The clip kernel addresses the relative rows immediately after Q.
        if query.is_some() && ranges[1].start != (gate_len * 4) as u64 {
            return Ok(None);
        }
        let mut source_ranges = Vec::new();
        let mut source_bytes = 0;
        let mut jobs = Vec::new();
        if let Some(q) = query {
            if feedback_elements.is_none() {
                let range = super::super::projection_groups::append_range(
                    &mut source_bytes, q.source.len() as u64 * 4, alignment,
                )?;
                source_ranges.push((q.source, range));
            }
            jobs.extend(q.matrices.map(|matrix| (matrix, 0usize)));
        }
        let kv_layout = if let Some(args) = device_kv {
            let mut indices = [0; 2];
            for (lane, src) in args.sources.into_iter().enumerate() {
                // The feedback kernel owns distinct Q, K, and V planes, even when
                // the caller uses the same dimension-only host slice for all three.
                indices[lane] = if feedback_elements.is_some() {
                    lane + 1
                } else if let Some(n) = source_ranges
                    .iter()
                    .position(|(v, _)| std::ptr::eq(*v, src))
                {
                    n
                } else {
                    let range = super::super::projection_groups::append_range(
                        &mut source_bytes,
                        src.len() as u64 * 4,
                        alignment,
                    )?;
                    source_ranges.push((src, range));
                    source_ranges.len() - 1
                };
            }
            for (index, matrix) in args
                .matrices
                .into_iter()
                .chain(args.dynamic.into_iter().flatten())
                .enumerate()
            {
                let lane = index % 2;
                if !inner.matrices.contains_key(&matrix)
                    || matrix.width.checked_mul(batch) != Some(feedback_elements.unwrap_or(args.sources[lane].len()))
                    || (index < 2 && matrix.height != stride)
                    || (index >= 2
                        && matrix.height != kv_heads * (args.weights[lane].len() / stride))
                {
                    return Ok(None);
                }
                ranges[4 + index] = super::super::projection_groups::append_range(
                    &mut input_bytes,
                    inner.activation_bytes(matrix.height, batch)?,
                    alignment,
                )?;
                jobs.push((matrix, indices[lane]));
            }
            Some(KvLayout::new(args, kv_heads, batch, start)?)
        } else {
            None
        };
        Ok(Some(Self {
            input_bytes,
            ranges,
            source_ranges,
            source_bytes,
            jobs,
            kv_layout,
        }))
    }
}
