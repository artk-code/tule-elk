//! Residual blocks are immutable for the rest of a prefill batch or decode step.
//! Normalize each block once and share the prelude blocks between loop passes.
use super::{dot, normalize};
use rayon::prelude::*;
#[cfg(test)]
use super::norm;
use std::sync::Arc;

#[derive(Clone)]
pub(super) struct Block(Arc<Vec<f32>>);

impl Block {
    #[cfg(feature = "gpu-vulkan")]
    pub(super) fn values(&self) -> Arc<Vec<f32>> { self.0.clone() }

    pub(super) fn new(mut data: Vec<f32>, width: usize) -> Self {
        normalize(&mut data, width, None, 1e-6);
        Self(Arc::new(data))
    }

    pub(super) fn feedback(
        &self,
        blocks: &[Block],
        queries: &[f32],
        width: usize,
    ) -> Vec<Vec<f32>> {
        mix_rows(blocks, &self.0, queries, width, 0, true)
    }
}

pub(super) fn mix(
    blocks: &[Block],
    current: &[f32],
    queries: &[f32],
    width: usize,
) -> Vec<Vec<f32>> {
    mix_rows(blocks, current, queries, width, 0, false)
}

pub(super) fn last(blocks: &[Block], current: &[f32], query: &[f32], width: usize) -> Vec<f32> {
    let last = current.len() - width;
    mix_rows(blocks, &current[last..], query, width, last, false)
        .pop()
        .expect("one output residual")
}

fn mix_rows(
    blocks: &[Block],
    current: &[f32],
    queries: &[f32],
    width: usize,
    first: usize,
    normalized: bool,
) -> Vec<Vec<f32>> {
    let _span = super::profile::enter(super::profile::Phase::Residual);
    let mut out = vec![vec![0.; current.len()]; queries.len() / width];
    let scale = (width as f32).sqrt().recip();
    let mut scratch;
    let rows = if normalized {
        current
    } else {
        scratch = current.to_vec();
        normalize(&mut scratch, width, None, 1e-6);
        &scratch
    };

    for (query, target) in queries.chunks_exact(width).zip(&mut out) {
        let mix_row = |scores: &mut Vec<f32>, (token, dest): (usize, &mut [f32])| {
            let offset = token * width;
            let block_offset = first + offset;
            // The checkpoint prepends each completed block. Preserve the original
            // scoring and summation order within each independent output row.
            let states = || blocks.iter().rev().map(|b| &b.0[block_offset..block_offset + width])
                .chain(std::iter::once(&rows[offset..offset + width]));
            for (score, state) in scores.iter_mut().zip(states()) {
                *score = dot(state, query) * scale;
            }
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for score in scores.iter_mut() {
                *score = (*score - peak).exp();
            }
            let inv = scores.iter().sum::<f32>().recip();
            for (state, &score) in states().zip(scores.iter()) {
                let weight = score * inv;
                for (x, &value) in dest.iter_mut().zip(state) {
                    *x += weight * value;
                }
            }
        };
        let scores = || vec![0.; blocks.len() + 1];
        if rows.len() / width >= 16 {
            target.par_chunks_exact_mut(width).enumerate().with_min_len(4)
                .for_each_init(scores, mix_row);
        } else {
            let mut local = scores();
            for row in target.chunks_exact_mut(width).enumerate() {
                mix_row(&mut local, row);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parallel_prompt_matches_individually_scored_rows() {
        let width = 11;
        let current: Vec<_> = (0..width * 33).map(|i| (i % 37) as f32 - 15.).collect();
        let blocks = vec![Block::new(current.iter().rev().copied().collect(), width)];
        let query: Vec<_> = (0..width * 3).map(|i| (i % 7) as f32 - 4.).collect();
        let all = mix(&blocks, &current, &query, width);
        for (token, row) in current.chunks_exact(width).enumerate() {
            let first = token * width;
            let one = mix_rows(&blocks, row, &query, width, first, false);
            for (many, single) in all.iter().zip(one) {
                assert_eq!(many[first..first + width], single);
            }
        }
    }

    #[test]
    fn cached_residuals_preserve_reference_order_and_all_tokens() {
        let width = 3;
        let a = vec![1., 2., -3., -2., 4., 0.5];
        let b = vec![6., -1., 3., 1., 2., -1.];
        let cur = vec![4., -3., 1., 7., -0.4, 0.8];
        let q = vec![1., 2., 3., 3., -2., 1.];
        let blocks = vec![Block::new(a.clone(), width), Block::new(b.clone(), width)];
        let mut expected = vec![vec![0.; cur.len()]; 2];
        for t in 0..2 {
            let normalized: Vec<_> = [&b, &a, &cur]
                .into_iter()
                .map(|v| {
                    let mut row = v[t * width..(t + 1) * width].to_vec();
                    norm(&mut row, None, 1e-6);
                    row
                })
                .collect();
            for (qi, query) in q.chunks_exact(width).enumerate() {
                let mut scores = normalized
                    .iter()
                    .map(|x| dot(x, query) * (width as f32).sqrt().recip())
                    .collect::<Vec<_>>();
                let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for s in &mut scores {
                    *s = (*s - peak).exp();
                }
                let inv = scores.iter().sum::<f32>().recip();
                for (r, s) in normalized.iter().zip(scores) {
                    for (j, &x) in r.iter().enumerate() {
                        expected[qi][t * width + j] += s * inv * x;
                    }
                }
            }
        }
        assert_eq!(mix(&blocks, &cur, &q, width), expected);
        assert_eq!(
            Block::new(cur.clone(), width).feedback(&blocks, &q, width),
            expected
        );
        assert_eq!(
            last(&blocks, &cur, &q[..width], width),
            expected[0][width..]
        );
    }
}
