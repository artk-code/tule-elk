//! Native grouped-query attention. A key tile is converted once per KV head,
//! shared by all query tokens and heads in that group. The online softmax keeps
//! the learned zero-value sink and causal/window mask across tile boundaries.
use super::{attention_logit, dot, sigmoid};
#[cfg(test)]
use half::f16;
use rayon::prelude::*;

pub(super) struct Attention<'a> {
    pub(super) dim: usize,
    pub(super) heads: usize,
    pub(super) kv_heads: usize,
    pub(super) rel: usize,
    pub(super) start: usize,
    pub(super) window: Option<usize>,
    pub(super) log_alpha: f32,
    pub(super) log_floor: f32,
    pub(super) bias: &'a [f32],
    pub(super) q: &'a [f32],
    pub(super) r: &'a [f32],
    pub(super) sink: &'a [f32],
    pub(super) k: crate::inkling::kv::View<'a>,
    pub(super) v: crate::inkling::kv::View<'a>,
}

impl Attention<'_> {
    pub(super) fn apply(&self, gate: &mut [f32]) {
        let batch = gate.len() / (self.heads * self.dim);
        let reachable = self
            .window
            .map_or(self.start + batch, |window| window.min(self.start + batch));
        if reachable.saturating_mul(batch) < 64 {
            self.scalar(gate);
        } else {
            self.tiled(gate);
        }
    }

    fn first_key(&self, pos: usize) -> usize {
        self.window
            .map_or(0, |window| (pos + 1).saturating_sub(window))
    }

    fn temperature(&self, pos: usize) -> f32 {
        if self.window.is_some() {
            1.
        } else {
            1. + self.log_alpha * ((pos + 1) as f32 / self.log_floor).max(1.).ln()
        }
    }

    pub(super) fn scalar(&self, gate: &mut [f32]) {
        let (dim, heads, kv_heads, start) = (self.dim, self.heads, self.kv_heads, self.start);
        let stride = dim * kv_heads;
        let inv = (dim as f32).sqrt().recip();
        let extent = self.bias.len() / self.rel;
        gate.par_chunks_exact_mut(dim)
            .enumerate()
            .for_each(|(index, dest)| {
                let head = index % heads;
                let pos = start + index / heads;
                let tau = self.temperature(pos);
                let first = self.first_key(pos);
                let query = &self.q[index * dim..(index + 1) * dim];
                let rel = &self.r[index * self.rel..(index + 1) * self.rel];
                let kh = head / (heads / kv_heads);
                let mut scores = Vec::with_capacity(pos - first + 1);
                for t in first..=pos {
                    let offset = t * stride + kh * dim;
                    let qk: f32 = query
                        .iter()
                        .zip(&self.k[offset..offset + dim])
                        .map(|(x, y)| x * y.to_f32())
                        .sum();
                    let distance = pos - t;
                    let bias = if distance < extent {
                        dot(
                            rel,
                            &self.bias[distance * self.rel..(distance + 1) * self.rel],
                        )
                    } else {
                        0.
                    };
                    scores.push(attention_logit(qk, bias, self.sink[index], tau, inv));
                }
                let peak = scores.iter().copied().fold(0.0, f32::max);
                let mut mass = (-peak).exp(); // the additional zero-valued sink
                for s in &mut scores {
                    *s = (*s - peak).exp();
                    mass += *s;
                }
                let mut sum = vec![0.; dim];
                for (offset, score) in scores.into_iter().enumerate() {
                    let base = (first + offset) * stride + kh * dim;
                    let weight = score / mass;
                    for (dst, val) in sum.iter_mut().zip(&self.v[base..base + dim]) {
                        *dst += weight * val.to_f32();
                    }
                }
                for (x, value) in dest.iter_mut().zip(sum) {
                    *x = sigmoid(*x) * value;
                }
            });
    }
}

// The packed shader has two f16 values per word and sixteen relative channels.
// Other Inkling configurations continue using the general CPU implementation.
#[cfg(feature = "gpu-vulkan")]
impl Attention<'_> {
    pub(super) fn vulkan_frame(&self, layer: (u64, usize)) -> crate::gpu::InklingAttention<'_> {
        crate::gpu::InklingAttention {
            layer,
            heads: self.heads,
            kv_heads: self.kv_heads,
            start: self.start,
            window: self.window,
            log_alpha: self.log_alpha,
            log_floor: self.log_floor,
            q: self.q,
            r: self.r,
            sink: self.sink,
            bias: self.bias,
            k: self.k,
            v: self.v,
        }
    }

    pub(super) fn try_vulkan(
        &self,
        gpu: &crate::gpu::VulkanBackend,
        cache: &mut crate::gpu::InklingKv,
        model: &super::Model,
        layer: usize,
        output: crate::inkling::Matrix,
        gate: &mut [f32],
    ) -> std::io::Result<Option<Vec<f32>>> {
        if self.dim != 128 || self.rel != 16 {
            return Ok(None);
        }
        let batch = self.sink.len() / self.heads;
        let (enabled, fused) = vulkan_mode(
            batch,
            self.window.unwrap_or(usize::MAX).min(self.start + batch),
        );
        if !enabled {
            return Ok(None);
        }
        let frame = self.vulkan_frame((model.id, layer));
        if fused {
            let mut out = Vec::new();
            if gpu.inkling_attention_projected(
                cache,
                &frame,
                gate,
                output.descriptor(),
                &model.weights,
                &mut out,
            )? {
                return Ok(Some(out));
            }
        } else if gpu.inkling_attention(cache, &frame, gate)? {
            return output.project(model, gate).map(Some);
        }
        Ok(None)
    }
}

#[cfg(feature = "gpu-vulkan")]
pub(super) fn vulkan_mode(batch: usize, reachable: usize) -> (bool, bool) {
    // Keep very short work on the host to avoid a synchronous device roundtrip.
    static MODE: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
    let mode = MODE.get_or_init(
        || match std::env::var("TULEELK_INKLING_ATTENTION").as_deref() {
            Ok("cpu") => Some(false),
            Ok("vulkan") => Some(true),
            _ => None,
        },
    );
    static FUSE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let fused = *FUSE.get_or_init(|| {
        std::env::var_os("TULEELK_INKLING_ATTENTION_OUTPUT").is_none_or(|value| value != "separate")
    });
    let enough_work = if fused {
        // The projection consumes the gated output without a host round trip.
        reachable >= if batch == 1 { 64 } else { 128 }
    } else {
        reachable >= 512 || reachable.saturating_mul(batch) >= 8192
    };
    (mode.unwrap_or(enough_work), fused)
}

/// Matrix A has contiguous rows. B is either row-major or its transpose.
/// All slices refer to disjoint owned workspaces or immutable caller storage.
#[allow(unsafe_code)]
fn gemm(
    a: &[f32],
    inner: usize,
    b: &[f32],
    cols: usize,
    transpose: bool,
    add: bool,
    out: &mut [f32],
) {
    let rows = a.len() / inner;
    assert_eq!(rows.checked_mul(inner), Some(a.len()));
    assert_eq!(inner.checked_mul(cols), Some(b.len()));
    assert_eq!(rows.checked_mul(cols), Some(out.len()));
    assert!(inner <= isize::MAX as usize && cols <= isize::MAX as usize);
    let (br, bc) = if transpose {
        (1, inner as isize)
    } else {
        (cols as isize, 1)
    };
    // SAFETY: checked shapes and nonnegative strides cover exactly the source and
    // destination slices. Rust exclusively borrows the output for the entire call.
    unsafe {
        matrixmultiply::sgemm(
            rows,
            inner,
            cols,
            1.,
            a.as_ptr(),
            inner as isize,
            1,
            b.as_ptr(),
            br,
            bc,
            if add { 1. } else { 0. },
            out.as_mut_ptr(),
            cols as isize,
            1,
        );
    }
}

impl Attention<'_> {
    pub(super) fn tiled(&self, gate: &mut [f32]) {
        let batch = gate.len() / (self.heads * self.dim);
        let grouped: Vec<_> = (0..self.kv_heads)
            .into_par_iter()
            .map(|kh| self.tile_group(kh, batch))
            .collect();
        let width = self.heads / self.kv_heads * self.dim;
        for (token, dest) in gate.chunks_exact_mut(self.heads * self.dim).enumerate() {
            for (slice, group) in dest.chunks_exact_mut(width).zip(&grouped) {
                for (x, &y) in slice
                    .iter_mut()
                    .zip(&group[token * width..(token + 1) * width])
                {
                    *x = sigmoid(*x) * y;
                }
            }
        }
    }

    fn tile_group(&self, kv_head: usize, batch: usize) -> Vec<f32> {
        use half::slice::HalfFloatSliceExt;
        const TILE: usize = 256;
        let key_count = self.start + batch;
        let first = self.first_key(self.start);
        let tile = TILE.min(key_count - first);
        let heads_per_group = self.heads / self.kv_heads;
        let rows = batch * heads_per_group;
        let dim = self.dim;
        let gather = |input: &[f32], width: usize| {
            let mut out = Vec::with_capacity(rows * width);
            for token in input.chunks_exact(self.heads * width) {
                out.extend_from_slice(
                    &token[kv_head * heads_per_group * width
                        ..(kv_head + 1) * heads_per_group * width],
                );
            }
            out
        };
        let queries = gather(self.q, dim);
        let relative = gather(self.r, self.rel);
        let extent = self.bias.len() / self.rel;
        let mut bias = vec![0.; rows * extent.min(tile + batch - 1)];
        let mut keys = vec![0.; tile * dim];
        let mut values = vec![0.; tile * dim];
        let mut scores = vec![0.; rows * tile];
        let mut out = vec![0.; rows * dim];
        // The learned sink is subtracted from real-key logits. Its own zero logit
        // contributes one unit of mass and no value to the initial softmax state.
        let mut peaks = vec![0f32; rows];
        let mut masses = vec![1f32; rows];
        let inv = (dim as f32).sqrt().recip();
        let temperatures: Vec<_> = (self.start..key_count)
            .map(|pos| self.temperature(pos))
            .collect();
        for start in (first..key_count).step_by(tile) {
            let end = (start + tile).min(key_count);
            let cols = end - start;
            let (keys, values) = (&mut keys[..cols * dim], &mut values[..cols * dim]);
            for (t, (key, val)) in keys
                .chunks_exact_mut(dim)
                .zip(values.chunks_exact_mut(dim))
                .enumerate()
            {
                let offset = ((t + start) * self.kv_heads + kv_head) * dim;
                self.k[offset..offset + dim].convert_to_f32_slice(key);
                self.v[offset..offset + dim].convert_to_f32_slice(val);
            }
            // Only the distances reachable by this query batch and key tile need a relative projection.
            let bias_first = self.start.saturating_sub(end - 1);
            let bias_end = (key_count - start).min(extent);
            let bias_cols = bias_end.saturating_sub(bias_first);
            if bias_cols > 0 {
                gemm(
                    &relative,
                    self.rel,
                    &self.bias[bias_first * self.rel..bias_end * self.rel],
                    bias_cols,
                    true,
                    false,
                    &mut bias[..rows * bias_cols],
                );
            }
            let scores = &mut scores[..rows * cols];
            gemm(&queries, dim, keys, cols, true, false, scores);
            for (row, weights) in scores.chunks_exact_mut(cols).enumerate() {
                let token = row / heads_per_group;
                let pos = self.start + token;
                let from = self.first_key(pos).max(start);
                let until = (pos + 1).min(end);
                if from >= until {
                    weights.fill(0.);
                    continue;
                }
                let tau = temperatures[token];
                let sink = self.sink
                    [token * self.heads + kv_head * heads_per_group + row % heads_per_group];
                let old = peaks[row];
                let mut peak = old;
                weights[..from - start].fill(0.);
                weights[until - start..].fill(0.);
                for (distance, x) in (from..until)
                    .map(|key| pos - key)
                    .zip(&mut weights[from - start..until - start])
                {
                    let rel = if distance < extent {
                        bias[row * bias_cols + distance - bias_first]
                    } else {
                        0.
                    };
                    *x = attention_logit(*x, rel, sink, tau, inv);
                    peak = peak.max(*x);
                }
                if old != peak {
                    let factor = (old - peak).exp();
                    masses[row] *= factor;
                    for x in &mut out[row * dim..(row + 1) * dim] {
                        *x *= factor;
                    }
                    peaks[row] = peak;
                }
                for w in &mut weights[from - start..until - start] {
                    *w = (*w - peak).exp();
                    masses[row] += *w;
                }
            }
            gemm(scores, cols, values, dim, false, true, &mut out);
        }
        for (values, mass) in out.chunks_exact_mut(dim).zip(masses) {
            let inv = mass.recip();
            for x in values {
                *x *= inv;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn values(n: usize, seed: u32) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 12) as f32 * (2. / 1048576.) - 1.
            })
            .collect()
    }

    #[test]
    fn tiled_matches_scalar_with_ragged_heads_windows_query_temperatures_and_sinks() {
        let (dim, heads, kv_heads, rel, batch) = (7, 6, 2, 3, 13);
        for (start, window, extent) in [
            (0, None, 4),
            (501, None, 19),
            (513, Some(311), 311),
            (513, Some(1), 1),
            (500, None, 600),
        ] {
            let n = start + batch;
            let keys: Vec<_> = values(n * kv_heads * dim, 7)
                .into_iter()
                .map(f16::from_f32)
                .collect();
            let values_kv: Vec<_> = values(n * kv_heads * dim, 19)
                .into_iter()
                .map(f16::from_f32)
                .collect();
            let q = values(batch * heads * dim, 3);
            let r = values(batch * heads * rel, 11);
            let bias = values(extent * rel, 13);
            let mut sink = values(batch * heads, 23);
            // Exercise a dominating sink, an effectively absent sink, and ordinary finite logits.
            for row in sink.chunks_exact_mut(heads) {
                row[0] = 100.;
                row[1] = -100.;
            }
            let a = Attention {
                dim,
                heads,
                kv_heads,
                rel,
                start,
                window,
                log_floor: 2.,
                log_alpha: 0.4,
                bias: &bias,
                q: &q,
                r: &r,
                sink: &sink,
                k: crate::inkling::kv::View::Slice(&keys),
                v: crate::inkling::kv::View::Slice(&values_kv),
            };
            let mut reference = values(batch * heads * dim, 29);
            let mut tiled = reference.clone();
            a.scalar(&mut reference);
            a.tiled(&mut tiled);
            for (x, y) in tiled.iter().zip(reference) {
                assert!(
                    (x - y).abs() < 2e-5,
                    "start={start} window={window:?}: {x} vs {y}"
                );
            }
        }
    }
}

#[cfg(all(test, feature = "gpu-vulkan"))]
mod vulkan_tests;
