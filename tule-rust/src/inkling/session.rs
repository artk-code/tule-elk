#[cfg(feature = "gpu-vulkan")]
mod archive;
#[cfg(feature = "gpu-vulkan")]
pub(crate) use archive::ArchivedSession;
mod attention;
mod feedback;
mod projections;
mod profile;
#[cfg(all(test, feature = "gpu-vulkan"))]
mod expert_probe;
mod residual;
#[cfg(feature = "gpu-vulkan")]
mod prompt_bridge;
use residual::{mix, Block};

use super::{bad, product, zeros, Control, Layer, Model};
use super::kv::{Pages, View};
use rayon::prelude::*;
use crate::weight_source::WeightSource;
use std::{collections::VecDeque, io, sync::{Arc, atomic::{AtomicBool, Ordering}}};

// Rewinding a loop state needs K/V and the last raw inputs to four independent
// convolutions. Checkpoint their short histories rather than retaining them per token.
pub(super) const CHECKPOINT: usize = 128;

#[derive(Default)]
struct Convolution {
    history: VecDeque<Arc<[f32]>>,
    checkpoints: Vec<VecDeque<Arc<[f32]>>>,
}

impl Convolution {
    fn prefix(&self, pos: usize, applied: usize) -> Self {
        let checkpoints = self.checkpoints[..pos / CHECKPOINT].to_vec();
        let history = if pos == applied {
            self.history.clone()
        } else {
            checkpoints.last().cloned().unwrap_or_default()
        };
        Self {
            history,
            checkpoints,
        }
    }
    fn rewind(&mut self, pos: usize) {
        self.checkpoints.truncate(pos / CHECKPOINT);
        self.history = self.checkpoints.last().cloned().unwrap_or_default();
    }
    #[cfg(feature = "gpu-vulkan")]
    fn tail_ranges(start: usize, batch: usize, keep: usize) -> Vec<std::ops::Range<usize>> {
        let mut ranges = Vec::new();
        let mut base = 0;
        while base < batch {
            let count = (batch - base).min(CHECKPOINT - (start + base) % CHECKPOINT);
            let end = base + count;
            ranges.push(end - keep.min(count)..end);
            base = end;
        }
        ranges
    }

    #[cfg(feature = "gpu-vulkan")]
    fn append_tails(
        &mut self,
        rows: &[f32],
        width: usize,
        keep: usize,
        start: usize,
        ranges: &[std::ops::Range<usize>],
    ) {
        let mut rows = rows.chunks_exact(width);
        for range in ranges {
            let discard = self.history.len().saturating_sub(keep - range.len());
            self.history.drain(..discard);
            self.history
                .extend(rows.by_ref().take(range.len()).map(Arc::from));
            if (start + range.end).is_multiple_of(CHECKPOINT) {
                self.checkpoints.push(self.history.clone());
            }
        }
    }

    fn apply(
        &mut self,
        input: &[f32],
        width: usize,
        weights: &[f32],
        dynamic: Option<&[f32]>,
        start: usize,
    ) -> Vec<f32> {
        let _span = profile::enter(profile::Phase::Convolution);
        let taps = weights.len() / width;
        let batch = input.len() / width;
        let dynamic_width = dynamic.map_or(0, |d| d.len() / batch);
        let heads = dynamic_width / taps;
        let scale = (1.0 + if dynamic.is_some() { 2 * taps } else { taps } as f32)
            .sqrt()
            .recip();
        let mut out = vec![0.; input.len()];
        let mut base = 0;
        while base < batch {
            let count = (batch - base).min(CHECKPOINT - (start + base) % CHECKPOINT);
            let rows = &input[base * width..(base + count) * width];
            for_each_row(&mut out[base * width..(base + count) * width], width, |(i, dst)| {
                let b = base + i;
                let row = &rows[i * width..(i + 1) * width];
                let prior = (self.history.len() + i).min(taps - 1);
                let previous = |age: usize| -> &[f32] {
                    if age <= i {
                        &rows[(i - age) * width..(i - age + 1) * width]
                    } else {
                        &self.history[self.history.len() - (age - i)]
                    }
                };
                for ((y, &x), &w) in dst.iter_mut().zip(row).zip(&weights[(taps - 1) * width..]) {
                    *y = x * w;
                }
                for age in (1..=prior).rev() {
                    let tap = (taps - 1 - age) * width;
                    for ((y, &x), &w) in dst.iter_mut().zip(previous(age)).zip(&weights[tap..]) {
                        *y += x * w;
                    }
                }
                for (y, &x) in dst.iter_mut().zip(row) {
                    *y += x;
                }
                if let Some(dynamic) = dynamic {
                    let head_width = width / heads;
                    let coefficients = &dynamic[b * dynamic_width..(b + 1) * dynamic_width];
                    for (h, (head, d)) in dst.chunks_exact_mut(head_width)
                        .zip(coefficients.chunks_exact(taps)).enumerate()
                    {
                        let offset = h * head_width;
                        for (y, &x) in head.iter_mut().zip(&row[offset..]) {
                            *y += x * d[0];
                        }
                        for age in 1..=prior {
                            for (y, &x) in head.iter_mut().zip(&previous(age)[offset..]) {
                                *y += x * d[age];
                            }
                        }
                    }
                }
                for y in dst {
                    *y *= scale;
                }
            });
            // Only rows needed by the next batch or a rewind checkpoint need ownership.
            let keep = count.min(taps - 1);
            let discard = self.history.len().saturating_sub(taps - 1 - keep);
            self.history.drain(..discard);
            self.history.extend(rows[(count - keep) * width..].chunks_exact(width).map(Arc::from));
            base += count;
            if (start + base) % CHECKPOINT == 0 {
                self.checkpoints.push(self.history.clone());
            }
        }
        out
    }
}

#[derive(Default)]
struct Cache {
    keys: Pages,
    values: Pages,
    #[cfg(feature = "gpu-vulkan")]
    device: crate::gpu::InklingKv,
    conv: [Convolution; 4],
}
impl Cache {
    #[cfg(feature = "gpu-vulkan")]
    fn commit_attention_kv(&mut self, host: &mut crate::gpu::InklingDeviceKvOutput, stride: usize,
        batch: usize, keep: usize, start: usize, tails: &[std::ops::Range<usize>]) -> io::Result<()> {
        let tail_len = tails.iter().try_fold(0usize, |n, r| n.checked_add(r.len()))
            .and_then(|n| n.checked_mul(stride)).ok_or_else(|| bad("KV checkpoint width overflow"))?;
        if host.packed.iter().any(|p| Some(p.len()) != batch.checked_mul(stride))
            || host.raw_tails.iter().any(|p| p.len() != tail_len) {
            return Err(bad("invalid Inkling device attention checkpoint shape"));
        }
        let [keys, values] = std::mem::take(&mut host.packed);
        let keys = self.keys.prepare_packed(stride, start, keys)?;
        let values = self.values.prepare_packed(stride, start, values)?;
        self.keys.commit_packed(keys);
        self.values.commit_packed(values);
        for (conv, rows) in self.conv[..2].iter_mut().zip(&host.raw_tails) {
            conv.append_tails(rows, stride, keep, start, tails);
        }
        Ok(())
    }

    fn prefix(&self, pos: usize, applied: usize, stride: usize, _max: usize) -> Self {
        Self {
            keys: self.keys.prefix(pos * stride),
            values: self.values.prefix(pos * stride),
            #[cfg(feature = "gpu-vulkan")]
            device: self.device.empty_for(_max),
            conv: std::array::from_fn(|i| self.conv[i].prefix(pos, applied)),
        }
    }
}

pub struct Session {
    id: u64,
    max: usize,
    tokens: Vec<u32>,
    applied: usize,
    valid: bool,
    caches: Vec<Cache>,
    strides: Vec<usize>,
    last: Vec<f32>,
    logits: Vec<f32>,
}

impl Session {
    pub(super) fn new(m: &Model, max: usize) -> io::Result<Self> {
        if max == 0 || max > m.context_length() {
            return Err(bad("invalid Inkling session context"));
        }
        let c = &m.config;
        let strides = (0..c.visits())
            .map(|slot| {
                let i = c.physical(slot);
                product(c.dim(i), c.kv_heads[i])
            })
            .collect::<io::Result<_>>()?;
        #[cfg(feature = "gpu-vulkan")]
        let matrix_floor = m.matrix_cache_floor().next_multiple_of(1 << 20);
        Ok(Self {
            id: m.id,
            max,
            tokens: vec![],
            applied: 0,
            valid: true,
            caches: (0..c.visits())
                .map(|_| Cache {
                    #[cfg(feature = "gpu-vulkan")]
                    device: crate::gpu::InklingKv::new(matrix_floor, max),
                    ..Cache::default()
                })
                .collect(),
            strides,
            last: zeros(c.emb)?,
            logits: zeros(c.vocab)?,
        })
    }
    pub fn position(&self) -> usize {
        self.tokens.len()
    }
    pub fn last_embedding(&self) -> &[f32] {
        &self.last
    }
    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn device_kv_capacity_bytes(&self) -> usize {
        self.caches.iter().map(|c| c.device.capacity_bytes()).fold(0, usize::saturating_add)
    }

    /// The packed host pages remain authoritative across eviction of an idle mirror.
    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn release_device_mirrors(&mut self) {
        for cache in &mut self.caches {
            cache.device.release_mirror();
        }
    }

    pub fn kv_capacity_bytes(&self) -> usize {
        self.retained_bytes(&mut std::collections::HashSet::new())
    }
    pub(crate) fn retained_bytes(&self, seen: &mut std::collections::HashSet<usize>) -> usize {
        self.caches
            .iter()
            .map(|k| {
                let recurrent = k
                    .conv
                    .iter()
                    .map(|r| {
                        r.history.iter().chain(r.checkpoints.iter().flatten())
                            .filter(|row| seen.insert(row.as_ptr() as usize))
                            .map(|row| size_of_val(row.as_ref()))
                            .sum::<usize>()
                    })
                    .sum::<usize>();
                k.keys.bytes(seen) + k.values.bytes(seen) + recurrent
            })
            .sum()
    }
    pub fn truncate(&mut self, pos: usize) -> io::Result<()> {
        if !self.valid || pos > self.position() {
            return Err(bad("invalid Inkling prefix truncation"));
        }
        self.tokens.truncate(pos);
        if pos < self.applied {
            let base = pos / CHECKPOINT * CHECKPOINT;
            for (cache, &stride) in self.caches.iter_mut().zip(&self.strides) {
                cache.keys.truncate(base * stride);
                cache.values.truncate(base * stride);
                #[cfg(feature = "gpu-vulkan")]
                cache.device.rewind(base);
                for conv in &mut cache.conv {
                    conv.rewind(base);
                }
            }
            self.applied = base;
            self.last.fill(0.0);
            self.logits.fill(0.0);
        }
        Ok(())
    }
    pub(crate) fn copy_prefix(
        &mut self,
        m: &Model,
        source: &Self,
        pos: usize,
        capacity: usize,
    ) -> io::Result<()> {
        if self.id != m.id
            || source.id != m.id
            || !source.valid
            || !self.valid
            || self.position() != 0
            || pos > source.position()
            || capacity < pos
            || capacity > self.max
        {
            return Err(bad("invalid Inkling prefix copy"));
        }
        let src = source.applied;
        let base = if pos >= src {
            src
        } else {
            pos / CHECKPOINT * CHECKPOINT
        };
        self.caches = source
            .caches
            .iter()
            .zip(&self.strides)
            .map(|(k, &s)| k.prefix(base, src, s, self.max))
            .collect();
        self.tokens = source.tokens[..pos].to_vec();
        self.applied = base;
        if base == src && base == pos {
            self.last.copy_from_slice(&source.last);
        } else {
            self.last.fill(0.0);
        }
        Ok(())
    }
    pub fn eval(&mut self, m: &Model, token: u32) -> io::Result<&[f32]> {
        self.eval_logits(m, token).map(|l| &*l)
    }
    pub(crate) fn eval_logits(&mut self, m: &Model, token: u32) -> io::Result<&mut [f32]> {
        self.feed(m, &[token], true, None)?;
        Ok(&mut self.logits)
    }
    pub fn eval_no_logits(&mut self, m: &Model, token: u32) -> io::Result<()> {
        self.prefill_no_logits(m, &[token])
    }
    pub fn prefill_no_logits(&mut self, m: &Model, tokens: &[u32]) -> io::Result<()> {
        self.feed(m, tokens, false, None)
    }
    pub(crate) fn prefill_cancellable(
        &mut self, m: &Model, tokens: &[u32], cancelled: &AtomicBool,
    ) -> io::Result<()> {
        self.feed(m, tokens, false, Some(cancelled))
    }
    fn feed(&mut self, m: &Model, tokens: &[u32], output: bool, cancelled: Option<&AtomicBool>) -> io::Result<()> {
        if !self.valid
            || self.id != m.id
            || tokens.len() > self.max - self.position()
            || tokens.iter().any(|&t| t as usize >= m.vocabulary_size())
        {
            return Err(bad(
                "invalid Inkling token, model, session state or context limit",
            ));
        }
        if tokens.is_empty() {
            return Ok(());
        }
        self.valid = false;
        self.tokens.extend_from_slice(tokens);
        while self.applied < self.tokens.len() {
            let end = self.applied.saturating_add(m.prefill_batch).min(self.tokens.len());
            let batch = &self.tokens[self.applied..end];
            let (last, logits) = m.forward(
                &mut self.caches,
                self.applied,
                batch,
                output && end == self.tokens.len(),
                cancelled,
            )?;
            self.last = last;
            if let Some(logits) = logits {
                self.logits = logits;
            }
            self.applied = end;
        }
        self.valid = true;
        Ok(())
    }
}

impl Layer {
    /// The device tile and the host fallback consume each input channel in the same
    /// order, with one rounded fused multiply-add per term. Cache only on host use.
    fn ordered_router_projection(&self, model: &Model, input: &[f32]) -> io::Result<Vec<f32>> {
        let matrix = self.router;
        if input.len() % matrix.w != 0 { return Err(bad("invalid Inkling router input shape")); }
        if self.ordered_router_weights.get().is_none() {
            let mut weights = zeros(product(matrix.w, matrix.h)?)?;
            let encoded = model.weights.read_range(matrix.off, matrix.bytes)?;
            let stride = matrix.bytes / matrix.h;
            for (src, dst) in encoded.chunks_exact(stride).zip(weights.chunks_exact_mut(matrix.w)) {
                crate::quant::decode_row(matrix.kind, src, dst)?;
            }
            let _ = self.ordered_router_weights.set(weights);
        }
        let weights = self.ordered_router_weights.get().expect("initialized router weights");
        let mut out = zeros(product(input.len() / matrix.w, matrix.h)?)?;
        out.par_iter_mut().enumerate().with_min_len(8).for_each(|(index, dst)| {
            let row = (index % matrix.h) * matrix.w;
            let token = (index / matrix.h) * matrix.w;
            *dst = weights[row..row+matrix.w].iter().zip(&input[token..token+matrix.w])
                .fold(0.0f32, |sum, (&w, &x)| w.mul_add(x, sum));
        });
        Ok(out)
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn norm_scale(row: &[f32], eps: f32) -> f32 {
    (dot(row, row) / row.len() as f32 + eps).sqrt().recip()
}
fn norm(row: &mut [f32], gain: Option<&[f32]>, eps: f32) {
    let scale = norm_scale(row, eps);
    if let Some(g) = gain {
        for (v, f) in row.iter_mut().zip(g) {
            *v = (*v * scale) * f;
        }
    } else {
        for v in row {
            *v *= scale;
        }
    }
}
fn for_each_row(data: &mut [f32], width: usize, visit: impl Fn((usize, &mut [f32])) + Sync) {
    if data.len() >= 32 * 1024 && data.len() / width >= 8 {
        data.par_chunks_exact_mut(width).enumerate().with_min_len((4096 / width).max(1))
            .for_each(&visit);
    } else {
        data.chunks_exact_mut(width).enumerate().for_each(visit);
    }
}
fn normalize(data: &mut [f32], w: usize, g: Option<&[f32]>, eps: f32) {
    for_each_row(data, w, |(_, row)| norm(row, g, eps));
}
// Both learned logits share the softmax units of the scaled query-key product.
fn attention_logit(qk: f32, relative: f32, sink: f32, tau: f32, inverse_sqrt_head: f32) -> f32 {
    (qk * inverse_sqrt_head + relative) * tau - sink
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}

fn clip(data: &mut [f32], width: usize, gain: Option<&[f32]>, limit: f32) {
    for_each_row(data, width, |(head, row)| {
        if let Some(g) = gain {
            let offset = (head * width) % g.len();
            for (x, y) in row.iter_mut().zip(&g[offset..offset + width]) {
                *x *= y;
            }
        }
        let s = (limit / (dot(row, row).sqrt() + 1e-6)).min(1.);
        for x in row {
            *x *= s;
        }
    });
}

fn add(out: &mut [f32], other: &[f32]) {
    for (x, y) in out.iter_mut().zip(other) {
        *x += y;
    }
}

#[derive(Default)]
struct DecodeHandoff {
    #[cfg(feature = "gpu-vulkan")]
    pending: Option<crate::gpu::InklingHandoff>,
    #[cfg(feature = "gpu-vulkan")]
    workspace: crate::gpu::InklingMixWorkspace,
    #[cfg(feature = "gpu-vulkan")]
    history: Option<Vec<f32>>,
}

impl Model {
    fn forward(
        &self,
        caches: &mut [Cache],
        start: usize,
        tokens: &[u32],
        output: bool,
        cancelled: Option<&AtomicBool>,
    ) -> io::Result<(Vec<f32>, Option<Vec<f32>>)> {
        let mut trace = profile::Forward::start(start, tokens.len(), output);
        #[cfg(feature = "gpu-vulkan")]
        let _activity = (tokens.len() == 1 && output).then(|| projections::vulkan(self))
            .flatten().map(|device| device.enter_inkling_decode());
        let c = &self.config;
        let mut cur = zeros(product(c.emb, tokens.len())?)?;
        for (&token, row) in tokens.iter().zip(cur.chunks_exact_mut(c.emb)) {
            self.embed.row(self, token as usize, row)?;
            norm(row, Some(&self.embed_norm), c.eps);
        }
        let mut blocks = Vec::new();
        let mut handoff = DecodeHandoff::default();
        #[cfg(feature = "gpu-vulkan")]
        let mut producer = None::<(usize, usize)>;
        let mut visit =
            |phys, slot: usize, cur, blocks: &mut Vec<Block>, messages: Option<Vec<Vec<f32>>>| {
                // An interrupted batch has only partially advanced its logical layers.
                // feed leaves the session invalid so this KV state cannot be retained.
                if cancelled.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                    return Err(io::Error::new(io::ErrorKind::Interrupted, "request cancelled"));
                }
                let next = self.layer(phys, &mut caches[slot], start, cur, blocks, messages, &mut handoff)?;
                #[cfg(feature = "gpu-vulkan")]
                {
                    if let Some(raw) = handoff.history.take() {
                        let (previous_slot, previous_layer) = producer.take().expect("expert handoff owner");
                        let keep = self.layers[previous_layer].conv[3].len() / c.emb - 1;
                        caches[previous_slot].conv[3].append_tails(&raw, c.emb, keep, start,
                            &Convolution::tail_ranges(start, 1, keep));
                    }
                    if handoff.pending.is_some() { producer = Some((slot, phys)); }
                }
                Ok::<_, io::Error>(next)
            };
        for i in 0..c.start {
            cur = visit(i, i, cur, &mut blocks, None)?;
        }
        if c.passes > 1 {
            let prelude = cur.clone();
            let prelude_blocks = blocks.clone();
            for pass in 0..c.passes {
                let mut prior = None;
                if pass > 0 {
                    let bank = blocks.split_off(prelude_blocks.len() + 1);
                    prior = Some((bank, Block::new(cur, c.emb)));
                    cur = prelude.clone();
                    blocks = prelude_blocks.clone();
                }
                let message = |i: usize| prior.as_ref().map(|(bank, output)| {
                    let f = self.layers[i].feedback.as_ref().expect("loop layer validated");
                    output.feedback(bank, &f.query, c.emb)
                });
                #[cfg(feature = "gpu-vulkan")]
                let ahead = prior.is_some() && tokens.len() >= 128 && projections::vulkan(self).is_some()
                    && rayon::current_num_threads() > 1 && feedback::lookahead_enabled();
                #[cfg(not(feature = "gpu-vulkan"))]
                let ahead = false;
                let mut ready = None;
                for i in c.start..c.end {
                    let slot = if pass == 0 {
                        i
                    } else {
                        c.layers + (pass - 1) * (c.end - c.start) + i - c.start
                    };
                    if cancelled.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
                        return Err(io::Error::new(io::ErrorKind::Interrupted, "request cancelled"));
                    }
                    let messages = ready.take().or_else(|| message(i));
                    if ahead && i + 1 < c.end {
                        // The next controller reads the previous pass's immutable bank.
                        // Current-layer attention and experts do not feed that calculation.
                        // Keep GPU submission and its phase timers on the calling thread.
                        cur = rayon::in_place_scope(|scope| {
                            scope.spawn(|_| ready = message(i + 1));
                            visit(i, slot, cur, &mut blocks, messages)
                        })?;
                    } else {
                        cur = visit(i, slot, cur, &mut blocks, messages)?;
                    }
                }
            }
        }
        for i in c.end..c.layers {
            cur = visit(i, i, cur, &mut blocks, None)?;
        }
        // Only the final token is sampled or exposed as an embedding.
        let mut last = residual::last(&blocks, &cur, &self.out_query, c.emb);
        norm(&mut last, Some(&self.out_norm), c.eps);
        let logits = if output {
            let _span = profile::enter(profile::Phase::Logits);
            let mut out = self.out.project(self, &last)?;
            if c.softcap > 0. {
                let cap = |chunk: &mut [f32]| {
                    for x in chunk {
                        *x = c.softcap * (*x / c.softcap).tanh();
                    }
                };
                if out.len() >= 32 * 1024 {
                    out.par_chunks_mut(4096).for_each(cap);
                } else {
                    cap(&mut out);
                }
            }
            if out.iter().any(|x| !x.is_finite()) {
                return Err(bad("nonfinite Inkling logits"));
            }
            Some(out)
        } else {
            None
        };
        if let Some(trace) = &mut trace { trace.complete(); }
        Ok((last, logits))
    }

    fn layer(
        &self,
        i: usize,
        cache: &mut Cache,
        start: usize,
        cur: Vec<f32>,
        blocks: &mut Vec<Block>,
        messages: Option<Vec<Vec<f32>>>,
        _handoff: &mut DecodeHandoff,
    ) -> io::Result<Vec<f32>> {
        let c = &self.config;
        let l = &self.layers[i];
        let feedback = messages.map(|rows| (l.feedback.as_ref().expect("loop layer validated"), rows));
        #[cfg(feature = "gpu-vulkan")]
        let mut cur = cur;
        #[cfg(feature = "gpu-vulkan")]
        let from_device = if let Some(pending) = _handoff.pending.take() {
            // The attention readback can also wait for the previously submitted experts.
            let _span = profile::enter(profile::Phase::ExpertToAttention);
            let mix = crate::gpu::InklingMix {
                prior: &pending, query: &l.attn_query, gain: &l.norms[0], eps: c.eps,
                blocks: blocks.iter().map(Block::values).collect(),
                workspace: &_handoff.workspace, layer: (self.id, i),
            };
            let gpu = projections::vulkan(self).expect("resident expert backend");
            let placeholder = vec![0.; c.emb];
            let projected = self.attention_full(i, l, cache, start,
                &placeholder, [&placeholder, &placeholder], Some(&mix), None)?;
            let (attn, mut result) = match projected {
                Some((attn, prior)) => (Some(attn), prior),
                None => (None, pending.finish(gpu)?),
            };
            _handoff.history = Some(result.split_off(c.emb));
            cur = result;
            attn
        } else { None };
        #[cfg(not(feature = "gpu-vulkan"))]
        let from_device = None;
        let mut attn = if let Some(attn) = from_device { attn } else {
            let mixed = if l.attn_query.is_empty() {
                vec![cur.clone()]
            } else {
                mix(blocks, &cur, &l.attn_query, c.emb)
            };
            let replicate = mixed.len() == 1 && (feedback.is_some() || !c.local[i]);
            #[cfg(feature = "gpu-vulkan")]
            let shared = replicate && c.local[i] && feedback.is_some() && feedback::shared_current_enabled()
                && cur.len()/c.emb >= 16 && feedback::attention_bridge_enabled()
                && self.resident_attention_mode(i,start,cur.len()/c.emb)==Some("full");
            #[cfg(not(feature = "gpu-vulkan"))]
            let shared = false;
            let mut inputs = if replicate && !shared {
                vec![mixed[0].clone(); 3]
            } else {
                mixed
            };
            #[cfg(feature = "gpu-vulkan")]
            let device_inputs = if let Some((f, msg)) = &feedback {
                let batch = cur.len() / c.emb;
                if batch >= 8 && feedback::attention_bridge_enabled()
                    && self.resident_attention_mode(i, start, batch) == Some("full") {
                    let gains = std::array::from_fn(|j| l.norms[if c.local[i] { 0 } else { j }].as_slice());
                    feedback::prepare_attention(self, i, &inputs, &msg[..3], &f.ctrl[..3], gains)?
                } else { None }
            } else { None };
            #[cfg(feature = "gpu-vulkan")]
            let already_on_device = device_inputs.is_some();
            #[cfg(not(feature = "gpu-vulkan"))]
            let already_on_device = false;
            if !already_on_device {
                if shared { inputs = vec![inputs[0].clone(); 3]; }
                if let Some((f, msg)) = &feedback {
                    feedback::apply(self, &mut inputs, &msg[..3], &f.ctrl[..3])?;
                }
                for (j, x) in inputs.iter_mut().enumerate() {
                    normalize(
                        x,
                        c.emb,
                        Some(&l.norms[if c.local[i] { 0 } else { j }]),
                        c.eps,
                    );
                }
            }
            #[cfg(feature = "gpu-vulkan")]
            let feedback_attention = if let Some(pending) = device_inputs {
                let _span = profile::enter(profile::Phase::PromptFeedbackAttention);
                let kv = if shared { [&inputs[0][..];2] } else { [&inputs[1][..], &inputs[2][..]] };
                match self.attention_full(i, l, cache, start, &inputs[0],
                    kv, None, Some(&pending))? {
                    Some((attn, _)) => Some(attn),
                    None => {
                        inputs.resize_with(3,Vec::new);
                        pending.finish(projections::vulkan(self).unwrap(), &mut inputs)?;
                        None
                    }
                }
            } else { None };
            #[cfg(feature = "gpu-vulkan")]
            let bridged = if feedback.is_none() && inputs[0].len() > c.emb
                && prompt_bridge::enabled() && self.resident_attention_mode(i, start, inputs[0].len()/c.emb) == Some("full")
                && c.experts == 128 && c.used[i] == 8 {
                self.try_prompt_layer(i, cache, start, &inputs, &cur, blocks)?
            } else { None };
            #[cfg(feature = "gpu-vulkan")]
            let ready = match bridged {
                Some(prompt_bridge::LayerOutput::Complete(next)) => return Ok(next),
                Some(prompt_bridge::LayerOutput::Attention(attn)) => Some(attn),
                None => feedback_attention,
            };
            #[cfg(not(feature = "gpu-vulkan"))]
            let ready = None;
            match ready {
                Some(attn) => attn,
                None => self.attention(i, l, cache, start, &inputs)?,
            }
        };
        if i % c.block == 0 {
            blocks.push(Block::new(cur, c.emb));
        } else {
            add(&mut attn, &cur);
        }
        let mut ffn = mix(blocks, &attn, &l.ffn_query, c.emb).pop().unwrap();
        if let Some((f, msg)) = &feedback {
            #[cfg(feature = "gpu-vulkan")]
            if let Some(experts) = feedback::try_ffn(self, i, &mut ffn, &msg[3..], &f.ctrl[3..])? {
                let convolved = cache.conv[3].apply(&experts, c.emb, &l.conv[3], None, start);
                add(&mut attn, &convolved);
                return Ok(attn);
            }
            feedback::apply(
                self,
                std::slice::from_mut(&mut ffn),
                &msg[3..],
                &f.ctrl[3..],
            )?;
        }
        normalize(&mut ffn, c.emb, Some(&l.ffn_norm), c.eps);
        #[cfg(feature = "gpu-vulkan")]
        if ffn.len() == c.emb && self.gpu.is_some() {
            let conv = &mut cache.conv[3];
            let tail = crate::gpu::InklingTail {
                layer: (self.id, i),
                residual: &attn,
                weights: &l.conv[3],
                history: &conv.history,
            };
            let mut result = zeros(2 * c.emb)?;
            // Never carry an activation over a loop restart, final output, or
            // a feedback controller. These consumers need the canonical host rows.
            static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let contiguous = if i < c.start { i + 1 < c.start } else if i < c.end {
                i + 1 < c.end
            } else { i + 1 < c.layers };
            let defer = *ENABLED.get_or_init(|| {
                crate::inkling::expert_handoff() != crate::inkling::ExpertHandoff::Disabled
                    && std::env::var_os("TULEELK_INKLING_RESIDENT_ATTENTION").is_some_and(|v| v == "full")
            }) && contiguous && feedback.is_none() && c.local[i+1] && c.dim(i+1) == 128 && c.rel == 16
                && attention::vulkan_mode(1, c.sw.min(start + 1)) == (true, true);
            if self.try_resident_experts(i, &ffn, Some(&tail), &mut result, defer.then_some(&mut _handoff.pending))? {
                if _handoff.pending.is_some() { return Ok(Vec::new()); }
                // Only the short convolution history needs raw expert values.
                // The first half already contains the updated residual.
                let keep = l.conv[3].len() / c.emb - 1;
                if keep > 0 {
                    if conv.history.len() == keep { conv.history.pop_front(); }
                    conv.history.push_back(Arc::from(&result[c.emb..]));
                }
                if (start + 1).is_multiple_of(CHECKPOINT) {
                    conv.checkpoints.push(conv.history.clone());
                }
                result.truncate(c.emb);
                return Ok(result);
            }
        }
        let ffn = self.experts(i, &ffn)?;
        let ffn = cache.conv[3].apply(&ffn, c.emb, &l.conv[3], None, start);
        add(&mut attn, &ffn);
        Ok(attn)
    }

    fn attention_view<'a>(
        &'a self,
        i: usize,
        start: usize,
        keys: &'a Pages,
        values: &'a Pages,
    ) -> attention::Attention<'a> {
        let c = &self.config;
        let l = &self.layers[i];
        let (dim, heads, kv_heads) = (c.dim(i), c.heads[i], c.kv_heads[i]);
        attention::Attention {
            dim,
            heads,
            kv_heads,
            rel: c.rel,
            start,
            window: c.local[i].then_some(c.sw),
            log_alpha: c.log_alpha,
            log_floor: c.log_floor,
            bias: &l.rel_bias,
            q: &[],
            r: &[],
            sink: &[],
            k: View::Paged(keys),
            v: View::Paged(values),
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    fn query_inputs<'a>(&self, l: &'a Layer, query: &'a [f32]) -> crate::gpu::InklingQueryProjections<'a> {
        let c = &self.config;
        crate::gpu::InklingQueryProjections {
            matrices: [l.q, l.rel, l.sink, l.gate].map(|m| m.descriptor()),
            source: query, batch: query.len()/c.emb,
            query_gain: &l.clip_q, relative_gain: &l.clip_rel, limits: [c.qclip, c.rclip],
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    fn kv_inputs<'a>(&self, l: &'a Layer, sources: [&'a [f32]; 2], conv: &'a [Convolution; 4],
        tails: &'a [std::ops::Range<usize>]) -> crate::gpu::InklingDeviceKvInput<'a> {
        let c = &self.config;
        crate::gpu::InklingDeviceKvInput {
            matrices: [l.k.descriptor(), l.v.descriptor()],
            dynamic: l.dyn_taps.map(|ms| ms.map(|m| m.descriptor())),
            sources,
            weights: [&l.conv[0], &l.conv[1]],
            history: [&conv[0].history, &conv[1].history],
            limit: c.qclip,
            epsilon: c.eps,
            tails,
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    fn attention_full(
        &self, i: usize, l: &Layer, cache: &mut Cache, start: usize, query: &[f32],
        sources: [&[f32]; 2], handoff: Option<&crate::gpu::InklingMix<'_>>,
        feedback: Option<&crate::gpu::InklingPromptFeedback>,
    ) -> io::Result<Option<(Vec<f32>, Vec<f32>)>> {
        let c = &self.config;
        let stride = c.dim(i) * c.kv_heads[i];
        let q = self.query_inputs(l, query);
        let keep = c.conv - 1;
        let tails = Convolution::tail_ranges(start, q.batch, keep);
        let kv = self.kv_inputs(l, sources, &cache.conv, &tails);
        let attention = self.attention_view(i, start, &cache.keys, &cache.values);
        let mut host = crate::gpu::InklingDeviceKvOutput::default();
        let mut out = Vec::new();
        let gpu = projections::vulkan(self).unwrap();
        let frame = attention.vulkan_frame((self.id, i));
        let accepted = if let Some(feedback) = feedback {
            gpu.inkling_attention_full_from_feedback(&mut cache.device, &frame, &q, &kv,
                l.o.descriptor(), &self.weights, &mut out, &mut host, feedback)?
        } else {
            gpu.inkling_attention_full(&mut cache.device, &frame, &q, &kv, l.o.descriptor(),
                &self.weights, &mut out, &mut host, handoff)?
        };
        if accepted {
            if out.len() != q.batch * c.emb {
                return Err(bad("invalid Inkling device attention readback shape"));
            }
            cache.commit_attention_kv(&mut host, stride, q.batch, keep, start, &tails)?;
            return Ok(Some((cache.conv[2].apply(&out, c.emb, &l.conv[2], None, start), host.prior_expert)));
        }
        Ok(None)
    }

    #[cfg(feature = "gpu-vulkan")]
    fn resident_attention_mode(&self, i: usize, start: usize, batch: usize) -> Option<&'static str> {
        let c = &self.config;
        static MODE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
        MODE.get_or_init(|| std::env::var("TULEELK_INKLING_RESIDENT_ATTENTION").ok())
            .as_deref()
            .filter(|&m| {
                let reachable = if c.local[i] {
                    c.sw.min(start + batch)
                } else {
                    start + batch
                };
                matches!(m, "1" | "full")
                    && c.dim(i) == 128
                    && c.rel == 16
                    && projections::vulkan(self).is_some()
                    && attention::vulkan_mode(batch, reachable) == (true, true)
            })
    }

    fn attention(
        &self,
        i: usize,
        l: &Layer,
        cache: &mut Cache,
        start: usize,
        inputs: &[Vec<f32>],
    ) -> io::Result<Vec<f32>> {
        let _span = profile::enter(profile::Phase::Attention);
        let c = &self.config;
        let dim = c.dim(i);
        let stride = dim * c.kv_heads[i];
        let source = |j: usize| {
            if inputs.len() == 1 {
                inputs[0].as_slice()
            } else {
                inputs[j + 1].as_slice()
            }
        };
        #[cfg(feature = "gpu-vulkan")]
        let mode = self.resident_attention_mode(i, start, inputs[0].len() / c.emb);
        #[cfg(feature = "gpu-vulkan")]
        let query = || crate::gpu::InklingQueryProjections {
            matrices: [l.q, l.rel, l.sink, l.gate].map(|m| m.descriptor()),
            source: &inputs[0],
            batch: inputs[0].len() / c.emb,
            query_gain: &l.clip_q,
            relative_gain: &l.clip_rel,
            limits: [c.qclip, c.rclip],
        };
        #[cfg(feature = "gpu-vulkan")]
        if mode == Some("full") {
            if let Some((out, _)) = self.attention_full(i, l, cache, start, &inputs[0],
                [source(0), source(1)], None, None)? { return Ok(out); }
        }
        #[cfg(feature = "gpu-vulkan")]
        let resident = mode == Some("1");
        #[cfg(not(feature = "gpu-vulkan"))]
        let resident = false;
        let mut jobs = vec![
            (l.q, inputs[0].as_slice()),
            (l.rel, inputs[0].as_slice()),
            (l.sink, inputs[0].as_slice()),
            (l.gate, inputs[0].as_slice()),
        ];
        for (j, matrix) in [l.k, l.v].into_iter().enumerate() {
            let input = source(j);
            jobs.push((matrix, input));
            if let Some(taps) = &l.dyn_taps {
                jobs.push((taps[j], input));
            }
        }
        let jobs_to_read = if resident { &jobs[4..] } else { &jobs[..] };
        let mut rows = projections::project(self, jobs_to_read)?.into_iter();
        let mut next = || rows.next().expect("one output per attention projection");
        let host_queries: Option<[Vec<f32>; 4]> =
            (!resident).then(|| std::array::from_fn(|_| next()));
        let mut conv_project = |j: usize| {
            let raw = next();
            let dynamic = l.dyn_taps.as_ref().map(|_| next());
            cache.conv[j].apply(&raw, stride, &l.conv[j], dynamic.as_deref(), start)
        };
        let mut k = conv_project(0);
        let mut v = conv_project(1);
        clip(&mut k, dim, None, c.qclip);
        normalize(&mut v, dim, None, c.eps);
        for (storage, rows) in [(&mut cache.keys, k), (&mut cache.values, v)] {
            storage.append(stride, &rows)?;
        }
        let mut attention = self.attention_view(i, start, &cache.keys, &cache.values);
        #[cfg(feature = "gpu-vulkan")]
        if resident {
            let gpu = projections::vulkan(self).unwrap();
            let query = query();
            let mut out = Vec::new();
            if gpu.inkling_attention_resident(
                &mut cache.device,
                &attention.vulkan_frame((self.id, i)),
                &query,
                l.o.descriptor(),
                &self.weights,
                &mut out,
            )? {
                return Ok(cache.conv[2].apply(&out, c.emb, &l.conv[2], None, start));
            }
        }
        // KV has already advanced. A rejected device path recomputes only the four queries.
        let [mut q, mut r, sink, mut gate] = match host_queries {
            Some(rows) => rows,
            None => projections::project(self, &jobs[..4])?
                .try_into()
                .expect("four query projections"),
        };
        clip(&mut q, dim, Some(&l.clip_q), c.qclip);
        clip(&mut r, c.rel, Some(&l.clip_rel), c.rclip);
        attention.q = &q;
        attention.r = &r;
        attention.sink = &sink;
        #[cfg(feature = "gpu-vulkan")]
        let projected = if let Some(crate::gpu::GpuBackend::Vulkan(gpu)) = self.gpu.as_deref() {
            attention.try_vulkan(gpu, &mut cache.device, self, i, l.o, &mut gate)?
        } else {
            None
        };
        #[cfg(not(feature = "gpu-vulkan"))]
        let projected = None;
        let out = match projected {
            Some(out) => out,
            None => {
                attention.apply(&mut gate);
                l.o.project(self, &gate)?
            }
        };
        Ok(cache.conv[2].apply(&out, c.emb, &l.conv[2], None, start))
    }

    #[cfg(feature = "gpu-vulkan")]
    fn try_resident_experts(
        &self,
        i: usize,
        input: &[f32],
        tail: Option<&crate::gpu::InklingTail>,
        outputs: &mut [f32],
        handoff: Option<&mut Option<crate::gpu::InklingHandoff>>,
    ) -> io::Result<bool> {
        let c = &self.config;
        if c.experts != 128 || c.used[i] != 8 || input.len() != c.emb {
            return Ok(false);
        }
        let Some(crate::gpu::GpuBackend::Vulkan(device)) = self.gpu.as_deref() else {
            return Ok(false);
        };
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !ENABLED.get_or_init(|| {
            std::env::var_os("TULEELK_INKLING_RESIDENT_EXPERTS").is_none_or(|v| v != "0")
                && std::env::var_os("TULEELK_INKLING_FUSED_EXPERTS").is_none_or(|v| v != "0")
        }) {
            return Ok(false);
        }
        let _span = profile::enter(profile::Phase::Experts);
        let l = &self.layers[i];
        let banks: [_; 128] = std::array::from_fn(|id| [
            l.up.part(id, 128).descriptor(), l.down.part(id, 128).descriptor(),
        ]);
        device.try_inkling_resident_handoff(
            l.router.descriptor(), &banks, &l.router_bias, [c.beta, c.linear_beta],
            if c.scale == 0. { 1. } else { c.scale }, input, tail, outputs, handoff,
        )
    }

    fn experts(&self, i: usize, input: &[f32]) -> io::Result<Vec<f32>> {
        let _span = profile::enter(profile::Phase::Experts);
        let c = &self.config;
        let l = &self.layers[i];
        let w = c.ffn[i];
        let used = c.used[i];
        #[cfg(feature = "gpu-vulkan")]
        if input.len() > c.emb && c.experts == 128 && used == 8 {
            static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let enabled = ENABLED.get_or_init(|| {
                std::env::var_os("TULEELK_INKLING_GPU_PREFILL").is_some_and(|v| v == "1")
                    && std::env::var_os("TULEELK_INKLING_FUSED_EXPERTS").is_none_or(|v| v != "0")
            });
            if *enabled {
                if let Some(crate::gpu::GpuBackend::Vulkan(device)) = self.gpu.as_deref() {
                    let banks: [_; 128] = std::array::from_fn(|id| [
                        l.up.part(id, 128).descriptor(),
                        l.down.part(id, 128).descriptor(),
                    ]);
                    let mut out = zeros(input.len())?;
                    if device.try_inkling_prefill(
                        l.router.descriptor(), &banks, &l.router_bias, [c.beta, c.linear_beta],
                        if c.scale == 0. { 1. } else { c.scale }, input, &mut out,
                    )? {
                        return Ok(out);
                    }
                }
            }
        }
        let router = if super::deterministic_router() {
            l.ordered_router_projection(self, input)?
        } else {
            l.router.project(self, input)?
        };
        let batch = input.len() / c.emb;
        let mut groups: Vec<Vec<(usize, usize, f32)>> = vec![Vec::new(); c.experts];
        let scale = if c.scale == 0. { 1. } else { c.scale };
        let deterministic = super::deterministic_router();
        let mut candidates = Vec::with_capacity(c.experts);
        for (t, row) in router.chunks_exact(c.experts).enumerate() {
            candidates.clear();
            candidates.extend(row.iter().zip(&l.router_bias).enumerate().map(|(id, (&logit, &bias))| {
                let prob = if deterministic {
                    super::router_math::probability(logit)
                } else { sigmoid(logit) };
                (id, prob, prob + bias)
            }));
            let order = |a: &(usize, f32, f32), b: &(usize, f32, f32)| {
                b.2.total_cmp(&a.2).then(a.0.cmp(&b.0))
            };
            if used < candidates.len() {
                candidates.select_nth_unstable_by(used, order);
                candidates.truncate(used);
            }
            candidates.sort_unstable_by(order);
            let mass = candidates.iter().map(|&(_, prob, _)| prob).sum::<f32>() + 1e-20;
            for (rank, &(id, prob, _)) in candidates.iter().enumerate() {
                let weight = if deterministic {
                    super::router_math::weight(prob, mass, scale)
                } else { (prob / mass) * scale };
                groups[id].push((t, rank, weight));
            }
        }
        let active: Vec<_> = groups
            .into_iter()
            .enumerate()
            .filter(|(_, group)| !group.is_empty())
            .collect();
        #[cfg(feature = "gpu-vulkan")]
        if let Some(crate::gpu::GpuBackend::Vulkan(device)) = self.gpu.as_deref() {
            static FUSED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *FUSED.get_or_init(|| {
                std::env::var_os("TULEELK_INKLING_FUSED_EXPERTS").is_none_or(|v| v != "0")
            }) {
                let jobs: Vec<_> = active
                    .iter()
                    .map(|(id, routes)| {
                        (
                            [
                                l.up.part(*id, c.experts).descriptor(),
                                l.down.part(*id, c.experts).descriptor(),
                            ],
                            routes.as_slice(),
                        )
                    })
                    .collect();
                let mut result = zeros(input.len())?;
                if device.try_inkling_situ(
                    &jobs,
                    used,
                    [c.beta, c.linear_beta],
                    &self.weights,
                    input,
                    &mut result,
                )? {
                    return Ok(result);
                }
            }
        }
        let mut partial = zeros(product(input.len(), used)?)?;
        for selected in active.chunks(projections::group_size(self, active.len())) {
            let mut up = Vec::with_capacity(selected.len());
            for (id, group) in selected {
                let first = group[0].0;
                let end = group[group.len() - 1].0 + 1;
                // Experts commonly share the same single decode row. A contiguous
                // run of routed prefill rows can use its source view directly too.
                let inputs = if end - first == group.len() {
                    std::borrow::Cow::Borrowed(&input[first * c.emb..end * c.emb])
                } else {
                    let mut packed = Vec::with_capacity(group.len() * c.emb);
                    for &(t, _, _) in group {
                        packed.extend_from_slice(&input[t * c.emb..(t + 1) * c.emb]);
                    }
                    std::borrow::Cow::Owned(packed)
                };
                up.push((l.up.part(*id, c.experts), inputs));
            }
            let joined = projections::project(self, &up)?;
            drop(up);
            let mut down = Vec::with_capacity(selected.len());
            for ((id, group), joined) in selected.iter().zip(joined) {
                let mut acts = Vec::with_capacity(group.len() * w);
                for both in joined.chunks_exact(2 * w) {
                    let (g, u) = both.split_at(w);
                    acts.extend(g.iter().zip(u).map(|(&x, &y)| {
                        (c.beta * (x / c.beta).tanh() * sigmoid(x))
                            * (c.linear_beta * (y / c.linear_beta).tanh())
                    }));
                }
                down.push((l.down.part(*id, c.experts), acts));
            }
            let results = projections::project(self, &down)?;
            for ((_, group), result) in selected.iter().zip(results) {
                for (row, &(t, rank, weight)) in result.chunks_exact(c.emb).zip(group) {
                    let offset = (t * used + rank) * c.emb;
                    for (v, &x) in partial[offset..offset + c.emb].iter_mut().zip(row) {
                        *v = weight * x;
                    }
                }
            }
        }
        let mut out = zeros(batch * c.emb)?;
        for (dst, rows) in out
            .chunks_exact_mut(c.emb)
            .zip(partial.chunks_exact(used * c.emb))
        {
            for row in rows.chunks_exact(c.emb) {
                add(dst, row);
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_token_attention_matches_the_reference_sink_weight() {
        // The first head of layer zero for raw token 42 in the published IQ4_NL.
        let logit = attention_logit(28.452, -9.437, 0., 1., 128_f32.sqrt().recip());
        assert!((sigmoid(logit) - 0.000986).abs() < 0.000006);
        assert_eq!(attention_logit(2., 3., 7., 2., 0.5), 1.);
    }

    #[test]
    fn convolution_uses_causal_static_and_dynamic_taps() {
        let mut op = Convolution::default();
        // Static taps are oldest first. Dynamic per-head taps are newest first.
        let weights = super::super::convolution_taps(&[1., 2., 3., 10., 20., 30.], 3);
        let taps = [1., 2., 3., 4., 5., 6., 1., 2., 3., 4., 5., 6.];
        let result = op.apply(&[2., 3., 7., 11.], 2, &weights, Some(&taps), 0);
        let inv = 7_f32.sqrt().recip();
        let expected = [
            2. + 6. + 2.,
            3. + 90. + 12.,
            7. + 2. * 2. + 7. * 3. + 7. + 2. * 2.,
            11. + 3. * 20. + 11. * 30. + 11. * 4. + 3. * 5.,
        ];
        for (actual, x) in result.iter().zip(expected) {
            assert!((*actual - x * inv).abs() < 2e-5);
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    #[test]
    fn packed_kv_tails_replay_checkpoint_and_live_histories() {
        let width = 2;
        for keep in [0, 3, CHECKPOINT + 2] {
            let weights = vec![0.125; width * (keep + 1)];
            let mut reference = Convolution::default();
            let mut device = Convolution::default();
            let mut start = 0;
            for batch in [126, 4, 260, 1] {
                let data: Vec<_> = (start * width..(start + batch) * width)
                    .map(|x| x as f32)
                    .collect();
                reference.apply(&data, width, &weights, None, start);
                let ranges = Convolution::tail_ranges(start, batch, keep);
                let raw: Vec<_> = ranges
                    .iter()
                    .flat_map(|r| data[r.start * width..r.end * width].iter().copied())
                    .collect();
                device.append_tails(&raw, width, keep, start, &ranges);
                assert_eq!(device.history, reference.history);
                assert_eq!(device.checkpoints, reference.checkpoints);
                start += batch;
            }
            let mut fork = device.prefix(2 * CHECKPOINT, start);
            reference.rewind(2 * CHECKPOINT);
            let alt = [-7., 11., 3., -9.];
            assert_eq!(
                fork.apply(&alt, width, &weights, None, 2 * CHECKPOINT),
                reference.apply(&alt, width, &weights, None, 2 * CHECKPOINT)
            );
        }
    }

    #[test]
    fn convolution_snapshot_replays_a_changed_suffix() {
        let mut op = Convolution::default();
        let input: Vec<_> = (0..CHECKPOINT + 3).map(|n| n as f32).collect();
        let weights = [0.3, -0.6, 0.25, 0.4];
        op.apply(&input, 1, &weights, None, 0);
        let mut copied = op.prefix(CHECKPOINT, input.len());
        op.rewind(CHECKPOINT);
        let mut fresh = Convolution::default();
        fresh.apply(&input[..CHECKPOINT], 1, &weights, None, 0);
        let suffix = [-7., 11., 8., 12.];
        let expected = fresh.apply(&suffix, 1, &weights, None, CHECKPOINT);
        assert_eq!(op.apply(&suffix, 1, &weights, None, CHECKPOINT), expected);
        assert_eq!(
            copied.apply(&suffix, 1, &weights, None, CHECKPOINT),
            expected
        );
    }

    #[test]
    #[ignore = "requires TULEELK_INKLING2_GGUF pointing to the published Inkling 2 Mini IQ4_NL"]
    fn published_iq4_nl_matches_fixed_token_and_batched_prefix_scores() {
        let path = std::env::var_os("TULEELK_INKLING2_GGUF").expect("set TULEELK_INKLING2_GGUF");
        let m = Model::load(std::path::Path::new(&path)).unwrap();
        let mut s = m.new_session(64).unwrap();
        s.prefill_no_logits(&m, &[]).unwrap();
        let row = s.eval(&m, 42).unwrap();
        let best = |r: &[f32]| {
            r.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        assert_eq!(best(row), 34851);
        assert!((row[34851] - 26.40659).abs() < 0.1);
        s.prefill_no_logits(&m, &[305, 23, 42, 193, 481, 23])
            .unwrap();
        let mut branch = m.new_session(64).unwrap();
        branch.copy_prefix(&m, &s, s.position(), 64).unwrap();
        let expected = s.eval(&m, 13).unwrap().to_vec();
        assert_eq!(best(&expected), 3909);
        assert!((expected[3909] - 24.60469).abs() < 0.12);
        assert_eq!(branch.eval(&m, 13).unwrap(), expected);
        s.truncate(1).unwrap();
        let mut fresh = m.new_session(64).unwrap();
        fresh.prefill_no_logits(&m, &[42]).unwrap();
        let other = fresh.eval(&m, 23).unwrap().to_vec();
        // Deep rollback replays the prefix in a batch, which can change FP32 accumulation.
        let replay = s.eval(&m, 23).unwrap();
        assert_eq!(best(replay), best(&other));
        // The rendered arithmetic prompt crosses the tiled-attention threshold.
        let arithmetic = [
            200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 200010, 200000, 200004, 1775,
            149884, 220, 68028, 196986, 220, 68169, 30, 164896, 149899, 149876, 150107, 150130, 13,
            200010, 200001, 200004,
        ];
        let mut rendered = m.new_session(arithmetic.len()).unwrap();
        rendered
            .prefill_no_logits(&m, &arithmetic[..arithmetic.len() - 1])
            .unwrap();
        let logits = rendered.eval(&m, *arithmetic.last().unwrap()).unwrap();
        assert_eq!(best(logits), 68872);
        assert!((logits[68872] - 25.18092).abs() < 0.7);
    }
}
