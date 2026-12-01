//! Resident Qwen forks share one contiguous attention bank. Only the active
//! branch writes it. On a switch, preserve and restore the divergent suffixes.
use super::qwen_host_tail::HostTail;
use super::{invalid, DenseGraph, DenseSession, Inner, MlaCache, VulkanBackend};
use std::{collections::HashSet, io, mem, sync::{Arc, Mutex, MutexGuard, Weak}};

type Tail = Mutex<TailStorage>;

struct TailStorage {
    device: Vec<MlaCache>,
    host: Option<HostTail>,
}

impl TailStorage {
    fn clear(&mut self) {
        self.host = None;
        for layer in &mut self.device { layer.storage = None; }
    }

    fn restore(&self, inner: &mut Inner, dst: &mut [MlaCache], to: usize, rows: usize, overhead: u64) -> io::Result<bool> {
        match &self.host {
            Some(host) => host.restore(inner, dst, to, rows, overhead),
            None => copy_rows(inner, &self.device, dst, 0, to, rows, overhead),
        }
    }

    fn save(&mut self, inner: &mut Inner, src: &[MlaCache], from: usize, rows: usize, overhead: u64) -> io::Result<()> {
        if rows == 0 { self.clear(); return Ok(()); }
        match HostTail::capture(inner, src, from, rows) {
            Ok(Some(host)) => { self.clear(); self.host = Some(host); return Ok(()); }
            Ok(None) => {}
            // The active bank is intact. A live device can preserve the same
            // rows in device-local storage if host allocation or mapping failed.
            Err(_) => inner.check_device()?,
        }
        inner.stats.qwen_kv_host_fallbacks += 1;
        copy_rows(inner, src, &mut self.device, from, 0, rows, overhead)?;
        self.host = None;
        Ok(())
    }
}

#[derive(Clone)]
pub(super) struct Fork {
    bank: Arc<Mutex<Bank>>,
    tail: Arc<Tail>,
}

struct Bank {
    prefix: usize,
    kv: Vec<MlaCache>,
    // A dropped request needs no suffix backup. The family still owns its prefix.
    active: Option<(Weak<Tail>, usize)>,
}

struct ActiveBank<'a> {
    session: &'a mut DenseSession,
    bank: &'a mut Bank,
}

impl Drop for ActiveBank<'_> {
    fn drop(&mut self) { mem::swap(&mut self.session.kv, &mut self.bank.kv); }
}

fn locked<T>(state: &Mutex<T>) -> MutexGuard<'_, T> {
    state.lock().unwrap_or_else(|p| p.into_inner())
}

fn bytes(kv: &[MlaCache]) -> usize { kv.iter().map(MlaCache::bytes).sum() }

impl Fork {
    pub(super) fn bytes(&self, seen: &mut HashSet<usize>) -> (usize, usize) {
        let bank = if seen.insert(Arc::as_ptr(&self.bank) as usize) { bytes(&locked(&self.bank).kv) } else { 0 };
        let tail = locked(&self.tail);
        (tail.host.as_ref().map_or(0, |h| h.charge(seen)), bank + bytes(&tail.device))
    }

    pub(super) fn truncate(&self, position: usize) {
        let mut bank = locked(&self.bank);
        if bank.active_is(self) {
            if position >= bank.prefix {
                if let Some((_, end)) = &mut bank.active { *end = (*end).min(position); }
            } else {
                bank.active = None;
            }
        }
        if position <= bank.prefix { locked(&self.tail).clear(); }
    }

    pub(super) fn reclaimable(&self) -> usize {
        let bank = if Arc::strong_count(&self.bank) == 1 { bytes(&locked(&self.bank).kv) } else { 0 };
        bank + bytes(&locked(&self.tail).device)
    }
}

// The backend lock orders these small copies and all later graph submissions
// on the same queue. The next generation readback observes the copies.
fn copy_rows(inner: &mut Inner, src: &[MlaCache], dst: &mut [MlaCache], from: usize,
             to: usize, rows: usize, overhead: u64) -> io::Result<bool> {
    if rows == 0 { return Ok(false); }
    if src.len() != dst.len() { return Err(invalid("Qwen KV bank has incompatible layers")); }
    let mut encoder = inner.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("Qwen shared KV transfer"),
    });
    let mut replacements = Vec::with_capacity(dst.len());
    let mut transferred = 0;
    for (src, dst) in src.iter().zip(dst.iter()) {
        let src = src.storage.as_ref().ok_or_else(|| invalid("Qwen shared KV is missing source rows"))?;
        let width = src.row_bytes;
        if (from + rows) as u64 * width > src.buffer.size() {
            return Err(invalid("Qwen KV transfer exceeds its source"));
        }
        let replacement = dst.grow_rows(inner, width, to, to + rows, to + rows, overhead)?;
        let target = replacement.as_ref().or(dst.storage.as_ref()).ok_or_else(|| invalid("Qwen shared KV target missing"))?;
        if to != 0 && replacement.is_some() {
            let old = dst.storage.as_ref().ok_or_else(|| invalid("Qwen shared KV has no prefix"))?;
            encoder.copy_buffer_to_buffer(&old.buffer, 0, &target.buffer, 0, to as u64 * width);
            transferred += to as u64 * width;
        }
        encoder.copy_buffer_to_buffer(&src.buffer, from as u64 * width, &target.buffer, to as u64 * width, rows as u64 * width);
        transferred += rows as u64 * width;
        replacements.push(replacement);
    }
    inner.submit_checked(Some(encoder))?;
    inner.stats.qwen_kv_transfer_submissions += 1;
    inner.stats.qwen_kv_transfer_bytes += transferred;
    let replaced = replacements.iter().any(Option::is_some);
    for (layer, replacement) in dst.iter_mut().zip(replacements) {
        if replacement.is_some() { layer.storage = replacement; }
    }
    Ok(replaced)
}

impl Bank {
    fn active_is(&self, leaf: &Fork) -> bool {
        self.active.as_ref().is_some_and(|(tail, _)| tail.ptr_eq(&Arc::downgrade(&leaf.tail)))
    }

    fn save_active(&mut self, inner: &mut Inner, overhead: u64) -> io::Result<()> {
        if let Some((leaf, end)) = &self.active {
            if let Some(tail) = leaf.upgrade() {
                locked(&tail).save(inner, &self.kv, self.prefix, end - self.prefix, overhead)?;
            }
        }
        self.active = None;
        Ok(())
    }
}

impl VulkanBackend {
    fn empty_bank(&self, layers: usize) -> Vec<MlaCache> {
        (0..layers).map(|_| self.new_mla_cache()).collect()
    }

    pub(super) fn copy_shared_qwen_prefix(&self, src: &DenseSession, dst: &mut DenseSession, rows: usize) -> io::Result<()> {
        let leaf = src.fork.as_ref().expect("shared Qwen source");
        let mut inner = self.lock()?;
        let graph = inner.dense.as_ref().ok_or_else(|| invalid("Qwen shared KV graph unavailable"))?;
        let overhead = inner.stats.weight_bytes + graph.workspace_bytes();
        let bank = locked(&leaf.bank);
        let shared = if bank.active_is(leaf) { rows } else { rows.min(bank.prefix) };
        copy_rows(&mut inner, &bank.kv, &mut dst.kv, 0, 0, shared, overhead)?;
        if rows > shared {
            locked(&leaf.tail).restore(&mut inner, &mut dst.kv, shared, rows - shared, overhead)?;
        }
        Ok(())
    }

    pub(crate) fn share_qwen_prefix(&self, src: &mut DenseSession, dst: &mut DenseSession,
                                    end: usize, positions: usize) -> io::Result<bool> {
        if !src.share_forks || !dst.share_forks || positions < 512 || positions > end { return Ok(false); }
        let mut inner = self.lock()?;
        let graph = inner.dense.as_ref().ok_or_else(|| invalid("Qwen shared KV graph unavailable"))?;
        let overhead = inner.stats.weight_bytes + graph.workspace_bytes();
        let layers = graph.layers.len();
        if src.fork.is_none() {
            let tail = Arc::new(Mutex::new(TailStorage { device: self.empty_bank(layers), host: None }));
            let kv = mem::replace(&mut src.kv, self.empty_bank(layers));
            // Adjacent worker prompts frequently differ by a few tokens at the
            // branch point. A 128-row boundary lets those siblings keep the
            // same bank and copy only their short partial block.
            let prefix = positions / 128 * 128;
            src.fork = Some(Fork { bank: Arc::new(Mutex::new(Bank {
                prefix, kv, active: Some((Arc::downgrade(&tail), end)),
            })), tail });

        }
        let source = src.fork.as_ref().expect("initialized");
        let bank = locked(&source.bank);
        let mut tail = TailStorage { device: self.empty_bank(layers), host: None };
        if positions > bank.prefix {
            let rows = positions - bank.prefix;
            if bank.active_is(source) {
                copy_rows(&mut inner, &bank.kv, &mut tail.device, bank.prefix, 0, rows, overhead)?;
            } else {
                let stored = locked(&source.tail);
                if let Some(host) = &stored.host {
                    tail.host = Some(host.clone());
                } else {
                    copy_rows(&mut inner, &stored.device, &mut tail.device, 0, 0, rows, overhead)?;
                }
            }
        }
        dst.fork = Some(Fork { bank: Arc::clone(&source.bank), tail: Arc::new(Mutex::new(tail)) });
        dst.decode_plan = src.decode_plan.clone();
        dst.kv_binding_generation = src.kv_binding_generation.clone();
        inner.stats.qwen_kv_forks += 1;
        inner.stats.qwen_shared_kv_rows += bank.prefix.min(positions) as u64;
        Ok(true)
    }

    pub(super) fn step_with_qwen_bank(&self, session: &mut DenseSession, inner: &mut Inner, graph: &mut DenseGraph,
                                      start: usize, limit: usize, tokens: &[u32], embedding: &mut [f32],
                                      logits: Option<&mut [f32]>) -> io::Result<()> {
        let Some(leaf) = session.fork.clone() else {
            return graph.step_with_fallback(inner, session, start, limit, tokens, embedding, logits);
        };
        let mut bank = locked(&leaf.bank);
        if start < bank.prefix {
            // A deeper rewind gives this branch its own bank before it can edit
            // a row that an older sibling still considers immutable.
            let overhead = inner.stats.weight_bytes + graph.workspace_bytes();
            copy_rows(inner, &bank.kv, &mut session.kv, 0, 0, start, overhead)?;
            session.fork = None;
            session.detach_decode_plan();
            drop(bank);
            return graph.step_with_fallback(inner, session, start, limit, tokens, embedding, logits);
        }
        let switched = !bank.active_is(&leaf);
        let previous_hits = inner.stats.resident_decode_plan_hits;
        if switched {
            let overhead = inner.stats.weight_bytes + graph.workspace_bytes();
            bank.save_active(inner, overhead)?;
            let prefix = bank.prefix;
            let mut tail = locked(&leaf.tail);
            if tail.restore(inner, &mut bank.kv, prefix, start - prefix, overhead)? {
                session.invalidate_kv_bindings();
            }
            tail.clear();
            inner.stats.qwen_kv_switches += 1;
        }
        bank.active = Some((Arc::downgrade(&leaf.tail), start));
        mem::swap(&mut session.kv, &mut bank.kv);
        let active = ActiveBank { session, bank: &mut bank };
        let result = graph.step_with_fallback(inner, active.session, start, limit, tokens, embedding, logits);
        drop(active);
        if result.is_ok() {
            bank.active = Some((Arc::downgrade(&leaf.tail), start + tokens.len()));
            if switched && inner.stats.resident_decode_plan_hits != previous_hits {
                inner.stats.qwen_kv_switch_plan_hits += 1;
            }
        }
        result
    }
}
