//! Immutable canonical snapshots for idle sessions. The device payload uses
//! native bit patterns; this is an in-process cache for a single adapter.
use super::{bad, Convolution, Model, Pages, Session, CHECKPOINT};
use crate::gpu::{InklingDeviceArchive, VulkanBackend};
use half::{f16, slice::HalfFloatSliceExt};
use std::{
    collections::{BTreeSet, HashMap, VecDeque},
    io,
    sync::{Arc, Weak},
};

const RESTORE_CHUNK: usize = 16 << 20;

pub(crate) struct ArchivedSession {
    state: Manifest,
    payload: InklingDeviceArchive,
}

struct Manifest {
    model_id: u64,
    max: usize,
    applied: usize,
    tokens: Vec<u32>,
    last: Vec<f32>,
    logits: Vec<f32>,
    layers: Vec<Layer>,
    records: Vec<Record>,
}

struct Layer {
    keys: Plane,
    values: Plane,
    conv: [History; 4],
}

struct Plane {
    page_size: usize,
    pages: Vec<usize>,
}

struct History {
    live: Vec<usize>,
    checkpoints: Vec<Vec<usize>>,
}

struct Record {
    offset: u64,
    len: usize,
    // A Weak<Vec<_>> can reuse a live fork's allocation without keeping its
    // data alive. A Weak<[f32]> would pin the whole unsized allocation.
    host_kv: Option<Weak<Vec<f16>>>,
}

#[derive(Default)]
struct Writer<'a> {
    parts: Vec<&'a [u8]>,
    records: Vec<Record>,
    tail_ids: HashMap<usize, usize>,
    offset: u64,
}

impl<'a> Writer<'a> {
    fn push(&mut self, bytes: &'a [u8], host_kv: Option<Weak<Vec<f16>>>) -> usize {
        let id = self.records.len();
        self.records.push(Record {
            offset: self.offset,
            len: bytes.len(),
            host_kv,
        });
        self.parts.push(bytes);
        self.offset += bytes.len() as u64;
        id
    }

    fn plane(&mut self, plane: &'a Pages) -> Plane {
        Plane {
            page_size: plane.page_size,
            pages: plane
                .pages
                .iter()
                .map(|p| {
                    self.push(
                        bytemuck::cast_slice(p.as_slice().reinterpret_cast()),
                        Some(Arc::downgrade(p)),
                    )
                })
                .collect(),
        }
    }

    fn tails(&mut self, rows: &'a VecDeque<Arc<[f32]>>) -> Vec<usize> {
        rows.iter()
            .map(|row| {
                let key = row.as_ptr() as usize;
                if let Some(&id) = self.tail_ids.get(&key) {
                    return id;
                }
                let id = self.push(bytemuck::cast_slice(row.as_ref()), None);
                self.tail_ids.insert(key, id);
                id
            })
            .collect()
    }

    fn history(&mut self, conv: &'a Convolution) -> History {
        let checkpoints = conv
            .checkpoints
            .iter()
            .map(|rows| self.tails(rows))
            .collect();
        History {
            checkpoints,
            live: self.tails(&conv.history),
        }
    }
}

impl Session {
    pub(crate) fn archive(&self, gpu: &VulkanBackend) -> io::Result<Option<ArchivedSession>> {
        let (state, parts) = Manifest::capture(self)?;
        Ok(gpu
            .archive_inkling_bytes(&parts)?
            .map(|payload| ArchivedSession { state, payload }))
    }
}

impl ArchivedSession {
    pub(crate) fn device_bytes(&self) -> u64 {
        self.payload.bytes()
    }
    pub(crate) fn host_bytes(&self) -> u64 {
        self.state.host_bytes()
    }
    pub(crate) fn position(&self) -> usize {
        self.state.tokens.len()
    }

    pub(crate) fn restore(&self, gpu: &VulkanBackend, model: &Model) -> io::Result<Session> {
        self.restore_with_position(gpu, model, self.position(), true)
    }

    pub(crate) fn restore_prefix(
        &self,
        gpu: &VulkanBackend,
        model: &Model,
        pos: usize,
    ) -> io::Result<Session> {
        self.restore_with_position(gpu, model, pos, false)
    }

    fn restore_with_position(
        &self,
        gpu: &VulkanBackend,
        model: &Model,
        pos: usize,
        full: bool,
    ) -> io::Result<Session> {
        self.state
            .restore(model, pos, full, |offset, len, consume| {
                if len <= RESTORE_CHUNK {
                    gpu.with_inkling_archive_range(&self.payload, offset, len, consume)
                } else {
                    // An unusually wide single model page can exceed the mapping cap.
                    consume(&gpu.restore_inkling_archive_range(&self.payload, offset, len)?)
                }
            })
    }
}

impl Manifest {
    fn capture(s: &Session) -> io::Result<(Self, Vec<&[u8]>)> {
        if !s.valid || s.applied > s.tokens.len() {
            return Err(bad("invalid Inkling archive position"));
        }
        let mut w = Writer::default();
        let mut layers = Vec::with_capacity(s.caches.len());
        for (cache, &stride) in s.caches.iter().zip(&s.strides) {
            if s.applied.checked_mul(stride) != Some(cache.keys.len)
                || cache.keys.len != cache.values.len
                || cache
                    .conv
                    .iter()
                    .any(|c| c.checkpoints.len() != s.applied / CHECKPOINT)
            {
                return Err(bad("incomplete canonical Inkling cache"));
            }
            layers.push(Layer {
                keys: w.plane(&cache.keys),
                values: w.plane(&cache.values),
                conv: std::array::from_fn(|i| w.history(&cache.conv[i])),
            });
        }
        Ok((
            Self {
                model_id: s.id,
                max: s.max,
                applied: s.applied,
                tokens: s.tokens.clone(),
                last: s.last.clone(),
                logits: s.logits.clone(),
                layers,
                records: w.records,
            },
            w.parts,
        ))
    }

    fn host_bytes(&self) -> u64 {
        fn heap<T>(v: &Vec<T>) -> usize {
            v.capacity() * size_of::<T>()
        }
        let mut total = size_of::<Self>()
            + heap(&self.tokens)
            + heap(&self.last)
            + heap(&self.logits)
            + heap(&self.layers)
            + heap(&self.records);
        for layer in &self.layers {
            total += heap(&layer.keys.pages) + heap(&layer.values.pages);
            for c in &layer.conv {
                total += heap(&c.live)
                    + heap(&c.checkpoints)
                    + c.checkpoints.iter().map(heap).sum::<usize>();
            }
        }
        total as u64
    }

    fn restore(
        &self,
        model: &Model,
        pos: usize,
        full: bool,
        mut read: impl FnMut(u64, usize, &mut dyn FnMut(&[u8]) -> io::Result<()>) -> io::Result<()>,
    ) -> io::Result<Session> {
        if self.model_id != model.id || pos > self.tokens.len() {
            return Err(bad("Inkling archive model or position mismatch"));
        }
        let base = if pos >= self.applied {
            self.applied
        } else {
            pos / CHECKPOINT * CHECKPOINT
        };
        let mut session = model.new_session(self.max)?;
        let mut needed = BTreeSet::new();
        for (layer, &stride) in self.layers.iter().zip(&session.strides) {
            for p in [&layer.keys, &layer.values] {
                needed.extend(p.prefix_ids(base * stride).iter().copied());
            }
            for c in &layer.conv {
                for cp in &c.checkpoints[..base / CHECKPOINT] {
                    needed.extend(cp.iter().copied());
                }
                if base == self.applied {
                    needed.extend(c.live.iter().copied());
                }
            }
        }
        let mut loaded = HashMap::with_capacity(needed.len());
        let mut to_read = Vec::new();
        for id in needed {
            let record = &self.records[id];
            if let Some(page) = record.host_kv.as_ref().and_then(Weak::upgrade) {
                loaded.insert(id, Data::Kv(page));
            } else {
                to_read.push(id);
            }
        }
        // Coalesce adjacent selected records. A short fork never downloads the unused suffix.
        let mut i = 0;
        while i < to_read.len() {
            let start = i;
            let first = self.records[to_read[i]].offset;
            let mut bytes = self.records[to_read[i]].len;
            i += 1;
            while i < to_read.len() {
                let r = &self.records[to_read[i]];
                if r.offset != first + bytes as u64 || bytes.saturating_add(r.len) > RESTORE_CHUNK {
                    break;
                }
                bytes += r.len;
                i += 1;
            }
            read(first, bytes, &mut |buffer| {
                if buffer.len() != bytes {
                    return Err(bad("short Inkling archive read"));
                }
                for &id in &to_read[start..i] {
                    let r = &self.records[id];
                    let at = (r.offset - first) as usize;
                    let slice = &buffer[at..at + r.len];
                    let data = if r.host_kv.is_some() {
                        let values = if let Ok(bits) = bytemuck::try_cast_slice::<u8, u16>(slice) {
                            use half::slice::HalfBitsSliceExt;
                            bits.reinterpret_cast::<f16>().to_vec()
                        } else {
                            slice
                                .chunks_exact(2)
                                .map(|v| f16::from_bits(u16::from_ne_bytes([v[0], v[1]])))
                                .collect()
                        };
                        Data::Kv(Arc::new(values))
                    } else {
                        let rows = if let Ok(words) = bytemuck::try_cast_slice::<u8, f32>(slice) {
                            Arc::from(words)
                        } else {
                            slice
                                .chunks_exact(4)
                                .map(|v| f32::from_ne_bytes(v.try_into().unwrap()))
                                .collect()
                        };
                        Data::Tail(rows)
                    };
                    loaded.insert(id, data);
                }
                Ok(())
            })?;
        }
        for ((c, layer), &stride) in session
            .caches
            .iter_mut()
            .zip(&self.layers)
            .zip(&session.strides)
        {
            let history = |ids: &[usize]| {
                ids.iter()
                    .map(|id| match &loaded[id] {
                        Data::Tail(row) => row.clone(),
                        _ => unreachable!(),
                    })
                    .collect::<VecDeque<_>>()
            };
            let conv = std::array::from_fn(|i| {
                let desc = &layer.conv[i];
                let checkpoints: Vec<_> = desc.checkpoints[..base / CHECKPOINT]
                    .iter()
                    .map(|ids| history(ids))
                    .collect();
                let current = if base == self.applied {
                    history(&desc.live)
                } else {
                    checkpoints.last().cloned().unwrap_or_default()
                };
                Convolution {
                    history: current,
                    checkpoints,
                }
            });
            c.keys = layer.keys.rebuild(base * stride, &loaded);
            c.values = layer.values.rebuild(base * stride, &loaded);
            c.conv = conv;
        }
        session.applied = base;
        session.tokens.extend_from_slice(&self.tokens[..pos]);
        if full || (base == self.applied && base == pos) {
            session.last.copy_from_slice(&self.last);
        }
        if full {
            session.logits.copy_from_slice(&self.logits);
        }
        Ok(session)
    }
}

enum Data {
    Kv(Arc<Vec<f16>>),
    Tail(Arc<[f32]>),
}

impl Plane {
    fn prefix_ids(&self, len: usize) -> &[usize] {
        &self.pages[..len.div_ceil(self.page_size.max(1))]
    }

    fn rebuild(&self, len: usize, loaded: &HashMap<usize, Data>) -> Pages {
        let pages = self
            .prefix_ids(len)
            .iter()
            .map(|id| match &loaded[id] {
                Data::Kv(page) => page.clone(),
                _ => unreachable!(),
            })
            .collect();
        Pages {
            pages,
            len,
            page_size: self.page_size,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Model {
        Model::load(
            &std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("tests/fixtures/native-decoders/inkling2.gguf"),
        )
        .unwrap()
    }

    #[test]
    fn canonical_archive_restores_all_state_and_reads_only_fork_prefix() {
        let model = model();
        let tokens: Vec<_> = (0..239).map(|i| (i * 7 + 3) % 64).collect();
        let mut original = model.new_session(255).unwrap();
        original.prefill_no_logits(&model, &tokens[..238]).unwrap();
        original.eval(&model, tokens[238]).unwrap();
        let (manifest, parts) = Manifest::capture(&original).unwrap();
        let bytes = parts.concat();
        // Restore with all host K/V allocations gone.
        drop(original);
        let mut read_bytes = 0;
        let mut restore = |pos, full| {
            read_bytes = 0;
            manifest
                .restore(&model, pos, full, |off, len, consume| {
                    read_bytes += len;
                    consume(&bytes[off as usize..off as usize + len])
                })
                .map(|s| (s, read_bytes))
        };
        let (mut full, transferred) = restore(239, true).unwrap();
        assert_eq!(transferred, bytes.len());
        let (copy, copy_parts) = Manifest::capture(&full).unwrap();
        assert_eq!(copy_parts.concat(), bytes);
        assert_eq!(full.applied, 239);
        assert_eq!(full.tokens, manifest.tokens);
        assert_eq!(
            copy.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            manifest
                .logits
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(copy.last, manifest.last);
        for pos in [239, 129, 128, 127, 32] {
            let (mut restored, read) = restore(pos, false).unwrap();
            let mut expected = model.new_session(255).unwrap();
            expected.copy_prefix(&model, &full, pos, 255).unwrap();
            if pos < 128 {
                assert_eq!(read, 0);
            }
            if pos == 129 {
                assert!(read < bytes.len());
            }
            assert_eq!(expected.applied, restored.applied);
            assert_eq!(
                expected.eval(&model, 21).unwrap(),
                restored.eval(&model, 21).unwrap()
            );
        }
        full.truncate(131).unwrap(); // pending replay from 128
        let (pending, pages) = Manifest::capture(&full).unwrap();
        let blob = pages.concat();
        let mut restored = pending
            .restore(&model, 131, true, |off, n, consume| {
                consume(&blob[off as usize..off as usize + n])
            })
            .unwrap();
        assert_eq!(restored.applied, 128);
        assert_eq!(
            full.eval(&model, 23).unwrap(),
            restored.eval(&model, 23).unwrap()
        );
        assert!(manifest
            .restore(&model, 239, true, |_, _, consume| consume(&[]))
            .is_err());
    }
    #[test]
    #[ignore = "requires Vulkan device-local archive storage"]
    fn device_archive_resumes_and_forks_after_all_host_sources_drop() {
        let gpu = VulkanBackend::new().unwrap();
        let model = model();
        let mut source = model.new_session(255).unwrap();
        let tokens: Vec<_> = (0..191).map(|i| (i * 7 + 3) % 64).collect();
        source.prefill_no_logits(&model, &tokens).unwrap();
        let archived = source
            .archive(&gpu)
            .unwrap()
            .expect("device archive unavailable");
        assert!(archived.device_bytes() > 0 && archived.host_bytes() > 0);
        assert_eq!(archived.position(), 191);
        let mut expected_fork = model.new_session(255).unwrap();
        expected_fork
            .copy_prefix(&model, &source, 129, 255)
            .unwrap();
        let expected_resume = source.eval(&model, 23).unwrap().to_vec();
        let expected_fork = expected_fork.eval(&model, 42).unwrap().to_vec();
        drop(source);
        let mut restored = archived.restore(&gpu, &model).unwrap();
        assert_eq!(expected_resume, restored.eval(&model, 23).unwrap());
        let mut fork = archived.restore_prefix(&gpu, &model, 129).unwrap();
        assert_eq!(expected_fork, fork.eval(&model, 42).unwrap());
    }
}
