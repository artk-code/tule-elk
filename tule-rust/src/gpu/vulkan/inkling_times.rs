//! Optional GPU timestamps. Buffered mode packs query results across submissions
//! and maps them when statistics are requested or the staging page is full.
use super::{Inner, invalid};
use std::{cell::RefCell, io};
use wgpu::{Buffer, BufferUsages, CommandEncoder, ComputePass, Device, QuerySet};

const PAGE_BYTES: u64 = 1 << 20;

struct Event {
    offset: usize,
    count: usize,
    names: &'static [&'static str],
    metadata: serde_json::Value,
}

#[derive(Default)]
struct Batch {
    used: u64,
    events: Vec<Event>,
}

impl Batch {
    fn reserve(&mut self, bytes: u64) -> Option<u64> {
        let next = self.used.checked_add(bytes)?;
        if next > PAGE_BYTES { return None; }
        let offset = self.used;
        self.used = next;
        Some(offset)
    }
}

pub(super) struct Queries {
    queries: QuerySet,
    resolved: Buffer,
    mapped: Buffer,
    page: Option<Buffer>,
    batch: RefCell<Batch>,
}

impl Queries {
    pub(super) fn bytes(&self) -> u64 {
        self.resolved.size() + self.mapped.size() + self.page.as_ref().map_or(0, Buffer::size)
    }

    pub(super) fn new(device: &Device, buffered: bool) -> Self {
        let count = wgpu::QUERY_SET_MAX_QUERIES;
        let bytes = u64::from(count) * 8;
        let buffer = |label, size, usage| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), size, usage, mapped_at_creation: false,
        });
        let readback = BufferUsages::MAP_READ | BufferUsages::COPY_DST;
        Self {
            queries: device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("Inkling compute timestamps"), ty: wgpu::QueryType::Timestamp, count,
            }),
            resolved: buffer("Inkling timestamp results", bytes, BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC),
            mapped: buffer("Inkling timestamp readback", bytes, readback),
            page: buffered.then(|| buffer("Inkling buffered timestamps", PAGE_BYTES, readback)),
            batch: RefCell::default(),
        }
    }

    pub(super) fn flush(&self, inner: &Inner) -> io::Result<()> {
        let Some(page) = &self.page else { return Ok(()) };
        // The backend mutex protects recording, submission and draining. A failed
        // submission may have reserved space without publishing an event.
        let batch = self.batch.take();
        if batch.events.is_empty() { return Ok(()); }
        inner.with_readback(page, batch.used, |bytes| {
            let period = inner.queue.get_timestamp_period();
            for event in batch.events {
                emit(bytes, event, period)?;
            }
            Ok(())
        })
    }
}

fn emit(bytes: &[u8], event: Event, period_ns: f32) -> io::Result<()> {
    let end = event.offset + event.count * 8;
    let range = bytes.get(event.offset..end).ok_or_else(|| invalid("invalid Vulkan timestamp range"))?;
    let mut ticks = range.chunks_exact(8).map(|s| u64::from_le_bytes(s.try_into().unwrap()));
    let first = ticks.next().ok_or_else(|| invalid("empty Vulkan timestamp event"))?;
    let mut last = first;
    let mut durations = Vec::with_capacity(event.count - 1);
    for tick in ticks {
        let delta = tick.checked_sub(last).ok_or_else(|| invalid("Vulkan timestamps were out of order"))?;
        durations.push(delta as f64 * f64::from(period_ns) / 1_000.);
        last = tick;
    }
    let mut entry = event.metadata;
    if event.names.is_empty() {
        entry["dispatch_us"] = serde_json::json!(durations);
    } else {
        if event.names.len() != durations.len() { return Err(invalid("Vulkan timestamp stage count mismatch")); }
        for (name, value) in event.names.iter().zip(durations) { entry[*name] = serde_json::json!(value); }
    }
    entry["start_tick"] = serde_json::json!(first);
    entry["timestamp_period_ns"] = serde_json::json!(period_ns);
    eprintln!("{}", serde_json::json!({"inkling_gpu":entry}));
    Ok(())
}

pub(super) struct Recorder<'a> {
    queries: Option<&'a Queries>,
    count: u32,
    offset: Option<u64>,
}

impl<'a> Recorder<'a> {
    pub(super) fn new(mut queries: Option<&'a Queries>, intervals: usize) -> Self {
        if queries.is_some() && intervals >= wgpu::QUERY_SET_MAX_QUERIES as usize {
            eprintln!("Inkling timestamp group exceeds the query limit ({intervals} dispatches)");
            queries = None;
        }
        Self { queries, count: 0, offset: None }
    }

    pub(super) fn mark(&mut self, pass: &mut ComputePass<'_>) {
        if let Some(q) = self.queries {
            pass.write_timestamp(&q.queries, self.count);
            self.count += 1;
        }
    }

    pub(super) fn resolve(&mut self, encoder: &mut CommandEncoder) {
        if let Some(q) = self.queries {
            let bytes = u64::from(self.count) * 8;
            encoder.resolve_query_set(&q.queries, 0..self.count, &q.resolved, 0);
            if let Some(page) = &q.page {
                self.offset = q.batch.borrow_mut().reserve(bytes);
                if let Some(offset) = self.offset {
                    encoder.copy_buffer_to_buffer(&q.resolved, 0, page, offset, bytes);
                    return;
                }
            }
            encoder.copy_buffer_to_buffer(&q.resolved, 0, &q.mapped, 0, bytes);
        }
    }

    pub(super) fn report(
        self, inner: &Inner, names: &'static [&'static str], describe: impl FnOnce() -> serde_json::Value,
    ) -> io::Result<()> {
        let Some(q) = self.queries else { return Ok(()) };
        let event = Event {
            offset: self.offset.unwrap_or(0) as usize, count: self.count as usize, names, metadata: describe(),
        };
        if self.offset.is_some() {
            q.batch.borrow_mut().events.push(event);
            return Ok(());
        }
        q.flush(inner)?;
        inner.with_readback(&q.mapped, u64::from(self.count)*8, |bytes| {
            emit(bytes, event, inner.queue.get_timestamp_period())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_reservations_cannot_wrap_or_overlap() {
        let mut batch = Batch::default();
        assert_eq!(batch.reserve(24), Some(0));
        assert_eq!(batch.reserve(u64::MAX), None);
        assert_eq!(batch.reserve(PAGE_BYTES - 24), Some(24));
        assert_eq!(batch.reserve(8), None);
        assert_eq!(std::mem::take(&mut batch).used, PAGE_BYTES);
        assert_eq!(batch.reserve(8), Some(0));
    }
}
