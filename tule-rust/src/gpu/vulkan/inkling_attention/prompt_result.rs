//! A request owns its attention projection and pending host checkpoints until its FFN consumes them.
use super::super::detached_readback::DetachedMap;
use super::super::{VulkanBackend, buffer_range, consume_readback};
use super::full_kv_io::{InklingDeviceKvOutput, KvLayout};
use std::{
    io,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};
use wgpu::{Buffer, BufferUsages, Device, SubmissionIndex};

struct Allocation {
    buffer: Buffer,
    bytes: Arc<AtomicU64>,
}

impl Drop for Allocation {
    fn drop(&mut self) {
        self.bytes.fetch_sub(self.buffer.size(), Ordering::Relaxed);
    }
}

#[derive(Default)]
pub(in crate::gpu::vulkan) struct OutputPool {
    spare: Mutex<Option<Allocation>>,
    bytes: Arc<AtomicU64>,
}

impl OutputPool {
    pub(in crate::gpu::vulkan) fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }

    pub(in crate::gpu::vulkan) fn acquire(self: &Arc<Self>, device: &Device, size: u64) -> Option<Output> {
        let reuse = self
            .spare
            .lock()
            .ok()
            .and_then(|mut slot| slot.take())
            .filter(|old| old.buffer.size() >= size);
        let allocation = if let Some(old) = reuse {
            old
        } else {
            let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Inkling retained prompt projection"),
                size,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            if pollster::block_on(scope.pop()).is_some() {
                return None;
            }
            self.bytes.fetch_add(buffer.size(), Ordering::Relaxed);
            Allocation {
                buffer,
                bytes: self.bytes.clone(),
            }
        };
        Some(Output {
            allocation: Some(allocation),
            pool: self.clone(),
            size,
        })
    }
}

pub(in crate::gpu::vulkan) struct Output {
    allocation: Option<Allocation>,
    pool: Arc<OutputPool>,
    size: u64,
}

impl Output {
    pub(in crate::gpu::vulkan) fn buffer(&self) -> &Buffer {
        &self.allocation.as_ref().unwrap().buffer
    }
    pub(super) fn binding(&self) -> wgpu::BindingResource<'_> {
        buffer_range(self.buffer(), 0, self.size)
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        if let Ok(mut spare) = self.pool.spare.lock() {
            if spare
                .as_ref()
                .is_none_or(|a| a.buffer.size() < self.buffer().size())
            {
                *spare = self.allocation.take();
            }
        }
    }
}

// The largest consumer result is two full activation planes and 128 u32 route counts.
pub(super) fn joined_capacity(checkpoints: u64, output: u64, limit: u64) -> Option<u64> {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    if !*ENABLED.get_or_init(|| {
        crate::inkling::prompt_scheduling_stage("TULEELK_INKLING_PROMPT_BRIDGE_JOIN_MAP")
    }) {
        return None;
    }
    let capacity = checkpoints
        .checked_add(output.checked_mul(2)?)?
        .checked_add(128 * 4)?;
    // DetachedMaps rounds its allocation up to a power of two.
    (capacity.checked_next_power_of_two()? <= limit).then_some(capacity)
}

pub(crate) struct InklingPromptAttention {
    pub(super) output: Output,
    pub(super) checkpoints: DetachedMap,
    pub(super) submission: SubmissionIndex,
    pub(super) layout: KvLayout,
    pub(super) o_tail_bytes: u64,
    pub(super) joined_capacity: Option<u64>,
    pub(super) joined: OnceLock<(InklingDeviceKvOutput, Vec<f32>)>,
}

impl InklingPromptAttention {
    pub(in crate::gpu::vulkan) fn binding(&self) -> wgpu::BindingResource<'_> {
        self.output.binding()
    }
    pub(in crate::gpu::vulkan) fn bytes(&self) -> u64 {
        self.output.size
    }

    fn checkpoint_bytes(&self) -> u64 {
        self.layout.extra_bytes() + self.o_tail_bytes
    }

    /// The attention submission fills a prefix. The expert submission can append
    /// its own results to the same unmapped request-owned buffer in queue order.
    pub(in crate::gpu::vulkan) fn joined_readback(
        &self,
        extra_bytes: u64,
    ) -> Option<(&Buffer, u64)> {
        let prefix = self.checkpoint_bytes();
        (prefix.checked_add(extra_bytes)? <= self.joined_capacity?)
            .then_some((&self.checkpoints.buffer, prefix))
    }

    pub(in crate::gpu::vulkan) fn accept_joined(&self, prefix: &[u8]) -> io::Result<()> {
        let mut tails = vec![0.; (self.o_tail_bytes / 4) as usize];
        let mut host = InklingDeviceKvOutput::default();
        self.layout.unpack(prefix, &mut tails, &mut host)?;
        self.joined
            .set((host, tails))
            .map_err(|_| io::Error::other("duplicate Inkling prompt checkpoint read"))
    }

    /// Keep the host KV and all convolution checkpoints canonical. A declined FFN
    /// additionally requests every raw O row to continue on the original host path.
    pub(crate) fn finish(
        mut self,
        gpu: &VulkanBackend,
        host: &mut InklingDeviceKvOutput,
        raw_fallback: Option<&mut Vec<f32>>,
    ) -> io::Result<Vec<f32>> {
        if let Some((checkpoint, tails)) = self.joined.take().filter(|_| raw_fallback.is_none()) {
            *host = checkpoint;
            gpu.lock()?.detached_readbacks.recycle(self.checkpoints);
            return Ok(tails);
        }
        let checkpoint_bytes = self.checkpoint_bytes();
        let mut inner = gpu.lock()?;
        let fallback = if let Some(out) = raw_fallback {
            let size = self.bytes();
            let device = inner.device.clone();
            let map = inner.detached_readbacks.acquire(&device, size);
            let mut encoder = device.create_command_encoder(&Default::default());
            encoder.copy_buffer_to_buffer(self.output.buffer(), 0, &map.buffer, 0, size);
            let submission = super::super::checked_device_call(
                &inner.device_failed,
                "prompt projection fallback submit",
                || inner.queue.submit(Some(encoder.finish())),
            )?;
            inner.stats.readbacks += 1;
            inner.stats.activation_readback_bytes += size;
            Some((map, submission, out))
        } else {
            None
        };
        inner.stats.readbacks += 1;
        let device = inner.device.clone();
        let failed = inner.device_failed.clone();
        drop(inner);

        let mut tails = vec![0.; (self.o_tail_bytes / 4) as usize];
        host.prior_expert.clear();
        consume_readback(
            &device,
            &failed,
            &self.checkpoints.buffer,
            checkpoint_bytes,
            Some(self.submission),
            |mapped| self.layout.unpack(mapped, &mut tails, host),
        )?;
        if let Some((map, submission, out)) = fallback {
            let size = self.output.size;
            out.resize((size / 4) as usize, 0.);
            consume_readback(
                &device,
                &failed,
                &map.buffer,
                size,
                Some(submission),
                |mapped| super::super::copy_readback_rows(mapped, &mut [out]),
            )?;
            gpu.lock()?.detached_readbacks.recycle(map);
        }
        gpu.lock()?.detached_readbacks.recycle(self.checkpoints);
        Ok(tails)
    }
}

// Exercise the joined map protocol without loading a complete expert checkpoint.
#[cfg(test)]
impl InklingPromptAttention {
    pub(crate) fn test_joined_consumer(&self, gpu: &VulkanBackend) -> io::Result<bool> {
        let data = [179u8; 16];
        let Some((buffer, offset)) = self.joined_readback(data.len() as u64) else {
            return Ok(false);
        };
        let mut inner = gpu.lock()?;
        inner.queue.write_buffer(buffer, offset, &data);
        inner.submit_checked(None)?;
        inner.with_readback(buffer, offset + data.len() as u64, |mapped| {
            let (prefix, suffix) = mapped.split_at(offset as usize);
            assert_eq!(suffix, &data);
            self.accept_joined(prefix)
        })?;
        inner.stats.readbacks += 1;
        Ok(true)
    }
}
