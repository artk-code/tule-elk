//! Vulkan secondary for an already validated, buffer-only Qwen decode pass.
#![allow(unsafe_code)]

use super::super::{checked_device_call, DispatchGroups, Inner, RecordedCommands};
use ash::vk;
use std::{io, sync::Arc};
use wgpu::hal::api::Vulkan;

pub(super) struct Secondary {
    device: ash::Device,
    // The Vulkan device must outlive pool destruction.
    _owner: wgpu::Device,
    pool: vk::CommandPool,
    buffer: vk::CommandBuffer,
    shards: u32,
    indirect: Option<wgpu::Buffer>,
}

impl Drop for Secondary {
    fn drop(&mut self) {
        // Every submitted replay retains the secondary and its descriptors in
        // the wgpu completion callback. A dropped capture was never submitted.
        unsafe { self.device.destroy_command_pool(self.pool, None) };
    }
}

impl Secondary {
    const ARGUMENT_OFFSET: u64 = 64;

    pub(super) fn accepts(&self, shards: u32) -> bool {
        self.dynamic_shards() || self.shards == shards
    }

    pub(super) fn dynamic_shards(&self) -> bool {
        self.indirect.is_some()
    }

    fn allocate(inner: &Inner, shards: u32) -> Option<Self> {
        let hal = unsafe { inner.device.as_hal::<Vulkan>() }?;
        let device = hal.raw_device().clone();
        let create =
            vk::CommandPoolCreateInfo::default().queue_family_index(hal.queue_family_index());
        let pool = unsafe { device.create_command_pool(&create, None) }.ok()?;
        let mut secondary = Self {
            device,
            _owner: inner.device.clone(),
            pool,
            buffer: vk::CommandBuffer::null(),
            shards,
            indirect: None,
        };
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::SECONDARY)
            .command_buffer_count(1);
        secondary.buffer = unsafe { secondary.device.allocate_command_buffers(&alloc) }.ok()?[0];
        let inherit = vk::CommandBufferInheritanceInfo::default();
        // Normal tokens wait for mapped logits before submitting again. A failed
        // map or cancelled caller can leave an earlier submission pending.
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)
            .inheritance_info(&inherit);
        unsafe {
            secondary
                .device
                .begin_command_buffer(secondary.buffer, &begin)
        }
        .ok()?;
        Some(secondary)
    }

    pub(super) fn capture(
        inner: &Inner,
        encoder: wgpu::CommandEncoder,
        commands: Option<&RecordedCommands>,
        shards: u32,
        arguments: Option<(&wgpu::Buffer, [u32; 3])>,
    ) -> io::Result<Option<Arc<Self>>> {
        let Some(mut secondary) = Self::allocate(inner, shards) else {
            eprintln!("Tule Elk Qwen native capture unavailable; using portable dispatch plan");
            inner.submit_checked(Some(encoder))?;
            return Ok(None);
        };
        let dispatches = commands.map_or(0, |commands| commands.operations.len());
        let indirect = arguments
            .zip(commands)
            .and_then(|((buffer, grid), commands)| {
                let positions = commands
                    .operations
                    .iter()
                    .enumerate()
                    .filter_map(|(index, op)| {
                        matches!(op.groups, DispatchGroups::CausalAttention(_)).then_some(index)
                    })
                    .collect();
                let raw_buffer = unsafe { buffer.as_hal::<Vulkan>()?.raw_handle() };
                let capture = tuleelk_vulkan_command_mirror::IndirectDispatches::new(
                    raw_buffer,
                    Self::ARGUMENT_OFFSET,
                    grid,
                    positions,
                )?;
                // The same checked CPU upload supplies the shader uniforms and the
                // three indirect workgroup counts. The queue's transfer executes
                // before this secondary. Vulkan reads these arguments at DRAW_INDIRECT.
                let visibility = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(raw_buffer)
                    .offset(Self::ARGUMENT_OFFSET)
                    .size(12);
                unsafe {
                    secondary.device.cmd_pipeline_barrier(
                        secondary.buffer,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::DRAW_INDIRECT,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[visibility],
                        &[],
                    );
                }
                secondary.indirect = Some(buffer.clone());
                Some(capture)
            });
        // finish() synchronously lowers this one high-level pass on our thread.
        // The primary follows the ordinary wgpu path even if mirroring fails.
        let (main, count) =
            checked_device_call(&inner.device_failed, "Qwen graph capture", || unsafe {
                tuleelk_vulkan_command_mirror::mirror_compute_commands(
                    secondary.device.handle(),
                    secondary.buffer,
                    indirect,
                    || encoder.finish(),
                )
            })?;
        let captured = unsafe { secondary.device.end_command_buffer(secondary.buffer) }.is_ok()
            && count == Some(dispatches)
            && dispatches > 0;
        checked_device_call(&inner.device_failed, "Qwen graph submit", || {
            inner.queue.submit([main])
        })?;
        if !captured {
            eprintln!("Tule Elk Qwen native capture incomplete ({count:?}/{dispatches}); using portable dispatch plan");
        }
        Ok(captured.then(|| Arc::new(secondary)))
    }

    pub(super) fn replay(
        self: &Arc<Self>,
        inner: &Inner,
        commands: &Arc<RecordedCommands>,
        readback: wgpu::CommandEncoder,
    ) -> io::Result<()> {
        let mut replay = inner.device.create_command_encoder(&Default::default());
        // wgpu requires distinct raw and ordinary encoders. They are submitted
        // together in order. Its tracked readback copy lets map_async wait on
        // precisely this submission. Queue writes precede both command buffers.
        let recorded = unsafe {
            replay.as_hal_mut::<Vulkan, _, _>(|raw| {
                let Some(raw) = raw else { return false };
                let primary = raw.raw_handle();
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)];
                self.device.cmd_pipeline_barrier(
                    primary,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
                self.device.cmd_execute_commands(primary, &[self.buffer]);
                self.device.cmd_pipeline_barrier(
                    primary,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
                true
            })
        };
        if !recorded {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "native Qwen recording is unavailable",
            ));
        }
        // Bind groups retain all buffers, and the pipelines retain their
        // layouts. This also protects error paths where mapping fails.
        let retained = (Arc::clone(self), Arc::clone(commands));
        replay.on_submitted_work_done(move || drop(retained));
        checked_device_call(&inner.device_failed, "Qwen reusable graph submit", || {
            inner.queue.submit([replay.finish(), readback.finish()])
        })?;
        Ok(())
    }
}
