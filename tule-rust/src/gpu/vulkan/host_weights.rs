//! Vulkan's host-visible device-local memory still charges the VRAM heap.
//! Allocate immutable shared weights in the non-device-local heap explicitly.
#![allow(unsafe_code)]

use super::{device_error, invalid};
use ash::vk;
use std::{cmp::Reverse, io, ptr::NonNull};
use wgpu::hal::{api::Vulkan, vulkan::Device as HalDevice};

fn memory_properties(device: &HalDevice) -> vk::PhysicalDeviceMemoryProperties {
    // Both handles belong to the live wgpu device borrowed by the caller.
    unsafe {
        device
            .shared_instance()
            .raw_instance()
            .get_physical_device_memory_properties(device.raw_physical_device())
    }
}

fn host_memory_type(
    properties: &vk::PhysicalDeviceMemoryProperties,
    permitted: u32,
) -> Option<(u32, vk::MemoryPropertyFlags)> {
    properties
        .memory_types_as_slice()
        .iter()
        .enumerate()
        .filter(|(index, ty)| {
            permitted & (1u32 << index) != 0
                && ty.property_flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                // RADV exposes extra shared types that bypass the GPU's L2.
                // Immutable weight banks benefit from the ordinary cached types.
                && !ty.property_flags.intersects(
                    vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD
                        | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD,
                )
                && !properties.memory_heaps[ty.heap_index as usize]
                    .flags
                    .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        })
        .max_by_key(|(index, ty)| {
            let flags = ty.property_flags;
            (
                flags.contains(vk::MemoryPropertyFlags::HOST_CACHED),
                flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT),
                Reverse(*index),
            )
        })
        .map(|(index, ty)| (index as u32, ty.property_flags))
}

pub(super) fn supported(device: &wgpu::Device) -> bool {
    if !device.features().contains(wgpu::Features::MAPPABLE_PRIMARY_BUFFERS) {
        return false;
    }
    // The guard pins the device while its memory types are queried.
    unsafe { device.as_hal::<Vulkan>() }.is_some_and(|hal| {
        host_memory_type(&memory_properties(&hal), u32::MAX).is_some()
    })
}

/// Remaining bytes in a device-local heap and the heap used by mapped weights.
/// Drivers without EXT_memory_budget expose capacity as an upper bound.
pub(super) fn heap_limits(device: &wgpu::Device) -> io::Result<(u64, u64)> {
    // The borrowed wgpu device pins the physical-device and instance handles.
    let hal = unsafe { device.as_hal::<Vulkan>() }
        .ok_or_else(|| device_error("Vulkan heap information requires a Vulkan device"))?;
    let instance = hal.shared_instance();
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let measured = instance.instance_api_version() >= vk::API_VERSION_1_1
        && hal.enabled_device_extensions().contains(&ash::ext::memory_budget::NAME);
    let properties = if measured {
        let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        // The enabled extension owns the live output structure for this query.
        unsafe { instance.raw_instance().get_physical_device_memory_properties2(hal.raw_physical_device(), &mut props) };
        props.memory_properties
    } else {
        memory_properties(&hal)
    };
    let available = |i: usize| {
        let size = properties.memory_heaps[i].size;
        if measured { size.min(budget.heap_budget[i]).saturating_sub(budget.heap_usage[i]) } else { size }
    };
    let local = properties.memory_heaps_as_slice().iter().enumerate()
        .filter(|(_, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
        .map(|(i, _)| available(i)).max().unwrap_or(0);
    let host = host_memory_type(&properties, u32::MAX)
        .map_or(0, |(i, _)| available(properties.memory_types[i as usize].heap_index as usize));
    Ok((local, host))
}

struct Allocation {
    device: ash::Device,
    buffer: vk::Buffer,
    memory: Option<vk::DeviceMemory>,
}

impl Drop for Allocation {
    fn drop(&mut self) {
        // Before import this allocation has never been used by the GPU.
        // After import wgpu invokes the owner only after the buffer retires.
        unsafe {
            self.device.destroy_buffer(self.buffer, None);
            if let Some(memory) = self.memory {
                self.device.free_memory(memory, None);
            }
        }
    }
}

/// A copy-only, immutable archive lives in a Vulkan device-local heap even on UMA.
pub(super) fn archive_buffer(
    device: &wgpu::Device,
    size: u64,
    room: u64,
) -> io::Result<Option<(wgpu::Buffer, u64)>> {
    let descriptor = wgpu::BufferDescriptor {
        label: Some("Inkling idle worker archive"),
        size,
        usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    };
    let (allocation, charged) = {
        // Hold the native device guard while creating and binding its private buffer.
        let hal = unsafe { device.as_hal::<Vulkan>() }
            .ok_or_else(|| device_error("worker archives require Vulkan"))?;
        let raw = hal.raw_device();
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { raw.create_buffer(&info, None) }
            .map_err(|e| device_error(format!("Vulkan archive buffer creation failed: {e}")))?;
        let mut allocation = Allocation { device: raw.clone(), buffer, memory: None };
        let requirements = unsafe { raw.get_buffer_memory_requirements(buffer) };
        if requirements.size > room {
            return Ok(None);
        }
        let properties = memory_properties(&hal);
        let Some((index, _)) = properties.memory_types_as_slice().iter().enumerate().find(|(i, ty)| {
            requirements.memory_type_bits & (1u32 << i) != 0
                && ty.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
                && !ty.property_flags.intersects(vk::MemoryPropertyFlags::PROTECTED
                    | vk::MemoryPropertyFlags::LAZILY_ALLOCATED
                    | vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD
                    | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD)
                && properties.memory_heaps[ty.heap_index as usize].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
        }) else { return Ok(None) };
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(index as u32);
        let memory = match unsafe { raw.allocate_memory(&info, None) } {
            Ok(memory) => memory,
            Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY) => return Ok(None),
            Err(e) => return Err(device_error(format!("Vulkan archive allocation failed: {e}"))),
        };
        allocation.memory = Some(memory);
        unsafe { raw.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|e| device_error(format!("Vulkan archive binding failed: {e}")))?;
        (allocation, requirements.size)
    };
    // The imported buffer has matching usage and size. All bytes (including final
    // padding) are initialized on the queue before the archive becomes observable.
    let buffer = unsafe {
        wgpu::hal::vulkan::Buffer::from_raw_externally_owned(
            allocation.buffer, Box::new(move || drop(allocation)),
        )
    };
    Ok(Some((unsafe { device.create_buffer_from_hal::<Vulkan>(buffer, &descriptor) }, charged)))
}

struct Mapping<'a> {
    device: &'a ash::Device,
    memory: vk::DeviceMemory,
}

impl Drop for Mapping<'_> {
    fn drop(&mut self) {
        // This mapping is created once, while the buffer is still private.
        unsafe { self.device.unmap_memory(self.memory) }
    }
}

fn allocation_error(operation: &str, error: vk::Result) -> io::Error {
    device_error(format!("Vulkan shared weight {operation} failed: {error}"))
}

/// Fill a write-only mapping directly from the source in bounded host chunks.
pub(super) fn fill_from_weights(
    weights: &dyn crate::weight_source::WeightSource,
    offset: usize,
    bytes: usize,
    staging: &mut Vec<u8>,
    mut target: wgpu::WriteOnly<'_, [u8]>,
) -> io::Result<()> {
    if bytes > target.len() {
        return Err(invalid("short mapped weight destination"));
    }
    let chunk = bytes.min(1 << 20);
    if chunk == 0 { return Err(invalid("empty mapped weight matrix")); }
    if chunk > staging.len() {
        staging.try_reserve_exact(chunk - staging.len())
            .map_err(|e| io::Error::new(io::ErrorKind::OutOfMemory, e))?;
        staging.resize(chunk, 0);
    }
    for start in (0..bytes).step_by(chunk) {
        let len = (bytes - start).min(chunk);
        weights.read_into(offset.checked_add(start).ok_or_else(|| invalid("mapped weight offset overflow"))?,
            &mut staging[..len])?;
        target.slice(start..start + len).copy_from_slice(&staging[..len]);
    }
    target.slice(bytes..).fill(0);
    Ok(())
}

pub(super) fn buffer(
    device: &wgpu::Device,
    bytes: usize,
    fill: impl FnOnce(wgpu::WriteOnly<'_, [u8]>) -> io::Result<()>,
) -> io::Result<wgpu::Buffer> {
    let padded = bytes
        .checked_add(3)
        .map(|size| size & !3)
        .filter(|&size| size != 0 && size <= isize::MAX as usize)
        .ok_or_else(|| invalid("invalid shared weight allocation size"))?;
    let descriptor = wgpu::BufferDescriptor {
        label: Some("Tule Elk GPU-readable shared weight bank"),
        size: padded as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    };

    // The native buffer originates from this device and stays private while
    // its entire logical size is filled. No native mapping escapes this block.
    let allocation = {
        let hal = unsafe { device.as_hal::<Vulkan>() }
            .ok_or_else(|| device_error("shared expert weights require a Vulkan device"))?;
        let raw = hal.raw_device();
        let info = vk::BufferCreateInfo::default()
            .size(descriptor.size)
            .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = unsafe { raw.create_buffer(&info, None) }
            .map_err(|error| allocation_error("buffer creation", error))?;
        let mut allocation = Allocation { device: raw.clone(), buffer, memory: None };
        let requirements = unsafe { raw.get_buffer_memory_requirements(buffer) };
        let (index, flags) = host_memory_type(&memory_properties(&hal), requirements.memory_type_bits)
            .ok_or_else(|| device_error("Vulkan exposes no shared heap for storage buffers"))?;
        let info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(index);
        let memory = unsafe { raw.allocate_memory(&info, None) }
            .map_err(|error| allocation_error("allocation", error))?;
        allocation.memory = Some(memory);
        unsafe { raw.bind_buffer_memory(buffer, memory, 0) }
            .map_err(|error| allocation_error("binding", error))?;
        {
            let ptr = unsafe { raw.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }
                .map_err(|error| allocation_error("mapping", error))?;
            let _mapping = Mapping { device: raw, memory };
            let ptr = NonNull::new(ptr.cast::<u8>())
                .ok_or_else(|| device_error("Vulkan returned a null shared weight mapping"))?;
            let target = NonNull::slice_from_raw_parts(ptr, padded);
            // No alias of the mapped logical range exists. Its owner
            // guarantees writes are valid until fill returns.
            fill(unsafe { wgpu::WriteOnly::new(target) })?;
            if !flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT) {
                let range = vk::MappedMemoryRange::default()
                    .memory(memory)
                    .offset(0)
                    .size(vk::WHOLE_SIZE);
                unsafe { raw.flush_mapped_memory_ranges(&[range]) }
                    .map_err(|error| allocation_error("flush", error))?;
            }
        }
        allocation
    };

    // The drop callback owns both native handles until all wgpu references
    // retire. The initialized buffer has precisely the advertised usage.
    let buffer = unsafe {
        wgpu::hal::vulkan::Buffer::from_raw_externally_owned(
            allocation.buffer,
            Box::new(move || drop(allocation)),
        )
    };
    Ok(unsafe { device.create_buffer_from_hal::<Vulkan>(buffer, &descriptor) })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mapped_weights_use_bounded_reads_and_zero_padding() {
        use crate::weight_source::WeightSource;
        use std::borrow::Cow;

        struct Source;
        impl WeightSource for Source {
            fn read_range(&self, _: usize, _: usize) -> io::Result<Cow<'_, [u8]>> {
                panic!("mapped uploads must use caller-owned staging")
            }
            fn read_into(&self, offset: usize, bytes: &mut [u8]) -> io::Result<()> {
                assert!(bytes.len() <= 1 << 20);
                for (i, b) in bytes.iter_mut().enumerate() { *b = (offset + i) as u8; }
                Ok(())
            }
        }
        let bytes = (1 << 20) + 1;
        let mut mapping = vec![0xff; bytes + 3];
        let mut staging = Vec::new();
        // Exclusive, initialized backing storage lives throughout the fill.
        let target = unsafe { wgpu::WriteOnly::new(NonNull::from(mapping.as_mut_slice())) };
        fill_from_weights(&Source, 15, bytes, &mut staging, target).unwrap();
        assert_eq!(staging.len(), 1 << 20);
        assert!(mapping[..bytes].iter().enumerate().all(|(i, &v)| v == (i + 15) as u8));
        assert_eq!(mapping[bytes..], [0, 0, 0]);
    }

    #[test]
    fn shared_weights_use_the_first_cached_gpu_memory_type() {
        let cpu_flags = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED;
        let l2_bypass = vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD
            | vk::MemoryPropertyFlags::DEVICE_UNCACHED_AMD;
        let mut properties = vk::PhysicalDeviceMemoryProperties {
            memory_type_count: 4,
            memory_heap_count: 2,
            ..Default::default()
        };
        properties.memory_heaps[0].flags = vk::MemoryHeapFlags::DEVICE_LOCAL;
        properties.memory_types[0] = vk::MemoryType { property_flags: cpu_flags, heap_index: 0 };
        properties.memory_types[1] = vk::MemoryType { property_flags: cpu_flags, heap_index: 1 };
        properties.memory_types[2] = properties.memory_types[1];
        properties.memory_types[3] = vk::MemoryType {
            property_flags: cpu_flags | l2_bypass,
            heap_index: 1,
        };

        assert_eq!(host_memory_type(&properties, 0b1111), Some((1, cpu_flags)));
        assert_eq!(host_memory_type(&properties, 0b1101), Some((2, cpu_flags)));
        assert_eq!(host_memory_type(&properties, 0b1001), None);
    }
}
