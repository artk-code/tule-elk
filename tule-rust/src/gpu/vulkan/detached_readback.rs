use std::sync::Arc;
use wgpu::{Buffer, Device};

// A submission owns its host-visible destination through the map and unmap.
#[derive(Default)]
pub(super) struct DetachedMaps {
    spare: Vec<DetachedMap>,
    charged: Arc<std::sync::atomic::AtomicU64>,
}

pub(super) struct DetachedMap {
    pub(super) buffer: Buffer,
    charged: Arc<std::sync::atomic::AtomicU64>,
}

impl Drop for DetachedMap {
    fn drop(&mut self) {
        self.charged.fetch_sub(self.buffer.size(), std::sync::atomic::Ordering::Relaxed);
    }
}

impl DetachedMaps {
    pub(super) fn bytes(&self) -> u64 {
        self.charged.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub(super) fn acquire(&mut self, device: &Device, size: u64) -> DetachedMap {
        if let Some(index) = self.spare.iter().position(|m| m.buffer.size() >= size) {
            return self.spare.swap_remove(index);
        }
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Inkling concurrent activation readback"),
            size: size.next_power_of_two(), usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        self.charged.fetch_add(buffer.size(), std::sync::atomic::Ordering::Relaxed);
        DetachedMap { buffer, charged: self.charged.clone() }
    }

    pub(super) fn recycle(&mut self, buffer: DetachedMap) {
        if self.spare.len() < 3 {
            self.spare.push(buffer);
        } else if let Some(smallest) = self.spare.iter_mut().min_by_key(|m| m.buffer.size()) {
            if smallest.buffer.size() < buffer.buffer.size() { *smallest = buffer; }
        }
    }
}
