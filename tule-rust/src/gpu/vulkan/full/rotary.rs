use super::{buffer, device_error, invalid, memory_headroom, Inner};
use std::{io, num::NonZeroU64, ops::Range, sync::atomic::Ordering};
use wgpu::{Buffer, BufferUsages as Usage};

pub(in crate::gpu::vulkan) const ROTARY_ROWS: usize = 4096;

pub(in crate::gpu::vulkan) struct RotaryWindow {
    pub buffer: Buffer,
    inverse: Vec<f32>,
    positions: Range<usize>,
    context: usize,
}

pub(in crate::gpu::vulkan) struct RotaryStep {
    pub offset: u32,
    pub uploaded_bytes: u64,
    pub binding_changed: bool,
}

fn replacement(
    resident: &Range<usize>,
    needed: &Range<usize>,
    context: usize,
) -> Option<Range<usize>> {
    if resident.start <= needed.start && needed.end <= resident.end {
        return None;
    }
    let length = resident.len().max(needed.len());
    let start = needed.start.min(context - length);
    Some(start..start + length)
}

impl RotaryWindow {
    pub(in crate::gpu::vulkan) fn new(
        inner: &Inner,
        inverse: &[f32],
        context: usize,
        initial_bytes: u64,
    ) -> io::Result<Self> {
        let window = Self {
            buffer: buffer(
                inner,
                "Vulkan resident rotary factors",
                initial_bytes,
                Usage::STORAGE | Usage::COPY_DST,
            )?,
            inverse: inverse.to_vec(),
            positions: 0..context.min(ROTARY_ROWS),
            context,
        };
        window.upload(inner, &window.buffer, &window.positions)?;
        Ok(window)
    }

    pub(in crate::gpu::vulkan) fn cover(
        &mut self,
        inner: &Inner,
        needed: Range<usize>,
        graph_bytes: u64,
    ) -> io::Result<RotaryStep> {
        let width = self.inverse.len() * 2;
        let mut uploaded_bytes = 0;
        let mut binding_changed = false;
        if let Some(replacement) = replacement(&self.positions, &needed, self.context) {
            let new_buffer = if replacement.len() > self.positions.len() {
                let bytes = inner.activation_bytes(width, replacement.len())?;
                if inner.memory_target.is_some_and(|target| {
                    graph_bytes.saturating_add(bytes)
                        > target.saturating_sub(
                            memory_headroom(target) + inner.kv_bytes.load(Ordering::Relaxed),
                        )
                }) {
                    return Err(invalid(
                        "GLM rotary window growth exceeds the GPU VRAM target",
                    ));
                }
                // Drain users of the previous buffer before replacing its binding.
                inner.submit_checked(None)?;
                inner.wait_for_queue()?;
                Some(buffer(
                    inner,
                    "Vulkan resident rotary factors",
                    bytes,
                    Usage::STORAGE | Usage::COPY_DST,
                )?)
            } else {
                None
            };
            // Queue writes follow earlier graph submissions using this buffer and
            // precede the submission that uses the new offsets.
            self.upload(
                inner,
                new_buffer.as_ref().unwrap_or(&self.buffer),
                &replacement,
            )?;
            if let Some(buffer) = new_buffer {
                self.buffer = buffer;
                binding_changed = true;
            }
            self.positions = replacement;
            uploaded_bytes = self.buffer.size();
        }
        Ok(RotaryStep {
            offset: ((needed.start - self.positions.start) * width) as u32,
            uploaded_bytes,
            binding_changed,
        })
    }

    fn upload(&self, inner: &Inner, target: &Buffer, positions: &Range<usize>) -> io::Result<()> {
        let size = NonZeroU64::new(target.size())
            .ok_or_else(|| invalid("empty GLM rotary factor buffer"))?;
        let row_bytes = self.inverse.len() * 8;
        debug_assert_eq!(size.get(), (positions.len() * row_bytes) as u64);

        // One staging allocation and write prevents a partial refill from
        // overwriting a window whose bounds still describe the old positions.
        let device = &inner.device;
        let internal_scope = device.push_error_scope(wgpu::ErrorFilter::Internal);
        let allocation_scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let validation_scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let staged = inner
            .queue
            .write_buffer_with(target, 0, size)
            .map(|mut view| {
                let (pairs, _) = view.slice(..).into_chunks::<8>();
                let angles = positions.clone().flat_map(|position| {
                    self.inverse.iter().map(move |frequency| {
                        (position as f32 * frequency).sin_cos()
                    })
                });
                for (dst, (sine, cosine)) in pairs.into_iter().zip(angles) {
                    let mut pair = [0; 8];
                    pair[..4].copy_from_slice(&cosine.to_le_bytes());
                    pair[4..].copy_from_slice(&sine.to_le_bytes());
                    dst.write(pair);
                }
            });
        let validation = pollster::block_on(validation_scope.pop());
        let allocation = pollster::block_on(allocation_scope.pop());
        let internal = pollster::block_on(internal_scope.pop());
        if let Some(error) = validation.or(allocation).or(internal) {
            return Err(device_error(format!(
                "failed to upload GLM rotary factors ({error})"
            )));
        }
        staged.ok_or_else(|| device_error("could not stage GLM rotary factors"))
    }
}

#[cfg(test)]
mod tests {
    use super::replacement;

    #[test]
    fn rotary_window_replacement_covers_crossings_and_rewind() {
        let context = 202752;
        assert_eq!(replacement(&(0..4096), &(4095..4096), context), None);
        assert_eq!(
            replacement(&(0..4096), &(4000..4128), context),
            Some(4000..8096)
        );
        assert_eq!(
            replacement(&(4000..8096), &(8095..8097), context),
            Some(8095..12191)
        );
        assert_eq!(
            replacement(&(8095..12191), &(35..38), context),
            Some(35..4131)
        );
        assert_eq!(
            replacement(&(35..4131), &(202751..202752), context),
            Some(198656..202752)
        );
        assert_eq!(
            replacement(&(0..4096), &(16384..24576), context),
            Some(16384..24576)
        );
    }
}
