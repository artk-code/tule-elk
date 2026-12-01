//! Vulkan secondary recording for a single synchronous compute encoder.
use ash::vk;
use core::cell::RefCell;

/// CPU-controlled indirect arguments for the marked direct dispatches in one pass.
pub struct IndirectDispatches {
    buffer: vk::Buffer,
    offset: u64,
    groups: [u32; 3],
    positions: Vec<usize>,
}

impl IndirectDispatches {
    pub fn new(
        buffer: vk::Buffer,
        offset: u64,
        groups: [u32; 3],
        mut positions: Vec<usize>,
    ) -> Option<Self> {
        if buffer == vk::Buffer::null()
            || !offset.is_multiple_of(4)
            || positions.is_empty()
            || positions.windows(2).any(|p| p[0] >= p[1])
        {
            return None;
        }
        positions.reverse();
        Some(Self {
            buffer,
            offset,
            groups,
            positions,
        })
    }
}

pub enum DispatchTarget {
    Direct(vk::CommandBuffer),
    Indirect(vk::CommandBuffer, vk::Buffer, u64),
}

struct Mirror {
    device: vk::Device,
    secondary: vk::CommandBuffer,
    primary: vk::CommandBuffer,
    ended: bool,
    invalid: bool,
    dispatches: usize,
    indirect: Option<IndirectDispatches>,
}

std::thread_local! { static MIRROR: RefCell<Option<Mirror>> = const { RefCell::new(None) }; }

/// Mirror one buffer-only compute pass into the caller's already begun secondary.
/// The result counts dispatches only after a supported pass has completed.
///
/// # Safety
/// The primary, secondary and optional indirect buffer belong to the same
/// device and queue family. The caller holds all bound resources and indirect
/// arguments alive through queue completion. When supplied, each marked index
/// identifies a direct dispatch whose CPU-controlled argument buffer contains
/// three device-limit-checked u32 counts, made visible before indirect execution.
/// Validate the returned count before executing the result.
pub unsafe fn mirror_compute_commands<T>(
    device: vk::Device,
    secondary: vk::CommandBuffer,
    indirect: Option<IndirectDispatches>,
    encode: impl FnOnce() -> T,
) -> (T, Option<usize>) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            MIRROR.set(None);
        }
    }
    if MIRROR.with_borrow(Option::is_some) {
        return (encode(), None);
    }
    MIRROR.set(Some(Mirror {
        device,
        secondary,
        primary: vk::CommandBuffer::null(),
        ended: false,
        invalid: false,
        dispatches: 0,
        indirect,
    }));
    let _reset = Reset;
    let output = encode();
    let count = MIRROR.with_borrow(|slot| {
        let m = slot.as_ref()?;
        (m.ended && !m.invalid && m.indirect.as_ref().is_none_or(|i| i.positions.is_empty()))
            .then_some(m.dispatches)
    });
    (output, count)
}

pub fn begin(device: vk::Device, primary: vk::CommandBuffer) {
    MIRROR.with_borrow_mut(|slot| {
        if let Some(m) = slot.as_mut().filter(|m| m.device == device) {
            if m.primary != vk::CommandBuffer::null() {
                m.invalid = true;
            } else {
                m.primary = primary;
            }
        }
    });
}

pub fn end(primary: vk::CommandBuffer) {
    MIRROR.with_borrow_mut(|slot| {
        if let Some(m) = slot.as_mut().filter(|m| m.primary == primary) {
            m.ended = true;
        }
    });
}

/// Reject a pass containing an operation the secondary does not reproduce.
pub fn unsupported(primary: vk::CommandBuffer) {
    MIRROR.with_borrow_mut(|slot| {
        if let Some(m) = slot.as_mut().filter(|m| m.primary == primary && !m.ended) {
            m.invalid = true;
        }
    });
}

pub fn target(primary: vk::CommandBuffer) -> Option<vk::CommandBuffer> {
    MIRROR.with_borrow(|slot| {
        let m = slot.as_ref()?;
        (m.primary == primary && !m.ended && !m.invalid).then_some(m.secondary)
    })
}

pub fn dispatch(primary: vk::CommandBuffer, groups: [u32; 3]) -> Option<DispatchTarget> {
    MIRROR.with_borrow_mut(|slot| {
        let m = slot
            .as_mut()
            .filter(|m| m.primary == primary && !m.ended && !m.invalid)?;
        let index = m.dispatches;
        m.dispatches += 1;
        if let Some(i) = m
            .indirect
            .as_mut()
            .filter(|i| i.positions.last() == Some(&index))
        {
            if i.groups != groups {
                m.invalid = true;
                return None;
            }
            i.positions.pop();
            Some(DispatchTarget::Indirect(m.secondary, i.buffer, i.offset))
        } else {
            Some(DispatchTarget::Direct(m.secondary))
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    #[test]
    fn only_a_single_complete_pass_on_the_same_thread_and_device_is_replayable() {
        let device = vk::Device::from_raw(1);
        let secondary = vk::CommandBuffer::from_raw(2);
        let primary = vk::CommandBuffer::from_raw(3);
        for mode in [
            "ok",
            "other device",
            "missing end",
            "two passes",
            "unsupported",
        ] {
            // The test supplies only bookkeeping calls; no Vulkan API sees these handles.
            let (_, recorded) = unsafe {
                mirror_compute_commands(device, secondary, None, || {
                    assert!(std::thread::spawn(move || target(primary))
                        .join()
                        .unwrap()
                        .is_none());
                    begin(
                        if mode == "other device" {
                            vk::Device::from_raw(9)
                        } else {
                            device
                        },
                        primary,
                    );
                    let _ = dispatch(primary, [1; 3]);
                    if mode == "unsupported" {
                        unsupported(primary);
                    }
                    if mode != "missing end" {
                        end(primary);
                    }
                    if mode == "two passes" {
                        begin(device, primary);
                        end(primary);
                    }
                })
            };
            assert_eq!(recorded, (mode == "ok").then_some(1));
            assert!(target(primary).is_none());
        }
    }

    #[test]
    fn only_named_direct_dispatches_may_use_the_owned_argument_buffer() {
        let device = vk::Device::from_raw(1);
        let secondary = vk::CommandBuffer::from_raw(2);
        let primary = vk::CommandBuffer::from_raw(3);
        let buffer = vk::Buffer::from_raw(4);
        let groups = [4, 180, 1];
        for (positions, actual, expected) in [
            (vec![1], groups, Some(2)),
            (vec![1], [32, 1, 1], None),
            (vec![2], groups, None),
        ] {
            let args = IndirectDispatches::new(buffer, 64, groups, positions).unwrap();
            let (_, result) = unsafe {
                mirror_compute_commands(device, secondary, Some(args), || {
                    begin(device, primary);
                    assert!(matches!(
                        dispatch(primary, [1; 3]),
                        Some(DispatchTarget::Direct(_))
                    ));
                    let target = dispatch(primary, actual);
                    if expected.is_some() {
                        assert!(matches!(target, Some(DispatchTarget::Indirect(c, b, 64))
                            if c == secondary && b == buffer));
                    }
                    end(primary);
                })
            };
            assert_eq!(result, expected);
        }
        assert!(IndirectDispatches::new(buffer, 64, groups, vec![2, 2]).is_none());
        assert!(IndirectDispatches::new(buffer, 65, groups, vec![1]).is_none());
    }
}
