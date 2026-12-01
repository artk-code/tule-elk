use std::time::{Duration, Instant};

#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn thread_cpu() -> Option<Duration> {
    let mut stamp = std::mem::MaybeUninit::uninit();
    // clock_gettime initializes both fields on success. This clock belongs to
    // the calling inference thread and excludes time blocked on the GPU.
    if unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, stamp.as_mut_ptr()) } != 0 {
        return None;
    }
    let stamp = unsafe { stamp.assume_init() };
    Some(Duration::new(
        stamp.tv_sec.try_into().ok()?,
        stamp.tv_nsec.try_into().ok()?,
    ))
}

#[cfg(not(target_os = "linux"))]
fn thread_cpu() -> Option<Duration> {
    None
}

pub(super) struct Clock {
    wall: Instant,
    cpu: Option<Duration>,
}

pub(super) struct Elapsed {
    pub wall_ms: f64,
    pub thread_ms: Option<f64>,
}

impl Clock {
    pub fn now() -> Self {
        Self {
            wall: Instant::now(),
            cpu: thread_cpu(),
        }
    }

    pub fn elapsed(self) -> Elapsed {
        Elapsed {
            wall_ms: self.wall.elapsed().as_secs_f64() * 1000.,
            thread_ms: self
                .cpu
                .and_then(|start| thread_cpu()?.checked_sub(start))
                .map(|cpu| cpu.as_secs_f64() * 1000.),
        }
    }

    pub fn thread_ms_since(&self, prior: &Self) -> Option<f64> {
        Some(self.cpu?.checked_sub(prior.cpu?)?.as_secs_f64() * 1000.)
    }
}
