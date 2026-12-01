//! Admit bounded resident Inkling sessions and schedule exclusive prefills or ready decoders.
//! Each request owns its own KV, sampling and stream state.
use super::ApiError;
use crate::{engine::Model, runtime::SchedulePoint};
use axum::http::StatusCode;
use std::{cell::{Cell, RefCell}, sync::Arc, time::{Duration, Instant}};
use tokio::sync::{mpsc, OwnedSemaphorePermit, Semaphore};

pub(super) const MAX_QUEUED_REQUESTS: usize = 64;
const INKLING_SLOTS: usize = 3;
const DECODE_QUANTUM: usize = 8;

#[derive(Clone)]
pub(super) struct InferenceQueue {
    admitted: Arc<Semaphore>,
    prefills: Arc<Semaphore>,
    residents: Arc<Semaphore>,
    worker: Arc<Semaphore>,
    slots: usize,
    decode_workers: u32,
}

impl InferenceQueue {
    pub(super) fn for_model(model: &Model) -> Self {
        let slots = if matches!(model, Model::Inkling(_)) {
            match std::env::var("TULEELK_INKLING_SERVING_SLOTS").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("3") => INKLING_SLOTS,
                Ok("1") => 1,
                Ok("2") => 2,
                _ => {
                    eprintln!("Invalid TULEELK_INKLING_SERVING_SLOTS, expected 1, 2 or 3; using one session");
                    1
                }
            }
        } else {
            1
        };
        let overlap = slots >= 2 && matches!(model, Model::Inkling(m) if m.supports_decode_overlap())
            && std::env::var_os("TULEELK_INKLING_DECODE_WORKERS").is_none_or(|v| v == "2");
        let decode_workers = if overlap { 2 } else { 1 };
        Self::with_workers(slots, decode_workers)
    }

    #[cfg(test)]
    pub(super) fn new(slots: usize) -> Self {
        Self::with_workers(slots, 1)
    }

    fn with_workers(slots: usize, decode_workers: u32) -> Self {
        Self {
            admitted: Arc::new(Semaphore::new(slots + MAX_QUEUED_REQUESTS)),
            prefills: Arc::new(Semaphore::new(1)),
            residents: Arc::new(Semaphore::new(slots)),
            worker: Arc::new(Semaphore::new(decode_workers as usize)),
            decode_workers,
            slots,
        }
    }

    pub(super) fn details(&self) -> serde_json::Value {
        let residents = self.slots - self.residents.available_permits();
        let admitted = self.slots + MAX_QUEUED_REQUESTS - self.admitted.available_permits();
        serde_json::json!({
            "active_limit": self.slots,
            "compute_limit": self.decode_workers,
            "concurrent_prefills": 1,
            "resident_sessions": residents,
            "pending_limit": MAX_QUEUED_REQUESTS,
            "pending_requests": admitted.saturating_sub(residents),
            "decode_quantum": (self.slots > 1).then_some(DECODE_QUANTUM),
            "discipline": match (self.slots, self.decode_workers) {
                (1, _) => "FIFO",
                (_, 1) => "FIFO admission, round-robin decode",
                _ => "FIFO admission, exclusive prefill, concurrent decode",
            }
        })
    }

    pub(super) fn admit(&self) -> Result<OwnedSemaphorePermit, ApiError> {
        self.admitted.clone().try_acquire_owned().map_err(|_| {
            ApiError(
                StatusCode::TOO_MANY_REQUESTS,
                "The native inference queue is full".into(),
                "capacity_error",
            )
        })
    }

    pub(super) async fn acquire(&self) -> InferenceTurn {
        // A queued prompt holds neither resident KV nor the compute worker.
        // Limit cold prefill to one until its shareable prefix is published.
        let prefill = self.prefills.clone().acquire_owned().await.expect("queue is never closed");
        let resident = self.residents.clone().acquire_owned().await.expect("queue is never closed");
        // A prompt owns all execution permits. Two ready decoders can overlap
        // host staging with the other session's serialized Vulkan operations.
        let worker = self.worker.clone().acquire_many_owned(self.decode_workers).await
            .expect("queue is never closed");
        InferenceTurn { queue: self.clone(), short_tool_burst: false, burst_deadline: Cell::new(None), prefill: RefCell::new(Some(prefill)),
            _resident: resident, worker: RefCell::new(Some(worker)) }
    }
}

pub(super) struct InferenceTurn {
    short_tool_burst: bool,
    burst_deadline: Cell<Option<Instant>>,
    queue: InferenceQueue,
    prefill: RefCell<Option<OwnedSemaphorePermit>>,
    _resident: OwnedSemaphorePermit,
    worker: RefCell<Option<OwnedSemaphorePermit>>,
}

impl InferenceTurn {
    pub(super) fn schedule<'a>(&self, rotation: &'a dyn Fn(SchedulePoint)) -> Option<&'a dyn Fn(SchedulePoint)> {
        (self.queue.slots > 1).then_some(rotation)
    }

    pub(super) fn set_short_tool_burst(&mut self, eligible: bool) {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        self.short_tool_burst = eligible && *ENABLED.get_or_init(|| {
            crate::inkling::prompt_scheduling_stage("TULEELK_INKLING_SHORT_TOOL_BURST")
        });
    }

    pub(super) fn rotate(&self, at: SchedulePoint) {
        match at {
            SchedulePoint::PromptReady => {
                // Keep compute until sampling the first token; another request
                // can now join the worker queue and reuse this prompt.
                if self.short_tool_burst {
                    // Forced calls publish their arguments after validation. Let a short
                    // decoder finish before a long prefill takes both worker permits.
                    self.burst_deadline.set(Some(Instant::now() + Duration::from_secs(3)));
                }
                self.prefill.borrow_mut().take();
                if self.queue.decode_workers > 1 {
                    drop(self.worker.borrow_mut().as_mut().expect("turn owns compute")
                        .split((self.queue.decode_workers - 1) as usize).expect("prompt owns all permits"));
                }
                return;
            }
            SchedulePoint::Decoded(n) => {
                if let Some(deadline) = self.burst_deadline.get() {
                    if n < 48 && Instant::now() < deadline { return; }
                    self.burst_deadline.set(None);
                } else if n != 1 && !n.is_multiple_of(DECODE_QUANTUM) {
                    return;
                }
            }
            _ => (),
        }
        // While this turn owns the prefill permit, every other resident is
        // already decoding. New prompts cannot consume partially built KV.
        if self.queue.residents.available_permits() + 1 < self.queue.slots {
            self.without_worker(|| ());
        }
    }

    fn without_worker<T>(&self, wait: impl FnOnce() -> T) -> T {
        let worker = self.worker.borrow_mut().take().expect("turn owns compute");
        let permits = worker.num_permits() as u32;
        drop(worker);
        let result = wait();
        // This method runs only on the dedicated spawn_blocking request thread.
        let permit = tokio::runtime::Handle::current()
            .block_on(self.queue.worker.clone().acquire_many_owned(permits))
            .expect("queue is never closed");
        self.worker.replace(Some(permit));
        result
    }

    pub(super) fn send<T>(&self, sender: &mpsc::Sender<T>, value: T) -> bool {
        match sender.try_send(value) {
            Ok(()) => true,
            Err(mpsc::error::TrySendError::Closed(_)) => false,
            // A connected but slow client may fill its entire stream channel.
            // Let other resident requests use the device while this one drains.
            Err(mpsc::error::TrySendError::Full(value)) => {
                self.without_worker(|| sender.blocking_send(value).is_ok())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{future::{poll_fn, Future}, task::Poll, time::Duration};

    #[tokio::test]
    async fn ready_decoders_share_two_permits_and_a_new_prompt_owns_both() {
        tokio::time::timeout(Duration::from_secs(3), async {
            let queue = InferenceQueue::with_workers(3, 2);
            let first = queue.acquire().await;
            assert_eq!(queue.worker.available_permits(), 0);
            first.rotate(SchedulePoint::PromptReady);
            assert_eq!(queue.worker.available_permits(), 1);

            let mut second = Box::pin(queue.acquire());
            assert!(poll_fn(|cx| Poll::Ready(second.as_mut().poll(cx).is_pending())).await);
            let resumed = tokio::task::spawn_blocking(move || {
                first.rotate(SchedulePoint::Decoded(1));
                first
            });
            let second = second.await;
            assert_eq!(second.worker.borrow().as_ref().unwrap().num_permits(), 2);
            second.rotate(SchedulePoint::PromptReady);
            let first = resumed.await.unwrap();
            assert_eq!(queue.worker.available_permits(), 0);

            let mut third = Box::pin(queue.acquire());
            assert!(poll_fn(|cx| Poll::Ready(third.as_mut().poll(cx).is_pending())).await);
            drop(first);
            assert!(poll_fn(|cx| Poll::Ready(third.as_mut().poll(cx).is_pending())).await);
            drop(second);
            assert_eq!(third.await.worker.borrow().as_ref().unwrap().num_permits(), 2);
            assert_eq!(queue.worker.available_permits(), 2);
        }).await.unwrap();
    }

    #[tokio::test]
    async fn resident_requests_rotate_in_fifo_order_with_bounded_live_state() {
        tokio::time::timeout(Duration::from_secs(3), async {
            let queue = InferenceQueue::new(2);
            let first = queue.acquire().await;
            first.rotate(SchedulePoint::PromptReady);
            let mut second = Box::pin(queue.acquire());
            let mut third = Box::pin(queue.acquire());
            for request in [&mut second, &mut third] {
                assert!(poll_fn(|cx| Poll::Ready(request.as_mut().poll(cx).is_pending())).await);
            }
            assert_eq!(queue.residents.available_permits(), 0);
            let resumed = tokio::task::spawn_blocking(move || {
                first.rotate(SchedulePoint::Decoded(2)); // Mid-quantum: retain the worker.
                first.rotate(SchedulePoint::Decoded(8));
                first
            });
            let active = second.await;
            assert!(!resumed.is_finished());
            assert!(poll_fn(|cx| Poll::Ready(third.as_mut().poll(cx).is_pending())).await);
            drop(active);
            // Third must wait for the first resident's already queued quantum.
            let first = resumed.await.unwrap();
            drop(first);
            drop(third.await);
            assert_eq!(queue.residents.available_permits(), 2);
        }).await.unwrap();
    }

    #[tokio::test]
    async fn short_tool_burst_ends_at_its_token_or_time_limit() {
        for expired in [false, true] {
            let queue = InferenceQueue::with_workers(2, 2);
            let mut turn = queue.acquire().await;
            turn.short_tool_burst = true;
            turn.rotate(SchedulePoint::PromptReady);
            turn.rotate(SchedulePoint::Decoded(8));
            assert!(turn.burst_deadline.get().is_some());
            if expired { turn.burst_deadline.set(Some(Instant::now())); }
            turn.rotate(SchedulePoint::Decoded(if expired { 9 } else { 48 }));
            assert!(turn.burst_deadline.get().is_none());
            assert_eq!(turn.worker.borrow().as_ref().unwrap().num_permits(), 1);
        }
    }

    #[tokio::test]
    async fn a_prefill_batch_yields_to_decode_before_the_next_prompt_can_start() {
        tokio::time::timeout(Duration::from_secs(3), async {
            let queue = InferenceQueue::new(3);
            let title = queue.acquire().await;
            title.rotate(SchedulePoint::PromptReady);
            // Stop this decoder at a known worker boundary so the initial
            // order of all three contenders is independent of thread timing.
            drop(title.worker.borrow_mut().take());
            let opening = queue.acquire().await;
            let mut sibling = Box::pin(queue.acquire());
            assert!(poll_fn(|cx| Poll::Ready(sibling.as_mut().poll(cx).is_pending())).await);
            assert_eq!(queue.residents.available_permits(), 1);

            let mut next_decode = Box::pin(queue.worker.clone().acquire_owned());
            assert!(poll_fn(|cx| Poll::Ready(next_decode.as_mut().poll(cx).is_pending())).await);
            let batch = tokio::task::spawn_blocking(move || {
                opening.rotate(SchedulePoint::PrefillBatch);
                opening
            });
            let decode = next_decode.await.unwrap();
            assert!(!batch.is_finished());
            assert!(poll_fn(|cx| Poll::Ready(sibling.as_mut().poll(cx).is_pending())).await);
            drop(decode);
            drop(title);
            let opening = batch.await.unwrap();
            // The sibling can only acquire its resident slot after the opening
            // has published its prefix and scored its final prompt batch.
            opening.rotate(SchedulePoint::PromptReady);
            assert!(poll_fn(|cx| Poll::Ready(sibling.as_mut().poll(cx).is_pending())).await);
            assert_eq!(queue.residents.available_permits(), 1);
            drop(opening);
            drop(sibling.await);
            assert_eq!(queue.residents.available_permits(), 3);
            assert_eq!(queue.prefills.available_permits(), 1);
        }).await.unwrap();
    }

    #[tokio::test]
    async fn cancelled_prompt_releases_prefill_residency_and_compute() {
        let queue = InferenceQueue::new(2);
        let admission = queue.admit().unwrap();
        let prefill = queue.acquire().await;
        let mut abandoned = Box::pin(queue.acquire());
        let mut next = Box::pin(queue.acquire());
        for waiting in [&mut abandoned, &mut next] {
            assert!(poll_fn(|cx| Poll::Ready(waiting.as_mut().poll(cx).is_pending())).await);
        }
        drop(abandoned);
        drop(prefill);
        drop(admission);
        let next = tokio::time::timeout(Duration::from_secs(3), next).await.unwrap();
        assert_eq!(queue.admitted.available_permits(), queue.slots + MAX_QUEUED_REQUESTS);
        drop(next);
        assert_eq!(queue.prefills.available_permits(), 1);
        assert_eq!(queue.residents.available_permits(), 2);
        assert_eq!(queue.worker.available_permits(), 1);
    }

    #[tokio::test]
    async fn slow_stream_yields_compute_and_disconnect_releases_residency() {
        tokio::time::timeout(Duration::from_secs(3), async {
            let queue = InferenceQueue::new(2);
            let slow = queue.acquire().await;
            slow.rotate(SchedulePoint::PromptReady);
            let (send, recv) = mpsc::channel(1);
            send.try_send(1).unwrap();
            let write = tokio::task::spawn_blocking(move || slow.send(&send, 2));
            let other = queue.acquire().await;
            assert!(!write.is_finished());
            drop(recv);
            drop(other);
            assert!(!write.await.unwrap());
            assert_eq!(queue.residents.available_permits(), 2);
        }).await.unwrap();
    }
}
