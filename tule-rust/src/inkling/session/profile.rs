//! Optional exclusive wall-clock timings across one native forward pass.
use std::{cell::RefCell, sync::OnceLock, time::{Duration, Instant}};

#[derive(Clone, Copy)]
pub(super) enum Phase {
    Other, Attention, Convolution, Experts, Feedback, Blend, Residual, Logits, FeedbackCpuProjection, FeedbackCpuPair,
    #[cfg_attr(not(feature = "gpu-vulkan"), allow(dead_code))]
    ExpertToAttention,
    #[cfg_attr(not(feature = "gpu-vulkan"), allow(dead_code))]
    PromptAttentionExperts,
    #[cfg_attr(not(feature = "gpu-vulkan"), allow(dead_code))]
    PromptFeedbackAttention,
    #[cfg_attr(not(feature = "gpu-vulkan"), allow(dead_code))]
    PromptFeedbackExperts,
}
const NAMES: [&str; 14] = [
    "other", "attention", "convolution", "experts", "feedback", "feedback_blend", "residual", "logits",
    "feedback_cpu_projection", "feedback_cpu_pair", "expert_to_attention",
    "prompt_attention_experts", "prompt_feedback_attention", "prompt_feedback_experts",
];

struct Measurement {
    phase: Phase,
    since: Instant,
    durations: [Duration; NAMES.len()],
}

impl Measurement {
    fn switch(&mut self, phase: Phase) -> Phase {
        let now = Instant::now();
        self.durations[self.phase as usize] += now.duration_since(self.since);
        self.since = now;
        std::mem::replace(&mut self.phase, phase)
    }
}

thread_local! { static ACTIVE: RefCell<Option<Measurement>> = const { RefCell::new(None) }; }

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("TULEELK_INKLING_PROFILE").is_some_and(|v| v == "1"))
}

pub(super) struct Forward {
    start: usize,
    batch: usize,
    logits: bool,
    completed: bool,
}

impl Forward {
    pub(super) fn start(start: usize, batch: usize, logits: bool) -> Option<Self> {
        if !enabled() { return None; }
        ACTIVE.with_borrow_mut(|slot| *slot = Some(Measurement {
            phase: Phase::Other, since: Instant::now(), durations: [Duration::ZERO; NAMES.len()],
        }));
        Some(Self { start, batch, logits, completed: false })
    }

    pub(super) fn complete(&mut self) {
        self.completed = true;
    }
}

impl Drop for Forward {
    fn drop(&mut self) {
        if let Some(mut m) = ACTIVE.with_borrow_mut(Option::take) {
            m.switch(Phase::Other);
            let times: serde_json::Map<_, _> = NAMES.iter().zip(m.durations)
                .map(|(name, d)| (name.to_string(), serde_json::json!(d.as_secs_f64() * 1000.0)))
                .collect();
            eprintln!("{}", serde_json::json!({"inkling_forward": {
                "start":self.start, "batch":self.batch, "logits":self.logits, "completed":self.completed, "exclusive_ms":times
            }}));
        }
    }
}

pub(super) struct Span(Phase);

pub(super) fn enter(phase: Phase) -> Option<Span> {
    if !enabled() { return None; }
    ACTIVE.with_borrow_mut(|slot| slot.as_mut().map(|m| Span(m.switch(phase))))
}

impl Drop for Span {
    fn drop(&mut self) {
        ACTIVE.with_borrow_mut(|slot| {
            if let Some(m) = slot { m.switch(self.0); }
        });
    }
}
