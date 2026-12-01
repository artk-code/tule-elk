//! Architecture dispatch. Every handler executes its checkpoint in Rust;
//! selecting a handler never translates or requantizes model weights.
use crate::{gguf::Catalog, glm, inkling, model};
use std::sync::atomic::AtomicBool;
use std::{fs::File, io::{self, BufReader}, path::Path};

pub enum Model {
    Llama(model::Model),
    Glm(glm::Model),
    Inkling(inkling::Model),
}

impl Model {
    pub fn load(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let catalog = crate::gguf::read(BufReader::new(&file))?;
        match catalog.architecture.as_str() {
            "llama" | "qwen2" | "qwen3" | "qwen3moe" => model::Model::from_file(file, catalog).map(Self::Llama),
            "inkling2" | "inkling2_loop" => inkling::Model::from_file(file, catalog).map(Self::Inkling),
            "glm4moelite" => glm::Model::from_file(file, catalog).map(Self::Glm),
            other => Err(io::Error::new(io::ErrorKind::Unsupported,
                format!("native execution handler not implemented for architecture {other}"))),
        }
    }
    pub fn catalog(&self) -> &Catalog {
        match self {
            Self::Llama(m) => &m.catalog,
            Self::Glm(m) => &m.catalog,
            Self::Inkling(m) => &m.catalog,
        }
    }
    pub fn context_length(&self) -> usize {
        match self {
            Self::Llama(m) => m.context_length(),
            Self::Glm(m) => m.context_length(),
            Self::Inkling(m) => m.context_length(),
        }
    }
    pub fn vocabulary_size(&self) -> usize {
        match self {
            Self::Llama(m) => m.vocabulary_size(),
            Self::Glm(m) => m.vocabulary_size(),
            Self::Inkling(m) => m.vocabulary_size(),
        }
    }
    pub fn encoded_weight_bytes(&self) -> u64 { self.catalog().weight_bytes }
    pub(crate) fn identity(&self) -> u64 {
        match self {
            Self::Llama(m) => m.identity(),
            Self::Glm(m) => m.identity(),
            Self::Inkling(m) => m.identity(),
        }
    }
    pub fn new_session(&self, context: usize) -> io::Result<Session> {
        match self {
            Self::Llama(m) => m.new_session(context).map(Session::Llama),
            Self::Glm(m) => m.new_session(context).map(Session::Glm),
            Self::Inkling(m) => m.new_session(context).map(Session::Inkling),
        }
    }

    pub(crate) fn new_guest_session(&self, context: usize, _prompt_batch: usize) -> Option<Session> {
        let session = self.new_session(context).ok()?;
        #[cfg(feature = "gpu-vulkan")]
        let mut session = session;
        #[cfg(feature = "gpu-vulkan")]
        if let (Self::Glm(model), Session::Glm(guest)) = (self, &mut session) {
            if !guest.reserve_guest(model, _prompt_batch).ok()? {
                return None;
            }
        }
        Some(session)
    }

    pub(crate) fn generation_batch_tail(&self) -> bool {
        #[cfg(feature = "gpu-vulkan")]
        if let Self::Glm(model) = self {
            return model.full_vulkan().is_some()
                && std::env::var_os("TULEELK_BATCHED_PROMPT_TAIL")
                    .is_some_and(|value| value == "1");
        }
        false
    }

    pub(crate) fn max_prefill_batch(&self) -> usize {
        #[cfg(feature = "gpu-vulkan")]
        if let Self::Llama(model) = self { return model.max_prefill_batch(); }
        if matches!(self, Self::Inkling(_)) {
            return inkling::MAX_PREFILL_BATCH;
        }
        #[cfg(feature = "gpu-vulkan")]
        if let Self::Glm(model) = self {
            if model.full_vulkan().is_some() {
                return glm::FULL_PREFILL_BATCH_LIMIT;
            }
        }
        128
    }

    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn generation_decode_steps(&self) -> usize {
        if let Self::Glm(model) = self {
            if model.full_vulkan().is_some() {
                return std::env::var("TULEELK_GREEDY_BURST")
                    .ok()
                    .and_then(|value| value.parse::<usize>().ok())
                    .filter(|steps| (1..=8).contains(steps))
                    .unwrap_or(8);
            }
        }
        1
    }
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    pub fn set_gpu(&mut self, gpu: std::sync::Arc<crate::gpu::GpuBackend>) {
        match self {
            Self::Llama(m) => m.set_gpu(gpu),
            Self::Glm(m) => m.set_gpu(gpu),
            Self::Inkling(m) => m.set_gpu(gpu),
        }
    }
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    pub fn prepare_gpu(&self) -> io::Result<()> {
        match self {
            Self::Llama(m) => m.prepare_gpu(),
            Self::Glm(m) => m.prepare_gpu(),
            Self::Inkling(m) => m.prepare_gpu(),
        }
    }
}

pub enum Session {
    Llama(model::Session),
    Glm(glm::Session),
    Inkling(inkling::Session),
}

pub(crate) enum GenerationStep<'a> {
    Logits(&'a mut [f32]),
    #[cfg(feature = "gpu-vulkan")]
    Greedy(u32),
}

impl Session {
    pub fn position(&self) -> usize {
        match self {
            Self::Llama(s) => s.position(),
            Self::Glm(s) => s.position(),
            Self::Inkling(s) => s.position(),
        }
    }
    pub fn truncate(&mut self, position: usize) -> io::Result<()> {
        match self {
            Self::Llama(s) => s.truncate(position),
            Self::Glm(s) => s.truncate(position),
            Self::Inkling(s) => s.truncate(position),
        }
    }
    pub fn kv_capacity_bytes(&self) -> usize {
        match self {
            Self::Llama(s) => s.kv_capacity_bytes(),
            Self::Glm(s) => s.kv_capacity_bytes(),
            Self::Inkling(s) => s.kv_capacity_bytes(),
        }
    }
    pub(crate) fn retained_kv_bytes(&self, pages: &mut std::collections::HashSet<usize>) -> usize {
        #[cfg(feature = "gpu-vulkan")]
        if let Self::Llama(s) = self {
            if let Some((host, device)) = s.retained_resident_kv(pages) { return host + device; }
        }
        if let Self::Inkling(session) = self {
            let bytes = session.retained_bytes(pages);
            #[cfg(feature = "gpu-vulkan")]
            let bytes = bytes.saturating_add(session.device_kv_capacity_bytes());
            return bytes;
        }
        #[cfg(feature = "gpu-vulkan")]
        if let Self::Glm(session) = self {
            return session.kv_capacity_bytes().saturating_add(session.device_kv_capacity_bytes());
        }
        self.kv_capacity_bytes()
    }
    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn device_kv_bytes(&self) -> usize {
        match self {
            Self::Llama(session) => session.device_kv_capacity_bytes(),
            Self::Glm(session) => session.device_kv_capacity_bytes(),
            Self::Inkling(session) => session.device_kv_capacity_bytes(),
        }
    }
    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn device_kv_row_bytes(&self, model: &Model) -> usize {
        match (self, model) {
            (Self::Llama(session), Model::Llama(_)) => session.device_kv_row_bytes(),
            (Self::Glm(session), Model::Glm(model)) => session.device_kv_row_bytes(model),
            _ => 0,
        }
    }
    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn reserve_prefill(
        &mut self, model: &Model, prompt: usize, capacity: usize, batch: usize,
    ) -> io::Result<()> {
        if let (Self::Glm(session), Model::Glm(model)) = (self, model) {
            session.reserve_prefill(model, prompt, capacity, batch)?;
        }
        Ok(())
    }
    pub(crate) fn copy_prefix(
        &mut self, model: &Model, source: &Session, positions: usize, capacity: usize,
    ) -> io::Result<()> {
        match (self, model, source) {
            (Self::Llama(to), Model::Llama(model), Self::Llama(from)) => to.copy_prefix(model, from, positions, capacity),
            (Self::Glm(to), Model::Glm(model), Self::Glm(from)) => to.copy_prefix(model, from, positions, capacity),
            (Self::Inkling(to), Model::Inkling(model), Self::Inkling(from)) => to.copy_prefix(model, from, positions, capacity),
            _ => Err(io::Error::new(io::ErrorKind::InvalidInput, "session/model architecture mismatch")),
        }
    }
    pub fn last_embedding(&self) -> &[f32] {
        match self {
            Self::Llama(s) => s.last_embedding(),
            Self::Glm(s) => s.last_embedding(),
            Self::Inkling(s) => s.last_embedding(),
        }
    }
    pub fn eval(&mut self, model: &Model, token: u32) -> io::Result<&[f32]> {
        match (self, model) {
            (Self::Llama(s), Model::Llama(m)) => s.eval(m, token),
            (Self::Glm(s), Model::Glm(m)) => s.eval(m, token),
            (Self::Inkling(s), Model::Inkling(m)) => s.eval(m, token),
            _ => Err(io::Error::new(io::ErrorKind::InvalidInput, "session/model architecture mismatch")),
        }
    }
    pub fn prefill_no_logits(&mut self, model: &Model, tokens: &[u32]) -> io::Result<()> {
        match (self, model) {
            (Self::Llama(s), Model::Llama(m)) => s.prefill_no_logits(m, tokens),
            (Self::Glm(s), Model::Glm(m)) => s.prefill_no_logits(m, tokens),
            (Self::Inkling(s), Model::Inkling(m)) => s.prefill_no_logits(m, tokens),
            _ => Err(io::Error::new(io::ErrorKind::InvalidInput, "session/model architecture mismatch")),
        }
    }
    pub fn eval_no_logits(&mut self, model: &Model, token: u32) -> io::Result<()> {
        self.prefill_no_logits(model, &[token])
    }

    pub(crate) fn prefill_cancellable(&mut self, model: &Model, tokens: &[u32], cancelled: &AtomicBool) -> io::Result<()> {
        if let (Self::Inkling(session), Model::Inkling(model)) = (&mut *self, model) {
            return session.prefill_cancellable(model, tokens, cancelled);
        }
        self.prefill_no_logits(model, tokens)
    }

    pub(crate) fn prefill_for_generation(&mut self, model: &Model, tokens: &[u32], cancelled: &AtomicBool) -> io::Result<()> {
        #[cfg(feature = "gpu-vulkan")]
        if let (Self::Glm(session), Model::Glm(model)) = (&mut *self, model) {
            if model.full_vulkan().is_some() {
                return session.prefill_for_generation(model, tokens);
            }
        }
        self.prefill_cancellable(model, tokens, cancelled)
    }

    pub(crate) fn eval_for_generation(
        &mut self,
        model: &Model,
        tokens: &[u32],
        _greedy: bool,
        _compact_temperature: Option<f32>,
    ) -> io::Result<GenerationStep<'_>> {
        let single_token = || match tokens {
            &[token] => Ok(token),
            _ => Err(io::Error::new(io::ErrorKind::InvalidInput, "expected one token")),
        };
        match (self, model) {
            (Self::Llama(session), Model::Llama(model)) => {
                session.eval_logits(model, single_token()?).map(GenerationStep::Logits)
            }
            (Self::Inkling(session), Model::Inkling(model)) => {
                session.eval_logits(model, single_token()?).map(GenerationStep::Logits)
            }
            (Self::Glm(session), Model::Glm(model)) => {
                #[cfg(feature = "gpu-vulkan")]
                if model.full_vulkan().is_some() {
                    if let Some(temperature) = _compact_temperature {
                        return session.eval_full_compact(model, tokens, temperature);
                    }
                    return session.eval_full(model, tokens, _greedy);
                }
                session.eval_logits(model, single_token()?).map(GenerationStep::Logits)
            }
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "session/model architecture mismatch",
            )),
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    pub(crate) fn eval_greedy_burst(
        &mut self,
        model: &Model,
        input: u32,
        predictions: &mut [u32],
    ) -> io::Result<usize> {
        match (self, model) {
            (Self::Glm(session), Model::Glm(model)) => session.eval_full_burst(model, input, predictions),
            _ => Err(io::Error::new(io::ErrorKind::InvalidInput, "session/model architecture mismatch")),
        }
    }
}
