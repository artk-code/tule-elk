//! Native Rust generation, independent from HTTP or a foreign inference library.
mod inkling_reply;
mod qwen_reply;
mod qwen_tools;
mod sample_rng;
pub(crate) use qwen_tools::MalformedQwenTool;
pub use qwen_reply::QwenThinking;
pub(crate) use qwen_reply::UnclosedQwenThinking;
pub(crate) use inkling_reply::MalformedInklingReply;
pub(crate) const INKLING_CONTINUES: &str = "_tule_inkling_turn_continues";
use crate::{gguf::Value, engine::{GenerationStep, Model, Session}, tokenizer::Tokenizer};
pub use crate::glm_tool_format::GlmToolFormat;
use sample_rng::SampleRng;
use serde::{Deserialize, Serialize};
use serde_json::Value as Json;
use std::{
    collections::HashMap,
    io,
    path::Path,
    sync::{atomic::{AtomicBool, AtomicU64, Ordering}, Mutex},
    time::Instant,
};

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

#[derive(Debug)]
pub(crate) struct UnclosedGlmThinking;

impl std::fmt::Display for UnclosedGlmThinking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GLM generation ended before its closing </think> delimiter")
    }
}
impl std::error::Error for UnclosedGlmThinking {}

// Inkling renders a tool response with its function name, but omits its call ID.
// If the same function was called twice, position must identify its result.
fn order_inkling_tool_results(messages: &mut [Json]) {
    use std::collections::HashSet;

    for i in 0..messages.len() {
        let (through_call, rest) = messages.split_at_mut(i + 1);
        let message = &through_call[i];
        if message["role"] != "assistant" { continue; }
        let Some(calls) = message["tool_calls"].as_array().filter(|c| c.len() > 1) else {
            continue;
        };
        let count = rest.iter().take_while(|r| r["role"] == "tool").count();
        if count != calls.len() { continue; }
        let mut positions = HashMap::with_capacity(count);
        let mut names = HashSet::with_capacity(count);
        let valid_calls = calls.iter().enumerate().all(|(position, call)| {
            let Some(id) = call["id"].as_str().filter(|id| !id.is_empty()) else { return false };
            let Some(name) = call["function"]["name"].as_str().filter(|s| !s.is_empty()) else { return false };
            names.insert(name);
            positions.insert(id, position).is_none()
        });
        if !valid_calls || names.len() == count { continue; }

        let results = &mut rest[..count];
        let mut seen = HashSet::with_capacity(count);
        if results.iter().all(|r| r["tool_call_id"].as_str()
            .is_some_and(|id| positions.contains_key(id) && seen.insert(id))) {
            results.sort_unstable_by_key(|r| positions[r["tool_call_id"].as_str().unwrap()]);
        }
    }
}

// Inkling's model-facing declarations omit empty optional annotations in property schemas.
fn inkling_parameter_schema(schema: &mut serde_json::Map<String, Json>) {
    if schema.get("required").and_then(Json::as_array).is_some_and(Vec::is_empty) {
        schema.remove("required");
    }
    if let Some(properties) = schema.get_mut("properties").and_then(Json::as_object_mut) {
        for property in properties.values_mut().filter_map(Json::as_object_mut) {
            if property.get("description").and_then(Json::as_str) == Some("") {
                property.remove("description");
            }
            inkling_parameter_schema(property);
        }
    }
}

// Model Jinja templates expect Python/llama.cpp JSON separators (", ", ": ")
// and unescaped HTML characters. MiniJinja's HTML-oriented built-in tojson uses
// compact separators and HTML escapes, which changes model prompt token IDs.
fn template_tojson(
    value: &minijinja::Value,
    kwargs: minijinja::value::Kwargs,
) -> Result<String, minijinja::Error> {
    let fail = |s: &'static str| minijinja::Error::new(minijinja::ErrorKind::InvalidOperation, s);
    let indent: Option<usize> = kwargs.get("indent")?;
    if indent.is_some_and(|n| n > 16) {
        return Err(fail("JSON indent exceeds 16"));
    }
    let ascii: bool = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(false);
    let sort: bool = kwargs.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    let separators: Option<Vec<String>> = kwargs.get("separators")?;
    kwargs.assert_all_used()?;
    if separators.as_ref().is_some_and(|s| s.len() != 2) {
        return Err(fail("tojson separators must contain two strings"));
    }
    let mut json = serde_json::to_value(value).map_err(|_| fail("Cannot serialize template JSON"))?;
    if sort { json.sort_all_objects(); }
    let item = separators
        .as_ref()
        .map(|s| s[0].as_str())
        .unwrap_or(if indent.is_some() { "," } else { ", " });
    let key = separators.as_ref().map(|s| s[1].as_str()).unwrap_or(": ");
    fn write(v: &Json, indent: Option<usize>, item: &str, key: &str, level: usize) -> String {
        let entries: Option<Vec<String>> = match v {
            Json::Array(a) => Some(
                a.iter()
                    .map(|v| write(v, indent, item, key, level + 1))
                    .collect(),
            ),
            Json::Object(o) => Some(
                o.iter()
                    .map(|(k, v)| {
                        format!(
                            "{}{key}{}",
                            serde_json::to_string(k).unwrap(),
                            write(v, indent, item, key, level + 1)
                        )
                    })
                    .collect(),
            ),
            _ => None,
        };
        if let Some(entries) = entries {
            let (open, close) = if v.is_array() { ("[", "]") } else { ("{", "}") };
            if entries.is_empty() {
                return format!("{open}{close}");
            }
            if let Some(indent) = indent {
                let pad = " ".repeat((level + 1) * indent);
                let joined = entries.join(&format!("{item}\n{pad}"));
                format!(
                    "{open}\n{pad}{joined}\n{}{close}",
                    " ".repeat(level * indent)
                )
            } else {
                format!("{open}{}{close}", entries.join(item))
            }
        } else {
            serde_json::to_string(v).unwrap()
        }
    }
    let text = write(&json, indent, item, key, 0);
    if !ascii {
        return Ok(text);
    }
    let mut escaped = String::new();
    for c in text.chars() {
        if c.is_ascii() {
            escaped.push(c);
        } else {
            for unit in c.encode_utf16(&mut [0; 2]) {
                escaped.push_str(&format!("\\u{unit:04x}"));
            }
        }
    }
    Ok(escaped)
}

pub struct Runtime {
    pub fit_output_to_context: bool,
    pub model: Model,
    pub tokenizer: Tokenizer,
    pub context: usize,
    pub name: String,
    /// Operator-selected placement preset. Backend counters expose actual residency.
    pub memory_profile: Option<crate::placement::MemoryProfile>,
    prefill_batch: usize,
    glm_tool_format: GlmToolFormat,
    sampling_profile: SamplingProfile,
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    gpu: Option<std::sync::Arc<crate::gpu::GpuBackend>>,
    // In-flight requests own their sessions. The lock protects only idle entries.
    prefix_cache: Mutex<PrefixCache>,
    archive_placement: archive_policy::ArchivePlacement,
    prefix_cache_enabled: AtomicBool,
    prefix_cache_epoch: AtomicU64,
}

mod archive_policy;
mod auto_cache;

const MAX_RETAINED_PREFIXES: usize = 16;
const EXTRA_CACHE_BYTES: u64 = 4 << 30;
const MIN_FORK_PREFIX: usize = 32;

#[derive(Default)]
struct PrefixCache {
    entries: Vec<CachedSession>, // Least recently used first.
    secondary_total_limit: Option<u64>,
    auto_cache: Option<auto_cache::AutoCache>,
    secondary_host_limit: Option<u64>,
    host_cap_evictions: u64,
    budget_evictions: u64,
    entry_limit_evictions: u64,
    released_mirrors: u64,
    device_cap_released_mirrors: u64,
    last_host_trim: Option<(u64, u64)>,
    archive_uploads: u64,
    archive_upload_failures: u64,
    archive_restores: u64,
    archive_continuation_replacements: u64,
    archive_restore_failures: u64,
    device_archive_evictions: u64,
    chat_continuation_reuses: u64,
}

#[derive(Default)]
struct CacheCharges {
    primary_host: u64,
    secondary_host: u64,
    primary_device: u64,
    secondary_device: u64,
    oversized: Option<usize>,
}

enum CachedStorage {
    Active(Session),
    #[cfg(feature = "gpu-vulkan")]
    Archived(std::sync::Arc<crate::inkling::ArchivedSession>),
}

impl CachedStorage {
    fn position(&self) -> usize {
        match self {
            Self::Active(s) => s.position(),
            #[cfg(feature = "gpu-vulkan")]
            Self::Archived(s) => s.position(),
        }
    }

    fn compatible(&self, model: &Model) -> bool {
        match (self, model) {
            (Self::Active(Session::Llama(_)), Model::Llama(_)) |
            (Self::Active(Session::Glm(_)), Model::Glm(_)) |
            (Self::Active(Session::Inkling(_)), Model::Inkling(_)) => true,
            #[cfg(feature = "gpu-vulkan")]
            (Self::Archived(_), Model::Inkling(_)) => true,
            _ => false,
        }
    }

    fn active(&self) -> io::Result<&Session> {
        match self {
            Self::Active(s) => Ok(s),
            #[cfg(feature = "gpu-vulkan")]
            Self::Archived(_) => Err(invalid("archived prefix requires restoration")),
        }
    }

    fn archive_device_bytes(&self) -> u64 {
        match self {
            Self::Active(_) => 0,
            #[cfg(feature = "gpu-vulkan")]
            Self::Archived(s) => s.device_bytes(),
        }
    }

    fn active_mut(&mut self) -> io::Result<&mut Session> {
        match self {
            Self::Active(s) => Ok(s),
            #[cfg(feature = "gpu-vulkan")]
            Self::Archived(_) => Err(invalid("archived prefix requires restoration")),
        }
    }

    fn retained_bytes(&self, seen: &mut std::collections::HashSet<usize>) -> u64 {
        match self {
            Self::Active(s) => s.retained_kv_bytes(seen) as u64,
            #[cfg(feature = "gpu-vulkan")]
            Self::Archived(s) => s.host_bytes().saturating_add(s.device_bytes()),
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    fn device_kv_bytes(&self) -> u64 {
        match self {
            Self::Active(s) => s.device_kv_bytes() as u64,
            Self::Archived(s) => s.device_bytes(),
        }
    }
}

struct CachedSession {
    model_id: u64,
    context: usize,
    prompt_len: usize,
    chat_head: Option<(usize, u64)>,
    slot: Option<Box<str>>,
    tokens: Vec<u32>, // Only tokens successfully forwarded into session KV.
    session: CachedStorage,
    #[cfg(feature = "gpu-vulkan")]
    continued_archive: Option<std::sync::Weak<crate::inkling::ArchivedSession>>,
}

impl CachedSession {
    fn empty(model_id: u64, context: usize, session: Session) -> Self {
        Self { model_id, context, prompt_len: 0, chat_head: None, slot: None, tokens: Vec::new(), session: CachedStorage::Active(session),
            #[cfg(feature = "gpu-vulkan")]
            continued_archive: None,
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    fn share_archive(&self) -> Option<Self> {
        let CachedStorage::Archived(archive) = &self.session else { return None; };
        Some(Self {
            model_id: self.model_id,
            context: self.context,
            prompt_len: self.prompt_len,
            chat_head: self.chat_head,
            slot: self.slot.clone(),
            tokens: self.tokens.clone(),
            session: CachedStorage::Archived(archive.clone()),
            continued_archive: None,
        })
    }

    fn common_prefix(&self, prompt: &[u32]) -> usize {
        self.tokens
            .iter()
            .zip(prompt)
            .take_while(|(cached, current)| cached == current)
            .count()
    }

    fn bytes(&self, pages: &mut std::collections::HashSet<usize>) -> u64 {
        self.session.retained_bytes(pages) + self.metadata_bytes()
    }

    fn metadata_bytes(&self) -> u64 {
        self.tokens.capacity() as u64 * std::mem::size_of::<u32>() as u64
            + self.slot.as_ref().map_or(0, |key| key.len() as u64)
    }
}

struct CachePressure {
    host_over: bool,
    mirror_excess: u64,
}

impl CachePressure {
    fn new(charge: &CacheCharges, host_cap: Option<u64>, device_cap: Option<u64>, total_cap: u64) -> Self {
        let host_over = host_cap.is_some_and(|cap| charge.secondary_host > cap);
        let mirror_excess = match device_cap {
            Some(cap) => charge.secondary_device.saturating_sub(cap),
            None => (charge.secondary_host + charge.secondary_device).saturating_sub(total_cap),
        };
        Self { host_over, mirror_excess }
    }

    #[cfg(any(feature = "gpu-vulkan", test))]
    fn release_mirrors_first(&self, entries: usize, split: bool) -> bool {
        self.mirror_excess > 0 && (split || (entries <= MAX_RETAINED_PREFIXES && !self.host_over))
    }
}

impl PrefixCache {
    fn extra_budget(&self) -> u64 {
        if let (Some(host), Some(device)) = (self.host_limit(), self.split_device_limit()) {
            return host.saturating_add(device);
        }
        self.secondary_total_limit.unwrap_or(EXTRA_CACHE_BYTES)
    }

    fn host_limit(&self) -> Option<u64> {
        self.secondary_host_limit.into_iter().chain(
            self.auto_cache.as_ref().and_then(|a| a.split_host_budget_bytes)
        ).min()
    }

    fn split_device_limit(&self) -> Option<u64> {
        self.auto_cache.as_ref().and_then(|a| a.split_device_budget_bytes)
    }

    fn primary(&self) -> Option<usize> {
        self.entries.iter().enumerate().max_by_key(|(_, entry)| entry.tokens.len()).map(|(i,_)| i)
    }

    // Prefer evicting a branch whose prompt can be recovered from another
    // idle history. Independent workers then survive a burst of coordinator
    // branches. Equal coverage retains the usual least-recently-used order.
    fn eviction_candidate(&self, primary: usize, device_only: bool) -> Option<usize> {
        let mut best = None;
        let mut best_coverage = (0usize, 1usize);
        for (i, entry) in self.entries.iter().enumerate() {
            if i == primary { continue; }
            #[cfg(feature = "gpu-vulkan")]
            if device_only && entry.session.device_kv_bytes() == 0 { continue; }
            #[cfg(not(feature = "gpu-vulkan"))]
            let _ = device_only;
            let prompt = &entry.tokens[..entry.prompt_len.min(entry.tokens.len())];
            let covered = self.entries.iter().enumerate()
                .filter(|(j, other)| i != *j && entry.model_id == other.model_id && entry.context == other.context)
                .map(|(_, other)| other.common_prefix(prompt)).max().unwrap_or(0);
            let coverage = (if covered >= MIN_FORK_PREFIX { covered } else { 0 }, prompt.len().max(1));
            if best.is_none() || coverage.0 as u128 * best_coverage.1 as u128
                > best_coverage.0 as u128 * coverage.1 as u128 {
                best = Some(i);
                best_coverage = coverage;
            }
        }
        best
    }

    // Shared host pages are charged to the protected longest history first.
    fn charges(&self, primary: usize) -> CacheCharges {
        let mut seen = std::collections::HashSet::new();
        let mut result = CacheCharges::default();
        let mut charge = |entry: &CachedSession| {
            // An active sibling can grow a shared bank between two samples.
            // Charge the resident bank once and account for host metadata directly.
            #[cfg(feature = "gpu-vulkan")]
            if let CachedStorage::Active(Session::Llama(s)) = &entry.session {
                if let Some((host, device)) = s.retained_resident_kv(&mut seen) {
                    return (entry.metadata_bytes() + host as u64, device as u64);
                }
            }
            let bytes = entry.bytes(&mut seen);
            #[cfg(feature = "gpu-vulkan")]
            let device = entry.session.device_kv_bytes();
            #[cfg(not(feature = "gpu-vulkan"))]
            let device = 0;
            (bytes - device, device)
        };
        (result.primary_host, result.primary_device) = charge(&self.entries[primary]);
        for (i, entry) in self.entries.iter().enumerate().filter(|(i,_)| *i != primary) {
            let (host, device) = charge(entry);
            result.secondary_host += host;
            result.secondary_device += device;
            let oversized = if self.split_device_limit().is_some() {
                self.host_limit().is_some_and(|limit| host > limit)
            } else {
                host + device > self.extra_budget()
            };
            if oversized && result.oversized.is_none() {
                result.oversized = Some(i);
            }
        }
        result
    }

    fn insert(&mut self, entry: CachedSession) -> (bool, Vec<CachedSession>) {
        #[cfg(feature = "gpu-vulkan")]
        let (entry, continued_archive) = {
            let mut entry = entry;
            let continued = entry.continued_archive.take();
            (entry, continued)
        };
        // Keeping a strict prefix of a newer slot spends KV twice. The longer
        // slot can still supply every evaluated position of the shorter one.
        let mut evicted = Vec::new();
        let mut i = 0;
        while i < self.entries.len() {
            let prior = &self.entries[i];
            #[cfg(feature = "gpu-vulkan")]
            if let (Some(continued), CachedStorage::Archived(previous)) = (&continued_archive, &prior.session) {
                if continued.ptr_eq(&std::sync::Arc::downgrade(previous)) {
                    // Readers could fork the old archive until this continuation completed.
                    evicted.push(self.entries.remove(i));
                    self.archive_continuation_replacements += 1;
                    continue;
                }
            }
            if prior.model_id == entry.model_id && prior.context == entry.context
                && prior.slot == entry.slot
                && (entry.slot.is_some() || entry.tokens.starts_with(&prior.tokens))
            {
                evicted.push(self.entries.remove(i));
            } else {
                i += 1;
            }
        }
        self.entries.push(entry);
        // Protect the longest history from a burst of short agent requests.
        // The extra histories have a total byte limit even when the longest
        // history already needs more than that for its own context.
        let mut primary = self.primary().expect("inserted prefix");
        if self.auto_cache.is_some() {
            let charges = self.charges(primary);
            let auto = self.auto_cache.as_mut().expect("enabled automatic budget");
            self.secondary_total_limit = Some(auto.refresh(charges.secondary_host, charges.secondary_device));
        }
        let mut retained = true;
        let mut host_before = None;
        loop {
            let charge = self.charges(primary);
            let extra = charge.secondary_host + charge.secondary_device;
            let device_limit = self.split_device_limit();
            let pressure = CachePressure::new(&charge, self.host_limit(), device_limit, self.extra_budget());
            let host_over = pressure.host_over;
            if self.entries.len() <= MAX_RETAINED_PREFIXES && !host_over && pressure.mirror_excess == 0 {
                if let Some(before) = host_before {
                    self.last_host_trim = Some((before, charge.secondary_host));
                }
                break;
            }
            // Keeping the host prefix saves a complete replay. Its private Inkling
            // mirrors can be repopulated from the packed host pages on next use.
            #[cfg(feature = "gpu-vulkan")]
            if pressure.release_mirrors_first(self.entries.len(), device_limit.is_some()) {
                let mut excess = pressure.mirror_excess;
                let mut released = false;
                for (_, old) in self.entries.iter_mut().enumerate().filter(|(i, _)| *i != primary) {
                    if let CachedStorage::Active(Session::Inkling(session)) = &mut old.session {
                        let device_bytes = session.device_kv_capacity_bytes() as u64;
                        if device_bytes > 0 {
                            session.release_device_mirrors();
                            self.released_mirrors += 1;
                            self.device_cap_released_mirrors += u64::from(device_limit.is_some());
                            released = true;
                            excess = excess.saturating_sub(device_bytes);
                            if excess == 0 { break; }
                        }
                    }
                }
                if released { continue; }
            }
            if host_over {
                host_before.get_or_insert(charge.secondary_host);
                self.host_cap_evictions += 1;
            }
            if self.split_device_limit().is_none() && extra > self.extra_budget() { self.budget_evictions += 1; }
            if self.entries.len() > MAX_RETAINED_PREFIXES { self.entry_limit_evictions += 1; }
            let device_only = device_limit.is_some() && pressure.mirror_excess > 0 && !host_over;
            let oldest = charge.oversized.or_else(|| self.eviction_candidate(primary, device_only))
                .expect("cache pressure requires a charged secondary history");
            #[cfg(feature = "gpu-vulkan")]
            if matches!(self.entries[oldest].session, CachedStorage::Archived(_)) {
                self.device_archive_evictions += 1;
            }
            retained &= oldest != self.entries.len() - 1;
            evicted.push(self.entries.remove(oldest));
            primary -= usize::from(oldest < primary);
        }
        (retained, evicted)
    }
}

/// Selects the order of the sampling filters and their HTTP defaults.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SamplingProfile {
    #[default]
    Native,
    Ollama,
    #[serde(rename = "ollama-inkling")]
    OllamaInkling,
}

pub(crate) struct SamplingDefaults {
    pub temperature: f64,
    pub top_p: f64,
    pub top_k: usize,
    pub min_p: f64,
}

impl SamplingProfile {
    pub(crate) fn filters(self) -> SamplingDefaults {
        match self {
            Self::Native => SamplingDefaults { temperature: 0.7, top_p: 1.0, top_k: 0, min_p: 0.0 },
            Self::OllamaInkling => SamplingDefaults { temperature: 1.0, top_p: 1.0, top_k: 50, min_p: 0.0 },
            // Ollama's glm-4.7-flash manifest and inherited top-k setting.
            Self::Ollama => SamplingDefaults { temperature: 1.0, top_p: 0.95, top_k: 40, min_p: 0.01 },
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct Generation {
    /// Allow this request to look up and retain a reusable worker history.
    pub cache_prompt: bool,
    /// Server-produced hashes of successive message prefixes. They identify a
    /// continuation for cache retention; KV reuse always compares token IDs.
    #[serde(skip)]
    pub chat_prefixes: Vec<u64>,
    pub json_schema: Option<Json>,
    /// The rendered assistant prefix already opened a GLM thinking span.
    #[serde(skip)]
    pub glm_thinking: bool,
    #[serde(skip)]
    pub qwen_enable_thinking: Option<bool>,
    #[serde(skip)]
    pub qwen_thinking: QwenThinking,
    #[serde(skip)]
    pub qwen_tool_tokens: Option<(u32,u32)>,
    /// A caller explicitly requested a native Qwen tool with no reasoning.
    #[serde(skip)]
    pub direct_qwen_tool: bool,
    /// Parse the checkpoint's role and channel tokens on formatted Inkling turns.
    #[serde(skip)]
    pub inkling_chat: bool,
    #[serde(skip)]
    pub inkling_effort: Option<String>,
    /// A constrained tool request opens the native tool channel before decoding.
    #[serde(skip)]
    pub inkling_constrained_tool: bool,
    /// Zero is the internal representation of no requested output cap. Public
    /// APIs accept omission/null/-1 for this policy and reject an explicit zero.
    /// The model's remaining context always bounds generation.
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    #[serde(skip)]
    pub sampling_profile: SamplingProfile,
    pub seed: u64,
    pub stop: Vec<String>,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub repeat_penalty: f32,
    pub logit_bias: HashMap<u32, f32>,
}

impl Default for Generation {
    fn default() -> Self {
        SamplingProfile::Native.defaults()
    }
}

impl SamplingProfile {
    pub fn defaults(self) -> Generation {
        self.with_filters(self.filters())
    }

    fn with_filters(self, filters: SamplingDefaults) -> Generation {
        Generation {
            cache_prompt: true,
            chat_prefixes: Vec::new(),
            json_schema: None,
            glm_thinking: false,
            qwen_enable_thinking: None,
            qwen_thinking: QwenThinking::Off,
            qwen_tool_tokens: None,
            direct_qwen_tool: false,
            inkling_chat: false,
            inkling_effort: None,
            inkling_constrained_tool: false,
            max_tokens: 0,
            temperature: filters.temperature as f32,
            top_p: filters.top_p as f32,
            top_k: filters.top_k,
            min_p: filters.min_p as f32,
            sampling_profile: self,
            seed: 1234,
            stop: vec![],
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repeat_penalty: 1.0,
            logit_bias: HashMap::new(),
        }
    }
}

#[derive(Debug, Serialize, Clone)]
pub struct Generated {
    pub text: String,
    /// Present for channel-framed turns, including text-only turns.
    #[serde(skip)]
    pub native_tool_calls: Option<Vec<crate::tool_calls::Call>>,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    /// Input positions whose existing KV was reused without recomputation.
    pub cached_prompt_tokens: usize,
    /// Fresh input positions retained in the prefix cache; excludes output tokens.
    pub cache_write_tokens: usize,
    pub completion_tokens: usize,
    pub reasoning_tokens: usize,
    pub finish_reason: String,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SchedulePoint {
    PrefillBatch,
    PromptReady,
    Decoded(usize),
}

pub(crate) enum GenerationDelta<'a> {
    Reasoning(&'a str),
    ReasoningDone,
    Text(&'a str),
    TextDone,
}

impl Runtime {
    pub fn load(path: &Path, context: usize, name: String) -> io::Result<Self> {
        Self::load_with_context(path, Some(context), name)
    }

    /// Omitted context uses the checkpoint's declared maximum. A caller may
    /// explicitly select a smaller window; no request silently truncates input.
    pub fn load_with_context(
        path: &Path,
        context: Option<usize>,
        name: String,
    ) -> io::Result<Self> {
        let model = Model::load(path)?;
        let context = context.unwrap_or(model.context_length());
        if context == 0 || context > model.context_length() {
            return Err(invalid("context must be within the model context limit"));
        }
        let tokenizer = Tokenizer::from_metadata(&model.catalog().metadata)?;
        if tokenizer.vocab_size() != model.vocabulary_size() {
            return Err(invalid(
                "tokenizer vocabulary size differs from model output vocabulary",
            ));
        }
        let inkling_cache_limit = |name: &str| -> io::Result<Option<u64>> {
            if !matches!(&model, Model::Inkling(_)) { return Ok(None); }
            std::env::var_os(name).map(|value| {
                value.to_str().and_then(|v| v.parse::<u64>().ok())
                    .and_then(|mib| mib.checked_mul(1 << 20))
                    .ok_or_else(|| invalid(format!("invalid {name}")))
            }).transpose()
        };
        let secondary_total_limit = inkling_cache_limit("TULEELK_INKLING_SECONDARY_TOTAL_MIB")?;
        let secondary_host_limit = inkling_cache_limit("TULEELK_INKLING_SECONDARY_HOST_MIB")?;
        Ok(Self {
            fit_output_to_context: false,
            memory_profile: None,
            model,
            tokenizer,
            context,
            name,
            prefill_batch: 128,
            glm_tool_format: GlmToolFormat::Native,
            sampling_profile: SamplingProfile::Native,
            #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
            gpu: None,
            archive_placement: Default::default(),
            prefix_cache: Mutex::new(PrefixCache { secondary_total_limit, secondary_host_limit, ..Default::default() }),
            prefix_cache_enabled: AtomicBool::new(true),
            prefix_cache_epoch: AtomicU64::new(0),
        })
    }

    pub fn set_sampling_profile(&mut self, profile: SamplingProfile) -> io::Result<()> {
        if profile == SamplingProfile::Ollama && self.model.catalog().architecture != "glm4moelite" {
            return Err(invalid("the Ollama GLM sampling profile requires a GLM-4 MoE Lite checkpoint"));
        }
        if profile == SamplingProfile::OllamaInkling && !matches!(self.model.catalog().architecture.as_str(), "inkling2" | "inkling2_loop") {
            return Err(invalid("the Ollama Inkling sampling profile requires an Inkling checkpoint"));
        }
        self.sampling_profile = profile;
        Ok(())
    }

    pub(crate) fn output_limit(&self, settings: &Generation, prompt_tokens: usize) -> io::Result<usize> {
        settings.resolve_output_limit(prompt_tokens, self.context, self.fit_output_to_context)
    }

    pub(crate) fn sampling_filters(&self) -> SamplingDefaults {
        let mut filters = self.sampling_profile.filters();
        if self.sampling_profile == SamplingProfile::OllamaInkling {
            let meta = &self.model.catalog().metadata;
            let float = |key: &str, fallback| meta.get(key).and_then(Value::as_f64).unwrap_or(fallback);
            filters.top_k = meta.get("general.sampling.top_k").and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok()).unwrap_or(filters.top_k);
            filters.temperature = float("general.sampling.temp", filters.temperature);
            filters.top_p = float("general.sampling.top_p", filters.top_p);
            filters.min_p = float("general.sampling.min_p", filters.min_p);
        }
        filters
    }

    pub fn generation_defaults(&self) -> Generation {
        self.sampling_profile.with_filters(self.sampling_filters())
    }

    /// Retain exact-token KV prefixes between generation calls. Disabling
    /// immediately drops retained KV. An in-flight call cannot restore an entry
    /// across a policy change, even if caching is re-enabled before it finishes.
    pub fn set_prefix_cache_enabled(&self, enabled: bool) {
        let released = {
            let mut cache = self.prefix_cache.lock().unwrap_or_else(|p| p.into_inner());
            let previous = self.prefix_cache_enabled.swap(enabled, Ordering::AcqRel);
            if enabled && previous == enabled {
                return;
            }
            self.prefix_cache_epoch.fetch_add(1, Ordering::AcqRel);
            std::mem::take(&mut cache.entries)
        };
        drop(released);
    }
    /// Nonblocking so capabilities can be served during long model execution.
    pub fn prefix_cache_enabled(&self) -> bool {
        self.prefix_cache_enabled.load(Ordering::Acquire)
    }

    /// Sets the combined host and device budget for idle secondary Inkling histories at startup.
    pub fn set_inkling_secondary_cache_mib(&mut self, mib: u64) -> io::Result<()> {
        if !matches!(&self.model, Model::Inkling(_)) {
            return Err(invalid("secondary cache budget requires an Inkling model"));
        }
        self.set_secondary_cache_mib(mib)
    }

    pub fn set_secondary_cache_mib(&mut self, mib: u64) -> io::Result<()> {
        let bytes = mib.checked_mul(1 << 20).ok_or_else(|| invalid("secondary cache budget overflows bytes"))?;
        let cache = self.prefix_cache.get_mut().unwrap_or_else(|p| p.into_inner());
        cache.auto_cache = None;
        cache.secondary_total_limit = Some(bytes);
        self.archive_placement.implicit_split_budget = false;
        Ok(())
    }

    /// Samples the selected device and the process memory limits after weight placement.
    pub fn set_inkling_secondary_cache_auto(&mut self) -> io::Result<()> {
        if !matches!(&self.model, Model::Inkling(_)) {
            return Err(invalid("secondary cache budget requires an Inkling model"));
        }
        self.set_secondary_cache_auto();
        Ok(())
    }

    fn cache_working_reserve(&self) -> u64 {
        // Leave room for another active session, using FP32 as a conservative
        // bound on dense and latent KV even when the device stores FP16.
        let row = match &self.model {
            Model::Inkling(m) => return m.prefix_working_reserve(self.prefill_batch.min(self.context)),
            Model::Llama(m) => m.config.n_layer.saturating_mul(m.config.head_count_kv)
                .saturating_mul(m.config.head_dim).saturating_mul(8),
            Model::Glm(m) => m.config.n_layer.saturating_mul(m.config.kv_rank.saturating_add(m.config.rope_dim))
                .saturating_mul(4),
        };
        (row as u64).saturating_mul(self.context as u64)
    }

    pub fn set_secondary_cache_auto(&mut self) {
        self.configure_auto_cache(self.cache_working_reserve());
        self.archive_placement.implicit_split_budget = false;
    }

    fn configure_auto_cache(&mut self, reserve: u64) {
        #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
        let adapter = self.gpu.as_ref().map(|gpu| (gpu.info().vendor, gpu.info().device));
        #[cfg(not(any(feature = "gpu-vulkan", feature = "gpu-drivers")))]
        let adapter = None;
        #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
        let radv = self.gpu.as_ref().is_some_and(|gpu| {
            let info = gpu.info();
            info.backend == "vulkan" && info.driver.eq_ignore_ascii_case("radv")
        });
        #[cfg(not(any(feature = "gpu-vulkan", feature = "gpu-drivers")))]
        let radv = false;
        let mut auto = auto_cache::AutoCache::new(adapter, radv, reserve);
        let cache = self.prefix_cache.get_mut().unwrap_or_else(|p| p.into_inner());
        let charges = cache.primary().map(|p| cache.charges(p)).unwrap_or_default();
        cache.secondary_total_limit = Some(auto.refresh(charges.secondary_host, charges.secondary_device));
        cache.auto_cache = Some(auto);
    }

    pub(crate) fn prefix_cache_details(&self) -> Json {
        let cache = self.prefix_cache.lock().unwrap_or_else(|p| p.into_inner());
        let charge = cache.primary().map(|i| cache.charges(i)).unwrap_or_default();
        let device_bytes = charge.primary_device + charge.secondary_device;
        let mode = if cache.auto_cache.is_some() { "auto" }
            else if cache.secondary_total_limit.is_some() { "manual" } else { "default" };
        serde_json::json!({
            "enabled": self.prefix_cache_enabled(),
            "entries": MAX_RETAINED_PREFIXES,
            "retained_entries": cache.entries.len(),
            "retained_bytes": charge.primary_host + charge.secondary_host + device_bytes,
            "primary_host_bytes": charge.primary_host,
            "secondary_host_bytes": charge.secondary_host,
            "secondary_host_budget_bytes": cache.host_limit(),
            "secondary_device_budget_bytes": cache.split_device_limit(),
            "host_cap_evictions": cache.host_cap_evictions,
            "archived_entries": cache.entries.iter().filter(|e| e.session.archive_device_bytes() > 0).count(),
            "archived_device_bytes": cache.entries.iter().map(|e| e.session.archive_device_bytes()).sum::<u64>(),
            "archive_uploads": cache.archive_uploads,
            "archive_upload_failures": cache.archive_upload_failures,
            "archive_restores": cache.archive_restores,
            "archive_continuation_replacements": cache.archive_continuation_replacements,
            "archive_restore_failures": cache.archive_restore_failures,
            "archive_evictions": cache.device_archive_evictions,
            "secondary_budget_evictions": cache.budget_evictions,
            "chat_continuation_reuses": cache.chat_continuation_reuses,
            "entry_limit_evictions": cache.entry_limit_evictions,
            "released_secondary_mirrors": cache.released_mirrors,
            "device_cap_released_mirrors": cache.device_cap_released_mirrors,
            "secondary_device_bytes": charge.secondary_device,
            "last_host_trim": cache.last_host_trim.map(|(before,after)| serde_json::json!({"before_bytes":before,"after_bytes":after})),
            "retained_device_kv_bytes": device_bytes,
            "extra_budget_bytes": cache.extra_budget(),
            "budget_mode": mode,
            "archive_placement": self.archive_placement,
            "automatic_budget": cache.auto_cache,
            "key": "exact forwarded token IDs, model identity and context",
            "slot_hint": "prompt_cache_key",
            "retention": "longest history plus recent histories within the extra budget"
        })
    }

    fn retain_prefix(&self, entry: CachedSession, epoch: u64) -> bool {
        let mut cache = self.prefix_cache.lock().unwrap_or_else(|p| p.into_inner());
        if !self.prefix_cache_enabled() || self.prefix_cache_epoch.load(Ordering::Acquire) != epoch {
            return false;
        }
        let (retained, evicted) = cache.insert(entry);
        drop(cache);
        drop(evicted);
        retained
    }

    fn retain_completed_prefix(&self, entry: CachedSession, epoch: u64) -> bool {
        #[cfg(feature = "gpu-vulkan")]
        let entry = {
            if !self.prefix_cache_enabled() || self.prefix_cache_epoch.load(Ordering::Acquire) != epoch {
                return false;
            }
            let mut entry = entry;
            if let CachedStorage::Active(Session::Inkling(session)) = &entry.session {
                let estimate = session.retained_bytes(&mut std::collections::HashSet::new()) as u64;
                // Keep the original until the device copy succeeds. Archive transfers never hold the prefix lock.
                match self.with_inkling_archive_gpu(estimate, |gpu| session.archive(gpu)) {
                    Ok(Some(archive)) => {
                        entry.session = CachedStorage::Archived(std::sync::Arc::new(archive));
                        self.prefix_cache.lock().unwrap_or_else(|p| p.into_inner()).archive_uploads += 1;
                    }
                    Ok(None) => {}
                    Err(_) => {
                        self.prefix_cache.lock().unwrap_or_else(|p| p.into_inner()).archive_upload_failures += 1;
                    }
                }
            }
            entry
        };
        self.retain_prefix(entry, epoch)
    }

    // The active request keeps its Vulkan mirrors. Sibling requests can fork the
    // completed host KV pages and convolution checkpoints while it is decoding.
    fn publish_inkling_prompt(&self, session: &Session, tokens: &[u32], slot: Option<&str>, epoch: u64) {
        if tokens.len() < MIN_FORK_PREFIX.max(self.prefill_batch)
            || !matches!(self.model, Model::Inkling(_))
        {
            return;
        }
        {
            let cache = self.prefix_cache.lock().unwrap_or_else(|p| p.into_inner());
            if !self.prefix_cache_enabled() || self.prefix_cache_epoch.load(Ordering::Acquire) != epoch
                || cache.entries.iter().any(|entry| entry.model_id == self.model.identity()
                    && entry.context == self.context && entry.tokens.starts_with(tokens))
            {
                return;
            }
        }
        // Cache publication is optional; failure to allocate a snapshot must
        // not interrupt the original generation.
        if let Ok(mut fork) = self.model.new_session(self.context) {
            if fork.copy_prefix(&self.model, session, tokens.len(), tokens.len()).is_ok() {
                let mut shared = CachedSession::empty(self.model.identity(), self.context, fork);
                shared.prompt_len = tokens.len();
                shared.slot = slot.map(Box::from);
                shared.tokens.extend_from_slice(tokens);
                self.retain_prefix(shared, epoch);
            }
        }
    }

    #[cfg(feature = "gpu-vulkan")]
    fn make_gpu_kv_room(&self, session: &Session, positions: usize) {
        let required = session.device_kv_row_bytes(&self.model).saturating_mul(positions) as u64;
        if required <= session.device_kv_bytes() as u64 {
            return;
        }
        // Growing a layer can hold its old allocation and a new geometrically
        // sized allocation at the same time.
        self.evict_for_device_bytes(required.saturating_mul(2));
    }

    #[cfg(feature = "gpu-vulkan")]
    fn evict_for_device_bytes(&self, additional: u64) {
        if additional == 0 {
            return;
        }
        let Some(stats) = self.gpu.as_ref().and_then(|gpu| gpu.stats().ok()) else {
            return;
        };
        let Some(target) = stats.memory_target_bytes else {
            return;
        };
        let room = target.saturating_sub(
            stats.memory_headroom_bytes.unwrap_or(0) + stats.weight_bytes + stats.workspace_bytes,
        );
        let mut excess = stats.device_kv_bytes.saturating_add(additional).saturating_sub(room);
        if excess == 0 {
            return;
        }
        while excess != 0 {
            let mut cache = self.prefix_cache.lock().unwrap_or_else(|p| p.into_inner());
            let Some(oldest) = cache.entries.iter().position(|entry| entry.session.device_kv_bytes() != 0) else {
                break;
            };
            let session = &mut cache.entries[oldest].session;
            let reclaimable = match &*session {
                CachedStorage::Active(Session::Llama(s)) => s.reclaimable_device_kv() as u64,
                storage => storage.device_kv_bytes(),
            };
            excess = excess.saturating_sub(reclaimable);
            if let CachedStorage::Active(Session::Inkling(inkling)) = session {
                inkling.release_device_mirrors();
            } else {
                let removed = cache.entries.remove(oldest);
                drop(cache);
                // Release this owner before counting the next sibling. When it is
                // the last owner, evicting it can recover the whole shared bank.
                drop(removed);
            }
        }
    }

    pub fn prefill_batch(&self) -> usize { self.prefill_batch }

    /// Resident Qwen MoE has a separate prompt workspace qualified at batch 512.
    pub fn default_prefill_batch(&self) -> usize {
        if self.model.catalog().architecture == "qwen3moe" { self.model.max_prefill_batch() }
        else { 128 }
    }
    pub fn set_prefill_batch(&mut self, batch: usize) -> io::Result<()> {
        let maximum = self.model.max_prefill_batch();
        if !(1..=maximum).contains(&batch) {
            return Err(invalid(format!("prefill batch must be within 1..={maximum}")));
        }
        if let Model::Inkling(model) = &mut self.model {
            model.prefill_batch = batch;
        }
        self.prefill_batch = batch;
        self.refresh_configured_auto_cache();
        if self.archive_placement.configured { self.configure_inkling_archive_placement(); }
        Ok(())
    }
    fn refresh_configured_auto_cache(&mut self) {
        let enabled = self.prefix_cache.get_mut().unwrap_or_else(|p| p.into_inner()).auto_cache.is_some();
        if enabled {
            self.configure_auto_cache(self.cache_working_reserve());
        }
    }

    pub fn execution_backend(&self) -> &'static str {
        #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
        if let Some(gpu) = &self.gpu { return gpu.info().backend; }
        "cpu"
    }
    pub fn backend_details(&self) -> Json {
        #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
        if let Some(gpu) = &self.gpu {
            #[cfg(feature = "gpu-vulkan")]
            if let (Model::Llama(model), crate::gpu::GpuBackend::Vulkan(device)) = (&self.model, gpu.as_ref()) {
                if device.has_dense_graph(model.identity()) {
                    let stats = gpu.stats().ok();
                    let placement = if stats.as_ref().is_some_and(|s| s.host_weight_bytes > 0) { "mixed" } else { "vram" };
                    return serde_json::json!({"device":gpu.info(),"resident":stats,
                        "full_gpu":true,"weight_placement":placement,
                        "matrix_execution":if model.catalog.architecture == "qwen3moe" {
                            "resident Vulkan Qwen MoE graph with device attention, KV, expert selection and projections"
                        } else { "resident Vulkan dense graph with device attention, normalization, feed-forward layers and KV cache" },
                        "other_operations":"CPU token sampling",
                        "transfers":"token IDs and position control to GPU, final-token embedding and requested vocabulary scores to CPU"});
                }
            }
            #[cfg(feature = "gpu-vulkan")]
            if let Model::Glm(model) = &self.model {
                if model.full_vulkan().is_some() {
                    return serde_json::json!({"device":gpu.info(),"resident":gpu.stats().ok(),
                        "full_gpu":true,
                        "matrix_execution":"resident Vulkan GLM graph with GPU expert selection",
                        "transfers":"prefill token IDs and position control, then a selected token or requested logits or embedding"});
                }
                if model.fused_vulkan().is_some() {
                    return serde_json::json!({"device":gpu.info(),"resident":gpu.stats().ok(),
                        "matrix_execution":"fused Vulkan GLM attention and batched SwiGLU",
                        "other_operations":"CPU expert selection, output normalization, and token sampling",
                        "transfers":"decode combines attention and router readback when their weights fit; expert reduction runs on the device when grouped weights fit"});
                }
                if model.batched_vulkan().is_some() {
                    return serde_json::json!({"device":gpu.info(),"resident":gpu.stats().ok(),
                        "matrix_execution":"batched Vulkan GLM projections and SwiGLU",
                        "other_operations":"native Rust CPU tiled MLA attention, KV, normalization, routing and sampling",
                        "transfers":"projection chains and MoE layers share readbacks within the GPU weight budget"});
                }
            }
            #[cfg(feature = "gpu-vulkan")]
            if matches!((&self.model, gpu.as_ref()), (Model::Inkling(_), crate::gpu::GpuBackend::Vulkan(_))) {
                return serde_json::json!({"device":gpu.info(),"resident":gpu.stats().ok(),
                    "matrix_execution":"encoded Vulkan projections, with fused routed SITU and batched loop feedback on supported configurations",
                    "other_operations":"CPU routing, convolution, residuals and sampling; attention selects CPU or Vulkan with a session-local device KV mirror",
                    "transfers":"grouped layer inputs, router scores, expert and attention results, and final logits; fused paths keep intermediate activations on-device"});
            }
            if let Model::Inkling(_) = &self.model {
                return serde_json::json!({"device":gpu.info(),"resident":gpu.stats().ok(),
                    "matrix_execution":"native GPU encoded attention, expert and loop-control projections",
                    "other_operations":"native Rust CPU attention scores, KV, convolution, routing, residuals and sampling",
                    "transfers":"host activations and GPU projection results, with optional grouped Vulkan readbacks"});
            }
            return serde_json::json!({"device":gpu.info(),"resident":gpu.stats().ok(),
                "full_gpu":false,"weight_placement":"matrix-cache",
                "matrix_execution":"native GPU encoded GEMM/matvec", "other_operations":"native Rust CPU attention, normalization, routing, sampling", "transfers":"activations transferred per matrix operation"});
        }
        serde_json::json!({"device":"CPU","matrix_execution":"native Rust encoded matvec / tiled SGEMM"})
    }
    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    pub fn set_gpu(&mut self, gpu: std::sync::Arc<crate::gpu::GpuBackend>) {
        let enabled = self.prefix_cache_enabled();
        self.set_prefix_cache_enabled(false);
        self.model.set_gpu(gpu.clone());
        self.gpu = Some(gpu);
        self.refresh_configured_auto_cache();
        if self.archive_placement.configured { self.configure_inkling_archive_placement(); }
        self.set_prefix_cache_enabled(enabled);
    }

    #[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
    pub fn set_gpu_weight_budget(&self, budget: Option<u64>) -> io::Result<()> {
        self.gpu.as_ref().ok_or_else(|| invalid("GPU weight budget requires a GPU backend"))?
            .set_weight_budget(budget)
    }

    pub fn set_glm_tool_format(&mut self, format: GlmToolFormat) -> io::Result<()> {
        if format == GlmToolFormat::Ollama {
            format.template(self.model.catalog())?;
        }
        self.glm_tool_format = format;
        Ok(())
    }

    pub fn glm_tool_format(&self) -> GlmToolFormat {
        self.glm_tool_format
    }

    pub fn render_chat(&self, messages: &[Json], tools: &[Json]) -> io::Result<String> {
        Self::render_checkpoint_chat_with_options(self.model.catalog(), &self.tokenizer,
            messages, tools, false, self.glm_tool_format)
    }

    /// Configure the decoder from the checkpoint's actual assistant prefix.
    pub fn prepare_chat_prompt(&self, messages: &[Json], tools: &[Json], settings: &mut Generation) -> io::Result<String> {
        let mut prompt = self.render_chat_for_generation(messages, tools, settings)?;
        settings.chat_prefixes.clear();
        if settings.cache_prompt {
            use std::hash::{DefaultHasher, Hash, Hasher};
            let mut hash = DefaultHasher::new();
            tools.hash(&mut hash);
            for message in messages {
                message.hash(&mut hash);
                settings.chat_prefixes.push(hash.finish());
            }
        }
        settings.qwen_thinking = QwenThinking::Off;
        settings.qwen_tool_tokens = None;
        if matches!(self.model.catalog().architecture.as_str(), "qwen3" | "qwen3moe") {
            settings.qwen_thinking = QwenThinking::from_prompt(&prompt, &self.tokenizer)?;
            if !tools.is_empty() && settings.json_schema.is_none() {
                settings.qwen_tool_tokens = crate::tool_calls::qwen_json_tokens(self.model.catalog(), &self.tokenizer);
            }
            if settings.direct_qwen_tool {
                // Only the native JSON template accepts this opener. Tool choice
                // already requires one validated call, and the caller opted out
                // of reasoning. A switching template may already have closed it.
                if matches!(settings.qwen_thinking, QwenThinking::Open { .. }) {
                    prompt.push_str("</think>\n\n");
                }
                prompt.push_str("<tool_call>\n");
                settings.qwen_thinking = QwenThinking::Off;
            } else if settings.qwen_enable_thinking == Some(false) && matches!(settings.qwen_thinking, QwenThinking::Open { .. }) {
                return Err(invalid("This Qwen checkpoint's template requires thinking and cannot disable it"));
            }
        }
        Ok(prompt)
    }

    pub fn render_chat_for_generation(&self, messages: &[Json], tools: &[Json], settings: &Generation) -> io::Result<String> {
        let mut prompt = Self::render_checkpoint_chat_with_effort(self.model.catalog(), &self.tokenizer,
            messages, tools, settings.qwen_enable_thinking.unwrap_or(settings.glm_thinking), self.glm_tool_format, settings.inkling_effort.as_deref())?;
        if settings.inkling_chat && settings.json_schema.is_some() {
            let channel = if settings.inkling_constrained_tool { "<|content_invoke_tool_json|>" } else { "<|content_text|>" };
            prompt.push_str("<|message_model|>");
            prompt.push_str(channel);
        }
        if settings.glm_thinking && !prompt.trim_end().ends_with("<think>") {
            return Err(invalid("This chat template did not open the requested GLM thinking span"));
        }
        Ok(prompt)
    }

    /// Metadata-only rendering also allows prompt parity tests without loading
    /// a second copy of a large checkpoint's weights.
    pub fn render_checkpoint_chat(catalog: &crate::gguf::Catalog, tokenizer: &Tokenizer,
                                  messages: &[Json], tools: &[Json]) -> io::Result<String> {
        Self::render_checkpoint_chat_with_options(catalog, tokenizer, messages, tools, false, GlmToolFormat::Native)
    }

    /// Render using only GGUF metadata and the same declaration/thinking options as the server.
    pub fn render_checkpoint_chat_with_options(catalog: &crate::gguf::Catalog, tokenizer: &Tokenizer,
        messages: &[Json], tools: &[Json], enable_thinking: bool, format: GlmToolFormat) -> io::Result<String> {
        Self::render_checkpoint_chat_with_effort(catalog, tokenizer, messages, tools, enable_thinking, format, None)
    }

    fn render_checkpoint_chat_with_effort(catalog: &crate::gguf::Catalog, tokenizer: &Tokenizer,
        messages: &[Json], tools: &[Json], enable_thinking: bool, format: GlmToolFormat,
        inkling_effort: Option<&str>) -> io::Result<String> {
        let glm = catalog.architecture == "glm4moelite";
        let inkling = matches!(catalog.architecture.as_str(), "inkling2" | "inkling2_loop");
        let mut template = format.template(catalog)?;
        if inkling {
            // Hugging Face's generation tags annotate assistant-token training masks.
            // Their body is rendered verbatim at inference.
            template = std::borrow::Cow::Owned(template.replace("{%- generation -%}", "").replace("{%- endgeneration -%}", ""));
        }
        let tokens = match catalog.metadata.get("tokenizer.ggml.tokens") {
            Some(Value::Array(t)) => t,
            _ => return Err(invalid("missing vocabulary")),
        };
        for (id, piece) in tokens.iter().enumerate() {
            if tokenizer.is_special(id as u32) {
                if let Value::String(control) = piece {
                    if messages.iter().chain(tools).any(|value| contains_control(value, control)) {
                        return Err(invalid("message text contains reserved model control-token spelling"));
                    }
                }
            }
        }
        let piece = |id: Option<u32>| -> String {
            match id.and_then(|i| tokens.get(i as usize)) {
                Some(Value::String(s)) => s.clone(),
                _ => String::new(),
            }
        };
        let mut env = minijinja::Environment::new();
        env.add_filter("tojson", template_tojson);
        env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        env.set_undefined_behavior(minijinja::UndefinedBehavior::Strict);
        env.add_function(
            "raise_exception",
            |message: String| -> Result<String, minijinja::Error> {
                Err(minijinja::Error::new(
                    minijinja::ErrorKind::InvalidOperation,
                    message,
                ))
            },
        );
        if format == GlmToolFormat::Ollama && !tools.is_empty() {
            env.add_global("ollama_glm_declarations", crate::glm_tool_format::declarations(tools)?);
        }
        env.add_template("chat", &template)
            .map_err(|e| invalid(e.to_string()))?;
        let tool_value = if tools.is_empty() {
            Json::Null
        } else {
            let mut declarations = tools.to_vec();
            if inkling {
                // The Inkling renderer omits empty optional fields on the typed parameters
                // and property declarations. Keep literal data and validation schemas intact.
                for tool in &mut declarations {
                    if let Some(params) = tool.pointer_mut("/function/parameters").and_then(Json::as_object_mut) {
                        inkling_parameter_schema(params);
                    }
                }
            }
            Json::Array(declarations)
        };
        let mut normalized;
        let messages = if glm || inkling || matches!(catalog.architecture.as_str(), "qwen3" | "qwen3moe") {
            normalized = messages.to_vec();
            for message in &mut normalized {
                let object = message.as_object_mut().ok_or_else(|| invalid("message must be an object"))?;
                if object.get("role").is_some_and(|v| v == "developer") {
                    object.insert("role".into(), Json::String("system".into()));
                }
                object.entry("reasoning_content").or_insert(Json::Null);
                object.entry("tool_calls").or_insert(serde_json::json!([]));
                if object.get("content").is_none_or(Json::is_null) {
                    object.insert("content".into(), Json::String(String::new()));
                }
            }
            if inkling { order_inkling_tool_results(&mut normalized); }
            normalized.as_slice()
        } else { messages };
        let reasoning_context = if let Some(effort) = inkling_effort.filter(|_| inkling) {
            minijinja::context! { reasoning_effort => effort }
        } else { minijinja::context! {} };
        let rendered = env.get_template("chat")
            .unwrap()
            .render(minijinja::context! {
                messages => messages, tools => tool_value, custom_tools => tool_value,
                add_generation_prompt => true, tools_in_user_message => false,
                enable_thinking => enable_thinking, clear_thinking => true,
                bos_token => piece(tokenizer.bos_token_id()),
                eos_token => piece(tokenizer.eos_token_id()),
                date_string => "26 Jul 2024",
                ..reasoning_context
            })
            .map_err(|e| invalid(format!("chat template: {e}")))?;
        if inkling && messages.iter().any(|m| m[INKLING_CONTINUES] == true) {
            // The model template emits an end-sampling token for every assistant
            // message. Responses projects a single turn into several public items.
            const END: &str = "<|content_model_end_sampling|>";
            let mut parts = rendered.split(END);
            let mut joined = String::with_capacity(rendered.len());
            for message in messages.iter().filter(|m| m["role"] == "assistant") {
                joined.push_str(parts.next().ok_or_else(|| invalid("Inkling template omitted an assistant turn boundary"))?);
                if message[INKLING_CONTINUES] != true { joined.push_str(END); }
            }
            joined.push_str(parts.next().ok_or_else(|| invalid("Inkling template omitted its final assistant boundary"))?);
            if parts.next().is_some() { return Err(invalid("Unexpected Inkling template turn boundary")); }
            Ok(joined)
        } else {
            Ok(rendered)
        }
    }

    pub fn generate<F>(
        &self,
        prompt: &[u32],
        settings: &Generation,
        cancelled: &AtomicBool,
        mut emit: F,
    ) -> io::Result<Generated>
    where
        F: FnMut(&str) -> bool,
    {
        settings.validate()?;
        if settings.glm_thinking && settings.json_schema.is_some() {
            return Err(invalid("Constrained GLM thinking requires a prepared tool choice"));
        }
        let constraint = settings
            .json_schema
            .as_ref()
            .map(|schema| crate::constraint::JsonConstraint::for_channels(&self.tokenizer, schema.clone(), false, settings.qwen_thinking.grammar_tokens()))
            .transpose()?;
        self.generate_prepared(prompt, settings, constraint, None, cancelled, |delta| match delta {
            GenerationDelta::Text(text) => emit(text),
            GenerationDelta::Reasoning(_) | GenerationDelta::ReasoningDone | GenerationDelta::TextDone => true,
        })
    }

    /// The HTTP layer compiles constraints before sending headers, so malformed
    /// schemas are request errors even for SSE. Reuse that exact matcher here.
    pub(crate) fn generate_prepared<F>(
        &self,
        prompt: &[u32],
        settings: &Generation,
        constraint: Option<crate::constraint::JsonConstraint>,
        slot: Option<&str>,
        cancelled: &AtomicBool,
        emit: F,
    ) -> io::Result<Generated>
    where
        F: FnMut(GenerationDelta<'_>) -> bool,
    {
        self.generate_scheduled(prompt, settings, constraint, slot, cancelled, None, emit)
    }

    pub(crate) fn generate_scheduled<F>(
        &self,
        prompt: &[u32],
        settings: &Generation,
        constraint: Option<crate::constraint::JsonConstraint>,
        slot: Option<&str>,
        cancelled: &AtomicBool,
        schedule: Option<&dyn Fn(SchedulePoint)>,
        emit: F,
    ) -> io::Result<Generated>
    where
        F: FnMut(GenerationDelta<'_>) -> bool,
    {
        settings.validate()?;
        if settings.json_schema.is_some() != constraint.is_some() {
            return Err(invalid("generation constraint was not prepared"));
        }
        if prompt.is_empty() {
            return Err(invalid("prompt must contain at least one token"));
        }
        let output_limit = self.output_limit(settings, prompt.len())?;
        if cancelled.load(Ordering::Relaxed) {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "request cancelled",
            ));
        }
        let model_id = self.model.identity();
        let guest_context = prompt.len() + output_limit;
        let (epoch, matched, guest) = if !settings.cache_prompt {
            (None, None, false)
        } else {
            let mut cache = self.prefix_cache.lock().unwrap_or_else(|p| p.into_inner());
            let epoch = self.prefix_cache_enabled().then(|| self.prefix_cache_epoch.load(Ordering::Acquire));
            cache.entries.retain(|entry| {
                entry.model_id == model_id
                    && entry.context == self.context
                    && entry.session.compatible(&self.model)
                    && entry.tokens.len() == entry.session.position()
            });
            let best = cache.entries.iter().enumerate().filter_map(|(i, entry)| {
                let common = entry.common_prefix(prompt);
                let same_slot = slot == entry.slot.as_deref();
                let named_slot = same_slot && slot.is_some();
                // Rendering an earlier assistant turn often replaces the final
                // generation delimiter. An appended chat can rewind in place
                // without copying its entire KV bank to preserve that delimiter.
                let appended_chat = entry.chat_head.is_some_and(|(len, hash)|
                    len < settings.chat_prefixes.len() && settings.chat_prefixes.get(len - 1) == Some(&hash));
                let continuation = same_slot && (common >= entry.prompt_len
                    || ((named_slot || appended_chat) && common >= MIN_FORK_PREFIX));
                (common != 0).then_some((common, named_slot, continuation, i))
            }).max();
            let guest = slot.is_none() && guest_context <= 128
                && best.is_none_or(|(common, _, _, _)| common <= prompt.len() / 2)
                && cache.entries.iter().any(|entry| entry.tokens.len() >= 4 * guest_context);
            let matched = best
                .map(|(common, _, continuation, i)| (common.min(prompt.len() - 1), continuation, i))
                .filter(|(common, continuation, _)| !guest && (*continuation || *common >= MIN_FORK_PREFIX))
                .map(|(common, continuation, i)| {
                    if continuation && slot.is_none() && common < cache.entries[i].prompt_len
                        && prompt.len() > common + 1 {
                        cache.chat_continuation_reuses += 1;
                    }
                    // Immutable device histories remain available to other workers during transfer.
                    #[cfg(feature = "gpu-vulkan")]
                    if let Some(shared) = cache.entries[i].share_archive() {
                        let used = cache.entries.remove(i);
                        cache.entries.push(used);
                        return (common, continuation, shared);
                    }
                    (common, continuation, cache.entries.remove(i))
                });
            (epoch, matched, guest)
        };
        if guest {
            if let Some(session) = self.model.new_guest_session(guest_context, prompt.len().min(self.prefill_batch)) {
                let mut entry = CachedSession::empty(model_id, guest_context, session);
                return self.generate_in_session(prompt, settings, constraint, cancelled, schedule, emit, &mut entry, 0, None);
            }
        }
        let (mut entry, cached_prompt_tokens) = match matched {
            #[cfg(feature = "gpu-vulkan")]
            Some((common, continuation, source)) if matches!(source.session, CachedStorage::Archived(_)) => {
                let restored = match (&source.session, &self.model, self.gpu.as_deref()) {
                    (CachedStorage::Archived(archive), Model::Inkling(model), Some(crate::gpu::GpuBackend::Vulkan(gpu))) => {
                        if common == archive.position() {
                            archive.restore(gpu, model).ok()
                        } else {
                            archive.restore_prefix(gpu, model, common).ok()
                        }
                    }
                    _ => None,
                };
                match restored {
                    Some(session) => {
                        self.prefix_cache.lock().unwrap_or_else(|p| p.into_inner()).archive_restores += 1;
                        let mut entry = CachedSession::empty(model_id, self.context, Session::Inkling(session));
                        if let (true, CachedStorage::Archived(used)) = (continuation, &source.session) {
                            entry.continued_archive = Some(std::sync::Arc::downgrade(used));
                        }
                        entry.tokens.extend_from_slice(&prompt[..common]);
                        (entry, common)
                    }
                    None => {
                        let mut cache = self.prefix_cache.lock().unwrap_or_else(|p| p.into_inner());
                        cache.archive_restore_failures += 1;
                        if let CachedStorage::Archived(failed) = &source.session {
                            cache.entries.retain(|e| !matches!(&e.session, CachedStorage::Archived(a)
                                if std::sync::Arc::ptr_eq(a, failed)));
                        }
                        drop(cache);
                        (CachedSession::empty(model_id, self.context, self.model.new_session(self.context)?), 0)
                    }
                }
            }
            Some((common, true, entry)) => (entry, common),
            matched => {
                let fresh = self.model.new_session(self.context);
                if let Some((common, _, source)) = matched {
                    #[cfg(feature = "gpu-vulkan")]
                    let mut source = source;
                    let fork = fresh.and_then(|mut session| {
                        // Reserve the near-term suffix during the fork so that
                        // its first new token does not immediately recopy KV.
                        let capacity = (prompt.len() + output_limit.min(128)).min(common.saturating_mul(2));
                        #[cfg(feature = "gpu-vulkan")]
                        if let (Session::Llama(to), Model::Llama(model), CachedStorage::Active(Session::Llama(from)))
                            = (&mut session, &self.model, &mut source.session)
                        {
                            match to.share_qwen_prefix(model, from, common) {
                                Ok(true) => {
                                    let mut entry = CachedSession::empty(model_id, self.context, session);
                                    entry.tokens.extend_from_slice(&prompt[..common]);
                                    return Ok((entry, common));
                                }
                                Ok(false) => {}
                                Err(_) => {
                                    drop(session);
                                    let session = self.model.new_session(self.context)?;
                                    return Ok((CachedSession::empty(model_id, self.context, session), 0));
                                }
                            }
                        }
                        #[cfg(feature = "gpu-vulkan")]
                        self.evict_for_device_bytes(
                            session.device_kv_row_bytes(&self.model).saturating_mul(capacity) as u64,
                        );
                        let source_session = source.session.active()?;
                        if session.copy_prefix(&self.model, source_session, common, capacity).is_err() {
                            drop(session);
                            let session = self.model.new_session(self.context)?;
                            return Ok((CachedSession::empty(model_id, self.context, session), 0));
                        }
                        let mut entry = CachedSession::empty(model_id, self.context, session);
                        entry.tokens.extend_from_slice(&prompt[..common]);
                        Ok((entry, common))
                    });
                    if let Some(epoch) = epoch {
                        self.retain_prefix(source, epoch);
                    }
                    fork?
                } else {
                    (CachedSession::empty(model_id, self.context, fresh?), 0)
                }
            }
        };
        entry.session.active_mut()?.truncate(cached_prompt_tokens)?;
        entry.tokens.truncate(cached_prompt_tokens);
        entry.prompt_len = prompt.len();
        entry.chat_head = settings.chat_prefixes.last().map(|&hash| (settings.chat_prefixes.len(), hash));
        entry.slot = slot.map(Box::from);
        let mut result = self.generate_in_session(prompt, settings, constraint, cancelled, schedule, emit,
                                                 &mut entry, cached_prompt_tokens, epoch.filter(|_| schedule.is_some()))?;
        if epoch.is_some_and(|epoch| self.retain_completed_prefix(entry, epoch)) {
            result.cache_write_tokens = prompt.len() - cached_prompt_tokens;
        }
        Ok(result)
    }

    fn generate_in_session<F>(&self, prompt: &[u32], settings: &Generation,
                              mut constraint: Option<crate::constraint::JsonConstraint>,
                              cancelled: &AtomicBool, schedule: Option<&dyn Fn(SchedulePoint)>, mut emit: F,
                              entry: &mut CachedSession, cached_prompt_tokens: usize, snapshot_epoch: Option<u64>) -> io::Result<Generated>
    where F: FnMut(GenerationDelta<'_>) -> bool {
        let CachedSession { session, tokens: forwarded, slot, .. } = entry;
        let session = session.active_mut()?;
        let output_limit = self.output_limit(settings, prompt.len())?;
        #[cfg(feature = "gpu-vulkan")]
        {
            let capacity = prompt.len() + output_limit.min(128);
            if prompt.len() - cached_prompt_tokens >= self.prefill_batch * 2
                && std::env::var_os("TULEELK_PREFILL_KV_RESERVE").is_none_or(|value| value != "0")
            {
                session.reserve_prefill(&self.model, prompt.len(), capacity, self.prefill_batch)?;
            }
            self.make_gpu_kv_room(session, capacity);
        }
        let start = Instant::now();
        let suffix = &prompt[cached_prompt_tokens..];
        let last_batch = (suffix.len() - 1) % self.prefill_batch + 1;
        let tail = if last_batch >= 16 && self.model.generation_batch_tail() {
            last_batch
        } else {
            1
        };
        let (prefill, predict) = suffix.split_at(suffix.len() - tail);
        for chunk in prefill.chunks(self.prefill_batch) {
            if cancelled.load(Ordering::Relaxed) {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "request cancelled",
                ));
            }
            session.prefill_for_generation(&self.model, chunk, cancelled)?;
            forwarded.extend_from_slice(chunk);
            if let Some(schedule) = schedule {
                schedule(SchedulePoint::PrefillBatch);
            }
        }
        if cancelled.load(Ordering::Relaxed) {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "request cancelled",
            ));
        }
        if let Some(epoch) = snapshot_epoch {
            self.publish_inkling_prompt(session, forwarded, slot.as_deref(), epoch);
        }
        let track_counts = !settings.unmodified_scores();
        let greedy = settings.temperature == 0.0 && !track_counts && constraint.is_none();
        // The GPU filter is exact for an unmodified f32 distribution. Token
        // biases, penalties and grammar restrictions require all logits.
        #[cfg(feature = "gpu-vulkan")]
        let compact_temperature = (!track_counts && constraint.is_none()
            // The compact shader discards logits using the final temperature.
            // The Ollama nucleus needs their mass at unit temperature first.
            && settings.sampling_profile == SamplingProfile::Native
            && (0.05..=1.0).contains(&settings.temperature)
            && self.model.vocabulary_size() > 8192
            && std::env::var_os("TULEELK_GPU_COMPACT_LOGITS").is_none_or(|value| value != "0"))
            .then_some(settings.temperature);
        #[cfg(not(feature = "gpu-vulkan"))]
        let compact_temperature = None;
        let mut prediction = session.eval_for_generation(&self.model, predict, greedy, compact_temperature)?;
        forwarded.extend_from_slice(predict);
        if let Some(schedule) = schedule {
            schedule(SchedulePoint::PromptReady);
        }
        let prefill_seconds = start.elapsed().as_secs_f64();
        let decode = Instant::now();
        let mut rng = SampleRng::new(settings.sampling_profile, settings.seed);
        let mut counts = HashMap::<u32, usize>::new();
        let mut ranked = Vec::new();
        if track_counts {
            for &token in prompt {
                *counts.entry(token).or_default() += 1;
            }
        }
        let mut generated = vec![];
        let mut output = DecodedOutput::default();
        let mut reasoning = DecodedOutput::default();
        let mut thinking = GlmThinking::new(settings.glm_thinking);
        let mut qwen_tools = settings.qwen_tool_tokens.map(qwen_tools::Calls::new);
        let mut qwen = (settings.qwen_thinking.enabled() || qwen_tools.is_some()).then(|| qwen_reply::Reply::new(settings.qwen_thinking));
        let mut inkling = (settings.inkling_chat && settings.json_schema.is_none()).then(inkling_reply::InklingReply::default);
        let mut at_eos = false;
        let mut published = 0;
        let mut finish = "length";
        let mut final_cut = None;
        #[cfg(feature = "gpu-vulkan")]
        let burst_steps = if greedy { self.model.generation_decode_steps() } else { 1 };
        #[cfg(feature = "gpu-vulkan")]
        let mut burst = [0u32; 8];
        #[cfg(feature = "gpu-vulkan")]
        let (mut used, mut ready_steps) = (0, 0);
        for index in 0..output_limit {
            if cancelled.load(Ordering::Relaxed) {
                finish = "cancelled";
                break;
            }
            let token = match &mut prediction {
                GenerationStep::Logits(logits) => {
                    if let Some(constraint) = &mut constraint {
                        constraint.mask_logits(logits)?;
                    }
                    sample(logits, settings, &counts, &mut rng, &mut ranked)?
                }
                #[cfg(feature = "gpu-vulkan")]
                GenerationStep::Greedy(token) => {
                    if (*token as usize) >= self.model.vocabulary_size() {
                        return Err(io::Error::other("nonfinite hidden state, router or logits in the full GLM graph"));
                    }
                    *token
                }
            };
            if let Some(constraint) = &mut constraint {
                constraint.accept(token)?;
            }
            generated.push(token);
            if self.tokenizer.is_eog(token) {
                at_eos = true;
                finish = "stop";
                break;
            }
            if track_counts {
                *counts.entry(token).or_default() += 1;
            }
            let piece = self.tokenizer.token_bytes_ref(token)?;
            let (visible, reasoning_done, text_done) = if let Some(parser) = &mut inkling {
                use inkling_reply::Piece;
                match parser.push(piece, self.tokenizer.is_special(token))? {
                    Piece::Text(bytes) => (bytes, false, false),
                    Piece::Thinking(bytes) => { reasoning.append(bytes); (&[][..], false, false) }
                    Piece::EndThinking => { reasoning.finish_utf8(); (&[][..], true, false) }
                    Piece::EndText => { output.finish_utf8(); (&[][..], false, true) }
                    Piece::Hidden => (&[][..], false, false),
                }
            } else if let Some(qwen) = &mut qwen {
                let frame = qwen_tools.as_mut().map(|calls| calls.push(token, piece)).transpose()?.unwrap_or(qwen_tools::Piece::Outside);
                let done = match frame {
                    qwen_tools::Piece::Outside => qwen.push(token, piece, &mut output, &mut reasoning),
                    qwen_tools::Piece::Start => qwen.start_tool(&mut reasoning),
                    qwen_tools::Piece::Inside => false,
                };
                (&[][..], done, false)
            } else {
                let was_thinking = thinking.matched.is_some();
                let visible = thinking.split(piece, |bytes| reasoning.append(bytes));
                if thinking.matched.is_none() { reasoning.finish_utf8(); }
                (visible, was_thinking && thinking.matched.is_none(), false)
            };
            if !reasoning.text.is_empty() {
                if !emit(GenerationDelta::Reasoning(&reasoning.text)) {
                    finish = "cancelled";
                    break;
                }
                reasoning.text.clear();
            }
            if reasoning_done && !emit(GenerationDelta::ReasoningDone) {
                finish = "cancelled";
                break;
            }
            output.append(visible);
            let ready = &output.text[published..];
            if let Some(cut) = settings.stop.iter().filter_map(|s| ready.find(s)).min() {
                final_cut = Some(published + cut);
                finish = "stop";
                break;
            }
            // Hold only a possible partial stop string, plus any incomplete UTF-8.
            let retain = settings
                .stop
                .iter()
                .filter_map(|stop| {
                    stop.char_indices()
                        .rev()
                        .find(|(end, _)| ready.ends_with(&stop[..*end]))
                        .map(|(end, _)| end)
                })
                .max()
                .unwrap_or(0);
            let end = output.text.len() - if text_done { 0 } else { retain };
            if end > published {
                if !emit(GenerationDelta::Text(&output.text[published..end])) {
                    finish = "cancelled";
                    break;
                }
                published = end;
            }
            if text_done && !emit(GenerationDelta::TextDone) {
                finish = "cancelled";
                break;
            }
            if index + 1 < output_limit {
                if let Some(schedule) = schedule {
                    schedule(SchedulePoint::Decoded(index + 1));
                    if cancelled.load(Ordering::Relaxed) {
                        finish = "cancelled";
                        break;
                    }
                }
                #[cfg(feature = "gpu-vulkan")]
                if index != 0 && index % 128 == 0 {
                    self.make_gpu_kv_room(session, prompt.len() + (index + 128).min(output_limit));
                }
                #[cfg(feature = "gpu-vulkan")]
                {
                    prediction = if burst_steps > 1 {
                        if used == ready_steps {
                            let count = burst_steps.min(output_limit - index - 1);
                            ready_steps = session.eval_greedy_burst(&self.model, token, &mut burst[..count])?;
                            used = 0;
                        }
                        let next = burst[used];
                        used += 1;
                        GenerationStep::Greedy(next)
                    } else {
                        session.eval_for_generation(&self.model, &[token], greedy, compact_temperature)?
                    };
                }
                #[cfg(not(feature = "gpu-vulkan"))]
                {
                    prediction = session.eval_for_generation(&self.model, &[token], greedy, compact_temperature)?;
                }
                forwarded.push(token);
            }
        }
        if session.position() > forwarded.len() {
            session.truncate(forwarded.len())?;
        }
        if let Some(parser) = &inkling {
            if finish != "cancelled" { parser.finish(at_eos)?; }
        }
        if let Some(calls) = &mut qwen_tools {
            if finish != "cancelled" { calls.finish(at_eos)?; }
        }
        if let Some(qwen) = &mut qwen {
            if at_eos && qwen.unclosed() { return Err(io::Error::new(io::ErrorKind::InvalidData, UnclosedQwenThinking)); }
            qwen.finish(&mut output, &mut reasoning);
        }
        if finish == "stop" && thinking.matched.is_some() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, UnclosedGlmThinking));
        }
        if finish == "length" {
            reasoning.finish_utf8();
            if !reasoning.text.is_empty() && !emit(GenerationDelta::Reasoning(&reasoning.text)) {
                finish = "cancelled";
            }
        }
        let mut text = output.finish();
        if let Some(cut) = final_cut {
            text.truncate(cut);
        }
        if published < text.len() && finish != "cancelled" && !emit(GenerationDelta::Text(&text[published..])) {
            finish = "cancelled";
        }
        Ok(Generated {
            text,
            completion_tokens: generated.len(),
            reasoning_tokens: qwen.as_ref().map_or_else(|| inkling.as_ref().map_or(thinking.tokens, |p| p.reasoning_tokens), |p| p.tokens),
            native_tool_calls: inkling.map(|p| p.calls).or_else(|| qwen_tools.map(|p| p.calls)),
            token_ids: generated,
            prompt_tokens: prompt.len(),
            cached_prompt_tokens,
            cache_write_tokens: 0, // Filled only if the entry is retained below.
            finish_reason: finish.into(),
            prefill_seconds,
            decode_seconds: decode.elapsed().as_secs_f64(),
        })
    }

    pub fn embedding(&self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        self.embedding_cancellable(tokens, &AtomicBool::new(false))
    }

    pub fn embedding_cancellable(
        &self,
        tokens: &[u32],
        cancelled: &AtomicBool,
    ) -> io::Result<Vec<f32>> {
        if tokens.is_empty() || tokens.len() > self.context {
            return Err(invalid("embedding input exceeds context or is empty"));
        }
        if cancelled.load(Ordering::Relaxed) {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "request cancelled",
            ));
        }
        let mut session = self.model.new_session(tokens.len())?;
        #[cfg(feature = "gpu-vulkan")]
        self.make_gpu_kv_room(&session, tokens.len());
        let mut chunks = tokens.chunks(self.prefill_batch).peekable();
        while let Some(chunk) = chunks.next() {
            if cancelled.load(Ordering::Relaxed) {
                return Err(io::Error::new(
                    io::ErrorKind::Interrupted,
                    "request cancelled",
                ));
            }
            if chunks.peek().is_none() {
                session.prefill_cancellable(&self.model, chunk, cancelled)?;
            } else {
                session.prefill_for_generation(&self.model, chunk, cancelled)?;
            }
        }
        let mut result = session.last_embedding().to_vec();
        let norm = result.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 0.0 {
            result.iter_mut().for_each(|v| *v /= norm);
        }
        Ok(result)
    }
}

fn contains_control(value: &Json, control: &str) -> bool {
    match value {
        Json::String(text) => text.contains(control),
        Json::Array(items) => items.iter().any(|item| contains_control(item, control)),
        Json::Object(items) => items
            .iter()
            .any(|(key, item)| key.contains(control) || contains_control(item, control)),
        _ => false,
    }
}

// GLM's prompt supplies <think>. Match its closing delimiter across tokenizer
// pieces. Only confirmed reasoning bytes go to the reasoning channel. Visible
// bytes alone reach stop detection and tool parsing.
struct GlmThinking {
    matched: Option<usize>,
    tokens: usize,
}

impl GlmThinking {
    fn new(enabled: bool) -> Self {
        Self {
            matched: enabled.then_some(0),
            tokens: 0,
        }
    }

    fn split<'a>(&mut self, piece: &'a [u8], mut reasoning: impl FnMut(&[u8])) -> &'a [u8] {
        const END: &[u8] = b"</think>";
        let Some(held) = self.matched else {
            return piece;
        };
        self.tokens += 1;
        if held != 0 {
            let rest = &END[held..];
            if piece.starts_with(rest) {
                self.matched = None;
                return &piece[rest.len()..];
            }
            if rest.starts_with(piece) {
                self.matched = Some(held + piece.len());
                return &[];
            }
            reasoning(&END[..held]);
        }
        if let Some(i) = piece.windows(END.len()).position(|window| window == END) {
            reasoning(&piece[..i]);
            self.matched = None;
            return &piece[i + END.len()..];
        }
        let held = (1..END.len())
            .rev()
            .find(|&n| piece.ends_with(&END[..n]))
            .unwrap_or(0);
        reasoning(&piece[..piece.len() - held]);
        self.matched = Some(held);
        &[]
    }
}

#[derive(Default)]
struct DecodedOutput {
    text: String,
    pending: Vec<u8>,
}

impl DecodedOutput {
    fn append(&mut self, piece: &[u8]) {
        if self.pending.is_empty() {
            if let Ok(text) = std::str::from_utf8(piece) {
                self.text.push_str(text);
                return;
            }
        }
        self.pending.extend_from_slice(piece);
        let mut bytes = self.pending.as_slice();
        while !bytes.is_empty() {
            match std::str::from_utf8(bytes) {
                Ok(text) => {
                    self.text.push_str(text);
                    bytes = &[];
                }
                Err(error) => {
                    let (valid, invalid) = bytes.split_at(error.valid_up_to());
                    self.text.push_str(std::str::from_utf8(valid).expect("validated UTF-8 prefix"));
                    bytes = invalid;
                    let Some(length) = error.error_len() else {
                        break;
                    };
                    self.text.push('\u{fffd}');
                    bytes = &bytes[length..];
                }
            }
        }
        // Only the incomplete trailing UTF-8 sequence needs to survive.
        let consumed = self.pending.len() - bytes.len();
        self.pending.drain(..consumed);
    }

    fn finish_utf8(&mut self) {
        if !self.pending.is_empty() {
            self.text.push('\u{fffd}');
            self.pending.clear();
        }
    }

    fn finish(mut self) -> String {
        self.finish_utf8();
        self.text
    }
}

impl Generation {
    fn unmodified_scores(&self) -> bool {
        self.logit_bias.is_empty()
            && self.repeat_penalty == 1.0
            && self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
    }
    /// Resolve an optional development cap without imposing a benchmark cap.
    /// Explicit finite limits that do not fit fail rather than truncate input.
    pub fn output_limit(&self, prompt_tokens: usize, context: usize) -> io::Result<usize> {
        self.resolve_output_limit(prompt_tokens, context, false)
    }

    fn resolve_output_limit(&self, prompt_tokens: usize, context: usize, fit: bool) -> io::Result<usize> {
        let available = context.checked_sub(prompt_tokens)
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid("prompt leaves no output space in configured context"))?;
        if self.max_tokens == 0 {
            Ok(available)
        } else if fit || self.max_tokens <= available {
            Ok(self.max_tokens.min(available))
        } else {
            Err(invalid("prompt plus requested output exceeds configured context"))
        }
    }

    pub fn requested_output_limit(&self) -> Option<usize> {
        (self.max_tokens != 0).then_some(self.max_tokens)
    }

    pub fn validate(&self) -> io::Result<()> {
        if !self.temperature.is_finite()
            || self.temperature < 0.0
            || !self.top_p.is_finite()
            || !(0.0..=1.0).contains(&self.top_p)
            || (self.top_p == 0.0 && self.sampling_profile == SamplingProfile::Native)
            || !self.min_p.is_finite()
            || !(0.0..=1.0).contains(&self.min_p)
            || !self.repeat_penalty.is_finite()
            || self.repeat_penalty <= 0.0
            || !self.frequency_penalty.is_finite()
            || self.frequency_penalty.abs() > 2.0
            || !self.presence_penalty.is_finite()
            || self.presence_penalty.abs() > 2.0
            || self.stop.len() > 4
            || self.stop.iter().any(|s| s.is_empty() || s.len() > 1024)
            || self
                .logit_bias
                .values()
                .any(|v| !v.is_finite() || v.abs() > 100.0)
        {
            return Err(invalid("invalid generation settings"));
        }
        if self.json_schema.is_some() && !self.stop.is_empty() {
            return Err(invalid(
                "stop sequences cannot be combined with constrained JSON output",
            ));
        }
        Ok(())
    }
}

fn sample(
    logits: &[f32],
    settings: &Generation,
    counts: &HashMap<u32, usize>,
    rng: &mut SampleRng,
    ranked: &mut Vec<(u32, f32)>,
) -> io::Result<u32> {
    let unmodified = settings.unmodified_scores();
    let candidates = logits.iter().enumerate().filter_map(|(i, &v)| {
        let token = i as u32;
        let score = if unmodified {
            v + 0.0
        } else {
            let count = counts.get(&token).copied().unwrap_or(0);
            let mut score = v + settings.logit_bias.get(&token).copied().unwrap_or(0.0);
            if count > 0 {
                score = if score > 0.0 {
                    score / settings.repeat_penalty
                } else {
                    score * settings.repeat_penalty
                };
                score -= settings.presence_penalty + settings.frequency_penalty * count as f32;
            }
            score
        };
        score.is_finite().then_some((token, score))
    });
    if settings.temperature == 0.0 {
        return candidates
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .map(|(token, _)| token)
            .ok_or_else(|| invalid("no finite logits to sample"));
    }
    ranked.clear();
    if unmodified && settings.top_k > 0 && settings.top_k <= logits.len() / 8 {
        collect_top_logits(logits, settings.top_k, ranked);
    } else {
        ranked.extend(candidates);
    }
    if ranked.is_empty() {
        return Err(invalid("no finite logits to sample"));
    }
    filter_sample_weights(ranked, settings);
    Ok(rng.choose(ranked))
}

// Scan in token-ID order. Once k finite candidates have been selected, a
// later score tied with the kth cannot displace the earlier token ID.
fn collect_top_logits(logits: &[f32], k: usize, ranked: &mut Vec<(u32, f32)>) {
    let mut cutoff = f32::NEG_INFINITY;
    for (id, &score) in logits.iter().enumerate() {
        if score > cutoff && score.is_finite() {
            ranked.push((id as u32, score + 0.0));
            if ranked.len() == 2 * k {
                let (_, kth, _) = ranked.select_nth_unstable_by(k - 1, logit_order);
                cutoff = kth.1;
                ranked.truncate(k);
            }
        }
    }
}

fn logit_order(a: &(u32, f32), b: &(u32, f32)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then(a.0.cmp(&b.0))
}

fn filter_sample_weights(ranked: &mut Vec<(u32, f32)>, settings: &Generation) {
    if settings.top_k > 0 && settings.top_k < ranked.len() {
        ranked.select_nth_unstable_by(settings.top_k, logit_order);
        ranked.truncate(settings.top_k);
    }
    ranked.sort_unstable_by(logit_order);
    let maximum = ranked[0].1;
    // Min-p compares raw logits against the most probable token. Its prefix
    // intersects the nucleus; its discarded tail still counts toward top-p.
    let min_p_keep = if settings.min_p > 0.0 {
        let floor = maximum + settings.min_p.ln();
        ranked.partition_point(|&(_, score)| score >= floor)
    } else {
        ranked.len()
    };
    if settings.sampling_profile != SamplingProfile::Native {
        if settings.top_p < 1.0 {
            // llama.cpp computes and accumulates normalized f32 probabilities.
            let total: f32 = ranked.iter().map(|&(_, score)| (score - maximum).exp()).sum();
            let mut mass = 0.0;
            let last = ranked.iter().position(|&(_, score)| {
                mass += (score - maximum).exp() / total;
                mass >= settings.top_p
            });
            if let Some(last) = last {
                ranked.truncate(last + 1);
            }
        }
        ranked.truncate(min_p_keep);
    }
    let scaled_peak = maximum / settings.temperature;
    let scale_first = settings.sampling_profile != SamplingProfile::Native && scaled_peak.is_finite();
    for (_, weight) in ranked.iter_mut() {
        // The reference divides logits in its temperature stage, before the
        // distribution stage subtracts the peak. Keep the stable fallback for
        // a temperature small enough to overflow the scaled peak.
        *weight = if scale_first {
            (*weight / settings.temperature - scaled_peak).exp()
        } else {
            ((*weight - maximum) / settings.temperature).exp()
        };
    }
    if settings.sampling_profile == SamplingProfile::Native {
        let total: f32 = ranked.iter().map(|x| x.1).sum();
        let mut sum = 0.0;
        let keep = ranked.iter().position(|x| {
            sum += x.1;
            sum >= total * settings.top_p
        }).unwrap_or(ranked.len() - 1) + 1;
        ranked.truncate(keep.min(min_p_keep));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "gpu-vulkan")]
    #[test]
    #[ignore = "requires TULEELK_QWEN_SHARED_KV=1, Qwen3-30B-A3B GGUF and Vulkan"]
    fn qwen_device_pressure_releases_last_bank_owner_before_evicting_unrelated_history() -> io::Result<()> {
        let path = std::env::var_os("TULEELK_QWEN_TEST_GGUF").expect("set TULEELK_QWEN_TEST_GGUF");
        let mut runtime = Runtime::load(Path::new(&path), 1024, "qwen3-30b-a3b".into())?;
        let gpu = std::sync::Arc::new(crate::gpu::GpuBackend::new_vulkan_dense(None)?);
        runtime.set_gpu(gpu.clone());
        runtime.model.prepare_gpu()?;
        let Model::Llama(model) = &runtime.model else { panic!("expected a Qwen3-30B-A3B checkpoint") };
        let mut original = model.new_session(1024)?;
        let mut fork = model.new_session(1024)?;
        let mut unrelated = model.new_session(1024)?;
        let prompt: Vec<_> = (0..512).map(|i| 500 + i % 199).collect();
        original.prefill_no_logits(model, &prompt)?;
        assert!(fork.share_qwen_prefix(model, &mut original, 512)?);
        unrelated.prefill_no_logits(model, &[700, 701])?;
        let unrelated = Session::Llama(unrelated);
        let unrelated_bytes = unrelated.device_kv_bytes() as u64;
        assert!(unrelated_bytes > 0);
        let cache = runtime.prefix_cache.get_mut().unwrap();
        for (slot, session) in [("first", Session::Llama(original)), ("fork", Session::Llama(fork)), ("unrelated", unrelated)] {
            let mut entry = CachedSession::empty(runtime.model.identity(), runtime.context, session);
            entry.slot = Some(Box::from(slot));
            cache.entries.push(entry);
        }
        // Demand one byte more than the free room. Neither shared owner has a
        // tail, so both must go before any bytes are freed. The third entry fits.
        let target = 32 << 30;
        match &*gpu {
            crate::gpu::GpuBackend::Vulkan(device) => device.set_memory_target(target)?,
            #[cfg(feature = "gpu-drivers")]
            _ => unreachable!(),
        }
        let stats = gpu.stats()?;
        let free = target - stats.memory_headroom_bytes.unwrap() - stats.weight_bytes - stats.workspace_bytes - stats.device_kv_bytes;
        runtime.evict_for_device_bytes(free + 1);
        let cache = runtime.prefix_cache.get_mut().unwrap();
        assert_eq!(cache.entries.len(), 1);
        assert_eq!(cache.entries[0].slot.as_deref(), Some("unrelated"));
        assert_eq!(gpu.stats()?.device_kv_bytes, unrelated_bytes);
        Ok(())
    }

    #[test]
    fn glm_thinking_returns_only_visible_bytes_regardless_of_piece_boundaries() {
        let before = b"example <tool_call>unused</tool_call> </thinX <<";
        let ending = b"</think>";
        let after = b"answer <tool_call>chosen</tool_call> and a later </think>";
        for split in 0..=ending.len() {
            let mut span = GlmThinking::new(true);
            let mut thinking = Vec::new();
            let mut append = |part: &[u8]| thinking.extend_from_slice(part);
            assert!(span.split(before, &mut append).is_empty());
            let mut left = ending[..split].to_vec();
            let mut right = ending[split..].to_vec();
            if right.is_empty() {
                left.extend_from_slice(after);
            } else {
                right.extend_from_slice(after);
            }
            let mut visible = span.split(&left, &mut append).to_vec();
            visible.extend_from_slice(span.split(&right, &mut append));
            assert_eq!(thinking, before);
            assert_eq!(visible, after);
            assert!(span.matched.is_none());
        }
        let mut open = GlmThinking::new(true);
        let mut thinking = Vec::new();
        assert!(open.split(b"<tool_call>unfinished</tool_call></thi", |p| thinking.extend_from_slice(p)).is_empty());
        assert_eq!(thinking, b"<tool_call>unfinished</tool_call>");
        assert_eq!(open.tokens, 1);
        let mut disabled = GlmThinking::new(false);
        assert_eq!(disabled.split(after, |_| panic!("unexpected reasoning")), after);
        assert_eq!(disabled.tokens, 0);
    }
    #[test]
    fn glm_thinking_limits_and_visible_stop_strings_do_not_publish_partial_reasoning() {
        let runtime = cache_runtime();
        let mut settings = Generation {
            glm_thinking: true, max_tokens: 2, temperature: 0.0,
            logit_bias: HashMap::from([(65, 100.0)]), stop: vec!["A".into()],
            ..Default::default()
        };
        let cancelled = AtomicBool::new(false);
        let result = runtime.generate(&[256, 98], &settings, &cancelled, |_| panic!("unexpected visible text")).unwrap();
        assert!(result.text.is_empty());
        assert_eq!((result.finish_reason.as_str(), result.reasoning_tokens, result.completion_tokens), ("length", 2, 2));
        settings.logit_bias = HashMap::from([(257, 100.0)]);
        let error = runtime.generate(&[256, 98], &settings, &cancelled, |_| true).unwrap_err();
        assert!(error.get_ref().is_some_and(|cause| cause.is::<UnclosedGlmThinking>()));
        settings.json_schema = Some(serde_json::json!({"type":"object"}));
        settings.stop.clear();
        let error = runtime.generate(&[256, 98], &settings, &cancelled, |_| true).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(error.to_string().contains("prepared tool choice"));
    }
    #[test]
    fn unlimited_output_uses_remaining_context_and_finite_caps_are_explicit() {
        let mut settings = Generation::default();
        assert_eq!(settings.requested_output_limit(), None);
        assert_eq!(settings.output_limit(11_000, 202_752).unwrap(), 191_752);
        assert!(settings.output_limit(64, 64).is_err());
        assert!(settings.output_limit(65, 64).is_err());
        settings.max_tokens = 23;
        assert_eq!(settings.output_limit(40, 64).unwrap(), 23);
        assert_eq!(settings.resolve_output_limit(63, 64, true).unwrap(), 1);
        assert!(settings.resolve_output_limit(64, 64, true).is_err());
        assert!(settings.output_limit(42, 64).is_err());
        settings.max_tokens = usize::MAX;
        assert!(settings.output_limit(1, 64).is_err());
        let runtime = cache_runtime();
        let no_eos = Generation { temperature: 0.0,
            logit_bias: HashMap::from([(65, 100.0)]), ..Default::default() };
        let result = runtime.generate(&[256, 97, 98], &no_eos, &AtomicBool::new(false), |_| true).unwrap();
        assert_eq!(result.completion_tokens, 61);
        assert_eq!(result.finish_reason, "length");
        let eos = Generation { temperature: 0.0,
            logit_bias: HashMap::from([(257, 100.0)]), ..Default::default() };
        let result = runtime.generate(&[256, 97, 98], &eos, &AtomicBool::new(false), |_| true).unwrap();
        assert_eq!(result.completion_tokens, 1);
        assert_eq!(result.finish_reason, "stop");
    }
    #[test]
    fn model_tojson_preserves_llama_spacing_order_and_unicode() {
        let mut env = minijinja::Environment::new();
        env.add_filter("tojson", template_tojson);
        env.add_template("plain", "{{ value|tojson }}").unwrap();
        env.add_template("pretty", "{{ value|tojson(indent=4) }}")
            .unwrap();
        env.add_template("ascii", "{{ value|tojson(ensure_ascii=true) }}")
            .unwrap();
        let value = serde_json::json!({"name":"🦌","html":"<x>"});
        assert_eq!(
            env.get_template("plain")
                .unwrap()
                .render(minijinja::context!(value=>value))
                .unwrap(),
            "{\"name\": \"🦌\", \"html\": \"<x>\"}"
        );
        assert_eq!(
            env.get_template("pretty")
                .unwrap()
                .render(minijinja::context!(value=>value))
                .unwrap(),
            "{\n    \"name\": \"🦌\",\n    \"html\": \"<x>\"\n}"
        );
        assert!(env
            .get_template("ascii")
            .unwrap()
            .render(minijinja::context!(value=>value))
            .unwrap()
            .contains("\\ud83e\\udd8c"));
    }
    fn cache_runtime() -> Runtime {
        use crate::gguf::Value as M;
        fn string(b: &mut Vec<u8>, s: &str) { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); }
        fn value(b: &mut Vec<u8>, v: &M) {
            match v {
                M::Unsigned(v) => b.extend(v.to_le_bytes()),
                M::String(v) => string(b,v),
                M::Array(v) => { let kind=if matches!(v.first(),Some(M::String(_))) {8u32}else{10}; b.extend(kind.to_le_bytes()); b.extend((v.len()as u64).to_le_bytes()); for x in v {value(b,x);} },
                _ => unreachable!(),
            }
        }
        let mut extra=0;let tokens:Vec<M>=(0u32..256).map(|b| {
            let cp=if (33..=126).contains(&b)||(161..=172).contains(&b)||(174..=255).contains(&b){b}else{let x=256+extra;extra+=1;x};
            M::String(char::from_u32(cp).unwrap().to_string())
        }).chain([M::String("<|begin_of_text|>".into()),M::String("<|eot_id|>".into())]).collect();
        let mut types=vec![M::Unsigned(1);256];types.extend([M::Unsigned(3),M::Unsigned(3)]);
        let mut metadata=vec![("general.architecture",M::String("llama".into())),("tokenizer.ggml.model",M::String("gpt2".into())),("tokenizer.ggml.pre",M::String("llama-bpe".into())),("tokenizer.ggml.tokens",M::Array(tokens)),("tokenizer.ggml.token_type",M::Array(types)),("tokenizer.ggml.merges",M::Array(vec![])),("tokenizer.ggml.bos_token_id",M::Unsigned(256)),("tokenizer.ggml.eos_token_id",M::Unsigned(257))];
        for (name,n) in [("llama.block_count",1),("llama.embedding_length",2),("llama.feed_forward_length",2),("llama.attention.head_count",1),("llama.attention.head_count_kv",1),("llama.context_length",64),("llama.vocab_size",258)] { metadata.push((name,M::Unsigned(n))); }
        let mut tensors:Vec<(&str,Vec<u64>,Vec<f32>)>=vec![("token_embd.weight",vec![2,258],(0..258).flat_map(|i|[(i as f32-129.)/129.,(i as f32%7.-3.)/7.]).collect()),("output_norm.weight",vec![2],vec![1.,1.]),("rope_freqs.weight",vec![1],vec![2.])];
        for op in ["attn_norm","ffn_norm"] { tensors.push((if op=="attn_norm"{"blk.0.attn_norm.weight"}else{"blk.0.ffn_norm.weight"},vec![2],vec![1.,1.])); }
        for name in ["blk.0.attn_q.weight","blk.0.attn_k.weight","blk.0.attn_v.weight","blk.0.attn_output.weight","blk.0.ffn_gate.weight","blk.0.ffn_up.weight","blk.0.ffn_down.weight"] {
            tensors.push((name,vec![2,2],vec![0.5,0.125,-0.25,0.75]));
        }
        let mut b=b"GGUF".to_vec(); b.extend(3u32.to_le_bytes()); b.extend((tensors.len()as u64).to_le_bytes());b.extend((metadata.len()as u64).to_le_bytes());
        for (name,v) in metadata { string(&mut b,name);b.extend(match &v{M::String(_)=>8u32,M::Array(_)=>9,_=>10}.to_le_bytes());value(&mut b,&v); }
        let mut payload=vec![];
        for (name,dims,values) in tensors {while payload.len()%32!=0{payload.push(0);}string(&mut b,name);b.extend((dims.len()as u32).to_le_bytes());for d in dims{b.extend(d.to_le_bytes());}b.extend(0u32.to_le_bytes());b.extend((payload.len()as u64).to_le_bytes());for v in values{payload.extend(v.to_le_bytes());}}
        while b.len()%32!=0{b.push(0);}b.extend(payload);
        let path=std::env::temp_dir().join(format!("tuleelk-prefix-test-{}.gguf",uuid::Uuid::new_v4()));std::fs::write(&path,b).unwrap();let runtime=Runtime::load(&path,64,"cache-test".into()).unwrap();std::fs::remove_file(path).unwrap();runtime
    }
    fn same_generation(a: &Generated, b: &Generated) {
        assert_eq!(a.text,b.text);assert_eq!(a.token_ids,b.token_ids);assert_eq!(a.finish_reason,b.finish_reason);assert_eq!(a.prompt_tokens,b.prompt_tokens);assert_eq!(a.completion_tokens,b.completion_tokens);
    }
    #[test]
    fn scheduling_keeps_prefill_batches_and_prompt_predictions_in_order() {
        let mut runtime = cache_runtime();
        runtime.set_prefill_batch(2).unwrap();
        let cancel = AtomicBool::new(false);
        let prompt = [256, 97, 98, 99, 100, 101, 102];
        let settings = Generation { max_tokens: 4, temperature: 0.9, seed: 42, ..Default::default() };
        let observed = std::cell::RefCell::new(Vec::new());
        let output = runtime.generate_scheduled(
            &prompt, &settings, None, None, &cancel, Some(&|point| observed.borrow_mut().push(point)),
            |_| true,
        ).unwrap();
        assert_eq!(&observed.borrow()[..4], &[
            SchedulePoint::PrefillBatch, SchedulePoint::PrefillBatch,
            SchedulePoint::PrefillBatch, SchedulePoint::PromptReady,
        ]);
        assert_eq!(observed.borrow()[4], SchedulePoint::Decoded(1));
        let fresh = cache_runtime();
        same_generation(&output, &fresh.generate(&prompt, &settings, &cancel, |_| true).unwrap());
    }

    #[test]
    fn interleaving_preserves_each_sessions_tokens_and_sampler_state() {
        let runtime = cache_runtime();
        let oracle = cache_runtime();
        oracle.set_prefix_cache_enabled(false);
        let settings = Generation { max_tokens: 16, temperature: 0.9, seed: 42, ..Default::default() };
        let prompt_a = [256, 97, 98];
        let prompt_b = [256, 99, 100];
        let cancel = AtomicBool::new(false);
        let interleaved = std::cell::Cell::new(false);
        let run_other = |generated| {
            if generated == SchedulePoint::Decoded(1) {
                let b = runtime.generate(&prompt_b, &settings, &cancel, |_| true).unwrap();
                let expected = oracle.generate(&prompt_b, &settings, &cancel, |_| true).unwrap();
                same_generation(&b, &expected);
                interleaved.set(true);
            }
        };
        let a = runtime.generate_scheduled(
            &prompt_a, &settings, None, None, &cancel, Some(&run_other), |_| true,
        ).unwrap();
        assert!(interleaved.get());
        same_generation(&a, &oracle.generate(&prompt_a, &settings, &cancel, |_| true).unwrap());
        let fork = [256, 97, 101];
        same_generation(
            &runtime.generate(&fork, &settings, &cancel, |_| true).unwrap(),
            &oracle.generate(&fork, &settings, &cancel, |_| true).unwrap(),
        );
    }

    #[test]
    fn cancelling_while_parked_performs_no_next_forward() {
        let runtime = cache_runtime();
        let prompt = [256, 97, 98];
        let cancel = AtomicBool::new(false);
        let settings = Generation { max_tokens: 16, temperature: 0.9, seed: 42, ..Default::default() };
        let result = runtime.generate_scheduled(
            &prompt, &settings, None, None, &cancel, Some(&|at| { if at == SchedulePoint::Decoded(1) { cancel.store(true, Ordering::Relaxed); } }),
            |_| true,
        ).unwrap();
        assert_eq!(result.finish_reason, "cancelled");
        assert_eq!(result.completion_tokens, 1);
        let cache = runtime.prefix_cache.lock().unwrap();
        assert_eq!(cache.entries.last().unwrap().tokens, prompt);
    }

    #[test]
    fn cached_generation_matches_fresh_across_identical_longer_shorter_and_branched_prompts() {
        let runtime=cache_runtime();let fresh=cache_runtime();fresh.set_prefix_cache_enabled(false);
        let settings=Generation{max_tokens:4,temperature:0.9,seed:42,..Default::default()};
        for prompt in [vec![256,97,98],vec![256,97,98],vec![256,97,98,99,100],vec![256,97],vec![256,97,120]] {
            let result=runtime.generate(&prompt,&settings,&AtomicBool::new(false),|_|true).unwrap();
            let plain=fresh.generate(&prompt,&settings,&AtomicBool::new(false),|_|true).unwrap();same_generation(&result,&plain);
            assert_eq!(result.cache_write_tokens,prompt.len()-result.cached_prompt_tokens);
            assert_eq!((plain.cached_prompt_tokens,plain.cache_write_tokens),(0,0));
            let cache=runtime.prefix_cache.lock().unwrap();let entry=cache.entries.last().unwrap();
            assert_eq!(entry.session.position(),entry.tokens.len());
            assert_eq!(&entry.tokens[..prompt.len()],prompt.as_slice());
            // The final sampled token, whether EOS or output-budget final, was
            // not evaluated. Every earlier sampled token was forwarded exactly once.
            assert_eq!(entry.tokens.len(),prompt.len()+result.token_ids.len().saturating_sub(1));
        }
    }
    #[test]
    fn cache_recomputes_final_prompt_token_and_preserves_only_forwarded_tokens() {
        let runtime=cache_runtime();let prompt=[256,97,98];
        let settings=Generation{max_tokens:3,temperature:0.0,logit_bias:HashMap::from([(65,100.0)]),..Default::default()};
        let first=runtime.generate(&prompt,&settings,&AtomicBool::new(false),|_|true).unwrap();
        assert_eq!((first.cached_prompt_tokens,first.cache_write_tokens),(0,3));
        let second=runtime.generate(&prompt,&settings,&AtomicBool::new(false),|_|true).unwrap();
        assert_eq!((second.cached_prompt_tokens,second.cache_write_tokens),(2,1));same_generation(&first,&second);
        let eos=Generation{logit_bias:HashMap::from([(257,100.0)]),..settings.clone()};
        let result=runtime.generate(&prompt,&eos,&AtomicBool::new(false),|_|true).unwrap();assert_eq!(result.token_ids,[257]);
        let cache=runtime.prefix_cache.lock().unwrap();assert_eq!(cache.entries.last().unwrap().tokens,prompt);
        drop(cache);
        let stop=Generation{stop:vec!["A".into()],..settings};
        let result=runtime.generate(&prompt,&stop,&AtomicBool::new(false),|_|true).unwrap();assert_eq!(result.text,"");
        assert_eq!(runtime.prefix_cache.lock().unwrap().entries.last().unwrap().tokens,prompt);
    }
    #[test]
    fn active_inkling_prompt_can_serve_a_sibling_without_losing_private_history() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/native-decoders/inkling2-serving.gguf");
        let runtime = Runtime::load(&path, 640, "active-prefix".into()).unwrap();
        let mut parent = runtime.model.new_session(640).unwrap();
        let prefix: Vec<u32> = (0..256).map(|i| (i * 7 + 3) % 64).collect();
        parent.prefill_no_logits(&runtime.model, &prefix).unwrap();
        let epoch = runtime.prefix_cache_epoch.load(Ordering::Acquire);
        runtime.publish_inkling_prompt(&parent, &prefix, Some("parent"), epoch);
        parent.eval(&runtime.model, 9).unwrap();

        let mut sibling = prefix.clone();
        sibling.extend([25, 31, 18]);
        let settings = Generation { temperature: 0., max_tokens: 3, ..Generation::default() };
        let cancelled = AtomicBool::new(false);
        let warm = runtime.generate(&sibling, &settings, &cancelled, |_| true).unwrap();
        assert_eq!(warm.cached_prompt_tokens, prefix.len());
        runtime.set_prefix_cache_enabled(false);
        let cold = runtime.generate(&sibling, &settings, &cancelled, |_| true).unwrap();
        same_generation(&warm, &cold);
        assert_eq!(parent.position(), prefix.len() + 1);
        runtime.set_prefix_cache_enabled(true);
        runtime.publish_inkling_prompt(&parent, &prefix, Some("parent"), epoch);
        assert!(runtime.prefix_cache.lock().unwrap().entries.is_empty());
    }

    #[test]
    fn split_cache_pressure_uses_each_pool_and_preserves_histories_under_device_only_pressure() {
        let mut charge = CacheCharges { secondary_host: 8, secondary_device: 60, ..Default::default() };
        let pressure = CachePressure::new(&charge, Some(10), Some(65), 75);
        assert!(!pressure.host_over && pressure.mirror_excess == 0);
        charge.secondary_device = 72;
        let pressure = CachePressure::new(&charge, Some(10), Some(65), 75);
        assert!(!pressure.host_over && pressure.release_mirrors_first(3, true));
        assert_eq!(pressure.mirror_excess, 7);
        charge.secondary_device = 52;
        charge.secondary_host = 12;
        let pressure = CachePressure::new(&charge, Some(10), Some(65), 75);
        assert!(pressure.host_over && !pressure.release_mirrors_first(3, true));
        charge.secondary_device = 70;
        let pressure = CachePressure::new(&charge, Some(10), Some(65), 75);
        assert!(pressure.host_over && pressure.release_mirrors_first(3, true));
        let combined = CachePressure::new(&charge, None, None, 10);
        assert_eq!(combined.mirror_excess, 72);
    }

    #[test]
    fn automatic_inkling_budget_reports_measurements_and_allows_manual_override() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/native-decoders/inkling2-serving.gguf");
        let mut runtime = Runtime::load(&path, 64, "auto-cache".into()).unwrap();
        runtime.set_inkling_secondary_cache_auto().unwrap();
        let status = runtime.prefix_cache_details();
        assert_eq!(status["budget_mode"], "auto");
        assert_eq!(status["automatic_budget"]["target_percent"], 85);
        assert_eq!(status["automatic_budget"]["device_required"], false);
        assert_eq!(status["automatic_budget"]["computed_budget_bytes"], status["extra_budget_bytes"]);
        runtime.set_inkling_secondary_cache_mib(42).unwrap();
        let manual = runtime.prefix_cache_details();
        assert_eq!(manual["budget_mode"], "manual");
        assert_eq!(manual["extra_budget_bytes"], 42 << 20);
        assert!(manual["automatic_budget"].is_null());
    }

    #[cfg(feature = "gpu-vulkan")]
    #[test]
    #[ignore = "requires a Vulkan Radeon with measurable DRM headroom"]
    fn gpu_first_worker_archive_handles_fork_and_revisit() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/native-decoders/inkling2-serving.gguf");
        let mut runtime = Runtime::load(&path, 640, "archive-checkout".into()).unwrap();
        runtime.set_gpu(std::sync::Arc::new(crate::gpu::GpuBackend::new_vulkan(None).unwrap()));
        runtime.memory_profile = Some(crate::placement::MemoryProfile::MaxVram);
        runtime.configure_inkling_archive_placement();
        let worker: Vec<u32> = (0..260).map(|i| (i * 7 + 3) % 64).collect();
        let mut fork = worker[..129].to_vec();
        fork.extend([42, 17, 9]);
        let settings = Generation { max_tokens: 2, temperature: 0., ..Default::default() };
        let cancel = AtomicBool::new(false);
        let original = runtime.generate(&worker, &settings, &cancel, |_| true).unwrap();
        let first = runtime.prefix_cache_details();
        assert_eq!(first["archived_entries"], 1);
        assert!(first["archived_device_bytes"].as_u64().unwrap() > 0);
        let branch = runtime.generate(&fork, &settings, &cancel, |_| true).unwrap();
        assert_eq!(branch.cached_prompt_tokens, 129);
        let resumed = runtime.generate(&worker, &settings, &cancel, |_| true).unwrap();
        assert_eq!(resumed.cached_prompt_tokens, worker.len() - 1);
        same_generation(&original, &resumed);
        let mut continued = worker.clone();
        continued.push((original.token_ids[0] + 1) % 64);
        runtime.generate(&continued, &settings, &cancel, |_| true).unwrap();
        let cache = runtime.prefix_cache_details();
        assert_eq!(cache["archived_entries"], 2);
        assert!(cache["archive_continuation_replacements"].as_u64().unwrap() >= 1);
        assert!(cache["archive_restores"].as_u64().unwrap() >= 2);
        assert_eq!(cache["archive_restore_failures"], 0);
        runtime.set_prefix_cache_enabled(false);
        let fresh = runtime.generate(&fork, &settings, &cancel, |_| true).unwrap();
        same_generation(&branch, &fresh);
    }

    #[test]
    fn one_shot_requests_leave_other_callers_cache_available() {
        let runtime = cache_runtime();
        let prompt = [256, 97, 98, 99];
        let kept = Generation { max_tokens: 2, temperature: 0., ..Default::default() };
        let one_shot = Generation { cache_prompt: false, ..kept.clone() };
        let cancel = AtomicBool::new(false);
        let initial = runtime.generate(&prompt, &kept, &cancel, |_| true).unwrap();
        let before = runtime.prefix_cache_details();
        let fresh = runtime.generate(&prompt, &one_shot, &cancel, |_| true).unwrap();
        assert_eq!((fresh.cached_prompt_tokens, fresh.cache_write_tokens), (0, 0));
        assert_eq!(before, runtime.prefix_cache_details());
        same_generation(&initial, &fresh);
        let reused = runtime.generate(&prompt, &kept, &cancel, |_| true).unwrap();
        assert_eq!(reused.cached_prompt_tokens, prompt.len() - 1);
        same_generation(&initial, &reused);
    }

    #[test]
    fn appended_chat_reuses_exact_kv_across_changed_generation_delimiter() {
        let runtime = cache_runtime();
        let cancel = AtomicBool::new(false);
        let mut settings = Generation { temperature: 0.0, max_tokens: 1,
            chat_prefixes: vec![17, 31], ..Default::default() };
        let mut prompt = vec![97; 40];
        prompt.extend([100, 101]);
        runtime.generate(&prompt, &settings, &cancel, |_| true).unwrap();
        let mut next = prompt[..40].to_vec();
        next.extend([104, 105, 106]);
        settings.chat_prefixes.extend([45, 57]);
        let warm = runtime.generate(&next, &settings, &cancel, |_| true).unwrap();
        let cold = cache_runtime().generate(&next, &settings, &cancel, |_| true).unwrap();
        same_generation(&warm, &cold);
        assert_eq!(warm.cached_prompt_tokens, 40);
        assert_eq!(runtime.prefix_cache_details()["retained_entries"], 1);
        assert_eq!(runtime.prefix_cache_details()["chat_continuation_reuses"], 1);
        settings.chat_prefixes = vec![17, 99, 57];
        next[40] = 107;
        runtime.generate(&next, &settings, &cancel, |_| true).unwrap();
        assert_eq!(runtime.prefix_cache_details()["retained_entries"], 2);
    }

    #[test]
    fn cache_pressure_retains_worker_over_recoverable_coordinator_branch() {
        let runtime = cache_runtime();
        let settings = Generation { temperature: 0.0, max_tokens: 1, ..Default::default() };
        let cancel = AtomicBool::new(false);
        let worker = vec![96; 42];
        let branch = vec![97; 44];
        for prompt in [&worker, &branch] {
            runtime.generate(prompt, &settings, &cancel, |_| true).unwrap();
        }
        {
            let mut cache = runtime.prefix_cache.lock().unwrap();
            let charges = cache.charges(cache.primary().unwrap());
            // Exactly one secondary fits. The worker arrived first.
            cache.secondary_total_limit = Some((charges.secondary_host + charges.secondary_device)
                .max(charges.primary_host + charges.primary_device));
        }
        let mut newer = branch[..42].to_vec();
        newer.extend([98; 10]);
        runtime.generate(&newer, &settings, &cancel, |_| true).unwrap();
        let mut resumed = worker.clone();
        resumed.push(99);
        let actual = runtime.generate(&resumed, &settings, &cancel, |_| true).unwrap();
        assert_eq!(actual.cached_prompt_tokens, worker.len());
        assert_eq!(runtime.prefix_cache_details()["secondary_budget_evictions"], 1);
    }

    #[test]
    fn secondary_total_budget_controls_retention_and_reports_effective_limit() {
        let runtime = cache_runtime();
        let cancel = AtomicBool::new(false);
        let settings = Generation { temperature: 0.0, max_tokens: 2, ..Default::default() };
        let primary = vec![97; 26];
        let secondary = vec![98; 18];
        for budget in [0, 12 << 30] {
            runtime.prefix_cache.lock().unwrap().secondary_total_limit = Some(budget);
            runtime.generate(&primary, &settings, &cancel, |_| true).unwrap();
            runtime.generate(&secondary, &settings, &cancel, |_| true).unwrap();
            let details = runtime.prefix_cache_details();
            assert_eq!(details["extra_budget_bytes"], budget);
            assert_eq!(details["secondary_budget_evictions"], 1);
            assert_eq!(details["retained_entries"], if budget == 0 { 1 } else { 2 });
        }
    }

    #[test]
    fn secondary_host_limit_preserves_longest_idle_history_and_counts_only_evictions() {
        let runtime = cache_runtime();
        let cancel = AtomicBool::new(false);
        let settings = Generation { temperature: 0.0, max_tokens: 2, ..Default::default() };
        let primary = vec![97; 26];
        let secondary = vec![98; 18];
        runtime.generate(&primary, &settings, &cancel, |_| true).unwrap();
        runtime.generate(&secondary, &settings, &cancel, |_| true).unwrap();
        let initial = runtime.prefix_cache_details();
        assert!(initial["secondary_host_bytes"].as_u64().unwrap() > 0);
        runtime.prefix_cache.lock().unwrap().secondary_host_limit = Some(0);
        let resumed = runtime.generate(&secondary, &settings, &cancel, |_| true).unwrap();
        assert!(resumed.cached_prompt_tokens > 0);
        let trimmed = runtime.prefix_cache_details();
        assert_eq!(trimmed["retained_entries"], 1);
        assert_eq!(trimmed["secondary_host_bytes"], 0);
        assert_eq!(trimmed["host_cap_evictions"], 1);
        assert_eq!(trimmed["last_host_trim"]["after_bytes"], 0);
        assert!(trimmed["last_host_trim"]["before_bytes"].as_u64().unwrap() > 0);
        let replay = runtime.generate(&secondary, &settings, &cancel, |_| true).unwrap();
        assert_eq!(replay.cached_prompt_tokens, 0);
        same_generation(&resumed, &replay);
        assert!(runtime.generate(&primary, &settings, &cancel, |_| true).unwrap().cached_prompt_tokens > 0);
    }

    #[test]
    fn short_unrelated_request_preserves_long_prefix() {
        let runtime = cache_runtime();
        let cancelled = AtomicBool::new(false);
        let settings = Generation {
            max_tokens: 2,
            temperature: 0.0,
            logit_bias: HashMap::from([(65, 100.0)]),
            ..Default::default()
        };
        let mut main = vec![97; 32];
        main[0] = 256;
        let first = runtime.generate(&main, &settings, &cancelled, |_| true).unwrap();
        let short = [256, 98, 99];
        let guest = runtime.generate(&short, &settings, &cancelled, |_| true).unwrap();
        assert_eq!((guest.cached_prompt_tokens, guest.cache_write_tokens), (0, 0));
        let fresh = cache_runtime().generate(&short, &settings, &cancelled, |_| true).unwrap();
        same_generation(&guest, &fresh);
        let resumed = runtime.generate(&main, &settings, &cancelled, |_| true).unwrap();
        assert_eq!(resumed.cached_prompt_tokens, main.len() - 1);
        same_generation(&first, &resumed);
    }
    #[test]
    fn interleaved_branches_share_prefix_and_keep_the_longest_history() {
        let runtime = cache_runtime();
        let fresh = cache_runtime();
        fresh.set_prefix_cache_enabled(false);
        let settings = Generation { max_tokens: 1, temperature: 0.0, ..Default::default() };
        let cancelled = AtomicBool::new(false);
        let mut prefix = vec![97; 40];
        prefix[0] = 256;
        let mut parent = prefix.clone();
        parent.extend([111; 16]);
        runtime.generate(&parent, &settings, &cancelled, |_| true).unwrap();
        let mut newest = vec![];
        for branch in 1..=24 {
            newest = prefix.clone();
            newest.extend([branch; 6]);
            let warm = runtime.generate(&newest, &settings, &cancelled, |_| true).unwrap();
            let cold = fresh.generate(&newest, &settings, &cancelled, |_| true).unwrap();
            assert_eq!(warm.cached_prompt_tokens, prefix.len());
            same_generation(&warm, &cold);
        }
        assert_eq!(runtime.prefix_cache.lock().unwrap().entries.len(), MAX_RETAINED_PREFIXES);
        for mut prompt in [parent, newest] {
            let old_len = prompt.len();
            prompt.extend([60, 61]);
            let warm = runtime.generate(&prompt, &settings, &cancelled, |_| true).unwrap();
            let cold = fresh.generate(&prompt, &settings, &cancelled, |_| true).unwrap();
            assert_eq!(warm.cached_prompt_tokens, old_len);
            same_generation(&warm, &cold);
        }
    }

    #[test]
    fn inkling_omits_semantically_empty_fields_only_in_tool_schema_positions() {
        let runtime = cache_runtime();
        let Model::Llama(model) = runtime.model else { unreachable!() };
        let mut catalog = model.catalog;
        catalog.architecture = "inkling2_loop".into();
        catalog.metadata.insert("tokenizer.chat_template".into(),
            Value::String("{{ tools | tojson }}".into()));
        let nested = serde_json::json!({"type":"object","required":[],"description":"",
            "default":{"required":[],"description":""},"enum":[],
            "properties":{"child":{"type":"object","required":[],"description":""}}});
        let tools = [
            serde_json::json!({"function":{"parameters":{"required":[],
                "properties":{"required":nested}}}}),
            serde_json::json!({"function":{"parameters":{"required":["name"]}}}),
        ];
        let rendered = Runtime::render_checkpoint_chat(&catalog, &runtime.tokenizer, &[], &tools).unwrap();
        let value: Json = serde_json::from_str(&rendered).unwrap();
        assert!(value[0]["function"]["parameters"].get("required").is_none());
        let property = &value[0]["function"]["parameters"]["properties"]["required"];
        assert!(property.get("description").is_none());
        assert!(property.get("required").is_none());
        assert_eq!(property["default"], nested["default"]);
        assert_eq!(property["enum"], nested["enum"]);
        assert_eq!(property["properties"]["child"], serde_json::json!({"type":"object"}));
        assert_eq!(value[1], tools[1]);
        assert_eq!(tools[0]["function"]["parameters"]["required"], serde_json::json!([]));
    }

    #[test]
    fn glm_template_preserves_prior_history_when_more_turns_arrive() {
        let runtime = cache_runtime();
        let Model::Llama(model) = runtime.model else { unreachable!() };
        let mut catalog = model.catalog;
        catalog.architecture = "glm4moelite".into();
        let mut messages = vec![
            serde_json::json!({"role":"system","content":"Keep the working notes."}),
            serde_json::json!({"role":"user","content":"Start the task."}),
        ];
        let tools = [serde_json::json!({"type":"function","function":{"name":"check"}})];
        let first = Runtime::render_checkpoint_chat(&catalog, &runtime.tokenizer, &messages, &tools).unwrap();
        let thinking = Runtime::render_checkpoint_chat_with_options(&catalog, &runtime.tokenizer, &messages, &tools, true, GlmToolFormat::Native).unwrap();
        assert_eq!(thinking.strip_suffix("<think>").unwrap(), first.strip_suffix("</think>").unwrap());
        messages.extend([
            serde_json::json!({"role":"assistant","content":"First step complete."}),
            serde_json::json!({"role":"user","content":"Continue the task."}),
        ]);
        let next = Runtime::render_checkpoint_chat(&catalog, &runtime.tokenizer, &messages, &tools).unwrap();
        assert!(next.starts_with(&first));
        let left = runtime.tokenizer.encode_special(&first, false).unwrap();
        let right = runtime.tokenizer.encode_special(&next, false).unwrap();
        assert!(right.starts_with(&left));
    }

    #[test]
    fn glm_tool_format_preserves_history_validation_and_empty_tool_prompts() {
        use crate::tool_calls::Tooling;
        let mut runtime = cache_runtime();
        assert!(runtime.set_glm_tool_format(GlmToolFormat::Ollama).is_err());
        let Model::Llama(model) = runtime.model else { unreachable!() };
        let mut catalog = model.catalog;
        catalog.architecture = "glm4moelite".into();
        let messages = [serde_json::json!({"role":"user","content":"Literal <tools>\nuser text\n</tools>"})];
        let body = serde_json::json!({"tools":[{"type":"function","function":{"name":"check",
            "parameters":{"type":"object","additionalProperties":false,"required":["n"],
            "properties":{"n":{"type":"integer","minimum":7}}}}}]});
        let tooling = Tooling::from_request_for_model(&body, false, true).unwrap();
        let definitions = tooling.render_definitions();
        let render = |catalog: &crate::gguf::Catalog, tools: &[Json], think, format| {
            Runtime::render_checkpoint_chat_with_options(catalog, &runtime.tokenizer, &messages, tools, think, format)
        };
        for thinking in [true, false] {
            let native = render(&catalog, definitions, thinking, GlmToolFormat::Native).unwrap();
            let ollama = render(&catalog, definitions, thinking, GlmToolFormat::Ollama).unwrap();
            let (prefix, declarations) = native.split_once("<tools>\n").unwrap();
            let (_, tail) = declarations.split_once("\n</tools>").unwrap();
            let expected_line = r#"{"type": "function", "function": {"name": "check", "parameters": {"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}}}}"#;
            assert_eq!(ollama, format!("{prefix}<tools>\n{expected_line}\n</tools>{tail}"));
            assert_eq!(render(&catalog, &[], thinking, GlmToolFormat::Native).unwrap(),
                       render(&catalog, &[], thinking, GlmToolFormat::Ollama).unwrap());
        }
        assert!(tooling.parse_calls("<tool_call>check<arg_key>n</arg_key><arg_value>6</arg_value></tool_call>").is_err());
        assert!(tooling.parse_calls("<tool_call>check<arg_key>n</arg_key><arg_value>7</arg_value></tool_call>").unwrap().is_some());
        assert_eq!(definitions[0]["function"]["parameters"]["properties"]["n"]["minimum"], 7);
        catalog.metadata.insert("tokenizer.chat_template".into(), Value::String("custom template".into()));
        assert!(GlmToolFormat::Ollama.template(&catalog).is_err());
        assert_eq!(render(&catalog, definitions, false, GlmToolFormat::Native).unwrap(), "custom template");
    }

    #[test]
    fn named_agent_slots_can_fork_and_resume_independently() {
        let runtime = cache_runtime();
        let settings = Generation { max_tokens: 1, temperature: 0.0, ..Default::default() };
        let cancelled = AtomicBool::new(false);
        let generate = |prompt: &[u32], slot| {
            runtime.generate_prepared(prompt, &settings, None, Some(slot), &cancelled, |_| true).unwrap()
        };
        let mut parent = vec![97; 39];
        parent[0] = 256;
        let mut child = parent.clone();
        child.extend([98, 99]);
        generate(&parent, "root");
        assert_eq!(generate(&child, "child").cached_prompt_tokens, 39);
        parent.extend([32, 33]);
        assert_eq!(generate(&parent, "root").cached_prompt_tokens, 39);
        child.extend([34, 35]);
        assert_eq!(generate(&child, "child").cached_prompt_tokens, 41);
        let cache = runtime.prefix_cache.lock().unwrap();
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.entries[0].slot.as_deref(), Some("root"));
        assert_eq!(cache.entries[0].tokens, parent);
        assert_eq!(cache.entries[1].slot.as_deref(), Some("child"));
        assert_eq!(cache.entries[1].tokens, child);
    }
    #[test]
    fn callback_can_disable_and_reenable_cache_without_deadlock_or_stale_restore() {
        let runtime=cache_runtime();let settings=Generation{max_tokens:1,temperature:0.0,..Default::default()};
        let result=runtime.generate(&[256,97],&settings,&AtomicBool::new(false),|_| {runtime.set_prefix_cache_enabled(false);runtime.set_prefix_cache_enabled(true);true}).unwrap();
        assert!(runtime.prefix_cache_enabled());assert_eq!(result.cache_write_tokens,0);assert!(runtime.prefix_cache.lock().unwrap().entries.is_empty());
        let result=runtime.generate(&[256,97],&settings,&AtomicBool::new(false),|_|true).unwrap();assert_eq!(result.cached_prompt_tokens,0);
        runtime.set_prefix_cache_enabled(false);assert!(!runtime.prefix_cache_enabled());assert!(runtime.prefix_cache.lock().unwrap().entries.is_empty());
    }
    #[test]
    fn model_or_context_change_resets_cache_and_embeddings_do_not_reuse_it() {
        let mut runtime=cache_runtime();let settings=Generation{max_tokens:1,temperature:0.0,..Default::default()};
        runtime.generate(&[256,97,98],&settings,&AtomicBool::new(false),|_|true).unwrap();
        let before=runtime.prefix_cache.lock().unwrap().entries.last().unwrap().tokens.clone();
        runtime.embedding(&[256,98]).unwrap();assert_eq!(runtime.prefix_cache.lock().unwrap().entries.last().unwrap().tokens,before);
        runtime.context=32;
        let result=runtime.generate(&[256,97,98],&settings,&AtomicBool::new(false),|_|true).unwrap();assert_eq!(result.cached_prompt_tokens,0);
        runtime.model=cache_runtime().model;
        let result=runtime.generate(&[256,97,98],&settings,&AtomicBool::new(false),|_|true).unwrap();assert_eq!(result.cached_prompt_tokens,0);
    }
    #[test]
    fn grammar_and_sampling_state_are_fresh_with_cached_kv() {
        let runtime=cache_runtime();
        for text in ["first","other"] {
            let settings=Generation{max_tokens:32,temperature:0.7,seed:1,json_schema:Some(serde_json::json!({"const":{"flag":text}})),logit_bias:HashMap::from([(257,100.0),(34,90.0),(123,80.0),(125,80.0),(58,70.0)]),..Default::default()};
            let generated=runtime.generate(&[256,97],&settings,&AtomicBool::new(false),|_|true).unwrap();
            assert_eq!(serde_json::from_str::<Json>(&generated.text).unwrap(),serde_json::json!({"flag":text}));
        }
    }
    #[test]
    #[ignore = "requires TULEELK_TEST_MODEL; short direct CPU correctness test, not a benchmark"]
    fn real_checkpoint_cached_and_disabled_generation_are_identical() {
        let path = std::env::var_os("TULEELK_TEST_MODEL").expect("set TULEELK_TEST_MODEL");
        let runtime = Runtime::load(Path::new(&path), 64, "cache-smoke".into()).unwrap();
        let settings = Generation { max_tokens: 2, temperature: 0.0, ..Default::default() };
        let prompt = [128000, 9906];
        let first = runtime.generate(&prompt, &settings, &AtomicBool::new(false), |_|true).unwrap();
        let cached = runtime.generate(&prompt, &settings, &AtomicBool::new(false), |_|true).unwrap();
        assert_eq!(first.cached_prompt_tokens, 0); assert_eq!(cached.cached_prompt_tokens, 1);
        assert_eq!(cached.cache_write_tokens, 1); same_generation(&first, &cached);
        runtime.set_prefix_cache_enabled(false);
        let fresh = runtime.generate(&prompt, &settings, &AtomicBool::new(false), |_|true).unwrap();
        assert_eq!((fresh.cached_prompt_tokens, fresh.cache_write_tokens), (0,0)); same_generation(&cached, &fresh);
    }
    #[test]
    fn inkling_seeded_sequence_matches_installed_ollama() {
        // Ollama 0.40.18 top-k=50, top-p=.95, temperature=.6, seed=1234.
        let expected = [7,57,45,7,64,44,7,15,34,7,68,49,7,50,48,7,3,64,7,18];
        let settings = Generation { temperature: 0.6, top_p: 0.95,
            ..SamplingProfile::OllamaInkling.defaults() };
        let mut rng = SampleRng::new(settings.sampling_profile, 1234);
        let mut ranked = Vec::new();
        for (i, expected) in expected.into_iter().enumerate() {
            let logits: Vec<f32> = (0..70).map(|j| {
                if i % 3 == 0 { if j == 7 { 100.0 } else { -100.0 } }
                else { ((j as f64 * 0.7 + i as f64 * 0.4).sin() * 1.3 + j as f64 * 0.00003) as f32 }
            }).collect();
            assert_eq!(sample(&logits, &settings, &HashMap::new(), &mut rng, &mut ranked).unwrap(), expected, "row {i}");
        }
    }

    #[test]
    fn greedy_penalty_and_bias() {
        let mut settings = Generation {
            temperature: 0.0,
            ..Default::default()
        };
        let mut rng = SampleRng::new(SamplingProfile::Native, 1);
        let mut ranked = Vec::new();
        assert_eq!(
            sample(&[1., 2.], &settings, &HashMap::new(), &mut rng, &mut ranked).unwrap(),
            1
        );
        assert_eq!(
            sample(&[-0.0, 0.0, f32::NAN], &settings, &HashMap::new(), &mut rng, &mut ranked).unwrap(),
            0
        );
        settings.logit_bias.insert(0, 3.0);
        assert_eq!(
            sample(&[1., 2.], &settings, &HashMap::new(), &mut rng, &mut ranked).unwrap(),
            0
        );
    }
    #[test]
    fn partial_top_k_preserves_score_and_token_order() {
        let logits = [3.0, 4.0, 5.0, 4.0, 4.0, f32::NAN, -10.0];
        let expected = [f32::NEG_INFINITY, 4.0, 5.0, 4.0, f32::NEG_INFINITY, f32::NAN, -10.0];
        let settings = Generation {
            top_k: 3,
            top_p: 0.99,
            ..Default::default()
        };
        let mut a = SampleRng::new(SamplingProfile::Native, 7);
        let mut b = SampleRng::new(SamplingProfile::Native, 7);
        let mut ranked = Vec::new();
        for _ in 0..20 {
            let one = sample(&logits, &settings, &HashMap::new(), &mut a, &mut ranked).unwrap();
            let other = sample(&expected, &settings, &HashMap::new(), &mut b, &mut ranked).unwrap();
            assert_eq!(one, other);
        }
    }
    #[test]
    fn bounded_top_k_matches_full_sort_at_ties_nonfinite_and_sparse_rows() {
        let mut peaks: Vec<_> = (0..4096).map(|i| ((197 * i) % 91) as f32 - 45.).collect();
        peaks.splice(..8, [-0., 0., f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 90., 90., 3.]);
        let mut sparse = vec![f32::NEG_INFINITY; 311];
        sparse[17] = 9.;
        sparse[255] = 9.;
        for scores in [peaks, sparse, vec![-0.; 999], vec![f32::NAN; 999]] {
            for k in [1, 7, 32, 40, 128] {
                let mut expected: Vec<_> = scores.iter().enumerate()
                    .filter(|(_, s)| s.is_finite()).map(|(id, &s)| (id as u32, s + 0.)).collect();
                expected.sort_unstable_by(logit_order);
                expected.truncate(k);
                let mut actual = Vec::new();
                collect_top_logits(&scores, k, &mut actual);
                actual.sort_unstable_by(logit_order);
                actual.truncate(k);
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn inkling_reorders_only_complete_ambiguous_tool_result_groups() {
        use serde_json::json;
        let call = |id: &str, name: &str| json!({"id":id,"type":"function","function":{"name":name,"arguments":{}}});
        let reply = |id: &str, content: &str| json!({"role":"tool","tool_call_id":id,"content":content});
        let calls = json!({"role":"assistant","tool_calls":[call("c","read"),call("cpp","read"),call("rs","read")]});
        let [c, cpp, rs] = [reply("c","stdio.h"),reply("cpp","iostream"),reply("rs","struct Rule")];
        let ordered = vec![calls.clone(), c.clone(), cpp.clone(), rs.clone()];
        let mut history = vec![calls.clone(), cpp.clone(), c.clone(), rs.clone()];
        order_inkling_tool_results(&mut history);
        assert_eq!(history, ordered);
        let distinct = json!({"role":"assistant","tool_calls":[call("c","read"),call("cpp","write")]});
        let repeated_id = json!({"role":"assistant","tool_calls":[call("c","read"),call("c","read")]});
        let missing_id = json!({"role":"assistant","tool_calls":[call("c","read"),{"function":{"name":"read"}}]});
        for original in [
            ordered,
            vec![distinct, cpp.clone(), c.clone()],
            vec![calls.clone(), cpp.clone(), c.clone()],
            vec![calls.clone(), cpp.clone(), c.clone(), reply("other","unmatched")],
            vec![calls.clone(), cpp.clone(), cpp.clone(), rs.clone()],
            vec![calls.clone(), cpp.clone(), c.clone(), json!({"role":"tool","content":"no ID"})],
            vec![calls.clone(), cpp.clone(), json!({"role":"user","content":"interruption"}), c.clone(), rs.clone()],
            vec![calls, cpp.clone(), c.clone(), rs, reply("extra","unmatched")],
            vec![repeated_id, cpp.clone(), c.clone()],
            vec![missing_id, cpp, c],
        ] {
            let mut actual = original.clone();
            order_inkling_tool_results(&mut actual);
            assert_eq!(actual, original);
        }
    }

    #[test]
    fn ollama_filters_the_unscaled_nucleus_then_applies_min_p_and_temperature() {
        let logits = [0., -0.6, -1., -2., -8.];
        let settings = Generation {
            top_k: 4, top_p: 0.65, min_p: 0.5, temperature: 0.5,
            ..SamplingProfile::Ollama.defaults()
        };
        let mut rng = SampleRng::new(SamplingProfile::Native, 1234);
        let mut ranked = Vec::new();
        let mut apply = |settings: &Generation| {
            sample(&logits, settings, &HashMap::new(), &mut rng, &mut ranked).unwrap();
            ranked.clone()
        };
        // The pinned llama.cpp top-k/top-p/min-p chain also retains IDs 0,1.
        let weights = apply(&settings);
        assert_eq!(weights.len(), 2);
        assert_eq!(weights[0], (0, 1.0));
        assert_eq!(weights[1].0, 1);
        assert!((weights[1].1 - 0.3011942).abs() < 1e-6);
        assert_eq!(apply(&Generation { min_p: 0.6, ..settings.clone() }), [(0, 1.0)]);
        assert_eq!(apply(&Generation { top_k: 1, ..settings.clone() }), [(0, 1.0)]);
        assert_eq!(apply(&Generation { sampling_profile: SamplingProfile::Native, ..settings }), [(0, 1.0)]);
    }

    #[test]
    fn ollama_filter_boundaries_and_greedy_ties() {
        let logits = [4., 0., 4., -1., 3., f32::NEG_INFINITY];
        let mut settings = Generation {
            top_k: 0, top_p: 1.0, min_p: 1.0, ..SamplingProfile::Ollama.defaults()
        };
        let mut rng = SampleRng::new(SamplingProfile::Native, 1234);
        let mut ranked = Vec::new();
        sample(&logits, &settings, &HashMap::new(), &mut rng, &mut ranked).unwrap();
        assert_eq!(ranked, [(0, 1.0), (2, 1.0)]);
        settings.min_p = 0.0;
        sample(&logits, &settings, &HashMap::new(), &mut rng, &mut ranked).unwrap();
        assert_eq!(ranked.iter().map(|r| r.0).collect::<Vec<_>>(), [0, 2, 4, 1, 3]);
        settings.top_p = 0.0;
        assert!(settings.validate().is_ok());
        sample(&logits, &settings, &HashMap::new(), &mut rng, &mut ranked).unwrap();
        assert_eq!(ranked, [(0, 1.0)]);
        settings.temperature = 0.0;
        assert_eq!(sample(&logits, &settings, &HashMap::new(), &mut rng, &mut ranked).unwrap(), 0);
    }
    #[test]
    fn rejects_invalid_sampling() {
        assert!(Generation {
            temperature: f32::NAN,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(Generation {
            stop: vec![String::new()],
            ..Default::default()
        }
        .validate()
        .is_err());
    }
    #[test]
    fn nested_tool_markup_is_not_rendered_as_a_control_token() {
        assert!(contains_control(
            &serde_json::json!({"function":{"arguments":{"text":"<|eot_id|>"}}}),
            "<|eot_id|>"
        ));
        assert!(!contains_control(
            &serde_json::json!({"function":{"arguments":{"text":"normal"}}}),
            "<|eot_id|>"
        ));
    }
    #[test]
    fn utf8_prefix_waits_for_complete_character() {
        let mut output = DecodedOutput::default();
        output.append(&[b'x', 0xe2, 0x82]);
        assert_eq!(output.text, "x");
        output.append(&[0xac, 0xff, b'S', b'T', b'O', b'P', 0xef]);
        assert_eq!(output.text, "x€�STOP");
        assert_eq!(output.finish(), "x€�STOP�");
    }

    #[test]
    fn streaming_withholds_a_stop_that_spans_pieces() {
        let runtime = cache_runtime();
        let settings = Generation {
            max_tokens: 6,
            temperature: 0.0,
            stop: vec!["BA".into(), "AAA".into()],
            logit_bias: HashMap::from([(65, 100.0)]),
            ..Default::default()
        };
        let mut emitted = String::new();
        let result = runtime
            .generate(&[256, 97], &settings, &AtomicBool::new(false), |chunk| {
                emitted.push_str(chunk);
                true
            })
            .unwrap();
        assert_eq!(result.finish_reason, "stop");
        assert_eq!(result.token_ids, [65; 3]);
        assert_eq!(result.text, "");
        assert_eq!(result.text, emitted);
    }
}
