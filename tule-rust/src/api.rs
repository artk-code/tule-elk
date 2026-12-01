//! OpenAI-shaped text inference APIs over the native Rust runtime.
mod reasoning;
mod inkling_output;
mod inference_queue;
use inference_queue::{InferenceQueue, InferenceTurn};
#[cfg(test)]
use inference_queue::MAX_QUEUED_REQUESTS;

use crate::runtime::{Generated, Generation, GenerationDelta, Runtime, SamplingProfile};
use crate::tool_calls::{self, Call, GlmCallStream, ToolProse, ToolTurn, Tooling};
use axum::{
    extract::{rejection::JsonRejection, DefaultBodyLimit, Path, State},
    http::{HeaderMap, StatusCode},
    response::{
        sse::{Event, KeepAlive, Sse},
        IntoResponse, Response,
    },
    routing::{get, post},
    Json, Router,
};
use base64::Engine;
use serde_json::{json, Value};
use std::{
    borrow::Cow,
    collections::HashMap,
    convert::Infallible,
    pin::Pin,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    task::{Context, Poll},
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc;
use tokio_stream::{wrappers::ReceiverStream, Stream};
use uuid::Uuid;

#[derive(Clone)]
pub struct ApiState {
    pub runtime: Arc<Runtime>,
    pub api_key: Option<String>,
    queue: InferenceQueue,
    stream_each_glm_call: bool,
    pub responses: Arc<Mutex<HashMap<String, Value>>>,
}

pub fn router(runtime: Arc<Runtime>, api_key: Option<String>) -> Router {
    router_with_tool_stream(runtime, api_key, false)
}

pub fn router_with_tool_stream(runtime: Arc<Runtime>, api_key: Option<String>, stream_each_glm_call: bool) -> Router {
    let queue = InferenceQueue::for_model(&runtime.model);
    let state = ApiState {
        runtime,
        api_key,
        queue,
        stream_each_glm_call,
        responses: Default::default(),
    };
    Router::new()
        .route(
            "/health",
            get(|State(state): State<ApiState>| async move {
                Json(json!({"status":"ok","execution":format!("native-rust-{}", state.runtime.execution_backend())}))
            }),
        )
        .route("/v1/models", get(models))
        .route("/v1/models/{model}", get(model))
        .route("/v1/completions", post(completions))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/responses", post(responses))
        .route("/v1/responses/{id}", get(retrieve).delete(delete))
        .route("/v1/embeddings", post(embeddings))
        .route("/tokenize", post(tokenize))
        .route("/detokenize", post(detokenize))
        .route("/apply-template", post(apply_template))
        .route("/capabilities", get(capabilities))
        .fallback(unsupported)
        .method_not_allowed_fallback(wrong_method)
        .layer(DefaultBodyLimit::max(4 * 1024 * 1024))
        .with_state(state)
}

#[derive(Debug)]
pub struct ApiError(StatusCode, String, &'static str);
impl ApiError {
    fn invalid(message: impl Into<String>) -> Self {
        Self(
            StatusCode::BAD_REQUEST,
            message.into(),
            "invalid_request_error",
        )
    }
    fn missing() -> Self {
        Self(
            StatusCode::NOT_FOUND,
            "Model or response not found".into(),
            "not_found_error",
        )
    }
}
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (
            self.0,
            Json(json!({"error":{"message":self.1,"type":self.2,"param":null,"code":self.2}})),
        )
            .into_response()
    }
}
type ApiResult = Result<Response, ApiError>;
fn authorize(state: &ApiState, headers: &HeaderMap) -> Result<(), ApiError> {
    if let Some(key) = &state.api_key {
        let expected = format!("Bearer {key}");
        let found = headers
            .get("authorization")
            .and_then(|s| s.to_str().ok())
            .unwrap_or("");
        // No early exit based on matching secret prefix.
        let mut difference = found.len() ^ expected.len();
        for (i, byte) in expected.bytes().enumerate() {
            difference |= (byte ^ found.as_bytes().get(i).copied().unwrap_or(0)) as usize;
        }
        if difference != 0 {
            return Err(ApiError(
                StatusCode::UNAUTHORIZED,
                "Invalid API key".into(),
                "authentication_error",
            ));
        }
    }
    Ok(())
}
fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}
fn model_value(runtime: &Runtime) -> Value {
    json!({"id":runtime.name,"object":"model","created":0,"owned_by":"tuleelk",
        "context_length":runtime.context,"model_context_length":runtime.model.context_length()})
}
async fn models(State(s): State<ApiState>, h: HeaderMap) -> ApiResult {
    authorize(&s, &h)?;
    Ok(Json(json!({"object":"list","data":[model_value(&s.runtime)]})).into_response())
}
async fn model(State(s): State<ApiState>, h: HeaderMap, Path(name): Path<String>) -> ApiResult {
    authorize(&s, &h)?;
    if name != s.runtime.name {
        return Err(ApiError::missing());
    }
    Ok(Json(model_value(&s.runtime)).into_response())
}
async fn capabilities(State(s): State<ApiState>, h: HeaderMap) -> ApiResult {
    authorize(&s, &h)?;
    let defaults = s.runtime.generation_defaults();
    let filters = s.runtime.sampling_filters();
    let glm = s.runtime.model.catalog().architecture == "glm4moelite";
    let inkling = matches!(s.runtime.model.catalog().architecture.as_str(), "inkling2" | "inkling2_loop");
    let qwen = matches!(s.runtime.model.catalog().architecture.as_str(), "qwen3" | "qwen3moe");
    let qwen_tools = tool_calls::qwen_json_tokens(s.runtime.model.catalog(), &s.runtime.tokenizer).is_some();
    let max_calls = if glm || inkling || qwen_tools { None } else { Some(1) };
    let tools = if qwen_tools {
        "Qwen JSON tool blocks support validated automatic calls, including multiple calls and a tool opener that ends thinking."
    } else if inkling {
        "Inkling typed tool blocks support multiple automatic calls and one schema-constrained required or named call."
    } else if glm {
        "GLM supports multiple validated function calls in one turn with automatic, required, and named choices. Legacy functions use one call."
    } else {
        "single Llama3 JSON function call; required/named envelopes constrained before sampling; full argument masks when supported; complete argument validation; no server-side execution"
    };
    Ok(Json(json!({"execution":format!("native-rust-{}",s.runtime.execution_backend()),"backend":s.runtime.backend_details(),"prefill_batch":s.runtime.prefill_batch(),"model":s.runtime.name,"architecture":s.runtime.model.catalog().architecture,
        "memory_profile":s.runtime.memory_profile.map(|p| json!({"id":p.id(),"name":p.name()})),
        "api_version":"v1","endpoints":["models","completions","chat/completions","responses","embeddings"],
        "context":{"configured_tokens":s.runtime.context,"model_max_tokens":s.runtime.model.context_length(),"overflow":"explicit error; no input truncation or automatic context shift"},
        "output":{"default_policy":"unlimited","fit_requested_output_to_context":s.runtime.fit_output_to_context,"physical_limit":"remaining configured context","finite_caps":"explicit request only; benchmark caps are rejected by preflight"},
        "sampling_profile":defaults.sampling_profile,
        "generation_defaults":{"seed":defaults.seed,"temperature":filters.temperature,"top_p":filters.top_p,"top_k":filters.top_k,"min_p":filters.min_p,"repeat_penalty":defaults.repeat_penalty,"frequency_penalty":defaults.frequency_penalty,"presence_penalty":defaults.presence_penalty,"max_output_tokens":null},
        "limits":{"max_tools":32,"max_tool_calls_per_turn":max_calls,"tool_schema_depth":64},
        "prefix_cache":s.runtime.prefix_cache_details(),
        "inference_queue":s.queue.details(),
        "features":{"text_generation":true,"streaming":true,"glm_thinking":glm,"responses_reasoning_text":glm || inkling || qwen,"inkling_channels":inkling,"structured_output":"native Rust JSON grammar masks; json_object and json_schema; output may be incomplete at the token limit","response_store":"in-memory, max 128; lost on restart","embeddings":"normalized final-token hidden state; no claim of a trained embedding model","tools":tools,"legacy_functions":true,"parallel_tool_calls":glm || inkling || qwen_tools,"multimodal":false,"hosted_openai_platform":false},
        "glm_tool_format":glm.then(|| s.runtime.glm_tool_format()),
        "glm_chat_tool_stream":glm.then_some(if s.stream_each_glm_call { "call" } else { "batch" }),
        "tool_schema_subset":tool_calls::TOOL_SCHEMA_KEYWORDS,
        "unsupported":"Unknown endpoints, versions, request options and unsupported schema keywords return explicit errors"})).into_response())
}
async fn unsupported(State(s): State<ApiState>, h: HeaderMap) -> ApiResult {
    authorize(&s, &h)?;
    Err(ApiError(
        StatusCode::NOT_IMPLEMENTED,
        "This API endpoint is not implemented by Tule Elk; see the compatibility matrix".into(),
        "unsupported_endpoint",
    ))
}
async fn wrong_method(State(s): State<ApiState>, h: HeaderMap) -> ApiResult {
    authorize(&s, &h)?;
    Err(ApiError(
        StatusCode::METHOD_NOT_ALLOWED,
        "This HTTP method is not supported on this endpoint".into(),
        "invalid_request_error",
    ))
}
fn json_body(body: Result<Json<Value>, JsonRejection>) -> Result<Value, ApiError> {
    body.map(|Json(value)| value)
        .map_err(|e| ApiError(e.status(), e.body_text(), "invalid_request_error"))
}
fn fields(body: &Value, allowed: &[&str], context: &str) -> Result<(), ApiError> {
    let object = body
        .as_object()
        .ok_or_else(|| ApiError::invalid(format!("{context} must be an object")))?;
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(ApiError::invalid(format!(
                "Unsupported {context} field: {key}"
            )));
        }
    }
    Ok(())
}
fn validate_model(body: &Value, name: &str) -> Result<(), ApiError> {
    let requested = body
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| ApiError::invalid("model must be a nonempty string"))?;
    if requested != name {
        return Err(ApiError::missing());
    }
    Ok(())
}
fn request_fields(body: &Value, kind: Kind) -> Result<(), ApiError> {
    let mut allowed = vec![
        "model",
        "stream",
        "stream_options",
        "temperature",
        "top_p",
        "top_k",
        "min_p",
        "seed",
        "stop",
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
        "frequency_penalty",
        "presence_penalty",
        "repeat_penalty",
        "logit_bias",
        "prompt_cache_key",
        "cache_prompt",
        "n",
        "logprobs",
    ];
    allowed.extend(match kind {
        Kind::Completion => vec!["prompt", "echo"],
        Kind::Chat => vec![
            "messages",
            "reasoning_effort",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "functions",
            "function_call",
            "response_format",
        ],
        Kind::Responses => vec![
            "input",
            "include",
            "reasoning",
            "instructions",
            "store",
            "background",
            "previous_response_id",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "text",
        ],
    });
    fields(body, &allowed, "request")?;
    if body.get("prompt_cache_key").is_some_and(|value| {
        !value.is_null() && value.as_str().is_none_or(|key| key.is_empty() || key.len() > 64)
    }) {
        return Err(ApiError::invalid("prompt_cache_key must be a string of 1 to 64 bytes"));
    }
    if ["max_tokens", "max_completion_tokens", "max_output_tokens"]
        .iter()
        .filter(|key| body.get(**key).is_some())
        .count()
        > 1
    {
        return Err(ApiError::invalid(
            "Provide only one output-token limit field",
        ));
    }
    let streaming = flag(body, "stream", false)?;
    if let Some(options) = body.get("stream_options") {
        fields(options, &["include_usage"], "stream_options")?;
        flag(options, "include_usage", false)?;
        if !streaming {
            return Err(ApiError::invalid("stream_options requires stream=true"));
        }
        if matches!(kind, Kind::Responses) {
            return Err(ApiError::invalid("Responses streaming reports usage in terminal events; stream_options is not supported"));
        }
    }
    Ok(())
}

fn integer(body: &Value, key: &str, default: u64) -> Result<u64, ApiError> {
    body.get(key).map_or(Ok(default), |v| {
        v.as_u64()
            .ok_or_else(|| ApiError::invalid(format!("{key} must be a nonnegative integer")))
    })
}
fn number(body: &Value, key: &str, default: f32) -> Result<f32, ApiError> {
    body.get(key).map_or(Ok(default), |v| {
        v.as_f64()
            .map(|n| n as f32)
            .filter(|n| n.is_finite())
            .ok_or_else(|| ApiError::invalid(format!("{key} must be a finite number")))
    })
}
fn flag(body: &Value, key: &str, default: bool) -> Result<bool, ApiError> {
    body.get(key).map_or(Ok(default), |v| {
        v.as_bool()
            .ok_or_else(|| ApiError::invalid(format!("{key} must be boolean")))
    })
}
fn check_request(body: &Value, runtime: &Runtime) -> Result<Generation, ApiError> {
    if !body.is_object() {
        return Err(ApiError::invalid("Expected JSON object"));
    }
    validate_model(body, &runtime.name)?;
    if integer(body, "n", 1)? != 1 {
        return Err(ApiError::invalid("Only n=1 is currently supported"));
    }
    if body
        .get("logprobs")
        .is_some_and(|v| v != &Value::Null && v != &Value::Bool(false))
    {
        return Err(ApiError::invalid("logprobs is not implemented"));
    }
    let stop = match body.get("stop") {
        None | Some(Value::Null) => vec![],
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a
            .iter()
            .map(|s| {
                s.as_str()
                    .map(String::from)
                    .ok_or_else(|| ApiError::invalid("stop must contain strings"))
            })
            .collect::<Result<_, _>>()?,
        _ => {
            return Err(ApiError::invalid(
                "stop must be a string or array of strings",
            ))
        }
    };
    let max = body
        .get("max_completion_tokens")
        .or(body.get("max_output_tokens"))
        .or(body.get("max_tokens"));
    let max_tokens = max.map_or(Ok(0), |v| {
        if v.is_null() || v.as_i64() == Some(-1) {
            return Ok(0);
        }
        v.as_u64().filter(|&n| n > 0)
            .ok_or_else(|| ApiError::invalid("output token limit must be a positive integer, null, or -1 (unlimited)"))
    })?;
    let mut logit_bias = HashMap::new();
    if let Some(value) = body.get("logit_bias") {
        let object = value
            .as_object()
            .ok_or_else(|| ApiError::invalid("logit_bias must be an object"))?;
        for (key, value) in object {
            let token = key
                .parse::<u32>()
                .map_err(|_| ApiError::invalid("invalid logit_bias token ID"))?;
            if token as usize >= runtime.model.vocabulary_size() {
                return Err(ApiError::invalid(
                    "logit_bias token ID is outside vocabulary",
                ));
            }
            logit_bias.insert(
                token,
                value
                    .as_f64()
                    .ok_or_else(|| ApiError::invalid("invalid logit bias"))? as f32,
            );
        }
    }
    let defaults = runtime.generation_defaults();
    let top_k = if defaults.sampling_profile != SamplingProfile::Native
        && body.get("top_k").and_then(Value::as_i64).is_some_and(|k| k < 0)
    {
        0
    } else {
        usize::try_from(integer(body, "top_k", defaults.top_k as u64)?)
            .map_err(|_| ApiError::invalid("top_k too large"))?
    };
    let settings = Generation {
        chat_prefixes: Vec::new(),
        cache_prompt: flag(body, "cache_prompt", true)?,
        json_schema: output_schema(body)?,
        glm_thinking: false,
        qwen_enable_thinking: None,
        qwen_thinking: crate::runtime::QwenThinking::Off,
        qwen_tool_tokens: None,
        direct_qwen_tool: false,
        inkling_chat: false,
        inkling_effort: None,
        inkling_constrained_tool: false,
        max_tokens: usize::try_from(max_tokens)
            .map_err(|_| ApiError::invalid("token limit too large"))?,
        temperature: number(body, "temperature", defaults.temperature)?,
        top_p: number(body, "top_p", defaults.top_p)?,
        top_k,
        min_p: number(body, "min_p", defaults.min_p)?,
        sampling_profile: defaults.sampling_profile,
        seed: integer(body, "seed", 1234)?,
        stop,
        frequency_penalty: number(body, "frequency_penalty", 0.)?,
        presence_penalty: number(body, "presence_penalty", 0.)?,
        repeat_penalty: number(body, "repeat_penalty", 1.)?,
        logit_bias,
    };
    settings
        .validate()
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    Ok(settings)
}

fn output_schema(body: &Value) -> Result<Option<Value>, ApiError> {
    let format = if let Some(text) = body.get("text") {
        fields(text, &["format"], "text")?;
        text.get("format")
    } else {
        body.get("response_format")
    };
    let Some(format) = format.filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    match format.get("type").and_then(Value::as_str) {
        Some("text") => {
            fields(format, &["type"], "text format")?;
            Ok(None)
        }
        Some("json_object") => {
            fields(format, &["type"], "JSON format")?;
            Ok(Some(json!({"type":"object"})))
        }
        Some("json_schema") => {
            let definition = if let Some(definition) = format.get("json_schema") {
                fields(format, &["type", "json_schema"], "response_format")?;
                fields(
                    definition,
                    &["name", "description", "strict", "schema"],
                    "JSON schema format",
                )?;
                definition
            } else {
                fields(
                    format,
                    &["type", "name", "description", "strict", "schema"],
                    "JSON schema format",
                )?;
                format
            };
            let name = definition
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::invalid("JSON schema name required"))?;
            if name.is_empty()
                || name.len() > 64
                || !name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
            {
                return Err(ApiError::invalid("Invalid JSON schema name"));
            }
            flag(definition, "strict", false)?;
            if definition
                .get("description")
                .is_some_and(|v| !v.is_string())
            {
                return Err(ApiError::invalid("JSON schema description must be text"));
            }
            let schema = definition
                .get("schema")
                .filter(|v| v.is_object())
                .ok_or_else(|| ApiError::invalid("JSON schema must be an object"))?;
            Ok(Some(schema.clone()))
        }
        _ => Err(ApiError::invalid("Unsupported output format")),
    }
}

fn configure_chat_generation(body: &Value, glm: bool, settings: &mut Generation, tooling: &Tooling) -> Result<(), ApiError> {
    let structured_text = settings.json_schema.is_some();
    if structured_text && tooling.enabled() {
        return Err(ApiError::invalid(
            "Structured output and enabled tool calling cannot be combined",
        ));
    }
    if let Some(schema) = tooling.output_schema() {
        settings.json_schema = Some(schema);
    }
    if tooling.inkling {
        let reasoning = body.get("reasoning").filter(|v| !v.is_null());
        if let Some(value) = reasoning { fields(value, &["effort", "summary"], "reasoning options")?; }
        let effort = body.get("reasoning_effort").or_else(|| reasoning.and_then(|v| v.get("effort"))).filter(|v| !v.is_null());
        settings.inkling_effort = match effort {
            Some(value) => match value.as_str() {
                Some(s @ ("none" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max")) => Some(s.to_owned()),
                _ => return Err(ApiError::invalid("Unsupported Inkling reasoning effort")),
            },
            None => None,
        };
        settings.inkling_chat = true;
        settings.inkling_constrained_tool = matches!(tooling.choice, tool_calls::Choice::Required | tool_calls::Choice::Named(_));
    } else if tooling.qwen_thinking {
        let reasoning = body.get("reasoning").filter(|v| !v.is_null());
        if let Some(value) = reasoning { fields(value, &["effort","summary"], "reasoning options")?; }
        settings.direct_qwen_tool = tooling.direct_qwen_tool;
        settings.qwen_enable_thinking = match tool_calls::requested_effort(body) {
            None => None,
            Some(value) => match value.as_str() {
                Some("none") => Some(false),
                Some("minimal" | "low" | "medium" | "high" | "xhigh") => Some(true),
                _ => return Err(ApiError::invalid("Unsupported Qwen reasoning effort")),
            },
        };
    } else {
        settings.glm_thinking = glm_thinking(body, glm && !structured_text, settings.json_schema.is_some())?;
    }
    settings
        .validate()
        .map_err(|e| ApiError::invalid(e.to_string()))
}

fn glm_thinking(body: &Value, supported: bool, constrained: bool) -> Result<bool, ApiError> {
    let reasoning = body.get("reasoning").filter(|v| !v.is_null());
    if let Some(value) = reasoning {
        fields(value, &["effort", "summary"], "reasoning options")?;
    }
    let effort = body.get("reasoning_effort").or_else(|| reasoning.and_then(|v| v.get("effort")));
    match effort.filter(|v| !v.is_null()) {
        None => Ok(supported && !constrained),
        Some(value) => match value.as_str() {
            Some("none") => Ok(false),
            Some("minimal" | "low" | "medium" | "high" | "xhigh") if supported => Ok(true),
            Some("minimal" | "low" | "medium" | "high" | "xhigh") =>
                Err(ApiError::invalid("Thinking requires GLM chat or tool generation")),
            _ => Err(ApiError::invalid("Unsupported reasoning effort")),
        },
    }
}

fn text_content(value: &Value) -> Result<String, ApiError> {
    message_text(value, false)
}
fn message_text(value: &Value, allow_output_text: bool) -> Result<String, ApiError> {
    if let Some(text) = value.as_str() {
        return Ok(text.into());
    }
    let parts = value
        .as_array()
        .ok_or_else(|| ApiError::invalid("content must be text or text content parts"))?;
    let mut result = String::new();
    for part in parts {
        match part["type"].as_str() {
            Some("text" | "input_text") => fields(part, &["type", "text"], "text content part")?,
            Some("output_text") if allow_output_text => {
                fields(part, &["type", "text", "annotations", "logprobs"], "assistant output text")?;
            }
            _ => return Err(ApiError::invalid("Only text input is implemented")),
        }
        result.push_str(
            part.get("text")
                .and_then(Value::as_str)
                .ok_or_else(|| ApiError::invalid("text part is missing text"))?,
        );
    }
    Ok(result)
}
fn checkpoint_content(value: &Value, assistant: bool, inkling: bool) -> Result<Value, ApiError> {
    if let Some(parts) = value.as_array().filter(|_| inkling) {
        // The checkpoint inserts a separate text-channel frame for every content part.
        let parts = parts.iter().map(|part| message_text(&json!([part]), assistant)
            .map(|text| json!({"type":"text","text":text}))).collect::<Result<Vec<_>, _>>()?;
        Ok(Value::Array(parts))
    } else {
        message_text(value, assistant).map(Value::String)
    }
}

fn chat_messages(body: &Value, tooling: &Tooling) -> Result<Vec<Value>, ApiError> {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .filter(|a| !a.is_empty())
        .ok_or_else(|| ApiError::invalid("messages must be a nonempty array"))?;
    let mut input = Cow::Borrowed(messages.as_slice());
    for (index, message) in messages.iter().enumerate() {
        if matches!(message["role"].as_str(), Some("tool" | "function")) && message["content"].is_array() {
            input.to_mut()[index]["content"] = checkpoint_content(&message["content"], false, tooling.inkling)?;
        }
    }
    let messages = tool_calls::messages(&input, tooling).map_err(ApiError::invalid)?;
    messages
        .into_iter()
        .map(|mut m| {
            if m["role"] == "developer" {
                m["role"] = json!("system");
            }
            let content = m
                .get("content")
                .ok_or_else(|| ApiError::invalid("content required"))?;
            m["content"] = checkpoint_content(content, false, tooling.inkling)?;
            Ok(m)
        })
        .collect()
}

#[derive(Clone, Copy)]
enum Kind {
    Completion,
    Chat,
    Responses,
}
fn reject_control_markup(messages: &[Value], runtime: &Runtime) -> Result<(), ApiError> {
    // Until rendering retains separate user-text spans, reject spellings that
    // encode_special would interpret as actual model control instructions.
    use crate::gguf::Value as Meta;
    if let (Some(Meta::Array(tokens)), Some(Meta::Array(types))) = (
        runtime.model.catalog().metadata.get("tokenizer.ggml.tokens"),
        runtime
            .model
            .catalog()
            .metadata
            .get("tokenizer.ggml.token_type"),
    ) {
        for (token, kind) in tokens.iter().zip(types) {
            if kind.as_u64() == Some(3) {
                if let Meta::String(token) = token {
                    if messages.iter().any(|m| {
                        ["content", "reasoning_content"].iter().any(|key|
                            m[key].as_str().is_some_and(|text| text.contains(token)))
                    }) {
                        return Err(ApiError::invalid("Literal model control-token spellings in chat content are not yet supported"));
                    }
                }
            }
        }
    }
    Ok(())
}
async fn completions(
    State(s): State<ApiState>,
    h: HeaderMap,
    body: Result<Json<Value>, JsonRejection>,
) -> ApiResult {
    authorize(&s, &h)?;
    let body = json_body(body)?;
    request_fields(&body, Kind::Completion)?;
    let settings = check_request(&body, &s.runtime)?;
    if flag(&body, "echo", false)? {
        return Err(ApiError::invalid("echo is not implemented"));
    }
    let tokens = match body.get("prompt") {
        Some(Value::String(text)) => s.runtime.tokenizer.encode_text(text)
            .map_err(|e| ApiError::invalid(e.to_string()))?,
        Some(Value::Array(ids)) if !ids.is_empty() => token_ids(ids, &s.runtime.tokenizer)?,
        _ => return Err(ApiError::invalid("prompt must be text or a nonempty array of token IDs")),
    };
    infer(s, body, tokens, settings, Kind::Completion, None).await
}
async fn chat(
    State(s): State<ApiState>,
    h: HeaderMap,
    body: Result<Json<Value>, JsonRejection>,
) -> ApiResult {
    authorize(&s, &h)?;
    let body = json_body(body)?;
    let (tokens, settings, tooling, _) = prepare_chat(&body, &s.runtime)?;
    infer(s, body, tokens, settings, Kind::Chat, Some(tooling)).await
}
fn prepare_chat(
    body: &Value,
    runtime: &Runtime,
) -> Result<(Vec<u32>, Generation, Tooling, String), ApiError> {
    request_fields(&body, Kind::Chat)?;
    let mut settings = check_request(&body, runtime)?;
    let glm = runtime.model.catalog().architecture == "glm4moelite";
    let tooling = Tooling::from_checkpoint(body, false, runtime.model.catalog(), &runtime.tokenizer).map_err(ApiError::invalid)?;
    configure_chat_generation(body, glm, &mut settings, &tooling)?;
    let messages = chat_messages(body, &tooling)?;
    reject_control_markup(&messages, runtime)?;
    let prompt = runtime
        .prepare_chat_prompt(&messages, tooling.render_definitions(), &mut settings)
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    let tokens = runtime
        .tokenizer
        .encode_special(&prompt, false)
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    Ok((tokens, settings, tooling, prompt))
}
async fn apply_template(
    State(s): State<ApiState>,
    h: HeaderMap,
    body: Result<Json<Value>, JsonRejection>,
) -> ApiResult {
    authorize(&s, &h)?;
    let body = json_body(body)?;
    let (tokens, settings, tooling, prompt) = prepare_chat(&body, &s.runtime)?;
    let available_output_tokens = s.runtime.output_limit(&settings, tokens.len())
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    let (_, constraint_mode) =
        prepare_constraint(s.runtime.clone(), &settings, Some(&tooling)).await?;
    Ok(Json(json!({"prompt":prompt,"prompt_tokens":tokens.len(),"context_length":s.runtime.context,
        "model_context_length":s.runtime.model.context_length(),"max_output_tokens":settings.requested_output_limit(),
        "output_policy":if settings.max_tokens == 0 {"unlimited"} else {"capped"},
        "available_output_tokens":available_output_tokens,
        "tools_declared":tooling.definitions.len(),"tools_enabled":tooling.enabled(),
        "thinking_enabled":settings.glm_thinking || settings.qwen_thinking.enabled() || (settings.inkling_chat && settings.json_schema.is_none() && settings.inkling_effort.as_deref() != Some("none")),"constraint_mode":constraint_mode})).into_response())
}
async fn tokenize(
    State(s): State<ApiState>,
    h: HeaderMap,
    body: Result<Json<Value>, JsonRejection>,
) -> ApiResult {
    authorize(&s, &h)?;
    let body = json_body(body)?;
    fields(
        &body,
        &["content", "add_special", "parse_special"],
        "tokenize",
    )?;
    let content = body
        .get("content")
        .and_then(Value::as_str)
        .ok_or_else(|| ApiError::invalid("content must be text"))?;
    let add = flag(&body, "add_special", false)?;
    let tokens = if flag(&body, "parse_special", false)? {
        s.runtime.tokenizer.encode_special(content, add)
    } else {
        s.runtime.tokenizer.encode(content, add)
    }
    .map_err(|e| ApiError::invalid(e.to_string()))?;
    Ok(Json(json!({"tokens":tokens})).into_response())
}
fn token_ids(ids: &[Value], tokenizer: &crate::tokenizer::Tokenizer) -> Result<Vec<u32>, ApiError> {
    ids.iter().map(|value| {
        value.as_u64().and_then(|id| u32::try_from(id).ok())
            .filter(|&id| (id as usize) < tokenizer.vocab_size())
            .ok_or_else(|| ApiError::invalid("invalid token ID"))
    }).collect()
}

async fn detokenize(
    State(s): State<ApiState>,
    h: HeaderMap,
    body: Result<Json<Value>, JsonRejection>,
) -> ApiResult {
    authorize(&s, &h)?;
    let body = json_body(body)?;
    fields(&body, &["tokens"], "detokenize")?;
    let ids = body.get("tokens").and_then(Value::as_array)
        .ok_or_else(|| ApiError::invalid("tokens must be an array"))?;
    let tokens = token_ids(ids, &s.runtime.tokenizer)?;
    let content = s
        .runtime
        .tokenizer
        .decode(&tokens)
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    Ok(Json(json!({"content":content})).into_response())
}
async fn responses(
    State(s): State<ApiState>,
    h: HeaderMap,
    body: Result<Json<Value>, JsonRejection>,
) -> ApiResult {
    authorize(&s, &h)?;
    let body = json_body(body)?;
    request_fields(&body, Kind::Responses)?;
    let mut settings = check_request(&body, &s.runtime)?;
    let glm = s.runtime.model.catalog().architecture == "glm4moelite";
    let tooling = Tooling::from_checkpoint(&body, true, s.runtime.model.catalog(), &s.runtime.tokenizer).map_err(ApiError::invalid)?;
    configure_chat_generation(&body, glm, &mut settings, &tooling)?;
    reasoning::check_selectors(&body)?;
    if body
        .get("previous_response_id")
        .is_some_and(|v| !v.is_null())
        || body.get("conversation").is_some()
        || flag(&body, "background", false)?
    {
        return Err(ApiError::invalid(
            "Conversation chaining and background responses are not implemented",
        ));
    }
    let messages = response_messages(&body, &tooling)?;
    reject_control_markup(&messages, &s.runtime)?;
    let definitions = s.runtime.glm_tool_format().responses_tools(tooling.render_definitions());
    let prompt = s
        .runtime
        .prepare_chat_prompt(&messages, &definitions, &mut settings)
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    let tokens = s
        .runtime
        .tokenizer
        .encode_special(&prompt, false)
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    infer(s, body, tokens, settings, Kind::Responses, Some(tooling)).await
}

fn response_messages(body: &Value, tooling: &Tooling) -> Result<Vec<Value>, ApiError> {
    let mut messages = vec![];
    if let Some(instructions) = body.get("instructions").filter(|v| !v.is_null()) {
        messages.push(json!({"role":"system","content":text_content(instructions)?}));
    }
    match body.get("input") {
        Some(Value::String(text)) => messages.push(json!({"role":"user","content":text})),
        Some(Value::Array(items)) => {
            for item in items {
                if item["type"] == "reasoning" {
                    let text = reasoning::history_text(item)?;
                    if let Some(Value::String(previous)) = messages.last_mut()
                        .filter(|m| !tooling.inkling && m["role"] == "assistant" && m["content"] == "" && m["tool_calls"].is_null())
                        .and_then(|m| m.get_mut("reasoning_content")) {
                        previous.push_str(&text);
                    } else {
                        messages.push(json!({"role":"assistant","content":"","reasoning_content":text}));
                    }
                    continue;
                } else if item["type"] == "function_call" {
                    fields(
                        item,
                        &["type", "id", "call_id", "name", "arguments", "status"],
                        "Responses function call",
                    )?;
                    let call = json!({"id":item["call_id"],"type":"function","function":{"name":item["name"],"arguments":item["arguments"]}});
                    if let Some(assistant) = messages.last_mut().filter(|m| m["role"] == "assistant" && (!tooling.inkling || m["tool_calls"].is_array())) {
                        if let Some(calls) = assistant["tool_calls"].as_array_mut() {
                            calls.push(call);
                        } else {
                            assistant["tool_calls"] = json!([call]);
                        }
                    } else {
                        messages.push(json!({"role":"assistant","content":"","tool_calls":[call]}));
                    }
                    continue;
                } else if item["type"] == "function_call_output" {
                    fields(
                        item,
                        &["type", "id", "call_id", "output", "status"],
                        "Responses function output",
                    )?;
                    let output = checkpoint_content(&item["output"], false, tooling.inkling)?;
                    messages.push(json!({"role":"tool","tool_call_id":item["call_id"],"content":output}));
                    continue;
                }
                fields(
                    item,
                    &["type", "role", "content", "id", "status"],
                    "Responses input message",
                )?;
                if item
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|t| t != "message")
                {
                    return Err(ApiError::invalid("Only text message inputs are supported"));
                }
                let role = item.get("role").and_then(Value::as_str).unwrap_or("user");
                if !matches!(role, "user" | "assistant" | "system" | "developer") {
                    return Err(ApiError::invalid("Unsupported input role"));
                }
                let content = item.get("content").ok_or_else(|| ApiError::invalid("content required"))?;
                if tooling.inkling {
                    let content = checkpoint_content(content, role == "assistant", true)?;
                    messages.push(json!({"role":if role == "developer" { "system" } else {role},"content":content}));
                    continue;
                }
                let content = message_text(content, role == "assistant")?;
                // A Responses turn carries assistant prose and function calls as separate items.
                if role == "assistant" {
                    if let Some(Value::String(previous)) = messages.last_mut()
                        .filter(|m| m["role"] == "assistant" && (m.get("tool_calls").is_some()
                            || (m.get("reasoning_content").is_some() && m["content"] == "")))
                        .and_then(|m| m.get_mut("content")) {
                        if !previous.is_empty() && !content.is_empty() {
                            previous.push('\n');
                        }
                        previous.push_str(&content);
                        continue;
                    }
                }
                messages.push(json!({"role":if role=="developer" {"system"} else {role},"content":content}));
            }
        }
        _ => return Err(ApiError::invalid("input must be text or message array")),
    }
    if messages.is_empty() {
        return Err(ApiError::invalid("input is empty"));
    }
    let mut messages = tool_calls::messages(&messages, tooling).map_err(ApiError::invalid)?;
    if tooling.inkling {
        // Responses represents individual reasoning, prose, and calls as items in
        // one assistant turn. The checkpoint ends the turn only after its last block.
        for i in 1..messages.len() {
            if messages[i - 1]["role"] == "assistant" && messages[i]["role"] == "assistant" {
                messages[i - 1][crate::runtime::INKLING_CONTINUES] = Value::Bool(true);
            }
        }
    }
    Ok(messages)
}

/// Common Responses configuration for final objects and every lifecycle snapshot.
/// Values reflect the accepted local request.
fn response_envelope(
    body: &Value,
    settings: &Generation,
    tooling: Option<&Tooling>,
    id: &str,
    model: &str,
    created: u64,
) -> Value {
    let tools: Vec<Value> = tooling
        .into_iter()
        .flat_map(|tooling| &tooling.definitions)
        .map(|tool| {
            let mut function = tool["function"].clone();
            function["type"] = json!("function");
            // Rendering deliberately excludes strict, so recover it from the
            // original accepted declaration rather than inventing an echo.
            let strict = body
                .get("tools")
                .and_then(Value::as_array)
                .and_then(|tools| {
                    tools.iter().find_map(|tool| {
                        let original = tool.get("function").unwrap_or(tool);
                        (original.get("name") == function.get("name"))
                            .then(|| original.get("strict").cloned())
                            .flatten()
                    })
                })
                .unwrap_or_else(|| json!(false));
            function["strict"] = strict;
            function
        })
        .collect();
    let choice = match tooling.map(|tooling| &tooling.choice) {
        Some(tool_calls::Choice::None) => json!("none"),
        Some(tool_calls::Choice::Required) => json!("required"),
        Some(tool_calls::Choice::Named(name)) => json!({"type":"function","name":name}),
        _ => json!("auto"),
    };
    let instructions = body
        .get("instructions")
        .filter(|value| !value.is_null())
        .and_then(|value| text_content(value).ok())
        .map(Value::String)
        .unwrap_or(Value::Null);
    let text = match body
        .pointer("/text/format")
        .filter(|format| !format.is_null())
    {
        Some(format) if format.get("type").and_then(Value::as_str) == Some("json_schema") => {
            let mut format = format.get("json_schema").unwrap_or(format).clone();
            format["type"] = json!("json_schema");
            json!({"format":format})
        }
        Some(format) => json!({"format":format}),
        None => json!({"format":{"type":"text"}}),
    };
    json!({
        "id":id,"object":"response","created_at":created,"model":model,
        "status":"in_progress","error":null,"incomplete_details":null,"output":[],
        "parallel_tool_calls":tooling.is_some_and(Tooling::parallel_enabled),"tool_choice":choice,"tools":tools,
        "temperature":settings.temperature,"top_p":settings.top_p,"max_output_tokens":settings.requested_output_limit(),
        "instructions":instructions,"text":text,
        "background":false,"metadata":{},"previous_response_id":null,
        "reasoning":body.get("reasoning"),"truncation":"disabled","usage":null,
        "store":body.get("store").and_then(Value::as_bool).unwrap_or(true)
    })
}

fn response_failed_event(envelope: &Value, error: &ApiError) -> Value {
    let mut response = envelope.clone();
    response["status"] = json!("failed");
    response["output"] = json!([]);
    response["incomplete_details"] = Value::Null;
    // ResponseError has a narrower code enum than the ordinary HTTP error type.
    let code = if error.0 == StatusCode::TOO_MANY_REQUESTS {
        "rate_limit_exceeded"
    } else if error.0.is_client_error() {
        "invalid_prompt"
    } else {
        "server_error"
    };
    response["error"] = json!({"code":code,"message":error.1});
    json!({"type":"response.failed","response":response})
}

fn result_value(
    g: &Generated,
    kind: Kind,
    id: &str,
    model: &str,
    created: u64,
    response: &Value,
) -> Value {
    let mut usage = json!({"prompt_tokens":g.prompt_tokens,"prompt_tokens_details":{"cached_tokens":g.cached_prompt_tokens,"cache_write_tokens":g.cache_write_tokens},"completion_tokens":g.completion_tokens,"total_tokens":g.prompt_tokens+g.completion_tokens});
    match kind {
        Kind::Completion => {
            json!({"id":id,"object":"text_completion","created":created,"model":model,"choices":[{"text":g.text,"index":0,"logprobs":null,"finish_reason":g.finish_reason}],"usage":usage})
        }
        Kind::Chat => {
            usage["completion_tokens_details"] = json!({"reasoning_tokens":g.reasoning_tokens});
            json!({"id":id,"object":"chat.completion","created":created,"model":model,"choices":[{"message":{"role":"assistant","content":g.text},"index":0,"logprobs":null,"finish_reason":g.finish_reason}],"usage":usage})
        }
        Kind::Responses => {
            let mut response = response.clone();
            response["status"] = json!(if g.finish_reason == "cancelled" {
                "cancelled"
            } else if g.finish_reason == "length" {
                "incomplete"
            } else {
                "completed"
            });
            response["incomplete_details"] = if g.finish_reason == "length" {
                json!({"reason":"max_output_tokens"})
            } else {
                Value::Null
            };
            response["output"] = json!([{"id":format!("msg_{id}"),"type":"message","status":if g.finish_reason=="length"||g.finish_reason=="cancelled" {"incomplete"}else{"completed"},"role":"assistant","content":[{"type":"output_text","text":g.text,"annotations":[]}]}]);
            response["usage"] = json!({"input_tokens":g.prompt_tokens,"input_tokens_details":{"cached_tokens":g.cached_prompt_tokens,"cache_write_tokens":g.cache_write_tokens},"output_tokens":g.completion_tokens,"output_tokens_details":{"reasoning_tokens":g.reasoning_tokens},"total_tokens":g.prompt_tokens+g.completion_tokens});
            response
        }
    }
}
fn parsed_turn(g: &Generated, tooling: Option<&Tooling>) -> Result<Option<ToolTurn>, ApiError> {
    if g.finish_reason == "length" && g.reasoning_tokens > 0 && g.text.is_empty() && g.native_tool_calls.as_ref().is_none_or(Vec::is_empty) {
        return Ok(None);
    }
    let turn = tooling
        .map(|tools| match &g.native_tool_calls {
            Some(calls) => tools.framed_turn(calls, &g.text),
            None => tools.parse_calls(&g.text),
        })
        .transpose()
        .map_err(|s| ApiError(StatusCode::BAD_GATEWAY, s, "model_output_error"))?
        .flatten();
    if turn.is_some() && g.finish_reason != "stop" {
        return Err(ApiError(
            StatusCode::BAD_GATEWAY,
            "Tool call generation was truncated or cancelled; no call will be exposed".into(),
            "model_output_error",
        ));
    }
    Ok(turn)
}
fn chat_function(call: &Call) -> Value {
    json!({"name":call.name,"arguments":call.arguments.to_string()})
}

fn chat_tool_call(call: &Call, id: &str, index: usize) -> Value {
    let key = id.strip_prefix("chatcmpl_").unwrap_or(id);
    json!({"id":format!("call_{key}_{index}"),"type":"function","function":chat_function(call)})
}

fn call_result(
    g: &Generated,
    kind: Kind,
    id: &str,
    model: &str,
    created: u64,
    tooling: Option<&Tooling>,
    turn: Option<&ToolTurn>,
    response: &Value,
) -> Value {
    let mut value = result_value(g, kind, id, model, created, response);
    if let Some(turn) = turn {
        match kind {
            Kind::Chat => {
                let mut message = json!({"role":"assistant","content":turn.content});
                let finish = if tooling.is_some_and(|t| t.legacy) {
                    message["function_call"] = chat_function(&turn.calls[0]);
                    "function_call"
                } else {
                    message["tool_calls"] = Value::Array(turn.calls.iter().enumerate()
                        .map(|(i, call)| chat_tool_call(call, id, i)).collect());
                    "tool_calls"
                };
                value["choices"][0]["message"] = message;
                value["choices"][0]["finish_reason"] = json!(finish);
            }
            Kind::Responses => {
                let mut output: Vec<_> = turn.calls.iter().map(|call| {
                    let key = Uuid::new_v4().simple();
                    json!({"id":format!("fc_{key}"),"type":"function_call","status":"completed",
                           "call_id":format!("call_{key}"),"name":call.name,"arguments":call.arguments.to_string()})
                }).collect();
                if let Some(content) = &turn.content {
                    let item = json!({"id":format!("msg_{id}"),"type":"message","status":"completed","role":"assistant","content":[{"type":"output_text","text":content,"annotations":[]}]});
                    // Keep the streaming item's index stable when introductory
                    // prose is already visible before the first function call.
                    if g.native_tool_calls.is_some() || g.text.split_once("<tool_call>").is_some_and(|(prefix, _)| !prefix.trim().is_empty()) {
                        output.insert(0, item);
                    } else {
                        output.push(item);
                    }
                }
                value["output"] = Value::Array(output);
            }
            Kind::Completion => (),
        }
    }
    value
}

fn chat_call_delta(mut call: Value, index: usize) -> Value {
    call["index"] = json!(index);
    json!({"tool_calls":[call]})
}

fn chat_call_deltas(message: &Value, already_sent: usize) -> Vec<Value> {
    if let Some(call) = message.get("function_call") {
        return vec![json!({"function_call":call})];
    }
    message["tool_calls"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .skip(already_sent)
        .map(|(index, call)| chat_call_delta(call.clone(), index))
        .collect()
}

fn response_text_open(id: &str, index: usize) -> [(&'static str, Value); 2] {
    [
        (
            "response.output_item.added",
            json!({"output_index":index,"item":{"id":id,"type":"message","role":"assistant","status":"in_progress","content":[]}}),
        ),
        (
            "response.content_part.added",
            json!({"item_id":id,"output_index":index,"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}}),
        ),
    ]
}

fn response_text_delta(id: &str, index: usize, text: &str) -> Value {
    json!({"item_id":id,"output_index":index,"content_index":0,"delta":text,"logprobs":[]})
}

// Buffered items become visible only after the complete turn validates. Ordinary
// text streams already sent their item/part openers and text deltas during decode.
fn response_output_events(output: &[Value], offset: usize, buffered: bool, mut emit: impl FnMut(&'static str, Value)) {
    let mut send = |name: &'static str, mut data: Value| {
        data["type"] = json!(name);
        emit(name, data);
    };
    for (index, item) in output.iter().enumerate() {
        let index = index + offset;
        let id = &item["id"];
        if item["type"] == "function_call" {
            let mut opened = item.clone();
            opened["status"] = json!("in_progress");
            opened["arguments"] = json!("");
            send("response.output_item.added", json!({"output_index":index,"item":opened}));
            send("response.function_call_arguments.delta",
                 json!({"item_id":id,"output_index":index,"delta":item["arguments"]}));
            send("response.function_call_arguments.done",
                 json!({"item_id":id,"output_index":index,"name":item["name"],"arguments":item["arguments"]}));
        } else {
            let part = &item["content"][0];
            if buffered {
                for (name, data) in response_text_open(id.as_str().unwrap(), index) { send(name, data); }
                send("response.output_text.delta",
                     json!({"item_id":id,"output_index":index,"content_index":0,"delta":part["text"],"logprobs":[]}));
            }
            send("response.output_text.done",
                 json!({"item_id":id,"output_index":index,"content_index":0,"text":part["text"],"logprobs":[]}));
            send("response.content_part.done",
                 json!({"item_id":id,"output_index":index,"content_index":0,"part":part}));
        }
        send("response.output_item.done", json!({"output_index":index,"item":item}));
    }
}
struct CancellableStream {
    inner: Pin<Box<ReceiverStream<Result<Event, Infallible>>>>,
    cancel: Arc<AtomicBool>,
}
impl Stream for CancellableStream {
    type Item = Result<Event, Infallible>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.inner.as_mut().poll_next(cx)
    }
}
impl Drop for CancellableStream {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}
struct CancelOnDrop(Arc<AtomicBool>);
impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}
fn worker_error(message: impl Into<String>) -> ApiError {
    ApiError(
        StatusCode::INTERNAL_SERVER_ERROR,
        message.into(),
        "server_error",
    )
}
fn generation_error(error: std::io::Error) -> ApiError {
    if error.get_ref().is_some_and(|cause| cause.is::<crate::runtime::UnclosedGlmThinking>() || cause.is::<crate::runtime::MalformedInklingReply>() || cause.is::<crate::runtime::UnclosedQwenThinking>() || cause.is::<crate::runtime::MalformedQwenTool>()) {
        ApiError(StatusCode::BAD_GATEWAY, error.to_string(), "model_output_error")
    } else {
        worker_error(error.to_string())
    }
}
fn store_response(s: &ApiState, id: String, value: Value) -> Result<(), ApiError> {
    let mut responses = s
        .responses
        .lock()
        .map_err(|_| worker_error("Response storage failed"))?;
    if responses.len() >= 128 {
        return Err(ApiError(
            StatusCode::TOO_MANY_REQUESTS,
            "Response storage is full; delete a response or set store=false".into(),
            "capacity_error",
        ));
    }
    responses.insert(id, value);
    Ok(())
}

async fn prepare_constraint(
    runtime: Arc<Runtime>,
    settings: &Generation,
    tooling: Option<&Tooling>,
) -> Result<(Option<crate::constraint::JsonConstraint>, &'static str), ApiError> {
    let Some(schema) = settings.json_schema.clone() else {
        return Ok((None, "none"));
    };
    // All tool schemas were already compiled by the independent value validator.
    // If a valid assertion is unsupported by the grammar compiler (e.g. `not`),
    // constrain the call envelope and validate the complete arguments afterwards.
    // This never weakens structured text output or exposes invalid tool arguments.
    let envelope = tooling.and_then(Tooling::output_envelope_schema);
    let glm_thinking = settings.glm_thinking && envelope.is_some();
    let qwen = settings.qwen_thinking.grammar_tokens();
    tokio::task::spawn_blocking(move || {
        let compile = |schema| crate::constraint::JsonConstraint::for_channels(&runtime.tokenizer, schema, glm_thinking, qwen);
        match compile(schema) {
            Ok(constraint) => Ok((Some(constraint), "full_schema")),
            Err(error) => {
                if let Some(envelope) = envelope {
                    compile(envelope).map(
                        |constraint| (Some(constraint), "tool_envelope_and_argument_validation"),
                    )
                } else {
                    Err(error)
                }
            }
        }
    })
    .await
    .map_err(|_| worker_error("Schema compiler failed"))?
    .map_err(|e| ApiError::invalid(e.to_string()))
}

async fn infer(
    s: ApiState,
    body: Value,
    tokens: Vec<u32>,
    settings: Generation,
    kind: Kind,
    tooling: Option<Tooling>,
) -> ApiResult {
    s.runtime.output_limit(&settings, tokens.len())
        .map_err(|e| ApiError::invalid(e.to_string()))?;
    let streaming = flag(&body, "stream", false)?;
    let cache_slot = body.get("prompt_cache_key").and_then(Value::as_str).map(str::to_owned);
    let store = matches!(kind, Kind::Responses) && flag(&body, "store", true)?;
    if store && s.responses.lock().unwrap().len() >= 128 {
        return Err(ApiError(
            StatusCode::TOO_MANY_REQUESTS,
            "Response storage is full; delete a response or set store=false".into(),
            "capacity_error",
        ));
    }
    let admission = s.queue.admit()?;
    // A schema must be validated before sending streaming headers. Compile
    // its grammar on the worker's turn so queued requests retain only input.
    let prepared_permit = if settings.json_schema.is_some() {
        Some(s.queue.acquire().await)
    } else {
        None
    };
    let (constraint, _) =
        prepare_constraint(s.runtime.clone(), &settings, tooling.as_ref()).await?;
    let prefix = match kind {
        Kind::Completion => "cmpl_",
        Kind::Chat => "chatcmpl_",
        Kind::Responses => "resp_",
    };
    let id = format!("{prefix}{}", Uuid::new_v4().simple());
    let created = now();
    let response = if matches!(kind, Kind::Responses) {
        response_envelope(
            &body,
            &settings,
            tooling.as_ref(),
            &id,
            &s.runtime.name,
            created,
        )
    } else {
        Value::Null
    };
    let cancelled = Arc::new(AtomicBool::new(false));
    let framed_responses = matches!(kind, Kind::Responses) && settings.inkling_chat && settings.json_schema.is_none();
    if !streaming {
        let permit = match prepared_permit {
            Some(permit) => permit,
            None => s.queue.acquire().await,
        };
        let _cancel_on_drop = CancelOnDrop(cancelled.clone());
        let runtime = s.runtime.clone();
        let cancel = cancelled.clone();
        let mut reasoning = reasoning::Output::new(&id);
        let mut frames = framed_responses.then(|| inkling_output::Output::new(&id));
        let (result, reasoning, mut frames) = tokio::task::spawn_blocking(move || {
            let _admission = admission;
            let rotate = |tokens| permit.rotate(tokens);
            let result = runtime.generate_scheduled(&tokens, &settings, constraint, cache_slot.as_deref(), &cancel, permit.schedule(&rotate), |delta| {
                if let Some(frames) = &mut frames { return frames.push(delta, |_, _| true); }
                match delta {
                    GenerationDelta::Reasoning(text) => reasoning.text.push_str(text),
                    GenerationDelta::ReasoningDone => reasoning.complete = true,
                    GenerationDelta::Text(_) | GenerationDelta::TextDone => (),
                }
                true
            })?;
            Ok((result, reasoning, frames))
        })
        .await
        .map_err(|_| worker_error("Native worker failed"))?
        .map_err(generation_error)?;
        let call = parsed_turn(&result, tooling.as_ref())?;
        let mut value = call_result(
            &result,
            kind,
            &id,
            &s.runtime.name,
            created,
            tooling.as_ref(),
            call.as_ref(),
            &response,
        );
        if matches!(kind, Kind::Chat) && !reasoning.text.is_empty() {
            value["choices"][0]["message"]["reasoning"] = json!(reasoning.text);
        } else if let Some(frames) = &mut frames {
            frames.finish(&mut value, result.finish_reason == "stop", |_, _| true);
        } else if matches!(kind, Kind::Responses) {
            reasoning.prepend(&mut value);
        }
        if store {
            store_response(&s, id, value.clone())?;
        }
        return Ok(Json(value).into_response());
    }
    let (sender, receiver) = mpsc::channel::<Result<Event, Infallible>>(32);
    let runtime = s.runtime.clone();
    let queue = s.queue.clone();
    let cancel = cancelled.clone();
    let short_tool = settings.inkling_constrained_tool && settings.max_tokens <= 128
        && tokens.len() <= 1024;
    let generate = move |sender: mpsc::Sender<Result<Event, Infallible>>, mut permit: InferenceTurn| {
        permit.set_short_tool_burst(short_tool);
        let rotate = |tokens| permit.rotate(tokens);
        let model = &runtime.name;
        let message_id = format!("msg_{id}");
        let mut reasoning = reasoning::Output::new(&id);
        let mut frames = framed_responses.then(|| inkling_output::Output::new(&id));
        let mut sequence = 0u64;
        let mut prose = tooling.as_ref().filter(|tools| tools.enabled()).map(ToolProse::new);
        let mut early_calls = tooling.as_ref().filter(|_| matches!(kind, Kind::Chat) && s.stream_each_glm_call)
            .and_then(|tools| GlmCallStream::new(tools).map(|stream| (tools, stream)));
        let mut text_item_open = false;
        let chat_delta = |delta: Value| json!({"id":id,"object":"chat.completion.chunk","created":created,
            "model":model,"choices":[{"index":0,"delta":delta,"finish_reason":null}]});
        let send = |data: Value, event: Option<&str>, sequence: &mut u64| -> bool {
            let data = if matches!(kind, Kind::Responses) {
                let mut data = data;
                if let Some(name) = event { data["type"] = json!(name); }
                data["sequence_number"] = json!(*sequence);
                *sequence += 1;
                data
            } else {
                data
            };
            let mut value = Event::default().data(data.to_string());
            if let Some(name) = event {
                value = value.event(name);
            }
            permit.send(&sender, Ok(value))
        };
        if matches!(kind, Kind::Responses) {
            if !send(
                json!({"type":"response.created","response":response}),
                Some("response.created"),
                &mut sequence,
            ) || !send(
                json!({"type":"response.in_progress","response":response}),
                Some("response.in_progress"),
                &mut sequence,
            ) {
                cancel.store(true, Ordering::Relaxed);
                return;
            }
        } else if matches!(kind, Kind::Chat) {
            if !send(
                chat_delta(json!({"role":"assistant","content":""})),
                None,
                &mut sequence,
            ) {
                cancel.store(true, Ordering::Relaxed);
                return;
            }
        }
        let open_text_item = |index: usize, sequence: &mut u64| response_text_open(&message_id, index).into_iter()
            .all(|(name, data)| send(data, Some(name), sequence));
        if matches!(kind, Kind::Responses) && prose.is_none() && !settings.glm_thinking && !settings.inkling_chat && !settings.qwen_thinking.enabled() {
            if !open_text_item(0, &mut sequence) { return; }
            text_item_open = true;
        }
        let result = runtime.generate_scheduled(&tokens, &settings, constraint, cache_slot.as_deref(), &cancel, permit.schedule(&rotate), |delta| {
            if let Some(frames) = &mut frames {
                return frames.push(delta, |name, data| send(data, Some(name), &mut sequence));
            }
            let text = match delta {
                GenerationDelta::Reasoning(text) => return match kind {
                    Kind::Chat => send(chat_delta(json!({"reasoning":text})), None, &mut sequence),
                    Kind::Responses => reasoning.delta(text, |name, data| send(data, Some(name), &mut sequence)),
                    Kind::Completion => true,
                },
                GenerationDelta::ReasoningDone => return !matches!(kind, Kind::Responses)
                    || reasoning.finish(true, |name, data| send(data, Some(name), &mut sequence)),
                GenerationDelta::Text(text) => text,
                GenerationDelta::TextDone => return true,
            };
            let mut emit_text = |text: &str| match kind {
                Kind::Chat => send(chat_delta(json!({"content":text})), None, &mut sequence),
                Kind::Completion => send(json!({"id":id,"object":"text_completion","created":created,"model":model,
                    "choices":[{"index":0,"text":text,"logprobs":null,"finish_reason":null}]}), None, &mut sequence),
                Kind::Responses => {
                    if !text_item_open {
                        if !open_text_item(reasoning.offset(), &mut sequence) { return false; }
                        text_item_open = true;
                    }
                    send(response_text_delta(&message_id, reasoning.offset(), text), Some("response.output_text.delta"), &mut sequence)
                }
            };
            let delivered = match &mut prose {
                Some(prefix) => prefix.push(text, emit_text),
                None => emit_text(text),
            };
            if !delivered { return false; }
            if let Some((tools, stream)) = &mut early_calls {
                return stream.push(text, tools, |index, call| {
                    let delta = chat_call_delta(chat_tool_call(call, &id, index), index);
                    send(chat_delta(delta), None, &mut sequence)
                });
            }
            true
        });
        let result = result
            .map_err(generation_error)
            .and_then(|g| parsed_turn(&g, tooling.as_ref()).map(|call| (g, call)));
        match result {
            Ok((g, call)) => {
                if g.finish_reason == "cancelled" || cancel.load(Ordering::Relaxed) {
                    return;
                }
                let mut final_value = call_result(
                    &g,
                    kind,
                    &id,
                    model,
                    created,
                    tooling.as_ref(),
                    call.as_ref(),
                    &response,
                );
                if let Some(frames) = &mut frames {
                    if !frames.finish(&mut final_value, g.finish_reason == "stop", |name, data| send(data, Some(name), &mut sequence)) { return; }
                } else if matches!(kind, Kind::Responses) {
                    if !reasoning.complete && !reasoning.finish(false, |name, data| send(data, Some(name), &mut sequence)) {
                        return;
                    }
                    reasoning.prepend(&mut final_value);
                }
                if store {
                    if let Err(error) = store_response(&s, id.clone(), final_value.clone()) {
                        send(
                            response_failed_event(&final_value, &error),
                            Some("response.failed"),
                            &mut sequence,
                        );
                        return;
                    }
                }
                if matches!(kind, Kind::Responses) {
                    if frames.is_none() {
                        let offset = reasoning.offset();
                        let visible = &final_value["output"].as_array().unwrap()[offset..];
                        if let Some(prefix) = &prose {
                            if text_item_open {
                                let text = visible[0]["content"][0]["text"].as_str().unwrap();
                                let tail = &text[prefix.sent..];
                                if !tail.is_empty() && !send(response_text_delta(&message_id, offset, tail),
                                    Some("response.output_text.delta"), &mut sequence) { return; }
                            }
                        }
                        response_output_events(visible, offset, !text_item_open, |name, data| {
                            send(data, Some(name), &mut sequence);
                        });
                    }
                    let name = if g.finish_reason == "length" {
                        "response.incomplete"
                    } else {
                        "response.completed"
                    };
                    send(
                        json!({"type":name,"response":final_value}),
                        Some(name),
                        &mut sequence,
                    );
                } else {
                    if let (Kind::Chat, Some(prefix)) = (kind, &prose) {
                        let message = &final_value["choices"][0]["message"];
                        let tail = &message["content"].as_str().unwrap_or("")[prefix.sent..];
                        if !tail.is_empty() && !send(chat_delta(json!({"content":tail})), None, &mut sequence) { return; }
                        let sent_calls = early_calls.as_ref().map_or(0, |(_, calls)| calls.sent);
                        for delta in chat_call_deltas(message, sent_calls) {
                            if !send(chat_delta(delta), None, &mut sequence) { return; }
                        }
                    }
                    let mut value = match kind {
                        Kind::Chat => {
                            json!({"id":id,"object":"chat.completion.chunk","created":created,"model":model,"choices":[{"index":0,"delta":{},"finish_reason":final_value["choices"][0]["finish_reason"]}]})
                        }
                        _ => {
                            json!({"id":id,"object":"text_completion","created":created,"model":model,"choices":[{"index":0,"text":"","logprobs":null,"finish_reason":g.finish_reason}]})
                        }
                    };
                    send(value.clone(), None, &mut sequence);
                    if body.pointer("/stream_options/include_usage") == Some(&Value::Bool(true)) {
                        value["choices"] = json!([]);
                        value["usage"] = final_value["usage"].clone();
                        send(value, None, &mut sequence);
                    }
                    permit.send(&sender, Ok(Event::default().data("[DONE]")));
                }
            }
            Err(e) => {
                if cancel.load(Ordering::Relaxed) {
                    return;
                }
                if matches!(kind, Kind::Responses) {
                    send(
                        response_failed_event(&response, &e),
                        Some("response.failed"),
                        &mut sequence,
                    );
                } else {
                    send(
                        json!({"error":{"message":e.1,"type":e.2,"param":null,"code":e.2}}),
                        Some("error"),
                        &mut sequence,
                    );
                    permit.send(&sender, Ok(Event::default().data("[DONE]")));
                }
            }
        }
    };
    tokio::spawn(async move {
        let permit = match prepared_permit {
            Some(permit) => permit,
            None => tokio::select! {
                biased;
                _ = sender.closed() => return,
                permit = queue.acquire() => permit,
            },
        };
        tokio::task::spawn_blocking(move || {
            let _admission = admission;
            generate(sender, permit);
        });
    });
    Ok(Sse::new(CancellableStream {
        inner: Box::pin(ReceiverStream::new(receiver)),
        cancel: cancelled,
    })
    .keep_alive(KeepAlive::default())
    .into_response())
}

async fn retrieve(State(s): State<ApiState>, h: HeaderMap, Path(id): Path<String>) -> ApiResult {
    authorize(&s, &h)?;
    let value = s
        .responses
        .lock()
        .unwrap()
        .get(&id)
        .cloned()
        .ok_or_else(ApiError::missing)?;
    Ok(Json(value).into_response())
}
async fn delete(State(s): State<ApiState>, h: HeaderMap, Path(id): Path<String>) -> ApiResult {
    authorize(&s, &h)?;
    if s.responses.lock().unwrap().remove(&id).is_none() {
        return Err(ApiError::missing());
    }
    Ok(Json(json!({"id":id,"object":"response.deleted","deleted":true})).into_response())
}
async fn embeddings(
    State(s): State<ApiState>,
    h: HeaderMap,
    body: Result<Json<Value>, JsonRejection>,
) -> ApiResult {
    authorize(&s, &h)?;
    let body = json_body(body)?;
    fields(
        &body,
        &["model", "input", "encoding_format"],
        "embedding request",
    )?;
    validate_model(&body, &s.runtime.name)?;
    let encoding = body.get("encoding_format").map_or(Ok("float"), |v| {
        v.as_str()
            .ok_or_else(|| ApiError::invalid("encoding_format must be a string"))
    })?;
    if !matches!(encoding, "float" | "base64") {
        return Err(ApiError::invalid("encoding_format must be float or base64"));
    }
    let inputs = embedding_inputs(
        body.get("input")
            .ok_or_else(|| ApiError::invalid("input required"))?,
        &s.runtime,
    )?;
    if inputs.iter().any(|t| t.len() > s.runtime.context) {
        return Err(ApiError::invalid("Embedding input exceeds context"));
    }
    let count: usize = inputs.iter().map(Vec::len).sum();
    let admission = s.queue.admit()?;
    let permit = s.queue.acquire().await;
    let runtime = s.runtime.clone();
    let model = runtime.name.clone();
    let encoding = encoding.to_string();
    let cancelled = Arc::new(AtomicBool::new(false));
    let _cancel_on_drop = CancelOnDrop(cancelled.clone());
    let data = tokio::task::spawn_blocking(move || {
        let _permits = (admission, permit);
        inputs
            .iter()
            .enumerate()
            .map(|(i, tokens)| {
                let vector = runtime.embedding_cancellable(tokens, &cancelled)?;
                let embedding = if encoding == "base64" {
                    json!(base64::engine::general_purpose::STANDARD.encode(
                        vector
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect::<Vec<_>>()
                    ))
                } else {
                    json!(vector)
                };
                Ok::<_, std::io::Error>(
                    json!({"object":"embedding","index":i,"embedding":embedding}),
                )
            })
            .collect::<Result<Vec<_>, _>>()
    })
    .await
    .map_err(|_| worker_error("Native worker failed"))?
    .map_err(|e| worker_error(e.to_string()))?;
    Ok(Json(json!({"object":"list","data":data,"model":model,"usage":{"prompt_tokens":count,"total_tokens":count}})).into_response())
}
fn embedding_inputs(input: &Value, runtime: &Runtime) -> Result<Vec<Vec<u32>>, ApiError> {
    fn token_array(v: &Value, runtime: &Runtime) -> Result<Vec<u32>, ApiError> {
        let tokens = v
            .as_array()
            .filter(|v| !v.is_empty())
            .ok_or_else(|| ApiError::invalid("Token array must be nonempty"))?;
        tokens
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .filter(|n| (*n as usize) < runtime.model.vocabulary_size())
                    .ok_or_else(|| {
                        ApiError::invalid("Input token ID is invalid or outside vocabulary")
                    })
            })
            .collect()
    }
    if let Some(s) = input.as_str() {
        if s.is_empty() {
            return Err(ApiError::invalid("Embedding input must be nonempty"));
        }
        return Ok(vec![runtime
            .tokenizer
            .encode_text(s)
            .map_err(|e| ApiError::invalid(e.to_string()))?]);
    }
    let array = input.as_array().filter(|v| !v.is_empty()).ok_or_else(|| {
        ApiError::invalid("Embedding input must be text, token IDs, or a nonempty batch")
    })?;
    if array[0].is_number() {
        return Ok(vec![token_array(input, runtime)?]);
    }
    if array.len() > 32 {
        return Err(ApiError::invalid("Embedding batch is limited to 32 inputs"));
    }
    array
        .iter()
        .map(|v| {
            if let Some(s) = v.as_str() {
                if s.is_empty() {
                    return Err(ApiError::invalid("Embedding input must be nonempty"));
                }
                runtime
                    .tokenizer
                    .encode_text(s)
                    .map_err(|e| ApiError::invalid(e.to_string()))
            } else if v.is_array() {
                token_array(v, runtime)
            } else {
                Err(ApiError::invalid(
                    "Embedding batch items must all be strings or all token arrays",
                ))
            }
        })
        .collect::<Result<Vec<_>, _>>()
        .and_then(|items| {
            if array.iter().any(Value::is_string) && array.iter().any(Value::is_array) {
                Err(ApiError::invalid(
                    "Embedding batch must not mix strings and token arrays",
                ))
            } else {
                Ok(items)
            }
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prompt_cache_key_accepts_bounded_text_on_generation_endpoints() {
        for kind in [Kind::Completion, Kind::Chat, Kind::Responses] {
            for key in [json!(null), json!("parent/child")] {
                assert!(request_fields(&json!({"prompt_cache_key":key}), kind).is_ok());
            }
            for key in [json!(""), json!(5), json!("a".repeat(65))] {
                assert!(request_fields(&json!({"prompt_cache_key":key}), kind).is_err());
            }
        }
    }
    #[test]
    fn generation_endpoints_accept_the_cache_bypass_field() {
        for kind in [Kind::Completion, Kind::Chat, Kind::Responses] {
            assert!(request_fields(&json!({"cache_prompt": false}), kind).is_ok());
        }
    }
    #[tokio::test]
    async fn inference_queue_runs_fifo_and_recovers_cancelled_capacity() {
        use std::future::{poll_fn, Future};

        let queue = InferenceQueue::new(1);
        let mut permits: Vec<_> = (0..=MAX_QUEUED_REQUESTS).map(|_| queue.admit().unwrap()).collect();
        assert_eq!(queue.admit().unwrap_err().0, StatusCode::TOO_MANY_REQUESTS);
        let active = queue.acquire().await;
        let mut first = Box::pin(queue.acquire());
        let mut cancelled = Box::pin(queue.acquire());
        let mut last = Box::pin(queue.acquire());
        for waiting in [&mut first, &mut cancelled, &mut last] {
            assert!(poll_fn(|cx| Poll::Ready(waiting.as_mut().poll(cx).is_pending())).await);
        }
        drop(cancelled);
        drop(permits.pop());
        assert!(queue.admit().is_ok());
        drop(active);
        assert!(poll_fn(|cx| Poll::Ready(last.as_mut().poll(cx).is_pending())).await);
        let first = first.await;
        assert!(poll_fn(|cx| Poll::Ready(last.as_mut().poll(cx).is_pending())).await);
        drop(first);
        drop(last.await);
        drop(permits);
        assert!(queue.admit().is_ok());
    }
    #[test]
    fn multimodal_input_is_not_silently_dropped() {
        assert!(text_content(&json!([{"type":"image_url","image_url":{"url":"x"}}])).is_err());
    }
    #[test]
    fn text_parts_preserve_order() {
        assert_eq!(
            text_content(&json!([{"type":"text","text":"a"},{"type":"input_text","text":"b"}]))
                .unwrap(),
            "ab"
        );
    }
    #[test]
    fn malformed_numeric_parameter_is_rejected() {
        assert!(number(&json!({"temperature":"hot"}), "temperature", 1.).is_err());
    }
    #[test]
    fn native_tool_prose_and_responses_sse_share_the_same_message_index() {
        let call = Call { name: "lookup".into(), arguments: json!({"key":"vault"}), content: None };
        let turn = ToolTurn { calls: vec![call.clone()], content: Some("Checking.".into()) };
        let generated = Generated { text: "Checking.".into(), native_tool_calls: Some(vec![call]), token_ids: vec![],
            prompt_tokens: 1, cached_prompt_tokens: 0, cache_write_tokens: 0, completion_tokens: 3, reasoning_tokens: 0,
            finish_reason:"stop".into(), prefill_seconds:0.0, decode_seconds:0.0 };
        let response = call_result(&generated, Kind::Responses, "qwen", "model", 0, None, Some(&turn), &json!({}));
        assert_eq!(response["output"][0]["type"], "message");
        assert_eq!(response["output"][0]["content"][0]["text"], "Checking.");
        assert_eq!(response["output"][1]["type"], "function_call");
    }

    #[test]
    fn inkling_explicit_none_keeps_the_receipt_and_disables_new_calls_on_both_routes() {
        let function = json!({"type":"function","name":"confirm_write","parameters":{"type":"object"}});
        let args = json!({"path":"main.rs"});
        let mut chat_function = function.clone();
        chat_function.as_object_mut().unwrap().remove("type");
        let chat = json!({"tool_choice":"none","tools":[{"type":"function","function":chat_function}],
            "messages":[{"role":"assistant","content":"","tool_calls":[{"id":"receipt","type":"function",
                "function":{"name":"confirm_write","arguments":args.to_string()}}]},
                {"role":"tool","tool_call_id":"receipt","content":"verified revision 42"}]});
        let responses_body = json!({"tool_choice":"none","tools":[function],"input":[
            {"type":"function_call","call_id":"receipt","name":"confirm_write","arguments":args.to_string()},
            {"type":"function_call_output","call_id":"receipt","output":"verified revision 42"}]});
        for (responses, mut body) in [(false, chat), (true, responses_body)] {
            let tools = Tooling::from_request_for_arch(&body, responses, "inkling2_loop").unwrap();
            let messages = if responses {
                let envelope = response_envelope(&body, &Generation::default(), Some(&tools), "resp_1", "inkling", 0);
                assert_eq!(envelope["tool_choice"], "none");
                assert_eq!(envelope["tools"][0]["name"], "confirm_write");
                response_messages(&body, &tools)
            } else {
                chat_messages(&body, &tools)
            }.unwrap();
            assert_eq!(messages[0]["tool_calls"][0]["function"]["arguments"], args);
            assert_eq!(messages[1]["tool_call_id"], "receipt");
            assert_eq!(messages[1]["content"], "verified revision 42");
            assert!(tools.render_definitions().is_empty());
            let call = tools.call("confirm_write", &args).unwrap();
            assert!(tools.framed_turn(&[call], "").is_err());

            body["tool_choice"] = json!("auto");
            let repair = Tooling::from_request_for_arch(&body, responses, "inkling2_loop").unwrap();
            assert_eq!(repair.render_definitions().len(), 1);
        }
    }

    #[test]
    fn inkling_tools_only_use_typed_frames_or_a_forced_native_json_body() {
        let mut body = json!({"tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"],"additionalProperties":false}}}]});
        let tools = Tooling::from_request_for_arch(&body, false, "inkling2_loop").unwrap();
        assert!(tools.parallel_enabled());
        assert!(tools.parse_calls(r#"{"name":"read","parameters":{"path":"file"}}"#).unwrap().is_none());
        let call = tools.call("read", &json!({"path":" file "})).unwrap();
        let turn = tools.framed_turn(&[call.clone(), call.clone()], " hello ").unwrap().unwrap();
        assert_eq!(turn.content.as_deref(), Some(" hello "));
        assert_eq!(turn.calls.len(), 2);
        assert!(GlmCallStream::new(&tools).is_none());
        body["parallel_tool_calls"] = json!(false);
        let single = Tooling::from_request_for_arch(&body, false, "inkling2_loop").unwrap();
        assert!(single.framed_turn(&[call.clone(), call], "").is_err());
        body["tool_choice"] = json!({"type":"function","function":{"name":"read"}});
        body["reasoning_effort"] = json!("minimal");
        let required = Tooling::from_request_for_arch(&body, false, "inkling2_loop").unwrap();
        let mut settings = Generation::default();
        configure_chat_generation(&body, false, &mut settings, &required).unwrap();
        assert!(settings.inkling_chat && settings.inkling_constrained_tool);
        assert_eq!(settings.inkling_effort.as_deref(), Some("minimal"));
        assert_eq!(settings.json_schema.as_ref().unwrap()["properties"]["args"]["required"][0], "path");
        assert!(required.parse_calls(r#"{"name":"read","args":{"path":"file"}}"#).unwrap().is_some());
        assert!(required.parse_calls(r#"{"name":"read","args":{"path":1}}"#).is_err());
        assert!(required.parse_calls(r#"{"name":"other","args":{"path":"file"}}"#).is_err());
    }

    #[test]
    fn inkling_responses_replay_preserves_block_and_result_order() {
        let body = json!({"input":[{"role":"user","content":[{"type":"input_text","text":"first"},{"type":"input_text","text":"second"}]},
            {"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"reasoning_text","text":"thought"}]},
            {"role":"assistant","content":[{"type":"output_text","text":"Checking."}]},
            {"type":"reasoning","id":"rs_2","summary":[],"content":[{"type":"reasoning_text","text":"again"}]},
            {"type":"function_call","name":"a","call_id":"1","arguments":"{}"},
            {"type":"function_call","name":"b","call_id":"2","arguments":"{}"},
            {"type":"function_call_output","call_id":"2","output":"B"},
            {"type":"function_call_output","call_id":"1","output":"A"}]});
        let tools = Tooling::from_request_for_arch(&body, true, "inkling2_loop").unwrap();
        let history = response_messages(&body, &tools).unwrap();
        assert_eq!(history[0]["content"].as_array().unwrap().len(), 2);
        assert_eq!(history[1]["reasoning_content"], "thought");
        assert_eq!(history[2]["content"][0]["text"], "Checking.");
        assert_eq!(history[3]["reasoning_content"], "again");
        assert_eq!(history[4]["tool_calls"].as_array().unwrap().len(), 2);
        assert!(history[1..4].iter().all(|m| m[crate::runtime::INKLING_CONTINUES] == true));
        assert!(history[4][crate::runtime::INKLING_CONTINUES].is_null());
        assert_eq!(history[5]["tool_call_id"], "2");
        assert_eq!(history[6]["tool_call_id"], "1");
    }

    #[test]
    fn glm_thinking_is_selected_per_request_before_rendering() {
        assert!(glm_thinking(&json!({}), true, false).unwrap());
        assert!(!glm_thinking(&json!({}), false, false).unwrap());
        assert!(!glm_thinking(&json!({}), true, true).unwrap());
        for body in [json!({"reasoning_effort":"none"}), json!({"reasoning":{"effort":"none"}})] {
            assert!(!glm_thinking(&body, true, false).unwrap());
            assert!(!glm_thinking(&body, true, true).unwrap());
        }
        for body in [json!({"reasoning_effort":"low"}), json!({"reasoning":{"effort":"high"}})] {
            assert!(glm_thinking(&body, true, false).unwrap());
            assert!(glm_thinking(&body, true, true).unwrap());
            assert!(glm_thinking(&body, false, false).is_err());
            assert!(glm_thinking(&body, false, true).is_err());
        }
        assert!(glm_thinking(&json!({"reasoning_effort":true}), true, false).is_err());
        assert!(glm_thinking(&json!({"reasoning":{"unknown":true}}), true, false).is_err());
    }
    #[tokio::test]
    #[ignore = "requires TULEELK_QWEN3_MODELS with the official Qwen3 0.6B and 30B A3B GGUFs"]
    async fn qwen_direct_tool_uses_the_checkpoint_tokens_and_constrained_body() {
        let dir = std::path::PathBuf::from(std::env::var("TULEELK_QWEN3_MODELS").unwrap());
        for (name, always_thinks) in [("qwen3-0.6b", false), ("qwen3-30b-a3b", true)] {
            let runtime = Arc::new(Runtime::load(&dir.join(format!("{name}.gguf")), 2048, name.into()).unwrap());
            let mut body = json!({"model":name,"messages":[{"role":"user","content":"Get the weather in Oslo"}],
                "tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object",
                    "properties":{"city":{"const":"Oslo"}},"required":["city"],"additionalProperties":false}}}],
                "tool_choice":{"type":"function","function":{"name":"weather"}},"reasoning_effort":"none"});
            let (ids, settings, tools, prompt) = prepare_chat(&body, &runtime).unwrap();
            assert!(prompt.ends_with("</think>\n\n<tool_call>\n"));
            let open = runtime.tokenizer.control_id(b"<tool_call>").unwrap();
            let close = runtime.tokenizer.control_id(b"</think>").unwrap();
            assert!(ids.iter().rposition(|&id| id == open).unwrap() > ids.iter().rposition(|&id| id == close).unwrap());
            assert_eq!(settings.qwen_thinking, crate::runtime::QwenThinking::Off);
            let (constraint, mode) = prepare_constraint(runtime.clone(), &settings, Some(&tools)).await.unwrap();
            assert_eq!(mode, "full_schema");
            let mut constraint = constraint.unwrap();
            let mut logits = vec![0.0; runtime.tokenizer.vocab_size()];
            let mut output = runtime.tokenizer.encode_ordinary(r#"{"name":"weather","arguments":{"city":"Oslo"}}"#).unwrap();
            output.push(runtime.tokenizer.eos_token_id().unwrap());
            for token in output {
                logits.fill(0.0);
                constraint.mask_logits(&mut logits).unwrap();
                assert!(logits[token as usize].is_finite());
                constraint.accept(token).unwrap();
            }
            body["tool_choice"] = json!("auto");
            assert_eq!(prepare_chat(&body, &runtime).is_err(), always_thinks);
            body["tool_choice"] = json!("required");
            body["reasoning_effort"] = json!("high");
            let (_, settings, _, prompt) = prepare_chat(&body, &runtime).unwrap();
            assert!(settings.qwen_thinking.enabled());
            assert!(!prompt.ends_with("<tool_call>\n"));
        }
    }

    #[test]
    fn explicit_reasoning_and_forced_tools_work_together_on_both_routes() {
        for responses in [false, true] {
            let definition = json!({"name":"write","parameters":{"type":"object"}});
            let declaration = if responses {
                json!({"type":"function","name":"write","parameters":{"type":"object"}})
            } else {
                json!({"type":"function","function":definition})
            };
            let named = if responses {
                json!({"type":"function","name":"write"})
            } else {
                json!({"type":"function","function":{"name":"write"}})
            };
            for choice in [json!("required"), named] {
                let mut body = json!({"tools":[declaration],"tool_choice":choice});
                let tools = Tooling::from_request_for_model(&body, responses, true).unwrap();
                let mut settings = Generation::default();
                configure_chat_generation(&body, true, &mut settings, &tools).unwrap();
                assert!(settings.json_schema.is_some());
                assert!(!settings.glm_thinking);
                if responses { body["reasoning"] = json!({"effort":"high"}); }
                else { body["reasoning_effort"] = json!("low"); }
                let mut settings = Generation::default();
                configure_chat_generation(&body, true, &mut settings, &tools).unwrap();
                assert!(settings.json_schema.is_some() && settings.glm_thinking);
                let mut settings = Generation::default();
                assert!(configure_chat_generation(&body, false, &mut settings, &tools).is_err());
            }
        }
        let body = json!({"reasoning_effort":"low","response_format":{"type":"json_object"}});
        let tools = Tooling::from_request_for_model(&body, false, true).unwrap();
        let mut settings = Generation { json_schema: output_schema(&body).unwrap(), ..Default::default() };
        assert!(configure_chat_generation(&body, true, &mut settings, &tools).is_err());

        let mut body = body;
        body["tools"] = json!([{"type":"function","function":{"name":"write","parameters":{"type":"object"}}}]);
        let tools = Tooling::from_request_for_model(&body, false, true).unwrap();
        let mut settings = Generation { json_schema: output_schema(&body).unwrap(), ..Default::default() };
        assert!(configure_chat_generation(&body, true, &mut settings, &tools).is_err());
    }

    #[test]
    fn streaming_usage_matches_finished_generation() {
        let g = Generated {
            native_tool_calls: None,
            text: "a".into(),
            token_ids: vec![7],
            prompt_tokens: 3,
            cached_prompt_tokens: 2,
            cache_write_tokens: 1,
            completion_tokens: 1,
            reasoning_tokens: 0,
            finish_reason: "length".into(),
            prefill_seconds: 0.,
            decode_seconds: 0.,
        };
        let response = response_envelope(
            &json!({}),
            &Generation::default(),
            None,
            "resp_1",
            "model",
            1,
        );
        let v = result_value(&g, Kind::Responses, "resp_1", "model", 1, &response);
        assert_eq!(v["status"], "incomplete");
        assert_eq!(v["usage"]["total_tokens"], 4);
        assert_eq!(v["usage"]["input_tokens_details"]["cached_tokens"], 2);
        assert_eq!(v["usage"]["input_tokens_details"]["cache_write_tokens"], 1);
        let chat = result_value(&g, Kind::Chat, "chat_1", "model", 1, &response);
        assert_eq!(chat["usage"]["prompt_tokens_details"]["cached_tokens"], 2);
        assert_eq!(
            chat["usage"]["prompt_tokens_details"]["cache_write_tokens"],
            1
        );
    }
    #[test]
    fn responses_configuration_usage_and_failure_snapshots_are_consistent() {
        let body = json!({"model":"native-model","instructions":[{"type":"text","text":"Be brief."}],
            "store":false,"tools":[
                {"type":"function","name":"weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]},"strict":true},
                {"type":"function","name":"noop","parameters":{"type":"object"}}
            ],"tool_choice":{"type":"function","name":"weather"},"parallel_tool_calls":false});
        let tooling = Tooling::from_request(&body, true).unwrap();
        let settings = Generation {
            max_tokens: 16384,
            temperature: 0.0,
            top_p: 0.8,
            ..Generation::default()
        };
        let envelope = response_envelope(
            &body,
            &settings,
            Some(&tooling),
            "resp_fixture",
            "native-model",
            1,
        );
        assert_eq!(envelope["parallel_tool_calls"], false);
        assert_eq!(envelope["tool_choice"], body["tool_choice"]);
        assert_eq!(envelope["tools"][0]["type"], "function");
        assert_eq!(envelope["tools"][0]["strict"], true);
        assert_eq!(envelope["tools"][1]["strict"], false);
        assert_eq!(
            envelope["tools"][0]["parameters"],
            body["tools"][0]["parameters"]
        );
        assert_eq!(envelope["instructions"], "Be brief.");
        assert_eq!(envelope["temperature"], 0.0);
        assert!((envelope["top_p"].as_f64().unwrap() - 0.8).abs() < 1e-6);
        assert_eq!(envelope["max_output_tokens"], 16384);
        assert_eq!(envelope["store"], false);
        assert!(envelope["usage"].is_null());
        let generated = Generated {
            native_tool_calls: None,
            text: r#"{"name":"weather","parameters":{"city":"Sacramento"}}"#.into(),
            token_ids: vec![],
            prompt_tokens: 10,
            cached_prompt_tokens: 0,
            cache_write_tokens: 0,
            completion_tokens: 5,
            reasoning_tokens: 2,
            finish_reason: "stop".into(),
            prefill_seconds: 0.0,
            decode_seconds: 0.0,
        };
        let call = parsed_turn(&generated, Some(&tooling)).unwrap().unwrap();
        let complete = call_result(
            &generated,
            Kind::Responses,
            "resp_fixture",
            "native-model",
            1,
            Some(&tooling),
            Some(&call),
            &envelope,
        );
        assert_eq!(complete["status"], "completed");
        assert_eq!(complete["tool_choice"], envelope["tool_choice"]);
        assert_eq!(complete["tools"], envelope["tools"]);
        assert_eq!(
            complete["usage"]["input_tokens_details"],
            json!({"cached_tokens":0,"cache_write_tokens":0})
        );
        assert_eq!(
            complete["usage"]["output_tokens_details"],
            json!({"reasoning_tokens":2})
        );
        assert_eq!(complete["usage"]["total_tokens"], 15);
        let model_error = ApiError(
            StatusCode::BAD_GATEWAY,
            "Arguments failed their schema".into(),
            "model_output_error",
        );
        let failed = response_failed_event(&envelope, &model_error);
        let storage_error = ApiError(
            StatusCode::TOO_MANY_REQUESTS,
            "Response storage is full".into(),
            "capacity_error",
        );
        let storage_failed = response_failed_event(&complete, &storage_error);
        for (event, code, message) in [
            (&failed, "server_error", "Arguments failed their schema"),
            (
                &storage_failed,
                "rate_limit_exceeded",
                "Response storage is full",
            ),
        ] {
            assert_eq!(event["type"], "response.failed");
            assert_eq!(event["response"]["status"], "failed");
            assert_eq!(event["response"]["error"]["code"], code);
            assert_eq!(event["response"]["error"]["message"], message);
            assert_eq!(event["response"]["tools"], envelope["tools"]);
            assert_eq!(event["response"]["tool_choice"], envelope["tool_choice"]);
            assert_eq!(event["response"]["output"], json!([]));
        }
        let structured_body = json!({"text":{"format":{"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object"},"strict":true}}}});
        let structured = response_envelope(
            &structured_body,
            &settings,
            None,
            "resp_structured",
            "native-model",
            1,
        );
        assert_eq!(structured["tool_choice"], "auto");
        assert_eq!(structured["tools"], json!([]));
        assert_eq!(structured["text"]["format"]["name"], "answer");
        assert!(structured["text"]["format"].get("json_schema").is_none());
        // Optional offline export contains actual production serializer output,
        // not SDK model_dump defaults or model-inference evidence. SDK versions
        // validate these fixtures independently without running a checkpoint.
        if let Some(path) = std::env::var_os("TULEELK_SDK_SERIALIZER_FIXTURES") {
            let fixtures = json!({"provenance":"native API serializer unit fixtures; no model execution","cases":[
                {"sdk_type":"Response","payload":envelope},
                {"sdk_type":"Response","payload":complete},
                {"sdk_type":"Response","payload":structured},
                {"sdk_type":"ResponseCreatedEvent","payload":{"type":"response.created","response":envelope,"sequence_number":0}},
                {"sdk_type":"ResponseInProgressEvent","payload":{"type":"response.in_progress","response":envelope,"sequence_number":1}},
                {"sdk_type":"ResponseCompletedEvent","payload":{"type":"response.completed","response":complete,"sequence_number":2}},
                {"sdk_type":"ResponseFailedEvent","payload":{"sequence_number":3,"type":"response.failed","response":failed["response"]}},
                {"sdk_type":"ResponseFailedEvent","payload":{"sequence_number":4,"type":"response.failed","response":storage_failed["response"]}}
            ]});
            std::fs::write(path, serde_json::to_vec_pretty(&fixtures).unwrap()).unwrap();
        }
    }
    #[test]
    fn unsupported_fields_and_conflicting_limits_are_rejected() {
        for body in [
            json!({"model":"m","messages":[],"audio":{}}),
            json!({"model":"m","messages":[],"max_tokens":1,"max_completion_tokens":2}),
            json!({"model":"m","messages":[],"stream_options":{"include_usage":true}}),
            json!({"model":"m","messages":[],"stream":true,"stream_options":{"include_usage":"yes"}}),
        ] {
            assert!(
                request_fields(&body, Kind::Chat).is_err(),
                "accepted {body}"
            );
        }
        assert!(request_fields(&json!({"model":"m","messages":[],"stream":true,"stream_options":{"include_usage":true}}),Kind::Chat).is_ok());
    }
    #[test]
    fn structured_formats_preserve_schema_and_reject_unknown_fields() {
        let schema = json!({"type":"object","properties":{"answer":{"const":42}},"required":["answer"],"additionalProperties":false});
        let chat = json!({"response_format":{"type":"json_schema","json_schema":{"name":"answer","strict":true,"schema":schema}}});
        let responses = json!({"text":{"format":{"type":"json_schema","name":"answer","strict":true,"schema":schema}}});
        assert_eq!(output_schema(&chat).unwrap(), Some(schema.clone()));
        assert_eq!(output_schema(&responses).unwrap(), Some(schema));
        assert_eq!(
            output_schema(&json!({"response_format":{"type":"json_object"}})).unwrap(),
            Some(json!({"type":"object"}))
        );
        assert_eq!(
            output_schema(&json!({"text":{"format":{"type":"text"}}})).unwrap(),
            None
        );
        for body in [
            json!({"response_format":{"type":"json_schema","json_schema":{"name":"a","schema":false}}}),
            json!({"response_format":{"type":"json_schema","json_schema":{"name":"bad name","schema":{}}}}),
            json!({"response_format":{"type":"json_schema","json_schema":{"name":"a","schema":{},"strict":"yes"}}}),
            json!({"response_format":{"type":"json_object","ignored":true}}),
            json!({"text":{"format":{"type":"text"},"verbosity":"low"}}),
        ] {
            assert!(output_schema(&body).is_err(), "accepted {body}");
        }
    }
    #[test]
    fn unsupported_message_fields_are_not_discarded() {
        let tooling = Tooling::from_request(&json!({}), false).unwrap();
        for message in [
            json!({"role":"assistant","content":"","tool_calls":[{"type":"function"}]}),
            json!({"role":"user","content":"hello","name":"a"}),
            json!({"role":"user","content":[{"type":"text","text":"hi","image_url":"ignored"}]}),
        ] {
            assert!(chat_messages(&json!({"messages":[message]}), &tooling).is_err());
        }
    }

    #[test]
    fn chat_continues_reasoning_only_turns_and_typed_tool_results() {
        let tools = Tooling::from_request_for_model(&json!({}), false, true).unwrap();
        let mut body = json!({"messages":[
            {"role":"assistant","content":null,"reasoning_content":"Check it."},
            {"role":"assistant","content":null,"tool_calls":[{"id":"old","type":"function",
                "function":{"name":"lookup","arguments":"{}"}}]},
            {"role":"tool","tool_call_id":"old","content":[{"type":"text","text":"A"},{"type":"text","text":"B"}]}
        ]});
        let history = chat_messages(&body, &tools).unwrap();
        assert_eq!(history[0]["content"], "");
        assert_eq!(history[0]["reasoning_content"], "Check it.");
        assert_eq!(history[2]["content"], "AB");
        body["messages"][2]["content"][0]["type"] = json!("image_url");
        assert!(chat_messages(&body, &tools).is_err());
    }

    #[test]
    fn responses_stream_and_replay_reasoning_before_prose_and_calls() {
        let mut reasoning = reasoning::Output::new("resp_1");
        let mut events = Vec::new();
        let mut collect = |name, data| { events.push((name, data)); true };
        assert!(reasoning.delta("Check ", &mut collect));
        assert!(reasoning.delta("the compiler.", &mut collect));
        assert!(reasoning.finish(true, collect));
        let mut response = json!({"output":[
            {"type":"message","id":"msg_1","role":"assistant","content":[{"type":"output_text","text":"Writing."}]},
            {"type":"function_call","id":"fc_1","name":"write","call_id":"c1","arguments":"{}"},
            {"type":"function_call","id":"fc_2","name":"write","call_id":"c2","arguments":"{}"}
        ]});
        reasoning.prepend(&mut response);
        let items = response["output"].as_array().unwrap();
        let item = &items[0];
        let names: Vec<_> = events.iter().map(|e| e.0).collect();
        assert_eq!(names, ["response.output_item.added", "response.content_part.added",
            "response.reasoning_text.delta", "response.reasoning_text.delta", "response.reasoning_text.done",
            "response.content_part.done", "response.output_item.done"]);
        assert_eq!(events[0].1["item"]["id"], item["id"]);
        assert_eq!(events[0].1["item"]["status"], "in_progress");
        assert_eq!(events[6].1["item"], *item);
        assert_eq!(events[4].1["text"], item["content"][0]["text"]);
        assert_eq!(events[5].1["part"], item["content"][0]);
        assert_eq!(events[2].1["delta"].as_str().unwrap().to_owned() + events[3].1["delta"].as_str().unwrap(),
                   item["content"][0]["text"]);
        assert!(events.iter().all(|(_, e)| e["output_index"] == 0));
        assert!(events[1..6].iter().all(|(_, e)| e["item_id"] == item["id"] && e["content_index"] == 0));
        let mut sync_reasoning = reasoning::Output::new("resp_1");
        sync_reasoning.text = "Check the compiler.".into();
        sync_reasoning.complete = true;
        let mut sync = json!({"output":&items[1..]});
        sync_reasoning.prepend(&mut sync);
        assert_eq!(response, sync);
        response_output_events(&items[1..], reasoning.offset(), true, |name, data| {
            assert_ne!(data["output_index"], 0);
            if name == "response.output_item.done" {
                let index = data["output_index"].as_u64().unwrap() as usize;
                assert_eq!(data["item"], items[index]);
            }
        });
        let mut history = items.clone();
        history.push(json!({"type":"function_call_output","call_id":"c2","output":"second"}));
        history.push(json!({"type":"function_call_output","call_id":"c1","output":"first"}));
        let tooling = Tooling::from_request_for_model(&json!({}), true, true).unwrap();
        let normalized = response_messages(&json!({"input":history}), &tooling).unwrap();
        assert_eq!(normalized.len(), 3);
        assert_eq!(normalized[0]["role"], "assistant");
        assert_eq!(normalized[0]["reasoning_content"], "Check the compiler.");
        assert_eq!(normalized[0]["content"], "Writing.");
        assert_eq!(normalized[0]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(normalized[1]["content"], "first");
        assert_eq!(normalized[2]["content"], "second");
        history.insert(4, json!({"type":"message","role":"assistant","content":"Checking."}));
        let with_afterword = response_messages(&json!({"input":history}), &tooling).unwrap();
        assert_eq!(with_afterword.len(), 3);
        assert_eq!(with_afterword[0]["content"], "Writing.\nChecking.");
        assert_eq!(with_afterword[0]["reasoning_content"], normalized[0]["reasoning_content"]);
    }

    #[test]
    fn responses_preserve_reasoning_at_output_limit_and_validate_selectors() {
        let mut reasoning = reasoning::Output::new("resp_1");
        let mut response = json!({"output":[{"type":"message","content":[{"type":"output_text","text":""}]}]});
        let unchanged = response.clone();
        reasoning.prepend(&mut response);
        assert_eq!(response, unchanged);
        let mut last = Value::Null;
        assert!(reasoning.delta("Partial", |_, _| true));
        assert!(reasoning.finish(false, |_, data| { last = data; true }));
        reasoning.prepend(&mut response);
        assert_eq!(response["output"].as_array().unwrap().len(), 1);
        let item = &response["output"][0];
        assert_eq!(item["status"], "incomplete");
        assert_eq!(*item, last["item"]);
        assert_eq!(reasoning::history_text(item).unwrap(), "Partial");
        let mut rich = item.clone();
        rich["encrypted_content"] = json!("opaque");
        assert_eq!(reasoning::history_text(&rich).unwrap(), "Partial");
        for bad in [
            json!({"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"remote"}),
            json!({"type":"reasoning","id":"rs_1","summary":[],"content":[{"type":"output_text","text":"visible"}]}),
        ] {
            assert!(reasoning::history_text(&bad).is_err());
        }
        let selectors = json!({"include":["reasoning.encrypted_content"],"reasoning":{"summary":"concise"}});
        assert!(request_fields(&selectors, Kind::Responses).is_ok());
        assert!(reasoning::check_selectors(&selectors).is_ok());
        assert!(reasoning::check_selectors(&json!({"include":[],"reasoning":{"summary":null}})).is_ok());
        assert!(reasoning::check_selectors(&json!({"include":null})).is_ok());
        assert!(reasoning::check_selectors(&json!({"include":["unknown"]})).is_err());
        assert!(reasoning::check_selectors(&json!({"reasoning":{"summary":true}})).is_err());
    }

    #[test]
    fn responses_replay_readable_summaries_when_full_reasoning_is_unavailable() {
        let summary = json!({"id":"rs_1","type":"reasoning","encrypted_content":"unreadable",
            "summary":[{"type":"summary_text","text":"Checked the error."},
                       {"type":"summary_text","text":"Use the write tool."}]});
        let body = json!({"input":[{"role":"user","content":"Fix the error."},summary,
            {"type":"function_call","name":"write","call_id":"call_1","arguments":"{}"},
            {"type":"function_call_output","call_id":"call_1","output":"Done."}]});
        let tooling = Tooling::from_request_for_model(&body, true, true).unwrap();
        let history = response_messages(&body, &tooling).unwrap();
        assert_eq!(history[1]["reasoning_content"], "Checked the error.\nUse the write tool.");
        assert_eq!(history[1]["tool_calls"][0]["id"], "call_1");
        assert_eq!(history[2]["content"], "Done.");

        let mut item = summary;
        item.as_object_mut().unwrap().remove("encrypted_content");
        assert_eq!(reasoning::history_text(&item).unwrap(), history[1]["reasoning_content"]);
        item["content"] = json!([{"type":"reasoning_text","text":"Full "},{"type":"reasoning_text","text":"thought."}]);
        assert_eq!(reasoning::history_text(&item).unwrap(), "Full thought.");
        item["content"] = json!([]);
        assert_eq!(reasoning::history_text(&item).unwrap(), history[1]["reasoning_content"]);
        for invalid in [json!(false), json!([{"type":"output_text","text":"wrong type"}])] {
            item["content"] = invalid;
            assert!(reasoning::history_text(&item).is_err());
        }
        item["content"] = json!([{"type":"reasoning_text","text":"Full thought."}]);
        item["summary"] = json!([{"type":"summary_text","text":7}]);
        assert!(reasoning::history_text(&item).is_err());
    }

    #[test]
    fn cancellation_guard_and_stream_drop_signal_the_worker() {
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let _guard = CancelOnDrop(cancel.clone());
        }
        assert!(cancel.load(Ordering::Relaxed));
        cancel.store(false, Ordering::Relaxed);
        let (_tx, rx) = mpsc::channel(1);
        drop(CancellableStream {
            inner: Box::pin(ReceiverStream::new(rx)),
            cancel: cancel.clone(),
        });
        assert!(cancel.load(Ordering::Relaxed));
    }
    #[test]
    fn interrupted_response_is_not_reported_as_completed() {
        let g = Generated {
            native_tool_calls: None,
            text: "".into(),
            token_ids: vec![],
            prompt_tokens: 1,
            cached_prompt_tokens: 0,
            cache_write_tokens: 0,
            completion_tokens: 0,
            reasoning_tokens: 0,
            finish_reason: "cancelled".into(),
            prefill_seconds: 0.,
            decode_seconds: 0.,
        };
        let response =
            response_envelope(&json!({}), &Generation::default(), None, "resp_1", "m", 0);
        let v = result_value(&g, Kind::Responses, "resp_1", "m", 0, &response);
        assert_eq!(v["status"], "cancelled");
        assert_eq!(v["output"][0]["status"], "incomplete");
    }
    #[test]
    fn complete_tool_output_uses_openai_shapes_and_truncation_is_rejected() {
        let body = json!({"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"required"});
        let tooling = Tooling::from_request(&body, false).unwrap();
        let mut generated = Generated {
            native_tool_calls: None,
            text: r#"{"name":"weather","parameters":{"city":"Sacramento"}}"#.into(),
            token_ids: vec![],
            prompt_tokens: 5,
            cached_prompt_tokens: 0,
            cache_write_tokens: 0,
            completion_tokens: 9,
            reasoning_tokens: 0,
            finish_reason: "stop".into(),
            prefill_seconds: 0.,
            decode_seconds: 0.,
        };
        let call = parsed_turn(&generated, Some(&tooling)).unwrap().unwrap();
        let chat = call_result(
            &generated,
            Kind::Chat,
            "chatcmpl_1",
            "tiny",
            0,
            Some(&tooling),
            Some(&call),
            &Value::Null,
        );
        assert_eq!(chat["choices"][0]["finish_reason"], "tool_calls");
        assert!(chat["choices"][0]["message"]["content"].is_null());
        assert_eq!(
            chat["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
            r#"{"city":"Sacramento"}"#
        );
        let response = response_envelope(
            &body,
            &Generation::default(),
            Some(&tooling),
            "resp_1",
            "tiny",
            0,
        );
        let responses = call_result(
            &generated,
            Kind::Responses,
            "resp_1",
            "tiny",
            0,
            Some(&tooling),
            Some(&call),
            &response,
        );
        assert_eq!(responses["output"][0]["type"], "function_call");
        assert!(responses["output"][0]["call_id"].is_string());
        generated.finish_reason = "length".into();
        assert!(parsed_turn(&generated, Some(&tooling)).is_err());
        generated.text.clear();
        generated.reasoning_tokens = generated.completion_tokens;
        assert!(parsed_turn(&generated, Some(&tooling)).unwrap().is_none());
        generated.finish_reason = "stop".into();
        assert!(parsed_turn(&generated, Some(&tooling)).is_err());
    }

    #[test]
    fn glm_agent_batch_keeps_call_identity_in_chat_responses_streams_and_history() {
        let body = json!({"parallel_tool_calls":true, "tools":[{"type":"function","name":"spawn_subagent",
            "parameters":{"type":"object","properties":{"prompt":{"type":"string"}},"required":["prompt"]}}]});
        let tools = Tooling::from_request_for_model(&body, true, true).unwrap();
        let mut generated = Generated {
            native_tool_calls: None,
            text: concat!("Starting two agents.",
                "<tool_call>spawn_subagent<arg_key>prompt</arg_key><arg_value>C</arg_value></tool_call>",
                "<tool_call>spawn_subagent<arg_key>prompt</arg_key><arg_value>Rust</arg_value></tool_call>").into(),
            token_ids: vec![], prompt_tokens: 12, cached_prompt_tokens: 0, cache_write_tokens: 0,
            completion_tokens: 9, reasoning_tokens: 0, finish_reason: "stop".into(), prefill_seconds: 0., decode_seconds: 0.,
        };
        let turn = parsed_turn(&generated, Some(&tools)).unwrap().unwrap();
        let chat = call_result(&generated, Kind::Chat, "chat_1", "glm", 0, Some(&tools), Some(&turn), &Value::Null);
        assert_eq!(chat["choices"][0]["finish_reason"], "tool_calls");
        let message = &chat["choices"][0]["message"];
        let deltas = chat_call_deltas(message, 0);
        assert_eq!(message["content"], "Starting two agents.");
        assert_eq!(deltas.len(), 2);
        let calls = message["tool_calls"].as_array().unwrap();
        assert_ne!(calls[0]["id"], calls[1]["id"]);
        for (index, language) in ["C", "Rust"].iter().enumerate() {
            assert_eq!(deltas[index]["tool_calls"].as_array().unwrap().len(), 1);
            let call = &deltas[index]["tool_calls"][0];
            assert_eq!(call["id"], calls[index]["id"]);
            assert_eq!(call["index"], index);
            assert_eq!(call["function"]["name"], "spawn_subagent");
            assert_eq!(serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap(),
                       json!({"prompt":language}));
        }
        let chat_history = json!({"messages":[{"role":"user","content":"start"},message,
            {"role":"tool","tool_call_id":calls[1]["id"],"content":"rust-id"},
            {"role":"tool","tool_call_id":calls[0]["id"],"content":"c-id"}]});
        let normalized = chat_messages(&chat_history, &tools).unwrap();
        assert_eq!(normalized[1]["tool_calls"][1]["function"]["arguments"]["prompt"], "Rust");

        let envelope = response_envelope(&body, &Generation::default(), Some(&tools), "resp_1", "glm", 0);
        let completed = call_result(&generated, Kind::Responses, "resp_1", "glm", 0,
                                    Some(&tools), Some(&turn), &envelope);
        assert_eq!(completed["parallel_tool_calls"], true);
        let output = completed["output"].as_array().unwrap();
        assert_eq!(output.len(), 3);
        assert_ne!(output[1]["id"], output[2]["id"]);
        assert_ne!(output[1]["call_id"], output[2]["call_id"]);
        assert_eq!(output[0]["content"][0]["text"], message["content"]);
        let mut events = Vec::new();
        response_output_events(output, 0, true, |name, event| {
            assert_eq!(event["type"], name);
            events.push(event);
        });
        for (index, item) in output.iter().enumerate() {
            let stream: Vec<_> = events.iter().filter(|e| e["output_index"] == index).collect();
            assert_eq!(stream[0]["type"], "response.output_item.added");
            assert_eq!(stream[0]["item"]["id"], item["id"]);
            assert_eq!(stream.last().unwrap()["type"], "response.output_item.done");
            assert_eq!(stream.last().unwrap()["item"], *item);
            for event in &stream[1..stream.len()-1] {
                assert_eq!(event["item_id"], item["id"]);
            }
            if item["type"] == "function_call" {
                assert_eq!(stream.len(), 4);
                assert_eq!(stream[0]["item"]["call_id"], item["call_id"]);
                assert_eq!(stream[0]["item"]["arguments"], "");
                assert_eq!(stream[1]["type"], "response.function_call_arguments.delta");
                assert_eq!(stream[1]["delta"], item["arguments"]);
                assert_eq!(stream[2]["type"], "response.function_call_arguments.done");
                assert_eq!(stream[2]["arguments"], item["arguments"]);
                assert_eq!(stream[2]["name"], item["name"]);
            } else {
                assert_eq!(stream.len(), 6);
                assert_eq!(stream[2]["type"], "response.output_text.delta");
                assert_eq!(stream[2]["delta"], "Starting two agents.");
            }
        }
        let mut history = output.clone();
        history.push(json!({"type":"function_call_output","call_id":output[2]["call_id"],"output":"rust-id"}));
        history.push(json!({"type":"function_call_output","call_id":output[1]["call_id"],"status":"completed",
                            "output":[{"type":"input_text","text":"c-id"}]}));
        let normalized = response_messages(&json!({"input":history}), &tools).unwrap();
        assert_eq!(normalized.len(), 3);
        assert_eq!(normalized[0]["content"], "Starting two agents.");
        assert_eq!(normalized[0]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(normalized[1]["tool_call_id"], output[1]["call_id"]);
        assert_eq!(normalized[1]["content"], "c-id");
        assert_eq!(normalized[2]["tool_call_id"], output[2]["call_id"]);
        assert_eq!(normalized[2]["content"], "rust-id");
        let prose = history.remove(0);
        history.insert(2, prose);
        assert_eq!(response_messages(&json!({"input":history}), &tools).unwrap(), normalized);
        generated.finish_reason = "length".into();
        assert!(parsed_turn(&generated, Some(&tools)).is_err());
        generated.finish_reason = "stop".into();
        generated.text.push_str("<tool_call>unknown</tool_call>");
        assert!(parsed_turn(&generated, Some(&tools)).is_err());
    }
    #[test]
    fn captured_glm_fizzbuzz_writes_round_trip_through_chat_and_responses() {
        let raw = include_str!("../tests/fixtures/glm-grok-three-writes.txt");
        let sources: Vec<_> = raw.split("<arg_key>content</arg_key><arg_value>").skip(1)
            .map(|span| span.split_once("</arg_value>").unwrap().0).collect();
        let files = ["fizzbuzz.c", "fizzbuzz.cpp", "fizzbuzz.rs"];
        assert_eq!(sources.len(), files.len());
        let generated = Generated {
            native_tool_calls: None,
            text: raw.into(), token_ids: vec![], prompt_tokens: 11155, cached_prompt_tokens: 0,
            cache_write_tokens: 11155, completion_tokens: 785, reasoning_tokens: 0,
            finish_reason: "stop".into(), prefill_seconds: 0., decode_seconds: 0.,
        };
        let original: Vec<Value> = serde_json::from_str(include_str!("../tests/fixtures/grok-24-tool-definitions.json")).unwrap();
        for kind in [Kind::Chat, Kind::Responses] {
            let responses = matches!(kind, Kind::Responses);
            let declarations: Vec<_> = original.iter().map(|tool| {
                if !responses { return tool.clone(); }
                let mut flat = tool["function"].clone();
                flat["type"] = json!("function");
                flat
            }).collect();
            let body = json!({"tools":declarations});
            let tools = Tooling::from_request_for_model(&body, responses, true).unwrap();
            let turn = parsed_turn(&generated, Some(&tools)).unwrap().unwrap();
            let envelope = response_envelope(&body, &Generation::default(), Some(&tools), "resp_1", "glm", 0);
            let reply = call_result(&generated, kind, "reply_1", "glm", 0, Some(&tools), Some(&turn), &envelope);
            let mut history = vec![json!({"role":"user","content":"Write FizzBuzz in C, C++ and Rust."})];
            let ids: Vec<_> = if responses {
                let items = reply["output"].as_array().unwrap();
                history.extend(items.iter().cloned());
                items.iter().filter(|i| i["type"] == "function_call").map(|i| &i["call_id"]).collect()
            } else {
                assert_eq!(reply["choices"][0]["finish_reason"], "tool_calls");
                let message = &reply["choices"][0]["message"];
                history.push(message.clone());
                message["tool_calls"].as_array().unwrap().iter().map(|c| &c["id"]).collect()
            };
            assert_eq!(ids.len(), files.len());
            for (id, file) in ids.iter().zip(files).rev() {
                history.push(if responses { json!({"type":"function_call_output","call_id":id,"output":file}) }
                             else { json!({"role":"tool","tool_call_id":id,"content":file}) });
            }
            let messages = if responses { response_messages(&json!({"input":history}), &tools) }
                           else { chat_messages(&json!({"messages":history}), &tools) }.unwrap();
            assert_eq!(messages.len(), 5);
            assert_eq!(messages[1]["content"], raw.split_once("<tool_call>").unwrap().0);
            for (index, file) in files.iter().enumerate() {
                let call = &messages[1]["tool_calls"][index]["function"];
                assert_eq!(call["name"], "write");
                assert_eq!(call["arguments"], json!({"file_path":format!("/tmp/grok3-8jz5umqa/work/{file}"),"content":sources[index]}));
                assert_eq!(&messages[index+2]["tool_call_id"], ids[index]);
                assert_eq!(messages[index+2]["content"].as_str(), Some(*file));
            }
        }
    }

    fn tiny_runtime() -> Arc<Runtime> {
        use crate::gguf::Value as Meta;
        fn string(b: &mut Vec<u8>, s: &str) {
            b.extend((s.len() as u64).to_le_bytes());
            b.extend(s.as_bytes());
        }
        fn value(b: &mut Vec<u8>, v: &Meta) {
            match v {
                Meta::String(s) => string(b, s),
                Meta::Unsigned(n) => b.extend(n.to_le_bytes()),
                Meta::Array(a) => {
                    let ty: u32 = match a.first() {
                        Some(Meta::String(_)) => 8,
                        _ => 10,
                    };
                    b.extend(ty.to_le_bytes());
                    b.extend((a.len() as u64).to_le_bytes());
                    for x in a {
                        value(b, x);
                    }
                }
                _ => unreachable!(),
            }
        }
        let mut extra = 0;
        let mut tokens = Vec::new();
        for byte in 0u32..=255 {
            let c = if (33..=126).contains(&byte)
                || (161..=172).contains(&byte)
                || (174..=255).contains(&byte)
            {
                byte
            } else {
                let c = 256 + extra;
                extra += 1;
                c
            };
            tokens.push(Meta::String(char::from_u32(c).unwrap().to_string()));
        }
        tokens.extend([
            Meta::String("<|begin_of_text|>".into()),
            Meta::String("<|eot_id|>".into()),
        ]);
        let mut types = vec![Meta::Unsigned(1); 256];
        types.extend([Meta::Unsigned(3), Meta::Unsigned(3)]);
        let mut metadata = vec![
            ("general.architecture", Meta::String("llama".into())),
            ("tokenizer.ggml.model", Meta::String("gpt2".into())),
            ("tokenizer.ggml.pre", Meta::String("llama-bpe".into())),
            ("tokenizer.ggml.tokens", Meta::Array(tokens)),
            ("tokenizer.ggml.token_type", Meta::Array(types)),
            ("tokenizer.ggml.merges", Meta::Array(vec![])),
            ("tokenizer.ggml.bos_token_id", Meta::Unsigned(256)),
            ("tokenizer.ggml.eos_token_id", Meta::Unsigned(257)),
            (
                "tokenizer.chat_template",
                Meta::String(
                    "{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}".into(),
                ),
            ),
        ];
        for (name, n) in [
            ("llama.block_count", 1),
            ("llama.embedding_length", 2),
            ("llama.feed_forward_length", 2),
            ("llama.attention.head_count", 1),
            ("llama.attention.head_count_kv", 1),
            ("llama.context_length", 32),
            ("llama.vocab_size", 258),
        ] {
            metadata.push((name, Meta::Unsigned(n)));
        }
        let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = vec![
            ("token_embd.weight".into(), vec![2, 258], vec![0.; 516]),
            ("output_norm.weight".into(), vec![2], vec![1.; 2]),
        ];
        for name in ["attn_norm", "ffn_norm"] {
            tensors.push((format!("blk.0.{name}.weight"), vec![2], vec![1.; 2]));
        }
        for name in [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "ffn_gate",
            "ffn_up",
            "ffn_down",
        ] {
            tensors.push((format!("blk.0.{name}.weight"), vec![2, 2], vec![0.; 4]));
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend((tensors.len() as u64).to_le_bytes());
        bytes.extend((metadata.len() as u64).to_le_bytes());
        for (key, v) in metadata {
            string(&mut bytes, key);
            bytes.extend(
                match &v {
                    Meta::String(_) => 8u32,
                    Meta::Array(_) => 9,
                    _ => 10,
                }
                .to_le_bytes(),
            );
            value(&mut bytes, &v);
        }
        let mut payload = Vec::new();
        for (name, dims, values) in tensors {
            while payload.len() % 32 != 0 {
                payload.push(0);
            }
            string(&mut bytes, &name);
            bytes.extend((dims.len() as u32).to_le_bytes());
            for d in dims {
                bytes.extend(d.to_le_bytes());
            }
            bytes.extend(0u32.to_le_bytes());
            bytes.extend((payload.len() as u64).to_le_bytes());
            for v in values {
                payload.extend(v.to_le_bytes());
            }
        }
        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        bytes.extend(payload);
        let path = std::env::temp_dir().join(format!("tuleelk-api-{}.gguf", Uuid::new_v4()));
        std::fs::write(&path, bytes).unwrap();
        let runtime = Runtime::load(&path, 32, "tiny".into()).unwrap();
        std::fs::remove_file(path).unwrap();
        Arc::new(runtime)
    }
    async fn http(port: u16, method: &str, path: &str, key: bool, body: &str) -> (u16, String) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut tcp = tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .unwrap();
        let auth = if key {
            "Authorization: Bearer secret\r\n"
        } else {
            ""
        };
        let request=format!("{method} {path} HTTP/1.0\r\nHost: localhost\r\nConnection: close\r\nContent-Type: application/json\r\n{auth}Content-Length: {}\r\n\r\n{body}",body.len());
        tcp.write_all(request.as_bytes()).await.unwrap();
        let mut result = Vec::new();
        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            tcp.read_to_end(&mut result),
        )
        .await
        .unwrap()
        .unwrap();
        let result = String::from_utf8(result).unwrap();
        let (headers, body) = result.split_once("\r\n\r\n").unwrap();
        let status = headers.split_whitespace().nth(1).unwrap().parse().unwrap();
        (status, body.into())
    }
    #[test]
    fn sampling_requests_accept_min_p_and_validate_its_bounds() {
        let runtime = tiny_runtime();
        assert_eq!(runtime.generation_defaults().min_p, 0.0);
        for kind in [Kind::Completion, Kind::Chat, Kind::Responses] {
            let body = json!({"model":"tiny","min_p":0.25,"top_k":0});
            request_fields(&body, kind).unwrap();
            let settings = check_request(&body, &runtime).unwrap();
            assert_eq!((settings.min_p, settings.top_k), (0.25, 0));
        }
        for invalid in [json!(-0.1), json!(1.01), json!("0.1"), Value::Null] {
            assert!(check_request(&json!({"model":"tiny","min_p":invalid}), &runtime).is_err());
        }
        let mut runtime = Arc::try_unwrap(runtime).ok().unwrap();
        assert!(runtime.set_sampling_profile(SamplingProfile::Ollama).is_err());
    }

    #[test]
    fn completion_token_ids_preserve_controls_and_require_one_valid_sequence() {
        let runtime = tiny_runtime();
        assert_eq!(token_ids(&[json!(256),json!(17)], &runtime.tokenizer).unwrap(), [256,17]);
        for value in [json!(-1), json!(0.5), json!(u64::MAX), json!(runtime.tokenizer.vocab_size()), json!([17])] {
            assert!(token_ids(&[value], &runtime.tokenizer).is_err());
        }
    }

    #[tokio::test]
    async fn authenticated_http_validation_and_stream_lifecycle() {
        let runtime = tiny_runtime();
        assert_eq!(
            check_request(&json!({"model":"tiny"}), &runtime)
                .unwrap()
                .max_tokens,
            0
        );
        for field in ["max_tokens", "max_completion_tokens", "max_output_tokens"] {
            for value in [Value::Null, json!(-1), json!(23), json!(0), json!(-2), json!(1.5)] {
                let mut body = json!({"model":"tiny"});
                body[field] = value.clone();
                let result = check_request(&body, &runtime);
                if value.is_null() || value == json!(-1) {
                    assert_eq!(result.unwrap().requested_output_limit(), None);
                } else if value == json!(23) {
                    assert_eq!(result.unwrap().requested_output_limit(), Some(23));
                } else {
                    assert!(result.is_err(), "accepted {field}={value}");
                }
            }
        }
        assert_eq!(
            embedding_inputs(&json!([1, 2, 3]), &runtime).unwrap(),
            [vec![1, 2, 3]]
        );
        assert_eq!(
            embedding_inputs(&json!([[1], [2, 3]]), &runtime).unwrap(),
            [vec![1], vec![2, 3]]
        );
        assert!(embedding_inputs(&json!([258]), &runtime).is_err());
        assert!(embedding_inputs(&json!([1, -1]), &runtime).is_err());
        assert!(embedding_inputs(&json!([[1], "mixed"]), &runtime).is_err());
        assert!(reject_control_markup(&[json!({"content":"<|eot_id|>"})], &runtime).is_err());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            axum::serve(listener, router(runtime, Some("secret".into())))
                .await
                .unwrap();
        });
        for (method, path, body, authenticated, expected) in [
            ("POST", "/v1/chat/completions", "{", false, 401),
            ("POST", "/v1/chat/completions", "{", true, 400),
            ("GET", "/v1/completions", "", false, 401),
            ("GET", "/v1/completions", "", true, 405),
            ("GET", "/v1/unknown", "", false, 401),
            ("GET", "/v1/unknown", "", true, 501),
            ("POST", "/v1/completions", r#"{"prompt":"a"}"#, true, 400),
            (
                "POST",
                "/v1/embeddings",
                r#"{"model":"tiny","input":"a","encoding_format":7}"#,
                true,
                400,
            ),
            (
                "POST",
                "/v1/chat/completions",
                r#"{"model":"tiny","messages":[{"role":"user","content":"a","tool_calls":[]}]}"#,
                true,
                400,
            ),
        ] {
            let (status, response) = http(port, method, path, authenticated, body).await;
            assert_eq!(status, expected, "{response}");
            let v: Value = serde_json::from_str(&response).unwrap();
            assert!(v["error"]["message"].is_string());
        }
        for stream in [false, true] {
            for schema in [
                json!({"type":"string","format":"not-a-supported-format"}),
                json!({"$ref":"https://example.invalid/schema.json"}),
                json!({"type":"string","typoMinLength":5}),
            ] {
                let body = json!({"model":"tiny","messages":[{"role":"user","content":"a"}],"max_tokens":2,"stream":stream,
                    "response_format":{"type":"json_schema","json_schema":{"name":"invalid","schema":schema}}});
                let (status, response) = http(
                    port,
                    "POST",
                    "/v1/chat/completions",
                    true,
                    &body.to_string(),
                )
                .await;
                assert_eq!(status, 400, "{response}");
                let error: Value = serde_json::from_str(&response).unwrap();
                assert_eq!(error["error"]["type"], "invalid_request_error");
                assert!(!response.contains("data:"));
            }
        }
        let (status, body) =
            http(port, "POST", "/tokenize", true, r#"{"content":"hello β"}"#).await;
        assert_eq!(status, 200, "{body}");
        let tokens: Value = serde_json::from_str(&body).unwrap();
        let (status, body) = http(port, "POST", "/detokenize", true, &tokens.to_string()).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["content"],
            "hello β"
        );
        let (status, body) = http(
            port,
            "POST",
            "/apply-template",
            true,
            r#"{"model":"tiny","messages":[{"role":"user","content":"abc"}],"max_tokens":2}"#,
        )
        .await;
        assert_eq!(status, 200, "{body}");
        let rendered: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(rendered["context_length"], 32);
        assert_eq!(rendered["prompt_tokens"], 4);
        assert_eq!(rendered["max_output_tokens"], 2);
        assert_eq!(rendered["tools_enabled"], false);
        let request = json!({"model":"tiny","messages":[{"role":"user","content":"a"}],"max_tokens":2,
            "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","not":{"required":["forbidden"]}}}}],"tool_choice":"required"});
        let (status, body) =
            http(port, "POST", "/apply-template", true, &request.to_string()).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["constraint_mode"],
            "tool_envelope_and_argument_validation"
        );
        let (status,body)=http(port,"POST","/v1/chat/completions",true,r#"{"model":"tiny","messages":[{"role":"user","content":"a"}],"max_tokens":2,"temperature":0,"stream":true,"stream_options":{"include_usage":true}}"#).await;
        assert_eq!(status, 200, "{body}");
        assert!(body.contains("[DONE]"));
        assert!(body.contains("\"role\":\"assistant\""));
        assert!(body.contains("\"finish_reason\":\"length\""));
        assert!(body.contains("\"completion_tokens\":2"));
        let (status,body)=http(port,"POST","/v1/responses",true,r#"{"model":"tiny","input":"a","max_output_tokens":2,"temperature":0,"stream":true,"store":true}"#).await;
        assert_eq!(status, 200, "{body}");
        let mut sequences = Vec::new();
        let mut id = None;
        for line in body.lines().filter_map(|l| l.strip_prefix("data: ")) {
            let v: Value = serde_json::from_str(line).unwrap();
            sequences.push(v["sequence_number"].as_u64().unwrap());
            if v["type"] == "response.incomplete" {
                id = v["response"]["id"].as_str().map(String::from);
                assert_eq!(v["response"]["output"][0]["status"], "incomplete");
            }
        }
        assert!(body.contains("event: response.created"));
        assert!(body.contains("event: response.in_progress"));
        assert_eq!(sequences, (0..sequences.len() as u64).collect::<Vec<_>>());
        let id = id.expect("terminal incomplete response");
        let (status, body) = http(port, "GET", &format!("/v1/responses/{id}"), true, "").await;
        assert_eq!(status, 200);
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["status"],
            "incomplete"
        );
        let (status, _) = http(port, "DELETE", &format!("/v1/responses/{id}"), true, "").await;
        assert_eq!(status, 200);
        let (status, _) = http(port, "GET", &format!("/v1/responses/{id}"), true, "").await;
        assert_eq!(status, 404);
        let (status, body) = http(port, "GET", "/capabilities", true, "").await;
        assert_eq!(status, 200);
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["execution"],
            "native-rust-cpu"
        );
        let capabilities: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(capabilities["context"]["configured_tokens"], 32);
        assert_eq!(capabilities["context"]["model_max_tokens"], 32);
        assert_eq!(capabilities["limits"]["max_tool_calls_per_turn"], 1);
        assert_eq!(capabilities["features"]["parallel_tool_calls"], false);
        let required = json!({"model":"tiny","messages":[{"role":"user","content":"a"}],"temperature":0,"max_tokens":2,"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{}}}}],"tool_choice":"required"});
        let (status, body) = http(
            port,
            "POST",
            "/v1/chat/completions",
            true,
            &required.to_string(),
        )
        .await;
        assert_eq!(status, 502, "{body}");
        assert_eq!(
            serde_json::from_str::<Value>(&body).unwrap()["error"]["type"],
            "model_output_error"
        );
        let mut streamed = required;
        streamed["stream"] = json!(true);
        let (status, body) = http(
            port,
            "POST",
            "/v1/chat/completions",
            true,
            &streamed.to_string(),
        )
        .await;
        assert_eq!(status, 200);
        assert!(body.contains("event: error"));
        assert!(!body.contains("\"tool_calls\""));
        server.abort();
    }
}
