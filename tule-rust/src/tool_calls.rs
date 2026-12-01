//! Tool-call parsing and history normalization for Llama and GLM.
//! No tool is executed here; malformed/truncated model output is never repaired.
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};

/// Explicit keyword inventory shared with the native decoder's schema gate.
/// `format` and `default` are annotations: validation never coerces arguments,
/// inserts defaults, or fetches referenced documents.
pub const TOOL_SCHEMA_KEYWORDS: &[&str] = &[
    "type",
    "const",
    "default",
    "enum",
    "properties",
    "patternProperties",
    "$defs",
    "definitions",
    "required",
    "additionalProperties",
    "items",
    "allOf",
    "anyOf",
    "oneOf",
    "not",
    "prefixItems",
    "minLength",
    "maxLength",
    "minItems",
    "maxItems",
    "minProperties",
    "maxProperties",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "pattern",
    "format",
    "title",
    "description",
    "$comment",
    "deprecated",
    "readOnly",
    "writeOnly",
    "examples",
    "$ref",
    "$schema",
];

#[derive(Clone, Debug, PartialEq)]
pub enum Choice {
    Auto,
    None,
    Required,
    Named(String),
}
#[derive(Clone, Debug)]
pub struct Tooling {
    pub definitions: Vec<Value>,
    pub choice: Choice,
    pub legacy: bool,
    // Build once per declaration, then reuse for generated and historical calls.
    validators: HashMap<String, jsonschema::Validator>,
    glm_xml: bool,
    pub(crate) inkling: bool,
    pub(crate) qwen_thinking: bool,
    qwen_json: bool,
    pub(crate) direct_qwen_tool: bool,
    parallel_requested: Option<bool>,
}
#[derive(Clone, Debug)]
pub struct Call {
    pub name: String,
    pub arguments: Value,
    pub content: Option<String>,
}
#[derive(Clone, Debug)]
pub struct ToolTurn {
    pub calls: Vec<Call>,
    pub content: Option<String>,
}
type Result<T> = std::result::Result<T, String>;

const GLM_CALL_TAGS: &[&str] = &["<tool_call", "</tool_call"];
const GLM_ARGUMENT_TAGS: &[&str] = &["<arg_key", "</arg_key", "<arg_value", "</arg_value"];
const PYTHON_TAG: &str = "<|python_tag|>";

// Yield just the text prefix shared by every valid interpretation of an auto
// turn. The existing full-turn parser remains the authority for callable data.
pub(crate) struct ToolProse {
    pending: String,
    state: PrefixState,
    glm: bool,
    framed_text: bool,
    pub sent: usize,
}

#[derive(PartialEq)]
enum PrefixState {
    Start,
    Prose,
    PaddedProse,
    Held,
}

impl ToolProse {
    pub fn new(tools: &Tooling) -> Self {
        let state = if tools.choice == Choice::Auto {
            PrefixState::Start
        } else {
            PrefixState::Held
        };
        Self {
            pending: String::new(),
            state,
            glm: tools.glm_xml,
            framed_text: (tools.inkling || tools.qwen_json) && tools.choice == Choice::Auto,
            sent: 0,
        }
    }

    pub fn push(&mut self, piece: &str, emit: impl FnOnce(&str) -> bool) -> bool {
        if self.framed_text {
            self.sent += piece.len();
            return emit(piece);
        }
        if self.state == PrefixState::Held {
            return true;
        }
        let previous_len = self.pending.len();
        self.pending.push_str(piece);
        if self.state == PrefixState::Start {
            let first = self.pending.trim_start();
            if first.is_empty() {
                return true;
            }
            if first.starts_with(['{', '[', '"']) || first.starts_with(PYTHON_TAG) {
                self.state = PrefixState::Held;
                self.pending.clear();
                return true;
            }
            if PYTHON_TAG.starts_with(first) {
                return true;
            }
            self.state = if self.glm && first.len() != self.pending.len() {
                PrefixState::PaddedProse
            } else {
                PrefixState::Prose
            };
        }
        if self.state == PrefixState::PaddedProse {
            // A text-only answer retains its leading whitespace. GLM strips it
            // from mixed prose/tool turns. An actual opener resolves the ambiguity.
            const OPEN: &[u8] = b"<tool_call>";
            let from = previous_len.saturating_sub(OPEN.len() - 1);
            let Some(at) = self.pending.as_bytes()[from..]
                .windows(OPEN.len())
                .position(|w| w == OPEN)
            else {
                return true;
            };
            let prose = self.pending[..from + at].trim();
            self.state = PrefixState::Held;
            if !contains_glm_tag(prose, GLM_CALL_TAGS)
                && !contains_glm_tag(prose, GLM_ARGUMENT_TAGS)
            {
                self.sent = prose.len();
                if !prose.is_empty() && !emit(prose) {
                    return false;
                }
            }
            self.pending.clear();
            return true;
        }
        let mut end = self.pending.len();
        if self.glm {
            for (at, _) in self.pending.match_indices('<') {
                let tail = &self.pending[at..];
                let mut tags = GLM_CALL_TAGS.iter().chain(GLM_ARGUMENT_TAGS);
                if tags.any(|&tag| {
                    tail.strip_prefix(tag)
                        .and_then(|rest| rest.chars().next())
                        .is_some_and(|c| matches!(c, '>' | '/') || c.is_whitespace())
                }) {
                    self.state = PrefixState::Held;
                    end = at;
                    break;
                }
                if GLM_CALL_TAGS
                    .iter()
                    .chain(GLM_ARGUMENT_TAGS)
                    .any(|tag| tag.starts_with(tail))
                {
                    end = at;
                    break;
                }
            }
        }
        let prefix = self.pending[..end].trim_end();
        let count = prefix.len();
        if count != 0 {
            if !emit(prefix) {
                return false;
            }
            self.sent += count;
        }
        if self.state == PrefixState::Held {
            self.pending.clear();
        } else {
            self.pending.drain(..count);
        }
        true
    }
}

/// For clients opting into per-call delivery, validate each complete GLM XML
/// function before publishing it. A later sibling can still fail the turn.
pub(crate) struct GlmCallStream {
    buffer: String,
    searched: usize,
    in_call: bool,
    started: bool,
    deferred: bool,
    pub sent: usize,
}

impl GlmCallStream {
    pub fn new(tools: &Tooling) -> Option<Self> {
        (tools.glm_xml && tools.enabled() && tools.choice == Choice::Auto && tools.parallel_enabled()).then_some(
            Self {
                buffer: String::new(),
                searched: 0,
                in_call: false,
                started: false,
                deferred: false,
                sent: 0,
            },
        )
    }

    pub fn push(
        &mut self,
        piece: &str,
        tools: &Tooling,
        mut emit: impl FnMut(usize, &Call) -> bool,
    ) -> bool {
        if self.deferred {
            return true;
        }
        self.buffer.push_str(piece);
        if !self.started {
            let first = self.buffer.trim_start();
            if first.is_empty() || PYTHON_TAG.starts_with(first) {
                return true;
            }
            // A marker quoted inside ordinary JSON or tagged JSON is never
            // an actionable XML call. The final parser handles those dialects.
            if first.starts_with(['{', '[', '"']) || first.starts_with(PYTHON_TAG) {
                self.defer();
                return true;
            }
            self.started = true;
        }
        loop {
            let delimiter = if self.in_call {
                "</tool_call>"
            } else {
                "<tool_call>"
            };
            let bytes = self.buffer.as_bytes();
            let Some(offset) = bytes[self.searched..]
                .windows(delimiter.len())
                .position(|w| w == delimiter.as_bytes())
            else {
                self.searched = bytes.len().saturating_sub(delimiter.len() - 1);
                return true;
            };
            let end = self.searched + offset;
            let span = &self.buffer[..end];
            if self.in_call {
                if span.contains("<tool_call>") {
                    self.defer();
                    return true;
                }
                match tools.parse_glm_call(span) {
                    Ok(call) => {
                        if !emit(self.sent, &call) {
                            return false;
                        }
                        self.sent += 1;
                    }
                    Err(_) => {
                        self.defer();
                        return true;
                    }
                }
            } else if contains_glm_tag(span, GLM_CALL_TAGS)
                || contains_glm_tag(span, GLM_ARGUMENT_TAGS)
            {
                self.defer();
                return true;
            }
            self.buffer.drain(..end + delimiter.len());
            self.searched = 0;
            self.in_call = !self.in_call;
        }
    }

    fn defer(&mut self) {
        self.deferred = true;
        self.buffer.clear();
    }
}

fn contains_glm_tag(text: &str, tags: &[&str]) -> bool {
    tags.iter().any(|&tag| {
        text.match_indices(tag).any(|(offset, _)| {
            text[offset + tag.len()..].chars().next()
                .is_none_or(|c| matches!(c, '>' | '/') || c.is_whitespace())
        })
    })
}

// A failed JSON parse can still leave a complete-looking XML example inside
// a quoted argument. Only an unquoted opener can start a separate GLM call.
fn quoted_json_opener(text: &str) -> bool {
    if !text.starts_with(['{', '[', '"']) {
        return false;
    }
    let Some((prefix, _)) = text.split_once("<tool_call>") else {
        return false;
    };
    let mut quoted = false;
    let mut bytes = prefix.bytes();
    while let Some(byte) = bytes.next() {
        match byte {
            b'"' => quoted = !quoted,
            b'\\' if quoted => {
                bytes.next();
            }
            _ => {}
        }
    }
    quoted
}
// serde_json::Value normally keeps the last duplicate key. Tool arguments must
// not be silently rewritten that way, including keys in nested objects.
pub(crate) fn strict_json(text: &str) -> Result<Value> {
    use serde::de::{Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};
    struct Strict(Value);
    struct V;
    impl<'de> Deserialize<'de> for Strict {
        fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
            d.deserialize_any(V)
        }
    }
    impl<'de> Visitor<'de> for V {
        type Value = Strict;
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            write!(f, "JSON without duplicate object keys")
        }
        fn visit_bool<E: Error>(self, v: bool) -> std::result::Result<Strict, E> {
            Ok(Strict(Value::Bool(v)))
        }
        fn visit_i64<E: Error>(self, v: i64) -> std::result::Result<Strict, E> {
            Ok(Strict(json!(v)))
        }
        fn visit_u64<E: Error>(self, v: u64) -> std::result::Result<Strict, E> {
            Ok(Strict(json!(v)))
        }
        fn visit_f64<E: Error>(self, v: f64) -> std::result::Result<Strict, E> {
            Ok(Strict(json!(v)))
        }
        fn visit_str<E: Error>(self, v: &str) -> std::result::Result<Strict, E> {
            Ok(Strict(json!(v)))
        }
        fn visit_unit<E: Error>(self) -> std::result::Result<Strict, E> {
            Ok(Strict(Value::Null))
        }
        fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> std::result::Result<Strict, A::Error> {
            let mut v = Vec::new();
            while let Some(Strict(x)) = a.next_element()? {
                v.push(x);
            }
            Ok(Strict(Value::Array(v)))
        }
        fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> std::result::Result<Strict, A::Error> {
            let mut v = serde_json::Map::new();
            while let Some((k, Strict(x))) = a.next_entry::<String, Strict>()? {
                if v.insert(k, x).is_some() {
                    return Err(A::Error::custom("duplicate JSON object key"));
                }
            }
            Ok(Strict(Value::Object(v)))
        }
    }
    let mut d = serde_json::Deserializer::from_str(text);
    let Strict(value) = Strict::deserialize(&mut d).map_err(|e| e.to_string())?;
    d.end().map_err(|e| e.to_string())?;
    Ok(value)
}
fn fields(v: &Value, allowed: &[&str], what: &str) -> Result<()> {
    let o = v
        .as_object()
        .ok_or_else(|| format!("{what} must be an object"))?;
    for key in o.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("Unsupported {what} field: {key}"));
        }
    }
    Ok(())
}
fn name(v: &Value) -> Result<String> {
    let s = v
        .as_str()
        .filter(|s| {
            !s.is_empty()
                && s.len() <= 64
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        })
        .ok_or("function name must contain 1-64 ASCII letters, digits, underscores or hyphens")?;
    Ok(s.into())
}
fn schema(s: &Value) -> Result<jsonschema::Validator> {
    // Use the same explicit assertion/annotation subset in auto and constrained
    // modes. jsonschema supplies metaschema, regex, reference and value checks.
    crate::constraint::validate_schema_keywords(s).map_err(|e| e.to_string())?;
    jsonschema::options()
        .should_validate_formats(false)
        .build(s)
        .map_err(|e| format!("Invalid tool parameter schema: {e}"))
}

/// Embedding a parameter document changes its JSON-pointer root. In this private
/// grammar copy, rebase references and keep format annotations nonasserting.
/// Declarations, compiled validators and literal annotation values stay intact.
fn prepare_grammar_schema(schema: &mut Value, prefix: &str) {
    let Some(object) = schema.as_object_mut() else {
        return;
    };
    object.remove("format");
    if let Some(Value::String(reference)) = object.get_mut("$ref") {
        *reference = format!("{prefix}{}", &reference[1..]);
    }
    for (key, value) in object.iter_mut() {
        match key.as_str() {
            "properties" | "patternProperties" | "$defs" | "definitions" => {
                for schema in value.as_object_mut().unwrap().values_mut() {
                    prepare_grammar_schema(schema, prefix);
                }
            }
            "allOf" | "anyOf" | "oneOf" | "prefixItems" => {
                for schema in value.as_array_mut().unwrap() {
                    prepare_grammar_schema(schema, prefix);
                }
            }
            "items" | "additionalProperties" | "not" => {
                prepare_grammar_schema(value, prefix);
            }
            _ => {}
        }
    }
}
/// The Qwen3 Coder XML-parameter template uses the same outer tag with a
/// different payload. Enable JSON only for checkpoints advertising this shape.
pub(crate) fn qwen_json_tokens(catalog: &crate::gguf::Catalog, tokenizer: &crate::tokenizer::Tokenizer) -> Option<(u32,u32)> {
    let template = catalog.metadata.get("tokenizer.chat_template")?.as_str()?;
    if !matches!(catalog.architecture.as_str(), "qwen3" | "qwen3moe")
        || !template.contains("<tool_call>") || !template.contains("</tool_call>")
        || !template.contains("\"arguments\":") || template.contains("<function=") {
        return None;
    }
    tokenizer.control_id(b"<tool_call>").zip(tokenizer.control_id(b"</tool_call>"))
}

pub(crate) fn requested_effort(body: &Value) -> Option<&Value> {
    body.get("reasoning_effort").or_else(|| body.pointer("/reasoning/effort")).filter(|v| !v.is_null())
}

impl Tooling {
    pub fn from_request(body: &Value, responses: bool) -> Result<Self> {
        Self::from_request_for_model(body, responses, false)
    }
    pub fn from_request_for_model(body: &Value, responses: bool, glm_xml: bool) -> Result<Self> {
        Self::from_request_for_arch(body, responses, if glm_xml { "glm4moelite" } else { "llama" })
    }
    pub(crate) fn from_request_for_arch(body: &Value, responses: bool, architecture: &str) -> Result<Self> {
        Self::from_model(body, responses, architecture, false)
    }
    pub(crate) fn from_checkpoint(body: &Value, responses: bool, catalog: &crate::gguf::Catalog, tokenizer: &crate::tokenizer::Tokenizer) -> Result<Self> {
        Self::from_model(body, responses, &catalog.architecture, qwen_json_tokens(catalog, tokenizer).is_some())
    }
    fn from_model(body: &Value, responses: bool, architecture: &str, qwen_json: bool) -> Result<Self> {
        let glm_xml = architecture == "glm4moelite";
        let inkling = matches!(architecture, "inkling2" | "inkling2_loop");
        let legacy = body.get("functions").is_some() || body.get("function_call").is_some();
        if legacy && (body.get("tools").is_some() || body.get("tool_choice").is_some()) {
            return Err("Do not mix tools/tool_choice with legacy functions/function_call".into());
        }
        if responses && legacy {
            return Err("Responses does not accept legacy functions/function_call".into());
        }
        let parallel_requested = body.get("parallel_tool_calls")
            .map(|value| value.as_bool().ok_or("parallel_tool_calls must be boolean"))
            .transpose()?;
        if parallel_requested == Some(true) && (!(glm_xml || inkling || qwen_json) || legacy) {
            return Err("Parallel tool calls require modern GLM, Inkling, or Qwen JSON tools".into());
        }
        let mut definitions = Vec::new();
        let mut validators = HashMap::new();
        let mut seen = HashSet::new();
        let values = body.get(if legacy { "functions" } else { "tools" });
        if let Some(values) = values {
            let values = values
                .as_array()
                .ok_or("tools/functions must be an array")?;
            if values.len() > 32 {
                return Err("At most 32 tools are supported".into());
            }
            for value in values {
                let function = if legacy {
                    value.clone()
                } else if responses {
                    fields(
                        value,
                        &["type", "name", "description", "parameters", "strict"],
                        "Responses tool",
                    )?;
                    if value["type"] != "function" {
                        return Err("Only function tools are supported".into());
                    }
                    let mut v = value.clone();
                    v.as_object_mut().unwrap().remove("type");
                    v
                } else {
                    fields(value, &["type", "function"], "tool")?;
                    if value["type"] != "function" {
                        return Err("Only function tools are supported".into());
                    }
                    value["function"].clone()
                };
                fields(
                    &function,
                    &["name", "description", "parameters", "strict"],
                    "function",
                )?;
                let n = name(&function["name"])?;
                if !seen.insert(n.clone()) {
                    return Err("Duplicate function name".into());
                }
                if function.get("description").is_some_and(|v| !v.is_string())
                    || function.get("strict").is_some_and(|v| !v.is_boolean())
                {
                    return Err("Invalid function description/strict field".into());
                }
                if function["parameters"]["type"] != "object" {
                    return Err("Function parameters must have object type".into());
                }
                validators.insert(n, schema(&function["parameters"])?);
                // llama.cpp reconstructs this canonical wrapper/function order.
                // Preserve the supplied order inside the parameter schema.
                let mut rendered = serde_json::Map::new();
                rendered.insert("name".into(), function["name"].clone());
                rendered.insert(
                    "description".into(),
                    function
                        .get("description")
                        .cloned()
                        .unwrap_or_else(|| json!("")),
                );
                rendered.insert("parameters".into(), function["parameters"].clone());
                definitions.push(json!({"type":"function","function":Value::Object(rendered)}));
            }
        }
        let raw = body.get(if legacy {
            "function_call"
        } else {
            "tool_choice"
        });
        let choice = match raw {
            None => Choice::Auto,
            Some(Value::String(s)) => match s.as_str() {
                "auto" => Choice::Auto,
                "none" => Choice::None,
                "required" if !legacy => Choice::Required,
                _ => return Err("Invalid tool choice".into()),
            },
            Some(v) => {
                let n = if legacy {
                    fields(v, &["name"], "function_call")?;
                    name(&v["name"])?
                } else if responses {
                    fields(v, &["type", "name"], "tool_choice")?;
                    if v["type"] != "function" {
                        return Err("Invalid tool_choice type".into());
                    }
                    name(&v["name"])?
                } else {
                    fields(v, &["type", "function"], "tool_choice")?;
                    if v["type"] != "function" {
                        return Err("Invalid tool_choice type".into());
                    }
                    fields(&v["function"], &["name"], "chosen function")?;
                    name(&v["function"]["name"])?
                };
                Choice::Named(n)
            }
        };
        if matches!(choice, Choice::Required | Choice::Named(_)) && definitions.is_empty() {
            return Err("Tool choice requires declared functions".into());
        }
        let direct_qwen_tool = qwen_json && matches!(choice, Choice::Required | Choice::Named(_))
            && requested_effort(body).and_then(Value::as_str) == Some("none");
        let result = Self {
            definitions,
            choice,
            legacy,
            validators,
            glm_xml,
            inkling,
            qwen_thinking: matches!(architecture, "qwen3" | "qwen3moe"),
            qwen_json,
            direct_qwen_tool,
            parallel_requested,
        };
        if let Choice::Named(n) = &result.choice {
            if result.definition(n).is_none() {
                return Err("Chosen function is undeclared".into());
            }
        }
        Ok(result)
    }
    fn definition(&self, n: &str) -> Option<&Value> {
        self.definitions
            .iter()
            .find(|d| d["function"]["name"] == n)
            .map(|d| &d["function"])
    }
    pub fn enabled(&self) -> bool {
        !self.definitions.is_empty() && !matches!(self.choice, Choice::None)
    }
    pub fn parallel_enabled(&self) -> bool {
        (self.glm_xml || self.inkling || self.qwen_json) && !self.legacy && self.parallel_requested != Some(false)
    }
    /// Constrain required/named choices before sampling, rather than hoping the
    /// model emits a call and rejecting a free-form answer afterwards.
    pub fn output_schema(&self) -> Option<Value> {
        self.call_schema(false)
    }
    /// If the grammar compiler cannot express a valid declared argument schema,
    /// constrain the same call names, object arguments and batch shape. Every
    /// resulting argument object still passes the compiled full schema validator
    /// before exposure; invalid model arguments may therefore fail the request.
    pub fn output_envelope_schema(&self) -> Option<Value> {
        self.call_schema(true)
    }
    fn call_schema(&self, envelope_only: bool) -> Option<Value> {
        if !matches!(self.choice, Choice::Required | Choice::Named(_)) {
            return None;
        }
        let selected: Vec<_> = self
            .definitions
            .iter()
            .filter(|tool| match &self.choice {
                Choice::Named(name) => tool["function"]["name"] == *name,
                _ => true,
            })
            .collect();
        // In the parallel grammar the first alternative defines one call. Array
        // items reuse it, including its rebased references to parameter schemas.
        // Each native Inkling tool block contains one object. Auto can generate several
        // framed calls. A forced choice opens one block with its JSON body constrained.
        let batch = self.parallel_enabled() && !self.inkling && !self.qwen_json;
        let args_key = if self.inkling { "args" } else if self.direct_qwen_tool { "arguments" } else { "parameters" };
        let call_root = if batch { "#/anyOf/0" } else { "#" };
        let alternatives: Vec<_> = selected
            .iter()
            .enumerate()
            .map(|(index, tool)| {
                let mut parameters = if envelope_only {
                    json!({"type":"object"})
                } else {
                    tool["function"]["parameters"].clone()
                };
                let prefix = if selected.len() == 1 {
                    format!("{call_root}/properties/{args_key}")
                } else {
                    format!("{call_root}/anyOf/{index}/properties/{args_key}")
                };
                prepare_grammar_schema(&mut parameters, &prefix);
                json!({"type":"object","properties":{
            "name":{"const":tool["function"]["name"]},
            (args_key):parameters
        },"required":["name",args_key],"additionalProperties":false})
            })
            .collect();
        let single = if alternatives.len() == 1 {
            alternatives[0].clone()
        } else {
            json!({"anyOf":alternatives})
        };
        Some(if batch {
            json!({"anyOf":[single, {"type":"array","minItems":1,"items":{"$ref":call_root}}]})
        } else {
            single
        })
    }
    pub fn render_definitions(&self) -> &[Value] {
        // Inkling names completed calls and results in their own frames. Its
        // separate tool_declare system message advertises tools for this turn.
        if self.inkling && self.choice == Choice::None {
            &[]
        } else {
            &self.definitions
        }
    }
    pub fn call(&self, n: &str, args: &Value) -> Result<Call> {
        let validator = self
            .validators
            .get(n)
            .ok_or_else(|| format!("Model referenced undeclared function {n}"))?;
        validator
            .validate(args)
            .map_err(|e| format!("Invalid arguments for function {n}: {e}"))?;
        Ok(Call {
            name: n.into(),
            arguments: args.clone(),
            content: None,
        })
    }
    pub fn parse_output(&self, text: &str) -> Result<Option<Call>> {
        let Some(mut turn) = self.parse_calls(text)? else { return Ok(None); };
        if turn.calls.len() != 1 {
            return Err("Single-call output requested for a turn with multiple tool calls".into());
        }
        let mut call = turn.calls.pop().unwrap();
        call.content = turn.content;
        Ok(Some(call))
    }
    pub fn parse_calls(&self, text: &str) -> Result<Option<ToolTurn>> {
        if !self.enabled() {
            return Ok(None);
        }
        let required = matches!(self.choice, Choice::Required | Choice::Named(_));
        if self.inkling || self.direct_qwen_tool {
            if !required { return Ok(None); }
            let args_key = if self.inkling { "args" } else { "arguments" };
            let value = strict_json(text)?;
            fields(&value, &["name", args_key], "tool call")?;
            let name = value["name"].as_str().ok_or("Tool call requires a name")?;
            let args = value.get(args_key).filter(|v| v.is_object()).ok_or("Tool arguments must be an object")?;
            if matches!(&self.choice, Choice::Named(n) if n != name) {
                return Err("Model returned a different function than requested".into());
            }
            return Ok(Some(ToolTurn { calls: vec![self.call(name, args)?], content: None }));
        }
        // Llama's explicit tool control marker is a supported dialect prefix,
        // not permission to execute Python or repair arbitrary surrounding text.
        let text = text.trim();
        let tagged = text.starts_with(PYTHON_TAG);
        let text = text.strip_prefix(PYTHON_TAG).unwrap_or(text).trim();
        let value: Value = match strict_json(text) {
            Ok(v) => v,
            Err(_) if self.glm_xml && !tagged && !(required && text.starts_with(['{', '[']))
                && contains_glm_tag(text, GLM_CALL_TAGS) && !quoted_json_opener(text) => {
                return self.parse_glm_turn(text).map(Some);
            }
            Err(_) => {
                if required
                    || tagged
                    || text.starts_with('{')
                        && (text.contains("\"parameters\"")
                            && (text.contains("\"name\"") || text.contains("\"function\""))
                            || text.contains("\"function\"") && text.contains("\"arguments\""))
                {
                    return Err("Model did not return complete tool-call JSON".into());
                }
                return Ok(None);
            }
        };
        if let Some(items) = value.as_array().filter(|_| required && self.parallel_enabled()) {
            if items.is_empty() {
                return Err("A tool call batch must contain at least one call".into());
            }
            let mut calls = Vec::with_capacity(items.len());
            for item in items {
                calls.push(self.parse_json_call(item, true)?.ok_or("Expected a tool call in the batch")?);
            }
            return Ok(Some(ToolTurn { calls, content: None }));
        }
        Ok(self.parse_json_call(&value, required || tagged)?
            .map(|call| ToolTurn { calls: vec![call], content: None }))
    }

    pub(crate) fn framed_turn(&self, calls: &[Call], text: &str) -> Result<Option<ToolTurn>> {
        if calls.is_empty() { return Ok(None); }
        if !self.enabled() { return Err("Model emitted a tool call while tools were disabled".into()); }
        if calls.len() > 1 && !self.parallel_enabled() { return Err("Model returned multiple calls for a single-call request".into()); }
        let calls = calls.iter().map(|call| self.call(&call.name, &call.arguments)).collect::<Result<_>>()?;
        Ok(Some(ToolTurn { calls, content: (!text.is_empty()).then(|| text.to_owned()) }))
    }

    fn parse_json_call(&self, value: &Value, required: bool) -> Result<Option<Call>> {
        let must_call = required || value.get("type").is_some_and(|t| t == "function");
        let call =
            if value.get("name").is_some() && (must_call || value.get("parameters").is_some()) {
                fields(value, &["type", "name", "parameters"], "model tool call")?;
                if value.get("type").is_some_and(|kind| kind != "function") {
                    return Err("Model tool call type must be function".into());
                }
                self.call(
                    value["name"]
                        .as_str()
                        .ok_or("Model function name must be a string")?,
                    value
                        .get("parameters")
                        .ok_or("Model tool call is missing parameters")?,
                )?
            } else if let Some(Value::String(function)) = value
                .get("function")
                .filter(|_| must_call || value.get("parameters").is_some())
            {
                fields(
                    value,
                    &["type", "function", "parameters"],
                    "model tool call",
                )?;
                if value.get("type").is_some_and(|kind| kind != "function") {
                    return Err("Model tool call type must be function".into());
                }
                self.call(
                    function,
                    value
                        .get("parameters")
                        .ok_or("Model tool call is missing parameters")?,
                )?
            } else if let Some(function) = value
                .get("function")
                .filter(|f| must_call || f.get("name").is_some() && f.get("arguments").is_some())
            {
                fields(value, &["type", "function"], "model tool call")?;
                if value.get("type").is_some_and(|kind| kind != "function") {
                    return Err("Model tool call type must be function".into());
                }
                fields(function, &["name", "arguments"], "model function")?;
                let args = arguments(&function["arguments"])?;
                self.call(
                    function["name"]
                        .as_str()
                        .ok_or("Model function name must be a string")?,
                    &args,
                )?
            } else {
                if must_call {
                    return Err("Model did not return the required tool call".into());
                }
                return Ok(None);
            };
        if let Choice::Named(n) = &self.choice {
            if call.name != *n {
                return Err("Model returned a different function than requested".into());
            }
        }
        Ok(Some(call))
    }

    /// GLM's native auto-tool dialect. Required/named calls may still use the
    /// constrained JSON envelope, with identical full argument validation.
    pub fn with_glm_xml(mut self) -> Self { self.glm_xml = true; self }

    fn parse_glm_turn(&self, mut text: &str) -> Result<ToolTurn> {
        let mut calls = Vec::new();
        let mut content = String::new();
        loop {
            let (outside, rest) = text.split_once("<tool_call>").map_or((text, None),
                |(before, rest)| (before, Some(rest)));
            if contains_glm_tag(outside, GLM_CALL_TAGS) || contains_glm_tag(outside, GLM_ARGUMENT_TAGS) {
                return Err("Unexpected or incomplete GLM tool delimiter outside a call".into());
            }
            content.push_str(outside);
            let Some(rest) = rest else { break; };
            if !calls.is_empty() && !self.parallel_enabled() {
                return Err("Multiple tool calls are disabled for this turn".into());
            }
            let (raw, after) = rest.split_once("</tool_call>").ok_or("Incomplete GLM tool call")?;
            if raw.contains("<tool_call>") {
                return Err("Nested or malformed GLM tool call".into());
            }
            calls.push(self.parse_glm_call(raw)?);
            text = after;
        }
        let content = content.trim();
        Ok(ToolTurn { calls, content: (!content.is_empty()).then(|| content.to_owned()) })
    }

    fn parse_glm_call(&self, raw: &str) -> Result<Call> {
        let split = raw.find('<').unwrap_or(raw.len());
        let name = raw[..split].trim();
        let definition = self.definition(name).ok_or_else(|| format!("Model referenced undeclared function {name}"))?;
        if let Choice::Named(expected) = &self.choice {
            if name != expected { return Err("Model returned a different function than requested".into()); }
        }
        let mut tail = &raw[split..];
        let mut arguments = serde_json::Map::new();
        while !tail.trim().is_empty() {
            tail = tail.trim_start();
            tail = tail.strip_prefix("<arg_key>").ok_or("Incomplete GLM argument key")?;
            let (key, rest) = tail.split_once("</arg_key>").ok_or("Incomplete GLM argument key")?;
            if key.is_empty() || key.contains('<') || arguments.contains_key(key) {
                return Err("Empty, duplicate, or malformed GLM argument key".into());
            }
            tail = rest.trim_start().strip_prefix("<arg_value>").ok_or("Missing GLM argument value")?;
            let (raw_value, rest) = tail.split_once("</arg_value>").ok_or("Incomplete GLM argument value")?;
            // The template serializes strings verbatim. Only exact delimiters
            // are structural here; HTML attributes and similar source text
            // remain ordinary argument bytes.
            if ["<arg_key>", "</arg_key>", "<arg_value>"].iter().any(|tag| raw_value.contains(tag)) {
                return Err("Ambiguous GLM argument delimiter".into());
            }
            let parameters = &definition["parameters"];
            let property = parameters.get("properties").and_then(|p| p.get(key));
            let value = if property.is_some() {
                let mut rebased = parameters.clone();
                prepare_grammar_schema(&mut rebased, "#/$defs/arguments");
                let pointer = key.replace('~', "~0").replace('/', "~1");
                let wrapped = json!({"$defs":{"arguments":rebased},"$ref":format!("#/$defs/arguments/properties/{pointer}")});
                let validator = jsonschema::options().should_validate_formats(false).build(&wrapped)
                    .map_err(|e| format!("Cannot validate GLM argument type: {e}"))?;
                let string = Value::String(raw_value.into());
                if raw_value.trim() == "null" && validator.is_valid(&Value::Null) { Value::Null }
                else if validator.is_valid(&string) { string }
                else { strict_json(raw_value.trim()).map_err(|_| "GLM non-string argument is not complete JSON")? }
            } else { Value::String(raw_value.into()) };
            arguments.insert(key.into(), value);
            tail = rest;
        }
        self.call(name, &Value::Object(arguments))
    }
}
pub fn arguments(v: &Value) -> Result<Value> {
    if let Some(s) = v.as_str() {
        let parsed = strict_json(s).map_err(|_| "Tool arguments are not complete unambiguous JSON")?;
        if !parsed.is_object() { return Err("Tool arguments must be a JSON object".into()); }
        Ok(parsed)
    } else if v.is_object() {
        Ok(v.clone())
    } else {
        Err("Tool arguments must be an object or JSON object string".into())
    }
}

/// Validate tool history and normalize argument strings for the model's Jinja.
pub fn messages(input: &[Value], tooling: &Tooling) -> Result<Vec<Value>> {
    let mut result = Vec::new();
    // GLM's template omits result IDs. Match by ID, then render in call order.
    let mut pending = HashMap::<String, (String, usize)>::new();
    let mut replies = Vec::<Option<Value>>::new();
    let mut ids = HashSet::new();
    for m in input {
        let role = m["role"].as_str().ok_or("Message role required")?;
        match role {
            "system" | "developer" | "user" => {
                fields(m, &["role", "content"], "message")?;
                if !pending.is_empty() {
                    return Err(
                        "Tool calls require matching tool responses before the next message".into(),
                    );
                }
                result.push(m.clone());
            }
            "assistant" => {
                fields(
                    m,
                    &["role", "content", "tool_calls", "function_call", "model_id", "reasoning", "reasoning_content"],
                    "assistant message",
                )?;
                if m.get("model_id").is_some_and(|id| !id.is_string()) {
                    return Err("Assistant model_id must be a string".into());
                }
                if !pending.is_empty() {
                    return Err("Missing tool response before assistant continuation".into());
                }
                let modern = m.get("tool_calls").filter(|v| !v.is_null());
                let legacy = m.get("function_call").filter(|v| !v.is_null());
                if modern.is_some() && legacy.is_some() {
                    return Err("Do not mix legacy and modern assistant calls".into());
                }
                let calls = if let Some(c) = legacy {
                    vec![
                        json!({"id":format!("call_legacy_{}",result.len()),"type":"function","function":c}),
                    ]
                } else {
                    modern
                        .map(|v| v.as_array().cloned().ok_or("tool_calls must be an array"))
                        .transpose()?
                        .unwrap_or_default()
                };
                if calls.len() > 1 && (!(tooling.glm_xml || tooling.inkling || tooling.qwen_json) || tooling.legacy) {
                    return Err(
                        "This model supports a single tool call per assistant message".into(),
                    );
                }
                let mut output = m.clone();
                let metadata = output.as_object_mut().unwrap();
                metadata.remove("function_call");
                metadata.remove("model_id");
                metadata.remove("tool_calls");
                let reasoning = metadata.remove("reasoning").filter(|v| !v.is_null());
                let canonical = metadata.remove("reasoning_content").filter(|v| !v.is_null());
                if reasoning.is_some() && canonical.is_some() && reasoning != canonical {
                    return Err("Conflicting assistant reasoning fields".into());
                }
                if let Some(value) = canonical.or(reasoning) {
                    if !(tooling.glm_xml || tooling.inkling || tooling.qwen_thinking) || !value.is_string() {
                        return Err("Assistant reasoning requires a model with a text reasoning channel".into());
                    }
                    metadata.insert("reasoning_content".into(), value);
                    if metadata.get("content").is_none_or(Value::is_null) {
                        metadata.insert("content".into(), Value::String(String::new()));
                    }
                }
                let mut normalized = Vec::new();
                for c in calls {
                    fields(&c, &["id", "type", "function"], "assistant tool call")?;
                    if c["type"] != "function" {
                        return Err("Only function calls are supported".into());
                    }
                    let id = c["id"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .ok_or("tool call ID required")?
                        .to_string();
                    if !ids.insert(id.clone()) {
                        return Err("Duplicate tool call ID".into());
                    }
                    fields(&c["function"], &["name", "arguments"], "assistant function")?;
                    let n = name(&c["function"]["name"])?;
                    let a = arguments(&c["function"]["arguments"])?;
                    // A completed call can outlive its declaration on a later
                    // request. Only declarations on this request may generate new calls.
                    if let Some(validator) = tooling.validators.get(&n) {
                        validator.validate(&a).map_err(|e| format!("Invalid historical arguments for function {n}: {e}"))?;
                    }
                    pending.insert(id.clone(), (n.clone(), replies.len()));
                    replies.push(None);
                    normalized.push(
                        json!({"id":id,"type":"function","function":{"name":n,"arguments":a}}),
                    );
                }
                if !normalized.is_empty() {
                    output["tool_calls"] = json!(normalized);
                    if output["content"].is_null() {
                        output["content"] = json!("");
                    }
                }
                result.push(output);
            }
            "tool" | "function" => {
                let id = if role == "tool" {
                    fields(m, &["role", "content", "tool_call_id"], "tool response")?;
                    m["tool_call_id"]
                        .as_str()
                        .ok_or("tool_call_id required")?
                        .to_string()
                } else {
                    fields(m, &["role", "content", "name"], "legacy tool response")?;
                    if replies.len() > 1 {
                        return Err("Batched tool responses require a tool_call_id".into());
                    }
                    let n = m["name"].as_str().ok_or("legacy function name required")?;
                    pending
                        .iter()
                        .find(|(_, (name, _))| name == n)
                        .map(|(id, _)| id.clone())
                        .ok_or("Unmatched legacy function response")?
                };
                let (_, index) = pending.remove(&id).ok_or("Unmatched tool response ID")?;
                if !m["content"].is_string() && !(tooling.inkling && m["content"].is_array()) {
                    return Err("Tool response content must be a string".into());
                }
                let reply = json!({"role":"tool","content":m["content"],"tool_call_id":id});
                if tooling.inkling {
                    // Inkling identifies each result by name in its header.
                    result.push(reply);
                } else {
                    replies[index] = Some(reply);
                }
                if pending.is_empty() {
                    result.extend(replies.drain(..).flatten());
                }
            }
            _ => return Err("Unsupported message role".into()),
        }
    }
    if !pending.is_empty() {
        return Err("Conversation ends with an unanswered tool call".into());
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn glm_xml_calls_preserve_types_text_refs_and_reject_partial_or_ambiguous_values() {
        let body = json!({"tools":[{"type":"function","function":{"name":"f","parameters":{
            "type":"object","$defs":{"count":{"type":"integer","minimum":1}},
            "properties":{"text":{"type":"string"},"count":{"$ref":"#/$defs/count"},"flag":{"type":"boolean"},"items":{"type":"array","items":{"type":"integer"}},"empty":{"type":["string","null"]}},
            "required":["text","count","flag","items","empty"],"additionalProperties":false}}}]});
        let tooling = Tooling::from_request(&body, false).unwrap().with_glm_xml();
        let xml = "<tool_call>f<arg_key>text</arg_key><arg_value>123 & <x>🦌</arg_value><arg_key>count</arg_key><arg_value>3</arg_value><arg_key>flag</arg_key><arg_value>true</arg_value><arg_key>items</arg_key><arg_value>[1,2]</arg_value><arg_key>empty</arg_key><arg_value>null</arg_value></tool_call>";
        let call = tooling.parse_output(&format!("Checking. {xml}")).unwrap().unwrap();
        assert_eq!(call.arguments, json!({"text":"123 & <x>🦌","count":3,"flag":true,"items":[1,2],"empty":null}));
        assert_eq!(call.content.as_deref(), Some("Checking."));
        assert_eq!(tooling.parse_output(xml).unwrap().unwrap().content, None);
        for malformed in [xml.replace("</tool_call>", ""), format!("{xml}{xml}"),
            xml.replace("<arg_value>3</arg_value>", "<arg_value>0</arg_value>"),
            xml.replace("<arg_value>true</arg_value>", "<arg_value>tru</arg_value>"),
            xml.replace("<arg_key>flag</arg_key>", "<arg_key>count</arg_key>"),
            xml.replace("<arg_value>[1,2]</arg_value>", "<arg_value>[1,</arg_value>")]
        { assert!(tooling.parse_output(&malformed).is_err(), "{malformed}"); }
        assert!(tooling.parse_output("The answer is 42.").unwrap().is_none());
    }
    fn request() -> Value {
        json!({"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}}]})
    }

    #[test]
    fn qwen_direct_tools_require_explicit_effort_and_validate_the_native_arguments() {
        let call = json!({"name":"weather","arguments":{"city":"Oslo"}});
        for responses in [false, true] {
            let mut body = request();
            let named = if responses {
                let definition = body["tools"][0]["function"].take();
                body["tools"][0] = json!({"type":"function","name":"weather","parameters":definition["parameters"]});
                json!({"type":"function","name":"weather"})
            } else {
                json!({"type":"function","function":{"name":"weather"}})
            };
            for choice in [named, json!("required")] {
                body["tool_choice"] = choice;
                if responses { body["reasoning"] = json!({"effort":"none"}); }
                else { body["reasoning_effort"] = json!("none"); }
                let t = Tooling::from_model(&body, responses, "qwen3moe", true).unwrap();
                assert!(t.direct_qwen_tool);
                let schema = jsonschema::validator_for(&t.output_schema().unwrap()).unwrap();
                assert!(schema.is_valid(&call));
                assert_eq!(t.parse_output(&call.to_string()).unwrap().unwrap().arguments, call["arguments"]);
                for invalid in [
                    json!({"name":"weather","parameters":{"city":"Oslo"}}),
                    json!({"name":"weather","arguments":{"city":4}}),
                    json!({"name":"missing","arguments":{"city":"Oslo"}}),
                    json!([call]),
                ] {
                    assert!(!schema.is_valid(&invalid));
                    assert!(t.parse_output(&invalid.to_string()).is_err());
                }
                assert!(!Tooling::from_model(&body, responses, "qwen3moe", false).unwrap().direct_qwen_tool);
                for effort in [Value::Null, json!("low")] {
                    if responses { body["reasoning"]["effort"] = effort; }
                    else { body["reasoning_effort"] = effort; }
                    assert!(!Tooling::from_model(&body, responses, "qwen3moe", true).unwrap().direct_qwen_tool);
                }
            }
            body["tool_choice"] = json!("auto");
            if responses { body["reasoning"]["effort"] = json!("none"); }
            else { body["reasoning_effort"] = json!("none"); }
            assert!(!Tooling::from_model(&body, responses, "qwen3moe", true).unwrap().direct_qwen_tool);
        }
    }

    #[test]
    fn streamed_prose_is_an_exact_prefix_at_every_character_boundary() {
        let tools = Tooling::from_request_for_model(&request(), false, true).unwrap();
        let call = "<tool_call>weather<arg_key>city</arg_key><arg_value>雪</arg_value></tool_call>";
        for (raw, expected, early) in [
            (
                format!("Check 🦌.  {call} More. {call} Done.  "),
                "Check 🦌.   More.  Done.",
                "Check 🦌.",
            ),
            (format!(" \n  Check.  {call}"), "Check.", "Check."),
            (call.to_string(), "", ""),
            (
                "🦌 <tool_callback> is literal.  ".into(),
                "🦌 <tool_callback> is literal.  ",
                "🦌 <tool_callback> is literal.",
            ),
            (" \n indented answer  ".into(), " \n indented answer  ", ""),
            (
                r#"{"name":"ordinary"}"#.into(),
                r#"{"name":"ordinary"}"#,
                "",
            ),
        ] {
            let turn = tools.parse_calls(&raw).unwrap();
            let text = turn
                .as_ref()
                .map_or(raw.as_str(), |t| t.content.as_deref().unwrap_or(""));
            assert_eq!(text, expected);
            for split in raw.char_indices().map(|(at, _)| at).chain([raw.len()]) {
                let mut prefix = ToolProse::new(&tools);
                let mut seen = String::new();
                for piece in [&raw[..split], &raw[split..]] {
                    assert!(prefix.push(piece, |s| {
                        seen.push_str(s);
                        true
                    }));
                    assert!(text.starts_with(&seen), "{split}: {seen:?}");
                }
                assert_eq!(seen, early);
                assert_eq!(prefix.sent, seen.len());
            }
            let mut prefix = ToolProse::new(&tools);
            let mut seen = String::new();
            for (at, ch) in raw.char_indices() {
                prefix.push(&raw[at..at + ch.len_utf8()], |s| {
                    seen.push_str(s);
                    true
                });
            }
            assert_eq!(seen, early);
        }
        let mut prefix = ToolProse::new(&tools);
        assert!(prefix.push("I can ", |text| {
            assert_eq!(text, "I can");
            true
        }));
        assert!(!prefix.push("help.", |_| false));
        assert!(tools
            .parse_calls(&format!("Here. {call}<tool_call>missing"))
            .is_err());
        let mut prefix = ToolProse::new(&tools);
        let mut early = String::new();
        prefix.push(&format!("Here. {call}<tool_call>missing"), |s| {
            early.push_str(s);
            true
        });
        assert_eq!(early, "Here.");
    }

    #[test]
    fn completed_calls_and_returned_reasoning_survive_a_changed_tool_list() {
        let current = Tooling::from_request_for_model(&json!({}), false, true).unwrap();
        let mut transcript = vec![
            json!({"role":"assistant","content":null,"reasoning":"Check the forecast.",
                "tool_calls":[{"id":"a","type":"function","function":{"name":"weather","arguments":"{}"}}]}),
            json!({"role":"tool","tool_call_id":"a","content":"Clear."}),
            json!({"role":"assistant","content":"Clear today.","tool_calls":null,"function_call":null}),
            json!({"role":"user","content":"Continue."}),
        ];
        let normalized = messages(&transcript, &current).unwrap();
        assert_eq!(normalized[0]["reasoning_content"], "Check the forecast.");
        assert!(normalized[0].get("reasoning").is_none());
        assert_eq!(
            normalized[0]["tool_calls"][0]["function"]["arguments"],
            json!({})
        );
        assert!(!current.enabled());
        transcript[0]["reasoning_content"] = json!("Different.");
        assert!(messages(&transcript, &current).is_err());
        transcript[0]["reasoning_content"] = Value::Null;
        transcript[0]["tool_calls"][0]["function"]["arguments"] = json!("[1]");
        assert!(messages(&transcript, &current).is_err());
        transcript[0]["tool_calls"][0]["function"]["arguments"] = json!("{}");
        transcript[1]["tool_call_id"] = json!("other");
        assert!(messages(&transcript, &current).is_err());
    }

    #[test]
    fn per_call_stream_validates_closed_xml_and_defers_ambiguous_or_incomplete_input() {
        let tools = Tooling::from_request_for_model(&request(), false, true).unwrap();
        let a = "<tool_call>weather<arg_key>city</arg_key><arg_value>雪</arg_value></tool_call>";
        let b = a.replace("雪", "Paris");
        let mut stream = GlmCallStream::new(&tools).unwrap();
        let mut cities = Vec::new();
        let mut push = |stream: &mut GlmCallStream, text: &str| {
            for (at, ch) in text.char_indices() {
                assert!(
                    stream.push(&text[at..at + ch.len_utf8()], &tools, |i, call| {
                        assert_eq!(i, cities.len());
                        cities.push(call.arguments["city"].as_str().unwrap().to_owned());
                        true
                    })
                );
            }
        };
        push(&mut stream, "Updates. ");
        push(&mut stream, &a[..a.len() - 1]);
        assert_eq!(stream.sent, 0);
        push(&mut stream, ">");
        assert_eq!(stream.sent, 1);
        push(&mut stream, &format!(" More. {b}<tool_call>broken"));
        assert_eq!(stream.sent, 2);
        assert_eq!(cities, ["雪", "Paris"]);
        for text in [
            json!({"example":a}).to_string(),
            format!("<|python_tag|>{a}"),
            format!("<arg_key>stray</arg_key>{a}"),
            a.replace("weather", "missing"),
            a.replace("<arg_key>city", "<arg_key>wrong"),
            format!("<tool_call>outer{a}</tool_call>"),
        ] {
            let mut stream = GlmCallStream::new(&tools).unwrap();
            assert!(stream.push(&text, &tools, |_, _| panic!("unexpected call")));
            assert_eq!(stream.sent, 0);
        }
        for option in [
            json!({"parallel_tool_calls":false}),
            json!({"tool_choice":"required"}),
        ] {
            let mut body = request();
            body.as_object_mut()
                .unwrap()
                .extend(option.as_object().unwrap().clone());
            let tools = Tooling::from_request_for_model(&body, false, true).unwrap();
            assert!(GlmCallStream::new(&tools).is_none());
        }
    }

    #[test]
    fn glm_sibling_calls_are_ordered_and_validated_as_one_turn() {
        let tools = Tooling::from_request_for_model(&request(), false, true).unwrap();
        let first = "<tool_call>weather<arg_key>city</arg_key><arg_value>A</arg_value></tool_call>";
        let second = first.replace(">A<", ">B<");
        let text = format!(" Leading. {first}Middle.{second} Trailing. ");
        let turn = tools.parse_calls(&text).unwrap().unwrap();
        assert_eq!(turn.content.as_deref(), Some("Leading. Middle. Trailing."));
        assert_eq!(turn.calls.len(), 2);
        assert_eq!(turn.calls[0].arguments, json!({"city":"A"}));
        assert_eq!(turn.calls[1].arguments, json!({"city":"B"}));
        assert!(tools.parse_output(&text).is_err());
        assert!(tools.parse_calls(&first.repeat(40)).unwrap().unwrap().calls.len() == 40);
        for invalid in [
            format!("{first}<tool_call>weather"),
            format!("{first} trailing <tool_call"),
            format!("</tool_call>{first}"),
            format!("{first}</tool_call>"),
            format!("{first}<arg_key>city</arg_key>"),
            format!("{first}<tool_call>{second}</tool_call>"),
            format!("{first}{}", second.replace("weather", "unknown")),
            format!("{first}{}", second.replace("city", "unexpected")),
            format!("{first}{}", second.replace("</arg_key>", "")),
            format!("{first}{}", second.replace(">B<", ">B<arg_value>x</arg_value><")),
        ] {
            assert!(tools.parse_calls(&invalid).is_err(), "{invalid}");
        }
    }

    #[test]
    fn glm_write_preserves_literal_markup_in_a_batch() {
        let definitions: Value = serde_json::from_str(include_str!(
            "../tests/fixtures/grok-24-tool-definitions.json")).unwrap();
        let tools = Tooling::from_request_for_model(&json!({"tools":definitions}), false, true).unwrap();
        let content = "Example elements: <tool_call/> <tool_call id=\"example\"> </tool_call >\n\
                       <arg_key/> <arg_value class=\"example\">\nA final prefix: <arg_value";
        let write = format!("<tool_call>write<arg_key>file_path</arg_key><arg_value>notes.txt</arg_value>\
                             <arg_key>content</arg_key><arg_value>{content}</arg_value></tool_call>");
        let read = "<tool_call>read_file<arg_key>target_file</arg_key><arg_value>notes.txt</arg_value></tool_call>";
        let arguments = json!({"document":content,"lines":[1,2]});
        let nested = format!("<tool_call>use_tool<arg_key>tool_name</arg_key><arg_value>lookup</arg_value>\
                              <arg_key>tool_input</arg_key><arg_value>{arguments}</arg_value></tool_call>");
        let turn = tools.parse_calls(&format!("{write}{nested}{read}")).unwrap().unwrap();
        assert_eq!(turn.calls.len(), 3);
        assert_eq!(turn.calls[0].arguments, json!({"file_path":"notes.txt","content":content}));
        assert_eq!(turn.calls[1].arguments["tool_input"], arguments);
        assert_eq!(turn.calls[2].name, "read_file");
        for malformed in [format!("{write}<tool_call/>"), format!("{write}<tool_call id=\"x\">{read}"),
                          format!("{}{read}", write.replace("</arg_value></tool_call>", "</tool_call>"))] {
            assert!(tools.parse_calls(&malformed).is_err(), "{malformed}");
        }
    }

    #[test]
    fn malformed_auto_json_keeps_quoted_glm_examples_as_data() {
        let tools = Tooling::from_request_for_model(&request(), false, true).unwrap();
        let xml = "<tool_call>weather<arg_key>city</arg_key><arg_value>Rome</arg_value></tool_call>";
        let literal = format!("A quoted \"example\" with a backslash \\ and {xml}");
        let object = json!({"name":"weather","parameters":{"city":literal}}).to_string();
        assert_eq!(tools.parse_calls(&object).unwrap().unwrap().calls[0].arguments["city"], literal);
        let duplicate = format!(r#"{{"name":"weather","parameters":{{"city":"a","city":{}}}}}"#,
                                json!(literal));
        for malformed in [&object[..object.len()-1], duplicate.as_str()] {
            assert!(tools.parse_calls(malformed).is_err());
        }
        for document in [json!([literal]).to_string(), json!(literal).to_string()] {
            assert!(tools.parse_calls(&document[..document.len()-1]).unwrap().is_none());
        }
        for outside in ["[notes]", r#""I will check.""#] {
            let turn = tools.parse_calls(&format!("{outside} {xml}")).unwrap().unwrap();
            assert_eq!(turn.calls[0].arguments, json!({"city":"Rome"}));
        }
    }

    #[test]
    fn glm_parallel_options_and_tool_choice_preserve_single_call_dialects() {
        let mut r = request();
        let call = "<tool_call>weather<arg_key>city</arg_key><arg_value>A</arg_value></tool_call>";
        let batch = call.repeat(2);
        for parallel in [None, Some(true), Some(false)] {
            if let Some(value) = parallel { r["parallel_tool_calls"] = json!(value); }
            let tools = Tooling::from_request_for_model(&r, false, true).unwrap();
            assert_eq!(tools.parallel_enabled(), parallel != Some(false));
            assert_eq!(tools.parse_calls(&batch).is_ok(), parallel != Some(false));
            assert_eq!(tools.parse_calls(call).unwrap().unwrap().calls.len(), 1);
        }
        r["parallel_tool_calls"] = json!("true");
        assert!(Tooling::from_request_for_model(&r, false, true).is_err());
        r["parallel_tool_calls"] = json!(true);
        assert!(Tooling::from_request_for_model(&r, false, false).is_err());
        let function = r["tools"][0]["function"].clone();
        let mut legacy = json!({"functions":[function], "parallel_tool_calls":true});
        assert!(Tooling::from_request_for_model(&legacy, false, true).is_err());
        legacy["parallel_tool_calls"] = json!(false);
        let legacy = Tooling::from_request_for_model(&legacy, false, true).unwrap();
        assert!(!legacy.parallel_enabled());
        assert!(legacy.parse_calls(&batch).is_err());
        assert!(legacy.parse_calls(call).unwrap().is_some());

        r["tool_choice"] = json!("required");
        let required = Tooling::from_request_for_model(&r, false, true).unwrap();
        assert!(required.parse_calls("no call").is_err());
        assert!(required.parse_calls(&batch).unwrap().is_some());
        let mut other = r["tools"][0].clone();
        other["function"]["name"] = json!("other");
        r["tools"].as_array_mut().unwrap().push(other);
        r["tool_choice"] = json!({"type":"function","function":{"name":"weather"}});
        let named = Tooling::from_request_for_model(&r, false, true).unwrap();
        assert!(named.parse_calls(&batch).unwrap().is_some());
        assert!(named.parse_calls(&format!("{call}{}", call.replace("weather", "other"))).is_err());
        r["tool_choice"] = json!("none");
        let none = Tooling::from_request_for_model(&r, false, true).unwrap();
        assert!(none.parse_calls(&batch).unwrap().is_none());
    }

    #[test]
    fn glm_history_matches_each_id_and_renders_results_in_call_order() {
        let mut r = request();
        r["parallel_tool_calls"] = json!(false);
        r["tool_choice"] = json!("none");
        let tools = Tooling::from_request_for_model(&r, false, true).unwrap();
        let make_call = |id, city| json!({"id":id,"type":"function","function":{
            "name":"weather", "arguments":json!({"city":city}).to_string()}});
        let history = vec![
            json!({"role":"assistant","content":null, "tool_calls":[make_call("p","Paris"),make_call("r","Rome")]}),
            json!({"role":"tool","tool_call_id":"r","content":"Rome result"}),
            json!({"role":"tool","tool_call_id":"p","content":"Paris result"}),
            json!({"role":"user","content":"continue"}),
        ];
        let normalized = messages(&history, &tools).unwrap();
        assert_eq!(normalized[1], history[2]);
        assert_eq!(normalized[2], history[1]);
        assert_eq!(normalized[3], history[3]);
        assert!(messages(&history[..2], &tools).is_err());
        let mut invalid = history.clone();
        invalid[2] = history[1].clone();
        assert!(messages(&invalid, &tools).is_err());
        invalid = history.clone();
        invalid[1]["tool_call_id"] = json!("unknown");
        assert!(messages(&invalid, &tools).is_err());
        invalid = history.clone();
        invalid[0]["tool_calls"][1]["id"] = json!("p");
        assert!(messages(&invalid, &tools).is_err());
        invalid = history.clone();
        invalid[0]["tool_calls"][1]["function"]["arguments"] = json!({"unexpected":3});
        assert!(messages(&invalid, &tools).is_err());
        invalid = history.clone();
        invalid[1] = json!({"role":"function","name":"weather","content":"ambiguous"});
        assert!(messages(&invalid, &tools).is_err());
        assert!(messages(&history, &Tooling::from_request(&request(), false).unwrap()).is_err());
    }

    #[test]
    fn required_and_named_glm_grammars_accept_singletons_and_nonempty_batches() {
        let mut r = request();
        r["tools"][0]["function"]["parameters"] = json!({"type":"object",
            "$defs":{"city":{"type":"string","minLength":2}},
            "properties":{"city":{"$ref":"#/$defs/city"}},"required":["city"],"additionalProperties":false});
        let mut second = r["tools"][0].clone();
        second["function"]["name"] = json!("other");
        r["tools"].as_array_mut().unwrap().push(second);
        let first = json!({"name":"weather","parameters":{"city":"Paris"}});
        let literal = json!({"name":"weather","parameters":{"city":"<tool_call>"}});
        let other = json!({"name":"other","parameters":{"city":"Rome"}});
        let bad_argument = json!({"name":"weather","parameters":{"city":"x"}});
        for (choice, named) in [
            (json!("required"), false),
            (json!({"type":"function","function":{"name":"weather"}}), true),
        ] {
            r["tool_choice"] = choice;
            let t = Tooling::from_request_for_model(&r, false, true).unwrap();
            let full = jsonschema::validator_for(&t.output_schema().unwrap()).unwrap();
            let envelope = jsonschema::validator_for(&t.output_envelope_schema().unwrap()).unwrap();
            for want in [&first, &json!([first]), &json!([first,literal])] {
                assert!(full.is_valid(want));
                assert!(envelope.is_valid(want));
                let turn = t.parse_calls(&want.to_string()).unwrap().unwrap();
                assert_eq!(turn.calls.len(), want.as_array().map_or(1, Vec::len));
                assert!(turn.content.is_none());
            }
            let mixed = json!([first,other]);
            assert_eq!(full.is_valid(&mixed), !named);
            assert_eq!(envelope.is_valid(&mixed), !named);
            assert_eq!(t.parse_calls(&mixed.to_string()).is_ok(), !named);
            for invalid in [json!([]), json!([first,null]), json!([first,{"name":"missing","parameters":{}}])] {
                assert!(!full.is_valid(&invalid));
                assert!(!envelope.is_valid(&invalid));
                assert!(t.parse_calls(&invalid.to_string()).is_err());
            }
            let invalid = json!([first,bad_argument]);
            assert!(!full.is_valid(&invalid));
            assert!(envelope.is_valid(&invalid));
            assert!(t.parse_calls(&invalid.to_string()).is_err());
            assert!(t.parse_calls(r#"[{"name":"weather","parameters":{"city":"Paris","city":"Rome"}}]"#).is_err());
            let markup = "<tool_call>weather<arg_key>city</arg_key><arg_value>Rome</arg_value></tool_call>";
            let object = json!({"name":"weather","parameters":{"city":markup}});
            assert!(t.parse_calls(&format!("[{object}")).is_err());
        }
        r["parallel_tool_calls"] = json!(false);
        for t in [
            Tooling::from_request_for_model(&r, false, true).unwrap(),
            Tooling::from_request(&r, false).unwrap(),
        ] {
            let singleton = jsonschema::validator_for(&t.output_schema().unwrap()).unwrap();
            assert!(singleton.is_valid(&first));
            assert!(!singleton.is_valid(&json!([first])));
            assert!(t.parse_calls(&json!([first]).to_string()).is_err());
        }
        let auto = Tooling::from_request_for_model(&request(), false, true).unwrap();
        assert!(auto.output_schema().is_none());
        assert!(auto.parse_calls(&json!([first,literal]).to_string()).unwrap().is_none());
    }

    #[test]
    #[ignore = "uses the GLM checkpoint vocabulary; set TULEELK_GLM_GGUF"]
    fn glm_batch_token_masks_cover_full_and_fallback_grammars() {
        use crate::{constraint::JsonConstraint, gguf, tokenizer::Tokenizer};
        use std::{fs::File, io::BufReader};
        let checkpoint = std::env::var("TULEELK_GLM_GGUF").unwrap();
        let catalog = gguf::read(BufReader::new(File::open(checkpoint).unwrap())).unwrap();
        let tokenizer = Tokenizer::from_metadata(&catalog.metadata).unwrap();
        let accepts = |schema: Value, text: &str| {
            let mut grammar = JsonConstraint::new(&tokenizer, schema).unwrap();
            let mut tokens = tokenizer.encode_ordinary(text).unwrap();
            tokens.push(tokenizer.eos_token_id().unwrap());
            let mut scores = vec![0.0; tokenizer.vocab_size()];
            for id in tokens {
                scores.fill(0.0);
                grammar.mask_logits(&mut scores).unwrap();
                if !scores[id as usize].is_finite() { return false; }
                grammar.accept(id).unwrap();
            }
            true
        };
        let mut r = request();
        r["tool_choice"] = json!({"type":"function","function":{"name":"weather"}});
        r["tools"][0]["function"]["parameters"] = json!({"type":"object",
            "$defs":{"place":{"const":"Rome"}}, "properties":{"city":{"$ref":"#/$defs/place"}},
            "required":["city"],"additionalProperties":false});
        let t = Tooling::from_request_for_model(&r, false, true).unwrap();
        let one = r#"{"name":"weather","parameters":{"city":"Rome"}}"#;
        let batch = format!("[{one},{one}]");
        assert!(accepts(t.output_schema().unwrap(), one));
        assert!(accepts(t.output_schema().unwrap(), &batch));
        assert!(!accepts(t.output_schema().unwrap(), "[]"));
        assert!(!accepts(t.output_schema().unwrap(), &batch.replace("Rome", "Oslo")));
        assert!(!accepts(t.output_schema().unwrap(), &batch.replace("weather", "unknown")));

        // The schema validator supports lookahead. The grammar compiler doesn't.
        r["tools"][0]["function"]["parameters"]["$defs"]["place"] = json!({"type":"string","pattern":"(?=R)"});
        let t = Tooling::from_request_for_model(&r, false, true).unwrap();
        assert!(JsonConstraint::new(&tokenizer, t.output_schema().unwrap()).is_err());
        let bad = batch.replace("Rome", "Oslo");
        assert!(accepts(t.output_envelope_schema().unwrap(), &batch));
        assert!(accepts(t.output_envelope_schema().unwrap(), &bad));
        assert!(!accepts(t.output_envelope_schema().unwrap(), &batch.replace("weather", "unknown")));
        assert!(t.parse_calls(&batch).unwrap().is_some());
        assert!(t.parse_calls(&bad).is_err());
    }
    fn with_schema(parameters: Value) -> Tooling {
        Tooling::from_request(
            &json!({"tools":[{"type":"function","function":{"name":"check","parameters":parameters}}]}),
            false,
        )
        .unwrap()
    }
    #[test]
    fn numeric_bounds_patterns_unicode_lengths_and_nullable_types_are_enforced() {
        let t = with_schema(json!({"type":"object","properties":{
            "count":{"type":["integer","null"],"minimum":0,"maximum":10},
            "ratio":{"type":"number","exclusiveMinimum":0,"exclusiveMaximum":1,"multipleOf":0.25},
            "code":{"type":"string","pattern":"^[A-Z]{2}$"},
            "label":{"type":"string","minLength":1,"maxLength":2},
            "items":{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":2}
        },"required":["count","ratio","code","label","items"],"additionalProperties":false}));
        let args = json!({"count":null,"ratio":0.5,"code":"CA","label":"🦌é","items":[1,2]});
        assert_eq!(t.call("check", &args).unwrap().arguments, args);
        for (key, bad) in [
            ("count", json!(-1)),
            ("count", json!(11)),
            ("count", json!(1.5)),
            ("ratio", json!(0)),
            ("ratio", json!(1)),
            ("ratio", json!(0.3)),
            ("code", json!("ca")),
            ("code", json!("XCA")),
            ("label", json!("")),
            ("label", json!("🦌éx")),
            ("items", json!([])),
            ("items", json!([1, 2, 3])),
            ("items", json!(["1"])),
        ] {
            let mut invalid = args.clone();
            invalid[key] = bad;
            assert!(t.call("check", &invalid).is_err(), "accepted {invalid}");
        }
    }
    #[test]
    fn combinators_negation_and_typed_additional_properties_keep_json_schema_semantics() {
        let t = with_schema(json!({"type":"object","properties":{
            "union":{"oneOf":[{"type":"integer","minimum":1},{"type":"string","minLength":2}]},
            "overlap":{"oneOf":[{"type":"integer"},{"type":"number"}]},
            "either":{"anyOf":[{"type":"integer"},{"type":"number"}]},
            "both":{"allOf":[{"type":"integer","minimum":1},{"maximum":3}]},
            "allowed":{"not":{"const":"forbidden"}},
            "extra":{"type":"object","additionalProperties":{"type":"boolean"}},
            "never":false
        },"required":["union"]}));
        for args in [
            json!({"union":2}),
            json!({"union":"ok","either":2,"both":3,"allowed":"yes","extra":{"x":true}}),
        ] {
            assert!(t.call("check", &args).is_ok(), "rejected {args}");
        }
        for args in [
            json!({"union":0}),
            json!({"union":"x"}),
            json!({"union":1,"overlap":2}),
            json!({"union":1,"both":4}),
            json!({"union":1,"allowed":"forbidden"}),
            json!({"union":1,"extra":{"x":1}}),
            json!({"union":1,"never":null}),
        ] {
            assert!(t.call("check", &args).is_err(), "accepted {args}");
        }
    }
    #[test]
    fn defaults_and_formats_are_annotations_without_mutation_or_coercion() {
        let mut t = with_schema(json!({"type":"object","properties":{
            "required":{"type":"integer","default":4},
            "optional":{"type":"boolean","default":true},
            "email":{"type":"string","format":"email"}
        },"required":["required"]}));
        assert!(t.call("check", &json!({})).is_err());
        assert!(t.call("check", &json!({"required":"4"})).is_err());
        let args = json!({"required":4,"email":"annotation only"});
        assert_eq!(t.call("check", &args).unwrap().arguments, args);
        t.choice = Choice::Named("check".into());
        let schema = t.output_schema().unwrap();
        assert!(schema["properties"]["parameters"]["properties"]["email"]
            .get("format")
            .is_none());
        assert_eq!(
            t.definitions[0]["function"]["parameters"]["properties"]["email"]["format"],
            "email"
        );
        assert!(jsonschema::validator_for(&schema)
            .unwrap()
            .is_valid(&json!({"name":"check","parameters":args})));
    }
    #[test]
    fn invalid_schemas_and_nonlocal_references_are_rejected_before_generation() {
        for bad in [
            json!({"minimum": "zero"}),
            json!({"minLength": -1}),
            json!({"multipleOf":0}),
            json!({"pattern":"["}),
            json!({"oneOf":[]}),
            json!({"type":["string","string"]}),
            json!({"$ref":"#/missing"}),
            json!({"$ref":"file:///tmp/schema.json"}),
            json!({"$ref":"https://example.invalid/schema"}),
            json!({"$ref":"#/default","default":{"x-guidance":{"lenient":true}}}),
            json!({"$ref":"#/default","default":{"minimum":2}}),
            json!({"typoMinimum":3}),
        ] {
            let mut r = request();
            r["tools"][0]["function"]["parameters"]["properties"]["city"] = bad;
            assert!(Tooling::from_request(&r, false).is_err(), "accepted {r}");
        }
    }
    #[test]
    fn draft7_local_references_work_without_changing_declarations() {
        let parameters = json!({"$schema":"http://json-schema.org/draft-07/schema#","type":"object",
            "definitions":{"code":{"type":"string","pattern":"^[A-Z]{2}$"}},
            "properties":{"code":{"$ref":"#/definitions/code"},"items":{"type":"array","items":{"type":"integer"},"maxItems":2}},
            "required":["code"],"additionalProperties":false});
        let mut t = with_schema(parameters.clone());
        assert!(t.call("check", &json!({"code":"CA","items":[1,2]})).is_ok());
        assert!(t.call("check", &json!({"code":"ca"})).is_err());
        assert!(t
            .call("check", &json!({"code":"CA","items":[1,2,3]}))
            .is_err());
        t.choice = Choice::Required;
        let wrapper = t.output_schema().unwrap();
        assert_eq!(
            wrapper["properties"]["parameters"]["properties"]["code"]["$ref"],
            "#/properties/parameters/definitions/code"
        );
        let validator = jsonschema::validator_for(&wrapper).unwrap();
        assert!(validator.is_valid(&json!({"name":"check","parameters":{"code":"CA"}})));
        assert!(!validator.is_valid(&json!({"name":"check","parameters":{"code":"ca"}})));
        assert_eq!(
            t.render_definitions()[0]["function"]["parameters"],
            parameters
        );
    }
    #[test]
    fn local_references_rebase_each_branch_and_leave_annotation_objects_unchanged() {
        let parameters = json!({"type":"object","$defs":{"code":{"const":"CA"}},
            "properties":{"code":{"$ref":"#/$defs/code"}},"required":["code"],
            "default":{"$ref":"ordinary data"}});
        let mut r = json!({"tools":[],"tool_choice":"required"});
        for name in ["first", "second"] {
            r["tools"]
                .as_array_mut()
                .unwrap()
                .push(json!({"type":"function","function":{"name":name,"parameters":parameters}}));
        }
        let t = Tooling::from_request(&r, false).unwrap();
        let wrapper = t.output_schema().unwrap();
        let validator = jsonschema::validator_for(&wrapper).unwrap();
        for name in ["first", "second"] {
            assert!(validator.is_valid(&json!({"name":name,"parameters":{"code":"CA"}})));
            assert!(!validator.is_valid(&json!({"name":name,"parameters":{"code":"NV"}})));
        }
        assert_eq!(
            wrapper["anyOf"][0]["properties"]["parameters"]["default"],
            json!({"$ref":"ordinary data"})
        );
    }
    #[test]
    fn unchanged_saved_grok_20_tool_declarations_compile_and_enforce_real_assertions() {
        // Exact saved Grok declaration file from the fizzbuzz-session harness;
        // no schema simplification, renaming, defaults, or tool execution here.
        let tools: Value = serde_json::from_str(include_str!(
            "../tests/fixtures/grok-20-tool-definitions.json"
        ))
        .unwrap();
        assert_eq!(tools.as_array().unwrap().len(), 20);
        let t = Tooling::from_request(&json!({"tools":tools}), false).unwrap();
        assert_eq!(t.validators.len(), 20);
        for (original, rendered) in tools.as_array().unwrap().iter().zip(t.render_definitions()) {
            assert_eq!(
                rendered["function"]["parameters"],
                original["function"]["parameters"]
            );
        }
        for (name, args) in [
            (
                "run_terminal_command",
                json!({"command":"true","description":"test","block_until_ms":null}),
            ),
            ("read_file", json!({"target_file":"main.rs"})),
            ("search_tool", json!({"query":"test","limit":255})),
            ("use_tool", json!({"tool_name":"test","tool_input":{}})),
            ("use_tool", json!({"file":"request.json"})),
            ("todo_write", json!({"todos":[{"id":"a","status":null}]})),
        ] {
            assert_eq!(t.call(name, &args).unwrap().arguments, args);
        }
        for (name, args) in [
            (
                "run_terminal_command",
                json!({"command":"true","description":"test","block_until_ms":-1}),
            ),
            (
                "get_command_or_subagent_output",
                json!({"timeout_ms":3600001}),
            ),
            ("search_tool", json!({"query":"test","limit":256})),
            (
                "use_tool",
                json!({"tool_name":"test","tool_input":{},"file":"request.json"}),
            ),
            ("use_tool", json!({"tool_name":"test","tool_input_file":""})),
            (
                "todo_write",
                json!({"todos":[{"id":"a","status":"invented"}]}),
            ),
        ] {
            assert!(t.call(name, &args).is_err(), "accepted {name}: {args}");
        }
    }
    #[test]
    fn captured_grok_24_tool_declarations_and_flat_responses_compile_unchanged() {
        // Extracted unchanged from the saved main-chat forwarded.tools array.
        let tools: Value = serde_json::from_str(include_str!(
            "../tests/fixtures/grok-24-tool-definitions.json"
        ))
        .unwrap();
        assert_eq!(tools.as_array().unwrap().len(), 24);
        let chat = Tooling::from_request(&json!({"tools":tools}), false).unwrap();
        assert_eq!(chat.validators.len(), 24);
        let flat: Vec<_> = tools
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| {
                let mut function = tool["function"].clone();
                function["type"] = json!("function");
                function
            })
            .collect();
        let responses = Tooling::from_request(&json!({"tools":flat}), true).unwrap();
        assert_eq!(chat.render_definitions(), responses.render_definitions());
        let legacy: Vec<_> = tools
            .as_array()
            .unwrap()
            .iter()
            .map(|tool| tool["function"].clone())
            .collect();
        let legacy = Tooling::from_request(&json!({"functions":legacy}), false).unwrap();
        assert_eq!(chat.render_definitions(), legacy.render_definitions());
    }
    #[test]
    fn envelope_fallback_preserves_name_choice_and_full_argument_postvalidation() {
        let mut t = with_schema(
            json!({"type":"object","properties":{"value":{"type":"string","not":{"const":"forbidden"}}},"required":["value"],"additionalProperties":false}),
        );
        assert!(t.output_envelope_schema().is_none());
        t.choice = Choice::Named("check".into());
        let validator = jsonschema::validator_for(&t.output_envelope_schema().unwrap()).unwrap();
        let bad = json!({"name":"check","parameters":{"value":"forbidden"}});
        assert!(validator.is_valid(&bad));
        assert!(t.parse_output(&bad.to_string()).is_err());
        assert!(!validator.is_valid(&json!({"name":"other","parameters":{}})));
        assert!(!validator.is_valid(&json!({"name":"check","parameters":[]})));
        assert!(t
            .parse_output(r#"{"name":"check","parameters":{"value":"allowed"}}"#)
            .unwrap()
            .is_some());
    }
    #[test]
    fn complete_tagged_llama_dialects_are_validated_without_repair() {
        let t = Tooling::from_request(&request(), false).unwrap();
        for text in [
            r#"{"type":"function","name":"weather","parameters":{"city":"Paris"}}"#,
            r#"<|python_tag|>{"type":"function","function":"weather","parameters":{"city":"Paris"}}"#,
        ] {
            assert_eq!(t.parse_output(text).unwrap().unwrap().name, "weather");
        }
        for text in [
            r#"<|python_tag|>print(1)"#,
            r#"{"type":"other","name":"weather","parameters":{"city":"Paris"}}"#,
            r#"<|python_tag|>{"type":"function","function":"weather","parameters":{"city":4}}"#,
        ] {
            assert!(t.parse_output(text).is_err());
        }
    }
    #[test]
    fn complete_calls_only_and_schema_checked() {
        let t = Tooling::from_request(&request(), false).unwrap();
        assert!(t
            .parse_output(r#"{"name":"weather","parameters":{"city":"Sacramento"}}"#)
            .unwrap()
            .is_some());
        for s in [
            r#"{"name":"weather","parameters":{} }"#,
            r#"{"name":"unknown","parameters":{"city":"x"}}"#,
            r#"{"name":"weather","parameters":{"city":4}}"#,
            r#"{"name":"weather","parameters":{"city":"x","oops":1}}"#,
            r#"{"name":"weather","parameters":{"city":"x"}"#,
        ] {
            assert!(t.parse_output(s).is_err(), "{s}");
        }
    }
    #[test]
    fn required_named_none_and_legacy_choices() {
        let mut r = request();
        r["tool_choice"] = json!("required");
        let t = Tooling::from_request(&r, false).unwrap();
        assert!(t.parse_output("plain text").is_err());
        r["tool_choice"] = json!("none");
        assert!(Tooling::from_request(&r, false)
            .unwrap()
            .parse_output("plain text")
            .unwrap()
            .is_none());
        r["tool_choice"] = json!({"type":"function","function":{"name":"missing"}});
        assert!(Tooling::from_request(&r, false).is_err());
        let functions = request()["tools"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v["function"].clone())
            .collect::<Vec<_>>();
        assert!(
            Tooling::from_request(
                &json!({"functions":functions,"function_call":{"name":"weather"}}),
                false
            )
            .unwrap()
            .legacy
        );
    }
    #[test]
    fn roundtrip_and_unmatched_responses() {
        let t = Tooling::from_request(&request(), false).unwrap();
        let m = vec![
            json!({"role":"assistant","content":null,"model_id":"local-model","tool_calls":[{"id":"call_1","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Sacramento\"}"}}]}),
            json!({"role":"tool","tool_call_id":"call_1","content":"sunny"}),
        ];
        let normalized = messages(&m, &t).unwrap();
        assert!(normalized[0].get("model_id").is_none());
        assert_eq!(
            normalized[0]["tool_calls"][0]["function"]["arguments"]["city"],
            "Sacramento"
        );
        assert!(messages(&m[1..], &t).is_err());
        assert!(messages(&m[..1], &t).is_err());
    }
    #[test]
    fn unsupported_schema_and_parallel_are_explicit_errors() {
        let mut r = request();
        r["tools"][0]["function"]["parameters"]["$ref"] = json!("x");
        assert!(Tooling::from_request(&r, false).is_err());
        r = request();
        r["parallel_tool_calls"] = json!(true);
        assert!(Tooling::from_request(&r, false).is_err());
        for keyword in ["properties", "required", "additionalProperties"] {
            r = request();
            r["tools"][0]["function"]["parameters"]["properties"]["city"] =
                json!({"type":"array","items":{"type":"string"},keyword:17});
            assert!(Tooling::from_request(&r, false).is_err());
        }
    }
    #[test]
    fn auto_choice_does_not_treat_ordinary_json_as_a_tool_call() {
        let t = Tooling::from_request(&request(), false).unwrap();
        for text in [
            r#"{"name":"Alice","age":30}"#,
            r#"{"function":"a mathematical operation"}"#,
            r#"{"function":{"name":"a mathematical operation"}}"#,
        ] {
            assert!(t.parse_output(text).unwrap().is_none(), "{text}");
        }
        assert!(t
            .parse_output(r#"<|python_tag|>{"name":"Alice","age":30}"#)
            .is_err());
        assert!(t
            .parse_output(r#"{"type":"function","name":"weather"}"#)
            .is_err());
    }
    #[test]
    fn ambiguous_or_trailing_argument_json_is_not_repaired() {
        assert!(arguments(&json!(r#"{"city":"x","city":"y"}"#)).is_err());
        assert!(arguments(&json!(r#"{"x":{"a":1,"a":2}}"#)).is_err());
        let t = Tooling::from_request(&request(), false).unwrap();
        assert!(t
            .parse_output(r#"{"name":"weather","parameters":{"city":"x","city":"y"}}"#)
            .is_err());
        assert!(t
            .parse_output(r#"{"name":"weather","parameters":{"city":"x"}} trailing"#)
            .is_err());
    }
}
