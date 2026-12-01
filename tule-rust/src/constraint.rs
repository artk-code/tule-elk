//! Byte-exact JSON-schema constraints for the native decoder.
//!
//! The trie uses decoded GGUF token bytes, not token spellings or vocabulary IDs
//! as BPE ranks. We deliberately disable canonical-token fast-forwarding: the
//! grammar filters complete candidate tokens and the model evaluates every token.
//! No foreign inference library, grammar fetcher, or output repair is involved.

use crate::tokenizer::Tokenizer;
use llguidance::{
    api::{GrammarWithLexer, StopReason, TopLevelGrammar},
    Matcher, ParserFactory,
};
use serde_json::Value;
use std::{io, sync::Arc};
use toktrie::{ApproximateTokEnv, SimpleVob, TokEnv, TokRxInfo, TokTrie};

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// Inspect schema positions rather than instance values: a property or a const
/// object may legitimately contain the literal key "x-guidance". Nested schemas
/// must never switch the compiler into lenient or otherwise extended modes.
fn reject_schema_extensions(schema: &Value) -> io::Result<()> {
    let mut pending = vec![schema];
    while let Some(schema) = pending.pop() {
        let Some(object) = schema.as_object() else {
            continue;
        };
        if object.contains_key("x-guidance") {
            return Err(invalid("x-guidance schema extensions are unsupported"));
        }
        for (key, value) in object {
            match key.as_str() {
                "properties" | "patternProperties" | "$defs" | "definitions"
                | "dependentSchemas" | "dependencies" => {
                    if let Some(schemas) = value.as_object() {
                        pending.extend(schemas.values());
                    }
                }
                "allOf" | "anyOf" | "oneOf" | "prefixItems" => {
                    if let Some(schemas) = value.as_array() {
                        pending.extend(schemas);
                    }
                }
                "items" => {
                    if let Some(schemas) = value.as_array() {
                        pending.extend(schemas);
                    } else {
                        pending.push(value);
                    }
                }
                "additionalProperties"
                | "unevaluatedProperties"
                | "additionalItems"
                | "unevaluatedItems"
                | "contains"
                | "propertyNames"
                | "not"
                | "if"
                | "then"
                | "else"
                | "contentSchema" => pending.push(value),
                _ => {}
            }
        }
    }
    Ok(())
}

/// llguidance follows JSON Schema's convention of treating unknown names as
/// annotations. Our API instead rejects unsupported keywords so that a misspelled
/// assertion cannot silently weaken a requested constraint. This is a supported
/// Draft 7 / 2020-12 subset, not a general metaschema validator. Draft-specific
/// assertions are rejected under the other draft rather than silently ignored.
pub(crate) fn validate_schema_keywords(schema: &Value) -> io::Result<()> {
    let root = schema;
    let mut pending = vec![(schema, 0usize, false)];
    let mut visited = 0usize;
    let mut positions = std::collections::HashSet::new();
    let mut references = Vec::new();
    while let Some((schema, depth, inherited_draft7)) = pending.pop() {
        positions.insert(schema as *const Value as usize);
        visited += 1;
        if depth > 64 || visited > 50_000 {
            return Err(invalid("JSON schema exceeds nesting or node limits"));
        }
        if schema.is_boolean() {
            continue;
        }
        let object = schema
            .as_object()
            .ok_or_else(|| invalid("subschema must be an object or boolean"))?;
        let draft7 = match object.get("$schema").and_then(Value::as_str) {
            Some(
                "http://json-schema.org/draft-07/schema"
                | "http://json-schema.org/draft-07/schema#"
                | "https://json-schema.org/draft-07/schema"
                | "https://json-schema.org/draft-07/schema#",
            ) => true,
            Some(
                "https://json-schema.org/draft/2020-12/schema"
                | "https://json-schema.org/draft/2020-12/schema#",
            ) => false,
            Some(_) => {
                return Err(invalid(
                    "only the JSON Schema Draft 7 and 2020-12 subsets are supported",
                ))
            }
            None if object.contains_key("$schema") => {
                return Err(invalid("schema $schema must be a supported draft URI"))
            }
            None => inherited_draft7,
        };
        // Draft 7 ignores assertion siblings of $ref, while the grammar compiler
        // can intersect them. Reject that combination rather than change meaning.
        if draft7
            && object.contains_key("$ref")
            && object.keys().any(|key| {
                !matches!(
                    key.as_str(),
                    "$ref"
                        | "$schema"
                        | "definitions"
                        | "title"
                        | "description"
                        | "$comment"
                        | "default"
                        | "examples"
                        | "readOnly"
                        | "writeOnly"
                        | "deprecated"
                )
            })
        {
            return Err(invalid("Draft 7 $ref assertion siblings are unsupported"));
        }
        for (key, value) in object {
            if draft7 && matches!(key.as_str(), "$defs" | "prefixItems") {
                return Err(invalid(
                    "$defs and prefixItems require the Draft 2020-12 subset",
                ));
            }
            match key.as_str() {
                "type" => {
                    let types = if let Some(types) = value.as_array() {
                        types.as_slice()
                    } else {
                        std::slice::from_ref(value)
                    };
                    let mut seen = std::collections::HashSet::new();
                    if types.is_empty()
                        || types.iter().any(|v| {
                            !matches!(
                                v.as_str(),
                                Some(
                                    "null"
                                        | "boolean"
                                        | "integer"
                                        | "number"
                                        | "string"
                                        | "array"
                                        | "object"
                                )
                            ) || !seen.insert(v.as_str())
                        })
                    {
                        return Err(invalid(
                            "schema type must name one or more distinct JSON types",
                        ));
                    }
                }
                "const" | "default" => {}
                "enum" => {
                    if value.as_array().is_none_or(|values| values.is_empty()) {
                        return Err(invalid("schema enum must be a nonempty array"));
                    }
                }
                "properties" | "patternProperties" | "$defs" | "definitions" => {
                    let schemas = value.as_object().ok_or_else(|| {
                        invalid("schema property and definition maps must be objects")
                    })?;
                    pending.extend(schemas.values().map(|v| (v, depth + 1, draft7)));
                }
                "required" => {
                    let names = value.as_array().ok_or_else(|| {
                        invalid("schema required must be an array of distinct strings")
                    })?;
                    let mut seen = std::collections::HashSet::new();
                    if names
                        .iter()
                        .any(|v| v.as_str().is_none() || !seen.insert(v.as_str()))
                    {
                        return Err(invalid(
                            "schema required must be an array of distinct strings",
                        ));
                    }
                }
                "additionalProperties" | "not" => pending.push((value, depth + 1, draft7)),
                "items" => {
                    if value.is_array() {
                        return Err(invalid("tuple-form items is unsupported; use the Draft 2020-12 prefixItems subset"));
                    }
                    pending.push((value, depth + 1, draft7));
                }
                "allOf" | "anyOf" | "oneOf" | "prefixItems" => {
                    let schemas = value.as_array().filter(|values| !values.is_empty()).ok_or_else(|| invalid("schema combinators and prefixItems must be nonempty arrays of schemas"))?;
                    pending.extend(schemas.iter().map(|v| (v, depth + 1, draft7)));
                }
                "minLength" | "maxLength" | "minItems" | "maxItems" | "minProperties"
                | "maxProperties" => {
                    if value.as_u64().is_none() {
                        return Err(invalid("schema size bounds must be nonnegative integers"));
                    }
                }
                "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => {
                    if value.as_f64().is_none_or(|n| !n.is_finite()) {
                        return Err(invalid("schema numeric bounds must be finite numbers"));
                    }
                }
                "multipleOf" => {
                    if value.as_f64().is_none_or(|n| !n.is_finite() || n <= 0.0) {
                        return Err(invalid(
                            "schema multipleOf must be a positive finite number",
                        ));
                    }
                }
                "pattern" | "format" | "title" | "description" | "$comment" => {
                    if !value.is_string() {
                        return Err(invalid(
                            "schema pattern, format and text annotations must be strings",
                        ));
                    }
                }
                "deprecated" | "readOnly" | "writeOnly" => {
                    if !value.is_boolean() {
                        return Err(invalid("schema boolean annotations must be booleans"));
                    }
                }
                "examples" => {
                    if !value.is_array() {
                        return Err(invalid("schema examples must be an array"));
                    }
                }
                "$ref" => {
                    if value.as_str().is_none_or(|reference| {
                        reference.contains('%') || reference != "#" && !reference.starts_with("#/")
                    }) {
                        return Err(invalid(
                            "schema $ref must be a local JSON pointer without URI percent escapes",
                        ));
                    }
                    references.push(value.as_str().unwrap());
                }
                "$schema" => {}
                _ => return Err(invalid("unsupported JSON schema keyword")),
            }
        }
    }
    for reference in references {
        // Only schema locations have passed the explicit keyword gate. Without
        // this check, a ref into default/const data could hide an unsupported
        // assertion or compiler extension from both validation and normalization.
        let target = root
            .pointer(&reference[1..])
            .ok_or_else(|| invalid("schema $ref target does not exist"))?;
        if !positions.contains(&(target as *const Value as usize)) {
            return Err(invalid(
                "schema $ref must target a declared schema location",
            ));
        }
    }
    Ok(())
}

/// Shared tokenizer trie and vocabulary slices. Parsers and their token masks are request-local.
pub(crate) struct ConstraintFactory {
    factory: ParserFactory,
    eos_tokens: Arc<[u32]>,
    think_end_token: Option<u32>,
}

impl ConstraintFactory {
    pub(crate) fn new(tokenizer: &Tokenizer) -> io::Result<Self> {
        let vocab_size = u32::try_from(tokenizer.vocab_size())
            .map_err(|_| invalid("constraint vocabulary is too large"))?;
        let mut pieces = Vec::with_capacity(vocab_size as usize);
        let mut eos_tokens = Vec::new();
        let mut think_end_token = None;
        for id in 0..vocab_size {
            let mut bytes = tokenizer.token_bytes(id)?;
            if tokenizer.is_special(id) {
                if bytes == b"</think>" {
                    think_end_token = Some(id);
                }
                // llguidance distinguishes controls from literal text by this
                // marker. In particular a JSON string cannot generate a chat
                // delimiter by selecting its single control-token ID.
                bytes.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
            }
            pieces.push(bytes);
            if tokenizer.is_eog(id) {
                eos_tokens.push(id);
            }
        }
        let primary_eos = tokenizer
            .eos_token_id()
            .filter(|id| eos_tokens.contains(id))
            .or_else(|| eos_tokens.first().copied())
            .ok_or_else(|| invalid("JSON constraints require an end-of-generation token"))?;
        eos_tokens.sort_unstable();
        eos_tokens.retain(|id| *id != primary_eos);
        eos_tokens.insert(0, primary_eos);
        let mut info = TokRxInfo::new(vocab_size, primary_eos);
        info.tok_bos = tokenizer.bos_token_id();
        let trie = TokTrie::from(&info, &pieces).with_eos_tokens(&eos_tokens);
        // ApproximateTokEnv labels its optional greedy tokenization as
        // noncanonical. Matcher starts with no prompt; without fast-forwarding
        // it uses the exact trie alone to recognize candidate token bytes.
        let env: TokEnv = Arc::new(ApproximateTokEnv::new(trie));
        let mut factory = ParserFactory::new_simple(&env)
            .map_err(|_| invalid("could not construct JSON constraint tokenizer"))?;
        factory.quiet();
        factory.limits_mut().verbose_errors = false;
        Ok(Self {
            factory,
            eos_tokens: eos_tokens.into(),
            think_end_token,
        })
    }
}

/// A request-local grammar state. Apply the mask before sampling, then accept
/// precisely the token that was sampled. EOS is allowed only in accepting states.
pub struct JsonConstraint {
    matcher: Matcher,
    vocab_size: usize,
    eos_tokens: Arc<[u32]>,
    last_mask: Option<SimpleVob>,
    finished: bool,
}

impl JsonConstraint {
    pub fn new(tokenizer: &Tokenizer, schema: Value) -> io::Result<Self> {
        Self::for_generation(tokenizer, schema, false)
    }

    pub(crate) fn for_generation(tokenizer: &Tokenizer, schema: Value, glm_thinking: bool) -> io::Result<Self> {
        Self::for_channels(tokenizer, schema, glm_thinking, None)
    }

    pub(crate) fn for_channels(tokenizer: &Tokenizer, schema: Value, glm_thinking: bool, qwen: Option<(Option<u32>, u32)>) -> io::Result<Self> {
        // Disallow compiler extensions that can opt out of schema enforcement.
        // With the dependency's `referencing` feature disabled, refs are local
        // only, and no network retriever is present.
        reject_schema_extensions(&schema)?;
        validate_schema_keywords(&schema)?;
        if !schema.is_object() && !schema.is_boolean() {
            return Err(invalid("JSON schema must be an object or boolean"));
        }
        let shared = tokenizer.constraint_factory()?;
        let mut grammar = TopLevelGrammar::from_json_schema(schema);
        if glm_thinking {
            // A reasoning example may contain JSON or tool markup. Only the first closing
            // delimiter starts the answer, including when it shares a BPE token with JSON.
            let special = shared.think_end_token.map_or_else(String::new, |id| format!(" | TEXT <[{id}]>"));
            let prefix = format!(
                r#"start: thought @answer
thought: THROUGH_END{special}
TEXT: /(?s:.*)/ & ~/(?s:.*)<\/think>(?s:.*)/
THROUGH_END: TEXT "</think>"
"#,
            );
            grammar.grammars[0].name = Some("answer".into());
            grammar.grammars.insert(0, GrammarWithLexer::from_lark(prefix));
        }
        if let Some((open, close)) = qwen {
            // Dedicated control IDs delimit Qwen thinking. Ordinary bytes spelling
            // the same tags inside reasoning or JSON retain their literal meaning.
            let prefix = match open {
                Some(open) => format!("start: thought? @answer\nthought: <[{open}]> TEXT <[{close}]>\nTEXT: /(?s:.*)/\n"),
                None => format!("start: TEXT <[{close}]> @answer\nTEXT: /(?s:.*)/\n"),
            };
            grammar.grammars[0].name = Some("answer".into());
            grammar.grammars.insert(0, GrammarWithLexer::from_lark(prefix));
        }
        let parser = shared.factory
            .create_parser(grammar)
            .map_err(|_| {
                invalid("JSON schema is invalid, unsupported, or exceeds grammar limits")
            })?;
        Ok(Self {
            matcher: Matcher::new(Ok(parser)),
            vocab_size: tokenizer.vocab_size(),
            eos_tokens: shared.eos_tokens.clone(),
            last_mask: None,
            finished: false,
        })
    }

    /// Set every disallowed logit to negative infinity before any sampling
    /// filter. An impossible grammar or exhausted model support is an error.
    pub fn mask_logits(&mut self, logits: &mut [f32]) -> io::Result<()> {
        // Failed mask attempts cannot leave a stale mask available to accept().
        self.last_mask = None;
        if self.finished {
            return Err(invalid("JSON constraint has already consumed EOS"));
        }
        if logits.len() != self.vocab_size {
            return Err(invalid("logit count differs from constraint vocabulary"));
        }
        if logits.iter().any(|x| x.is_nan() || *x == f32::INFINITY) {
            return Err(invalid(
                "constraint logits contain NaN or positive infinity",
            ));
        }
        self.check_stopped_state()?;
        let mask = self
            .matcher
            .compute_mask_or_eos()
            .map_err(|_| invalid("JSON constraint could not produce a valid token mask"))?;
        if !(0..self.vocab_size).any(|id| mask.is_allowed(id as u32) && logits[id].is_finite()) {
            return Err(invalid("JSON constraint has no allowed finite model logit"));
        }
        for (id, logit) in logits.iter_mut().enumerate() {
            if !mask.is_allowed(id as u32) {
                *logit = f32::NEG_INFINITY;
            }
        }
        self.last_mask = Some(mask);
        Ok(())
    }

    /// Advance only by a token allowed by the most recently computed mask.
    /// A failed out-of-mask call does not consume bytes or modify parser state.
    pub fn accept(&mut self, token: u32) -> io::Result<()> {
        if self.finished {
            return Err(invalid("JSON constraint has already consumed EOS"));
        }
        let mask = self
            .last_mask
            .as_ref()
            .ok_or_else(|| invalid("compute a JSON constraint mask before accepting a token"))?;
        if token as usize >= self.vocab_size || !mask.is_allowed(token) {
            return Err(invalid("sampled token is outside the JSON constraint mask"));
        }
        self.last_mask = None;
        let eos = self.eos_tokens.contains(&token);
        self.check_stopped_state()?;
        if eos
            && !self
                .matcher
                .is_accepting()
                .map_err(|_| invalid("JSON parser could not verify completion"))?
        {
            return Err(invalid(
                "JSON constraint cannot consume EOS before completion",
            ));
        }
        // A completed JSON document can already put Matcher in NoExtension
        // state. compute_mask_or_eos then returns only EOG tokens; consuming EOS
        // locally avoids trying to advance an already stopped parser.
        if self.matcher.is_stopped() {
            if !eos {
                return Err(invalid("JSON parser stopped before the sampled token"));
            }
        } else {
            self.matcher
                .consume_token(token)
                .map_err(|_| invalid("sampled token could not advance the JSON constraint"))?;
        }
        if eos {
            self.finished = true;
        }
        Ok(())
    }

    /// The upstream convenience method returns EOS for every stopped reason.
    /// Only successful, accepting completion can become an EOS-only mask here;
    /// parser errors, resource limits, and cancellation stay terminal errors.
    fn check_stopped_state(&mut self) -> io::Result<()> {
        match self.matcher.stop_reason() {
            StopReason::NotStopped => Ok(()),
            StopReason::NoExtension | StopReason::EndOfSentence => {
                if self.matcher.is_accepting().unwrap_or(false) {
                    Ok(())
                } else {
                    Err(invalid(
                        "JSON parser stopped without accepting a complete value",
                    ))
                }
            }
            _ => Err(invalid(
                "JSON constraint stopped because of an error, limit, or cancellation",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::Value as Meta;
    use serde_json::json;
    use std::collections::BTreeMap;

    const EOS: u32 = 256;
    const EOT: u32 = 257;
    const CONTROL: u32 = 258;
    const EMPTY_OBJECT: u32 = 259;
    const OBJECT_WITH_SUFFIX: u32 = 261;
    const EOM: u32 = 262;
    const ALTERNATE_STOP: u32 = 263;
    const EOGS: [u32; 4] = [EOS, EOT, EOM, ALTERNATE_STOP];
    const THINK_END: u32 = 264;
    const THINK_END_AND_OBJECT_START: u32 = 265;
    const VOCAB_SIZE: usize = 266;

    fn tokenizer() -> Tokenizer {
        // Llama byte-Unicode alphabet, with byte-only normal vocabulary: each
        // grammar test exercises the production GGUF adapter and UTF-8 fragments.
        let mut extra = 256;
        let mut tokens = (0..=255u32)
            .map(|b| {
                let c = if matches!(b, 33..=126 | 161..=172 | 174..=255) {
                    char::from_u32(b).unwrap()
                } else {
                    let c = char::from_u32(extra).unwrap();
                    extra += 1;
                    c
                };
                Meta::String(c.to_string())
            })
            .collect::<Vec<_>>();
        tokens.extend(
            [
                "<|end_of_text|>",
                "<|eot_id|>",
                "<|python_tag|>",
                "{}",
                "}x",
                "{}x",
                "<|eom_id|>",
                "<|alternate_stop|>",
                "</think>",
                ">{",
            ]
            .map(|s| Meta::String(s.into())),
        );
        let mut types = vec![Meta::Unsigned(1); 256];
        types.extend(vec![Meta::Unsigned(3); 3]);
        types.extend(vec![Meta::Unsigned(1); 3]);
        types.extend(vec![Meta::Unsigned(3); 2]);
        types.extend([Meta::Unsigned(4), Meta::Unsigned(1)]);
        Tokenizer::from_metadata(&BTreeMap::from([
            ("tokenizer.ggml.model".into(), Meta::String("gpt2".into())),
            (
                "tokenizer.ggml.pre".into(),
                Meta::String("llama-bpe".into()),
            ),
            ("tokenizer.ggml.tokens".into(), Meta::Array(tokens)),
            ("tokenizer.ggml.token_type".into(), Meta::Array(types)),
            (
                "tokenizer.ggml.merges".into(),
                Meta::Array(
                    ["{ }", "} x", "{} x", "{ }x", "> {"]
                        .map(|s| Meta::String(s.into()))
                        .to_vec(),
                ),
            ),
            (
                "tokenizer.ggml.eos_token_id".into(),
                Meta::Unsigned(EOS as u64),
            ),
            (
                "tokenizer.ggml.eom_token_id".into(),
                Meta::Unsigned(ALTERNATE_STOP as u64),
            ),
        ]))
        .unwrap()
    }

    fn logits() -> Vec<f32> {
        vec![0.0; VOCAB_SIZE]
    }

    fn feed(constraint: &mut JsonConstraint, text: &str) {
        for byte in text.bytes() {
            let mut scores = logits();
            constraint.mask_logits(&mut scores).unwrap();
            assert!(scores[byte as usize].is_finite(), "rejected byte {byte}");
            constraint.accept(byte as u32).unwrap();
        }
    }

    #[test]
    fn concurrent_constraints_share_one_tokenizer_factory_and_isolate_matchers() {
        let t = tokenizer();
        let barrier = std::sync::Barrier::new(2);
        let create = |schema| {
            barrier.wait();
            JsonConstraint::new(&t, schema).unwrap()
        };
        let (mut object, mut array) = std::thread::scope(|scope| {
            let first = scope.spawn(|| create(json!({"type":"object"})));
            let second = scope.spawn(|| create(json!({"type":"array"})));
            (first.join().unwrap(), second.join().unwrap())
        });
        assert!(Arc::ptr_eq(&object.eos_tokens, &array.eos_tokens));
        let mut independent = JsonConstraint::new(&tokenizer(), json!({"type":"object"})).unwrap();
        assert!(!Arc::ptr_eq(&object.eos_tokens, &independent.eos_tokens));

        let mut scores = logits();
        object.mask_logits(&mut scores).unwrap();
        assert!(object.accept(b'[' as u32).is_err());
        array.mask_logits(&mut logits()).unwrap();
        assert!(array.accept(b'{' as u32).is_err());
        feed(&mut object, "{");
        feed(&mut array, "[1]");
        feed(&mut independent, "{}");
        feed(&mut object, "}");
        for constraint in [&mut array, &mut independent, &mut object] {
            constraint.mask_logits(&mut logits()).unwrap();
            constraint.accept(EOS).unwrap();
        }
    }

    #[test]
    fn explicit_thinking_enforces_the_call_after_the_first_closing_delimiter() {
        let tokenizer = tokenizer();
        let schema = json!({"const":{"name":"write"}});
        for ending in 0..3 {
            let mut c = JsonConstraint::for_generation(&tokenizer, schema.clone(), true).unwrap();
            feed(&mut c, "analyse\n <tool_call>unused</tool_call> </thinX <<");
            let mut scores = logits();
            c.mask_logits(&mut scores).unwrap();
            assert!(EOGS.iter().all(|&e| scores[e as usize] == f32::NEG_INFINITY));
            let rest = match ending {
                0 => {
                    assert!(scores[THINK_END as usize].is_finite());
                    c.accept(THINK_END).unwrap();
                    r#"{"name":"write"}"#
                }
                1 => {
                    feed(&mut c, "</think>");
                    r#"{"name":"write"}"#
                }
                _ => {
                    feed(&mut c, "</think");
                    let mut scores = logits();
                    c.mask_logits(&mut scores).unwrap();
                    assert!(scores[THINK_END_AND_OBJECT_START as usize].is_finite());
                    c.accept(THINK_END_AND_OBJECT_START).unwrap();
                    r#""name":"write"}"#
                }
            };
            let mut scores = logits();
            c.mask_logits(&mut scores).unwrap();
            assert!(!scores[b'X' as usize].is_finite());
            assert!(!scores[THINK_END as usize].is_finite());
            assert!(EOGS.iter().all(|&e| !scores[e as usize].is_finite()));
            feed(&mut c, rest);
            let mut scores = logits();
            c.mask_logits(&mut scores).unwrap();
            c.accept(EOS).unwrap();
        }
    }

    #[test]
    fn enforces_known_tool_and_argument_schema_until_eog() {
        let t = tokenizer();
        let mut c = JsonConstraint::new(
            &t,
            json!({
                "type":"object", "properties": {
                    "name":{"const":"get_weather"},
                    "parameters":{"type":"object", "properties":{
                        "city":{"enum":["Paris", "東京"]}
                    }, "required":["city"], "additionalProperties":false}
                }, "required":["name","parameters"], "additionalProperties":false
            }),
        )
        .unwrap();
        let mut scores = logits();
        c.mask_logits(&mut scores).unwrap();
        for forbidden in [EOS, EOT, CONTROL, b'[' as u32] {
            assert_eq!(scores[forbidden as usize], f32::NEG_INFINITY);
            assert!(c.accept(forbidden).is_err());
        }
        feed(
            &mut c,
            "{\"name\":\"get_weather\",\"parameters\":{\"city\":\"",
        );
        let mut scores = logits();
        c.mask_logits(&mut scores).unwrap();
        assert_eq!(scores[b'L' as usize], f32::NEG_INFINITY);
        assert!(scores[b'P' as usize].is_finite());
        feed(&mut c, "Paris\"}}");
        let mut scores = logits();
        c.mask_logits(&mut scores).unwrap();
        assert!(scores[EOS as usize].is_finite());
        assert!(scores[EOT as usize].is_finite());
        assert_eq!(scores[CONTROL as usize], f32::NEG_INFINITY);
        c.accept(EOT).unwrap();
        assert!(c.mask_logits(&mut logits()).is_err());
        assert!(c.accept(EOS).is_err());
    }

    #[test]
    fn recognizes_split_utf8_and_blocks_control_tokens_inside_strings() {
        let mut c = JsonConstraint::new(&tokenizer(), json!({"const":"東京"})).unwrap();
        feed(&mut c, "\"");
        let mut scores = logits();
        c.mask_logits(&mut scores).unwrap();
        assert_eq!(scores[CONTROL as usize], f32::NEG_INFINITY);
        assert_eq!(scores[255], f32::NEG_INFINITY);
        feed(&mut c, "東京\"");
        c.mask_logits(&mut logits()).unwrap();
        c.accept(EOS).unwrap();
    }

    #[test]
    fn validates_all_bytes_of_merged_tokens_and_rejects_trailing_garbage() {
        let mut c = JsonConstraint::new(
            &tokenizer(),
            json!({
                "type":"object", "additionalProperties":false
            }),
        )
        .unwrap();
        let mut scores = logits();
        c.mask_logits(&mut scores).unwrap();
        assert!(scores[EMPTY_OBJECT as usize].is_finite());
        assert_eq!(scores[OBJECT_WITH_SUFFIX as usize], f32::NEG_INFINITY);
        assert!(c.accept(OBJECT_WITH_SUFFIX).is_err());
        c.accept(EMPTY_OBJECT).unwrap();
        c.mask_logits(&mut logits()).unwrap();
        c.accept(EOS).unwrap();
    }

    #[test]
    fn every_eog_is_blocked_until_complete_and_can_finish_once() {
        let t = tokenizer();
        for ending in EOGS {
            assert!(t.is_eog(ending));
            let mut c = JsonConstraint::new(&t, json!({"const":{"ok":true}})).unwrap();
            for prefix in ["", "{", "\"ok\":", "true"] {
                feed(&mut c, prefix);
                let mut scores = logits();
                c.mask_logits(&mut scores).unwrap();
                for early in EOGS {
                    assert_eq!(scores[early as usize], f32::NEG_INFINITY);
                    assert!(c.accept(early).is_err());
                }
            }
            feed(&mut c, "}");
            let mut scores = logits();
            c.mask_logits(&mut scores).unwrap();
            for allowed in EOGS {
                assert!(scores[allowed as usize].is_finite());
            }
            c.accept(ending).unwrap();
            assert!(c.accept(ending).is_err());
            assert!(c.mask_logits(&mut logits()).is_err());
        }
    }

    #[test]
    fn accepts_eog_from_accepting_number_that_could_still_continue() {
        let mut c = JsonConstraint::new(&tokenizer(), json!({"type":"number"})).unwrap();
        feed(&mut c, "1");
        assert!(!c.matcher.is_stopped());
        c.mask_logits(&mut logits()).unwrap();
        c.accept(EOT).unwrap();
    }

    #[test]
    fn schema_extensions_are_rejected_recursively_but_instance_keys_are_allowed() {
        let t = tokenizer();
        for schema in [
            json!({"anyOf":[{"type":"string", "x-guidance":{"lenient":true}}]}),
            json!({"type":"object", "properties":{"value":{"x-guidance":{}}}}),
            json!({"type":"array", "items":{"anyOf":[{"x-guidance":{}}]}}),
            json!({"$defs":{"hidden":{"x-guidance":{}}}, "$ref":"#/$defs/hidden"}),
            json!({"additionalProperties":{"x-guidance":{}}}),
            json!({"prefixItems":[{"x-guidance":{}}]}),
        ] {
            assert!(JsonConstraint::new(&t, schema)
                .err()
                .unwrap()
                .to_string()
                .contains("x-guidance"));
        }
        let mut c = JsonConstraint::new(
            &t,
            json!({
                "type":"object", "properties":{"x-guidance":{"const":"ordinary data"}},
                "required":["x-guidance"], "additionalProperties":false
            }),
        )
        .unwrap();
        feed(&mut c, "{\"x-guidance\":\"ordinary data\"}");
        c.mask_logits(&mut logits()).unwrap();
        c.accept(EOS).unwrap();
        assert!(JsonConstraint::new(&t, json!({"const":{"x-guidance":true}})).is_ok());
    }

    #[test]
    fn mask_errors_invalidate_stale_masks_and_parser_failure_is_not_completion() {
        let mut c = JsonConstraint::new(&tokenizer(), json!({"type":"object"})).unwrap();
        c.mask_logits(&mut logits()).unwrap();
        assert!(c.mask_logits(&mut [0.0; 1]).is_err());
        assert!(c.accept(b'{' as u32).is_err());
        // Simulate a lower-level parser failure; convenience EOS handling must
        // never turn an error state into a valid completed JSON response.
        assert!(c.matcher.consume_token(b']' as u32).is_err());
        let mut scores = logits();
        assert!(c.mask_logits(&mut scores).is_err());
        assert!(c.accept(EOS).is_err());
        assert!(c.last_mask.is_none());
    }

    #[test]
    fn unsupported_keywords_drafts_and_mistyped_assertions_fail_explicitly() {
        let t = tokenizer();
        for schema in [
            json!({"typoMinLength":5}),
            json!({"type":"string", "minLenght":5}),
            json!({"type":"object", "properties":{"name":{"typoMinLength":5}}}),
            json!({"anyOf":[{"type":"string", "inventedAssertion":true}]}),
            json!({"$defs":{"unused":{"unknownAssertion":true}}}),
            json!({"$schema":"http://json-schema.org/draft-07/schema#", "$defs":{"value":{"type":"string"}}}),
            json!({"$schema":"http://json-schema.org/draft-07/schema#", "properties":{"nested":{"prefixItems":[true]}}}),
            json!({"$schema":"http://json-schema.org/draft-07/schema#", "$ref":"#/definitions/value", "type":"string", "definitions":{"value":true}}),
            json!({"type":"array", "additionalItems":false}),
            json!({"$schema":"http://json-schema.org/draft-07/schema#", "type":"array", "items":[{"type":"integer"}]}),
            json!({"$schema":"https://example.invalid/new-draft/schema"}),
            json!({"type":"string", "minLength":"five"}),
            json!({"type":"object", "properties":[]}),
            json!({"type":"object", "required":["name","name"]}),
            json!({"type":"array", "items":[{"type":"integer"}]}),
            json!({"type":[]}),
            json!({"type":["string","string"]}),
            json!({"type":"imaginary"}),
            json!({"enum":[]}),
            json!({"multipleOf":0}),
            json!({"anyOf":[]}),
            json!({"uniqueItems":true}),
        ] {
            assert!(
                JsonConstraint::new(&t, schema.clone()).is_err(),
                "accepted {schema}"
            );
        }
    }

    #[test]
    fn draft7_embedded_tool_refs_preserve_assertions() {
        let t = tokenizer();
        let parameters = json!({
            "$schema":"http://json-schema.org/draft-07/schema#", "type":"object",
            "definitions":{"code":{"const":"CA"}},
            "properties":{
                "code":{"$ref":"#/definitions/code"},
                "items":{"type":"array", "items":{"type":"integer"}, "maxItems":2}
            }, "required":["code","items"], "additionalProperties":false
        });
        let tooling = crate::tool_calls::Tooling::from_request(
            &json!({
                "tools":[{"type":"function","function":{"name":"check","parameters":parameters}}],
                "tool_choice":"required"
            }),
            false,
        )
        .unwrap();
        let mut c = JsonConstraint::new(&t, tooling.output_schema().unwrap()).unwrap();
        feed(&mut c, "{\"name\":\"check\",\"parameters\":{\"code\":\"C");
        let mut scores = logits();
        c.mask_logits(&mut scores).unwrap();
        assert_eq!(scores[b'N' as usize], f32::NEG_INFINITY);
        assert!(scores[b'A' as usize].is_finite());
        feed(&mut c, "A\",\"items\":[1,2");
        let mut scores = logits();
        c.mask_logits(&mut scores).unwrap();
        assert_eq!(scores[b',' as usize], f32::NEG_INFINITY);
        feed(&mut c, "]}}");
        c.mask_logits(&mut logits()).unwrap();
        c.accept(EOS).unwrap();
    }

    #[test]
    fn tool_formats_are_annotations_in_both_full_and_envelope_grammars() {
        let t = tokenizer();
        let tooling = crate::tool_calls::Tooling::from_request(&json!({
            "tools":[{"type":"function","function":{"name":"check","parameters":{
                "type":"object","properties":{"email":{"type":"string","format":"email"},
                "vendor":{"type":"string","format":"uint64"}},"required":["email","vendor"],"additionalProperties":false
            }}}],"tool_choice":{"type":"function","function":{"name":"check"}}
        }),false).unwrap();
        let output =
            r#"{"name":"check","parameters":{"email":"ordinary","vendor":"also ordinary"}}"#;
        for schema in [
            tooling.output_schema().unwrap(),
            tooling.output_envelope_schema().unwrap(),
        ] {
            let mut c = JsonConstraint::new(&t, schema).unwrap();
            feed(&mut c, output);
            c.mask_logits(&mut logits()).unwrap();
            c.accept(EOS).unwrap();
        }
        assert!(tooling.parse_output(output).unwrap().is_some());
        // The structured JSON endpoint keeps its own format assertions.
        let mut c = JsonConstraint::new(&t, json!({"type":"string","format":"uuid"})).unwrap();
        feed(&mut c, "\"");
        let mut scores = logits();
        c.mask_logits(&mut scores).unwrap();
        assert_eq!(scores[b'n' as usize], f32::NEG_INFINITY);
    }

    #[test]
    fn refs_cannot_hide_unknown_keywords_inside_annotation_values() {
        for schema in [
            json!({"$ref":"#/default","default":{"x-guidance":{"lenient":true}}}),
            json!({"$ref":"#/const","const":{"typoMinLength":3}}),
            json!({"$ref":"#/$defs/value%20name","$defs":{"value name":{"type":"string"}}}),
        ] {
            assert!(JsonConstraint::new(&tokenizer(), schema).is_err());
        }
    }

    #[test]
    fn local_refs_and_annotation_data_preserve_literal_instance_keys() {
        let t = tokenizer();
        let mut c = JsonConstraint::new(
            &t,
            json!({
                "$schema":"https://json-schema.org/draft/2020-12/schema",
                "$defs":{"answer":{"const":{"typoMinLength":42, "x-guidance":true}}},
                "$ref":"#/$defs/answer",
                "title":"Answer", "description":"Arbitrary instance keys are data",
                "$comment":"Compiler options remain forbidden in schema positions",
                "deprecated":false, "readOnly":true, "writeOnly":false,
                "default":{"unknownDataKey":false}, "examples":[{"x-guidance":{"lenient":true}}]
            }),
        )
        .unwrap();
        feed(&mut c, "{\"typoMinLength\":42,\"x-guidance\":true}");
        c.mask_logits(&mut logits()).unwrap();
        c.accept(EOS).unwrap();
    }

    #[test]
    fn requires_masks_and_rejects_invalid_logits_and_unsupported_schemas() {
        let t = tokenizer();
        let mut c = JsonConstraint::new(&t, json!({"type":"object"})).unwrap();
        assert!(c.accept(b'{' as u32).is_err());
        assert!(c.mask_logits(&mut [0.0; 10]).is_err());
        assert!(c.mask_logits(&mut vec![f32::NAN; VOCAB_SIZE]).is_err());
        assert!(c
            .mask_logits(&mut vec![f32::NEG_INFINITY; VOCAB_SIZE])
            .is_err());
        assert!(JsonConstraint::new(&t, json!({"$ref":"https://example.invalid/schema"})).is_err());
        assert!(
            JsonConstraint::new(&t, json!({"type":"object", "x-guidance":{"lenient":true}}))
                .is_err()
        );
        assert!(JsonConstraint::new(&t, json!({"type":"string", "pattern":"(?=x)"})).is_err());
    }
}
