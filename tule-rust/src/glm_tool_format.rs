//! Model-facing GLM 4.7 function declarations. Tooling validates against the original schemas.
use crate::gguf::{Catalog, Value as Metadata};
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::{borrow::Cow, io::{self, Write}};

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum GlmToolFormat {
    #[default]
    Native,
    Ollama,
}

const CHECKPOINT_TEMPLATE: &str = include_str!("templates/glm4.7-flash.jinja");
const NATIVE_DECLARATIONS: &str =
    "<tools>\n{% for tool in tools %}\n{{ tool | tojson(ensure_ascii=False) }}\n{% endfor %}\n</tools>";
const OLLAMA_DECLARATIONS: &str = "<tools>\n{{ ollama_glm_declarations }}\n</tools>";

impl GlmToolFormat {
    /// Ollama's Responses adapter marshals the parameter map through Go's
    /// encoding/json before decoding its typed tool. Object keys are sorted
    /// recursively, while tool order and arrays such as required are preserved.
    pub(crate) fn responses_tools(self, tools: &[Value]) -> Cow<'_, [Value]> {
        if self == Self::Native || tools.is_empty() {
            return Cow::Borrowed(tools);
        }
        let mut rendered = tools.to_vec();
        for tool in &mut rendered {
            tool["function"]["parameters"].sort_all_objects();
        }
        Cow::Owned(rendered)
    }

    pub(crate) fn template(self, catalog: &Catalog) -> io::Result<Cow<'_, str>> {
        let glm = catalog.architecture == "glm4moelite";
        let invalid = |s| io::Error::new(io::ErrorKind::InvalidInput, s);
        if self == Self::Ollama && !glm {
            return Err(invalid("Ollama tool declarations require a GLM-4.7 model"));
        }
        let source = match catalog.metadata.get("tokenizer.chat_template") {
            Some(Metadata::String(template)) => template,
            None if glm => CHECKPOINT_TEMPLATE,
            _ => return Err(invalid("model does not supply a supported chat template")),
        };
        if self == Self::Native {
            return Ok(Cow::Borrowed(source));
        }
        if source.matches(NATIVE_DECLARATIONS).count() != 1 {
            return Err(invalid("Ollama tool declarations require the GLM-4.7 <tools> template loop"));
        }
        // Substitute the template's declaration expression before evaluating messages.
        Ok(Cow::Owned(source.replacen(NATIVE_DECLARATIONS, OLLAMA_DECLARATIONS, 1)))
    }
}

const PARAMETERS: &[&str] = &["type", "$defs", "items", "required", "properties"];
const PROPERTY: &[&str] = &["anyOf", "type", "items", "description", "enum", "properties", "required"];

fn schema_view(schema: &Value, parameter_root: bool) -> Value {
    // Tule also accepts JSON Schema boolean subschemas.
    if schema.is_boolean() {
        return schema.clone();
    }
    let mut result = Map::new();
    for &key in if parameter_root { PARAMETERS } else { PROPERTY } {
        let value = &schema[key];
        let rendered = match key {
            "properties" if value.is_object() => Value::Object(
                value.as_object().unwrap().iter()
                    .map(|(name, schema)| (name.clone(), schema_view(schema, false))).collect()
            ),
            "properties" if parameter_root => Value::Null,
            "anyOf" | "enum" | "required" if !value.as_array().is_some_and(|a| !a.is_empty()) => continue,
            "anyOf" => Value::Array(value.as_array().unwrap().iter().map(|v| schema_view(v, false)).collect()),
            "type" if value.as_array().is_some_and(|a| a.len() == 1) => value[0].clone(),
            "description" if value.as_str().unwrap_or_default().is_empty() => continue,
            _ if value.is_null() => continue,
            // Ollama uses ordered property names, but generic JSON maps (items, $defs,
            // enum values) are sorted recursively by Go's encoding/json.
            _ => {
                let mut value = value.clone();
                value.sort_all_objects();
                value
            }
        };
        result.insert(key.into(), rendered);
    }
    Value::Object(result)
}

struct DeclarationFormatter;

impl serde_json::ser::Formatter for DeclarationFormatter {
    fn begin_array_value<W: ?Sized + Write>(&mut self, out: &mut W, first: bool) -> io::Result<()> {
        if first { Ok(()) } else { out.write_all(b", ") }
    }

    fn begin_object_key<W: ?Sized + Write>(&mut self, out: &mut W, first: bool) -> io::Result<()> {
        self.begin_array_value(out, first)
    }

    fn begin_object_value<W: ?Sized + Write>(&mut self, out: &mut W) -> io::Result<()> {
        out.write_all(b": ")
    }

    fn write_string_fragment<W: ?Sized + Write>(&mut self, out: &mut W, text: &str) -> io::Result<()> {
        let mut from = 0;
        for (index, c) in text.char_indices() {
            let escape = match c {
                '<' => br"\u003c", '>' => br"\u003e", '&' => br"\u0026",
                '\u{2028}' => br"\u2028", '\u{2029}' => br"\u2029",
                _ => continue,
            };
            out.write_all(&text.as_bytes()[from..index])?;
            out.write_all(escape)?;
            from = index + c.len_utf8();
        }
        out.write_all(&text.as_bytes()[from..])
    }

    // Numeric values in Go interface fields (e.g. enum and items) decode as float64.
    fn write_i64<W: ?Sized + Write>(&mut self, out: &mut W, value: i64) -> io::Result<()> {
        self.write_f64(out, value as f64)
    }

    fn write_u64<W: ?Sized + Write>(&mut self, out: &mut W, value: u64) -> io::Result<()> {
        self.write_f64(out, value as f64)
    }

    fn write_f64<W: ?Sized + Write>(&mut self, out: &mut W, value: f64) -> io::Result<()> {
        if value == 0.0 || (1e-6..1e21).contains(&value.abs()) {
            return write!(out, "{value}");
        }
        let scientific = format!("{value:e}");
        if value.abs() >= 1e21 {
            out.write_all(scientific.replace('e', "e+").as_bytes())
        } else {
            out.write_all(scientific.as_bytes())
        }
    }
}

pub(crate) fn declarations(tools: &[Value]) -> io::Result<String> {
    let mut lines = Vec::new();
    for tool in tools {
        let definition = &tool["function"];
        let mut function = Map::new();
        function.insert("name".into(), definition["name"].clone());
        if let Some(description) = definition["description"].as_str().filter(|s| !s.is_empty()) {
            function.insert("description".into(), Value::String(description.into()));
        }
        function.insert("parameters".into(), schema_view(&definition["parameters"], true));
        let declaration = json!({"type":tool["type"], "function":function});
        if !lines.is_empty() {
            lines.push(b'\n');
        }
        declaration.serialize(&mut serde_json::Serializer::with_formatter(&mut lines, DeclarationFormatter))?;
    }
    Ok(String::from_utf8(lines).expect("JSON serialization produces UTF-8"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ollama_responses_sorts_nested_parameter_maps_and_preserves_arrays() {
        let function = json!({"type":"function","name":"zeta","description":"Preserve order in arrays.",
            "parameters":{"type":"object","required":["z","a"],"properties":{
                "z":{"type":"object","required":["y","b"],"properties":{
                    "y":{"anyOf":[{"type":"string"},{"type":"integer"}]},"b":{"type":"number"}}},
                "a":{"type":"array","items":{"type":"object","properties":{
                    "p":{"type":"string"},"c":{"type":"integer"}}}}}}});
        let body = json!({"tools":[function,{"type":"function","name":"alpha","parameters":{"type":"object","properties":{}}}]});
        let tooling = crate::tool_calls::Tooling::from_request_for_model(&body, true, true).unwrap();
        let tools = tooling.render_definitions();
        let input_declarations = declarations(tools).unwrap();
        // Captured from FromResponsesRequest and GLM47Renderer in Ollama v0.40.14.
        let stock = concat!(
            r#"{"type": "function", "function": {"name": "zeta", "description": "Preserve order in arrays.", "parameters": {"type": "object", "required": ["z", "a"], "properties": {"#,
            r#""a": {"type": "array", "items": {"properties": {"c": {"type": "integer"}, "p": {"type": "string"}}, "type": "object"}}, "#,
            r#""z": {"type": "object", "properties": {"b": {"type": "number"}, "y": {"anyOf": [{"type": "string"}, {"type": "integer"}]}}, "required": ["y", "b"]}}}}}"#,
            "\n", r#"{"type": "function", "function": {"name": "alpha", "parameters": {"type": "object", "properties": {}}}}"#
        );
        assert_eq!(declarations(&GlmToolFormat::Ollama.responses_tools(tools)).unwrap(), stock);
        let mut permuted = body.clone();
        permuted.sort_all_objects();
        let other = crate::tool_calls::Tooling::from_request_for_model(&permuted, true, true).unwrap();
        assert_eq!(declarations(&GlmToolFormat::Ollama.responses_tools(other.render_definitions())).unwrap(), stock);
        assert_eq!(declarations(&GlmToolFormat::Native.responses_tools(tools)).unwrap(), input_declarations);
        assert_ne!(input_declarations, stock);
        assert!(matches!(GlmToolFormat::Ollama.responses_tools(&[]), Cow::Borrowed(_)));
        let valid = r#"{"name":"zeta","parameters":{"z":{"y":2,"b":5},"a":[]}}"#;
        assert!(tooling.parse_calls(valid).unwrap().is_some());
        assert!(tooling.parse_calls(&valid.replace(r#""y":2"#, r#""y":false"#)).is_err());
    }

    #[test]
    fn typed_declarations_preserve_property_order_and_escape_strings() {
        let tools = [json!({"type":"function","function":{
            "name":"search", "description":"雪 <a>, \"x:y\" & >\u{2028}\u{2029}",
            "parameters":{"properties":{
                "z":{"description":"","type":["array"],"items":{"z":2,"a":1}},
                "a":{"anyOf":[{"enum":[{"z":0.0000001,"a":1.0e21}]},{"type":["string","null"]}],"pattern":"unused"},
                "none":false,
                "nested":{"properties":{"y":{"type":"null"},"x":{"type":"boolean"}},"required":[]}},
                "type":"object","required":["z"]}}}), json!({"type":"function","function":{
                    "name":"stop","parameters":{"type":"object"}}})];
        let lines = declarations(&tools).unwrap();
        assert_eq!(lines.lines().count(), 2);
        let rendered = lines.lines().next().unwrap();
        assert!(rendered.contains(r#"雪 \u003ca\u003e, \"x:y\" \u0026 \u003e\u2028\u2029"#));
        assert!(rendered.contains(r#""z": {"type": "array", "items": {"a": 1, "z": 2}}, "a": {"anyOf": [{"enum": [{"a": 1e+21, "z": 1e-7}]}, {"type": ["string", "null"]}]}, "none": false, "nested": {"properties": {"y": {"type": "null"}, "x": {"type": "boolean"}}}"#));
        assert_eq!(lines.lines().last().unwrap(),
            r#"{"type": "function", "function": {"name": "stop", "parameters": {"type": "object", "properties": null}}}"#);
        assert_eq!(declarations(&[]).unwrap(), "");
    }
}
