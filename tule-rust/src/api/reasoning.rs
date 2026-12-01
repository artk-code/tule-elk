use super::{fields, ApiError};
use serde_json::{json, Value};

/// These output preferences select extra data when a model supplies it.
/// GLM supplies local reasoning text.
pub(super) fn check_selectors(body: &Value) -> Result<(), ApiError> {
    if let Some(include) = body.get("include").filter(|value| !value.is_null()) {
        let selectors = include.as_array()
            .ok_or_else(|| ApiError::invalid("include must be an array"))?;
        for field in selectors {
            let selector = field.as_str()
                .ok_or_else(|| ApiError::invalid("Responses include values must be strings"))?;
            if selector != "reasoning.encrypted_content" {
                return Err(ApiError::invalid(format!("Unsupported Responses include value {selector}")));
            }
        }
    }
    if let Some(summary) = body.pointer("/reasoning/summary").filter(|value| !value.is_null()) {
        if !matches!(summary.as_str(), Some("auto" | "concise" | "detailed")) {
            return Err(ApiError::invalid("Unsupported reasoning summary option"));
        }
    }
    Ok(())
}

/// Prefer full reasoning when replaying a Responses item. Some providers
/// expose only a readable summary alongside their opaque encrypted content.
pub(super) fn history_text(item: &Value) -> Result<String, ApiError> {
    fields(item, &["type", "id", "summary", "content", "encrypted_content", "status"],
           "Responses reasoning item")?;
    if !item["id"].as_str().is_some_and(|id| !id.is_empty()) {
        return Err(ApiError::invalid("Responses reasoning item requires an id"));
    }
    let encrypted = &item["encrypted_content"];
    if !encrypted.is_null() && !encrypted.is_string() {
        return Err(ApiError::invalid("encrypted_content must be a string"));
    }
    if !item["status"].is_null() && !matches!(item["status"].as_str(), Some("completed" | "incomplete")) {
        return Err(ApiError::invalid("Responses reasoning history requires a finished item"));
    }
    let summary = item["summary"].as_array()
        .ok_or_else(|| ApiError::invalid("Responses reasoning summary must be an array"))?;
    let mut summary_text = Vec::new();
    for part in summary {
        fields(part, &["type", "text"], "Responses reasoning summary part")?;
        if part["type"] != "summary_text" {
            return Err(ApiError::invalid("Invalid reasoning summary part"));
        }
        let text = part["text"].as_str()
            .ok_or_else(|| ApiError::invalid("Reasoning summary text must be a string"))?;
        if !text.is_empty() {
            summary_text.push(text);
        }
    }
    let mut text = String::new();
    if !item["content"].is_null() {
        let parts = item["content"].as_array()
            .ok_or_else(|| ApiError::invalid("Responses reasoning content must be an array"))?;
        for part in parts {
            fields(part, &["type", "text"], "Responses reasoning content part")?;
            if part["type"] != "reasoning_text" {
                return Err(ApiError::invalid("Only reasoning_text is supported in local reasoning content"));
            }
            let piece = part["text"].as_str()
                .ok_or_else(|| ApiError::invalid("Reasoning text must be a string"))?;
            text.push_str(piece);
        }
    }
    if text.is_empty() {
        if !summary_text.is_empty() {
            return Ok(summary_text.join("\n"));
        }
        if !encrypted.is_null() || item["content"].is_null() {
            return Err(ApiError::invalid("Reasoning history requires readable reasoning_text or summary_text"));
        }
    }
    Ok(text)
}

pub(super) struct Output {
    id: String,
    pub text: String,
    pub complete: bool,
}

impl Output {
    pub fn new(response_id: &str) -> Self {
        Self { id: format!("rs_{response_id}"), text: String::new(), complete: false }
    }

    pub fn offset(&self) -> usize {
        usize::from(!self.text.is_empty())
    }

    fn part(text: &str) -> Value {
        json!({"type":"reasoning_text", "text":text})
    }

    pub(super) fn item(&self) -> Value {
        json!({"type":"reasoning","id":self.id,"status":if self.complete {"completed"} else {"incomplete"},
               "summary":[],"content":[Self::part(&self.text)]})
    }

    pub fn prepend(&self, response: &mut Value) {
        if self.text.is_empty() {
            return;
        }
        let output = response["output"].as_array_mut().expect("Responses output is an item array");
        if output.len() == 1 && output[0]["type"] == "message" && output[0]["content"][0]["text"] == "" {
            output.clear();
        }
        output.insert(0, self.item());
    }

    pub fn delta(&mut self, text: &str, emit: impl FnMut(&'static str, Value) -> bool) -> bool {
        self.delta_at(0, text, emit)
    }

    pub(super) fn delta_at(&mut self, index: usize, text: &str, mut emit: impl FnMut(&'static str, Value) -> bool) -> bool {
        if self.text.is_empty() {
            let item = json!({"type":"reasoning","id":self.id,"status":"in_progress","summary":[],"content":[]});
            if !emit("response.output_item.added", json!({"output_index":index,"item":item}))
                || !emit("response.content_part.added", json!({"output_index":index,"item_id":self.id,"content_index":0,"part":Self::part("")})) {
                return false;
            }
        }
        self.text.push_str(text);
        emit("response.reasoning_text.delta", json!({"output_index":index,"item_id":self.id,"content_index":0,"delta":text}))
    }

    pub fn finish(&mut self, complete: bool, emit: impl FnMut(&'static str, Value) -> bool) -> bool {
        self.finish_at(0, complete, emit)
    }

    pub(super) fn finish_at(&mut self, index: usize, complete: bool, mut emit: impl FnMut(&'static str, Value) -> bool) -> bool {
        self.complete = complete;
        if self.text.is_empty() {
            return true;
        }
        emit("response.reasoning_text.done",
             json!({"output_index":index,"item_id":self.id,"content_index":0,"text":self.text})) &&
        emit("response.content_part.done",
             json!({"output_index":index,"item_id":self.id,"content_index":0,"part":Self::part(&self.text)})) &&
        emit("response.output_item.done", json!({"output_index":index,"item":self.item()}))
    }
}
