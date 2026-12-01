//! Responses preserves the order and status of Inkling's independent message
//! blocks even when a model thinks again after emitting visible text.
use super::{
    reasoning, response_output_events, response_text_delta, response_text_open, GenerationDelta,
};
use serde_json::{json, Value};

enum Block {
    Reasoning(reasoning::Output),
    Text { id: String, text: String },
}

pub(super) struct Output {
    response_id: String,
    closed: Vec<Value>,
    open: Option<Block>,
}

impl Output {
    pub(super) fn new(id: &str) -> Self {
        Self {
            response_id: id.to_owned(),
            closed: Vec::new(),
            open: None,
        }
    }

    pub(super) fn push(
        &mut self,
        delta: GenerationDelta,
        mut emit: impl FnMut(&'static str, Value) -> bool,
    ) -> bool {
        let index = self.closed.len();
        match delta {
            GenerationDelta::Reasoning(piece) => {
                let block = self.open.get_or_insert_with(|| {
                    Block::Reasoning(reasoning::Output::new(&format!(
                        "{}_{index}",
                        self.response_id
                    )))
                });
                let Block::Reasoning(out) = block else {
                    return false;
                };
                out.delta_at(index, piece, emit)
            }
            GenerationDelta::Text(piece) => {
                if self.open.is_none() {
                    let id = format!("msg_{}_{index}", self.response_id);
                    if !response_text_open(&id, index)
                        .into_iter()
                        .all(|(name, value)| emit(name, value))
                    {
                        return false;
                    }
                    self.open = Some(Block::Text {
                        id,
                        text: String::new(),
                    });
                }
                let Some(Block::Text { id, text }) = &mut self.open else {
                    return false;
                };
                text.push_str(piece);
                emit(
                    "response.output_text.delta",
                    response_text_delta(id, index, piece),
                )
            }
            GenerationDelta::ReasoningDone | GenerationDelta::TextDone => self.close(true, emit),
        }
    }

    fn close(&mut self, complete: bool, mut emit: impl FnMut(&'static str, Value) -> bool) -> bool {
        let index = self.closed.len();
        match self.open.take() {
            Some(Block::Reasoning(mut reasoning)) => {
                if !reasoning.finish_at(index, complete, emit) {
                    return false;
                }
                self.closed.push(reasoning.item());
            }
            Some(Block::Text { id, text }) => {
                let item = json!({"id":id,"type":"message","role":"assistant","status":if complete {"completed"} else {"incomplete"},
                    "content":[{"type":"output_text","text":text,"annotations":[]}]});
                let mut sent = true;
                response_output_events(std::slice::from_ref(&item), index, false, |name, data| {
                    sent = sent && emit(name, data)
                });
                if !sent {
                    return false;
                }
                self.closed.push(item);
            }
            None => (),
        }
        true
    }

    pub(super) fn finish(
        &mut self,
        response: &mut Value,
        complete: bool,
        mut emit: impl FnMut(&'static str, Value) -> bool,
    ) -> bool {
        if !self.close(complete, &mut emit) {
            return false;
        }
        let output = response["output"]
            .as_array_mut()
            .expect("Responses output is an item array");
        output.retain(|item| item["type"] == "function_call");
        let mut sent = true;
        response_output_events(output, self.closed.len(), true, |name, data| {
            sent = sent && emit(name, data)
        });
        self.closed.append(output);
        *output = std::mem::take(&mut self.closed);
        sent
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alternation_uses_matching_sse_indexes_and_preserves_final_order() {
        let mut out = Output::new("test");
        let mut events = Vec::new();
        let mut emit = |name: &'static str, value: Value| {
            events.push((name, value));
            true
        };
        for event in [
            GenerationDelta::Reasoning("one"),
            GenerationDelta::ReasoningDone,
            GenerationDelta::Text("two"),
            GenerationDelta::TextDone,
            GenerationDelta::Reasoning("three"),
            GenerationDelta::ReasoningDone,
            GenerationDelta::Text("four"),
        ] {
            assert!(out.push(event, &mut emit));
        }
        let mut response = json!({"output":[{"type":"message","content":[]} ]});
        assert!(out.finish(&mut response, false, &mut emit));
        let items = response["output"].as_array().unwrap();
        assert_eq!(items.len(), 4);
        for (index, expected) in ["one", "two", "three", "four"].iter().enumerate() {
            let item = &items[index];
            assert_eq!(item["content"][0]["text"], *expected);
            assert_eq!(
                item["status"],
                if index == 3 {
                    "incomplete"
                } else {
                    "completed"
                }
            );
            let done = events
                .iter()
                .filter(|(event, value)| {
                    *event == "response.output_item.done" && value["output_index"] == index
                })
                .collect::<Vec<_>>();
            assert_eq!(done.len(), 1);
            assert_eq!(done[0].1["item"], *item);
        }
    }
}
