//! Qwen3 checkpoints can open thinking in the template, leave the choice to
//! the model, or prefill an empty closed span. Interpret only this reply's prefix.
use super::{invalid, DecodedOutput};
use crate::tokenizer::Tokenizer;
use std::io;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum QwenThinking {
    #[default]
    Off,
    MayOpen {
        open: u32,
        close: u32,
    },
    Open {
        open: Option<u32>,
        close: u32,
    },
}

impl QwenThinking {
    pub(super) fn from_prompt(prompt: &str, tokenizer: &Tokenizer) -> io::Result<Self> {
        let Some((_, suffix)) = prompt.rsplit_once("<|im_start|>assistant\n") else {
            return Ok(Self::Off);
        };
        let open = tokenizer.control_id(b"<think>");
        let close = tokenizer.control_id(b"</think>");
        match (suffix.trim(), open, close) {
            ("<think>", _, Some(close)) => Ok(Self::Open { open, close }),
            ("<think>", _, None) => Err(invalid(
                "Qwen template opens thinking but vocabulary lacks its closing token",
            )),
            ("", Some(open), Some(close)) => Ok(Self::MayOpen { open, close }),
            _ => Ok(Self::Off),
        }
    }
    pub(crate) fn enabled(self) -> bool {
        self != Self::Off
    }
    pub(crate) fn grammar_tokens(self) -> Option<(Option<u32>, u32)> {
        match self {
            Self::Off => None,
            Self::MayOpen { open, close } => Some((Some(open), close)),
            Self::Open { close, .. } => Some((None, close)),
        }
    }
}

pub(super) struct Reply {
    state: QwenThinking,
    initial_padding: Vec<u8>,
    trailing_lines: Vec<u8>,
    leading_lines: bool,
    pub(super) tokens: usize,
}

impl Reply {
    pub(super) fn new(state: QwenThinking) -> Self {
        Self {
            state,
            initial_padding: Vec::new(),
            trailing_lines: Vec::new(),
            leading_lines: state.enabled(),
            tokens: 0,
        }
    }

    pub(super) fn push(
        &mut self,
        token: u32,
        bytes: &[u8],
        visible: &mut DecodedOutput,
        reasoning: &mut DecodedOutput,
    ) -> bool {
        match self.state {
            QwenThinking::MayOpen { open, close } if token == open => {
                self.initial_padding.clear();
                self.state = QwenThinking::Open { open: None, close };
                self.tokens += 1;
            }
            QwenThinking::MayOpen { .. } if bytes.iter().all(u8::is_ascii_whitespace) => {
                self.initial_padding.extend_from_slice(bytes);
            }
            QwenThinking::MayOpen { .. } => {
                self.flush_padding(visible);
                visible.append(bytes);
                self.state = QwenThinking::Off;
                self.leading_lines = false;
            }
            QwenThinking::Open {
                open: Some(open),
                close,
            } if self.leading_lines && token == open => {
                // Some thinking checkpoints repeat the opener already in their prompt.
                self.tokens += 1;
                self.state = QwenThinking::Open { open: None, close };
            }
            QwenThinking::Open { close, .. } if token == close => {
                self.tokens += 1;
                self.trailing_lines.clear();
                reasoning.finish_utf8();
                self.state = QwenThinking::Off;
                self.leading_lines = true;
                return true;
            }
            QwenThinking::Open { .. } => {
                self.tokens += 1;
                let bytes = self.after_delimiter(bytes);
                let end = bytes
                    .iter()
                    .rposition(|b| !matches!(b, b'\r' | b'\n'))
                    .map_or(0, |i| i + 1);
                if end != 0 {
                    reasoning.append(&self.trailing_lines);
                    self.trailing_lines.clear();
                    reasoning.append(&bytes[..end]);
                }
                self.trailing_lines.extend_from_slice(&bytes[end..]);
            }
            QwenThinking::Off => {
                let bytes = self.after_delimiter(bytes);
                visible.append(bytes);
            }
        }
        false
    }
    fn after_delimiter<'a>(&mut self, bytes: &'a [u8]) -> &'a [u8] {
        if !self.leading_lines {
            return bytes;
        }
        let start = bytes
            .iter()
            .position(|b| !matches!(b, b'\r' | b'\n'))
            .unwrap_or(bytes.len());
        self.leading_lines = start == bytes.len();
        &bytes[start..]
    }
    pub(super) fn flush_padding(&mut self, out: &mut DecodedOutput) {
        out.append(&self.initial_padding);
        self.initial_padding.clear();
    }
    pub(super) fn start_tool(&mut self, reasoning: &mut DecodedOutput) -> bool {
        let was_thinking = self.unclosed();
        if was_thinking {
            self.trailing_lines.clear();
            reasoning.finish_utf8();
        }
        self.initial_padding.clear();
        self.state = QwenThinking::Off;
        self.leading_lines = true;
        was_thinking
    }
    pub(super) fn finish(&mut self, visible: &mut DecodedOutput, reasoning: &mut DecodedOutput) {
        self.flush_padding(visible);
        reasoning.append(&self.trailing_lines);
        self.trailing_lines.clear();
    }
    pub(super) fn unclosed(&self) -> bool {
        matches!(self.state, QwenThinking::Open { .. })
    }
}

#[derive(Debug)]
pub(crate) struct UnclosedQwenThinking;
impl std::fmt::Display for UnclosedQwenThinking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Qwen generation ended before its closing thinking token")
    }
}
impl std::error::Error for UnclosedQwenThinking {}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_model_token_ids_open_and_close_qwen_reasoning() {
        let mut p = Reply::new(QwenThinking::MayOpen {
            open: 300,
            close: 301,
        });
        let (mut text, mut thinking) = (DecodedOutput::default(), DecodedOutput::default());
        assert!(!p.push(1, b"\n", &mut text, &mut thinking));
        assert!(!p.push(300, b"<think>", &mut text, &mut thinking));
        for piece in [b"\n".as_slice(), b"literal </", b"think>", b" question"] {
            assert!(!p.push(10, piece, &mut text, &mut thinking));
        }
        assert!(text.text.is_empty());
        assert!(p.push(301, b"</think>", &mut text, &mut thinking));
        for piece in [b"\n".as_slice(), b"\n  answer", b" literal </think>"] {
            assert!(!p.push(10, piece, &mut text, &mut thinking));
        }
        assert_eq!(text.text, "  answer literal </think>");
        assert_eq!(thinking.text, "literal </think> question");
        assert_eq!(p.tokens, 6);
    }
    #[test]
    fn repeated_qwen_opener_and_surrounding_lines_stay_out_of_both_fields() {
        let mut p = Reply::new(QwenThinking::Open {
            open: Some(300),
            close: 301,
        });
        let (mut text, mut thinking) = (DecodedOutput::default(), DecodedOutput::default());
        for (id, bytes) in [
            (300, b"<think>".as_slice()),
            (1, b"\nfirst\n"),
            (2, b"second"),
            (3, b"\n"),
            (301, b"</think>"),
            (4, b"\nanswer"),
        ] {
            p.push(id, bytes, &mut text, &mut thinking);
        }
        p.finish(&mut text, &mut thinking);
        assert_eq!(text.text, "answer");
        assert_eq!(thinking.text, "first\nsecond");
    }
    #[test]
    fn optional_qwen_thinking_keeps_prose_whitespace_and_never_reclassifies_later_text() {
        let mut p = Reply::new(QwenThinking::MayOpen {
            open: 301,
            close: 302,
        });
        let (mut text, mut thinking) = (DecodedOutput::default(), DecodedOutput::default());
        p.push(1, b"\n", &mut text, &mut thinking);
        p.push(10, b"  visible ", &mut text, &mut thinking);
        p.push(301, b"<think>", &mut text, &mut thinking);
        assert_eq!(text.text, "\n  visible <think>");
        assert!(thinking.text.is_empty());
    }

    #[test]
    #[ignore = "requires TULEELK_QWEN3_MODELS with official qwen3-0.6b and qwen3-30b-a3b GGUFs"]
    fn real_qwen_templates_and_constrained_token_boundaries() {
        use crate::{
            constraint::JsonConstraint,
            gguf,
            runtime::{GlmToolFormat, Runtime},
        };
        use std::{fs::File, io::BufReader, path::PathBuf};
        let dir = PathBuf::from(std::env::var("TULEELK_QWEN3_MODELS").unwrap());
        for (model, always_open) in [("qwen3-0.6b", false), ("qwen3-30b-a3b", true)] {
            let cat = gguf::read(BufReader::new(
                File::open(dir.join(format!("{model}.gguf"))).unwrap(),
            ))
            .unwrap();
            let tok = Tokenizer::from_metadata(&cat.metadata).unwrap();
            assert_eq!(
                crate::tool_calls::qwen_json_tokens(&cat, &tok),
                Some((151657, 151658))
            );
            for enable in [false, true] {
                let rendered = Runtime::render_checkpoint_chat_with_options(
                    &cat,
                    &tok,
                    &[serde_json::json!({"role":"user","content":"hi"})],
                    &[],
                    enable,
                    GlmToolFormat::Native,
                )
                .unwrap();
                let state = QwenThinking::from_prompt(&rendered, &tok).unwrap();
                let expected = if always_open {
                    QwenThinking::Open {
                        open: Some(151667),
                        close: 151668,
                    }
                } else if enable {
                    QwenThinking::MayOpen {
                        open: 151667,
                        close: 151668,
                    }
                } else {
                    QwenThinking::Off
                };
                assert_eq!(state, expected, "{model}, enable={enable}");
                if let Some((open, close)) = state.grammar_tokens() {
                    let schema = serde_json::json!({"type":"object","properties":{"city":{"const":"Paris"}},"required":["city"],"additionalProperties":false});
                    let mut grammar =
                        JsonConstraint::for_channels(&tok, schema, false, state.grammar_tokens())
                            .unwrap();
                    let mut ids: Vec<_> = open.into_iter().collect();
                    ids.extend(tok.encode_ordinary("analysis").unwrap());
                    ids.push(close);
                    ids.extend(tok.encode_ordinary(r#"{"city":"Paris"}"#).unwrap());
                    ids.extend(tok.eos_token_id());
                    for id in ids {
                        let mut logits = vec![0.0; tok.vocab_size()];
                        grammar.mask_logits(&mut logits).unwrap();
                        assert!(logits[id as usize].is_finite(), "{model} masked {id}");
                        grammar.accept(id).unwrap();
                    }
                }
            }
        }
    }
}
