//! The Inkling checkpoint emits an assistant turn as a sequence of typed blocks.
//! Only GGUF control IDs change the channel. Ordinary text may spell a delimiter.
use crate::tool_calls::{strict_json, Call};
use std::{fmt, io};

#[derive(Debug)]
pub(crate) struct MalformedInklingReply(String);

impl fmt::Display for MalformedInklingReply {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for MalformedInklingReply {}

fn invalid(detail: impl Into<String>) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        MalformedInklingReply(detail.into()),
    )
}

#[derive(Default, PartialEq)]
enum Channel {
    #[default]
    Between,
    Header,
    Thinking,
    Text,
    Tool,
}

#[derive(Default)]
pub(super) struct InklingReply {
    channel: Channel,
    hint: Vec<u8>,
    body: Vec<u8>,
    pub(super) calls: Vec<Call>,
    pub(super) reasoning_tokens: usize,
}

pub(super) enum Piece<'a> {
    Hidden,
    Text(&'a [u8]),
    Thinking(&'a [u8]),
    EndThinking,
    EndText,
}

impl InklingReply {
    pub(super) fn push<'a>(&mut self, piece: &'a [u8], control: bool) -> io::Result<Piece<'a>> {
        use Channel::*;
        if self.channel == Thinking {
            self.reasoning_tokens += 1;
        }
        if !control {
            return Ok(match self.channel {
                Between => {
                    return Err(invalid(
                        "Inkling produced bytes outside an assistant message",
                    ))
                }
                Header => {
                    self.hint.extend_from_slice(piece);
                    Piece::Hidden
                }
                Thinking => Piece::Thinking(piece),
                Text => Piece::Text(piece),
                Tool => {
                    self.body.extend_from_slice(piece);
                    Piece::Hidden
                }
            });
        }
        match (&self.channel, piece) {
            (Between, b"<|message_model|>") => {
                self.channel = Header;
            }
            (Header, b"<|content_thinking|>") if self.hint.is_empty() && self.calls.is_empty() => {
                self.channel = Thinking;
                self.reasoning_tokens += 1;
            }
            (Header, b"<|content_text|>") if self.hint.is_empty() && self.calls.is_empty() => {
                self.channel = Text;
            }
            (Header, b"<|content_invoke_tool_json|>") => {
                self.channel = Tool;
            }
            (Thinking | Text | Tool, b"<|end_message|>") => {
                let event = match self.channel {
                    Thinking => Piece::EndThinking,
                    Text => Piece::EndText,
                    Tool => {
                        self.close_tool()?;
                        Piece::Hidden
                    }
                    _ => unreachable!(),
                };
                self.channel = Between;
                return Ok(event);
            }
            _ => {
                return Err(invalid(format!(
                    "Unexpected Inkling control token {}",
                    String::from_utf8_lossy(piece)
                )))
            }
        }
        Ok(Piece::Hidden)
    }

    fn close_tool(&mut self) -> io::Result<()> {
        let raw = std::str::from_utf8(&self.body)
            .map_err(|_| invalid("Inkling tool JSON contains invalid UTF-8"))?;
        let value =
            strict_json(raw).map_err(|e| invalid(format!("Invalid Inkling tool JSON: {e}")))?;
        let obj = value
            .as_object()
            .filter(|v| v.len() == 2)
            .ok_or_else(|| invalid("Inkling tool JSON must contain name and args"))?;
        let name = obj
            .get("name")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| invalid("Inkling tool name must be a nonempty string"))?;
        let arguments = obj
            .get("args")
            .filter(|v| v.is_object())
            .ok_or_else(|| invalid("Inkling tool args must be an object"))?;
        if !self.hint.is_empty() && self.hint != name.as_bytes() {
            return Err(invalid("Inkling tool header disagrees with its JSON name"));
        }
        self.calls.push(Call {
            name: name.to_owned(),
            arguments: arguments.clone(),
            content: None,
        });
        self.hint.clear();
        self.body.clear();
        Ok(())
    }

    pub(super) fn finish(&self, eos: bool) -> io::Result<()> {
        if (eos && self.channel != Channel::Between) || self.channel == Channel::Tool {
            return Err(invalid("Inkling generation ended inside a message block"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn framed_tokens_distinguish_literal_markers_reasoning_and_validated_tools() {
        let mut p = InklingReply::default();
        let header = b"<|message_model|>";
        let end = b"<|end_message|>";
        p.push(header, true).unwrap();
        p.push(b"<|content_thinking|>", true).unwrap();
        assert!(matches!(
            p.push(b"why", false).unwrap(),
            Piece::Thinking(b"why")
        ));
        assert!(matches!(p.push(end, true).unwrap(), Piece::EndThinking));
        assert_eq!(p.reasoning_tokens, 3);
        p.push(header, true).unwrap();
        p.push(b"<|content_text|>", true).unwrap();
        assert!(matches!(p.push(end, false).unwrap(), Piece::Text(bytes) if bytes == end));
        assert!(matches!(p.push(end, true).unwrap(), Piece::EndText));
        for hint in ["read", ""] {
            p.push(header, true).unwrap();
            p.push(hint.as_bytes(), false).unwrap();
            p.push(b"<|content_invoke_tool_json|>", true).unwrap();
            p.push(br#"{"name":"read","args":{"x":" keep "}}"#, false)
                .unwrap();
            p.push(end, true).unwrap();
        }
        p.finish(true).unwrap();
        assert_eq!(p.calls.len(), 2);
        assert_eq!(p.calls[0].name, "read");
        assert_eq!(p.calls[0].arguments["x"], " keep ");
    }

    #[test]
    fn partial_and_malformed_tool_data_never_becomes_an_invocation() {
        for (hint, body) in [
            ("wrong", r#"{"name":"read","args":{}}"#),
            ("", r#"{"name":"read","args":{"x":1,"x":2}}"#),
            ("", r#"{"name":"read","args":[]}"#),
            ("", r#"{"name":"read","args":{},"extra":true}"#),
            ("", "{"),
        ] {
            let mut p = InklingReply::default();
            p.push(b"<|message_model|>", true).unwrap();
            p.push(hint.as_bytes(), false).unwrap();
            p.push(b"<|content_invoke_tool_json|>", true).unwrap();
            p.push(body.as_bytes(), false).unwrap();
            assert!(p.finish(false).is_err());
            assert!(p.push(b"<|end_message|>", true).is_err());
            assert!(p.calls.is_empty());
        }
        let mut p = InklingReply::default();
        assert!(p.push(b"unframed", false).is_err());
        p.push(b"<|message_model|>", true).unwrap();
        p.push(b"<|content_thinking|>", true).unwrap();
        assert!(p.finish(false).is_ok());
        assert!(p.finish(true).is_err());
    }
}
