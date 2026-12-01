//! Qwen3's JSON tool dialect uses dedicated vocabulary IDs around each call.
//! Ignore a delimiter inside a JSON string so code and argument values survive.
use crate::tool_calls::{strict_json, Call};
use std::{fmt, io};

pub(super) enum Piece {
    Outside,
    Start,
    Inside,
}

#[derive(Default)]
struct Body {
    bytes: Vec<u8>,
    quoted: bool,
    escaped: bool,
}

impl Body {
    fn append(&mut self, piece: &[u8]) {
        for &byte in piece {
            if self.escaped {
                self.escaped = false;
            } else if self.quoted && byte == b'\\' {
                self.escaped = true;
            } else if byte == b'"' {
                self.quoted = !self.quoted;
            }
        }
        self.bytes.extend_from_slice(piece);
    }

    fn call(self) -> io::Result<Call> {
        let text = std::str::from_utf8(&self.bytes)
            .map_err(|_| malformed("Qwen tool body is not UTF-8"))?;
        let value =
            strict_json(text).map_err(|e| malformed(format!("Invalid Qwen tool JSON: {e}")))?;
        let mut object = match value {
            serde_json::Value::Object(o) if o.len() == 2 => o,
            _ => return Err(malformed("Qwen tool JSON must contain name and arguments")),
        };
        let name = object
            .remove("name")
            .and_then(|v| v.as_str().map(str::to_owned))
            .filter(|s| !s.is_empty())
            .ok_or_else(|| malformed("Qwen tool name must be a nonempty string"))?;
        let arguments = object
            .remove("arguments")
            .filter(|v| v.is_object())
            .ok_or_else(|| malformed("Qwen tool arguments must be a JSON object"))?;
        Ok(Call {
            name,
            arguments,
            content: None,
        })
    }
}

pub(super) struct Calls {
    open: u32,
    close: u32,
    body: Option<Body>,
    pub(super) calls: Vec<Call>,
}

impl Calls {
    pub(super) fn new((open, close): (u32, u32)) -> Self {
        Self {
            open,
            close,
            body: None,
            calls: Vec::new(),
        }
    }

    pub(super) fn push(&mut self, token: u32, bytes: &[u8]) -> io::Result<Piece> {
        if let Some(body) = &mut self.body {
            if token == self.close && !body.quoted {
                let body = self.body.take().expect("active Qwen tool body");
                self.calls.push(body.call()?);
            } else if token == self.open && !body.quoted {
                return Err(malformed(
                    "Qwen opened a second tool call before closing the first",
                ));
            } else {
                body.append(bytes);
            }
            return Ok(Piece::Inside);
        }
        if token == self.open {
            self.body = Some(Body::default());
            Ok(Piece::Start)
        } else if token == self.close {
            Err(malformed("Qwen closed a tool call that was never opened"))
        } else {
            Ok(Piece::Outside)
        }
    }

    pub(super) fn finish(&mut self, at_eog: bool) -> io::Result<()> {
        if let Some(body) = self.body.take() {
            // Qwen can end the assistant message immediately after a complete
            // JSON object. Only the model's EOG can close the final frame.
            if !at_eog {
                return Err(malformed("Qwen generation ended inside a tool call"));
            }
            self.calls.push(body.call()?);
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(crate) struct MalformedQwenTool(String);
impl fmt::Display for MalformedQwenTool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for MalformedQwenTool {}
fn malformed(reason: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, MalformedQwenTool(reason.into()))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn feed(p: &mut Calls, token: u32, bytes: &[u8]) {
        p.push(token, bytes).unwrap();
    }

    #[test]
    fn qwen_calls_use_dedicated_markers_outside_quoted_arguments() {
        let mut p = Calls::new((12, 13));
        feed(&mut p, 99, b"<tool_call>");
        assert!(p.calls.is_empty());
        feed(&mut p, 12, b"<tool_call>");
        feed(
            &mut p,
            99,
            br#"{"name":"write","arguments":{"source":"keep \""#,
        );
        feed(&mut p, 13, b"</tool_call>");
        feed(&mut p, 12, b"<tool_call>");
        feed(&mut p, 99, br#"\" "}}"#);
        feed(&mut p, 13, b"</tool_call>");
        feed(&mut p, 12, b"<tool_call>");
        feed(&mut p, 99, br#"{"name":"run","arguments":{}}"#);
        feed(&mut p, 13, b"</tool_call>");
        assert!(p.finish(true).is_ok());
        assert_eq!(p.calls.len(), 2);
        assert_eq!(
            p.calls[0].arguments["source"],
            "keep \"</tool_call><tool_call>\" "
        );
        assert_eq!(p.calls[1].name, "run");
    }

    #[test]
    fn qwen_eog_closes_only_a_complete_final_json_call() {
        let valid = br#"{"name":"write","arguments":{"content":"escaped \" and </tool_call>"}}"#;
        let mut p = Calls::new((12, 13));
        feed(&mut p, 12, b"<tool_call>");
        feed(&mut p, 99, valid);
        p.finish(true).unwrap();
        assert_eq!(p.calls.len(), 1);
        assert_eq!(p.calls[0].name, "write");
        assert_eq!(
            p.calls[0].arguments["content"],
            "escaped \" and </tool_call>"
        );

        for (body, eog) in [
            (valid.as_slice(), false),
            (
                br#"{"name":"write","arguments":{"content":"unfinished"#,
                true,
            ),
            (br#"{"name":"write","arguments":{}} trailing"#, true),
            (br#"{"name":"write","arguments":{"x":1,"x":2}}"#, true),
        ] {
            let mut p = Calls::new((12, 13));
            feed(&mut p, 12, b"<tool_call>");
            feed(&mut p, 99, body);
            assert!(p.finish(eog).is_err());
            assert!(p.calls.is_empty());
        }
    }

    #[test]
    fn qwen_never_publishes_partial_duplicate_or_malformed_tool_arguments() {
        for json in [
            r#"{"name":"read","arguments":{"x":1,"x":2}}"#,
            r#"{"name":"read","arguments":[]}"#,
            r#"{"name":"x","arguments":{},"extra":2}"#,
        ] {
            let mut p = Calls::new((12, 13));
            feed(&mut p, 12, b"<tool_call>");
            feed(&mut p, 99, json.as_bytes());
            assert!(p.push(13, b"</tool_call>").is_err());
            assert!(p.calls.is_empty());
        }
    }
}
