//! Llama SentencePiece BPE uses vocabulary scores to merge adjacent UTF-8
//! symbols. It has a different alphabet and merge order from GPT byte BPE.
use super::{array, bad, number, optional_id, Tokenizer};
use crate::gguf::Value;
use std::{
    cmp::Reverse,
    collections::{BTreeMap, BinaryHeap, HashMap, HashSet},
    io,
};

pub(super) struct SentencePiece {
    normal: HashMap<String, (u32, f32)>,
    markers: Vec<(String, u32, bool)>,
    bytes: [u32; 256],
    pub(super) prefix_space: bool,
}

struct Symbol {
    start: usize,
    end: usize,
    prev: Option<usize>,
    next: Option<usize>,
}
type Queue = BinaryHeap<(u32, Reverse<usize>, usize, usize)>;

fn boolean(meta: &BTreeMap<String, Value>, key: &str, default: bool) -> io::Result<bool> {
    match meta.get(key) {
        None => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        _ => Err(bad(format!("expected boolean metadata for {key}"))),
    }
}

pub(super) fn from_metadata(meta: &BTreeMap<String, Value>) -> io::Result<Tokenizer> {
    let names = array(meta, "tokenizer.ggml.tokens")?;
    let scores = array(meta, "tokenizer.ggml.scores")?;
    let types = array(meta, "tokenizer.ggml.token_type")?;
    if names.is_empty() || names.len() != scores.len() || names.len() != types.len() {
        return Err(bad("inconsistent SentencePiece vocabulary"));
    }
    let mut spm = SentencePiece {
        normal: HashMap::new(),
        markers: vec![],
        bytes: [u32::MAX; 256],
        prefix_space: boolean(meta, "tokenizer.ggml.add_space_prefix", true)?,
    };
    let mut special_ids = HashSet::new();
    let mut pieces = Vec::with_capacity(names.len());
    for (index, ((name, score), kind)) in names.iter().zip(scores).zip(types).enumerate() {
        let id = u32::try_from(index).map_err(|_| bad("vocabulary exceeds token ID range"))?;
        let name = name
            .as_str()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| bad("empty SentencePiece token"))?;
        let score = score
            .as_f64()
            .map(|s| s as f32)
            .filter(|s| s.is_finite())
            .ok_or_else(|| bad("invalid SentencePiece score"))?;
        let kind = number(kind).ok_or_else(|| bad("invalid SentencePiece token type"))?;
        let piece = match kind {
            1 => {
                if spm.normal.insert(name.to_string(), (id, score)).is_some() {
                    return Err(bad("duplicate normal SentencePiece token"));
                }
                name.replace('▁', " ").into_bytes()
            }
            2..=4 => {
                spm.markers.push((name.to_owned(), id, kind == 4));
                special_ids.insert(id);
                name.as_bytes().to_vec()
            }
            5 => Vec::new(), // unused
            6 => {
                let hex = name
                    .strip_prefix("<0x")
                    .and_then(|s| s.strip_suffix('>'))
                    .filter(|s| s.len() == 2)
                    .ok_or_else(|| bad("invalid SentencePiece byte token"))?;
                let byte =
                    u8::from_str_radix(hex, 16).map_err(|_| bad("invalid SentencePiece byte"))?;
                if spm.bytes[byte as usize] != u32::MAX {
                    return Err(bad("duplicate SentencePiece byte"));
                }
                spm.bytes[byte as usize] = id;
                vec![byte]
            }
            _ => return Err(bad(format!("unsupported SentencePiece token type {kind}"))),
        };
        pieces.push(piece);
    }
    if spm.bytes.contains(&u32::MAX) {
        return Err(bad("incomplete SentencePiece byte fallback table"));
    }
    spm.markers.sort_by_key(|(s, _, _)| Reverse(s.len()));
    let bos = optional_id(meta, "tokenizer.ggml.bos_token_id", names.len())?;
    let eos = optional_id(meta, "tokenizer.ggml.eos_token_id", names.len())?;
    let add_bos = boolean(meta, "tokenizer.ggml.add_bos_token", true)?;
    let add_eos = boolean(meta, "tokenizer.ggml.add_eos_token", false)?;
    if (add_bos && bos.is_none()) || (add_eos && eos.is_none()) {
        return Err(bad("missing automatic SentencePiece boundary token"));
    }
    let mut eog: HashSet<_> = eos.into_iter().collect();
    for key in ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
        eog.extend(optional_id(meta, key, names.len())?);
    }
    Ok(Tokenizer {
        encoding: super::Encoding::Spm(spm),
        pieces,
        special_ids,
        bos,
        add_bos,
        eos,
        add_eos,
        eog,
        constraint_factory: Default::default(),
    })
}

impl SentencePiece {
    fn enqueue(&self, text: &str, nodes: &[Symbol], left: usize, queue: &mut Queue) {
        let Some(right) = nodes[left].next else {
            return;
        };
        let end = nodes[right].end;
        if let Some(&(_, score)) = self.normal.get(&text[nodes[left].start..end]) {
            let bits = score.to_bits();
            let key = if score == 0.0 {
                1 << 31
            } else if score < 0.0 {
                !bits
            } else {
                bits ^ (1 << 31)
            };
            queue.push((key, Reverse(left), right, end));
        }
    }

    fn ordinary(&self, fragment: &str, output: &mut Vec<u32>) {
        if fragment.is_empty() {
            return;
        }
        let mut text = String::with_capacity(fragment.len() + 3);
        if self.prefix_space {
            text.push('▁');
        }
        text.extend(fragment.chars().map(|c| if c == ' ' { '▁' } else { c }));
        let mut nodes: Vec<Symbol> = text
            .char_indices()
            .enumerate()
            .map(|(i, (start, c))| {
                let end = start + c.len_utf8();
                Symbol {
                    start,
                    end,
                    prev: i.checked_sub(1),
                    next: (end < text.len()).then_some(i + 1),
                }
            })
            .collect();
        let mut queue = Queue::new();
        for i in 0..nodes.len() - 1 {
            self.enqueue(&text, &nodes, i, &mut queue);
        }
        while let Some((_, Reverse(left), right, end)) = queue.pop() {
            if nodes[left].next != Some(right) || nodes[right].end != end {
                continue;
            }
            nodes[left].end = end;
            nodes[left].next = nodes[right].next;
            nodes[right].next = None;
            if let Some(next) = nodes[left].next {
                nodes[next].prev = Some(left);
            }
            if let Some(prev) = nodes[left].prev {
                self.enqueue(&text, &nodes, prev, &mut queue);
            }
            self.enqueue(&text, &nodes, left, &mut queue);
        }
        let mut next = Some(0);
        while let Some(i) = next {
            let node = &nodes[i];
            let piece = &text[node.start..node.end];
            if let Some(&(id, _)) = self.normal.get(piece) {
                output.push(id);
            } else {
                output.extend(piece.bytes().map(|b| self.bytes[b as usize]));
            }
            next = node.next;
        }
    }

    pub(super) fn encode(&self, mut text: &str, parse_special: bool) -> Vec<u32> {
        let mut output = Vec::new();
        while !text.is_empty() {
            // Match the earliest control spelling. For coincident spellings
            // the GGUF tokenizer gives the longest marker precedence.
            let marker = self
                .markers
                .iter()
                .filter(|(_, _, always)| parse_special || *always)
                .filter_map(|(name, id, _)| {
                    text.find(name).map(|at| (at, Reverse(name.len()), *id))
                })
                .min();
            let Some((at, Reverse(len), id)) = marker else {
                self.ordinary(text, &mut output);
                break;
            };
            self.ordinary(&text[..at], &mut output);
            output.push(id);
            text = &text[at + len..];
        }
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scores_decide_between_overlapping_merges_and_byte_fallback_survives() {
        let mut names: Vec<_> = (0..256)
            .map(|byte| Value::String(format!("<0x{byte:02X}>")))
            .collect();
        let mut kinds = vec![Value::Unsigned(6); 256];
        let mut scores = vec![Value::Float(-100.0); 256];
        for (piece, kind, score) in [
            ("<s>", 3, 0.),
            ("</s>", 3, 0.),
            ("▁", 1, -5.),
            ("a", 1, -6.),
            ("b", 1, -7.),
            ("c", 1, -8.),
            ("ab", 1, -1.),
            ("bc", 1, -0.5),
        ] {
            names.push(Value::String(piece.into()));
            kinds.push(Value::Unsigned(kind));
            scores.push(Value::Float(score));
        }
        let metadata = BTreeMap::from([
            ("tokenizer.ggml.model".into(), Value::String("llama".into())),
            ("tokenizer.ggml.tokens".into(), Value::Array(names)),
            ("tokenizer.ggml.scores".into(), Value::Array(scores)),
            ("tokenizer.ggml.token_type".into(), Value::Array(kinds)),
            ("tokenizer.ggml.bos_token_id".into(), Value::Unsigned(256)),
            ("tokenizer.ggml.eos_token_id".into(), Value::Unsigned(257)),
        ]);
        let tokenizer = Tokenizer::from_metadata(&metadata).unwrap();
        assert_eq!(tokenizer.encode_text("abc").unwrap(), [256, 258, 259, 263]);
        assert_eq!(tokenizer.decode(&[258, 259, 263]).unwrap(), "abc");
        assert_eq!(
            tokenizer.encode_ordinary("🌅").unwrap(),
            [258, 240, 159, 140, 133]
        );
        assert_eq!(
            tokenizer.encode_special("a</s>b", false).unwrap(),
            [258, 259, 257, 258, 260]
        );
        assert!(tokenizer
            .encode_ordinary("</s>")
            .unwrap()
            .iter()
            .all(|&id| id != 257));
    }
}
