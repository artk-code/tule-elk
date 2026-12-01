//! Native byte-level BPE loaded from GGUF tokenizer metadata.
//!
//! GGUF vocabulary IDs are output IDs, not assumed BPE priorities. Merge-table
//! order supplies the priorities; a separate map translates them to model IDs.
//! Tiktoken merges byte strings rather than explicit token pairs, so construction
//! verifies that the GGUF pair table has equivalent semantics before using it.
use crate::{constraint::ConstraintFactory, gguf::Value};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    io,
    sync::OnceLock,
};
use tiktoken_rs::CoreBPE;
#[path = "tokenizer/pairs.rs"]
mod pairs;
#[path = "tokenizer/spm.rs"]
mod spm;

const LLAMA3_PATTERN: &str = r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const QWEN2_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const INKLING2_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|",
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

fn bad(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}
fn string<'a>(m: &'a BTreeMap<String, Value>, key: &str) -> io::Result<&'a str> {
    match m.get(key) {
        Some(Value::String(s)) => Ok(s),
        _ => Err(bad(format!("missing/string metadata required: {key}"))),
    }
}
fn array<'a>(m: &'a BTreeMap<String, Value>, key: &str) -> io::Result<&'a [Value]> {
    match m.get(key) {
        Some(Value::Array(v)) => Ok(v),
        _ => Err(bad(format!("missing/array metadata required: {key}"))),
    }
}
fn number(v: &Value) -> Option<u32> {
    match v {
        Value::Unsigned(n) => u32::try_from(*n).ok(),
        Value::Signed(n) => u32::try_from(*n).ok(),
        _ => None,
    }
}
fn optional_id(m: &BTreeMap<String, Value>, key: &str, count: usize) -> io::Result<Option<u32>> {
    m.get(key)
        .map(|v| {
            number(v)
                .filter(|n| (*n as usize) < count)
                .ok_or_else(|| bad(format!("invalid token ID: {key}")))
        })
        .transpose()
}

// GPT-2/Llama BPE uses this reversible byte->Unicode alphabet in GGUF strings.
fn byte_alphabet() -> Vec<char> {
    let mut alphabet = vec!['\0'; 256];
    let mut extra = 0;
    for b in 0u32..=255 {
        let cp = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b)
        {
            b
        } else {
            let cp = 256 + extra;
            extra += 1;
            cp
        };
        alphabet[b as usize] = char::from_u32(cp).expect("byte alphabet is valid Unicode");
    }
    alphabet
}
fn unescape(text: &str, alphabet: &HashMap<char, u8>) -> io::Result<Vec<u8>> {
    text.chars()
        .map(|c| {
            alphabet
                .get(&c)
                .copied()
                .ok_or_else(|| bad("normal BPE token is outside the reversible byte alphabet"))
        })
        .collect()
}

enum Encoding {
    Ranked(CoreBPE, HashMap<u32, u32>),
    Pairs(pairs::PairBpe),
    Spm(spm::SentencePiece),
}

impl Encoding {
    fn encode(&self, text: &str, special: bool) -> io::Result<Vec<u32>> {
        match self {
            Self::Ranked(bpe, rank_to_id) => {
                let ranks = if special { bpe.encode_with_special_tokens(text) } else { bpe.encode_ordinary(text) };
                ranks.into_iter().map(|rank| rank_to_id.get(&rank).copied()
                    .ok_or_else(|| bad("BPE returned an unknown priority"))).collect()
            }
            Self::Pairs(bpe) => bpe.encode(text, special),
            Self::Spm(spm) => Ok(spm.encode(text, special)),
        }
    }
}

pub struct Tokenizer {
    encoding: Encoding,
    pieces: Vec<Vec<u8>>,
    special_ids: HashSet<u32>,
    bos: Option<u32>,
    add_bos: bool,
    add_eos: bool,
    eos: Option<u32>,
    eog: HashSet<u32>,
    constraint_factory: OnceLock<io::Result<ConstraintFactory>>,
}

impl Tokenizer {
    pub fn from_metadata(m: &BTreeMap<String, Value>) -> io::Result<Self> {
        if string(m, "tokenizer.ggml.model")? == "llama" { return spm::from_metadata(m); }
        if string(m, "tokenizer.ggml.model")? != "gpt2" {
            return Err(bad(
                "native tokenizer supports GPT byte BPE and Llama SentencePiece BPE",
            ));
        }
        let pre = string(m, "tokenizer.ggml.pre")?;
        let (pattern, default_bos) = match pre {
            "llama-bpe" | "llama3" | "llama-v3" => (LLAMA3_PATTERN, true),
            "glm4" => (LLAMA3_PATTERN, false),
            "qwen2" => (QWEN2_PATTERN, false),
            "inkling2" => (INKLING2_PATTERN, false),
            _ => return Err(bad(
                "unsupported BPE pre-tokenizer; refusing to substitute a different regex",
            )),
        };
        let add_bos = match m.get("tokenizer.ggml.add_bos_token") {
            None => default_bos,
            Some(Value::Bool(value)) => *value,
            Some(_) => return Err(bad("boolean metadata required: tokenizer.ggml.add_bos_token")),
        };
        for key in [
            "tokenizer.ggml.add_space_prefix",
            "tokenizer.ggml.add_eos_token",
        ] {
            if let Some(v) = m.get(key) {
                match v {
                    Value::Bool(false) => (),
                    Value::Bool(true) => {
                        return Err(bad(format!("unsupported tokenizer option: {key}=true")))
                    }
                    _ => return Err(bad(format!("boolean metadata required: {key}"))),
                }
            }
        }
        let tokens = array(m, "tokenizer.ggml.tokens")?;
        let types = array(m, "tokenizer.ggml.token_type")?;
        if tokens.len() != types.len() || tokens.is_empty() || tokens.len() > u32::MAX as usize {
            return Err(bad(
                "token list and type list must have the same nonzero length",
            ));
        }
        let reverse: HashMap<char, u8> = byte_alphabet()
            .into_iter()
            .enumerate()
            .map(|(b, c)| (c, b as u8))
            .collect();
        let mut normal: HashMap<Vec<u8>, u32> = HashMap::new();
        let mut special = Vec::new();
        let mut user_defined = Vec::new();
        let mut special_ids = HashSet::new();
        let mut names = HashSet::new();
        let mut pieces = Vec::with_capacity(tokens.len());
        let mut eog = HashSet::new();
        for (i, (value, kind)) in tokens.iter().zip(types).enumerate() {
            let Value::String(text) = value else {
                return Err(bad("token vocabulary must contain strings"));
            };
            let kind = number(kind).ok_or_else(|| bad("invalid tokenizer token type"))?;
            if kind == 5 {
                // Unused padding has a real output row but no text piece and no
                // entry in either the normal merge table or special-token matcher.
                pieces.push(Vec::new());
                continue;
            }
            if text.is_empty() || !names.insert(text) {
                return Err(bad("empty or duplicate tokenizer token"));
            }
            let bytes = match kind {
                1 => {
                    let bytes = unescape(text, &reverse)?;
                    if normal.insert(bytes.clone(), i as u32).is_some() {
                        return Err(bad("duplicate normal token bytes"));
                    }
                    bytes
                }
                3 | 4 => {
                    if kind == 4 { user_defined.push(text.clone()); }
                    special.push((text.clone(), i as u32));
                    special_ids.insert(i as u32);
                    text.as_bytes().to_vec()
                }
                _ => return Err(bad(format!("unsupported BPE token type {kind}"))),
            };
            // Some Qwen vocabularies classify </s> as normal in the GGUF.
            // llama.cpp also recognizes it as a control/EOG while retaining its
            // entry in the BPE merge table.
            let qwen_stop = pre == "qwen2" && matches!(text.as_str(),
                "</s>" | "<|im_end|>" | "<|endoftext|>" | "<|fim_pad|>" | "<|repo_name|>" | "<|file_sep|>");
            if qwen_stop && kind == 1 {
                special.push((text.clone(), i as u32));
                special_ids.insert(i as u32);
            }
            if matches!(
                text.as_str(),
                "<|end_of_text|>" | "<|eot_id|>" | "<|eom_id|>" | "[eop]" | "<|user|>" | "<|observation|>"
            ) || qwen_stop || (pre == "inkling2" && text == "<|endoftext|>") {
                eog.insert(i as u32);
            }
            pieces.push(bytes);
        }
        if special.is_empty() {
            return Err(bad("BPE tokenizer requires control-token definitions"));
        }
        let merges = array(m, "tokenizer.ggml.merges")?;
        let encoding = if matches!(pre, "inkling2" | "qwen2") {
            Encoding::Pairs(pairs::PairBpe::new(normal, special, user_defined, merges, &reverse, pattern, pre == "inkling2")?)
        } else {
            ranked_encoding(normal, special, merges, &reverse, pattern)?
        };
        let bos = optional_id(m, "tokenizer.ggml.bos_token_id", tokens.len())?;
        let eos = optional_id(m, "tokenizer.ggml.eos_token_id", tokens.len())?;
        if let Some(id) = eos {
            eog.insert(id);
        }
        for key in ["tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"] {
            if let Some(id) = optional_id(m, key, tokens.len())? {
                eog.insert(id);
            }
        }
        Ok(Self {
            encoding,
            pieces,
            special_ids,
            bos,
            add_bos,
            add_eos: false,
            eos,
            eog,
            constraint_factory: OnceLock::new(),
        })
    }

    pub(crate) fn constraint_factory(&self) -> io::Result<&ConstraintFactory> {
        self.constraint_factory
            .get_or_init(|| ConstraintFactory::new(self))
            .as_ref()
            .map_err(|e| io::Error::new(e.kind(), e.to_string()))
    }

    /// Encode a standalone text input with the checkpoint's automatic BOS policy.
    pub fn encode_text(&self, text: &str) -> io::Result<Vec<u32>> {
        let mut ids = self.encode(text, self.add_bos)?;
        if self.add_eos { ids.push(self.eos.ok_or_else(|| bad("missing automatic EOS"))?); }
        Ok(ids)
    }

    /// Encode ordinary user text with an explicit BOS choice. Reserved spellings remain text.
    pub fn encode(&self, text: &str, add_bos: bool) -> io::Result<Vec<u32>> {
        self.with_bos(self.encode_ordinary(text)?, add_bos)
    }
    /// Encode a rendered model prompt, including its declared control tokens.
    /// Callers rendering user messages must distinguish text from control markup.
    /// `add_bos` explicitly adds BOS; it does not silently follow a model default.
    pub fn encode_special(&self, text: &str, add_bos: bool) -> io::Result<Vec<u32>> {
        let ids = self.encoding.encode(text, true)?;
        self.with_bos(ids, add_bos)
    }
    fn with_bos(&self, mut ids: Vec<u32>, add_bos: bool) -> io::Result<Vec<u32>> {
        if add_bos {
            let bos = self
                .bos
                .ok_or_else(|| bad("BOS requested but absent from metadata"))?;
            ids.insert(0, bos);
        }
        Ok(ids)
    }

    /// Ordinary text treats control spellings literally. Checkpoint-defined
    /// user tokens are still recognized when the pre-tokenizer specifies them.
    pub fn encode_ordinary(&self, text: &str) -> io::Result<Vec<u32>> {
        self.encoding.encode(text, false)
    }
    pub fn token_bytes(&self, token: u32) -> io::Result<Vec<u8>> {
        self.token_bytes_ref(token).map(<[u8]>::to_vec)
    }
    pub(crate) fn token_bytes_ref(&self, token: u32) -> io::Result<&[u8]> {
        self.pieces
            .get(token as usize)
            .map(Vec::as_slice)
            .ok_or_else(|| bad(format!("token ID {token} is outside vocabulary")))
    }
    pub fn decode(&self, tokens: &[u32]) -> io::Result<String> {
        let mut bytes = Vec::new();
        for (index, token) in tokens.iter().enumerate() {
            let piece = self.token_bytes_ref(*token)?;
            let trim_prefix = index == 0 && matches!(&self.encoding, Encoding::Spm(spm) if spm.prefix_space);
            bytes.extend_from_slice(if trim_prefix { piece.strip_prefix(b" ").unwrap_or(piece) } else { piece });
        }
        String::from_utf8(bytes).map_err(|e| {
            bad(format!(
                "token sequence is incomplete or invalid UTF-8: {e}"
            ))
        })
    }
    pub(crate) fn control_id(&self, bytes: &[u8]) -> Option<u32> {
        self.special_ids.iter().copied().find(|&id| self.pieces[id as usize] == bytes)
    }
    pub fn is_eog(&self, token: u32) -> bool {
        self.eog.contains(&token)
    }
    /// Whether GGUF classifies this vocabulary entry as a control token.
    pub fn is_special(&self, token: u32) -> bool {
        self.special_ids.contains(&token)
    }
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos
    }
    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos
    }
    pub fn bos(&self) -> Option<u32> {
        self.bos
    }
    pub fn eos(&self) -> Option<u32> {
        self.eos
    }
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }
}

fn ranked_encoding(normal: HashMap<Vec<u8>, u32>, special: Vec<(String, u32)>, merges: &[Value],
    reverse: &HashMap<char, u8>, pattern: &str) -> io::Result<Encoding> {
    let mut ranks: HashMap<Vec<u8>, u32> = HashMap::new();
    for b in 0u32..=255 {
        let bytes = vec![b as u8];
        if !normal.contains_key(&bytes) {
            return Err(bad("BPE vocabulary is missing a byte fallback"));
        }
        ranks.insert(bytes, b);
    }
    let mut pairs = HashSet::new();
    let mut last: Option<Vec<u8>> = None;
    for (i, merge) in merges.iter().enumerate() {
        let Value::String(merge) = merge else {
            return Err(bad("BPE merges must contain strings"));
        };
        let (left, right) = merge
            .split_once(' ')
            .ok_or_else(|| bad("invalid BPE merge pair"))?;
        let left = unescape(left, reverse)?;
        let right = unescape(right, reverse)?;
        if left.is_empty() || right.is_empty() {
            return Err(bad("empty BPE merge component"));
        }
        let output = [left.as_slice(), right.as_slice()].concat();
        if !normal.contains_key(&output) {
            return Err(bad("BPE merge output is absent from normal vocabulary"));
        }
        let rank = u32::try_from(i)
            .ok()
            .and_then(|n| n.checked_add(256))
            .ok_or_else(|| bad("BPE rank overflow"))?;
        let first = *ranks.entry(output.clone()).or_insert(rank);
        if first != rank && last.as_ref() != Some(&output) {
            return Err(bad("noncontiguous merge priorities for the same bytes cannot use the tiktoken backend"));
        }
        if ![&left, &right]
            .iter()
            .all(|part| normal.contains_key(*part))
        {
            return Err(bad("BPE merge component is absent from normal vocabulary"));
        }
        if !pairs.insert((left, right)) {
            return Err(bad("duplicate BPE merge pair"));
        }
        last = Some(output);
    }
    // Tiktoken ranks joined bytes, while GGUF ranks explicit token pairs.
    // Require every vocabulary decomposition to be permitted by the table.
    // Together with contiguous output groups, this proves equivalent merge
    // choices without assuming vocabulary IDs are merge priorities.
    for bytes in ranks.keys() {
        for split in 1..bytes.len() {
            let (left, right) = bytes.split_at(split);
            if ranks.contains_key(left)
                && ranks.contains_key(right)
                && !pairs.contains(&(left.to_vec(), right.to_vec()))
            {
                return Err(bad(
                    "pair-restricted BPE table is not equivalent to byte-string merge ranks",
                ));
            }
        }
    }
    if ranks.len() != normal.len() {
        return Err(bad(
            "normal vocabulary contains tokens without a byte or merge priority",
        ));
    }
    let mut rank_to_id: HashMap<u32, u32> = ranks
        .iter()
        .map(|(bytes, rank)| (*rank, normal[bytes]))
        .collect();
    if rank_to_id.len() != ranks.len() {
        return Err(bad("duplicate BPE priority"));
    }
    let special_start = ranks
        .values()
        .max()
        .copied()
        .unwrap_or(255)
        .checked_add(1)
        .ok_or_else(|| bad("special rank overflow"))?;
    let mut special_encoder = Vec::new();
    for (i, (text, id)) in special.into_iter().enumerate() {
        let rank = special_start
            .checked_add(u32::try_from(i).map_err(|_| bad("special rank overflow"))?)
            .ok_or_else(|| bad("special rank overflow"))?;
        rank_to_id.insert(rank, id);
        special_encoder.push((text, rank));
    }
    let bpe = CoreBPE::new(
        ranks.into_iter().collect(),
        special_encoder.into_iter().collect(),
        pattern,
    )
    .map_err(|e| bad(format!("cannot build native BPE tokenizer: {e}")))?;
    Ok(Encoding::Ranked(bpe, rank_to_id))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> BTreeMap<String, Value> {
        let mut tokens: Vec<Value> = byte_alphabet()
            .iter()
            .map(|c| Value::String(c.to_string()))
            .collect();
        // Deliberately reverse vocabulary ID order versus merge order.
        tokens.extend(
            ["bc", "ab", "<|begin_of_text|>", "<|eot_id|>"].map(|s| Value::String(s.into())),
        );
        let mut types = vec![Value::Unsigned(1); 258];
        types.extend([Value::Unsigned(3), Value::Unsigned(3)]);
        BTreeMap::from([
            ("tokenizer.ggml.model".into(), Value::String("gpt2".into())),
            (
                "tokenizer.ggml.pre".into(),
                Value::String("llama-bpe".into()),
            ),
            ("tokenizer.ggml.tokens".into(), Value::Array(tokens)),
            ("tokenizer.ggml.token_type".into(), Value::Array(types)),
            (
                "tokenizer.ggml.merges".into(),
                Value::Array(["a b", "b c"].map(|s| Value::String(s.into())).to_vec()),
            ),
            ("tokenizer.ggml.bos_token_id".into(), Value::Unsigned(258)),
            ("tokenizer.ggml.eos_token_id".into(), Value::Unsigned(259)),
        ])
    }
    #[test]
    fn plain_text_uses_the_model_bos_policy_and_preserves_literal_special_tokens() {
        let mut metadata = fixture();
        let ordinary = vec![257, b'c' as u32];
        let with_bos = vec![258, 257, b'c' as u32];
        let llama = Tokenizer::from_metadata(&metadata).unwrap();
        assert_eq!(llama.encode_text("abc").unwrap(), with_bos);
        metadata.insert("tokenizer.ggml.add_bos_token".into(), Value::Bool(false));
        assert_eq!(Tokenizer::from_metadata(&metadata).unwrap().encode_text("abc").unwrap(), ordinary);
        metadata.insert("tokenizer.ggml.pre".into(), Value::String("glm4".into()));
        metadata.insert("tokenizer.ggml.add_bos_token".into(), Value::Bool(true));
        assert_eq!(Tokenizer::from_metadata(&metadata).unwrap().encode_text("abc").unwrap(), with_bos);
        metadata.remove("tokenizer.ggml.add_bos_token");
        assert_eq!(Tokenizer::from_metadata(&metadata).unwrap().encode_text("abc").unwrap(), ordinary);
        metadata.remove("tokenizer.ggml.bos_token_id");
        let glm = Tokenizer::from_metadata(&metadata).unwrap();
        assert_eq!(glm.encode_text("abc").unwrap(), ordinary);
        assert!(glm.encode_text("").unwrap().is_empty());
        assert_eq!(glm.encode_text("<|eot_id|>").unwrap(), glm.encode_ordinary("<|eot_id|>").unwrap());
        assert_eq!(glm.encode_special("<|eot_id|>", false).unwrap(), [259]);
        assert!(glm.encode("abc", true).is_err());
        metadata.insert("tokenizer.ggml.add_bos_token".into(), Value::String("false".into()));
        assert!(Tokenizer::from_metadata(&metadata).is_err());
    }
    #[test]
    fn merge_priority_is_not_vocabulary_id() {
        let t = Tokenizer::from_metadata(&fixture()).unwrap();
        assert_eq!(t.encode("abc", false).unwrap(), [257, b'c' as u32]);
        assert_eq!(t.decode(&[257, b'c' as u32]).unwrap(), "abc");
    }
    #[test]
    fn byte_unicode_and_special_tokens_roundtrip() {
        let t = Tokenizer::from_metadata(&fixture()).unwrap();
        for text in [" hello\n世界🦌", "\t\r\n  ", "I'm 1234567", "<|eot_id|>"] {
            assert_eq!(t.decode(&t.encode(text, false).unwrap()).unwrap(), text);
        }
        assert_eq!(t.encode_special("<|eot_id|>", true).unwrap(), [258, 259]);
        assert!(t.encode("<|eot_id|>", false).unwrap().len() > 1);
        assert!(t.encode_ordinary("<|eot_id|>").unwrap().len() > 1);
        assert!(t.is_eog(259));
        assert!(!t.is_eog(258));
        assert_eq!(t.token_bytes(255).unwrap(), [255]);
        assert!(t.decode(&[255]).is_err());
        assert!(t.token_bytes(999).is_err());
    }
    #[test]
    fn qwen_unused_rows_have_no_piece_and_user_defined_tokens_survive_plain_text() {
        let mut m = fixture();
        m.insert("tokenizer.ggml.pre".into(), Value::String("qwen2".into()));
        let Value::Array(tokens) = m.get_mut("tokenizer.ggml.tokens").unwrap() else { unreachable!() };
        tokens.extend(["[PAD260]", "<tool_call>", "", ""].map(|s| Value::String(s.into())));
        let Value::Array(types) = m.get_mut("tokenizer.ggml.token_type").unwrap() else { unreachable!() };
        types.extend([5, 4, 5, 5].map(Value::Unsigned));
        let tokenizer = Tokenizer::from_metadata(&m).unwrap();
        assert_eq!(tokenizer.vocab_size(), 264);
        assert_eq!(tokenizer.decode(&[260, 262, 263]).unwrap(), "");
        assert!(!tokenizer.is_special(260));
        for special in [true, false] {
            let input = "[PAD260]<tool_call>";
            let ids = if special { tokenizer.encode_special(input, false) } else { tokenizer.encode_ordinary(input) }.unwrap();
            assert!(!ids.contains(&260));
            assert_eq!(ids.last(), Some(&261));
            assert_eq!(tokenizer.decode(&ids).unwrap(), input);
        }
    }

    #[test]
    fn inkling_only_bypasses_merges_for_an_entire_pretokenized_word() {
        let mut m = fixture();
        let Value::Array(tokens) = m.get_mut("tokenizer.ggml.tokens").unwrap() else { unreachable!() };
        tokens.push(Value::String("cab".into()));
        let Value::Array(types) = m.get_mut("tokenizer.ggml.token_type").unwrap() else { unreachable!() };
        types.push(Value::Unsigned(1));
        m.insert("tokenizer.ggml.pre".into(), Value::String("inkling2".into()));
        let t = Tokenizer::from_metadata(&m).unwrap();
        assert_eq!(t.encode_ordinary("cab").unwrap(), [260]);
        assert_eq!(t.encode_ordinary("xcab").unwrap(), [120, 99, 257]);
        assert_eq!(t.encode_special("cab<|eot_id|>", false).unwrap(), [260, 259]);
        m.insert("tokenizer.ggml.pre".into(), Value::String("qwen2".into()));
        assert_eq!(Tokenizer::from_metadata(&m).unwrap().encode_text("cab").unwrap(), [99, 257]);
    }
    #[test]
    fn restricted_pair_tables_fail_instead_of_changing_tokenization() {
        let mut m = fixture();
        let Value::Array(tokens) = m.get_mut("tokenizer.ggml.tokens").unwrap() else {
            unreachable!()
        };
        tokens.push(Value::String("abc".into()));
        let Value::Array(types) = m.get_mut("tokenizer.ggml.token_type").unwrap() else {
            unreachable!()
        };
        types.push(Value::Unsigned(1));
        let Value::Array(merges) = m.get_mut("tokenizer.ggml.merges").unwrap() else {
            unreachable!()
        };
        merges.push(Value::String("ab c".into()));
        assert!(Tokenizer::from_metadata(&m)
            .err()
            .unwrap()
            .to_string()
            .contains("pair-restricted"));
        let Value::Array(merges) = m.get_mut("tokenizer.ggml.merges").unwrap() else {
            unreachable!()
        };
        merges.push(Value::String("a bc".into()));
        assert!(Tokenizer::from_metadata(&m).is_ok());
    }
}
