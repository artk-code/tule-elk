//! GGUF BPE merges rank explicit pairs of model token IDs. Some vocabularies
//! also allow an exact pre-tokenized word to bypass merging.
use super::{bad, unescape, Value};
use fancy_regex::Regex;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
    io,
};

pub(super) struct PairBpe {
    normal: HashMap<Vec<u8>, u32>,
    pairs: HashMap<(u32, u32), (usize, u32)>,
    bytes: [u32; 256],
    whole_words: bool,
    words: Regex,
    special: HashMap<String, u32>,
    special_pattern: Regex,
    user_pattern: Option<Regex>,
}

struct Symbol {
    id: u32,
    prev: usize,
    next: usize,
}

type Queue = BinaryHeap<Reverse<(usize, usize, usize, u32)>>;
const END: usize = usize::MAX;

impl PairBpe {
    pub(super) fn new(
        normal: HashMap<Vec<u8>, u32>,
        specials: Vec<(String, u32)>,
        user_defined: Vec<String>,
        merges: &[Value],
        alphabet: &HashMap<char, u8>,
        pattern: &str,
        whole_words: bool,
    ) -> io::Result<Self> {
        let mut bytes = [0; 256];
        for (value, id) in bytes.iter_mut().enumerate() {
            *id = *normal
                .get(&[value as u8][..])
                .ok_or_else(|| bad("BPE vocabulary is missing a byte fallback"))?;
        }
        let mut pairs = HashMap::with_capacity(merges.len());
        for (rank, entry) in merges.iter().enumerate() {
            let Value::String(entry) = entry else {
                return Err(bad("BPE merges must contain strings"));
            };
            let (left, right) = entry
                .split_once(' ')
                .ok_or_else(|| bad("invalid BPE merge pair"))?;
            let left = unescape(left, alphabet)?;
            let right = unescape(right, alphabet)?;
            let symbol = |bytes: &[u8]| {
                normal
                    .get(bytes)
                    .copied()
                    .ok_or_else(|| bad("BPE merge references an absent normal token"))
            };
            let pair = (symbol(&left)?, symbol(&right)?);
            let merged = symbol(&[left, right].concat())?;
            if pairs.insert(pair, (rank, merged)).is_some() {
                return Err(bad("duplicate BPE merge pair"));
            }
        }
        let special: HashMap<_, _> = specials.into_iter().collect();
        let regex = |pattern: &str| {
            Regex::new(pattern).map_err(|e| bad(format!("invalid BPE pattern: {e}")))
        };
        let marker_regex = |mut names: Vec<&String>| {
            names.sort_unstable_by_key(|s| Reverse(s.len()));
            let pattern = names
                .into_iter()
                .map(|s| fancy_regex::escape(s))
                .collect::<Vec<_>>()
                .join("|");
            regex(&pattern)
        };
        let special_pattern = marker_regex(special.keys().collect())?;
        let user_pattern = if user_defined.is_empty() {
            None
        } else {
            Some(marker_regex(user_defined.iter().collect())?)
        };
        let normal = if whole_words { normal } else { HashMap::new() };
        Ok(Self {
            normal,
            pairs,
            bytes,
            whole_words,
            words: regex(pattern)?,
            special,
            special_pattern,
            user_pattern,
        })
    }

    pub(super) fn encode(&self, text: &str, special: bool) -> io::Result<Vec<u32>> {
        let mut out = Vec::new();
        let mut start = 0;
        let markers = if special {
            Some(&self.special_pattern)
        } else {
            self.user_pattern.as_ref()
        };
        if let Some(markers) = markers {
            for found in markers.find_iter(text) {
                let found =
                    found.map_err(|e| bad(format!("BPE control-token matching failed: {e}")))?;
                self.ordinary(&text[start..found.start()], &mut out)?;
                out.push(self.special[found.as_str()]);
                start = found.end();
            }
        }
        self.ordinary(&text[start..], &mut out)?;
        Ok(out)
    }

    fn ordinary(&self, text: &str, out: &mut Vec<u32>) -> io::Result<()> {
        let mut end = 0;
        for word in self.words.find_iter(text) {
            let word = word.map_err(|e| bad(format!("BPE pre-tokenization failed: {e}")))?;
            if word.start() != end {
                return Err(bad("BPE pre-tokenizer skipped input"));
            }
            end = word.end();
            self.merge_word(word.as_str().as_bytes(), out);
        }
        if end != text.len() {
            return Err(bad("BPE pre-tokenizer skipped trailing input"));
        }
        Ok(())
    }

    fn enqueue(&self, nodes: &[Symbol], queue: &mut Queue, left: usize) {
        if left == END {
            return;
        }
        let right = nodes[left].next;
        if right != END {
            if let Some(&(rank, id)) = self.pairs.get(&(nodes[left].id, nodes[right].id)) {
                queue.push(Reverse((rank, left, right, id)));
            }
        }
    }

    fn merge_word(&self, word: &[u8], out: &mut Vec<u32>) {
        if word.len() == 1 {
            out.push(self.bytes[word[0] as usize]);
            return;
        }
        if self.whole_words {
            if let Some(&id) = self.normal.get(word) {
                out.push(id);
                return;
            }
        }
        let mut nodes: Vec<_> = word
            .iter()
            .enumerate()
            .map(|(i, &b)| Symbol {
                id: self.bytes[b as usize],
                prev: i.checked_sub(1).unwrap_or(END),
                next: if i + 1 < word.len() { i + 1 } else { END },
            })
            .collect();
        let mut queue = Queue::new();
        for i in 0..nodes.len() {
            self.enqueue(&nodes, &mut queue, i);
        }
        // Ties at the same merge priority go to the leftmost occurrence.
        while let Some(Reverse((rank, left, right, id))) = queue.pop() {
            if nodes[left].next != right
                || self.pairs.get(&(nodes[left].id, nodes[right].id)) != Some(&(rank, id))
            {
                continue;
            }
            let next = nodes[right].next;
            nodes[left].id = id;
            nodes[left].next = next;
            nodes[right].next = END;
            if next != END {
                nodes[next].prev = left;
            }
            self.enqueue(&nodes, &mut queue, nodes[left].prev);
            self.enqueue(&nodes, &mut queue, left);
        }
        let mut i = 0;
        while i < nodes.len() {
            out.push(nodes[i].id);
            i = nodes[i].next;
        }
    }
}
