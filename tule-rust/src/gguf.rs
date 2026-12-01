//! Checked GGUF v3 catalog and typed metadata. The reader never loads tensor payloads.
use std::{
    collections::BTreeMap,
    io::{self, Read, Seek, SeekFrom},
};
fn bad(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}
fn add(a: u64, b: u64) -> io::Result<u64> {
    a.checked_add(b).ok_or_else(|| bad("offset overflow"))
}
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Unsigned(u64),
    Signed(i64),
    Float(f64),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
}
impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Unsigned(n) => Some(*n),
            Self::Signed(n) => (*n).try_into().ok(),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(n) => Some(*n),
            Self::Unsigned(n) => Some(*n as f64),
            Self::Signed(n) => Some(*n as f64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Self::String(s) = self {
            Some(s)
        } else {
            None
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        if let Self::Array(a) = self {
            Some(a)
        } else {
            None
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        if let Self::Bool(b) = self {
            Some(*b)
        } else {
            None
        }
    }
}
#[derive(Debug, Clone)]
pub struct Tensor {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub kind: u32,
    pub offset: u64,
    pub bytes: u64,
}
#[derive(Debug)]
pub struct Catalog {
    pub architecture: String,
    pub data_offset: u64,
    pub tensors: Vec<Tensor>,
    pub weight_bytes: u64,
    pub metadata: BTreeMap<String, Value>,
}
pub fn block_layout(kind: u32) -> io::Result<(u64, u64)> {
    Ok(match kind {
        0 => (1, 4),
        1 | 30 => (1, 2),
        2 | 20 => (32, 18),
        3 => (32, 20),
        6 => (32, 22),
        7 => (32, 24),
        8 => (32, 34),
        10 => (256, 84),
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        _ => {
            return Err(bad(&format!(
                "unsupported GGML type {kind}; refusing to guess its storage size"
            )))
        }
    })
}
struct Reader<R> {
    r: R,
    len: u64,
}
impl<R: Read + Seek> Reader<R> {
    fn bytes<const N: usize>(&mut self) -> io::Result<[u8; N]> {
        if add(self.r.stream_position()?, N as u64)? > self.len.min(256 * 1024 * 1024) {
            return Err(bad("truncated or oversized GGUF header"));
        }
        let mut b = [0; N];
        self.r.read_exact(&mut b)?;
        Ok(b)
    }
    fn u32(&mut self) -> io::Result<u32> {
        Ok(u32::from_le_bytes(self.bytes()?))
    }
    fn u64(&mut self) -> io::Result<u64> {
        Ok(u64::from_le_bytes(self.bytes()?))
    }
    fn string(&mut self) -> io::Result<String> {
        let n = self.u64()?;
        if n > 16 * 1024 * 1024 {
            return Err(bad("string exceeds metadata limit"));
        }
        if add(self.r.stream_position()?, n)? > self.len.min(256 * 1024 * 1024) {
            return Err(bad("truncated string"));
        }
        let mut b = vec![0; n as usize];
        self.r.read_exact(&mut b)?;
        String::from_utf8(b).map_err(|_| bad("non UTF-8 GGUF string"))
    }
    fn value(&mut self, kind: u32) -> io::Result<Value> {
        Ok(match kind {
            0 => Value::Unsigned(u8::from_le_bytes(self.bytes()?) as u64),
            1 => Value::Signed(i8::from_le_bytes(self.bytes()?) as i64),
            2 => Value::Unsigned(u16::from_le_bytes(self.bytes()?) as u64),
            3 => Value::Signed(i16::from_le_bytes(self.bytes()?) as i64),
            4 => Value::Unsigned(self.u32()? as u64),
            5 => Value::Signed(i32::from_le_bytes(self.bytes()?) as i64),
            6 => Value::Float(f32::from_le_bytes(self.bytes()?) as f64),
            7 => match self.bytes::<1>()?[0] {
                0 => Value::Bool(false),
                1 => Value::Bool(true),
                _ => return Err(bad("invalid GGUF boolean")),
            },
            8 => Value::String(self.string()?),
            9 => {
                let t = self.u32()?;
                let n = self.u64()?;
                if t > 12 || t == 9 || n > 10_000_000 {
                    return Err(bad("invalid or oversized metadata array"));
                }
                let mut values = Vec::new();
                values
                    .try_reserve_exact(n as usize)
                    .map_err(|_| bad("metadata allocation failed"))?;
                for _ in 0..n {
                    values.push(self.value(t)?);
                }
                Value::Array(values)
            }
            10 => Value::Unsigned(self.u64()?),
            11 => Value::Signed(i64::from_le_bytes(self.bytes()?)),
            12 => Value::Float(f64::from_le_bytes(self.bytes()?)),
            _ => return Err(bad("unknown metadata type")),
        })
    }
}
pub fn read<R: Read + Seek>(mut input: R) -> io::Result<Catalog> {
    let len = input.seek(SeekFrom::End(0))?;
    input.seek(SeekFrom::Start(0))?;
    let mut r = Reader { r: input, len };
    if r.bytes::<4>()? != *b"GGUF" {
        return Err(bad("not a little-endian GGUF file"));
    }
    if r.u32()? != 3 {
        return Err(bad("only GGUF version 3 is supported"));
    }
    let count = r.u64()?;
    let n_metadata = r.u64()?;
    if count > 1_000_000 || n_metadata > 1_000_000 {
        return Err(bad("catalog count limit exceeded"));
    }
    let mut alignment = 32u64;
    let mut architecture = String::new();
    let mut metadata = BTreeMap::new();
    for _ in 0..n_metadata {
        let key = r.string()?;
        if metadata.contains_key(&key) {
            return Err(bad("duplicate metadata key"));
        }
        let kind = r.u32()?;
        let value = r.value(kind)?;
        if key == "general.architecture" {
            architecture = value
                .as_str()
                .ok_or_else(|| bad("architecture must be a string"))?
                .to_owned();
        } else if key == "general.alignment" {
            if kind != 4 {
                return Err(bad("alignment must be u32"));
            }
            alignment = value.as_u64().ok_or_else(|| bad("alignment must be u32"))?;
        } else if key == "split.count" {
            if !matches!(kind, 2 | 4) {
                return Err(bad("invalid split.count type"));
            }
            if value.as_u64().unwrap_or(0) > 1 {
                return Err(bad(
                    "split GGUF requires a shard-set loader; not implemented",
                ));
            }
        }
        metadata.insert(key, value);
    }
    if alignment == 0 || !alignment.is_power_of_two() || alignment > 1024 * 1024 {
        return Err(bad("invalid tensor alignment"));
    }
    let mut tensors = Vec::new();
    let mut names = BTreeMap::new();
    let mut weight_bytes = 0u64;
    for _ in 0..count {
        let name = r.string()?;
        if names.insert(name.clone(), ()).is_some() {
            return Err(bad("duplicate tensor name"));
        }
        let rank = r.u32()?;
        if !(1..=4).contains(&rank) {
            return Err(bad("unsupported tensor rank"));
        }
        let mut dimensions = Vec::new();
        let mut elements = 1u64;
        for _ in 0..rank {
            let d = r.u64()?;
            if d == 0 {
                return Err(bad("empty tensor dimension"));
            }
            elements = elements
                .checked_mul(d)
                .ok_or_else(|| bad("tensor shape overflow"))?;
            dimensions.push(d);
        }
        let kind = r.u32()?;
        let offset = r.u64()?;
        let (block, size) = block_layout(kind)?;
        if dimensions[0] % block != 0 {
            return Err(bad("quantized row is not block aligned"));
        }
        let bytes = (elements / block)
            .checked_mul(size)
            .ok_or_else(|| bad("tensor byte size overflow"))?;
        if offset % alignment != 0 {
            return Err(bad("tensor offset misaligned"));
        }
        weight_bytes = add(weight_bytes, bytes)?;
        tensors.push(Tensor {
            name,
            dimensions,
            kind,
            offset,
            bytes,
        });
    }
    let header = r.r.stream_position()?;
    let data_offset = add(header, alignment - 1)? & !(alignment - 1);
    if data_offset > len {
        return Err(bad("missing aligned tensor payload"));
    }
    let mut ranges = Vec::new();
    for t in &tensors {
        let start = add(data_offset, t.offset)?;
        let end = add(start, t.bytes)?;
        if end > len {
            return Err(bad("tensor exceeds file bounds"));
        }
        ranges.push((start, end));
    }
    ranges.sort_unstable();
    for pair in ranges.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(bad("overlapping tensor payloads"));
        }
    }
    Ok(Catalog {
        architecture,
        data_offset,
        tensors,
        weight_bytes,
        metadata,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    fn fixture(offset: u64) -> Vec<u8> {
        let mut b = b"GGUF".to_vec();
        b.extend(3u32.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(0u64.to_le_bytes());
        b.extend(1u64.to_le_bytes());
        b.extend(b"x");
        b.extend(1u32.to_le_bytes());
        b.extend(4u64.to_le_bytes());
        b.extend(0u32.to_le_bytes());
        b.extend(offset.to_le_bytes());
        while b.len() % 32 != 0 {
            b.push(0);
        }
        b.extend([0; 16]);
        b
    }
    #[test]
    fn unsupported_type_is_rejected() {
        let mut b = fixture(0);
        b[45..49].copy_from_slice(&999u32.to_le_bytes());
        assert!(read(Cursor::new(b))
            .unwrap_err()
            .to_string()
            .contains("unsupported GGML type"));
    }
    #[test]
    fn quantized_row_must_fit_a_block() {
        let mut b = fixture(0);
        b[45..49].copy_from_slice(&12u32.to_le_bytes());
        assert!(read(Cursor::new(b))
            .unwrap_err()
            .to_string()
            .contains("block aligned"));
    }
    #[test]
    fn valid_f32() {
        let c = read(Cursor::new(fixture(0))).unwrap();
        assert_eq!(c.weight_bytes, 16);
    }
    #[test]
    fn rejects_out_of_bounds() {
        assert!(read(Cursor::new(fixture(32))).is_err());
    }
    #[test]
    fn rejects_offset_overflow() {
        assert!(read(Cursor::new(fixture(u64::MAX - 31))).is_err());
    }
    #[test]
    fn truncated_files_return_errors() {
        let b = fixture(0);
        for n in 0..b.len() {
            assert!(
                read(Cursor::new(&b[..n])).is_err(),
                "accepted truncation {n}"
            );
        }
    }
    #[test]
    fn retains_typed_metadata_arrays_and_strings() {
        let mut encoded = Vec::new();
        encoded.extend(2u64.to_le_bytes());
        encoded.extend(b"ok");
        let mut r = Reader {
            len: encoded.len() as u64,
            r: Cursor::new(encoded),
        };
        assert_eq!(r.value(8).unwrap(), Value::String("ok".into()));
        let mut array = Vec::new();
        array.extend(5u32.to_le_bytes());
        array.extend(2u64.to_le_bytes());
        array.extend((-3i32).to_le_bytes());
        array.extend(7i32.to_le_bytes());
        let mut r = Reader {
            len: array.len() as u64,
            r: Cursor::new(array),
        };
        assert_eq!(
            r.value(9).unwrap(),
            Value::Array(vec![Value::Signed(-3), Value::Signed(7)])
        );
    }
}
