//! Disposable numerical reference: expand encoded rows using our scalar decoder.
//! This is a test artifact generator, not a runtime loading/conversion feature.
use std::{
    env,
    fs::File,
    io::{self, BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write},
    path::Path,
};
use tule_rust::{gguf, quant};
fn u32v(r: &mut Cursor<&[u8]>) -> io::Result<u32> {
    let mut b = [0; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn u64v(r: &mut Cursor<&[u8]>) -> io::Result<u64> {
    let mut b = [0; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn string(r: &mut Cursor<&[u8]>) -> io::Result<String> {
    let n = u64v(r)?;
    let mut b = vec![0; n as usize];
    r.read_exact(&mut b)?;
    String::from_utf8(b).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}
fn skip(r: &mut Cursor<&[u8]>, kind: u32) -> io::Result<()> {
    let n = match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4 | 5 | 6 => 4,
        10 | 11 | 12 => 8,
        8 => {
            let n = u64v(r)?;
            r.seek(SeekFrom::Current(n as i64))?;
            return Ok(());
        }
        9 => {
            let t = u32v(r)?;
            let n = u64v(r)?;
            for _ in 0..n {
                skip(r, t)?
            }
            return Ok(());
        }
        _ => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unknown GGUF type",
            ))
        }
    };
    r.seek(SeekFrom::Current(n))?;
    Ok(())
}
fn write_string(w: &mut Vec<u8>, s: &str) {
    w.extend((s.len() as u64).to_le_bytes());
    w.extend(s.as_bytes());
}
fn main() -> io::Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: dequantize_reference INPUT OUTPUT",
        ));
    }
    let mut input = File::open(Path::new(&args[1]))?;
    let catalog = gguf::read(BufReader::new(input.try_clone()?))?;
    input.seek(SeekFrom::Start(0))?;
    let mut original_header = vec![0; catalog.data_offset as usize];
    input.read_exact(&mut original_header)?;
    let mut r = Cursor::new(original_header.as_slice());
    r.set_position(16);
    let nmeta = u64v(&mut r)?;
    let mut file_type_position = None;
    for _ in 0..nmeta {
        let name = string(&mut r)?;
        let kind = u32v(&mut r)?;
        if name == "general.file_type" && kind == 4 {
            file_type_position = Some(r.position() as usize)
        }
        skip(&mut r, kind)?;
    }
    let metadata_end = r.position() as usize;
    let mut header = original_header[..metadata_end].to_vec();
    if let Some(pos) = file_type_position {
        header[pos..pos + 4].copy_from_slice(&0u32.to_le_bytes());
    }
    let alignment = catalog
        .metadata
        .get("general.alignment")
        .and_then(|v| v.as_u64())
        .unwrap_or(32);
    let mut offsets = Vec::new();
    let mut end = 0u64;
    for t in &catalog.tensors {
        end = (end + alignment - 1) & !(alignment - 1);
        offsets.push(end);
        write_string(&mut header, &t.name);
        header.extend((t.dimensions.len() as u32).to_le_bytes());
        for d in &t.dimensions {
            header.extend(d.to_le_bytes());
        }
        header.extend(0u32.to_le_bytes());
        header.extend(end.to_le_bytes());
        end += t.dimensions.iter().product::<u64>() * 4;
    }
    while header.len() as u64 % alignment != 0 {
        header.push(0);
    }
    let mut output = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&args[2])?);
    output.write_all(&header)?;
    let mut payload_position = 0u64;
    for (t, offset) in catalog.tensors.iter().zip(offsets) {
        while payload_position < offset {
            output.write_all(&[0])?;
            payload_position += 1;
        }
        input.seek(SeekFrom::Start(catalog.data_offset + t.offset))?;
        let width = t.dimensions[0] as usize;
        let rows = t.dimensions.iter().skip(1).product::<u64>();
        let mut encoded = vec![0; quant::row_bytes(t.kind, width)?];
        let mut decoded = vec![0.0; width];
        let mut raw = vec![0u8; width * 4];
        for _ in 0..rows {
            input.read_exact(&mut encoded)?;
            quant::decode_row(t.kind, &encoded, &mut decoded)?;
            for (b, v) in raw.chunks_exact_mut(4).zip(&decoded) {
                b.copy_from_slice(&v.to_le_bytes());
            }
            output.write_all(&raw)?;
            payload_position += raw.len() as u64;
        }
    }
    output.flush()?;
    output.get_ref().sync_all()?;
    eprintln!(
        "Expanded {} tensors to {} payload bytes using native Rust scalar decoder",
        catalog.tensors.len(),
        payload_position
    );
    Ok(())
}
