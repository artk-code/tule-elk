//! Safe scalar GGUF dense-weight kernels. Encoded weights stay encoded.
use half::f16;
use rayon::prelude::*;
use std::io;
fn bad(s: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, s)
}

/// GGML type ID -> (elements per block, encoded bytes per block).
fn encoding(kind: u32) -> io::Result<(usize, usize)> {
    Ok(match kind {
        0 => (1, 4), 1 | 30 => (1, 2),
        2 | 20 => (32, 18), 3 => (32, 20), 6 => (32, 22), 7 => (32, 24), 8 => (32, 34),
        12 => (256, 144), 13 => (256, 176), 14 => (256, 210),
        _ => return Err(bad("unsupported native encoding; supported: F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL")),
    })
}
pub fn row_bytes(kind: u32, width: usize) -> io::Result<usize> {
    let (elements, bytes) = encoding(kind)?;
    if width % elements != 0 {
        return Err(bad(
            "quantized row width must contain complete encoding blocks",
        ));
    }
    (width / elements)
        .checked_mul(bytes)
        .ok_or_else(|| bad("encoded row size overflow"))
}
#[inline]
fn fp16(bytes: &[u8]) -> f32 {
    f16::from_bits(u16::from_le_bytes([bytes[0], bytes[1]])).to_f32()
}
#[inline]
fn bf16(bytes: &[u8]) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes([bytes[0], bytes[1]])) << 16)
}
#[inline]
fn fp32(bytes: &[u8]) -> f32 {
    f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

// Six-bit scale/minimum fields are interleaved across twelve bytes.
// The upper two bits of the first eight bytes complete fields 4..7.
#[inline]
fn scale_min_k4(scales: &[u8], group: usize) -> (u8, u8) {
    if group < 4 {
        (scales[group] & 63, scales[group + 4] & 63)
    } else {
        (
            (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4),
            (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4),
        )
    }
}

/// Decode one previously shape-checked block. Quant storage layout follows
/// ggml-quants.c/ggml-common.h (MIT); independent upstream fixtures exercise it.
#[inline]
fn decode_block(kind: u32, raw: &[u8], out: &mut [f32]) {
    match kind {
        2 | 3 | 6 | 7 => {
            let d = fp16(raw);
            let affine = matches!(kind, 3 | 7);
            let minimum = if affine { fp16(&raw[2..]) } else { 0.0 };
            let five_bits = matches!(kind, 6 | 7);
            let high_start = if affine { 4 } else { 2 };
            let high = if five_bits {
                u32::from_le_bytes(raw[high_start..high_start + 4].try_into().unwrap())
            } else {
                0
            };
            let low_start = high_start + if five_bits { 4 } else { 0 };
            let center = if affine {
                0
            } else if five_bits {
                16
            } else {
                8
            };
            for j in 0..16 {
                let packed = raw[low_start + j];
                let low = (packed & 15) as i32
                    + if five_bits {
                        (((high >> j) & 1) * 16) as i32
                    } else {
                        0
                    };
                let upper = (packed >> 4) as i32
                    + if five_bits {
                        (((high >> (j + 16)) & 1) * 16) as i32
                    } else {
                        0
                    };
                let first = (low - center) as f32 * d;
                let second = (upper - center) as f32 * d;
                out[j] = if affine { first + minimum } else { first };
                out[j + 16] = if affine { second + minimum } else { second };
            }
        }
        8 => {
            let d = fp16(raw);
            for (v, q) in out.iter_mut().zip(&raw[2..]) {
                *v = (*q as i8) as f32 * d;
            }
        }
        20 => {
            // GGML IQ4_NL stores a shared FP16 scale and two halves of codebook indices.
            const LEVELS: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
            let scale = fp16(raw);
            for (j, &packed) in raw[2..].iter().enumerate() {
                out[j] = scale * f32::from(LEVELS[(packed & 15) as usize]);
                out[j + 16] = scale * f32::from(LEVELS[(packed >> 4) as usize]);
            }
        }
        12 | 13 => {
            let d = fp16(raw);
            let dmin = fp16(&raw[2..]);
            let scales = &raw[4..16];
            let low_start = if kind == 13 { 48 } else { 16 };
            for group in 0..8 {
                let (scale, minimum) = scale_min_k4(scales, group);
                let factor = d * scale as f32;
                let bias = dmin * minimum as f32;
                for j in 0..32 {
                    let packed = raw[low_start + (group / 2) * 32 + j];
                    let mut quant = (packed >> ((group % 2) * 4)) & 15;
                    if kind == 13 && raw[16 + j] & (1 << group) != 0 {
                        quant += 16;
                    }
                    out[group * 32 + j] = factor * quant as f32 - bias;
                }
            }
        }
        14 => {
            let d = fp16(&raw[208..]);
            for half in 0..2 {
                for j in 0..32 {
                    let packed_high = raw[128 + half * 32 + j];
                    for quarter in 0..4 {
                        let packed_low = raw[half * 64 + j + (quarter % 2) * 32];
                        let low = (packed_low >> ((quarter / 2) * 4)) & 15;
                        let high = ((packed_high >> (quarter * 2)) & 3) << 4;
                        let quant = (low | high) as i32 - 32;
                        let scale = (raw[192 + half * 8 + quarter * 2 + j / 16] as i8) as f32;
                        out[half * 128 + quarter * 32 + j] = d * scale * quant as f32;
                    }
                }
            }
        }
        _ => unreachable!("encoding was validated before block decoding"),
    }
}

pub fn decode_row(kind: u32, bytes: &[u8], out: &mut [f32]) -> io::Result<()> {
    if bytes.len() != row_bytes(kind, out.len())? {
        return Err(bad("encoded row length mismatch"));
    }
    match kind {
        0 => {
            for (v, raw) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *v = fp32(raw);
            }
        }
        1 => {
            for (v, raw) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *v = fp16(raw);
            }
        }
        30 => {
            for (v, raw) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                *v = bf16(raw);
            }
        }
        _ => {
            let (elements, stride) = encoding(kind)?;
            for (raw, block) in bytes
                .chunks_exact(stride)
                .zip(out.chunks_exact_mut(elements))
            {
                decode_block(kind, raw, block);
            }
        }
    }
    Ok(())
}

#[inline]
fn dot(kind: u32, row: &[u8], x: &[f32]) -> f32 {
    match kind {
        0 => row
            .chunks_exact(4)
            .zip(x)
            .fold(0.0, |sum, (raw, value)| sum + fp32(raw) * value),
        1 => row
            .chunks_exact(2)
            .zip(x)
            .fold(0.0, |sum, (raw, value)| sum + fp16(raw) * value),
        30 => row
            .chunks_exact(2)
            .zip(x)
            .fold(0.0, |sum, (raw, value)| sum + bf16(raw) * value),
        8 => {
            let mut sum = 0.0f32;
            for (block, values) in row.chunks_exact(34).zip(x.chunks_exact(32)) {
                let scale = fp16(block);
                for j in 0..32 {
                    sum += (block[j + 2] as i8) as f32 * scale * values[j];
                }
            }
            sum
        }
        _ => {
            // At most one superblock is expanded at a time: 1 KiB per worker.
            // No per-row heap allocation and no whole-model dequantization.
            let (elements, stride) = encoding(kind).expect("validated encoding");
            let mut scratch = [0.0f32; 256];
            let mut sum = 0.0f32;
            for (raw, values) in row.chunks_exact(stride).zip(x.chunks_exact(elements)) {
                decode_block(kind, raw, &mut scratch[..elements]);
                for (weight, value) in scratch[..elements].iter().zip(values) {
                    sum += weight * value;
                }
            }
            sum
        }
    }
}

/// GGUF dim[0] is the contiguous row width; each output corresponds to one row.
/// Parallelism is across independent rows, never across a row's reduction.
pub fn matvec(
    kind: u32,
    bytes: &[u8],
    width: usize,
    height: usize,
    x: &[f32],
    out: &mut [f32],
) -> io::Result<()> {
    let stride = row_bytes(kind, width)?;
    if width == 0
        || height == 0
        || x.len() != width
        || out.len() != height
        || stride.checked_mul(height) != Some(bytes.len())
    {
        return Err(bad("matrix/vector shape mismatch"));
    }
    if height >= 256 {
        out.par_iter_mut()
            .enumerate()
            .with_min_len(64)
            .for_each(|(i, value)| {
                *value = dot(kind, &bytes[i * stride..(i + 1) * stride], x);
            });
    } else {
        for (i, value) in out.iter_mut().enumerate() {
            *value = dot(kind, &bytes[i * stride..(i + 1) * stride], x);
        }
    }
    Ok(())
}

/// Encoded GGUF matrix times a batch of input rows. Inputs and outputs are
/// token-major (`[batch, width]` and `[batch, height]`). Each encoded weight tile
/// is decoded once for the entire batch, then multiplied by a native Rust
/// packed SGEMM kernel. Only a small tile is expanded; stored model weights stay
/// encoded. Unlike repeated matvec, weights and decoding are reused across
/// tokens. SGEMM may reassociate FP32 additions; it does not requantize weights.
#[allow(unsafe_code)]
pub fn matmul_batch(
    kind: u32,
    bytes: &[u8],
    width: usize,
    height: usize,
    inputs: &[f32],
    batch: usize,
    outputs: &mut [f32],
) -> io::Result<()> {
    let stride = row_bytes(kind, width)?;
    if width == 0
        || height == 0
        || batch == 0
        || width.checked_mul(batch) != Some(inputs.len())
        || height.checked_mul(batch) != Some(outputs.len())
        || stride.checked_mul(height) != Some(bytes.len())
        || width > isize::MAX as usize
        || batch > isize::MAX as usize
    {
        return Err(bad("batched matrix shape mismatch"));
    }
    if batch == 1 {
        return matvec(kind, bytes, width, height, inputs, outputs);
    }
    // Output-neuron-major scratch allows Rayon workers to own disjoint tiles
    // while GEMM reads the same token-major input with transposed strides.
    let mut transposed = Vec::new();
    transposed
        .try_reserve_exact(outputs.len())
        .map_err(|_| bad("batch matrix allocation failed"))?;
    transposed.resize(outputs.len(), 0.0f32);
    const TILE_ROWS: usize = 64;
    let tile_len = batch
        .checked_mul(TILE_ROWS)
        .ok_or_else(|| bad("batch tile size overflow"))?;
    transposed
        .par_chunks_mut(tile_len)
        .enumerate()
        .try_for_each_init(Vec::<f32>::new, |decoded, (tile, out)| -> io::Result<()> {
            let rows = out.len() / batch;
            let needed = width
                .checked_mul(rows)
                .ok_or_else(|| bad("batch tile size overflow"))?;
            if needed > decoded.len() {
                decoded
                    .try_reserve_exact(needed - decoded.len())
                    .map_err(|_| bad("batch decode allocation failed"))?;
            }
            decoded.resize(needed, 0.0);
            let first_row = tile * TILE_ROWS;
            for (i, row) in decoded.chunks_exact_mut(width).enumerate() {
                let offset = (first_row + i) * stride;
                decode_row(kind, &bytes[offset..offset + stride], row)?;
            }
            // SAFETY: the validated buffers cover every element reached by the
            // nonnegative strides. A=[rows,width], B=input^T=[width,batch],
            // C=[rows,batch]. A/B are immutable and C is this worker's unique
            // output slice. No model pointer, alias, or device memory escapes.
            unsafe {
                matrixmultiply::sgemm(
                    rows,
                    width,
                    batch,
                    1.0,
                    decoded.as_ptr(),
                    width as isize,
                    1,
                    inputs.as_ptr(),
                    1,
                    width as isize,
                    0.0,
                    out.as_mut_ptr(),
                    batch as isize,
                    1,
                );
            }
            Ok(())
        })?;
    outputs
        .par_chunks_exact_mut(height)
        .enumerate()
        .for_each(|(token, row)| {
            for (neuron, output) in row.iter_mut().enumerate() {
                *output = transposed[neuron * batch + token];
            }
        });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn q8_signed_endpoints_and_scaling() {
        let mut row = vec![0u8; 34];
        row[..2].copy_from_slice(&f16::from_f32(0.5).to_bits().to_le_bytes());
        row[2] = (-128i8) as u8;
        row[3] = 127;
        row[4] = (-1i8) as u8;
        let mut out = [0.0; 32];
        decode_row(8, &row, &mut out).unwrap();
        assert_eq!(&out[..4], &[-64.0, 63.5, -0.5, 0.0]);
    }
    #[test]
    fn q8_matvec_matches_independent_dequantized_dot_and_rows() {
        let mut bytes = Vec::new();
        for scale in [0.25f32, -0.5] {
            bytes.extend(f16::from_f32(scale).to_bits().to_le_bytes());
            bytes.extend((0..32).map(|i| (i as i8 - 16) as u8));
        }
        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 12.0) / 4.0).collect();
        let expected: f32 = (0..32).map(|i| (i as f32 - 16.0) * x[i]).sum();
        let mut out = [0.0; 2];
        matvec(8, &bytes, 32, 2, &x, &mut out).unwrap();
        assert_eq!(out, [expected * 0.25, expected * -0.5]);
    }
    #[test]
    fn q8_rejects_partial_block_without_modifying_output() {
        let mut out = [123.0];
        assert!(matvec(8, &[0; 34], 31, 1, &[0.0; 31], &mut out).is_err());
        assert_eq!(out, [123.0]);
    }
    #[test]
    fn fp16_subnormal_and_fp32_rows() {
        let mut out = [0.0; 2];
        decode_row(1, &[1, 0, 0, 60], &mut out).unwrap();
        assert_eq!(out, [2.0f32.powi(-24), 1.0]);
        let raw: Vec<u8> = [1.0f32, -2.0, 4.0, 8.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        matvec(0, &raw, 2, 2, &[3.0, 2.0], &mut out).unwrap();
        assert_eq!(out, [-1.0, 28.0]);
    }
    #[test]
    fn batched_f32_f16_q8_match_independent_double_reductions() {
        let width = 96;
        let height = 131; // two full tiles and one partial tile
        let batch = 9;
        let inputs: Vec<f32> = (0..batch * width)
            .map(|i| ((i * 11 % 53) as f32 - 26.0) / 23.0)
            .collect();
        for kind in [0, 1, 8, 30] {
            let mut encoded = Vec::new();
            let mut exact = Vec::new();
            for row in 0..height {
                if kind == 8 {
                    for block in 0..width / 32 {
                        let scale = f16::from_f32((row as f32 + block as f32 + 1.0) / 1024.0);
                        encoded.extend(scale.to_bits().to_le_bytes());
                        for j in 0..32 {
                            let q = ((row * 13 + block * 17 + j * 3) % 255) as i8;
                            encoded.push(q as u8);
                            exact.push(q as f32 * scale.to_f32());
                        }
                    }
                } else {
                    for col in 0..width {
                        let weight = ((row * 17 + col * 3) % 61) as f32 / 37.0 - 0.8;
                        if kind == 0 {
                            encoded.extend(weight.to_le_bytes());
                            exact.push(weight);
                        } else if kind == 30 {
                            let value = half::bf16::from_f32(weight);
                            encoded.extend(value.to_le_bytes());
                            exact.push(value.to_f32());
                        } else {
                            let value = f16::from_f32(weight);
                            encoded.extend(value.to_bits().to_le_bytes());
                            exact.push(value.to_f32());
                        }
                    }
                }
            }
            let mut actual = vec![0.0; batch * height];
            matmul_batch(kind, &encoded, width, height, &inputs, batch, &mut actual).unwrap();
            for (token, input) in inputs.chunks_exact(width).enumerate() {
                for (row, weights) in exact.chunks_exact(width).enumerate() {
                    let expected = weights
                        .iter()
                        .zip(input)
                        .fold(0.0f64, |sum, (w, x)| sum + *w as f64 * *x as f64);
                    let magnitude: f64 = weights
                        .iter()
                        .zip(input)
                        .map(|(w, x)| (*w as f64 * *x as f64).abs())
                        .sum();
                    assert!(
                        (actual[token * height + row] as f64 - expected).abs()
                            < 2e-6 * magnitude.max(1.0),
                        "kind {kind}, token {token}, row {row}"
                    );
                }
            }
            let mut single = vec![0.0; height];
            matmul_batch(
                kind,
                &encoded,
                width,
                height,
                &inputs[..width],
                1,
                &mut single,
            )
            .unwrap();
            let mut reference = vec![0.0; height];
            matvec(
                kind,
                &encoded,
                width,
                height,
                &inputs[..width],
                &mut reference,
            )
            .unwrap();
            assert_eq!(single, reference);
        }
    }
}
