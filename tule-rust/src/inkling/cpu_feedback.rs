//! Optional resident CPU weights for the small dense Inkling loop controllers.
//! Gain and forget share a single packed matrix with adjacent output channels.
use super::{product, zeros, FileWeights, Matrix, WeightSource};
use std::{io, sync::OnceLock};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Placement {
    Off,
    Decode,
    All,
}
pub(super) fn placement() -> Placement {
    static MODE: OnceLock<Placement> = OnceLock::new();
    *MODE.get_or_init(
        || match std::env::var("TULEELK_INKLING_CPU_FEEDBACK").as_deref() {
            Ok("1") | Ok("all") => Placement::All,
            Ok("decode") => Placement::Decode,
            _ => Placement::Off,
        },
    )
}

// A decode-only pack stores each tile's consecutive input rows together.
// The accumulator stays local while preserving scalar multiplication and sum order.
const TILE: usize = 64;

pub(super) struct Packed {
    tiled: bool,
    rank: usize,
    width: usize,
    weights: Coefficients,
}

enum Coefficients {
    F32 { down: Vec<f32>, expand: Vec<f32> },
    #[cfg(target_arch = "x86_64")]
    High16 { down: Vec<u16>, expand: Vec<u16> },
}

impl Packed {
    pub(super) fn load(
        weights: &FileWeights,
        down: Matrix,
        gain: Matrix,
        forget: Matrix,
    ) -> io::Result<Option<Self>> {
        if placement() == Placement::Off || [down, gain, forget].iter().any(|m| m.kind != 0) {
            return Ok(None);
        }
        Self::pack_f32(
            weights,
            down,
            gain,
            forget,
            placement() == Placement::Decode,
        )
        .map(Some)
    }
    fn pack_f32(
        weights: &impl WeightSource,
        down: Matrix,
        gain: Matrix,
        forget: Matrix,
        decode: bool,
    ) -> io::Result<Self> {
        let width = down.w;
        let rank = down.h;
        let tiled = decode && width.is_multiple_of(TILE) && rank.is_multiple_of(TILE);
        let mut a = zeros(product(width, rank)?)?;
        let mut b = zeros(product(width, rank)?)?;
        let pack =
            |matrix: Matrix, offset: usize, stride: usize, dst: &mut [f32]| -> io::Result<()> {
                let raw = weights.read_range(matrix.off, matrix.bytes)?;
                for (row, bytes) in raw.chunks_exact(4 * matrix.w).enumerate() {
                    for (col, word) in bytes.chunks_exact(4).enumerate() {
                        let out = offset + row;
                        let at = if tiled {
                            (out / TILE * matrix.w + col) * TILE + out % TILE
                        } else {
                            col * stride + out
                        };
                        dst[at] = f32::from_le_bytes(word.try_into().expect("float32 word"));
                    }
                }
                Ok(())
            };
        pack(down, 0, rank, &mut a)?;
        pack(gain, 0, width, &mut b)?;
        pack(forget, gain.h, width, &mut b)?;
        // Some checkpoints store BF16 coefficients in F32 tensors. Accept the
        // compact form only when both matrices expand to identical bit patterns.
        #[cfg(target_arch = "x86_64")]
        if tiled
            && std::is_x86_feature_detected!("avx512f")
            && a.iter().chain(&b).all(|v| v.to_bits() & 0xffff == 0)
        {
            let high = |values: Vec<f32>| {
                values.iter().map(|v| (v.to_bits() >> 16) as u16).collect()
            };
            return Ok(Self {
                tiled,
                width,
                rank,
                weights: Coefficients::High16 { down: high(a), expand: high(b) },
            });
        }
        Ok(Self {
            tiled,
            width,
            rank,
            weights: Coefficients::F32 { down: a, expand: b },
        })
    }

    pub(super) fn project(&self, x: &[f32]) -> io::Result<Vec<f32>> {
        match &self.weights {
            #[cfg(target_arch = "x86_64")]
            Coefficients::High16 { down, expand } => {
                let gate = dense_high16(x, down, self.width, self.rank)?;
                dense_high16(&gate, expand, self.rank, self.width)
            }
            Coefficients::F32 { down, expand } => {
                let project = if self.tiled { dense_tiled } else { dense };
                let gate = project(x, down, self.width, self.rank)?;
                project(&gate, expand, self.rank, self.width)
            }
        }
    }
}

fn dense_tiled(input: &[f32], weights: &[f32], inner: usize, cols: usize) -> io::Result<Vec<f32>> {
    let rows = input.len() / inner;
    assert_eq!(rows.checked_mul(inner), Some(input.len()));
    let mut output = zeros(product(rows, cols)?)?;
    for (input, out) in input.chunks_exact(inner).zip(output.chunks_exact_mut(cols)) {
        for (dst, tile) in out
            .chunks_exact_mut(TILE)
            .zip(weights.chunks_exact(inner * TILE))
        {
            let mut sum = [0f32; TILE];
            for (&x, row) in input.iter().zip(tile.chunks_exact(TILE)) {
                for i in 0..TILE {
                    sum[i] += x * row[i];
                }
            }
            dst.copy_from_slice(&sum);
        }
    }
    Ok(output)
}

#[cfg(target_arch = "x86_64")]
fn dense_high16(input: &[f32], weights: &[u16], inner: usize, cols: usize) -> io::Result<Vec<f32>> {
    assert!(inner > 0 && cols > 0 && cols.is_multiple_of(TILE));
    assert_eq!(inner.checked_mul(cols), Some(weights.len()));
    let rows = input.len() / inner;
    assert_eq!(rows.checked_mul(inner), Some(input.len()));
    let mut output = zeros(product(rows, cols)?)?;
    for (x, out) in input.chunks_exact(inner).zip(output.chunks_exact_mut(cols)) {
        for (dst, tile) in out.chunks_exact_mut(TILE).zip(weights.chunks_exact(inner * TILE)) {
            // SAFETY: pack_f32 constructs High16 only after detecting AVX512F.
            // Each full tile contains 64 channels per input coordinate.
            #[allow(unsafe_code)]
            unsafe { tile_high16(x, tile, dst) };
        }
    }
    Ok(output)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(unsafe_code)]
unsafe fn tile_high16(x: &[f32], weights: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    debug_assert_eq!(dst.len(), 64);
    debug_assert_eq!(weights.len(), x.len() * 64);
    let mut sum = [_mm512_setzero_ps(); 4];
    for (&v, row) in x.iter().zip(weights.chunks_exact(64)) {
        let v = _mm512_set1_ps(v);
        for (j, acc) in sum.iter_mut().enumerate() {
            let packed = unsafe { _mm256_loadu_si256(row.as_ptr().add(16 * j).cast()) };
            let w = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(packed)));
            // Preserve the original multiply followed by an add, in input order.
            *acc = _mm512_add_ps(*acc, _mm512_mul_ps(v, w));
        }
    }
    for (j, acc) in sum.into_iter().enumerate() {
        unsafe { _mm512_storeu_ps(dst.as_mut_ptr().add(j * 16), acc); }
    }
}

#[allow(unsafe_code)]
fn dense(input: &[f32], weights: &[f32], inner: usize, cols: usize) -> io::Result<Vec<f32>> {
    let rows = input.len() / inner;
    assert_eq!(rows.checked_mul(inner), Some(input.len()));
    assert_eq!(inner.checked_mul(cols), Some(weights.len()));
    let mut output = zeros(product(rows, cols)?)?;
    if rows == 1 {
        // The short output dimension is contiguous, so one input scalar updates a whole row.
        for (&x, w) in input.iter().zip(weights.chunks_exact(cols)) {
            for (dest, &value) in output.iter_mut().zip(w) {
                *dest += x * value;
            }
        }
    } else {
        assert!(inner <= isize::MAX as usize && cols <= isize::MAX as usize);
        // SAFETY: all three matrices have validated contiguous row-major shapes;
        // output is independently allocated and the call cannot access other memory.
        unsafe {
            matrixmultiply::sgemm(
                rows,
                inner,
                cols,
                1.,
                input.as_ptr(),
                inner as isize,
                1,
                weights.as_ptr(),
                cols as isize,
                1,
                0.,
                output.as_mut_ptr(),
                cols as isize,
                1,
            );
        }
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_controller_matches_independent_row_major_projections() {
        for (width, rank) in [(14, 3), (256, 128)] {
            check_projections(width, rank);
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn compact_tile_preserves_separate_multiply_and_add_rounding() {
        if !std::is_x86_feature_detected!("avx512f") {
            return;
        }
        // BF16 coefficients and full-precision inputs whose dot product
        // differs if the second multiplication is fused with the addition.
        let x = [1.0, f32::from_bits(0x3f80_0001)];
        let w = f32::from_bits(0x3fc0_0000);
        let mut weights = vec![0xbfc0; TILE];
        weights.extend([0x3fc0; TILE]);
        let separate = x[1] * w - w;
        assert_ne!(separate.to_bits(), x[1].mul_add(w, -w).to_bits());
        let result = dense_high16(&x, &weights, x.len(), TILE).unwrap();
        assert!(result.iter().all(|v| v.to_bits() == separate.to_bits()));
    }

    fn check_projections(width: usize, rank: usize) {
        let mut weights = Vec::new();
        let mut make = |w: usize, h: usize| {
            let off = weights.len();
            let values: Vec<_> = (0..w * h)
                .map(|n| (17i32 * (n as i32 + off as i32) % 37 - 20) as f32 / 16.)
                .collect();
            for v in &values {
                weights.extend_from_slice(&v.to_le_bytes());
            }
            (
                Matrix {
                    off,
                    w,
                    h,
                    kind: 0,
                    bytes: 4 * w * h,
                },
                values,
            )
        };
        let (down, a) = make(width, rank);
        let (gain, b) = make(rank, width / 2);
        let (forget, c) = make(rank, width / 2);
        let packed = Packed::pack_f32(&weights, down, gain, forget, false).unwrap();
        let decode = Packed::pack_f32(&weights, down, gain, forget, true).unwrap();
        #[cfg(target_arch = "x86_64")]
        if decode.tiled && std::is_x86_feature_detected!("avx512f") {
            assert!(matches!(decode.weights, Coefficients::High16 { .. }));
            let mut signed_zero = weights.clone();
            signed_zero[down.off..down.off + 4].copy_from_slice(&(-0.0f32).to_le_bytes());
            let zero_pack = Packed::pack_f32(&signed_zero, down, gain, forget, true).unwrap();
            let Coefficients::High16 { down: bank, .. } = zero_pack.weights else {
                panic!("expected lossless high-half storage");
            };
            assert_eq!(bank[0], 0x8000);

            // A nonzero low bit in any tensor keeps both banks at full precision.
            for matrix in [down, gain, forget] {
                let mut changed = weights.clone();
                changed[matrix.off] |= 1;
                let fallback = Packed::pack_f32(&changed, down, gain, forget, true).unwrap();
                assert!(matches!(fallback.weights, Coefficients::F32 { .. }));
                let input = vec![1.0; width];
                let oracle = Packed::pack_f32(&changed, down, gain, forget, false).unwrap();
                let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                assert_eq!(bits(fallback.project(&input).unwrap()), bits(oracle.project(&input).unwrap()));
            }
        }
        let mv = |w: &[f32], x: &[f32]| -> Vec<f32> {
            w.chunks_exact(x.len())
                .map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum())
                .collect()
        };
        for rows in [1, 2, 17] {
            let inputs: Vec<_> = (0..width * rows)
                .map(|i| (i as i32 % 27 - 12) as f32 / 8.)
                .collect();
            let expected: Vec<f32> = inputs
                .chunks_exact(width)
                .flat_map(|row| {
                    let gate = mv(&a, row);
                    mv(&b, &gate).into_iter().chain(mv(&c, &gate))
                })
                .collect();
            assert_eq!(packed.project(&inputs).unwrap(), expected);
            assert_eq!(decode.project(&inputs).unwrap(), expected);
        }
    }
}
