//! Stored fixtures produced by upstream GGML dequantizers, not by these kernels.
//! No external library, network, or inference model is needed to run the tests.
use tule_rust::quant::{decode_row, matmul_batch, matvec, row_bytes};

fn check(kind: u32, block: usize, encoded: &[u8], reference: &[u8]) {
    let expected: Vec<f32> = reference
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let mut decoded = vec![0.0f32; expected.len()];
    decode_row(kind, encoded, &mut decoded).unwrap();
    assert_eq!(decoded.len(), 15 * block);
    for (index, (actual, expected)) in decoded.iter().zip(&expected).enumerate() {
        assert_eq!(
            actual.to_bits(),
            expected.to_bits(),
            "kind={kind} value={index}: native={actual} upstream={expected}"
        );
    }
    // Fifteen blocks arranged into five distinct rows, three blocks per row.
    let width = 3 * block;
    let input: Vec<f32> = (0..width)
        .map(|i| (i as i32 % 29 - 14) as f32 / 8.0)
        .collect();
    let expected_dot: Vec<f32> = expected
        .chunks_exact(width)
        .map(|r| r.iter().zip(&input).fold(0.0, |s, (w, x)| s + w * x))
        .collect();
    let mut actual = vec![0.0; 5];
    matvec(kind, encoded, width, 5, &input, &mut actual).unwrap();
    assert_eq!(actual, expected_dot, "serial rows kind={kind}");
    // Exercise the actual Rayon row branch as well as the serial path.
    let repeated = encoded.repeat(60);
    let mut parallel = vec![0.0; 300];
    matvec(kind, &repeated, width, 300, &input, &mut parallel).unwrap();
    for (i, value) in parallel.iter().enumerate() {
        assert_eq!(
            *value,
            expected_dot[i % 5],
            "parallel row kind={kind}, row={i}"
        );
    }
    // A partial last tile and several distinct token rows verify encoded-tile
    // SGEMM indexing against independently stored upstream FP32 weights.
    let batch = 7;
    let inputs: Vec<f32> = (0..batch * width)
        .map(|i| ((i * 17 % 47) as f32 - 23.0) / 37.0)
        .collect();
    let mut batched = vec![0.0; batch * 300];
    matmul_batch(kind, &repeated, width, 300, &inputs, batch, &mut batched).unwrap();
    for (token, input) in inputs.chunks_exact(width).enumerate() {
        for row in 0..300 {
            let weights = &expected[(row % 5) * width..(row % 5 + 1) * width];
            let reference = weights
                .iter()
                .zip(input)
                .fold(0.0f64, |sum, (w, x)| sum + *w as f64 * *x as f64);
            let magnitude: f64 = weights
                .iter()
                .zip(input)
                .map(|(w, x)| (*w as f64 * *x as f64).abs())
                .sum();
            let actual = batched[token * 300 + row] as f64;
            assert!(
                (actual - reference).abs() <= 2e-6 * magnitude.max(1.0),
                "batch kind={kind}, token={token}, row={row}: {actual} != {reference}"
            );
        }
    }
    // All failures must be reported before the supplied output is changed.
    let mut sentinel = vec![123.0; expected.len()];
    assert!(decode_row(kind, &encoded[..encoded.len() - 1], &mut sentinel).is_err());
    assert!(sentinel.iter().all(|v| *v == 123.0));
    assert!(row_bytes(kind, width - 1).is_err());
    let mut matrix_sentinel = [123.0; 5];
    assert!(matvec(
        kind,
        encoded,
        width,
        5,
        &input[..input.len() - 1],
        &mut matrix_sentinel
    )
    .is_err());
    assert_eq!(matrix_sentinel, [123.0; 5]);
    let mut batch_sentinel = [123.0; 10];
    assert!(matmul_batch(kind, encoded, width, 5, &input, 2, &mut batch_sentinel).is_err());
    assert_eq!(batch_sentinel, [123.0; 10]);
}
macro_rules! fixture {
    ($test:ident, $kind:expr, $block:expr, $name:literal) => {
        #[test]
        fn $test() {
            check(
                $kind,
                $block,
                include_bytes!(concat!("fixtures/quant/", $name, ".bin")),
                include_bytes!(concat!("fixtures/quant/", $name, ".f32le")),
            );
        }
    };
}
fixture!(q4_0_upstream_vectors, 2, 32, "q4_0");
fixture!(q4_1_upstream_vectors, 3, 32, "q4_1");
fixture!(q5_0_upstream_vectors, 6, 32, "q5_0");
fixture!(q5_1_upstream_vectors, 7, 32, "q5_1");
fixture!(q4_k_upstream_vectors, 12, 256, "q4_k");
fixture!(q5_k_upstream_vectors, 13, 256, "q5_k");
fixture!(q6_k_upstream_vectors, 14, 256, "q6_k");
fixture!(iq4_nl_upstream_vectors, 20, 32, "iq4_nl");

#[test]
fn invalid_encoding_dimensions_and_size_overflow_are_refused() {
    assert!(row_bytes(0, usize::MAX).is_err());
    assert!(row_bytes(999, 256).is_err());
    assert!(row_bytes(9, 32).is_err()); // Q8_1 is not implemented; no silent substitution.
    assert!(matvec(12, &[], 0, 1, &[], &mut [0.0]).is_err());
    assert!(matvec(12, &[], 256, 0, &[0.0; 256], &mut []).is_err());
}
