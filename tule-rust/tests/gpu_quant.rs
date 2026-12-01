//! Hardware correctness tests for Tule Elk's own Vulkan kernels.
//! Run explicitly: cargo test --features gpu-vulkan --test gpu_quant -- --ignored --nocapture
#![cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
use std::sync::Arc;
use tule_rust::{
    gpu::{GpuBackend, MatrixDescriptor},
    quant,
};

fn check(make: fn() -> GpuBackend, kind: u32, width: usize, bytes: &[u8]) {
    let height = bytes.len() / quant::row_bytes(kind, width).unwrap();
    let matrix = MatrixDescriptor {
        offset: 7,
        kind,
        width,
        height,
    };
    // A nonzero offset and non-word-aligned row sizes exercise byte addressing.
    let mut weights = vec![0u8; 7];
    weights.extend_from_slice(bytes);
    weights.extend_from_slice(bytes);
    let mut weights = Arc::new(weights);
    // Every case needs its own backend because a cache is bound to one model.
    let backend = make();
    let batch = 17;
    let inputs: Vec<f32> = (0..batch * width)
        .map(|i| ((i * 17 + i / width * 3) as i32 % 37 - 18) as f32 / 32.0)
        .collect();
    let mut actual = vec![123.0f32; batch * height];
    backend
        .multiply(matrix, &weights, &inputs, batch, &mut actual)
        .unwrap();
    for token in 0..batch {
        let x = &inputs[token * width..(token + 1) * width];
        let mut reference = vec![0.0; height];
        quant::matvec(kind, bytes, width, height, x, &mut reference).unwrap();
        for row in 0..height {
            let mut decoded = vec![0.0; width];
            let stride = quant::row_bytes(kind, width).unwrap();
            quant::decode_row(kind, &bytes[row * stride..(row + 1) * stride], &mut decoded)
                .unwrap();
            let bound: f64 = decoded
                .iter()
                .zip(x)
                .map(|(w, x)| (*w as f64 * *x as f64).abs())
                .sum();
            let error = (actual[token * height + row] - reference[row]).abs() as f64;
            assert!(
                error <= 2e-6 * bound + 1e-5,
                "kind={kind} token={token} row={row} GPU={} CPU={} error={error} bound={bound}",
                actual[token * height + row],
                reference[row]
            );
        }
    }
    // Reusing a matrix and smaller batch must neither reupload nor include stale output.
    let mut single = vec![0.0; height];
    backend
        .multiply(matrix, &weights, &inputs[..width], 1, &mut single)
        .unwrap();
    for row in 0..height {
        let bound = 2e-5 * actual[row].abs().max(1.0);
        assert!(
            (single[row] - actual[row]).abs() <= bound,
            "kind={kind} matvec vs GEMM row={row}: {} vs {}",
            single[row],
            actual[row]
        );
    }
    let stats = backend.stats().unwrap();
    assert_eq!(stats.uploads, 1);
    assert_eq!(stats.matrices, 1);
    assert_eq!(stats.weight_bytes, bytes.len() as u64);
    assert_eq!(stats.dispatches, 2);
    assert!(
        Arc::get_mut(&mut weights).is_none(),
        "backend retains immutable source ownership"
    );
    let different_model = Arc::new((*weights).clone());
    let mut sentinel = vec![123.0; height];
    assert!(backend
        .multiply(matrix, &different_model, &inputs[..width], 1, &mut sentinel)
        .is_err());
    assert_eq!(sentinel, vec![123.0; height]);
    assert!(backend
        .multiply(matrix, &weights, &inputs[..width - 1], 1, &mut sentinel)
        .is_err());
    assert_eq!(sentinel, vec![123.0; height]);
    // A one-matrix cache must evict and reload exact original bytes rather than
    // skip a selected matrix. A cloned Arc still refers to the accepted owner.
    backend.set_weight_budget(Some(bytes.len() as u64)).unwrap();
    let second = MatrixDescriptor {
        offset: 7 + bytes.len(),
        ..matrix
    };
    backend.upload(second, &Arc::clone(&weights)).unwrap();
    backend
        .multiply(matrix, &weights, &inputs[..width], 1, &mut single)
        .unwrap();
    let bounded = backend.stats().unwrap();
    assert_eq!(bounded.weight_bytes, bytes.len() as u64);
    assert_eq!(bounded.matrices, 1);
    assert_eq!(bounded.evictions, 2);
    assert_eq!(bounded.uploads, 3);
    assert_eq!(bounded.weight_budget_bytes, Some(bytes.len() as u64));
    for row in 0..height {
        assert!((single[row] - actual[row]).abs() <= 2e-5 * actual[row].abs().max(1.0));
    }
    backend
        .set_weight_budget(Some(bytes.len() as u64 - 1))
        .unwrap();
    assert!(backend
        .multiply(matrix, &weights, &inputs[..width], 1, &mut sentinel)
        .is_err());
    assert_eq!(sentinel, vec![123.0; height]);
    assert!(backend.set_weight_budget(Some(0)).is_err());
    backend.set_weight_budget(None).unwrap();
    backend.upload(matrix, &weights).unwrap();
    println!("kind={kind} width={width} height={height} batch={batch} resident={stats:?}");
}

fn run(make: fn() -> GpuBackend) {
    let backend = make();
    println!("{}", serde_json::to_string(backend.info()).unwrap());
    macro_rules! fixture {
        ($kind:expr, $width:expr, $name:literal) => {
            check(
                make,
                $kind,
                $width,
                include_bytes!(concat!("fixtures/quant/", $name, ".bin")),
            );
        };
    }
    fixture!(2, 96, "q4_0");
    fixture!(3, 96, "q4_1");
    fixture!(6, 96, "q5_0");
    fixture!(7, 96, "q5_1");
    fixture!(20, 96, "iq4_nl");
    fixture!(12, 768, "q4_k");
    fixture!(13, 768, "q5_k");
    fixture!(14, 768, "q6_k");
    let values: Vec<f32> = (0..5 * 96)
        .map(|i| ((i * 13) % 71) as f32 / 32.0 - 1.0)
        .collect();
    let f32_bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    check(make, 0, 96, &f32_bytes);
    let f16_bytes: Vec<u8> = values
        .iter()
        .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
        .collect();
    check(make, 1, 96, &f16_bytes);
    let bf16_bytes: Vec<u8> = values.iter()
        .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect();
    check(make, 30, 96, &bf16_bytes);
    let mut q8_bytes = Vec::new();
    for block in 0..15 {
        q8_bytes.extend_from_slice(
            &half::f16::from_f32((block + 1) as f32 / 32.0)
                .to_bits()
                .to_le_bytes(),
        );
        for i in 0..32 {
            q8_bytes.push(((i * 13 + block * 3) % 255) as u8);
        }
    }
    check(make, 8, 96, &q8_bytes);
}

#[cfg(feature = "gpu-vulkan")]
#[test]
#[ignore = "requires an actual hardware Vulkan compute device"]
fn vulkan_matches_all_supported_gguf_encodings() {
    run(|| GpuBackend::new_vulkan(None).unwrap());
}
#[cfg(feature = "gpu-drivers")]
#[test]
#[ignore = "requires NVIDIA hardware, CUDA driver and NVRTC; has not run on this AMD host"]
fn cuda_matches_all_supported_gguf_encodings() {
    run(|| GpuBackend::new_cuda(0).unwrap());
}
#[cfg(feature = "gpu-drivers")]
#[test]
#[ignore = "requires AMD HIP-supported hardware, HIP runtime and HIPRTC; not installed on this host"]
fn rocm_matches_all_supported_gguf_encodings() {
    run(|| GpuBackend::new_rocm(0).unwrap());
}

/// Strix GLM prefill uses shape-specific kernels. Exercise a partial token
/// tile and row boundaries with exact dyadic weights and activations.
/// Compare the single-token Q4_K and both Q8_0 workgroup widths on the same rows.
#[cfg(feature = "gpu-vulkan")]
#[test]
#[ignore = "requires a Vulkan device"]
fn glm_prefill_projection_tails() {
    for (kind, width, height) in [(12, 5120, 2048), (8, 2048, 576), (8, 768, 5120), (0, 2048, 64)] {
        let gpu = GpuBackend::new_vulkan(None).unwrap();
        let bytes_per_row = quant::row_bytes(kind, width).unwrap();
        let mut bytes = vec![0; height * bytes_per_row];
        for (row, encoded) in bytes.chunks_exact_mut(bytes_per_row).enumerate() {
            match kind {
                12 => {
                    for (block, q) in encoded.chunks_exact_mut(144).enumerate() {
                        q[..2].copy_from_slice(&half::f16::from_f32(0.0625).to_le_bytes());
                        q[2..4].copy_from_slice(&half::f16::from_f32(0.0625).to_le_bytes());
                        for (i, b) in q[4..].iter_mut().enumerate() {
                            *b = (row * 17 + block * 53 + i * 31) as u8;
                        }
                    }
                }
                8 => {
                    for (block, q) in encoded.chunks_exact_mut(34).enumerate() {
                        let scale = [0.0625, -0.125, 0.03125][(row + block) % 3];
                        q[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
                        for (i, b) in q[2..].iter_mut().enumerate() {
                            *b = (row * 29 + block * 19 + i * 7) as u8;
                        }
                    }
                }
                _ => {
                    for (i, b) in encoded.chunks_exact_mut(4).enumerate() {
                        b.copy_from_slice(&(((row * 23 + i * 7) % 31) as f32 - 15.0).to_le_bytes());
                    }
                }
            }
        }
        let weights = Arc::new(bytes);
        let matrix = MatrixDescriptor { offset: 0, width, height, kind };
        let batch = 65;
        let input: Vec<_> = (0..batch * width)
            .map(|i| ((i * 3 + i / width) % 7) as f32 - 3.0)
            .collect();
        let mut output = vec![f32::NAN; height * batch];
        gpu.multiply(matrix, &weights, &input, batch, &mut output).unwrap();
        assert!(output.iter().all(|x| x.is_finite()));
        let mut decode = vec![f32::NAN; height];
        gpu.multiply(matrix, &weights, &input[..width], 1, &mut decode).unwrap();
        assert_eq!(decode, &output[..height], "single-token projection, kind {kind}, width {width}");
        for row in [0, 7, 15, 31, 32, 63, height / 2, height - 1] {
            let mut decoded = vec![0.0; width];
            quant::decode_row(kind, &weights[row * bytes_per_row..(row + 1) * bytes_per_row], &mut decoded).unwrap();
            for token in [0, 15, 32, 63, 64] {
                let expected: f32 = decoded.iter().zip(&input[token * width..(token + 1) * width])
                    .map(|(w, x)| w * x).sum();
                assert_eq!(output[token * height + row], expected, "kind {kind}, row {row}, token {token}");
            }
        }
    }
}
