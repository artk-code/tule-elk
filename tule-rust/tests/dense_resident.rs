//! Compare every score on identical teacher-forced paths through two Vulkan backends.
#![cfg(feature = "gpu-vulkan")]

use std::{env, io, path::Path, sync::Arc};
use tule_rust::{engine::Model, gpu::GpuBackend, tokenizer::Tokenizer};

#[test]
#[ignore = "requires Radeon 8060S and TULEELK_DENSE_TEST_GGUF pointing to a qualified dense GGUF"]
fn resident_dense_matches_matrix_after_scalar_and_batched_prefixes() -> io::Result<()> {
    let path = env::var_os("TULEELK_DENSE_TEST_GGUF").expect("set TULEELK_DENSE_TEST_GGUF");
    let mut reference = Model::load(Path::new(&path))?;
    // Leaving the graph unprepared exercises the matrix fallback, including this
    // model family's host normalization, rotary encoding and attention.
    reference.set_gpu(Arc::new(GpuBackend::new_vulkan(None)?));
    let mut candidate = Model::load(Path::new(&path))?;
    let gpu = Arc::new(GpuBackend::new_vulkan_dense(None)?);
    candidate.set_gpu(gpu.clone());
    candidate.prepare_gpu()?;

    let tokenizer = Tokenizer::from_metadata(&candidate.catalog().metadata)?;
    let prompt = tokenizer.encode_text(&"The following program prints a number. Explain its output.\n".repeat(32))?;
    let tape = tokenizer.encode_ordinary("A typical program initializes an integer and prints it.")?;
    for prefix in [0, 15, 127, 144] {
        let mut a = reference.new_session(256)?;
        let mut b = candidate.new_session(256)?;
        a.prefill_no_logits(&reference, &prompt[..prefix])?;
        b.prefill_no_logits(&candidate, &prompt[..prefix])?;
        for &token in std::iter::once(&prompt[prefix]).chain(tape.iter().take(8)) {
            let expected = a.eval(&reference, token)?;
            let actual = b.eval(&candidate, token)?;
            assert_eq!(actual.len(), expected.len());
            let top = |row: &[f32]| (0..row.len()).max_by(|&i, &j| row[i].total_cmp(&row[j]));
            assert_eq!(top(actual), top(expected), "greedy token differs after prefix {prefix}");
            assert!(actual.iter().zip(expected).all(|(x, y)| (x - y).abs() < 0.001),
                    "vocabulary score differs after prefix {prefix}");
        }
    }
    assert!(gpu.stats()?.full_graph_submissions >= 36);
    Ok(())
}
