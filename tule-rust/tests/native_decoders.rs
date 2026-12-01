//! End-to-end logit parity on deterministic tiny GGUFs, with independent CPU references.
use std::{fs, path::PathBuf};
use tule_rust::model::Model;

const TOKENS: [u32; 5] = [7, 4, 12, 9, 21];

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/native-decoders")
}

fn assert_logits(model: &str, position: usize, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (id, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - b).abs() < 3e-5,
            "{model}, position {position}, id {id}: Tule {a} vs llama.cpp {b}"
        );
    }
}

#[test]
fn native_decoders_match_llama_cpp_after_individual_and_batched_prefixes() {
    for name in ["qwen2", "qwen3", "qwen3moe", "mixtral"] {
        let dir = fixture_dir();
        let model = Model::load(&dir.join(format!("{name}.gguf"))).unwrap();
        assert!(!model.supports_fused_vulkan());
        let rows: Vec<Vec<f32>> =
            serde_json::from_slice(&fs::read(dir.join(format!("{name}.json"))).unwrap()).unwrap();
        assert_eq!(rows.len(), TOKENS.len());
        let mut scalar = model.new_session(TOKENS.len()).unwrap();
        for (position, token) in TOKENS.into_iter().enumerate() {
            assert_logits(
                name,
                position,
                scalar.eval(&model, token).unwrap(),
                &rows[position],
            );
        }
        for last in 2..TOKENS.len() {
            let mut batched = model.new_session(TOKENS.len()).unwrap();
            batched.prefill_no_logits(&model, &TOKENS[..last]).unwrap();
            assert_logits(
                name,
                last,
                batched.eval(&model, TOKENS[last]).unwrap(),
                &rows[last],
            );
            batched.truncate(2).unwrap();
            assert_logits(name, 2, batched.eval(&model, TOKENS[2]).unwrap(), &rows[2]);
        }
    }
}

#[test]
fn invalid_expert_selection_and_unrecognized_architecture_are_rejected() {
    let template = fs::read(fixture_dir().join("qwen3moe.gguf")).unwrap();
    let key = b"qwen3moe.expert_used_count";
    let key_pos = template.windows(key.len()).position(|s| s == key).unwrap();
    let value_pos = key_pos + key.len() + 4; // After the GGUF uint32 type tag.
    for used in [0u32, 5] {
        let mut bytes = template.clone();
        bytes[value_pos..value_pos + 4].copy_from_slice(&used.to_le_bytes());
        assert_invalid_checkpoint(&bytes, "selected experts");
    }

    let key = b"general.architecture";
    let pos = template.windows(key.len()).position(|s| s == key).unwrap();
    let value_pos = pos + key.len() + 4 + 8; // After the GGUF string type and length.
    let mut bytes = template;
    bytes[value_pos..value_pos + 8].copy_from_slice(b"qwen3xyz");
    assert_invalid_checkpoint(&bytes, "qwen3xyz");
}

fn assert_invalid_checkpoint(bytes: &[u8], expected: &str) {
    let path = std::env::temp_dir().join(format!("tule-decoder-{}.gguf", uuid::Uuid::new_v4()));
    fs::write(&path, bytes).unwrap();
    let result = Model::load(&path);
    fs::remove_file(path).unwrap();
    let error = result.err().expect("invalid checkpoint was accepted");
    assert!(error.to_string().contains(expected), "{error}");
}

#[test]
fn matrix_memory_presets_use_selected_expert_and_output_views() {
    use tule_rust::{engine, placement::MemoryProfile};
    let model = engine::Model::load(&fixture_dir().join("mixtral.gguf")).unwrap();
    let catalog = model.catalog();
    // An eight-expert F32 bank is 2048 bytes. Its individual 8x8 matrices
    // occupy 256 bytes; the biggest GPU projection is the 8x32 output head.
    assert_eq!(
        MemoryProfile::MaxSystem.device_cache_budget(catalog),
        Some(2048)
    );
    assert_eq!(
        MemoryProfile::MaxSystem.model_cache_budget(&model),
        Some(1024)
    );
    assert_eq!(
        MemoryProfile::Balanced.model_cache_budget(&model),
        Some(catalog.weight_bytes.div_ceil(2))
    );
    assert_eq!(MemoryProfile::MaxVram.model_cache_budget(&model), None);

    let tied = engine::Model::load(&fixture_dir().join("qwen3.gguf")).unwrap();
    assert!(tied
        .catalog()
        .tensors
        .iter()
        .all(|t| t.name != "output.weight"));
    assert_eq!(
        MemoryProfile::MaxSystem.model_cache_budget(&tied),
        Some(1024)
    );
}

#[cfg(feature = "gpu-vulkan")]
#[test]
#[ignore = "requires a Vulkan compute device"]
fn grouped_native_moe_matches_reference_with_full_and_single_projection_budgets() {
    use std::sync::Arc;
    use tule_rust::gpu::GpuBackend;

    for name in ["qwen3moe", "mixtral"] {
        let dir = fixture_dir();
        let mut model = Model::load(&dir.join(format!("{name}.gguf"))).unwrap();
        let rows: Vec<Vec<f32>> =
            serde_json::from_slice(&fs::read(dir.join(format!("{name}.json"))).unwrap()).unwrap();
        let backend = Arc::new(GpuBackend::new_vulkan(None).unwrap());
        model.set_gpu(backend.clone());
        let mut counts = Vec::new();
        for budget in [None, Some(512)] {
            backend.set_weight_budget(budget).unwrap();
            let mut session = model.new_session(TOKENS.len()).unwrap();
            let before = backend.stats().unwrap();
            // 512 bytes fits each per-expert matrix and attention projection. One
            // SwiGLU triple occupies 768 bytes, so this setting must use the fallback.
            session.prefill_no_logits(&model, &TOKENS[..4]).unwrap();
            counts.push(backend.stats().unwrap().readbacks - before.readbacks);
            backend.set_weight_budget(None).unwrap(); // The vocabulary head is 1024 bytes.
            assert_logits(name, 4, session.eval(&model, TOKENS[4]).unwrap(), &rows[4]);
        }
        assert!(
            counts[0] < counts[1],
            "{name} readbacks with and without grouping: {counts:?}"
        );
    }
}
