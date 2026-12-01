use super::*;
use std::path::PathBuf;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/native-decoders/inkling2.gguf")
}

fn catalog() -> Catalog {
    gguf::read(BufReader::new(File::open(fixture()).unwrap())).unwrap()
}

fn assert_close(got: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(got.len(), expected.len());
    let (id, error) = got
        .iter()
        .zip(expected)
        .enumerate()
        .map(|(id, (a, b))| (id, (a - b).abs()))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    assert!(
        error < tolerance,
        "logit {id}: {} vs {} (difference {error})",
        got[id],
        expected[id]
    );
}

#[test]
fn straight_inkling_matches_independent_logits_across_local_and_global_attention() {
    let model = Model::load(&fixture()).unwrap();
    assert_eq!(model.catalog.architecture, "inkling2");
    let tokens = [7, 4, 12, 9, 21];
    let rows: Vec<Vec<f32>> = serde_json::from_str(include_str!(
        "../../tests/fixtures/native-decoders/inkling2.json"
    ))
    .unwrap();
    assert_eq!(rows.len(), tokens.len());
    let mut session = model.new_session(tokens.len()).unwrap();
    for (i, token) in tokens.into_iter().enumerate() {
        assert_close(session.eval(&model, token).unwrap(), &rows[i], 0.001);
        let mut batched = model.new_session(tokens.len()).unwrap();
        batched.prefill_no_logits(&model, &tokens[..i]).unwrap();
        assert_close(batched.eval(&model, token).unwrap(), &rows[i], 0.001);
    }
}

#[test]
fn copied_and_rewound_prefixes_restore_convolutions_across_checkpoint_boundaries() {
    let model = Model::load(&fixture()).unwrap();
    let tokens = (0..139).map(|i| (i * 7 + 3) % 64).collect::<Vec<u32>>();
    let mut source = model.new_session(150).unwrap();
    source.prefill_no_logits(&model, &tokens).unwrap();
    for pos in [131, 128, 127] {
        source.truncate(pos).unwrap();
        let mut copied = model.new_session(150).unwrap();
        copied.copy_prefix(&model, &source, pos, 150).unwrap();
        let mut fresh = model.new_session(150).unwrap();
        fresh.prefill_no_logits(&model, &tokens[..pos]).unwrap();
        let expected = fresh.eval(&model, 57).unwrap();
        assert_close(copied.eval(&model, 57).unwrap(), expected, 0.00002);
        assert_close(source.eval(&model, 57).unwrap(), expected, 0.00002);
    }
}

#[test]
fn sessions_reject_invalid_tokens_contexts_and_model_ids_before_changing_history() {
    let m = Model::load(&fixture()).unwrap();
    let other = Model::load(&fixture()).unwrap();
    assert_eq!(m.vocabulary_size(), 64);
    assert!(m.new_session(0).is_err());
    assert!(m.new_session(257).is_err());
    let mut from = m.new_session(3).unwrap();
    from.eval_no_logits(&m, 7).unwrap();
    assert!(from.prefill_no_logits(&other, &[]).is_err());
    assert!(from.prefill_no_logits(&m, &[4, 64]).is_err());
    assert!(from.prefill_no_logits(&m, &[4, 12, 9]).is_err());
    assert!(from.truncate(2).is_err());
    assert_eq!(from.position(), 1);
    let mut to = m.new_session(3).unwrap();
    assert!(to.copy_prefix(&other, &from, 1, 3).is_err());
    assert!(to.copy_prefix(&m, &from, 2, 3).is_err());
    assert!(to.copy_prefix(&m, &from, 1, 0).is_err());
    to.copy_prefix(&m, &from, 1, 3).unwrap();
    assert!(to.copy_prefix(&m, &from, 1, 3).is_err());
    assert_eq!(to.eval(&m, 4).unwrap(), from.eval(&m, 4).unwrap());
}

#[test]
fn loader_checks_profile_bounds_and_tensor_payload_ranges() {
    let mut c = catalog();
    c.tensors
        .iter_mut()
        .find(|t| t.name == "output.weight")
        .unwrap()
        .dimensions
        .clear();
    assert!(Model::from_file(File::open(fixture()).unwrap(), c).is_err());
    let mut c = catalog();
    c.tensors
        .iter_mut()
        .find(|t| t.name == "output.weight")
        .unwrap()
        .offset = u64::MAX;
    assert!(Model::from_file(File::open(fixture()).unwrap(), c).is_err());
    for (key, value) in [
        ("attention.sliding_window", i32::MAX as u64 + 1),
        ("attention.relative_extent", i32::MAX as u64 + 1),
        ("embedding_length", u32::MAX.into()),
        ("nextn_predict_layers", 1),
    ] {
        let mut c = catalog();
        c.metadata
            .insert(format!("inkling2.{key}"), Value::Unsigned(value));
        assert!(Config::read(&c).is_err());
    }
    let mut c = catalog();
    c.architecture = "inkling2_loop".into();
    for (k, value) in std::mem::take(&mut c.metadata) {
        c.metadata
            .insert(k.replacen("inkling2.", "inkling2_loop.", 1), value);
    }
    for (key, value) in [("start", 1), ("end", 2), ("count", 2), ("gate_rank", 2)] {
        c.metadata
            .insert(format!("inkling2_loop.loop.{key}"), Value::Unsigned(value));
    }
    let config = Config::read(&c).unwrap();
    assert_eq!((config.visits(), config.physical(2)), (3, 1));
    c.metadata
        .insert("inkling2_loop.loop.start".into(), Value::Unsigned(0));
    assert!(Config::read(&c).is_err());
}

#[test]
fn explicit_prompt_batches_preserve_rewound_convolutions_and_prefix_copies() {
    let mut m = Model::load(&fixture()).unwrap();
    // The synthetic fixture uses tiny matrices and a context of 256. Extend
    // that limit so each tested batch crosses distinct compute/checkpoint edges.
    m.config.context = 600;
    let tokens: Vec<_> = (0..547).map(|i| (i * 7 + 3) % 64).collect();
    let mut baseline = m.new_session(600).unwrap();
    baseline.prefill_no_logits(&m, &tokens).unwrap();
    let expected = baseline.eval(&m, 45).unwrap().to_vec();
    for batch in [129, 256, 511, 512] {
        m.prefill_batch = batch;
        let mut original = m.new_session(600).unwrap();
        original.prefill_no_logits(&m, &tokens).unwrap();
        assert_close(original.eval(&m, 45).unwrap(), &expected, 0.00005);
        original.truncate(385).unwrap();
        let mut fork = m.new_session(600).unwrap();
        fork.copy_prefix(&m, &original, 385, 600).unwrap();
        let mut fresh = m.new_session(600).unwrap();
        fresh.prefill_no_logits(&m, &tokens[..385]).unwrap();
        let after_fork = fresh.eval(&m, 23).unwrap();
        assert_close(original.eval(&m, 23).unwrap(), after_fork, 0.00005);
        assert_close(fork.eval(&m, 23).unwrap(), after_fork, 0.00005);
    }
}

#[test]
fn runtime_applies_requested_inkling_prompt_batch_to_generation_and_reuse() {
    use crate::runtime::{Generation, Runtime};
    use std::sync::atomic::AtomicBool;
    let path = fixture().with_file_name("inkling2-serving.gguf");
    let mut rt = Runtime::load(&path, 640, "batch-test".into()).unwrap();
    assert_eq!(rt.prefill_batch(), 128);
    assert!(rt.set_prefill_batch(0).is_err());
    assert!(rt.set_prefill_batch(super::MAX_PREFILL_BATCH + 1).is_err());
    rt.set_prefill_batch(super::MAX_PREFILL_BATCH).unwrap();
    rt.set_prefill_batch(128).unwrap();
    let prompt: Vec<_> = (0..547).map(|i| (i * 7 + 3) % 64).collect();
    let mut fork = prompt[..385].to_vec();
    fork.extend([19, 27, 18]);
    let settings = Generation {
        temperature: 0.,
        max_tokens: 3,
        ..Generation::default()
    };
    let cancelled = AtomicBool::new(false);
    rt.set_prefix_cache_enabled(false);
    let baseline = rt.generate(&fork, &settings, &cancelled, |_| true).unwrap();
    rt.set_prefix_cache_enabled(true);
    rt.set_prefill_batch(512).unwrap();
    assert_eq!(rt.prefill_batch(), 512);
    assert!(matches!(&rt.model, crate::engine::Model::Inkling(m) if m.prefill_batch == 512));
    rt.generate(&prompt, &settings, &cancelled, |_| true)
        .unwrap();
    let branched = rt.generate(&fork, &settings, &cancelled, |_| true).unwrap();
    assert_eq!(branched.cached_prompt_tokens, 385);
    assert_eq!(branched.token_ids, baseline.token_ids);
}


#[test]
fn interrupted_inkling_batch_cannot_publish_partial_kv() {
    let model = Model::load(&fixture()).unwrap();
    let mut session = model.new_session(32).unwrap();
    let cancelled = std::sync::atomic::AtomicBool::new(true);
    let error = session.prefill_cancellable(&model, &[3, 4, 5], &cancelled).unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::Interrupted);
    assert!(session.eval(&model, 6).is_err());
    let mut fork = model.new_session(32).unwrap();
    assert!(fork.copy_prefix(&model, &session, 2, 3).is_err());
}
