//! Replay a saved prompt and continuation without sampling or re-tokenizing.
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    env, fs,
    io::{self, Write},
    path::Path,
    sync::Arc,
    time::Instant,
};
use tule_rust::{engine::Model, gpu::GpuBackend, runtime::Runtime};

#[derive(Deserialize)]
struct Fixture {
    prompt: Vec<u32>,
    continuation: Vec<u32>,
}

// Break ties in vocabulary order, as the greedy stock reference does.
fn record(logits: &[f32], raw: &mut Option<fs::File>) -> io::Result<Value> {
    let mut best = [(0usize, f32::NEG_INFINITY); 2];
    for (id, &value) in logits.iter().enumerate() {
        if !value.is_finite() {
            return Err(io::Error::other("nonfinite logits"));
        }
        if value > best[0].1 {
            best[1] = best[0];
            best[0] = (id, value);
        } else if value > best[1].1 {
            best[1] = (id, value);
        }
    }
    if let Some(file) = raw {
        file.write_all(bytemuck::cast_slice(logits))?;
    }
    Ok(json!({"top2": best}))
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().collect();
    if !(3..=5).contains(&args.len()) {
        return Err(io::Error::other("usage: inkling_decode_replay MODEL.gguf FIXTURE.json [CONTEXT [PREFILL_BATCH]]"));
    }
    let (weights, fixture) = (&args[1], &args[2]);
    let limit = args.get(3).map(|v| v.parse::<usize>()).transpose().map_err(io::Error::other)?.unwrap_or(4096);
    let batch = args.get(4).map(|v| v.parse::<usize>()).transpose().map_err(io::Error::other)?.unwrap_or(256);
    let fixture: Fixture = serde_json::from_slice(&fs::read(fixture)?)?;
    let mut runtime = Runtime::load(Path::new(weights), limit, "replay".into())?;
    let model = &mut runtime.model;
    if fixture.prompt.is_empty()
        || fixture.continuation.is_empty()
        || fixture.prompt.len() + fixture.continuation.len() > limit
        || fixture.prompt.iter().chain(&fixture.continuation)
            .any(|&id| id as usize >= model.vocabulary_size())
    {
        return Err(io::Error::other("invalid prompt or continuation"));
    }
    let gpu = Arc::new(if matches!(model, Model::Llama(m) if m.supports_fused_vulkan()) {
        GpuBackend::new_vulkan_dense(None)?
    } else {
        GpuBackend::new_vulkan(None)?
    });
    model.set_gpu(gpu.clone());
    model.prepare_gpu()?;
    runtime.set_prefill_batch(batch)?;
    let model = &mut runtime.model;
    let mut session = model.new_session(limit)?;
    let (last, prefix) = fixture.prompt.split_last().unwrap();
    for chunk in prefix.chunks(batch) {
        session.prefill_no_logits(model, chunk)?;
    }
    let mut rows = Vec::new();
    let mut times = Vec::new();
    let mut raw = env::var_os("TULE_BENCH_RAW")
        .map(fs::File::create)
        .transpose()?;
    rows.push(record(session.eval(model, *last)?, &mut raw)?);
    let before = gpu.stats()?;
    eprintln!("bench-phase decode");
    for token in fixture.continuation {
        let clock = Instant::now();
        let logits = session.eval(model, token)?;
        times.push(clock.elapsed().as_secs_f64());
        rows.push(record(logits, &mut raw)?);
    }
    eprintln!("bench-phase results");
    println!("{}",json!({"step_seconds":times,"rows":rows,"before":before,"after":gpu.stats()?}));
    Ok(())
}
