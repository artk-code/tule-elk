//! Replay fixed input and continuation token IDs on the GLM Vulkan backend.

#[cfg(feature = "gpu-vulkan")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use serde::Deserialize;
    use serde_json::{json, Value};
    use std::{env, fs, io, path::Path, sync::Arc, time::Instant};
    use tule_rust::{glm::Model, gpu::GpuBackend};

    #[derive(Deserialize)]
    struct Replay {
        prompt_tokens: Vec<u32>,
        continuation_tokens: Vec<u32>,
    }

    fn best(logits: &[f32]) -> io::Result<(usize, f32)> {
        logits
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .ok_or_else(|| io::Error::other("GLM returned no logits"))
    }

    let args: Vec<_> = env::args().collect();
    let [_, model_file, input_file, mode, budget, repeats, warmups, threads, host @ ..] = args.as_slice() else {
        return Err("usage: glm_replay MODEL.gguf INPUT.json matrix|batched|fused|full WEIGHT_MIB|vram:TARGET_MIB REPEATS WARMUPS THREADS [HOST_EXPERT_MIB]".into());
    };
    if !matches!(mode.as_str(), "matrix" | "batched" | "fused" | "full") {
        return Err("replay mode must be matrix, batched, fused or full".into());
    }
    let target = budget.strip_prefix("vram:");
    let budget = target.unwrap_or(budget).parse::<u64>()?.checked_mul(1 << 20)
        .filter(|&n| n > 0).ok_or("invalid weight-cache budget")?;
    let (repeats, warmups, threads) = (repeats.parse::<usize>()?, warmups.parse::<usize>()?, threads.parse::<usize>()?);
    let rounds = repeats.checked_add(warmups).ok_or("too many replay iterations")?;
    if repeats == 0 || threads == 0 {
        return Err("repeats and threads must be positive".into());
    }
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global()?;
    let input: Replay = serde_json::from_reader(fs::File::open(input_file)?)?;
    let (last, prefill) = input.prompt_tokens.split_last().ok_or("provide at least one prompt token")?;
    if input.continuation_tokens.is_empty() {
        return Err("provide at least one forced continuation token".into());
    }
    let start = Instant::now();
    let mut model = Model::load(Path::new(model_file))?;
    let gpu = Arc::new(GpuBackend::new_vulkan(None)?);
    model.set_gpu(gpu.clone());
    if target.is_some() {
        model.set_vulkan_memory_target(budget)?;
    } else {
        gpu.set_weight_budget(Some(budget))?;
    }
    let host_budget = match host {
        [] => None,
        [mib] => Some(mib.parse::<u64>()?.checked_mul(1 << 20)
            .filter(|&n| n > 0).ok_or("invalid host expert budget")?),
        _ => return Err("only one host expert budget is supported".into()),
    };
    if mode == "full" {
        model.set_vulkan_full_with_shared(model.context_length(), host_budget)?;
    } else if mode == "fused" {
        model.set_vulkan_fused()?;
    } else {
        model.set_vulkan_batched(mode == "batched");
    }
    if let Some(bytes) = host_budget.filter(|_| mode != "full") {
        model.set_vulkan_host_expert_budget(bytes)?;
    }
    let load_seconds = start.elapsed().as_secs_f64();
    let mut trials = Vec::<Value>::with_capacity(repeats);
    for i in 0..rounds {
        let mut session = model.new_session(model.context_length())?;
        let before = gpu.stats()?;
        let began = Instant::now();
        session.prefill_no_logits(&model, prefill)?;
        let mut tops = Vec::with_capacity(input.continuation_tokens.len() + 1);
        tops.push(best(session.eval(&model, *last)?)?);
        let prefill_seconds = began.elapsed().as_secs_f64();
        let after_prefill = gpu.stats()?;
        let decode = Instant::now();
        for &token in &input.continuation_tokens {
            tops.push(best(session.eval(&model, token)?)?);
        }
        let decode_seconds = decode.elapsed().as_secs_f64();
        let wall_seconds = began.elapsed().as_secs_f64();
        let after = gpu.stats()?;
        if i >= warmups {
            trials.push(json!({
                "wall_seconds": wall_seconds, "prefill_seconds": prefill_seconds,
                "decode_seconds": decode_seconds, "top_predictions": tops,
                "dispatches": after.dispatches - before.dispatches,
                "device_attention_steps": after.mla_steps - before.mla_steps,
                "device_expert_gather_reduce_steps": after.routed_gpu_steps - before.routed_gpu_steps,
                "readbacks": after.readbacks - before.readbacks,
                "prefill_readbacks": after_prefill.readbacks - before.readbacks,
                "decode_readbacks": after.readbacks - after_prefill.readbacks,
                "uploads": after.uploads - before.uploads,
                "activation_upload_bytes": after.activation_upload_bytes - before.activation_upload_bytes,
                "activation_readback_bytes": after.activation_readback_bytes - before.activation_readback_bytes,
                "host_kv_capacity_bytes": session.kv_capacity_bytes(),
                "device_kv_capacity_bytes": session.device_kv_capacity_bytes(),
            }));
        }
    }
    println!("{}", serde_json::to_string_pretty(&json!({
        "architecture": model.catalog.architecture, "device":gpu.info(), "mode": mode,
        "load_seconds": load_seconds, "configured_context": model.context_length(),
        "prompt_tokens": input.prompt_tokens.len(), "forced_decode_tokens": input.continuation_tokens.len(),
        "warmups": warmups, "threads": threads, "gpu_totals": gpu.stats()?, "trials": trials,
    }))?);
    Ok(())
}

#[cfg(not(feature = "gpu-vulkan"))]
fn main() {
    eprintln!("glm_replay requires --features gpu-vulkan");
    std::process::exit(2);
}
