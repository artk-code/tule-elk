//! End-to-end numerical gate, not a comparative throughput benchmark.
#[cfg(feature = "gpu-vulkan")]
fn main() -> std::io::Result<()> {
    use std::{env, io, path::Path, sync::Arc, time::Instant};
    use tule_rust::{glm::Model, gpu::GpuBackend};
    let args: Vec<_> = env::args().collect();
    if args.len() != 3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: glm_gpu_parity_probe MODEL.gguf TOKEN_IDS_CSV",
        ));
    }
    let tokens: Vec<u32> = args[2]
        .split(',')
        .map(|v| {
            v.parse::<u32>()
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))
        })
        .collect::<io::Result<_>>()?;
    if tokens.is_empty() {
        return Err(io::Error::other("at least one token required"));
    }
    let mut model = Model::load(Path::new(&args[1]))?;
    let context = model.context_length();
    let mut cpu = model.new_session(context)?;
    let start = Instant::now();
    for token in &tokens[..tokens.len() - 1] {
        cpu.eval_no_logits(&model, *token)?;
    }
    let cpu_logits = cpu.eval(&model, *tokens.last().unwrap())?.to_vec();
    let cpu_seconds = start.elapsed().as_secs_f64();
    let backend = Arc::new(GpuBackend::new_vulkan(None)?);
    model.set_gpu(backend.clone());
    let mut gpu = model.new_session(context)?;
    let start = Instant::now();
    for token in &tokens[..tokens.len() - 1] {
        gpu.eval_no_logits(&model, *token)?;
    }
    let gpu_logits = gpu.eval(&model, *tokens.last().unwrap())?.to_vec();
    let gpu_seconds = start.elapsed().as_secs_f64();
    let mut batched = model.new_session(context)?;
    let start = Instant::now();
    batched.prefill_no_logits(&model, &tokens[..tokens.len() - 1])?;
    let batch_logits = batched.eval(&model, *tokens.last().unwrap())?.to_vec();
    let batch_seconds = start.elapsed().as_secs_f64();
    let top = |values: &[f32]| {
        values
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap()
            .0
    };
    let error = |values: &[f32]| {
        values
            .iter()
            .zip(&cpu_logits)
            .map(|(a, b)| (*a - *b).abs())
            .fold(0.0f32, f32::max)
    };
    let gpu_error = error(&gpu_logits);
    let batch_error = error(&batch_logits);
    let report = serde_json::json!({
        "purpose":"numerical correctness gate; timings are diagnostic and not a controlled benchmark",
        "device":backend.info(), "context_limit":context, "prompt_tokens":tokens.len(),
        "cpu_top1":top(&cpu_logits), "vulkan_top1":top(&gpu_logits), "batched_vulkan_top1":top(&batch_logits),
        "vulkan_max_absolute_logit_error":gpu_error,
        "batched_vulkan_max_absolute_logit_error":batch_error,
        "cpu_sequential_seconds":cpu_seconds,
        "vulkan_cold_sequential_seconds":gpu_seconds,
        "vulkan_resident_batched_seconds":batch_seconds,
        "gpu_stats":backend.stats()?,
    });
    println!("{}", serde_json::to_string_pretty(&report)?);
    if gpu_error > 0.002
        || batch_error > 0.002
        || top(&cpu_logits) != top(&gpu_logits)
        || top(&cpu_logits) != top(&batch_logits)
    {
        return Err(io::Error::other("Vulkan checkpoint numerical gate failed"));
    }
    Ok(())
}

#[cfg(not(feature = "gpu-vulkan"))]
fn main() {
    eprintln!("glm_gpu_parity_probe requires --features gpu-vulkan");
    std::process::exit(2);
}
