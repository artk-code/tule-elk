//! Original-checkpoint numerical parity, not a throughput benchmark.
use std::{env, io, path::Path, time::Instant};
use tule_rust::engine::Model;

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().collect();
    if !(3..=4).contains(&args.len()) {
        return Err(io::Error::other(
            "usage: architecture_logit_probe MODEL.gguf TOKEN_IDS_CSV[;TOKEN_IDS_CSV] [cpu|vulkan]",
        ));
    }
    let prefixes: Vec<Vec<u32>> = args[2]
        .split(';')
        .map(|prefix| {
            prefix
                .split(',')
                .map(|id| id.parse::<u32>().map_err(io::Error::other))
                .collect::<io::Result<Vec<_>>>()
        })
        .collect::<io::Result<_>>()?;
    if prefixes.iter().any(Vec::is_empty) {
        return Err(io::Error::other("at least one token per prefix required"));
    }
    let backend = args.get(3).map(String::as_str).unwrap_or("cpu");
    #[allow(unused_mut)]
    let mut model = Model::load(Path::new(&args[1]))?;
    match backend {
        "cpu" => {}
        #[cfg(feature = "gpu-vulkan")]
        "vulkan" => model.set_gpu(std::sync::Arc::new(tule_rust::gpu::GpuBackend::new_vulkan(
            None,
        )?)),
        _ => return Err(io::Error::other("requested backend is not compiled")),
    }
    let mut output = Vec::new();
    for tokens in prefixes {
        let mut session = model.new_session(model.context_length())?;
        let start = Instant::now();
        session.prefill_no_logits(&model, &tokens[..tokens.len() - 1])?;
        let logits = session.eval(&model, *tokens.last().unwrap())?;
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
        let normalizer = max
            + logits
                .iter()
                .map(|v| (*v as f64 - max).exp())
                .sum::<f64>()
                .ln();
        let mut indices: Vec<usize> = (0..logits.len()).collect();
        indices.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b)));
        let top: Vec<_> = indices[..64.min(indices.len())]
            .iter()
            .map(|i| serde_json::json!({"id":i,"logit":logits[*i],"logprob":logits[*i] as f64-normalizer}))
            .collect();
        output.push(serde_json::json!({"tokens":tokens,"top_logprobs":top,
            "diagnostic_seconds":start.elapsed().as_secs_f64(),
            "kv_capacity_bytes":session.kv_capacity_bytes()}));
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "purpose":"numerical correctness diagnostic, not a controlled speed benchmark",
            "architecture":model.catalog().architecture,"backend":backend,
            "context_limit":model.context_length(),"encoded_weight_bytes":model.encoded_weight_bytes(),
            "prefixes":output
        }))?
    );
    Ok(())
}
