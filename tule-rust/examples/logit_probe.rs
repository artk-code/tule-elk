//! Numerical parity probe, not a throughput benchmark.
use std::{env, io, path::Path};
use tule_rust::model::Model;
fn main() -> io::Result<()> {
    let a: Vec<String> = env::args().collect();
    if a.len() != 3 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "usage: logit_probe MODEL.gguf TOKEN_IDS_CSV",
        ));
    }
    let tokens: Vec<u32> = a[2]
        .split(',')
        .map(|t| {
            t.parse::<u32>()
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))
        })
        .collect::<io::Result<_>>()?;
    let model = Model::load(Path::new(&a[1]))?;
    let mut session = model.new_session(tokens.len())?;
    for token in &tokens[..tokens.len() - 1] {
        session.eval_no_logits(&model, *token)?;
    }
    let logits = session.eval(&model, *tokens.last().unwrap())?;
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let normalizer = max
        + logits
            .iter()
            .map(|v| (*v as f64 - max).exp())
            .sum::<f64>()
            .ln();
    let mut indices: Vec<usize> = (0..logits.len()).collect();
    indices.sort_unstable_by(|a, b| logits[*b].total_cmp(&logits[*a]));
    let top:Vec<_>=indices[..16].iter().map(|i|serde_json::json!({"id":i,"logit":logits[*i],"logprob":logits[*i] as f64-normalizer})).collect();
    println!(
        "{}",
        serde_json::to_string_pretty(
            &serde_json::json!({"prompt_tokens":tokens,"top_logprobs":top,"last_embedding":session.last_embedding(),"backend":"native-rust"})
        )?
    );
    Ok(())
}
