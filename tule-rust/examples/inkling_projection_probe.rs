//! Measure dispatch and transfer wall time on published Inkling 2 Mini projections.
#[cfg(feature = "gpu-vulkan")]
fn main() -> std::io::Result<()> {
    use std::{fs::File, io, io::BufReader, sync::Arc, time::Instant};
    use tule_rust::{
        gguf,
        gpu::{GpuBackend, MatrixDescriptor},
        weight_source::FileWeights,
    };

    let path = std::env::args_os().nth(1)
        .ok_or_else(|| io::Error::other("expected an Inkling 2 Mini GGUF path"))?;
    let file = File::open(path)?;
    let catalog = gguf::read(BufReader::new(&file))?;
    let bytes = file.metadata()?.len() - catalog.data_offset;
    let weights = Arc::new(FileWeights::new(file, catalog.data_offset, bytes as usize)?);
    let gpu = GpuBackend::new_vulkan(None)?;

    for name in [
        "blk.0.attn_q", "blk.0.attn_k", "blk.0.attn_rel", "blk.0.attn_output",
        "blk.0.attn_sink_proj", "blk.0.ffn_gate_inp", "blk.6.loop_q_ctrl_down",
        "blk.6.loop_q_ctrl_gain", "blk.0.ffn_gate_up_exps", "blk.8.ffn_gate_up_exps",
        "blk.8.ffn_down_exps",
    ] {
        let full_name = format!("{name}.weight");
        let tensor = catalog.tensors.iter()
            .find(|t| t.name == full_name && t.dimensions.len() >= 2)
            .ok_or_else(|| io::Error::other(format!("missing projection {full_name}")))?;
        let matrix = MatrixDescriptor {
            offset: tensor.offset as usize,
            kind: tensor.kind,
            width: tensor.dimensions[0] as usize,
            height: tensor.dimensions[1] as usize,
        };
        gpu.upload(matrix, &weights)?;
        let batches: &[usize] = if name.ends_with("_exps") { &[1, 8, 16] } else { &[1, 128] };
        for &batch in batches {
            let input: Vec<f32> = (0..matrix.width * batch)
                .map(|i| ((i * 113 % 4093) as f32 - 2046.) / 2048.)
                .collect();
            let mut output = vec![0.; matrix.height * batch];
            gpu.multiply(matrix, &weights, &input, batch, &mut output)?;
            let mut durations = Vec::with_capacity(12);
            for _ in 0..12 {
                let start = Instant::now();
                gpu.multiply(matrix, &weights, &input, batch, &mut output)?;
                durations.push(start.elapsed().as_secs_f64() * 1000.);
            }
            durations.sort_by(f64::total_cmp);
            let hash = output.iter().fold(0xcbf29ce484222325u64, |hash, value| {
                (hash ^ u64::from(value.to_bits())).wrapping_mul(0x100000001b3)
            });
            println!("{}", serde_json::json!({
                "tensor": name, "kind": matrix.kind, "batch": batch,
                "ms": (durations[5] + durations[6]) * 0.5,
                "hash": format!("{hash:016x}"),
            }));
        }
    }
    Ok(())
}

#[cfg(not(feature = "gpu-vulkan"))]
fn main() {
    eprintln!("enable gpu-vulkan");
    std::process::exit(2);
}
