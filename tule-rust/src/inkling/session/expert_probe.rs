use super::Model;
use crate::gpu::GpuBackend;
use std::{io, path::PathBuf, sync::Arc, time::Instant};

/// Repeat in a second process with TULEELK_INKLING_FUSED_EXPERTS=0 to compare
/// the same routed layer and inputs. Optionally save the F32 output of each batch.
#[test]
#[ignore = "requires the published Inkling GGUF and hardware Vulkan"]
fn published_situ_layer_decode_and_prefill() -> io::Result<()> {
    let path = PathBuf::from(
        std::env::var_os("TULEELK_INKLING2_GGUF").expect("set TULEELK_INKLING2_GGUF"),
    );
    let directory = std::env::var_os("TULEELK_SITU_PROBE_DIR").map(PathBuf::from);
    let mut model = Model::load(&path)?;
    let layer = std::env::var("TULEELK_SITU_PROBE_LAYER")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(0);
    let distinct = std::env::var_os("TULEELK_SITU_PROBE_DISTINCT_ROWS").is_some_and(|v| v == "1");
    let gpu = Arc::new(GpuBackend::new_vulkan(None)?);
    model.set_gpu(gpu.clone());
    let width = model.config.emb;
    for tokens in [1, 16, 64, 128] {
        let mut state = 0xd384_3acbu32;
        let input: Vec<_> = (0..tokens * width)
            .map(|i| {
                if distinct {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    (state >> 8) as f32 * (2. / 16777216.) - 1.
                } else {
                    (((i * 113 + i / width * 577) % 4093) as f32 - 2046.) / 2048.
                }
            })
            .collect();
        let reference = model.experts(layer, &input)?;
        assert!(reference.iter().all(|v| v.is_finite()));
        let mut timings = Vec::new();
        let before = gpu.stats()?;
        for _ in 0..3 {
            let start = Instant::now();
            let values = model.experts(layer, &input)?;
            timings.push(start.elapsed().as_secs_f64() * 1000.);
            assert_eq!(values, reference);
        }
        let after = gpu.stats()?;
        println!(
            "{}",
            serde_json::json!({"tokens":tokens, "milliseconds":timings,
            "dispatches_per_run":(after.dispatches-before.dispatches)/3,
            "readbacks_per_run":(after.readbacks-before.readbacks)/3,
            "upload_bytes_per_run":(after.activation_upload_bytes-before.activation_upload_bytes)/3,
            "readback_bytes_per_run":(after.activation_readback_bytes-before.activation_readback_bytes)/3})
        );
        if let Some(directory) = &directory {
            let data: Vec<_> = reference.into_iter().flat_map(f32::to_le_bytes).collect();
            std::fs::write(directory.join(format!("layer-{layer}-{tokens}.f32")), data)?;
        }
    }
    Ok(())
}
