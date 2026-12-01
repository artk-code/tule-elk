//! Actual provider initialization plus one device matrix operation.
#[cfg(any(feature = "gpu-vulkan", feature = "gpu-drivers"))]
fn main() -> std::io::Result<()> {
    use tule_rust::gpu::{GpuBackend, MatrixDescriptor};
    let provider = std::env::args().nth(1).unwrap_or_else(|| "vulkan".into());
    let backend = match provider.as_str() {
        #[cfg(feature = "gpu-vulkan")]
        "vulkan" => GpuBackend::new_vulkan(None)?,
        #[cfg(feature = "gpu-drivers")]
        "cuda" => GpuBackend::new_cuda(0)?,
        #[cfg(feature = "gpu-drivers")]
        "rocm" => GpuBackend::new_rocm(0)?,
        _ => {
            return Err(std::io::Error::other(
                "provider unknown or required feature not compiled",
            ))
        }
    };
    let weights: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    let weights = std::sync::Arc::new(weights);
    let mut output = [0.0; 2];
    backend.multiply(
        MatrixDescriptor {
            offset: 0,
            kind: 0,
            width: 3,
            height: 2,
        },
        &weights,
        &[2.0, 3.0, 4.0],
        1,
        &mut output,
    )?;
    assert_eq!(output, [20.0, 47.0]);
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "device":backend.info(),"output":output,"stats":backend.stats()?,"actual_device_execution":true
        }))?
    );
    Ok(())
}
#[cfg(not(any(feature = "gpu-vulkan", feature = "gpu-drivers")))]
fn main() {
    eprintln!("enable gpu-vulkan or gpu-drivers");
    std::process::exit(2);
}
