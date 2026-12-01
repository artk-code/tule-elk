//! Refined Q4_K and Q6_K attention projections for resident Qwen MoE prefill.
use super::{GemmPrecision, Inner, MatrixDescriptor};
use wgpu::{BufferBindingType, ComputePipeline};

const ROWS: usize = 128;
const TOKENS: usize = 64;

pub(super) struct QwenProjection {
    kernels: [ComputePipeline; 2],
}

impl QwenProjection {
    #[allow(unsafe_code)]
    pub(super) fn new(inner: &Inner) -> Option<Self> {
        let device = &inner.device;
        let limits = device.limits();
        if !matches!(inner.dense_gemm, Some(GemmPrecision::Refined))
            || !matches!(inner.max_subgroup_size, 32 | 64)
            || !device.features().contains(wgpu::Features::PASSTHROUGH_SHADERS)
            || limits.max_compute_invocations_per_workgroup < 256
            || limits.max_compute_workgroup_size_x < 256
            || limits.max_compute_workgroup_storage_size < 27 * 1024
            || std::env::var_os("TULEELK_QWEN_MOE_PROJECTIONS").is_some_and(|v| v == "portable")
        {
            return None;
        }

        let projection = super::super::optional_pipeline(device, "Qwen refined projections", || {
            let mut binding = 0;
            let entries = [
                BufferBindingType::Storage { read_only: true },
                BufferBindingType::Storage { read_only: true },
                BufferBindingType::Storage { read_only: false },
                BufferBindingType::Uniform,
            ].map(|ty| {
                let entry = wgpu::BindGroupLayoutEntry {
                    binding, visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                };
                binding += 1;
                entry
            });
            let group = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Qwen projection bindings"), entries: &entries,
            });
            let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("Qwen projection layout"), bind_group_layouts: &[Some(&group)], immediate_size: 0,
            });
            let kernels = [
                wgpu::include_spirv_raw!("qwen_projection/q4.spv"),
                wgpu::include_spirv_raw!("qwen_projection/q6.spv"),
            ].map(|shader| {
                // The regular refined GEMM eligibility checks the FP16/F32 cooperative
                // shape. for_matrix requires complete workgroup tiles and GGUF blocks.
                let module = unsafe { device.create_shader_module_passthrough(shader) };
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("Qwen refined attention projection"), layout: Some(&layout),
                    module: &module, entry_point: Some("main"), compilation_options: Default::default(), cache: None,
                })
            });
            Self { kernels }
        });
        if projection.is_some() {
            eprintln!("Tule Elk selected Qwen tiled refined attention projections");
        }
        projection
    }

    pub(super) fn for_matrix(&self, matrix: MatrixDescriptor, batch: usize) -> Option<(&ComputePipeline, [u32; 3])> {
        if batch < TOKENS || !batch.is_multiple_of(TOKENS) || !matrix.height.is_multiple_of(ROWS)
            || !matrix.width.is_multiple_of(256)
        {
            return None;
        }
        let index = match matrix.kind {
            12 => 0,
            14 => 1,
            _ => return None,
        };
        Some((&self.kernels[index], [(matrix.height / ROWS) as u32, (batch / TOKENS) as u32, 1]))
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires Radeon 8060S with cooperative matrix support"]
fn tiled_refined_projection_preserves_portable_output_bits() -> std::io::Result<()> {
    use super::{buffer, data_buffer, VulkanBackend};
    use wgpu::BufferUsages as Usage;

    let gpu = VulkanBackend::with_dense_device(None)?;
    let inner = gpu.lock()?;
    let native = QwenProjection::new(&inner).expect("tiled Qwen projection available");
    let portable = super::build_cooperative_projections(&inner.device, [12, 14], true, 1, 256.)
        .expect("portable refined GEMM available");
    // Two GGUF blocks exercise the half-word-aligned second Q6_K block.
    let (width, height, batch) = (512usize, ROWS * 2, TOKENS * 2);
    let mut state = 17u32;
    let inputs: Vec<_> = (0..width * batch).map(|_| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 8) as f32 / 8388608. - 1.
    }).collect();
    let input = data_buffer(&inner, "projection input", bytemuck::cast_slice(&inputs), Usage::STORAGE)?;
    let size = (height * batch * 4) as u64;
    let out = buffer(&inner, "projection output", size, Usage::STORAGE | Usage::COPY_SRC)?;
    let readback = buffer(&inner, "products", size * 2, Usage::COPY_DST | Usage::MAP_READ)?;
    for (kind, portable_kernel) in [12, 14].into_iter().zip(&portable) {
        let matrix = MatrixDescriptor { offset: 0, kind, width, height };
        let row_bytes = matrix.encoded_row_bytes()?;
        let mut weights: Vec<_> = (0..row_bytes * height).map(|i| ((i * 31 + i / 71 + 9) % 251) as u8).collect();
        for (i, block) in weights.chunks_exact_mut(row_bytes / 2).enumerate() {
            let d = half::f16::from_f32(0.0002137 + (i % 11) as f32 * 0.000063).to_le_bytes();
            if kind == 12 {
                block[..2].copy_from_slice(&d);
                block[2..4].copy_from_slice(&half::f16::from_f32(0.00793).to_le_bytes());
            } else {
                block[208..210].copy_from_slice(&d);
            }
        }
        let weight = data_buffer(&inner, "GGUF projection", &weights, Usage::STORAGE)?;
        let params = [width as u32, height as u32, batch as u32, kind, row_bytes as u32, height as u32, width as u32, 0];
        let shape = data_buffer(&inner, "projection shape", bytemuck::cast_slice(&params), Usage::UNIFORM)?;
        let (kernel, grid) = native.for_matrix(matrix, batch).unwrap();
        assert!(native.for_matrix(matrix, batch - 1).is_none());
        assert!(native.for_matrix(MatrixDescriptor {height: height - 1, ..matrix}, batch).is_none());
        let mut encoder = inner.device.create_command_encoder(&Default::default());
        for (offset, pipeline, groups) in [
            (0, portable_kernel, [(height / 32) as u32, (batch / 32) as u32, 1]),
            (size, kernel, grid),
        ] {
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                inner.dispatch_buffers(&mut pass, pipeline, &[(0, &weight), (1, &input), (2, &out), (3, &shape)], groups);
            }
            encoder.copy_buffer_to_buffer(&out, 0, &readback, offset, size);
        }
        inner.submit_checked(Some(encoder))?;
        let mut products = vec![0.; height * batch * 2];
        inner.readback(&readback, size * 2, &mut products)?;
        let (control, actual) = products.split_at(height * batch);
        assert!(control.iter().zip(actual).all(|(a, b)| a.to_bits() == b.to_bits()), "kind {kind}");
        let mut decoded = vec![0.; width];
        for row in (0..height).step_by(7) {
            crate::quant::decode_row(kind, &weights[row*row_bytes..(row+1)*row_bytes], &mut decoded)?;
            for token in (0..batch).step_by(11) {
                let expected: f64 = inputs[token*width..(token+1)*width].iter().zip(&decoded)
                    .map(|(&x, &w)| f64::from(x) * f64::from(w)).sum();
                assert!((f64::from(actual[token*height+row]) - expected).abs() < 0.0002,
                    "kind {kind}, row {row}, token {token}");
            }
        }
    }
    Ok(())
}
