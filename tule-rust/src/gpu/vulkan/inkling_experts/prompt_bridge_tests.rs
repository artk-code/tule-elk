//! Exercise the actual compiled bridge arithmetic independently of the model.
use super::*;
use crate::gpu::VulkanBackend;

fn normalize(row: &mut [f32], epsilon: f32) {
    let scale = (row.iter().map(|x| x * x).sum::<f32>() / row.len() as f32 + epsilon)
        .sqrt()
        .recip();
    for x in row {
        *x *= scale;
    }
}

fn convolution(raw: &[f32], history: &[f32], weights: &[f32], width: usize) -> Vec<f32> {
    let prior = [history, raw].concat();
    let past = history.len() / width;
    raw.iter()
        .enumerate()
        .map(|(i, &x)| {
            let col = i % width;
            let row = i / width + past;
            let mut sum = x * weights[3 * width + col];
            for age in (1..=3.min(row)).rev() {
                sum += prior[(row - age) * width + col] * weights[(3 - age) * width + col];
            }
            (sum + x) * 5f32.sqrt().recip()
        })
        .collect()
}

#[test]
#[ignore = "requires Vulkan and TULEELK_INKLING_PROMPT_BRIDGE=1"]
fn prompt_bridge_matches_host_on_residual_ffn_and_tail() {
    let gpu = VulkanBackend::new().unwrap();
    let inner = gpu.lock().unwrap();
    let kernels = bridge_pipelines(&inner.device).unwrap();
    for (width, rows, past, rank, has_residual) in [
        (17usize, 4usize, 0usize, 0usize, false),
        (2079, 7, 2, 1, true),
        (2304, 129, 3, 3, true),
    ] {
        let mut seed = 187821u32;
        let mut values = |n: usize| -> Vec<f32> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((seed >> 8) as f32 / (1u32 << 23) as f32) - 1.
                })
                .collect()
        };
        let len = width * rows;
        let attention = values(len);
        let experts = values(len);
        let first_history = values(past * width);
        let last_history = values(past * width);
        let incoming = values(if has_residual { len } else { 0 });
        let mut blocks = values(rank * len);
        for row in blocks.chunks_exact_mut(width) {
            normalize(row, 1e-6);
        }
        let conv = values(width * 4);
        let tail_weights = values(width * 4);
        let query = values(width);
        let gain = values(width);
        let epsilon = 1e-5f32;
        let mut residual = convolution(&attention, &first_history, &conv, width);
        for (x, y) in residual.iter_mut().zip(&incoming) {
            *x += y;
        }
        let mut ffn = vec![0f32; len];
        for (t, out) in ffn.chunks_exact_mut(width).enumerate() {
            let off = t * width;
            let mut current = residual[off..off + width].to_vec();
            normalize(&mut current, 1e-6);
            let states = || {
                (0..rank)
                    .rev()
                    .map(|r| &blocks[r * len + off..r * len + off + width])
                    .chain([&current[..]])
            };
            let mut scores: Vec<_> = states()
                .map(|state| {
                    state.iter().zip(&query).map(|(x, q)| x * q).sum::<f32>()
                        * (width as f32).sqrt().recip()
                })
                .collect();
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for x in &mut scores {
                *x = (*x - peak).exp();
            }
            let inv = scores.iter().sum::<f32>().recip();
            for (state, s) in states().zip(scores) {
                for (x, v) in out.iter_mut().zip(state) {
                    *x += (s * inv) * v;
                }
            }
            normalize(out, epsilon);
            for (x, g) in out.iter_mut().zip(&gain) {
                *x *= g;
            }
        }
        let mut final_residual = convolution(&experts, &last_history, &tail_weights, width);
        for (x, y) in final_residual.iter_mut().zip(&residual) {
            *x += y;
        }

        let bytes = len as u64 * 4;
        let upload = |data: &[u8]| {
            inner
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: None,
                    contents: data,
                    usage: BufferUsages::STORAGE,
                })
        };
        let buffer = |size, usage| {
            inner.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size,
                usage,
                mapped_at_creation: false,
            })
        };
        let src = upload(bytemuck::cast_slice(&attention));
        let expert_src = upload(bytemuck::cast_slice(&experts));
        let mut prior = first_history;
        prior.resize(3 * width, 0.);
        prior.extend(incoming);
        prior.extend(last_history);
        let packed = [&conv[..], &query, &gain].concat();
        if blocks.is_empty() {
            blocks.push(0.);
        }
        let meta = [
            width as u32,
            rows as u32,
            past as u32,
            rank as u32,
            has_residual as u32,
            epsilon.to_bits(),
            5f32.sqrt().recip().to_bits(),
            (width as f32).sqrt().recip().to_bits(),
            0,
            past as u32,
        ];
        let io = BufferUsages::STORAGE | BufferUsages::COPY_SRC;
        let plan = Prepared {
            kernels: kernels.clone(),
            meta: upload(bytemuck::cast_slice(&meta)),
            prior: upload(bytemuck::cast_slice(&prior)),
            weights: upload(bytemuck::cast_slice(&packed)),
            blocks: upload(bytemuck::cast_slice(&blocks)),
            residual: buffer(bytes, io),
            scores: buffer((rows * (rank + 1) * 4) as u64, BufferUsages::STORAGE),
            tail_weights: Some(upload(bytemuck::cast_slice(&tail_weights))),
            rows: rows as u32,
            ranks: (rank + 1) as u32,
            upload_bytes: 0,
        };
        let ffn_out = buffer(bytes, io);
        let read = buffer(bytes * 3, BufferUsages::COPY_DST | BufferUsages::MAP_READ);
        let mut enc = inner.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            let mut timer = super::super::super::inkling_times::Recorder::new(None, 3);
            plan.record(
                &inner,
                &mut pass,
                src.as_entire_binding(),
                &ffn_out,
                &mut timer,
            );
        }
        enc.copy_buffer_to_buffer(&plan.residual, 0, &read, 0, bytes);
        enc.copy_buffer_to_buffer(&ffn_out, 0, &read, bytes, bytes);
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            plan.record_tail(&inner, &mut pass, &expert_src);
        }
        enc.copy_buffer_to_buffer(&plan.residual, 0, &read, bytes * 2, bytes);
        inner.submit_checked(Some(enc)).unwrap();
        inner
            .with_readback(&read, bytes * 3, |mapped| {
                for (i, (b, &expected)) in mapped
                    .chunks_exact(4)
                    .zip(residual.iter().chain(&ffn).chain(&final_residual))
                    .enumerate()
                {
                    assert_eq!(
                        u32::from_le_bytes(b.try_into().unwrap()),
                        expected.to_bits(),
                        "stage {} row {} col {} width {width}, rows {rows}",
                        i / len,
                        (i % len) / width,
                        i % width
                    );
                }
                Ok(())
            })
            .unwrap();
    }
}
