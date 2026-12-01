use super::*;
use crate::gpu::VulkanBackend;

#[test]
#[ignore = "requires subgroup-capable Vulkan hardware"]
fn device_router_preserves_ties_rank_weights_and_partial_tiles() -> io::Result<()> {
    let gpu = VulkanBackend::new()?;
    let inner = gpu.lock()?;
    let ops = ExpertKernels::new(&inner).expect("Qwen expert pipelines");
    let tokens = 17usize;
    let rows: Vec<f32> = (0..tokens * EXPERTS)
        .map(|i| {
            let token = i / EXPERTS;
            if token == 0 {
                return 0.;
            }
            ((i % EXPERTS + token * 13) % 29) as f32 * 0.25
        })
        .collect();
    let logits = data_buffer(
        &inner,
        "router fixture",
        bytemuck::cast_slice(&rows),
        Usage::STORAGE,
    )?;
    let step = data_buffer(
        &inner,
        "router step",
        bytemuck::cast_slice(&[tokens as u32, 0, 2048, 512, 32, 4, 128, 768]),
        Usage::UNIFORM,
    )?;
    let readwrite = Usage::STORAGE | Usage::COPY_SRC;
    let picks = buffer(
        &inner,
        "selected experts",
        (tokens * TOP * 8) as u64,
        readwrite,
    )?;
    let slots = tokens * TOP;
    let base = 1 + EXPERTS * tokens;
    let routes = buffer(
        &inner,
        "route map",
        ((base + 5 * (slots.div_ceil(4) + EXPERTS)) * 4) as u64,
        readwrite,
    )?;
    let args = buffer(&inner, "dispatch size", 24, readwrite)?;
    let total = picks.size() + routes.size() + args.size();
    let readback = buffer(
        &inner,
        "router test result",
        total,
        Usage::COPY_DST | Usage::MAP_READ,
    )?;
    let mut enc = inner.device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        inner.dispatch_buffers(
            &mut pass,
            &ops.select,
            &[(1, &logits), (2, &picks)],
            [tokens as u32, 1, 1],
        );
        inner.dispatch_buffers(
            &mut pass,
            &ops.group,
            &[(0, &step), (2, &picks), (3, &routes), (4, &args)],
            [1, 1, 1],
        );
    }
    let mut pos = 0;
    for b in [&picks, &routes, &args] {
        enc.copy_buffer_to_buffer(b, 0, &readback, pos, b.size());
        pos += b.size();
    }
    inner.submit_checked(Some(enc))?;
    inner.with_readback(&readback, total, |bytes| {
        let words: Vec<_> = bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let (selected, tail) = words.split_at(2 * slots);
        let (map, grid) = tail.split_at(routes.size() as usize / 4);
        for (token, row) in rows.chunks_exact(EXPERTS).enumerate() {
            let mut ids: Vec<_> = (0..EXPERTS).collect();
            ids.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            let mut weights: Vec<f32> = ids[..TOP]
                .iter()
                .map(|&i| (row[i] - row[ids[0]]).exp())
                .collect();
            let sum: f32 = weights.iter().sum();
            for value in &mut weights {
                *value /= sum;
            }
            for k in 0..TOP {
                let slot = (token * TOP + k) * 2;
                assert_eq!(selected[slot], ids[k] as u32);
                assert!((f32::from_bits(selected[slot + 1]) - weights[k]).abs() < 2e-6);
            }
        }
        assert_eq!(map[0] as usize, base);
        assert_eq!(grid[1], grid[4]);
        let rows_per_group = if ops.indexed() { 32 } else { 4 };
        assert_eq!(
            (grid[0], grid[3]),
            (768 / rows_per_group, 2048 / rows_per_group)
        );
        let mut seen = vec![false; slots];
        for tile in map[base..base + 5 * grid[1] as usize].chunks_exact(5) {
            for &slot in &tile[1..] {
                if slot == u32::MAX {
                    continue;
                }
                let slot = slot as usize;
                assert_eq!(tile[0], 1 + selected[2 * slot]);
                assert!(!std::mem::replace(&mut seen[slot], true));
            }
        }
        assert!(seen.into_iter().all(|s| s));
        Ok(())
    })
}

#[test]
#[ignore = "requires the qualified Radeon FP16 cooperative matrix kernel"]
fn subgroup_attention_preserves_portable_partial_bits() -> io::Result<()> {
    let gpu = VulkanBackend::with_dense_device(None)?;
    let inner = gpu.lock()?;
    let portable = portable_tiled_attention(&inner, true).expect("portable attention");
    let subgroup = row_attention(&inner).expect("subgroup attention");
    let mut seed = 31u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / 4_194_304.0 - 2.0
    };
    // This input includes query products at FP16 rounding boundaries. It
    // also exercises empty causal shards and partial query workgroups.
    let mut queries: Vec<f32> = (0..65*32*128).map(|_| sample()).collect();
    let mut history: Vec<u16> = (0..800*2*512)
        .map(|_| half::f16::from_f32(sample()).to_bits()).collect();
    // These products straddle the midpoints above the fourth and 511th
    // FP16 subnormals. The large key makes a one-half-ULP error observable.
    queries[..256].fill(0.0);
    queries[0] = f32::from_bits(0x364b_a592);
    queries[128] = -f32::from_bits(0x39b4_d7b2);
    history[0] = half::f16::from_f32(1024.0).to_bits();
    let q = data_buffer(&inner, "attention queries", bytemuck::cast_slice(&queries), Usage::STORAGE)?;
    let kv = data_buffer(&inner, "FP16 history", bytemuck::cast_slice(&history), Usage::STORAGE)?;
    for (batch, start, shard_size) in [(17usize, 0usize, 32usize), (65, 0, 32), (17, 62, 32), (32, 768, 256)] {
        let shards = (start + batch).div_ceil(shard_size);
        let words = batch * 32 * if shards == 1 { 128 } else { 130 * shards };
        let bytes = (words * 4) as u64;
        let params = [batch as u32, start as u32, 2048, 512, 32, 4, 128, 768, 0,
            shards as u32, shard_size as u32, 0, 128f32.sqrt().recip().to_bits(), 1, 0, 0];
        let step = data_buffer(&inner, "attention shape", bytemuck::cast_slice(&params), Usage::UNIFORM)?;
        let run = |pipeline: &Attention| -> io::Result<Vec<f32>> {
            let output = buffer(&inner, "attention partials", bytes, Usage::STORAGE | Usage::COPY_SRC)?;
            let read = buffer(&inner, "attention readback", bytes, Usage::MAP_READ | Usage::COPY_DST)?;
            let mut encoder = inner.device.create_command_encoder(&Default::default());
            {
                let mut pass = encoder.begin_compute_pass(&Default::default());
                let [dst, history] = pipeline.output_kv_bindings;
                inner.dispatch_buffers(&mut pass, &pipeline.kernel,
                    &[(0, &step), (1, &q), (dst, &output), (history, &kv)],
                    [batch.div_ceil(pipeline.positions) as u32, shards as u32, 4]);
            }
            encoder.copy_buffer_to_buffer(&output, 0, &read, 0, bytes);
            inner.submit_checked(Some(encoder))?;
            let mut values = vec![0.0; words];
            inner.readback(&read, bytes, &mut values)?;
            Ok(values)
        };
        let expected = run(&portable)?;
        let actual = run(&subgroup)?;
        let mismatch = actual.iter().zip(&expected).position(|(a,b)| a.to_bits() != b.to_bits());
        assert!(mismatch.is_none(), "batch {batch}, start {start}, shard size {shard_size}, first difference {mismatch:?}");
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device supporting FP16 cooperative matrices"]
fn tiled_attention_matches_causal_reference_across_partial_shards() -> io::Result<()> {
    let gpu = VulkanBackend::with_dense_device(None)?;
    let inner = gpu.lock()?;
    for half in [false, true] {
        compare_causal_attention(&inner, half, false)?;
    }
    compare_causal_attention(&inner, true, true)
}

fn compare_causal_attention(inner: &Inner, half: bool, decode: bool) -> io::Result<()> {
    let tiled = tiled_attention(inner, half).expect("cooperative Qwen attention");
    let ops = super::super::kv_module(
        &inner.device,
        "test attention reduction",
        false,
        false,
        include_str!("../../dense.wgsl"),
    );
    let merge = inner
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &ops,
            entry_point: Some("merge_attention"),
            compilation_options: Default::default(),
            cache: None,
        });
    let long_decode = decode.then(|| {
        let module = super::super::kv_module(&inner.device, "Qwen eight-head decode", true, false,
            include_str!("../qwen_moe_decode.wgsl"));
        ["attend_eight","merge_eight"].map(|name| inner.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: None, module: &module, entry_point: Some(name),
            compilation_options: Default::default(), cache: None,
        }))
    });
    let (batch, start) = if decode { (1usize, 142usize) } else { (17, 62) };
    let (heads, kv_heads, dim) = (32usize, 4usize, 128usize);
    let active = start + batch;
    let kv_width = kv_heads * dim;
    let mut seed = 123u32;
    let mut values = |len| {
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / (1u32 << 23) as f32 - 1.
            })
            .collect::<Vec<_>>()
    };
    let q = values(batch * heads * dim);
    let mut kv = values(active * 2 * kv_width);
    let scale = (dim as f32).sqrt().recip();
    let queries = data_buffer(&inner, "queries", bytemuck::cast_slice(&q), Usage::STORAGE)?;
    let history = if half {
        let encoded: Vec<u16> = kv
            .iter_mut()
            .map(|v| {
                let x = half::f16::from_f32(*v);
                *v = x.to_f32();
                x.to_bits()
            })
            .collect();
        data_buffer(
            inner,
            "F16 K/V",
            bytemuck::cast_slice(&encoded),
            Usage::STORAGE,
        )?
    } else {
        data_buffer(inner, "F32 K/V", bytemuck::cast_slice(&kv), Usage::STORAGE)?
    };
    let nbytes = (q.len() * 4) as u64;
    let out = buffer(&inner, "context", nbytes, Usage::STORAGE | Usage::COPY_SRC)?;
    let readback = buffer(
        &inner,
        "attention result",
        nbytes,
        Usage::MAP_READ | Usage::COPY_DST,
    )?;
    let mut expected = Vec::with_capacity(q.len());
    for t in 0..batch {
        for h in 0..heads {
            let qpos = (t * heads + h) * dim;
            let column = h / 8 * dim;
            let scores: Vec<f32> = (0..=start + t)
                .map(|k| {
                    let kpos = k * 2 * kv_width + column;
                    (q[qpos..qpos + dim]
                        .iter()
                        .zip(&kv[kpos..])
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        * scale)
                        .exp()
                })
                .collect();
            let sum = scores.iter().sum::<f32>();
            for c in 0..dim {
                expected.push(
                    scores
                        .iter()
                        .enumerate()
                        .map(|(k, s)| s * kv[(k * 2 + 1) * kv_width + column + c])
                        .sum::<f32>()
                        / sum,
                );
            }
        }
    }
    let prefill_shards = [active, 32];
    let widths = if decode { &[64usize][..] } else { &prefill_shards[..] };
    for &shard_width in widths {
        let shards = active.div_ceil(shard_width);
        let step = data_buffer(
            &inner,
            "step",
            bytemuck::cast_slice(&[
                batch as u32,
                start as u32,
                2048,
                kv_width as u32,
                heads as u32,
                kv_heads as u32,
                dim as u32,
                768,
                0,
                shards as u32,
                shard_width as u32,
                0,
                scale.to_bits(),
                0,
                0,
                0,
            ]),
            Usage::UNIFORM,
        )?;
        let parts = buffer(
            &inner,
            "shards",
            (batch * heads * shards * (dim + 2) * 4) as u64,
            Usage::STORAGE,
        )?;
        let mut enc = inner.device.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            let [output_binding, kv_binding] = if decode { [3, 7] } else { tiled.output_kv_bindings };
            inner.dispatch_buffers(
                &mut pass,
                long_decode.as_ref().map_or(&tiled.kernel, |ops| &ops[0]),
                &[
                    (0, &step),
                    (1, &queries),
                    (output_binding, if shards == 1 { &out } else { &parts }),
                    (kv_binding, &history),
                ],
                if decode { [kv_heads as u32, shards as u32, 1] } else {
                    [batch.div_ceil(tiled.positions) as u32, shards as u32, kv_heads as u32]
                },
            );
            if shards > 1 {
                inner.dispatch_buffers(
                    &mut pass,
                    long_decode.as_ref().map_or(&merge, |ops| &ops[1]),
                    &[(0, &step), (3, &out), (8, &parts)],
                    [(batch * heads) as u32, 1, 1],
                );
            }
        }
        enc.copy_buffer_to_buffer(&out, 0, &readback, 0, nbytes);
        inner.submit_checked(Some(enc))?;
        let mut actual = vec![0.; q.len()];
        inner.readback(&readback, nbytes, &mut actual)?;
        assert!(
            actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 0.001),
            "causal GQA mismatch with {shards} shards"
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device with signed INT8 cooperative matrices"]
fn sparse_integer_matrices_match_gguf_scalar_rows() -> io::Result<()> {
    const WIDTH: usize = 768;
    const ROWS: usize = 64;
    const SLOTS: usize = 48;
    let gpu = VulkanBackend::with_dense_device(None)?;
    let inner = gpu.lock()?;
    let ops = ExpertKernels::new(&inner).expect("Qwen expert pipelines");
    let indexed = ops.indexed.as_ref().expect("packed projections");
    let native = indexed.matrix.as_ref().expect("signed matrix pipelines");

    let input: Vec<f32> = (0..WIDTH*SLOTS).map(|i| {
        (((i * 71 + i / 113) % 373) as f32 - 186.) / 373.
    }).collect();
    let storage = |label, bytes: &[u8]| data_buffer(&inner, label, bytes, Usage::STORAGE);
    let x = storage("input", bytemuck::cast_slice(&input))?;
    let packed = buffer(&inner, "packed", (SLOTS*WIDTH/32*PACK_WORDS*4) as u64, Usage::STORAGE)?;
    let selected: Vec<_> = (0..SLOTS).flat_map(|s| {
        [u32::from(s % 4 != 0), ((s+1) as f32 / SLOTS as f32).to_bits()]
    }).collect();
    let picks = storage("picks", bytemuck::cast_slice(&selected))?;
    let mut route = vec![1u32];
    for expert in 0..2 {
        let slots: Vec<_> = (0..SLOTS).rev().filter(|&s| selected[s*2] == expert).collect();
        for chunk in slots.chunks(MATRIX_SLOTS) {
            route.push(expert+1);
            route.extend((0..MATRIX_SLOTS).map(|i| chunk.get(i).map_or(u32::MAX, |&s| s as u32)));
        }
    }
    let routes = storage("routes", bytemuck::cast_slice(&route))?;
    let size = (SLOTS * ROWS * 4) as u64;
    let output = buffer(&inner, "products", size, Usage::STORAGE | Usage::COPY_SRC)?;
    let readback = buffer(&inner, "result", size, Usage::COPY_DST | Usage::MAP_READ)?;
    for (kind, gate_up, kernel) in [(12, true, &native.gate), (12, false, &native.down_q4), (14, false, &native.down_q6)] {
        let row_bytes = crate::quant::row_bytes(kind, WIDTH)?;
        let bank = |seed| {
            let mut data: Vec<_> = (0..2*ROWS*row_bytes).map(|i| ((i*37 + i/119 + seed) % 251) as u8).collect();
            for b in data.chunks_exact_mut(row_bytes / (WIDTH / 256)) {
                let d = half::f16::from_f32(0.0009765625).to_bits().to_le_bytes();
                if kind == 14 { b[208..210].copy_from_slice(&d); }
                else {
                    b[..2].copy_from_slice(&d);
                    b[2..4].copy_from_slice(&half::f16::from_f32(0.005).to_bits().to_le_bytes());
                }
            }
            data
        };
        let gate = bank(13);
        let up = bank(83);
        let g = storage("gate bank", &gate)?;
        let u = storage("up bank", &up)?;
        let shape: Vec<_> = [WIDTH as u32, ROWS as u32, row_bytes as u32, kind].repeat(4);
        let geometry = storage("shape", bytemuck::cast_slice(&shape))?;
        let mut encoder = inner.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            inner.dispatch_buffers(&mut pass, &native.pack, &[(0,&x),(1,&packed)],
                [(SLOTS*WIDTH/512) as u32, 1, 1]);
            inner.dispatch_buffers(&mut pass, kernel,
                &[(0,&g),(1,&u),(2,&packed),(3,&output),(4,&picks),(5,&geometry),(6,&routes)],
                [if gate_up {2} else {1}, ((route.len()-1)/(MATRIX_SLOTS+1)) as u32, 1]);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, size);
        inner.submit_checked(Some(encoder))?;
        let mut actual = vec![0.; SLOTS*ROWS];
        inner.readback(&readback, size, &mut actual)?;
        let mut weights = vec![0.; WIDTH];
        let mut scales_only = vec![0.; WIDTH];
        for s in 0..SLOTS {
            let x_row = if gate_up { s/8 } else { s };
            let x = &input[x_row*WIDTH..(x_row+1)*WIDTH];
            let rounded: Vec<f32> = x.chunks_exact(32).flat_map(|group| {
                let scale = group.iter().fold(0f32, |m,v| m.max(v.abs())) / 32639.;
                group.iter().map(move |v| if scale > 0. { (v / scale).round_ties_even() * scale } else { 0. })
            }).collect();
            for r in 0..ROWS {
                let start = (selected[s*2] as usize*ROWS+r)*row_bytes;
                let mut dot = |bank: &[u8]| -> io::Result<f32> {
                    let row = &bank[start..start+row_bytes];
                    crate::quant::decode_row(kind, row, &mut weights)?;
                    let mut dot: f64 = weights.iter().zip(&rounded)
                        .map(|(&w,&v)| f64::from(w) * f64::from(v)).sum();
                    if kind == 12 {
                        // Q4_K applies its affine minimum to the original FP32
                        // input sum. Isolate it with the independent GGUF decoder.
                        let mut no_min = row.to_vec();
                        for block in no_min.chunks_exact_mut(144) { block[2..4].fill(0); }
                        crate::quant::decode_row(kind, &no_min, &mut scales_only)?;
                        for i in 0..WIDTH {
                            dot += f64::from(weights[i] - scales_only[i]) * f64::from(x[i] - rounded[i]);
                        }
                    }
                    Ok(dot as f32)
                };
                let v = dot(&gate)?;
                let expected = if gate_up { (v/(1.+(-v).exp()))*dot(&up)? }
                    else { v*f32::from_bits(selected[s*2+1]) };
                let diff = (actual[s*ROWS+r] - expected).abs();
                assert!(diff < 0.0001*(1.+expected.abs()), "kind {kind}, gate {gate_up}, slot {s}, row {r}: {} vs {expected}", actual[s*ROWS+r]);
            }
        }
    }
    Ok(())
}
