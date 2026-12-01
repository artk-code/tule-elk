use super::*;
use crate::gpu::{InklingKv, VulkanBackend};
use std::time::Instant;

struct Example {
    heads: usize,
    kv_heads: usize,
    keys: Vec<f16>,
    vals: Vec<f16>,
    q: Vec<f32>,
    r: Vec<f32>,
    bias: Vec<f32>,
    sink: Vec<f32>,
    gate: Vec<f32>,
}

fn numbers(n: usize, mut seed: u32) -> impl Iterator<Item = f32> {
    (0..n).map(move |_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 * (2. / 16777216.) - 1.
    })
}

impl Example {
    fn new(keys: usize, batch: usize, heads: usize, kv_heads: usize, extent: usize) -> Self {
        let kv = keys * kv_heads * 128;
        let rows = batch * heads;
        let mut sink: Vec<_> = numbers(rows, 41).collect();
        for row in sink.chunks_exact_mut(heads) {
            row[0] = 100.;
            row[1] = -100.;
        }
        Self {
            heads,
            kv_heads,
            keys: numbers(kv, 7).map(f16::from_f32).collect(),
            vals: numbers(kv, 19).map(f16::from_f32).collect(),
            q: numbers(rows * 128, 23).collect(),
            r: numbers(rows * 16, 11).collect(),
            bias: numbers(extent * 16, 13).collect(),
            sink,
            gate: numbers(rows * 128, 29).collect(),
        }
    }

    fn attention(&self, start: usize, batch: usize, window: Option<usize>) -> Attention<'_> {
        let rows = batch * self.heads;
        let kv = (start + batch) * self.kv_heads * 128;
        Attention {
            dim: 128,
            heads: self.heads,
            kv_heads: self.kv_heads,
            rel: 16,
            start,
            window,
            log_alpha: 0.2,
            log_floor: 64.,
            bias: &self.bias,
            q: &self.q[..rows * 128],
            r: &self.r[..rows * 16],
            sink: &self.sink[..rows],
            k: crate::inkling::kv::View::Slice(&self.keys[..kv]),
            v: crate::inkling::kv::View::Slice(&self.vals[..kv]),
        }
    }

    fn check(
        &self,
        gpu: &VulkanBackend,
        cache: &mut InklingKv,
        layer: usize,
        start: usize,
        batch: usize,
        window: Option<usize>,
    ) {
        let a = self.attention(start, batch, window);
        let mut host = self.gate[..a.q.len()].to_vec();
        let mut device = host.clone();
        a.scalar(&mut host);
        // Use the serving layout for device uploads, including ring and page
        // boundaries, while retaining contiguous rows for the scalar oracle.
        let mut frame = a.vulkan_frame((0, layer));
        let stride = self.kv_heads * 128;
        let paged = |source: &[f16]| {
            let mut pages = crate::inkling::kv::Pages::default();
            let data = source[..(start + batch) * stride].iter().map(|v| v.to_f32()).collect::<Vec<_>>();
            pages.append(stride, &data).unwrap();
            pages
        };
        let (keys, vals) = (paged(&self.keys), paged(&self.vals));
        frame.k = crate::inkling::kv::View::Paged(&keys);
        frame.v = crate::inkling::kv::View::Paged(&vals);
        assert!(gpu.inkling_attention(cache, &frame, &mut device).unwrap());
        let max_error = error(&host, &device);
        assert!(
            max_error < 2e-5,
            "start={start} batch={batch} window={window:?} max_abs_error={max_error}"
        );
    }
}

fn error(a: &[f32], b: &[f32]) -> f32 {
    assert!(a.iter().chain(b).all(|x| x.is_finite()));
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f32::max)
}

#[test]
#[ignore = "requires Radeon 8060S RADV with TULEELK_INKLING_GLOBAL_EIGHT=1"]
fn global_prefill_partial_query_tiles_match_scalar() {
    assert_eq!(std::env::var("TULEELK_INKLING_GLOBAL_EIGHT").as_deref(), Ok("1"));
    let gpu = VulkanBackend::new().unwrap();
    let example = Example::new(4120, 15, 3, 1, 1025);
    for batch in [4, 7, 8, 9, 15] {
        let mut cache = InklingKv::new(8 << 20, 4120);
        example.check(&gpu, &mut cache, 0, 4097, batch, None);
    }
}

#[test]
#[ignore = "requires a hardware Vulkan subgroup adapter"]
fn inkling_vulkan_attention_matches_scalar_across_cache_lifecycles() {
    let gpu = VulkanBackend::new().unwrap();
    let mut e = Example::new(520, 128, 10, 2, 31);
    let mut cache = InklingKv::new(1 << 20, 520);
    // Partial query groups, boundary tiles, GQA ratios greater than four, an
    // unaligned causal/sliding edge, temperature scaling and the learned sink.
    for &(start, batch) in &[
        (0, 1),
        (1, 63),
        (64, 64),
        (128, 127),
        (255, 1),
        (256, 3),
        (300, 128),
    ] {
        e.check(&gpu, &mut cache, 1, start, batch, Some(65));
    }
    let ring_bytes = gpu.stats().unwrap().device_kv_bytes;
    assert!(ring_bytes > 0);
    assert_eq!(cache.capacity_bytes() as u64, ring_bytes);
    e.check(&gpu, &mut cache, 1, 428, 1, Some(65));
    let before = gpu.stats().unwrap();
    e.check(&gpu, &mut cache, 1, 429, 1, Some(65));
    let after = gpu.stats().unwrap();
    assert_eq!(ring_bytes, after.device_kv_bytes);
    let activation = (e.heads * (128 + 16 + 1 + 128) * 4 + 64) as u64;
    assert_eq!(
        after.activation_upload_bytes - before.activation_upload_bytes,
        activation + (e.kv_heads * 128 * 4) as u64,
        "one appended f16 K/V row"
    );

    let mut fork = cache.empty_for(260);
    assert_eq!(fork.capacity_bytes(), 0);
    e.vals[192 * e.kv_heads * 128..].fill(f16::from_f32(-0.7));
    e.check(&gpu, &mut fork, 1, 193, 7, Some(65));
    assert_eq!((fork.capacity_bytes() + cache.capacity_bytes()) as u64, gpu.stats().unwrap().device_kv_bytes);
    cache.rewind(0);
    assert_eq!(cache.capacity_bytes() as u64, ring_bytes);
    e.check(&gpu, &mut cache, 1, 128, 128, Some(65));
    e.check(&gpu, &mut cache, 1, 256, 2, Some(65));
    fork.release_mirror();
    assert_eq!(fork.capacity_bytes(), 0);
    assert_eq!(gpu.stats().unwrap().device_kv_bytes, ring_bytes);
    e.check(&gpu, &mut fork, 1, 200, 1, Some(65));
    drop(fork);
    drop(cache);
    assert_eq!(gpu.stats().unwrap().device_kv_bytes, 0);
    let mut global = InklingKv::new(1 << 20, 520);
    for &(start, batch) in &[(0, 11), (11, 128), (139, 1), (384, 127), (511, 1)] {
        e.check(&gpu, &mut global, 1, start, batch, None);
    }
    drop(global);
    let mut global = InklingKv::new(1 << 20, 520);
    e.check(&gpu, &mut global, 1, 0, 128, None);
    let before = gpu.stats().unwrap();
    e.check(&gpu, &mut global, 1, 128, 1, None);
    let after = gpu.stats().unwrap();
    assert!(after.device_kv_bytes > before.device_kv_bytes);
    assert_eq!(
        after.activation_upload_bytes - before.activation_upload_bytes,
        activation + (e.kv_heads * 128 * 4) as u64,
        "one new row while the mirror grows"
    );
    drop(global);

    // The two copies cannot coexist in this cap, but the new cache fits by itself.
    gpu.set_weight_budget(Some((1 << 20) + 192 * 1024)).unwrap();
    let mut global = InklingKv::new(1 << 20, 520);
    e.check(&gpu, &mut global, 1, 0, 128, None);
    e.check(&gpu, &mut global, 1, 128, 40, None);
    assert_eq!(gpu.stats().unwrap().device_kv_bytes, 192 * 1024);
    gpu.set_weight_budget(Some(1 << 20)).unwrap();
    let a = e.attention(511, 1, None);
    let mut gate = e.gate[..a.q.len()].to_vec();
    assert!(!gpu
        .inkling_attention(&mut global, &a.vulkan_frame((0, 1)), &mut gate)
        .unwrap());
    assert_eq!(gpu.stats().unwrap().device_kv_bytes, 0);
}

#[test]
#[ignore = "requires a hardware Vulkan subgroup adapter"]
fn wide_inkling_batches_retain_the_entire_sliding_range_or_fall_back() {
    let gpu = VulkanBackend::new().unwrap();
    let e = Example::new(1000, 512, 2, 1, 31);
    let mut cache = InklingKv::new(1 << 20, 1000);
    let window = Some(65);
    e.check(&gpu, &mut cache, 1, 0, 128, window);
    e.check(&gpu, &mut cache, 1, 128, 257, window);
    e.check(&gpu, &mut cache, 1, 385, 512, window);
    let row_bytes = 128 * 4; // one F16 key and value per feature
    assert_eq!(gpu.stats().unwrap().device_kv_bytes, (65 + 512 - 1) * row_bytes);
    drop(cache);

    gpu.set_weight_budget(Some((1 << 20) + 256 * row_bytes)).unwrap();
    let mut limited = InklingKv::new(1 << 20, 1000);
    let a = e.attention(385, 512, window);
    let mut gate = e.gate.clone();
    assert!(!gpu.inkling_attention(&mut limited, &a.vulkan_frame((0, 1)), &mut gate).unwrap());
    assert_eq!(gpu.stats().unwrap().device_kv_bytes, 0);
    assert_eq!(gate, e.gate);
}

#[test]
#[ignore = "times native Vulkan and tiled CPU attention on real hardware"]
fn inkling_vulkan_attention_timing() {
    let gpu = VulkanBackend::new().unwrap();
    let e = Example::new(13600, 128, 24, 8, 1024);
    println!(
        "keys,batch,window,cpu_median_ms,gpu_median_ms,max_abs_error,device_kv_bytes,cold_gpu_ms"
    );
    for &keys in &[64, 128, 512, 2048, 13600] {
        for &batch in &[1, 16, 128] {
            if batch > keys {
                continue;
            }
            for window in [Some(1024), None] {
                let a = e.attention(keys - batch, batch, window);
                let initial = &e.gate[..a.q.len()];
                let mut host = initial.to_vec();
                let mut device = host.clone();
                let mut cache = InklingKv::new(0, keys);
                let start = Instant::now();
                assert!(gpu
                    .inkling_attention(&mut cache, &a.vulkan_frame((0, 0)), &mut device)
                    .unwrap());
                let cold_ms = start.elapsed().as_secs_f64() * 1000.;
                a.tiled(&mut host);
                let max_error = error(&host, &device);
                assert!(
                    max_error < 2e-5,
                    "keys={keys} batch={batch} max error={max_error}"
                );
                let mut samples = [Vec::new(), Vec::new()];
                for iter in 0..5 {
                    for idx in [iter % 2, 1 - iter % 2] {
                        let out = if idx == 0 { &mut host } else { &mut device };
                        out.copy_from_slice(initial);
                        let start = Instant::now();
                        if idx == 0 {
                            a.tiled(out);
                        } else {
                            assert!(gpu
                                .inkling_attention(&mut cache, &a.vulkan_frame((0, 0)), out)
                                .unwrap());
                        }
                        samples[idx].push(start.elapsed().as_secs_f64() * 1000.);
                    }
                }
                let [cpu, device] = samples.map(|mut sample| {
                    sample.sort_by(f64::total_cmp);
                    sample[sample.len() / 2]
                });
                println!(
                    "{keys},{batch},{},{cpu:.4},{device:.4},{max_error:.8},{},{cold_ms:.4}",
                    window.unwrap_or(0),
                    gpu.stats().unwrap().device_kv_bytes
                );
            }
        }
    }
}
#[test]
#[ignore = "requires a hardware Vulkan subgroup adapter"]
fn inkling_vulkan_attention_projects_in_one_readback_with_identical_values() {
    use crate::gpu::MatrixDescriptor;
    let gpu = VulkanBackend::new().unwrap();
    let e = Example::new(800, 128, 6, 2, 71);
    let matrix = MatrixDescriptor {
        offset: 0,
        kind: 0,
        width: 6 * 128,
        height: 23,
    };
    let bytes = std::sync::Arc::new(
        numbers(matrix.width * matrix.height, 37)
            .flat_map(|n| (n * 0.015625).to_le_bytes())
            .collect::<Vec<_>>(),
    );
    gpu.upload(matrix, &bytes).unwrap();
    let mut cache = InklingKv::new(0, 800);
    for (start, batch, window) in [
        (0, 1, None),
        (151, 1, Some(65)),
        (389, 7, None),
        (513, 128, None),
    ] {
        let a = e.attention(start, batch, window);
        let frame = a.vulkan_frame((0, 0));
        let initial = &e.gate[..a.q.len()];
        let mut gate = initial.to_vec();
        let mut expected = vec![0.; batch * matrix.height];
        let mut actual = expected.clone();
        assert!(gpu
            .inkling_attention(&mut cache, &frame, &mut gate)
            .unwrap());
        gpu.multiply(matrix, &bytes, &gate, batch, &mut expected)
            .unwrap();
        gate.copy_from_slice(initial);
        let before = gpu.stats().unwrap();
        assert!(gpu
            .inkling_attention_projected(&mut cache, &frame, &mut gate, matrix, &bytes, &mut actual)
            .unwrap());
        let after = gpu.stats().unwrap();
        assert_eq!(actual, expected);
        assert_eq!(after.readbacks - before.readbacks, 1);
        assert_eq!(
            after.activation_readback_bytes - before.activation_readback_bytes,
            (actual.len() * 4) as u64
        );
    }
}

#[test]
#[ignore = "times real checkpoint attention output projection on hardware"]
fn inkling_vulkan_attention_projected_timing() {
    let path = std::env::var_os("TULEELK_INKLING_BENCH_MODEL")
        .expect("set the public Inkling-2-Mini GGUF path");
    let model = crate::inkling::Model::load(std::path::Path::new(&path)).unwrap();
    let matrix = model.layers[0].o.descriptor();
    let gpu = VulkanBackend::new().unwrap();
    gpu.upload(matrix, &model.weights).unwrap();
    let e = Example::new(13600, 128, 24, 8, 1024);
    println!("adapter={:?} output_projection={matrix:?}", gpu.info());
    println!("keys,batch,window,cpu_plus_projection_ms,gpu_separate_ms,gpu_fused_ms,projected_max_abs_error");
    for (keys, batch, window) in [
        (64, 1, None),
        (128, 1, None),
        (256, 1, None),
        (512, 1, None),
        (64, 16, None),
        (128, 16, None),
        (256, 16, None),
        (128, 128, None),
        (2048, 1, Some(1024)),
        (2048, 1, None),
        (2048, 128, Some(1024)),
        (2048, 128, None),
        (13600, 1, Some(1024)),
        (13600, 1, None),
        (13600, 16, Some(1024)),
        (13600, 128, Some(1024)),
        (13600, 128, None),
    ] {
        let a = e.attention(keys - batch, batch, window);
        let frame = a.vulkan_frame((u64::MAX, 0));
        let initial = &e.gate[..a.q.len()];
        let mut cache = InklingKv::new(0, keys);
        let mut outputs: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0.; batch * matrix.height]);
        let mut gate = initial.to_vec();
        let mut samples: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::new());
        for rep in 0..6 {
            for method in [rep % 3, (rep + 1) % 3, (rep + 2) % 3] {
                gate.copy_from_slice(initial);
                let start = Instant::now();
                let out = &mut outputs[method];
                match method {
                    0 => {
                        a.tiled(&mut gate);
                        gpu.multiply(matrix, &model.weights, &gate, batch, out)
                            .unwrap();
                    }
                    1 => {
                        assert!(gpu
                            .inkling_attention(&mut cache, &frame, &mut gate)
                            .unwrap());
                        gpu.multiply(matrix, &model.weights, &gate, batch, out)
                            .unwrap();
                    }
                    _ => assert!(gpu
                        .inkling_attention_projected(
                            &mut cache,
                            &frame,
                            &mut gate,
                            matrix,
                            &model.weights,
                            out
                        )
                        .unwrap()),
                }
                if rep > 0 {
                    samples[method].push(start.elapsed().as_secs_f64() * 1000.);
                }
            }
        }
        assert_eq!(outputs[1], outputs[2]);
        let diff = error(&outputs[0], &outputs[2]);
        assert!(
            diff < 2e-5,
            "{keys} keys {batch} rows projected error={diff}"
        );
        let [cpu, split, fused] = samples.map(|mut x| {
            x.sort_by(f64::total_cmp);
            x[x.len() / 2]
        });
        println!(
            "{keys},{batch},{},{cpu:.4},{split:.4},{fused:.4},{diff:.8}",
            window.unwrap_or(0)
        );
    }
    // Also check the published learned relative tables and temperature above and below
    // the global log floor. Each policy uses its own checkpoint output projection.
    for local in [true, false] {
        let i = model.config.local.iter().position(|&v| v == local).unwrap();
        let layer = &model.layers[i];
        let matrix = layer.o.descriptor();
        let mut cache = InklingKv::new(0, 13600);
        for (start, batch) in [(127, 7), (13599, 1)] {
            let mut a = e.attention(start, batch, local.then_some(model.config.sw));
            a.bias = &layer.rel_bias;
            a.log_alpha = model.config.log_alpha;
            a.log_floor = model.config.log_floor;
            let frame = a.vulkan_frame((model.id, i));
            let mut gate = e.gate[..a.q.len()].to_vec();
            let mut reference = vec![0.; batch * matrix.height];
            a.scalar(&mut gate);
            gpu.multiply(matrix, &model.weights, &gate, batch, &mut reference)
                .unwrap();
            gate.copy_from_slice(&e.gate[..a.q.len()]);
            let mut result = Vec::new();
            assert!(gpu
                .inkling_attention_projected(
                    &mut cache,
                    &frame,
                    &mut gate,
                    matrix,
                    &model.weights,
                    &mut result
                )
                .unwrap());
            let diff = error(&reference, &result);
            println!("published_layer={i} local={local} start={start} batch={batch} log_floor={} log_alpha={} projected_max_abs_error={diff:.8}", a.log_floor, a.log_alpha);
            assert!(diff < 2e-5);
        }
    }
}

#[test]
#[ignore = "times demand growth of native Vulkan KV on hardware"]
fn inkling_vulkan_attention_growth_timing() {
    let gpu = VulkanBackend::new().unwrap();
    let e = Example::new(13601, 1, 24, 8, 1024);
    println!(
        "previous_keys,median_growth_ms,host_kv_upload_bytes,final_device_kv_bytes,max_abs_error"
    );
    for keys in [1024, 8192, 13600] {
        let prior = e.attention(keys - 1, 1, None);
        let prior = prior.vulkan_frame((0, 0));
        let next = e.attention(keys, 1, None);
        let frame = next.vulkan_frame((0, 0));
        let mut expected = e.gate.clone();
        next.tiled(&mut expected);
        let mut times = Vec::new();
        let mut uploaded = 0;
        let mut allocated = 0;
        let mut max_error = 0.;
        for _ in 0..7 {
            let mut values = e.gate.clone();
            let mut cache = InklingKv::new(0, 2 * keys);
            assert!(gpu
                .inkling_attention(&mut cache, &prior, &mut values)
                .unwrap());
            let before = gpu.stats().unwrap();
            values.copy_from_slice(&e.gate);
            let now = Instant::now();
            assert!(gpu
                .inkling_attention(&mut cache, &frame, &mut values)
                .unwrap());
            times.push(now.elapsed().as_secs_f64() * 1000.);
            let after = gpu.stats().unwrap();
            let activations = ((2 * e.gate.len() + e.r.len() + e.sink.len()) * 4 + 64) as u64;
            uploaded = after.activation_upload_bytes - before.activation_upload_bytes - activations;
            allocated = after.device_kv_bytes;
            max_error = error(&expected, &values);
            assert!(max_error < 2e-5);
        }
        times.sort_by(f64::total_cmp);
        println!(
            "{keys},{:.4},{uploaded},{allocated},{max_error:.8}",
            times[times.len() / 2]
        );
    }
}

#[test]
#[ignore = "requires a Vulkan compute device with subgroups"]
fn resident_query_projections_match_host_clipping_on_padded_planes() {
    use crate::gpu::{InklingQueryProjections, MatrixDescriptor};
    use std::sync::Arc;

    // Three heads leave the sink/gate boundary unaligned on single-token steps.
    let heads = 3;
    let width = 32;
    let mut storage = Vec::new();
    let [q, r, sink, gate, out] = [
        (width, heads * 128),
        (width, heads * 16),
        (width, heads),
        (width, heads * 128),
        (heads * 128, width),
    ]
    .map(|(width, height)| {
        let matrix = MatrixDescriptor {
            offset: storage.len(),
            kind: 0,
            width,
            height,
        };
        storage.extend(
            numbers(width * height, 41 + height as u32).flat_map(|n| (0.125 * n).to_le_bytes()),
        );
        matrix
    });
    let weights = Arc::new(storage);
    let gpu = VulkanBackend::new().unwrap();
    for matrix in [q, r, sink, gate, out] {
        gpu.upload(matrix, &weights).unwrap();
    }
    let example = Example::new(160, 7, heads, 1, 31);
    let mut cache = InklingKv::new(0, 160);
    let qgain: Vec<_> = numbers(q.height, 15).collect();
    let rgain: Vec<_> = numbers(r.height, 22).collect();
    for (start, batch) in [(123, 7), (130, 1)] {
        let x: Vec<_> = numbers(width * batch, 111).collect();
        let matrices = [q, r, sink, gate];
        let mut planes = matrices.map(|m| vec![0.0; m.height * batch]);
        gpu.multiply_groups(
            &matrices.map(|m| (m, x.as_slice())),
            &weights,
            &mut planes.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>(),
        )
        .unwrap();
        let [mut qr, mut rr, sr, mut gr] = planes;
        super::super::clip(&mut qr, 128, Some(&qgain), 1.0);
        super::super::clip(&mut rr, 16, Some(&rgain), 0.5);
        let attention = example.attention(start, batch, Some(65));
        let mut frame = attention.vulkan_frame((77, 0));
        frame.q = &qr;
        frame.r = &rr;
        frame.sink = &sr;
        let mut expected = Vec::new();
        assert!(
            gpu.inkling_attention_projected(
                &mut cache,
                &frame,
                &mut gr,
                out,
                &weights,
                &mut expected
            )
            .unwrap()
        );

        let query = InklingQueryProjections {
            matrices,
            source: &x,
            batch,
            query_gain: &qgain,
            relative_gain: &rgain,
            limits: [1., 0.5],
        };
        let mut actual = Vec::new();
        let before = gpu.stats().unwrap();
        assert!(
            gpu.inkling_attention_resident(&mut cache, &frame, &query, out, &weights, &mut actual)
                .unwrap()
        );
        let after = gpu.stats().unwrap();
        assert_eq!(
            after.inkling_resident_attention_steps - before.inkling_resident_attention_steps,
            1
        );
        assert_eq!(
            after.activation_readback_bytes - before.activation_readback_bytes,
            actual.len() as u64 * 4
        );
        assert!(error(&expected, &actual) < 2e-5);
    }
}

#[test]
#[ignore = "requires a hardware Vulkan subgroup adapter"]
fn inkling_sliding_decode_matches_scalar_across_ring_boundaries() {
    let gpu = VulkanBackend::new().unwrap();
    let window = Some(1024);
    for (layer, extent) in [(0, 65), (1, 1025)] {
        let mut e = Example::new(2306, 4, 24, 8, extent);
        let mut cache = InklingKv::new(0, 2306);
        // Grow from a partial window to exactly 16 tiles. This leaves a
        // 1151-slot ring, so the 64-key tile containing the wrap is unaligned.
        for (start, batch) in [
            (1022, 1), (1023, 1), (1024, 1),
            (1149, 1), (1150, 1), (1151, 1), (1152, 1),
            (1212, 1), (1213, 1), (1214, 1),
            (2299, 1), (2300, 1), (2301, 2),
        ] {
            e.check(&gpu, &mut cache, layer, start, batch, window);
        }
        // A partly overwritten prefix requires uploads on the two sides of
        // the surviving ring interval. Give the new suffix distinct KV data.
        cache.rewind(2048);
        e.vals[2048 * e.kv_heads * 128..].fill(f16::from_f32(-0.7));
        let before = gpu.stats().unwrap().activation_upload_bytes;
        e.check(&gpu, &mut cache, layer, 2048, 1, window);
        let uploaded = gpu.stats().unwrap().activation_upload_bytes - before;
        assert!(uploaded < (1024 * e.kv_heads * 128 * 4) as u64);
        cache.rewind(1303);
        e.check(&gpu, &mut cache, layer, 1303, 4, window);
        e.check(&gpu, &mut cache, layer, 1307, 1, window);
    }
}

#[test]
#[ignore = "requires a hardware Vulkan subgroup adapter"]
fn decode_shard_reductions_match_scalar_at_subgroup_boundaries() {
    let gpu = VulkanBackend::new().unwrap();
    let tokens = 8193;
    let e = Example::new(tokens, 1, 6, 2, 37);
    let mut cache = InklingKv::new(1 << 20, tokens);
    // Exercise the sixteen-shard specialization, partial and whole subgroups,
    // the 128-shard limit, and the transition to two 64-key tiles per shard.
    for keys in [960, 961, 1024, 1025, 2048, 2049, 4096, 4097, 8192, 8193] {
        e.check(&gpu, &mut cache, 0, keys - 1, 1, None);
    }
    let mut sliding = InklingKv::new(1 << 20, tokens);
    for start in [1023, 1024, 8192] {
        e.check(&gpu, &mut sliding, 1, start, 1, Some(1024));
    }
}

#[test]
#[ignore = "requires a hardware Vulkan subgroup adapter"]
fn deferred_prompt_attention_retains_projection_and_compact_checkpoints() {
    use crate::gpu::{
        InklingDeviceKvInput, InklingDeviceKvOutput, InklingQueryProjections, MatrixDescriptor,
    };
    use std::{collections::VecDeque, sync::Arc};

    let (batch, heads, width) = (8, 2, 32);
    let mut storage = Vec::new();
    let [q, r, sink, gate, k, v, dk, dv, out] = [
        (width, heads * 128),
        (width, heads * 16),
        (width, heads),
        (width, heads * 128),
        (width, 128),
        (width, 128),
        (width, 2),
        (width, 2),
        (heads * 128, width),
    ]
    .map(|(width, height)| {
        let offset = storage.len();
        storage.extend(
            numbers(width * height, offset as u32 + 5).flat_map(|x| (0.125 * x).to_le_bytes()),
        );
        MatrixDescriptor {
            offset,
            kind: 0,
            width,
            height,
        }
    });
    let weights = Arc::new(storage);
    let gpu = VulkanBackend::new().unwrap();
    for matrix in [q, r, sink, gate, k, v, dk, dv, out] {
        gpu.upload(matrix, &weights).unwrap();
    }
    let example = Example::new(batch, batch, heads, 1, 31);
    let attention = example.attention(0, batch, None);
    let mut frame = attention.vulkan_frame((94, 0));
    frame.k = crate::inkling::kv::View::Slice(&[]);
    frame.v = crate::inkling::kv::View::Slice(&[]);
    let gain_q = vec![1.; q.height];
    let gain_r = vec![1.; r.height];
    let taps: Vec<_> = numbers(2 * 128, 31).collect();
    let history = VecDeque::new();
    let tail_ranges = [1..3, 7..8];
    let sources: [Vec<f32>; 3] = [111, 222, 333].map(|seed| numbers(width * batch, seed).collect());
    let mut requests = Vec::new();
    for (i, x) in sources[..2].iter().enumerate() {
        let query = InklingQueryProjections {
            matrices: [q, r, sink, gate],
            source: x,
            batch,
            query_gain: &gain_q,
            relative_gain: &gain_r,
            limits: [1., 0.5],
        };
        let kv = InklingDeviceKvInput {
            matrices: [k, v],
            dynamic: (i == 1).then_some([dk, dv]),
            sources: [&sources[(i + 1) % 3], &sources[(i + 2) % 3]],
            weights: [&taps, &taps],
            history: [&history, &history],
            limit: 1.,
            epsilon: 1e-5,
            tails: &tail_ranges,
        };
        let mut expected_raw = Vec::new();
        let mut expected_host = InklingDeviceKvOutput::default();
        assert!(
            gpu.inkling_attention_full(
                &mut InklingKv::new(0, batch),
                &frame,
                &query,
                &kv,
                out,
                &weights,
                &mut expected_raw,
                &mut expected_host,
                None
            )
            .unwrap()
        );
        let mut feedback_raw = Vec::new();
        let mut feedback_host = InklingDeviceKvOutput::default();
        let before = gpu.stats().unwrap();
        assert!(gpu.test_feedback_attention(
            &mut InklingKv::new(0, batch), &frame, &query, &kv, out, &weights,
            &mut feedback_raw, &mut feedback_host,
        ).unwrap());
        let observed = gpu.stats().unwrap();
        assert_eq!(feedback_raw, expected_raw);
        assert_eq!(feedback_host.packed, expected_host.packed);
        assert_eq!(feedback_host.raw_tails, expected_host.raw_tails);
        let device_upload = observed.activation_upload_bytes - before.activation_upload_bytes;
        let before = gpu.stats().unwrap();
        let pending = gpu
            .inkling_attention_prefill_deferred(
                &mut InklingKv::new(0, batch),
                &frame,
                &query,
                &kv,
                out,
                &weights,
            )
            .unwrap()
            .unwrap();
        let after = gpu.stats().unwrap();
        assert_eq!(before.readbacks, after.readbacks);
        assert_eq!(after.activation_upload_bytes - before.activation_upload_bytes - device_upload,
                   (3 * batch * width * 4) as u64);
        let checkpoint_bytes = 3 * width * 4 + 2 * batch * 128 * 2 + 2 * 3 * 128 * 4;
        assert_eq!(
            after.activation_readback_bytes - before.activation_readback_bytes,
            checkpoint_bytes as u64
        );
        requests.push((pending, expected_raw, expected_host));
    }
    assert_ne!(requests[0].1, requests[1].1);
    // Finish only after the second request has reused the normal attention workspace.
    for (i, (pending, expected, expected_host)) in requests.into_iter().enumerate() {
        let mut host = InklingDeviceKvOutput::default();
        let mut raw = Vec::new();
        let before = gpu.stats().unwrap();
        if i == 1 {
            let joined = pending.test_joined_consumer(&gpu).unwrap();
            assert_eq!(joined, crate::inkling::prompt_scheduling_stage("TULEELK_INKLING_PROMPT_BRIDGE_JOIN_MAP"));
        }
        let tails = pending
            .finish(&gpu, &mut host, (i == 0).then_some(&mut raw))
            .unwrap();
        assert_eq!(
            gpu.stats().unwrap().readbacks - before.readbacks,
            if i == 0 { 2 } else { 1 }
        );
        if i == 0 {
            assert_eq!(raw, expected);
        }
        assert_eq!(
            tails,
            [&expected[width..3 * width], &expected[7 * width..8 * width]].concat()
        );
        assert_eq!(host.raw_tails, expected_host.raw_tails);
        assert_eq!(host.packed, expected_host.packed);
    }
}
