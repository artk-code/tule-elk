use super::*;

const EMB: usize = 32;
const HIDDEN: usize = 32;
const USED: usize = 3;
const COUNT: usize = 17;
const BETA: [f32; 2] = [2.5, 7.];

fn banks(kind: u32) -> (Arc<Vec<u8>>, Vec<[MatrixDescriptor; 2]>) {
    test_banks(kind, COUNT)
}

fn test_banks(kind: u32, count: usize) -> (Arc<Vec<u8>>, Vec<[MatrixDescriptor; 2]>) {
    sized_banks(kind, count, EMB, HIDDEN)
}

fn sized_banks(
    kind: u32,
    count: usize,
    width: usize,
    hidden: usize,
) -> (Arc<Vec<u8>>, Vec<[MatrixDescriptor; 2]>) {
    let mut bytes = Vec::new();
    let mut matrix = |expert, width, height| {
        let descriptor = MatrixDescriptor {
            offset: bytes.len(),
            kind,
            width,
            height,
        };
        for row in 0..height {
            if kind == 0 {
                for col in 0..width {
                    let v = ((expert * 11 + row * 13 + col * 7 + row * col) % 67) as f32;
                    bytes.extend_from_slice(&((v - 33.) / 72.).to_le_bytes());
                }
            } else {
                for block in 0..width / 32 {
                    bytes.extend_from_slice(&half::f16::from_f32(0.003).to_le_bytes());
                    for col in 0..if kind == 8 { 32 } else { 16 } {
                        bytes.push(((expert * 11 + row * 93 + (col + block) * 27) % 256) as u8);
                    }
                }
            }
        }
        descriptor
    };
    let banks = (0..count)
        .map(|e| [matrix(e, width, 2 * hidden), matrix(e, hidden, width)])
        .collect();
    (Arc::new(bytes), banks)
}

fn routing(tokens: usize) -> Vec<Vec<(usize, usize, f32)>> {
    let mut routes = vec![vec![]; COUNT];
    for token in 0..tokens {
        for (rank, (shift, weight)) in [(9, 0.6), (1, 0.3), (5, 0.1)].into_iter().enumerate() {
            routes[(token * 5 + shift) % COUNT].push((token, rank, weight));
        }
    }
    routes
}

#[test]
fn routed_plan_maps_every_token_rank_across_multiple_bank_bindings() {
    let (_, matrices) = banks(20);
    let routes = routing(20);
    let experts: Vec<_> = matrices
        .into_iter()
        .zip(routes.iter().map(Vec::as_slice))
        .collect();
    let plan = Plan::new(&experts, USED, BETA, 20, 256, 65535, 1 << 20, 0)
        .unwrap()
        .unwrap();
    assert_eq!(plan.chunks.len(), 2);
    assert_eq!(plan.chunks[1].banks, 16..17);
    assert_eq!(plan.chunks[1].offset % 256, 0);
    for chunk in plan.chunks {
        let start = chunk.offset as usize + HEADER_WORDS * 4;
        let end = (chunk.offset + chunk.size) as usize;
        let entries = plan.metadata[start..end].chunks_exact(16).map(|entry| {
            let words: [u32; 4] = std::array::from_fn(|i| {
                u32::from_le_bytes(entry[i * 4..(i + 1) * 4].try_into().unwrap())
            });
            (
                words[0] as usize + chunk.banks.start,
                words[1] as usize,
                words[2] as usize,
                f32::from_bits(words[3]),
            )
        });
        for (bank, token, slot, weight) in entries {
            assert!(experts[bank].1.contains(&(token, slot % USED, weight)));
            assert_eq!(slot / USED, token);
        }
    }
}

#[test]
fn quantized_tiles_pad_only_the_tail_of_each_expert() {
    let (_, matrices) = banks(20);
    let routes = routing(64);
    let experts: Vec<_> = matrices
        .into_iter()
        .zip(routes.iter().map(Vec::as_slice))
        .collect();
    for tile_rows in [8, 16] {
        let plan = Plan::new(&experts, USED, BETA, 64, 256, 65535, 1 << 20, tile_rows)
            .unwrap()
            .unwrap();
        let mut seen = vec![false; 64 * USED];
        let mut padding = 0;
        for chunk in plan.chunks {
            assert!(chunk.tiled);
            let start = chunk.offset as usize + HEADER_WORDS * 4;
            let end = (chunk.offset + chunk.size) as usize;
            assert_eq!(end - start, chunk.rows as usize * tile_rows * 16);
            for tile in plan.metadata[start..end].chunks_exact(tile_rows * 16) {
                let mut tail = false;
                for entry in tile.chunks_exact(16) {
                    let field =
                        |i: usize| u32::from_le_bytes(entry[i * 4..i * 4 + 4].try_into().unwrap());
                    assert_eq!(&entry[..4], &tile[..4]);
                    if field(1) == u32::MAX {
                        tail = true;
                        padding += 1;
                    } else {
                        assert!(!tail);
                        let slot = field(2) as usize;
                        assert_eq!(slot / USED, field(1) as usize);
                        assert!(!std::mem::replace(&mut seen[slot], true));
                    }
                }
            }
        }
        assert!(padding > 0 && seen.iter().all(|&row| row));
    }
}

#[test]
#[ignore = "requires a Vulkan compute device supporting expert buffer arrays"]
fn fused_situ_matches_cpu_on_quantized_and_float_decode_and_batched_routes() {
    for kind in [0, 20] {
        let (source, matrices) = banks(kind);
        let device = VulkanBackend::new().unwrap();
        // This oracle exercises the FP32 fused path at its existing CPU tolerance.
        device.lock().unwrap().inkling_iq4_matrix = false;
        for tokens in [1, 20, 64] {
            let routes = routing(tokens);
            let experts: Vec<_> = matrices
                .iter()
                .copied()
                .zip(routes.iter().map(Vec::as_slice))
                .filter(|(_, r)| !r.is_empty())
                .collect();
            let input: Vec<_> = (0..tokens * EMB)
                .map(|i| (((i * 31 + i / EMB) % 41) as f32 - 20.) / 9.)
                .collect();
            let mut expected_rows = vec![0.; tokens * USED * EMB];
            let multiply = |m: MatrixDescriptor, x: &[f32], y: &mut [f32]| {
                let size = m.encoded_row_bytes().unwrap() * m.height;
                crate::quant::matvec(
                    m.kind,
                    &source[m.offset..m.offset + size],
                    m.width,
                    m.height,
                    x,
                    y,
                )
                .unwrap();
            };
            for &([up, down], entries) in &experts {
                for &(token, rank, weight) in entries {
                    let mut joined = vec![0.; 2 * HIDDEN];
                    multiply(up, &input[token * EMB..(token + 1) * EMB], &mut joined);
                    let vals: Vec<_> = joined[..HIDDEN]
                        .iter()
                        .zip(&joined[HIDDEN..])
                        .map(|(&g, &u)| {
                            (BETA[0] * (g / BETA[0]).tanh() * (1. / (1. + (-g).exp())))
                                * (BETA[1] * (u / BETA[1]).tanh())
                        })
                        .collect();
                    let pos = (token * USED + rank) * EMB;
                    let row = &mut expected_rows[pos..pos + EMB];
                    multiply(down, &vals, row);
                    for value in row {
                        *value *= weight;
                    }
                }
            }
            let mut result = vec![f32::NAN; input.len()];
            let start = device.stats().unwrap();
            assert!(device
                .try_inkling_situ(&experts, USED, BETA, &source, &input, &mut result)
                .unwrap());
            for (i, value) in result.iter().enumerate() {
                let expected: f32 = (0..USED)
                    .map(|r| expected_rows[(i / EMB * USED + r) * EMB + i % EMB])
                    .sum();
                assert!(
                    (value - expected).abs() < 2e-5 + 2e-5 * expected.abs(),
                    "kind {kind}, tokens {tokens}, value {i}: {value} != {expected}"
                );
            }
            let end = device.stats().unwrap();
            assert_eq!(end.readbacks - start.readbacks, 1);
            assert_eq!(
                end.dispatches - start.dispatches,
                (2 * experts.len().div_ceil(BANKS) + 1) as u64
            );
            assert_eq!(
                end.activation_readback_bytes - start.activation_readback_bytes,
                (input.len() * 4) as u64
            );
            device.set_weight_budget(Some(4096)).unwrap();
            result.fill(555.);
            assert!(!device
                .try_inkling_situ(&experts, USED, BETA, &source, &input, &mut result)
                .unwrap());
            assert!(result.iter().all(|&v| v == 555.));
            device.set_weight_budget(None).unwrap();
        }
    }
}

#[test]
#[ignore = "requires a Vulkan adapter supporting 128 resident expert bindings"]
fn resident_router_ties_select_lowest_ids_and_keep_expert_logits_on_device() {
    for kind in [8, 20] {
        check_resident_router(kind, EMB, HIDDEN);
    }
    if crate::inkling::deterministic_router() {
        // Exercise the resident path on a complete ordered projection tile.
        for kind in [8, 20] {
            check_resident_router(kind, 256, 192);
        }
    }
    // Aligned multi-block rows exercise paired IQ4 loads in both projections.
    check_resident_router(20, 320, 192);
}

fn check_resident_router(kind: u32, width: usize, hidden: usize) {
    let (source, matrices) = sized_banks(kind, 128, width, hidden);
    let mut bytes = Arc::try_unwrap(source).unwrap();
    let router = MatrixDescriptor {
        offset: bytes.len(),
        width,
        height: 128,
        kind: 0,
    };
    bytes.resize(bytes.len() + width * 128 * 4, 0);
    let ranked_router = MatrixDescriptor {
        offset: bytes.len(),
        ..router
    };
    for id in 0..128 {
        bytes.extend_from_slice(&(id as f32 / 64.).to_le_bytes());
        bytes.resize(bytes.len() + (width - 1) * 4, 0);
    }
    let source = Arc::new(bytes);
    let device = VulkanBackend::new().unwrap();
    device.upload(router, &source).unwrap();
    device.upload(ranked_router, &source).unwrap();
    for &m in matrices.iter().flatten() {
        device.upload(m, &source).unwrap();
    }
    let input: Vec<_> = (0..width).map(|i| ((i % 32) as f32 - 15.) / 9.).collect();
    // Eight ties straddle multiple descriptor chunks, one more tie is dropped.
    let mut bias = [0.; 128];
    let ids = [1, 17, 35, 65, 66, 80, 100, 112, 127];
    for &id in &ids {
        bias[id] = 1.;
    }
    let routes: Vec<_> = (0..8).map(|rank| vec![(0, rank, 0.125)]).collect();
    let jobs: Vec<_> = ids
        .iter()
        .zip(&routes)
        .map(|(&id, r)| (matrices[id], r.as_slice()))
        .collect();
    let mut expected = vec![0.; width];
    assert!(device
        .try_inkling_situ(&jobs, 8, BETA, &source, &input, &mut expected)
        .unwrap());
    let before = device.stats().unwrap();
    let mut got = vec![0.; width];
    let resident = device
        .try_inkling_resident(router, &matrices, &bias, BETA, 1., &input, None, &mut got)
        .unwrap();
    if crate::inkling::deterministic_router() && width % 128 != 0 {
        // Unsupported ordered tiles leave the destination untouched for host fallback.
        assert!(!resident);
        assert!(got.iter().all(|&value| value == 0.));
        return;
    }
    assert!(resident);
    if kind == 20 && resident::packed_iq4_enabled() {
        for (actual, reference) in got.iter().zip(&expected) {
            assert!((actual - reference).abs() <= 2e-5 * (1. + reference.abs()));
        }
    } else {
        assert_eq!(got, expected);
    }
    let after = device.stats().unwrap();
    assert_eq!(after.uploads, before.uploads);
    assert_eq!(after.readbacks - before.readbacks, 1);

    // With a nonuniform gate, biases select the IDs, while the unbiased
    // probabilities determine their normalized weights.
    let probs: Vec<_> = ids[..8]
        .iter()
        .map(|&id| 1. / (1. + (-(id as f32 / 64.) * input[0]).exp()))
        .collect();
    let mass: f32 = probs.iter().sum();
    let routes: Vec<_> = probs
        .iter()
        .enumerate()
        .map(|(rank, prob)| vec![(0, rank, prob / mass * 1.5)])
        .collect();
    let jobs: Vec<_> = ids
        .iter()
        .zip(&routes)
        .map(|(&id, r)| (matrices[id], r.as_slice()))
        .collect();
    assert!(device
        .try_inkling_situ(&jobs, 8, BETA, &source, &input, &mut expected)
        .unwrap());
    assert!(device
        .try_inkling_resident(
            ranked_router,
            &matrices,
            &bias,
            BETA,
            1.5,
            &input,
            None,
            &mut got
        )
        .unwrap());
    for (actual, reference) in got.iter().zip(expected) {
        assert!((actual - reference).abs() <= 2e-5 * (1. + reference.abs()));
    }
    device.set_weight_budget(Some(4096)).unwrap();
    got.fill(555.);
    assert!(!device
        .try_inkling_resident(router, &matrices, &bias, BETA, 1., &input, None, &mut got)
        .unwrap());
    assert!(got.iter().all(|&v| v == 555.));
}

#[test]
#[ignore = "needs 128 resident expert planes on hardware Vulkan"]
fn resident_prompt_compaction_matches_host_routes_and_rank_order() {
    for kind in [8, 20] {
        let (source, banks) = test_banks(kind, 128);
        let mut bytes = Arc::try_unwrap(source).unwrap();
        let router = MatrixDescriptor {
            offset: bytes.len(),
            width: EMB,
            height: 128,
            kind: 0,
        };
        for expert in 0..128 {
            bytes.extend_from_slice(&((expert as f32 - 64.) / 32.).to_le_bytes());
            bytes.resize(bytes.len() + 4 * (EMB - 1), 0);
        }
        let source = Arc::new(bytes);
        let gpu = VulkanBackend::new().unwrap();
        gpu.upload(router, &source).unwrap();
        for &m in banks.iter().flatten() {
            gpu.upload(m, &source).unwrap();
        }
        let bias: Vec<f32> = (0..128)
            .map(|id| if id % 7 == 0 { 0.08 } else { 0. })
            .collect();
        for n in [2, 17, 128, 257] {
            let input: Vec<_> = (0..n * EMB)
                .map(|i| ((i * 3) % 83) as f32 / 40. - 1.)
                .collect();
            let mut groups = vec![Vec::new(); 128];
            for (token, row) in input.chunks_exact(EMB).enumerate() {
                let probabilities: Vec<_> = (0..128)
                    .map(|id| 1. / (1. + (-row[0] * ((id as f32 - 64.) / 32.)).exp()))
                    .collect();
                let mut ids: Vec<_> = (0..128).collect();
                ids.sort_by(|&a, &b| {
                    (probabilities[b] + bias[b])
                        .total_cmp(&(probabilities[a] + bias[a]))
                        .then(a.cmp(&b))
                });
                let mass: f32 = ids[..8].iter().map(|&id| probabilities[id]).sum();
                for (rank, &id) in ids[..8].iter().enumerate() {
                    groups[id].push((token, rank, probabilities[id] / (mass + 1e-20) * 1.25));
                }
            }
            let jobs: Vec<_> = groups
                .iter()
                .enumerate()
                .filter(|(_, g)| !g.is_empty())
                .map(|(i, g)| (banks[i], g.as_slice()))
                .collect();
            let mut expected = vec![0.; input.len()];
            let mut actual = expected.clone();
            assert!(gpu
                .try_inkling_situ(&jobs, 8, BETA, &source, &input, &mut expected)
                .unwrap());
            let before = gpu.stats().unwrap();
            assert!(gpu
                .try_inkling_prefill(router, &banks, &bias, BETA, 1.25, &input, &mut actual)
                .unwrap());
            let after = gpu.stats().unwrap();
            assert_eq!(after.readbacks - before.readbacks, 1);
            for (a, b) in actual.iter().zip(expected) {
                assert!(
                    (a - b).abs() < 3e-5 * (1. + b.abs()),
                    "kind={kind} n={n}: {a} vs {b}"
                );
            }
        }
        gpu.set_weight_budget(Some(4096)).unwrap();
        let mut out = vec![123.; EMB * 2];
        assert!(!gpu
            .try_inkling_prefill(
                router,
                &banks,
                &bias,
                BETA,
                1.,
                &vec![0.; EMB * 2],
                &mut out
            )
            .unwrap());
        assert!(out.iter().all(|&x| x == 123.));
    }
}

#[test]
#[ignore = "requires Radeon 8060S RADV and TULEELK_INKLING_IQ4_PREFILL=matrix"]
fn dual_token_expert_tiles_match_two_single_tiles_with_skewed_routes() {
    let (source, banks) = sized_banks(20, 128, 160, 96);
    let mut data = Arc::try_unwrap(source).unwrap();
    let router = MatrixDescriptor {
        offset: data.len(),
        width: 160,
        height: 128,
        kind: 0,
    };
    for expert in 0..128 {
        for col in 0..160 {
            let value = ((expert * 71 + col * 19 + 3) % 83) as f32 / 83. - 0.5;
            data.extend_from_slice(&value.to_le_bytes());
        }
    }
    let gpu = VulkanBackend::new().unwrap();
    assert!(gpu.lock().unwrap().inkling_iq4_matrix);
    let source = Arc::new(data);
    gpu.upload(router, &source).unwrap();
    for &matrix in banks.iter().flatten() {
        gpu.upload(matrix, &source).unwrap();
    }
    let rows: Vec<_> = (0..769 * 160)
        .map(|i| ((i * 17 + i / 9) % 91) as f32 / 41. - 1.)
        .collect();
    let bias: Vec<_> = (0..128).map(|i| ((i * 7) % 11) as f32 / 31.).collect();
    let project = |ids: Range<usize>| {
        let input = &rows[ids.start * 160..ids.end * 160];
        let mut output = vec![0.; input.len()];
        assert!(gpu
            .try_inkling_prefill(router, &banks, &bias, BETA, 1., input, &mut output)
            .unwrap());
        output
    };
    let expected = [project(0..384), project(384..769)].concat();
    let actual = project(0..769);
    {
        let mut guard = gpu.lock().unwrap();
        let program = guard.inkling_prefill.get_mut().unwrap().as_mut().unwrap();
        assert!(program.matrix_tiles[&(32, 20)].is_some());
        // A rejected dual-row pipeline must preserve the standard cooperative kernel.
        program.matrix_tiles.insert((32, 20), None);
    }
    assert_eq!(project(0..769), expected);
    assert_eq!(
        bytemuck::cast_slice::<f32, u8>(&actual),
        bytemuck::cast_slice::<f32, u8>(&expected)
    );
}

#[test]
#[ignore = "requires a Vulkan compute device supporting expert buffer arrays"]
fn q8_tiled_prompt_matches_untiled_rows_bit_for_bit() {
    check_prompt_tile(8, 67, false);
}

#[test]
#[ignore = "requires cooperative Vulkan and TULEELK_INKLING_IQ4_PREFILL=matrix"]
fn q8_matrix_prompt_matches_reference_on_padded_tiles() {
    check_prompt_tile(8, 67, true);
}

#[test]
#[ignore = "requires cooperative Vulkan and TULEELK_INKLING_IQ4_PREFILL=matrix"]
fn iq4_wide_down_matches_two_narrow_batches_bit_for_bit() {
    check_prompt_tile(20, 257, true);
}

fn check_prompt_tile(kind: u32, tokens: usize, matrix: bool) {
    // 160 outputs leave a half-full 64-column down tile.
    let width = 160;
    let (source, matrices) = sized_banks(kind, COUNT, width, 96);
    let routes = routing(tokens);
    let input: Vec<_> = (0..width * tokens)
        .map(|i| (((i * 17 + i / 7) % 227) as f32 - 113.) / 29.)
        .collect();
    let device = VulkanBackend::new().unwrap();
    if matrix {
        assert!(device.lock().unwrap().inkling_iq4_matrix);
    } else {
        device.lock().unwrap().inkling_iq4_matrix = false;
    }
    let project = |range: Range<usize>| {
        let local: Vec<Vec<_>> = routes
            .iter()
            .map(|rows| {
                rows.iter()
                    .filter_map(|&(token, rank, weight)| {
                        range
                            .contains(&token)
                            .then(|| (token - range.start, rank, weight))
                    })
                    .collect()
            })
            .collect();
        let jobs: Vec<_> = matrices
            .iter()
            .copied()
            .zip(local.iter().map(Vec::as_slice))
            .collect();
        let mut out = vec![0.; range.len() * width];
        assert!(
            device
                .try_inkling_situ(
                    &jobs,
                    USED,
                    BETA,
                    &source,
                    &input[range.start * width..range.end * width],
                    &mut out
                )
                .unwrap()
        );
        out
    };
    let split = if kind == 20 { 128 } else { 32 };
    let expected = [project(0..split), project(split..tokens)].concat();
    let actual = project(0..tokens);
    let guard = device.lock().unwrap();
    let kernels = guard.inkling_situ.get().unwrap().as_ref().unwrap();
    if kind == 20 {
        assert!(kernels.matrix_tiles[&(16, kind)].is_some());
        assert!(kernels.matrix_tiles[&(8, kind)].is_some());
        assert_eq!(
            bytemuck::cast_slice::<f32, u8>(&actual),
            bytemuck::cast_slice::<f32, u8>(&expected)
        );
    } else if matrix {
        assert!(kernels.matrix_tiles[&(TILE_TOKENS, 8)].is_some());
        let error: f64 = actual.iter().zip(&expected)
            .map(|(&a, &b)| f64::from(a - b).powi(2)).sum();
        let energy: f64 = expected.iter().map(|&b| f64::from(b).powi(2)).sum();
        assert!((error / energy).sqrt() < 0.002);
    } else {
        assert_eq!(
            bytemuck::cast_slice::<f32, u8>(&actual),
            bytemuck::cast_slice::<f32, u8>(&expected)
        );
        assert!(kernels.projections[&([8, 8], true)].is_some());
    }
}
