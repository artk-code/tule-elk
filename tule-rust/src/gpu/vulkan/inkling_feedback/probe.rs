//! Hardware-only comparison using the published controller weights. Input generation,
//! model loading and first upload are outside the recorded timings.
use super::*;
use crate::{gguf, weight_source::FileWeights};
use std::{collections::HashMap, fs::File, io::BufReader, time::Instant};

fn published_controls() -> (VulkanBackend, Arc<FileWeights>, Vec<[MatrixDescriptor; 3]>) {
    let path = std::env::var_os("TULEELK_INKLING2_GGUF").unwrap();
    let file = File::open(path).unwrap();
    let catalog = gguf::read(BufReader::new(file.try_clone().unwrap())).unwrap();
    let len = file.metadata().unwrap().len() - catalog.data_offset;
    let weights = Arc::new(FileWeights::new(file, catalog.data_offset, len as usize).unwrap());
    let gpu = VulkanBackend::with_device(None).unwrap();
    let tensors: HashMap<_, _> = catalog.tensors.iter().map(|t| (&*t.name, t)).collect();
    let mut controls = Vec::new();
    for i in 6..18 {
        for field in ["q", "k", "v", "ffn"] {
            controls.push(["down", "gain", "forget"].map(|name| {
                let t = tensors[&*format!("blk.{i}.loop_{field}_ctrl_{name}.weight")];
                let [w, h] = t.dimensions[..] else {
                    panic!("expected 2D controller")
                };
                let d = MatrixDescriptor {
                    offset: t.offset as usize,
                    kind: t.kind,
                    width: w as usize,
                    height: h as usize,
                };
                gpu.upload(d, &weights).unwrap();
                d
            }));
        }
    }
    gpu.lock().unwrap().wait_for_queue().unwrap();
    (gpu, weights, controls)
}

#[test]
#[ignore = "requires a Vulkan device and TULEELK_INKLING2_GGUF"]
fn published_controller_cascade_measurements() {
    let (gpu, weights, controls) = published_controls();
    for batch in [1, 32, 128] {
        let inputs: Vec<Vec<f32>> = (0..3)
            .map(|c| {
                (0..4608 * batch)
                    .map(|n| (((19 * n + 3 * c) % 511) as f32 - 255.) * 0.003)
                    .collect()
            })
            .collect();
        let mut buffers = vec![vec![0.; 2304 * batch]; 6];
        let mut gates = vec![vec![0.; 64 * batch]; 3];
        let mut reference_check = 0f64;
        for (rep, fused) in [
            (0, false),
            (0, true),
            (1, true),
            (1, false),
            (2, false),
            (2, true),
        ] {
            let before = gpu.stats().unwrap();
            let start = Instant::now();
            let mut check = 0f64;
            for _ in 0..2 {
                for layer in controls.chunks_exact(4) {
                    for matrices in [&layer[..3], &layer[3..]] {
                        let n = matrices.len();
                        if fused {
                            let mut slices: Vec<_> =
                                buffers[..2 * n].iter_mut().map(Vec::as_mut_slice).collect();
                            assert!(gpu
                                .try_inkling_feedback(matrices, &inputs[..n], &weights, &mut slices)
                                .unwrap());
                        } else {
                            for (i, &[down, gain, forget]) in matrices.iter().enumerate() {
                                gpu.multiply(down, &weights, &inputs[i], batch, &mut gates[i])
                                    .unwrap();
                                let [a, b] = &mut buffers[2 * i..2 * i + 2] else {
                                    unreachable!()
                                };
                                gpu.multiply_groups(
                                    &[(gain, &gates[i]), (forget, &gates[i])],
                                    &weights,
                                    &mut [a, b],
                                )
                                .unwrap();
                            }
                        }
                        for b in &buffers[..2 * n] {
                            check += b[0] as f64 + b[b.len() - 1] as f64;
                        }
                    }
                }
            }
            let seconds = start.elapsed().as_secs_f64();
            let after = gpu.stats().unwrap();
            if fused {
                assert_eq!(check, reference_check);
            } else {
                reference_check = check;
            }
            let reads = after.readbacks - before.readbacks;
            let dispatches = after.dispatches - before.dispatches;
            assert_eq!(reads, if fused { 48 } else { 192 });
            assert_eq!(dispatches, 288);
            println!("controller_timing batch={batch} rep={rep} fused={fused} ms={:.4} dispatches={dispatches} readbacks={reads} checksum={check}",1000.*seconds);
        }
    }
}

#[test]
#[ignore = "requires a Vulkan device and TULEELK_INKLING2_GGUF"]
fn published_controller_blend_measurements() {
    use rayon::prelude::*;
    let (gpu, weights, controls) = published_controls();
    let width = 2304;
    for batch in [1, 32, 128] {
        let raw: Vec<Vec<f32>> = (0..6)
            .map(|c| {
                (0..width * batch)
                    .map(|n| ((n * 19 + c * 37) % 257) as f32 / 128. - 1.)
                    .collect()
            })
            .collect();
        let (current, messages) = raw.split_at(3);
        let inputs: Vec<Vec<_>> = current
            .iter()
            .zip(messages)
            .map(|(a, b)| {
                a.chunks_exact(width)
                    .zip(b.chunks_exact(width))
                    .flat_map(|(r, s)| {
                        [r, s].into_iter().flat_map(|x| {
                            let scale = (x.iter().map(|v| v * v).sum::<f32>() / width as f32
                                + 1.0e-6_f32)
                                .sqrt()
                                .recip();
                            x.iter().map(move |v| v * scale)
                        })
                    })
                    .collect()
            })
            .collect();
        let mut branches = vec![vec![0.; width * batch]; 6];
        let mut output = vec![vec![0.; width * batch]; 3];
        let mut reference = Vec::new();
        for (rep, device) in [
            (0, false),
            (0, true),
            (1, true),
            (1, false),
            (2, false),
            (2, true),
        ] {
            let before = gpu.stats().unwrap();
            let start = Instant::now();
            let mut check = Vec::new();
            for _ in 0..2 {
                for layer in controls.chunks_exact(4) {
                    for matrices in [&layer[..3], &layer[3..]] {
                        let n = matrices.len();
                        if device {
                            let mut slices: Vec<_> =
                                output[..n].iter_mut().map(Vec::as_mut_slice).collect();
                            assert!(gpu
                                .try_inkling_feedback_blend(
                                    matrices,
                                    &inputs[..n],
                                    &current[..n],
                                    &messages[..n],
                                    &weights,
                                    &mut slices
                                )
                                .unwrap());
                        } else {
                            let mut slices: Vec<_> = branches[..2 * n]
                                .iter_mut()
                                .map(Vec::as_mut_slice)
                                .collect();
                            assert!(gpu
                                .try_inkling_feedback(matrices, &inputs[..n], &weights, &mut slices)
                                .unwrap());
                            for i in 0..n {
                                let run = |(t, row): (usize, &mut [f32])| {
                                    let start = width * t;
                                    for (j, out) in row.iter_mut().enumerate() {
                                        let k = start + j;
                                        let v = current[i][k];
                                        *out = (v - branches[2 * i + 1][k].tanh() * v)
                                            + branches[2 * i][k].tanh() * messages[i][k];
                                    }
                                };
                                if batch >= 8 {
                                    output[i]
                                        .par_chunks_exact_mut(width)
                                        .enumerate()
                                        .for_each(run)
                                } else {
                                    output[i].chunks_exact_mut(width).enumerate().for_each(run)
                                }
                            }
                        }
                        for v in &output[..n] {
                            check.extend([v[0], v[v.len() / 2], v[v.len() - 1]]);
                        }
                    }
                }
            }
            let wall = start.elapsed().as_secs_f64();
            let after = gpu.stats().unwrap();
            if rep == 0 && !device {
                reference = check.clone();
            }
            let error = check
                .iter()
                .zip(&reference)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            assert!(error < 4e-6, "sampled real controller error {error}");
            println!("controller_blend batch={batch} rep={rep} device={device} ms={:.4} max_abs_error={error:.8} dispatches={} reads={} upload={} download={}",
              wall*1000.,after.dispatches-before.dispatches,after.readbacks-before.readbacks,
              after.activation_upload_bytes-before.activation_upload_bytes,after.activation_readback_bytes-before.activation_readback_bytes);
        }
    }
}
