# Inkling prompt kernel measurements on Radeon 8060S

The fixed 13,697-token opening took 43.408 s on the uninstrumented control at 58b4900. The buffered diagnostic with occupancy counters took 43.743 s. Both produced identical vocabulary scores at the final prompt token and all 32 forced continuations. Each process started with an empty conversation cache, preloaded the model, ran eight CPU workers, accepted a maximum forward batch of 1,024 and split the last prompt token. The native opening target is 31.36 s. [Roadmap](../inkling-readback-20261127/roadmap.md)

| Work on the 13,696 multi-row prompt positions | Seconds |
|---|---:|
| Host interval around attention | 15.482 |
| Host interval around experts | 13.941 |
| Host feedback | 6.831 |
| Host residual mixing | 4.177 |
| Host convolution | 1.458 |
| GPU expert routing / gate and up / down / combine | 0.297 / 7.614 / 4.065 / 0.255 |
| GPU attention scan / reduction | 6.032 / 0.439 |
| GPU attention query / gate / output projections | 1.204 / 1.100 / 1.218 |

Device intervals sit inside their host intervals. At the start of the opening, eight global attention scans took 0.019 s and forty sliding scans took 0.092 s. At position 12,288, the same sets of scans took 0.532 s and 0.190 s. For projection tuning, the query, gate and output have nearly equal weight. These totals combine 24 physical routers across 48 logical layer visits per batch and fourteen multi-row batches. Chunk timings and route distributions

The 572 IQ4 visits at batch 1,024 contained 4,685,824 routed token rows. The 16-row kernel scheduled 5,240,368 rows, including 10.58% padding. Of 69,121 nonempty expert lists, 18,123 contained fewer than 16 tokens. The gate/up and down multiplications for this subset consumed 6.144 s and 3.207 s. At 32 rows per tile, the same routing would require 184,050 workgroup tiles per output-column group in place of 327,523. This permits reuse of each staged weight tile across two sets of 16 inputs, at the cost of scheduling 5,889,600 token rows. Those counts predict opportunities for weight reuse and padding overhead. Only device and wall timings measure the net effect. Full per-visit occupancy and timing trace

## Reproduction

Copy `opening_probe.rs` from this directory to `examples/opening_probe.rs` in the source checkout being measured. Define `MODEL` as the path to the Inkling GGUF with SHA-256 `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4`. From the repository root, use a fresh process for each run on an idle Radeon 8060S. The score file contains 33 consecutive vocabulary vectors in native little-endian F32.

```sh
gzip -dc tests/validation/inkling-prompt-kernels-20261127/opening-ids.json.gz > /tmp/inkling-opening-ids.json
cargo build --locked --release --features gpu-vulkan --example opening_probe
env RAYON_NUM_THREADS=8 TULEELK_INKLING_IQ4_PREFILL=matrix \
    TULEELK_INKLING_RESIDENT_ATTENTION=full TULEELK_INKLING_CPU_FEEDBACK=decode \
    TULEELK_INKLING_GPU_PREFILL=1 TULEELK_INKLING_Q8_GEMM=1 \
    TULE_BENCH_RAW=/tmp/inkling-opening-scores \
    target/release/examples/opening_probe "$MODEL" /tmp/inkling-opening-ids.json 13697 32 1024 32768
sha256sum /tmp/inkling-opening-scores
```

Expected SHA-256 is `81aca57e74f54b90f7abcb720b28fe4b7ae4fa218c0833ed6d8f792ac1142d2c`. Set `TULEELK_INKLING_GPU_TIMESTAMPS=buffered`, `TULEELK_INKLING_ROUTE_COUNTS=1` and `TULEELK_INKLING_PROFILE=1` together to produce the diagnostic. For each GPU-routed expert visit, `tile_rows` is the width actually selected after pipeline preparation, `router_offset` identifies the physical router in the GGUF, and `route_counts` contains the 128 expert counts copied with the normal output map. The occupancy trace used 7843b65 atop buffered timing commit 5a2c46a. Integration 1a4006d additionally counts the diagnostic's 512 bytes per visit in byte-transfer telemetry.

## Candidate screens

The two clean baseline runs took 43.408 and 42.854 s. This 0.554 s spread bounds what these single candidate measurements can establish. Every candidate below produced the identical 33 score vectors. Each row changes one operation relative to 58b4900.

| Candidate | Native opening prompt |
|---|---:|
| Reorder IQ4 workgroups in four-tile bands to improve weight-cache reuse | 43.128 s |
| Batch host residual scoring across token rows | 44.050 s |
| Add the static four-tap convolution directly into the residual | 43.055 s |
| Reuse the host FFN input allocation for GPU expert readback | 44.363 s |
| Use packed key loads and compute ring offsets once per tile in the attention scan | 43.581 s |
| Precompute every pass-frozen residual query in groups of eight | 44.159 s |
| Double the cooperative Q8 projection reduction tile from 32 to 64 columns | 45.137 s |

The two fastest single runs fall inside the observed control range. None received a production speed credit. The three saturated GPU operations and host-side alternatives above leave the target of 31.36 s open. Individual prompt and process times, decode intervals and score hashes

## Testing the measured route distribution

The experimental dual-accumulator IQ4 kernel in 60f051a shares each staged weight tile between two cooperative matrix products. Its first clean opening took 42.422 s versus the controls' 42.854 and 43.408 s. Both the screen and buffered diagnostic reproduced every score. The diagnostic confirmed that all 572 eligible 1,024-row IQ4 visits used the new kernel. The remaining 100 visits retained the 16-row geometry. The ordered SHA-256 of the per-visit occupancy was identical for all three diagnostics.

| Buffered diagnostic | IQ4 gate/up, 572 visits | IQ4 down, same visits | Host expert phase, all visits | Unmodified attention scan |
|---|---:|---:|---:|---:|
| Published geometry | 6.144 s | 3.207 s | 13.941 s | 6.032 s |
| Four-tile workgroup ordering | 5.951 s | 3.089 s | 13.496 s | 5.900 s |
| Two token fragments per IQ4 weight load | 5.513 s | 2.874 s | 12.876 s | 5.872 s |

The dual kernel removed 0.963 s from these two GPU multiplications. The untouched attention scan also improved by 0.160 s across the diagnostics, so the host phase difference and full prompt seconds need clean repeated comparisons. The same card passed a 769-token skewed routing test versus two 16-row-kernel calls with identical inputs. Simulating rejection of the optional 32-row pipeline also returned byte-identical results via the original cooperative path. The release library suite passed 193 tests. Swizzle trace · Dual tile trace

## Alternating clean release check

The control and 32-row IQ4 candidate ran in alternating fresh processes under a single exclusive GPU lock. Each process completed the native opening and 32 forced continuation forwards. Device memory and whole-machine Linux memory were sampled every 100 ms. Process wall includes initialization, model preload, prompt/decode, score writes and shutdown. Every score matched the original oracle byte for byte.

| Clock or resource | Control 1 | Dual 1 | Control 2 | Dual 2 |
|---|---:|---:|---:|---:|
| Native opening (s) | 43.723 | 43.271 | 43.729 | 41.810 |
| Process wall (s) | 49.350 | 49.252 | 49.575 | 47.646 |
| Peak driver VRAM (GiB) | 17.729 | 17.733 | 17.729 | 17.737 |
| Peak whole-machine Linux RAM (GiB) | 13.115 | 13.134 | 13.105 | 13.127 |
| Process wall × peak driver VRAM (GiB·s) | 874.91 | 873.37 | 878.89 | 845.08 |

Across the two pairs the native opening improved 1.185 s on average, or 2.71%. The mean process wall improved 1.014 s. Mean wall × driver VRAM improved 2.01%. Driver and Linux memory accounting overlap on this integrated Radeon. The candidate mean of 42.540 s is 9.530 s behind the published stock native opening of 33.01 s, and 11.180 s above the 31.36 s engineering target. The wall saving varied from 0.098 to 1.929 s across pairs, so larger workflow credits require their own measurements. All four resource and score records

## Remaining opening budget

| GPU interval | Dual candidate | Historical stock reference | Raw difference |
|---|---:|---:|---:|
| Attention scan and reduction | 6.309 s | 2.797 s | 3.512 s |
| Attention projections and dynamic taps | 4.717 s | 2.016 s | 2.701 s |
| Expert gate/up and down | 10.672 s | 7.412 s | 3.260 s |

The 6.309 s attention interval comprises 3.501 s in global layers and 2.808 s in sliding layers. The three raw differences sum to 9.473 s. Even an optimistic one-for-one transfer of that sum to clean wall time leaves 1.707 s to reach the 31.36 s target. Fusion, batching and the separately charged stock relative-attention operation change these comparisons. Distinguishing transfer and command-preparation costs along the attention and feedback boundaries still matters. The candidate's host feedback and residual intervals measured 7.006 and 4.199 s. Stock phase boundaries · Candidate stage and host clocks

## Fork and rewind

With `TULE_BENCH_BRANCH=1`, the same replay program compared three complete vocabulary vectors after truncating at position 1,027 and continuing from a different input token. All 600,174 scores matched a fresh session and the saved pre-change control byte for byte. The score SHA-256 was `6165546b47632dc3c0aa16789e0321a3608a56d0e76bfd988e8769e18898481c`. A separate public runtime generation fork reused 1,027 of 1,183 prompt tokens. Its four generated IDs and text matched a cold generation. Fork and rewind outputs
