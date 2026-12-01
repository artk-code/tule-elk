# Q8_0 expert prefill on Radeon 8060S

Tule now groups up to four prompt tokens routed to the same Q8_0 expert. Each Vulkan subgroup decodes a quantized weight once and uses it for four independent FP32 dot products. All four preserve the prior per-token multiplication and 32-lane reduction order. The shared-weight kernel runs on prompt batches of at least 64 tokens when the selected expert tiles are at least half occupied. Sparse chunks, smaller batches and unsupported pipelines use the existing matvec. [Shader](../../../src/gpu/vulkan/inkling_q8_tile.wgsl) · [Routing and dispatch](../../../src/gpu/vulkan/inkling_experts.rs)

## Fixed token replay

Four fresh processes ran control, candidate, candidate, control under one exclusive GPU lock. The only functional change between executables was the four-token Q8_0 prompt kernel and its route layout. Both processed the same 2,048 Inkling 2 Mini prompt IDs followed by 32 teacher-forced IDs. They used 512-token prefill, eight CPU threads, a 32,768-token context, fully resident attention, cooperative IQ4 prefill and CPU decode feedback. The native exclusive wall-time profiler was enabled for both. Model loading and final scoring are outside the measured inference intervals.

| Two-run mean | Per-token Q8_0 matvec | Four-token Q8_0 tile |
|---|---:|---:|
| Prompt wall time | 14.272 s | 13.149 s |
| Expert time in the four multi-row forward calls | 7.087 s | 5.894 s |
| Decode wall time, same 32 IDs | 2.057 s | 1.984 s |

Prompt wall time fell 7.9% and multi-row expert time fell 16.8%. Decode executes the same single-token shader in both variants. Its observed difference belongs to run variation. All four processes returned bit-identical FP32 scores for every vocabulary entry at all 33 checkpoints, 6,601,914 values. Timings and hashes · Raw profiles, commands and token IDs

## Published Q8_0 layer

The same test executable loaded the published Inkling weights, routed independently generated input rows through physical layer 23, warmed up once per shape, and timed three repetitions. The layer test toggled `TULEELK_INKLING_SITU_TILE` between 0 and 1. Every output byte matched between modes for all four shapes. Each enabled batch retained the router and final expert readbacks.

| Rows | Per-token median | Four-token kernel median |
|---:|---:|---:|
| 64 | 20.34 ms | 8.57 ms |
| 128 | 37.08 ms | 13.05 ms |

The synthetic hardware regression also compared a 67-token padded route set to two untiled batches on 17 expert banks. Widths of 160 and 96 exercise alternating half-word alignments. [Regression test](../../../src/gpu/vulkan/inkling_experts/tests.rs)

Other single-trial experiments widened the cooperative IQ4 down projection, doubled its K panel, or doubled its routed rows. None justified changing the shipped IQ4 path. An eight-token Q8_0 variant produced the same logits and similar whole-prompt time to four-token Q8_0. Experiment records · Archive checksums
