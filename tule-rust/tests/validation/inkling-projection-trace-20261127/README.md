# Inkling opening on Radeon 8060S

The direct streaming clients sent the same saved Grok request to each running server. Each processed 13,697 uncached prompt tokens and returned the same tool name and command in 83 output tokens. Times end at the completed response. The servers ran sequentially under one GPU lock. Tule used 1,024-row prompt batches and eight workers. Ollama used its Vulkan runner and 512-row batches. Tule used Vulkan, fully resident attention, cooperative expert and Q8 attention projections, GPU prompt routing and CPU decode feedback. The sampler configuration matched the existing opening reference. Memory is the sampled peak during the HTTP request. Driver VRAM overlaps host accounting on this integrated GPU.

| Serving build | First content, s | Wall, s | Driver VRAM, GiB | Linux RAM, GiB | Wall × VRAM, GiB·s |
|---|---:|---:|---:|---:|---:|
| Tule control | 54.29 | 59.75 | 18.06 | 14.55 | 1079 (1.33×) |
| Tule with wider down projection | 51.23 | 56.68 | 18.07 | 13.97 | 1024 (1.26×) |
| Tule with wider down and tuned shared-memory pitch | 50.76 | 56.09 | 18.09 | 13.38 | 1015 (1.25×) |
| Tule with both and cached route offsets | 48.32 | 53.39 | 18.09 | 13.42 | 966 (1.19×) |
| Ollama | 34.27 | 37.43 | 21.72 | 11.88 | 813 (1.00×) |

The control and final builds also ran in reverse order. Control wall times were 59.75 and 59.12 s. Final times were 53.39 and 54.89 s. Across both runs the mean fell from 59.44 to 54.14 s (8.9%). Ollama and intermediate builds each ran once. Measured results

## Indexed IQ4 expert projections

For large cooperative IQ4 tiles, a down-projection workgroup now computes 64 independent output columns. The gate and up projections retain 32 columns each and share an input tile. The optimized layout uses a 17-vector pitch between rows in workgroup memory. The published layer-12 timings include warmed repetitions at 512 and 1,024 rows. Individual runs and output hashes

These geometry changes apply to the 16-row IQ4 configuration. Each lane now loads its two routed input offsets once before the projection loop. Smaller and Q8 tiles retain their previous geometry.

| First 512 real prompt tokens, mean GPU ms per IQ4 visit | Gate/up | Down |
|---|---:|---:|
| Tule control | 7.55 | 5.49 |
| Tule wider down | 7.41 | 3.71 |
| Tule tuned pitch | 6.82 | 3.47 |
| Tule final | 6.09 | 3.12 |
| Ollama indexed multiplies | 3.58 | 2.01 |

Tule timestamps cover the fused projection stages, including gate activation and down weighting. Ollama reports indexed matrix multiplications as distinct operators. Each average covers 44 IQ4 visits. The scoring replay used 512 prompt IDs plus one final scoring ID and one forced decode ID. Both full-vocabulary FP32 outputs matched the control byte for byte. All 179 default Vulkan-library tests passed, as did eight expert hardware tests. A regression checks partial output tiles and padded routes against two narrower reference batches. Stock operation counts

## Attention and loop feedback

A separate instrumented 13,697-ID replay used the control expert layout. Tule's dense attention projections cost 4.759 s on the GPU versus 2.098 s for Ollama. Query/gate accounted for 2.327 vs 1.043 s, and the output projection took 1.181 vs 0.461 s. Across equal 1,024-token spans at the opening and near position 13,312, Tule projection time held at 0.351 s. Scan and reduction grew from 0.162 to 0.851 s. Eight global visits accounted for 0.614 s of that final span. Across the prompt Tule's scan and reduction cost 7.079 s. Ollama's flash operation cost 2.850 s and separately timed relative-position products cost 0.278 s. The two engines fuse bias and gating differently. Attention breakdown

The instrumented Tule loop-feedback phase took 10.19 s. Staging inputs took 4.02 s, waiting for and reading back outputs took 3.47 s, and allocating output buffers took 1.80 s. Across 672 controller calls Tule uploaded 22.58 GiB and read back 11.29 GiB of logical activations. The GPU operations took 1.39 s within the measured host interval. GPU time overlaps the host wait. The earlier uninstrumented serving reference recorded 9.18 s. Feedback breakdown · Instrumentation · Timestamp events
