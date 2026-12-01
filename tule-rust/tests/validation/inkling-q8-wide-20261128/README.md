# Inkling Q8 prompt matrix tile qualification

On the 13,697-token Inkling2-mini opening, a 32-token × 64-output cooperative tile reduced median native prompt time by 0.565 s (1.63%). The test machine used RADV on AMD 1002:1586. This measurement covers one model, one prompt and two clean trials per configuration.

| Metric | 32 × 32 | 32 × 64 |
|---|---:|---:|
| Clean prompt seconds in run order A/B/B/A | 34.743, 34.431 | 34.157, 33.887 |
| Median prompt seconds | 34.587 | 34.022 |
| Median scheduled GPU seconds | 25.075 | 24.700 |
| Peak driver VRAM, median GiB | 17.885 | 17.885 |
| Peak whole-machine Linux RAM, median GiB | 13.263 | 13.209 |
| Median prompt time × peak VRAM, GiB·s | 618.694 | 608.586 |
| Separate buffered Q + gate + O timestamp sums, seconds | 3.459 | 3.108 |

Enable with `TULEELK_INKLING_Q8_WIDE=1` alongside `TULEELK_INKLING_Q8_GEMM=1` and `TULEELK_INKLING_IQ4_PREFILL=matrix`. Wide tiling defaults off. Dispatch requires the existing cooperative matrix capability, matching RADV device, at least 128 tokens and one of the contiguous 2304 → 3072 or 3072 → 2304 Q8 projection shapes. Other projections retain their existing selection. The benchmark also enabled eight-query global attention. The receipts include per-run options, score hashes and timings.

Both tile sizes returned identical bytes across 9,740,544 projected f32 values on actual first-layer Q, gate and output weights with captured prompt activations at 129 and 1,024 tokens. Isolated host multiply timings varied by shape, including slower output projection with CPU readback. Buffered GPU timing across the opening showed 0.099 s less in Q, 0.095 s less in gate and 0.157 s less in O. Pipeline labels confirmed the expected output projection on all 672 visits. Both full score rows matched the reference in each clean run and both traced runs.

The timing binary included a dormant activation capture hook and an extra pipeline label when tracing. The four clean runs disabled both. All builds and GPU runs used the shared hardware lock. The archive includes the benchmark source and the capture patch used for diagnostics. The production tree excludes the capture hook.

The final release build, with diagnostics removed, reproduced the deterministic-router reference hashes on both full rows. The real-device threshold test compared every output bit at 127, 128 and 129 tokens in both projection directions and checked the selected pipeline. All 197 enabled Vulkan-feature library tests passed. Another 55 tests were ignored in that suite, including the threshold test run separately above.
