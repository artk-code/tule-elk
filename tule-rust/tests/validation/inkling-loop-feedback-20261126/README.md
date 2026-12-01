# Inkling loop feedback on Radeon 8060S

A loop controller needs normalized current and message rows for its down projection, then uses the original current and message for its gain/forget blend. Tule formerly materialized and uploaded both copies of the pair. The new path uploads only the two raw planes plus two FP32 RMS scale factors per token. Rayon computes scales across independent rows using the existing scalar reduction order. A Vulkan dispatch multiplies and interleaves the rows before the original projection and blend. The layer returns its result through the existing readback. The original controller path remains available when the specialized dispatch is unsupported. [Single-upload implementation](../../../src/gpu/vulkan/inkling_feedback.rs) · [Normalization shader](../../../src/gpu/vulkan/inkling_feedback_norm.wgsl)

| Mean of two fresh-process runs | Previous feedback | Single raw upload |
|---|---:|---:|
| 2,048-token prompt | 14.568 s | 12.743 s |
| Exclusive feedback time during the prompt | 3.380 s | 1.677 s |
| All prompt activation uploads | 10.285 GiB | 6.913 GiB |
| All prompt activation readbacks | 865 | 865 |
| Reusable Vulkan workspace after the prompt | 168.42 MiB | 154.93 MiB |

Feedback time fell 50.4% and whole prompt time fell 12.5% in this isolation test. All 6,601,914 output logits matched byte-for-byte. The extra normalization dispatches replace 3.37 GiB of logical prompt upload. Recorded transfers are Vulkan API byte counts on this integrated GPU.

The runs used commit `6fb9536`, Inkling 2 Mini IQ4_NL, the first 2,048 IDs of the saved Grok opening and 32 forced continuations, 32,768-token context, batch 512, eight CPU workers, matrix expert prefill, full resident attention and CPU feedback placement for decode. Runs A1, B1, B2 and A2 used separate processes in that order under the shared benchmark lock. Exclusive host timers were enabled in both modes. The hardware test covered one and three controllers, irregular widths, different current/message scales, multiple tokens and weight-budget fallback. Per-run timings, counters and output hashes · Raw results, command, captured code differences, tests and IDs

## Decode-only CPU placement

When `TULEELK_INKLING_CPU_FEEDBACK=decode` caches FP32 controller weights and the rank and width are multiples of 64, Tule packs 64 adjacent output channels for each input tile. A single-token projection accumulates that tile locally. It preserves scalar multiplication and addition order. Unsupported shapes and whole-CPU batch placement retain the original matrix layout. The packed representation replaces the previous cached weights at the same size. [CPU weight packing and projection](../../../src/inkling/cpu_feedback.rs)

The previous path took 279 and 276 ms for feedback across the 32 forced tokens. The combined prompt optimization and CPU tile took 259 and 264 ms, averaging 5.8% less feedback time. Total decode averaged 1.996 s and 1.977 s, respectively. This 1% wall difference is small relative to run variability; the phase measurement isolates the intended effect more clearly. All six traces, including the two prefill-only runs, had SHA-256 `6a430825321bf9a4c26f0bc3af66334c1958608c8b5669ff0b988161f68f93ba` for all 33 vocabulary rows.

After one warmup per layout, eight measurements per mode in alternating ABBA order gave median 4.745 ms per 96 controller projections with the previous packing and 4.368 ms with 64-channel tiles (8.0% less). This CPU-only microbenchmark uses actual checkpoint controller weights, deterministic input activations, the ordinary Q/K/V parallel groups and sequential FFN, and excludes residual blend and normalization. All 48 stored controllers produced bit-identical projection outputs. Timings and reproduction sources
