# Full resident Inkling attention on Radeon 8060S

The full attention path reduced prompt time from **15.690 s to 14.807 s** on the matched 2,048-token Grok opening. In all four runs the opening and every one of the 32 teacher-forced steps produced bit-identical full-vocabulary logits. Decode time varied more between control repetitions than between the two mode means. Per-run timings and 33-row numerical comparison

| Two-run mean | Control | Full resident |
|---|---:|---:|
| 2,048-token prompt | 15.690 s | 14.807 s |
| 32-token decode | 2.031 s | 2.017 s |
| Prompt plus decode | 17.721 s | 16.824 s |
| Inference time × sampled peak driver VRAM | 309.02 GiB·s | 293.39 GiB·s (0.949×) |
| Sampled peak driver VRAM during inference | 17.438 GiB | 17.438 GiB |
| Sampled peak process RSS during inference | 0.796 GiB | 0.797 GiB |
| Prompt sync readbacks | 1,105 | 865 |
| Prompt activation downloads | 6.575 GiB | 3.815 GiB |
| Prompt activation uploads | 13.054 GiB | 10.285 GiB |
| Sync readbacks per decode token | 145 | 97 |
| Prompt dispatches | 7,341 | 7,821 |

The resident implementation projects queries and K/V on-device, applies each K/V causal convolution, clips keys, normalizes values, and uses the resulting packed half-precision rows directly in attention. One download returns the projected attention result, canonical host KV and the small set of raw convolution rows needed for rewind. Across 32 decode steps this removed 1,536 synchronous readbacks. The host KV allocation after prefill was 442.51 MiB for both modes. [Vulkan attention implementation](../../../../src/gpu/vulkan/inkling_attention.rs)

Four fresh, unprofiled processes ran in control, full, full, control order under an exclusive GPU lock. Individual prompt times were 15.276, 14.689, 14.925 and 16.103 seconds. Forced decode times were 1.959, 2.019, 2.016 and 2.103 seconds. Runs used the same Inkling 2 Mini checkpoint, eight CPU workers, 512-token prompt batches, 32,768-token context, cooperative IQ4 matrix prefill and CPU feedback for decode. Only `TULEELK_INKLING_RESIDENT_ATTENTION` varied between `0` and `full`. The score uses prompt plus decode time and the sampled driver VRAM peak during those phases. Model loading, scorer I/O and subsequent branch checks are outside the measured inference time. The 100 ms samples include whole-machine Linux RAM peaks of 11.33–14.06 GiB. The Radeon shares system memory, so Linux and driver memory measurements overlap. Replay code, inputs, binary hashes, raw timings and memory samples

## Canonical half rounding

The initial K/V shader used Vulkan's native half packing. Its first convolution fixture differed from the host in 300 of 768 half values. Explicit round-to-nearest-even conversion made all 33,024 half values exact over five static/dynamic convolution fixtures with zero, partial and full history. The replay executable and hardware regression embedded the same shader, including the corrected FP32 square root and division. The SHA-256 of all 6,601,914 vocabulary logits was `6a430825321bf9a4c26f0bc3af66334c1958608c8b5669ff0b988161f68f93ba` in every measured process. [Half conversion and hardware regression](../../../../src/gpu/vulkan/inkling_attention/device_kv.rs)

## Fork and rewind

A 1,183-token prompt diverged from its parent at position 1,027. Both modes reused exactly 1,027 token IDs, and their four greedy output IDs and text matched the corresponding fresh sessions. A separate explicit truncation preserved 1,027 input IDs and replayed from checkpoint 1,024 before consuming the changed suffix. Three 200,058-entry vocabulary rows matched the fresh state bit-for-bit within each mode, and all 600,174 values also matched across modes. Fork records and numerical comparison
