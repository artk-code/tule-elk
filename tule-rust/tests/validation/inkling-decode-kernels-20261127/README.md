# Inkling expert and attention decode kernels on Radeon 8060S

The matched long-context control visited 44 IQ4 layers and four Q8 layers per token. IQ4 gate/up reads about 1.05 GB of encoded weights per token at these dimensions. Across 32 positions the Tule stage took 8.16 ms and Ollama's single-row product reference took 5.36 ms. The corresponding down stages took 3.86 and 2.84 ms. The two engines fuse different work around their products. [Long-context baseline](../inkling-gap-plan-20261127/README.md)

## Shader experiments

The replay scored the same 128-ID opening prefix followed by the same 32 forced tokens. GPU stages are milliseconds per generated token, summed across all visits. Expert columns cover IQ4 layers. The attention projection column covers all 48 layers. It excludes attention scan, reduction and KV clipping. All 5 runs produced identical bytes for all 6,601,914 scores across the 33 checkpoints.

| Shader | IQ4 gate/up | IQ4 down | Attention projections |
|---|---:|---:|---:|
| Control | 8.26 | 3.96 | 9.49 |
| Coalesced IQ4 words and subgroup shuffles | 11.85 | 6.02 | 9.48 |
| Packed IQ4 level lookup | 6.95 | 3.61 | 9.39 |
| Shared gate/up activation loads | 6.13 | 3.97 | 9.54 |
| Coalesced Q8 attention projections | 8.26 | 3.95 | 8.53 |

Commit 1554c3d computes the gate and up dot products together while preserving each accumulation order. It also dispatches the existing two-row, 64-thread coalesced Q8 projection kernel on the observed 2,304- and 3,072-wide single-token attention shapes. Both changes use existing single-row dispatch paths. Packing the IQ4 level table into four shader constants also reduced its stage times in isolation. Its interaction with simultaneous gate/up was untested in this comparison.

## Uninstrumented replay

Each fresh process preloaded the same model and evaluated 2,048 prompt IDs followed by 64 forced generated positions. Entries give milliseconds per generated token, excluding prompt processing. All runs matched the full-vocabulary score hash at every one of the 65 checkpoints. Controls used d223699 and combined runs used 1554c3d. Run-level measurements and score hashes

| Build | Individual runs, ms/token | Mean, ms/token |
|---|---|---:|
| Control | 60.513, 61.459 | 60.986 |
| Shared gate/up and coalesced attention | 59.492, 59.090 | 59.291 |

The model, thread count (eight), 32,768-token context, 1,024-token prefill batch and CPU decode-feedback placement were fixed. Device and wall runs used separate fresh processes. GPU timestamps and host profiling were both disabled in the wall runs. Every run acquired the same exclusive GPU lock. Host-clock comparisons include feedback, handoffs and output projection. Hardware traces and end-to-end wall clocks have different scopes.

The ordered device timeline in the previous unmodified 13,697+32 replay contains 32.68 ms/token of measured expert and attention GPU stages. Between the end of the attention kernels and the next expert dispatch the trace records 16.08 ms/token. Another 21.26 ms/token elapses between expert completion and the next layer's attention. These intervals include transfers, host work, untraced GPU stages and instrumentation. The instrumented run took 74.00 ms/token overall. The uninstrumented control took 66.71 ms/token.

The trace archive includes the fixed input IDs, replay source, each run’s step timings, raw device stage logs and the individual shader patches. Kernel traces and fixtures
