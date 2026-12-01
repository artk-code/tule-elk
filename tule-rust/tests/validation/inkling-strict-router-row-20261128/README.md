# Single-token deterministic router projection on Radeon 8060S

For one token, the original router multiplies a 2,304-element activation by 128 F32 weight rows in 8 × 8 tiles. Seven token lanes lie outside the batch. The specialized kernel assigns one 32-lane workgroup per output row. It loads contiguous blocks of weights and activations cooperatively and accumulates the 2,304 products in the original sequential FMA order. The top-eight selector keeps the same input logits.

| Measurement | 8 × 8 tile | Single-token kernel |
|---|---:|---:|
| Raw GPU projection, median µs, two trials | 32.822, 33.323 | 13.626, 13.626 |
| Whole worker decode, ms/token, two trials | 53.309, 52.753 | 51.698, 51.569 |
| Whole worker decode, median ms/token | 53.031 | 51.634 |
| Last 32 positions of these runs, median ms/token | 53.305 | 51.828 |
| Separate 32-token trace, router projections over 48 visits, ms/token | 2.182 | 0.829 |
| Separate 32-token trace, selection, ms/token | 0.524 | 0.524 |

The isolated test used 102 real captured activations and the original layer-7 weight matrix. Each trial checked all 13,056 F32 logits four times against the saved ordered CPU-FMA reference. The first sweep warmed the pipeline. The timing summary uses the other three sweeps.

The clean runs used one frozen binary in control/candidate/candidate/control order with the 10,904-token worker followed by the same 128 forced IDs. They used eight CPU workers, a 1,024-token prefill batch, 32,768-token context and deterministic routing. All 129 full-vocabulary rows matched bit for bit between configurations. Mean forward time fell by 1.398 ms/token (2.64%). Separate instrumented runs started from 11,000 prompt tokens followed by 32 forced IDs. Both reproduced the established 33-row deterministic score hash. GPU stage times are from the decode interval only. A separate release build overlapped prefill in the second instrumented trial and completed before decode. The earlier four clean runs used exclusive hardware.

Selection requires the tested RADV device (1002:1586), deterministic routing, single-token input, and the measured 2,304 × 128 dense F32 matrix. Set `TULEELK_INKLING_ORDERED_ROUTER_ROW=0` to select the earlier ordered kernel. Unsupported devices, larger input batches and optional-pipeline compilation failure use the previous path. The measurement binary used `TULEELK_SINGLE_ORDERED_ROUTER=1` to enable the candidate before qualification. The shader body and dispatch geometry remained identical.

The cleaned release source passed all 212 enabled Vulkan-feature library tests. The real-device ordered projection test checked the default specialization and its 8 × 8 fallback against host `mul_add` bits over batch sizes 1–1,024, and passed again with the new kernel disabled. The canonical selection oracle also passed its 2,048 adversarial cutoff rows, including normalized weight bits.
