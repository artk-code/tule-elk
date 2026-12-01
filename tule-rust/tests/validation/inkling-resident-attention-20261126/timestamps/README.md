# Inkling attention GPU timestamps

Three fresh processes used the same release executable on the Radeon 8060S. Each ingested the same 2,048 prompt IDs and evaluated 32 supplied continuation IDs, with a 32,768-token context, a batch limit of 512, eight Rayon workers, matrix IQ4 prefill and CPU loop feedback for decode. Only `TULEELK_INKLING_RESIDENT_ATTENTION` changed across runs, in order `0`, `1`, `full`. The processes held an exclusive GPU lock. Adapter, executable and shader hashes, counters and per-dispatch measurements

## Prompt

| GPU time, ms | Grouped host path | Resident queries | Resident queries and KV |
|---|---:|---:|---:|
| Query, relative, sink and gate projections | 719.55 | 731.28 | 750.44 |
| Key, value and dynamic convolution projections | 251.18 | 342.65 | 251.79 |
| Device clipping, KV processing and pass transitions | — | 58.64 | 93.20 |
| Attention dot products and weighted values | 542.93 | 401.28 | 400.14 |
| Partial reduction | 75.87 | 73.95 | 75.14 |
| Output projection | 299.15 | 299.54 | 303.68 |
| **Measured span total** | **1888.68** | **1907.34** | **1874.39** |

## Forced decode

| GPU time, ms | Grouped host path | Resident queries | Resident queries and KV |
|---|---:|---:|---:|
| Query, relative, sink and gate projections | 180.05 | 179.82 | 180.50 |
| Key, value and dynamic convolution projections | 61.14 | 62.56 | 61.47 |
| Device clipping, KV processing and pass transitions | — | 33.01 | 55.51 |
| Attention dot products and weighted values | 72.87 | 72.84 | 72.74 |
| Partial reduction | 13.35 | 13.11 | 13.11 |
| Output projection | 63.02 | 62.53 | 62.37 |
| **Measured span total** | **390.44** | **423.86** | **445.69** |

Decode covered 1,536 visits per mode. The attention kernel averaged 47.44 µs per visit on the grouped host path and 47.36 µs with resident KV. The model performed 145 and 97 activation readbacks per token respectively. The measured device work grows when clipping and KV processing move from the CPU.

Each phase total is a sum of elapsed GPU timestamp intervals across 48 layer visits per forward pass. The prompt includes the final single-token step that produced its first scoring row. Grouped projections are identified by their GGUF tensor offsets. An attention interval ends at the next timestamp written inside the compute pass. Resolve and map operations run after the measured intervals.

The grouped host path clips query and relative values on the CPU. Resident queries move clipping to the GPU. Full residency also moves KV convolution, normalization, half packing and mirror copies to the GPU. Those operations share a timestamp interval between the last projection and the start of attention. Individual kernel intervals include ordering or transition costs between their marks. Expert computation, CPU work, device idle time, uploads and other unmarked commands fall outside the totals. Profiling adds one timestamp readback per measured submission; the model's readback counters describe activation transfers. Use the separate uninstrumented runs for wall-time comparisons.

Raw events, fixed IDs, tensor names and reconstruction scripts include GPU start ticks and tick periods. Extract the archive and run `python3 summarize.py accepted-0 accepted-1 accepted-full` to produce the tables and per-mode Perfetto traces. Every file in `src/`, Cargo.toml, Cargo.lock and the Cargo configuration matched commit `c6a396a`. To rebuild the probe, copy `replay.rs` to `examples/inkling_resident_replay.rs` at that revision and run `cargo build --locked --release --features gpu-vulkan --example inkling_resident_replay`. Archive checksum
