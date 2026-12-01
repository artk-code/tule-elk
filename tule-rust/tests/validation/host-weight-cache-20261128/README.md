# CPU weight retention and mixed Vulkan staging

A 512 MiB cache reduced the mean time for eight consecutive CPU token evaluations by 8.6% on Qwen3 30B-A3B Q4_K_M and 12.5% on Mixtral 8×7B Q4_0. Both configurations produced identical FP32 scores for every vocabulary item at all eight positions. These are short forced-token replays on one Radeon 8060S SoC. They measure model evaluation time and process RSS. They do not measure long-context serving wall time, whole-machine RAM or a GPU inference speedup.

| Model and cap | Mean evaluation | Last four evaluations | Process peak RSS | Logical bytes read | Read syscalls |
|---|---:|---:|---:|---:|---:|
| Qwen3, off | 12.704 s | 6.355 s | 279 MiB | 15.350 GB | 11,156 |
| Qwen3, 512 MiB | 11.607 s | 5.344 s | 805 MiB | 12.508 GB | 10,803 |
| Mixtral, off | 23.127 s | 10.678 s | 154 MiB | 58.742 GB | 2,836 |
| Mixtral, 512 MiB | 20.234 s | 9.628 s | 686 MiB | 56.087 GB | 3,226 |

Each row averages two fresh processes. Runs used eight Rayon workers, a 256-token session and fixed IDs `[42,305,23,42,193,481,23,13]`. Qwen3 ran on, off, off, on. Mixtral ran off, on, on, off. The cache starts empty in each process and needs two touches before it retains a range. The OS page cache remained live across runs. Linux attributed 20.5–29.7 GB of physical storage reads to individual Mixtral runs, so the 12.5% timing difference is more uncertain than the repeatable 2.65 GB reduction in logical reads. The per-second RAM probe also performs small procfs and cgroup reads, which count toward syscalls. The cache reduced copy volume on both fixtures and increased total read syscalls on Mixtral.

A separate check using the model-scoped automatic defaults reproduced both complete score files. It took 7.65 s on Qwen3 and 22.86 s on Mixtral. These unpaired runs illustrate the range from differing machine and OS cache state.

For reproduction, copy the replay driver into `examples/host_range_replay.rs` of a scratch checkout. Build with `cargo build --release --locked --example host_range_replay`. Save the token IDs above as a JSON array. Run `RAYON_NUM_THREADS=8 TULEELK_HOST_WEIGHT_CACHE_MIB=0 target/release/examples/host_range_replay MODEL.gguf ids.json logits.f32`, then repeat with `TULEELK_HOST_WEIGHT_CACHE_MIB=512` and a different output path. Compare the complete score files with `cmp`. Checkpoint digests, replay order, per-token times, process I/O and score hashes

CPU retention uses the encoded range as the cache key within each checkpoint and shares the immutable allocation across active readers. CPU buffers are admitted on repeated use. A more frequently used range can replace colder ranges once their active readers finish. The RAM guard checks the most constrained system or cgroup allowance, reserving one eighth of the domain or 1 GiB, whichever is smaller. The cache can use at most one eighth of the sum of remaining headroom and previously retained bytes, subject to the configured ceiling. Lost telemetry or insufficient headroom releases retained references at the next active probe. Existing compute calls finish with their own shared references.

Mixed Vulkan weight uploads now reuse at most 1 MiB of host staging to fill a shared matrix allocation. A unit test forces a transfer across the chunk boundary and checks every byte and the final alignment padding. This bounds the temporary user-space copy used by that path. The Radeon Vulkan test for grouped projections also passed, covering weight placement and readback parity. The CPU measurements above exclude GPU uploads.
