# Eight-query global prefill on Radeon 8060S

The candidate reuses each packed K/V load across two groups of four query positions in the same 64-thread workgroup. Each group retains the original per-query mask, softmax, learned sink and ordered accumulation. The original reduction consumes the same shard layout. The optional pipeline runs on RADV device 1002:1586 for global prompt batches of at least four rows starting at position 4,096 or later, with multiple KV shards. The four-query pipeline handles an unavailable optional pipeline. Set `TULEELK_INKLING_GLOBAL_EIGHT=1` in the serving environment to enable it.

## Fixed cold opening

One preloaded model and fresh prompt cache per process. The identical 13,697-token opening uses native batch sizes of 1,024 on Tule and 512 on Ollama. Tule uses resident attention, matrix IQ4 prefill, shared feedback current and parallel feedback uploads. Eight clean Tule runs used one executable. The first four enabled, disabled, disabled, then enabled the switch. The next four reversed those choices. The stock timing is a fresh standalone observation. Kernel traces were collected in separate runs with buffered timestamps.

| Configuration | Individual wall seconds | Median wall s | Scheduled GPU s | Outside scheduled s | Peak VRAM GiB | Peak Linux GiB | Wall × VRAM GiB·s |
|---|---|---:|---:|---:|---:|---:|---:|
| Tule four-query | 34.801, 34.746, 35.045, 34.839 | 34.82 | 25.69 | 9.14 | 17.88 | 13.12 | 622.86 |
| Tule eight-query | 34.739, 34.261, 34.053, 34.353 | 34.31 | 25.08 | 9.24 | 17.88 | 13.12 | 613.68 |
| Ollama | 33.000 | 33.00 | 32.85 | 0.15 | 21.03 | 10.59 | 693.94 |

The change saved 0.513 s on the median opening (1.5%). Ollama led the candidate by 1.307 s. Peak whole-machine Linux and driver VRAM overlap on this integrated GPU.

Across all 80 eligible visits the GPU scan took 3.158 s with the four-query kernel and 2.545 s with eight queries. For the full block beginning at position 12,288, the eight global scans took 526.6 and 394.2 ms respectively. The trace verified actual pipeline selection on every attention visit. These times cover the scan alone.

Both 200,058-element F32 score rows matched the historical per-mode bytes on the default router and on a separate deterministic-router opening. Hardware cases compared batches of 4, 7, 8, 9 and 15 at position 4,097 to scalar attention, including partial groups and learned sinks. The pipeline creation and forced-unavailable cache cases passed. Scope is one GGUF, GPU, and prompt tape. End-to-end agent latency and cache-miss counts were outside this experiment. Per-run data · Executable hashes, settings, timestamps and test receipts

## Remaining RAM and speed opportunities

The live memory comparison uses the previous completed three-language workflow. At task start Tule and Ollama used about 10.2–10.4 GiB of whole-machine Linux RAM. Tule peaked at 17.08 GiB, versus 15.39 and 15.48 GiB in the two successful stock runs. Tule’s anonymous RSS peaked at 7.09 GiB after the requests drained. Eight retained cache entries accounted for 6.384 GiB of unique host storage and 2.198 GiB of device KV. The accounting already deduplicates shared pages and checkpoints. Task-window samples and peak timing

| Goal | Experiment | Evidence and acceptance test |
|---|---|---|
| Reduce retained host RAM | Keep the longest prefix and cap secondary idle entries at 1 GiB of unique host storage. | Assuming the longest completed 18,067-token request bounds the primary, at least about 2.55 GiB of the final host charge belonged to secondary entries. A cap could release about 1.55 GiB at drain. Measure actual RSS, cache hits, replayed tokens and returning-worker latency before setting a default. |
| Reduce host copying | Write mapped packed KV directly into the final canonical host pages. | One intermediate copy covers 2.508 GiB cumulatively over the opening, with up to 4 MiB of temporary K/V storage per full-batch commit. Recheck odd tails, fork/rewind and concurrent buffers. |
| Reduce opening wall time | Test a 32-token × 64-output Q8 projection tile that shares staged inputs across adjacent output columns. | Tule’s attention projections totaled 4.71 s versus 2.02 s in the matched stock trace. Query plus gate account for 1.27 s of the difference and output projection for 0.74 s. Verify every projected value and the clean opening. GPU scope comparison |
| Reduce synchronization and transfer | Produce the four recurrent feedback messages on-device from the immutable prior-pass bank. | The message shapes account for 15.05 GiB of logical uploads across the opening. Measure net traffic including the bank, incremental device memory, submit-to-map intervals and wall time. |

These opportunities overlap. Transfer volume, live allocations and elapsed time have different units. Each experiment needs its own same-build control before combining changes.
