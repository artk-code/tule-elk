# Inkling activation readback and worker queue timing

The baseline tag `inkling-benchmark-9380d8b` pins the previously validated Radeon 8060S build. The production change copies each packed Vulkan F32 row directly into its destination on little-endian hosts. It checks the full destination length before writing and preserves the portable decoder on big-endian hosts. This removes CPU work after a GPU map has completed.

## Cold Grok opening

Each fresh process loaded the same Inkling GGUF, processed the recorded 13,697-token prompt and consumed 32 fixed continuation IDs. The clean control, bulk, bulk, control sequence took **46.14, 43.07, 44.19 and 45.27 seconds** for prompt processing. The two means were 45.71 and 43.63 seconds, a **2.08-second (4.5%)** improvement. Process wall averaged 51.75 and 49.84 seconds. Native-sized Tule runs used eight Rayon threads and 1,024-token prompt batches, Ollama used 16 threads and 512-token batches. A separate direct-to-mappable-storage experiment took 43.55 seconds for the prompt and already included the bulk-copy improvement. It had one trial.

Separate serial fresh-process trials collected the driver and OS memory peaks every 50 ms. Wall includes startup, score capture and process exit.

| Opening fixture | Prompt s | Decode ms/token | Process wall s | Driver VRAM GiB | Linux RAM GiB | Wall × VRAM GiB·s | Relative score |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tule checkpoint | 44.57 | 54.17 | 50.44 | 17.75 | 13.03 | 895.39 | 1.13× |
| Tule 69150b6 | 42.60 | 53.81 | 48.87 | 17.75 | 13.06 | 867.49 | 1.10× |
| Ollama 0.40.18 library | 33.01 | 39.10 | 37.59 | 21.05 | 10.59 | 791.31 | 1.00× |

Timing the mapped-memory copy itself corroborated the wall result. The two instrumented binaries copied the same 18,176,816,616 bytes in 1,345 prompt calls of at least 64 KiB. Copy time fell from **2.698 to 0.914 seconds**, a 1.784-second saving after the GPU data was already mapped. These diagnostic runs are separate from the clean timing sequence.

The dedicated full-KV reader bypasses the generic F32-row function. A separate experiment timed its mapped-memory decoder across 720 prompt calls and 1,536 decode calls. Aligned bulk copies reduced prompt copy time from 555 to 528 ms and saved 0.020 ms per decode token. Both runs reproduced all scores. This result bounds the value of further tuning that host copy on this fixture.

## Worker decode

The 11,000-token control took 52.374 ms per forward and Ollama took 38.943 ms. The two fresh processes took 41.42 and 29.95 seconds overall. Peak driver VRAM was 17.75 and 21.05 GiB, and whole-machine Linux RAM was 12.26 and 10.63 GiB. The wall × peak VRAM scores were 735.24 and 630.42 GiB·s (1.17×). The driver and OS memory readings overlap on this integrated GPU. Memory peaks use approximately 50 ms sampling.

In the bulk-copy ablation, that worker took 34.01 seconds for its prompt and 52.48 ms/token for decode. The baseline took 35.37 seconds for its prompt and 52.37 ms/token for decode. The result supports a prefill improvement with essentially unchanged steady-state decoding.

A separate Vulkan trace recorded 3,104 submissions and 3,104 immediate waits across the 32 forwards. The known operation order identifies the two host gaps surrounding feedback visits. Vulkan timestamp-query profiling was disabled, as it introduces additional synchronous maps.

| Inside each 52.47 ms traced token | ms |
|---|---:|
| Wait return to next submit entry, including host preparation | 13.465 |
| Inside queue submission | 1.798 |
| Submit return to wait entry | 0.236 |
| Inside waits, including GPU execution | 36.969 |

The host gap from attention completion to expert submission totals **1.217 ms** across the 20 eligible non-feedback visits. Feedback visits consume **5.875 ms** before attention and **3.122 ms** before experts, including CPU work and time spent off the issuing thread. These intervals bound possible improvements at those specific boundaries. The dependent GPU kernels still have to execute. The frozen bank from the previous loop pass can supply message rows during earlier work. Each Q/K/V controller also needs the current residual, and the fourth controller needs this layer's attention output.

A bounded CPU experiment overlapped calculation of the frozen bank’s four messages with earlier layers. With the same binary and identical worker scores, decode went from 52.510 to 52.323 ms/token in one pair. The 0.187 ms difference is too small for promotion on this evidence. The remaining larger target is the fourth feedback controller: after attention and the output convolution it must compute gain/forget and blend before expert routing. A future resident implementation can measure that boundary separately from the three Q/K/V controllers, which depend on the incoming residual.

The split-submit prototype (56ca989) required 77 synchronous readbacks per token, down from 97, and clocked 54.71 ms/token in its clean worker run. All 33 full-vocabulary score rows matched the baseline. The standalone hardware oracle checked five convolution histories and residual-block changes; the independent fork fixture reused 1,027 prefix tokens and reproduced fresh output.

The single-submit experiment (00bf747) used 54.10 and 54.29 ms/token in two worker runs and also preserved all 26,407,656 score bytes. Both experiments added 20 dispatches per token (785 to 805) and raised activation upload volume from 4,392,384 to 5,001,560 bytes. The canonical host histories kept readback volume at 2,717,160 bytes per token. The first single-submit run used 37.26 ms of scheduled GPU time versus 34.77 on the control. Issuing-thread CPU time fell from 12.49 to 12.35 ms. The two experimental commits are available on local branches named `experiment/inkling-attention-expert-{split,single}-9380d8b`.

The external queue trace verified the physical submissions and waits both fell from 97 to 77 per token. Across the 20 eligible visits, time inside waits rose from 15.05 to 17.04 ms/token. The measured host preparation, submission and submit-to-wait intervals together fell by 0.22 ms/token.

The extra upload is accounted for by re-staging O convolution history at each eligible edge. The additional cur upload and eliminated FFN input upload cancel. Convolution headers and history add 553,280 bytes. Six shared residual blocks add 55,296 bytes, and mix metadata adds 600 bytes. Caching sliding O history on device targets a concrete transfer, but would require per-logical-layer ownership across forks and rewinds.

## Across-engine score discrepancy

The native controls agreed on the most likely token for 31 of 33 rows. Two disagreements lie inside a teacher-forced tool response. Immediately after `The`, Tule's highest scoring piece was ` engine`, Ollama's was a quote and the recorded next piece was ` file`. At the end of `fizzbuzz`, Tule preferred a quote and Ollama preferred the recorded period. Matching both engines to 16 threads and 512-token batches changed Tule's first piece to ` rest`. Changing only Ollama’s final prompt ID from a batched call to a single-row call altered three of its own 33 top predictions. After matching that boundary as well, Tule and Ollama agreed on 29/33 top predictions. At the first divergent tool word they preferred ` rest` and ` rule`, respectively. The trace establishes sensitivity to execution configuration and leaves the underlying operator difference open. This replay measures scoring on fixed IDs and does not exercise tool execution or program compilation.

## Verification

The shipped Vulkan CLI built in release mode. The CPU library suite passed 173 tests with seven ignored. The Vulkan suite passed 192 with 45 ignored, and three hardware cases were also run explicitly covering MLA, grouped projections and feedback. A packed-row regression test covers unaligned source data, a NaN payload, negative zero, empty destination rows and a mismatched byte count before mutation.

The recorded C and Rust tool prompts used 10,321 and 10,320 prompt IDs, respectively. Each continued for 128 forced tokens. All 129 score rows per coding replay, 51,614,964 F32 values combined, matched between the old and new Tule builds. The 33 opening rows also matched byte for byte. This campaign covers the opening, worker decode and forced coding turns. The full live three-language wall time is still the value reported in the earlier serving study.

Individual timings, memory peaks and full-score hashes · Replay inputs, underlying logs, resource samples and measurement sources
