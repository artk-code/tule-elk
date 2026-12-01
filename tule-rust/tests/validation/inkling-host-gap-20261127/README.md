# Inkling worker scheduling and the cold Grok opening

On the Radeon 8060S, release 19c8ec0 reduced the 11,000-token worker forward from **60.07 to 51.77 ms/token**. The fresh Ollama comparison took **38.87 ms/token**. These tests used the actual Grok worker prefix and 32 fixed continuation tokens. All 33 Tule output rows matched the earlier implementation byte for byte. The cold Grok opening shows a separate prompt-processing gap. Clean replay and resource measurements · Original and optimized attention measurements

## Final release with batched prompt kernel

Commit 4b2799c also preloads eight independent packed values in the batched attention core on the Radeon 8060S. The release trace recorded 672 specialized prompt visits and 48 ordinary single-row visits in the opening. Attention-core GPU time fell from 6.874 to **5.901 seconds**, and reduction took 0.436 seconds in both configurations. The direct hardware check selected the original prefill pipeline after a simulated optional-pipeline failure. The final Vulkan suite passed 191 tests with 45 ignored. Per-kernel results · Full GPU timestamps and hardware checks

| Final 4b2799c, fresh processes | Tule | Ollama |
|---|---:|---:|
| 11k worker decode, ms/token | 52.54 | 38.87 |
| 13,697-token opening prompt, s | 46.25 | 33.04 |
| Opening decode, ms/token | 54.28 | 39.54 |
| Opening process wall, s | 53.18 | 37.43 |
| Peak driver VRAM, GiB | 17.75 | 21.09 |
| Peak whole-machine Linux RAM, GiB | 13.13 | 10.49 |
| Wall × peak driver VRAM, GiB·s | 944.24 | 789.41 |
| Relative wall × VRAM | 1.20× | 1.00× |

The final Tule opening column averages two runs. The reference Ollama opening and final worker each use one run. Both release opening score files matched the earlier Tule output, as did the final 11k worker scores. The initial prefill experiment improved prompt wall from 45.94 to 44.76 s. In the resource-monitored repeat, the two pre-change runs averaged 46.09 s versus 46.25 s with the specialization. The GPU time improvement reproduced; the cold prompt wall improvement did not. Individual measurements

## Cold Grok opening

| 13,697-token prompt and 32 forced tokens | Earlier Tule | Tule 19c8ec0 | Ollama |
|---|---:|---:|---:|
| Process wall, s | 53.46 | 52.00 | 37.43 |
| Prompt, s | 46.07 | 46.00 | 33.04 |
| Decode, ms/token | 63.11 | 53.97 | 39.54 |
| Peak driver VRAM, GiB | 18.12 | 17.75 | 21.09 |
| Peak whole-machine Linux RAM, GiB | 12.75 | 12.65 | 10.49 |
| Wall × peak driver VRAM, GiB·s | 968.76 | 923.07 | 789.41 |
| Relative wall × VRAM | 1.23× | 1.17× | 1.00× |

Each column is one serialized fresh process. Wall includes model preparation, prompt processing, 32 forwards, score collection and teardown. Tule wrote the raw scores for parity; Ollama hashed them in its shipped-library replay. Memory was sampled approximately every 50 ms. Both memory counters cover the machine and overlap on this integrated GPU. The driver score uses the full sampled value. Tule used eight CPU workers and 1,024-token batches, Ollama used 16 workers and 512-token batches, as in the prior native serving benchmark. Both used the same GGUF, prompt IDs and forced continuation. The old and release Tule runs returned the same SHA256 across 6,601,914 opening scores. The full live three-language test was last measured on the earlier serving build. Replay results and model score hashes

## Which operations improved

* The new Vulkan core shares one KV head across three query heads, reads packed values ahead of the ordered accumulation, and uses a cooperative shard reduction. Across 40 sliding visits on the 11k worker it took 1.06 ms, down from 2.15. Ollama took 1.19 ms. [Hardware tests and kernel traces](../inkling-attention-cores-20261127/README.md)
* All 28,311,552 CPU loop-controller coefficients in this model have zero lower 16 bits. The AVX-512F decode path restores each original F32 value inside the vector register, preserving multiplication and addition order. Packed storage fell from 108 to 54 MiB. The two-run worker means were 59.08 ms with the attention fix alone and 54.30 ms with the compact controller and parallel blend. On the 11k phase trace the projection fell from 6.09 to 2.96 ms/token and blending from 1.98 to 1.21; building the input pair remained 0.33–0.34 ms. Those phase deltas total 3.91 ms against a separately measured clean 4.79 ms wall reduction. Lower-bit, signed-zero, FMA and portable fallback cases have dedicated checks. This path runs with the existing CPU feedback decode setting. Feedback measurements · Feedback probes and logs
* Fully resident expert matrices now share Vulkan allocations on this Radeon. Multiple expert descriptors can reference different ranges of the same buffer. The released layout took 58.40 ms per worker token in its separate experiment, compared with 59.71 and 60.42 ms controls. Driver VRAM fell about 0.35 GiB. Prototype timings ranged from 54.81 to 61.20 ms. The number of readbacks remained 97. Budget changes evict coalesced banks before individual placement resumes. Allocation measurements · Radeon offset and budget regression
* Coalescing 336 KV metadata writes into 48 left decode at 58.19 versus 58.11 ms over four parity-checked runs. Caching projection bind groups also produced mixed controls. On the combined opening the cache measured 54.00 versus 53.97 ms/token, and on the worker 51.76 versus 51.77. Both experiments remain outside the release. KV write comparison · Combined comparisons

## CPU, GPU and synchronization

With only the attention optimization, Tule spent 34.61 ms/token scheduled on the GPU and 24.77 ms outside scheduled GPU work. Ollama spent 37.51 ms scheduled and 1.37 ms outside it. The prior matched Vulkan API trace counted 97 submit/wait pairs on Tule and 73 submissions with one final wait on Ollama. On Tule each of 48 layer visits returns attention and expert outputs to the host, followed by the logits readback. Waiting on the GPU includes required device execution. Removing a wait can save only the avoidable part of the dependency. Driver accounting · [Matched Vulkan call counts and time budgets](../inkling-matched-phases-20261127/README.md)

Sampling the issuing thread over a matched replay measured 17.83 ms/token of CPU on the attention-only build and 11.72 ms on 19c8ec0. Samples in wgpu resource tracking fell from 74 of 562 to 14 of 354. The original loop-controller projection, residual mixing, buffer tracking and clearing, tanh and Vulkan ioctl calls all appeared in the profile. With the product changes, the packed controller, residual mixing, normalization and driver calls remain visible. The periodic signal sampled actual instruction pointers at roughly the Linux tick cadence. Timer overruns and stripped driver symbols limit fine-grained attribution. The measurements exclude CPU time on the other workers, which matters for the parallel blend. Attention-only and Ollama samples · Release samples

The clock capture on release 19c8ec0 measured a 51.89 ms broad interval, 11.71 ms of issuing-thread CPU and 34.77 ms of scheduled GPU time. At least 5.42 ms per token fell outside both measured resources. Other CPU workers can run during that interval. The release used 2.71 ms less scheduled GPU time and spent 15.17 ms more outside scheduled GPU work than Ollama on the broad clock. That accounts for the observed 12.46 ms broad gap.

Ollama’s issuing thread and its scheduled GPU work overlapped for at least 18.03 ms of the 39.43 ms broad worker interval. This follows from the measured 19.98 ms of issuing CPU plus 37.48 ms scheduled on the GPU minus that wall time. Tule’s maximum possible overlap is its entire 11.71 ms of issuing CPU, so Ollama achieved **at least 6.32 ms more overlap per token** on this workload. The lower bound measures concurrency and does not assign the same number of milliseconds to a proposed optimization. This boundary includes between-step scoring. CPU on other threads, driver stalls and the elapsed time of a Vulkan wait cannot be added as independent savings. Per-engine clock measurements · [Overlap methodology](overlap-method.md)

## Remaining work in the prompt and worker

The historical timestamped opening measured Tule attention core and reduction at 7.13 s, compared with Ollama flash attention at 2.80 s. Ollama separately spent 0.27 s on the relative-attention table. Attention projections were 4.76 versus 2.02 s. Expert gate/up and down were 11.52 versus 7.41 s. These are profiled operation intervals at the engines’ serving batch sizes. Fused operations differ at the boundaries, and the intervals do not uniquely allocate the 12.96 s clean prompt gap. Opening phase comparison

For the worker, the next substantial graph boundary is the host trip from the attention output through the output convolution, residual, FFN mix and normalization to expert routing. Twenty of 48 visits have neither a feedback controller nor the special block-start residual. Four more no-feedback visits can be covered with separate block-start handling. The review identifies two correctness hazards before a fused submission is viable. Attention output and routing currently rewrite the same uniform, and attention and FFN gains require separate cache keys. A previous experiment in the opposite direction removed 17 waits but saved about 1.1–1.2 ms/token. Wall, numerical parity and GPU/CPU overlap all need measuring for the new direction. [Implementation review and acceptance criteria](graph-review.md)

The million-token storage model predicts about 211 GiB of host KV and convolution checkpoints at a single million-token context. It reproduces the measured 11k host capacity to within 0.22%. A fixed-rate projection across a million generated tokens describes repeated bounded-context workloads. A cold million-token prompt has a different cost and did not run on this system.

The release CLI built with Vulkan. The CPU suite passed 173 tests with seven ignored; the Vulkan suite passed 191 with 44 ignored. CPU test log · Vulkan test log

Raw clock traces, resource time series, sampling code and replay scripts
