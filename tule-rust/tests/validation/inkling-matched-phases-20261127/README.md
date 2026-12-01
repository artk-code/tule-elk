# Inkling decode on Tule and Ollama

The successful Grok runs on the Radeon 8060S took 722.855 s on Tule and 515.404 s on Ollama. The difference was 207.452 s. Both compiled C, C++ and Rust and passed the independent 100-line checks. Their parent and worker requests generated different continuations. Original live validation

## Direct accounting of the live runs

| Portion of the task | Extra elapsed time on Tule |
|---|---:|
| Prompt evaluation through the first logit | 12.749–12.773 s |
| Generation intervals after the first logit | 192.565–192.589 s |
| Outside the two sets of recorded timers | 2.113 s |
| Whole task | **207.452 s** |

The two ends of the prompt and generation ranges pair in reverse order. Tule's log records concurrent requests at the same token positions without a request identifier. The audit tested every matching first-logit position. Ollama's runner includes the first output in its prompt phase and reports one fewer decode interval than generated tokens for each request. Tule's short cancelled dashboard forward entered zero layers and was removed from completed prompt work. The cache also physically replayed 1,320 rows beyond the logically uncached prompt tokens. The raw accounting script verifies the reconstructed prompt and decode rows.

The live worker requests contributed about 119.6 s of extra generation time and parent requests another 93.0 s. Title generation took 20.1 s less on Tule. In total, Tule ran 9,775 generation intervals against 10,487 for Ollama. At Ollama's observed mean of 39.23 ms per interval, Tule's smaller interval count saved 27.93 s. The higher average cost and different context mix account for approximately 220.51 s in the opposite direction. Engine timers cover slightly different host work, including sampler and serving overhead. Live clock reconstruction

## Matched replay method

We used the installed Ollama 0.40.18 Vulkan libraries and Tule serving implementation at `d00cd4f`, the same Inkling-2-mini GGUF, all GPU layers, the Radeon 8060S, and a 32,768-token context. Each engine processed identical prefix IDs and exactly 32 forced next-token evaluations with full vocabulary logits. For the opening, a separate control pinned both engines to eight CPU workers and a 512-token prompt batch. The historical serving settings were eight workers and batch 1024 for Tule, and sixteen workers and batch 512 for Ollama. Tule evaluates the last prompt row as a one-row forward, while Ollama requests the final logits within its final prompt batch. Both include that final row in the prompt clock.

| Captured window | Prompt tokens | Tule live decode intervals represented | Ollama live decode intervals represented |
|---|---:|---:|---:|
| Short title | 400 | 147 | 792 |
| Worker | 11,000 | 6,042 | 5,507 |
| Opening | 13,697 | 1,995 | 2,354 |
| Late parent | 18,432 | 1,591 | 1,834 |

The worker, title and late-parent windows are contiguous slices of tokenized histories from the validated Tule run. The opening uses the original Ollama prompt and recorded next 32 IDs. Each historical generation interval is assigned to its nearest measured context length. Tule's reconstructed positions agree with the complete forward log exactly. Position counts · Additional tape provenance

## What the stock GPU actually executed

The stock operator logger reports shapes and fused operation names. To distinguish identical-looking elementwise operations belonging to different parts of the model, the diagnostic run tagged tensors by their constructor in the installed libllama and associated the Vulkan query intervals with graph nodes. The 11,000-token worker produced 54 graphs and 386,754 query intervals. The 18,432-token parent produced 68 graphs and 487,358 intervals. Three independent checks aligned flash attention, convolution and expert routing with the stock logger within every graph. Source tags resolved 99.67% and 99.69% of decode GPU time, respectively.

| Stock GPU work, ms per generated token | 11,000-token worker | 18,432-token parent |
|---|---:|---:|
| Attention including its projections, clipping and input normalization | 17.02 | 19.19 |
| Of which the attention builder, including flash attention | 4.04 | 6.01 |
| Routed expert body | 11.98 | 12.02 |
| Loop feedback controller | 3.93 | 3.94 |

The second row is part of the first. Ollama's profiled 11k output head cost 2.30 ms and Tule's 2.31 ms. The worker's Tule routed expert device graph took 13.56 ms. The stock expert body includes 9.38 ms of gate/up and down matrix operations as well as routing and activation work. Individual fusions and placement of normalization differ across engines. The per-operation stock logger inserts extra Vulkan barriers. On the pinned opening, enabling it increased Ollama's decode timer from 39.00 to 46.37 ms per row. Enabling Tule's timestamps increased its timer from 61.56 to 69.62 ms. The separate clean runs and kernel driver counters below provide the elapsed-time comparison.

The corrected CPU feedback timer measured the 11k Tule controller projections at 5.51 ms, constructing and normalizing their inputs at 0.27 ms, and blending results at 1.59 ms. Previously all three were charged to the enclosing feedback timer. Ollama performs its controller work on the GPU. Its separate prior-pass message mixing belongs with residual operations when comparing the two graphs. The diagnostic output checked every float in all 33 Tule score rows against the corresponding unmodified run.

## Where a worker token stalls

A process-local Vulkan layer counted host API calls during 32 forced forwards on the 11k worker. Tule issued 3,104 queue submissions and 3,104 semaphore waits, or **97 submissions and 97 waits per token**. Ollama issued 2,336 submissions and 32 fence waits, or **73 submissions and one wait per token**. Tule's own resource counters independently recorded 97 activation readbacks per token, 2.59 MiB downloaded and 4.19 MiB uploaded. The 48 layer visits each read back attention and expert results. The final vocabulary readback accounts for the 97th. Each token retains these dependencies even with all weights resident.

In this capture Tule spent 38.34 ms per row inside semaphore waits and 1.90 ms inside queue submissions. Ollama spent 7.57 ms inside fence waits and 12.52 ms inside submissions. The driver may block in either call. These durations contain concurrent GPU work. Subtracting them from the task wall or calling their difference recoverable CPU time would double count. All Vulkan host call counts and durations

| 11k worker, GPU interval across all layer visits | Tule, ms/token | Ollama, ms/token | Tule minus Ollama |
|---|---:|---:|---:|
| IQ4 gate/up | 5.99 | 5.32 | +0.68 |
| IQ4 down | 3.86 | 2.79 | +1.06 |
| Q8 gate/up | 1.10 | 0.85 | +0.24 |
| Q8 down | 0.55 | 0.42 | +0.14 |
| 40 sliding-window attention cores, including Tule reduction | 2.13 | 1.19 | +0.94 |
| 8 full-context attention cores, including Tule reduction | 1.99 | 2.11 | −0.11 |
| Output head | 2.31 | 2.30 | +0.01 |

There are 44 IQ4 and four Q8 expert visits per generated token. Tule fuses activation with gate/up, while Ollama accounts for part of the activation separately. Kernel edge definitions matter at tenths of a millisecond. The sliding-window core difference remained approximately 0.94–0.95 ms at all three long contexts. The full-context difference ranged from −0.88 to +0.83 ms. All contexts and quantizations · Flash kernel geometry and grouping checks

The final worker diagnostic timed the issuing Rust thread separately from wall time. It ran in 60.74 ms per token against 60.82 ms in the original control and preserved all 33 score rows byte-for-byte. The issuing thread used 18.21 ms of CPU per token. This excludes the other seven Rayon workers.

| Worker operation, ms/token | Attention wall | Attention issuing CPU | Experts wall | Experts issuing CPU |
|---|---:|---:|---:|---:|
| Finish command encoding and submit | 3.56 | 3.58 | 2.74 | 2.75 |
| Map readback and wait for the device | 18.76 | 0.80 | 18.25 | 0.64 |
| Consume and unmap returned buffer | 0.08 | — | 0.14 | — |
| Other work within the phase | 2.81 | 2.78 | 0.97 | 0.94 |
| Whole phase | 25.21 | 7.24 | 22.10 | 4.48 |

These are 48 attention and 48 expert command buffers per token. Command encoding and submission alone used 6.30 ms of elapsed time across these phases. Most of the 37.01 ms spent mapping and waiting occurred while the issuing thread was asleep, including time when the GPU was doing required work. The elapsed time after mapping to consume the results was just 0.22 ms. The submission and mapped-buffer boundaries are concrete places to remove round trips. Wall and thread CPU clocks sampled at adjacent boundaries can differ slightly. Nested wall and thread CPU measurements

## Replay versus observed workload

| Context | Tule clean ms/forward | Ollama clean ms/forward | Difference |
|---|---:|---:|---:|
| 400 | 57.84 | 35.10 | +22.74 |
| 11,000 | 60.82 | 38.97 | +21.85 |
| 13,697 | 61.77 | 39.44 | +22.34 |
| 18,432 | 61.93 | 40.66 | +21.27 |

Applying each measured forward cost to the actual number of live generation intervals in its context group predicts a **187.89 s** decode difference. On Tule's mix of requests the measured rate penalty is **213.72 s**. Ollama's additional and differently distributed intervals offset **25.83 s**. This leaves **4.69 s** between the reconstructed result and the observed **192.58 s** decode difference. This is a four-context model with 32 measured forwards at each point. The live prompt histories, expert choices, sampler and serving work vary across turns. The source-tag, Vulkan API, issuing-thread and driver measurements answer different questions and overlap in time.

Adding the observed 12.76 s prompt difference and 2.11 s outside the engine timers yields 202.76 s of the 207.45 s wall gap before this model residual. The matched 8-thread, 512-batch opening independently measured 48.13 s versus 33.50 s for the cold prompt and 61.56 versus 39.00 ms per forced decode row. The one cold opening's 14.63 s prompt difference does not transfer directly to the entire cache-reusing live task. Per-context comparison and model

## GPU queue accounting across the four workloads

We took Linux amdgpu per-client engine counter snapshots before and after each synchronized decode window with GPU timestamp profiling disabled. Duplicate file descriptors sharing a DRM client ID were counted once. The active engine counter was gfx for Tule and compute for Ollama. The remaining forward time includes CPU work, submission, and gaps between scheduled jobs. These counters track driver-accounted engine time, including stalls within a scheduled job.

| Context | Tule scheduled GPU, ms | Ollama scheduled GPU, ms | Tule remaining forward wall, ms | Ollama remaining forward wall, ms |
|---|---:|---:|---:|---:|
| 400 | 33.46 | 34.22 | 24.35 | 0.78 |
| 11,000 | 35.67 | 37.50 | 24.53 | 1.45 |
| 13,697 | 37.35 | 38.19 | 25.22 | 0.80 |
| 18,432 | 36.86 | 39.59 | 24.85 | 1.08 |

On Tule's 9,775-interval mix the counters project **229.47 s more outside scheduled GPU time** and **17.18 s less in scheduled GPU time**, for a 212.29 s same-work difference in the driver-accounted replay. Different live interval counts and contexts reduce it by another 25.61 s, giving 186.68 s versus the measured live decode difference of 192.58 s. The independent clean-forward model above produced 187.89 s. These comparisons do not establish that changing Vulkan queue families will change performance. Per-client driver measurements

Scaling the instrumented kernel differences by that same Tule interval mix gives about 13.94 s for attention projections, 8.69 s for core attention and reduction, 6.65 s for IQ4 gate/up and 10.38 s for IQ4 down. The row sums describe selected profiled operations. Other GPU operations favor Tule, and instrumentation changes synchronization; these operation estimates cannot be added to the unprofiled wall difference. The strongest optimization target from these measurements is the per-layer dependency that returns to Rust between attention, expert and residual operations. A successful change should reduce the number of waits and the measured unscheduled duration while preserving the score rows and improving the clean worker replay.

## Reproducibility and changes

The replay used the measured serving commit and recorded the concrete model, executable or library hashes, environment and timing boundaries. Production commit `6157758` fixes CPU feedback phase reporting and explicitly marks success or interruption on each forward. A cancellation regression check emitted a three-row interrupted attempt and successful fixture forwards with distinct status values. The updated live summarizer also recognizes the early-cancellation signature in this older trace. The Vulkan-feature library suite passed 190 tests with 40 ignored, and the CPU-only suite passed 172 with seven ignored. The release executable built successfully.

[Independent bug review](independent-review.md) · Tule traces and probes · Ollama traces and probes · Token tapes, DRM and Vulkan host probes, raw traces, tests and accounting scripts · Archive checksums
