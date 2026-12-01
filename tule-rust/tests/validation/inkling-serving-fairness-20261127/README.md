# Inkling serving and parallel tool results on Radeon 8060S

The server previously held one inference permit until an entire response finished. On a captured three-language task a C++ worker generated 6,012 tokens. The C worker received first content after 480.22 s, lost its connection at 600.13 s and had to be restarted. The parent eventually verified all three programs. Original worker trace and validated sources

## The serving changes

Tule admits up to three resident Inkling requests by default, with one compute worker. An active decoder gives the next eligible request a turn after its first token and then every eight tokens. When a stream's output buffer is full it releases the worker while waiting for the client. Prompt processing has a separate FIFO permit. A new prompt yields to existing decoders at its original batch boundaries and publishes its shared host KV pages and convolution checkpoints before another prompt starts. Each request owns its sampler, mutable cache tail and stream. Prefix cache invalidation uses the original cache epoch. Cancellation is checked between logical Inkling layers during prefill and again after a parked decoder resumes. The measured build is `d00cd4f`.

`TULEELK_INKLING_SERVING_SLOTS=1` restores whole-request FIFO. Values 2 and 3 bound live sessions; other model architectures continue using one. `GET /capabilities` reports the limits and current occupancy.

## Replaying the 600-second incident

The final server replayed the three original worker payloads with expert handoff enabled. Requests 11 and 12 arrived 59.92 and 66.77 seconds after request 9. All three completed within their individual 600-second deadlines.

| Worker | First content | Completion | Generated tokens | Finish |
|---|---:|---:|---:|---|
| 9, initial C++ worker | 1.54 s | 425.56 s | 4,091 | Tool call |
| 11, first follower | 1.69 s | 266.91 s | 1,495 | Replay token cap |
| 12, C worker that previously timed out | 4.57 s | 258.17 s | 1,414 | Tool call |

The C worker previously waited 480.22 seconds for first content. In the replay it completed with over five minutes left on its deadline. The C++ worker ended its response naturally before its original 6,012-token length. Across all three streams the server produced 7,000 tokens, peaking at 20.13 GiB driver VRAM and 13.53 GiB whole-machine Linux RAM. Incident replay The next comparison fixes output lengths and checks content hashes to isolate the scheduler's effect.

## Fixed three-worker replay

The control and final server processed the same captured requests, prompts, cache warmup, seed and sampling profile. Request 9 started first and requests 11 and 12 arrived during its generation. Each stream produced the same content and cached the same number of prefix IDs across both Tule builds. The isolated Radeon processed each benchmark in turn.

| Time in seconds | Original server | Final server |
|---|---:|---:|
| Request 9, first output / completion | 1.88 / 32.97 | 1.48 / 42.76 |
| Request 11, first output / completion | 31.75 / 35.55 | 3.33 / 13.60 |
| Request 12, first output / completion | 37.16 / 40.97 | 4.97 / 15.33 |
| All 640 tokens, elapsed | 43.00 | 42.76 |
| Peak driver VRAM, GiB | 20.13 | 20.13 |

The long request shares decode time with both followers. Their earlier completion accounts for its later finish. These are single-run end-to-end measurements; the decisive change is waiting time. Complete fixed-work measurements · Distribution of intervals between streamed events

A separate overlap test started the 13,697-token opening after the first decode forward of a 40-token title request. This title streams a tool call at completion, so its first SSE content would be too late to trigger the overlapping request. The first fair scheduler, which held the worker through the entire opening prefill, completed the title in 50.52 s. Yielding at prompt-batch boundaries cut that to 16.59 s. The opening completed in 52.32 and 52.39 s respectively. Text, reasoning and tool arguments matched after excluding generated call IDs. The test used the final scheduler, before the unrelated tool-history rendering correction. An uncontended opening on the first fair build took 50.17 s against 50.75 s on the original; both emitted the identical 83-token tool call. Mixed prefill and decode · Uncontended opening

A separate socket-close test filled the three live slots and disconnected a waiting request. The abandoned request performed zero prompt forwards. Closing an actively decoding stream left one forward in flight. A subsequent request finished in 1.36 seconds.

## Tool-history and host-side optimization review

- In captured request 21 the parent asked for the C, C++ and Rust files. Parallel replies arrived C++, C, Rust. The Inkling template labels all three results with the same function name and omits call IDs. Tule now orders complete, contiguous result groups by their unique matching call IDs when the assistant invoked the same function more than once. The change is local to Inkling rendering. External API history, incomplete and ambiguous groups, and distinct-name calls preserve their previous behavior. The corrected 17,532-token prompt matched an independently reordered reference byte for byte. After replaying that exact request, the parent issued the compile-and-verify command; its earlier live action had swapped correct files. The frozen replay captured the command without executing it. Renderer verification · Model reply and tool arguments
- At the checkpoint's top-k of 50, exact bounded candidate selection took 103 µs per 200,058-logit row versus 447 µs on the full-scratch path. Six sweeps of 129 captured scoring rows produced identical seeded tokens. The fast path has at most 100 candidate entries. Sampler measurements
- Inkling's logit softcap of 30 applies independently to every vocabulary element. Partitioning large rows into independent chunks for the eight CPU workers took 185 µs per row versus 723 µs. The inputs approximate pre-softcap scores by inverting the saved post-softcap values. All transformed values agreed. These host microbenchmarks have separate clocks from the serving measurements. Softcap measurements

The final release library suite passed 190 tests with Vulkan features (40 hardware/other cases ignored) and 172 CPU-only tests (seven ignored). Three normal-entry-point native decoder tests passed. The separate chat-render integration fixture requires external tokenizer configuration and was skipped in that run; the actual checkpoint and captured parent history were rendered directly for the comparison above.

## Live Grok three-language benchmark

The final server completed the parent and worker task in 722.86 seconds. The parent inspected the sources, compiled them and checked the output against an independent reference. The external validator separately compiled and ran C, C++ and Rust and verified all 100 output lines from each. The proxy recorded a client disconnect after about 5 ms on request 24. The three language workers finished within their deadlines.

| Build | Verified | Wall, s | Peak driver VRAM, GiB | Peak whole-machine Linux RAM, GiB | Wall × peak VRAM, GiB·s | Score vs Ollama | Reported output tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ollama, previous run | 3/3 | 515.40 | 21.80 | 15.15 | 11,234 | 1.00× | 10,514 |
| Tule, previous default | 3/3 | 588.77 | 22.16 | 16.44 | 13,045 | 1.16× | 7,428 |
| Tule, previous expert handoff enabled | 3/3 | 1,127.80 | 23.32 | 18.02 | 26,301 | 2.34× | 14,034 |
| Tule, initial serving fix | 3/3 | 741.88 | 22.22 | 17.37 | 16,484 | 1.47× | 9,856 |
| Tule, final serving and renderer fixes | 3/3 | 722.86 | 22.31 | 16.86 | 16,129 | 1.44× | 9,798 |

Lower scores are better. Driver VRAM and Linux RAM overlap on the integrated GPU. The two new live runs used Tule's default expert handoff setting. Full-agent outputs and turn counts varied. The final run generated 2,370 more tokens than the previous default Tule run and took 134.08 seconds longer. At the final run’s measured 61.8 ms per single-row forward, 2,370 extra forwards represent roughly 146 seconds of model compute. The matched 640-token replay above measures scheduling directly. Final live validation · Intermediate validation

Across 9,798 single-row forwards, attention used 257.15 seconds, experts 217.98 seconds and loop feedback 80.59 seconds. Across the 48 multi-row prompt batches, attention used another 39.82 seconds and experts 36.59 seconds. These are Tule’s exclusive phase timings. A matched Ollama phase trace would be needed to assign the remaining cross-engine gap to any one kernel.

Complete server disconnect test · Compressed HTTP, server, memory and validation traces · Trace checksum
