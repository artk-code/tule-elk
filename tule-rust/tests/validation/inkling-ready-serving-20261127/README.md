# Independent Inkling serving on Radeon 8060S

**Clean pair 1.** The default candidate completed the fixed 640-token HTTP fixture in 32.536 s against 37.066 s with time-slicing, saving 12.2% of wall time. The two short followers completed in 8.74/9.63 s against 11.85/13.39 s. GPU scheduling accounted for 23.522 s against 24.490 s. The last 256 uncontended streaming intervals took 13.354 s against 13.643 s.

**Clean pair 2.** The default candidate completed the fixed 640-token HTTP fixture in 32.711 s against 37.002 s with time-slicing, saving 11.6% of wall time. The two short followers completed in 8.79/9.70 s against 11.84/13.31 s. GPU scheduling accounted for 23.554 s against 24.475 s. The last 256 uncontended streaming intervals took 13.377 s against 13.381 s.

## HTTP results

| Setting | Wall, s | tok/s | Driver GiB | Linux GiB | GiB·s | First SSE, s (9 / 11 / 12) | Request wall, s (9 / 11 / 12) | Paired experts / heads |
|---|---:|---:|---:|---:|---:|---|---|---:|
| Time-slicing, diagnostic profile | 36.935 | 17.33 | 19.79 | 13.78 | 730.9 | 1.37 / 3.08 / 4.52 | 36.93 / 11.76 / 13.26 | — / — |
| Two ready workers | 37.330 | 17.14 | 19.77 | 13.95 | 738.0 | 1.41 / 3.28 / 4.60 | 37.33 / 11.23 / 12.77 | — / — |
| Shared head submission | 36.391 | 17.59 | 19.77 | 14.25 | 719.3 | 1.46 / 3.48 / 4.87 | 36.39 / 11.88 / 13.04 | — / — |
| Paired Q8 head | 35.932 | 17.81 | 19.77 | 13.97 | 710.2 | 1.40 / 3.35 / 4.67 | 35.93 / 11.02 / 12.30 | — / 0 |
| Independent expert maps | 34.651 | 18.47 | 19.77 | 12.80 | 684.9 | 1.41 / 3.27 / 4.42 | 34.65 / 10.05 / 11.18 | — / 0 |
| Independent expert and attention maps | 33.311 | 19.21 | 19.77 | 12.77 | 658.4 | 1.44 / 3.24 / 4.15 | 33.31 / 8.84 / 9.65 | — / 6 |
| Paired experts and Q8 head | 34.151 | 18.74 | 19.77 | 14.00 | 675.0 | 1.41 / 3.18 / 4.22 | 34.15 / 9.93 / 11.01 | 2760 / 57 |
| Time-slicing, clean A | 37.066 | 17.27 | 19.77 | 14.03 | 732.6 | 1.42 / 3.20 / 4.74 | 37.07 / 11.85 / 13.39 | — / — |
| Single-worker prompt priority | 36.972 | 17.31 | 19.77 | 12.82 | 730.9 | 1.41 / 2.40 / 2.67 | 36.97 / 11.10 / 11.79 | — / — |
| Paired experts, clean | 33.764 | 18.95 | 19.77 | 12.76 | 667.4 | 1.43 / 3.25 / 4.34 | 33.76 / 9.75 / 10.70 | 4176 / 87 |
| Independent maps, clean | 32.658 | 19.60 | 19.77 | 12.79 | 645.5 | 1.40 / 3.25 / 4.16 | 32.66 / 8.77 / 9.68 | 0 / 2 |
| Default candidate A | 32.536 | 19.67 | 19.77 | 12.76 | 643.1 | 1.43 / 3.23 / 4.12 | 32.54 / 8.74 / 9.63 | — / — |
| Time-slicing, clean B | 37.002 | 17.30 | 19.77 | 13.93 | 731.3 | 1.43 / 3.22 / 4.76 | 37.00 / 11.84 / 13.31 | — / — |
| Default candidate B | 32.711 | 19.57 | 19.77 | 12.61 | 646.5 | 1.49 / 3.28 / 4.19 | 32.71 / 8.79 / 9.70 | — / — |

The first seven configurations use exclusive host-phase profiling. Subsequent rows use clean execution. All runs produced 512 / 64 / 64 tokens. Each worker reused 10,152 / 10,448 / 10,153 cached tokens respectively. The experimental paired expert configurations changed worker 9’s stream. Every other completed configuration preserved stream hashes and usage. The clean single-worker priority test independently reduced the later followers’ first output from 3.20 / 4.74 s to 2.40 / 2.67 s while group wall moved by 0.094 s.

## Admission and token parity

| Worker | Admission wait, stock / candidate (s) | Identical cached IDs | Identical generated IDs |
|---|---:|---|---|
| 9 | 0.0000 / 0.0000 | True | True |
| 11 | 0.2428 / 0.2455 | True | True |
| 12 | 1.4647 / 1.4925 | True | True |

## Session, cancellation and tool checks

The independent-session test used different prompt positions and different forced continuations. All 6,401,856 vocabulary scores across 32 forwards matched the sequential controls bit for bit on the default candidate.

Closing a queued connection produced 0 queued prefill calls and 0 early decode forwards. The active-disconnect trace recorded 1 in-flight decode forward after close. The probe after the active close completed in 1.269 s.

The native three-language validator observed 17 and 18 streamed tool-call finishes on separate candidate runs. Each produced and verified C, C++ and Rust programs. The control verified all three and returned 21 tool-call finishes.

The stock and default servers each returned the two concurrently requested named weather calls. The per-request function name, city argument, tool finish reason and usage were captured. The default Vulkan suite passed 193 library tests with 45 ignored. Its CPU suite passed 174 tests with seven ignored.

## How the fixture works

Each trial starts a fresh Inkling-2-mini Vulkan server on the Radeon 8060S, preloads weights and warms a 10,448-token prompt. Worker 9 requests 512 tokens. Its first nonempty SSE delta starts worker 11, and worker 12 starts 150 ms later. The followers each request 64 tokens. Their original prompts contain 10,439 / 10,518 / 10,503 tokens. All use the same sampler, seed and 32,768-token context.

Wall time spans the three requests and excludes warmup. First SSE includes visible reasoning. Linux RAM and driver VRAM overlap on this integrated GPU. The score multiplies wall by peak driver VRAM. DRM fdinfo counters measure scheduled GPU time directly around the request group. The final 256 SSE intervals start after both followers finish. The control and candidate alternate in the two comparisons. Other team trials used the shared GPU between these runs. Clean pair A uses the unmodified binaries. Both clean pair B binaries carry the same validation-only overlay for raw token IDs and FIFO admission time, excluding rendering and thread-pool handoff. Hashes use little-endian u32s.

## Why the default improves throughput

In `58b4900`, a Rust thread waits for a host mapping while holding the Vulkan mutex. In `661d382`, overlapping Inkling forwards each own their map destination. Each thread enqueues uploads, dispatches and the copy under the mutex, releases it, then waits on its own submission. Each request owns its KV, sampler and stream. Prefill still takes all execution permits. A single decoder uses the original buffer and fence with zero rendezvous delay.

Two workers activate automatically for the unbudgeted 2304-wide, 128-expert Inkling shape on Radeon 8060S RADV. Overlapping resident expert and full-attention reads may use the pool of up to three spare buffers. One resident slot or `TULEELK_INKLING_DECODE_WORKERS=1` selects single-worker scheduling. GPU timestamp instrumentation retains the original map path. In clean pair A the candidate retained 64 KiB more workspace. Encoded weights (17,116,410,528 bytes), device KV (2,697,101,312 bytes) and activation readback traffic (23,932,058,088 bytes including warmup) were identical.

## Batched kernel experiments

The Q8 output-head kernel took a median 2.679 ms for two rows versus 5.427 ms for two stock projections over 12 alternating trials. It preserved all 400,116 scores bit for bit. At most 128 pairs can form here, limiting its possible saving to 0.352 s. The original 400 µs rendezvous saw zero pairs. Independent attention and expert maps yielded six in the profiled run.

The paired-experts experiment `ac267fb` combined two independent routers, gate/up projections, down projections and rank reductions. It cut 2,811 readbacks and 205,145,280 uploaded bytes relative to independent maps. Aggregate per-thread expert intervals fell from 14.83 to 13.15 s, while “other” intervals rose from 0.83 to 3.94 s. The number above 10 ms rose from four to 204 after adding the first-layer rendezvous. These spans overlap between threads. Group wall rose by 0.84 s.

In the profiled run, the 512-token worker first diverged at streamed delta 241, changing “ strategy” to “ table”. In the clean ID replay, its first mismatch came at generated token 359 (150939 versus 150078). Both short streams matched. The opposite-rank paired-router fixture passed with Q8 and IQ4, but the full-vocabulary oracle failed on both sessions. The prototype applied its post-expert convolution and residual on the CPU.

Across 96 real layer visits, all 221,184 raw expert coordinates matched the original GPU result exactly. The CPU residual differed in 60,209 coordinates, including both first-layer outputs. Maximum absolute error was 3.05176e-05. Experimental reference `a1f30bb` restores the stock GPU convolution and residual. All 6,401,856 logits matched across concurrent sessions with 768 real paired expert dispatches. This reference adds a separate per-row submit and readback.

## Reproduction

Extract `replay.tar.gz`. The default, priority and batching configuration patches apply to `58b4900`. The experimental GPU residual repair applies on top of the batching patch. For each variant, build with `cargo build --locked --release --features gpu-vulkan --bin tuleelk` and run the captured requests.

```sh
python3 fixed-replay.py /path/to/tuleelk /path/to/new-trial \
    --model /path/to/inkling-2-mini.gguf --env TULEELK_INKLING_PROFILE=0
```

Each archived `launch.json` includes the full model blob name, binary SHA-256, command and launch flags. Apply `stream-trace.patch` and set `TULEELK_BENCH_STREAM_IDS=1` to record exact per-request IDs. The archive also includes both raw-score oracles and the diagnostic overlay used to compare paired and single expert results.

Per-request measurements and checks · SSE streams, GPU clocks, sampled memory and diagnostics · Replay tools, original requests and reviewable patches · Earlier fixed-arrival C-worker incident
