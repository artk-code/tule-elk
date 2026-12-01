# Inkling prompt scheduling on Radeon 8060S

The test uses the Inkling 2 Mini GGUF with SHA-256 `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4`. The opening consists of the same 13,697 input IDs in every run. Each process preloads the model on an idle, exclusively benchmarked GPU, starts a fresh session, measures prompt evaluation, and consumes one forced continuation for a second full score row. Each Tule score comparison covers all 200,058 F32 vocabulary values per row. Each router mode has its own pre-change reference. Stock uses the Vulkan libraries from Ollama 0.40.18, the native batch of 512 and 16 CPU workers. Tule uses its native batch of 1,024 and eight CPU workers, including a separate last-prompt-token evaluation. The process-wide resource clock includes startup. The headline prompt clock begins after preload.

## Matched opening

Median of two fresh processes per engine and router mode. The multiplier uses Ollama’s median prompt wall × peak driver VRAM as 1.00×.

| Configuration | Wall s | GPU scheduled s | Outside GPU s | Issuing CPU s | Driver GiB | Linux GiB | GiB·s | Multiplier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ollama | 33.35 | 33.22 | 0.12 | 11.82 | 21.04 | 11.52 | 701.75 | 1.00× |
| Tule, default router before | 42.90 | 25.23 | 17.67 | 12.63 | 17.73 | 13.27 | 760.81 | 1.08× |
| Tule, default router after | 37.42 | 25.81 | 11.62 | 9.84 | 17.87 | 13.50 | 668.72 | 0.95× |
| Tule, deterministic before | 42.68 | 25.47 | 17.22 | 12.05 | 17.73 | 13.19 | 756.96 | 1.08× |
| Tule, deterministic after | 37.15 | 25.86 | 11.29 | 9.39 | 17.87 | 13.21 | 663.82 | 0.95× |
| Tule, deterministic with shared current | 36.83 | 25.98 | 10.86 | 8.40 | 17.88 | 13.74 | 658.74 | 0.94× |
| Tule, fast with shared current | 36.10 | 25.73 | 10.38 | 8.53 | 17.88 | 13.21 | 645.79 | 0.92× |

The default-router gap fell from 9.55 to 4.08 seconds, recovering 57.3% of the deficit. Outside-scheduled time fell by 6.06 seconds, while scheduled GPU time changed by +0.58 seconds. Driver VRAM changed by +0.13 GiB. Stock retained a wall-time lead in both modes.

The opening went from 2,113 to 1,105 readbacks. Across the whole prompt, logical host-to-device uploads went from 40.47 to 29.47 GiB and device-to-host reads from 25.20 to 11.22 GiB.

## Which changes helped

| Default router, cumulative unless stated | Opening s | Runs |
|---|---:|---:|
| Original GPU paths | 42.90 | 2 |
| Keep attention output resident through expert input | 42.09 | 2 |
| Also convolve expert output on device | 41.29 | 1 |
| Also collect attention and expert checkpoints together | 41.06 | 2 |
| Also keep three feedback planes on device through attention, with lookahead | 38.29 | 2 |
| Also retain the fourth feedback plane for experts | 37.42 | 2 |
| Original schedule with 16 CPU workers | 43.67 | 2 |
| Tail experiment with 2,048-token batches | 53.52 | 1 |
| Complete schedule with 512-token batches | 40.39 | 1 |
| Experimental shared-current path | 36.10 | 2 |

Intermediate settings had different repeat counts and some timing variation. The 2,048-token tail trial also changed score bytes. The 512-token complete trial also ran slower than the 1,024-token setting. The measured preset keeps 1,024-token batches.

## Remaining time

Across the traced 13,696 multi-row tokens, the three exclusive issuing-thread wall scopes took 14.66 seconds for attention through experts on ordinary visits, 11.10 seconds for the feedback-to-attention path and 6.91 seconds for feedback into experts. CPU-side residual work accounted for a separate 3.01 seconds. These scopes include time waiting for the device. GPU dispatch timestamps attributed 7.05 seconds to expert gate/up, 3.79 to expert down and 6.05 to the attention scan. Adding those dispatch times to the host scopes would double-count execution. Grouped wall and GPU timings

With shared current enabled, the deterministic router took 36.83 seconds (62.7% of the original Ollama gap recovered). A single upload per eligible local feedback visit saved 4.70 GiB of logical host staging relative to the bridge alone. The setting preserves the full score rows for this router mode.

With shared current enabled, the fast router took 36.10 seconds (71.1% of the original Ollama gap recovered). A single upload per eligible local feedback visit saved 4.70 GiB of logical host staging relative to the bridge alone. The setting preserves the full score rows for this router mode.

One 38.01-second deterministic shared-current repeat overlapped a release compilation. The table preserves that sample. A third run with compilation excluded took 36.08 seconds. Across all three deterministic trials, the median was 36.08 seconds. Repeat-level comparison

CPU sampling of the submitting thread recorded 9,285 samples during 9.37 CPU seconds. Its largest instruction-address groups were libc.so.6 83.7%, complete-probe 14.0%, libvulkan_radeon.so 2.1%. Of all samples, 6,032 (65.0%) landed in the resolved libc copy/move implementation and 814 (8.8%) in the fill implementation. The timer reported 42,500 overruns. The sample estimates instruction distribution on one thread only. Instruction samples

## Correctness and live serving

Both modes reproduced every logit byte in all 33 worker rows, including the prompt and 32 forced continuations. Both reproduced the rewind scores and forked continuation from a fresh evaluation. The CPU library suite passed 174 tests, and the Vulkan suite passed 195 library tests and one integration test. Dedicated hardware checks covered the convolution, normalization, deferred checkpoint packing and consumer fallback. Worker and fork receipts

Grok completed the deterministic workflow. The independent validator compiled and verified 3/3 programs. It took 554.23 seconds, generated 11,886 tokens and peaked at 21.55 GiB driver memory and 17.84 GiB whole-machine Linux memory. Its eligible score was 11,943.66 GiB·s.

Twenty-one chat streams completed. A final dashboard-summary client disconnected after the HTTP 200 headers. The initial GET to the service root returned HTTP 501. The harness recorded a successful agent exit and no active request at drain. The previous deterministic workflow took 584.30 seconds for 9,757 generated tokens. Two completed stock Ollama workflows on this fixture took 372.45–421.57 seconds and scored 8,105–9,169 GiB·s. Live serving includes agent choices, tool use, cache reuse and generated length. New validation receipts · New live result · [Prior real workflows](../inkling-router-numerics-20261127/README.md)

The shared-current variant also passed the 33-row worker and the fork/rewind checks independently in each router mode. Shared-current qualification

Grok completed the workflow with shared current and deterministic routing both enabled. Independent validation passed 3/3 programs. Task wall was 392.01 seconds, with 6,586 reported completion tokens, 21.55 GiB peak driver VRAM, 19.31 GiB peak Linux RAM and a wall × VRAM score of 8,447.87 GiB·s. Shared-current live result · Generated sources and independent validator

## What the user sees on opening

Grok starts two requests concurrently. The system-title request uses a forced tool. The 13,697-token task opening has 24 tools, and its effective HTTP body was identical across engines. The three historical stock runs and two bridge runs each returned eight reasoning deltas and one tool call. None of those five openings returned plain-text prose in that response. Grok ran the tool, then continued on another model turn. Time to the first printed sentence depends on the subsequent reasoning and tool choices.

| Live workflow | Main first reasoning s | First tool starts s | First printed prose s |
|---|---:|---:|---:|
| live-ollama-a | 38.91 | 42.04 | 67.26 |
| live-ollama-b | 37.83 | 40.96 | 51.91 |
| live-ollama-c | 37.83 | 40.96 | 54.84 |
| live-deterministic | 40.74 | 45.28 | 352.74 |
| live-shared-deterministic | 39.54 | 44.02 | 84.65 |
| live-opening-deterministic | 39.25 | 43.75 | 51.58 |

HTTP latency starts when the proxy receives the request. The tool and stdout clocks start when Grok starts the turn. The earlier bridge run’s first printed message came from a worker. Per-request HTTP and client clocks

The submitting-thread profile for shared current separately sampled only the libc copy/move and fill instructions and recorded their return addresses. Among 5,842 leaf samples, 2,413 returned to feedback upload staging, 974 to the Vulkan queue write, and 928 to residual mixing. These counts identify copy sites rather than assigning elapsed wall seconds. Resolved copy/fill callers

The attention scaling trace compared 1,024-token blocks within one prompt. Sliding-window attention core time grew from 0.189 s at position 1,024 to 0.191 s at 12,288. Global attention grew from 0.050 s to 0.544 s across the same positions. A single global query attends to the preceding sequence, giving quadratic work across a full prefill in those layers. A fixed sliding window limits work in local layers. Global attention is a genuine long-context cost. Absolute speed at million-token lengths has not been measured on this fixture. Measured scaling · Per-layer cache hypothesis and coverage

Exclusive two-request replays ran in control, candidate, candidate, control order. The validated title call fell from 15.99 to 3.50 seconds. The isolated title took 3.54 seconds. The parent’s first reasoning moved from 39.66 to 39.43 seconds, and its complete first tool call moved from 44.12 to 43.89 seconds. Text and function arguments hashed identically in every replay. The server grants a forced Inkling tool call at most 48 decoded tokens or three elapsed seconds before rejoining ordinary rotation. This applies to streaming requests with at most 1,024 prompt tokens and a 128-token output limit. A switch named `TULEELK_INKLING_SHORT_TOOL_BURST` overrides the bridge preset for this policy. Paired title and main-task receipts

On the isolated attention tests, permuting query and shard dispatch axes added 2.79 seconds to the global kernels. Bypassing out-of-range relative-bias lookups saved 0.097 seconds in aggregate and increased late-block time. The measured production configuration retains its original attention layout. Kernel experiments

The release with bounded tool rotation completed 3/3 language validations. The agent finished with exit code zero. It reported 5,862 generated tokens, a task clock of 340.09 seconds, 21.34 GiB peak driver VRAM, 17.08 GiB peak whole-machine Linux RAM, and a resource score of 7,259 GiB·s. Final live result · Independent validator receipts

The final Tule workflow generated 5,862 tokens. The prior two completed Ollama runs generated 7,287 and 8,348 tokens. Tule’s final total resource score was 0.79–0.90× those two stock runs. The isolated fixed-token prompt still favored Ollama. Eighteen chat streams completed. The dashboard-summary client disconnected after receiving HTTP 200, and the idle GET at the service root returned HTTP 501. The agent exited normally and the harness recorded an empty request queue at drain. Final library tests passed 175 CPU cases and 196 Vulkan cases. The validated binary was built at `c774adc` with SHA-256 `059e97dc6368ab852df0f9baaeb7c4f76aa86831f185a07bd66da64b288fd2b1`.

An additional opt-in uses a bounded pool to copy large, disjoint feedback staging ranges, with a serial fallback from nested Rayon workers. It reduced the fixed opening from 36.10 to 35.54 seconds on the default router (two trials), and from 36.08 to 35.03 on the deterministic comparison (one candidate trial). The six candidate score rows matched exactly. The default-router resource score was 636 GiB·s, or 0.91× Ollama. This option is independently selected with `TULEELK_INKLING_PARALLEL_FEEDBACK_UPLOAD=1`. The 340.09-second full workflow used the serial upload setting. Dedicated copy worker trials and concurrency checks

The integrated copy-worker executable also replayed both real opening requests with deterministic routing and bounded tool rotation. The title arrived at 3.33 seconds, main reasoning at 37.88, and the main tool call at 42.30. The contents of both responses matched the scheduler controls. This binary was built at `b6af97e`, SHA-256 `033bc77555447828d004d7924311dba575f115853897631ddf6e0fc7ea3dccd2`. The integrated Vulkan library suite passed 197 tests. Integrated binary replay

## Activation ownership and recovery

On 336 prompt layer visits without recurrent feedback, Tule retains the raw attention projection in a request-owned Vulkan buffer. Device kernels perform the four-tap attention convolution, residual update, block mixing, FFN normalization, expert evaluation and final expert convolution. The host receives the new residual, packed KV and sparse raw convolution rows for each 128-token checkpoint in one map. The other 336 prompt visits use recurrent feedback. These visits pass three normalized feedback planes directly to the attention projections and pass the fourth normalized plane to routed experts. The next feedback message depends on the previous loop pass's frozen bank, which allows a worker to compute it while the calling thread submits the current layer. Device handles are private to a request. A declined consumer can recover canonical host rows and continue through the portable path.

This schedule activates on multi-row prompt work. Decode continues to use the existing single-token path. To reproduce the optimized configuration, set the flags below in the serving process environment and start Tule with `--backend vulkan --threads 8 --prefill-batch 1024 --ctx 32768`. Add `TULEELK_INKLING_SHARED_FEEDBACK_CURRENT=1` to select the shared-current variant. Set `TULEELK_INKLING_DETERMINISTIC_ROUTER=1` for deterministic local routing or leave it unset for the default router.

```sh
export TULEELK_INKLING_GPU_PREFILL=1
export TULEELK_INKLING_RESIDENT_ATTENTION=full
export TULEELK_INKLING_IQ4_PREFILL=matrix
export TULEELK_INKLING_Q8_GEMM=1
export TULEELK_INKLING_CPU_FEEDBACK=decode
export TULEELK_INKLING_PROMPT_BRIDGE=1
```

On the new preset, each of `TULEELK_INKLING_PROMPT_BRIDGE_TAIL`, `TULEELK_INKLING_PROMPT_BRIDGE_JOIN_MAP`, `TULEELK_INKLING_FEEDBACK_ATTENTION_BRIDGE`, `TULEELK_INKLING_FEEDBACK_FFN_BRIDGE` and `TULEELK_INKLING_FEEDBACK_LOOKAHEAD` can independently be set to 0 to isolate a stage. A single setting of `TULEELK_INKLING_PROMPT_BRIDGE=0` with no stage overrides selects the pre-change schedule.

## Reading the clocks

The Linux DRM counter measures the GPU time scheduled for the individual client's graphics or compute engine. Wall minus scheduled time includes CPU preparation and gaps between submissions. Issuing-thread CPU and GPU time can overlap. Driver VRAM and whole-machine Linux RAM also overlap on this integrated Radeon. Wall × VRAM uses the sampled absolute driver peak during the corresponding window. All measurements and score hashes · Per-mode medians · Probe sources, exact commands and raw clock boundaries
