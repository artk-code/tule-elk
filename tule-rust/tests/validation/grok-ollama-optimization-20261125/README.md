# Grok three-language benchmark on Radeon 8060S

The final Tule release, `a66aabd`, passed C, C++ and Rust in 82.61 seconds using `--glm-tool-format ollama` and the native sampler. Stock Ollama 0.40.14 passed in 78.72 and 59.94 seconds. Each run started a fresh server, Grok session and working directory. Task times exclude model load and warm-up.

| Build and serving settings | Programs passing | Task seconds | Primary Grok requests | Generated tokens in primary requests |
| --- | ---: | ---: | ---: | ---: |
| Stock Ollama, two runs | 3/3 each | 78.72, 59.94 | 8, 3 | 2,117, 1,373 |
| Tule parity commit `7a0d4ae`, native defaults | 2/3 | 445.65 | 34 | 9,345 |
| Tule, tool declaration change alone | 3/3 | 96.63 | 4 | 1,712 |
| Integrated Tule `cdcb8ba`, native defaults | 3/3 | 224.57 | 18 | 5,006 |
| Integrated Tule, Ollama tool format | 3/3 each | 81.42, 83.02 | 4 each | 1,712 each |
| Integrated Tule, Ollama tool format and sampler | 3/3 | 228.82 | 23 | 5,446 |
| Final Tule `a66aabd`, Ollama tool format | 3/3 | 82.61 | 4 | 1,712 |

All runs used the same GLM-4.7-Flash Q4_K_M weights, 202,752-token context, Grok client, seed 1234, and byte-identical first request with all 24 tools. The archived validator independently compiled the untouched C, C++ and Rust files and compared their output byte for byte with the expected 100 lines. The parity build's Rust file printed an extra blank line. Both Ollama trials wrote identical source files, then took different numbers of follow-up turns.

## What changed

The first GLM request rendered to 11,155 tokens with native tool declarations and 9,907 with Ollama-style declarations. With the native sampler, Grok's first action changed from launching three workers to writing three source files. The compatibility format omits some constraints from the model's view, including numeric bounds. Tule validates tool calls against the complete original schemas in both modes.

The new Strix Halo attention kernel accelerates longer single-token decode with packed F16 KV. At 9,906 keys, the isolated attention stage dropped from 308 to 97 microseconds per layer. All 2,478,080 full-model logits checked across 16 positions were bit-identical to the parity implementation. The fixed-prompt throughput trials use an identical 9,906-token input, 128 generated tokens, and a separate fresh KV cache for each Tule trial. Ollama reported two cached input tokens.

| Build | Median prompt tokens/s | Median generated tokens/s |
| --- | ---: | ---: |
| Stock Ollama | 401.62 | 45.26 |
| Tule parity commit | 364.82 | 27.92 |
| Final Tule | 359.21 | 37.50 |

Final Tule decode throughput rose 34.3% over the parity build. The sampled output was byte-identical between those two builds in each of the three fixed-length trials.

The optional `--glm-sampler ollama` profile retained the same candidates as stock Ollama on all 40 recorded score vectors. Tule uses its own seeded random draw. With this profile and the shorter declarations, Grok again launched three workers on the first turn.

The final release also fixed raw-text tokenization. This GLM checkpoint has no beginning-of-sequence token. Tule now honors the GGUF setting and tokenizer default for plain completions, raw CLI prompts and text embeddings. All six reference tokenizations matched stock Ollama. The real completion and embedding checks passed on the machine.

The machine-readable results include exact releases, model and request hashes, fixed-prompt rates, source hashes, sampled VRAM, test counts and evidence digests.

## Follow-up attention kernel trace

The three kernel changes in `a20f68e` raised decode on the same Grok prompt from 37.53 to 40.23 tokens/s in three interleaved trials per Tule build. A fresh stock Ollama run delivered 45.49. At about 10K cached tokens, stock Vulkan dispatched a 1 × 64 attention tile, with four splits per head. Tule used a 16-key inner tile and 48 splits shared across four heads. Profiling attributed 1.03 ms/token of the initial gap to the cache scan and 1.19 ms to six attention projections. After the changes, those differences were 0.28 and 0.27 ms. Prompt throughput was 365.15 before and 365.82 after.

In a separate same-token replay the combined kernels raised Tule from 41.48 to 48.46 tokens/s at 2,048 cached tokens and from 21.80 to 26.19 at 32,768. Stock reached 57.95 and 27.71 at those lengths. Beyond the first Grok prompt the replay extends the context with recorded transcript IDs. The real Grok task took 78.95 seconds, and the independent validator accepted the same C, C++ and Rust source bytes as the previous release. Kernel timings, driver counters and correctness checks

All 4,956,160 full-vocabulary logits in the combined before/after checks were bit-identical. The boundary replay independently checked every logit as the packed short path switched from one to two heads per workgroup. The rebuilt executable from test-only commit `d0368b6` also passed all three Grok programs in 78.52 seconds.

## Full-prompt wall time and VRAM

Three fresh scored runs per engine and one additional profiled run per engine all passed the original C, C++ and Rust validator. The table gives medians for the six scored runs. Each run's score is its validated task wall seconds multiplied by its peak sampled device VRAM in GiB. The relative score uses Ollama as 1.000×. Lower is better.

| Engine | Task wall | Peak device VRAM | Peak GTT | Wall × peak VRAM | Relative score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tule | 78.59 s | 14.64 GiB | 9.80 GiB | 1,150.71 GiB·s | 0.684× |
| Stock Ollama | 59.15 s | 28.45 GiB | 0.36 GiB | 1,682.50 GiB·s | 1.000× |

In the median-score pair, the opening call accounted for 6.06 seconds of Tule's 19.45-second wall-time gap. The remaining task took 13.38 seconds longer. Tule made three follow-up calls generating 657 tokens, and Ollama made two generating 291. The median time to first nonempty output on the opening call was 54.04 s for Tule and 24.54 s for Ollama. Tule buffered tool-enabled output until generation finished.

Across 77 full batches of the opening prompt, mean total GPU time was 342.83 ms per 128 tokens on Tule and 322.27 ms on Ollama. Feed-forward gates and down projections took 196.47 and 153.23 ms respectively. The cache scan took 79.65 and 133.85 ms. In the first 128 single-token steps the sampled scan took 6.74 and 6.53 ms, out of 23.22 and 22.60 ms total GPU time. Tule timed every sixteenth single-token position and Ollama timed every graph. The separate profiled tasks took four and eight model calls respectively. All six scored runs took four calls on Tule or three on Ollama.

The archive contains both individual and aligned Perfetto timelines, original server GPU logs, per-operation graph records, HTTP stream timestamps, VRAM and DRM samples, generated sources from the profiled runs, validation results and per-file SHA-256 checksums. Scored runs and build identities · Full trace archive

## Streaming and tool follow-ups

With `d84edd1` and `--glm-tool-stream call`, Tule sent genuine GLM reasoning at 26.94 s, assistant prose at 39.84 s and the three complete, validated writes at 45.06, 49.73 and 54.05 s. These are medians over three fresh Grok runs. The previous binary sent prose and all three calls together at 52.50 s in a matched control. The current default batch mode sent prose at 39.81 s and the full batch at 53.95 s. All trials passed the independent C, C++ and Rust validator.

Tule's per-call trials took 78.47 s at the median, with 14.64 GiB of peak VRAM, 9.80 GiB of GTT and 17.51 GiB of whole-machine Linux RAM in use. Fresh stock Ollama took 78.89 s at the median, with 28.45 GiB of VRAM, 0.36 GiB of GTT and 8.42 GiB of Linux RAM in use. Their wall × peak VRAM scores were 1,149.19 and 2,244.15 GiB·s respectively. The relative score was 0.512×. Ollama took three calls in its 58.90 s run and eight calls in each of the two longer runs. Ordinary Grok used four calls on Tule and retried two compiler commands.

A diagnostic Grok client that resubmitted the model's reasoning with its original tool calls passed in a median 71.33 s and used five shorter model calls. All three compiler commands succeeded on the first attempt in all three trials. The original Grok client drops this field. The real API probes additionally cover text-part tool results, removed declarations, reversed results, two forced Responses batches, and mixed prose and parallel writes. Per-run measurements, API tests and build identity · Event and memory traces

## All-device VRAM comparison

The all-device release reported 17.70 GiB of device weights and zero host weight bytes. The mixed release placed 8.00 GiB in VRAM and 9.70 GiB in GPU-mapped system RAM. All-device Tule completed the full task in a median 77.37 s across three runs, with a 24.37 GiB VRAM peak and 7.76 GiB peak Linux RAM use. Mixed Tule took 78.47 s with 14.64 GiB and 17.51 GiB respectively. The three interleaved stock Ollama runs took a median 71.79 s with 28.45 GiB of VRAM and 8.40 GiB of Linux RAM. All nine tasks passed the three-language validator. Their relative wall × peak VRAM scores were 0.923× for all-device Tule, 0.563× for mixed Tule and 1.000× for Ollama.

On a fixed 9,906-token prompt with 128 generated tokens, all-device Tule reached 369.70 prompt tokens/s and 41.32 generated tokens/s. Mixed Tule reached 362.70 and 40.50 respectively, and stock Ollama reached 401.22 and 45.34. Both Tule placements used the same 96 GiB ceiling in this replay and generated identical bytes in all six native trials. All runs, placement counters and throughput · Detailed traces

## Numbered memory profiles

Each row below is a full Grok test of release `7ac15a2` with `--memory-profile` as its only memory flag. All three used the resident Vulkan graph. The independent validator accepted all 100 output lines from each C, C++ and Rust program.

| Memory profile | Weights in VRAM | Weights in system RAM | Peak device VRAM | Peak Linux RAM | Task wall |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 · max-vram | 17.70 GiB | 0.00 GiB | 24.37 GiB | 7.75 GiB | 77.25 s |
| 2 · balanced | 8.85 GiB | 8.85 GiB | 15.61 GiB | 16.64 GiB | 78.50 s |
| 3 · max-system | 4.30 GiB | 13.41 GiB | 11.03 GiB | 21.19 GiB | 80.39 s |

The same binary generated text on a second Llama checkpoint in all three Vulkan presets and with max-system on the CPU. A 4 GiB VRAM ceiling exercised the GLM projection-cache fallback. The Vulkan and default Rust suites passed 140 and 131 tests respectively, and the Python suite passed all 41. Both the vendor-driver build and its combination with Vulkan compiled. Exact placement and test receipts · Stream, memory and validation archive

## Responses routing and compiler repair

The earlier standalone opening replay read a proxy record captured before date normalization. November 25 and November 24 differ in one of 9,907 input tokens. On November 24, Tule’s Responses and Chat interfaces returned the same three source files and all passed. On November 25, both interfaces produced identical Rust with five compiler type errors. The result reproduced with zero and 52 cached prompt tokens. The replay now verifies the actual scored request’s SHA-256 before using it.

Commit `11819c8` forwards native GLM reasoning in typed Responses events and accepts it back with tool outputs. It accepts Grok’s optional reasoning selectors, includes the tool name in the final argument event, and configures the session-title helper to use the benchmark model. In a real local Grok session the title and all seven coding requests completed through Responses. The model replaced the faulty Rust file and the independent validator verified 100 lines and 413 bytes per language. The task took 112.57 seconds. Grok closed a later dashboard-summary stream on exit. A direct replay of that request completed. Three versions of the OpenAI Python SDK successfully reconstructed the full mixed opening.

In the separate write-only repair, the harness now reports the first incorrect output line when compilation and execution succeed. Six automatic attempts on Tule still produced incorrect stdout. Ollama repaired the original source on attempt two. An explicit request for a fresh safe Rust implementation passed on attempt one for both engines. The release passed 142 Rust tests with Vulkan, 133 with default features, and all 41 Python tests. Run results and source hashes · Requests, raw streams, compiler output and replay scripts

## GLM Rust repair follow-up

The final native build repaired the recorded Rust program in two writes and 28.60 seconds. A matched stock Ollama run took five writes and 59.02 seconds. Their peak device VRAM was 9.16 and 28.44 GiB respectively, for a relative Tule wall × VRAM score of 0.156×. The complete Grok client also generated passing C, C++ and Rust on the first batch of writes in an 83.10-second task. Its source and final response still missed two of the original prompt’s style instructions. Stock’s matched full-session retry returned reasoning only at its 16,384-token limit. Grok exited after 470.17 seconds with all three sources missing. [Repair and full-session results](rust-repair.md) · Per-turn measurements · Checksummed trace archive · [Replay the fixtures](repair-fixture/README.md)
