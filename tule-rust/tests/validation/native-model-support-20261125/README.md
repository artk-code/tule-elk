# Native Inkling, Qwen and Mixtral on the Radeon 8060S

Tule Elk began with a native Rust decoder for dense Llama in `7623480`. The GLM-4 MoE Lite implementation added in `7254b7a` has its own attention layout and expert graph. Inkling 2 Mini uses a third design. Its GGUF stores 24 layers. The model executes the middle 12 three times, for 48 layer visits per token. Each visit needs independent attention and convolution state. Learned feedback connects the passes, and each layer selects eight of 128 experts. The new text decoder implements those operations and reads the checkpoint's IQ4_NL matrices. Inkling's separate vision projector requires additional execution support. [Upstream loop graph](https://github.com/ggml-org/llama.cpp/blob/b12651/src/models/inkling2-loop.cpp) · [Thinking Machines model card](https://thinkingmachines.ai/model-card/inkling-2-mini/)

Stock Ollama 0.40.18 shipped llama.cpp b12651, which already implemented this graph. Its server log also selected a dedicated Inkling chat renderer and output parser. Installed MoeServe used b12177 and exited with `unknown model architecture: 'inkling2_loop'`. Rebuilding the same MoeServe worker against b12651 made it generate text from the same weights. Its HTTP adapter still rejected tools for Inkling. The direct MoeServe results below use the updated worker. [Original three-engine traces, errors and build provenance](../inkling-2-mini-20261125/README.md) · [Ollama renderer](https://github.com/ollama/ollama/blob/v0.40.18/model/renderers/inkling2.go) · [Ollama parser](https://github.com/ollama/ollama/blob/v0.40.18/model/parsers/inkling2.go)

## Controlled Inkling results

All three engines used the same 17,627,940,768-byte text checkpoint and the same rendered prompt for each case. The throughput column uses the entire request wall time, including prefill, for a 39-token input and 128 generated tokens. It reports the median of three warm trials. All nine outputs were byte-identical. The remaining columns cover a separate three-file programming test. Each file had to compile in a sandbox and produce all 413 expected bytes across 100 lines. Measurements

| Engine and attempt | 128-token wall throughput | C / C++ / Rust | Three-file wall | Peak VRAM | Peak Linux RAM | GiB·s | Relative |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| Ollama 0.40.18 | 28.44 tok/s | pass / pass / pass | 17.64 s | 17.73 GiB | 8.62 GiB | 312.70 | 1.00× |
| MoeServe with b12651 | 28.01 tok/s | pass / pass / pass | 18.09 s | 17.97 GiB | 7.49 GiB | 325.12 | 1.04× |
| Tule with bounded preload, first attempt | 5.46 tok/s | pass / pass / fail | 109.78 s | 16.98 GiB | 9.33 GiB | — | — |
| Tule, including Rust compiler feedback | same engine | pass / pass / pass | 193.90 s | 16.98 GiB | 9.33 GiB | 3,291.40 | 10.53× |

The score is wall seconds multiplied by peak driver-reported VRAM in GiB, awarded after all files pass. Lower is better. Linux RAM is whole-machine `MemTotal − MemAvailable`. These two measures overlap on this integrated GPU. On the Rust prompt, stock Vulkan's first predicted token was `fn` (3446). Tule's was `I` (40). Tule wrote prose ahead of the source and rustc rejected line 1. The next turn included the real compiler diagnostic and the previous reply. The returned source passed without manual edits. Its visible modulo rules also missed the prompt's stylistic request to disguise the divisibility test. Reference and native traces

## Full Grok client

| Engine | Client wall | Validated programs | Peak VRAM | Median VRAM | Peak Linux RAM | GiB·s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ollama 0.40.18 | 647.89 s | 3/3 | 21.91 GiB | 21.85 GiB | 12.33 GiB | 14,192.61 |
| Tule, before the startup memory fix | 1,800.04 s, timeout | 0/3 | 33.90 GiB | 16.95 GiB | 13.51 GiB | — |

Tule called the shell twice and successfully dispatched three child agents, one per language. The dispatch turn took 874.01 s for 3,626 output tokens, including 1,723 reasoning tokens. All three worker requests reached the proxy. At the watchdog the workspace contained none of the requested source files. The validator recorded three missing files. Eight requests reported generation usage totaling 4,595 output tokens. The full score is unavailable. Ollama completed 27 model requests, with 13,956 reported output tokens. Complete request history and scores

The original sandboxed client used the same prompt, 24 root tools, 32,768-token window, sampler, 16-turn allowance and 1,800-second watchdog for both engines. The proxy received the same opening request payload, SHA-256 `51c60e73e05f51e199acdd225567ad7befc47be30cb35d8afa391391b513e29f`. Ollama reported 13,645 input tokens and returned first content in 37.88 s. Tule reported 13,675 and returned first content in 516.57 s. Both counts were uncached. Tule's concurrent title request occupied the one-slot server for the first 21.62 s. Subtracting that wait gives about 495 s to first output on the root request. Ollama reported 33.32 s of prompt evaluation. The clients received different tool choices and output lengths, so subsequent requests depend on each engine's own actions. Native raw events · Ollama raw events

GPU benchmark jobs took an exclusive lock. Low-priority CPU diagnostics and compilation overlapped part of Tule's full-client run. Whole-machine RAM includes that activity. The driver and server counters independently record GPU residency and intermediate transfers.

The full run's 33.90 GiB peak occurred 0.71 s after the client started. After the first two seconds the driver peaked at 16.98 GiB. The original Vulkan uploader kept a temporary copy of every matrix until the first queue submission. An isolated replay measured the entire load from the same 0.59 GiB desktop baseline. The new uploader splits and drains staging at 256 MiB and finishes the last transfer before readiness. Both A/B runs loaded the same 6,489 weight views in 11.02 s and answered `42`. The measured peak during loading went from 33.90 GiB to 17.14 GiB, and the value at readiness went from 33.90 GiB to 16.95 GiB. A separate replay of the exact committed executable reproduced both memory figures and the answer. On the installed Llama 3.2 1B checkpoint, all 16 reported logits at each of eight successive positions matched the original binary byte-for-byte. 20 ms memory samples, commands and GPU counters

## Where time goes

The Vulkan backend keeps the encoded compute weights on the device. Attention scoring and its KV cache, convolution, residual mixing, expert selection and sampling run on the CPU. Intermediate outputs cross this boundary many times within each of the 48 layer visits. In a paired 32-token projection test, grouping independent matrices reduced readbacks from 106,604 to 28,576 over two trials. Both paths dispatched 106,604 kernels and emitted the same text. Warm request time fell from 17.79 s to 7.52 s. Across the 128-token control, the original individual-projection implementation achieved 2.07 tok/s, grouping achieved 5.13 tok/s, and adding tiled attention reached 5.67 tok/s. Repeating the control with bounded preload gave 5.46 tok/s. Per-engine and projection measurements

After grouping, the per-token decoder still dispatches 1,457 GPU kernels and synchronizes 433 times to read results on the host. Of these readbacks, 192 come from loop feedback, 96 from attention projections, 144 from routing and expert projections, and one from final logits. A scored token stages 6,374,400 activation bytes to the GPU and 11,792,360 bytes back. The counts reconcile with the measured controlled run after subtracting batched prefill. All 6,489 encoded weight views stayed resident during the cold Grok opening. These are logical transfer counts on a shared-memory GPU. Execution boundary and per-phase counts in the traces

On four CPU threads with 13,600 cached tokens and a 128-query batch, a single global attention layer fell from 4,518 ms to 70.16 ms. A local layer fell from 338 ms to 7.77 ms. For a single decoding query at that context, the corresponding global times were 40.06 ms and 8.53 ms. These are isolated kernel measurements. The end-to-end table includes the rest of the decoder and the transfers. Kernel inputs, timings and measurement code in the trace archive

## Models and numerical checks

| Native text architecture | Evidence |
| --- | --- |
| Inkling 2 Loop | Published Inkling 2 Mini IQ4_NL, raw logits, arithmetic, number sequence, source generation, tool round trips and prefix rewind. |
| Inkling 2, one pass | Two-layer float32 reference fixture, all 64 vocabulary logits at five prefixes, and recurrent-state checks around tokens 127, 128 and 131. |
| Qwen2 and Qwen3 dense | Published Qwen2.5-0.5B and Qwen3-0.6B. Both answered Paris and matched the reference's first predicted token on all three input prefixes. |
| Qwen3MoE | Published Qwen3-30B-A3B-Thinking-2507. The native Vulkan answer was exactly `Paris`, with 229 reasoning tokens separated from visible text. It also chose the requested tool automatically and returned the newly generated six-digit result exactly. The reference and native Vulkan agreed on the first prediction on all three prefixes. |
| Mixtral with conventional routed SwiGLU | Published Mixtral-8x7B-Instruct-v0.1 Q4_0, including SentencePiece and the router. It answered Paris and added unrequested prose. Two of three raw prefixes matched the stock Vulkan winner. |
| Llama and GLM-4 MoE Lite | Existing native paths. The previous GLM validation includes the complete three-language Grok task for all three memory profiles. |

Supported profiles are checked against their GGUF metadata and actual matrix shapes. Tiny dense and routed float32 fixtures compare complete vocabulary logits against an independent llama.cpp decoder. Real quantized implementations can disagree at close expert selections. On Inkling's 29-token arithmetic input, Tule and stock Vulkan selected the same first answer token and shared 56 of the top 64. At the first divergent route in the CPU comparison the two competing expert scores differed by about 0.00014. [Fixtures](../../fixtures/native-decoders/README.md) · Stock and native logits · [Previous GLM validation](../grok-ollama-optimization-20261125/README.md)

On Mixtral's divergent eight-token prefix, four input positions had all-zero embedding rows in the published file. Keeping the weights and independent GGML graph fixed and switching the quantized matrix products to float32 activations reproduced Tule's ordered top 16, with a maximum raw-logit difference of 0.000073. The stock b12651 CPU and Vulkan paths also chose different winners on this prefix. Precision controls

Grouping the selected experts' SwiGLU projections reduced warm request time on both published conventional MoE checkpoints. On the same 16-output-token request, Mixtral went from 5.89 s to 4.46 s and Qwen3-30B went from 11.95 s to 2.33 s. In the measured warm runs, readbacks went from 8,880 to 3,280 and from 38,656 to 4,912 respectively. Within each checkpoint all four outputs matched byte-for-byte. The GPU regression also checks that a budget which fits only one projection preserves the reference logits. Paired runs and counters

The published Inkling GPT-4o-family tokenizer matched 53,429 reference token IDs across 212 inputs. Qwen2.5 and Qwen3 matched 206,964 reference IDs across their text and special-token tests. Mixtral matched 12,424 SentencePiece IDs over 428 cases. The reference and native Inkling renderers also produced identical bytes and IDs for actual Grok requests with 13,675, 10,478 and 17,696 tokens. Ollama's tool schema serializer omits empty `required` arrays. Applying that single change reproduced all three stock counts exactly at 13,645, 10,460 and 17,666. Template and schema controls · [Ollama's schema implementation](https://github.com/ollama/ollama/blob/v0.40.18/api/types.go)

## Tools and context

On both Chat Completions and Responses, the actual Inkling checkpoint generated a validated function call, consumed a new six-digit tool result created after that call, and returned it exactly in its visible answer. The second turns generated 223 and 218 reasoning tokens respectively. An earlier 72-token cap ended during reasoning. The 1,024-token allowance let both finish. Replaying the returned Responses items preserves call IDs and stream item indexes. Two-turn results

Qwen3 uses its own JSON tool format. The fixtures exercised a tool opener before an explicit thinking close, a tool after an explicit close, and prose followed by a tool. All 12 combinations across synchronous and streaming Chat and Responses passed. Truncated and schema-invalid calls were rejected, and replay retained the tool result's link to the originating call. The full-size Thinking-2507 checkpoint opens replies in the reasoning channel. The server counts those tokens separately while the model produces its answer. Qwen tool frames

A real later Grok request contained 17,696 input tokens and repeated a request for 16,384 output tokens. With a 32,768-token window, 15,072 were available. The new optional fitting policy retains the entire input and caps generation to the available space. The standard strict context policy remains the default. To run the same native serving configuration with the checkpoint pulled by Ollama, use the following command from the repository.

```sh
cargo build --release --locked --features gpu-vulkan
target/release/tuleelk serve \
  --model "$HOME/.ollama/models/blobs/sha256-cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4" \
  --name inkling-2-mini:latest --backend vulkan --ctx 32768 \
  --threads 8 --fit-output-to-context
```

Thinking Machines lists 26.4B total parameters for Inkling 2 Mini. The local Ollama manifest identifies the text GGUF as 26.1B and includes the vision projector in a separate file. The executed model tests here cover text. The four public Qwen and Mixtral checkpoints used for additional coverage occupy 42.77 GiB in `~/.cache/tule-architecture-fixtures`. [Thinking Machines model card](https://thinkingmachines.ai/model-card/inkling-2-mini/) · Local pull receipt in the traces

Vulkan hardware validation used the Radeon 8060S. The CUDA/HIP shared-source host test checked 13,920 quantized fixture values and all 65,536 BF16 encodings. CUDA and ROCm hardware measurements are unavailable on this host. Raw traces and experiment code · Archive checksum

Local commits `3e2b25e` and `08e7897` contain the decoder and serving changes. Commit `4da580c` bounds Vulkan preload staging. The final regression suites passed 165 CPU tests, 178 Vulkan-feature tests and 52 Python tests. The dedicated staging regression also ran on the Radeon, including splitting a single encoded weight across multiple submissions. The trace archive includes release binary hashes and the exact invocations for the hardware runs. Regression results in the archive
