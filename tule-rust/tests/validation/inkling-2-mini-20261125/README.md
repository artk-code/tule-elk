# Inkling 2 Mini on Radeon 8060S

This report records the baseline before Tule gained its native Inkling text decoder. The follow-up includes the native Grok run, compiler checks, memory and kernel traces. [Native Inkling benchmark](../native-model-support-20261125/README.md)

Ollama 0.40.18 and the side-by-side MoeServe Vulkan build both answered `19 + 23` with `42` and generated C, C++ and Rust programs that passed the original three-language validator. Native Tule Elk now inspects the GGUF and decodes its IQ4_NL weights on CPU. Both the CPU and Vulkan generation entry points stop at the missing `inkling2_loop` execution handler. Results and model identities

| Engine | Median decode tok/s | Three-program wall | Peak VRAM | Peak Linux RAM | GiB·s | Relative |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ollama 0.40.18 | 29.03 | 17.64 s | 17.73 GiB | 8.62 GiB | 312.70 | 1.000× |
| MoeServe with llama.cpp b12651 | 29.36 | 18.09 s | 17.97 GiB | 7.49 GiB | 325.12 | 1.040× |
| Tule Elk native | Unavailable | Unavailable | — | — | — | — |

Each warm decode trial used the same 39-token rendered prompt and generated 128 tokens. The three trials on each engine returned identical output bytes. The programming test used a separate request per language with the original FizzBuzz requirements. A caller saved each returned source and the independent validator compiled and ran it in a sandbox. Each program had to emit exactly 413 bytes across 100 lines. Both engines generated the same Rust source, a short loop with visible modulo checks, despite the request to hide the divisibility rule. Reported times cover one warm three-request session per engine plus validation. The score multiplies wall seconds by peak driver-reported VRAM in GiB, with Ollama as the denominator. Linux RAM is whole-machine MemTotal minus MemAvailable. The memory sampler ran every 50 ms. On this shared-memory GPU these quantities can overlap. The visible text channel was prefilled for both engines in these matched tests. Per-trial measurements

The separate live Grok CLI test on Ollama used the original multi-tool prompt and a 32,768-token context. It finished in 647.89 s with 3/3 programs passing the original validator. The Rust worker used a rule registry. Grok added a final writeup despite the request to omit it. Its sampled peaks were 21.91 GiB VRAM and 12.33 GiB Linux RAM. The unmodified MoeServe HTTP adapter returned HTTP 400 on the Inkling tool probe. Its response was `Tool calling is currently implemented only for GLM-4.7`. Its ordinary chat reply contained the correct answer and exposed Inkling's raw thinking and message delimiters in the visible content.

## Which software ran

Both engines loaded the local 17,627,940,768-byte text GGUF `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4`. Ollama used an isolated localhost server with its Vulkan runner. The installed MoeServe worker and its b12177 library exited at `unknown model architecture: 'inkling2_loop'`. Rebuilding MoeServe's five original C++ source files against the matching headers and Vulkan libraries for b12651 enabled generation in the MoeServe process. Library mappings and build hashes are in the trace archive. The local side-by-side runtime includes an offline rebuild script. [Model card](https://thinkingmachines.ai/model-card/inkling-2-mini/) · [Upstream backend release](https://github.com/ggml-org/llama.cpp/releases/tag/b12651)

## What native Tule needs

Before `a024870`, even `tuleelk inspect` failed on GGML type 20. The Rust implementation now reads all 704 tensor descriptors and implements IQ4_NL dequantization, matrix-vector and batched matrix multiplication on CPU. All 207,360 decoded FP32 values and 120 matrix-vector products from 120 real rows across all 40 IQ4_NL tensors matched GGML bit for bit. The GPU dispatch guard reports requests that would require an IQ4_NL GPU kernel. Quantization and loader checks

Text generation requires a native Inkling model implementation. The 24 stored layers execute in 48 visits, with separate cache state for repeated passes. The graph combines global and sliding attention, convolution state, learned loop feedback and top-8-of-128 expert routing. Tule also needs the checkpoint's GPT-4o-family pretokenizer and message boundaries for thinking and tool output. A native GPU path would need IQ4_NL expert execution. The installed BF16 vision projector is separate from these text measurements. [Text graph and loop schedule](https://github.com/ggml-org/llama.cpp/blob/b12651/src/models/inkling2-loop.cpp) · [Reference model architecture](https://huggingface.co/docs/transformers/main/model_doc/inkling2_loop)

The trace archive contains requests, raw outputs, source files, compiler results, samples, loader errors and the MoeServe build provenance. Archive · SHA-256
