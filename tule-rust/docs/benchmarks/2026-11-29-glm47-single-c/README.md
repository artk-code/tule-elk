# GLM-4.7-Flash on Radeon 8060S

Tule’s native Vulkan server took 3.509 s to produce the same C11 program that the local llama.cpp server produced in 3.320 s. The measured gap was 190 ms, or 5.7%. A prototype driving the llama.cpp Vulkan library from Rust generated the same file in 3.300 s. All runs used the same GLM-4.7-Flash Q4_K_M weights. Numerical results · [Rust prototype](../../../tools/glm-backend-compare/src/main.rs)

## End-to-end request

The first two rows replay the same 100 token IDs over streaming HTTP, greedy decoding, a 4,096-token context, batch 256 and 8 CPU threads. We alternated engines across four fresh server launches on the same GPU. Wall time starts at the request and ends when the stream closes, with weights already loaded. Driver VRAM was sampled every 50 ms. The score is the mean of wall time multiplied by peak driver VRAM for each run. The third row is the earlier two-run all-VRAM MoeServe service benchmark using the same C assignment. Its renderer reported 100 input tokens and its generated source matched byte for byte. HTTP runs and usage · Prior MoeServe runs

| Engine | First content | Wall | Peak driver VRAM | GiB·s | Score relative to llama.cpp |
|---|---:|---:|---:|---:|---:|
| llama.cpp Vulkan | 201 ms | 3.320 s | 18.29 GiB | 60.70 | 1.00× |
| Tule native Vulkan, all weights on GPU | 239 ms | 3.509 s | 18.38 GiB | 64.51 | 1.06× |
| MoeServe, all weights on GPU, prior run | 203 ms | 3.300 s | 18.57 GiB | 61.27 | 1.01× |

All three produced the same C source and passed the 100-line stdout check. The direct servers reported 197 completion tokens including the stop token. MoeServe counted 196 preceding it. Tule reported zero weight uploads during this request, 198 full-graph submissions, 196 device token reuses and 28 synchronous readbacks totaling 788 activation bytes. Native greedy serving already avoids copying a full vocabulary row back to Rust each step. Tule counters before · Tule counters after

## What the chat benchmark obscured

Tule's GLM chat prompt inserts a newline after the opening special tokens. The explicit GLM template shipped with the local llama.cpp build omits it. That single character changed the input from 100 to 101 tokens and the generated answer from 197 to 188 tokens. Both programs passed. The chat comparison gave 3.339 s for Tule and 3.314 s for llama.cpp. Freezing the prompt IDs exposed the larger same-answer gap above. The implicit llama.cpp fallback selected ChatML and ran into the output limit, so the llama.cpp chat measurements use the supplied GLM-4.7-Flash template with thinking disabled. Tule rendering · llama.cpp rendering · Chat timings

## Isolating the execution backend

One Rust executable drove all three backends. Each run processed 99 prompt tokens followed by the final prompt token, then replayed 128 fixed tokens with host-visible logits and the same Rust full-vocabulary argmax. The table averages four warmed passes per backend across two process launches. All 129 greedy decisions agreed. The explicit synchronization and logits access make this a different workload from the native server's greedy loop. [Token fixture](matched-chat/fixture.json) · [Replay instructions](../../../tools/glm-backend-compare/README.md)

| Vulkan backend under the same Rust caller | First 100 tokens | Decode ms/token |
|---|---:|---:|
| Local llama.cpp b12177 build | 203.1 ms | 15.84 |
| MoeServe packaged libraries | 203.3 ms | 15.80 |
| Tule native | 250.6 ms | 18.44 |

The MoeServe runtime manifest points to the same llama.cpp build and a private Vulkan overlay. The two libraries finished within 0.2% of each other on this short replay. A separate Rust generation loop using the stock library ran until EOS and averaged 3.300 s after one warmup, with three measured fresh contexts. It compiled and validated the same C source. This is library time with loaded weights and excludes HTTP. The normal llama.cpp service result provides the corresponding end-to-end reference. Free generations · Compiler and output verification

## Where the native time goes

- First content arrived 38 ms later. After first content, native serving spent another 151 ms more reaching stream completion, approximately 0.77 ms per remaining token.
- On short-context decode, Tule's causal attention stage averaged 1.237 ms per token across eight device timestamp samples. The two llama.cpp flash-attention groups totaled 0.559 ms per token over 64 graphs. One stock group includes a row selection and Tule's stage includes any required shard merge. The 0.68 ms difference is a concrete optimization target. Different profiling boundaries and GPU overlap limit how directly that projects onto wall time. Native GPU trace · llama.cpp Vulkan trace
- In one 99-token native prefill, expert gate/up and down used 83.2 and 64.0 ms, together 69% of 212.6 ms of timed GPU work. The stock trace also spent 85.8 ms in its grouped routed/shared gate/up alone. Native prefill attention used 10.1 ms versus approximately 4.0 ms across the stock 99-token flash groups. To attribute the remaining prefill gap, align the expert down, shared down, combine and attention projection operations by tensor shape. Absolute stage cost alone does not establish savings.
- A separate native server A/B averaged 3.488 s with F32 KV and 3.476 s with F16 KV, two trials per setting with identical validated source. The active native replay KV allocation fell from 40.9 to 20.4 MiB. F16 saved 12 ms on the complete request. Increasing the F32 decode tile count to four raised native host-visible decode from 18.80 to 19.30 ms/token. No production defaults were changed. Serving A/B · Native KV replay

## Engineering decision

A Rust-owned server can use a llama.cpp execution backend when code reuse is acceptable. The prototype exercises prompt processing, sampling, detokenization and stopping from Rust. Production integration still requires streaming, cancellation, session lifetime and error-handling tests. For Tule’s native backend, the first experiment should compare its selected short-context GLM attention pipeline against the flash kernel at matching positions with saved inputs and a reference output. Measure the stage and rerun the identical-ID HTTP request. Keep an independent prefill comparison for the expert down and attention projection groups. Repeat on long-context requests and real multi-worker traces before making either backend the default. The single C prompt measures one active sequence.

The Tule build was pinned at 9ee72332bf591ddb77bcdb862a6a5d923696825b. The local llama.cpp source/build directory is named llama.cpp-b12177. Its executable reports b0-unknown, so the directory and linked libraries identify the build and its upstream Git SHA is unverified. Both benchmark engines used full GPU weight placement. Pinned model and build identifiers · Exact llama.cpp command · Exact Tule command
