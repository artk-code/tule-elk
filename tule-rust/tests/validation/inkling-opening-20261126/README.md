# Inkling 2 Mini on the first Grok coding turn

Both servers received the same request body, processed 13,697 uncached prompt tokens and returned 83 completion tokens. Their reasoning text and parsed tool arguments matched. Both inspected the working directory and looked for gcc, g++, rustc and cargo. The full workflow was interrupted after this request had completed. All numbers below refer to the opening only.

| Opening measurement | Tule Elk | Ollama |
|---|---:|---:|
| Time to first streamed content | 86.99 s | 37.94 s |
| Time to completed tool call | 92.39 s | 41.07 s |
| From first content to completion | 5.40 s | 3.13 s |
| Peak driver VRAM during request | 18.09 GiB | 21.78 GiB |
| Peak whole-machine Linux RAM during request | 16.22 GiB | 11.79 GiB |
| Wall time × peak driver VRAM | 1,671 GiB·s | 894 GiB·s |
| Relative score (lower is better) | 1.87× | 1.00× |

49.05 seconds of the 51.32-second gap elapsed before first content. The proxy timestamps include server work and streaming. The engines ran separately on the same integrated Radeon. Memory peaks use samples timestamped within each HTTP request. Driver and Linux memory accounting overlap.

## Where the prompt time went

Tule recorded 81.67 seconds of exclusive forward phases across the 28 batches making up the prompt. Expert processing took 39.92 s, attention 19.69 s, loop feedback 10.31 s, residual work 5.44 s, convolution 3.58 s, and other work including logits 2.73 s. These elapsed times include host work and device waits. Ollama's server clock recorded 33.34 seconds for prompt evaluation and 3.22 seconds for generation. Tule forward trace · Serving measurements

A separate replay fed the exact 13,697 opening IDs to Ollama's installed libllama and Vulkan libraries, with batch 512. The Vulkan logger recorded 1,296 expert sorts (0.009 s), 2,592 indexed matrix multiplies (7.39 s) and 1,296 flash attention operations (4.71 s). These are selected operations. Expert gathers, weight application and other operators can appear under different labels. Instrumentation brought prompt wall time to 56.18 s, so the kernel totals describe the profiled replay only. Operator trace · Operator totals and dispatch counts

Tule's serving configuration ranks router scores in Rust, builds the eight selected routes per token, groups them by expert, and submits those groups to Vulkan. The fused expert path returns an activation buffer to Rust. Ollama's trace shows GPU selection and indexed expert products in the same evaluation graph. The traces establish which phase dominates. They do not isolate the seconds attributable to synchronization versus arithmetic. [Tule prompt routing](../../../src/inkling/session.rs) · [Tule Vulkan expert products](../../../src/gpu/vulkan/inkling_experts.rs)

A fresh Tule fixed-ID replay took 82.87 s for the opening. Its prompt counters recorded 50,923 dispatches and 5,281 synchronous readbacks, 46.22 GiB of logical activation uploads and 25.51 GiB of logical activation readbacks. It recorded 0 weight evictions. These are whole-prompt counters on shared memory. They include all phases and do not measure physical bus traffic. Replay counters and build identifiers

The next experiment is to time routing and packing, the two expert projections, and the final reduction and readback individually on the saved opening. A previous 2,048-token A/B found the experimental GPU router reduced synchronization counts but increased prompt time by 4% at batch 512. That makes grouped matrix throughput and activation handoff worth testing together. [Earlier GPU routing A/B](../inkling-routed-prefill-20261125/README.md)
