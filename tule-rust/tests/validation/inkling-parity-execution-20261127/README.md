# Inkling parity execution on Radeon 8060S

## Release kernels and optional handoff

The kernel-only build is the default. The full workflow passed on all three configurations. A separate run with both new kernels and the optional expert handoff improved fixed-token throughput but took 18m48s on the live workflow, versus 9m49s for the kernels alone and 8m35s for Ollama.

Tule at `1554c3d` and Ollama 0.40.18 passed C, C++ and Rust on the same parent-verifies Grok fixture and Inkling checkpoint. Each compiled the programs on its first compiler invocation. An independent validator checked 100 output lines per program. On this fresh pair Tule took 73.37 seconds longer and scored 16.1% higher on elapsed time × peak driver VRAM. Both live tests used the GPU exclusively. Linux whole-host memory includes concurrent host activity and overlaps the driver accounting on this integrated Radeon.

| Full three-language run | Tule | Ollama |
|---|---:|---:|
| Task wall, seconds | 588.77 | 515.40 |
| Peak driver VRAM, GiB | 22.16 | 21.80 |
| Peak Linux RAM, GiB | 16.44 | 15.15 |
| Wall × peak driver VRAM, GiB·s | 13,044.91 | 11,233.58 |
| Generated tokens | 7,428 | 10,514 |
| Generation requests | 20 | 27 |

The live opening, including the preceding title request, took 54.43 s versus 41.28 s. Both produced the same 83-token parent response and tool call. The isolated candidate opening took **51.47 s** (first content 46.23 s), versus the prior direct Ollama median of 36.49 s. On later live turns, tool IDs and filesystem timestamps in tool results differed. Each engine continued from its own history. The initial excluded Tule run used native sampling. Corrected runs checked the actual server argument vector for the Ollama sampler, context, threads, Vulkan and forward batch before launching Grok. One bounded stock branch was also discarded at startup when the driver log showed CPU selection. The retained stock branch offloaded all 49 layers. Both engines’ complete workflow measurements · Raw traces, compiler outputs, generated sources and launcher

## Matched coding turns

We rendered two 10.3k-token prompts captured from the earlier reference workflow and tokenized the recorded leading reasoning text. Each engine consumed the same 128 continuation IDs. Fixed replays began from a cold session with eight CPU workers, context 32,768, Tule batch 1,024 and Ollama batch 512 with bounded SWA. Prefill and step timers were separate. The two hash columns compare the full vocabulary at all 129 checkpoints with the Tule control. The handoff and kernel columns are independent candidates based on `d223699`.

| Captured request | Prompt IDs | Control ms/token | Combined kernels ms/token | Handoff ms/token | Ollama ms/token | Kernels vs control | Handoff vs control |
|---|---:|---:|---:|---:|---:|---|---|
| 10 | 10,321 | 63.83 | 60.91 | 63.34 | 37.72 | identical | identical |
| 11 | 10,320 | 63.74 | 60.80 | 62.64 | 37.76 | identical | identical |

A separate server test generated up to 128 tokens per turn at seed 1234 and temperature 0.6. It issued historical request 11 on a cold server and then request 10 on the same server. The two prompts share 10,150 leading token IDs.

| Engine | Request | Cache hits, tokens | First output, s | Wall, s |
|---|---:|---:|---:|---:|
| Ollama | 11 | 0 | 24.57 | 29.32 |
| Ollama | 10 | 9,808 | 1.78 | 6.55 |
| Tule | 11 | 0 | 33.90 | 41.56 |
| Tule | 10 | 10,150 | 1.44 | 9.20 |

Per-step summaries, cache results and attention sweep · Turn 10 input IDs · Turn 11 input IDs

## Decisions and remaining budget

1. **Expert-to-attention handoff.** On eligible local layers the expert residual now feeds the next residual mixture, normalization and attention projection directly on the device. The convolution history travels with the next attention readback. Across a token this eliminated 17 of 97 waits and about 100,868 upload bytes. Host readback bytes stayed level. The first graph cost 74.88 vs 66.01 ms/token and diverged in one scoring row early in the long replay. Reusing device buffers and matching the host softmax arithmetic brought the revised graph to 65.05 ms/token and all 6,601,914 scoring values agreed at the opening plus 32 positions. A fork reused 1,027 IDs and passed the fresh-session/rewind oracle. Its 17 consumer dispatches themselves cost 2.15 ms/token in a short device trace. The isolated v2 source is `b8b4a26`. Its integration with the release kernels is available in `41f2782` under `TULEELK_INKLING_EXPERT_HANDOFF=1`. The first full benchmark above runs just the kernels. Handoff and rewind evidence
2. **Compute kernels.** The accepted change shares IQ4 activation loads between gate and up and applies a coalesced Q8 projection kernel to the matching attention shapes. In separate short traces IQ4 gate/up fell from 8.26 to 6.13 ms/token and attention projections from 9.50 to 8.53. The combined fixed replays above measure their net gain. For attention scan we tested two through 32 key partitions on a 1,024-query batch ending at position 13,312. Two partitions improved the synthetic global-layer median from 87.86 to 76.11 ms. Selectively using two on long global prefill produced 51.49 s on the actual opening versus 51.42 and 51.60 controls. We kept the eight-partition default. Computing KV ring addresses once per tile also lost on the global shape. Attention opening experiment · [Kernel ablations and A/B/B/A fixed replay](../inkling-decode-kernels-20261127/README.md)
3. **Reconciled budget.** On the full Tule trace the 7,428 single-row forwards used 468.10 s and batched prompt forwards used 110.39 s. Ollama reported 411.41 s generating 10,514 tokens and 99.71 s evaluating prompts. Their timing boundaries differ. At each engine’s observed mean generation cost, Tule’s extra per-token time contributed about 177 s at Tule's output count, while the smaller token count offset about 121 s. The measured difference in generation work is 56.69 s. Adding the 10.68 s prompt difference explains about 67.37 of the 73.37 elapsed seconds. The remaining six seconds include scheduling, tool/agent work and differences in timing boundaries. No nested GPU time is added to these phase totals. Exclusive phase totals
4. **Validation and next target.** With this workload and 22.16 GiB peak driver VRAM, Tule would need at most 507.02 s to match Ollama’s score, a reduction of 81.75 s. That is equivalent to 11.01 ms/token if all of the saving came from the same 7,428 generated tokens. On equal coding continuations the larger measured per-token deficit still applies. Attention, experts and feedback accounted for 197.22, 166.42 and 61.44 s of single-row work respectively. A repeatable 10% cut in all three would save 42.5 s on this exact run, only about half the score deficit. Prioritize the entire repeated-layer GPU submission across attention, feedback and experts. The narrow handoff demonstrates that a reduction in wait count can be offset by the cost of producing the next consumer’s input. Require a measured end-to-end improvement on both coding turns before assigning workflow savings to a larger graph.

## Combined build and queue behavior

With the handoff enabled on the kernel build, the two 128-token coding slices took **59.68 and 59.73 ms/token**, down from 60.91 and 60.80 with the kernels alone. Both retained all full-vocabulary scoring bytes and reduced readbacks to 80/token. Ollama took 37.72 and 37.76 ms/token on the same inputs. Even the best measured combination therefore still needs about **22 ms/token** for equal-work parity.

| Full three-language benchmark | Combined kernels + handoff | Kernels alone | Ollama |
|---|---:|---:|---:|
| Passed independent checks | 3/3 | 3/3 | 3/3 |
| Wall, s | 1,127.80 | 588.77 | 515.40 |
| Peak driver VRAM, GiB | 23.32 | 22.16 | 21.80 |
| Peak whole-host RAM, GiB | 18.02 | 16.44 | 15.15 |
| Wall × VRAM, GiB·s | 26,301 | 13,045 | 11,234 |
| Score normalized to Ollama | 2.34× | 1.16× | 1.00× |
| Output tokens in completed usage records | 14,034 | 7,428 | 10,514 |

Mean single-row forward time was 62.30 ms with both changes and 63.02 ms with kernels alone. Total single-row time nevertheless rose from 468.10 to 994.21 s. The combined run executed 15,959 single-row forwards, 1,925 more than appeared in completed usage reports. One C++ worker generated 6,012 tokens. A C worker sharing the server waited 480.22 seconds for first content and disconnected at 600.13 seconds; the parent requested a replacement. The first compiler batch passed on all three configurations. The 600-second HTTP interval overlaps other requests and must not be added to task time. The task took a different path after actual tool results entered the conversations, so the live wall delta cannot isolate a causal effect of that device handoff. Full comparison and attribution · Combined workflow traces and outputs

Tule currently grants one request the inference worker for an entire generation. The timeout gives the next scheduling experiment a concrete gate. Replay these captured simultaneous requests with the same prompt and fixed generation lengths; compare admission-to-first-output, outstanding GPU work after disconnect, total elapsed, peak VRAM and exact continuation logits. Account for each branch’s KV and convolution memory before increasing concurrency. Use the same live validator afterward. This addresses a different cost from the 22 ms/token still outstanding on equal work.

The combined full run used `66f2099`; its `src/` tree matches `41f2782`. During that run some deferred work fell in the profiler's “other” bucket. Commit `40af987` separately labels the interval in which the next attention consumes the expert residual, including outstanding GPU work. Compare total single-row times across the original profiles.

A separate 128-token replay with the corrected label measured 13.76 ms/token in that interval. All scoring bytes matched the uninstrumented combined replay. The final working tree passed 179 Vulkan-feature library tests and 161 CPU-only library tests, with 40 and seven hardware/other tests ignored respectively in those suite invocations. Corrected trace breakdown
