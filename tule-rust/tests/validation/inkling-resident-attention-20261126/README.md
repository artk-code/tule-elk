# Inkling GPU-resident attention on Radeon 8060S

Moving Inkling attention preparation and the K/V update onto Vulkan reduced mean time for the same 2,048-token prompt by **5.6%**. All 6,601,914 measured logits matched the original Tule path bit-for-bit. Forced decode times differed by 14 ms across 32 tokens, within the spread between repetitions. The path is opt-in with `TULEELK_INKLING_RESIDENT_ATTENTION=full`. [Implementation](../../../src/gpu/vulkan/inkling_attention.rs) · [Paired measurements and fork validation](full/README.md)

| Fixed workload | Tule host preparation | Tule resident attention | Installed Ollama libraries |
|---|---:|---:|---:|
| 2,048 prompt IDs | 15.690 s | 14.807 s | 4.108 s |
| 32 forced decode IDs | 2.031 s | 2.017 s | 1.167 s |
| Decode tokens/s, computed from mean duration | 15.76 | 15.87 | 27.41 |
| Peak driver VRAM, mean over the two repetitions | 17.44 GiB | 17.44 GiB | — |
| Prompt plus decode wall time × peak VRAM | 309.02 GiB·s | 293.39 GiB·s | — |
| Synchronous activation readbacks per decode token | 145 | 97 | — |

Fresh processes used the same Inkling 2 Mini IQ4_NL weights, eight CPU threads, 32,768-token context, 512-token batches and identical prompt and forced continuation IDs. Tule used cooperative matrix expert prefill and CPU decode feedback. Tule evaluated the final prompt token separately, giving five forward calls for the prompt. Ollama's installed 0.40.18 libllama evaluated the last row in its fourth batch. Each engine ran twice without GPU timestamps for wall-time measurement. [Raw Tule controls](full/README.md) · Ollama times, stage totals and run records

## Where the time goes

Across 32 decode tokens, Tule's attention and partial-reduction kernels took a combined **85.9 ms** on the GPU. Ollama's fused attention operator took **53.5 ms**. The uninstrumented wall-time gap over those tokens was **849 ms**. The kernels cover different operations, including differences in learned-mask preparation, so their device times cannot partition the wall-time gap exactly. They do show why attention tiles alone are an unlikely explanation. On the same Tule GPU trace, query/relative/sink/gate projections took another 180.5 ms, and clipping, K/V processing, copies and pass transitions took 55.5 ms. [Tule GPU events](timestamps/README.md) · Ollama Vulkan operator trace and both engine profiles

On the prompt, moving work to the device cut activation downloads from 6.58 to 3.82 GiB. In the instrumented resident run, Tule spent 7.22 s in experts, 3.34 s in loop feedback and 2.36 s in attention, measured as exclusive host wall time that includes waiting. Expert and feedback work together took longer than Ollama's entire prompt. During decode, Tule still returns the attention output to Rust for residual mixing, loop feedback and normalization before submitting expert work. Each of the 48 visits then returns the expert result. This leaves two synchronization points per visit plus one for logits. [Layer execution](../../../src/inkling/session.rs) · [Timing scopes and GPU traces](timestamps/README.md)

## Correctness and cache reuse

The first query-only prototype saved 2.40 GiB of prompt downloads while retaining 145 readbacks per decode token. GPU clipping needed corrected square root and division to reproduce the host's numerical behavior. The later full pipeline also needed explicit round-to-nearest-even conversion for packed keys and values. A layer-by-layer comparison of the standalone Rust prompt found that the original device conversion rounded about half of the first layer's packed values one binary16 step toward zero. With both corrections, the first six layers' captured activations and both complete output logit rows matched. [Initial prototype](replay/README.md) · [Numerical investigation](numerics/README.md)

The full pipeline sends the packed K/V and convolution tails back with the layer output. Forking a 1,183-token turn reused exactly 1,027 tokens, and the four generated continuation IDs matched a fresh session. Truncating inside a checkpoint and replaying produced identical scores for all 600,174 logits compared with the fresh state. [Fork and rewind data](full/README.md)

## Full Grok three-language test

The real CLI finished, and the independent validator compiled and ran all three saved sources and verified their 100 output lines. The resident path finished the 13,675-token opening in 98.5 s versus 112.3 s in the earlier Tule run. Opening attention fell from 32.4 s to 19.7 s. Expert time was nearly unchanged at 48.8 s and 48.3 s. Subsequent tool turns, including C++ compiler repair, increased total task time. The resident run generated 13,292 reported output tokens, 63% more than the prior Tule run. The fixed-ID results above isolate the kernel change. This single CLI run measures the entire interaction. [Turn-by-turn regression and controlled opening replays](regression/README.md) · Request records, generated sources, compiler results and memory samples

| Engine and run | Valid programs | Wall time | Peak driver VRAM | Peak Linux RAM | Wall × VRAM | Relative score |
|---|---:|---:|---:|---:|---:|---:|
| Tule resident attention, this run | 3/3 | 20m 44.7s | 22.44 GiB | 19.33 GiB | 27,928 GiB·s | 2.98× |
| Tule host preparation, prior run | 3/3 | 14m 52.0s | 22.47 GiB | 17.68 GiB | 20,043 GiB·s | 2.14× |
| Ollama, prior run | 3/3 | 7m 07.8s | 21.93 GiB | 13.90 GiB | 9,381 GiB·s | 1.00× |

Linux RAM covers the whole machine and overlaps the driver reading on the integrated Radeon. Lower scores indicate less wall time × peak VRAM. A separate first-response test, with each language requested directly, passed C, C++ and Rust without repair in 41.43 s including validation. All six targeted Vulkan hardware tests passed along with the ordinary CPU and Vulkan suites. Results · Archive checksums · [Previous full-run evidence](../inkling-resident-20261125/README.md)

A second paired experiment pinned the date and assigned verification to the parent. Both engines passed all three languages. [Matched workflow and compiler outcomes](workflow/README.md)
