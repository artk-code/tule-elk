# Inkling local expert routing on Radeon 8060S

Set `TULEELK_INKLING_DETERMINISTIC_ROUTER=1` in the environment of the Tule process. On a compatible fully resident checkpoint, the Vulkan route uses the same left-to-right fused accumulation for F32 router weights with every supported prompt or decode batch. The host fallback dequantizes the router weights on first use and accumulates in the same order. The deterministic probability, bias addition, top-eight selection and normalization explicitly reproduce host rounding, including subnormal weights. The GPU selector requires shader FP64. The mode applies to expert routing with the same activation. Each layer's activation and the sampler still affect the generated sequence.

Initialization checks router weights for finite values on both portable and accelerated paths. A test changes the last router matrix to contain NaN or infinity and requires an error identifying the offending tensor. Rejecting the malformed matrix prevents a plausible-looking first token from concealing the invalid checkpoint.

## Selection on identical logits

Six captured logits rows from physical layer 7 of the Rust worker give 48 selected weights. Default Vulkan chose the expected experts, with 26 weight values differing from Rust by at most two ULPs. Deterministic Vulkan reproduced all 48 weight bit patterns. The near-tie test sets the eighth and ninth experts one ULP apart over 2,048 synthetic cases. CPU and default Vulkan disagreed on 251 cutoffs. The deterministic CPU, decode shader and compact prompt shader agreed on every cutoff. The test includes an expert whose selected weight has subnormal FP32 bits `004b58e0`. The ordered selector also matched its Rust reference on 5,632,028 intermediate values across 1,408,007 finite test inputs on this Radeon. [Captured fixture](../../fixtures/inkling/router-layer7.md) · GPU sweep · [Independent binary128 comparison](reference/README.md)

| Selection dispatch only | Default Vulkan | Deterministic Vulkan |
|---|---:|---:|
| 1 token | 7.53 µs | 10.10 µs |
| 64 tokens | 7.94 µs | 11.88 µs |
| 1,024 tokens | 23.81 µs | 73.63 µs |

These are in-pass GPU timestamps, with two warmed sets of 30 samples per mode. On this model, 48 single-token selections add roughly 0.12 ms per generated token in the selection dispatch. The projection, expert multiplications, host scheduling and tool turns contribute separately to wall time. Timestamp measurements

## Batch-dependent expert selection

The same 102 recorded activations kept their eight selected IDs when projected in batches of one and 128 with the default kernels. The maximum change in a projected logit was 0.00000930. We interpolated two captured activations on opposite sides of a real expert boundary. Of 101 constructed inputs, nine changed their eighth expert between those same batch sizes when evaluated with a common host selector.

With the ordered projection, all 128 logits per row matched an independent C `fmaf` dot product bit for bit on both corpora. The comparison covers eight batch sizes from 1 to 1,024, forward and reverse ordering, and padding. Thus identical activations give identical selector inputs across all measured geometries. The separate CPU/Vulkan selector tests above check how those inputs become expert IDs and weights. [Fixture preparation and replay](projection/README.md) · Full projection hashes

## Three-language serving result

With deterministic routing enabled, Grok completed the parent-verifies workflow in **584.30 seconds**. The independent validator compiled the generated C, C++ and Rust files and matched all 100 lines in each. All 22 HTTP requests returned 200 and the run generated 9,757 tokens. Peak driver VRAM was 21.47 GiB and peak whole-machine Linux RAM was 17.96 GiB. Their physical memory overlaps on this integrated GPU.

| Engine and routing mode | Task wall seconds | Peak driver GiB | Wall × driver GiB·s |
|---|---:|---:|---:|
| Tule deterministic, later standalone run | 584.30 | 21.47 | 12,545 |
| Tule default, two completed matched-order runs | 601.92–639.11 | 21.27–21.46 | 12,919–13,591 |
| Ollama, two completed matched-order runs | 372.45–421.57 | 21.75–21.76 | 8,105–9,169 |

The deterministic run produced different text and tool requests. This single workflow establishes functional success. Per-mode forced tapes measure throughput independently of response length. An earlier Ollama run exhausted the context before delivering its final report, although all three generated programs passed. Request timings, hashes and all attempts · Generated sources, independent validator and launch settings

## Matched turn latency

Two fresh processes per mode ran in fast, deterministic, deterministic, fast order for each fixture. Both modes used the same weights, eight host threads, 1,024-token prefill batches, a separate last-prompt-token call and the same 32 teacher tokens. The table gives the means. Each deterministic pair produced byte-identical full-vocabulary score rows, as did each default pair. Switching modes changed score bytes on both fixtures.

| Fixed tape | Default prefill | Deterministic prefill | Default decode ms/token | Deterministic decode ms/token |
|---|---:|---:|---:|---:|
| 13,697-token opening | 41.945 s | 42.244 s | 53.691 | 54.500 |
| 11,000-token worker | 33.334 s | 33.067 s | 52.238 | 53.123 |

In these runs deterministic decode took 0.81–0.89 ms longer per token, or 1.5–1.7%. Peak driver memory stayed within 0.005 GiB across the runs. Prefill differences were under 0.3 s in either direction. These latency differences include the router projection and its downstream effects. The two completed workflows using the default and the later deterministic job also chose different lengths of reasoning. Per-process timings, memory and full score hashes

## Agreement with Ollama before sampling

Using 512-token batches, 16 host threads and two matched coding continuations, default and deterministic Tule each agreed with Ollama's first-ranked token on 246 of 258 vocabulary rows. The C case changed from 124 to 122 agreements and Rust changed from 122 to 124. On the disputed Rust token at position 10,324, Ollama ranked “Fizz” first. Default Tule ranked it 2,928th and deterministic Tule ranked it 5,140th. Deterministic selection guarantees repeatability on the same router input within the tested configurations. Differences in prompt-generated attention history still lead to different router inputs. Score rows and teacher ranks · [Attention window and GPU wall-time trace](../inkling-roadmap-execution-20261127/README.md)

The validated executable has SHA-256 `37ec2dc6545dee5b00abd326d5bbfd27ddd8d237686450c038636b8229eece8d`. It uses the general gradual-underflow implementation. A separately tested optimization lowered the 1,024-row deterministic selection dispatch to 42.38 µs. Its estimated saving across the opening's 624 full-batch visits is 0.020 s. The production traces and live benchmark above use the general implementation. [Experimental timing and correctness evidence](../inkling-router-oracle-20261127/README.md)
