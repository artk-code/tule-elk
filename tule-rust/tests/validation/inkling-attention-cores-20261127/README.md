# Inkling attention and worker decode on Radeon 8060S

The specialized sliding-attention kernel plus reduction took **1.063 ms per generated token**, averaged over two timestamped 11k-context worker replays and all 40 sliding visits in each forward. The previous implementation took 2.155 ms. The matched Ollama flash kernel took 1.193 ms. The eight full-attention visits took 1.886 ms with the new implementation and 2.037 ms with the old one, including reduction. Per-run measurements · [Matched Ollama GPU traces](../inkling-matched-phases-20261127/README.md)

| 11,000-token worker prefix, 32 fixed decode steps | Previous Tule | Optimized attention | Ollama matched reference |
|---|---:|---:|---:|
| Sliding core plus reduction, ms/token | 2.155 | 1.063 | 1.193 |
| Global core plus reduction, ms/token | 2.037 | 1.886 | 2.107 |
| Clean complete forward, ms/token | 60.07 | 56.86 | 38.97 |

The clean runs had GPU timestamp collection disabled. Individual Tule controls were 60.42 and 59.71 ms. The specialized runs were 55.50 and 58.22 ms. The 3.21 ms difference between the clean means exceeds the 1.24 ms directly measured inside the two kernel groups. Clock variation and scheduling also affect whole-token time. Each engine used the same model and token tape with its historical serving settings. All eight Tule runs returned the same 26,407,656 bytes of scores across 33 rows and 200,058 vocabulary entries. Worker traces, token tape, replay source and test logs

The specialized 192-thread workgroup shares one KV head across three query heads. Each 64-lane team loads eight packed value rows ahead of its accumulation, preserving per-feature sum order. The reduction shares shard statistics across a subgroup. Dispatch requires the supported head layout and a populated 1,024-token window. Other shapes and unavailable optional pipelines use the existing attention kernels. The release guard in ca3291a limits these fast paths to adapters reporting a maximum subgroup size of 64. This Radeon meets that condition. Feature commit e297635 and the old baseline 7cc6dbc identify the two worker binaries.

Six hardware checks cover the shader against scalar attention, cache wrap, odd capacities, saturated and partial windows, learned sinks, shard-count boundaries and declined optional pipelines. The hardware review verified that the tested binaries contained the intended shader bytes. The general Vulkan suite passed 190 tests with 43 ignored and the CPU suite passed 172 with seven ignored. Independent hardware checks · Test evidence

At a million-token context the model's eight global KV histories alone need 30.52 GiB of GPU storage before weights. Tule's host KV history for all 48 visits requires 183.11 GiB, and its convolution checkpoints add 27.89 GiB of payload. This machine reports 30.98 GiB of Linux RAM. The 11k replay measures the serving workload; a cold million-token prompt has a different memory requirement and different attention work. Architecture and storage calculations
