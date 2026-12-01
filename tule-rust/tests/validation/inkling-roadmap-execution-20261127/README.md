# Inkling opening, turn and server measurements on Radeon 8060S

The accepted IQ4 geometry reuses one expert-weight tile across two 16-row matrix products on supported RADV hardware. In four alternating processes it recovered 1.19 s of cold prompt time. The rewind fix uploads only the missing intervals of an absolute-position KV ring. Across eight branch resumes it recovered 63 ms at the median and reduced the upload by 503 MB. Two simultaneous eligible decoders can now release the shared Vulkan mutex during a map wait using separate readback destinations. A single decoder follows its previous path.

| Isolated workload | Control | Candidate | What was held fixed |
|---|---:|---:|---|
| 13,697-token opening, mean prompt time | 43.73 s | 42.54 s | All 33 full-vocabulary rows |
| Resume a branch at token 10,243, median | 250.91 ms | 187.77 ms | Eight counterbalanced resumes and the full score row |
| Three staggered HTTP requests, 640 output tokens, first clean pair | 37.07 s | 32.54 s | All three stream hashes and token counts |

These tests measure separate workloads. The integrated opening still recorded 2,113 readbacks, 43.45 GB of activation uploads and 27.06 GB of activation readbacks. The byte counters describe logical buffer transfers in shared memory on this integrated GPU. [Prompt trials and route occupancy](../inkling-prompt-kernels-20261127/README.md) · [Decode and rewind experiments](../inkling-decode-roadmap-20261127/README.md)

## What the cold opening still needs

The measured 42.54 s opening is 9.53 s behind the 33.01 s stock reference. A 5% lead requires 31.36 s, a further 11.18 s improvement. The estimates below compare current Tule device timers with archived Ollama device timers on the same input tape at native batch sizes. Attribution across different fusion boundaries is approximate.

| Device operation | Tule | Ollama | Difference |
|---|---:|---:|---:|
| Expert gate/up and down | 10.67 s | 7.41 s | 3.26 s |
| Attention scan and reduction, including stock's separate relative-position work | 6.31 s | 3.07 s | 3.24 s |
| Attention input, dynamic taps and output projections | 4.72 s | 2.02 s | 2.70 s |

Even if all three differences translated to wall time, the build would still need another 1.98 s for a 5% lead. The first graph experiment I would run carries a multi-token attention output through the residual, normalization and expert input in one submission, while copying the canonical host history only where the checkpoint API requires it. Record scheduled GPU time, wall outside scheduled GPU work, submission count and copied bytes before proceeding to another fusion. Evaluate full and sliding attention separately across early and late batches, then remeasure every candidate on top of the best graph to avoid counting the same time twice. Opening budget

## Numerical and serving controls

Rendered IDs matched on the normal parent prompt, parent follow-up and two worker messages. The named-tool title request appended two forced-tool tokens to the same 446-token prefix in Tule. The first parent tool call used the same 13,697 prompt IDs and generated the same 83 tokens on both engines. Renderer comparison

The Vulkan diagnostic can retain timestamps across submissions with `TULEELK_INKLING_GPU_TIMESTAMPS=buffered`. The cache now counts its private device mirrors against its retention budget and can drop a rebuildable Inkling mirror while keeping its canonical host prefix. The hardware oracle exercises a changed suffix, eviction and subsequent restoration. [Layer probe reproduction](replay.md) · Score file hashes

## Full three-language agent workflow

The two paired orders used fresh native servers, the same effective parent-verifies prompt and the original output limits and tool policy. The wall × peak-driver-VRAM multiplier uses the completed Ollama run in the same pair. Every listed run independently compiled all three programs and verified lines 1 through 100 in each language.

| Run | Agent completed | Task wall, s | Peak driver VRAM, GiB | Peak Linux RAM, GiB | Wall × VRAM, GiB·s | Relative | Output tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| Early Ollama control | No | — | 21.88 | 16.99 | — | — | 10,496 |
| Published Tule control | Yes | 646.89 | 22.37 | 19.20 | 14,471.8 | — | 9,723 |
| Order 1 · Ollama first | Yes | 421.57 | 21.75 | 15.39 | 9,169.2 | 1.00× | 8,348 |
| Order 1 · Tule second | Yes | 639.11 | 21.27 | 17.57 | 13,590.8 | 1.48× | 11,884 |
| Order 2 · Tule first | Yes | 601.92 | 21.46 | 17.40 | 12,918.8 | 1.59× | 11,090 |
| Order 2 · Ollama second | Yes | 372.45 | 21.76 | 15.48 | 8,104.6 | 1.00× | 7,287 |

The early Ollama process stopped after 632.13 s. Its final request used 32,600 prompt tokens and the remaining 168 output tokens of the 32,768-token context. All files passed, while the parent agent failed to finish its report. The scorer retains both outcomes. Driver VRAM and whole-machine Linux RAM overlap on this integrated GPU.

In the first combined Tule run, one C-worker request produced 4,997 tokens, including 13,496 characters of reasoning before the write tool call, and took 395.01 s. Matched-score runs isolate arithmetic and throughput. These native runs include the extra inference, tool calls and scheduling that occurred after the agents chose different continuations. Two completed candidate runs establish success on these cases. A larger set of seeds and tasks is needed to compare failure rates. Request and worker summaries · Source files, compiler checks, memory and fixture records

A subsequent run enabled the deterministic expert router. All three programs passed independently, and the agent finished in 584.30 s with 21.47 GiB peak driver VRAM and 17.96 GiB peak Linux RAM. The resulting 12,545.1 GiB·s was 1.37× to 1.55× the two completed Ollama runs. This later run generated a different continuation and was outside the paired order. [Router timings and validation](../inkling-router-numerics-20261127/README.md)

## A score divergence before sampling

On the captured Rust turn, both engines saw the same 10,320 prompt IDs and 128 continuation IDs with 16 host threads, 512-token batches and a separate last-prompt-token call. Their top predictions agreed on 122 of 129 rows. In both engines, enabling the layer observer reproduced all 129 uninstrumented score rows byte for byte. Mean negative log-likelihood of the recorded tokens was 0.822 on Ollama and 0.928 on Tule.

At position 10,324, the supplied reasoning starts “The user wants a ”. Ollama ranked the next token “Fizz” first. Tule preferred “1” and ranked “Fizz” 2,928th. In the first layer, the Q projection agrees with an independent dequantized-weight FP64 product to about one part in ten million on both inputs. K/V projection, four-tap convolution and normalization agree closely with the independent reference at that position. The post-attention output projection already differs between engines by 0.23% in relative L2. This includes attention over the preceding prefix.

The first change in the selected *set* of eight experts occurs at logical slot 25, physical layer 7 on its second pass. The expert input differs by 4.52% in relative L2, and the raw expert output differs by 28.70%. Each engine selects exactly the eight IDs predicted by an offline FP64 reference using that engine's recorded input and the same router weights and bias. At the final visit only four of the eight selected experts agree. This points upstream of expert selection. The captured row establishes where drift is amplified. The full-window replay below tests individual attention operands. Replacing the sampler cannot change these pre-sampling ranks. Position and rank comparison · Actual per-visit expert IDs · Independent router replay · K/V and output reference

The separate 11k worker showed 29 of 33 top predictions in agreement under the matched last-token-call convention. The observers reproduced all 33 clean rows on both engines. The known position 11,010 falls inside supplied tool text. Worker score comparison

## Where the opening spends its extra nine seconds

One matched 13,697-token opening sampled each process's DRM engine time at the prefill boundaries. Stock Ollama used its compute queue and Tule used its graphics queue. These counters measure scheduled GPU time attributed to the client. They do not identify which individual waits, synchronizations or host operations caused the remaining wall time.

| Engine | Wall seconds | Scheduled GPU seconds | Wall outside scheduled GPU seconds | Issuing thread CPU seconds |
|---|---:|---:|---:|---:|
| Ollama | 33.055 | 32.901 | 0.155 | 11.738 |
| Tule control | 43.213 | 25.904 | 17.309 | 12.175 |
| Tule with integrated optimizations | 42.318 | 25.111 | 17.207 | 12.088 |

Tule spent 17.052 more seconds outside scheduled GPU work and 7.790 fewer seconds scheduled. The net difference was 9.263 seconds. With GPU time held constant, a 5% wall-time lead would require reducing the outside interval from 17.207 to 6.292 seconds. A promising experiment is to carry the multi-token attention output through the residual update, FFN normalization and expert input on device, and checkpoint host history asynchronously. Proving that saving requires timing an implementation on the same prompt. Per-client clocks

## Where the differing expert inputs come from

On the disputed Rust token, a float64 replay with all 1,024 visible positions reproduced Tule's first-layer projected attention output to 0.000020% relative L2 error using its own operands. Substituting Ollama's keys alone changed the gated reference output by 0.125%, its values alone by 0.184%, its relative mask by 0.032%, and its query by 0.000016%. The contributions interact. The key and value histories produced while processing the prompt are the first things to compare on this trace. The local expert router has its own batch and rounding sensitivities, documented separately. Attention operands and substitutions · C-turn predictions · [Router tests](../inkling-router-numerics-20261127/README.md)
