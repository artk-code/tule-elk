# Getting Inkling ahead of Ollama on the Radeon 8060S

Start from the published build `b3a80fb`, the recorded Inkling GGUF and Ollama 0.40.18. I propose a 5% lead as the engineering target on this machine. Report opening prompt time, single-stream decode, and the live workflow independently. Claim a workflow win only when Tule passes all three languages, completes faster, and improves wall × peak driver VRAM against a fresh paired Ollama run.

| Workload | Tule baseline | Ollama baseline | Proposed target | Savings required |
|---|---:|---:|---:|---:|
| 13,697-token opening prompt | 42.60 s | 33.01 s | ≤31.36 s | 11.24 s |
| 11k worker, single-stream forward | 52.48 ms/token | 38.94 ms/token | ≤37.00 ms/token | 15.48 ms/token |
| Uncapped C, C++ and Rust workflow | Remeasure main | Remeasure stock | ≤0.95× paired Ollama wall and wall × VRAM | Establish from fresh controls |

The opening already uses less driver VRAM at 17.75 versus 21.05 GiB. Its wall × VRAM score is still 1.10× Ollama. The historical 207-second workflow gap mixes different generated lengths, tool turns, overlap and serving behavior. [Opening and worker results](README.md) · [Live workflow evidence](../inkling-serving-fairness-20261127/README.md)

## 1. Establish comparable controls and locate the first consequential score divergence

Run the opening and 11k worker at each engine's serving settings, then with the same token IDs, 512-token batches, 16 CPU threads and a separate last-prompt-token call. Record GGUF hash, build, device, cache state, backend, threads, batch, token tape and fixture hashes. Warm and cold results need separate rows. Use serialized, alternating control/candidate runs. Record narrow forward time and broad wall intervals independently, with issuing-thread CPU and GPU scheduled time over matching boundaries. Use separate diagnostic runs for queue and GPU timestamps. Buffer query results until the measured interval ends so the probes do not add a wait at each layer. Run one paired live baseline early enough to reveal whether first content, generated length, retries or request overlap dominates today's workflow.

On the worker, native runs agreed on 31/33 top predictions. Both disagreements occurred inside supplied tool text. Changing only the last-prompt call in Ollama changed three of its own top predictions. Check the rendered input IDs for the title request, assistant coding turns and real tool follow-ups first. Compare margins and teacher-token likelihoods at the first consequential assistant decision, as well as at the known tool-text witness (position 11,010). With the same input, capture embeddings, Q/K/V, attention output, convolution and residual, loop feedback, top-eight expert IDs/weights, expert sum and logits. Bisect by logical layer and loop pass. Replay the first disputed operator with identical input/weights against a scalar reference. Revisit sampling only if identical logits and RNG produce different draws. [Control results](README.md) · [Renderer and coding fixtures](../inkling-parity-execution-20261127/README.md)

## 2. Compare three prompt hypotheses on the same build before choosing a kernel

| Candidate | Historical diagnostic spread | Experiment that distinguishes the cause |
|---|---:|---|
| Indexed expert gate/up and down | ~4.11 s | Capture actual route IDs, expert occupancy, quantization, useful and padded rows by chunk. Replay routing/gather, gate/up, and down separately on sparse and busy experts. Compare against stock on the same shapes; retile only where multiply dominates. |
| Attention scan and reduction | ~3.27 s | Split sliding and full attention, early and late batches. Compare identical query and KV shapes, including relative attention charges on stock. Test the slow shape against both the current specialization and its fallback. |
| Attention projections | ~2.74 s | Separate Q/K/V/O and dynamic-tap projections. Compare aligned matrix shapes and isolate shared-input staging from multiplication before testing projection grouping. |

These figures come from different runs, batching choices and fusion boundaries. Their sum is about 10.1 s, already below the 11.24 s required for a 5% lead. Measure host-only preparation and transfer gaps in parallel. The full-KV host-copy experiment saved 27 ms in its timed prompt region, so it has low priority. Promote the largest **reproduced wall-time** improvement; run the next ablation against that new baseline and recalculate the gap. Historical phase comparison · Updated attention timings

## 3. Recover decode overlap and measure the cost of each graph change

On the 11k worker, the two feedback boundaries total 9.00 ms/token. Even removing them for free leaves 6.48 ms/token to reach the target. Earlier broad clocks measured 34.77 ms of scheduled GPU work for Tule and 37.48 for Ollama. Confirm those clocks on published main, then identify the longest GPU-idle intervals by logical visit, including residual preparation, allocation, transfer and queue submission.

1. Use the existing single-submit prototype as a diagnostic control. Give O-convolution history per-logical-layer device storage and measure it in isolation. It could avoid 552,960 of the 609,176 extra upload bytes per token. Publish transfer counts and wall time, including fork, rewind, ring wrap and budget fallback. The original prototype removed 20 waits yet added 1.99 ms/token inside waits on affected visits.
2. Test the **fourth feedback controller** between resident attention and expert routing. Its current host interval totals 3.12 ms/token. Keep the attention residual, gain/forget blend and expert input resident through that dependency. Compare against the existing path and against the history-only ablation. Advance if clean worker wall improves and the calibrated trace explains where the time went.
3. Test the three Q/K/V controllers only after the fourth has a favorable measured tradeoff, or if the new trace identifies an independent win. Their incoming-residual dependency sits in a 5.88 ms/token host interval. Time the extra GPU work and expose any new idle gap. The separate frozen-message overlap trial yielded 0.19 ms/token in one pair.
4. Recompute the remaining budget. If feedback work moves to the GPU and scheduled time approaches the 37 ms target, prioritize the largest measured device kernels. If host gaps dominate, address the measured dependency or staging cost. Check clean wall, GPU scheduling and CPU overlap after every composition. [Worker queue evidence](README.md) · [Broad-clock method](../inkling-host-gap-20261127/overlap-method.md)

## 4. Test serving throughput separately from single-stream speed

Replay the existing three-worker, fixed 640-token HTTP fixture. Record per-request first content, cached prefix IDs, generated IDs, queue delay, aggregate tokens/s, cancellation, streaming and tool completion. Test batching one ready decode position from independent sessions against current time-slicing. Each request must retain its own KV state, sampler and cancellation behavior. Graduate a batching prototype only if the mixed workflow improves without a material first-content or single-user latency regression. Keep a fixed-arrival trace of the previously stalled C worker. [Serving fixtures and fairness controls](../inkling-serving-fairness-20261127/README.md)

## 5. Decide what ships

For arithmetic-preserving optimizations, require byte-identical scores on the 33-row opening and worker fixtures, all 129 rows on each C and Rust coding fixture, and matching branch/fresh results after rewind. Exercise cancellation, convolution checkpoints and capability/budget fallback. A confirmed semantic bug deserves its own reference-backed fix and explicitly revised golden output.

For performance promotion, run at least two alternating control/candidate pairs on the isolated GPU. Report the individual runs, paired deltas, driver VRAM, Linux RAM and wall × driver VRAM. Repeat when the result is inside control variability. Finally run both **native servers** through the same uncapped three-language validator in both engine orders with fresh cache state, equivalent configured sampling and the same timeouts. Require independent compilation and all 100 output lines for C, C++ and Rust. Publish total wall, peak memory, first content, generated tokens, repair/tool turns and per-worker completion. A win on an individual kernel or forced tape earns credit on that workload; the paired live run decides the end-to-end claim. [Validator](../../../tools/benchmark_grok.py)
