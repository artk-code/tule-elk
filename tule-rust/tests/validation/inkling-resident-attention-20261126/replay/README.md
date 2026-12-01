# Matched attention replay on Radeon 8060S

Keeping the query, relative, sink and gate projections on the GPU cut logical prompt downloads by 2.40 GiB. Each layer visit still returned its K/V projections and final attention output to the CPU. The experiment preserved all 33 greedy winners and used the same number of synchronous readbacks. Prompt and decode timings moved in opposite directions, and the run-to-run control spread exceeded the mean difference. Individual timings, counters and logit comparisons

| 2,048 prompt IDs + 32 forced IDs | Control mean | Resident mean |
|---|---:|---:|
| Prompt wall time | 15.139 s | 14.971 s |
| Forced decode wall time | 2.064 s | 2.095 s |
| Prompt readbacks | 1,105 | 1,105 |
| Prompt activation downloads | 6.575 GiB | 4.176 GiB |
| Prompt activation uploads | 13.054 GiB | 11.006 GiB |
| Readbacks per forced token | 145 | 145 |
| Mean sampled peak driver VRAM | 17.438 GiB | 17.438 GiB |
| Mean sampled peak process RSS | 0.800 GiB | 0.795 GiB |
| Inference wall time × peak driver VRAM | 299.99 GiB·s | 297.60 GiB·s (0.992×) |

Four fresh processes ran in control, resident, resident, control order with the same executable. Individual prompt times were 14.919, 15.010, 14.932 and 15.359 seconds. All used the same GPU lock, Inkling 2 Mini GGUF, 32,768-token context, eight CPU workers, 512-token batches, matrix IQ4 prefill and CPU feedback during decode. The only engine setting varied was `TULEELK_INKLING_RESIDENT_ATTENTION`. The launch binary at SHA-256 `cf7bc255a61a457957189f59f9409dc6ec84c65dbaa5231d49f6c693eaecc8fa` used the first query-resident implementation with the native WGSL sqrt/divide clip. Later numerical corrections require a separate run. No GPU timestamp instrumentation ran in these four timing processes.

The score uses measured prompt plus decode time and sampled peak driver VRAM during those two phases. Setup, case verification and fork checks are outside that time window. The memory sampler polled every 100 ms. Whole-machine Linux RAM peaked at 11.14–12.30 GiB across runs. Driver and kernel counters can overlap on the integrated GPU. Full scripts, command lines, token IDs, raw counters and memory samples

The two repeats within each mode produced byte-identical logits. Across modes, comparison of all 6,601,914 FP32 values gave mean absolute difference 0.326 and maximum 3.510. First and last top-64 sets shared 62 and 59 IDs, respectively. Across the 32 scored target IDs, mean absolute logit difference was 0.161 and the maximum was 1.144.

A separate cache test diverged from a 1,183-token parent at position 1,027. Both modes reused exactly that many IDs and generated the same four token IDs as fresh sessions. Explicit truncation to position 1,027 forced replay from the 1,024-token checkpoint. All three checked vocabulary rows were byte-identical to the matching fresh state within each mode. Verification records and per-row logit comparisons
