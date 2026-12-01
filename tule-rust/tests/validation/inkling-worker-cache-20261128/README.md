# Inkling worker retention on Radeon

[Where Tule loses time and how to qualify a fix](PLAN.md) · [Per-phase wall time across six full runs](workflow-timings.md)

The server accepts `--inkling-secondary-cache-mib 24576` for a 24 GiB combined secondary-history budget. On the large Radeon the validated GPU-first build defaults to separate automatic allowances. Other placements retain the 4 GiB default. The limit charges unique host pages and device mirrors of idle secondary sessions as histories grow. A separate, optional `TULEELK_INKLING_SECONDARY_HOST_MIB` ceiling applies to the host portion. The longest idle history, active generation and weights fall outside the secondary budget. The server reports configured bytes and cache charges under `/capabilities` → `prefix_cache`. A startup check verified CLI precedence over a 4 GiB environment value and zero retained cache bytes.

## Why a worker repeats prompt work

When combined bytes exceed the budget, Tule first tries releasing idle secondary GPU mirrors, which it can rebuild from canonical host pages. If host pages alone exceed the limit, it removes a secondary history. The cache protects the longest history, prioritizes an individually oversized secondary for removal, and otherwise chooses the least recently used secondary. A separate 16-entry limit also applies. When a new request returns, it can fork from the best compatible prefix still present and recompute the missing suffix. The server also replaces shorter snapshots with longer histories and checks sessions out for active evaluation. A disappearing entry can therefore be normal. The server exposes separate counts for host, combined-budget and entry-limit removals, plus mirror releases. Multiple limits can be exceeded on the same removal.

## Two related workers

A cold 13,697-token parent, overlapping 10,358- and 10,360-token siblings and two returns used deterministic four-token completions. The secondary histories used 1.783 GiB of unique host pages. At 1 GiB host-only, six offered snapshots or completions were removed. The workload rose from 60.71 to 102.00 seconds, and return A rose from 0.84 to 21.77 seconds. Rebuilding raised peak process RSS from 5.18 to 6.87 GiB, even though the cache retained fewer pages at drain. At 2 and 12 GiB host-only, five shorter histories were superseded and both workers remained reusable. Each run took 60.5 seconds. The common 4 GiB combined limit applied to these host-only experiments.

## Four divergent workers

The seven serial requests used the same server binary, real tool schemas, model, Vulkan backend, 32,768-token context, 1,024-token prompt batch and greedy four-token completions. Adding distinct names to the first tool forced the four histories to diverge after 289 tokens. Each process started cold and handled a parent, four workers, the oldest worker again and the parent again. Memory was sampled every 50 ms. See matched results for reuse, wall time, peak driver VRAM, process RSS and whole-machine RAM. Linux and driver figures overlap on this integrated GPU.

## Full live validation

Each run independently compiled and checked exactly 100 lines in C, C++ and Rust. The published 4 GiB version took 404.11 seconds with 7,201 generated tokens. The 24 GiB build took 552.42 seconds with 10,537 generated tokens. Main first-response times were 37.30 and 37.84 seconds. The model followed different tool trajectories. The matched four-worker experiment isolates the effect on replay. Live metrics and historical Ollama controls

A separate mirror-restore prototype coalesced page writes and copied packed half values in bulk. With identical upload bytes and output hashes, median global recovery moved from 6.27 to 6.35 ms and sliding recovery from 0.259 to 0.255 ms. The production path retains its existing upload code. Mirror replay

## GPU-first idle storage

At startup on the Radeon 8060S, Linux reported 30.98 GiB and DRM reported a 96 GiB VRAM carveout. After model load the split governor allowed 15.34 GiB secondary host storage and 63.96 GiB device storage on the measured run. It reserves 15% of each pool and one additional GiB for the two-batch estimate here. Other applications, the protected primary and active workers affect later samples. The limits govern cache retention and admission at defined boundaries.

On this board, the default serving profile archives a completed worker's canonical FP16 K/V and FP32 convolution histories into an immutable device-local allocation. The host retains token IDs, page/checkpoint metadata, logits and the last embedding. An active request can publish a shared host snapshot for a sibling until completion. The balanced and max-system profiles retain host histories. Automatic device placement may fall back if device telemetry or allocation fails. A return restores the matched prefix. Multiple workers can read the same immutable archive concurrently. GPU mirrors for sliding attention alone cannot reconstruct overwritten rows or convolution checkpoints.

| Seven identical requests | Split budgets, host histories | GPU-first completed histories |
| --- | ---: | ---: |
| Process peak RSS | 11.92 GiB | 3.31 GiB |
| Peak driver VRAM | 22.10 GiB | 32.71 GiB |
| Total idle host history incl. metadata at drain | 11.43 GiB | 17.52 MiB |
| Retained device history at drain | 4.56 GiB | 11.64 GiB |
| Oldest-worker return | 0.92 s | 1.77 s |
| Wall time | 143.86 s | 153.26 s |

All seven request and output hashes matched. The GPU-first run retained five archives, performed seven successful uploads and six restores, and recorded no archive eviction or failures. These are one cold process per build. The GPU-first build also includes the direct-page publication improvement. Compilation elsewhere on the machine can affect whole-system RAM and wall time. Cache charges and request receipts

On a separate real-Vulkan test using the host-backed policy, an injected exhausted device reading released 144 MiB of secondary mirrors, preserved the canonical worker histories and allowed the returning worker to reuse 269 of 270 prompt tokens with a byte-identical answer. Pressure test receipts

The 13,697-token fixed opening also tested two independent changes. Direct page publication removed 2.508 GiB of copying into host cache pages and reduced median opening time from 35.01 to 34.15 seconds across four runs per build. The experimental Q8 tile reduced its own matched opening median by 0.57 seconds and remains opt-in. A single strict-router opening with both changes took 33.64 seconds and reproduced both full score rows. Direct-page measurements · [Q8 projection qualification](../inkling-q8-wide-20261128/README.md)

In the full GPU-first agent run, the first device-archive implementation retained older continuations after checkout so siblings could use them during restore. Unnamed continuations whose new suffix diverged could keep both versions after completion. The final implementation carries a weak identity reference until a continuation succeeds and retires its exact predecessor at insertion. Concurrent readers keep their archive handles and unrelated branches retain their own entries. The initial live run retained 16 archives totaling 40.58 GiB. The final validated run recorded 11 continuation replacements, eight archives totaling 11.32 GiB and peak driver VRAM of 33.62 GiB, down from 59.19 GiB. The final run took 451.60 seconds, used 7,504 output tokens, and passed all three language checks. Live token trajectories differ. The regression test checks fork correctness, exact resumptions, successful continuation retirement and comparison with a cold run.
