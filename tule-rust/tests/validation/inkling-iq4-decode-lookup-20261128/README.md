# Packed IQ4 lookup with paired gate/up

The 10,904-token Inkling worker used the frozen 32,768-token context, 8 CPU workers, 1,024-token prefill batches, native fast router and a Radeon 8060S. For the IQ4 decode path we replaced dynamic indexing of the 16-entry codebook with signed byte extraction from four packed constants. The shipping code already paired gate/up activation loads. A separate earlier experiment had tested packed levels before simultaneous gate/up was introduced.

| Metric | Dynamic lookup | Packed lookup |
|---|---:|---:|
| 128-step clean times in ABBA order, ms/token | 52.121, 52.112 | 52.293, 51.893 |
| Median across clean runs, ms/token | 52.116 | 52.093 |
| Last 32 positions in those runs, median ms/token | 52.388 | 51.706 |
| Separate 11,000 + 32 trace, IQ4 gate/up ms/token | 5.994 | 6.023 |
| Separate 11,000 + 32 trace, IQ4 down ms/token | 3.871 | 3.685 |

The combined 128-step wall difference was 0.045%, and the two paired comparisons favored different variants. IQ4 down gained 0.186 ms/token while gate/up cost 0.029 ms/token. The full-worker results do not justify changing the production kernel. All 129 full vocabulary rows of each timing run and all 33 rows of each traced run matched their existing reference files bit-for-bit.

The test used one binary at base 4f3cc18 with a pipeline specialization switch. Clean runs disabled timestamp collection. Two separate GPU traces each covered 1,408 IQ4 and 128 Q8 expert visits over 32 tokens. The summary contains per-run timings and raw full-score hashes. The receipts include the exact benchmark program, options, executable SHA, measurements and GPU timestamps. The candidate patch is retained solely for reproducibility.
