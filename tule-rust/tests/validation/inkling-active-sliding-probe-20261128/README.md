# Incremental spill and allocator controls

Each fresh process ran the same 10,904-token worker, 128 forced steps, deep fork and rewind using the same executable. External prefill calls used 2,048 tokens and internal forwards used 1,024 tokens. All full score files matched. Only the two diagnostic cases requested a glibc trim at the end of prefill. All peak values include model preparation.

| Mode | Prompt + final spill, s | Active decode, s | Restore and fork, s | Opening peak RSS, GiB | Active RSS after 128 tokens, GiB | Driver VRAM at start of decode, GiB | Peak through rewind, GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| control | 26.577 | 6.710 | 0.001 | 2.652 | 2.572 | 17.824 | 2.648 |
| spill | 27.149 | 6.757 | 0.591 | 2.679 | 1.102 | 19.328 | 2.675 |
| incremental | 27.199 | 6.711 | 0.384 | 1.478 | 1.459 | 19.328 | 2.664 |

| Late allocation diagnostic | Before spill, GiB | After spill, GiB | After trim, GiB |
|---|---:|---:|---:|
| control RssAnon | 2.590 | 2.590 | 2.482 |
| control glibc_in_use | 2.404 | 2.404 | 2.404 |
| control glibc_free | 0.157 | 0.157 | 0.157 |
| spill RssAnon | 2.615 | 2.615 | 1.006 |
| spill glibc_in_use | 2.404 | 0.899 | 0.899 |
| spill glibc_free | 0.182 | 1.687 | 1.687 |

The raw JSON records every checkpoint and the active-worker Arc counts. Ownership was checked immediately before release. The experiment restores all spilled pages before the first deep fork. Concurrent shared snapshots and selective hydration belong to the production design.

A late spill freed 1.505 GiB from glibc's in-use count into its allocator free lists. None of the 6,160 expired page allocations still had a second strong owner. In the late-spill diagnostic, an explicit 111 ms glibc trim released that free memory. The equivalent control trim took 8 ms. Incremental mode kept the physical opening working set smaller without a trim. Its separately timed transfers took 0.292 s over the opening and final partial interval. The run included one timing per mode. The baseline and progressive opening measurements precede any allocator trim.

A deep fork currently restores every expired sliding page. That returned the progressive case to a roughly 2.66 GiB peak. A production experiment should retain immutable backing ranges through forks, restore only the preceding 1,024-token window when a host fallback executes, and count device slabs once across workers. Compare two interleaved pairs with shared live siblings, a branch inside an expired interval, and a pressured GPU allocation failure. Verify every vocabulary score row and physical peak RSS as well as total prompt/worker wall time.

The receipts include the original untrimmed pair, the three-arm followup, per-phase allocator and driver readings, test logs and the SHA-256 of each hardware test executable. The hardware probe lives in src/inkling/session/active_sliding_probe.rs and is excluded from production builds.
