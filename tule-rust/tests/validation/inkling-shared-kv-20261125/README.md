# Inkling shared host KV on forked turns

On the Radeon 8060S, four branches from a 2,048-token opening retained five prompt histories. Sharing host KV pages cut their reported cache capacity by 80.3% and peak server RSS by 1.88 GiB. The release server returned the same bytes on every request and reported exactly 1,803 cached token IDs on every fork. Requests, responses and 100 ms memory samples

| Measurement | Previous release | Shared host pages |
|---|---:|---:|
| Retained cache capacity after the fifth request | 3.286 GiB | 0.648 GiB |
| Server RSS after the fifth request | 2.884 GiB | 0.986 GiB |
| Peak sampled server RSS | 2.884 GiB | 1.005 GiB |
| Peak driver VRAM | 18.764 GiB | 18.764 GiB |
| Peak whole-machine Linux RAM | 11.710 GiB | 11.067 GiB |
| Session GPU KV across retained histories | 1.577 GiB | 1.577 GiB |
| Cold opening wall time | 20.98 s | 21.11 s |
| Median fork wall time, four requests | 3.18 s | 3.02 s |

The previous release is the verified binary documented at `a6651f3`. The second run isolates the KV change at `b82b160`. Both started fresh with the same published Inkling 2 Mini IQ4_NL checkpoint, eight CPU workers, a 32,768-token context, 512-row prompt batches, CPU decode feedback and identical greedy sampling. Each request used the first 2,048 IDs of the recorded Grok opening and requested one token. Each fork changed the ID at position 1,803 and kept the other positions. The sequential runs provide a controlled comparison of memory allocation. Timing values represent one sequence per binary. The Linux and driver memory counters overlap on this integrated GPU. [Original input and benchmark methodology](../inkling-speed-20261125/README.md)

The runtime packs keys and values into 128-token pages and shares each populated page across forks. If a branch appends into a shared partial page, it copies only its visible part. The cache's byte budget counts shared pages and immutable recurrent rows once across retained entries. Each session retains its own Vulkan KV mirror. The CPU reads the same half-precision values from page slices. The GPU upload path splits writes at ring boundaries and host page boundaries. [Host KV implementation](../../../src/inkling/kv.rs)
