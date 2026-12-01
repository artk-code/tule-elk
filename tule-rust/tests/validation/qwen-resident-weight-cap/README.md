# Resident Vulkan weight placement

The Radeon 8060S (RADV) served the same four-token greedy completion under each placement. Every successful request returned `4\n5\n`. The device and mapped columns give actual encoded weight bytes after the response. Upload, eviction and whole-graph counts are differences between the ready server and the completed request.

| Model | Placement | Device weight bytes | Mapped weight bytes | Uploads | Evictions | Whole-graph submissions |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-30B-A3B | Max VRAM or 17,691 MiB cap | 18,549,872,640 | 0 | 0 | 0 | 5 |
| Qwen3-30B-A3B | Strict mixed or balanced | 9,207,060,480 | 9,342,812,160 | 0 | 0 | 5 |
| Qwen3-30B-A3B | Stream, 1,024 MiB | 1,073,567,744 | 0 | 10,129 | 9,439 | 0 |
| Qwen3-30B-A3B | Max system | 255,252,480 | 0 | 10,129 | 10,128 | 0 |
| Qwen3-0.6B | Max VRAM or 493 MiB cap | 516,426,752 | 0 | 0 | 0 | 5 |
| Qwen3-0.6B | Strict mixed or balanced | 257,433,600 | 258,993,152 | 0 | 0 | 5 |
| Qwen3-0.6B | Stream, 192 MiB | 200,297,472 | 0 | 984 | 937 | 0 |
| Qwen3-0.6B | Max system | 127,626,240 | 0 | 984 | 983 | 0 |

The balanced profile with only 1 MiB of mapped RAM and the stream device cap selected the matrix cache for both models. Both strict resident modes rejected 1 MiB device budgets before accepting work. Each fully resident MoE request used 240 routed GPU steps, corresponding to five forward passes through 48 layers. The stream path also used GPU expert products, so the whole-graph and upload counters distinguish these placements. KV, staging and work buffers are separate allocations.

The release executable was built with GPU Vulkan from `d2f50e4`, SHA-256 `b57246f63875174fcff0a9ec4f02ed723a179e6095369f70f6197660a14950f0`. To repeat, give each invocation a fresh output directory. The runner retains server command lines, logs, HTTP responses, and both backend snapshots.

```sh
python3 check.py --binary /path/to/tuleelk --model /path/to/qwen3-30b-a3b.gguf --output /tmp/moe-placement
python3 check.py --binary /path/to/tuleelk --model /path/to/qwen3-0.6b.gguf --dense --small-mib 192 --output /tmp/dense-placement
```
