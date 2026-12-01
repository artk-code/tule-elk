# Three-language Grok workflow on Inkling 2 Mini

The three-language launcher pins Grok's parent and worker context dates to November 25, 2026. The parent-verifies profile adds one instruction assigning each writer a single file and assigning compilation, output verification and any necessary repair to the parent. The original profile retains the historical task text. Both use the same external validator on the saved sources. The actual caller, request count and reported output tokens are recorded in each run's `fixture.json`. [Fixture implementation](../../../../tools/grok_three_fixture.py)

The proxy keeps the client capture and the effective upstream body. The original November 25 and 26 openings both yield SHA-256 `51c60e73e05f51e199acdd225567ad7befc47be30cb35d8afa391391b513e29f` after pinning the date. The parent-verifies opening on both engines is `7f002b3b284f23c717e7c5ba7984d64dd41aba237d905fd8456225da013ff0c7`. Tool results, caller-authored dates, files and sampling choices are preserved. Later tool replies can still change the model's trajectory. [Previous date crossover](../regression/README.md)

From this workspace the native launcher accepts `python3 inkling-resident-bench/full_optimized.py BINARY OUTPUT --workflow parent-verifies`. The corresponding Ollama launcher accepts `python3 inkling-bench/full.py OUTPUT --workflow parent-verifies`. Omitting the workflow selects the original task and pins the date. The Tule measurements used the same resident-attention binary, 512-token prefill batches, matrix expert prefill and CPU decode feedback as the previous resident run. The launches used the same GPU sequentially. Launchers and raw traces

## Results

| Engine | Programs verified | Wall | Output tokens | Peak driver VRAM | Peak Linux RAM | Wall × VRAM | Relative score |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ollama 0.40.18 | 3/3 | 8m 12.6s | 10,347 | 21.84 GiB | 15.74 GiB | 10,758 GiB·s | 1.00× |
| Tule resident attention | 3/3 | 15m 21.1s | 9,678 | 22.37 GiB | 17.84 GiB | 20,604 GiB·s | 1.92× |

Both sets of language workers made six requests and issued exactly three tool calls, all file writes. The parent handled compilation and verification. Tule had 19 worker requests in the earlier slow run. It completed this profile 5m 23.5s sooner. Both the date and the task wording changed relative to that run. The comparison between engines above holds those two inputs fixed. Timing is one complete run per engine. Linux RAM covers the whole machine and overlaps driver VRAM on the integrated GPU. Tule request and tool timeline · Ollama request and tool timeline

Ollama completed 1.87× faster despite generating 669 more tokens. Given the same opening request JSON, Tule encoded 13,727 prompt tokens and Ollama encoded 13,697. Ollama first streamed model output at 37.94 s and generated 83 tokens for its first terminal call. Tule first streamed at 104.73 s and generated 804 tokens for its first task-list call. The 30-token discrepancy also appeared on the original prompt. Its contribution to the choice of tool is unknown. On the fixed-ID replay, Ollama was 3.60× faster for prefill and 1.73× faster for decode. Tule's expert and feedback phases took 7.22 s and 3.34 s in the profiled replay. The comparable wall-time measurement for Ollama's entire 2,048-token prompt was 4.11 s. [Paired GPU and wall-time traces](../README.md)

The new Tule run's validator checked the generated C, C++ and Rust output without altering the sources. The same validator passed all three Ollama sources. Check the parent tool timelines and effective requests before drawing conclusions about instruction-following from elapsed time. Trace archive checksum
