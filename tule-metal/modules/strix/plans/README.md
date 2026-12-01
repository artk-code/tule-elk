# `strix-metal` Next-Session Engineering Plans (Multi-Agent Handoff Index)

This directory contains self-contained, file-and-line-accurate engineering blueprints prepared after commit **`b08e6e6`** so any incoming agent crew (Claude Code, Codex, OpenCode, Hermes subagents, or human kernel engineers) can clone `artk-code/strix-metal` with **zero prior chat context** and execute in parallel without collisions.

---

## 1. Target Hardware, Environment & Safety Rules (`128strixlab`)

- **Compute Node**: `128strixlab` (LAN `10.0.0.72`, SSH alias `ssh 128strixlab` as user `artk`, passwordless).
  - **Do NOT build or load multi-GB GGUF models on `kubuntu-main`** (`10.0.0.164`, only ~10 GB Arc B570). Compile and benchmark on `128strixlab` (`/home/artk/src/strix-metal`).
- **APU / GPU Architecture**:
  - CPU: **AMD Ryzen AI Max+ 395** (`16C / 32T` Zen 5, native 512-bit **AVX-512**).
  - GPU: **Radeon 8060S (`gfx1151` RDNA 3.5)**, `20 WGPs / 40 CUs`, Wave32 native (`1,280` concurrent wave slots across the GPU), `32 MB` Infinity Cache (MALL), `256 GB/s` theoretical LPDDR5X-8000 (`~211–218.5 GB/s` measured sustained non-temporal read ceiling).
- **Strict Memory & Thermal Guardrails (NEVER VIOLATE)**:
  - **UMA BIOS Carveout (`VRAM`)**: `96.00 GiB` total (`84.0 GiB` near-max soft line, `90.0 GiB` at-line, `94.0 GiB` allocator refusal, `96.0 GiB` hard ceiling).
  - **Linux System RAM**: `30.0 GiB` total (`~20.5 GiB` available idle). **NEVER full-file `mmap` a >25 GiB GGUF or `.safetensors` file** without `POSIX_FADV_DONTNEED` chunked `pread`, or Linux page cache eviction will OOM-kill the session.
  - **GTT / Pinned Host-RAM Spill (`Vulkan_Host` / `hipHostMallocMapped`)**: `15.49 GiB` total GTT (**NOT additive with VRAM** — it aliases host RAM). **Hard cap pinned host allocations at `<= 12.0 GiB`** (`strix_massive_init` enforces this).
  - **Thermals**: Warn at **`>= 85°C`** edge/Tctl, clean abort at **`>= 92°C`** (`Tjmax = 100°C`, ACPI critical = `110°C`). Always keep `strix_hw_watchdog_poll` active in prefill/decode loops, and **ping the user immediately if edge temperature ever exceeds `110°C`**.
- **Rootless ROCm Compiler & Profiler Toolchain on `128strixlab`**:
  - System `/opt/rocm` is not used; `Makefile` uses the self-contained ROCm wheel SDK:
    ```bash
    ROCM=/home/artk/ai/amd-ml/.venv/lib/python3.14/site-packages/_rocm_sdk_core
    LLVM_BIN=$ROCM/lib/llvm/bin
    BC_DIR=$ROCM/lib/llvm/amdgcn/bitcode
    ```
  - Every kernel edit **must** pass the 5-HSACO scratch-spill audit (`private_segment_fixed_size: 0` across all 93+ kernels) and `make -j16 test` (`test_kernels`, `test_multiarch`, `test_tokenizer`) plus `mem_info_vram_used` zero-leak check before benchmarking.

---

## 2. Verified Baseline at `@b08e6e6` & Test Model Blobs on `128strixlab`

| Model | GGUF Blob Path on `128strixlab` | `strix-metal` Prefill | `llama.cpp` Vulkan Prefill | `strix-metal` Decode | `llama.cpp` Vulkan Decode | Status & Remaining Gap |
|---|---|---:|---:|---:|---:|---|
| **GLM-4.7-Flash 30B-A3B** (`glm4moelite`) | `/home/artk/.ollama/models/blobs/sha256-9eba2761cf0b88b8bc11a065a7b5b47f1b13ce820e8e492cb1010b450f9ec950` | `462–466 tok/s` | **535.6 tok/s** | **67.3–67.9 tok/s** | `62.15 tok/s` | **Wins decode (+9.7%) & wall**; close `-13%` prefill gap via `v_wmma` & fix `BAT-PREFILL` tok-49 FP32 rounding flip |
| **Qwen3 30B-A3B** (`qwen3moe`) | `/home/artk/.ollama/models/blobs/sha256-58574f2e94b99fb9e4391408b57e5aeaaaec10f6384e9a699fc2cb43a5c8eabf` | **370.0 tok/s** | `194.7 tok/s` | `71.62 tok/s` (`70.65` massive) | **82.02 tok/s** | **Wins prefill (`1.90×`)**, `64/64` parity; close `-1.8 ms/tok` decode gap (`Plan 01`) |
| **Gemma 4 26B-A4B IT** (`gemma4`) | `/home/artk/.ollama/models/blobs/sha256-a8bdd07a49b895083bb1420bb895ad9ab3e3b8f7d5cc42c7582ca0fa765eede2` | **317.2 tok/s** | `193.7 tok/s` | `40.92 tok/s` | **49.11 tok/s** | **Wins prefill (`1.64×`)**, `64/64` parity; close `-4.0 ms/tok` decode gap (`Plan 01`) |
| **Llama 3.2 1B Instruct** (`llama`) | `/home/artk/.ollama/models/blobs/sha256-74701a8c35f6c8d9a4b91f3f3497643001d63e0c7a84e085bed452548fa88d45` | `846.1 tok/s` | **1,451.8 tok/s** | `118.07 tok/s` | **142.60 tok/s** | `64/64` parity; close `-1.5 ms/tok` decode & WMMA prefill (`Plan 01`) |

Reference codebases also present on `128strixlab` for ground-truth checks:
- `llama.cpp` b12177: `/home/artk/src/llama.cpp-b12177` (Vulkan binaries in `build-vulkan/bin/`)
- GLM matched fixture (`100p + 128g`): `/home/artk/src/tuleelk/docs/benchmarks/2026-11-29-glm47-single-c/matched-chat/fixture.json`

---

## 3. Plan Files & Recommended Parallel Crew Partitioning

When dispatching multiple coding agents simultaneously, **never let two agents edit `/home/artk/src/strix-metal` in place at the same time**. Have each agent clone into `/tmp/strix-agent-<N>` on `128strixlab`, own strictly disjoint files, keep edits `< 250 lines` per tool call (never try to emit a 60 KB `.hip` file in one monolithic LLM response), and run uncontended benchmarks serially at merge time.

| Plan File | Priority | Target Outcome | Owned / Touched Files |
|---|---|---|---|
| **[`01-decode-and-wmma-prefill-speedups.md`](01-decode-and-wmma-prefill-speedups.md)** | **P0 (Immediate)** | Beat `llama.cpp` Vulkan across **all 8 cells** (`qwen3moe >= 88 tok/s`, `gemma4 >= 53 tok/s`, `llama >= 150 tok/s`, `glm4` prefill `>= 625 tok/s` + `128/128` `BAT-PREFILL` parity, eliminate duplicate tied-embedding VRAM) | `kernels/strix_gqa_moe.hip`, `kernels/strix_prefill.hip`, `src/universal_model.c`, `src/glm_prefill.c` |
| **[`02-universal-kernel-table-and-frontier-archs.md`](02-universal-kernel-table-and-frontier-archs.md)** | **P1 (High)** | Replace remaining `87–147` VGPR polymorphic switches with `<DType, Regime>` function tables (`<= 48` VGPRs), unify `glm_model.c` + `universal_model.c` into declarative `strix_layer_desc`, and add **Gated DeltaNet** (`Qwen3.5-122B`), **`swiglu_oai` + `attn_sinks`** (`gpt-oss-120b`), **`IQ3_XXS` + PLE** (`Qwen3.8-Flash-Next`), & **Mamba-2 + `NVFP4`** (`Nemotron-3.5`) | `include/strix_ops.h` (new), `kernels/strix_ssm_deltanet.hip` (new), `src/arch_graph.c` (new) |
| **[`03-direct-huggingface-safetensors-execution.md`](03-direct-huggingface-safetensors-execution.md)** | **P1 (High)** | Wire `src/safetensors.c` from `--inspect-hf` into **full end-to-end GPU inference** (`strix_universal_load_hf`), add 2D→3D MoE expert stacking, native `v_dot2_f32_bf16`/`f16` + `FP8_E4M3` kernels, optional AVX-512 load-time `Q8_0`/`Q4_K` quantization, and pure-C `tokenizer.json` loader | `src/safetensors.c`, `include/strix_safetensors.h`, `src/hf_tokenizer.c` (new), `src/universal_model.c` |
| **[`04-paged-kv-long-context-and-coldsec-tiering.md`](04-paged-kv-long-context-and-coldsec-tiering.md)** | **P2 (Scale)** | Replace contiguous `max_ctx` KV (`OOM` >64K) with 16-token **Paged KV + HIP VMM demand pages**, `Q8_0 c_KV + F16 k_pe` MLA KV compression (`202K–262K` ctx), dynamic `kv_splits = 1..32`, CoW Radix Prefix Cache, Split-GGUF shards, & **ColdSec** `io_uring` `O_DIRECT` NVMe expert slots (`>108 GiB` models) | `include/strix_kv.h` (new), `src/kv_paged.c` (new), `src/coldsec_slots.c` (new), `src/gguf.c` |
| **[`05-sampling-grammar-openai-server-and-mtp.md`](05-sampling-grammar-openai-server-and-mtp.md)** | **P2 (Serving)** | Replace greedy-only `argmax` with full GPU/CPU **sampler chain**, speculative GBNF / JSON-schema grammar, pure-C `epoll` **OpenAI `/v1/chat/completions` + `/v1/responses` SSE + `<tool_call>` parser** (drop-in replacement for `ollama-slot` in Hermes/Grok harnesses), continuous batching (`M ∈ {1,2,4,8}` `hipGraph`s), and **GLM-4.7 MTP / N-gram speculative decode (`110–135+ tok/s`)** | `src/sampler.c` (new), `src/grammar.c` (new), `src/http_server.c` (new), `src/speculative.c` (new), `src/main.c` |
