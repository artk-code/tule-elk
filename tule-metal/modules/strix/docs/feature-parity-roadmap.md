# `strix-bare` Feature-Parity & Production Engineering Roadmap

**Target Platform:** `128strixlab` — AMD Ryzen AI Max+ 395 (16C/32T Zen 5, AVX-512), Radeon 8060S (`gfx1151`, RDNA 3.5, 40 CUs / 20 WGPs, Wave32, native `v_dot4_i32_i8` & `v_wmma_*`), 96.00 GiB BIOS VRAM carveout, 30 GiB Linux host RAM (12 GiB safe warm arena, 15.49 GiB GTT non-additive), 2 TB YMTC PC411 NVMe, Linux 7.0.0-42 + ROCm 10.1 (`libamdhip64.so.7`).

**Reference Codebases Audited on `128strixlab`:**
- `/home/artk/src/strix-bare` (current baseline: 3,823 LOC across 12 files)
- `/home/artk/src/llama.cpp-b12177` (production C++ engine + server + MTP + ClassLRU MoE cache + GGML HAL)
- `/home/artk/src/tuleelk` (26,904 LOC native Rust engine: OpenAI Chat/Responses parity, GLM XML tool streaming, `llguidance`, CoW paged KV, UMA auto-cache, `dlopen` CUDA/HIP + Vulkan backends)
- `/home/artk/src/moeserve` (demand-allocated sparse Vulkan KV, expert streaming/prefetch/transfer modes, 3-vendor platform router)
- `/home/artk/inference-research/` (Grok/Qwen/Hermes agent harnesses, Ollama slot fork, ColdSec 3-tier >96 GiB MoE planner, hardware operational guardrails)

---

## 1. Executive Baseline & Gap Audit

### 1.1 Measured `strix-bare` Baseline (GLM-4.7-Flash Q4_K_M, `sha256-9eba2761...`, 17.70 GiB)

Verified directly on `128strixlab` against `/home/artk/src/tuleelk/docs/benchmarks/2026-11-29-glm47-single-c/matched-chat/fixture.json` (100 prompt tokens, 128 greedy continuation tokens, 4,096 context):

| Metric | `strix-bare` (current) | `llama.cpp-b12177` Vulkan | `tuleelk` Vulkan | Strix Halo Roofline (210–230 GB/s) |
|---|---:|---:|---:|---:|
| Cold load + repack + graph | **3.01 s** | ~3–4 s | ~3–5 s | — |
| Exact greedy parity (128 tok) | **128 / 128** | 128 / 128 | 128 / 128 | — |
| 100-tok prompt prefill | **2,153.5 ms** (46.4 tok/s, 1-by-1) | **186.7 ms** (535.6 tok/s) | 239–250 ms | ~45–80 ms (WMMA) |
| Streaming decode (`t=1`) | **43.28 tok/s** (23.11 ms/tok) | **62.31 tok/s** (16.05 ms/tok) | ~54.2 tok/s | **83–91 tok/s** (11–12 ms/tok) |
| Active weight bytes / token | 2.525 GB (2,408 MiB) | 2.525 GB | 2.525 GB | 2.525 GB |
| VRAM footprint (4k ctx) | 17.70 GiB weights + 211.5 MiB KV | 18.29 GiB peak | 18.38 GiB peak | 17.9 GiB |

**Decode Bandwidth Profile Breakdown (`pos=110`, profiled sum 26.93 ms; hipGraph 23.11 ms):**
- `moe_5exp_gu_q8`: **10.957 ms (40.7%)** on 814.0 MB -> **74.3 GB/s** (primary decode bottleneck; fixing to ~195 GB/s recovers ~6.8 ms/tok alone)
- `attn` projections (`qkv_a` 2.35 + `qb` 1.55 + `kb` 0.84 + `vb` 1.74 + `o_proj` 2.21): **8.677 ms (32.2%)** on 840.8 MB -> **96.9 GB/s**
- `moe_5exp_dn_res`: **3.089 ms (11.5%)** on 544.9 MB -> **176.4 GB/s** (healthy)
- `lm_head_q6k`: **1.288 ms (4.8%)** on 260.2 MB -> **202.0 GB/s** (near physical ceiling)
- `layer0_dense`: 1.062 ms (3.9%) | `norm+router+k4`: 0.790 ms (2.9%) | `mla_1stage_q8`: 0.661 ms (2.5%, grows $O(\text{pos})$) | `post_a_rope_kv`: 0.371 ms (1.4%) | `argmax`: 0.010 ms (0.0%).

**Critical Strategic Insight:** `strix-bare` has already proven that a ~3.8k LOC pure-C + HIP + `gfx1151` assembly engine achieves bit-exact 128/128 token parity with `llama.cpp` and near-roofline throughput on tuned kernels (`202 GB/s` on `lm_head_q6k`, `176 GB/s` on `moe_5exp_dn_res`). Its two immediate compute deficits — `moe_5exp_gu_q8` bandwidth inefficiency (74 GB/s) and total absence of multi-token batched GEMM/FlashAttention prefill (11.5× behind `llama.cpp`) — must be resolved early because batched execution is a hard prerequisite for continuous batching, MTP verification, and 200k-context serving.

### 1.2 Comprehensive Feature-Parity Matrix

| Capability Domain | `strix-bare` (Today) | `llama.cpp-b12177` | `tuleelk` | `moeserve` | Target for `strix-bare` |
|---|---|---|---|---|---|
| **HTTP / OpenAI API** | CLI fixture replay only | Full HTTP/SSE (`cpp-httplib`), Chat/Responses/Anthropic/Embeddings/Metrics | Native Rust Chat + Responses + Completions + Embeddings + `/capabilities` + Bearer auth | Python proxy + stdin JSON worker | **Pure-C `epoll` HTTP/1.1 + SSE**: Chat, Responses, Completions, `/tokenize`, `/apply-template`, `/health`, `/capabilities`, `/metrics` |
| **Tokenizer & Templates** | Vocab string print only (no encoder, no templates) | Full GGUF BPE/SPM + native C++ Jinja + auto-parser | Native BPE/SPM + MiniJinja + GLM native/Ollama tool-format parity | Uses `libllama` + custom GLM-4.7 renderer | **Pure-C GGUF BPE/SPM** (byte-exact merge ranks + regex/DFA pre-tokenizer) + built-in renderers + C Jinja2 subset |
| **Tool-Call & Reasoning Parsing** | None | PEG/auto-parser (`chat-peg-parser.cpp`, 20+ model parsers), streaming diffs | Streaming `GlmCallStream` + `ToolProse` holdback + Draft 7/2020-12 schema validator + Ollama/Native modes | Buffered GLM tool support | **Pure-C incremental state-machine + PEG parser**: GLM XML, Qwen/Hermes JSON, DeepSeek, reasoning separation, batch & per-call streaming + schema validator |
| **Sampling & Grammar** | GPU 2-stage greedy `argmax` only | 16+ composable samplers, GBNF, JSON-Schema->GBNF, lazy triggers, reasoning-budget, `llguidance` | Native + Ollama-order sampler profiles, `llguidance` strict JSON Schema, seeded RNG | Delegates to `libllama` | **Composable C sampler chain** (top-k/p, min-p, dynatemp, typical, XTC, penalties, DRY, logit_bias, reasoning-budget) + GPU fast-path / UMA zero-copy + **GBNF + `llguidance` C-ABI** with speculative check |
| **KV Cache & Prefix Reuse** | Static monolithic contiguous F16 (`max_ctx=4096`), 1 slot | Unified cell KV, F16/Q8_0/Q4_0, `server_prompt_cache` host RAM snapshots, SWA/hybrid/MLA | CoW 128-tok paged host KV, shared GPU KV bank + host tail swap, UMA `AutoCache` (85% watermark) | Vulkan 4 MiB sparse demand-KV (saved 9.54 GiB VRAM @ 202k ctx) + host prefix cache | **Paged (16/32-tok) + HIP VMM demand-backed KV** (F16 & Q8_0-`c_KV`/F16-`k_pe` MLA + GQA) + **Radix tree CoW prefix cache** + 2-tier VRAM/RAM archive |
| **Prefill & Continuous Batching** | 1-by-1 `prefill1_graph` (46 tok/s), 1 slot | Multi-slot `update_slots()`, mixed prefill+decode ubatches, chunked prefill, `can_batch_with` | Up to 3 resident Inkling slots, exclusive prefill + round-robin decode quantum | Single-stream worker | **WMMA/MMQ batched prefill + multi-vec small-batch decode** + iteration-level scheduler with chunked prefill (Sarathi style) + `hipGraph` batch-size buckets |
| **Speculative Decoding / MTP** | None | `draft-mtp` (`deepseek2`/`glm4-moe`/`qwen35`/`nemotron-h`), `draft-simple`, `eagle3`, `dflash`/`dspark`, 4× n-gram | None | None | **Native GLM-4.7 NextN/MTP (blk.47) chained drafting** + exact greedy & rejection-sampling verification + **N-gram/prompt-lookup fallback** for MTP-stripped blobs |
| **>96 GiB MoE Streaming / ColdSec** | All weights eagerly in VRAM (17.7 GiB GLM only) | `TENSOR_READ_LAZY` + ClassLRU (`--moe-cache-mib`), per-layer `--n-cpu-moe` | Host weight cache + explicit VRAM budgets | Streaming ClassLRU + `MADV_NORMAL` + prefetch + `Vulkan_Host` shared/hybrid banks | **Split-GGUF + MXFP4** + live `ffn_moe_topk` telemetry + **ColdSec `map.json` 3-tier engine** (84 GiB GPU / 12 GiB pinned RAM / NVMe `io_uring`) + ClassLRU dynamic cache + flat-layer `k`-slot mode |
| **Hardware Abstraction & Models** | Hardcoded HIP + `gfx1151` ASM + GLM-4.7-Flash dims | `ggml-backend` vtable (HIP/CUDA/Vulkan/Metal/SYCL/CPU), 100+ model graphs | `dlopen` CUDA/HIP + Vulkan + CPU; Llama/Qwen2/3/3MoE/Mixtral/GLM/Inkling | 3-vendor platform router (`platform.cpp`: AMD/NV/Intel × native/Vulkan/CPU) | **Pure-C `strix_hal` vtable + `dlopen` backend plugins** (ROCm `gfx1151` primary, Vulkan SPIR-V, CUDA, ROCm generic, CPU AVX-512/NEON, Metal) + data-driven multi-arch loader |

---

## 2. Deep-Dive Architectural Audit Across All 7 Domains

### 2.1 Pillar 1: Pure-C OpenAI SSE HTTP Server, Tokenizer, Templates & Tool-Call Parsing

**Lessons from Reference Repos (`inference-research/agents/02-harness.md`, `06-do-not.md`, `tuleelk/docs/COMPATIBILITY.md`, `moeserve/src/engine/prompt.h`):**
1. **Why stock `llama-server` broke local Grok/Qwen agent loops:** Raw `llama-server` failed GLM-4.7 tool-call extraction on Ollama-exported blobs because Ollama's GLM blob embeds a generic ChatML `tokenizer.chat_template` instead of GLM-4.7's native `[gMASK]<sop><|system|>...<tools>...</tools>...<tool_call>fn<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` syntax. `strix-bare` MUST detect `glm4moelite` / mismatched generic templates and select the verified GLM-4.7 renderer (just as `tuleelk/src/templates/glm4.7-flash.jinja` and `moeserve/src/engine/prompt.h` do).
2. **Never silently truncate context or cap completions:** Local Grok/Qwen harnesses depend on full native windows (`202,752` for GLM-4.7-Flash, `262,144` for Qwen3-Next/Gemma4, `131,072` for 128k models) and `16,384` / unlimited completion budgets. Over-window inputs MUST return explicit HTTP 400 errors; context exhaustion during generation MUST report `finish_reason: "length"` (Chat) or `status: "incomplete"` (Responses).
3. **Never leak incomplete UTF-8 or raw tool tags over SSE:** Buffer trailing partial UTF-8 sequences (1–3 bytes) and ambiguous tag prefixes (`<`, `<th`, `<tool_`, `{`) before flushing SSE `delta.content`.

**Pure-C Architecture (Zero C++ Runtime, Zero Heavy Dependencies):**
- **HTTP/1.1 + SSE Core (`src/http_server.c`, `include/strix_http.h`):**
  - Single-reactor or 2-thread `epoll` non-blocking TCP listener (`SO_REUSEPORT`, `TCP_NODELAY`), cleanly decoupled from the GPU scheduler thread via lock-free SPSC/MPSC ring buffers (`task_queue` -> scheduler -> per-connection `eventfd`-woken SSE token rings).
  - Hand-written zero-copy HTTP/1.1 request parser (Content-Length + chunked body, Keep-Alive, CORS `OPTIONS`, `Authorization: Bearer` validation). Loopback (`127.0.0.1`) default; non-loopback (`0.0.0.0`) requires `--api-key-env` or explicit `--allow-lan-no-auth` (so `10.0.0.72` kubuntu harnesses keep working without friction).
  - SSE writer with `Transfer-Encoding: chunked`, automatic `: ping\n\n` keepalive every 30 s during long prefills (`llama.cpp` `sse_ping_interval`), immediate cancellation on `EPOLLRDHUP`/`EPIPE` propagating `SLOT_CANCEL` to the GPU scheduler at the next token boundary.
  - Arena-allocated pure-C JSON parser/emitter (`src/strix_json.c`, ~900 LOC, SIMD-accelerated string scanning & RFC 8259 strict validation, zero `malloc` churn per SSE delta).
- **Required Endpoint Surface:**
  - **Inference (P0):** `POST /v1/chat/completions`, `POST /v1/completions` (accepts string or `int32_t[]` token-ID arrays for deterministic replay), `GET /v1/models`, `GET /v1/models/{id}`, `GET /health`.
  - **Agentic & Introspection (P1):** `POST /v1/responses` + `GET/DELETE /v1/responses/{id}` (in-memory LRU cap 128, typed SSE lifecycle events: `response.created`, `response.output_item.added`, `response.reasoning_text.delta`, `response.output_text.delta`, `response.function_call_arguments.delta`, `response.completed`), `GET /capabilities` (exposes active slots, queue depth, VRAM/RAM KV budgets, sampler profile, GLM tool format, MTP/ColdSec status), `GET /metrics` (Prometheus text exposition), `POST /tokenize`, `POST /detokenize`, `POST /apply-template`.
  - **Extended Parity (P2/P3):** `POST /v1/embeddings` (last-token/mean L2-normalized hidden state), `POST /v1/messages` (Anthropic Messages API compatibility, matching `llama.cpp-b12177`), `POST /slots/{id}` (save/restore/erase).
- **Pure-C Tokenizer (`src/tokenizer.c`, `include/strix_tokenizer.h`):**
  - Load `tokenizer.ggml.{model, pre, tokens, scores, merges, token_type, bos_token_id, eos_token_id, add_bos_token, eog_ids}` from GGUF.
  - **BPE engine (`gpt2` / `glm4` / `llama3` / `qwen2`):** Hash table mapping `(tok_a, tok_b) -> (merge_rank, merged_id)` using GGUF merge-table order as priority (NOT vocab ID order — critical Tule Elk pitfall), double-array or radix trie for special/control tokens (`<|user|>`, `<|assistant|>`, `<think>`, `</think>`, `<tool_call>`, etc.), compiled DFA/table-driven pre-tokenizer per `tokenizer.ggml.pre` (ASCII/UTF-8 Unicode category tables from `llama.cpp/src/unicode-data.cpp` ported to static `const` C arrays).
  - **SentencePiece BPE (`llama`):** Score-ranked merge heap + byte-fallback `<0xXX>` tokens.
  - **Parity Gate:** Byte-for-byte identical token IDs against `llama.cpp-b12177 /tokenize` across `glm4`, `qwen2`, `llama3`, and `gemma4` test corpora (including emoji, CJK, whitespace, and control-token injection).
- **Chat Template & Streaming Tool-Call Parser (`src/chat_template.c`, `src/tool_parser.c`):**
  - Built-in fast C renderers for Tier-1 architectures (`glm4.7-flash`, `qwen3`, `deepseek`, `gemma4`, `llama3`) + compact pure-C Jinja2 subset VM (~1.5k LOC: `if/elif/else`, `for/loop.index0/loop.first`, `set/namespace`, `macro`, `tojson`, string split/strip/in) for arbitrary GGUF templates.
  - `--glm-tool-format native|ollama` (matching Tule Elk `glm_tool_format.rs`: `ollama` renders compact per-line declarations and recursively sorts parameter keys on `/v1/responses`).
  - **Incremental Output Parser (`strix_output_parser`):**
    - Handles thinking channel (`<think>...</think>` -> `delta.reasoning` & `delta.reasoning_content` + `reasoning_tokens` count; respects `reasoning_effort: "none"` by prefilling `</think>`).
    - Handles GLM-4.7 XML calls (`<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>`), Qwen3/Hermes JSON calls (`<tool_call>{...}</tool_call>`), and generic fenced JSON calls.
    - Supports both `--glm-tool-stream batch` (validate entire turn before emitting calls; safest for all-or-nothing clients) and `--glm-tool-stream call` (port of Tule Elk's `GlmCallStream`: emit each schema-validated call immediately on `</tool_call>`).
    - **Pure-C JSON Schema Validator (`src/json_schema.c`):** Validates every parsed tool call's name and argument JSON against the declared Draft 7 / 2020-12 schema subset (`type`, `properties`, `required`, `additionalProperties`, `enum`, `const`, `items`, `anyOf`/`oneOf`/`allOf`/`not`, `$defs`/`$ref`, numeric/string bounds, regex `pattern`) before publishing; reorders client `role: "tool"` replies by `tool_call_id` to match GLM's positional `<tool_response>` format.

---

### 2.2 Pillar 2: Full Sampling, Penalties, Reasoning-Budget & Structured-Grammar Stack

**Target Architecture (`include/strix_sampler.h`, `src/sampler.c`, `src/grammar.c`):**

1. **Composable C Sampler Chain (`strix_sampler_t`):**
   ```c
   typedef struct strix_token_cand {
       int32_t id;
       float   logit;
       float   p;
   } strix_token_cand_t;

   typedef struct strix_cand_array {
       strix_token_cand_t *data;
       size_t              size;
       int32_t             selected;
       uint8_t             sorted;
   } strix_cand_array_t;

   typedef struct strix_sampler_ops {
       const char *name;
       void (*apply)(void *ctx, strix_cand_array_t *cands);
       void (*accept)(void *ctx, int32_t token);
       void (*reset)(void *ctx);
       void *(*clone)(const void *ctx);
       void (*free)(void *ctx);
   } strix_sampler_ops_t;
   ```
   - **Full Parity Sampler Set:**
     - Modifiers: `logit_bias`, `penalties` (`repeat_penalty`, `frequency_penalty`, `presence_penalty` over per-slot ring buffer `penalty_last_n`), `dry` (DRY n-gram multiplier/base/allowed_length/breakers), `reasoning_budget` (5-state FSM: `IDLE -> COUNTING -> WAITING_UTF8 -> FORCING -> DONE`, identical to `llama.cpp-b12177/common/reasoning-budget.h`).
     - Filters: `top_k`, `top_p` (nucleus), `min_p`, `typical_p`, `top_n_sigma`, `xtc`.
     - Temperature & Selection: `temp`, `temp_ext` (dynamic temperature), `greedy`, `dist` (seeded `mt19937` for Ollama reproducibility or `xoshiro256**`), `mirostat_v2`.
     - **Filter-Order Profiles:** Default `llama.cpp` chain (`penalties -> dry -> top_k -> typical -> top_p -> min_p -> temp -> dist`) AND `--glm-sampler ollama` profile (`top_k=40 -> top_p=0.95 -> min_p=0.01 -> temp=1.0`, matching Ollama `glm-4.7-flash` defaults audited in `tuleelk/docs/COMPATIBILITY.md`).
2. **Strix Halo Zero-Copy UMA + GPU Fast-Path Sampling:**
   - **Greedy / Unconstrained Fast Path:** Retain `strix_argmax_stage1/2` on GPU (0.010 ms, 4-byte D2H readback — zero regression!).
   - **GPU Pre-Filter / UMA Mapped Logits:** On Strix Halo UMA, allocate `d_logits` in coherent pinned host-mapped memory (`hipHostMallocMapped`) or run a GPU warp-select top-`K` (`K=256..1024`) when `top_k > 0` and no full-vocab penalty/grammar precedes `top_k`. Even full-vocab host sampling over `154,880` floats (`619 KB`) via AVX-512 radix-select/partial-sort on Zen 5 runs in **< 0.18 ms** with zero PCIe DMA transfer on UMA!
   - **Logprobs Support:** Return `top_logprobs` (0–20) directly from the post-softmax candidate array before/after sampling as requested.
3. **Two-Tier Constrained Decoding / Grammar Stack:**
   - **Tier A — Pure-C GBNF + JSON-Schema-to-GBNF Compiler (`src/grammar_gbnf.c`, `src/schema_to_gbnf.c`):**
     - Port `llama-grammar.cpp` pushdown automaton (~1.2k LOC C) + `json-schema-to-grammar.cpp` (~1.0k LOC C) + lazy trigger words/tokens (`<tool_call>`) so reasoning and prose run at 100% unconstrained speed until a tool tag activates the grammar.
     - **Speculative Grammar Check (`common/sampling.cpp` optimization):** Sample candidate token $t$ first; verify $t$ against the active grammar state in $O(1)$; ONLY compute the full 154,880-token validity mask and resample if $t$ violates the grammar (eliminates >90% of grammar overhead on well-behaved models!).
   - **Tier B — Optional `llguidance` C-ABI Engine (`src/grammar_llg.c`):**
     - Dynamic `dlopen("libllguidance.so")` using the exact C header (`llguidance.h`) proven in both `llama.cpp-b12177` and `tuleelk`.
     - **Key improvement over Tule Elk:** Build the `LlgTokenizer` (`TokTrie`) **once at model load** and share/clone immutable matcher factories across requests (Tule Elk noted per-request trie rebuild overhead in `COMPATIBILITY.md`).
     - Apply the 154,880-bit (`19.4 KiB`) bitmask directly to `logits[]` with an AVX-512 masked blend (`vblendmps`) in **< 25 µs**.
     - Strict HTTP 400 validation before SSE headers on invalid schemas or unsupported extensions (`x-guidance`, external `$ref`, combining `stop` with constrained JSON).
4. **Stop-String & EOG Engine:**
   - Multi-pattern rolling suffix matcher supporting up to 8 stop strings (max 1,024 bytes each), holding back bytes only when the tail of the decoded stream is a non-empty prefix of any stop string.

---

### 2.3 Pillar 3: Paged / Radix Prefix-Cached KV Cache (F16 / Q8_0) + Demand Residency

**Memory Math for GLM-4.7-Flash MLA (47 layers, 1 latent vector = 512 `c_KV` + 64 `k_pe` = 576 dims):**

| KV Format | Bytes / tok / layer | Bytes / tok (47L) | 4k ctx | 32k ctx | 202,752 ctx (Full GLM) | Attention Decode BW Benefit |
|---|---:|---:|---:|---:|---:|---|
| **F16** (current) | 1,152 B | 54.14 KiB | 211.5 MiB | 1.65 GiB | **10.22 GiB** | 1.00× baseline |
| **Q8_0 `c_KV` + F16 `k_pe`** (recommended default for long ctx) | 672 B (512B qs + 32B d + 128B k_pe) | 31.59 KiB | 123.4 MiB | 0.96 GiB | **5.96 GiB** (-41.7%) | **~1.71× faster** + native `v_dot4_i32_i8` |
| **Pure Q8_0** (all 576 dims) | 612 B (18 × 34 B) | 28.76 KiB | 112.4 MiB | 0.88 GiB | **5.43 GiB** (-46.9%) | **~1.88× faster** (verify RoPE sensitivity on `k_pe`) |

**Key Architectural Design (`include/strix_kv.h`, `src/kv_paged.c`, `src/kv_radix.c`):**
1. **Paged Block Allocator (`PAGE_TOKENS = 16` or `32`):**
   - For MLA (`PAGE_TOKENS = 16`), one page across all 47 layers is `866 KiB` (F16) or `505 KiB` (Q8_0 `c_KV` + F16 `k_pe`) — or allocated per-layer in `[n_pages, PAGE_TOKENS, 576]` slabs for coalesced 128-bit GPU reads.
   - **SoA Page Layout for Q8_0 MLA:** Within each page, store `qs[PAGE_TOKENS][512]` (int8, 16-byte aligned), `scales[PAGE_TOKENS][16]` (fp16), and `k_pe[PAGE_TOKENS][64]` (fp16). During decode attention, quantize `q_nope_absorbed[512]` to Q8 once in registers/LDS and execute `v_dot4_i32_i8` directly against paged `qs`, while keeping the 64-dim RoPE dot product in F16/FP32 for zero positional degradation!
   - **Generic GQA / SWA Support:** For non-MLA models (Qwen3, Llama, Gemma4), allocate separate K and V physical page pools `[n_pages, n_kv_head, PAGE_TOKENS, head_dim]` with optional per-layer sliding-window ring eviction (`swa_window`) and hybrid recurrent/SSM state checkpoints (for Qwen3-Next / Nemotron-H / Inkling-style models).
2. **HIP Virtual Memory Demand-Backed Pool (`hipMemAddressReserve` / `hipMemCreate` / `hipMemMap`):**
   - Mirrors MoeServe's proven Vulkan 4 MiB sparse demand-KV win (**saved 9.54 GiB VRAM at 202k ctx with -0.07% decode impact**), ported natively to ROCm VMM APIs.
   - Reserve virtual address space for the full logical pool (`--ctx 202752` × `--parallel N`), commit physical 2 MiB / 4 MiB granularity chunks on demand as pages are allocated, and unmap/release physical pages when idle prefixes are evicted or purged.
3. **Long-Context Split-K MLA FlashDecoding (`strix_mla_flash_decode_paged`):**
   - Current `strix_mla_flash_decode_1stage_q8` launches only 20 WGs (1 per head), which starves the 40 CUs once `seq_len > 1,024`.
   - Upgrade to **2-stage Split-K Paged FlashDecoding**: dynamically select `n_splits = clamp(seq_len / 512, 1, 32)` (keeping 1-stage zero-scratch path for `seq_len <= 1024`), indirect lookup via `block_table[slot][page_idx]`, outputting `(m, l, o)` partials to a tiny scratch buffer (`20 * 32 * 512 * 4 = 1.25 MiB`) reduced by a 20-WG epilogue directly into `d_ctx_q8`.
4. **Radix Tree Prefix Cache (`src/kv_radix.c`) + 2-Tier VRAM/RAM Archive:**
   - Page-aligned radix tree where each edge holds `PAGE_TOKENS` exact token IDs + `uint64_t hash` + physical `page_id` + `ref_count` + `last_used_tick`.
   - **Zero-Copy Copy-on-Write (CoW) Forking:** Multiple concurrent conversations, tool-loop turns, and subagent forks sharing a 12k-token system+tool prefix point to the EXACT SAME physical VRAM pages (`ref_count > 1`). Only the final partial page (< `PAGE_TOKENS`) is copied on divergence (fixing MoeServe's 661 s -> 63 s prefix recomputation bottleneck!).
   - **`prompt_cache_key` Pinning:** Optional client-supplied key (1–64 bytes, Tule Elk pattern) prioritizes retaining that session's leaf against LRU eviction.
   - **UMA-Aware Auto-Budget & Host RAM Archive (Tule Elk `AutoCache` lesson):**
     - Probe `/sys/class/drm/card*/device/mem_info_vram_{total,used}` and `/proc/meminfo` (+ cgroup v2 `memory.max`/`memory.current`).
     - Recognize Strix Halo's split-carveout geometry (`vram_total > host_ram_total`): enforce independent VRAM (target ≤ 85% / ≤ 84 GiB) and host RAM (≤ 12 GiB shared pool) caps!
     - Evict cold unreferenced radix leaves asynchronously from VRAM pages into pinned host RAM blocks (keeping radix metadata intact) and restore on prefix hit via async SDMA before evicting completely.

---

### 2.4 Pillar 4: Batched Prefill & Continuous Batching (Iteration-Level Scheduling)

**Why This Is Non-Negotiable:** Today `strix-bare` runs 100 prompt tokens in **2,153.5 ms** (vs `llama.cpp` 186.7 ms). On a real 10,751-token Grok coding prompt, 1-by-1 prefill would take **~232 seconds per turn** vs **~15–18 seconds** with batched WMMA prefill! Furthermore, continuous batching (`B = 4..8` simultaneous users/subagents) and MTP verification (`K+1 = 4` tokens) both depend on multi-token kernels.

**Two Distinct Compute Regimes on `gfx1151` (40 CUs, Wave32, 64 KB LDS/CU):**

1. **Small-Batch Multi-Vector Decode Kernels (`M = 2..16` tokens — Continuous Batching & MTP Verification):**
   - At `M <= 16`, inference on Strix Halo is still **LPDDR5X bandwidth-bound** (arithmetic intensity < 32 ops/byte).
   - **Key Win:** Load each quantized weight superblock (`Q4_K`, `Q6_K`, `Q8_0`) **once** from DRAM and dot-product against all `M` activation vectors held in LDS/VGPRs!
   - Expected scaling: `M = 4` tokens takes ~1.15–1.30× the time of `M = 1` -> **3.1–3.5× aggregate tok/s** (and makes 4-token MTP verification nearly free!).
   - For MoE (`M = 2..16`), build a tiny GPU token-to-expert routing table (`expert_id -> list of (token_idx, weight)` for the ≤ `4M` active pairs); coalesce shared experts and deduplicate experts hit by multiple tokens in the batch (very frequent in continuous batching and MTP!).
2. **Prefill Quantized GEMM Kernels (`M = 32..512` tokens — Chunked Prefill):**
   - Leverage RDNA 3.5 native Wave32 **INT8 WMMA** (`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`) and **FP16 WMMA** (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`), following `llama.cpp`'s `mmq.cuh` RDNA 3.5 tiling (`BM=64/128, BN=64, BK=64`) and Tule Elk's 2-plane signed-INT8 cooperative-matrix Q4_K/Q6_K design.
   - **Grouped Batched MoE GEMM (`strix_moe_grouped_gemm`):**
     1. Compute router logits `[M, 64]` + top-4 sigmoid/bias/norm -> `route_ids[M, 4]`, `route_wts[M, 4]`.
     2. GPU counting sort (`64`-bin histogram + Blelloch prefix sum in 1 WG) -> `exp_offsets[65]` and `sorted_tok_map[4M]`.
     3. Gather `x_q8` into expert-contiguous buffer `x_sorted[4M, K]`.
     4. Launch persistent tile-mapped grouped GEMM over non-empty `(expert_e, tile_m)` work items (skipping zero-token experts completely!) for `gate+up+SwiGLU` and `down`.
     5. Weighted scatter-add `y_sorted` back to `d_x[M, 2048]` + add dense shared-expert GEMM (`M` tokens).
   - **Batched Paged MLA Prefill FlashAttention:**
     - **Short/Medium Prefix (`kv_len <= 4096` or `M >= 64`):** Unabsorbed FlashAttention-2 with `v_wmma_f32_16x16x16_f16` (decompress `K = c_KV @ W_KB`, `V = c_KV @ W_VB` per KV tile or once for the chunk, run causal WMMA tile `Br=64, Bc=32`, write `c_KV` + `k_pe` directly into paged KV).
     - **Long Prefix Resume (`kv_len >> M`, e.g., 512-token new turn over 100k cached prefix):** Absorbed latent FlashAttention over paged KV avoids `20×` decompression memory blowup!
   - **Target:** Close the 100-token prefill gap from **2,153 ms -> < 150 ms (> 650 tok/s)**, beating `llama.cpp` Vulkan's `186.7 ms`!
3. **Iteration-Level Continuous Batching Scheduler (`src/scheduler.c`, `include/strix_sched.h`):**
   - **Mixed `strix_ubatch` Design (Sarathi-Serve Chunked Prefill):**
     - Max token budget per step `n_ubatch = 512` (configurable).
     - Every iteration: admit ALL ready decode slots first (1 token each, or `K+1` tokens for MTP), then fill remaining token budget `n_ubatch - n_decode_tokens` with a chunk from the active prefill slot(s).
     - **Zero-Starvation Guarantee:** Active streaming clients maintain smooth ITL (< 35–45 ms) even while a 32k-token prompt is prefilling!
     - **Short-Tool Burst Mode (Tule Elk lesson):** If an active decode slot is inside a short forced/JSON tool call, allow bounded decode burst priority before admitting a huge new prefill.
   - **Batch-Bucketed `hipGraph` Capture:**
     - Replace scalar `strix_decode_state` with `strix_batch_desc_t` in device memory (`n_seq`, `token_ids[MAX_BATCH]`, `positions[MAX_BATCH]`, `seq_lens[MAX_BATCH]`, `page_table_ptrs[MAX_BATCH]`).
     - Pre-capture `hipGraphExec_t` for decode-only batch buckets `M ∈ {1, 2, 4, 8}` (updating `d_batch_desc` via a single async `hipMemcpyAsync` before `hipGraphLaunch` — zero graph re-capture!). Mixed/prefill steps (`M > 8`) launch directly on `eng->stream`.

---

### 2.5 Pillar 5: GLM-4.7 MTP (Multi-Token Prediction) Speculative Decoding

**Critical Finding from `128strixlab` Blob Audit:**
Inspecting `/home/artk/.ollama/models/blobs/sha256-9eba2761...` confirmed **844 tensors (blocks `0..46` only) and ZERO NextN/MTP tensors** — Ollama's quantizer stripped block 47! Upstream GLM-4.7-Flash (and Unsloth/llama.cpp GGUF conversions without `--no-mtp`) retain `glm4moelite.nextn_predict_layers = 1`, adding **block 47**:
- `blk.47.nextn.eh_proj.weight` (`[4096, 2048]`)
- `blk.47.nextn.enorm.weight` (`[2048]`), `blk.47.nextn.hnorm.weight` (`[2048]`)
- `blk.47.nextn.shared_head_norm.weight` (`[2048]`, optional fallback to `output_norm.weight`)
- Standard MLA + 64-expert MoE tensors for `blk.47.*` (~380 MiB total in Q4_K_M; **~52 MiB active** + 260 MiB shared `output.weight` = **~312 MiB per draft step**, ~1.5–1.8 ms on Strix Halo!).

**Exact Implementation Blueprint (Aligned with `llama.cpp-b12177/src/models/deepseek2.cpp` `graph_mtp` & `common/speculative.cpp`):**
1. **GGUF & Model Loader Extension:**
   - Parse `<arch>.nextn_predict_layers` (supports `0`, `1`, or `N` chained MTP blocks for DeepSeek-V3/V4, GLM-4.7/5, Qwen3.5, Step-3.5).
   - Load `blk.<n_layer + j>.*` into `eng->mtp_layers[j]`, sharing `w_emb` and `w_output` with zero weight duplication unless optional `nextn.embed_tokens` / `nextn.shared_head_head` exist.
   - Allocate a dedicated lightweight 1-layer paged KV cache (`d_mtp_kv`, only **1.15 KiB/tok F16** or **672 B/tok Q8_0** — 128 MiB at full 202k ctx!).
2. **Trunk Hidden-State Capture (`h_nextn`):**
   - During trunk forward (both prefill and verify), copy pre-`output_norm` `d_x` (`[M, 2048]` FP32) into `d_h_nextn` (only 8 KB/token; stays on GPU!).
   - Maintain per-slot `pending_h[2048]` carryover on GPU across decode steps (eliminates redundant host round-trips!).
3. **1-Layer MTP Forward Kernel (`strix_mtp_step`):**
   - **New fused kernel `strix_mtp_eh_fuse_q8`:** Takes `(d_h_in[2048], tok_id)` -> embeds `tok_id` (`w_emb`), computes `RMSNorm(e, enorm)` and `RMSNorm(h, hnorm)` in LDS, quantizes `[e_norm || h_norm]` (4096 dims = 128 Q8 blocks), projects through `eh_proj` (`[2048 x 4096]`) -> `d_x_mtp[2048]` in **1 single kernel launch**!
   - Executes standard 10-kernel MLA+MoE layer on `mtp_layers[0]` with `d_mtp_kv`, saves output `d_h_mtp` for chaining, runs `shared_head_norm` + `w_output` LM head -> draft logits.
   - **Auto-Regressive Chaining (`K = 1..4` draft steps):** Feed `(d_h_mtp, draft_tok_j)` into step `j+1` (`pos + j + 1`), capturing a dedicated `mtp_draft_graph` (zero CPU launch overhead during drafting!).
   - **Adaptive Draft Length:** Dynamically tune `K ∈ [1, 5]` per slot via EMA of acceptance rate $\alpha$ (drop to `K=1` when $\alpha < 0.4$, increase to `K=4..5` on code/JSON where $\alpha > 0.85$).
4. **Lossless Target Verification & Rollback:**
   - Run 1 trunk forward pass with `M = K + 1` tokens `[last_accepted, draft_0, ..., draft_{K-1}]` using the Phase 2 small-batch multi-vector kernels.
   - **Greedy (`temp == 0`):** Compare `argmax(target_logits[i]) == draft[i]` directly on GPU; emit `n_accepted + 1` tokens (accepted drafts + bonus token from first mismatch or position `K`).
   - **Stochastic (`temp > 0`):** Perform exact Leviathan/Chen rejection sampling using saved draft candidate distributions `q_i` (`spec_draft_q`) and target distributions `p_i`: accept `draft[i]` with probability $\min(1, p_i(d_i)/q_i(d_i))$; on first reject, sample from $\text{norm}(\max(0, p_i - q_i))$. Mathematically guarantees **zero distribution shift**.
   - **Grammar Compatibility:** Clone lightweight grammar state before verifying, advance on each accepted draft token, and apply grammar mask to the bonus token (or fall back to `K=1` on high-rejection constrained schemas).
   - **O(1) KV & MTP Catch-Up:** Decrement logical `seq_len` in trunk and MTP paged KV caches to discard rejected tail positions, copy `d_h_nextn[n_accepted]` into `pending_h`, and run 1 fast batched `mtp_catchup` step on accepted tokens not yet in `d_mtp_kv`.
5. **Zero-Weight Speculator Fallback (For MTP-Stripped Blobs like Current Ollama GLM-4.7-Flash):**
   - Implement pure-C **Prompt-Lookup / N-gram Speculator (`ngram-mod` + `ngram-cache`)** (~400 LOC): hashes 3-to-6-token suffixes from the prompt + generated history (especially lethal on tool-call loops, code editing, and JSON schemas where boilerplate repeats!). Plugs into the **exact same `M = K+1` verification & KV-rollback machinery**, delivering immediate 1.3–2.0× speedups on existing Ollama blobs without waiting for MTP-intact GGUF exports!

**Projected Performance on `128strixlab` (GLM-4.7-Flash Q4_K_M):**
- Post-Phase-0 base decode (`M=1`): ~14.5 ms/tok (~69 tok/s)
- 3-token MTP cycle: 3 × 1.6 ms draft (`4.8 ms`) + `M=4` trunk verify (`18.5 ms`) = `23.3 ms` for `~2.6–3.2` tokens -> **112–137 tok/s effective decode**!

---

### 2.6 Pillar 6: Strix Halo >96 GiB MoE Streaming & ColdSec 3-Tier Residency

**Hard Physical & Policy Constraints on `128strixlab` (from `inference-research/agents/03-what-we-did.md`, `05-coldsec.md`, `06-do-not.md`):**
- **VRAM Carveout:** `96.00 GiB` fixed (soft/near-max budget **84 GiB**, at-line **90 GiB**, hard stop **96 GiB**). **NEVER shrink the BIOS carveout.**
- **System RAM / GTT:** ~30 GiB Linux DRAM, `15.49 GiB` GTT heap (**NOT additive to VRAM**). Safe pinned warm arena cap: **12 GiB** (never map >12 GiB onto host-visible GPU buffers; 16 GiB fails).
- **NVMe Cold Tier:** 2 TB YMTC PC411 (~1.5 TB free, ~5–7 GB/s sequential / high-QD `io_uring` read).
- **Primary Target Workload:** Unsloth **DeepSeek-V4-Flash-0731 `UD-Q4_K_XL`** (~284B total, 13B active, **~155 GB** split GGUF, ~96% routed experts kept bit-exact in **MXFP4** — **NEVER re-quantize experts to IQ2/IQ3**). Also covers Qwen3-235B-A22B, DeepSeek-V3/R1, Kimi-K2.
- **No CPU GEMM on Cold Misses:** CPU and iGPU share the same LPDDR5X bus; computing cold experts on Zen 5 wastes memory bandwidth and skips GPU matrix units. Always fetch cold sector -> GPU scratch slot -> iGPU GEMM.

**Concrete Engineering Components (`include/strix_tier.h`, `src/gguf_shards.c`, `src/coldsec_runtime.c`, `src/moe_cache.c`):**

1. **Split-GGUF Multi-Shard Reader + MXFP4 / Extended Quants:**
   - Parse `*-00001-of-0000N.gguf` shards (resolving `split.count` / `split.no` / `split.tensors.count` metadata) into a unified `strix_gguf_set` where each tensor records `(shard_idx, abs_file_offset, nbytes)`. Open every shard with BOTH `mmap` (for metadata/hot load) and an `O_DIRECT` fd (for deterministic NVMe `io_uring` cold reads that do not thrash Linux page cache!).
   - **Native MXFP4 Support (`STRIX_TYPE_MXFP4`):** OCP E2M1 4-bit FP values + shared E8M0 8-bit exponent per 32-element block (`17 bytes/block`). Implement lossless SoA repack (`qs[16B]` + `e8m0[1B]` aligned) AND a direct raw-block GPU kernel (`v_perm_b32` / 16-entry FP16 LUT in VGPRs -> `v_fma_f32` / `v_wmma_f32_16x16x16_f16`) so cold NVMe sectors execute with **ZERO CPU repacking latency**!
   - Also add `Q5_K`, `IQ4_NL`, `IQ4_XS`, `BF16`, `F16` weight kernels to cover every model on `128strixlab` (Gemma 4 BF16, Qwen3-Next, Inkling IQ4_NL, DeepSeek-V4 MXFP4).

2. **Atomic Expert-Sector Representation & Repack Strategy:**
   - One **Expert Sector** `(layer, expert)` bundles `(gate, up, down)` spans atomically (ColdSec contract: never split gate/up/down across tiers).
   - **Solving the Cold-Miss Repack Tax:** In `strix-bare`, resident VRAM weights use SoA repacking for max `v_dot4` throughput. For cold SSD misses (~2–6 MiB/sector):
     - **Option A (Zero-CPU-Copy Raw Kernel):** Execute GPU scratch-slot experts using dedicated raw-GGUF-block kernels (`strix_moe_raw_q4k` / `strix_moe_raw_mxfp4`) — **0.00 ms CPU repack**, DMA directly from `io_uring` bounce buffer to GPU scratch!
     - **Option B (AVX-512 Streaming Repack on Promotion):** Only run 16-thread AVX-512 SoA repack when promoting a sector into the resident GPU tier (background, rate-limited).
     - **Optional Packed Gate+Up Sidecar (MoeServe lesson):** Support combined `ffn_gate_up_exps` tensors natively so gate+up is 1 contiguous `preadv` span instead of 2 seeks.

3. **Zero-Overhead Router Telemetry (`strix_moe_trace`):**
   - Directly closes the missing GPU collector gap documented in `coldsec/docs/OBSERVE.md` and `PROCMON.md`.
   - Maintain a small lock-free ring buffer (`d_trace_ring` in coherent UMA memory) where `strix_fused_ffn_router` appends `(layer, route_ids[0..k-1])` when `--moe-trace <path>` is enabled. A background logger thread flushes JSONL lines `{"class":"<req_class>","layer":L,"expert":E}` directly compatible with `coldsec trace` / `coldsec place`.

4. **ColdSec `map.json` 3-Tier Runtime (`--coldsec-map <map.json>`):**
   - Parse ColdSec's exact JSON contract (`refused`, `coverage`, `always_on_tier`, `tiers["L:E"] ∈ {gpu,ram,ssd}`, `sectors["L:E"] = [[off,len],...]`). **Hard-fail on `refused: true` or short `pread` reads.**
   - **Per-Layer Residency Indirection Table on GPU (`d_expert_loc[n_layer][n_expert]`):**
     ```c
     typedef struct __attribute__((aligned(16))) {
         uint8_t  tier;        // 0=GPU_PINNED, 1=GPU_CACHE_SLOT, 2=RAM_ARENA, 3=SSD_COLD
         uint8_t  flags;       // bit0=raw_layout, bit1=mxfp4, bit2=q4k, bit3=q6k
         uint16_t slot_id;     // index into GPU bank or scratch slot
         uint32_t _pad;
         uint64_t gpu_va_base; // direct GPU virtual address (VRAM or hipHostRegister RAM!)
     } strix_expert_loc_t;
     ```
   - **Execution Paths by Tier:**
     - **Always-on (`embed`, `attn`, `norms`, `router`, `shexp`, `lm_head`):** Pinned in GPU VRAM first; fail load if always-on + KV reserve > 84 GiB.
     - **`GPU_PINNED` (Hot Tailed Sectors):** Read directly from VRAM SoA banks at full ~200 GB/s speed.
     - **`RAM_ARENA` (Warm 12 GiB `mlock()`ed + `hipHostRegister` Arena):**
       - On Strix Halo UMA, GPU kernels can read `hipHostRegister` pointers **directly with zero extra copy** (MoeServe `shared` mode win!), OR copy asynchronously on a dedicated `transfer_stream` into a GPU scratch slot overlapped with preceding compute. Enforce a hard **12 GiB** ceiling on registered host memory (`06-do-not.md`).
     - **`SSD_COLD` (Cold Sectors & Flat-Layer `k`-Slot Mode):**
       - Immediately after `router` completes on layer `L`, read `route_ids[0..k-1]` (16–32 bytes from coherent UMA memory, ~2 µs — no full stream stall if overlap-scheduled!).
       - For any `SSD_COLD` miss: issue batched `io_uring` `IORING_OP_READV` (3 spans: gate, up, down) directly into a pinned bounce buffer -> async SDMA copy to one of `k` (or `2k` double-buffered) **GPU scratch slots** -> patch `d_expert_loc` -> launch MoE kernel -> release scratch slot.
       - **Prefetch & Pipeline Overlap:** Overlap layer `L` cold NVMe reads with layer `L` shared-expert compute (and across layers via 1-layer predictive/speculative prefetch when MTP draft tokens are known!).
       - **Rate-Limited Promotion Policy (`coldsec/docs/DESIGN.md`):** Never promote on a single miss; never promote during prefill; at most 1 hot/warm swap per `N` decode tokens (e.g., `N = 64`) driven by exponentially decayed CRF heat.
   - **Dynamic ClassLRU Mode (`--moe-cache-mib <MiB>` when no static `map.json` is supplied):**
     - Port `llama.cpp-b12177/src/llama-moe-cache.cpp`'s 8-class frequency-decayed **ClassLRU** (`crf_half_life = 128`) + MoeServe's validated enhancements:
       - Minimum reservation of `n_expert_used` slots per quant group before proportional budget split.
       - Coalesced adjacent uploads, `POSIX_MADV_NORMAL` for contiguous lazy mappings, and `io_uring` prefetch up to 32 MiB/callback.
       - Flat-layer detection (if layer entropy / unique hits > 85% of experts, switch layer to `k`-slot streaming so it doesn't evict tailed layers!).
   - **Live Hardware Safety Watchdog (`src/hw_monitor.c`):**
     - Polls `/sys/class/drm/card*/device/mem_info_vram_used` and `/sys/class/hwmon/hwmon*/temp*_input` (`edge`, `Tctl`) at 1 Hz:
       - Refuses VRAM growth past 84 GiB (soft) / 90 GiB (evict KV/cache) / 96 GiB (hard stop).
       - Thermal alerts: warn at 85°C, throttle/pause new admissions at 92°C, emergency stop + alert at 110°C.

---

### 2.7 Pillar 7: Multi-Backend Hardware Abstraction (`strix_hal`) & Multi-Architecture Engine

**Design Principle:** Preserve `strix-bare`'s ultra-lean bare-metal DNA (fused super-kernels, zero graph-interpreter overhead, ~10–15k LOC total) while cleanly separating **Model Logic**, **Hardware Execution**, and **Serving**. Learn directly from `ggml-backend-impl.h` (buffer/device/stream/event abstraction), `tuleelk/src/gpu/driver.rs` (`dlopen` runtime driver loading), and `moeserve/src/engine/platform.h` (explicit 3-vendor routing & capability checks).

**3-Layer Clean C Abstraction:**

1. **Layer A — `strix_hal` Device/Memory/Execution Vtable (`include/strix_hal.h`):**
   - **Zero compile-time vendor SDK lock-in:** Core binary links only `-lm -lpthread -ldl`. Backends compile to isolated `.so` plugins (`libstrix_backend_rocm.so`, `libstrix_backend_vulkan.so`, `libstrix_backend_cuda.so`, `libstrix_backend_cpu.so`, `libstrix_backend_metal.so`) loaded via `dlopen`.
   - **Explicit Platform & Vendor Router (`src/platform.c`, MoeServe pattern):**
     - CLI flags: `--platform auto|rocm|vulkan|cuda|metal|sycl|cpu`, `--gpu-vendor auto|amd|nvidia|intel`, `--device <idx|name>`.
     - Probes PCI vendor/device IDs (`0x1002` AMD, `0x10de` NVIDIA, `0x8086` Intel) and backend capability flags (`CAP_GRAPH`, `CAP_VMM_SPARSE`, `CAP_WMMA_I8`, `CAP_WMMA_F16`, `CAP_DP4A`, `CAP_COHERENT_HOST`, `CAP_TIMESTAMPS`).
     - Deterministic preference: native GPU API -> Vulkan -> CPU. Explicit unavailable requests **fail loudly** (never silent CPU fallback!).
   - **Core HAL Structs:**
     - `strix_mem_domain_t`: `DEVICE_LOCAL`, `HOST_PINNED`, `HOST_COHERENT` (UMA zero-copy, capped at 12 GiB on Strix Halo), `VMM_SPARSE` (demand-committed KV).
     - `strix_stream_t` (`COMPUTE`, `TRANSFER`), `strix_event_t` (cross-stream sync for async expert streaming), `strix_graph_t` (capture/update/replay with automatic fallback to direct launch on backends lacking native graphs).
2. **Layer B — Fused Op Vtable (`strix_ops_t` in `include/strix_ops.h`):**
   - Coarse-grained inference primitives (so each backend implements optimal hardware-specific fusion instead of 200 tiny GGML micro-ops!):
     - `repack_weight(quant_type, src, dst_soa)` (backend decides optimal SoA layout or keeps raw!)
     - `embed_lookup`, `rmsnorm_quant`, `rope_inplace`
     - `linear_decode` (single/small-batch GEMV + optional fused residual/SwiGLU/direct-Q8 output)
     - `linear_prefill` (batched WMMA/TensorCore/cooperative-matrix GEMM)
     - `attn_mla_decode_paged`, `attn_mla_prefill_paged`, `attn_gqa_decode_paged`, `attn_gqa_prefill_paged` (supporting F16 & Q8_0 KV, optional SWA)
     - `moe_router_topk` (sigmoid+bias+norm+scale / softmax)
     - `moe_ffn_decode` (routed + shared, accepting `strix_expert_loc_t*` indirection for ColdSec/ClassLRU!), `moe_ffn_prefill_grouped`
     - `mtp_eh_fuse`, `argmax_or_topk`
   - **Backend Priority Tiering:**
     1. **ROCm `gfx1151` (Primary):** Existing RDNA 3.5 Wave32 ASM + HIP + WMMA + `hipGraph` + HIP VMM + `hipHostRegister` UMA zero-copy.
     2. **Vulkan SPIR-V (Cross-Vendor Portability):** GLSL/SPIR-V compute shaders + `VK_KHR_cooperative_matrix` + `VK_KHR_buffer_device_address` + sparse VMM demand KV (runs on AMD RADV, NVIDIA, Intel Arc, Linux & Windows!).
     3. **CUDA Driver (`libcuda.so.1` via `dlopen`):** PTX/CUBIN kernels (`dp4a`, `mma.sync`, CUDA Graphs, `cuMemMap` VMM) — zero CUDA toolkit required at runtime.
     4. **ROCm Generic (`gfx942` CDNA MFMA Wave64 / `gfx120x` RDNA 4):** Wave64/Wave32 parameterized compile targets.
     5. **CPU (`AVX-512` / `AVX2` / `ARM64 NEON+SVE2`):** Runtime CPUID dispatch (fixing `strix-bare`'s current `-march=native` portability trap!) for small models, debugging, and reference TDD ground truth.
     6. **Metal (Apple Silicon UMA):** Shares Strix Halo's exact unified-memory architecture (zero-copy coherent buffers + simdgroup matrix ops).
3. **Layer C — Data-Driven Model Architecture Registry (`include/strix_model.h`, `src/arch/*.c`):**
   - Replace hardcoded GLM-4.7-Flash constants (`576`, `1536`, `64`, `nb=6`) with runtime-parameterized kernels (using template specialization or JIT/multi-versioned dispatch for hot shapes like `K=1536, 2048, 4096, 5120`).
   - Target model families (matching every model installed on `128strixlab`):
     - `glm4moelite` / `deepseek2` / `deepseek3` / `deepseek4` (MLA + MoE + NextN MTP + MXFP4)
     - `qwen3moe` / `qwen3next` / `qwen35moe` (GQA + QK-norm + MoE + hybrid/SWA)
     - `gemma4` (GQA + SWA + BF16 dense & MoE)
     - `llama` / `qwen2` / `qwen3` (dense GQA baseline)

---

## 3. Prioritized Phased Engineering Roadmap

### Dependency Overview

```
Phase 0 (Decode Roofline + Batched Prefill Kernels)
   ├──> Phase 1 (Paged/Radix KV + Demand VMM + Q8_0 KV)
   │       ├──> Phase 2 (Tokenizer + Pure-C OpenAI SSE Server + Tool Parsing)
   │       │       └──> Phase 3 (Full Sampling + Reasoning Budget + GBNF/llguidance)
   │       ├──> Phase 4 (Continuous Batching + Chunked Prefill + Batch hipGraphs)
   │       │       └──> Phase 5 (GLM-4.7 MTP + N-gram Speculative Decoding)
   │       └──> Phase 6 (>96 GiB Split-GGUF + MXFP4 + ColdSec 3-Tier & ClassLRU)
   └──> Phase 7 (strix_hal Multi-Backend Plugins + Multi-Arch Support)
        [HAL headers established incrementally from Phase 1; Vulkan/CUDA/CPU plugins landed in Phase 7]
```

*(Note: Phase 2 can begin in parallel with Phase 1 as soon as the tokenizer + single-slot streaming API contract is frozen.)*

---

### Phase 0: Kernel Roofline Closure & Batched Prefill Foundation (Weeks 1–2)
**Objective:** Beat `llama.cpp-b12177` Vulkan on BOTH decode (`> 65 tok/s`) and prefill (`> 600 tok/s`) on GLM-4.7-Flash Q4_K_M before layering serving complexity.

- **Deliverables:**
  1. **Fix `moe_5exp_gu_q8` bandwidth bottleneck (`10.96 ms @ 74 GB/s -> <= 4.3 ms @ 190 GB/s`):**
     - Interleave `gate` and `up` superblocks per expert at repack time (eliminating dual-stream cache thrashing & halving address arithmetic), test 16-lane/row & bare-metal `gfx1151` ASM Wave32 `v_dot4_i32_i8` with `slc` non-temporal hints (`probes/run_tune_moe.c` exploration -> production kernel).
  2. **Optimize `attn` projections (`8.68 ms @ 97 GB/s -> <= 5.0 ms @ 170 GB/s`):**
     - Port `w_qkv_a`, `w_q_b`, `w_k_b`, `w_v_b` Q8_0 GEMVs to multi-row Wave32 ASM/HIP kernels with LDS input broadcast and `global_load_b128 slc`.
  3. **Small-batch Multi-Vector GEMV (`M = 2..16`) & Prefill WMMA/MMQ GEMM (`M = 32..512`):**
     - Implement `v_wmma_i32_16x16x16_iu8` Q4_K/Q6_K/Q8_0 batched GEMM (`src/kernels/gemm_wmma_gfx1151.hip`), token-sorted grouped MoE GEMM, and batched causal MLA FlashAttention prefill.
  4. **Parameterize hardcoded GLM dimensions** (`K`, `N_exp`, `n_expert`, `n_expert_used`, `kv_lora_rank`, `rope_dim`) via kernel args/specializations to unblock DeepSeek-V4 & Qwen3.
- **Verification & Exit Criteria:**
  - `128/128` exact greedy match on `matched-chat/fixture.json` (plus teacher-forced replay `>= 99%` agreement on 100-token batched prefill).
  - 100-token prefill: **`<= 160 ms` (> 625 tok/s)** (beating `llama.cpp` 186.7 ms).
  - Streaming decode (`t=1`): **`>= 68 tok/s` (`<= 14.7 ms/tok`)** (beating `llama.cpp` 62.3 tok/s).
  - `M=4` batched decode throughput: **`>= 200 aggregate tok/s` (`<= 20 ms/step`)**.

---

### Phase 1: Paged KV Cache (F16 & Q8_0), HIP VMM Demand Allocation & Radix Prefix Cache (Weeks 3–5)
**Objective:** Support full 202,752-token GLM context at low VRAM footprint, fast long-context attention, and zero-copy multi-turn/subagent prefix reuse.

- **Deliverables:**
  1. **Paged KV Allocator (`src/kv_paged.c`, `PAGE_TOKENS=16`) + HIP VMM Demand Backing:**
     - Reserve virtual KV arena via `hipMemAddressReserve`, commit physical 2–4 MiB slabs lazily on page allocation, unmap on clear/eviction (mirroring MoeServe's 9.54 GiB savings at 202k ctx).
  2. **Q8_0 MLA KV Cache (`c_KV` Q8_0 SoA + `k_pe` F16):**
     - Update `strix_mla_post_a_decode` / prefill KV writer to emit quantized pages; implement `strix_mla_flash_decode_paged_q8` using `v_dot4_i32_i8` with **dynamic Split-K** (`n_splits` scaling for `seq_len > 1024`).
  3. **Page-Aligned Radix Prefix Tree (`src/kv_radix.c`) + 2-Tier VRAM/Host RAM Archive:**
     - Exact token-ID prefix matching, reference-counted CoW page sharing, `prompt_cache_key` pinning, LRU leaf eviction to pinned host RAM (12 GiB hard cap), UMA split-carveout auto-budgeting via `/sys/class/drm` + `/proc/meminfo` + cgroup v2 (`<= 85%` VRAM / `<= 84 GiB`).
- **Verification & Exit Criteria:**
  - 202,752-context smoke test (last physical row `pos=202751`, VRAM committed `< 20 GiB` on short prompt, releasing back on clear).
  - Q8_0 MLA KV vs F16 perplexity/logit check: top-1 greedy agreement `>= 98%` and compiled FizzBuzz/coding pass at 32k context with `~41%` KV VRAM reduction.
  - 3-turn Grok prefix-cache replay: `> 95%` prompt cache hit rate, `>= 5×` reduction in repeated prompt prefill wall time, exact top-16 logit parity vs uncached recompute.

---

### Phase 2: Pure-C Tokenizer, Templates, OpenAI SSE HTTP Server & Streaming Tool-Call Parser (Weeks 6–8)
**Objective:** Make `strix-bare` a drop-in server for Hermes, Grok (`groklocalqwen`), Qwen Code (`qwenlocal`), and OpenAI Python SDKs (`1.x`–`3.x`).

- **Deliverables:**
  1. **Pure-C GGUF BPE/SPM Tokenizer (`src/tokenizer.c`):** Byte-exact merge-rank BPE, special token trie, `glm4`/`llama3`/`qwen2` pre-tokenizers, UTF-8 streaming detokenizer with incomplete-sequence holdback.
  2. **Chat Template Engine (`src/chat_template.c`):** Native GLM-4.7 renderer (immune to Ollama's ChatML metadata bug), `--glm-tool-format native|ollama`, Qwen3/DeepSeek/Gemma4/Llama3 renderers + C Jinja2 subset VM.
  3. **Pure-C `epoll` HTTP/1.1 + SSE Server (`src/http_server.c`, `src/strix_json.c`):**
     - Endpoints: `/v1/chat/completions`, `/v1/responses` (`GET`/`DELETE`), `/v1/completions`, `/v1/models`, `/tokenize`, `/detokenize`, `/apply-template`, `/health`, `/capabilities`, `/metrics`.
     - Bearer auth (`--api-key-env`), SSE keepalive pings, disconnect cancellation at token boundary, explicit HTTP 400 on context overflow (never silent truncation).
  4. **Streaming Reasoning & Tool-Call Parser (`src/tool_parser.c`, `src/json_schema.c`):**
     - `<think>...</think>` -> `delta.reasoning` / `delta.reasoning_content` + `reasoning_tokens`; `reasoning_effort: "none"` prefill bypass.
     - GLM XML `<tool_call><arg_key><arg_value>` + Qwen/Hermes JSON parsers; `--glm-tool-stream batch|call`; Draft 7/2020-12 argument schema validator; `tool_call_id` -> positional `<tool_response>` mapper.
- **Verification & Exit Criteria:**
  - 100% tokenizer byte parity vs `llama.cpp-b12177 /tokenize` across 1,000 multilingual/code/control-token fixtures.
  - Pass Tule Elk's Grok 20-tool & 24-tool fixtures (`tests/fixtures/grok-24-tool-definitions.json`) and complete end-to-end **Grok C/C++/Rust FizzBuzz agent loop** (`ctx=202752`, `max_completion=16384`, all 3 unmodified programs compile & print exact 100 lines).
  - OpenAI Python SDK smoke suite (streaming + non-streaming Chat Completions, Responses, tool round-trips, mid-stream cancel).

---

### Phase 3: Full Sampling Chain, Reasoning Budget & Structured Grammar Stack (Weeks 9–10)
**Objective:** Complete parity with `llama.cpp`'s sampling and constrained-generation stack without hurting decode latency.

- **Deliverables:**
  1. **Composable Sampler Chain (`src/sampler.c`):** Greedy, Temp, DynaTemp, Top-K, Top-P, Min-P, Typical-P, Top-N-Sigma, XTC, Mirostat v2, Repetition/Frequency/Presence penalties, DRY, Logit Bias, Seeded `mt19937`/`xoshiro256**`, Stop-string matcher, `logprobs`/`top_logprobs`, `--glm-sampler native|ollama`.
  2. **UMA Zero-Copy / GPU Top-K Sampling Path:** Pinned coherent logits buffer (`hipHostMallocMapped`) + AVX-512 radix-select (< 0.2 ms) while preserving 0.010 ms GPU argmax for greedy requests.
  3. **Reasoning-Budget Sampler (`src/reasoning_budget.c`):** 5-state FSM enforcing `reasoning_budget` token limits cleanly on UTF-8 boundaries.
  4. **Structured Output / Grammar Stack (`src/grammar_gbnf.c`, `src/grammar_llg.c`):**
     - Pure-C GBNF + JSON Schema -> GBNF + lazy trigger words (`<tool_call>`) + speculative O(1) grammar check.
     - Optional `dlopen("libllguidance.so")` backend with **model-scoped cached `TokTrie`** + AVX-512 bitmask application (< 25 µs).
     - Strict HTTP 400 validation for invalid schemas, `response_format: {type: "json_schema"}`, and `tool_choice: "required" | {type: "function", ...}`.
- **Verification & Exit Criteria:**
  - Seeded sampling reproducibility tests + Ollama filter-order parity check.
  - 100% schema validity across 200 structured JSON Schema + forced/named tool-call stress tests; `< 0.3 ms/tok` median grammar overhead under speculative check.
  - Reasoning budget enforcement test: stops thinking cleanly with `</think>` on UTF-8 boundary and produces valid answer within remaining budget.

---

### Phase 4: Iteration-Level Continuous Batching & Chunked Prefill (Weeks 11–13)
**Objective:** Serve concurrent users and multi-agent tool swarms simultaneously with high throughput and low tail ITL.

- **Deliverables:**
  1. **Unified Scheduler (`src/scheduler.c`):** Multi-slot (`--parallel 1..16`, `--max-queue 64`), iteration-level mixed prefill+decode `strix_ubatch` (`--ubatch 512`), chunked prefill (Sarathi-Serve), prefix-affinity slot selection, VRAM/KV admission gate, short-tool burst priority.
  2. **Batch-Bucketed `hipGraph` Engine:** Indirect GPU `strix_batch_desc_t` with pre-captured decode graphs for `M ∈ {1, 2, 4, 8}` (updating metadata via single async copy) + direct-launch path for mixed/prefill chunks (`M > 8`).
  3. **Batched Sampler & Per-Slot Lifecycle:** Parallel host/UMA sampling across active slots on worker thread pool; per-slot stop/cancel/usage/timing accounting exposed on `/metrics` and `/capabilities`.
- **Verification & Exit Criteria:**
  - 4-concurrent-request GLM-4.7-Flash benchmark: **`>= 2.8×` aggregate decode tok/s** over single-stream (`>= 190 tok/s` aggregate) with P99 ITL `< 45 ms` while a 5th 16k-token prompt prefills concurrently.
  - Multi-subagent fork test: 4 forked sessions sharing a 12k-token prefix allocate only 1× shared KV prefix pages + 4× divergent tails.

---

### Phase 5: GLM-4.7 MTP & N-Gram Speculative Decoding (Weeks 14–16)
**Objective:** Push single-stream GLM-4.7-Flash decode past **110+ tok/s** on Strix Halo with zero output distribution shift.

- **Deliverables:**
  1. **MTP Model Loader & 1-Layer KV Cache (`src/mtp.c`):** Parse `nextn_predict_layers`, load `blk.47` (`eh_proj`, `enorm`, `hnorm`, `shared_head_norm`, MLA+MoE), allocate 1-layer paged `d_mtp_kv`, capture trunk `d_h_nextn` on GPU.
  2. **Fused MTP Draft Kernels & `mtp_draft_graph`:** `strix_mtp_eh_fuse_q8` + 1-layer MLA+MoE + shared LM head; chained `K = 1..4` drafting with adaptive acceptance-rate controller.
  3. **Unified Target Verification & Rollback Engine:** Batch-verify `K+1` tokens using Phase 0/4 `M=2..8` kernels; exact greedy verification AND Leviathan/Chen rejection sampling (`spec_draft_q`); O(1) paged KV rollback + MTP catch-up; grammar state clone/advance integration.
  4. **N-Gram / Prompt-Lookup Speculator (`src/spec_ngram.c`):** Zero-weight `ngram-mod` + `ngram-cache` fallback automatically usable on MTP-stripped Ollama blobs (`sha256-9eba2761...`).
- **Verification & Exit Criteria:**
  - **Lossless Parity:** Greedy MTP matches non-MTP `128/128` tokens bit-for-bit; stochastic rejection sampling passes chi-squared / distribution equivalence test against target-only sampling.
  - **Performance:** On MTP-intact GLM-4.7-Flash GGUF, achieve **`>= 1.65×` single-stream speedup (`>= 110 tok/s`)** on coding/JSON workloads; on MTP-stripped Ollama blob, achieve **`>= 1.35×` speedup** via n-gram lookup on code-edit/tool-loop tasks.

---

### Phase 6: Strix Halo >96 GiB MoE Streaming, MXFP4 & ColdSec 3-Tier Residency (Weeks 17–20)
**Objective:** Run **155 GB Unsloth DeepSeek-V4-Flash-0731 `UD-Q4_K_XL` (bit-exact MXFP4)** and other >96 GiB MoE models natively on `128strixlab` within 84 GiB VRAM + 12 GiB RAM + YMTC NVMe without re-quantizing to IQ2/IQ3.

- **Deliverables:**
  1. **Split-GGUF Multi-Shard Loader (`src/gguf_shards.c`) + MXFP4 / BF16 / Q5_K / IQ4_NL Kernels:** Full shard stitching (`00001-of-0000N`) with dual `mmap` + `O_DIRECT` file descriptors; native MXFP4 SoA & raw-block `gfx1151` kernels (zero CPU repack on cold misses!).
  2. **Live Router Telemetry (`--moe-trace`):** Lock-free UMA ring buffer emitting `{"class":..., "layer":L, "expert":E}` JSONL directly ingestible by `coldsec trace`/`place`.
  3. **ColdSec `map.json` 3-Tier Engine (`src/coldsec_runtime.c`):**
     - Indirect `d_expert_loc[n_layer][n_expert]` GPU lookup table across `GPU_PINNED` (≤84 GiB), `RAM_ARENA` (≤12 GiB `mlock` + `hipHostRegister` zero-copy), and `SSD_COLD` (`io_uring` `O_DIRECT` `preadv` -> `2k` double-buffered GPU scratch slots).
     - Refuse `refused: true` maps; support flat-layer `k`-slot streaming (`coldsec/docs/SLOTS.md`); overlap layer `L` cold reads with shared-expert compute; enforce rate-limited promotion (`<= 1` swap / 64 tokens, never during prefill).
  4. **Dynamic ClassLRU MoE Cache (`src/moe_cache.c`, `--moe-cache-mib`):** Frequency-decayed 8-class LRU (`crf_half_life = 128`), min-working-set reservation per quant group, `POSIX_MADV_NORMAL`, coalesced uploads, `io_uring` prefetch.
  5. **Thermal & Memory Watchdog (`src/hw_monitor.c`):** Enforce 84/90/96 GiB VRAM rails and 85/92/110°C thermal guardrails.
- **Verification & Exit Criteria:**
  - GLM-4.7-Flash constrained-VRAM validation (`--moe-cache-mib 512` and `2048` + demand KV): exact 128/128 fixture parity, peak VRAM `< 4.0 GiB`, outperforming MoeServe's `7.83–10.33 tok/s` streaming baseline via `io_uring` + raw scratch kernels + zero-copy UMA warm tier.
  - DeepSeek-V4-Flash 155 GB split-GGUF / ColdSec validation: zero re-quantization, zero process swap, VRAM stays `<= 84–90 GiB`, RAM arena `<= 12 GiB`, measurable hot-tier coverage `>= 80%` on coding-class prompts, and `> 2×` speedup over unmapped generic LRU streaming.

---

### Phase 7: Multi-Backend Hardware Abstraction (`strix_hal`) & Multi-Architecture Expansion (Weeks 21–24)
**Objective:** Turn `strix-bare` from a Strix-Halo-specific GLM engine into a portable, vendor-neutral bare-metal inference engine without sacrificing a single percent of `gfx1151` speed.

- **Deliverables:**
  1. **Clean `strix_hal` + `strix_ops` Plugin Boundary (`include/strix_hal.h`, `include/strix_ops.h`, `src/platform.c`):**
     - Extract all HIP calls from core model/KV/scheduler code into `backends/rocm/libstrix_rocm.so` loaded via `dlopen`.
     - 3-vendor platform/device router (`--platform`, `--gpu-vendor`, `--device`) with explicit capability reporting on `/capabilities`.
  2. **Multi-Architecture Registry (`src/arch/`):** Add GQA + QK-norm + SWA + BF16 kernels and architecture descriptors for `qwen3moe` / `qwen3next` / `qwen35moe`, `gemma4` (BF16 dense & MoE), `deepseek3`/`4` (DSA/MLA), and `llama`/`qwen2`/`qwen3`.
  3. **Portable Backends:**
     - `backends/vulkan/libstrix_vulkan.so` (SPIR-V compute + `VK_KHR_cooperative_matrix` + Vulkan sparse demand KV — AMD RADV, Intel Arc, NVIDIA).
     - `backends/cuda/libstrix_cuda.so` (`dlopen("libcuda.so.1")` PTX/CUBIN + `dp4a`/Tensor Core MMA + CUDA Graphs + `cuMemMap`).
     - `backends/cpu/libstrix_cpu.so` (runtime CPUID dispatch: AVX-512 / AVX2 / ARM64 NEON+SVE2; removes `-march=native` binary lock-in).
     - `backends/metal/` (Apple Silicon UMA — Phase 7B).
- **Verification & Exit Criteria:**
  - Zero regression (`<= 1%`) on `gfx1151` GLM-4.7-Flash decode & prefill after `dlopen` HAL extraction.
  - Pass identical FizzBuzz + tool-call + prefix-cache test suite across GLM-4.7-Flash, Qwen3-30B-A3B, Gemma 4, and Llama 3.2 1B on ROCm, Vulkan, and CPU backends (plus CUDA/Metal on target hardware).

---

## 4. Key Architectural Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| **`hipGraph` inflexibility with dynamic batch sizes, paged KV & ColdSec misses** | Re-capturing graphs per step adds 1–5 ms overhead, erasing bare-metal gains. | Keep all dynamic state (`token_ids`, `pos`, `seq_lens`, `block_table`, `d_expert_loc`) in GPU-resident descriptor buffers updated via 1 async `hipMemcpyAsync`; pre-capture decode buckets `M ∈ {1,2,4,8}`; use direct stream launch for prefill (`M > 8`) and cold SSD misses. |
| **OLLAMA GLM-4.7-Flash blob lacks MTP block 47 & has ChatML template metadata** | MTP cannot run on the default Ollama blob; generic template breaks Grok tool loops. | Ship zero-weight N-gram speculator alongside MTP for immediate speedup on stripped blobs; auto-detect `glm4moelite` + verify template markers before trusting GGUF `chat_template`. |
| **Cold NVMe miss repacking tax on >96 GiB models** | CPU SoA repacking a 4 MiB expert per miss stalls decode and eats LPDDR5X bandwidth. | Implement raw-GGUF-block GPU kernels (`MXFP4`, `Q4_K`, `Q6_K`) for GPU scratch slots (0 ms CPU repack); restrict SoA repacking to pinned VRAM and background promotions. |
| **Strix Halo UMA memory accounting traps** | Adding GTT to VRAM or allocating >12 GiB `hipHostRegister` triggers OOM/driver hangs. | Hard-code Strix split-carveout telemetry rules (`/sys/class/drm` VRAM ≤ 84 GiB soft / 96 GiB hard; pinned host arena ≤ 12 GiB; never add GTT to VRAM or host RAM). |
| **Q8_0 KV quantization accuracy drift on MLA `k_pe` (RoPE)** | Quantizing 64-dim rotary keys can degrade long-context needle retrieval. | Keep the 64-dim `k_pe` vector in exact FP16 while quantizing the 512-dim `c_KV` latent to Q8_0 (still saves 41.7% KV VRAM with near-zero perplexity delta). |
| **Grammar CPU latency bottlenecking fast decode / MTP** | Full-vocab GBNF scanning over 154,880 tokens can take 2–10 ms/tok. | Use speculative O(1) grammar verification (skip full mask on valid greedy/sampled token) + lazy `<tool_call>` triggers + cached `llguidance` `TokTrie` with AVX-512 bitmask application. |

---

## 5. Summary of Top Actionable Milestones (Immediate Next 90 Days)

1. **M1 (Week 2 — Compute Parity):** Close `moe_5exp_gu_q8` (74 -> 195 GB/s) + add `gfx1151` INT8 WMMA prefill & grouped MoE GEMM -> hit **`>= 68 tok/s` decode** and **`>= 625 tok/s` prefill** on GLM-4.7-Flash (surpassing `llama.cpp-b12177` Vulkan on both axes).
2. **M2 (Week 5 — 202k Context & Prefix Reuse):** Ship 16-token paged KV + HIP VMM demand commitment + Q8_0-`c_KV`/F16-`k_pe` Split-K FlashDecoding + CoW Radix Prefix Cache -> unlock 202k context at `< 20 GiB` initial VRAM and `>= 5×` faster multi-turn Grok prefills.
3. **M3 (Week 8 — Production Agentic Serving):** Ship pure-C BPE tokenizer + GLM-4.7 template + `epoll` OpenAI Chat/Responses SSE server + streaming XML/JSON tool parser & schema validator -> pass the full **Grok C/C++/Rust FizzBuzz 202k-context harness** end-to-end.
4. **M4 (Week 10 — Full Sampling & Grammar):** Land composable C sampler chain (with Ollama GLM filter-order parity), reasoning-budget FSM, speculative GBNF, and cached `llguidance` C-ABI integration.
5. **M5 (Week 13 — Multi-Tenant Throughput):** Enable iteration-level continuous batching with chunked prefill and batch-bucketed `hipGraph`s (`M ∈ {1,2,4,8}`) -> `>= 2.8×` aggregate throughput at `< 45 ms` P99 ITL.
6. **M6 (Week 16 — >110 tok/s Speculative Decode):** Land GLM-4.7 NextN/MTP (block 47) chained drafting + lossless rejection sampling + zero-weight N-gram fallback -> **`110–135+ tok/s`** single-stream decode on GLM-4.7-Flash.
7. **M7 (Week 20 — 155 GB DeepSeek-V4 on Strix Halo):** Land split-GGUF + bit-exact MXFP4 kernels + live `ffn_moe_topk` telemetry + ColdSec `map.json` 3-tier execution (84 GiB VRAM / 12 GiB pinned RAM / NVMe `io_uring` scratch slots) + ClassLRU cache.
8. **M8 (Week 24 — Multi-Vendor Portability):** Extract `strix_hal` + `dlopen` plugins (ROCm, Vulkan SPIR-V, CUDA, CPU AVX-512/NEON) and add Qwen3-MoE / Gemma 4 / Llama architectures with `<= 1%` overhead on `gfx1151`.
