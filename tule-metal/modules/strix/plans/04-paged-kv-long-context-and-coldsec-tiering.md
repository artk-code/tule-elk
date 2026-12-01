# Plan 04: 202K–262K Paged KV Cache, Split-GGUF & ColdSec 3-Tier NVMe Streaming

## Objective

Unlock **full 202,752–262,144 token agentic contexts** (required by the local Grok/Hermes coding harnesses on `128strixlab`) without pre-allocating tens of gigabytes of contiguous KV VRAM, and extend `--massive-mode` from 2 tiers (`84 GiB` VRAM + `12 GiB` mapped host RAM = `~96–106 GiB` model ceiling) to **3 tiers** (adding ColdSec `map.json` + NVMe `io_uring` `O_DIRECT` cold-expert slots for `110–200+ GB` split-GGUF models like `Unsloth DeepSeek-V4-Flash UD-Q4_K_XL`).

---

## 1. Current Long-Context Bottlenecks at `@b08e6e6`

1. **Contiguous Eager KV Allocation (`src/glm_model.c:556`, `src/universal_model.c:720`)**:
   - `glm_model.c` allocates `47 × max_ctx × 576 × 2 B` (`51.6 MiB` per `1K` ctx -> `10.2 GiB` contiguous at `202K` ctx).
   - `universal_model.c` allocates `2 × n_kv_head × head_dim × max_ctx × 2 B` per non-shared layer:
     - On `Qwen3-30B-A3B` (`48` layers, `kv=4, hdim=128`): `96 MiB` per `1K` ctx -> **`24.0 GiB` at `262K` ctx**!
     - On `Gemma 4 26B-A4B` (`25` SWA layers can wrap in a **1,024-token ring buffer** instead of allocating `max_ctx`!! Right now `universal_model.c:719` allocates full `max_ctx` even on `swa_window = 1024` layers, wasting **`83%` of Gemma 4's KV VRAM** at long context!).
2. **Fixed `split4` Attention Starvation Above `8K` Context**:
   - Both `strix_mla_flash_decode_split4` (`20 × 4 = 80` WGs) and `strix_gqa_flash_split4` (`n_head × 4 = 64..128` WGs) hardcode `4` KV splits!
   - At `pos = 131,072`, each split scans `32,768` KV entries sequentially (`~15–25 ms/tok` on attention alone!).

---

## 2. Paged KV + SWA Ring Buffer + Dynamic Split-KV + MLA `Q8_0` Compression (`include/strix_kv.h`, `src/kv_paged.c`)

### Step A: Immediate SWA Ring-Buffer Win (`~20 LOC` in `universal_model.c` & `strix_gqa_moe.hip`)
- For any layer with `ly->swa_window > 0` (e.g., `25` of `30` layers in Gemma 4 where `swa_window = 1024`), allocate `kv_cap = min(max_ctx, ly->swa_window)` and write to slot `cache_slot = pos % ly->swa_window`!
- On Gemma 4 at `128K` context, this immediately slashes KV cache VRAM from **`29.5 GiB` down to `5.4 GiB`** (`5.5×` reduction)!

### Step B: 16-Token Block-Table Paged KV + CoW Radix Prefix Cache
- Partition KV pool into fixed **16-token physical blocks**:
  - `block_table[max_seqs, max_blocks_per_seq]` (`int32_t` physical block IDs in GPU memory).
  - Allocate physical blocks on demand as `pos` advances (`0` wasted VRAM on short turns even when `--ctx 262144` is configured!).
- **Radix Tree Prefix Cache (`src/radix_cache.c`)**:
  - Hash 16-token chunks (`XXH3_64` rolling over `(parent_hash, token_ids[16])`) with refcounted Copy-on-Write blocks.
  - Multi-turn coding loops (Hermes / `groklocalqwen` resending 40K–120K system + tool history every turn) skip `98%+` of prompt prefill (`20 s -> < 80 ms` TTFT!).

### Step C: Hybrid `Q8_0 c_KV` + Exact `F16 k_pe` for Absorbed MLA (`GLM-4.7` / `DeepSeek`)
- **Critical Accuracy Rule**: Never quantize the 64-dim rotary key `k_pe` to `Q8_0` (degrades long-context needle retrieval); quantize **only** the 512-dim latent `c_KV` (`512 / 32 = 16` `Q8_0` blocks = `544 B`) while keeping `k_pe` in exact `FP16` (`128 B`) -> `672 B/tok/layer` vs `1,152 B/tok/layer` (**`41.7%` KV bandwidth & VRAM savings** AND uses `v_dot4_i32_i8` inside `strix_mla_flash_decode`!).

### Step D: Dynamic `kv_splits` Inside `hipGraph`
- Pre-allocate `d_flash_part_o [max_heads * 32 * max_head_dim]` (`<= 2 MiB`) and launch Grid `(n_head, 32)`: each split computes `kv_per_split = ((seq_len + 31) / 32)` and immediately exits (`if (t_start >= seq_len) return;`) when `seq_len` is short! Because the grid `(n_head, 32)` is static, **it stays 100% compatible with captured `hipGraph`s from `pos = 1` all the way to `pos = 262,144`!**

---

## 3. Split-GGUF Loader & ColdSec 3-Tier NVMe Streaming (`>108 GiB` Models)

Target reference on `kubuntu-main` / `128strixlab`: `/home/artk/coldsec` (ColdSec MoE expert heat mapper for `Unsloth DeepSeek-V4-Flash UD-Q4_K_XL` on the YMTC NVMe).

### Step A: Multi-Shard Split-GGUF Support (`src/gguf.c`)
Large Unsloth GGUFs (`>50 GB`) are distributed as `Model-00001-of-00004.gguf` (`split.no`, `split.count`, `split.tensors.count`).
- Extend `strix_gguf_file` with `int shard_fds[16]; uint64_t shard_data_offsets[16];` and `uint8_t shard_idx` on `strix_gguf_tensor` so `strix_gguf_open_ex` automatically opens sibling `-0000X-of-0000N.gguf` shards in the same directory!

### Step B: Live Router Hit Telemetry Hook (`coldsec` Integration)
- Add optional `--trace-experts <jsonl_or_bin_path>` flag: after each step/batch, asynchronously copy `(layer_id, d_route_ids[top_k])` into a lock-free host ring buffer so `coldsec` can build per-prompt-class expert heat maps (`coding`, `reasoning`, `math`) directly from `strix-metal` at `< 1%` overhead!

### Step C: 3-Tier Residency Execution (`84 GiB VRAM` + `12 GiB Mapped Host RAM` + `NVMe O_DIRECT Scratch Slots`)
1. Load `coldsec` residency `map.json` (or default layer/frequency rank when absent):
   - **Tier 0 (Hot — `<= 84 GiB` VRAM)**: Attention, norms, routers, shared experts, and top ~70–85% hottest routed experts (SoA repacked).
   - **Tier 1 (Warm — `<= 12 GiB` `hipHostMallocMapped`)**: Next ~10–15% routed experts (SoA repacked, zero-copy GPU VA).
   - **Tier 2 (Cold — Left on NVMe GGUF)**: Coldest tail experts (`loc[layer, eid] = TIER_NVME`).
2. Maintain a small **`2 GiB` VRAM Expert Scratch Slot Pool** (`~320` expert slots, ClassLRU eviction) + `io_uring` (`IORING_OP_READ_FIXED`, `O_DIRECT` 4K-aligned) worker queue:
   - During layer `l`, inspect `d_route_ids`: if all `top_k` experts are in Tier 0, Tier 1, or cached in the VRAM Scratch Pool (`~95%+` of steps on coding prompts!), run the fast GPU path; on a cold miss, issue parallel `io_uring` `O_DIRECT` reads (`~6.5 GB/s` on YMTC PCIe 4.0 NVMe = `~0.6–0.9 ms` per 4–6 MB expert) into a free scratch slot and run the **raw-GGUF-block GPU kernel** (`0 ms` CPU repacking!).

---

## 4. Verification Criteria

1. Gemma 4 SWA ring buffer: verify identical greedy tokens at `pos = 2,048` (`> swa_window = 1024`) against `llama.cpp` while confirming SWA KV allocation stays capped at `1,024` slots.
2. Paged KV + Dynamic 32-split FlashDecode: verify `32K` and `128K` needle-in-a-haystack accuracy and `< 25%` decode slowdown from `1K -> 64K` on GLM-4.7-Flash (`Q8_0 c_KV + F16 k_pe`).
3. Split-GGUF + ColdSec Tier 2 test: synthesize a 2-shard GGUF test in `tests/test_multiarch.c` with forced NVMe `O_DIRECT` cold-expert fetches and verify bit-exact output + `VRAM <= cap` + `Host RSS < 64 MiB`.
