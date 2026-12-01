# Plan 01: Beating `llama.cpp` Vulkan Across All Decode & Prefill Benchmarks (`rocprofv3`-Guided)

## Objective

At `@b08e6e6`, `strix-metal` already beats `llama.cpp` Vulkan on **GLM-4.7-Flash decode** (`67.9` vs `62.15 tok/s`), **Qwen3-30B-A3B prefill** (`370.0` vs `194.7 tok/s`), and **Gemma 4 26B-A4B prefill** (`317.2` vs `193.7 tok/s`), with `64/64`–`128/128` greedy parity and `0` VGPR scratch spills.

However, live `rocprofv3` kernel traces collected on `128strixlab` reveal **exact, surgical bottlenecks** explaining why `universal_model.c` trails `llama.cpp` Vulkan by `1.4–4.0 ms/tok` on decode (`qwen3moe`, `gemma4`, `llama`) and why `strix_prefill.hip` / `strix_gqa_moe.hip` still use Wave32 vector dot4 (`TM=8/16`) instead of RDNA 3.5 `v_wmma` matrix instructions on prefill. Fixing the 6 items below will make `strix-metal` win **every single cell** of the benchmark matrix.

---

## 1. Measured `rocprofv3` Bottlenecks at `@b08e6e6` (Ground Truth)

### A. `qwen3moe` (`Qwen3-30B-A3B`: `13.96 ms/tok` = `71.62 tok/s` vs `llama.cpp` `12.19 ms/tok` = `82.02 tok/s` -> Need `-2.0 ms/tok`)
`rocprofv3` trace over 31 decode steps (`48` layers):
1. **Missing `strix_pure_moe_dn_q4_k` (`src/universal_model.c:430`)**:
   - In `Qwen3-30B-A3B` (`Q4_K_M`), **24 of the 48 layers store `ffn_down_exps.weight` in `Q4_K` (`dtype=12`)** and 24 in `Q6_K` (`dtype=14`).
   - `universal_model.c:430` checks `if (rd && dd == 14) -> fn_pure_moe_dn_q6k` and `else if (dd == 7) -> fn_pure_moe_dn_q51`, **falling back to `strix_fast_moe_down_split` (`87` VGPRs, runtime switch) for all 24 `Q4_K` layers (`744` calls = `6.4%` of GPU time)**!
   - Furthermore, neither `strix_pure_moe_dn_q6_k` nor `Q4_K` uses Split-K: `[emb=2048 × ffe=768 × top_k=8]` launches `(1024, 8) = 8,192` WGs, reading `K=768` (`3` superblocks) per row — a pure `Block(64)` `strix_pure_moe_dn_q4_k` with `v_dot4_i32_i8` + fused `strix_reduce_moe_parts` inside the next layer's `attn_norm` saves `~0.45 ms/tok`.
2. **Unfused 3-Launch Router Overhead (`src/universal_model.c:405–412`, `9.5%` = `~1.33 ms/tok`)**:
   - Currently runs 3 serialized kernels per layer (`144` launches/tok): `strix_universal_rmsnorm` (`4.6%`) -> `strix_pure_f32_gemv` (`N=128` rows = only `64` WGs on a 40-CU GPU!) -> `strix_universal_moe_topk` (`4.9%`, 1 single workgroup looping sequentially `top_k=8` times over `s_sel[128]`).
   - Compare `glm_model.c`'s `strix_res5_ffn_norm_router_topk4` (`kernels/strix_decode_fast.hip:439`), which fuses `Residual Sum + RMSNorm + Router Dot + Warp Top-K` into **1 launch taking `5 µs/layer`** (`0.24 ms` for 48 layers vs `1.65 ms` today -> **saves `~1.4 ms/tok` alone!**).
3. **`Block(128)` `strix_gemv_q4_k` (`3,720` calls = `11.8%`) & Unfused `w_q` / `w_k` / `w_v` (`universal_model.c:309–312`)**:
   - `universal_model.c:565` binds `fn_q4k_b128` (`strix_gemv_q4_k`, `1` row per `128`-thread WG = `4` waves/row cross-wave LDS reduction) instead of a zero-LDS `Block(64)` 2-row/WG `strix_gemv_q4_k_b64`!
   - `w_k` (`[512 × 2048]`) and `w_v` (`[512 × 2048]`) are launched separately (`256` WGs = `512` waves < `1,280` GPU wave slots -> 60% CU starvation!). Concatenating `[w_q; w_k; w_v]` (`[5120 × 2048]`) at load time when they share the same `dtype` turns 3 launches into 1 full-occupancy launch.

### B. `gemma4` (`Gemma 4 26B-A4B`: `24.44 ms/tok` = `40.92 tok/s` vs `llama.cpp` `20.36 ms/tok` = `49.11 tok/s` -> Need `-5.5 ms/tok`)
`rocprofv3` trace over 31 decode steps (`30` layers):
1. **Duplicate Tied-Embedding VRAM Allocation (`src/universal_model.c:601–613`) — Wastes `704 MiB` on Gemma 4 & `268 MiB` on Llama 3.2**:
   - `temb` (`token_embd.weight`, `[262144 × 2816]`) is uploaded raw into `eng->d_raw_emb` (`line 602`), and when `output.weight` is absent (`has_out == 0`, `line 611`), `token_embd.weight` is uploaded **a second time** (repacked) into `eng->w_output`!
   - **Fix**: Add `strix_universal_embed_repacked` supporting repacked `Q8_0`/`Q4_K`/`Q6_K` row lookup directly from `eng->w_output.{p0..p3}` when `has_out == 0`, and set `eng->d_raw_emb = NULL`! Saves `268 MiB–1.5 GiB` VRAM and avoids thrashing the 32 MB MALL cache.
2. **`strix_gemv_q8_0_b64` Eats `51.5%` of Total GPU Time (`4,527` calls) + Non-Power-of-2 Split-K Rejection**:
   - Look at `choose_umat_splitk` in `src/universal_model.c`: Gemma 4 has `n_embd = 2,816` (`88` `Q8_0` blocks, `11` `Q4_K` superblocks — **11 is prime!**) and `n_ff = 2,112` (`66` `Q8_0` blocks — **not divisible by 4!**).
   - Because `11 % 4 != 0` and `66 % 4 != 0`, **`choose_umat_splitk` rejected Split-K (`returned 1`) on almost EVERY matrix in Gemma 4**!
   - **Fix**: In `strix_pure_q8_splitk` / `strix_pure_q4k_splitk` / `strix_pure_q6k_splitk`, allow **uneven final split** (`b_start = (nb * sk) / n_splits; b_end = (nb * (sk + 1)) / n_splits;`) instead of requiring `nb % n_splits == 0`! That single 4-line kernel change unlocks `split_k = 4` on `n_embd = 2,816` (`11` superblocks -> `2, 3, 3, 3`) and `n_ff = 2,112` (`66` blocks -> `16, 17, 16, 17`)!
3. **`248` `strix_universal_rmsnorm` Launches per Token (`7,712` calls = `6.9%` = `~1.7 ms/tok`)**:
   - Each Gemma 4 layer runs **8 separate norm/scale elementwise kernels** (`attn_norm`, `post_attention_norm` + `add_scale`, `ffn_norm`, `post_ffw_norm_1`, `router_norm`, `pre_ffw_norm_2`, `post_ffw_norm_2` + `add` + `post_ffw_norm` + `layer_out_scale`).
   - **Fix**: Add 2 fused Gemma-style epilogue kernels in `kernels/strix_gqa_moe.hip`:
     - `strix_fused_postnorm_res_prenorm_q8`: computes `res = x + rmsnorm(sub_out, w_post)`, writes `res`, AND simultaneously computes `cur_q8 = quant_q8(rmsnorm(res, w_pre))` (+ optional router norm) in **1 launch** instead of 4!
     - `strix_fused_dual_postnorm_merge`: computes `y = rmsnorm(rmsnorm(mlp_out, w_p1) + rmsnorm(moe_out, w_p2), w_post) * layer_scale + attn_res` in **1 launch** instead of 5!
4. **Layer 29 Repacked `Q8_0` MoE Gate/Up + `Q5_1` MoE Down Split-2**:
   - Add `strix_pure_moe_gu_q8_0` (for Gemma 4 layer 29 / `Q8_0` MoEs) and Split-2 option on `strix_pure_moe_dn_q5_1` (`K = 704 = 22` blocks -> `11` blocks/split).

### C. `llama` (`Llama 3.2 1B`: `8.47 ms/tok` = `118.1 tok/s` vs `llama.cpp` `7.01 ms/tok` = `142.6 tok/s`)
1. Removing duplicate `d_raw_emb` (`268 MiB`), concatenating `[w_q; w_k; w_v]` (`[3072 × 2048]` `Q8_0` -> `1,536` WGs instead of 3 launches where `w_k`/`w_v` have only `256` WGs), and fusing `attn_res + ffn_norm_q8` (`strix_fused_res_rmsnorm_q8`) cuts `11` launches/layer down to `5` and pushes Llama 3.2 1B past **`150+ tok/s` (`<= 6.5 ms/tok`)**.

---

## 2. `gfx1151` RDNA 3.5 `v_wmma` Prefill Upgrade (`GLM-4.7` `466 -> 650+ tok/s` & `Llama` `846 -> 1,600+ tok/s`)

Currently both `kernels/strix_prefill.hip` and `kernels/strix_gqa_moe.hip` (`strix_uni_gemm_*_tm16`) use scalar-per-lane `v_dot4_i32_i8` register tiling (`TM=8` or `TM=16`). At `B >= 32` tokens, decode-style `v_dot4` becomes VALU-bound rather than DRAM-bound.

### Exact `gfx1151` WMMA Implementation Recipe
RDNA 3.5 Wave32 natively supports:
- `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(bool a_sign, v4i32 a, bool b_sign, v4i32 b, v8i32 c, bool clamp)`
- `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v8f16 a, v8f16 b, v8f32 c)`
- `__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(v8bf16 a, v8bf16 b, v8f32 c)`

1. **`Q8_0` Prefill WMMA Kernel (`strix_wmma_q8_0_64x64`)**:
   - Tile: `BM = 64` tokens × `BN = 64` output rows × `BK = 32` (1 `Q8_0` block), `Block(128)` = `4` Wave32s (`2 × 2` waves, each computing `2 × 2` of `16×16` tiles = `32×32` outputs in `4 × v8i32 = 32` accumulator VGPRs).
   - Stage `[BM=64, BK=32]` `x_q8.qs` (`2 KB`) + `[BN=64, BK=32]` `w_q8.qs` (`2 KB`) in LDS (`4 KB` double-buffered = `8 KB` LDS -> full occupancy!).
   - Run 2 `v_wmma_i32_16x16x16_iu8_w32` instructions per `BK=32` block, convert `i32 -> f32`, multiply by `d_w[n] * d_x[m]`, and accumulate into FP32 `acc[4][8]`.
2. **`Q4_K` / `Q6_K` Prefill WMMA Kernel (`strix_wmma_q4k_64x64`)**:
   - Unpack 4-bit/6-bit nibbles into `int8_t` in LDS (`[BN=64, BK=32]`) once per 64-token tile, then execute the exact same `v_wmma_i32_16x16x16_iu8_w32` inner loop across `BM=64` tokens (`64×` reuse of nibble unpack ALU!).
3. **Fixing GLM `BAT-PREFILL` Token-49 Greedy Flip (`54/128` -> `128/128`)**:
   - Root cause already isolated in Wave 1 diagnostics (`teacher-forced match = 127/128`, token 49 `#733 = 96.506` vs `#2036 = 96.462`, gap `0.044`):
     1. `strix_router_topk4_batch` (`kernels/strix_prefill.hip:599`) reduces `K=2048` in 1 wave (`64` floats/lane) off quantized-norm `d_pf_fnorm`, whereas `strix_res5_ffn_norm_router_topk4` (`strix_decode_fast.hip:439`) computes `(xv * wv) * rv * inv_rms` across 8 waves (`Block(256)`).
     2. `strix_mla_causal_flash_batch_q8` reduces KV in 1 stage (`4` waves) vs `strix_mla_flash_decode_split4` (`4` splits × `4` waves).
   - If bit-identical `128/128` greedy parity on `BAT-PREFILL` is desired alongside speed, switch `strix_router_topk4_batch` to the exact same `8`-wave reduction tree per `(token, expert)` or expose `--deterministic-prefill`.

---

## 3. Verification Checklist (Exit Criteria for Agent Executing Plan 01)

1. Run the 5-HSACO spill check (`llvm-readobj --notes`): confirm **`private_segment_fixed_size: 0`** on every new kernel and `vgpr_count <= 64`.
2. Run `make -j16 test` (`test_kernels`, `test_multiarch`, `test_tokenizer` must all pass).
3. Verify exact greedy token parity (`64/64` on `Llama 3.2 1B`, `Qwen3-30B-A3B`, `Gemma 4 26B-A4B`; `128/128` on `GLM-4.7-Flash`).
4. Verify target throughput on `128strixlab` (uncontended GPU, edge temp `< 92°C`):
   - `GLM-4.7-Flash`: prefill **`>= 600 tok/s`** (`< 167 ms`/100t, beating `llama.cpp` `535.6 tok/s`), decode **`>= 68 tok/s`**.
   - `Qwen3-30B-A3B`: prefill **`>= 450 tok/s`**, decode **`>= 85 tok/s`** (beating `llama.cpp` `82.02 tok/s`).
   - `Gemma 4 26B-A4B`: prefill **`>= 400 tok/s`**, decode **`>= 52 tok/s`** (beating `llama.cpp` `49.11 tok/s`).
   - `Llama 3.2 1B`: prefill **`>= 1,550 tok/s`**, decode **`>= 150 tok/s`** (beating `llama.cpp` `1,451.8` / `142.6 tok/s`).
5. Confirm `mem_info_vram_used` returns to baseline after unload (`0 B` leaked) and Gemma 4 VRAM footprint drops by `~700 MiB` from eliminating duplicate `d_raw_emb`.
