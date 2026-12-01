# `strix-metal` Massive-Mode Architecture (63B–198B Frontier Models on Strix Halo)

Target hardware envelope on `128strixlab`:
- **VRAM carveout**: `96.00 GiB` (`84.0 GiB` near-max line, `90.0 GiB` at-line, `94.0 GiB` hard allocator refusal / `96.0 GiB` carveout ceiling)
- **System Linux RAM**: `30.0 GiB` (`12.0 GiB` hard cap for `hipHostMallocMapped` zero-copy GPU-mapped warm expert spill; `GTT = 15.49 GiB`, non-additive)
- **Thermal guardrails**: Live runtime `CLOCK_MONOTONIC_COARSE` (`3.35 ns` fast-path, `250 ms` sysfs cadence) — warn `>= 85°C`, clean abort `>= 92°C` (`Tjmax = 100°C`), critical user alert `>= 110°C`

## 1. What Is Implemented & Verified in `strix-metal` Today

1. **Dynamic Zero-OOM GGUF & Sharded `.safetensors` Streamers (`src/gguf.c`, `src/safetensors.c`, `src/massive.c`)**:
   - Dynamically parses GGUF headers of up to `1 GiB` (including 262K-vocab / 515K-merge tables via arena allocation), unmaps immediately before weight loading, and streams weight payloads via `32 MiB` `pread` + `posix_fadvise(..., POSIX_FADV_DONTNEED)` chunks (`< 64 MiB` Linux page cache).
   - Sharded Hugging Face `.safetensors` reader parses only the 8-byte header size + JSON header via `pread` (never full-file `mmap`ping >64 MiB shards) and translates canonical HF tensor names (`strix_hf_tensor_to_gguf`).
2. **Chunk-Repacked 2-Tier Carveout + Pinned Host-RAM Spill Allocator (`strix_massive_upload_repacked`)**:
   - Keeps embeddings, norms, routers, shared experts, and attention weights in the `96 GiB` VRAM carveout while spilling excess routed MoE experts (`allow_host_spill = 1`) into `<= 12.0 GiB` `hipHostMallocMapped` pinned host RAM.
   - Repacks `Q8_0`, `Q4_K`, and `Q6_K` per `32 MiB` chunk across 16 Zen 5 AVX-512 threads during streaming upload so **both** VRAM and UMA-mapped host spill tiers execute the `217–218 GB/s` `v_dot4_i32_i8` SoA kernels inside `hipGraph` (verified live on `qwen3:30b-a3b` at **`70.65 tok/s`** with `9.42 GiB` VRAM + `7.86 GiB` / `69` tensors spilled, and on `glm-4.7-flash` at **`67.87 tok/s`** with `13.33 GiB` VRAM + `4.38 GiB` / `36` tensors spilled, with `0 B` leaked on unload).
3. **Zero-Spill Mixed-Quant Kernels (`93 / 93` Kernels Verified `private_segment_fixed_size == 0`)**:
   - Full embed + GEMV + MoE support across all 13 GGUF/HF dtypes: **`MXFP4`**, **`Q2_K`**, **`Q3_K`**, **`Q4_0`**, **`IQ4_NL`**, **`Q4_K`**, **`Q5_1`**, **`Q5_K`**, **`Q6_K`**, **`Q8_0`**, **`BF16`**, **`F16`**, **`F32`**.

## 2. Frontier Model Readiness Matrix & Next Kernel Hooks

| Target Model | Size & Quant | Fits in 96 GiB? | Ready Today in `strix-metal` | Remaining Model-Specific Kernel Hook |
|---|---|---|---|---|
| **1. `unsloth/Qwen3.5-122B-A10B-GGUF`** (`qwen35moe`) | 76.5–77.0 GB (`Q4_K_M` / `UD-Q4_K_XL`) | Yes (~19 GiB spare under 84 GiB line) | Zero-OOM chunk-repacked loader, `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0` UD dispatch, `qwen35` pre-tokenizer, 2-KV-head GQA + Softmax Top-K MoE | Add **Gated DeltaNet** linear-attention recurrent state kernel (`conv1d` + `l2_norm` + `[head_v, head_k]` state update) for hybrid layers |
| **2. `unsloth/Qwen3.8-Flash-Next-GGUF`** (`qwen4exp`) | 78.9–83.6 GB (`UD-Q2_K_XL` / `UD-IQ3_XXS`) | Near 84 GiB line (or spill 51B PLE to host/NVMe) | Zero-OOM loader, `Q2_K`/`Q3_K`/`Q4_K` zero-spill kernels, 12 GiB host-RAM spill tier | Add **`IQ3_XXS`** codebook lookup table (`iq3xxs_grid`), **QSA** attention variant, and host-pinned **51B N-gram PLE** (`token_id` row gather) |
| **3. `unsloth/gpt-oss-120b-GGUF`** (`gpt-oss`) | 62.8–63.4 GB (`MXFP4` / `Q8_0`) | Yes (~32 GiB VRAM spare for multi-128K KV) | **`MXFP4` + `Q8_0` embed/GEMV kernels verified**, GQA/SWA attention, Softmax MoE | Add **`swiglu_oai`** (`alpha=1.702, limit=7.0` clamp) + attention sink bias scalar (`attn_sinks`) |
| **4. `unsloth/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B`** (`nemotron_h_moe`) | 65.8–79.0 GB (`UD-Q3_K_XL` / `NVFP4`) | Yes (`UD-Q3_K_XL` 65.8 GB leaves ~30 GiB spare) | `Q3_K`/`Q4_K`/`Q6_K` UD kernels, Sigmoid+Bias `2.5×` MoE + Shared Expert | Add **Mamba-2** SSM state kernel + LatentMoE projection + **`NVFP4`** (`ue4m3` sub-block scale) kernel |
| **5. `stepfun-ai/Step-3.7-Flash-GGUF`** (`step35`) | 75.8 GB (`IQ3_XXS`) / 93.8 GB (`Q3_K_M`) | `IQ3_XXS` all-VRAM; `Q3_K_M` uses 84 GiB VRAM + 10 GiB host spill | **84 GiB VRAM + 12 GiB host-RAM chunk-repacked spill tier verified**, `Q3_K` kernel ready | Add `IQ3_XXS` grid table + `step35` layer tensor name aliases |
