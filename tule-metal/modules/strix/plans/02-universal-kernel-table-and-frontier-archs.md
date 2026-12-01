# Plan 02: Orthogonal `<DType, Regime>` Kernel Table, Unified Graph & 96 GiB Frontier Model Kernels

## Objective

Eliminate the remaining structural split between `src/glm_model.c` (MLA-only, hardcoded GLM shapes) and `src/universal_model.c` (GQA-only, still keeping polymorphic fallback kernels `strix_fast_*` at `87` VGPRs and `strix_uni_moe_grouped_*` at `120–147` VGPRs), and add the **4 missing sequence-mixing / quant primitives** required to run the top 96 GiB Strix Halo frontier models natively in `strix-metal`.

---

## 1. Killing Polymorphic Runtime `dtype` Switches (`<= 48` VGPRs Everywhere)

### Current Debt (`kernels/strix_gqa_moe.hip`)
Even though `@b08e6e6` eliminated all VRAM scratch spills (`private_segment_fixed_size: 0` across all 93 kernels), two groups of kernels in `kernels/strix_gqa_moe.hip` still branch on `uint32_t dtype` inside the inner GPU loop:
1. `strix_fast_umat_gemv`, `strix_fast_ffn_gate_up`, `strix_fast_moe_gate_up`, `strix_fast_moe_down_split`: **`87` VGPRs** (`max 8 waves/SIMD32` instead of `16 waves/SIMD32`).
2. `strix_uni_moe_grouped_gu` (`147` VGPRs) & `strix_uni_moe_grouped_dn` (`120` VGPRs): limits SIMD32 occupancy to `5–6` waves during MoE prefill.

### Target Design (`include/strix_ops.h` + `kernels/strix_linear_table.hip`)
Instantiate C++ device templates over `(DType, TileRegime)` and export flat `extern "C"` symbols looked up **once at model load** into an `O(1)` C function-pointer table:

```c
typedef enum {
    STRIX_REGIME_GEMV_B64    = 0, // M=1, full K
    STRIX_REGIME_GEMV_SPLITK = 1, // M=1, uneven-capable Split-K (2..8)
    STRIX_REGIME_GEMM_TM8    = 2, // M=2..16 small-batch / MTP verify
    STRIX_REGIME_GEMM_WMMA   = 3, // M>=32 RDNA 3.5 v_wmma prefill
} strix_regime_t;

typedef struct {
    hipFunction_t gemv[40][4];         // indexed by [ggml_type][regime]
    hipFunction_t ffn_gu[40][2];       // [ggml_type][0=SwiGLU, 1=GeGLU]
    hipFunction_t moe_gu_m1[40][2][2]; // [ggml_type][merged_gu][act_kind]
    hipFunction_t moe_dn_m1[40];       // [ggml_type]
    hipFunction_t moe_gu_grp[40][2];   // [ggml_type][act_kind] (<56 VGPRs!)
    hipFunction_t moe_dn_grp[40];      // [ggml_type] (<48 VGPRs!)
} strix_kernel_table;
```

- Because each instantiated kernel knows its exact `<DType>` at compile time, LLVM keeps `vgpr_count` in the **`24–48` VGPR** sweet spot (`10–16` waves/SIMD32 occupancy on `gfx1151`), and it becomes **structurally impossible** for a repacked tensor to execute a raw-stride reader.

---

## 2. Unifying `glm_model.c` and `universal_model.c` Into Declarative `strix_layer_desc`

Right now `glm_model.c` cannot run DeepSeek-V3/V4 (`kv_lora_rank=512, q_lora_rank=1536, n_head=128`) because GLM's `q_lora_rank=768, n_head=20` are hardcoded in `strix_decode_fast.hip`, while `universal_model.c` cannot run MLA models at all.

Replace the `if (strcmp(arch, "glm4moelite") != 0)` fork in `src/main.c:186` with a single engine driven by per-layer descriptors (`src/arch_graph.c`):

```c
typedef enum {
    STRIX_MIX_GQA      = 0, // Standard GQA / MQA / SWA / Shared-KV (Llama, Qwen, Gemma 4, GPT-OSS)
    STRIX_MIX_MLA      = 1, // Absorbed MLA parameterized by (q_rank, kv_rank, nope_dim, rope_dim, v_dim)
    STRIX_MIX_DELTANET = 2, // Gated DeltaNet linear attention (Qwen3.5-MoE, Qwen3-Next, Qwen3.6)
    STRIX_MIX_MAMBA2   = 3, // Mamba-2 SSD selective state space (Nemotron-3.5-H, Jamba, Falcon-H1)
} strix_mix_kind_t;

typedef enum {
    STRIX_FFN_NONE            = 0, // Mamba-only sub-blocks in hybrid Nemotron-H
    STRIX_FFN_DENSE           = 1, // Dense SwiGLU / GeGLU
    STRIX_FFN_MOE             = 2, // Routed Top-K MoE
    STRIX_FFN_MOE_PLUS_SHARED = 3, // Routed MoE + Dense/Shared Expert (GLM-4.7, DeepSeek, Gemma 4, Qwen3.5)
} strix_ffn_kind_t;
```

This allows **hybrid layer stacks** (where e.g. layers `0, 1, 2` are `STRIX_MIX_DELTANET` and layer `3` is `STRIX_MIX_GQA` in `Qwen3.5-122B-A10B`, or alternating Mamba-2 / Attention / MoE blocks in `Nemotron-3.5-Super-120B`) to execute inside a single `hipGraph` capture loop!

---

## 3. The 4 Frontier Kernel Hooks for 96 GiB Strix Halo Champions

With `96.00 GiB` VRAM and `218 GB/s` bandwidth, Strix Halo's sweet spot is **117B–198B sparse MoE models with 5B–12B active parameters** (`18–55 tok/s` all-VRAM). Here are the exact 4 primitives to unlock all 5 frontier models listed in `docs/massive-mode-strix-halo.md`:

### Hook 1: `gpt-oss-120b` (`63 GB` `MXFP4` / `Q8_0` — Easiest Win, ~150 LOC!)
`MXFP4` (`dtype=39`) and `Q8_0` (`dtype=8`) kernels are **already implemented and passing FP64 tests** in `strix_gqa_moe.hip`! Only 2 tiny additions remain (reference: `/home/artk/src/llama.cpp-b12177/src/models/openai-moe.cpp`):
1. **`swiglu_oai` Clamped Activation (`act_kind = 2`)**:
   - Formula: `gate_clamped = fminf(gate, limit); up_clamped = fminf(fmaxf(up, -limit), limit); out = gate_clamped * sigmoid(alpha * gate_clamped) * (up_clamped + 1.0f);` where `alpha = 1.702f`, `limit = 7.0f`.
2. **Attention Sink Scalar (`blk.%u.attn_sinks.weight`, `[n_head]` FP32)**:
   - Initialize the online softmax running max/sum in `strix_gqa_flash_decode` / `split4` / `batch` with `m = attn_sink[h]`, `l = 1.0f`, `o = 0.0f` instead of `m = -1e30f, l = 0.0f`! That's 4 lines in `strix_gqa_moe.hip`.

### Hook 2: `Qwen3.5-122B-A10B` & `Qwen3-Next-80B-A3B` (`qwen35moe` / `qwen3next` — Gated DeltaNet)
Reference: `/home/artk/src/llama.cpp-b12177/src/models/qwen35moe.cpp` & `delta-net-base.cpp` (`qwen3-next:80b-a3b-instruct-q4_K_M` is **already installed in Ollama on `128strixlab`** for immediate live testing!).
1. **Recurrent State Buffer (Constant Size — Does NOT Grow with Context!)**:
   - Per DeltaNet layer: `conv_state [d_conv - 1, conv_dim]` FP16 + `recurrent_state [n_v_heads, head_v_dim, head_k_dim]` FP32 (`~16–32 MiB` total across the entire model!).
2. **Fused Decode Kernel (`strix_gated_deltanet_step`, Grid `(n_v_heads)`, Block `(head_v_dim)`)**:
   - Causal `conv1d` (`kernel_size=4`) + SiLU on projected `qkvz`,
   - Per-head `L2Norm` on `q` and `k` (`q /= sqrt(sum(q^2) + eps)`),
   - Decay `g = expf(-expf(A_log[h]) * softplus(a + dt_bias[h]))` and learning rate `beta = sigmoid(b)`,
   - State update in registers (`S[v, k] = g * S[v, k] + beta * (v_target[v] - sum_k(g * S[v, k] * k_vec[k])) * k_vec[k]`), then `out[v] = rmsnorm(sum_k(S[v, k] * q_vec[k])) * silu(z[v])`.
3. **Gated Full-Attention Layers (Every 4th Layer)**:
   - `attn_q` projects `[2 * n_head * head_dim]` (`Q` + output gate `Z`), applying `* silu(Z)` right before `attn_output.weight`.

### Hook 3: `Qwen3.8-Flash-Next` (`177B` total / `6B` active) & `Step-3.7-Flash` (`198B` / `11B` active) — `IQ3_XXS` + Host PLE
1. **`DTYPE_IQ3_XXS` (`type = 18`, `98 B` per 256-weight superblock)**:
   - Add `__constant__ uint32_t c_iq3xxs_grid[256]` (1 KB constant table from `ggml-common.h` + `ksigns_iq2xs[128]`) into `strix_linear_table.hip` and `quant.c` FP64 reference.
2. **Host-Pinned N-gram Per-Layer Embedding (`PLE`, `51B` table)**:
   - Keep PLE tables in mmap/pinned host RAM (`strix_massive_upload_raw` or `pread` gather) since PLE only gathers **1 single row per token (`O(1)` ~8 KB PCIe/UMA read, `< 2 µs`/layer)** — never wasting VRAM on inactive N-gram rows!

### Hook 4: `Nemotron-3.5-Super-120B-A12B` (`nemotron_h_moe` — Mamba-2 + `NVFP4`)
- Note: `nemotron-3.5-lightning` and `nemotron-cascade-2` are **already installed on `128strixlab`** (`~/.ollama/models/blobs/`) for immediate GGUF header & parity testing!
- Implement `strix_mamba2_step` (`ssm_conv1d` + `[n_heads, head_dim, d_state]` rank-1 update `h = exp(dt * A) * h + dt * B * x; y = C^T h + D * x`) + LatentMoE down/up bottleneck wrapper + `NVFP4` (`ue4m3` sub-block scale + E2M1 lut).

---

## 4. Verification Checklist

1. Test `qwen3next` / `qwen35moe` immediately against the local `qwen3-next:80b-a3b-instruct-q4_K_M` Ollama blob already on `128strixlab` (`64/64` greedy token parity vs `llama.cpp`).
2. Test `nemotron_h_moe` against the local `nemotron-3.5-lightning` blob on `128strixlab`.
3. Add `DTYPE_IQ3_XXS` and `NVFP4` FP64 ground-truth unit tests to `tests/test_multiarch.c` (`rel_l2 < 1e-5`).
4. Confirm `private_segment_fixed_size: 0` and `vgpr_count <= 56` across all new template kernels.
