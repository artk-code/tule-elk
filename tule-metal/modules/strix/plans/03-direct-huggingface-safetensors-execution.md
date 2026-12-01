# Plan 03: End-to-End Hugging Face `.safetensors` Execution (Zero Python, Zero Offline Conversion)

## Objective

At `@b08e6e6`, `src/safetensors.c` (`include/strix_safetensors.h`) already implements:
- Zero-full-`mmap` sharded `.safetensors` + `model.safetensors.index.json` header parsing via `pread`,
- Chunked `32 MiB` `pread` + `POSIX_FADV_DONTNEED` GPU upload (`strix_safetensors_upload_tensor`),
- `config.json` extraction (`model_type`, `hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `intermediate_size`, `vocab_size`, `rms_norm_eps`, `rope_theta`, `tie_word_embeddings`, `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `sliding_window`),
- `23` canonical HF-to-GGUF dense/MoE tensor name rules (`strix_hf_tensor_to_gguf`, verified in `tests/test_multiarch.c`).

**What is still missing** is wiring `strix_safetensors_dir` into **full end-to-end model execution** (`--model /path/to/hf-dir` running `strix_universal_engine` directly on a Hugging Face directory without `convert_hf_to_gguf.py`!).

---

## 1. Exact Gaps Between `src/safetensors.c` (`@b08e6e6`) and Live HF Model Execution

### Gap 1: Missing Pure-C `tokenizer.json` + `tokenizer_config.json` Loader (`src/hf_tokenizer.c`)
`src/tokenizer.c` currently initializes from `const strix_gguf_file *g` (`g->vocab`, `g->merges`, `g->tok_scores`, `g->tok_types`). Hugging Face directories store vocab and merges in `tokenizer.json` + `tokenizer_config.json`.
- **Implementation**:
  1. Write a fast streaming JSON scanner `strix_hf_tokenizer_load(strix_gguf_file *synth_gguf, const char *model_dir)` in `src/hf_tokenizer.c` (~350 LOC, zero external JSON libraries):
     - Parse `"model": { "type": "BPE" | "Unigram", "vocab": { "<token>": <id>, ... }, "merges": [ "a b" | ["a", "b"], ... ] }` (note: Hugging Face `tokenizers >= 0.20` emits `"merges"` either as `"a b"` strings OR 2-element arrays `["a", "b"]` — **handle both formats!**).
     - Parse `"added_tokens": [ { "id": ..., "content": ..., "special": true|false }, ... ]` -> populate `synth_gguf->vocab[id]` and `synth_gguf->tok_types[id] = special ? 3 : 4`!
     - Parse `tokenizer_config.json` (`bos_token`, `eos_token`, `add_bos_token`, `chat_template`, `model_max_length`) + `generation_config.json` (`eos_token_id` integer or array `[128001, 128008, 128009]` -> `hp.eog_ids[]`!).
     - Infer `hp.tok_pre` from `"pre_tokenizer"` in `tokenizer.json` (e.g. `Split` regex with `\p{N}{1,3}` -> `"llama-bpe"`, single digit `\p{N}` -> `"qwen2"`, Metaspace `▁` -> `"gemma4"`).
  2. Once `synth_gguf` is populated, **`strix_tokenizer_init(&eng->tok, &synth_gguf)` works out of the box with zero changes to the BPE/SPM engine in `src/tokenizer.c`!**

### Gap 2: Per-Expert 2D HF Tensors vs Stacked 3D GGUF Expert Tensors
In GGUF, routed MoE weights are pre-stacked into a single 3D tensor `blk.%u.ffn_{gate,up,down}_exps.weight` of shape `[K, N, n_expert]`.
In Hugging Face `.safetensors` (`Qwen3MoeForCausalLM`, `DeepseekV3ForCausalLM`, `Glm4MoeForCausalLM`), experts are often stored either as:
- **Individual 2D tensors per expert**: `model.layers.%u.mlp.experts.%u.{gate_proj,up_proj,down_proj}.weight` (`n_expert` separate tensors scattered across shards!), OR
- **Fused 3D tensor** (`Gemma4`, `GPT-OSS`, `Qwen3.5` vLLM/Unsloth exports): `model.layers.%u.mlp.experts.gate_up_proj` (`[n_expert, 2*N, K]` or transposed `[n_expert, K, 2*N]` — **check `dims` transpose convention!**).
- **Implementation (`strix_safetensors_upload_moe_pack` in `src/safetensors.c`)**:
  - Allocate a single contiguous device buffer `n_expert * expert_stride_bytes` (in VRAM or `hipHostMallocMapped` via `strix_massive_ctx`), then loop `e = 0 .. n_expert - 1`, calling `pread` + optional on-the-fly quantization into `dst + e * expert_stride_bytes` across 16 OpenMP/pthread workers!

### Gap 3: RoPE Quarter-Swap vs Adjacent-Pair Weight Permutation for Llama / DeepSeek HF Checkpoints
**CRITICAL ACCURACY TRAP**:
- `llama.cpp`'s `convert_hf_to_gguf.py` permutes `wq` and `wk` rows on `LlamaForCausalLM` and `DeepseekV2/V3` from Hugging Face's **half-split `[re_0..re_{d/2-1}, im_0..im_{d/2-1}]`** layout into GGUF's **adjacent-pair `[re_0, im_0, re_1, im_1, ...]`** layout!
- In native Hugging Face `.safetensors`, **Llama 3, Qwen2/3, Gemma 4, and Mistral ALL use NeoX half-split RoPE (`is_neox_rope = 1`) directly on unpermuted HF weights**! Only DeepSeek's `q_pe`/`k_pe` check `config.json` (`rope_interleave: true/false`).
- Therefore, when loading directly from `.safetensors` (without `convert_hf_to_gguf.py` row permutation), set `ly->is_neox_rope = 1` for `LlamaForCausalLM` (unless `rope_interleave == true`), OR permute `wq`/`wk` rows during load! Add a unit test against PyTorch / `transformers` or `safetensors` reference logits to guarantee bit-accuracy.

### Gap 4: Gemma 4 `(1.0f + weight)` RMSNorm Offset & Native `BF16` / `FP8_E4M3` Speed
1. **Gemma RMSNorm `+1` Convention**:
   - In GGUF, `convert_hf_to_gguf.py` pre-adds `+1.0f` to Gemma 2/3/4 `input_layernorm` / `post_attention_layernorm` weights offline. In raw Hugging Face `.safetensors`, Gemma norm weights are stored zero-centered (`scale = 1.0f + w[i]`)! When loading `model_type == "gemma4" | "gemma3" | "gemma2"` from `.safetensors`, add `+1.0f` when converting norm weights to `d_attn_norm` FP32 on load!
2. **Fast `v_dot2_f32_bf16` / `v_dot2_f32_f16` & Load-Time On-The-Fly `Q8_0` / `Q4_K` Quantizer**:
   - Currently `universal_wave32_dot` (`DTYPE_BF16` / `DTYPE_F16`) uses scalar FP32 FMA instead of `gfx1151`'s native `v_dot2_f32_bf16` / `v_dot2_f32_f16` (`2×` higher throughput, `128-bit` = `8` BF16s per lane per load!).
   - Also add `--hf-quant {bf16|q8_0|q4_k}` CLI flag: when `--hf-quant q8_0` or `q4_k` is passed on a 60 GB BF16 HF checkpoint (like `gemma-4-31b-it` BF16), quantize + SoA-repack each `32 MiB` `pread` chunk on 16 Zen 5 AVX-512 cores at `~12 GB/s` during load so a 62 GB BF16 checkpoint shrinks to `17–32 GB` in VRAM and runs at `218 GB/s` `v_dot4_i32_i8` speed with zero disk bloat!

---

## 2. Step-by-Step Execution Plan (`src/universal_model.c` + `src/main.c`)

1. Detect directory or `.safetensors` suffix in `src/main.c`: if `--inspect-hf` is not set and `--model <dir>` points to an HF directory, route directly to `strix_universal_load_hf(&eng, model_path, max_ctx, kernel_dir, massive_mode, vram_cap_gib, hf_quant_mode)`.
2. Map `config.json` fields (`strix_safetensors_dir`) -> `strix_hparams` (`strix_hf_config_to_hparams`).
3. Load `tokenizer.json` + `tokenizer_config.json` via `strix_hf_tokenizer_load`.
4. Stream dense + stacked MoE tensors via `strix_safetensors_upload_tensor` / on-the-fly AVX-512 `Q8_0` repacker, applying Gemma `+1.0f` norm offset and `is_neox_rope = 1` for unpermuted Llama/Qwen/Gemma weights.
5. Capture the exact same `hipGraph` (`enqueue_universal_forward`) and run `strix_universal_prefill_batch` + `strix_universal_step`!

## 3. Verification Criteria

- Synthesize or download a small real HF checkpoint (`Qwen/Qwen3-0.6B` or `Llama-3.2-1B-Instruct` `.safetensors` + `config.json` + `tokenizer.json`) on `128strixlab`, run `./build/strix-metal --model <hf_dir> --prompt "Write int add(int a, int b) in C."`, and verify **64/64 greedy token parity** against `transformers` / GGUF!
