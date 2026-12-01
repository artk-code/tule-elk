#define _GNU_SOURCE
#include "strix_glm.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HIP_CHECK(x) do { \
    hipError_t _e = (x); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP prefill error %d (%s) at %s:%d\n", _e, hipGetErrorString(_e), __FILE__, __LINE__); \
        return -1; \
    } \
} while (0)

typedef struct {
    uint32_t expert_id;
    uint32_t count;
    uint32_t tok_idx[32];
    uint32_t pair_idx[32];
    float    wt[32];
} strix_moe_tile_host;

int strix_glm_prefill_init(strix_glm_engine *eng, const char *kernel_dir, uint32_t max_batch) {
    char path[512];
    snprintf(path, sizeof(path), "%s/strix_prefill.hsaco", kernel_dir);
    HIP_CHECK(hipModuleLoad(&eng->mod_prefill, path));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_pf_embed,     eng->mod_prefill, "strix_embed_q4k_batch"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_pf_q8_tm8,    eng->mod_prefill, "strix_gemm_q8_0_tm8"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_pf_post_a,    eng->mod_prefill, "strix_mla_post_a_batch"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_pf_q_prep,    eng->mod_prefill, "strix_mla_q_prep_batch"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_pf_kb_tm8,    eng->mod_prefill, "strix_mla_kb_tm8"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_pf_mla_attn,  eng->mod_prefill, "strix_mla_causal_flash_batch_q8"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_pf_vb_tm8,    eng->mod_prefill, "strix_mla_vb_tm8"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_pf_q4k_res,   eng->mod_prefill, "strix_gemm_q4_k_res_tm8"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_pf_q4k_gu,    eng->mod_prefill, "strix_gemm_q4_k_gu_swiglu_tm8"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_pf_q6k_res,   eng->mod_prefill, "strix_gemm_q6_k_res_tm8"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_pf_router,    eng->mod_prefill, "strix_router_topk4_batch"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_pf_tiles,     eng->mod_prefill, "strix_moe_build_tiles"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_pf_moe_gu,    eng->mod_prefill, "strix_moe_grouped_gu_tm8"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_pf_moe_dn,    eng->mod_prefill, "strix_moe_grouped_down_tm8"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_pf_moe_add4,  eng->mod_prefill, "strix_moe_add_4pairs_batch"));

    eng->pf_max_batch = max_batch;
    const strix_hparams *hp = &eng->hp;
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_tokens,    max_batch * sizeof(int32_t)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_x,         (size_t)max_batch * hp->n_embd * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_xq,        (size_t)max_batch * (hp->n_embd / 32) * sizeof(strix_q8_block)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_fnorm,     (size_t)max_batch * hp->n_embd * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_qkv,       (size_t)max_batch * 1344 * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_qa_q8,     (size_t)max_batch * 24 * sizeof(strix_q8_block)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_q,         (size_t)max_batch * 5120 * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_qnope_q8,  (size_t)max_batch * 20 * 6 * sizeof(strix_q8_block)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_q_abs,     (size_t)max_batch * 20 * 576 * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_ctx_q8,    (size_t)max_batch * 20 * 16 * sizeof(strix_q8_block)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_vout,      (size_t)max_batch * 5120 * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_vout_q8,   (size_t)max_batch * 160 * sizeof(strix_q8_block)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_dense_act, (size_t)max_batch * hp->n_ff * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_dense_q8,  (size_t)max_batch * (hp->n_ff / 32) * sizeof(strix_q8_block)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_r_ids,     (size_t)max_batch * 4 * sizeof(int32_t)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_r_wts,     (size_t)max_batch * 4 * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_tiles,     256 * sizeof(strix_moe_tile_host)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_ntiles,    sizeof(uint32_t)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_sh_act,    (size_t)max_batch * hp->n_ff_exp * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_sh_q8,     (size_t)max_batch * 48 * sizeof(strix_q8_block)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_pair_act,  (size_t)max_batch * 4 * hp->n_ff_exp * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_pair_q8,   (size_t)max_batch * 4 * 48 * sizeof(strix_q8_block)));
    HIP_CHECK(hipMalloc((void **)&eng->d_pf_pair_dn,   (size_t)max_batch * 4 * hp->n_embd * sizeof(float)));
    return 0;
}

// Batched prefill of B tokens starting at start_pos, then predicts next token from the last token (B-1)!
int strix_glm_prefill_batch(strix_glm_engine *eng, const int32_t *tokens, uint32_t B, uint32_t start_pos) {
    if (B == 0) return 0;
    if ((uint64_t)start_pos + (uint64_t)B > (uint64_t)eng->max_ctx) return -1;
    if (B > eng->pf_max_batch) {
        // Chunk larger prompts cleanly by pf_max_batch!
        uint32_t off = 0;
        while (off < B) {
            uint32_t chunk = (B - off > eng->pf_max_batch) ? eng->pf_max_batch : (B - off);
            if (strix_glm_prefill_batch(eng, tokens + off, chunk, start_pos + off) != 0) return -1;
            off += chunk;
        }
        return 0;
    }
    if (strix_hw_watchdog_poll(&eng->massive, 92.0f) != 0) return -1;

    const strix_hparams *hp = &eng->hp;
    hipStream_t stream = eng->stream;
    uint32_t emb = hp->n_embd; // 2048
    float eps = hp->rms_eps;
    float exp_scale = hp->expert_weight_scale;
    float *null_f32 = NULL;
    uint32_t qkv_N = 1344, qb_N = 5120, qb_K = 768;
    uint32_t dense_N = hp->n_ff, exp_N = hp->n_ff_exp;
    uint32_t one = 1, zero = 0;
    uint32_t b_tiles = (B + 15) / 16;

    HIP_CHECK(hipMemcpyAsync(eng->d_pf_tokens, tokens, B * sizeof(int32_t), hipMemcpyHostToDevice, stream));

    // 0. Batched Embedding
    {
        void *a[] = { &eng->w_emb.d_qs, &eng->w_emb.d_meta, &eng->d_pf_tokens, &eng->d_pf_x, &emb };
        HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_embed, emb / 256, B, 1, 32, 1, 1, 0, stream, a, NULL));
    }

    for (uint32_t l = 0; l < hp->n_layer; l++) {
        strix_glm_layer *ly = &eng->layers[l];
        uint16_t *kv_layer = eng->d_kv_cache + (uint64_t)l * eng->max_ctx * 576;

        // 1. Batched Attn RMSNorm -> d_pf_xq[B, 64]
        {
            void *a[] = { &eng->d_pf_x, &ly->d_attn_norm, &eng->d_pf_xq, &null_f32, &emb, &eps };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_rmsnorm_q8, B, 1, 1, 256, 1, 1, 0, stream, a, NULL));
        }

        // 2. TM=8 QKV_a [1344 x 2048] (transposed_sk4 = 1!)
        {
            void *a[] = { &ly->w_qkv_a.d_qs, &ly->w_qkv_a.d_d, &eng->d_pf_xq, &eng->d_pf_qkv, &B, &qkv_N, &emb, &one };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_q8_tm8, (qkv_N + 1) / 2, b_tiles, 1, 64, 1, 1, 0, stream, a, NULL));
        }

        // 3. Batched Post-A -> qa_q8_batch + F16 KV cache[start_pos .. start_pos+B-1]
        {
            void *a[] = { &eng->d_pf_qkv, &ly->d_q_a_norm, &ly->d_kv_a_norm, &eng->d_rope_inv,
                          &start_pos, &eng->max_ctx, &eng->d_pf_qa_q8, &kv_layer, &eps };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_post_a, 2, B, 1, 256, 1, 1, 0, stream, a, NULL));
        }

        // 4. TM=8 Q_b [5120 x 768] + Batched Q-Prep
        {
            void *a1[] = { &ly->w_q_b.d_qs, &ly->w_q_b.d_d, &eng->d_pf_qa_q8, &eng->d_pf_q, &B, &qb_N, &qb_K, &zero };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_q8_tm8, qb_N / 2, b_tiles, 1, 64, 1, 1, 0, stream, a1, NULL));

            void *a2[] = { &eng->d_pf_q, &eng->d_rope_inv, &start_pos, &eng->d_pf_qnope_q8, &eng->d_pf_q_abs };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_q_prep, hp->n_head, B, 1, 256, 1, 1, 0, stream, a2, NULL));
        }

        // 5. TM=8 K_b absorb
        {
            void *a[] = { &ly->w_k_b.d_qs, &ly->w_k_b.d_d, &eng->d_pf_qnope_q8, &eng->d_pf_q_abs, &B };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_kb_tm8, 512 / 8, hp->n_head, b_tiles, 64, 1, 1, 0, stream, a, NULL));
        }

        // 6. Batched Causal FlashAttention MLA -> Direct Q8_1 d_pf_ctx_q8
        {
            void *a[] = { &eng->d_pf_q_abs, &kv_layer, &start_pos, &eng->max_ctx, &eng->d_pf_ctx_q8 };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_mla_attn, hp->n_head, B, 1, 128, 1, 1, 0, stream, a, NULL));
        }

        // 7. Fused V_b TM=16 -> Direct Q8_1 d_pf_vout_q8 (eliminates 47 quant_x launches!)
        {
            void *a1[] = { &ly->w_v_b.d_qs, &ly->w_v_b.d_d, &eng->d_pf_ctx_q8, &eng->d_pf_vout_q8, &B };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_vb_tm8, 8, hp->n_head, b_tiles, 1024, 1, 1, 0, stream, a1, NULL));
        }

        // 8. TM=8 O_proj + Residual Add
        {
            void *a[] = { &ly->w_o.d_qs, &ly->w_o.d_meta, &eng->d_pf_vout_q8, &eng->d_pf_x, &B, &emb, &qb_N, &one };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_q4k_res, emb / 2, b_tiles, 1, 64, 1, 1, 0, stream, a, NULL));
        }

        // 9. FFN (Dense Layer 0 vs Grouped-MoE Layers 1..46)
        if (!ly->is_moe) {
            void *na[] = { &eng->d_pf_x, &ly->d_ffn_norm, &eng->d_pf_xq, &null_f32, &emb, &eps };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_rmsnorm_q8, B, 1, 1, 256, 1, 1, 0, stream, na, NULL));

            void *gu[] = { &ly->w_ffn_gate.d_qs, &ly->w_ffn_gate.d_meta, &ly->w_ffn_up.d_qs, &ly->w_ffn_up.d_meta,
                           &eng->d_pf_xq, &eng->d_pf_dense_act, &B, &dense_N, &emb };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_q4k_gu, dense_N / 2, b_tiles, 1, 64, 1, 1, 0, stream, gu, NULL));

            uint32_t nblk = B * (dense_N / 32);
            void *qa[] = { &eng->d_pf_dense_act, &eng->d_pf_dense_q8, &nblk };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_quant_x, nblk, 1, 1, 32, 1, 1, 0, stream, qa, NULL));

            void *dn[] = { &ly->w_ffn_down.d_ql, &ly->w_ffn_down.d_qh, &ly->w_ffn_down.d_scales, &ly->w_ffn_down.d_d,
                           &eng->d_pf_dense_q8, &eng->d_pf_x, &B, &emb, &dense_N, &one };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_q6k_res, emb / 2, b_tiles, 1, 64, 1, 1, 0, stream, dn, NULL));
        } else {
            // FFN RMSNorm -> d_pf_xq[B, 64] + d_pf_fnorm[B, 2048]
            void *na[] = { &eng->d_pf_x, &ly->d_ffn_norm, &eng->d_pf_xq, &eng->d_pf_fnorm, &emb, &eps };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_rmsnorm_q8, B, 1, 1, 256, 1, 1, 0, stream, na, NULL));

            // Shared Expert (TM=8 across all B tokens!)
            void *sgu[] = { &ly->w_gate_shexp.d_qs, &ly->w_gate_shexp.d_meta, &ly->w_up_shexp.d_qs, &ly->w_up_shexp.d_meta,
                            &eng->d_pf_xq, &eng->d_pf_sh_act, &B, &exp_N, &emb };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_q4k_gu, exp_N / 2, b_tiles, 1, 64, 1, 1, 0, stream, sgu, NULL));

            uint32_t sh_nblk = B * 48;
            void *sqa[] = { &eng->d_pf_sh_act, &eng->d_pf_sh_q8, &sh_nblk };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_quant_x, sh_nblk, 1, 1, 32, 1, 1, 0, stream, sqa, NULL));

            float *sh_dn = eng->d_pf_dense_act;
            if (ly->w_down_shexp.is_q4k) {
                void *sdn[] = { &ly->w_down_shexp.p0, &ly->w_down_shexp.p1, &eng->d_pf_sh_q8, &sh_dn, &B, &emb, &exp_N, &zero };
                HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_q4k_res, emb / 2, b_tiles, 1, 64, 1, 1, 0, stream, sdn, NULL));
            } else {
                void *sdn[] = { &ly->w_down_shexp.p0, &ly->w_down_shexp.p1, &ly->w_down_shexp.p2, &ly->w_down_shexp.p3,
                                &eng->d_pf_sh_q8, &sh_dn, &B, &emb, &exp_N, &zero };
                HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_q6k_res, emb / 2, b_tiles, 1, 64, 1, 1, 0, stream, sdn, NULL));
            }

            // Router + Build Expert-Grouped TM=8 Tiles (100% on GPU, zero host sync!)
            void *rt[] = { &eng->d_pf_fnorm, &ly->d_router_w, &ly->d_router_bias, &eng->d_pf_r_ids, &eng->d_pf_r_wts, &exp_scale };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_router, B, 1, 1, 256, 1, 1, 0, stream, rt, NULL));

            void *bt[] = { &eng->d_pf_r_ids, &eng->d_pf_r_wts, &B, &eng->d_pf_tiles, &eng->d_pf_ntiles };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_tiles, 1, 1, 1, 64, 1, 1, 0, stream, bt, NULL));

            // Grouped Routed Gate+Up+SwiGLU TM=8 -> Quantize -> Grouped Routed Down TM=8 -> Deterministic Add4!
            void *mgu[] = { &ly->w_gate_exps.d_qs, &ly->w_gate_exps.d_meta, &ly->w_up_exps.d_qs, &ly->w_up_exps.d_meta,
                            &eng->d_pf_tiles, &eng->d_pf_ntiles, &eng->d_pf_xq, &eng->d_pf_pair_act, &exp_N, &emb };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_moe_gu, exp_N / 2, 96, 1, 64, 1, 1, 0, stream, mgu, NULL));

            uint32_t p_nblk = B * 4 * 48;
            void *pqa[] = { &eng->d_pf_pair_act, &eng->d_pf_pair_q8, &p_nblk };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_quant_x, p_nblk, 1, 1, 32, 1, 1, 0, stream, pqa, NULL));

            void *mdn[] = { &ly->w_down_exps.p0, &ly->w_down_exps.p1, &ly->w_down_exps.p2, &ly->w_down_exps.p3,
                            &ly->w_down_exps.is_q4k, &eng->d_pf_tiles, &eng->d_pf_ntiles,
                            &eng->d_pf_pair_q8, &eng->d_pf_pair_dn, &emb, &exp_N };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_moe_dn, emb / 2, 96, 1, 64, 1, 1, 0, stream, mdn, NULL));

            void *ma4[] = { &eng->d_pf_pair_dn, &sh_dn, &eng->d_pf_x, &emb };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_pf_moe_add4, emb / 256, B, 1, 256, 1, 1, 0, stream, ma4, NULL));
        }
    }

    // Output norm + LM head + Argmax ONLY on the final token (B - 1) -> sets d_state for seamless decode!
    uint32_t V = hp->n_vocab;
    uint32_t wr1 = 1;
    strix_decode_state init_st = { tokens[B - 1], (int32_t)(start_pos + B - 1), (int32_t)eng->max_ctx, 0 };
    HIP_CHECK(hipMemcpyAsync(eng->d_state, &init_st, sizeof(init_st), hipMemcpyHostToDevice, stream));

    float *last_x = eng->d_pf_x + (size_t)(B - 1) * emb;
    {
        void *na[] = { &last_x, &eng->d_output_norm, &eng->d_xq, &null_f32, &emb, &eps };
        HIP_CHECK(hipModuleLaunchKernel(eng->fn_rmsnorm_q8, 1, 1, 1, 256, 1, 1, 0, stream, na, NULL));

        void *lm[] = { &eng->w_output.d_ql, &eng->w_output.d_qh, &eng->w_output.d_scales, &eng->w_output.d_d,
                       &eng->d_xq, &eng->d_logits, &V, &emb };
        HIP_CHECK(hipModuleLaunchKernel(eng->fn_gemv_q6k_b64, (V + 1) / 2, 1, 1, 64, 1, 1, 0, stream, lm, NULL));

        void *a1[] = { &eng->d_logits, &eng->d_part_val, &eng->d_part_idx, &V };
        HIP_CHECK(hipModuleLaunchKernel(eng->fn_argmax1, 256, 1, 1, 256, 1, 1, 0, stream, a1, NULL));

        void *a2[] = { &eng->d_part_val, &eng->d_part_idx, &eng->d_state, &eng->d_out_tokens, &wr1 };
        HIP_CHECK(hipModuleLaunchKernel(eng->fn_argmax2, 1, 1, 1, 256, 1, 1, 0, stream, a2, NULL));
    }
    return 0;
}
