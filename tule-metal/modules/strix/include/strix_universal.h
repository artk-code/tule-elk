#ifndef STRIX_UNIVERSAL_H
#define STRIX_UNIVERSAL_H

#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime_api.h>
#include <stddef.h>
#include <stdint.h>

#include "strix_gguf.h"
#include "strix_massive.h"
#include "strix_quant.h"
#include "strix_tokenizer.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    void    *p0;
    void    *p1;
    void    *p2;
    void    *p3;
    uint32_t dtype;
    uint32_t repacked;
    uint32_t n_rows;
    uint32_t n_cols;
    int      in_host;
} strix_umat;

typedef struct {
    uint32_t n_head;
    uint32_t n_kv_head;
    uint32_t head_dim;
    uint32_t rope_dim;
    float    rope_base;
    uint32_t is_neox_rope;
    uint32_t swa_window;
    float    attn_scale;
    int      norm_v_unweighted;

    float   *d_attn_norm;
    float   *d_q_norm;
    float   *d_k_norm;
    float   *d_attn_post_norm;
    float   *d_rope_freqs;
    float   *d_layer_out_scale;

    strix_umat w_q;
    strix_umat w_k;
    strix_umat w_v; int has_w_v;
    strix_umat w_o;

    int        has_dense_ffn;
    int        is_geglu;
    float     *d_ffn_norm;
    float     *d_ffn_post_norm_1;
    strix_umat w_ffn_gate;
    strix_umat w_ffn_up;
    strix_umat w_ffn_down;

    int        has_moe;
    float     *d_ffn_pre_norm_2;
    float     *d_ffn_post_norm_2;
    float     *d_ffn_post_norm;
    strix_umat w_router;
    float     *d_router_inp_scale;
    float     *d_router_bias;
    float     *d_down_exps_scale;
    int        merged_gate_up;
    strix_umat w_gate_exps;
    strix_umat w_up_exps;
    strix_umat w_down_exps;

    uint16_t  *d_k_cache;
    uint16_t  *d_v_cache;
    int        owns_kv_cache;
} strix_ulayer;

typedef struct {
    strix_gguf_file   gguf;
    strix_hparams     hp;
    strix_tokenizer   tok;
    strix_massive_ctx massive;
    uint32_t          max_ctx;
    int               is_gemma4;
    float             emb_scale;

    hipModule_t   mod_uni;
    hipModule_t   mod_base;
    hipStream_t   stream;

    hipFunction_t fn_embed;
    hipFunction_t fn_fast_gemv, fn_f32_gemv, fn_q8_b64, fn_q4k_b128, fn_q6k_b64;
    hipFunction_t fn_q8_splitk, fn_q4k_splitk, fn_q6k_splitk, fn_reduce_splits;
    hipFunction_t fn_fast_ffn_gu, fn_pure_ffn_q8, fn_pure_moe_gu_q4k, fn_pure_moe_dn_q6k, fn_pure_moe_dn_q51;
    hipFunction_t fn_rmsnorm;
    hipFunction_t fn_quant_x;
    hipFunction_t fn_qkv_prep;
    hipFunction_t fn_gqa_flash, fn_gqa_flash_s4, fn_gqa_flash_red;
    hipFunction_t fn_moe_topk;
    hipFunction_t fn_fast_moe_gu;
    hipFunction_t fn_fast_moe_dn;
    hipFunction_t fn_reduce_moe;
    hipFunction_t fn_add_scale;
    hipFunction_t fn_softcap;
    hipFunction_t fn_argmax1;
    hipFunction_t fn_argmax2;

    // Batched prefill kernel functions
    hipFunction_t fn_embed_batch, fn_act_mul_q8;
    hipFunction_t fn_gemm_q8_tm16, fn_gemm_q4k_tm16, fn_gemm_q6k_tm16, fn_gemm_q51_tm16, fn_gemm_raw_batch;
    hipFunction_t fn_qkv_prep_batch, fn_gqa_flash_batch;
    hipFunction_t fn_moe_topk_batch, fn_moe_build_tiles, fn_moe_grp_gu, fn_moe_grp_dn, fn_moe_red_batch;

    void         *d_raw_emb; // raw embedding table for lookup!
    uint32_t      emb_dtype;
    int           emb_in_host;
    float        *d_output_norm;
    float        *d_global_rope_freqs;
    strix_umat    w_output;
    strix_ulayer *layers;

    // Decode scratch buffers
    void           *d_dec_state;
    float          *d_x;
    float          *d_cur;
    strix_q8_block *d_cur_q8;
    float          *d_q;
    float          *d_k;
    float          *d_v;
    float          *d_attn_out;
    strix_q8_block *d_attn_q8;
    float          *d_proj_out;
    float          *d_attn_res;
    float          *d_mlp_act;
    strix_q8_block *d_mlp_q8;
    float          *d_mlp_out;
    float          *d_router_in;
    strix_q8_block *d_router_q8;
    float          *d_router_logits;
    int32_t        *d_route_ids;
    float          *d_route_wts;
    float          *d_moe_act;
    strix_q8_block *d_moe_q8;
    float          *d_moe_parts;
    float          *d_moe_out;
    float          *d_logits;
    float          *d_part_val;
    int32_t        *d_part_idx;
    float          *d_splitk_part;
    float          *d_flash_part_o;
    float          *d_flash_part_ml;

    // Batched prefill scratch buffers
    uint32_t        pf_max_batch;
    int32_t        *d_pf_tokens;
    float          *d_pf_x;
    float          *d_pf_cur;
    strix_q8_block *d_pf_cur_q8;
    float          *d_pf_q;
    float          *d_pf_k;
    float          *d_pf_v;
    float          *d_pf_attn_out;
    strix_q8_block *d_pf_attn_q8;
    float          *d_pf_proj_out;
    float          *d_pf_attn_res;
    float          *d_pf_gate;
    float          *d_pf_up;
    float          *d_pf_mlp_act;
    strix_q8_block *d_pf_mlp_q8;
    float          *d_pf_mlp_out;
    float          *d_pf_router_logits;
    int32_t        *d_pf_route_ids;
    float          *d_pf_route_wts;
    void           *d_pf_tiles;
    uint32_t       *d_pf_ntiles;
    float          *d_pf_moe_act;
    strix_q8_block *d_pf_moe_q8;
    float          *d_pf_moe_parts;
    float          *d_pf_moe_out;

    // Captured hipGraphs (decode + kv-only) for zero-dispatch-overhead execution!
    hipGraph_t      decode_graph;
    hipGraphExec_t  decode_graph_exec;
    hipGraph_t      kv_graph;
    hipGraphExec_t  kv_graph_exec;
    int             graphs_ready;
} strix_universal_engine;

int     strix_universal_load(strix_universal_engine *eng, const char *gguf_path, uint32_t max_ctx,
                             const char *kernel_dir, int massive_mode, double vram_cap_gib);
void    strix_universal_free(strix_universal_engine *eng);
int32_t strix_universal_step(strix_universal_engine *eng, int32_t token_id, uint32_t pos, int compute_logits);
int32_t strix_universal_prefill_batch(strix_universal_engine *eng, const int32_t *tokens, uint32_t B, uint32_t start_pos);

#ifdef __cplusplus
}
#endif
#endif
