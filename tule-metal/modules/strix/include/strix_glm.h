#ifndef STRIX_GLM_H
#define STRIX_GLM_H

#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime_api.h>
#include <stdint.h>
#include <stddef.h>

#include "strix_gguf.h"
#include "strix_massive.h"
#include "strix_quant.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t token_id;
    int32_t pos;
    int32_t max_ctx;
    int32_t step;
} strix_decode_state;

typedef struct {
    uint32_t is_q4k;
    int      in_host;
    void    *p0;
    void    *p1;
    void    *p2;
    void    *p3;
} strix_qk_any;

typedef struct {
    float *d_attn_norm;
    float *d_q_a_norm;
    float *d_kv_a_norm;
    float *d_ffn_norm;

    strix_q8_0_mat w_qkv_a; // [1344 x 2048]
    strix_q8_0_mat w_q_b;   // [5120 x 768]
    strix_q8_0_mat w_k_b;   // [20 * 512 x 192]
    strix_q8_0_mat w_v_b;   // [20 * 256 x 512]
    strix_q4k_mat  w_o;     // [2048 x 5120]

    int is_moe;
    strix_q4k_mat w_ffn_gate;
    strix_q4k_mat w_ffn_up;
    strix_q6k_mat w_ffn_down;

    float        *d_router_w;
    float        *d_router_bias;
    strix_q4k_mat w_gate_exps;
    strix_q4k_mat w_up_exps;
    strix_qk_any  w_down_exps;
    int           gate_exps_in_host;
    int           up_exps_in_host;
    strix_q4k_mat w_gate_shexp;
    strix_q4k_mat w_up_shexp;
    strix_qk_any  w_down_shexp;
} strix_glm_layer;

typedef struct {
    strix_gguf_file   gguf;
    strix_hparams     hp;
    strix_massive_ctx massive;
    uint32_t          max_ctx;

    hipModule_t   mod_hip;
    hipModule_t   mod_asm;
    hipModule_t   mod_fast;
    hipModule_t   mod_prefill;
    hipFunction_t fn_pf_embed, fn_pf_q8_tm8, fn_pf_post_a, fn_pf_q_prep, fn_pf_kb_tm8;
    hipFunction_t fn_pf_mla_attn, fn_pf_vb_tm8, fn_pf_q4k_res, fn_pf_q4k_gu, fn_pf_q6k_res;
    hipFunction_t fn_pf_router, fn_pf_tiles, fn_pf_moe_gu, fn_pf_moe_dn, fn_pf_moe_add4;
    uint32_t       pf_max_batch;
    int32_t       *d_pf_tokens;
    float         *d_pf_x, *d_pf_fnorm, *d_pf_qkv, *d_pf_q, *d_pf_q_abs, *d_pf_vout, *d_pf_dense_act;
    strix_q8_block *d_pf_xq, *d_pf_qa_q8, *d_pf_qnope_q8, *d_pf_ctx_q8, *d_pf_vout_q8, *d_pf_dense_q8;
    int32_t       *d_pf_r_ids;
    float         *d_pf_r_wts, *d_pf_sh_act, *d_pf_pair_act, *d_pf_pair_dn;
    strix_q8_block *d_pf_sh_q8, *d_pf_pair_q8;
    void          *d_pf_tiles;
    uint32_t      *d_pf_ntiles;
    hipFunction_t fn_res5_rmsnorm;
    hipFunction_t fn_qkv_split4_det;
    hipFunction_t fn_mla_post_a_sum4;
    hipFunction_t fn_qb_prep_nolds;
    hipFunction_t fn_vb_q8_b512;
    hipFunction_t fn_oproj_split5_det;
    hipFunction_t fn_res5_ffn_router;
    hipFunction_t fn_moe_down_det;
    float        *d_qkv_part4;   // [4 * 1344]
    float        *d_oproj_part5; // [5 * 2048]
    float        *d_moe_part5;   // [5 * 2048]
    hipStream_t   stream;

    hipFunction_t fn_quant_x;
    hipFunction_t fn_rmsnorm_q8;
    hipFunction_t fn_rmsnorm_q8_zero;
    hipFunction_t fn_embed_q4k;
    hipFunction_t fn_gemv_q8_b64;
    hipFunction_t fn_gemv_q4k_res_b64;
    hipFunction_t fn_gemv_q6k_b64;
    hipFunction_t fn_gemv_q6k_res_b64;
    hipFunction_t fn_gemv_q4k_gu_swiglu;
    hipFunction_t fn_mla_post_a;
    hipFunction_t fn_mla_qb_b64;
    hipFunction_t fn_mla_q_prep;
    hipFunction_t fn_mla_kb_b64;
    hipFunction_t fn_mla_flash_1stage;
    hipFunction_t fn_mla_flash_split4;
    hipFunction_t fn_mla_flash_red;
    hipFunction_t fn_mla_vb_b64;
    hipFunction_t fn_fused_ffn_router;
    hipFunction_t fn_moe_gu_b64;
    hipFunction_t fn_moe_down_b64;
    hipFunction_t fn_argmax1;
    hipFunction_t fn_argmax2;

    strix_q4k_mat    w_emb;
    float           *d_output_norm;
    strix_q6k_mat    w_output;
    strix_glm_layer *layers;

    float    *d_rope_inv;
    uint16_t *d_kv_cache;

    strix_decode_state *d_state;
    float              *d_x;
    float              *d_fnorm;
    strix_q8_block     *d_xq;
    float              *d_qkv_a;
    strix_q8_block     *d_qa_q8;
    float              *d_q;
    strix_q8_block     *d_qnope_q8;
    float              *d_q_abs;
    float              *d_split_out;
    float              *d_split_ml;
    strix_q8_block     *d_ctx_q8;
    float              *d_vout;
    strix_q8_block     *d_vout_q8;
    float              *d_dense_act;
    strix_q8_block     *d_dense_q8;
    float              *d_router_logits;
    int32_t            *d_router_done;
    int32_t            *d_route_ids;
    float              *d_route_wts;
    float              *d_moe_act;
    strix_q8_block     *d_moe_act_q8;
    float              *d_logits;
    float              *d_part_val;
    int32_t            *d_part_idx;
    int32_t            *d_out_tokens;

    hipGraph_t      decode_graph;
    hipGraphExec_t  decode_graph_exec;
    hipGraph_t      prefill1_graph;
    hipGraphExec_t  prefill1_graph_exec;
    int             graphs_ready;

    size_t          vram_weights_bytes;
    size_t          vram_kv_bytes;
} strix_glm_engine;

int  strix_glm_load(strix_glm_engine *eng, const char *gguf_path, uint32_t max_ctx, const char *kernel_dir);
int  strix_glm_load_ex(strix_glm_engine *eng, const char *gguf_path, uint32_t max_ctx, const char *kernel_dir,
                       int massive_mode, double vram_cap_gib);
void strix_glm_free(strix_glm_engine *eng);
int  strix_glm_prefill_init(strix_glm_engine *eng, const char *kernel_dir, uint32_t max_batch);
int  strix_glm_prefill_batch(strix_glm_engine *eng, const int32_t *tokens, uint32_t B, uint32_t start_pos);

int  strix_glm_step_decode(strix_glm_engine *eng, int use_graph);
int  strix_glm_step_kv_only(strix_glm_engine *eng, int32_t tok_id, int32_t pos, int use_graph);
void strix_glm_profile_decode(strix_glm_engine *eng, int32_t tok_id, int32_t pos);

#ifdef __cplusplus
}
#endif
#endif
