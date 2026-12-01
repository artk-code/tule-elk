#define _GNU_SOURCE
#include "strix_universal.h"
#include "strix_glm.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define U_CHECK(x) do { \
    hipError_t _e = (x); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", _e, hipGetErrorString(_e), __FILE__, __LINE__); \
        return -1; \
    } \
} while (0)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

typedef struct {
    int kind;
    const uint8_t *src;
    void *p0, *p1, *p2, *p3;
    size_t start, count;
} u_repack_job;

static void *u_repack_worker(void *arg) {
    u_repack_job *j = (u_repack_job *)arg;
    if (j->kind == 0)
        strix_avx512_repack_q8_0(j->src + j->start * 34, (int8_t *)j->p0 + j->start * 32, (uint16_t *)j->p1 + j->start, j->count);
    else if (j->kind == 1)
        strix_repack_q4_k(j->src + j->start * 144, (uint8_t *)j->p0 + j->start * 128, (uint32_t *)j->p1 + j->start * 4, j->count);
    else
        strix_repack_q6_k(j->src + j->start * 210, (uint8_t *)j->p0 + j->start * 128, (uint8_t *)j->p1 + j->start * 64,
                          (int8_t *)j->p2 + j->start * 16, (uint16_t *)j->p3 + j->start, j->count);
    return NULL;
}

static void u_repack_parallel(int kind, const void *src, void *p0, void *p1, void *p2, void *p3, size_t nb) {
    if (nb < 4096) { u_repack_job j = {kind, (const uint8_t *)src, p0, p1, p2, p3, 0, nb}; u_repack_worker(&j); return; }
    pthread_t th[16]; u_repack_job jobs[16];
    size_t chunk = (nb + 15) / 16; int nt = 0;
    for (int t = 0; t < 16; t++) {
        size_t s = (size_t)t * chunk; if (s >= nb) break;
        size_t c = (s + chunk <= nb) ? chunk : (nb - s);
        jobs[t] = (u_repack_job){kind, (const uint8_t *)src, p0, p1, p2, p3, s, c};
        pthread_create(&th[t], NULL, u_repack_worker, &jobs[t]); nt++;
    }
    for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
}

typedef struct { uint8_t *buf; size_t cap; } u_stage_t;
static uint8_t *u_stage_get(u_stage_t *st, size_t need) {
    if (need > st->cap) { free(st->buf); st->cap = (need + 4095) & ~(size_t)4095; st->buf = aligned_alloc(64, st->cap); }
    return st->buf;
}

static int is_supported_dtype(uint32_t dt) {
    switch (dt) {
        case 0: case 1: case 2: case 7: case 8:
        case 10: case 11: case 12: case 13: case 14:
        case 20: case 30: case 39:
            return 1;
        default:
            return 0;
    }
}

static int is_arch_normal_rope(const char *arch) {
    if (!arch) return 0;
    if (strcmp(arch, "llama") == 0 || strcmp(arch, "llama4") == 0 ||
        strncmp(arch, "deepseek", 8) == 0 || strncmp(arch, "mistral", 7) == 0 ||
        strcmp(arch, "baichuan") == 0 || strcmp(arch, "internlm2") == 0 ||
        strncmp(arch, "minicpm", 7) == 0) {
        return 1;
    }
    return 0;
}

static int load_f32_opt(strix_universal_engine *eng, const char *name, float **d_out) {
    *d_out = NULL;
    const strix_gguf_tensor *t = strix_gguf_find(&eng->gguf, name);
    if (!t) return 0;
    void *ptr = NULL;
    if (strix_massive_upload_raw(&eng->massive, eng->gguf.fd, eng->gguf.data_offset + t->offset, t->nbytes, 0, &ptr, NULL) != 0) return -1;
    *d_out = (float *)ptr;
    return 1;
}

static int load_umat_opt(strix_universal_engine *eng, u_stage_t *st, const char *name, strix_umat *m, int allow_spill) {
    memset(m, 0, sizeof(*m));
    const strix_gguf_tensor *t = strix_gguf_find(&eng->gguf, name);
    if (!t) return 0;
    if (!is_supported_dtype(t->type)) {
        fprintf(stderr, "[strix-metal] Unsupported tensor dtype=%u for %s\n", t->type, name);
        return -1;
    }
    m->dtype  = t->type;
    m->n_cols = (uint32_t)t->dims[0];
    uint64_t rows = 1;
    for (uint32_t d = 1; d < t->n_dims; d++) rows *= t->dims[d];
    m->n_rows = (uint32_t)rows;

    if (eng->massive.enabled) {
        if (strix_massive_upload_repacked(&eng->massive, eng->gguf.fd, eng->gguf.data_offset + t->offset,
                                          m->dtype, m->n_rows, m->n_cols, allow_spill,
                                          &m->p0, &m->p1, &m->p2, &m->p3, &m->repacked, &m->in_host) != 0) return -1;
        return 1;
    }

    // Standard mmap mode: losslessly repack Q8_0/Q4_K/Q6_K across 16 Zen 5 cores for 210+ GB/s!
    const void *raw = strix_gguf_tensor_ptr(&eng->gguf, t);
    if (raw != NULL && (t->type == 8 || t->type == 12 || t->type == 14)) {
        m->repacked = 1;
        if (t->type == 8 && (m->n_cols % 32 == 0)) {
            size_t nb = (size_t)m->n_rows * (m->n_cols / 32), b0 = nb * 32, b1 = nb * 2;
            uint8_t *buf = u_stage_get(st, b0 + b1 + 64);
            u_repack_parallel(0, raw, buf, buf + b0, NULL, NULL, nb);
            U_CHECK(hipMalloc(&m->p0, b0)); U_CHECK(hipMalloc(&m->p1, b1));
            U_CHECK(hipMemcpy(m->p0, buf, b0, hipMemcpyHostToDevice));
            U_CHECK(hipMemcpy(m->p1, buf + b0, b1, hipMemcpyHostToDevice));
            eng->massive.vram_alloc_bytes += b0 + b1;
            return 1;
        } else if (t->type == 12 && (m->n_cols % 256 == 0)) {
            size_t nb = (size_t)m->n_rows * (m->n_cols / 256), b0 = nb * 128, b1 = nb * 16;
            uint8_t *buf = u_stage_get(st, b0 + b1 + 64);
            u_repack_parallel(1, raw, buf, buf + b0, NULL, NULL, nb);
            U_CHECK(hipMalloc(&m->p0, b0)); U_CHECK(hipMalloc(&m->p1, b1));
            U_CHECK(hipMemcpy(m->p0, buf, b0, hipMemcpyHostToDevice));
            U_CHECK(hipMemcpy(m->p1, buf + b0, b1, hipMemcpyHostToDevice));
            eng->massive.vram_alloc_bytes += b0 + b1;
            return 1;
        } else if (t->type == 14 && (m->n_cols % 256 == 0)) {
            size_t nb = (size_t)m->n_rows * (m->n_cols / 256);
            size_t b0 = nb * 128, b1 = nb * 64, b2 = nb * 16, b3 = nb * 2;
            uint8_t *buf = u_stage_get(st, b0 + b1 + b2 + b3 + 64);
            uint8_t *h0 = buf, *h1 = h0 + b0, *h2 = h1 + b1, *h3 = h2 + b2;
            u_repack_parallel(2, raw, h0, h1, h2, h3, nb);
            U_CHECK(hipMalloc(&m->p0, b0)); U_CHECK(hipMalloc(&m->p1, b1));
            U_CHECK(hipMalloc(&m->p2, b2)); U_CHECK(hipMalloc(&m->p3, b3));
            U_CHECK(hipMemcpy(m->p0, h0, b0, hipMemcpyHostToDevice));
            U_CHECK(hipMemcpy(m->p1, h1, b1, hipMemcpyHostToDevice));
            U_CHECK(hipMemcpy(m->p2, h2, b2, hipMemcpyHostToDevice));
            U_CHECK(hipMemcpy(m->p3, h3, b3, hipMemcpyHostToDevice));
            eng->massive.vram_alloc_bytes += b0 + b1 + b2 + b3;
            return 1;
        }
        m->repacked = 0;
    }

    if (strix_massive_upload_raw(&eng->massive, eng->gguf.fd, eng->gguf.data_offset + t->offset,
                                 t->nbytes, allow_spill, &m->p0, &m->in_host) != 0) return -1;
    return 1;
}

static void launch_rmsnorm_batch(strix_universal_engine *eng, hipStream_t s, uint32_t B, const float *x, const float *w,
                                 const float *svec, float *out_f32, strix_q8_block *out_q8, uint32_t N, float scalar) {
    float eps = eng->hp.rms_eps;
    void *a[] = { &x, &w, &svec, &out_f32, &out_q8, &N, &eps, &scalar };
    hipModuleLaunchKernel(eng->fn_rmsnorm, B, 1, 1, 256, 1, 1, 0, s, a, NULL);
}

static void launch_rmsnorm(strix_universal_engine *eng, hipStream_t s, const float *x, const float *w,
                           const float *svec, float *out_f32, strix_q8_block *out_q8, uint32_t N, float scalar) {
    launch_rmsnorm_batch(eng, s, 1, x, w, svec, out_f32, out_q8, N, scalar);
}

static void launch_quant_q8(strix_universal_engine *eng, hipStream_t s, const float *x, strix_q8_block *q8, uint32_t n_floats) {
    uint32_t nb = n_floats >> 5;
    void *a[] = { &x, &q8, &nb };
    hipModuleLaunchKernel(eng->fn_quant_x, nb, 1, 1, 32, 1, 1, 0, s, a, NULL);
}

static uint32_t choose_split_k(const strix_umat *m, int has_fused_res) {
    if (!m->repacked || m->in_host) return 1;
    // When residual add is fused into strix_reduce_splits_add, Split-K adds ZERO extra kernel barriers!
    if (has_fused_res && m->n_rows <= 4096) {
        if (m->dtype == 8 && (m->n_cols >> 5) >= 128) return 4;
        if ((m->dtype == 12 || m->dtype == 14) && (m->n_cols >> 8) >= 16) return 4;
    }
    // Without fused residual, only split when row count is tiny (< 512 rows = < 256 WGs) and K is wide
    if (m->n_rows < 512) {
        if (m->dtype == 8 && (m->n_cols >> 5) >= 64) return 4;
        if ((m->dtype == 12 || m->dtype == 14) && (m->n_cols >> 8) >= 16) return 4;
    }
    return 1;
}

static void launch_umat_gemv_ex(strix_universal_engine *eng, hipStream_t s, const strix_umat *m,
                                const strix_q8_block *xq, const float *xf32, float *y,
                                const float *res_in, const float *scale_ptr, uint32_t accum) {
    uint32_t N = m->n_rows, K = m->n_cols, dt = m->dtype, rep = m->repacked;
    if (accum == 0) {
        uint32_t sk = choose_split_k(m, res_in != NULL);
        if (sk > 1 && eng->d_splitk_part != NULL) {
            if (dt == 8) {
                void *a[] = { (void *)&m->p0, (void *)&m->p1, &xq, &eng->d_splitk_part, &N, &K };
                hipModuleLaunchKernel(eng->fn_q8_splitk, (N + 1) / 2, sk, 1, 64, 1, 1, 0, s, a, NULL);
            } else if (dt == 12) {
                void *a[] = { (void *)&m->p0, (void *)&m->p1, &xq, &eng->d_splitk_part, &N, &K };
                hipModuleLaunchKernel(eng->fn_q4k_splitk, (N + 1) / 2, sk, 1, 64, 1, 1, 0, s, a, NULL);
            } else {
                void *a[] = { (void *)&m->p0, (void *)&m->p1, (void *)&m->p2, (void *)&m->p3, &xq, &eng->d_splitk_part, &N, &K };
                hipModuleLaunchKernel(eng->fn_q6k_splitk, (N + 1) / 2, sk, 1, 64, 1, 1, 0, s, a, NULL);
            }
            void *ra[] = { &eng->d_splitk_part, &res_in, &scale_ptr, &y, &N, &sk };
            hipModuleLaunchKernel(eng->fn_reduce_splits, (N + 255) / 256, 1, 1, 256, 1, 1, 0, s, ra, NULL);
            return;
        }
        if (rep) {
            if (dt == 8) {
                void *a[] = { (void *)&m->p0, (void *)&m->p1, &xq, &y, &N, &K };
                hipModuleLaunchKernel(eng->fn_q8_b64, (N + 1) / 2, 1, 1, 64, 1, 1, 0, s, a, NULL);
            } else if (dt == 12) {
                void *a[] = { (void *)&m->p0, (void *)&m->p1, &xq, &y, &N, &K };
                hipModuleLaunchKernel(eng->fn_q4k_b128, (N + 3) / 4, 1, 1, 128, 1, 1, 0, s, a, NULL);
            } else if (dt == 14) {
                void *a[] = { (void *)&m->p0, (void *)&m->p1, (void *)&m->p2, (void *)&m->p3, &xq, &y, &N, &K };
                hipModuleLaunchKernel(eng->fn_q6k_b64, (N + 1) / 2, 1, 1, 64, 1, 1, 0, s, a, NULL);
            }
            if (res_in) {
                void * sa[] = { &y, &res_in, &y, &scale_ptr, &N };
                hipModuleLaunchKernel(eng->fn_add_scale, (N + 255) / 256, 1, 1, 256, 1, 1, 0, s, sa, NULL);
            }
            return;
        }
        if (dt == 0 && N <= 1024 && (K & 3) == 0) {
            void *a[] = { (void *)&m->p0, &xf32, &y, &N, &K };
            hipModuleLaunchKernel(eng->fn_f32_gemv, N, 1, 1, 256, 1, 1, 0, s, a, NULL);
            if (res_in) {
                void *sa[] = { &y, &res_in, &y, &scale_ptr, &N };
                hipModuleLaunchKernel(eng->fn_add_scale, (N + 255) / 256, 1, 1, 256, 1, 1, 0, s, sa, NULL);
            }
            return;
        }
    }
    void *a[] = { (void *)&m->p0, (void *)&m->p1, (void *)&m->p2, (void *)&m->p3, &dt, &rep, &xq, &xf32, &y, &N, &K, &accum };
    hipModuleLaunchKernel(eng->fn_fast_gemv, (N + 1) / 2, 1, 1, 64, 1, 1, 0, s, a, NULL);
    if (res_in) {
        void *sa[] = { &y, &res_in, &y, &scale_ptr, &N };
        hipModuleLaunchKernel(eng->fn_add_scale, (N + 255) / 256, 1, 1, 256, 1, 1, 0, s, sa, NULL);
    }
}

static void launch_umat_gemv(strix_universal_engine *eng, hipStream_t s, const strix_umat *m,
                             const strix_q8_block *xq, const float *xf32, float *y, uint32_t accum) {
    launch_umat_gemv_ex(eng, s, m, xq, xf32, y, NULL, NULL, accum);
}

static int enqueue_universal_forward(strix_universal_engine *eng, hipStream_t s, int with_lm_head) {
    const strix_hparams *hp = &eng->hp;
    uint32_t emb = hp->n_embd;
    float eps = hp->rms_eps;

    // 0. Embedding from d_dec_state->token_id
    {
        void *a[] = { &eng->d_raw_emb, &eng->emb_dtype, &eng->d_dec_state, &eng->d_x, &emb, &eng->emb_scale };
        U_CHECK(hipModuleLaunchKernel(eng->fn_embed, 1, 1, 1, 256, 1, 1, 0, s, a, NULL));
    }

    for (uint32_t l = 0; l < hp->n_layer; l++) {
        strix_ulayer *ly = &eng->layers[l];

        launch_rmsnorm(eng, s, eng->d_x, ly->d_attn_norm, NULL, eng->d_cur, eng->d_cur_q8, emb, 1.0f);

        launch_umat_gemv(eng, s, &ly->w_q, eng->d_cur_q8, eng->d_cur, eng->d_q, 0);
        float *v_ptr = eng->d_k;
        uint32_t prep_blocks = ly->n_head;
        if (ly->owns_kv_cache) {
            launch_umat_gemv(eng, s, &ly->w_k, eng->d_cur_q8, eng->d_cur, eng->d_k, 0);
            if (ly->has_w_v) {
                launch_umat_gemv(eng, s, &ly->w_v, eng->d_cur_q8, eng->d_cur, eng->d_v, 0);
                v_ptr = eng->d_v;
            }
            prep_blocks = ly->n_head + ly->n_kv_head;
        }

        {
            uint32_t nv = ly->norm_v_unweighted;
            void *a[] = {
                &eng->d_q, &eng->d_k, &v_ptr, &ly->d_q_norm, &ly->d_k_norm, &ly->d_rope_freqs,
                &eng->d_dec_state, &ly->d_k_cache, &ly->d_v_cache, &ly->n_head, &ly->n_kv_head,
                &ly->head_dim, &ly->rope_dim, &ly->is_neox_rope, &nv, &ly->rope_base, &eps
            };
            U_CHECK(hipModuleLaunchKernel(eng->fn_qkv_prep, prep_blocks, 1, 1, 256, 1, 1, 0, s, a, NULL));
        }

        if (ly->n_head < 32 || ly->head_dim >= 128 || eng->max_ctx > 1024) {
            void *a1[] = {
                &eng->d_q, &ly->d_k_cache, &ly->d_v_cache, &eng->d_dec_state, &eng->d_flash_part_o, &eng->d_flash_part_ml,
                &ly->n_head, &ly->n_kv_head, &ly->head_dim, &ly->swa_window, &ly->attn_scale
            };
            U_CHECK(hipModuleLaunchKernel(eng->fn_gqa_flash_s4, ly->n_head, 4, 1, 128, 1, 1, 0, s, a1, NULL));
            void *a2[] = {
                &eng->d_flash_part_o, &eng->d_flash_part_ml, &eng->d_attn_out, &eng->d_attn_q8,
                &ly->n_head, &ly->head_dim
            };
            U_CHECK(hipModuleLaunchKernel(eng->fn_gqa_flash_red, ly->n_head, 1, 1, 128, 1, 1, 0, s, a2, NULL));
        } else {
            void *a[] = {
                &eng->d_q, &ly->d_k_cache, &ly->d_v_cache, &eng->d_dec_state, &eng->d_attn_out, &eng->d_attn_q8,
                &ly->n_head, &ly->n_kv_head, &ly->head_dim, &ly->swa_window, &ly->attn_scale
            };
            U_CHECK(hipModuleLaunchKernel(eng->fn_gqa_flash, ly->n_head, 1, 1, 128, 1, 1, 0, s, a, NULL));
        }

        if (ly->d_attn_post_norm) {
            launch_umat_gemv(eng, s, &ly->w_o, eng->d_attn_q8, eng->d_attn_out, eng->d_proj_out, 0);
            launch_rmsnorm(eng, s, eng->d_proj_out, ly->d_attn_post_norm, NULL, eng->d_proj_out, NULL, emb, 1.0f);
            float *null_s = NULL;
            void *a[] = { &eng->d_attn_res, &eng->d_x, &eng->d_proj_out, &null_s, &emb };
            U_CHECK(hipModuleLaunchKernel(eng->fn_add_scale, (emb + 255) / 256, 1, 1, 256, 1, 1, 0, s, a, NULL));
        } else {
            launch_umat_gemv_ex(eng, s, &ly->w_o, eng->d_attn_q8, eng->d_attn_out, eng->d_attn_res, eng->d_x, NULL, 0);
        }

        if (ly->has_moe && ly->has_dense_ffn) {
            // Gemma 4: Shared MLP + Routed MoE
            launch_rmsnorm(eng, s, eng->d_attn_res, ly->d_ffn_norm, NULL, eng->d_cur, eng->d_cur_q8, emb, 1.0f);
            {
                uint32_t N = ly->w_ffn_gate.n_rows, K = emb, dg = ly->w_ffn_gate.dtype, rg = ly->w_ffn_gate.repacked;
                uint32_t du = ly->w_ffn_up.dtype, ru = ly->w_ffn_up.repacked, gg = ly->is_geglu;
                if (rg && ru && dg == 8 && du == 8) {
                    void *a[] = { &ly->w_ffn_gate.p0, &ly->w_ffn_gate.p1, &ly->w_ffn_up.p0, &ly->w_ffn_up.p1,
                                  &eng->d_cur_q8, &eng->d_mlp_act, &N, &K, &gg };
                    U_CHECK(hipModuleLaunchKernel(eng->fn_pure_ffn_q8, (N + 1) / 2, 1, 1, 64, 1, 1, 0, s, a, NULL));
                } else {
                    void *a[] = { &ly->w_ffn_gate.p0, &ly->w_ffn_gate.p1, &ly->w_ffn_gate.p2, &ly->w_ffn_gate.p3, &dg, &rg,
                                  &ly->w_ffn_up.p0,   &ly->w_ffn_up.p1,   &ly->w_ffn_up.p2,   &ly->w_ffn_up.p3,   &du, &ru,
                                  &eng->d_cur_q8, &eng->d_cur, &eng->d_mlp_act, &N, &K, &gg };
                    U_CHECK(hipModuleLaunchKernel(eng->fn_fast_ffn_gu, (N + 1) / 2, 1, 1, 64, 1, 1, 0, s, a, NULL));
                }
                launch_quant_q8(eng, s, eng->d_mlp_act, eng->d_mlp_q8, N);
            }
            launch_umat_gemv(eng, s, &ly->w_ffn_down, eng->d_mlp_q8, eng->d_mlp_act, eng->d_mlp_out, 0);
            if (ly->d_ffn_post_norm_1) {
                launch_rmsnorm(eng, s, eng->d_mlp_out, ly->d_ffn_post_norm_1, NULL, eng->d_mlp_out, NULL, emb, 1.0f);
            }

            launch_rmsnorm(eng, s, eng->d_attn_res, NULL, ly->d_router_inp_scale, eng->d_router_in, eng->d_router_q8, emb, 1.0f / sqrtf((float)emb));
            launch_umat_gemv(eng, s, &ly->w_router, eng->d_router_q8, eng->d_router_in, eng->d_router_logits, 0);
            {
                uint32_t ne = hp->n_expert, tk = hp->n_expert_used, sig = 0, nw = 1; float ws = 1.0f;
                void *a[] = { &eng->d_router_logits, &ly->d_router_bias, &eng->d_route_ids, &eng->d_route_wts, &ne, &tk, &sig, &nw, &ws };
                U_CHECK(hipModuleLaunchKernel(eng->fn_moe_topk, 1, 1, 1, 256, 1, 1, 0, s, a, NULL));
            }

            launch_rmsnorm(eng, s, eng->d_attn_res, ly->d_ffn_pre_norm_2, NULL, eng->d_cur, eng->d_cur_q8, emb, 1.0f);
            {
                uint32_t ffe = hp->n_ff_exp, dg = ly->w_gate_exps.dtype, rg = ly->w_gate_exps.repacked;
                uint32_t du = ly->w_up_exps.dtype, ru = ly->w_up_exps.repacked, mgu = ly->merged_gate_up, gg = ly->is_geglu;
                if (rg && dg == 12 && (mgu || (ru && du == 12))) {
                    void *a[] = { &ly->w_gate_exps.p0, &ly->w_gate_exps.p1, &ly->w_up_exps.p0, &ly->w_up_exps.p1,
                                  &mgu, &eng->d_route_ids, &eng->d_cur_q8, &eng->d_moe_act, &ffe, &emb, &gg };
                    U_CHECK(hipModuleLaunchKernel(eng->fn_pure_moe_gu_q4k, (ffe + 1) / 2, hp->n_expert_used, 1, 64, 1, 1, 0, s, a, NULL));
                } else {
                    void *a[] = { &ly->w_gate_exps.p0, &ly->w_gate_exps.p1, &ly->w_gate_exps.p2, &ly->w_gate_exps.p3, &dg, &rg,
                                  &ly->w_up_exps.p0,   &ly->w_up_exps.p1,   &ly->w_up_exps.p2,   &ly->w_up_exps.p3,   &du, &ru, &mgu,
                                  &eng->d_route_ids, &eng->d_cur_q8, &eng->d_cur, &eng->d_moe_act, &ffe, &emb, &gg };
                    U_CHECK(hipModuleLaunchKernel(eng->fn_fast_moe_gu, (ffe + 1) / 2, hp->n_expert_used, 1, 64, 1, 1, 0, s, a, NULL));
                }
                launch_quant_q8(eng, s, eng->d_moe_act, eng->d_moe_q8, hp->n_expert_used * ffe);
            }
            {
                uint32_t ffe = hp->n_ff_exp, dd = ly->w_down_exps.dtype, rd = ly->w_down_exps.repacked, tk = hp->n_expert_used;
                if (rd && dd == 14) {
                    void *a[] = { &ly->w_down_exps.p0, &ly->w_down_exps.p1, &ly->w_down_exps.p2, &ly->w_down_exps.p3,
                                  &ly->d_down_exps_scale, &eng->d_route_ids, &eng->d_route_wts, &eng->d_moe_q8, &eng->d_moe_parts, &emb, &ffe };
                    U_CHECK(hipModuleLaunchKernel(eng->fn_pure_moe_dn_q6k, (emb + 1) / 2, tk, 1, 64, 1, 1, 0, s, a, NULL));
                } else if (dd == 7) {
                    void *a[] = { &ly->w_down_exps.p0, &ly->d_down_exps_scale, &eng->d_route_ids, &eng->d_route_wts,
                                  &eng->d_moe_q8, &eng->d_moe_parts, &emb, &ffe };
                    U_CHECK(hipModuleLaunchKernel(eng->fn_pure_moe_dn_q51, (emb + 1) / 2, tk, 1, 64, 1, 1, 0, s, a, NULL));
                } else {
                    void *a[] = { &ly->w_down_exps.p0, &ly->w_down_exps.p1, &ly->w_down_exps.p2, &ly->w_down_exps.p3,
                                  &dd, &rd, &ly->d_down_exps_scale, &eng->d_route_ids, &eng->d_route_wts,
                                  &eng->d_moe_q8, &eng->d_moe_act, &eng->d_moe_parts, &emb, &ffe };
                    U_CHECK(hipModuleLaunchKernel(eng->fn_fast_moe_dn, (emb + 1) / 2, tk, 1, 64, 1, 1, 0, s, a, NULL));
                }
                void *r_a[] = { &eng->d_moe_parts, &eng->d_moe_out, &emb, &tk };
                U_CHECK(hipModuleLaunchKernel(eng->fn_reduce_moe, (emb + 255) / 256, 1, 1, 256, 1, 1, 0, s, r_a, NULL));
            }
            if (ly->d_ffn_post_norm_2) {
                launch_rmsnorm(eng, s, eng->d_moe_out, ly->d_ffn_post_norm_2, NULL, eng->d_moe_out, NULL, emb, 1.0f);
            }
            {
                float *null_s = NULL;
                void *a[] = { &eng->d_cur, &eng->d_mlp_out, &eng->d_moe_out, &null_s, &emb };
                U_CHECK(hipModuleLaunchKernel(eng->fn_add_scale, (emb + 255) / 256, 1, 1, 256, 1, 1, 0, s, a, NULL));
            }
            if (ly->d_ffn_post_norm) {
                launch_rmsnorm(eng, s, eng->d_cur, ly->d_ffn_post_norm, NULL, eng->d_cur, NULL, emb, 1.0f);
            }
            {
                void *a[] = { &eng->d_x, &eng->d_attn_res, &eng->d_cur, &ly->d_layer_out_scale, &emb };
                U_CHECK(hipModuleLaunchKernel(eng->fn_add_scale, (emb + 255) / 256, 1, 1, 256, 1, 1, 0, s, a, NULL));
            }
        } else if (ly->has_moe) {
            launch_rmsnorm(eng, s, eng->d_attn_res, ly->d_ffn_norm, NULL, eng->d_cur, eng->d_cur_q8, emb, 1.0f);
            launch_umat_gemv(eng, s, &ly->w_router, eng->d_cur_q8, eng->d_cur, eng->d_router_logits, 0);
            {
                uint32_t ne = hp->n_expert, tk = hp->n_expert_used, sig = (hp->expert_gating_func == 2) ? 1 : 0, nw = (uint32_t)hp->expert_weights_norm;
                float ws = hp->expert_weight_scale;
                void *a[] = { &eng->d_router_logits, &ly->d_router_bias, &eng->d_route_ids, &eng->d_route_wts, &ne, &tk, &sig, &nw, &ws };
                U_CHECK(hipModuleLaunchKernel(eng->fn_moe_topk, 1, 1, 1, 256, 1, 1, 0, s, a, NULL));
            }
            {
                uint32_t ffe = hp->n_ff_exp, dg = ly->w_gate_exps.dtype, rg = ly->w_gate_exps.repacked;
                uint32_t du = ly->w_up_exps.dtype, ru = ly->w_up_exps.repacked, mgu = ly->merged_gate_up, gg = ly->is_geglu;
                if (rg && dg == 12 && (mgu || (ru && du == 12))) {
                    void *a[] = { &ly->w_gate_exps.p0, &ly->w_gate_exps.p1, &ly->w_up_exps.p0, &ly->w_up_exps.p1,
                                  &mgu, &eng->d_route_ids, &eng->d_cur_q8, &eng->d_moe_act, &ffe, &emb, &gg };
                    U_CHECK(hipModuleLaunchKernel(eng->fn_pure_moe_gu_q4k, (ffe + 1) / 2, hp->n_expert_used, 1, 64, 1, 1, 0, s, a, NULL));
                } else {
                    void *a[] = { &ly->w_gate_exps.p0, &ly->w_gate_exps.p1, &ly->w_gate_exps.p2, &ly->w_gate_exps.p3, &dg, &rg,
                                  &ly->w_up_exps.p0,   &ly->w_up_exps.p1,   &ly->w_up_exps.p2,   &ly->w_up_exps.p3,   &du, &ru, &mgu,
                                  &eng->d_route_ids, &eng->d_cur_q8, &eng->d_cur, &eng->d_moe_act, &ffe, &emb, &gg };
                    U_CHECK(hipModuleLaunchKernel(eng->fn_fast_moe_gu, (ffe + 1) / 2, hp->n_expert_used, 1, 64, 1, 1, 0, s, a, NULL));
                }
                launch_quant_q8(eng, s, eng->d_moe_act, eng->d_moe_q8, hp->n_expert_used * ffe);
            }
            {
                uint32_t ffe = hp->n_ff_exp, dd = ly->w_down_exps.dtype, rd = ly->w_down_exps.repacked, tk = hp->n_expert_used;
                if (rd && dd == 14) {
                    void *a[] = { &ly->w_down_exps.p0, &ly->w_down_exps.p1, &ly->w_down_exps.p2, &ly->w_down_exps.p3,
                                  &ly->d_down_exps_scale, &eng->d_route_ids, &eng->d_route_wts, &eng->d_moe_q8, &eng->d_moe_parts, &emb, &ffe };
                    U_CHECK(hipModuleLaunchKernel(eng->fn_pure_moe_dn_q6k, (emb + 1) / 2, tk, 1, 64, 1, 1, 0, s, a, NULL));
                } else if (dd == 7) {
                    void *a[] = { &ly->w_down_exps.p0, &ly->d_down_exps_scale, &eng->d_route_ids, &eng->d_route_wts,
                                  &eng->d_moe_q8, &eng->d_moe_parts, &emb, &ffe };
                    U_CHECK(hipModuleLaunchKernel(eng->fn_pure_moe_dn_q51, (emb + 1) / 2, tk, 1, 64, 1, 1, 0, s, a, NULL));
                } else {
                    void *a[] = { &ly->w_down_exps.p0, &ly->w_down_exps.p1, &ly->w_down_exps.p2, &ly->w_down_exps.p3,
                                  &dd, &rd, &ly->d_down_exps_scale, &eng->d_route_ids, &eng->d_route_wts,
                                  &eng->d_moe_q8, &eng->d_moe_act, &eng->d_moe_parts, &emb, &ffe };
                    U_CHECK(hipModuleLaunchKernel(eng->fn_fast_moe_dn, (emb + 1) / 2, tk, 1, 64, 1, 1, 0, s, a, NULL));
                }
                void *r_a[] = { &eng->d_moe_parts, &eng->d_moe_out, &emb, &tk };
                U_CHECK(hipModuleLaunchKernel(eng->fn_reduce_moe, (emb + 255) / 256, 1, 1, 256, 1, 1, 0, s, r_a, NULL));
            }
            {
                void *a[] = { &eng->d_x, &eng->d_attn_res, &eng->d_moe_out, &ly->d_layer_out_scale, &emb };
                U_CHECK(hipModuleLaunchKernel(eng->fn_add_scale, (emb + 255) / 256, 1, 1, 256, 1, 1, 0, s, a, NULL));
            }
        } else {
            launch_rmsnorm(eng, s, eng->d_attn_res, ly->d_ffn_norm, NULL, eng->d_cur, eng->d_cur_q8, emb, 1.0f);
            {
                uint32_t N = ly->w_ffn_gate.n_rows, K = emb, dg = ly->w_ffn_gate.dtype, rg = ly->w_ffn_gate.repacked;
                uint32_t du = ly->w_ffn_up.dtype, ru = ly->w_ffn_up.repacked, gg = ly->is_geglu;
                if (rg && ru && dg == 8 && du == 8) {
                    void *a[] = { &ly->w_ffn_gate.p0, &ly->w_ffn_gate.p1, &ly->w_ffn_up.p0, &ly->w_ffn_up.p1,
                                  &eng->d_cur_q8, &eng->d_mlp_act, &N, &K, &gg };
                    U_CHECK(hipModuleLaunchKernel(eng->fn_pure_ffn_q8, (N + 1) / 2, 1, 1, 64, 1, 1, 0, s, a, NULL));
                } else {
                    void *a[] = { &ly->w_ffn_gate.p0, &ly->w_ffn_gate.p1, &ly->w_ffn_gate.p2, &ly->w_ffn_gate.p3, &dg, &rg,
                                  &ly->w_ffn_up.p0,   &ly->w_ffn_up.p1,   &ly->w_ffn_up.p2,   &ly->w_ffn_up.p3,   &du, &ru,
                                  &eng->d_cur_q8, &eng->d_cur, &eng->d_mlp_act, &N, &K, &gg };
                    U_CHECK(hipModuleLaunchKernel(eng->fn_fast_ffn_gu, (N + 1) / 2, 1, 1, 64, 1, 1, 0, s, a, NULL));
                }
                launch_quant_q8(eng, s, eng->d_mlp_act, eng->d_mlp_q8, N);
            }
            if (ly->d_ffn_post_norm) {
                launch_umat_gemv(eng, s, &ly->w_ffn_down, eng->d_mlp_q8, eng->d_mlp_act, eng->d_mlp_out, 0);
                launch_rmsnorm(eng, s, eng->d_mlp_out, ly->d_ffn_post_norm, NULL, eng->d_mlp_out, NULL, emb, 1.0f);
                void *a[] = { &eng->d_x, &eng->d_attn_res, &eng->d_mlp_out, &ly->d_layer_out_scale, &emb };
                U_CHECK(hipModuleLaunchKernel(eng->fn_add_scale, (emb + 255) / 256, 1, 1, 256, 1, 1, 0, s, a, NULL));
            } else {
                launch_umat_gemv_ex(eng, s, &ly->w_ffn_down, eng->d_mlp_q8, eng->d_mlp_act, eng->d_x,
                                    eng->d_attn_res, ly->d_layer_out_scale, 0);
            }
        }
    }

    if (with_lm_head) {
        uint32_t V = hp->n_vocab, wr0 = 0;
        int32_t *null_out = NULL;
        launch_rmsnorm(eng, s, eng->d_x, eng->d_output_norm, NULL, eng->d_cur, eng->d_cur_q8, emb, 1.0f);
        launch_umat_gemv(eng, s, &eng->w_output, eng->d_cur_q8, eng->d_cur, eng->d_logits, 0);
        if (hp->final_logit_softcap > 0.0f) {
            float sc = hp->final_logit_softcap;
            void *a[] = { &eng->d_logits, &V, &sc };
            U_CHECK(hipModuleLaunchKernel(eng->fn_softcap, (V + 255) / 256, 1, 1, 256, 1, 1, 0, s, a, NULL));
        }
        void *a1[] = { &eng->d_logits, &eng->d_part_val, &eng->d_part_idx, &V };
        U_CHECK(hipModuleLaunchKernel(eng->fn_argmax1, 256, 1, 1, 256, 1, 1, 0, s, a1, NULL));
        void *a2[] = { &eng->d_part_val, &eng->d_part_idx, &eng->d_dec_state, &null_out, &wr0 };
        U_CHECK(hipModuleLaunchKernel(eng->fn_argmax2, 1, 1, 1, 256, 1, 1, 0, s, a2, NULL));
    }
    return 0;
}

#define U_LOAD_CHECK(x) do { \
    hipError_t _le = (x); \
    if (_le != hipSuccess) { \
        fprintf(stderr, "HIP load error %d (%s) at %s:%d\n", _le, hipGetErrorString(_le), __FILE__, __LINE__); \
        free(st.buf); \
        strix_universal_free(eng); \
        return -1; \
    } \
} while (0)

int strix_universal_load(strix_universal_engine *eng, const char *gguf_path, uint32_t max_ctx,
                         const char *kernel_dir, int massive_mode, double vram_cap_gib) {
    memset(eng, 0, sizeof(*eng));
    eng->max_ctx = max_ctx ? max_ctx : 512;
    u_stage_t st = { NULL, 0 };

    strix_hw_telemetry hw0;
    strix_hw_probe(&hw0);
    strix_hw_print_banner(&hw0);
    if (strix_hw_check_thermal_safe(92.0f) != 0) return -1;

    double t0 = now_s();
    strix_massive_init(&eng->massive, massive_mode, vram_cap_gib, 12.0);
    if (strix_gguf_open_ex(&eng->gguf, gguf_path, massive_mode ? 1 : 0) != 0) return -1;
    eng->hp = eng->gguf.hp;
    strix_tokenizer_init(&eng->tok, &eng->gguf);

    const strix_hparams *hp = &eng->hp;
    if (hp->n_layer == 0 || hp->n_layer > STRIX_MAX_LAYERS || hp->n_embd == 0 || (hp->n_embd % 32) != 0 ||
        hp->n_head == 0 || hp->head_dim == 0 || hp->head_dim > 512 || hp->head_dim_swa > 512 ||
        hp->n_expert > 512 || (hp->n_expert > 0 && (hp->n_expert_used == 0 || hp->n_expert_used > hp->n_expert))) {
        fprintf(stderr, "[strix-metal] Invalid/unsupported hparams: layers=%u emb=%u head=%u hdim=%u/%u experts=%u(top%u)\n",
                hp->n_layer, hp->n_embd, hp->n_head, hp->head_dim, hp->head_dim_swa, hp->n_expert, hp->n_expert_used);
        strix_universal_free(eng);
        return -1;
    }

    eng->is_gemma4 = (strcmp(hp->arch, "gemma4") == 0);
    eng->emb_scale = eng->is_gemma4 ? sqrtf((float)hp->n_embd) : 1.0f;
    uint32_t use_neox_rope = is_arch_normal_rope(hp->arch) ? 0u : 1u;

    printf("[strix-metal] Universal GGUF: arch=%s layers=%u emb=%u heads=%u kv=%u hdim=%u experts=%u(top%u) vocab=%u shared_kv=%u massive=%d\n",
           hp->arch, hp->n_layer, hp->n_embd, hp->n_head, hp->n_head_kv, hp->head_dim,
           hp->n_expert, hp->n_expert_used, hp->n_vocab, hp->shared_kv_layers, massive_mode);

    char p_uni[512], p_base[512];
    snprintf(p_uni,  sizeof(p_uni),  "%s/strix_gqa_moe.hsaco", kernel_dir);
    snprintf(p_base, sizeof(p_base), "%s/strix_kernels.hsaco", kernel_dir);
    U_LOAD_CHECK(hipModuleLoad(&eng->mod_uni,  p_uni));
    U_LOAD_CHECK(hipModuleLoad(&eng->mod_base, p_base));
    U_LOAD_CHECK(hipStreamCreate(&eng->stream));

    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_embed,          eng->mod_uni,  "strix_universal_embed"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_fast_gemv,      eng->mod_uni,  "strix_fast_umat_gemv"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_f32_gemv,       eng->mod_uni,  "strix_pure_f32_gemv"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_q8_splitk,      eng->mod_uni,  "strix_pure_q8_splitk"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_q4k_splitk,     eng->mod_uni,  "strix_pure_q4k_splitk"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_q6k_splitk,     eng->mod_uni,  "strix_pure_q6k_splitk"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_reduce_splits,  eng->mod_uni,  "strix_reduce_splits_add"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_fast_ffn_gu,    eng->mod_uni,  "strix_fast_ffn_gate_up"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_pure_ffn_q8,    eng->mod_uni,  "strix_pure_ffn_gu_q8_0"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_pure_moe_gu_q4k,eng->mod_uni,  "strix_pure_moe_gu_q4_k"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_pure_moe_dn_q6k,eng->mod_uni,  "strix_pure_moe_dn_q6_k"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_pure_moe_dn_q51,eng->mod_uni,  "strix_pure_moe_dn_q5_1"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_rmsnorm,        eng->mod_uni,  "strix_universal_rmsnorm"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_quant_x,        eng->mod_base, "strix_quantize_x_q8"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_q8_b64,         eng->mod_base, "strix_gemv_q8_0_b64"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_q4k_b128,       eng->mod_base, "strix_gemv_q4_k"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_q6k_b64,        eng->mod_base, "strix_gemv_q6_k_b64"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_qkv_prep,       eng->mod_uni,  "strix_gqa_qkv_prep_and_cache"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_gqa_flash,      eng->mod_uni,  "strix_gqa_flash_decode"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_gqa_flash_s4,   eng->mod_uni,  "strix_gqa_flash_split4"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_gqa_flash_red,  eng->mod_uni,  "strix_gqa_flash_reduce_q8"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_moe_topk,       eng->mod_uni,  "strix_universal_moe_topk"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_fast_moe_gu,    eng->mod_uni,  "strix_fast_moe_gate_up"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_fast_moe_dn,    eng->mod_uni,  "strix_fast_moe_down_split"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_reduce_moe,     eng->mod_uni,  "strix_reduce_moe_parts"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_add_scale,      eng->mod_uni,  "strix_vec_add_scale"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_softcap,        eng->mod_uni,  "strix_logit_softcap"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_argmax1,        eng->mod_base, "strix_argmax_stage1"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_argmax2,        eng->mod_base, "strix_argmax_stage2_step"));

    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_embed_batch,     eng->mod_uni, "strix_uni_embed_batch"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_act_mul_q8,      eng->mod_uni, "strix_act_mul_q8"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_gemm_q8_tm16,    eng->mod_uni, "strix_uni_gemm_q8_tm16"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_gemm_q4k_tm16,   eng->mod_uni, "strix_uni_gemm_q4k_tm16"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_gemm_q6k_tm16,   eng->mod_uni, "strix_uni_gemm_q6k_tm16"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_gemm_q51_tm16,   eng->mod_uni, "strix_uni_gemm_q51_tm16"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_gemm_raw_batch,  eng->mod_uni, "strix_uni_gemm_raw_batch"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_qkv_prep_batch,  eng->mod_uni, "strix_gqa_qkv_prep_batch"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_gqa_flash_batch, eng->mod_uni, "strix_gqa_causal_flash_batch_q8"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_moe_topk_batch,  eng->mod_uni, "strix_uni_moe_topk_batch"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_moe_build_tiles, eng->mod_uni, "strix_uni_moe_build_tiles"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_moe_grp_gu,      eng->mod_uni, "strix_uni_moe_grouped_gu"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_moe_grp_dn,      eng->mod_uni, "strix_uni_moe_grouped_dn"));
    U_LOAD_CHECK(hipModuleGetFunction(&eng->fn_moe_red_batch,   eng->mod_uni, "strix_uni_moe_reduce_batch"));

    const strix_gguf_tensor *temb = strix_gguf_find(&eng->gguf, "token_embd.weight");
    if (!temb || !is_supported_dtype(temb->type)) {
        fprintf(stderr, "[strix-metal] Missing or unsupported token_embd.weight dtype\n");
        strix_universal_free(eng);
        return -1;
    }
    eng->emb_dtype = temb->type;
    if (strix_massive_upload_raw(&eng->massive, eng->gguf.fd, eng->gguf.data_offset + temb->offset,
                                 temb->nbytes, 0, &eng->d_raw_emb, &eng->emb_in_host) != 0) {
        strix_universal_free(eng);
        return -1;
    }

    if (load_f32_opt(eng, "output_norm.weight", &eng->d_output_norm) <= 0) { strix_universal_free(eng); return -1; }
    int has_out = load_umat_opt(eng, &st, "output.weight", &eng->w_output, 0);
    if (has_out < 0) { free(st.buf); strix_universal_free(eng); return -1; }
    if (has_out == 0) {
        if (load_umat_opt(eng, &st, "token_embd.weight", &eng->w_output, 0) <= 0) { free(st.buf); strix_universal_free(eng); return -1; }
    }

    if (load_f32_opt(eng, "rope_freqs.weight", &eng->d_global_rope_freqs) < 0) { free(st.buf); strix_universal_free(eng); return -1; }

    eng->layers = (strix_ulayer *)calloc(hp->n_layer, sizeof(strix_ulayer));
    if (!eng->layers) { free(st.buf); strix_universal_free(eng); return -1; }
    uint32_t max_q_dim = 0, max_kv_dim = 0, max_ff = hp->n_ff;
    uint32_t n_kv_from_start = (hp->shared_kv_layers > 0 && hp->shared_kv_layers < hp->n_layer)
                             ? (hp->n_layer - hp->shared_kv_layers) : hp->n_layer;

    char tn[160];
    for (uint32_t l = 0; l < hp->n_layer; l++) {
        strix_ulayer *ly = &eng->layers[l];
        int is_swa = (hp->has_swa_pattern && hp->swa_pattern[l]) ? 1 : 0;

        ly->n_head    = hp->n_head;
        ly->n_kv_head = hp->has_head_kv_arr ? hp->n_head_kv_arr[l] : hp->n_head_kv;
        ly->head_dim  = (is_swa && hp->head_dim_swa > 0) ? hp->head_dim_swa : hp->head_dim;
        ly->rope_dim  = (is_swa && hp->rope_dim_swa > 0) ? hp->rope_dim_swa : hp->rope_dim;
        ly->rope_base = (is_swa && hp->rope_base_swa > 0.0f) ? hp->rope_base_swa : hp->rope_base;
        ly->is_neox_rope = use_neox_rope;
        ly->swa_window = is_swa ? hp->swa_window : 0;
        ly->attn_scale = eng->is_gemma4 ? 1.0f : (1.0f / sqrtf((float)ly->head_dim));
        ly->norm_v_unweighted = eng->is_gemma4 ? 1 : 0;
        ly->is_geglu = eng->is_gemma4 ? 1 : 0;
        ly->owns_kv_cache = (l < n_kv_from_start) ? 1 : 0;
        int kv_src_l = -1;
        if (!ly->owns_kv_cache) {
            for (int sl = (int)n_kv_from_start - 1; sl >= 0; sl--) {
                int sl_swa = (hp->has_swa_pattern && hp->swa_pattern[sl]) ? 1 : 0;
                if (sl_swa == is_swa) { kv_src_l = sl; break; }
            }
            if (kv_src_l < 0 && n_kv_from_start > 0) kv_src_l = (int)n_kv_from_start - 1;
            if (kv_src_l >= 0 && ly->n_kv_head == 0) ly->n_kv_head = eng->layers[kv_src_l].n_kv_head;
        }

        if (ly->n_kv_head == 0 || (ly->n_head % ly->n_kv_head) != 0 || ly->head_dim == 0 || ly->head_dim > 512 || (ly->head_dim % 32) != 0) {
            fprintf(stderr, "[strix-metal] Invalid layer %u dims: head=%u kv=%u hdim=%u\n", l, ly->n_head, ly->n_kv_head, ly->head_dim);
            free(st.buf); strix_universal_free(eng); return -1;
        }

        if (ly->n_head * ly->head_dim > max_q_dim) max_q_dim = ly->n_head * ly->head_dim;
        if (ly->n_kv_head * ly->head_dim > max_kv_dim) max_kv_dim = ly->n_kv_head * ly->head_dim;

        snprintf(tn, sizeof(tn), "blk.%u.attn_norm.weight", l);
        if (load_f32_opt(eng, tn, &ly->d_attn_norm) <= 0) { free(st.buf); strix_universal_free(eng); return -1; }
        snprintf(tn, sizeof(tn), "blk.%u.attn_q_norm.weight", l);
        if (load_f32_opt(eng, tn, &ly->d_q_norm) < 0) { free(st.buf); strix_universal_free(eng); return -1; }
        snprintf(tn, sizeof(tn), "blk.%u.attn_k_norm.weight", l);
        if (load_f32_opt(eng, tn, &ly->d_k_norm) < 0) { free(st.buf); strix_universal_free(eng); return -1; }
        snprintf(tn, sizeof(tn), "blk.%u.post_attention_norm.weight", l);
        if (load_f32_opt(eng, tn, &ly->d_attn_post_norm) < 0) { free(st.buf); strix_universal_free(eng); return -1; }
        snprintf(tn, sizeof(tn), "blk.%u.layer_output_scale.weight", l);
        if (load_f32_opt(eng, tn, &ly->d_layer_out_scale) < 0) { free(st.buf); strix_universal_free(eng); return -1; }
        snprintf(tn, sizeof(tn), "blk.%u.rope_freqs.weight", l);
        if (load_f32_opt(eng, tn, &ly->d_rope_freqs) < 0) { free(st.buf); strix_universal_free(eng); return -1; }
        if (!ly->d_rope_freqs && (!eng->is_gemma4 || !is_swa)) ly->d_rope_freqs = eng->d_global_rope_freqs;

        snprintf(tn, sizeof(tn), "blk.%u.attn_q.weight", l);
        if (load_umat_opt(eng, &st, tn, &ly->w_q, 0) <= 0) { free(st.buf); strix_universal_free(eng); return -1; }
        if (ly->owns_kv_cache) {
            snprintf(tn, sizeof(tn), "blk.%u.attn_k.weight", l);
            if (load_umat_opt(eng, &st, tn, &ly->w_k, 0) <= 0) { free(st.buf); strix_universal_free(eng); return -1; }
            snprintf(tn, sizeof(tn), "blk.%u.attn_v.weight", l);
            ly->has_w_v = load_umat_opt(eng, &st, tn, &ly->w_v, 0);
            if (ly->has_w_v < 0) { free(st.buf); strix_universal_free(eng); return -1; }
        }
        snprintf(tn, sizeof(tn), "blk.%u.attn_output.weight", l);
        if (load_umat_opt(eng, &st, tn, &ly->w_o, 0) <= 0) { free(st.buf); strix_universal_free(eng); return -1; }

        snprintf(tn, sizeof(tn), "blk.%u.ffn_norm.weight", l);
        if (load_f32_opt(eng, tn, &ly->d_ffn_norm) <= 0) { free(st.buf); strix_universal_free(eng); return -1; }

        snprintf(tn, sizeof(tn), "blk.%u.ffn_gate.weight", l);
        int hg = load_umat_opt(eng, &st, tn, &ly->w_ffn_gate, 0);
        if (hg < 0) { free(st.buf); strix_universal_free(eng); return -1; }
        if (hg > 0) {
            ly->has_dense_ffn = 1;
            snprintf(tn, sizeof(tn), "blk.%u.ffn_up.weight", l);
            if (load_umat_opt(eng, &st, tn, &ly->w_ffn_up, 0) <= 0) { free(st.buf); strix_universal_free(eng); return -1; }
            snprintf(tn, sizeof(tn), "blk.%u.ffn_down.weight", l);
            if (load_umat_opt(eng, &st, tn, &ly->w_ffn_down, 0) <= 0) { free(st.buf); strix_universal_free(eng); return -1; }
            if (ly->w_ffn_gate.n_rows > max_ff) max_ff = ly->w_ffn_gate.n_rows;
            snprintf(tn, sizeof(tn), "blk.%u.post_ffw_norm_1.weight", l);
            if (load_f32_opt(eng, tn, &ly->d_ffn_post_norm_1) < 0) { free(st.buf); strix_universal_free(eng); return -1; }
        }

        snprintf(tn, sizeof(tn), "blk.%u.ffn_gate_inp.weight", l);
        int hr = load_umat_opt(eng, &st, tn, &ly->w_router, 0);
        if (hr < 0) { free(st.buf); strix_universal_free(eng); return -1; }
        if (hr > 0) {
            ly->has_moe = 1;
            snprintf(tn, sizeof(tn), "blk.%u.ffn_gate_inp.scale", l);
            if (load_f32_opt(eng, tn, &ly->d_router_inp_scale) < 0) { free(st.buf); strix_universal_free(eng); return -1; }
            snprintf(tn, sizeof(tn), "blk.%u.exp_probs_b.bias", l);
            if (load_f32_opt(eng, tn, &ly->d_router_bias) < 0) { free(st.buf); strix_universal_free(eng); return -1; }
            snprintf(tn, sizeof(tn), "blk.%u.ffn_down_exps.scale", l);
            if (load_f32_opt(eng, tn, &ly->d_down_exps_scale) < 0) { free(st.buf); strix_universal_free(eng); return -1; }
            snprintf(tn, sizeof(tn), "blk.%u.pre_ffw_norm_2.weight", l);
            if (load_f32_opt(eng, tn, &ly->d_ffn_pre_norm_2) < 0) { free(st.buf); strix_universal_free(eng); return -1; }
            snprintf(tn, sizeof(tn), "blk.%u.post_ffw_norm_2.weight", l);
            if (load_f32_opt(eng, tn, &ly->d_ffn_post_norm_2) < 0) { free(st.buf); strix_universal_free(eng); return -1; }

            snprintf(tn, sizeof(tn), "blk.%u.ffn_gate_up_exps.weight", l);
            int hgu = load_umat_opt(eng, &st, tn, &ly->w_gate_exps, 1);
            if (hgu < 0) { free(st.buf); strix_universal_free(eng); return -1; }
            if (hgu > 0) {
                ly->merged_gate_up = 1;
            } else {
                snprintf(tn, sizeof(tn), "blk.%u.ffn_gate_exps.weight", l);
                if (load_umat_opt(eng, &st, tn, &ly->w_gate_exps, 1) <= 0) { free(st.buf); strix_universal_free(eng); return -1; }
                snprintf(tn, sizeof(tn), "blk.%u.ffn_up_exps.weight", l);
                if (load_umat_opt(eng, &st, tn, &ly->w_up_exps, 1) <= 0) { free(st.buf); strix_universal_free(eng); return -1; }
            }
            snprintf(tn, sizeof(tn), "blk.%u.ffn_down_exps.weight", l);
            if (load_umat_opt(eng, &st, tn, &ly->w_down_exps, 1) <= 0) { free(st.buf); strix_universal_free(eng); return -1; }
        }
        snprintf(tn, sizeof(tn), "blk.%u.post_ffw_norm.weight", l);
        if (load_f32_opt(eng, tn, &ly->d_ffn_post_norm) < 0) { free(st.buf); strix_universal_free(eng); return -1; }

        if (ly->owns_kv_cache) {
            size_t kv_bytes = (size_t)eng->max_ctx * ly->n_kv_head * ly->head_dim * sizeof(uint16_t);
            U_LOAD_CHECK(hipMalloc((void **)&ly->d_k_cache, kv_bytes));
            U_LOAD_CHECK(hipMalloc((void **)&ly->d_v_cache, kv_bytes));
        } else {
            if (kv_src_l < 0) { free(st.buf); strix_universal_free(eng); return -1; }
            ly->d_k_cache = eng->layers[kv_src_l].d_k_cache;
            ly->d_v_cache = eng->layers[kv_src_l].d_v_cache;
        }
    }
    free(st.buf);
    st.buf = NULL;

    uint32_t emb = hp->n_embd;
    uint32_t topk = hp->n_expert_used ? hp->n_expert_used : 1;
    uint32_t ff_exp = hp->n_ff_exp ? hp->n_ff_exp : 32;
    uint32_t n_exp  = hp->n_expert ? hp->n_expert : 1;
    uint32_t mlp_sz = max_ff ? max_ff : 32;
    uint32_t kv_sz  = max_kv_dim ? max_kv_dim : 32;
    uint32_t pfB    = 64;
    eng->pf_max_batch = pfB;

    U_LOAD_CHECK(hipMalloc((void **)&eng->d_dec_state,     sizeof(strix_decode_state)));
    U_LOAD_CHECK(hipMemset(eng->d_dec_state, 0, sizeof(strix_decode_state)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_x,             emb * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_cur,           emb * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_cur_q8,        (emb / 32) * sizeof(strix_q8_block)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_q,             max_q_dim * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_k,             kv_sz * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_v,             kv_sz * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_attn_out,      max_q_dim * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_attn_q8,       (max_q_dim / 32) * sizeof(strix_q8_block)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_proj_out,      emb * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_attn_res,      emb * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_mlp_act,       mlp_sz * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_mlp_q8,        (mlp_sz / 32) * sizeof(strix_q8_block)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_mlp_out,       emb * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_router_in,     emb * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_router_q8,     (emb / 32) * sizeof(strix_q8_block)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_router_logits, n_exp * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_route_ids,     topk * sizeof(int32_t)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_route_wts,     topk * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_moe_act,       (size_t)topk * ff_exp * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_moe_q8,        ((size_t)topk * ff_exp / 32) * sizeof(strix_q8_block)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_moe_parts,     (size_t)topk * emb * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_moe_out,       emb * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_logits,        hp->n_vocab * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_part_val,      256 * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_part_idx,      256 * sizeof(int32_t)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_splitk_part,   4 * 8192 * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_flash_part_o,  4 * (size_t)max_q_dim * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_flash_part_ml, 8 * (size_t)hp->n_head * sizeof(float)));

    // Batched prefill scratch (~23 MiB total, freed 100% in strix_universal_free)
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_tokens,        pfB * sizeof(int32_t)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_x,             (size_t)pfB * emb * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_cur,           (size_t)pfB * emb * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_cur_q8,        (size_t)pfB * (emb / 32) * sizeof(strix_q8_block)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_q,             (size_t)pfB * max_q_dim * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_k,             (size_t)pfB * kv_sz * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_v,             (size_t)pfB * kv_sz * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_attn_out,      (size_t)pfB * max_q_dim * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_attn_q8,       (size_t)pfB * (max_q_dim / 32) * sizeof(strix_q8_block)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_proj_out,      (size_t)pfB * emb * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_attn_res,      (size_t)pfB * emb * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_gate,          (size_t)pfB * mlp_sz * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_up,            (size_t)pfB * mlp_sz * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_mlp_act,       (size_t)pfB * mlp_sz * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_mlp_q8,        (size_t)pfB * (mlp_sz / 32) * sizeof(strix_q8_block)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_mlp_out,       (size_t)pfB * emb * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_router_logits, (size_t)pfB * n_exp * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_route_ids,     (size_t)pfB * topk * sizeof(int32_t)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_route_wts,     (size_t)pfB * topk * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_tiles,         (size_t)pfB * topk * 200));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_ntiles,        sizeof(uint32_t)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_moe_act,       (size_t)pfB * topk * ff_exp * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_moe_q8,        ((size_t)pfB * topk * ff_exp / 32) * sizeof(strix_q8_block)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_moe_parts,     (size_t)pfB * topk * emb * sizeof(float)));
    U_LOAD_CHECK(hipMalloc((void **)&eng->d_pf_moe_out,       (size_t)pfB * emb * sizeof(float)));

    // Capture hipGraphs for zero-CPU-overhead universal execution!
    U_LOAD_CHECK(hipStreamBeginCapture(eng->stream, hipStreamCaptureModeGlobal));
    if (enqueue_universal_forward(eng, eng->stream, 1) != 0) { strix_universal_free(eng); return -1; }
    U_LOAD_CHECK(hipStreamEndCapture(eng->stream, &eng->decode_graph));
    U_LOAD_CHECK(hipGraphInstantiate(&eng->decode_graph_exec, eng->decode_graph, NULL, NULL, 0));

    U_LOAD_CHECK(hipStreamBeginCapture(eng->stream, hipStreamCaptureModeGlobal));
    if (enqueue_universal_forward(eng, eng->stream, 0) != 0) { strix_universal_free(eng); return -1; }
    U_LOAD_CHECK(hipStreamEndCapture(eng->stream, &eng->kv_graph));
    U_LOAD_CHECK(hipGraphInstantiate(&eng->kv_graph_exec, eng->kv_graph, NULL, NULL, 0));
    eng->graphs_ready = 1;

    printf("[strix-metal] Loaded %s in %.2f s (hipGraph ready!) | VRAM=%.2f GiB | Host-spill=%.2f GiB (%u tensors)\n",
           hp->arch, now_s() - t0,
           eng->massive.vram_alloc_bytes / (1024.0*1024.0*1024.0),
           eng->massive.host_alloc_bytes / (1024.0*1024.0*1024.0),
           eng->massive.spilled_tensors);
    return 0;
}

static void launch_umat_gemm(strix_universal_engine *eng, hipStream_t s, const strix_umat *m,
                             const strix_q8_block *xq_batch, const float *xf32_batch, float *y_batch,
                             uint32_t B, uint32_t accum) {
    uint32_t N = m->n_rows, K = m->n_cols, dt = m->dtype, rep = m->repacked;
    uint32_t b_tiles = (B + 15) / 16;
    if (rep && dt == 8) {
        void *a[] = { (void *)&m->p0, (void *)&m->p1, &xq_batch, &y_batch, &B, &N, &K, &accum };
        hipModuleLaunchKernel(eng->fn_gemm_q8_tm16, (N + 1) / 2, b_tiles, 1, 64, 1, 1, 0, s, a, NULL);
    } else if (rep && dt == 12) {
        void *a[] = { (void *)&m->p0, (void *)&m->p1, &xq_batch, &y_batch, &B, &N, &K, &accum };
        hipModuleLaunchKernel(eng->fn_gemm_q4k_tm16, (N + 1) / 2, b_tiles, 1, 64, 1, 1, 0, s, a, NULL);
    } else if (rep && dt == 14) {
        void *a[] = { (void *)&m->p0, (void *)&m->p1, (void *)&m->p2, (void *)&m->p3, &xq_batch, &y_batch, &B, &N, &K, &accum };
        hipModuleLaunchKernel(eng->fn_gemm_q6k_tm16, (N + 1) / 2, b_tiles, 1, 64, 1, 1, 0, s, a, NULL);
    } else if (dt == 7) {
        void *a[] = { (void *)&m->p0, &xq_batch, &y_batch, &B, &N, &K, &accum };
        hipModuleLaunchKernel(eng->fn_gemm_q51_tm16, (N + 1) / 2, b_tiles, 1, 64, 1, 1, 0, s, a, NULL);
    } else {
        void *a[] = { (void *)&m->p0, &dt, &xf32_batch, &y_batch, &B, &N, &K, &accum };
        hipModuleLaunchKernel(eng->fn_gemm_raw_batch, (N + 1) / 2, B, 1, 64, 1, 1, 0, s, a, NULL);
    }
}

static void launch_add_scale_batch(strix_universal_engine *eng, hipStream_t s, float *dst,
                                   const float *a, const float *b, const float *scale_ptr, uint32_t total_n) {
    uint32_t grid = (total_n + 255) / 256;
    if (grid > 1024) grid = 1024;
    void *args[] = { &dst, &a, &b, &scale_ptr, &total_n };
    hipModuleLaunchKernel(eng->fn_add_scale, grid, 1, 1, 256, 1, 1, 0, s, args, NULL);
}

static int launch_grouped_moe_batch(strix_universal_engine *eng, hipStream_t s, strix_ulayer *ly, uint32_t B) {
    const strix_hparams *hp = &eng->hp;
    uint32_t emb = hp->n_embd, ffe = hp->n_ff_exp, ne = hp->n_expert, tk = hp->n_expert_used;
    uint32_t max_tiles = B * tk;
    uint32_t b2 = ne + (B * tk) / 16;
    if (b2 < max_tiles) max_tiles = b2;

    void *bt[] = { &eng->d_pf_route_ids, &eng->d_pf_route_wts, &ly->d_down_exps_scale,
                   &B, &ne, &tk, &eng->d_pf_tiles, &eng->d_pf_ntiles };
    U_CHECK(hipModuleLaunchKernel(eng->fn_moe_build_tiles, 1, 1, 1, 512, 1, 1, 0, s, bt, NULL));

    uint32_t dg = ly->w_gate_exps.dtype, rg = ly->w_gate_exps.repacked;
    uint32_t du = ly->w_up_exps.dtype,   ru = ly->w_up_exps.repacked;
    uint32_t mgu = ly->merged_gate_up,   gg = ly->is_geglu;
    void *gu[] = {
        &ly->w_gate_exps.p0, &ly->w_gate_exps.p1, &ly->w_gate_exps.p2, &ly->w_gate_exps.p3, &dg, &rg,
        &ly->w_up_exps.p0,   &ly->w_up_exps.p1,   &ly->w_up_exps.p2,   &ly->w_up_exps.p3,   &du, &ru, &mgu,
        &eng->d_pf_tiles, &eng->d_pf_ntiles, &eng->d_pf_cur_q8, &eng->d_pf_cur, &eng->d_pf_moe_act,
        &ffe, &emb, &gg
    };
    U_CHECK(hipModuleLaunchKernel(eng->fn_moe_grp_gu, (ffe + 1) / 2, max_tiles, 1, 64, 1, 1, 0, s, gu, NULL));

    launch_quant_q8(eng, s, eng->d_pf_moe_act, eng->d_pf_moe_q8, B * tk * ffe);

    uint32_t dd = ly->w_down_exps.dtype, rd = ly->w_down_exps.repacked;
    void *dn[] = {
        &ly->w_down_exps.p0, &ly->w_down_exps.p1, &ly->w_down_exps.p2, &ly->w_down_exps.p3, &dd, &rd,
        &eng->d_pf_tiles, &eng->d_pf_ntiles, &eng->d_pf_moe_q8, &eng->d_pf_moe_act, &eng->d_pf_moe_parts,
        &emb, &ffe
    };
    U_CHECK(hipModuleLaunchKernel(eng->fn_moe_grp_dn, (emb + 1) / 2, max_tiles, 1, 64, 1, 1, 0, s, dn, NULL));

    void *ra[] = { &eng->d_pf_moe_parts, &eng->d_pf_moe_out, &emb, &tk };
    U_CHECK(hipModuleLaunchKernel(eng->fn_moe_red_batch, (emb + 255) / 256, B, 1, 256, 1, 1, 0, s, ra, NULL));
    return 0;
}

static int run_prefill_chunk(strix_universal_engine *eng, const int32_t *tokens, uint32_t B, uint32_t start_pos, int is_last_chunk) {
    const strix_hparams *hp = &eng->hp;
    hipStream_t s = eng->stream;
    uint32_t emb = hp->n_embd, max_ctx = eng->max_ctx;
    float eps = hp->rms_eps;

    U_CHECK(hipMemcpyAsync(eng->d_pf_tokens, tokens, B * sizeof(int32_t), hipMemcpyHostToDevice, s));
    {
        void *a[] = { &eng->d_raw_emb, &eng->emb_dtype, &eng->d_pf_tokens, &eng->d_pf_x, &emb, &eng->emb_scale };
        U_CHECK(hipModuleLaunchKernel(eng->fn_embed_batch, B, 1, 1, 256, 1, 1, 0, s, a, NULL));
    }

    for (uint32_t l = 0; l < hp->n_layer; l++) {
        strix_ulayer *ly = &eng->layers[l];
        launch_rmsnorm_batch(eng, s, B, eng->d_pf_x, ly->d_attn_norm, NULL, eng->d_pf_cur, eng->d_pf_cur_q8, emb, 1.0f);

        launch_umat_gemm(eng, s, &ly->w_q, eng->d_pf_cur_q8, eng->d_pf_cur, eng->d_pf_q, B, 0);
        float *v_ptr = eng->d_pf_k;
        uint32_t prep_blocks = ly->n_head;
        if (ly->owns_kv_cache) {
            launch_umat_gemm(eng, s, &ly->w_k, eng->d_pf_cur_q8, eng->d_pf_cur, eng->d_pf_k, B, 0);
            if (ly->has_w_v) {
                launch_umat_gemm(eng, s, &ly->w_v, eng->d_pf_cur_q8, eng->d_pf_cur, eng->d_pf_v, B, 0);
                v_ptr = eng->d_pf_v;
            }
            prep_blocks = ly->n_head + ly->n_kv_head;
        }
        {
            uint32_t nv = ly->norm_v_unweighted;
            void *a[] = {
                &eng->d_pf_q, &eng->d_pf_k, &v_ptr, &ly->d_q_norm, &ly->d_k_norm, &ly->d_rope_freqs,
                &ly->d_k_cache, &ly->d_v_cache, &start_pos, &max_ctx, &ly->n_head, &ly->n_kv_head,
                &ly->head_dim, &ly->rope_dim, &ly->is_neox_rope, &nv, &ly->rope_base, &eps
            };
            U_CHECK(hipModuleLaunchKernel(eng->fn_qkv_prep_batch, prep_blocks, B, 1, 256, 1, 1, 0, s, a, NULL));
        }
        {
            void *a[] = {
                &eng->d_pf_q, &ly->d_k_cache, &ly->d_v_cache, &eng->d_pf_attn_out, &eng->d_pf_attn_q8,
                &start_pos, &max_ctx, &ly->n_head, &ly->n_kv_head, &ly->head_dim, &ly->swa_window, &ly->attn_scale
            };
            U_CHECK(hipModuleLaunchKernel(eng->fn_gqa_flash_batch, ly->n_head, B, 1, 128, 1, 1, 0, s, a, NULL));
        }

        launch_umat_gemm(eng, s, &ly->w_o, eng->d_pf_attn_q8, eng->d_pf_attn_out, eng->d_pf_proj_out, B, 0);
        if (ly->d_attn_post_norm) {
            launch_rmsnorm_batch(eng, s, B, eng->d_pf_proj_out, ly->d_attn_post_norm, NULL, eng->d_pf_proj_out, NULL, emb, 1.0f);
        }
        launch_add_scale_batch(eng, s, eng->d_pf_attn_res, eng->d_pf_x, eng->d_pf_proj_out, NULL, B * emb);

        if (ly->has_moe && ly->has_dense_ffn) {
            launch_rmsnorm_batch(eng, s, B, eng->d_pf_attn_res, ly->d_ffn_norm, NULL, eng->d_pf_cur, eng->d_pf_cur_q8, emb, 1.0f);
            uint32_t N_ff = ly->w_ffn_gate.n_rows, gg = ly->is_geglu, nblk = (B * N_ff) >> 5;
            launch_umat_gemm(eng, s, &ly->w_ffn_gate, eng->d_pf_cur_q8, eng->d_pf_cur, eng->d_pf_gate, B, 0);
            launch_umat_gemm(eng, s, &ly->w_ffn_up,   eng->d_pf_cur_q8, eng->d_pf_cur, eng->d_pf_up,   B, 0);
            void *am[] = { &eng->d_pf_gate, &eng->d_pf_up, &eng->d_pf_mlp_act, &eng->d_pf_mlp_q8, &nblk, &gg };
            U_CHECK(hipModuleLaunchKernel(eng->fn_act_mul_q8, nblk, 1, 1, 32, 1, 1, 0, s, am, NULL));
            launch_umat_gemm(eng, s, &ly->w_ffn_down, eng->d_pf_mlp_q8, eng->d_pf_mlp_act, eng->d_pf_mlp_out, B, 0);
            if (ly->d_ffn_post_norm_1) {
                launch_rmsnorm_batch(eng, s, B, eng->d_pf_mlp_out, ly->d_ffn_post_norm_1, NULL, eng->d_pf_mlp_out, NULL, emb, 1.0f);
            }

            launch_rmsnorm_batch(eng, s, B, eng->d_pf_attn_res, NULL, ly->d_router_inp_scale, eng->d_pf_cur, eng->d_pf_cur_q8, emb, 1.0f / sqrtf((float)emb));
            launch_umat_gemm(eng, s, &ly->w_router, eng->d_pf_cur_q8, eng->d_pf_cur, eng->d_pf_router_logits, B, 0);
            {
                uint32_t ne = hp->n_expert, tk = hp->n_expert_used, sig = 0, nw = 1; float ws = 1.0f;
                void *a[] = { &eng->d_pf_router_logits, &ly->d_router_bias, &eng->d_pf_route_ids, &eng->d_pf_route_wts, &ne, &tk, &sig, &nw, &ws };
                U_CHECK(hipModuleLaunchKernel(eng->fn_moe_topk_batch, B, 1, 1, 256, 1, 1, 0, s, a, NULL));
            }
            launch_rmsnorm_batch(eng, s, B, eng->d_pf_attn_res, ly->d_ffn_pre_norm_2, NULL, eng->d_pf_cur, eng->d_pf_cur_q8, emb, 1.0f);
            if (launch_grouped_moe_batch(eng, s, ly, B) != 0) return -1;
            if (ly->d_ffn_post_norm_2) {
                launch_rmsnorm_batch(eng, s, B, eng->d_pf_moe_out, ly->d_ffn_post_norm_2, NULL, eng->d_pf_moe_out, NULL, emb, 1.0f);
            }
            launch_add_scale_batch(eng, s, eng->d_pf_cur, eng->d_pf_mlp_out, eng->d_pf_moe_out, NULL, B * emb);
            if (ly->d_ffn_post_norm) {
                launch_rmsnorm_batch(eng, s, B, eng->d_pf_cur, ly->d_ffn_post_norm, NULL, eng->d_pf_cur, NULL, emb, 1.0f);
            }
            launch_add_scale_batch(eng, s, eng->d_pf_x, eng->d_pf_attn_res, eng->d_pf_cur, ly->d_layer_out_scale, B * emb);
        } else if (ly->has_moe) {
            launch_rmsnorm_batch(eng, s, B, eng->d_pf_attn_res, ly->d_ffn_norm, NULL, eng->d_pf_cur, eng->d_pf_cur_q8, emb, 1.0f);
            launch_umat_gemm(eng, s, &ly->w_router, eng->d_pf_cur_q8, eng->d_pf_cur, eng->d_pf_router_logits, B, 0);
            {
                uint32_t ne = hp->n_expert, tk = hp->n_expert_used, sig = (hp->expert_gating_func == 2) ? 1 : 0, nw = (uint32_t)hp->expert_weights_norm;
                float ws = hp->expert_weight_scale;
                void *a[] = { &eng->d_pf_router_logits, &ly->d_router_bias, &eng->d_pf_route_ids, &eng->d_pf_route_wts, &ne, &tk, &sig, &nw, &ws };
                U_CHECK(hipModuleLaunchKernel(eng->fn_moe_topk_batch, B, 1, 1, 256, 1, 1, 0, s, a, NULL));
            }
            if (launch_grouped_moe_batch(eng, s, ly, B) != 0) return -1;
            launch_add_scale_batch(eng, s, eng->d_pf_x, eng->d_pf_attn_res, eng->d_pf_moe_out, ly->d_layer_out_scale, B * emb);
        } else {
            launch_rmsnorm_batch(eng, s, B, eng->d_pf_attn_res, ly->d_ffn_norm, NULL, eng->d_pf_cur, eng->d_pf_cur_q8, emb, 1.0f);
            uint32_t N_ff = ly->w_ffn_gate.n_rows, gg = ly->is_geglu, nblk = (B * N_ff) >> 5;
            launch_umat_gemm(eng, s, &ly->w_ffn_gate, eng->d_pf_cur_q8, eng->d_pf_cur, eng->d_pf_gate, B, 0);
            launch_umat_gemm(eng, s, &ly->w_ffn_up,   eng->d_pf_cur_q8, eng->d_pf_cur, eng->d_pf_up,   B, 0);
            void *am[] = { &eng->d_pf_gate, &eng->d_pf_up, &eng->d_pf_mlp_act, &eng->d_pf_mlp_q8, &nblk, &gg };
            U_CHECK(hipModuleLaunchKernel(eng->fn_act_mul_q8, nblk, 1, 1, 32, 1, 1, 0, s, am, NULL));
            launch_umat_gemm(eng, s, &ly->w_ffn_down, eng->d_pf_mlp_q8, eng->d_pf_mlp_act, eng->d_pf_mlp_out, B, 0);
            if (ly->d_ffn_post_norm) {
                launch_rmsnorm_batch(eng, s, B, eng->d_pf_mlp_out, ly->d_ffn_post_norm, NULL, eng->d_pf_mlp_out, NULL, emb, 1.0f);
            }
            launch_add_scale_batch(eng, s, eng->d_pf_x, eng->d_pf_attn_res, eng->d_pf_mlp_out, ly->d_layer_out_scale, B * emb);
        }
    }

    if (is_last_chunk) {
        uint32_t V = hp->n_vocab, wr0 = 0;
        int32_t *null_out = NULL;
        strix_decode_state st_in = { tokens[B - 1], (int32_t)(start_pos + B - 1), (int32_t)eng->max_ctx, 0 };
        U_CHECK(hipMemcpyAsync(eng->d_dec_state, &st_in, sizeof(st_in), hipMemcpyHostToDevice, s));

        const float *last_x = eng->d_pf_x + (size_t)(B - 1) * emb;
        launch_rmsnorm(eng, s, last_x, eng->d_output_norm, NULL, eng->d_cur, eng->d_cur_q8, emb, 1.0f);
        launch_umat_gemv(eng, s, &eng->w_output, eng->d_cur_q8, eng->d_cur, eng->d_logits, 0);
        if (hp->final_logit_softcap > 0.0f) {
            float sc = hp->final_logit_softcap;
            void *a[] = { &eng->d_logits, &V, &sc };
            U_CHECK(hipModuleLaunchKernel(eng->fn_softcap, (V + 255) / 256, 1, 1, 256, 1, 1, 0, s, a, NULL));
        }
        void *a1[] = { &eng->d_logits, &eng->d_part_val, &eng->d_part_idx, &V };
        U_CHECK(hipModuleLaunchKernel(eng->fn_argmax1, 256, 1, 1, 256, 1, 1, 0, s, a1, NULL));
        void *a2[] = { &eng->d_part_val, &eng->d_part_idx, &eng->d_dec_state, &null_out, &wr0 };
        U_CHECK(hipModuleLaunchKernel(eng->fn_argmax2, 1, 1, 1, 256, 1, 1, 0, s, a2, NULL));
    }
    return 0;
}

int32_t strix_universal_prefill_batch(strix_universal_engine *eng, const int32_t *tokens, uint32_t B, uint32_t start_pos) {
    if (!eng || !tokens || B == 0 || start_pos + B > eng->max_ctx) return -1;
    uint32_t off = 0;
    while (off < B) {
        if (strix_hw_watchdog_poll(&eng->massive, 92.0f) != 0) return -1;
        uint32_t chunk = (B - off > eng->pf_max_batch) ? eng->pf_max_batch : (B - off);
        int is_last = (off + chunk == B) ? 1 : 0;
        if (run_prefill_chunk(eng, tokens + off, chunk, start_pos + off, is_last) != 0) return -1;
        off += chunk;
    }
    strix_decode_state st_out = {0};
    hipMemcpyAsync(&st_out, eng->d_dec_state, sizeof(st_out), hipMemcpyDeviceToHost, eng->stream);
    hipStreamSynchronize(eng->stream);
    return st_out.token_id;
}

int32_t strix_universal_step(strix_universal_engine *eng, int32_t token_id, uint32_t pos, int compute_logits) {
    if (!eng || pos >= eng->max_ctx) return -1;
    if (strix_hw_watchdog_poll(&eng->massive, 92.0f) != 0) return -1;

    strix_decode_state st_in = { token_id, (int32_t)pos, (int32_t)eng->max_ctx, 0 };
    hipMemcpyAsync(eng->d_dec_state, &st_in, sizeof(st_in), hipMemcpyHostToDevice, eng->stream);

    if (compute_logits) {
        hipGraphLaunch(eng->decode_graph_exec, eng->stream);
        strix_decode_state st_out = {0};
        hipMemcpyAsync(&st_out, eng->d_dec_state, sizeof(st_out), hipMemcpyDeviceToHost, eng->stream);
        hipStreamSynchronize(eng->stream);
        return st_out.token_id;
    } else {
        hipGraphLaunch(eng->kv_graph_exec, eng->stream);
        return -1;
    }
}

static void free_umat_planes(strix_umat *m) {
    if (!m) return;
    strix_massive_free_planes(m->p0, m->p1, m->p2, m->p3, m->in_host);
    memset(m, 0, sizeof(*m));
}

#define U_FREE_DEV(p) do { if (p) { hipFree(p); (p) = NULL; } } while (0)

void strix_universal_free(strix_universal_engine *eng) {
    if (!eng) return;
    if (eng->stream) hipStreamSynchronize(eng->stream);

    if (eng->graphs_ready) {
        hipGraphExecDestroy(eng->decode_graph_exec);
        hipGraphDestroy(eng->decode_graph);
        hipGraphExecDestroy(eng->kv_graph_exec);
        hipGraphDestroy(eng->kv_graph);
        eng->graphs_ready = 0;
    }

    if (eng->layers) {
        for (uint32_t l = 0; l < eng->hp.n_layer; l++) {
            strix_ulayer *ly = &eng->layers[l];
            free_umat_planes(&ly->w_q);
            free_umat_planes(&ly->w_k);
            free_umat_planes(&ly->w_v);
            free_umat_planes(&ly->w_o);
            free_umat_planes(&ly->w_ffn_gate);
            free_umat_planes(&ly->w_ffn_up);
            free_umat_planes(&ly->w_ffn_down);
            free_umat_planes(&ly->w_router);
            free_umat_planes(&ly->w_gate_exps);
            free_umat_planes(&ly->w_up_exps);
            free_umat_planes(&ly->w_down_exps);

            strix_massive_free_ptr(ly->d_attn_norm, 0);
            strix_massive_free_ptr(ly->d_q_norm, 0);
            strix_massive_free_ptr(ly->d_k_norm, 0);
            strix_massive_free_ptr(ly->d_attn_post_norm, 0);
            strix_massive_free_ptr(ly->d_layer_out_scale, 0);
            if (ly->d_rope_freqs && ly->d_rope_freqs != eng->d_global_rope_freqs) {
                strix_massive_free_ptr(ly->d_rope_freqs, 0);
            }
            strix_massive_free_ptr(ly->d_ffn_norm, 0);
            strix_massive_free_ptr(ly->d_ffn_post_norm_1, 0);
            strix_massive_free_ptr(ly->d_ffn_pre_norm_2, 0);
            strix_massive_free_ptr(ly->d_ffn_post_norm_2, 0);
            strix_massive_free_ptr(ly->d_ffn_post_norm, 0);
            strix_massive_free_ptr(ly->d_router_inp_scale, 0);
            strix_massive_free_ptr(ly->d_router_bias, 0);
            strix_massive_free_ptr(ly->d_down_exps_scale, 0);

            if (ly->owns_kv_cache) {
                U_FREE_DEV(ly->d_k_cache);
                U_FREE_DEV(ly->d_v_cache);
            }
        }
        free(eng->layers);
        eng->layers = NULL;
    }

    if (eng->w_output.p0 != eng->d_raw_emb) {
        free_umat_planes(&eng->w_output);
    }
    strix_massive_free_ptr(eng->d_raw_emb, eng->emb_in_host);
    strix_massive_free_ptr(eng->d_output_norm, 0);
    strix_massive_free_ptr(eng->d_global_rope_freqs, 0);

    U_FREE_DEV(eng->d_dec_state);
    U_FREE_DEV(eng->d_x);
    U_FREE_DEV(eng->d_cur);
    U_FREE_DEV(eng->d_cur_q8);
    U_FREE_DEV(eng->d_q);
    U_FREE_DEV(eng->d_k);
    U_FREE_DEV(eng->d_v);
    U_FREE_DEV(eng->d_attn_out);
    U_FREE_DEV(eng->d_attn_q8);
    U_FREE_DEV(eng->d_proj_out);
    U_FREE_DEV(eng->d_attn_res);
    U_FREE_DEV(eng->d_mlp_act);
    U_FREE_DEV(eng->d_mlp_q8);
    U_FREE_DEV(eng->d_mlp_out);
    U_FREE_DEV(eng->d_router_in);
    U_FREE_DEV(eng->d_router_q8);
    U_FREE_DEV(eng->d_router_logits);
    U_FREE_DEV(eng->d_route_ids);
    U_FREE_DEV(eng->d_route_wts);
    U_FREE_DEV(eng->d_moe_act);
    U_FREE_DEV(eng->d_moe_q8);
    U_FREE_DEV(eng->d_moe_parts);
    U_FREE_DEV(eng->d_moe_out);
    U_FREE_DEV(eng->d_logits);
    U_FREE_DEV(eng->d_part_val);
    U_FREE_DEV(eng->d_part_idx);
    U_FREE_DEV(eng->d_splitk_part);
    U_FREE_DEV(eng->d_flash_part_o);
    U_FREE_DEV(eng->d_flash_part_ml);

    U_FREE_DEV(eng->d_pf_tokens);
    U_FREE_DEV(eng->d_pf_x);
    U_FREE_DEV(eng->d_pf_cur);
    U_FREE_DEV(eng->d_pf_cur_q8);
    U_FREE_DEV(eng->d_pf_q);
    U_FREE_DEV(eng->d_pf_k);
    U_FREE_DEV(eng->d_pf_v);
    U_FREE_DEV(eng->d_pf_attn_out);
    U_FREE_DEV(eng->d_pf_attn_q8);
    U_FREE_DEV(eng->d_pf_proj_out);
    U_FREE_DEV(eng->d_pf_attn_res);
    U_FREE_DEV(eng->d_pf_gate);
    U_FREE_DEV(eng->d_pf_up);
    U_FREE_DEV(eng->d_pf_mlp_act);
    U_FREE_DEV(eng->d_pf_mlp_q8);
    U_FREE_DEV(eng->d_pf_mlp_out);
    U_FREE_DEV(eng->d_pf_router_logits);
    U_FREE_DEV(eng->d_pf_route_ids);
    U_FREE_DEV(eng->d_pf_route_wts);
    U_FREE_DEV(eng->d_pf_tiles);
    U_FREE_DEV(eng->d_pf_ntiles);
    U_FREE_DEV(eng->d_pf_moe_act);
    U_FREE_DEV(eng->d_pf_moe_q8);
    U_FREE_DEV(eng->d_pf_moe_parts);
    U_FREE_DEV(eng->d_pf_moe_out);

    if (eng->stream) hipStreamDestroy(eng->stream);
    if (eng->mod_uni) hipModuleUnload(eng->mod_uni);
    if (eng->mod_base) hipModuleUnload(eng->mod_base);
    {
        hipMemPool_t pool = NULL;
        if (hipDeviceGetDefaultMemPool(&pool, 0) == hipSuccess && pool) {
            (void)hipMemPoolTrimTo(pool, 0);
        }
    }
    strix_tokenizer_free(&eng->tok);
    strix_gguf_close(&eng->gguf);
    memset(eng, 0, sizeof(*eng));
}
