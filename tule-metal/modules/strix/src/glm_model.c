#define _GNU_SOURCE
#include "strix_glm.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define HIP_CHECK(x) do { \
    hipError_t _e = (x); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", _e, hipGetErrorString(_e), __FILE__, __LINE__); \
        return -1; \
    } \
} while (0)

#define HIP_CHECK_V(x) do { \
    hipError_t _e = (x); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", _e, hipGetErrorString(_e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

#define REPACK_THREADS 16

typedef struct {
    int kind;
    const uint8_t *src;
    void *p0, *p1, *p2, *p3;
    size_t start, count;
} repack_job_t;

static void *repack_worker(void *arg) {
    repack_job_t *j = (repack_job_t *)arg;
    if (j->kind == 0) {
        strix_avx512_repack_q8_0(
            j->src + j->start * sizeof(gguf_block_q8_0),
            (int8_t *)j->p0 + j->start * 32,
            (uint16_t *)j->p1 + j->start,
            j->count);
    } else if (j->kind == 1) {
        strix_repack_q4_k(
            j->src + j->start * sizeof(gguf_block_q4_K),
            (uint8_t *)j->p0 + j->start * 128,
            (uint32_t *)j->p1 + j->start * 4,
            j->count);
    } else {
        strix_repack_q6_k(
            j->src + j->start * sizeof(gguf_block_q6_K),
            (uint8_t *)j->p0 + j->start * 128,
            (uint8_t *)j->p1 + j->start * 64,
            (int8_t *)j->p2 + j->start * 16,
            (uint16_t *)j->p3 + j->start,
            j->count);
    }
    return NULL;
}

static void run_repack_parallel(int kind, const void *src, void *p0, void *p1, void *p2, void *p3, size_t n_blocks) {
    if (n_blocks < 4096) {
        repack_job_t j = { kind, (const uint8_t *)src, p0, p1, p2, p3, 0, n_blocks };
        repack_worker(&j);
        return;
    }
    pthread_t th[REPACK_THREADS];
    repack_job_t jobs[REPACK_THREADS];
    size_t chunk = (n_blocks + REPACK_THREADS - 1) / REPACK_THREADS;
    int nt = 0;
    for (int t = 0; t < REPACK_THREADS; t++) {
        size_t s = (size_t)t * chunk;
        if (s >= n_blocks) break;
        size_t c = (s + chunk <= n_blocks) ? chunk : (n_blocks - s);
        jobs[t] = (repack_job_t){ kind, (const uint8_t *)src, p0, p1, p2, p3, s, c };
        pthread_create(&th[t], NULL, repack_worker, &jobs[t]);
        nt++;
    }
    for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
}

typedef struct {
    uint8_t *buf;
    size_t   cap;
} stage_t;

static uint8_t *stage_ensure(stage_t *st, size_t need) {
    if (need > st->cap) {
        free(st->buf);
        st->cap = (need + 4095) & ~(size_t)4095;
        st->buf = (uint8_t *)aligned_alloc(64, st->cap);
        if (!st->buf) { fprintf(stderr, "OOM staging %zu bytes\n", need); exit(1); }
    }
    return st->buf;
}

static int pread_exact_drop(int fd, void *buf, size_t nbytes, uint64_t offset) {
    uint8_t *dst = (uint8_t *)buf;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = pread(fd, dst + done, nbytes - done, (off_t)(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    uint64_t start_pg = offset & ~(uint64_t)4095ULL;
    uint64_t end_raw  = offset + (uint64_t)nbytes;
    if (end_raw > start_pg) {
        (void)posix_fadvise(fd, (off_t)start_pg, (off_t)(end_raw - start_pg), POSIX_FADV_DONTNEED);
    }
    return 0;
}

static int upload_f32_tensor(strix_glm_engine *eng, const char *name, float **d_out) {
    const strix_gguf_tensor *t = strix_gguf_find(&eng->gguf, name);
    if (!t || t->type != STRIX_TYPE_F32) { fprintf(stderr, "Missing F32: %s\n", name); return -1; }
    const void *raw = strix_gguf_tensor_ptr(&eng->gguf, t);
    if (eng->massive.enabled || !raw) {
        void *ptr = NULL;
        if (strix_massive_upload_raw(&eng->massive, eng->gguf.fd, eng->gguf.data_offset + t->offset,
                                     t->nbytes, 0, &ptr, NULL) != 0) return -1;
        *d_out = (float *)ptr;
    } else {
        HIP_CHECK(hipMalloc((void **)d_out, t->nbytes));
        HIP_CHECK(hipMemcpy(*d_out, raw, t->nbytes, hipMemcpyHostToDevice));
        eng->massive.vram_alloc_bytes += t->nbytes;
    }
    eng->vram_weights_bytes += t->nbytes;
    return 0;
}

static int upload_q8_0_tensor(strix_glm_engine *eng, stage_t *st, const char *name, strix_q8_0_mat *out, uint32_t n_rows, uint32_t n_cols) {
    const strix_gguf_tensor *t = strix_gguf_find(&eng->gguf, name);
    if (!t || t->type != STRIX_TYPE_Q8_0) { fprintf(stderr, "Missing Q8_0: %s\n", name); return -1; }
    size_t nb = (size_t)n_rows * (n_cols / 32);
    size_t qs_b = nb * 32, d_b = nb * 2;
    out->n_rows = n_rows; out->n_cols = n_cols;
    const void *raw = strix_gguf_tensor_ptr(&eng->gguf, t);
    if (eng->massive.enabled || !raw) {
        uint32_t repacked = 0;
        if (strix_massive_upload_repacked(&eng->massive, eng->gguf.fd, eng->gguf.data_offset + t->offset,
                                          t->type, n_rows, n_cols, 0,
                                          &out->d_qs, &out->d_d, NULL, NULL, &repacked, NULL) != 0 || !repacked) return -1;
    } else {
        uint8_t *buf = stage_ensure(st, qs_b + d_b + 64);
        run_repack_parallel(0, raw, buf, buf + qs_b, NULL, NULL, nb);
        HIP_CHECK(hipMalloc(&out->d_qs, qs_b)); HIP_CHECK(hipMalloc(&out->d_d, d_b));
        HIP_CHECK(hipMemcpy(out->d_qs, buf, qs_b, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(out->d_d, buf + qs_b, d_b, hipMemcpyHostToDevice));
        eng->massive.vram_alloc_bytes += qs_b + d_b;
    }
    eng->vram_weights_bytes += qs_b + d_b;
    return 0;
}

static int upload_q8_0_concat(strix_glm_engine *eng, stage_t *st, const char *na, uint32_t ra,
                              const char *nb_name, uint32_t rb, uint32_t n_cols, strix_q8_0_mat *out) {
    const strix_gguf_tensor *ta = strix_gguf_find(&eng->gguf, na);
    const strix_gguf_tensor *tb = strix_gguf_find(&eng->gguf, nb_name);
    if (!ta || !tb || ta->type != STRIX_TYPE_Q8_0 || tb->type != STRIX_TYPE_Q8_0) return -1;
    uint32_t total_rows = ra + rb; // 1344
    size_t nb_a = (size_t)ra * (n_cols / 32), nb_b = (size_t)rb * (n_cols / 32), nb = nb_a + nb_b;
    size_t qs_b = nb * 32, d_b = nb * 2;
    const void *raw_a = strix_gguf_tensor_ptr(&eng->gguf, ta);
    const void *raw_b = strix_gguf_tensor_ptr(&eng->gguf, tb);
    size_t raw_extra = (eng->massive.enabled || !raw_a || !raw_b) ? (ta->nbytes + tb->nbytes + 64) : 0;
    uint8_t *buf = stage_ensure(st, (qs_b + d_b) * 2 + raw_extra + 64);
    uint8_t *tmp_qs = buf, *tmp_d = buf + qs_b;
    uint8_t *dst_qs = tmp_d + d_b;
    uint16_t *src_d16 = (uint16_t *)tmp_d;
    uint16_t *dst_d16 = (uint16_t *)(dst_qs + qs_b);
    if (eng->massive.enabled || !raw_a || !raw_b) {
        uint8_t *r_a = (uint8_t *)dst_d16 + d_b;
        uint8_t *r_b = r_a + ta->nbytes;
        if (pread_exact_drop(eng->gguf.fd, r_a, ta->nbytes, eng->gguf.data_offset + ta->offset) != 0) return -1;
        if (pread_exact_drop(eng->gguf.fd, r_b, tb->nbytes, eng->gguf.data_offset + tb->offset) != 0) return -1;
        raw_a = r_a;
        raw_b = r_b;
    }
    run_repack_parallel(0, raw_a, tmp_qs, tmp_d, NULL, NULL, nb_a);
    run_repack_parallel(0, raw_b, tmp_qs + nb_a * 32, tmp_d + nb_a * 2, NULL, NULL, nb_b);
    // Transpose [1344 rows, 4 splits, 512 cols] -> [4 splits, 1344 rows, 512 cols] for 100% contiguous DRAM streaming!
    for (uint32_t sk = 0; sk < 4; sk++) {
        for (uint32_t r = 0; r < total_rows; r++) {
            uint64_t dst_r = (uint64_t)sk * total_rows + r;
            memcpy(dst_qs + dst_r * 512, tmp_qs + (uint64_t)r * 2048 + sk * 512, 512);
            memcpy(dst_d16 + dst_r * 16, src_d16 + (uint64_t)r * 64 + sk * 16, 16 * sizeof(uint16_t));
        }
    }
    out->n_rows = total_rows; out->n_cols = n_cols;
    HIP_CHECK(hipMalloc(&out->d_qs, qs_b)); HIP_CHECK(hipMalloc(&out->d_d, d_b));
    HIP_CHECK(hipMemcpy(out->d_qs, dst_qs, qs_b, hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(out->d_d, dst_d16, d_b, hipMemcpyHostToDevice));
    eng->vram_weights_bytes += qs_b + d_b;
    eng->massive.vram_alloc_bytes += qs_b + d_b;
    return 0;
}

static int upload_q4k_tensor(strix_glm_engine *eng, stage_t *st, const char *name, strix_q4k_mat *out,
                             uint32_t n_rows, uint32_t n_cols, int allow_spill, int *out_in_host) {
    const strix_gguf_tensor *t = strix_gguf_find(&eng->gguf, name);
    if (!t || t->type != STRIX_TYPE_Q4_K) { fprintf(stderr, "Missing Q4_K: %s\n", name); return -1; }
    if (out_in_host) *out_in_host = 0;
    size_t n_sb = (size_t)n_rows * (n_cols / 256);
    size_t qs_b = n_sb * 128, m_b = n_sb * 16;
    out->n_rows = n_rows; out->n_cols = n_cols;
    const void *raw = strix_gguf_tensor_ptr(&eng->gguf, t);
    if (eng->massive.enabled || !raw) {
        uint32_t repacked = 0;
        int in_host = 0;
        if (strix_massive_upload_repacked(&eng->massive, eng->gguf.fd, eng->gguf.data_offset + t->offset,
                                          t->type, n_rows, n_cols, allow_spill,
                                          &out->d_qs, &out->d_meta, NULL, NULL, &repacked, &in_host) != 0 || !repacked) return -1;
        if (out_in_host) *out_in_host = in_host;
        if (!in_host) eng->vram_weights_bytes += qs_b + m_b;
    } else {
        uint8_t *buf = stage_ensure(st, qs_b + m_b + 64);
        run_repack_parallel(1, raw, buf, buf + qs_b, NULL, NULL, n_sb);
        HIP_CHECK(hipMalloc(&out->d_qs, qs_b)); HIP_CHECK(hipMalloc(&out->d_meta, m_b));
        HIP_CHECK(hipMemcpy(out->d_qs, buf, qs_b, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(out->d_meta, buf + qs_b, m_b, hipMemcpyHostToDevice));
        eng->vram_weights_bytes += qs_b + m_b;
        eng->massive.vram_alloc_bytes += qs_b + m_b;
    }
    return 0;
}

static int upload_q6k_tensor(strix_glm_engine *eng, stage_t *st, const char *name, strix_q6k_mat *out,
                             uint32_t n_rows, uint32_t n_cols, int allow_spill, int *out_in_host) {
    const strix_gguf_tensor *t = strix_gguf_find(&eng->gguf, name);
    if (!t || t->type != STRIX_TYPE_Q6_K) { fprintf(stderr, "Missing Q6_K: %s\n", name); return -1; }
    if (out_in_host) *out_in_host = 0;
    size_t n_sb = (size_t)n_rows * (n_cols / 256);
    size_t ql_b = n_sb * 128, qh_b = n_sb * 64, sc_b = n_sb * 16, d_b = n_sb * 2;
    out->n_rows = n_rows; out->n_cols = n_cols;
    const void *raw = strix_gguf_tensor_ptr(&eng->gguf, t);
    if (eng->massive.enabled || !raw) {
        uint32_t repacked = 0;
        int in_host = 0;
        if (strix_massive_upload_repacked(&eng->massive, eng->gguf.fd, eng->gguf.data_offset + t->offset,
                                          t->type, n_rows, n_cols, allow_spill,
                                          &out->d_ql, &out->d_qh, &out->d_scales, &out->d_d, &repacked, &in_host) != 0 || !repacked) return -1;
        if (out_in_host) *out_in_host = in_host;
        if (!in_host) eng->vram_weights_bytes += ql_b + qh_b + sc_b + d_b;
    } else {
        uint8_t *buf = stage_ensure(st, ql_b + qh_b + sc_b + d_b + 64);
        uint8_t *h_ql = buf, *h_qh = h_ql + ql_b, *h_sc = h_qh + qh_b, *h_d = h_sc + sc_b;
        run_repack_parallel(2, raw, h_ql, h_qh, h_sc, h_d, n_sb);
        HIP_CHECK(hipMalloc(&out->d_ql, ql_b)); HIP_CHECK(hipMalloc(&out->d_qh, qh_b));
        HIP_CHECK(hipMalloc(&out->d_scales, sc_b)); HIP_CHECK(hipMalloc(&out->d_d, d_b));
        HIP_CHECK(hipMemcpy(out->d_ql, h_ql, ql_b, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(out->d_qh, h_qh, qh_b, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(out->d_scales, h_sc, sc_b, hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(out->d_d, h_d, d_b, hipMemcpyHostToDevice));
        eng->vram_weights_bytes += ql_b + qh_b + sc_b + d_b;
        eng->massive.vram_alloc_bytes += ql_b + qh_b + sc_b + d_b;
    }
    return 0;
}

static int upload_qk_any_tensor(strix_glm_engine *eng, stage_t *st, const char *name, strix_qk_any *out,
                                uint32_t n_rows, uint32_t n_cols, int allow_spill) {
    const strix_gguf_tensor *t = strix_gguf_find(&eng->gguf, name);
    if (!t) return -1;
    memset(out, 0, sizeof(*out));
    if (t->type == STRIX_TYPE_Q4_K) {
        strix_q4k_mat m;
        if (upload_q4k_tensor(eng, st, name, &m, n_rows, n_cols, allow_spill, &out->in_host) != 0) return -1;
        out->is_q4k = 1; out->p0 = m.d_qs; out->p1 = m.d_meta;
        return 0;
    } else if (t->type == STRIX_TYPE_Q6_K) {
        strix_q6k_mat m;
        if (upload_q6k_tensor(eng, st, name, &m, n_rows, n_cols, allow_spill, &out->in_host) != 0) return -1;
        out->is_q4k = 0; out->p0 = m.d_ql; out->p1 = m.d_qh; out->p2 = m.d_scales; out->p3 = m.d_d;
        return 0;
    }
    return -1;
}

// =========================================================================
// High-Occupancy Zero-LDS Block(64) Forward Pass (v3)
// =========================================================================
static int enqueue_decode_forward(strix_glm_engine *eng, hipStream_t stream, int with_lm_head, uint32_t write_output) {
    const strix_hparams *hp = &eng->hp;
    uint32_t emb = hp->n_embd; // 2048
    float eps = hp->rms_eps;
    float exp_scale = hp->expert_weight_scale;
    float *null_f32 = NULL;
    uint32_t qkv_N = hp->q_lora_rank + hp->kv_lora_rank + hp->rope_dim; // 1344
    uint32_t dense_N = hp->n_ff; // 10240
    uint32_t dense_nblk = dense_N / 32; // 320
    uint32_t exp_N = hp->n_ff_exp; // 1536
    uint32_t moe_nblk = (5 * exp_N) / 32; // 240
    uint32_t zero_u32 = 0;

    // 0. Embedding
    {
        void *a[] = { &eng->w_emb.d_qs, &eng->w_emb.d_meta, &eng->d_state, &eng->d_x, &emb };
        HIP_CHECK(hipModuleLaunchKernel(eng->fn_embed_q4k, emb / 256, 1, 1, 32, 1, 1, 0, stream, a, NULL));
    }

    int prev_was_moe = 0;
    for (uint32_t l = 0; l < hp->n_layer; l++) {
        strix_glm_layer *ly = &eng->layers[l];
        uint16_t *kv_layer = eng->d_kv_cache + (uint64_t)l * eng->max_ctx * 576;

        // 1. Attn RMSNorm (fusing previous layer MoE 5-split residual sum if prev_was_moe!) + Det Split-K=4 QKV_a
        {
            float *prev_part = prev_was_moe ? eng->d_moe_part5 : null_f32;
            float *alt_x = prev_was_moe ? eng->d_fnorm : eng->d_x;
            void *a1[] = { &eng->d_x, &alt_x, &prev_part, &ly->d_attn_norm, &eng->d_xq, &null_f32, &emb, &eps };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_res5_rmsnorm, 1, 1, 1, 1024, 1, 1, 0, stream, a1, NULL));

            void *a2[] = { &ly->w_qkv_a.d_qs, &ly->w_qkv_a.d_d, &eng->d_xq, &eng->d_qkv_part4, &qkv_N };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_qkv_split4_det, (qkv_N + 1) / 2, 4, 1, 64, 1, 1, 0, stream, a2, NULL));
        }

        // 2. Post-A summing 4 splits of QKV_a -> qa_q8 + KV cache write
        {
            void *a[] = { &eng->d_qkv_part4, &ly->d_q_a_norm, &ly->d_kv_a_norm, &eng->d_rope_inv,
                          &eng->d_state, &eng->d_qa_q8, &kv_layer, &eps };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_mla_post_a_sum4, 2, 1, 1, 256, 1, 1, 0, stream, a, NULL));
        }

        // 3. Fused Zero-LDS Q_b + q_nope->Q8 + RoPE(q_pe) (1 kernel instead of 2!)
        {
            void *a[] = { &ly->w_q_b.d_qs, &ly->w_q_b.d_d, &eng->d_qa_q8, &eng->d_rope_inv,
                          &eng->d_state, &eng->d_qnope_q8, &eng->d_q_abs };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_qb_prep_nolds, 8, hp->n_head, 1, 256, 1, 1, 0, stream, a, NULL));
        }

        // 4. K_b absorb [20 x 512 x 192]
        {
            void *a[] = { &ly->w_k_b.d_qs, &ly->w_k_b.d_d, &eng->d_qnope_q8, &eng->d_q_abs };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_mla_kb_b64, 512 / 8, hp->n_head, 1, 64, 1, 1, 0, stream, a, NULL));
        }

        // 5. Split-4 Online FlashAttention MLA + Reduce->Q8
        {
            void *a1[] = { &eng->d_q_abs, &kv_layer, &eng->d_state, &eng->d_split_out, &eng->d_split_ml };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_mla_flash_split4, hp->n_head, 4, 1, 128, 1, 1, 0, stream, a1, NULL));

            void *a2[] = { &eng->d_split_out, &eng->d_split_ml, &eng->d_ctx_q8 };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_mla_flash_red, hp->n_head, 1, 1, 256, 1, 1, 0, stream, a2, NULL));
        }

        // 6. Fused Zero-Loop V_b -> Direct Q8_1 (1 kernel instead of 2!)
        {
            void *a[] = { &ly->w_v_b.d_qs, &ly->w_v_b.d_d, &eng->d_ctx_q8, &eng->d_vout_q8 };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_vb_q8_b512, 8, hp->n_head, 1, 512, 1, 1, 0, stream, a, NULL));
        }

        // 7. Deterministic Split-K=5 O_proj [2048 x 5120] Q4_K -> d_oproj_part5[5, 2048]
        {
            void *a[] = { &ly->w_o.d_qs, &ly->w_o.d_meta, &eng->d_vout_q8, &eng->d_oproj_part5, &emb };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_oproj_split5_det, emb / 2, 5, 1, 64, 1, 1, 0, stream, a, NULL));
        }

        // 8-10. FFN
        if (!ly->is_moe) {
            void *na[] = { &eng->d_x, &eng->d_x, &eng->d_oproj_part5, &ly->d_ffn_norm, &eng->d_xq, &null_f32, &emb, &eps };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_res5_rmsnorm, 1, 1, 1, 1024, 1, 1, 0, stream, na, NULL));

            void *gu[] = { &ly->w_ffn_gate.d_qs, &ly->w_ffn_gate.d_meta, &ly->w_ffn_up.d_qs, &ly->w_ffn_up.d_meta,
                           &eng->d_xq, &eng->d_dense_act, &dense_N, &emb };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_gemv_q4k_gu_swiglu, dense_N / 4, 1, 1, 128, 1, 1, 0, stream, gu, NULL));

            void *qa[] = { &eng->d_dense_act, &eng->d_dense_q8, &dense_nblk };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_quant_x, dense_nblk, 1, 1, 32, 1, 1, 0, stream, qa, NULL));

            void *dn[] = { &ly->w_ffn_down.d_ql, &ly->w_ffn_down.d_qh, &ly->w_ffn_down.d_scales, &ly->w_ffn_down.d_d,
                           &eng->d_dense_q8, &eng->d_x, &emb, &dense_N };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_gemv_q6k_res_b64, emb / 2, 1, 1, 64, 1, 1, 0, stream, dn, NULL));
            prev_was_moe = 0;
        } else {
            // 8. Fused 5-Split O_proj Sum + FFN RMSNorm->Q8 + 64-WG Router + Atomic Top-4!
            void *rf[] = { &eng->d_x, &eng->d_fnorm, &eng->d_oproj_part5, &ly->d_ffn_norm, &ly->d_router_w, &ly->d_router_bias,
                           &eng->d_xq, &eng->d_router_logits, &eng->d_router_done,
                           &eng->d_route_ids, &eng->d_route_wts, &eps, &exp_scale };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_res5_ffn_router, 64, 1, 1, 256, 1, 1, 0, stream, rf, NULL));

            // 9. 5-Expert Gate+Up+SwiGLU Block(64) + Q8
            void *mgu[] = {
                &ly->w_gate_exps.d_qs,  &ly->w_gate_exps.d_meta,
                &ly->w_up_exps.d_qs,    &ly->w_up_exps.d_meta,
                &ly->w_gate_shexp.d_qs, &ly->w_gate_shexp.d_meta,
                &ly->w_up_shexp.d_qs,   &ly->w_up_shexp.d_meta,
                &eng->d_route_ids, &eng->d_xq, &eng->d_moe_act, &exp_N, &emb
            };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_moe_gu_b64, exp_N / 2, 5, 1, 64, 1, 1, 0, stream, mgu, NULL));

            void *mq[] = { &eng->d_moe_act, &eng->d_moe_act_q8, &moe_nblk };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_quant_x, moe_nblk, 1, 1, 32, 1, 1, 0, stream, mq, NULL));

            // 10. Deterministic 5-Expert Down Split-5 -> d_moe_part5[5, 2048] (summed inside next norm!)
            void *mdn[] = {
                &ly->w_down_exps.p0,  &ly->w_down_exps.p1,  &ly->w_down_exps.p2,  &ly->w_down_exps.p3,  &ly->w_down_exps.is_q4k,
                &ly->w_down_shexp.p0, &ly->w_down_shexp.p1, &ly->w_down_shexp.p2, &ly->w_down_shexp.p3, &ly->w_down_shexp.is_q4k,
                &eng->d_route_ids, &eng->d_route_wts, &eng->d_moe_act_q8, &eng->d_moe_part5, &emb, &zero_u32
            };
            HIP_CHECK(hipModuleLaunchKernel(eng->fn_moe_down_det, emb / 4, 5, 1, 64, 1, 1, 0, stream, mdn, NULL));
            prev_was_moe = 1;
        }
    }

    if (with_lm_head) {
        uint32_t V = hp->n_vocab;
        float *prev_part = prev_was_moe ? eng->d_moe_part5 : null_f32;
        float *alt_x = prev_was_moe ? eng->d_fnorm : eng->d_x;
        void *na[] = { &eng->d_x, &alt_x, &prev_part, &eng->d_output_norm, &eng->d_xq, &null_f32, &emb, &eps };
        HIP_CHECK(hipModuleLaunchKernel(eng->fn_res5_rmsnorm, 1, 1, 1, 1024, 1, 1, 0, stream, na, NULL));

        void *lm[] = { &eng->w_output.d_ql, &eng->w_output.d_qh, &eng->w_output.d_scales, &eng->w_output.d_d,
                       &eng->d_xq, &eng->d_logits, &V, &emb };
        HIP_CHECK(hipModuleLaunchKernel(eng->fn_gemv_q6k_b64, (V + 1) / 2, 1, 1, 64, 1, 1, 0, stream, lm, NULL));

        void *a1[] = { &eng->d_logits, &eng->d_part_val, &eng->d_part_idx, &V };
        HIP_CHECK(hipModuleLaunchKernel(eng->fn_argmax1, 256, 1, 1, 256, 1, 1, 0, stream, a1, NULL));

        void *a2[] = { &eng->d_part_val, &eng->d_part_idx, &eng->d_state, &eng->d_out_tokens, &write_output };
        HIP_CHECK(hipModuleLaunchKernel(eng->fn_argmax2, 1, 1, 1, 256, 1, 1, 0, stream, a2, NULL));
    } else if (prev_was_moe) {
        // Flush final layer MoE residual into d_x when skipping LM head
        float *prev_part = eng->d_moe_part5;
        float *alt_x = prev_was_moe ? eng->d_fnorm : eng->d_x;
        void *na[] = { &eng->d_x, &alt_x, &prev_part, &eng->d_output_norm, &eng->d_xq, &null_f32, &emb, &eps };
        HIP_CHECK(hipModuleLaunchKernel(eng->fn_res5_rmsnorm, 1, 1, 1, 1024, 1, 1, 0, stream, na, NULL));
    }
    return 0;
}

int strix_glm_load(strix_glm_engine *eng, const char *gguf_path, uint32_t max_ctx, const char *kernel_dir) {
    return strix_glm_load_ex(eng, gguf_path, max_ctx, kernel_dir, 0, 84.0);
}

int strix_glm_load_ex(strix_glm_engine *eng, const char *gguf_path, uint32_t max_ctx, const char *kernel_dir,
                      int massive_mode, double vram_cap_gib) {
    memset(eng, 0, sizeof(*eng));
    eng->max_ctx = max_ctx;

    strix_hw_telemetry hw0;
    strix_hw_probe(&hw0);
    if (massive_mode) strix_hw_print_banner(&hw0);
    if (strix_hw_check_thermal_safe(92.0f) != 0) return -1;

    double t0 = now_s();
    strix_massive_init(&eng->massive, massive_mode, vram_cap_gib, 12.0);
    if (strix_gguf_open_ex(&eng->gguf, gguf_path, massive_mode ? 1 : 0) != 0) return -1;
    eng->hp = eng->gguf.hp;
    const strix_hparams *hp = &eng->hp;
    printf("[strix-metal] Opened GGUF: arch=%s layers=%u emb=%u heads=%u q_rank=%u kv_rank=%u rope=%u experts=%u(top%u) vocab=%u massive=%d\n",
           hp->arch, hp->n_layer, hp->n_embd, hp->n_head, hp->q_lora_rank, hp->kv_lora_rank,
           hp->rope_dim, hp->n_expert, hp->n_expert_used, hp->n_vocab, massive_mode);

    char path_hip[512], path_asm[512];
    char path_fast[512];
    snprintf(path_hip,  sizeof(path_hip),  "%s/strix_kernels.hsaco", kernel_dir);
    snprintf(path_asm,  sizeof(path_asm),  "%s/gfx1151_asm.hsaco", kernel_dir);
    snprintf(path_fast, sizeof(path_fast), "%s/strix_decode_fast.hsaco", kernel_dir);
    HIP_CHECK(hipModuleLoad(&eng->mod_hip,  path_hip));
    HIP_CHECK(hipModuleLoad(&eng->mod_asm,  path_asm));
    HIP_CHECK(hipModuleLoad(&eng->mod_fast, path_fast));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_res5_rmsnorm,    eng->mod_fast, "strix_res5_rmsnorm_q8"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_qkv_split4_det,  eng->mod_asm,  "strix_qkv_a_splitk4_det_asm"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_mla_post_a_sum4, eng->mod_fast, "strix_mla_post_a_sum4"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_qb_prep_nolds,   eng->mod_fast, "strix_qb_prep_fused_nolds"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_vb_q8_b512,      eng->mod_fast, "strix_vb_q8_fused_b512"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_oproj_split5_det,eng->mod_fast, "strix_oproj_splitk5_det"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_res5_ffn_router, eng->mod_fast, "strix_res5_ffn_norm_router_topk4"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_moe_down_det,    eng->mod_fast, "strix_moe_down_split_det"));
    HIP_CHECK(hipMalloc((void **)&eng->d_qkv_part4,   4 * 1344 * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_oproj_part5, 5 * 2048 * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_moe_part5,   5 * 2048 * sizeof(float)));
    HIP_CHECK(hipStreamCreate(&eng->stream));

    HIP_CHECK(hipModuleGetFunction(&eng->fn_quant_x,           eng->mod_hip, "strix_quantize_x_q8"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_rmsnorm_q8,        eng->mod_hip, "strix_rmsnorm_q8"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_rmsnorm_q8_zero,   eng->mod_hip, "strix_rmsnorm_q8_and_zero"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_embed_q4k,         eng->mod_hip, "strix_embed_q4k_decode"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_gemv_q8_b64,       eng->mod_hip, "strix_gemv_q8_0_k2048_splitk4_b64"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_gemv_q4k_res_b64,  eng->mod_hip, "strix_gemv_q4_k_res_k5120_splitk5_b64"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_gemv_q6k_b64,      eng->mod_hip, "strix_gemv_q6_k_b64"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_gemv_q6k_res_b64,  eng->mod_hip, "strix_gemv_q6_k_res_add_b64"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_gemv_q4k_gu_swiglu,eng->mod_hip, "strix_gemv_q4_k_gate_up_swiglu"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_mla_post_a,        eng->mod_hip, "strix_mla_post_a_decode"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_mla_qb_b64,        eng->mod_hip, "strix_mla_qb_q8_0_b64"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_mla_q_prep,        eng->mod_hip, "strix_mla_q_prep_decode"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_mla_kb_b64,        eng->mod_hip, "strix_mla_kb_q8_0_b64"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_mla_flash_1stage,  eng->mod_hip, "strix_mla_flash_decode_1stage_q8"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_mla_flash_split4,  eng->mod_hip, "strix_mla_flash_decode_split4"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_mla_flash_red,     eng->mod_hip, "strix_mla_flash_reduce_q8"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_mla_vb_b64,        eng->mod_hip, "strix_mla_vb_q8_0_b64"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_fused_ffn_router,  eng->mod_hip, "strix_fused_ffn_norm_router_topk4"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_moe_gu_b64,        eng->mod_hip, "strix_moe_5exp_gu_swiglu_b64"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_moe_down_b64,      eng->mod_hip, "strix_moe_5exp_down_split5_b64"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_argmax1,           eng->mod_hip, "strix_argmax_stage1"));
    HIP_CHECK(hipModuleGetFunction(&eng->fn_argmax2,           eng->mod_hip, "strix_argmax_stage2_step"));

    stage_t st = { NULL, 0 };
    if (upload_q4k_tensor(eng, &st, "token_embd.weight", &eng->w_emb, hp->n_vocab, hp->n_embd, 0, NULL) != 0) { free(st.buf); return -1; }
    if (upload_f32_tensor(eng, "output_norm.weight", &eng->d_output_norm) != 0) { free(st.buf); return -1; }
    if (upload_q6k_tensor(eng, &st, "output.weight", &eng->w_output, hp->n_vocab, hp->n_embd, 0, NULL) != 0) { free(st.buf); return -1; }

    eng->layers = (strix_glm_layer *)calloc(hp->n_layer, sizeof(strix_glm_layer));
    char tname[128], tname2[128];

    for (uint32_t l = 0; l < hp->n_layer; l++) {
        strix_glm_layer *ly = &eng->layers[l];
        snprintf(tname, sizeof(tname), "blk.%u.attn_norm.weight", l);
        if (upload_f32_tensor(eng, tname, &ly->d_attn_norm) != 0) { free(st.buf); return -1; }
        snprintf(tname, sizeof(tname), "blk.%u.attn_q_a_norm.weight", l);
        if (upload_f32_tensor(eng, tname, &ly->d_q_a_norm) != 0) { free(st.buf); return -1; }
        snprintf(tname, sizeof(tname), "blk.%u.attn_kv_a_norm.weight", l);
        if (upload_f32_tensor(eng, tname, &ly->d_kv_a_norm) != 0) { free(st.buf); return -1; }
        snprintf(tname, sizeof(tname), "blk.%u.ffn_norm.weight", l);
        if (upload_f32_tensor(eng, tname, &ly->d_ffn_norm) != 0) { free(st.buf); return -1; }

        snprintf(tname,  sizeof(tname),  "blk.%u.attn_q_a.weight", l);
        snprintf(tname2, sizeof(tname2), "blk.%u.attn_kv_a_mqa.weight", l);
        if (upload_q8_0_concat(eng, &st, tname, hp->q_lora_rank, tname2,
                               hp->kv_lora_rank + hp->rope_dim, hp->n_embd, &ly->w_qkv_a) != 0) { free(st.buf); return -1; }

        snprintf(tname, sizeof(tname), "blk.%u.attn_q_b.weight", l);
        if (upload_q8_0_tensor(eng, &st, tname, &ly->w_q_b, hp->n_head * hp->head_dim, hp->q_lora_rank) != 0) { free(st.buf); return -1; }
        snprintf(tname, sizeof(tname), "blk.%u.attn_k_b.weight", l);
        if (upload_q8_0_tensor(eng, &st, tname, &ly->w_k_b, hp->n_head * hp->kv_lora_rank, hp->head_dim - hp->rope_dim) != 0) { free(st.buf); return -1; }
        snprintf(tname, sizeof(tname), "blk.%u.attn_v_b.weight", l);
        if (upload_q8_0_tensor(eng, &st, tname, &ly->w_v_b, hp->n_head * hp->value_dim, hp->kv_lora_rank) != 0) { free(st.buf); return -1; }
        snprintf(tname, sizeof(tname), "blk.%u.attn_output.weight", l);
        if (upload_q4k_tensor(eng, &st, tname, &ly->w_o, hp->n_embd, hp->n_head * hp->value_dim, 0, NULL) != 0) { free(st.buf); return -1; }

        if (l < hp->n_dense_lead) {
            ly->is_moe = 0;
            snprintf(tname, sizeof(tname), "blk.%u.ffn_gate.weight", l);
            if (upload_q4k_tensor(eng, &st, tname, &ly->w_ffn_gate, hp->n_ff, hp->n_embd, 0, NULL) != 0) { free(st.buf); return -1; }
            snprintf(tname, sizeof(tname), "blk.%u.ffn_up.weight", l);
            if (upload_q4k_tensor(eng, &st, tname, &ly->w_ffn_up, hp->n_ff, hp->n_embd, 0, NULL) != 0) { free(st.buf); return -1; }
            snprintf(tname, sizeof(tname), "blk.%u.ffn_down.weight", l);
            if (upload_q6k_tensor(eng, &st, tname, &ly->w_ffn_down, hp->n_embd, hp->n_ff, 0, NULL) != 0) { free(st.buf); return -1; }
        } else {
            ly->is_moe = 1;
            snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_inp.weight", l);
            if (upload_f32_tensor(eng, tname, &ly->d_router_w) != 0) { free(st.buf); return -1; }
            snprintf(tname, sizeof(tname), "blk.%u.exp_probs_b.bias", l);
            if (upload_f32_tensor(eng, tname, &ly->d_router_bias) != 0) { free(st.buf); return -1; }

            snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_exps.weight", l);
            if (upload_q4k_tensor(eng, &st, tname, &ly->w_gate_exps, hp->n_expert * hp->n_ff_exp, hp->n_embd, 1, &ly->gate_exps_in_host) != 0) { free(st.buf); return -1; }
            snprintf(tname, sizeof(tname), "blk.%u.ffn_up_exps.weight", l);
            if (upload_q4k_tensor(eng, &st, tname, &ly->w_up_exps, hp->n_expert * hp->n_ff_exp, hp->n_embd, 1, &ly->up_exps_in_host) != 0) { free(st.buf); return -1; }
            snprintf(tname, sizeof(tname), "blk.%u.ffn_down_exps.weight", l);
            if (upload_qk_any_tensor(eng, &st, tname, &ly->w_down_exps, hp->n_expert * hp->n_embd, hp->n_ff_exp, 1) != 0) { free(st.buf); return -1; }

            snprintf(tname, sizeof(tname), "blk.%u.ffn_gate_shexp.weight", l);
            if (upload_q4k_tensor(eng, &st, tname, &ly->w_gate_shexp, hp->n_ff_exp, hp->n_embd, 0, NULL) != 0) { free(st.buf); return -1; }
            snprintf(tname, sizeof(tname), "blk.%u.ffn_up_shexp.weight", l);
            if (upload_q4k_tensor(eng, &st, tname, &ly->w_up_shexp, hp->n_ff_exp, hp->n_embd, 0, NULL) != 0) { free(st.buf); return -1; }
            snprintf(tname, sizeof(tname), "blk.%u.ffn_down_shexp.weight", l);
            if (upload_qk_any_tensor(eng, &st, tname, &ly->w_down_shexp, hp->n_embd, hp->n_ff_exp, 0) != 0) { free(st.buf); return -1; }
        }
    }
    free(st.buf);

    float h_rope[32];
    for (int i = 0; i < 32; i++) h_rope[i] = (float)pow((double)hp->rope_base, -2.0 * (double)i / (double)hp->rope_dim);
    HIP_CHECK(hipMalloc((void **)&eng->d_rope_inv, sizeof(h_rope)));
    HIP_CHECK(hipMemcpy(eng->d_rope_inv, h_rope, sizeof(h_rope), hipMemcpyHostToDevice));

    eng->vram_kv_bytes = (size_t)hp->n_layer * max_ctx * 576 * sizeof(uint16_t);
    HIP_CHECK(hipMalloc((void **)&eng->d_kv_cache, eng->vram_kv_bytes));
    HIP_CHECK(hipMemset(eng->d_kv_cache, 0, eng->vram_kv_bytes));

    HIP_CHECK(hipMalloc((void **)&eng->d_state,         sizeof(strix_decode_state)));
    HIP_CHECK(hipMalloc((void **)&eng->d_fnorm, hp->n_embd * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_x,             hp->n_embd * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_xq,            (hp->n_embd / 32) * sizeof(strix_q8_block)));
    HIP_CHECK(hipMalloc((void **)&eng->d_qkv_a,         (hp->q_lora_rank + 576) * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_qa_q8,         (hp->q_lora_rank / 32) * sizeof(strix_q8_block)));
    HIP_CHECK(hipMalloc((void **)&eng->d_q,             hp->n_head * hp->head_dim * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_qnope_q8,      hp->n_head * 6 * sizeof(strix_q8_block)));
    HIP_CHECK(hipMalloc((void **)&eng->d_q_abs,         hp->n_head * 576 * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_split_out,     hp->n_head * 4 * 512 * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_split_ml,      hp->n_head * 4 * 2 * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_ctx_q8,        hp->n_head * 16 * sizeof(strix_q8_block)));
    HIP_CHECK(hipMalloc((void **)&eng->d_vout,          hp->n_head * hp->value_dim * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_vout_q8,       (hp->n_head * hp->value_dim / 32) * sizeof(strix_q8_block)));
    HIP_CHECK(hipMalloc((void **)&eng->d_dense_act,     hp->n_ff * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_dense_q8,      (hp->n_ff / 32) * sizeof(strix_q8_block)));
    HIP_CHECK(hipMalloc((void **)&eng->d_router_logits, hp->n_expert * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_router_done,   sizeof(int32_t)));
    HIP_CHECK(hipMemset(eng->d_router_done, 0,          sizeof(int32_t)));
    HIP_CHECK(hipMalloc((void **)&eng->d_route_ids,     4 * sizeof(int32_t)));
    HIP_CHECK(hipMalloc((void **)&eng->d_route_wts,     4 * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_moe_act,       5 * hp->n_ff_exp * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_moe_act_q8,    (5 * hp->n_ff_exp / 32) * sizeof(strix_q8_block)));
    HIP_CHECK(hipMalloc((void **)&eng->d_logits,        hp->n_vocab * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_part_val,      256 * sizeof(float)));
    HIP_CHECK(hipMalloc((void **)&eng->d_part_idx,      256 * sizeof(int32_t)));
    HIP_CHECK(hipMalloc((void **)&eng->d_out_tokens,    (size_t)(max_ctx ? max_ctx : 1) * sizeof(int32_t)));
    eng->massive.vram_alloc_bytes += eng->vram_kv_bytes;

    HIP_CHECK(hipStreamBeginCapture(eng->stream, hipStreamCaptureModeGlobal));
    if (enqueue_decode_forward(eng, eng->stream, 1, 1) != 0) return -1;
    HIP_CHECK(hipStreamEndCapture(eng->stream, &eng->decode_graph));
    HIP_CHECK(hipGraphInstantiate(&eng->decode_graph_exec, eng->decode_graph, NULL, NULL, 0));

    HIP_CHECK(hipStreamBeginCapture(eng->stream, hipStreamCaptureModeGlobal));
    if (enqueue_decode_forward(eng, eng->stream, 0, 0) != 0) return -1;
    HIP_CHECK(hipStreamEndCapture(eng->stream, &eng->prefill1_graph));
    HIP_CHECK(hipGraphInstantiate(&eng->prefill1_graph_exec, eng->prefill1_graph, NULL, NULL, 0));
    eng->graphs_ready = 1;
    if (strix_glm_prefill_init(eng, kernel_dir, 256) != 0) return -1;

    double dt = now_s() - t0;
    printf("[strix-metal] Loaded & repacked %.2f GiB VRAM weights (host-spill=%.2f GiB, %u tensors) + %.1f MiB F16 KV cache + captured asm+v3 hipGraph in %.2f s\n",
           eng->vram_weights_bytes / (1024.0*1024.0*1024.0),
           eng->massive.host_alloc_bytes / (1024.0*1024.0*1024.0),
           eng->massive.spilled_tensors,
           eng->vram_kv_bytes / (1024.0*1024.0), dt);
    return 0;
}

int strix_glm_step_decode(strix_glm_engine *eng, int use_graph) {
    if (strix_hw_watchdog_poll(&eng->massive, 92.0f) != 0) return -1;
    if (use_graph && eng->graphs_ready) {
        HIP_CHECK(hipGraphLaunch(eng->decode_graph_exec, eng->stream));
    } else {
        if (enqueue_decode_forward(eng, eng->stream, 1, 1) != 0) return -1;
    }
    return 0;
}

int strix_glm_step_kv_only(strix_glm_engine *eng, int32_t tok_id, int32_t pos, int use_graph) {
    strix_decode_state s = { tok_id, pos, (int32_t)eng->max_ctx, 0 };
    HIP_CHECK(hipMemcpyAsync(eng->d_state, &s, sizeof(s), hipMemcpyHostToDevice, eng->stream));
    if (use_graph && eng->graphs_ready) {
        HIP_CHECK(hipGraphLaunch(eng->prefill1_graph_exec, eng->stream));
    } else {
        if (enqueue_decode_forward(eng, eng->stream, 0, 0) != 0) return -1;
    }
    return 0;
}

void strix_glm_profile_decode(strix_glm_engine *eng, int32_t tok_id, int32_t pos) {
    const strix_hparams *hp = &eng->hp;
    uint32_t emb = hp->n_embd;
    float eps = hp->rms_eps;
    float exp_scale = hp->expert_weight_scale;
    float *null_f32 = NULL;
    uint32_t qkv_N = hp->q_lora_rank + hp->kv_lora_rank + hp->rope_dim;
    uint32_t qb_N  = hp->n_head * hp->head_dim;
    uint32_t vout_nblk = qb_N / 32;
    uint32_t dense_N = hp->n_ff;
    uint32_t dense_nblk = dense_N / 32;
    uint32_t exp_N = hp->n_ff_exp;
    uint32_t moe_nblk = (5 * exp_N) / 32;
    uint32_t V = hp->n_vocab;
    uint32_t wr0 = 0;

    strix_decode_state s = { tok_id, pos, (int32_t)eng->max_ctx, 0 };
    HIP_CHECK_V(hipMemcpy(eng->d_state, &s, sizeof(s), hipMemcpyHostToDevice));
    HIP_CHECK_V(hipDeviceSynchronize());

    enum {
        ST_EMBED, ST_NORM_A, ST_QKVA, ST_POSTA, ST_QB, ST_QPREP, ST_KB,
        ST_ATTN, ST_VB_Q8, ST_OPROJ, ST_ROUTER, ST_DENSE,
        ST_MOE_GU, ST_MOE_DN, ST_LMHEAD, ST_ARGMAX, ST_COUNT
    };
    const char *names[ST_COUNT] = {
        "embed_q4k", "attn_norm_q8", "qkv_a_b64", "post_a_rope_kv", "q_b_b64", "q_prep_rope",
        "k_b_b64", "mla_1stage_q8", "vb_b64+q8", "o_proj_b64_res", "norm+router+k4", "layer0_dense",
        "moe_5exp_gu_b64", "moe_5exp_dn_b64", "lm_head_q6k", "argmax_step"
    };
    double acc_ms[ST_COUNT] = {0};

    hipEvent_t ev0, ev1;
    HIP_CHECK_V(hipEventCreate(&ev0));
    HIP_CHECK_V(hipEventCreate(&ev1));
    #define T_BEGIN() HIP_CHECK_V(hipEventRecord(ev0, eng->stream))
    #define T_END(idx) do { float _ms=0; HIP_CHECK_V(hipEventRecord(ev1, eng->stream)); HIP_CHECK_V(hipEventSynchronize(ev1)); HIP_CHECK_V(hipEventElapsedTime(&_ms, ev0, ev1)); acc_ms[idx] += _ms; } while(0)

    T_BEGIN();
    { void *a[] = { &eng->w_emb.d_qs, &eng->w_emb.d_meta, &eng->d_state, &eng->d_x, &emb };
      HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_embed_q4k, emb/256,1,1, 32,1,1, 0, eng->stream, a, NULL)); }
    T_END(ST_EMBED);

    for (uint32_t l = 0; l < hp->n_layer; l++) {
        strix_glm_layer *ly = &eng->layers[l];
        uint16_t *kv_layer = eng->d_kv_cache + (uint64_t)l * eng->max_ctx * 576;

        T_BEGIN();
        { uint32_t qkv_f4 = qkv_N / 4; void *a[] = { &eng->d_x, &ly->d_attn_norm, &eng->d_xq, &eng->d_qkv_a, &emb, &qkv_f4, &eps };
          HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_rmsnorm_q8_zero, 1,1,1, 256,1,1, 0, eng->stream, a, NULL)); }
        T_END(ST_NORM_A);

        T_BEGIN();
        { void *a[] = { &ly->w_qkv_a.d_qs, &ly->w_qkv_a.d_d, &eng->d_xq, &eng->d_qkv_a, &qkv_N };
          HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_gemv_q8_b64, (qkv_N+1)/2, 4, 1, 64,1,1, 0, eng->stream, a, NULL)); }
        T_END(ST_QKVA);

        T_BEGIN();
        { void *a[] = { &eng->d_qkv_a, &ly->d_q_a_norm, &ly->d_kv_a_norm, &eng->d_rope_inv, &eng->d_state, &eng->d_qa_q8, &kv_layer, &eps };
          HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_mla_post_a, 2,1,1, 256,1,1, 0, eng->stream, a, NULL)); }
        T_END(ST_POSTA);

        T_BEGIN();
        { void *a[] = { &ly->w_q_b.d_qs, &ly->w_q_b.d_d, &eng->d_qa_q8, &eng->d_q };
          HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_mla_qb_b64, qb_N/8,1,1, 64,1,1, 0, eng->stream, a, NULL)); }
        T_END(ST_QB);

        T_BEGIN();
        { void *a[] = { &eng->d_q, &eng->d_rope_inv, &eng->d_state, &eng->d_qnope_q8, &eng->d_q_abs };
          HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_mla_q_prep, hp->n_head,1,1, 256,1,1, 0, eng->stream, a, NULL)); }
        T_END(ST_QPREP);

        T_BEGIN();
        { void *a[] = { &ly->w_k_b.d_qs, &ly->w_k_b.d_d, &eng->d_qnope_q8, &eng->d_q_abs };
          HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_mla_kb_b64, 512/8, hp->n_head, 1, 64,1,1, 0, eng->stream, a, NULL)); }
        T_END(ST_KB);

        T_BEGIN();
        { void *a1[] = { &eng->d_q_abs, &kv_layer, &eng->d_state, &eng->d_split_out, &eng->d_split_ml };
          HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_mla_flash_split4, hp->n_head, 4, 1, 128,1,1, 0, eng->stream, a1, NULL));
          void *a2[] = { &eng->d_split_out, &eng->d_split_ml, &eng->d_ctx_q8 };
          HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_mla_flash_red, hp->n_head, 1, 1, 256,1,1, 0, eng->stream, a2, NULL)); }
        T_END(ST_ATTN);

        T_BEGIN();
        { void *a1[] = { &ly->w_v_b.d_qs, &ly->w_v_b.d_d, &eng->d_ctx_q8, &eng->d_vout };
          HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_mla_vb_b64, 256/2, hp->n_head, 1, 64,1,1, 0, eng->stream, a1, NULL));
          void *a2[] = { &eng->d_vout, &eng->d_vout_q8, &vout_nblk };
          HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_quant_x, vout_nblk, 1, 1, 32,1,1, 0, eng->stream, a2, NULL)); }
        T_END(ST_VB_Q8);

        T_BEGIN();
        { void *a[] = { &ly->w_o.d_qs, &ly->w_o.d_meta, &eng->d_vout_q8, &eng->d_x, &emb };
          HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_gemv_q4k_res_b64, emb/2, 5, 1, 64,1,1, 0, eng->stream, a, NULL)); }
        T_END(ST_OPROJ);

        if (!ly->is_moe) {
            T_BEGIN();
            { void *na[] = { &eng->d_x, &ly->d_ffn_norm, &eng->d_xq, &null_f32, &emb, &eps };
              HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_rmsnorm_q8, 1,1,1, 256,1,1, 0, eng->stream, na, NULL));
              void *gu[] = { &ly->w_ffn_gate.d_qs, &ly->w_ffn_gate.d_meta, &ly->w_ffn_up.d_qs, &ly->w_ffn_up.d_meta, &eng->d_xq, &eng->d_dense_act, &dense_N, &emb };
              HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_gemv_q4k_gu_swiglu, dense_N/4, 1, 1, 128,1,1, 0, eng->stream, gu, NULL));
              void *qa[] = { &eng->d_dense_act, &eng->d_dense_q8, &dense_nblk };
              HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_quant_x, dense_nblk, 1, 1, 32,1,1, 0, eng->stream, qa, NULL));
              void *dn[] = { &ly->w_ffn_down.d_ql, &ly->w_ffn_down.d_qh, &ly->w_ffn_down.d_scales, &ly->w_ffn_down.d_d, &eng->d_dense_q8, &eng->d_x, &emb, &dense_N };
              HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_gemv_q6k_res_b64, emb/2, 1, 1, 64,1,1, 0, eng->stream, dn, NULL)); }
            T_END(ST_DENSE);
        } else {
            T_BEGIN();
            { void *rf[] = { &eng->d_x, &ly->d_ffn_norm, &ly->d_router_w, &ly->d_router_bias,
                             &eng->d_xq, &eng->d_router_logits, &eng->d_router_done,
                             &eng->d_route_ids, &eng->d_route_wts, &eps, &exp_scale };
              HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_fused_ffn_router, 64, 1, 1, 256,1,1, 0, eng->stream, rf, NULL)); }
            T_END(ST_ROUTER);

            T_BEGIN();
            { void *mgu[] = { &ly->w_gate_exps.d_qs, &ly->w_gate_exps.d_meta, &ly->w_up_exps.d_qs, &ly->w_up_exps.d_meta,
                              &ly->w_gate_shexp.d_qs, &ly->w_gate_shexp.d_meta, &ly->w_up_shexp.d_qs, &ly->w_up_shexp.d_meta,
                              &eng->d_route_ids, &eng->d_xq, &eng->d_moe_act, &exp_N, &emb };
              HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_moe_gu_b64, exp_N/2, 5, 1, 64,1,1, 0, eng->stream, mgu, NULL));
              void *mq[] = { &eng->d_moe_act, &eng->d_moe_act_q8, &moe_nblk };
              HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_quant_x, moe_nblk, 1, 1, 32,1,1, 0, eng->stream, mq, NULL)); }
            T_END(ST_MOE_GU);

            T_BEGIN();
            { void *mdn[] = { &ly->w_down_exps.p0, &ly->w_down_exps.p1, &ly->w_down_exps.p2, &ly->w_down_exps.p3, &ly->w_down_exps.is_q4k,
                              &ly->w_down_shexp.p0, &ly->w_down_shexp.p1, &ly->w_down_shexp.p2, &ly->w_down_shexp.p3, &ly->w_down_shexp.is_q4k,
                              &eng->d_route_ids, &eng->d_route_wts, &eng->d_moe_act_q8, &eng->d_x, &emb, &exp_N };
              HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_moe_down_b64, emb/4, 5, 1, 64,1,1, 0, eng->stream, mdn, NULL)); }
            T_END(ST_MOE_DN);
        }
    }

    T_BEGIN();
    { void *na[] = { &eng->d_x, &eng->d_output_norm, &eng->d_xq, &null_f32, &emb, &eps };
      HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_rmsnorm_q8, 1,1,1, 256,1,1, 0, eng->stream, na, NULL));
      void *lm[] = { &eng->w_output.d_ql, &eng->w_output.d_qh, &eng->w_output.d_scales, &eng->w_output.d_d, &eng->d_xq, &eng->d_logits, &V, &emb };
      HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_gemv_q6k_b64, (V+1)/2, 1, 1, 64,1,1, 0, eng->stream, lm, NULL)); }
    T_END(ST_LMHEAD);

    T_BEGIN();
    { void *a1[] = { &eng->d_logits, &eng->d_part_val, &eng->d_part_idx, &V };
      HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_argmax1, 256, 1, 1, 256,1,1, 0, eng->stream, a1, NULL));
      void *a2[] = { &eng->d_part_val, &eng->d_part_idx, &eng->d_state, &eng->d_out_tokens, &wr0 };
      HIP_CHECK_V(hipModuleLaunchKernel(eng->fn_argmax2, 1, 1, 1, 256,1,1, 0, eng->stream, a2, NULL)); }
    T_END(ST_ARGMAX);

    #undef T_BEGIN
    #undef T_END
    hipEventDestroy(ev0);
    hipEventDestroy(ev1);

    double total = 0.0;
    for (int i = 0; i < ST_COUNT; i++) total += acc_ms[i];
    printf("\n=== Per-Stage Decode Profile v3 (pos=%d, sum=%.3f ms -> %.2f tok/s) ===\n", pos, total, 1000.0 / total);
    for (int i = 0; i < ST_COUNT; i++) {
        printf("  %-18s : %6.3f ms (%5.1f%%)\n", names[i], acc_ms[i], 100.0 * acc_ms[i] / total);
    }
}

void strix_glm_free(strix_glm_engine *eng) {
    if (!eng) return;
    if (eng->stream) hipStreamSynchronize(eng->stream);

    if (eng->graphs_ready) {
        hipGraphExecDestroy(eng->decode_graph_exec);
        hipGraphDestroy(eng->decode_graph);
        hipGraphExecDestroy(eng->prefill1_graph_exec);
        hipGraphDestroy(eng->prefill1_graph);
    }

    // 1. Top-level weights
    strix_massive_free_planes(eng->w_emb.d_qs, eng->w_emb.d_meta, NULL, NULL, 0);
    strix_massive_free_ptr(eng->d_output_norm, 0);
    strix_massive_free_planes(eng->w_output.d_ql, eng->w_output.d_qh, eng->w_output.d_scales, eng->w_output.d_d, 0);

    // 2. Per-layer weights (norms, MLA projections, dense/MoE/shexp + host-spilled planes)
    if (eng->layers) {
        for (uint32_t l = 0; l < eng->hp.n_layer; l++) {
            strix_glm_layer *ly = &eng->layers[l];
            strix_massive_free_ptr(ly->d_attn_norm, 0);
            strix_massive_free_ptr(ly->d_q_a_norm, 0);
            strix_massive_free_ptr(ly->d_kv_a_norm, 0);
            strix_massive_free_ptr(ly->d_ffn_norm, 0);

            strix_massive_free_planes(ly->w_qkv_a.d_qs, ly->w_qkv_a.d_d, NULL, NULL, 0);
            strix_massive_free_planes(ly->w_q_b.d_qs, ly->w_q_b.d_d, NULL, NULL, 0);
            strix_massive_free_planes(ly->w_k_b.d_qs, ly->w_k_b.d_d, NULL, NULL, 0);
            strix_massive_free_planes(ly->w_v_b.d_qs, ly->w_v_b.d_d, NULL, NULL, 0);
            strix_massive_free_planes(ly->w_o.d_qs, ly->w_o.d_meta, NULL, NULL, 0);

            strix_massive_free_planes(ly->w_ffn_gate.d_qs, ly->w_ffn_gate.d_meta, NULL, NULL, 0);
            strix_massive_free_planes(ly->w_ffn_up.d_qs, ly->w_ffn_up.d_meta, NULL, NULL, 0);
            strix_massive_free_planes(ly->w_ffn_down.d_ql, ly->w_ffn_down.d_qh, ly->w_ffn_down.d_scales, ly->w_ffn_down.d_d, 0);

            strix_massive_free_ptr(ly->d_router_w, 0);
            strix_massive_free_ptr(ly->d_router_bias, 0);
            strix_massive_free_planes(ly->w_gate_exps.d_qs, ly->w_gate_exps.d_meta, NULL, NULL, ly->gate_exps_in_host);
            strix_massive_free_planes(ly->w_up_exps.d_qs, ly->w_up_exps.d_meta, NULL, NULL, ly->up_exps_in_host);
            strix_massive_free_planes(ly->w_down_exps.p0, ly->w_down_exps.p1, ly->w_down_exps.p2, ly->w_down_exps.p3, ly->w_down_exps.in_host);
            strix_massive_free_planes(ly->w_gate_shexp.d_qs, ly->w_gate_shexp.d_meta, NULL, NULL, 0);
            strix_massive_free_planes(ly->w_up_shexp.d_qs, ly->w_up_shexp.d_meta, NULL, NULL, 0);
            strix_massive_free_planes(ly->w_down_shexp.p0, ly->w_down_shexp.p1, ly->w_down_shexp.p2, ly->w_down_shexp.p3, ly->w_down_shexp.in_host);
        }
        free(eng->layers);
    }

    // 3. RoPE & KV cache
    strix_massive_free_ptr(eng->d_rope_inv, 0);
    strix_massive_free_ptr(eng->d_kv_cache, 0);

    // 4. All prefill scratch buffers (d_pf_*)
    strix_massive_free_ptr(eng->d_pf_tokens, 0);
    strix_massive_free_ptr(eng->d_pf_x, 0);
    strix_massive_free_ptr(eng->d_pf_xq, 0);
    strix_massive_free_ptr(eng->d_pf_fnorm, 0);
    strix_massive_free_ptr(eng->d_pf_qkv, 0);
    strix_massive_free_ptr(eng->d_pf_qa_q8, 0);
    strix_massive_free_ptr(eng->d_pf_q, 0);
    strix_massive_free_ptr(eng->d_pf_qnope_q8, 0);
    strix_massive_free_ptr(eng->d_pf_q_abs, 0);
    strix_massive_free_ptr(eng->d_pf_ctx_q8, 0);
    strix_massive_free_ptr(eng->d_pf_vout, 0);
    strix_massive_free_ptr(eng->d_pf_vout_q8, 0);
    strix_massive_free_ptr(eng->d_pf_dense_act, 0);
    strix_massive_free_ptr(eng->d_pf_dense_q8, 0);
    strix_massive_free_ptr(eng->d_pf_r_ids, 0);
    strix_massive_free_ptr(eng->d_pf_r_wts, 0);
    strix_massive_free_ptr(eng->d_pf_tiles, 0);
    strix_massive_free_ptr(eng->d_pf_ntiles, 0);
    strix_massive_free_ptr(eng->d_pf_sh_act, 0);
    strix_massive_free_ptr(eng->d_pf_sh_q8, 0);
    strix_massive_free_ptr(eng->d_pf_pair_act, 0);
    strix_massive_free_ptr(eng->d_pf_pair_q8, 0);
    strix_massive_free_ptr(eng->d_pf_pair_dn, 0);

    // 5. All decode scratch & deterministic split-K buffers
    strix_massive_free_ptr(eng->d_qkv_part4, 0);
    strix_massive_free_ptr(eng->d_oproj_part5, 0);
    strix_massive_free_ptr(eng->d_moe_part5, 0);
    strix_massive_free_ptr(eng->d_state, 0);
    strix_massive_free_ptr(eng->d_fnorm, 0);
    strix_massive_free_ptr(eng->d_x, 0);
    strix_massive_free_ptr(eng->d_xq, 0);
    strix_massive_free_ptr(eng->d_qkv_a, 0);
    strix_massive_free_ptr(eng->d_qa_q8, 0);
    strix_massive_free_ptr(eng->d_q, 0);
    strix_massive_free_ptr(eng->d_qnope_q8, 0);
    strix_massive_free_ptr(eng->d_q_abs, 0);
    strix_massive_free_ptr(eng->d_split_out, 0);
    strix_massive_free_ptr(eng->d_split_ml, 0);
    strix_massive_free_ptr(eng->d_ctx_q8, 0);
    strix_massive_free_ptr(eng->d_vout, 0);
    strix_massive_free_ptr(eng->d_vout_q8, 0);
    strix_massive_free_ptr(eng->d_dense_act, 0);
    strix_massive_free_ptr(eng->d_dense_q8, 0);
    strix_massive_free_ptr(eng->d_router_logits, 0);
    strix_massive_free_ptr(eng->d_router_done, 0);
    strix_massive_free_ptr(eng->d_route_ids, 0);
    strix_massive_free_ptr(eng->d_route_wts, 0);
    strix_massive_free_ptr(eng->d_moe_act, 0);
    strix_massive_free_ptr(eng->d_moe_act_q8, 0);
    strix_massive_free_ptr(eng->d_logits, 0);
    strix_massive_free_ptr(eng->d_part_val, 0);
    strix_massive_free_ptr(eng->d_part_idx, 0);
    strix_massive_free_ptr(eng->d_out_tokens, 0);

    // 6. Stream & ALL 4 HIP modules
    if (eng->stream) hipStreamDestroy(eng->stream);
    if (eng->mod_prefill) hipModuleUnload(eng->mod_prefill);
    if (eng->mod_fast)    hipModuleUnload(eng->mod_fast);
    if (eng->mod_asm)     hipModuleUnload(eng->mod_asm);
    if (eng->mod_hip)     hipModuleUnload(eng->mod_hip);

    strix_gguf_close(&eng->gguf);
    memset(eng, 0, sizeof(*eng));
}
