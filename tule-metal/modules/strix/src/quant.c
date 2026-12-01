#include "strix_quant.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) || defined(_M_X64)
#define STRIX_NO_AVX512 __attribute__((noinline, target("no-avx512f")))
#else
#define STRIX_NO_AVX512 __attribute__((noinline))
#endif

static const int8_t k_mxfp4_vals[16]  = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
static const int8_t k_iq4nl_vals[16]  = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

float strix_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, sizeof(out));
    return out;
}

uint16_t strix_fp32_to_fp16(float x) {
    uint32_t f;
    memcpy(&f, &x, sizeof(f));
    uint32_t sign = (f >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}

float strix_bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float out;
    memcpy(&out, &u, sizeof(out));
    return out;
}

uint16_t strix_fp32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

void strix_quantize_x_q8_ref(const float *x, strix_q8_block *dst, size_t n_floats) {
    size_t nb = n_floats / 32;
    for (size_t b = 0; b < nb; b++) {
        const float *xb = x + b * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) {
            float a = fabsf(xb[i]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
        int32_t sum0 = 0, sum1 = 0;
        for (int i = 0; i < 32; i++) {
            int32_t q = (int32_t)lrintf(xb[i] * inv_d);
            if (q > 127) q = 127;
            if (q < -127) q = -127;
            dst[b].qs[i] = (int8_t)q;
            if (i < 16) sum0 += q;
            else        sum1 += q;
        }
        dst[b].d    = d;
        dst[b].s0   = d * (float)sum0;
        dst[b].s1   = d * (float)sum1;
        dst[b]._pad = 0.0f;
    }
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j]     >> 6) << 4);
    }
}

void strix_dequant_q8_0_ref(const void *src, float *dst, size_t n) {
    const gguf_block_q8_0 *b = (const gguf_block_q8_0 *)src;
    size_t nb = n / 32;
    for (size_t i = 0; i < nb; i++) {
        float d = strix_fp16_to_fp32(b[i].d);
        for (int j = 0; j < 32; j++) dst[i * 32 + j] = b[i].qs[j] * d;
    }
}

void strix_dequant_q4_k_ref(const void *src, float *dst, size_t n) {
    const gguf_block_q4_K *b = (const gguf_block_q4_K *)src;
    size_t nb = n / 256;
    for (size_t i = 0; i < nb; i++) {
        float d = strix_fp16_to_fp32(b[i].d);
        float dmin = strix_fp16_to_fp32(b[i].dmin);
        const uint8_t *q = b[i].qs;
        float *y = dst + i * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(is + 0, b[i].scales, &sc1, &m1);
            get_scale_min_k4(is + 1, b[i].scales, &sc2, &m2);
            float d1 = d * sc1, min1 = dmin * m1;
            float d2 = d * sc2, min2 = dmin * m2;
            for (int l = 0; l < 32; l++) y[l]      = d1 * (q[l] & 0xF) - min1;
            for (int l = 0; l < 32; l++) y[l + 32] = d2 * (q[l] >> 4)  - min2;
            y += 64; q += 32; is += 2;
        }
    }
}

void strix_dequant_q6_k_ref(const void *src, float *dst, size_t n) {
    const gguf_block_q6_K *b = (const gguf_block_q6_K *)src;
    size_t nb = n / 256;
    for (size_t i = 0; i < nb; i++) {
        float d = strix_fp16_to_fp32(b[i].d);
        const uint8_t *ql = b[i].ql;
        const uint8_t *qh = b[i].qh;
        const int8_t  *sc = b[i].scales;
        float *y = dst + i * 256;
        for (int half = 0; half < 2; half++) {
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l +  0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

void strix_gemv_q8_0_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols) {
    const gguf_block_q8_0 *b = (const gguf_block_q8_0 *)w;
    size_t nb = n_cols / 32;
    float blk_buf[32];
    for (uint32_t r = 0; r < n_rows; r++) {
        const gguf_block_q8_0 *rb = b + (size_t)r * nb;
        double acc = 0.0;
        for (size_t i = 0; i < nb; i++) {
            strix_dequant_q8_0_ref(rb + i, blk_buf, 32);
            const float *xb = x + i * 32;
            for (int j = 0; j < 32; j++) acc += (double)blk_buf[j] * (double)xb[j];
        }
        y[r] = (float)acc;
    }
}

void strix_gemv_q4_k_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols) {
    const gguf_block_q4_K *b = (const gguf_block_q4_K *)w;
    size_t nb = n_cols / 256;
    float sb_buf[256];
    for (uint32_t r = 0; r < n_rows; r++) {
        const gguf_block_q4_K *rb = b + (size_t)r * nb;
        double acc = 0.0;
        for (size_t i = 0; i < nb; i++) {
            strix_dequant_q4_k_ref(rb + i, sb_buf, 256);
            const float *xb = x + i * 256;
            for (int j = 0; j < 256; j++) acc += (double)sb_buf[j] * (double)xb[j];
        }
        y[r] = (float)acc;
    }
}

void strix_gemv_q6_k_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols) {
    const gguf_block_q6_K *b = (const gguf_block_q6_K *)w;
    size_t nb = n_cols / 256;
    float sb_buf[256];
    for (uint32_t r = 0; r < n_rows; r++) {
        const gguf_block_q6_K *rb = b + (size_t)r * nb;
        double acc = 0.0;
        for (size_t i = 0; i < nb; i++) {
            strix_dequant_q6_k_ref(rb + i, sb_buf, 256);
            const float *xb = x + i * 256;
            for (int j = 0; j < 256; j++) acc += (double)sb_buf[j] * (double)xb[j];
        }
        y[r] = (float)acc;
    }
}

static inline float e8m0_to_f32_half_host(uint8_t e) {
    if (e < 2) return ldexpf(0.5f, (int)e - 127);
    uint32_t u = (uint32_t)(e - 1) << 23;
    float out;
    memcpy(&out, &u, sizeof(out));
    return out;
}

void strix_gemv_mxfp4_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols) {
    const gguf_block_mxfp4 *b = (const gguf_block_mxfp4 *)w;
    size_t nb = n_cols / 32;
    for (uint32_t r = 0; r < n_rows; r++) {
        const gguf_block_mxfp4 *rb = b + (size_t)r * nb;
        double acc = 0.0;
        for (size_t bi = 0; bi < nb; bi++) {
            float d = e8m0_to_f32_half_host(rb[bi].e);
            const float *xb = x + bi * 32;
            for (int j = 0; j < 16; j++) {
                uint8_t qb = rb[bi].qs[j];
                acc += (double)((float)k_mxfp4_vals[qb & 0xFu] * d) * (double)xb[j];
                acc += (double)((float)k_mxfp4_vals[qb >> 4]   * d) * (double)xb[j + 16];
            }
        }
        y[r] = (float)acc;
    }
}

void strix_gemv_q5_1_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols) {
    const gguf_block_q5_1 *b = (const gguf_block_q5_1 *)w;
    size_t nb = n_cols / 32;
    for (uint32_t r = 0; r < n_rows; r++) {
        const gguf_block_q5_1 *rb = b + (size_t)r * nb;
        double acc = 0.0;
        for (size_t bi = 0; bi < nb; bi++) {
            float d = strix_fp16_to_fp32(rb[bi].d);
            float m = strix_fp16_to_fp32(rb[bi].m);
            uint32_t qh = (uint32_t)rb[bi].qh[0] | ((uint32_t)rb[bi].qh[1] << 8) |
                          ((uint32_t)rb[bi].qh[2] << 16) | ((uint32_t)rb[bi].qh[3] << 24);
            const float *xb = x + bi * 32;
            for (int j = 0; j < 16; j++) {
                uint8_t qb = rb[bi].qs[j];
                int q0 = (qb & 0xFu) | (((qh >> j) << 4) & 0x10u);
                int q1 = (qb >> 4)   | ((qh >> (j + 12)) & 0x10u);
                acc += (double)((float)q0 * d + m) * (double)xb[j];
                acc += (double)((float)q1 * d + m) * (double)xb[j + 16];
            }
        }
        y[r] = (float)acc;
    }
}

void strix_gemv_q5_k_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols) {
    const gguf_block_q5_K *b = (const gguf_block_q5_K *)w;
    size_t nb = n_cols / 256;
    for (uint32_t r = 0; r < n_rows; r++) {
        const gguf_block_q5_K *rb = b + (size_t)r * nb;
        double acc = 0.0;
        for (size_t i = 0; i < nb; i++) {
            float d = strix_fp16_to_fp32(rb[i].d);
            float dmin = strix_fp16_to_fp32(rb[i].dmin);
            const float *xb = x + i * 256;
            for (int c = 0; c < 4; c++) {
                uint8_t sc0, m0, sc1, m1;
                get_scale_min_k4(c * 2 + 0, rb[i].scales, &sc0, &m0);
                get_scale_min_k4(c * 2 + 1, rb[i].scales, &sc1, &m1);
                for (int l = 0; l < 32; l++) {
                    uint8_t ql = rb[i].qs[c * 32 + l];
                    uint8_t qhb = rb[i].qh[l];
                    int q0 = (ql & 0xFu) + ((qhb & (1u << (c * 2)))     ? 16 : 0);
                    int q1 = (ql >> 4)   + ((qhb & (1u << (c * 2 + 1))) ? 16 : 0);
                    acc += (double)(d * (float)sc0 * (float)q0 - dmin * (float)m0) * (double)xb[c * 64 + l];
                    acc += (double)(d * (float)sc1 * (float)q1 - dmin * (float)m1) * (double)xb[c * 64 + 32 + l];
                }
            }
        }
        y[r] = (float)acc;
    }
}

void strix_gemv_q2_k_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols) {
    const gguf_block_q2_K *b = (const gguf_block_q2_K *)w;
    size_t nb = n_cols / 256;
    for (uint32_t r = 0; r < n_rows; r++) {
        const gguf_block_q2_K *rb = b + (size_t)r * nb;
        double acc = 0.0;
        for (size_t i = 0; i < nb; i++) {
            float d = strix_fp16_to_fp32(rb[i].d);
            float dm = strix_fp16_to_fp32(rb[i].dmin);
            for (int half = 0; half < 2; half++) {
                const uint8_t *q = rb[i].qs + half * 32;
                for (int s = 0; s < 4; s++) {
                    uint8_t sc0 = rb[i].scales[half * 8 + s * 2 + 0];
                    uint8_t sc1 = rb[i].scales[half * 8 + s * 2 + 1];
                    for (int l = 0; l < 16; l++) {
                        float w0 = d * (float)(sc0 & 0xFu) * (float)((q[l]      >> (s * 2)) & 3u) - dm * (float)(sc0 >> 4);
                        float w1 = d * (float)(sc1 & 0xFu) * (float)((q[l + 16] >> (s * 2)) & 3u) - dm * (float)(sc1 >> 4);
                        acc += (double)w0 * (double)x[i * 256 + half * 128 + s * 32 + l];
                        acc += (double)w1 * (double)x[i * 256 + half * 128 + s * 32 + 16 + l];
                    }
                }
            }
        }
        y[r] = (float)acc;
    }
}

void strix_gemv_q3_k_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols) {
    const gguf_block_q3_K *b = (const gguf_block_q3_K *)w;
    size_t nb = n_cols / 256;
    const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
    for (uint32_t r = 0; r < n_rows; r++) {
        const gguf_block_q3_K *rb = b + (size_t)r * nb;
        double acc = 0.0;
        for (size_t i = 0; i < nb; i++) {
            float d = strix_fp16_to_fp32(rb[i].d);
            uint32_t aux[4];
            const uint8_t *sr = rb[i].scales;
            aux[0] = (uint32_t)sr[0] | ((uint32_t)sr[1] << 8) | ((uint32_t)sr[2] << 16) | ((uint32_t)sr[3] << 24);
            aux[1] = (uint32_t)sr[4] | ((uint32_t)sr[5] << 8) | ((uint32_t)sr[6] << 16) | ((uint32_t)sr[7] << 24);
            uint32_t tmp = (uint32_t)sr[8] | ((uint32_t)sr[9] << 8) | ((uint32_t)sr[10] << 16) | ((uint32_t)sr[11] << 24);
            aux[2] = ((aux[0] >> 4) & km2) | (((tmp >> 4) & km1) << 4);
            aux[3] = ((aux[1] >> 4) & km2) | (((tmp >> 6) & km1) << 4);
            aux[0] = (aux[0] & km2) | (((tmp >> 0) & km1) << 4);
            aux[1] = (aux[1] & km2) | (((tmp >> 2) & km1) << 4);
            int8_t scs[16];
            memcpy(scs, aux, 16);

            for (int half = 0; half < 2; half++) {
                const uint8_t *q = rb[i].qs + half * 32;
                for (int s = 0; s < 4; s++) {
                    uint8_t hbit = (uint8_t)(1u << (half * 4 + s));
                    float dl0 = d * (float)((int)scs[half * 8 + s * 2 + 0] - 32);
                    float dl1 = d * (float)((int)scs[half * 8 + s * 2 + 1] - 32);
                    for (int l = 0; l < 16; l++) {
                        int qv0 = ((q[l]      >> (s * 2)) & 3) - ((rb[i].hmask[l]      & hbit) ? 0 : 4);
                        int qv1 = ((q[l + 16] >> (s * 2)) & 3) - ((rb[i].hmask[l + 16] & hbit) ? 0 : 4);
                        acc += (double)(dl0 * (float)qv0) * (double)x[i * 256 + half * 128 + s * 32 + l];
                        acc += (double)(dl1 * (float)qv1) * (double)x[i * 256 + half * 128 + s * 32 + 16 + l];
                    }
                }
            }
        }
        y[r] = (float)acc;
    }
}

void strix_gemv_q4_0_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols) {
    const gguf_block_q4_0 *b = (const gguf_block_q4_0 *)w;
    size_t nb = n_cols / 32;
    for (uint32_t r = 0; r < n_rows; r++) {
        const gguf_block_q4_0 *rb = b + (size_t)r * nb;
        double acc = 0.0;
        for (size_t bi = 0; bi < nb; bi++) {
            float d = strix_fp16_to_fp32(rb[bi].d);
            const float *xb = x + bi * 32;
            for (int j = 0; j < 16; j++) {
                uint8_t qb = rb[bi].qs[j];
                float w0 = (float)((int)(qb & 0xFu) - 8) * d;
                float w1 = (float)((int)(qb >> 4)   - 8) * d;
                acc += (double)w0 * (double)xb[j];
                acc += (double)w1 * (double)xb[j + 16];
            }
        }
        y[r] = (float)acc;
    }
}

void strix_gemv_iq4_nl_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols) {
    const gguf_block_q4_0 *b = (const gguf_block_q4_0 *)w;
    size_t nb = n_cols / 32;
    for (uint32_t r = 0; r < n_rows; r++) {
        const gguf_block_q4_0 *rb = b + (size_t)r * nb;
        double acc = 0.0;
        for (size_t bi = 0; bi < nb; bi++) {
            float d = strix_fp16_to_fp32(rb[bi].d);
            const float *xb = x + bi * 32;
            for (int j = 0; j < 16; j++) {
                uint8_t qb = rb[bi].qs[j];
                float w0 = (float)k_iq4nl_vals[qb & 0xFu] * d;
                float w1 = (float)k_iq4nl_vals[qb >> 4]   * d;
                acc += (double)w0 * (double)xb[j];
                acc += (double)w1 * (double)xb[j + 16];
            }
        }
        y[r] = (float)acc;
    }
}

void strix_gemv_bf16_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols) {
    const uint16_t *b = (const uint16_t *)w;
    for (uint32_t r = 0; r < n_rows; r++) {
        const uint16_t *row = b + (size_t)r * n_cols;
        double acc = 0.0;
        for (uint32_t c = 0; c < n_cols; c++) acc += (double)strix_bf16_to_fp32(row[c]) * (double)x[c];
        y[r] = (float)acc;
    }
}

void strix_gemv_f16_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols) {
    const uint16_t *b = (const uint16_t *)w;
    for (uint32_t r = 0; r < n_rows; r++) {
        const uint16_t *row = b + (size_t)r * n_cols;
        double acc = 0.0;
        for (uint32_t c = 0; c < n_cols; c++) acc += (double)strix_fp16_to_fp32(row[c]) * (double)x[c];
        y[r] = (float)acc;
    }
}

STRIX_NO_AVX512
void strix_repack_q8_0(const void *src, int8_t *dst_qs, uint16_t *dst_d, size_t n_blocks) {
    const gguf_block_q8_0 *b = (const gguf_block_q8_0 *)src;
    for (size_t i = 0; i < n_blocks; i++) {
        dst_d[i] = b[i].d;
        int8_t *dq = dst_qs + i * 32;
        for (int j = 0; j < 32; j++) dq[j] = b[i].qs[j];
    }
}

void strix_repack_q4_k(const void *src, uint8_t *dst_qs, uint32_t *dst_meta, size_t n_sblocks) {
    const gguf_block_q4_K *b = (const gguf_block_q4_K *)src;
    for (size_t i = 0; i < n_sblocks; i++) {
        memcpy(dst_qs + i * 128, b[i].qs, 128);
        uint64_t sc_all = 0, m_all = 0;
        for (int j = 0; j < 8; j++) {
            uint8_t sc, m;
            get_scale_min_k4(j, b[i].scales, &sc, &m);
            sc_all |= ((uint64_t)(sc & 63u)) << (j * 6);
            m_all  |= ((uint64_t)(m  & 63u)) << (j * 6);
        }
        uint32_t *m = dst_meta + i * 4;
        m[0] = (uint32_t)b[i].d | ((uint32_t)b[i].dmin << 16);
        m[1] = (uint32_t)(sc_all & 0xFFFFFFFFULL);
        m[2] = (uint32_t)((sc_all >> 32) & 0xFFFFULL) | (uint32_t)((m_all & 0xFFFFULL) << 16);
        m[3] = (uint32_t)((m_all >> 16) & 0xFFFFFFFFULL);
    }
}

void strix_repack_q6_k(const void *src, uint8_t *dst_ql, uint8_t *dst_qh, int8_t *dst_scales, uint16_t *dst_d, size_t n_sblocks) {
    const gguf_block_q6_K *b = (const gguf_block_q6_K *)src;
    for (size_t i = 0; i < n_sblocks; i++) {
        uint8_t q[256];
        const uint8_t *ql = b[i].ql;
        const uint8_t *qh = b[i].qh;
        for (int half = 0; half < 2; half++) {
            int base = half * 128;
            for (int l = 0; l < 32; l++) {
                q[base + l +  0] = (uint8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4));
                q[base + l + 32] = (uint8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4));
                q[base + l + 64] = (uint8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4));
                q[base + l + 96] = (uint8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4));
            }
            ql += 64;
            qh += 32;
        }
        uint8_t *oql = dst_ql + i * 128;
        uint8_t *oqh = dst_qh + i * 64;
        for (int g = 0; g < 8; g++) {
            const uint8_t *q0 = q + g * 32;
            const uint8_t *q1 = q + g * 32 + 16;
            uint8_t *pql = oql + g * 16;
            for (int j = 0; j < 16; j++) {
                pql[j] = (uint8_t)((q0[j] & 0xF) | ((q1[j] & 0xF) << 4));
            }
            uint8_t *pqh0 = oqh + g * 8;
            uint8_t *pqh1 = oqh + g * 8 + 4;
            for (int k = 0; k < 4; k++) {
                pqh0[k] = (uint8_t)(
                    ((q0[k +  0] >> 4) & 3)       |
                    (((q0[k +  4] >> 4) & 3) << 2) |
                    (((q0[k +  8] >> 4) & 3) << 4) |
                    (((q0[k + 12] >> 4) & 3) << 6)
                );
                pqh1[k] = (uint8_t)(
                    ((q1[k +  0] >> 4) & 3)       |
                    (((q1[k +  4] >> 4) & 3) << 2) |
                    (((q1[k +  8] >> 4) & 3) << 4) |
                    (((q1[k + 12] >> 4) & 3) << 6)
                );
            }
        }
        memcpy(dst_scales + i * 16, b[i].scales, 16);
        dst_d[i] = b[i].d;
    }
}

// ============================================================================
// CPUID-Guarded AVX-512 Dispatch Wrappers + Portable Non-AVX-512 C Fallbacks
// ============================================================================

int strix_cpu_has_avx512(void) {
    static int cached = -1;
    int v = __atomic_load_n(&cached, __ATOMIC_ACQUIRE);
    if (__builtin_expect(v >= 0, 1)) return v;
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    v = __builtin_cpu_supports("avx512f") ? 1 : 0;
#else
    v = 0;
#endif
    __atomic_store_n(&cached, v, __ATOMIC_RELEASE);
    return v;
}

STRIX_NO_AVX512
float strix_dot_f32_portable(const float *a, const float *b, size_t n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += (double)a[i + 0] * (double)b[i + 0];
        s1 += (double)a[i + 1] * (double)b[i + 1];
        s2 += (double)a[i + 2] * (double)b[i + 2];
        s3 += (double)a[i + 3] * (double)b[i + 3];
    }
    double acc = (s0 + s1) + (s2 + s3);
    for (; i < n; i++) acc += (double)a[i] * (double)b[i];
    return (float)acc;
}

STRIX_NO_AVX512
void strix_rmsnorm_f32_portable(const float *x, const float *w, float *out, size_t n, float eps) {
    if (n == 0) return;
    double ss = 0.0;
    for (size_t i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float inv_rms = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    if (w) {
        for (size_t i = 0; i < n; i++) out[i] = x[i] * inv_rms * w[i];
    } else {
        for (size_t i = 0; i < n; i++) out[i] = x[i] * inv_rms;
    }
}

float strix_avx512_dot_f32(const float *a, const float *b, size_t n) {
    if (n == 0) return 0.0f;
    if (strix_cpu_has_avx512() && strix_avx512_dot_f32_asm) {
        return strix_avx512_dot_f32_asm(a, b, n);
    }
    return strix_dot_f32_portable(a, b, n);
}

void strix_avx512_rmsnorm_f32(const float *x, const float *w, float *out, size_t n, float eps) {
    if (n == 0) return;
    if (w && strix_cpu_has_avx512() && strix_avx512_rmsnorm_f32_asm) {
        strix_avx512_rmsnorm_f32_asm(x, w, out, n, eps);
        return;
    }
    strix_rmsnorm_f32_portable(x, w, out, n, eps);
}

void strix_avx512_repack_q8_0(const void *src, int8_t *dst_qs, uint16_t *dst_d, size_t n_blocks) {
    if (n_blocks == 0) return;
    if (strix_cpu_has_avx512() && strix_avx512_repack_q8_0_asm) {
        strix_avx512_repack_q8_0_asm(src, dst_qs, dst_d, n_blocks);
        return;
    }
    strix_repack_q8_0(src, dst_qs, dst_d, n_blocks);
}
