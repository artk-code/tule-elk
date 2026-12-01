#ifndef STRIX_QUANT_H
#define STRIX_QUANT_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

// GGUF tensor types we support natively
enum strix_ggml_type {
    STRIX_TYPE_F32    = 0,
    STRIX_TYPE_F16    = 1,
    STRIX_TYPE_Q4_0   = 2,
    STRIX_TYPE_Q5_1   = 7,
    STRIX_TYPE_Q8_0   = 8,
    STRIX_TYPE_Q2_K   = 10,
    STRIX_TYPE_Q3_K   = 11,
    STRIX_TYPE_Q4_K   = 12,
    STRIX_TYPE_Q5_K   = 13,
    STRIX_TYPE_Q6_K   = 14,
    STRIX_TYPE_IQ4_NL = 20,
    STRIX_TYPE_BF16   = 30,
    STRIX_TYPE_MXFP4  = 39,
};

// Raw GGUF block layouts (packed to exact GGUF wire sizes)
typedef struct __attribute__((packed)) {
    uint16_t d;
    uint8_t  qs[16];
} gguf_block_q4_0; // 18 bytes (also wire layout for IQ4_NL)

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint16_t m;
    uint8_t  qh[4];
    uint8_t  qs[16];
} gguf_block_q5_1; // 24 bytes

typedef struct __attribute__((packed)) {
    uint16_t d;
    int8_t   qs[32];
} gguf_block_q8_0; // 34 bytes

typedef struct __attribute__((packed)) {
    uint8_t  scales[16];
    uint8_t  qs[64];
    uint16_t d;
    uint16_t dmin;
} gguf_block_q2_K; // 84 bytes

typedef struct __attribute__((packed)) {
    uint8_t  hmask[32];
    uint8_t  qs[64];
    uint8_t  scales[12];
    uint16_t d;
} gguf_block_q3_K; // 110 bytes

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
} gguf_block_q4_K; // 144 bytes

typedef struct __attribute__((packed)) {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
} gguf_block_q5_K; // 176 bytes

typedef struct __attribute__((packed)) {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
} gguf_block_q6_K; // 210 bytes

typedef struct __attribute__((packed)) {
    uint8_t  e;
    uint8_t  qs[16];
} gguf_block_mxfp4; // 17 bytes

// Unified GPU activation quant block (32 floats -> 48 bytes, 16-byte aligned)
// Supports Q8_0 (uses qs[32], d), Q4_K (uses qs[32], d, s0+s1), Q6_K (uses qs[0..15]/s0, qs[16..31]/s1, d)
typedef struct __attribute__((aligned(16))) {
    int8_t qs[32];
    float  d;
    float  s0;   // sum of x[0..15]
    float  s1;   // sum of x[16..31]
    float  _pad; // keeps 48B = 3x16B alignment
} strix_q8_block;

// Lossless GPU-repacked Q4_K matrix (EXACT 144 B/superblock, 16-byte aligned SoA)
typedef struct {
    uint32_t n_rows;
    uint32_t n_cols; // multiple of 256
    void    *d_qs;
    void    *d_meta;
} strix_q4k_mat;

// Lossless GPU-repacked Q6_K matrix (EXACT 210 B/superblock, 16-byte aligned SoA)
typedef struct {
    uint32_t n_rows;
    uint32_t n_cols; // multiple of 256
    void    *d_ql;
    void    *d_qh;
    void    *d_scales;
    void    *d_d;
} strix_q6k_mat;

// Lossless GPU-repacked Q8_0 matrix (EXACT 34 B/block, 32-byte aligned qs)
typedef struct {
    uint32_t n_rows;
    uint32_t n_cols; // multiple of 32
    void    *d_qs;
    void    *d_d;
} strix_q8_0_mat;

// FP16 / BF16 <-> FP32 helpers
float    strix_fp16_to_fp32(uint16_t h);
uint16_t strix_fp32_to_fp16(float f);
float    strix_bf16_to_fp32(uint16_t b);
uint16_t strix_fp32_to_bf16(float f);

// Host activation quantizer matching GPU strix_quantize_x_q8 / wave32_store_q8_block
void strix_quantize_x_q8_ref(const float *x, strix_q8_block *dst, size_t n_floats);

// Exact CPU FP64 reference dequantization & matvec (ground truth for TDD)
void strix_dequant_q8_0_ref(const void *src, float *dst, size_t n);
void strix_dequant_q4_k_ref(const void *src, float *dst, size_t n);
void strix_dequant_q6_k_ref(const void *src, float *dst, size_t n);

void strix_gemv_q8_0_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols);
void strix_gemv_q4_k_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols);
void strix_gemv_q6_k_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols);

void strix_gemv_mxfp4_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols);
void strix_gemv_q5_1_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols);
void strix_gemv_q5_k_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols);
void strix_gemv_q2_k_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols);
void strix_gemv_q3_k_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols);
void strix_gemv_q4_0_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols);
void strix_gemv_iq4_nl_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols);
void strix_gemv_bf16_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols);
void strix_gemv_f16_ref(const void *w, const float *x, float *y, uint32_t n_rows, uint32_t n_cols);

// Lossless host repacking (raw GGUF -> GPU SoA layout; portable C)
void strix_repack_q8_0(const void *src, int8_t *dst_qs, uint16_t *dst_d, size_t n_blocks);
void strix_repack_q4_k(const void *src, uint8_t *dst_qs, uint32_t *dst_meta, size_t n_sblocks);
void strix_repack_q6_k(const void *src, uint8_t *dst_ql, uint8_t *dst_qh, int8_t *dst_scales, uint16_t *dst_d, size_t n_sblocks);

// Raw bare-metal x86-64 AVX-512 assembly entrypoints (src/host_avx512.S)
void  strix_avx512_repack_q8_0_asm(const void *src, int8_t *dst_qs, uint16_t *dst_d, size_t n_blocks) __attribute__((weak));
void  strix_avx512_rmsnorm_f32_asm(const float *x, const float *w, float *out, size_t n, float eps) __attribute__((weak));
float strix_avx512_dot_f32_asm(const float *a, const float *b, size_t n) __attribute__((weak));

// Portable non-AVX-512 C fallbacks & cached CPUID check
int   strix_cpu_has_avx512(void);
float strix_dot_f32_portable(const float *a, const float *b, size_t n);
void  strix_rmsnorm_f32_portable(const float *x, const float *w, float *out, size_t n, float eps);

// CPUID-guarded SIMD wrappers (auto-dispatch to AVX-512 asm or portable C fallback)
void  strix_avx512_repack_q8_0(const void *src, int8_t *dst_qs, uint16_t *dst_d, size_t n_blocks);
void  strix_avx512_rmsnorm_f32(const float *x, const float *w, float *out, size_t n, float eps);
float strix_avx512_dot_f32(const float *a, const float *b, size_t n);

#ifdef __cplusplus
}
#endif
#endif
