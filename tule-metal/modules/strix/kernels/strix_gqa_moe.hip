#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

enum strix_dtype {
    DTYPE_F32   = 0,
    DTYPE_F16   = 1,
    DTYPE_Q4_0  = 2,
    DTYPE_Q5_1  = 7,
    DTYPE_Q8_0  = 8,
    DTYPE_Q2_K  = 10,
    DTYPE_Q3_K  = 11,
    DTYPE_Q4_K  = 12,
    DTYPE_Q5_K  = 13,
    DTYPE_Q6_K  = 14,
    DTYPE_IQ4_NL= 20,
    DTYPE_BF16  = 30,
    DTYPE_MXFP4 = 39,
};

struct __attribute__((aligned(16))) strix_q8_block {
    int8_t qs[32];
    float  d;
    float  s0;
    float  s1;
    float  _pad;
};

struct strix_decode_state {
    int32_t token_id;
    int32_t pos;
    int32_t max_ctx;
    int32_t step;
};

struct __attribute__((packed)) raw_q4_0  { uint16_t d; uint8_t qs[16]; };
struct __attribute__((packed)) raw_q5_1  { uint16_t d; uint16_t m; uint8_t qh[4]; uint8_t qs[16]; };
struct __attribute__((packed)) raw_q8_0  { uint16_t d; int8_t qs[32]; };
struct __attribute__((packed)) raw_q2_K  { uint8_t scales[16]; uint8_t qs[64]; uint16_t d; uint16_t dmin; };
struct __attribute__((packed)) raw_q3_K  { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; };
struct __attribute__((packed)) raw_q4_K  { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qs[128]; };
struct __attribute__((packed)) raw_q5_K  { uint16_t d; uint16_t dmin; uint8_t scales[12]; uint8_t qh[32]; uint8_t qs[128]; };
struct __attribute__((packed)) raw_q6_K  { uint8_t ql[128]; uint8_t qh[64]; int8_t scales[16]; uint16_t d; };
struct __attribute__((packed)) raw_mxfp4 { uint8_t e; uint8_t qs[16]; };

__constant__ int8_t c_kvalues_fp4[16]   = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
__constant__ int8_t c_kvalues_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

static __device__ __forceinline__ int32_t v_dot4_i8(uint32_t a, uint32_t b, int32_t c) {
    int32_t res = c;
    asm volatile("v_dot4_i32_i8 %0, %1, %2, %0" : "+v"(res) : "v"(a), "v"(b));
    return res;
}

static __device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
    return v;
}

static __device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    return v;
}

static __device__ __forceinline__ float half_to_f32(uint16_t h) {
    __half hh;
    *reinterpret_cast<uint16_t*>(&hh) = h;
    return __half2float(hh);
}

static __device__ __forceinline__ uint16_t f32_to_half(float x) {
    __half hh = __float2half(x);
    return *reinterpret_cast<uint16_t*>(&hh);
}

static __device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

static __device__ __forceinline__ float e8m0_to_f32_half(uint8_t e) {
    if (e < 2) return ldexpf(0.5f, (int)e - 127);
    return __uint_as_float((uint32_t)(e - 1) << 23);
}

static __device__ __forceinline__ void get_sc_min_k4_dev(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63; *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j]     >> 6) << 4);
    }
}

static __device__ __forceinline__ float gelu_tanh(float x) {
    const float k0 = 0.7978845608028654f, k1 = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k0 * x * fmaf(k1, x * x, 1.0f)));
}

static __device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ void wave32_store_q8_block(float v, strix_q8_block* dst, uint32_t lane) {
    float amax = wave32_max(fabsf(v));
    float d = amax / 127.0f;
    float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    dst->qs[lane] = (int8_t)q;
    int32_t qs = q;
    qs += __shfl_xor(qs, 1, 32); qs += __shfl_xor(qs, 2, 32);
    qs += __shfl_xor(qs, 4, 32); qs += __shfl_xor(qs, 8, 32);
    if (lane == 0)       { dst->d = d; dst->s0 = d * (float)qs; dst->_pad = 0.0f; }
    else if (lane == 16) { dst->s1 = d * (float)qs; }
}

static __device__ __forceinline__ size_t row_bytes_for_type(uint32_t dtype, uint32_t K) {
    switch (dtype) {
        case DTYPE_F32:   return (size_t)K * 4;
        case DTYPE_F16:
        case DTYPE_BF16:  return (size_t)K * 2;
        case DTYPE_Q4_0:
        case DTYPE_IQ4_NL:return (size_t)(K / 32) * 18;
        case DTYPE_Q5_1:  return (size_t)(K / 32) * 24;
        case DTYPE_Q8_0:  return (size_t)(K / 32) * 34;
        case DTYPE_MXFP4: return (size_t)(K / 32) * 17;
        case DTYPE_Q2_K:  return (size_t)(K / 256) * 84;
        case DTYPE_Q3_K:  return (size_t)(K / 256) * 110;
        case DTYPE_Q4_K:  return (size_t)(K / 256) * 144;
        case DTYPE_Q5_K:  return (size_t)(K / 256) * 176;
        case DTYPE_Q6_K:  return (size_t)(K / 256) * 210;
        default: return 0;
    }
}

// =========================================================================
// FAST HARDWARE v_dot4_i32_i8 DOT PRODUCTS ON RAW / REPACKED WEIGHTS!
// =========================================================================

// Fast Q5_1 wave32 dot product using v_dot4_i32_i8! (1 lane = 1 32-weight block = 32 blocks/1024 weights per Wave32 step!)
// Note: raw_q5_1 is 24 bytes (8-byte aligned -> qs[16] is 8-byte aligned, two uint2 loads = 4 u32 words!)
static __device__ __forceinline__ float q5_1_vdot4_wave32(
    const raw_q5_1* __restrict__ row_b,
    const strix_q8_block* __restrict__ xq,
    uint32_t nb,
    uint32_t lane)
{
    float acc = 0.0f;
    for (uint32_t b_base = 0; b_base < nb; b_base += 32) {
        uint32_t bi = b_base + lane;
        if (bi < nb) {
            const raw_q5_1& blk = row_b[bi];
            float d = half_to_f32(blk.d);
            float m = half_to_f32(blk.m);
            uint32_t qh;
            __builtin_memcpy(&qh, blk.qh, 4);
            uint32_t qs0, qs1, qs2, qs3;
            __builtin_memcpy(&qs0, blk.qs +  0, 4);
            __builtin_memcpy(&qs1, blk.qs +  4, 4);
            __builtin_memcpy(&qs2, blk.qs +  8, 4);
            __builtin_memcpy(&qs3, blk.qs + 12, 4);

            // Extract 5th bit for elements 0..15 (bits 0..15 of qh) and 16..31 (bits 16..31 of qh) into bit 4 (0x10) of each byte!
            auto expand4_b4 = [](uint32_t bits4) -> uint32_t {
                return ((bits4 & 1u) << 4) | ((bits4 & 2u) << 11) | ((bits4 & 4u) << 18) | ((bits4 & 8u) << 25);
            };
            uint32_t lo0 = (qs0 & 0x0F0F0F0Fu) | expand4_b4(qh >> 0);
            uint32_t lo1 = (qs1 & 0x0F0F0F0Fu) | expand4_b4(qh >> 4);
            uint32_t lo2 = (qs2 & 0x0F0F0F0Fu) | expand4_b4(qh >> 8);
            uint32_t lo3 = (qs3 & 0x0F0F0F0Fu) | expand4_b4(qh >> 12);

            uint32_t hi0 = ((qs0 >> 4) & 0x0F0F0F0Fu) | expand4_b4(qh >> 16);
            uint32_t hi1 = ((qs1 >> 4) & 0x0F0F0F0Fu) | expand4_b4(qh >> 20);
            uint32_t hi2 = ((qs2 >> 4) & 0x0F0F0F0Fu) | expand4_b4(qh >> 24);
            uint32_t hi3 = ((qs3 >> 4) & 0x0F0F0F0Fu) | expand4_b4(qh >> 28);

            const strix_q8_block& xb = xq[bi];
            u32x4 x0 = *reinterpret_cast<const u32x4*>(xb.qs);
            u32x4 x1 = *reinterpret_cast<const u32x4*>(xb.qs + 16);

            int32_t dot = v_dot4_i8(lo0, x0[0], 0);
            dot = v_dot4_i8(lo1, x0[1], dot);
            dot = v_dot4_i8(lo2, x0[2], dot);
            dot = v_dot4_i8(lo3, x0[3], dot);
            dot = v_dot4_i8(hi0, x1[0], dot);
            dot = v_dot4_i8(hi1, x1[1], dot);
            dot = v_dot4_i8(hi2, x1[2], dot);
            dot = v_dot4_i8(hi3, x1[3], dot);

            acc = fmaf(d * xb.d, (float)dot, fmaf(m, xb.s0 + xb.s1, acc));
        }
    }
    return wave32_sum(acc);
}

// Fast Repacked Q8_0 wave32 dot (218 GB/s!)
static __device__ __forceinline__ float q8_0_repacked_wave32(
    const int8_t* __restrict__ row_qs,
    const uint16_t* __restrict__ row_d,
    const strix_q8_block* __restrict__ xq,
    uint32_t nb,
    uint32_t lane)
{
    uint32_t b_off = lane >> 1;
    uint32_t half  = lane & 1;
    const u32x4* rqs = reinterpret_cast<const u32x4*>(row_qs);
    float acc = 0.0f;
    for (uint32_t b_base = 0; b_base < nb; b_base += 16) {
        uint32_t b = b_base + b_off;
        if (b < nb) {
            u32x4 wq = rqs[b * 2 + half];
            float dw = half_to_f32(row_d[b]);
            const strix_q8_block& xb = xq[b];
            u32x4 xv = *reinterpret_cast<const u32x4*>(xb.qs + half * 16);
            int32_t dot = v_dot4_i8(wq[0], xv[0], 0);
            dot = v_dot4_i8(wq[1], xv[1], dot);
            dot = v_dot4_i8(wq[2], xv[2], dot);
            dot = v_dot4_i8(wq[3], xv[3], dot);
            acc = fmaf((float)dot, dw * xb.d, acc);
        }
    }
    return wave32_sum(acc);
}

// Fast Repacked Q4_K wave32 dot (209 GB/s!)
static __device__ __forceinline__ float q4_k_repacked_wave32(
    const u32x4* __restrict__ row_qs,
    const u32x4* __restrict__ row_meta,
    const strix_q8_block* __restrict__ xq,
    uint32_t nb,
    uint32_t lane)
{
    uint32_t sb_off = lane >> 3, c = (lane >> 1) & 3, half = lane & 1, shift = c * 12;
    float acc = 0.0f;
    for (uint32_t sb_base = 0; sb_base < nb; sb_base += 4) {
        uint32_t sb = sb_base + sb_off;
        if (sb < nb) {
            u32x4 q = row_qs[sb * 8 + c * 2 + half];
            u32x4 meta = row_meta[sb];
            float d = half_to_f32((uint16_t)(meta[0] & 0xFFFFu));
            float dm = half_to_f32((uint16_t)(meta[0] >> 16));
            uint64_t sc_a = (uint64_t)meta[1] | ((uint64_t)(meta[2] & 0xFFFFu) << 32);
            uint64_t m_a  = (uint64_t)(meta[2] >> 16) | ((uint64_t)meta[3] << 16);
            float sc_l = (float)((sc_a >> shift) & 63u), sc_h = (float)((sc_a >> (shift + 6)) & 63u);
            float m_l  = (float)((m_a  >> shift) & 63u), m_h  = (float)((m_a  >> (shift + 6)) & 63u);
            const strix_q8_block& xb_lo = xq[sb * 8 + c * 2];
            const strix_q8_block& xb_hi = xq[sb * 8 + c * 2 + 1];
            u32x4 x_lo = *reinterpret_cast<const u32x4*>(xb_lo.qs + half * 16);
            u32x4 x_hi = *reinterpret_cast<const u32x4*>(xb_hi.qs + half * 16);
            int32_t dl = v_dot4_i8(q[0]&0x0F0F0F0Fu, x_lo[0], 0);
            dl = v_dot4_i8(q[1]&0x0F0F0F0Fu, x_lo[1], dl); dl = v_dot4_i8(q[2]&0x0F0F0F0Fu, x_lo[2], dl); dl = v_dot4_i8(q[3]&0x0F0F0F0Fu, x_lo[3], dl);
            int32_t dh = v_dot4_i8((q[0]>>4)&0x0F0F0F0Fu, x_hi[0], 0);
            dh = v_dot4_i8((q[1]>>4)&0x0F0F0F0Fu, x_hi[1], dh); dh = v_dot4_i8((q[2]>>4)&0x0F0F0F0Fu, x_hi[2], dh); dh = v_dot4_i8((q[3]>>4)&0x0F0F0F0Fu, x_hi[3], dh);
            float s_lo = half ? xb_lo.s1 : xb_lo.s0, s_hi = half ? xb_hi.s1 : xb_hi.s0;
            acc = fmaf(d, sc_l * xb_lo.d * (float)dl + sc_h * xb_hi.d * (float)dh,
                       fmaf(-dm, m_l * s_lo + m_h * s_hi, acc));
        }
    }
    return wave32_sum(acc);
}

// Fast Repacked Q6_K wave32 dot (216 GB/s!)
static __device__ __forceinline__ float q6_k_repacked_wave32(
    const u32x4* __restrict__ row_ql,
    const u32x2* __restrict__ row_qh,
    const int8_t* __restrict__ row_sc,
    const uint16_t* __restrict__ row_d,
    const strix_q8_block* __restrict__ xq,
    uint32_t nb,
    uint32_t lane)
{
    uint32_t sb_off = lane >> 3, g = lane & 7;
    float acc = 0.0f;
    for (uint32_t sb_base = 0; sb_base < nb; sb_base += 4) {
        uint32_t sb = sb_base + sb_off;
        if (sb < nb) {
            u32x4 ql = row_ql[sb * 8 + g]; u32x2 qh = row_qh[sb * 8 + g];
            float sc0 = (float)row_sc[sb * 16 + g * 2], sc1 = (float)row_sc[sb * 16 + g * 2 + 1], d = half_to_f32(row_d[sb]);
            const strix_q8_block& xb = xq[sb * 8 + g];
            u32x4 x0 = *reinterpret_cast<const u32x4*>(xb.qs), x1 = *reinterpret_cast<const u32x4*>(xb.qs + 16);
            uint32_t h0 = qh[0], h1 = qh[1];
            int32_t dot0 = v_dot4_i8((ql[0]&0x0F0F0F0Fu)|((h0<<4)&0x30303030u), x0[0], 0);
            dot0 = v_dot4_i8((ql[1]&0x0F0F0F0Fu)|((h0<<2)&0x30303030u), x0[1], dot0);
            dot0 = v_dot4_i8((ql[2]&0x0F0F0F0Fu)|(h0&0x30303030u),      x0[2], dot0);
            dot0 = v_dot4_i8((ql[3]&0x0F0F0F0Fu)|((h0>>2)&0x30303030u), x0[3], dot0);
            int32_t dot1 = v_dot4_i8(((ql[0]>>4)&0x0F0F0F0Fu)|((h1<<4)&0x30303030u), x1[0], 0);
            dot1 = v_dot4_i8(((ql[1]>>4)&0x0F0F0F0Fu)|((h1<<2)&0x30303030u), x1[1], dot1);
            dot1 = v_dot4_i8(((ql[2]>>4)&0x0F0F0F0Fu)|(h1&0x30303030u),      x1[2], dot1);
            dot1 = v_dot4_i8(((ql[3]>>4)&0x0F0F0F0Fu)|((h1>>2)&0x30303030u), x1[3], dot1);
            acc = fmaf(d, sc0 * fmaf(xb.d, (float)dot0, -32.0f * xb.s0) + sc1 * fmaf(xb.d, (float)dot1, -32.0f * xb.s1), acc);
        }
    }
    return wave32_sum(acc);
}

// Fallback Universal Raw Row Dot Product (supports ALL 13 GGUF/HF formats directly without repacking!)
static __device__ __attribute__((noinline)) float universal_wave32_dot(
    const uint8_t* __restrict__ row_ptr,
    uint32_t dtype,
    const float* __restrict__ x,
    uint32_t K,
    uint32_t lane)
{
    float acc = 0.0f;
    if (dtype == DTYPE_Q8_0) {
        uint32_t nb = K >> 5;
        const raw_q8_0* b = reinterpret_cast<const raw_q8_0*>(row_ptr);
        for (uint32_t i = 0; i < nb; i++) acc = fmaf(half_to_f32(b[i].d) * (float)b[i].qs[lane], x[i * 32 + lane], acc);
    } else if (dtype == DTYPE_Q4_K) {
        uint32_t nb = K >> 8;
        const raw_q4_K* b = reinterpret_cast<const raw_q4_K*>(row_ptr);
        for (uint32_t i = 0; i < nb; i++) {
            float d = half_to_f32(b[i].d), dm = half_to_f32(b[i].dmin);
            const uint8_t* qs = b[i].qs; const float* xb = x + i * 256;
            for (int c = 0; c < 4; c++) {
                uint8_t sc0, m0, sc1, m1;
                get_sc_min_k4_dev(c * 2 + 0, b[i].scales, &sc0, &m0);
                get_sc_min_k4_dev(c * 2 + 1, b[i].scales, &sc1, &m1);
                uint8_t q = qs[c * 32 + lane];
                acc = fmaf(d * (float)sc0 * (float)(q & 0xFu) - dm * (float)m0, xb[c * 64 + lane],
                      fmaf(d * (float)sc1 * (float)(q >> 4)   - dm * (float)m1, xb[c * 64 + 32 + lane], acc));
            }
        }
    } else if (dtype == DTYPE_Q6_K) {
        uint32_t nb = K >> 8;
        const raw_q6_K* b = reinterpret_cast<const raw_q6_K*>(row_ptr);
        for (uint32_t i = 0; i < nb; i++) {
            float d = half_to_f32(b[i].d);
            int is = lane >> 4;
            for (int h = 0; h < 2; h++) {
                const uint8_t *qlh = b[i].ql + h * 64, *qhh = b[i].qh + h * 32;
                const int8_t *sch = b[i].scales + h * 8; const float *xh = x + i * 256 + h * 128;
                int32_t q1 = (int32_t)((qlh[lane] & 0xF) | (((qhh[lane] >> 0) & 3) << 4)) - 32;
                int32_t q2 = (int32_t)((qlh[lane + 32] & 0xF) | (((qhh[lane] >> 2) & 3) << 4)) - 32;
                int32_t q3 = (int32_t)((qlh[lane] >> 4) | (((qhh[lane] >> 4) & 3) << 4)) - 32;
                int32_t q4 = (int32_t)((qlh[lane + 32] >> 4) | (((qhh[lane] >> 6) & 3) << 4)) - 32;
                acc = fmaf(d * (float)sch[is + 0] * (float)q1, xh[lane], acc);
                acc = fmaf(d * (float)sch[is + 2] * (float)q2, xh[lane + 32], acc);
                acc = fmaf(d * (float)sch[is + 4] * (float)q3, xh[lane + 64], acc);
                acc = fmaf(d * (float)sch[is + 6] * (float)q4, xh[lane + 96], acc);
            }
        }
    } else if (dtype == DTYPE_Q5_1) {
        uint32_t nb = K >> 5, boff = lane >> 4, j = lane & 15;
        const raw_q5_1* b = reinterpret_cast<const raw_q5_1*>(row_ptr);
        for (uint32_t i = 0; i < nb; i += 2) {
            uint32_t bi = i + boff;
            if (bi < nb) {
                float d = half_to_f32(b[bi].d), m = half_to_f32(b[bi].m);
                uint32_t qh = (uint32_t)b[bi].qh[0] | ((uint32_t)b[bi].qh[1]<<8) | ((uint32_t)b[bi].qh[2]<<16) | ((uint32_t)b[bi].qh[3]<<24);
                uint8_t qb = b[bi].qs[j];
                int x0 = (qb & 0x0F) | (((qh >> j) << 4) & 0x10);
                int x1 = (qb >> 4)   | ((qh >> (j + 12)) & 0x10);
                acc = fmaf((float)x0 * d + m, x[bi * 32 + j], fmaf((float)x1 * d + m, x[bi * 32 + j + 16], acc));
            }
        }
    } else if (dtype == DTYPE_Q5_K) {
        uint32_t nb = K >> 8;
        const raw_q5_K* b = reinterpret_cast<const raw_q5_K*>(row_ptr);
        for (uint32_t i = 0; i < nb; i++) {
            float d = half_to_f32(b[i].d), dm = half_to_f32(b[i].dmin);
            uint8_t qhb = b[i].qh[lane]; const float* xb = x + i * 256;
            for (int c = 0; c < 4; c++) {
                uint8_t sc0, m0, sc1, m1;
                get_sc_min_k4_dev(c * 2 + 0, b[i].scales, &sc0, &m0);
                get_sc_min_k4_dev(c * 2 + 1, b[i].scales, &sc1, &m1);
                uint8_t ql = b[i].qs[c * 32 + lane];
                int q0 = (ql & 0xF) + ((qhb & (1u << (c * 2))) ? 16 : 0);
                int q1 = (ql >> 4)  + ((qhb & (1u << (c * 2 + 1))) ? 16 : 0);
                acc = fmaf(d * (float)sc0 * (float)q0 - dm * (float)m0, xb[c * 64 + lane],
                      fmaf(d * (float)sc1 * (float)q1 - dm * (float)m1, xb[c * 64 + 32 + lane], acc));
            }
        }
    } else if (dtype == DTYPE_MXFP4) {
        uint32_t nb = K >> 5, boff = lane >> 4, j = lane & 15;
        const raw_mxfp4* b = reinterpret_cast<const raw_mxfp4*>(row_ptr);
        for (uint32_t i = 0; i < nb; i += 2) {
            uint32_t bi = i + boff;
            if (bi < nb) {
                float d = e8m0_to_f32_half(b[bi].e); uint8_t qb = b[bi].qs[j];
                acc = fmaf((float)c_kvalues_fp4[qb & 0xF] * d, x[bi * 32 + j],
                      fmaf((float)c_kvalues_fp4[qb >> 4]  * d, x[bi * 32 + j + 16], acc));
            }
        }
    } else if (dtype == DTYPE_Q4_0 || dtype == DTYPE_IQ4_NL) {
        uint32_t nb = K >> 5, boff = lane >> 4, j = lane & 15;
        const raw_q4_0* b = reinterpret_cast<const raw_q4_0*>(row_ptr);
        for (uint32_t i = 0; i < nb; i += 2) {
            uint32_t bi = i + boff;
            if (bi < nb) {
                float d = half_to_f32(b[bi].d); uint8_t qb = b[bi].qs[j];
                float q0 = (dtype == DTYPE_IQ4_NL) ? (float)c_kvalues_iq4nl[qb & 0xF] : (float)((int)(qb & 0xF) - 8);
                float q1 = (dtype == DTYPE_IQ4_NL) ? (float)c_kvalues_iq4nl[qb >> 4]  : (float)((int)(qb >> 4)  - 8);
                acc = fmaf(q0 * d, x[bi * 32 + j], fmaf(q1 * d, x[bi * 32 + j + 16], acc));
            }
        }
    } else if (dtype == DTYPE_Q2_K) {
        uint32_t nb = K >> 8, j_hi = lane >> 4, l16 = lane & 15;
        const raw_q2_K* b = reinterpret_cast<const raw_q2_K*>(row_ptr);
        for (uint32_t i = 0; i < nb; i++) {
            float d = half_to_f32(b[i].d), dm = half_to_f32(b[i].dmin);
            for (int half = 0; half < 2; half++) {
                const uint8_t* q = b[i].qs + half * 32;
                for (int s = 0; s < 4; s++) {
                    uint8_t sc = b[i].scales[half * 8 + s * 2 + j_hi];
                    acc = fmaf(d * (float)(sc & 0xF) * (float)((q[j_hi * 16 + l16] >> (s * 2)) & 3) - dm * (float)(sc >> 4),
                               x[i * 256 + half * 128 + s * 32 + lane], acc);
                }
            }
        }
    } else if (dtype == DTYPE_Q3_K) {
        uint32_t nb = K >> 8, j_hi = lane >> 4, l16 = lane & 15;
        const raw_q3_K* b = reinterpret_cast<const raw_q3_K*>(row_ptr);
        for (uint32_t i = 0; i < nb; i++) {
            float d = half_to_f32(b[i].d);
            const uint8_t* sc_raw = b[i].scales;
            uint32_t r0 = (uint32_t)sc_raw[0] | ((uint32_t)sc_raw[1]<<8) | ((uint32_t)sc_raw[2]<<16) | ((uint32_t)sc_raw[3]<<24);
            uint32_t r1 = (uint32_t)sc_raw[4] | ((uint32_t)sc_raw[5]<<8) | ((uint32_t)sc_raw[6]<<16) | ((uint32_t)sc_raw[7]<<24);
            uint32_t tmp = (uint32_t)sc_raw[8] | ((uint32_t)sc_raw[9]<<8) | ((uint32_t)sc_raw[10]<<16) | ((uint32_t)sc_raw[11]<<24);
            const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
            uint32_t a0 = (r0 & km2) | (((tmp >> 0) & km1) << 4);
            uint32_t a1 = (r1 & km2) | (((tmp >> 2) & km1) << 4);
            uint32_t a2 = ((r0 >> 4) & km2) | (((tmp >> 4) & km1) << 4);
            uint32_t a3 = ((r1 >> 4) & km2) | (((tmp >> 6) & km1) << 4);
            auto pick_q3_sc = [&](int idx) -> int32_t {
                uint32_t w = (idx < 4) ? a0 : (idx < 8) ? a1 : (idx < 12) ? a2 : a3;
                return (int32_t)(int8_t)((w >> ((idx & 3) * 8)) & 0xFFu);
            };
            uint8_t hmb = b[i].hmask[lane];
            for (int half = 0; half < 2; half++) {
                const uint8_t* q = b[i].qs + half * 32;
                for (int s = 0; s < 4; s++) {
                    float dl = d * (float)(pick_q3_sc(half * 8 + s * 2 + (int)j_hi) - 32);
                    int qv = ((q[j_hi * 16 + l16] >> (s * 2)) & 3) - ((hmb & (1u << (half * 4 + s))) ? 0 : 4);
                    acc = fmaf(dl * (float)qv, x[i * 256 + half * 128 + s * 32 + lane], acc);
                }
            }
        }
    } else if (dtype == DTYPE_BF16) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(row_ptr);
        for (uint32_t c = lane; c < K; c += 32) acc = fmaf(bf16_to_f32(w[c]), x[c], acc);
    } else if (dtype == DTYPE_F16) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(row_ptr);
        for (uint32_t c = lane; c < K; c += 32) acc = fmaf(half_to_f32(w[c]), x[c], acc);
    } else if (dtype == DTYPE_F32) {
        const float* w = reinterpret_cast<const float*>(row_ptr);
        for (uint32_t c = lane; c < K; c += 32) acc = fmaf(w[c], x[c], acc);
    }
    return wave32_sum(acc);
}

static __device__ __forceinline__ void dequant_row_to_f32_dev(
    const uint8_t* __restrict__ rp,
    uint32_t dtype,
    float* __restrict__ dst,
    uint32_t K,
    float scale,
    uint32_t tid,
    uint32_t stride)
{
    if (dtype == DTYPE_Q8_0) {
        const raw_q8_0* b = reinterpret_cast<const raw_q8_0*>(rp);
        for (uint32_t i = tid; i < K; i += stride) dst[i] = half_to_f32(b[i >> 5].d) * (float)b[i >> 5].qs[i & 31] * scale;
    } else if (dtype == DTYPE_Q4_K) {
        const raw_q4_K* b = reinterpret_cast<const raw_q4_K*>(rp);
        for (uint32_t i = tid; i < K; i += stride) {
            uint32_t sb = i >> 8, in_sb = i & 255, c = in_sb >> 6, in_c = in_sb & 63;
            uint8_t sc, m; get_sc_min_k4_dev(c * 2 + (in_c >> 5), b[sb].scales, &sc, &m);
            uint8_t qb = b[sb].qs[c * 32 + (in_c & 31)];
            uint8_t q  = (in_c < 32) ? (qb & 0xFu) : (qb >> 4);
            dst[i] = (half_to_f32(b[sb].d) * (float)sc * (float)q - half_to_f32(b[sb].dmin) * (float)m) * scale;
        }
    } else if (dtype == DTYPE_Q6_K) {
        const raw_q6_K* b = reinterpret_cast<const raw_q6_K*>(rp);
        for (uint32_t i = tid; i < K; i += stride) {
            uint32_t sb = i >> 8, in_sb = i & 255, h = in_sb >> 7, in_h = in_sb & 127, q_grp = in_h >> 5, l = in_h & 31;
            const uint8_t *ql = b[sb].ql + h * 64, *qh = b[sb].qh + h * 32; const int8_t *sc = b[sb].scales + h * 8;
            uint8_t lo = (q_grp & 1) ? ql[l + 32] : ql[l]; lo = (q_grp >= 2) ? (lo >> 4) : (lo & 0xFu);
            int32_t q = (int32_t)(lo | (((qh[l] >> (q_grp * 2)) & 3u) << 4)) - 32;
            dst[i] = half_to_f32(b[sb].d) * (float)sc[(l >> 4) + q_grp * 2] * (float)q * scale;
        }
    } else if (dtype == DTYPE_Q5_1) {
        const raw_q5_1* b = reinterpret_cast<const raw_q5_1*>(rp);
        for (uint32_t i = tid; i < K; i += stride) {
            uint32_t bi = i >> 5, in_b = i & 31, j = in_b & 15, hi = in_b >> 4;
            uint32_t qh = (uint32_t)b[bi].qh[0] | ((uint32_t)b[bi].qh[1]<<8) | ((uint32_t)b[bi].qh[2]<<16) | ((uint32_t)b[bi].qh[3]<<24);
            uint8_t qb = b[bi].qs[j];
            uint32_t q = (hi ? (qb >> 4) : (qb & 0xFu)) | (((qh >> in_b) & 1u) << 4);
            dst[i] = (half_to_f32(b[bi].d) * (float)q + half_to_f32(b[bi].m)) * scale;
        }
    } else if (dtype == DTYPE_Q5_K) {
        const raw_q5_K* b = reinterpret_cast<const raw_q5_K*>(rp);
        for (uint32_t i = tid; i < K; i += stride) {
            uint32_t sb = i >> 8, in_sb = i & 255, c = in_sb >> 6, in_c = in_sb & 63, hi = in_c >> 5, l = in_c & 31;
            uint8_t sc, m; get_sc_min_k4_dev(c * 2 + hi, b[sb].scales, &sc, &m);
            uint8_t ql = b[sb].qs[c * 32 + l], qhb = b[sb].qh[l];
            int q = (hi ? (ql >> 4) : (ql & 0xFu)) + ((qhb & (1u << (c * 2 + hi))) ? 16 : 0);
            dst[i] = (half_to_f32(b[sb].d) * (float)sc * (float)q - half_to_f32(b[sb].dmin) * (float)m) * scale;
        }
    } else if (dtype == DTYPE_Q4_0 || dtype == DTYPE_IQ4_NL) {
        const raw_q4_0* b = reinterpret_cast<const raw_q4_0*>(rp);
        for (uint32_t i = tid; i < K; i += stride) {
            uint32_t bi = i >> 5, in_b = i & 31;
            uint8_t qb = b[bi].qs[in_b & 15], nib = (in_b >> 4) ? (qb >> 4) : (qb & 0xFu);
            float q = (dtype == DTYPE_IQ4_NL) ? (float)c_kvalues_iq4nl[nib] : (float)((int)nib - 8);
            dst[i] = half_to_f32(b[bi].d) * q * scale;
        }
    } else if (dtype == DTYPE_MXFP4) {
        const raw_mxfp4* b = reinterpret_cast<const raw_mxfp4*>(rp);
        for (uint32_t i = tid; i < K; i += stride) {
            uint32_t bi = i >> 5, in_b = i & 31;
            uint8_t qb = b[bi].qs[in_b & 15], nib = (in_b >> 4) ? (qb >> 4) : (qb & 0xFu);
            dst[i] = e8m0_to_f32_half(b[bi].e) * (float)c_kvalues_fp4[nib] * scale;
        }
    } else if (dtype == DTYPE_Q2_K) {
        const raw_q2_K* b = reinterpret_cast<const raw_q2_K*>(rp);
        for (uint32_t i = tid; i < K; i += stride) {
            uint32_t sb = i >> 8, in_sb = i & 255, half = in_sb >> 7, in_h = in_sb & 127, s = in_h >> 5, lane = in_h & 31;
            uint32_t j_hi = lane >> 4, l16 = lane & 15;
            uint8_t sc = b[sb].scales[half * 8 + s * 2 + j_hi];
            uint8_t q  = (b[sb].qs[half * 32 + j_hi * 16 + l16] >> (s * 2)) & 3u;
            dst[i] = (half_to_f32(b[sb].d) * (float)(sc & 0xFu) * (float)q - half_to_f32(b[sb].dmin) * (float)(sc >> 4)) * scale;
        }
    } else if (dtype == DTYPE_Q3_K) {
        const raw_q3_K* b = reinterpret_cast<const raw_q3_K*>(rp);
        for (uint32_t i = tid; i < K; i += stride) {
            uint32_t sb = i >> 8, in_sb = i & 255, half = in_sb >> 7, in_h = in_sb & 127, s = in_h >> 5, lane = in_h & 31;
            uint32_t j_hi = lane >> 4, l16 = lane & 15;
            const uint8_t* sc_raw = b[sb].scales;
            uint32_t r0 = (uint32_t)sc_raw[0] | ((uint32_t)sc_raw[1]<<8) | ((uint32_t)sc_raw[2]<<16) | ((uint32_t)sc_raw[3]<<24);
            uint32_t r1 = (uint32_t)sc_raw[4] | ((uint32_t)sc_raw[5]<<8) | ((uint32_t)sc_raw[6]<<16) | ((uint32_t)sc_raw[7]<<24);
            uint32_t tmp = (uint32_t)sc_raw[8] | ((uint32_t)sc_raw[9]<<8) | ((uint32_t)sc_raw[10]<<16) | ((uint32_t)sc_raw[11]<<24);
            const uint32_t km1 = 0x03030303u, km2 = 0x0f0f0f0fu;
            uint32_t a0 = (r0 & km2) | (((tmp >> 0) & km1) << 4);
            uint32_t a1 = (r1 & km2) | (((tmp >> 2) & km1) << 4);
            uint32_t a2 = ((r0 >> 4) & km2) | (((tmp >> 4) & km1) << 4);
            uint32_t a3 = ((r1 >> 4) & km2) | (((tmp >> 6) & km1) << 4);
            auto pick_q3_sc = [&](int idx) -> int32_t {
                uint32_t w = (idx < 4) ? a0 : (idx < 8) ? a1 : (idx < 12) ? a2 : a3;
                return (int32_t)(int8_t)((w >> ((idx & 3) * 8)) & 0xFFu);
            };
            float dl = half_to_f32(b[sb].d) * (float)(pick_q3_sc(half * 8 + s * 2 + (int)j_hi) - 32);
            int qv = ((b[sb].qs[half * 32 + j_hi * 16 + l16] >> (s * 2)) & 3) - ((b[sb].hmask[lane] & (1u << (half * 4 + s))) ? 0 : 4);
            dst[i] = dl * (float)qv * scale;
        }
    } else if (dtype == DTYPE_BF16) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(rp);
        for (uint32_t i = tid; i < K; i += stride) dst[i] = bf16_to_f32(w[i]) * scale;
    } else if (dtype == DTYPE_F16) {
        const uint16_t* w = reinterpret_cast<const uint16_t*>(rp);
        for (uint32_t i = tid; i < K; i += stride) dst[i] = half_to_f32(w[i]) * scale;
    } else if (dtype == DTYPE_F32) {
        const float* w = reinterpret_cast<const float*>(rp);
        for (uint32_t i = tid; i < K; i += stride) dst[i] = w[i] * scale;
    }
}

// Device-state aware Universal Embedding (supports hipGraph capture + all 13 GGUF/HF dtypes!)
extern "C" __global__ void __launch_bounds__(256)
strix_universal_embed(
    const uint8_t* __restrict__ w_emb,
    uint32_t dtype,
    const strix_decode_state* __restrict__ d_state,
    float* __restrict__ d_x,
    uint32_t K,
    float emb_scale)
{
    uint32_t tok = (d_state->token_id >= 0) ? (uint32_t)d_state->token_id : 0u;
    size_t rb = row_bytes_for_type(dtype, K);
    dequant_row_to_f32_dev(w_emb + (uint64_t)tok * rb, dtype, d_x, K, emb_scale, threadIdx.x, 256);
}

// Universal Raw Fallback GEMV (kept for test_multiarch & --massive-mode host-spilled / MXFP4 / Q2_K / Q3_K / BF16!)
extern "C" __global__ void __launch_bounds__(64)
strix_universal_gemv(
    const uint8_t* __restrict__ w,
    uint32_t dtype,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t N,
    uint32_t K,
    uint32_t accum)
{
    uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + wave;
    if (row >= N) return;
    float v = universal_wave32_dot(w + (uint64_t)row * row_bytes_for_type(dtype, K), dtype, x, K, lane);
    if (lane == 0) { if (accum) y[row] += v; else y[row] = v; }
}

static __device__ __forceinline__ float umat_row_dot(
    const void* __restrict__ p0, const void* __restrict__ p1,
    const void* __restrict__ p2, const void* __restrict__ p3,
    uint32_t dtype, uint32_t rep, uint64_t row,
    const strix_q8_block* __restrict__ xq, const float* __restrict__ x_f32,
    uint32_t K, uint32_t lane)
{
    if (rep && dtype == DTYPE_Q8_0) {
        uint32_t nb = K >> 5;
        return q8_0_repacked_wave32((const int8_t*)p0 + row * K, (const uint16_t*)p1 + row * nb, xq, nb, lane);
    } else if (rep && dtype == DTYPE_Q4_K) {
        uint32_t nb = K >> 8;
        return q4_k_repacked_wave32((const u32x4*)((const uint8_t*)p0 + row * nb * 128),
                                    (const u32x4*)((const uint32_t*)p1 + row * nb * 4), xq, nb, lane);
    } else if (rep && dtype == DTYPE_Q6_K) {
        uint32_t nb = K >> 8;
        return q6_k_repacked_wave32((const u32x4*)((const uint8_t*)p0 + row * nb * 128),
                                    (const u32x2*)((const uint8_t*)p1 + row * nb * 64),
                                    (const int8_t*)p2 + row * nb * 16,
                                    (const uint16_t*)p3 + row * nb, xq, nb, lane);
    } else if (dtype == DTYPE_Q5_1) {
        uint32_t nb = K >> 5;
        return q5_1_vdot4_wave32((const raw_q5_1*)p0 + row * nb, xq, nb, lane);
    } else {
        return universal_wave32_dot((const uint8_t*)p0 + row * row_bytes_for_type(dtype, K), dtype, x_f32, K, lane);
    }
}

// Fast Repacked / v_dot4 Polymorphic GEMV (210-220 GB/s on Q8_0, Q4_K, Q6_K, Q5_1!)
extern "C" __global__ void __launch_bounds__(64)
strix_fast_umat_gemv(
    const void* __restrict__ p0,
    const void* __restrict__ p1,
    const void* __restrict__ p2,
    const void* __restrict__ p3,
    uint32_t dtype,
    uint32_t repacked,
    const strix_q8_block* __restrict__ xq,
    const float* __restrict__ x_f32,
    float* __restrict__ y,
    uint32_t N,
    uint32_t K,
    uint32_t accum)
{
    uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + wave;
    if (row >= N) return;
    float v = umat_row_dot(p0, p1, p2, p3, dtype, repacked, (uint64_t)row, xq, x_f32, K, lane);
    if (lane == 0) { if (accum) y[row] += v; else y[row] = v; }
}

// Fast Dense Gate+Up (SwiGLU or GeGLU) using v_dot4_i32_i8 (supports Q8_0, Q4_K, Q6_K repacked + Q5_1 + raw!)
extern "C" __global__ void __launch_bounds__(64)
strix_fast_ffn_gate_up(
    const void* __restrict__ gp0, const void* __restrict__ gp1,
    const void* __restrict__ gp2, const void* __restrict__ gp3,
    uint32_t dtype_g, uint32_t rep_g,
    const void* __restrict__ up0, const void* __restrict__ up1,
    const void* __restrict__ up2, const void* __restrict__ up3,
    uint32_t dtype_u, uint32_t rep_u,
    const strix_q8_block* __restrict__ xq,
    const float* __restrict__ x_f32,
    float* __restrict__ y,
    uint32_t N, uint32_t K, uint32_t is_geglu)
{
    uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + wave;
    if (row >= N) return;
    float g = umat_row_dot(gp0, gp1, gp2, gp3, dtype_g, rep_g, (uint64_t)row, xq, x_f32, K, lane);
    float u = umat_row_dot(up0, up1, up2, up3, dtype_u, rep_u, (uint64_t)row, xq, x_f32, K, lane);
    if (lane == 0) y[row] = (is_geglu ? gelu_tanh(g) : silu_f(g)) * u;
}

// Fused RMSNorm -> BOTH float out_f32[N] AND strix_q8_block out_q8[N/32] (1 kernel!)
extern "C" __global__ void __launch_bounds__(256)
strix_universal_rmsnorm(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ scale_vec,
    float* __restrict__ out_f32,
    strix_q8_block* __restrict__ out_q8, // optional!
    uint32_t N,
    float eps,
    float scalar)
{
    uint32_t b_tok = blockIdx.x;
    x += (uint64_t)b_tok * N;
    if (out_f32) out_f32 += (uint64_t)b_tok * N;
    if (out_q8)  out_q8  += (uint64_t)b_tok * (N >> 5);

    uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    float ss = 0.0f;
    for (uint32_t i = tid; i < N; i += 256) { float v = x[i]; ss = fmaf(v, v, ss); }
    ss = wave32_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        t = wave32_sum(t);
        if (lane == 0) smem[0] = rsqrtf(t / (float)N + eps) * scalar;
    }
    __syncthreads();
    float inv = smem[0];

    uint32_t nb = N >> 5;
    for (uint32_t b = wave; b < nb; b += 8) {
        uint32_t idx = b * 32 + lane;
        float v = x[idx] * inv;
        if (w)         v *= w[idx];
        if (scale_vec) v *= scale_vec[idx];
        if (out_f32)   out_f32[idx] = v;
        if (out_q8)    wave32_store_q8_block(v, out_q8 + b, lane);
    }
}

// Device-state aware GQA/SWA QKV Prep + Cache (100% hipGraph-capturable!)
extern "C" __global__ void __launch_bounds__(256)
strix_gqa_qkv_prep_and_cache(
    float* __restrict__ d_q,
    const float* __restrict__ d_k_in,
    const float* __restrict__ d_v_in,
    const float* __restrict__ w_q_norm,
    const float* __restrict__ w_k_norm,
    const float* __restrict__ rope_freqs,
    const strix_decode_state* __restrict__ d_state,
    uint16_t* __restrict__ d_k_cache,
    uint16_t* __restrict__ d_v_cache,
    uint32_t n_head,
    uint32_t n_kv_head,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t is_neox_rope,
    uint32_t norm_v_unweighted,
    float rope_base,
    float eps)
{
    uint32_t pos = (uint32_t)d_state->pos;
    if (pos >= (uint32_t)d_state->max_ctx) return;
    uint32_t bid = blockIdx.x;
    uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    __shared__ float smem[8];
    __shared__ float s_vec[512];

    if (bid < n_head) {
        float* qh = d_q + (uint64_t)bid * head_dim;
        for (uint32_t i = tid; i < head_dim; i += 256) s_vec[i] = qh[i];
        __syncthreads();
        if (w_q_norm) {
            float ss = 0.0f;
            for (uint32_t i = tid; i < head_dim; i += 256) ss = fmaf(s_vec[i], s_vec[i], ss);
            ss = wave32_sum(ss);
            if (lane == 0) smem[wave] = ss;
            __syncthreads();
            if (wave == 0) { float t = (lane < 8) ? smem[lane] : 0.0f; t = wave32_sum(t); if (lane == 0) smem[0] = rsqrtf(t / (float)head_dim + eps); }
            __syncthreads();
            float inv = smem[0];
            for (uint32_t i = tid; i < head_dim; i += 256) s_vec[i] = s_vec[i] * inv * w_q_norm[i];
            __syncthreads();
        }
        uint32_t half_rot = rope_dim >> 1;
        for (uint32_t p = tid; p < half_rot; p += 256) {
            float inv_f = powf(rope_base, -2.0f * (float)p / (float)rope_dim);
            if (rope_freqs) inv_f /= rope_freqs[p];
            float s, c; sincosf((float)pos * inv_f, &s, &c);
            uint32_t i0 = is_neox_rope ? p : (p * 2), i1 = is_neox_rope ? (p + half_rot) : (p * 2 + 1);
            float a = s_vec[i0], b = s_vec[i1];
            qh[i0] = a * c - b * s; qh[i1] = a * s + b * c;
        }
        for (uint32_t i = rope_dim + tid; i < head_dim; i += 256) qh[i] = s_vec[i];
    } else {
        uint32_t kh = bid - n_head;
        const float* vh = d_v_in + (uint64_t)kh * head_dim;
        uint16_t* v_dst = d_v_cache + ((uint64_t)pos * n_kv_head + kh) * head_dim;
        for (uint32_t i = tid; i < head_dim; i += 256) s_vec[i] = vh[i];
        __syncthreads();
        if (norm_v_unweighted) {
            float ss = 0.0f;
            for (uint32_t i = tid; i < head_dim; i += 256) ss = fmaf(s_vec[i], s_vec[i], ss);
            ss = wave32_sum(ss);
            if (lane == 0) smem[wave] = ss;
            __syncthreads();
            if (wave == 0) { float t = (lane < 8) ? smem[lane] : 0.0f; t = wave32_sum(t); if (lane == 0) smem[0] = rsqrtf(t / (float)head_dim + eps); }
            __syncthreads();
            float inv = smem[0];
            for (uint32_t i = tid; i < head_dim; i += 256) v_dst[i] = f32_to_half(s_vec[i] * inv);
        } else {
            for (uint32_t i = tid; i < head_dim; i += 256) v_dst[i] = f32_to_half(s_vec[i]);
        }
        __syncthreads();

        const float* k_src = d_k_in + (uint64_t)kh * head_dim;
        uint16_t* k_dst = d_k_cache + ((uint64_t)pos * n_kv_head + kh) * head_dim;
        for (uint32_t i = tid; i < head_dim; i += 256) s_vec[i] = k_src[i];
        __syncthreads();
        if (w_k_norm) {
            float ss = 0.0f;
            for (uint32_t i = tid; i < head_dim; i += 256) ss = fmaf(s_vec[i], s_vec[i], ss);
            ss = wave32_sum(ss);
            if (lane == 0) smem[wave] = ss;
            __syncthreads();
            if (wave == 0) { float t = (lane < 8) ? smem[lane] : 0.0f; t = wave32_sum(t); if (lane == 0) smem[0] = rsqrtf(t / (float)head_dim + eps); }
            __syncthreads();
            float inv = smem[0];
            for (uint32_t i = tid; i < head_dim; i += 256) s_vec[i] = s_vec[i] * inv * w_k_norm[i];
            __syncthreads();
        }
        uint32_t half_rot = rope_dim >> 1;
        for (uint32_t p = tid; p < half_rot; p += 256) {
            float inv_f = powf(rope_base, -2.0f * (float)p / (float)rope_dim);
            if (rope_freqs) inv_f /= rope_freqs[p];
            float s, c; sincosf((float)pos * inv_f, &s, &c);
            uint32_t i0 = is_neox_rope ? p : (p * 2), i1 = is_neox_rope ? (p + half_rot) : (p * 2 + 1);
            float a = s_vec[i0], b = s_vec[i1];
            k_dst[i0] = f32_to_half(a * c - b * s); k_dst[i1] = f32_to_half(a * s + b * c);
        }
        for (uint32_t i = rope_dim + tid; i < head_dim; i += 256) k_dst[i] = f32_to_half(s_vec[i]);
    }
}

// Device-state aware GQA/SWA FlashAttention + Direct Q8_1 Output (100% hipGraph-capturable!)
extern "C" __global__ void __launch_bounds__(128)
strix_gqa_flash_decode(
    const float* __restrict__ d_q,
    const uint16_t* __restrict__ d_k_cache,
    const uint16_t* __restrict__ d_v_cache,
    const strix_decode_state* __restrict__ d_state,
    float* __restrict__ d_attn_out,
    strix_q8_block* __restrict__ d_attn_q8,
    uint32_t n_head,
    uint32_t n_kv_head,
    uint32_t head_dim,
    uint32_t swa_window,
    float attn_scale)
{
    uint32_t pos  = (uint32_t)d_state->pos;
    uint32_t max_ctx = (uint32_t)d_state->max_ctx;
    uint32_t h    = blockIdx.x;
    uint32_t kh   = h / (n_head / n_kv_head);
    uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31;

    uint32_t seq_len = (pos + 1 <= max_ctx) ? (pos + 1) : max_ctx;
    uint32_t t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    uint32_t elems = head_dim >> 5;
    const float* qh = d_q + (uint64_t)h * head_dim;
    float q_reg[16], o_reg[16];
    for (uint32_t j = 0; j < elems; j++) { q_reg[j] = qh[j * 32 + lane]; o_reg[j] = 0.0f; }
    float m_val = -1e30f, l_val = 0.0f;

    for (uint32_t t = t_start + wave; t < seq_len; t += 4) {
        const uint16_t* kp = d_k_cache + ((uint64_t)t * n_kv_head + kh) * head_dim;
        const uint16_t* vp = d_v_cache + ((uint64_t)t * n_kv_head + kh) * head_dim;
        float dot = 0.0f;
        for (uint32_t j = 0; j < elems; j++) dot = fmaf(q_reg[j], half_to_f32(kp[j * 32 + lane]), dot);
        float score = wave32_sum(dot) * attn_scale;
        float m_new = fmaxf(m_val, score);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float p     = expf(score - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;
        for (uint32_t j = 0; j < elems; j++) o_reg[j] = fmaf(o_reg[j], alpha, p * half_to_f32(vp[j * 32 + lane]));
    }

    __shared__ float s_m[4], s_l[4], s_o[4][512];
    if (lane == 0) { s_m[wave] = m_val; s_l[wave] = l_val; }
    for (uint32_t j = 0; j < elems; j++) s_o[wave][j * 32 + lane] = o_reg[j];
    __syncthreads();

    float g_m = -1e30f;
    for (int w = 0; w < 4; w++) if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
    float g_l = 0.0f, sc[4];
    for (int w = 0; w < 4; w++) { sc[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - g_m) : 0.0f; g_l += s_l[w] * sc[w]; }
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    float* out_h = d_attn_out + (uint64_t)h * head_dim;
    strix_q8_block* q8_h = d_attn_q8 + (uint64_t)h * elems;
    for (uint32_t b = wave; b < elems; b += 4) {
        uint32_t d = b * 32 + lane;
        float v = (sc[0] * s_o[0][d] + sc[1] * s_o[1][d] + sc[2] * s_o[2][d] + sc[3] * s_o[3][d]) * inv_l;
        out_h[d] = v;
        wave32_store_q8_block(v, q8_h + b, lane);
    }
}

extern "C" __global__ void __launch_bounds__(256)
strix_universal_moe_topk(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_wts,
    uint32_t n_expert,
    uint32_t top_k,
    uint32_t use_sigmoid,
    uint32_t norm_weights,
    float weight_scale)
{
    __shared__ float s_prob[512], s_sel[512], smx[8];
    uint32_t tid = threadIdx.x;

    if (!use_sigmoid) {
        float mx = -1e30f;
        for (uint32_t i = tid; i < n_expert; i += 256) mx = fmaxf(mx, logits[i]);
        mx = wave32_max(mx);
        if ((tid & 31) == 0) smx[tid >> 5] = mx;
        __syncthreads();
        if (tid < 8) { float v = smx[tid]; for (int d = 4; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor(v, d, 32)); if (tid == 0) smx[0] = v; }
        __syncthreads();
        mx = smx[0];

        float esum = 0.0f;
        for (uint32_t i = tid; i < n_expert; i += 256) { float e = expf(logits[i] - mx); s_prob[i] = e; esum += e; }
        esum = wave32_sum(esum);
        if ((tid & 31) == 0) smx[tid >> 5] = esum;
        __syncthreads();
        if (tid < 8) { float v = smx[tid]; for (int d = 4; d > 0; d >>= 1) v += __shfl_xor(v, d, 32); if (tid == 0) smx[0] = 1.0f / fmaxf(v, 1e-30f); }
        __syncthreads();
        float inv_s = smx[0];
        for (uint32_t i = tid; i < n_expert; i += 256) { float p = s_prob[i] * inv_s; s_prob[i] = p; s_sel[i] = bias ? (p + bias[i]) : p; }
    } else {
        for (uint32_t i = tid; i < n_expert; i += 256) { float p = 1.0f / (1.0f + expf(-logits[i])); s_prob[i] = p; s_sel[i] = bias ? (p + bias[i]) : p; }
    }
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0f;
        for (uint32_t k = 0; k < top_k; k++) {
            uint32_t best = 0; float bv = -1e30f;
            for (uint32_t i = 0; i < n_expert; i++) if (s_sel[i] > bv) { bv = s_sel[i]; best = i; }
            out_ids[k] = (int32_t)best; s_sel[best] = -1e30f; sum += s_prob[best];
        }
        float inv_norm = norm_weights ? (1.0f / fmaxf(sum, 6.103515625e-5f)) : 1.0f;
        for (uint32_t k = 0; k < top_k; k++) out_wts[k] = s_prob[out_ids[k]] * inv_norm * weight_scale;
    }
}

// Fast v_dot4_i32_i8 Routed MoE Gate+Up (both split & merged gate_up_exps, SwiGLU & GeGLU, Q8_0/Q4_K/Q6_K repacked + Q5_1 + raw!)
// Grid: ((N_exp + 1) / 2, top_k), Block: (64)
extern "C" __global__ void __launch_bounds__(64)
strix_fast_moe_gate_up(
    const void* __restrict__ gp0, const void* __restrict__ gp1,
    const void* __restrict__ gp2, const void* __restrict__ gp3,
    uint32_t dtype_g, uint32_t rep_g,
    const void* __restrict__ up0, const void* __restrict__ up1,
    const void* __restrict__ up2, const void* __restrict__ up3,
    uint32_t dtype_u, uint32_t rep_u,
    uint32_t merged_gate_up,
    const int32_t* __restrict__ route_ids,
    const strix_q8_block* __restrict__ xq,
    const float* __restrict__ x_f32,
    float* __restrict__ moe_act,
    uint32_t N_exp, uint32_t K, uint32_t is_geglu)
{
    uint32_t slot = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + wave;
    if (row >= N_exp) return;

    uint32_t eid = (uint32_t)route_ids[slot];
    float g, u;
    if (merged_gate_up) {
        uint64_t r_g = (uint64_t)eid * (2 * N_exp) + row;
        uint64_t r_u = r_g + N_exp;
        g = umat_row_dot(gp0, gp1, gp2, gp3, dtype_g, rep_g, r_g, xq, x_f32, K, lane);
        u = umat_row_dot(gp0, gp1, gp2, gp3, dtype_g, rep_g, r_u, xq, x_f32, K, lane);
    } else {
        uint64_t erow = (uint64_t)eid * N_exp + row;
        g = umat_row_dot(gp0, gp1, gp2, gp3, dtype_g, rep_g, erow, xq, x_f32, K, lane);
        u = umat_row_dot(up0, up1, up2, up3, dtype_u, rep_u, erow, xq, x_f32, K, lane);
    }
    if (lane == 0) moe_act[(uint64_t)slot * N_exp + row] = (is_geglu ? gelu_tanh(g) : silu_f(g)) * u;
}

// Fast v_dot4_i32_i8 Routed MoE Down (Q6_K repacked for Qwen3-MoE, Q5_1 v_dot4 for Gemma 4, Q8_0/Q4_K repacked, + raw fallback!)
// Split across top_k experts -> writes d_moe_parts[slot, N_out], summed deterministically!
// Grid: ((N_out + 1) / 2, top_k), Block: (64)
extern "C" __global__ void __launch_bounds__(64)
strix_fast_moe_down_split(
    const void* __restrict__ p0, const void* __restrict__ p1,
    const void* __restrict__ p2, const void* __restrict__ p3,
    uint32_t dtype_d, uint32_t rep_d,
    const float* __restrict__ down_exps_scale,
    const int32_t* __restrict__ route_ids,
    const float* __restrict__ route_wts,
    const strix_q8_block* __restrict__ moe_act_q8, // [top_k, K_exp/32]
    const float* __restrict__ moe_act_f32,         // [top_k, K_exp]
    float* __restrict__ moe_parts,                 // [top_k, N_out]
    uint32_t N_out, uint32_t K_exp)
{
    uint32_t slot = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + wave;
    if (row >= N_out) return;

    uint32_t eid = (uint32_t)route_ids[slot];
    float wt = route_wts[slot];
    if (down_exps_scale) wt *= down_exps_scale[eid];

    uint64_t erow = (uint64_t)eid * N_out + row;
    const strix_q8_block* xq = moe_act_q8 + (uint64_t)slot * (K_exp >> 5);
    float v = umat_row_dot(p0, p1, p2, p3, dtype_d, rep_d, erow, xq, moe_act_f32 + (uint64_t)slot * K_exp, K_exp, lane);
    if (lane == 0) moe_parts[(uint64_t)slot * N_out + row] = wt * v;
}

// Deterministic reduction of top_k expert down outputs -> out[N_out]
extern "C" __global__ void __launch_bounds__(256)
strix_reduce_moe_parts(
    const float* __restrict__ moe_parts, // [top_k, N_out]
    float* __restrict__ out,
    uint32_t N_out,
    uint32_t top_k)
{
    uint32_t i = blockIdx.x * 256 + threadIdx.x;
    if (i >= N_out) return;
    float s = 0.0f;
    for (uint32_t k = 0; k < top_k; k++) s += moe_parts[(uint64_t)k * N_out + i];
    out[i] = s;
}

extern "C" __global__ void __launch_bounds__(256)
strix_vec_add_scale(
    float* __restrict__ dst,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ scale_ptr,
    uint32_t N)
{
    float s = scale_ptr ? scale_ptr[0] : 1.0f;
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < N; i += gridDim.x * 256) {
        dst[i] = (a[i] + b[i]) * s;
    }
}

extern "C" __global__ void __launch_bounds__(256)
strix_logit_softcap(float* __restrict__ logits, uint32_t V, float softcap) {
    float inv = 1.0f / softcap;
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < V; i += gridDim.x * 256) {
        logits[i] = softcap * tanhf(logits[i] * inv);
    }
}

extern "C" __global__ void __launch_bounds__(64)
strix_pure_ffn_gu_q8_0(
    const int8_t* __restrict__ g_qs, const uint16_t* __restrict__ g_d,
    const int8_t* __restrict__ u_qs, const uint16_t* __restrict__ u_d,
    const strix_q8_block* __restrict__ xq, float* __restrict__ y,
    uint32_t N, uint32_t K, uint32_t is_geglu)
{
    uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + wave;
    if (row >= N) return;
    uint32_t nb = K >> 5;
    float g = q8_0_repacked_wave32(g_qs + (uint64_t)row * K, g_d + (uint64_t)row * nb, xq, nb, lane);
    float u = q8_0_repacked_wave32(u_qs + (uint64_t)row * K, u_d + (uint64_t)row * nb, xq, nb, lane);
    if (lane == 0) y[row] = (is_geglu ? gelu_tanh(g) : silu_f(g)) * u;
}

extern "C" __global__ void __launch_bounds__(64)
strix_pure_moe_gu_q4_k(
    const uint8_t* __restrict__ gp0, const uint32_t* __restrict__ gp1,
    const uint8_t* __restrict__ up0, const uint32_t* __restrict__ up1,
    uint32_t merged_gate_up, const int32_t* __restrict__ route_ids,
    const strix_q8_block* __restrict__ xq, float* __restrict__ moe_act,
    uint32_t N_exp, uint32_t K, uint32_t is_geglu)
{
    uint32_t slot = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + wave;
    if (row >= N_exp) return;
    uint32_t eid = (uint32_t)route_ids[slot], nb = K >> 8;
    float g, u;
    if (merged_gate_up) {
        uint64_t rg = (uint64_t)eid * (2 * N_exp) + row, ru = rg + N_exp;
        g = q4_k_repacked_wave32((const u32x4*)(gp0 + rg * nb * 128), (const u32x4*)(gp1 + rg * nb * 4), xq, nb, lane);
        u = q4_k_repacked_wave32((const u32x4*)(gp0 + ru * nb * 128), (const u32x4*)(gp1 + ru * nb * 4), xq, nb, lane);
    } else {
        uint64_t er = (uint64_t)eid * N_exp + row;
        g = q4_k_repacked_wave32((const u32x4*)(gp0 + er * nb * 128), (const u32x4*)(gp1 + er * nb * 4), xq, nb, lane);
        u = q4_k_repacked_wave32((const u32x4*)(up0 + er * nb * 128), (const u32x4*)(up1 + er * nb * 4), xq, nb, lane);
    }
    if (lane == 0) moe_act[(uint64_t)slot * N_exp + row] = (is_geglu ? gelu_tanh(g) : silu_f(g)) * u;
}

extern "C" __global__ void __launch_bounds__(64)
strix_pure_moe_dn_q6_k(
    const uint8_t* __restrict__ p0, const uint8_t* __restrict__ p1,
    const int8_t* __restrict__ p2, const uint16_t* __restrict__ p3,
    const float* __restrict__ down_scale, const int32_t* __restrict__ route_ids,
    const float* __restrict__ route_wts, const strix_q8_block* __restrict__ moe_q8,
    float* __restrict__ moe_parts, uint32_t N_out, uint32_t K_exp)
{
    uint32_t slot = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + wave;
    if (row >= N_out) return;
    uint32_t eid = (uint32_t)route_ids[slot], nb = K_exp >> 8;
    float wt = route_wts[slot] * (down_scale ? down_scale[eid] : 1.0f);
    uint64_t er = (uint64_t)eid * N_out + row;
    float v = q6_k_repacked_wave32((const u32x4*)(p0 + er * nb * 128), (const u32x2*)(p1 + er * nb * 64),
                                   p2 + er * nb * 16, p3 + er * nb, moe_q8 + (uint64_t)slot * (K_exp >> 5), nb, lane);
    if (lane == 0) moe_parts[(uint64_t)slot * N_out + row] = wt * v;
}

extern "C" __global__ void __launch_bounds__(64)
strix_pure_moe_dn_q5_1(
    const raw_q5_1* __restrict__ p0, const float* __restrict__ down_scale,
    const int32_t* __restrict__ route_ids, const float* __restrict__ route_wts,
    const strix_q8_block* __restrict__ moe_q8, float* __restrict__ moe_parts,
    uint32_t N_out, uint32_t K_exp)
{
    uint32_t slot = blockIdx.y, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + wave;
    if (row >= N_out) return;
    uint32_t eid = (uint32_t)route_ids[slot], nb = K_exp >> 5;
    float wt = route_wts[slot] * (down_scale ? down_scale[eid] : 1.0f);
    uint64_t er = (uint64_t)eid * N_out + row;
    float v = q5_1_vdot4_wave32(p0 + er * nb, moe_q8 + (uint64_t)slot * nb, nb, lane);
    if (lane == 0) moe_parts[(uint64_t)slot * N_out + row] = wt * v;
}

// =========================================================================
// FAST SPLIT-K DECODE GEMV + DETERMINISTIC REDUCTION + SPLIT-4 GQA FLASH
// =========================================================================

// Grid: ((N + 1) / 2, split_k), Block: (64)
extern "C" __global__ void __launch_bounds__(64)
strix_pure_q8_splitk(
    const int8_t* __restrict__ p0,
    const uint16_t* __restrict__ p1,
    const strix_q8_block* __restrict__ xq,
    float* __restrict__ y_part,
    uint32_t N,
    uint32_t K)
{
    uint32_t split_k = gridDim.y;
    uint32_t wg_lin  = blockIdx.y * gridDim.x + blockIdx.x;
    uint32_t sk      = wg_lin % split_k;
    uint32_t wave    = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t row     = (wg_lin / split_k) * 2 + wave;
    if (row >= N) return;

    uint32_t nb = K >> 5;
    uint32_t b_per = (nb + split_k - 1) / split_k;
    uint32_t b_start = sk * b_per;
    uint32_t b_end   = (b_start + b_per < nb) ? (b_start + b_per) : nb;
    uint32_t b_off   = lane >> 1, half = lane & 1;

    const u32x4* rqs = reinterpret_cast<const u32x4*>(p0 + (uint64_t)row * K);
    const uint16_t* rd = p1 + (uint64_t)row * nb;
    float acc = 0.0f;
    for (uint32_t b_base = b_start; b_base < b_end; b_base += 16) {
        uint32_t b = b_base + b_off;
        if (b < b_end) {
            u32x4 wq = rqs[b * 2 + half];
            float dw = half_to_f32(rd[b]);
            const strix_q8_block& xb = xq[b];
            u32x4 xv = *reinterpret_cast<const u32x4*>(xb.qs + half * 16);
            int32_t dot = v_dot4_i8(wq[0], xv[0], 0);
            dot = v_dot4_i8(wq[1], xv[1], dot);
            dot = v_dot4_i8(wq[2], xv[2], dot);
            dot = v_dot4_i8(wq[3], xv[3], dot);
            acc = fmaf((float)dot, dw * xb.d, acc);
        }
    }
    acc = wave32_sum(acc);
    if (lane == 0) y_part[(uint64_t)sk * N + row] = acc;
}

extern "C" __global__ void __launch_bounds__(64)
strix_pure_q4k_splitk(
    const uint8_t* __restrict__ p0,
    const uint32_t* __restrict__ p1,
    const strix_q8_block* __restrict__ xq,
    float* __restrict__ y_part,
    uint32_t N,
    uint32_t K)
{
    uint32_t split_k = gridDim.y;
    uint32_t wg_lin  = blockIdx.y * gridDim.x + blockIdx.x;
    uint32_t sk      = wg_lin % split_k;
    uint32_t wave    = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t row     = (wg_lin / split_k) * 2 + wave;
    if (row >= N) return;

    uint32_t nb = K >> 8;
    uint32_t sb_per = (nb + split_k - 1) / split_k;
    uint32_t sb_start = sk * sb_per;
    uint32_t sb_end   = (sb_start + sb_per < nb) ? (sb_start + sb_per) : nb;
    uint32_t sb_off = lane >> 3, c = (lane >> 1) & 3, half = lane & 1, shift = c * 12;

    const u32x4* row_qs   = reinterpret_cast<const u32x4*>(p0 + (uint64_t)row * nb * 128);
    const u32x4* row_meta = reinterpret_cast<const u32x4*>(p1 + (uint64_t)row * nb * 4);
    float acc = 0.0f;
    for (uint32_t sb_base = sb_start; sb_base < sb_end; sb_base += 4) {
        uint32_t sb = sb_base + sb_off;
        if (sb < sb_end) {
            u32x4 q = row_qs[sb * 8 + c * 2 + half], meta = row_meta[sb];
            float d = half_to_f32((uint16_t)(meta[0] & 0xFFFFu)), dm = half_to_f32((uint16_t)(meta[0] >> 16));
            uint64_t sc_a = (uint64_t)meta[1] | ((uint64_t)(meta[2] & 0xFFFFu) << 32);
            uint64_t m_a  = (uint64_t)(meta[2] >> 16) | ((uint64_t)meta[3] << 16);
            float sc_l = (float)((sc_a >> shift) & 63u), sc_h = (float)((sc_a >> (shift + 6)) & 63u);
            float m_l  = (float)((m_a  >> shift) & 63u), m_h  = (float)((m_a  >> (shift + 6)) & 63u);
            const strix_q8_block& xb_lo = xq[sb * 8 + c * 2], &xb_hi = xq[sb * 8 + c * 2 + 1];
            u32x4 x_lo = *reinterpret_cast<const u32x4*>(xb_lo.qs + half * 16);
            u32x4 x_hi = *reinterpret_cast<const u32x4*>(xb_hi.qs + half * 16);
            int32_t dl = v_dot4_i8(q[0]&0x0F0F0F0Fu, x_lo[0], 0);
            dl = v_dot4_i8(q[1]&0x0F0F0F0Fu, x_lo[1], dl); dl = v_dot4_i8(q[2]&0x0F0F0F0Fu, x_lo[2], dl); dl = v_dot4_i8(q[3]&0x0F0F0F0Fu, x_lo[3], dl);
            int32_t dh = v_dot4_i8((q[0]>>4)&0x0F0F0F0Fu, x_hi[0], 0);
            dh = v_dot4_i8((q[1]>>4)&0x0F0F0F0Fu, x_hi[1], dh); dh = v_dot4_i8((q[2]>>4)&0x0F0F0F0Fu, x_hi[2], dh); dh = v_dot4_i8((q[3]>>4)&0x0F0F0F0Fu, x_hi[3], dh);
            float s_lo = half ? xb_lo.s1 : xb_lo.s0, s_hi = half ? xb_hi.s1 : xb_hi.s0;
            acc = fmaf(d, sc_l * xb_lo.d * (float)dl + sc_h * xb_hi.d * (float)dh,
                       fmaf(-dm, m_l * s_lo + m_h * s_hi, acc));
        }
    }
    acc = wave32_sum(acc);
    if (lane == 0) y_part[(uint64_t)sk * N + row] = acc;
}

extern "C" __global__ void __launch_bounds__(64)
strix_pure_q6k_splitk(
    const uint8_t* __restrict__ p0,
    const uint8_t* __restrict__ p1,
    const int8_t* __restrict__ p2,
    const uint16_t* __restrict__ p3,
    const strix_q8_block* __restrict__ xq,
    float* __restrict__ y_part,
    uint32_t N,
    uint32_t K)
{
    uint32_t split_k = gridDim.y;
    uint32_t wg_lin  = blockIdx.y * gridDim.x + blockIdx.x;
    uint32_t sk      = wg_lin % split_k;
    uint32_t wave    = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t row     = (wg_lin / split_k) * 2 + wave;
    if (row >= N) return;

    uint32_t nb = K >> 8;
    uint32_t sb_per = (nb + split_k - 1) / split_k;
    uint32_t sb_start = sk * sb_per;
    uint32_t sb_end   = (sb_start + sb_per < nb) ? (sb_start + sb_per) : nb;
    uint32_t sb_off = lane >> 3, g = lane & 7;

    const u32x4* row_ql = reinterpret_cast<const u32x4*>(p0 + (uint64_t)row * nb * 128);
    const u32x2* row_qh = reinterpret_cast<const u32x2*>(p1 + (uint64_t)row * nb * 64);
    const int8_t* row_sc = p2 + (uint64_t)row * nb * 16;
    const uint16_t* row_d = p3 + (uint64_t)row * nb;
    float acc = 0.0f;
    for (uint32_t sb_base = sb_start; sb_base < sb_end; sb_base += 4) {
        uint32_t sb = sb_base + sb_off;
        if (sb < sb_end) {
            u32x4 ql = row_ql[sb * 8 + g]; u32x2 qh = row_qh[sb * 8 + g];
            float sc0 = (float)row_sc[sb * 16 + g * 2], sc1 = (float)row_sc[sb * 16 + g * 2 + 1], d = half_to_f32(row_d[sb]);
            const strix_q8_block& xb = xq[sb * 8 + g];
            u32x4 x0 = *reinterpret_cast<const u32x4*>(xb.qs), x1 = *reinterpret_cast<const u32x4*>(xb.qs + 16);
            uint32_t h0 = qh[0], h1 = qh[1];
            int32_t dot0 = v_dot4_i8((ql[0]&0x0F0F0F0Fu)|((h0<<4)&0x30303030u), x0[0], 0);
            dot0 = v_dot4_i8((ql[1]&0x0F0F0F0Fu)|((h0<<2)&0x30303030u), x0[1], dot0);
            dot0 = v_dot4_i8((ql[2]&0x0F0F0F0Fu)|(h0&0x30303030u),      x0[2], dot0);
            dot0 = v_dot4_i8((ql[3]&0x0F0F0F0Fu)|((h0>>2)&0x30303030u), x0[3], dot0);
            int32_t dot1 = v_dot4_i8(((ql[0]>>4)&0x0F0F0F0Fu)|((h1<<4)&0x30303030u), x1[0], 0);
            dot1 = v_dot4_i8(((ql[1]>>4)&0x0F0F0F0Fu)|((h1<<2)&0x30303030u), x1[1], dot1);
            dot1 = v_dot4_i8(((ql[2]>>4)&0x0F0F0F0Fu)|(h1&0x30303030u),      x1[2], dot1);
            dot1 = v_dot4_i8(((ql[3]>>4)&0x0F0F0F0Fu)|((h1>>2)&0x30303030u), x1[3], dot1);
            acc = fmaf(d, sc0 * fmaf(xb.d, (float)dot0, -32.0f * xb.s0) + sc1 * fmaf(xb.d, (float)dot1, -32.0f * xb.s1), acc);
        }
    }
    acc = wave32_sum(acc);
    if (lane == 0) y_part[(uint64_t)sk * N + row] = acc;
}

extern "C" __global__ void __launch_bounds__(256)
strix_pure_f32_gemv(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ y,
    uint32_t N,
    uint32_t K)
{
    uint32_t row = blockIdx.x;
    if (row >= N) return;
    uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const float4* wr = reinterpret_cast<const float4*>(w + (uint64_t)row * K);
    const float4* xv = reinterpret_cast<const float4*>(x);
    uint32_t k4 = K >> 2;
    float acc = 0.0f;
    for (uint32_t i = tid; i < k4; i += 256) {
        float4 a = wr[i], b = xv[i];
        acc = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, acc))));
    }
    acc = wave32_sum(acc);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = acc;
    __syncthreads();
    if (tid < 8) {
        float v = smem[tid];
        v += __shfl_xor(v, 1, 32); v += __shfl_xor(v, 2, 32); v += __shfl_xor(v, 4, 32);
        if (tid == 0) y[row] = v;
    }
}

extern "C" __global__ void __launch_bounds__(256)
strix_reduce_splits_add(
    const float* __restrict__ y_part,
    const float* __restrict__ res_in,
    const float* __restrict__ scale_ptr,
    float* __restrict__ dst,
    uint32_t N,
    uint32_t split_k)
{
    float sc = scale_ptr ? scale_ptr[0] : 1.0f;
    for (uint32_t i = blockIdx.x * 256 + threadIdx.x; i < N; i += gridDim.x * 256) {
        float s = 0.0f;
        for (uint32_t sk = 0; sk < split_k; sk++) s += y_part[(uint64_t)sk * N + i];
        if (res_in) dst[i] = (res_in[i] + s) * sc;
        else        dst[i] = s * sc;
    }
}

// Split-4 GQA FlashDecode Stage 1: Grid (n_head, 4), Block (128) -> 64..128 WGs across all 40 CUs!
extern "C" __global__ void __launch_bounds__(128)
strix_gqa_flash_split4(
    const float* __restrict__ d_q,
    const uint16_t* __restrict__ d_k_cache,
    const uint16_t* __restrict__ d_v_cache,
    const strix_decode_state* __restrict__ d_state,
    float* __restrict__ part_o,  // [4, n_head, head_dim]
    float* __restrict__ part_ml, // [8, n_head]: [0..3]=m, [4..7]=l
    uint32_t n_head,
    uint32_t n_kv_head,
    uint32_t head_dim,
    uint32_t swa_window,
    float attn_scale)
{
    uint32_t pos     = (uint32_t)d_state->pos;
    uint32_t max_ctx = (uint32_t)d_state->max_ctx;
    uint32_t h       = blockIdx.x;
    uint32_t sp      = blockIdx.y; // 0..3
    uint32_t kh      = h / (n_head / n_kv_head);
    uint32_t wave    = threadIdx.x >> 5, lane = threadIdx.x & 31;

    uint32_t seq_len = (pos + 1 <= max_ctx) ? (pos + 1) : max_ctx;
    uint32_t t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    uint32_t len     = seq_len - t_start;
    uint32_t chunk   = (len + 3) >> 2;
    uint32_t sp_beg  = t_start + sp * chunk;
    uint32_t sp_end  = (sp_beg + chunk < seq_len) ? (sp_beg + chunk) : seq_len;

    if (sp_beg >= sp_end) {
        if (threadIdx.x == 0) {
            part_ml[sp * n_head + h] = -1e30f;
            part_ml[(4 + sp) * n_head + h] = 0.0f;
        }
        return;
    }

    uint32_t elems = head_dim >> 5;
    const float* qh = d_q + (uint64_t)h * head_dim;
    float q_reg[16], o_reg[16];
    for (uint32_t j = 0; j < elems; j++) { q_reg[j] = qh[j * 32 + lane]; o_reg[j] = 0.0f; }
    float m_val = -1e30f, l_val = 0.0f;

    for (uint32_t t = sp_beg + wave; t < sp_end; t += 4) {
        const uint16_t* kp = d_k_cache + ((uint64_t)t * n_kv_head + kh) * head_dim;
        const uint16_t* vp = d_v_cache + ((uint64_t)t * n_kv_head + kh) * head_dim;
        float dot = 0.0f;
        for (uint32_t j = 0; j < elems; j++) dot = fmaf(q_reg[j], half_to_f32(kp[j * 32 + lane]), dot);
        float score = wave32_sum(dot) * attn_scale;
        float m_new = fmaxf(m_val, score);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float p     = expf(score - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;
        for (uint32_t j = 0; j < elems; j++) o_reg[j] = fmaf(o_reg[j], alpha, p * half_to_f32(vp[j * 32 + lane]));
    }

    __shared__ float s_m[4], s_l[4], s_o[4][512];
    if (lane == 0) { s_m[wave] = m_val; s_l[wave] = l_val; }
    for (uint32_t j = 0; j < elems; j++) s_o[wave][j * 32 + lane] = o_reg[j];
    __syncthreads();

    float g_m = -1e30f;
    for (int w = 0; w < 4; w++) if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
    float g_l = 0.0f, sc[4];
    for (int w = 0; w < 4; w++) { sc[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - g_m) : 0.0f; g_l += s_l[w] * sc[w]; }

    if (threadIdx.x == 0) {
        part_ml[sp * n_head + h] = g_m;
        part_ml[(4 + sp) * n_head + h] = g_l;
    }
    float* dst_o = part_o + ((uint64_t)sp * n_head + h) * head_dim;
    for (uint32_t d = threadIdx.x; d < head_dim; d += 128) {
        dst_o[d] = sc[0] * s_o[0][d] + sc[1] * s_o[1][d] + sc[2] * s_o[2][d] + sc[3] * s_o[3][d];
    }
}

// Split-4 GQA FlashDecode Stage 2: Grid (n_head), Block (128) -> reduces 4 splits -> d_attn_out + d_attn_q8!
extern "C" __global__ void __launch_bounds__(128)
strix_gqa_flash_reduce_q8(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    float* __restrict__ d_attn_out,
    strix_q8_block* __restrict__ d_attn_q8,
    uint32_t n_head,
    uint32_t head_dim)
{
    uint32_t h    = blockIdx.x;
    uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t elems = head_dim >> 5;

    float m_sp[4], l_sp[4], w_sp[4];
    float g_m = -1e30f;
    #pragma unroll
    for (int sp = 0; sp < 4; sp++) {
        m_sp[sp] = part_ml[sp * n_head + h];
        l_sp[sp] = part_ml[(4 + sp) * n_head + h];
        if (l_sp[sp] > 0.0f) g_m = fmaxf(g_m, m_sp[sp]);
    }
    float g_l = 0.0f;
    #pragma unroll
    for (int sp = 0; sp < 4; sp++) {
        w_sp[sp] = (l_sp[sp] > 0.0f) ? expf(m_sp[sp] - g_m) : 0.0f;
        g_l += l_sp[sp] * w_sp[sp];
    }
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    float* out_h = d_attn_out + (uint64_t)h * head_dim;
    strix_q8_block* q8_h = d_attn_q8 + (uint64_t)h * elems;
    for (uint32_t b = wave; b < elems; b += 4) {
        uint32_t d = b * 32 + lane;
        float v = 0.0f;
        #pragma unroll
        for (int sp = 0; sp < 4; sp++) {
            if (l_sp[sp] > 0.0f) v = fmaf(w_sp[sp], part_o[((uint64_t)sp * n_head + h) * head_dim + d], v);
        }
        v *= inv_l;
        out_h[d] = v;
        wave32_store_q8_block(v, q8_h + b, lane);
    }
}

// =========================================================================
// BATCHED MULTI-TOKEN PREFILL KERNELS (TM=16 v_dot4 GEMM + GQA + GROUPED MoE)
// =========================================================================

extern "C" __global__ void __launch_bounds__(256)
strix_uni_embed_batch(
    const uint8_t* __restrict__ w_emb,
    uint32_t dtype,
    const int32_t* __restrict__ d_tokens,
    float* __restrict__ d_x_batch,
    uint32_t K,
    float emb_scale)
{
    uint32_t b = blockIdx.x;
    int32_t tid_val = d_tokens[b];
    uint32_t tok = (tid_val >= 0) ? (uint32_t)tid_val : 0u;
    size_t rb = row_bytes_for_type(dtype, K);
    dequant_row_to_f32_dev(w_emb + (uint64_t)tok * rb, dtype, d_x_batch + (uint64_t)b * K, K, emb_scale, threadIdx.x, 256);
}

extern "C" __global__ void __launch_bounds__(32)
strix_act_mul_q8(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out_f32,
    strix_q8_block* __restrict__ out_q8,
    uint32_t total_blocks,
    uint32_t is_geglu)
{
    uint32_t b = blockIdx.x;
    if (b >= total_blocks) return;
    uint32_t lane = threadIdx.x;
    uint32_t idx = b * 32 + lane;
    float g = gate[idx], u = up[idx];
    float v = (is_geglu ? gelu_tanh(g) : silu_f(g)) * u;
    if (out_f32) out_f32[idx] = v;
    if (out_q8)  wave32_store_q8_block(v, out_q8 + b, lane);
}

// Grid: ((N + 1) / 2, (B + 15) / 16), Block: (64)
extern "C" __global__ void __launch_bounds__(64)
strix_uni_gemm_q8_tm16(
    const int8_t* __restrict__ p0,
    const uint16_t* __restrict__ p1,
    const strix_q8_block* __restrict__ xq_batch,
    float* __restrict__ y_batch,
    uint32_t B, uint32_t N, uint32_t K, uint32_t accum)
{
    uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + wave;
    if (row >= N) return;
    uint32_t t0 = blockIdx.y * 16;
    uint32_t tm = (t0 + 16 <= B) ? 16 : (B - t0);
    uint32_t nb = K >> 5, b_off = lane >> 1, half = lane & 1;

    const u32x4* rqs = reinterpret_cast<const u32x4*>(p0 + (uint64_t)row * K);
    const uint16_t* rd = p1 + (uint64_t)row * nb;
    float acc[16] = {0};

    for (uint32_t b_base = 0; b_base < nb; b_base += 16) {
        uint32_t b = b_base + b_off;
        if (b < nb) {
            u32x4 wq = rqs[b * 2 + half];
            float dw = half_to_f32(rd[b]);
            for (uint32_t m = 0; m < tm; m++) {
                const strix_q8_block& xb = xq_batch[(uint64_t)(t0 + m) * nb + b];
                u32x4 xv = *reinterpret_cast<const u32x4*>(xb.qs + half * 16);
                int32_t dot = v_dot4_i8(wq[0], xv[0], 0);
                dot = v_dot4_i8(wq[1], xv[1], dot);
                dot = v_dot4_i8(wq[2], xv[2], dot);
                dot = v_dot4_i8(wq[3], xv[3], dot);
                acc[m] = fmaf((float)dot, dw * xb.d, acc[m]);
            }
        }
    }
    for (uint32_t m = 0; m < tm; m++) {
        float s = wave32_sum(acc[m]);
        if (lane == 0) {
            float* dst = y_batch + (uint64_t)(t0 + m) * N + row;
            if (accum) *dst += s; else *dst = s;
        }
    }
}

extern "C" __global__ void __launch_bounds__(64)
strix_uni_gemm_q4k_tm16(
    const uint8_t* __restrict__ p0,
    const uint32_t* __restrict__ p1,
    const strix_q8_block* __restrict__ xq_batch,
    float* __restrict__ y_batch,
    uint32_t B, uint32_t N, uint32_t K, uint32_t accum)
{
    uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + wave;
    if (row >= N) return;
    uint32_t t0 = blockIdx.y * 16;
    uint32_t tm = (t0 + 16 <= B) ? 16 : (B - t0);
    uint32_t nb = K >> 8, x_stride = K >> 5;
    uint32_t sb_off = lane >> 3, c = (lane >> 1) & 3, half = lane & 1, shift = c * 12;

    const u32x4* row_qs   = reinterpret_cast<const u32x4*>(p0 + (uint64_t)row * nb * 128);
    const u32x4* row_meta = reinterpret_cast<const u32x4*>(p1 + (uint64_t)row * nb * 4);
    float acc[16] = {0};

    for (uint32_t sb_base = 0; sb_base < nb; sb_base += 4) {
        uint32_t sb = sb_base + sb_off;
        if (sb < nb) {
            u32x4 q = row_qs[sb * 8 + c * 2 + half], meta = row_meta[sb];
            float d = half_to_f32((uint16_t)(meta[0] & 0xFFFFu)), dm = half_to_f32((uint16_t)(meta[0] >> 16));
            uint64_t sc_a = (uint64_t)meta[1] | ((uint64_t)(meta[2] & 0xFFFFu) << 32);
            uint64_t m_a  = (uint64_t)(meta[2] >> 16) | ((uint64_t)meta[3] << 16);
            float sc_l = (float)((sc_a >> shift) & 63u), sc_h = (float)((sc_a >> (shift + 6)) & 63u);
            float m_l  = (float)((m_a  >> shift) & 63u), m_h  = (float)((m_a  >> (shift + 6)) & 63u);
            uint32_t ql0 = q[0]&0x0F0F0F0Fu, ql1 = q[1]&0x0F0F0F0Fu, ql2 = q[2]&0x0F0F0F0Fu, ql3 = q[3]&0x0F0F0F0Fu;
            uint32_t qh0 = (q[0]>>4)&0x0F0F0F0Fu, qh1 = (q[1]>>4)&0x0F0F0F0Fu, qh2 = (q[2]>>4)&0x0F0F0F0Fu, qh3 = (q[3]>>4)&0x0F0F0F0Fu;

            for (uint32_t m = 0; m < tm; m++) {
                const strix_q8_block* xq = xq_batch + (uint64_t)(t0 + m) * x_stride;
                const strix_q8_block& xb_lo = xq[sb * 8 + c * 2], &xb_hi = xq[sb * 8 + c * 2 + 1];
                u32x4 x_lo = *reinterpret_cast<const u32x4*>(xb_lo.qs + half * 16);
                u32x4 x_hi = *reinterpret_cast<const u32x4*>(xb_hi.qs + half * 16);
                int32_t dl = v_dot4_i8(ql0, x_lo[0], 0);
                dl = v_dot4_i8(ql1, x_lo[1], dl); dl = v_dot4_i8(ql2, x_lo[2], dl); dl = v_dot4_i8(ql3, x_lo[3], dl);
                int32_t dh = v_dot4_i8(qh0, x_hi[0], 0);
                dh = v_dot4_i8(qh1, x_hi[1], dh); dh = v_dot4_i8(qh2, x_hi[2], dh); dh = v_dot4_i8(qh3, x_hi[3], dh);
                float s_lo = half ? xb_lo.s1 : xb_lo.s0, s_hi = half ? xb_hi.s1 : xb_hi.s0;
                acc[m] = fmaf(d, sc_l * xb_lo.d * (float)dl + sc_h * xb_hi.d * (float)dh,
                              fmaf(-dm, m_l * s_lo + m_h * s_hi, acc[m]));
            }
        }
    }
    for (uint32_t m = 0; m < tm; m++) {
        float s = wave32_sum(acc[m]);
        if (lane == 0) {
            float* dst = y_batch + (uint64_t)(t0 + m) * N + row;
            if (accum) *dst += s; else *dst = s;
        }
    }
}

extern "C" __global__ void __launch_bounds__(64)
strix_uni_gemm_q6k_tm16(
    const uint8_t* __restrict__ p0,
    const uint8_t* __restrict__ p1,
    const int8_t* __restrict__ p2,
    const uint16_t* __restrict__ p3,
    const strix_q8_block* __restrict__ xq_batch,
    float* __restrict__ y_batch,
    uint32_t B, uint32_t N, uint32_t K, uint32_t accum)
{
    uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + wave;
    if (row >= N) return;
    uint32_t t0 = blockIdx.y * 16;
    uint32_t tm = (t0 + 16 <= B) ? 16 : (B - t0);
    uint32_t nb = K >> 8, x_stride = K >> 5;
    uint32_t sb_off = lane >> 3, g = lane & 7;

    const u32x4* row_ql = reinterpret_cast<const u32x4*>(p0 + (uint64_t)row * nb * 128);
    const u32x2* row_qh = reinterpret_cast<const u32x2*>(p1 + (uint64_t)row * nb * 64);
    const int8_t* row_sc = p2 + (uint64_t)row * nb * 16;
    const uint16_t* row_d = p3 + (uint64_t)row * nb;
    float acc[16] = {0};

    for (uint32_t sb_base = 0; sb_base < nb; sb_base += 4) {
        uint32_t sb = sb_base + sb_off;
        if (sb < nb) {
            u32x4 ql = row_ql[sb * 8 + g]; u32x2 qh = row_qh[sb * 8 + g];
            float sc0 = (float)row_sc[sb * 16 + g * 2], sc1 = (float)row_sc[sb * 16 + g * 2 + 1], d = half_to_f32(row_d[sb]);
            uint32_t h0 = qh[0], h1 = qh[1];
            uint32_t q0 = (ql[0]&0x0F0F0F0Fu)|((h0<<4)&0x30303030u), q1 = (ql[1]&0x0F0F0F0Fu)|((h0<<2)&0x30303030u);
            uint32_t q2 = (ql[2]&0x0F0F0F0Fu)|(h0&0x30303030u),      q3 = (ql[3]&0x0F0F0F0Fu)|((h0>>2)&0x30303030u);
            uint32_t r0 = ((ql[0]>>4)&0x0F0F0F0Fu)|((h1<<4)&0x30303030u), r1 = ((ql[1]>>4)&0x0F0F0F0Fu)|((h1<<2)&0x30303030u);
            uint32_t r2 = ((ql[2]>>4)&0x0F0F0F0Fu)|(h1&0x30303030u),      r3 = ((ql[3]>>4)&0x0F0F0F0Fu)|((h1>>2)&0x30303030u);

            for (uint32_t m = 0; m < tm; m++) {
                const strix_q8_block& xb = xq_batch[(uint64_t)(t0 + m) * x_stride + sb * 8 + g];
                u32x4 x0 = *reinterpret_cast<const u32x4*>(xb.qs), x1 = *reinterpret_cast<const u32x4*>(xb.qs + 16);
                int32_t dot0 = v_dot4_i8(q0, x0[0], 0);
                dot0 = v_dot4_i8(q1, x0[1], dot0); dot0 = v_dot4_i8(q2, x0[2], dot0); dot0 = v_dot4_i8(q3, x0[3], dot0);
                int32_t dot1 = v_dot4_i8(r0, x1[0], 0);
                dot1 = v_dot4_i8(r1, x1[1], dot1); dot1 = v_dot4_i8(r2, x1[2], dot1); dot1 = v_dot4_i8(r3, x1[3], dot1);
                acc[m] = fmaf(d, sc0 * fmaf(xb.d, (float)dot0, -32.0f * xb.s0) + sc1 * fmaf(xb.d, (float)dot1, -32.0f * xb.s1), acc[m]);
            }
        }
    }
    for (uint32_t m = 0; m < tm; m++) {
        float s = wave32_sum(acc[m]);
        if (lane == 0) {
            float* dst = y_batch + (uint64_t)(t0 + m) * N + row;
            if (accum) *dst += s; else *dst = s;
        }
    }
}

extern "C" __global__ void __launch_bounds__(64)
strix_uni_gemm_q51_tm16(
    const raw_q5_1* __restrict__ p0,
    const strix_q8_block* __restrict__ xq_batch,
    float* __restrict__ y_batch,
    uint32_t B, uint32_t N, uint32_t K, uint32_t accum)
{
    uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + wave;
    if (row >= N) return;
    uint32_t t0 = blockIdx.y * 16;
    uint32_t tm = (t0 + 16 <= B) ? 16 : (B - t0);
    uint32_t nb = K >> 5;

    const raw_q5_1* row_b = p0 + (uint64_t)row * nb;
    float acc[16] = {0};

    for (uint32_t b_base = 0; b_base < nb; b_base += 32) {
        uint32_t bi = b_base + lane;
        if (bi < nb) {
            const raw_q5_1& blk = row_b[bi];
            float d = half_to_f32(blk.d), m_val = half_to_f32(blk.m);
            uint32_t qh, qs0, qs1, qs2, qs3;
            __builtin_memcpy(&qh,  blk.qh,      4);
            __builtin_memcpy(&qs0, blk.qs +  0, 4);
            __builtin_memcpy(&qs1, blk.qs +  4, 4);
            __builtin_memcpy(&qs2, blk.qs +  8, 4);
            __builtin_memcpy(&qs3, blk.qs + 12, 4);
            auto expand4_b4 = [](uint32_t bits4) -> uint32_t {
                return ((bits4 & 1u) << 4) | ((bits4 & 2u) << 11) | ((bits4 & 4u) << 18) | ((bits4 & 8u) << 25);
            };
            uint32_t lo0 = (qs0 & 0x0F0F0F0Fu) | expand4_b4(qh >> 0);
            uint32_t lo1 = (qs1 & 0x0F0F0F0Fu) | expand4_b4(qh >> 4);
            uint32_t lo2 = (qs2 & 0x0F0F0F0Fu) | expand4_b4(qh >> 8);
            uint32_t lo3 = (qs3 & 0x0F0F0F0Fu) | expand4_b4(qh >> 12);
            uint32_t hi0 = ((qs0 >> 4) & 0x0F0F0F0Fu) | expand4_b4(qh >> 16);
            uint32_t hi1 = ((qs1 >> 4) & 0x0F0F0F0Fu) | expand4_b4(qh >> 20);
            uint32_t hi2 = ((qs2 >> 4) & 0x0F0F0F0Fu) | expand4_b4(qh >> 24);
            uint32_t hi3 = ((qs3 >> 4) & 0x0F0F0F0Fu) | expand4_b4(qh >> 28);

            for (uint32_t m = 0; m < tm; m++) {
                const strix_q8_block& xb = xq_batch[(uint64_t)(t0 + m) * nb + bi];
                u32x4 x0 = *reinterpret_cast<const u32x4*>(xb.qs);
                u32x4 x1 = *reinterpret_cast<const u32x4*>(xb.qs + 16);
                int32_t dot = v_dot4_i8(lo0, x0[0], 0);
                dot = v_dot4_i8(lo1, x0[1], dot); dot = v_dot4_i8(lo2, x0[2], dot); dot = v_dot4_i8(lo3, x0[3], dot);
                dot = v_dot4_i8(hi0, x1[0], dot); dot = v_dot4_i8(hi1, x1[1], dot); dot = v_dot4_i8(hi2, x1[2], dot); dot = v_dot4_i8(hi3, x1[3], dot);
                acc[m] = fmaf(d * xb.d, (float)dot, fmaf(m_val, xb.s0 + xb.s1, acc[m]));
            }
        }
    }
    for (uint32_t m = 0; m < tm; m++) {
        float s = wave32_sum(acc[m]);
        if (lane == 0) {
            float* dst = y_batch + (uint64_t)(t0 + m) * N + row;
            if (accum) *dst += s; else *dst = s;
        }
    }
}

// Grid: ((N + 1) / 2, B), Block: (64)
extern "C" __global__ void __launch_bounds__(64)
strix_uni_gemm_raw_batch(
    const uint8_t* __restrict__ w,
    uint32_t dtype,
    const float* __restrict__ x_batch,
    float* __restrict__ y_batch,
    uint32_t B, uint32_t N, uint32_t K, uint32_t accum)
{
    uint32_t b = blockIdx.y;
    if (b >= B) return;
    uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + wave;
    if (row >= N) return;
    float v = universal_wave32_dot(w + (uint64_t)row * row_bytes_for_type(dtype, K), dtype, x_batch + (uint64_t)b * K, K, lane);
    if (lane == 0) {
        float* dst = y_batch + (uint64_t)b * N + row;
        if (accum) *dst += v; else *dst = v;
    }
}

// Batched GQA/SWA QKV Prep + KV Cache Write: Grid (n_head + n_kv_head [or n_head if shared KV], B), Block (256)
extern "C" __global__ void __launch_bounds__(256)
strix_gqa_qkv_prep_batch(
    float* __restrict__ d_q_batch,
    const float* __restrict__ d_k_batch,
    const float* __restrict__ d_v_batch,
    const float* __restrict__ w_q_norm,
    const float* __restrict__ w_k_norm,
    const float* __restrict__ rope_freqs,
    uint16_t* __restrict__ d_k_cache,
    uint16_t* __restrict__ d_v_cache,
    uint32_t start_pos,
    uint32_t max_ctx,
    uint32_t n_head,
    uint32_t n_kv_head,
    uint32_t head_dim,
    uint32_t rope_dim,
    uint32_t is_neox_rope,
    uint32_t norm_v_unweighted,
    float rope_base,
    float eps)
{
    uint32_t b   = blockIdx.y;
    uint32_t pos = start_pos + b;
    if (pos >= max_ctx) return;

    uint32_t bid = blockIdx.x;
    uint32_t tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    __shared__ float smem[8];
    __shared__ float s_vec[512];

    if (bid < n_head) {
        float* qh = d_q_batch + ((uint64_t)b * n_head + bid) * head_dim;
        for (uint32_t i = tid; i < head_dim; i += 256) s_vec[i] = qh[i];
        __syncthreads();
        if (w_q_norm) {
            float ss = 0.0f;
            for (uint32_t i = tid; i < head_dim; i += 256) ss = fmaf(s_vec[i], s_vec[i], ss);
            ss = wave32_sum(ss);
            if (lane == 0) smem[wave] = ss;
            __syncthreads();
            if (wave == 0) { float t = (lane < 8) ? smem[lane] : 0.0f; t = wave32_sum(t); if (lane == 0) smem[0] = rsqrtf(t / (float)head_dim + eps); }
            __syncthreads();
            float inv = smem[0];
            for (uint32_t i = tid; i < head_dim; i += 256) s_vec[i] = s_vec[i] * inv * w_q_norm[i];
            __syncthreads();
        }
        uint32_t half_rot = rope_dim >> 1;
        for (uint32_t p = tid; p < half_rot; p += 256) {
            float inv_f = powf(rope_base, -2.0f * (float)p / (float)rope_dim);
            if (rope_freqs) inv_f /= rope_freqs[p];
            float s, c; sincosf((float)pos * inv_f, &s, &c);
            uint32_t i0 = is_neox_rope ? p : (p * 2), i1 = is_neox_rope ? (p + half_rot) : (p * 2 + 1);
            float a0 = s_vec[i0], b0 = s_vec[i1];
            qh[i0] = a0 * c - b0 * s; qh[i1] = a0 * s + b0 * c;
        }
        for (uint32_t i = rope_dim + tid; i < head_dim; i += 256) qh[i] = s_vec[i];
    } else {
        uint32_t kh = bid - n_head;
        const float* vh = d_v_batch + ((uint64_t)b * n_kv_head + kh) * head_dim;
        uint16_t* v_dst = d_v_cache + ((uint64_t)pos * n_kv_head + kh) * head_dim;
        for (uint32_t i = tid; i < head_dim; i += 256) s_vec[i] = vh[i];
        __syncthreads();
        if (norm_v_unweighted) {
            float ss = 0.0f;
            for (uint32_t i = tid; i < head_dim; i += 256) ss = fmaf(s_vec[i], s_vec[i], ss);
            ss = wave32_sum(ss);
            if (lane == 0) smem[wave] = ss;
            __syncthreads();
            if (wave == 0) { float t = (lane < 8) ? smem[lane] : 0.0f; t = wave32_sum(t); if (lane == 0) smem[0] = rsqrtf(t / (float)head_dim + eps); }
            __syncthreads();
            float inv = smem[0];
            for (uint32_t i = tid; i < head_dim; i += 256) v_dst[i] = f32_to_half(s_vec[i] * inv);
        } else {
            for (uint32_t i = tid; i < head_dim; i += 256) v_dst[i] = f32_to_half(s_vec[i]);
        }
        __syncthreads();

        const float* k_src = d_k_batch + ((uint64_t)b * n_kv_head + kh) * head_dim;
        uint16_t* k_dst = d_k_cache + ((uint64_t)pos * n_kv_head + kh) * head_dim;
        for (uint32_t i = tid; i < head_dim; i += 256) s_vec[i] = k_src[i];
        __syncthreads();
        if (w_k_norm) {
            float ss = 0.0f;
            for (uint32_t i = tid; i < head_dim; i += 256) ss = fmaf(s_vec[i], s_vec[i], ss);
            ss = wave32_sum(ss);
            if (lane == 0) smem[wave] = ss;
            __syncthreads();
            if (wave == 0) { float t = (lane < 8) ? smem[lane] : 0.0f; t = wave32_sum(t); if (lane == 0) smem[0] = rsqrtf(t / (float)head_dim + eps); }
            __syncthreads();
            float inv = smem[0];
            for (uint32_t i = tid; i < head_dim; i += 256) s_vec[i] = s_vec[i] * inv * w_k_norm[i];
            __syncthreads();
        }
        uint32_t half_rot = rope_dim >> 1;
        for (uint32_t p = tid; p < half_rot; p += 256) {
            float inv_f = powf(rope_base, -2.0f * (float)p / (float)rope_dim);
            if (rope_freqs) inv_f /= rope_freqs[p];
            float s, c; sincosf((float)pos * inv_f, &s, &c);
            uint32_t i0 = is_neox_rope ? p : (p * 2), i1 = is_neox_rope ? (p + half_rot) : (p * 2 + 1);
            float a0 = s_vec[i0], b0 = s_vec[i1];
            k_dst[i0] = f32_to_half(a0 * c - b0 * s); k_dst[i1] = f32_to_half(a0 * s + b0 * c);
        }
        for (uint32_t i = rope_dim + tid; i < head_dim; i += 256) k_dst[i] = f32_to_half(s_vec[i]);
    }
}

// Batched Causal/SWA GQA FlashAttention + Direct Q8_1 Output: Grid (n_head, B), Block (128)
extern "C" __global__ void __launch_bounds__(128)
strix_gqa_causal_flash_batch_q8(
    const float* __restrict__ d_q_batch,
    const uint16_t* __restrict__ d_k_cache,
    const uint16_t* __restrict__ d_v_cache,
    float* __restrict__ d_attn_out_batch,
    strix_q8_block* __restrict__ d_attn_q8_batch,
    uint32_t start_pos,
    uint32_t max_ctx,
    uint32_t n_head,
    uint32_t n_kv_head,
    uint32_t head_dim,
    uint32_t swa_window,
    float attn_scale)
{
    uint32_t h    = blockIdx.x;
    uint32_t b    = blockIdx.y;
    uint32_t pos  = start_pos + b;
    uint32_t kh   = h / (n_head / n_kv_head);
    uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31;

    uint32_t seq_len = (pos + 1 <= max_ctx) ? (pos + 1) : max_ctx;
    uint32_t t_start = (swa_window > 0 && seq_len > swa_window) ? (seq_len - swa_window) : 0;
    uint32_t elems = head_dim >> 5;
    uint64_t bh = (uint64_t)b * n_head + h;
    const float* qh = d_q_batch + bh * head_dim;

    float q_reg[16], o_reg[16];
    for (uint32_t j = 0; j < elems; j++) { q_reg[j] = qh[j * 32 + lane]; o_reg[j] = 0.0f; }
    float m_val = -1e30f, l_val = 0.0f;

    for (uint32_t t = t_start + wave; t < seq_len; t += 4) {
        const uint16_t* kp = d_k_cache + ((uint64_t)t * n_kv_head + kh) * head_dim;
        const uint16_t* vp = d_v_cache + ((uint64_t)t * n_kv_head + kh) * head_dim;
        float dot = 0.0f;
        for (uint32_t j = 0; j < elems; j++) dot = fmaf(q_reg[j], half_to_f32(kp[j * 32 + lane]), dot);
        float score = wave32_sum(dot) * attn_scale;
        float m_new = fmaxf(m_val, score);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float p     = expf(score - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;
        for (uint32_t j = 0; j < elems; j++) o_reg[j] = fmaf(o_reg[j], alpha, p * half_to_f32(vp[j * 32 + lane]));
    }

    __shared__ float s_m[4], s_l[4], s_o[4][512];
    if (lane == 0) { s_m[wave] = m_val; s_l[wave] = l_val; }
    for (uint32_t j = 0; j < elems; j++) s_o[wave][j * 32 + lane] = o_reg[j];
    __syncthreads();

    float g_m = -1e30f;
    for (int w = 0; w < 4; w++) if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
    float g_l = 0.0f, sc[4];
    for (int w = 0; w < 4; w++) { sc[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - g_m) : 0.0f; g_l += s_l[w] * sc[w]; }
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    float* out_h = d_attn_out_batch + bh * head_dim;
    strix_q8_block* q8_h = d_attn_q8_batch + bh * elems;
    for (uint32_t blk = wave; blk < elems; blk += 4) {
        uint32_t d = blk * 32 + lane;
        float v = (sc[0] * s_o[0][d] + sc[1] * s_o[1][d] + sc[2] * s_o[2][d] + sc[3] * s_o[3][d]) * inv_l;
        out_h[d] = v;
        wave32_store_q8_block(v, q8_h + blk, lane);
    }
}

// Batched MoE Top-K Routing: Grid (B), Block (256)
extern "C" __global__ void __launch_bounds__(256)
strix_uni_moe_topk_batch(
    const float* __restrict__ logits_batch,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids_batch,
    float* __restrict__ out_wts_batch,
    uint32_t n_expert,
    uint32_t top_k,
    uint32_t use_sigmoid,
    uint32_t norm_weights,
    float weight_scale)
{
    __shared__ float s_prob[512], s_sel[512], smx[8];
    uint32_t b   = blockIdx.x;
    uint32_t tid = threadIdx.x;
    const float* logits = logits_batch + (uint64_t)b * n_expert;
    int32_t* out_ids    = out_ids_batch + (uint64_t)b * top_k;
    float* out_wts      = out_wts_batch + (uint64_t)b * top_k;

    if (!use_sigmoid) {
        float mx = -1e30f;
        for (uint32_t i = tid; i < n_expert; i += 256) mx = fmaxf(mx, logits[i]);
        mx = wave32_max(mx);
        if ((tid & 31) == 0) smx[tid >> 5] = mx;
        __syncthreads();
        if (tid < 8) { float v = smx[tid]; for (int d = 4; d > 0; d >>= 1) v = fmaxf(v, __shfl_xor(v, d, 32)); if (tid == 0) smx[0] = v; }
        __syncthreads();
        mx = smx[0];

        float esum = 0.0f;
        for (uint32_t i = tid; i < n_expert; i += 256) { float e = expf(logits[i] - mx); s_prob[i] = e; esum += e; }
        esum = wave32_sum(esum);
        if ((tid & 31) == 0) smx[tid >> 5] = esum;
        __syncthreads();
        if (tid < 8) { float v = smx[tid]; for (int d = 4; d > 0; d >>= 1) v += __shfl_xor(v, d, 32); if (tid == 0) smx[0] = 1.0f / fmaxf(v, 1e-30f); }
        __syncthreads();
        float inv_s = smx[0];
        for (uint32_t i = tid; i < n_expert; i += 256) { float p = s_prob[i] * inv_s; s_prob[i] = p; s_sel[i] = bias ? (p + bias[i]) : p; }
    } else {
        for (uint32_t i = tid; i < n_expert; i += 256) { float p = 1.0f / (1.0f + expf(-logits[i])); s_prob[i] = p; s_sel[i] = bias ? (p + bias[i]) : p; }
    }
    __syncthreads();

    if (tid == 0) {
        float sum = 0.0f;
        for (uint32_t k = 0; k < top_k; k++) {
            uint32_t best = 0; float bv = -1e30f;
            for (uint32_t i = 0; i < n_expert; i++) if (s_sel[i] > bv) { bv = s_sel[i]; best = i; }
            out_ids[k] = (int32_t)best; s_sel[best] = -1e30f; sum += s_prob[best];
        }
        float inv_norm = norm_weights ? (1.0f / fmaxf(sum, 6.103515625e-5f)) : 1.0f;
        for (uint32_t k = 0; k < top_k; k++) out_wts[k] = s_prob[out_ids[k]] * inv_norm * weight_scale;
    }
}

struct strix_uni_moe_tile {
    uint32_t expert_id;
    uint32_t count;          // 1..16
    uint32_t tok_idx[16];    // 0..B-1
    uint32_t assign_idx[16]; // b * top_k + k
    float    wt[16];
};

extern "C" __global__ void __launch_bounds__(512)
strix_uni_moe_build_tiles(
    const int32_t* __restrict__ route_ids,
    const float* __restrict__ route_wts,
    const float* __restrict__ down_exps_scale,
    uint32_t B,
    uint32_t n_expert,
    uint32_t top_k,
    strix_uni_moe_tile* __restrict__ tiles,
    uint32_t* __restrict__ n_tiles_out)
{
    uint32_t e = threadIdx.x;
    __shared__ uint32_t s_ntiles[512];
    __shared__ uint32_t s_off[512];

    uint32_t total_assign = B * top_k;
    uint32_t cnt = 0;
    if (e < n_expert) {
        for (uint32_t a = 0; a < total_assign; a++) {
            if ((uint32_t)route_ids[a] == e) cnt++;
        }
    }
    s_ntiles[e] = (cnt + 15) >> 4;
    __syncthreads();

    if (e == 0) {
        uint32_t off = 0;
        for (uint32_t i = 0; i < n_expert; i++) { s_off[i] = off; off += s_ntiles[i]; }
        *n_tiles_out = off;
    }
    __syncthreads();

    if (cnt > 0) {
        uint32_t cur_tile = s_off[e];
        uint32_t in_tile  = 0;
        float escale = down_exps_scale ? down_exps_scale[e] : 1.0f;
        for (uint32_t a = 0; a < total_assign; a++) {
            if ((uint32_t)route_ids[a] == e) {
                if (in_tile == 0) tiles[cur_tile].expert_id = e;
                tiles[cur_tile].tok_idx[in_tile]    = a / top_k;
                tiles[cur_tile].assign_idx[in_tile] = a;
                tiles[cur_tile].wt[in_tile]         = route_wts[a] * escale;
                in_tile++;
                if (in_tile == 16) {
                    tiles[cur_tile].count = 16;
                    cur_tile++;
                    in_tile = 0;
                }
            }
        }
        if (in_tile > 0) tiles[cur_tile].count = in_tile;
    }
}

static __device__ __forceinline__ void umat_grouped_chunk8(
    const void* __restrict__ p0, const void* __restrict__ p1,
    const void* __restrict__ p2, const void* __restrict__ p3,
    uint32_t dtype, uint32_t rep, uint64_t row_idx,
    const strix_q8_block* __restrict__ xq_base,
    const float* __restrict__ xf32_base,
    const uint32_t* __restrict__ indices,
    uint32_t m_base, uint32_t mc, uint32_t K, uint32_t lane,
    float out[8])
{
    #pragma unroll
    for (int k = 0; k < 8; k++) out[k] = 0.0f;

    if (rep && dtype == DTYPE_Q4_K) {
        uint32_t nb = K >> 8, x_stride = K >> 5;
        uint32_t sb_off = lane >> 3, c = (lane >> 1) & 3, half = lane & 1, shift = c * 12;
        const u32x4* rqs = reinterpret_cast<const u32x4*>((const uint8_t*)p0 + row_idx * nb * 128);
        const u32x4* rm  = reinterpret_cast<const u32x4*>((const uint32_t*)p1 + row_idx * nb * 4);
        for (uint32_t sb_base = 0; sb_base < nb; sb_base += 4) {
            uint32_t sb = sb_base + sb_off;
            if (sb < nb) {
                u32x4 q = rqs[sb * 8 + c * 2 + half], meta = rm[sb];
                float d = half_to_f32((uint16_t)(meta[0] & 0xFFFFu)), dm = half_to_f32((uint16_t)(meta[0] >> 16));
                uint64_t sc_a = (uint64_t)meta[1] | ((uint64_t)(meta[2] & 0xFFFFu) << 32);
                uint64_t m_a  = (uint64_t)(meta[2] >> 16) | ((uint64_t)meta[3] << 16);
                float sc_l = (float)((sc_a >> shift) & 63u), sc_h = (float)((sc_a >> (shift + 6)) & 63u);
                float m_l  = (float)((m_a  >> shift) & 63u), m_h  = (float)((m_a  >> (shift + 6)) & 63u);
                uint32_t ql0 = q[0]&0x0F0F0F0Fu, ql1 = q[1]&0x0F0F0F0Fu, ql2 = q[2]&0x0F0F0F0Fu, ql3 = q[3]&0x0F0F0F0Fu;
                uint32_t qh0 = (q[0]>>4)&0x0F0F0F0Fu, qh1 = (q[1]>>4)&0x0F0F0F0Fu, qh2 = (q[2]>>4)&0x0F0F0F0Fu, qh3 = (q[3]>>4)&0x0F0F0F0Fu;
                #pragma unroll
                for (uint32_t m = 0; m < 8; m++) {
                    if (m < mc) {
                        const strix_q8_block* xq = xq_base + (uint64_t)indices[m_base + m] * x_stride;
                        const strix_q8_block& xb_lo = xq[sb * 8 + c * 2], &xb_hi = xq[sb * 8 + c * 2 + 1];
                        u32x4 x_lo = *reinterpret_cast<const u32x4*>(xb_lo.qs + half * 16);
                        u32x4 x_hi = *reinterpret_cast<const u32x4*>(xb_hi.qs + half * 16);
                        int32_t dl = v_dot4_i8(ql0, x_lo[0], 0);
                        dl = v_dot4_i8(ql1, x_lo[1], dl); dl = v_dot4_i8(ql2, x_lo[2], dl); dl = v_dot4_i8(ql3, x_lo[3], dl);
                        int32_t dh = v_dot4_i8(qh0, x_hi[0], 0);
                        dh = v_dot4_i8(qh1, x_hi[1], dh); dh = v_dot4_i8(qh2, x_hi[2], dh); dh = v_dot4_i8(qh3, x_hi[3], dh);
                        float s_lo = half ? xb_lo.s1 : xb_lo.s0, s_hi = half ? xb_hi.s1 : xb_hi.s0;
                        out[m] = fmaf(d, sc_l * xb_lo.d * (float)dl + sc_h * xb_hi.d * (float)dh,
                                      fmaf(-dm, m_l * s_lo + m_h * s_hi, out[m]));
                    }
                }
            }
        }
    } else if (rep && dtype == DTYPE_Q6_K) {
        uint32_t nb = K >> 8, x_stride = K >> 5;
        uint32_t sb_off = lane >> 3, g = lane & 7;
        const u32x4* rql = reinterpret_cast<const u32x4*>((const uint8_t*)p0 + row_idx * nb * 128);
        const u32x2* rqh = reinterpret_cast<const u32x2*>((const uint8_t*)p1 + row_idx * nb * 64);
        const int8_t* rsc = (const int8_t*)p2 + row_idx * nb * 16;
        const uint16_t* rd = (const uint16_t*)p3 + row_idx * nb;
        for (uint32_t sb_base = 0; sb_base < nb; sb_base += 4) {
            uint32_t sb = sb_base + sb_off;
            if (sb < nb) {
                u32x4 ql = rql[sb * 8 + g]; u32x2 qh = rqh[sb * 8 + g];
                float sc0 = (float)rsc[sb * 16 + g * 2], sc1 = (float)rsc[sb * 16 + g * 2 + 1], d = half_to_f32(rd[sb]);
                uint32_t h0 = qh[0], h1 = qh[1];
                uint32_t q0 = (ql[0]&0x0F0F0F0Fu)|((h0<<4)&0x30303030u), q1 = (ql[1]&0x0F0F0F0Fu)|((h0<<2)&0x30303030u);
                uint32_t q2 = (ql[2]&0x0F0F0F0Fu)|(h0&0x30303030u),      q3 = (ql[3]&0x0F0F0F0Fu)|((h0>>2)&0x30303030u);
                uint32_t r0 = ((ql[0]>>4)&0x0F0F0F0Fu)|((h1<<4)&0x30303030u), r1 = ((ql[1]>>4)&0x0F0F0F0Fu)|((h1<<2)&0x30303030u);
                uint32_t r2 = ((ql[2]>>4)&0x0F0F0F0Fu)|(h1&0x30303030u),      r3 = ((ql[3]>>4)&0x0F0F0F0Fu)|((h1>>2)&0x30303030u);
                #pragma unroll
                for (uint32_t m = 0; m < 8; m++) {
                    if (m < mc) {
                        const strix_q8_block& xb = xq_base[(uint64_t)indices[m_base + m] * x_stride + sb * 8 + g];
                        u32x4 x0 = *reinterpret_cast<const u32x4*>(xb.qs), x1 = *reinterpret_cast<const u32x4*>(xb.qs + 16);
                        int32_t dot0 = v_dot4_i8(q0, x0[0], 0);
                        dot0 = v_dot4_i8(q1, x0[1], dot0); dot0 = v_dot4_i8(q2, x0[2], dot0); dot0 = v_dot4_i8(q3, x0[3], dot0);
                        int32_t dot1 = v_dot4_i8(r0, x1[0], 0);
                        dot1 = v_dot4_i8(r1, x1[1], dot1); dot1 = v_dot4_i8(r2, x1[2], dot1); dot1 = v_dot4_i8(r3, x1[3], dot1);
                        out[m] = fmaf(d, sc0 * fmaf(xb.d, (float)dot0, -32.0f * xb.s0) + sc1 * fmaf(xb.d, (float)dot1, -32.0f * xb.s1), out[m]);
                    }
                }
            }
        }
    } else if (dtype == DTYPE_Q5_1) {
        uint32_t nb = K >> 5;
        const raw_q5_1* row_b = (const raw_q5_1*)p0 + row_idx * nb;
        for (uint32_t b_base = 0; b_base < nb; b_base += 32) {
            uint32_t bi = b_base + lane;
            if (bi < nb) {
                const raw_q5_1& blk = row_b[bi];
                float d = half_to_f32(blk.d), m_val = half_to_f32(blk.m);
                uint32_t qh, qs0, qs1, qs2, qs3;
                __builtin_memcpy(&qh, blk.qh, 4);
                __builtin_memcpy(&qs0, blk.qs + 0, 4); __builtin_memcpy(&qs1, blk.qs + 4, 4);
                __builtin_memcpy(&qs2, blk.qs + 8, 4); __builtin_memcpy(&qs3, blk.qs + 12, 4);
                auto expand4_b4 = [](uint32_t bits4) -> uint32_t {
                    return ((bits4 & 1u) << 4) | ((bits4 & 2u) << 11) | ((bits4 & 4u) << 18) | ((bits4 & 8u) << 25);
                };
                uint32_t lo0 = (qs0 & 0x0F0F0F0Fu) | expand4_b4(qh >> 0),  lo1 = (qs1 & 0x0F0F0F0Fu) | expand4_b4(qh >> 4);
                uint32_t lo2 = (qs2 & 0x0F0F0F0Fu) | expand4_b4(qh >> 8),  lo3 = (qs3 & 0x0F0F0F0Fu) | expand4_b4(qh >> 12);
                uint32_t hi0 = ((qs0 >> 4) & 0x0F0F0F0Fu) | expand4_b4(qh >> 16), hi1 = ((qs1 >> 4) & 0x0F0F0F0Fu) | expand4_b4(qh >> 20);
                uint32_t hi2 = ((qs2 >> 4) & 0x0F0F0F0Fu) | expand4_b4(qh >> 24), hi3 = ((qs3 >> 4) & 0x0F0F0F0Fu) | expand4_b4(qh >> 28);
                #pragma unroll
                for (uint32_t m = 0; m < 8; m++) {
                    if (m < mc) {
                        const strix_q8_block& xb = xq_base[(uint64_t)indices[m_base + m] * nb + bi];
                        u32x4 x0 = *reinterpret_cast<const u32x4*>(xb.qs), x1 = *reinterpret_cast<const u32x4*>(xb.qs + 16);
                        int32_t dot = v_dot4_i8(lo0, x0[0], 0);
                        dot = v_dot4_i8(lo1, x0[1], dot); dot = v_dot4_i8(lo2, x0[2], dot); dot = v_dot4_i8(lo3, x0[3], dot);
                        dot = v_dot4_i8(hi0, x1[0], dot); dot = v_dot4_i8(hi1, x1[1], dot); dot = v_dot4_i8(hi2, x1[2], dot); dot = v_dot4_i8(hi3, x1[3], dot);
                        out[m] = fmaf(d * xb.d, (float)dot, fmaf(m_val, xb.s0 + xb.s1, out[m]));
                    }
                }
            }
        }
    } else if (rep && dtype == DTYPE_Q8_0) {
        uint32_t nb = K >> 5, b_off = lane >> 1, half = lane & 1;
        const u32x4* rqs = reinterpret_cast<const u32x4*>((const int8_t*)p0 + row_idx * K);
        const uint16_t* rd = (const uint16_t*)p1 + row_idx * nb;
        for (uint32_t b_base = 0; b_base < nb; b_base += 16) {
            uint32_t b = b_base + b_off;
            if (b < nb) {
                u32x4 wq = rqs[b * 2 + half]; float dw = half_to_f32(rd[b]);
                #pragma unroll
                for (uint32_t m = 0; m < 8; m++) {
                    if (m < mc) {
                        const strix_q8_block& xb = xq_base[(uint64_t)indices[m_base + m] * nb + b];
                        u32x4 xv = *reinterpret_cast<const u32x4*>(xb.qs + half * 16);
                        int32_t dot = v_dot4_i8(wq[0], xv[0], 0);
                        dot = v_dot4_i8(wq[1], xv[1], dot); dot = v_dot4_i8(wq[2], xv[2], dot); dot = v_dot4_i8(wq[3], xv[3], dot);
                        out[m] = fmaf((float)dot, dw * xb.d, out[m]);
                    }
                }
            }
        }
    } else {
        const uint8_t* rp = (const uint8_t*)p0 + row_idx * row_bytes_for_type(dtype, K);
        for (uint32_t m = 0; m < mc; m++) {
            float v = universal_wave32_dot(rp, dtype, xf32_base + (uint64_t)indices[m_base + m] * K, K, lane);
            if      (m == 0) out[0] = v;
            else if (m == 1) out[1] = v;
            else if (m == 2) out[2] = v;
            else if (m == 3) out[3] = v;
            else if (m == 4) out[4] = v;
            else if (m == 5) out[5] = v;
            else if (m == 6) out[6] = v;
            else             out[7] = v;
        }
        return;
    }

    #pragma unroll
    for (uint32_t m = 0; m < 8; m++) {
        if (m < mc) out[m] = wave32_sum(out[m]);
    }
}

// Grouped Batched MoE Gate+Up: Grid ((N_exp + 1) / 2, max_tiles), Block (64)
extern "C" __global__ void __launch_bounds__(64)
strix_uni_moe_grouped_gu(
    const void* __restrict__ gp0, const void* __restrict__ gp1,
    const void* __restrict__ gp2, const void* __restrict__ gp3,
    uint32_t dtype_g, uint32_t rep_g,
    const void* __restrict__ up0, const void* __restrict__ up1,
    const void* __restrict__ up2, const void* __restrict__ up3,
    uint32_t dtype_u, uint32_t rep_u,
    uint32_t merged_gate_up,
    const strix_uni_moe_tile* __restrict__ tiles,
    const uint32_t* __restrict__ n_tiles_ptr,
    const strix_q8_block* __restrict__ xq_batch,
    const float* __restrict__ xf32_batch,
    float* __restrict__ moe_act_out,
    uint32_t N_exp, uint32_t K, uint32_t is_geglu)
{
    uint32_t tile_id = blockIdx.y;
    if (tile_id >= *n_tiles_ptr) return;
    const strix_uni_moe_tile& tile = tiles[tile_id];
    uint32_t tm = tile.count;
    if (tm == 0) return;

    uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + wave;
    if (row >= N_exp) return;

    uint64_t rg = merged_gate_up ? ((uint64_t)tile.expert_id * (2 * N_exp) + row) : ((uint64_t)tile.expert_id * N_exp + row);
    uint64_t ru = merged_gate_up ? (rg + N_exp) : ((uint64_t)tile.expert_id * N_exp + row);
    const void *u0 = merged_gate_up ? gp0 : up0, *u1 = merged_gate_up ? gp1 : up1;
    const void *u2 = merged_gate_up ? gp2 : up2, *u3 = merged_gate_up ? gp3 : up3;
    uint32_t du = merged_gate_up ? dtype_g : dtype_u, rpu = merged_gate_up ? rep_g : rep_u;

    for (uint32_t mb = 0; mb < tm; mb += 8) {
        uint32_t mc = (mb + 8 <= tm) ? 8 : (tm - mb);
        float ag[8], au[8];
        umat_grouped_chunk8(gp0, gp1, gp2, gp3, dtype_g, rep_g, rg, xq_batch, xf32_batch, tile.tok_idx, mb, mc, K, lane, ag);
        umat_grouped_chunk8(u0,  u1,  u2,  u3,  du,      rpu,   ru, xq_batch, xf32_batch, tile.tok_idx, mb, mc, K, lane, au);
        if (lane == 0) {
            #pragma unroll
            for (uint32_t m = 0; m < 8; m++) {
                if (m < mc) {
                    float g = ag[m], u = au[m];
                    moe_act_out[(uint64_t)tile.assign_idx[mb + m] * N_exp + row] = (is_geglu ? gelu_tanh(g) : silu_f(g)) * u;
                }
            }
        }
    }
}

// Grouped Batched MoE Down: Grid ((N_out + 1) / 2, max_tiles), Block (64)
extern "C" __global__ void __launch_bounds__(64)
strix_uni_moe_grouped_dn(
    const void* __restrict__ p0, const void* __restrict__ p1,
    const void* __restrict__ p2, const void* __restrict__ p3,
    uint32_t dtype_d, uint32_t rep_d,
    const strix_uni_moe_tile* __restrict__ tiles,
    const uint32_t* __restrict__ n_tiles_ptr,
    const strix_q8_block* __restrict__ moe_q8_batch,
    const float* __restrict__ moe_f32_batch,
    float* __restrict__ moe_parts_out,
    uint32_t N_out, uint32_t K_exp)
{
    uint32_t tile_id = blockIdx.y;
    if (tile_id >= *n_tiles_ptr) return;
    const strix_uni_moe_tile& tile = tiles[tile_id];
    uint32_t tm = tile.count;
    if (tm == 0) return;

    uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = blockIdx.x * 2 + wave;
    if (row >= N_out) return;

    uint64_t erow = (uint64_t)tile.expert_id * N_out + row;
    for (uint32_t mb = 0; mb < tm; mb += 8) {
        uint32_t mc = (mb + 8 <= tm) ? 8 : (tm - mb);
        float av[8];
        umat_grouped_chunk8(p0, p1, p2, p3, dtype_d, rep_d, erow, moe_q8_batch, moe_f32_batch, tile.assign_idx, mb, mc, K_exp, lane, av);
        if (lane == 0) {
            #pragma unroll
            for (uint32_t m = 0; m < 8; m++) {
                if (m < mc) {
                    moe_parts_out[(uint64_t)tile.assign_idx[mb + m] * N_out + row] = tile.wt[mb + m] * av[m];
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
strix_uni_moe_reduce_batch(
    const float* __restrict__ moe_parts,
    float* __restrict__ moe_out,
    uint32_t N_out,
    uint32_t top_k)
{
    uint32_t b = blockIdx.y;
    uint32_t i = blockIdx.x * 256 + threadIdx.x;
    if (i >= N_out) return;
    const float* base = moe_parts + (uint64_t)b * top_k * N_out + i;
    float s = 0.0f;
    for (uint32_t k = 0; k < top_k; k++) s += base[(uint64_t)k * N_out];
    moe_out[(uint64_t)b * N_out + i] = s;
}
