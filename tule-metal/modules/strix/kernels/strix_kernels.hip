#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

struct __attribute__((aligned(16))) strix_q8_block {
    int8_t qs[32];
    float  d;
    float  s0;   // d * sum(qs[0..15])  (exact quantized sum -> 128/128 token parity!)
    float  s1;   // d * sum(qs[16..31])
    float  _pad;
};

struct strix_decode_state {
    int32_t token_id;
    int32_t pos;
    int32_t max_ctx;
    int32_t step;
};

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

static __device__ __forceinline__ float wave16_sum(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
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

static __device__ __forceinline__ void wave32_store_q8_block(float v, strix_q8_block* dst, uint32_t lane) {
    float amax = wave32_max(fabsf(v));
    float d = amax / 127.0f;
    float inv_d = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    dst->qs[lane] = (int8_t)q;

    int32_t qs = q;
    qs += __shfl_xor(qs, 1, 32);
    qs += __shfl_xor(qs, 2, 32);
    qs += __shfl_xor(qs, 4, 32);
    qs += __shfl_xor(qs, 8, 32);
    if (lane == 0) {
        dst->d = d;
        dst->s0 = d * (float)qs;
        dst->_pad = 0.0f;
    } else if (lane == 16) {
        dst->s1 = d * (float)qs;
    }
}

// =========================================================================
// 1. Activation Quantization & RMSNorm
// =========================================================================

extern "C" __global__ void __launch_bounds__(32)
strix_quantize_x_q8(const float* __restrict__ x, strix_q8_block* __restrict__ out, uint32_t n_blocks) {
    uint32_t b = blockIdx.x;
    if (b >= n_blocks) return;
    uint32_t lane = threadIdx.x;
    wave32_store_q8_block(x[b * 32 + lane], out + b, lane);
}

extern "C" __global__ void __launch_bounds__(256)
strix_rmsnorm_q8(
    const float* __restrict__ x_batch,
    const float* __restrict__ w,
    strix_q8_block* __restrict__ out_q8,
    float* __restrict__ out_f32,
    uint32_t N,
    float eps)
{
    uint32_t tok = blockIdx.x;
    const float* x = x_batch + (uint64_t)tok * N;
    strix_q8_block* dst_q8 = out_q8 + (uint64_t)tok * (N >> 5);
    float* dst_f32 = out_f32 ? (out_f32 + (uint64_t)tok * N) : nullptr;

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31;

    float ss = 0.0f;
    for (uint32_t i = tid; i < N; i += 256) {
        float v = x[i];
        ss = fmaf(v, v, ss);
    }
    ss = wave32_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        t = wave32_sum(t);
        if (lane == 0) smem[0] = rsqrtf(t / (float)N + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    uint32_t nb = N >> 5;
    for (uint32_t b = wave; b < nb; b += 8) {
        uint32_t idx = b * 32 + lane;
        float nv = x[idx] * inv_rms * w[idx];
        if (dst_f32) dst_f32[idx] = nv;
        wave32_store_q8_block(nv, dst_q8 + b, lane);
    }
}

// =========================================================================
// 2. Embedding Lookup (Repacked Q4_K -> FP32 x[2048])
// =========================================================================

extern "C" __global__ void __launch_bounds__(32)
strix_embed_q4k_decode(
    const uint8_t* __restrict__ emb_qs,
    const uint32_t* __restrict__ emb_meta,
    const strix_decode_state* __restrict__ d_state,
    float* __restrict__ d_x,
    uint32_t K)
{
    uint32_t sb = blockIdx.x;
    uint32_t nb = K >> 8;
    if (sb >= nb) return;
    uint32_t lane = threadIdx.x;
    uint32_t tok = (uint32_t)d_state->token_id;

    uint64_t sb_idx = (uint64_t)tok * nb + sb;
    const uint8_t* qs = emb_qs + sb_idx * 128;
    u32x4 meta = *reinterpret_cast<const u32x4*>(emb_meta + sb_idx * 4);

    float d    = half_to_f32((uint16_t)(meta[0] & 0xFFFFu));
    float dmin = half_to_f32((uint16_t)(meta[0] >> 16));
    uint64_t sc_all = (uint64_t)meta[1] | ((uint64_t)(meta[2] & 0xFFFFu) << 32);
    uint64_t m_all  = (uint64_t)(meta[2] >> 16) | ((uint64_t)meta[3] << 16);

    float* out = d_x + sb * 256;
    for (uint32_t c = 0; c < 4; c++) {
        uint32_t shift = c * 12;
        float sc_lo = (float)((sc_all >> shift) & 63u);
        float sc_hi = (float)((sc_all >> (shift + 6)) & 63u);
        float m_lo  = (float)((m_all  >> shift) & 63u);
        float m_hi  = (float)((m_all  >> (shift + 6)) & 63u);
        uint8_t byte = qs[c * 32 + lane];
        out[c * 64 + lane]      = d * sc_lo * (float)(byte & 0xFu) - dmin * m_lo;
        out[c * 64 + 32 + lane] = d * sc_hi * (float)(byte >> 4)   - dmin * m_hi;
    }
}

// =========================================================================
// 3. High-Occupancy Zero-LDS Cached-Scale Quantized GEMV Primitives (gfx1151!)
//    Tuned Rule: Block(64) = 2 waves/WG, 1 row/wave, ZERO LDS, cached loads!
// =========================================================================

template<uint32_t NB>
static __device__ __forceinline__ float q4k_wave_dot_fixed(
    const u32x4* __restrict__ row_qs,
    const u32x4* __restrict__ row_meta,
    const strix_q8_block* __restrict__ xq_buf,
    uint32_t lane)
{
    uint32_t sb_off = lane >> 3;
    uint32_t c      = (lane >> 1) & 3;
    uint32_t half   = lane & 1;
    uint32_t shift  = c * 12;
    float acc = 0.0f;

    #pragma unroll
    for (uint32_t sb_base = 0; sb_base < NB; sb_base += 4) {
        uint32_t sb = sb_base + sb_off;
        u32x4 q    = row_qs[sb * 8 + c * 2 + half];
        u32x4 meta = row_meta[sb];

        float d    = half_to_f32((uint16_t)(meta[0] & 0xFFFFu));
        float dmin = half_to_f32((uint16_t)(meta[0] >> 16));
        uint64_t sc_all = (uint64_t)meta[1] | ((uint64_t)(meta[2] & 0xFFFFu) << 32);
        uint64_t m_all  = (uint64_t)(meta[2] >> 16) | ((uint64_t)meta[3] << 16);

        uint32_t sc_lo = (uint32_t)((sc_all >> shift) & 63u);
        uint32_t sc_hi = (uint32_t)((sc_all >> (shift + 6)) & 63u);
        uint32_t m_lo  = (uint32_t)((m_all  >> shift) & 63u);
        uint32_t m_hi  = (uint32_t)((m_all  >> (shift + 6)) & 63u);

        const strix_q8_block& xb_lo = xq_buf[sb * 8 + c * 2];
        const strix_q8_block& xb_hi = xq_buf[sb * 8 + c * 2 + 1];
        u32x4 x_lo = *reinterpret_cast<const u32x4*>(xb_lo.qs + half * 16);
        u32x4 x_hi = *reinterpret_cast<const u32x4*>(xb_hi.qs + half * 16);

        int32_t dot_lo = v_dot4_i8(q[0] & 0x0F0F0F0Fu, x_lo[0], 0);
        dot_lo = v_dot4_i8(q[1] & 0x0F0F0F0Fu, x_lo[1], dot_lo);
        dot_lo = v_dot4_i8(q[2] & 0x0F0F0F0Fu, x_lo[2], dot_lo);
        dot_lo = v_dot4_i8(q[3] & 0x0F0F0F0Fu, x_lo[3], dot_lo);

        int32_t dot_hi = v_dot4_i8((q[0] >> 4) & 0x0F0F0F0Fu, x_hi[0], 0);
        dot_hi = v_dot4_i8((q[1] >> 4) & 0x0F0F0F0Fu, x_hi[1], dot_hi);
        dot_hi = v_dot4_i8((q[2] >> 4) & 0x0F0F0F0Fu, x_hi[2], dot_hi);
        dot_hi = v_dot4_i8((q[3] >> 4) & 0x0F0F0F0Fu, x_hi[3], dot_hi);

        float s_lo = half ? xb_lo.s1 : xb_lo.s0;
        float s_hi = half ? xb_hi.s1 : xb_hi.s0;

        float term_d = (float)sc_lo * xb_lo.d * (float)dot_lo + (float)sc_hi * xb_hi.d * (float)dot_hi;
        float term_m = (float)m_lo * s_lo + (float)m_hi * s_hi;
        acc = fmaf(d, term_d, fmaf(-dmin, term_m, acc));
    }
    return wave32_sum(acc);
}

static __device__ __forceinline__ float q4k_wave_dot(
    const u32x4* __restrict__ row_qs,
    const u32x4* __restrict__ row_meta,
    const strix_q8_block* __restrict__ xq_buf,
    uint32_t nb,
    uint32_t lane)
{
    if (nb == 8)  return q4k_wave_dot_fixed<8>(row_qs, row_meta, xq_buf, lane);
    if (nb == 20) return q4k_wave_dot_fixed<20>(row_qs, row_meta, xq_buf, lane);
    uint32_t sb_off = lane >> 3;
    uint32_t c      = (lane >> 1) & 3;
    uint32_t half   = lane & 1;
    uint32_t shift  = c * 12;
    float acc = 0.0f;

    for (uint32_t sb_base = 0; sb_base < nb; sb_base += 4) {
        uint32_t sb = sb_base + sb_off;
        if (sb < nb) {
            u32x4 q    = row_qs[sb * 8 + c * 2 + half];
            u32x4 meta = row_meta[sb];

            float d    = half_to_f32((uint16_t)(meta[0] & 0xFFFFu));
            float dmin = half_to_f32((uint16_t)(meta[0] >> 16));
            uint64_t sc_all = (uint64_t)meta[1] | ((uint64_t)(meta[2] & 0xFFFFu) << 32);
            uint64_t m_all  = (uint64_t)(meta[2] >> 16) | ((uint64_t)meta[3] << 16);

            uint32_t sc_lo = (uint32_t)((sc_all >> shift) & 63u);
            uint32_t sc_hi = (uint32_t)((sc_all >> (shift + 6)) & 63u);
            uint32_t m_lo  = (uint32_t)((m_all  >> shift) & 63u);
            uint32_t m_hi  = (uint32_t)((m_all  >> (shift + 6)) & 63u);

            const strix_q8_block& xb_lo = xq_buf[sb * 8 + c * 2];
            const strix_q8_block& xb_hi = xq_buf[sb * 8 + c * 2 + 1];
            u32x4 x_lo = *reinterpret_cast<const u32x4*>(xb_lo.qs + half * 16);
            u32x4 x_hi = *reinterpret_cast<const u32x4*>(xb_hi.qs + half * 16);

            int32_t dot_lo = v_dot4_i8(q[0] & 0x0F0F0F0Fu, x_lo[0], 0);
            dot_lo = v_dot4_i8(q[1] & 0x0F0F0F0Fu, x_lo[1], dot_lo);
            dot_lo = v_dot4_i8(q[2] & 0x0F0F0F0Fu, x_lo[2], dot_lo);
            dot_lo = v_dot4_i8(q[3] & 0x0F0F0F0Fu, x_lo[3], dot_lo);

            int32_t dot_hi = v_dot4_i8((q[0] >> 4) & 0x0F0F0F0Fu, x_hi[0], 0);
            dot_hi = v_dot4_i8((q[1] >> 4) & 0x0F0F0F0Fu, x_hi[1], dot_hi);
            dot_hi = v_dot4_i8((q[2] >> 4) & 0x0F0F0F0Fu, x_hi[2], dot_hi);
            dot_hi = v_dot4_i8((q[3] >> 4) & 0x0F0F0F0Fu, x_hi[3], dot_hi);

            float s_lo = half ? xb_lo.s1 : xb_lo.s0;
            float s_hi = half ? xb_hi.s1 : xb_hi.s0;

            float term_d = (float)sc_lo * xb_lo.d * (float)dot_lo + (float)sc_hi * xb_hi.d * (float)dot_hi;
            float term_m = (float)m_lo * s_lo + (float)m_hi * s_hi;
            acc = fmaf(d, term_d, fmaf(-dmin, term_m, acc));
        }
    }
    return wave32_sum(acc);
}

static __device__ __forceinline__ float q4k_halfwave_dot_nb6(
    const u32x4* __restrict__ row_qs,
    const u32x4* __restrict__ row_meta,
    const strix_q8_block* __restrict__ xq_buf,
    uint32_t sub_lane)
{
    uint32_t sb_off = sub_lane >> 3;
    uint32_t c      = (sub_lane >> 1) & 3;
    uint32_t half   = sub_lane & 1;
    uint32_t shift  = c * 12;
    float acc = 0.0f;

    #pragma unroll
    for (uint32_t sb_base = 0; sb_base < 6; sb_base += 2) {
        uint32_t sb = sb_base + sb_off;
        u32x4 q    = row_qs[sb * 8 + c * 2 + half];
        u32x4 meta = row_meta[sb];

        float d    = half_to_f32((uint16_t)(meta[0] & 0xFFFFu));
        float dmin = half_to_f32((uint16_t)(meta[0] >> 16));
        uint64_t sc_all = (uint64_t)meta[1] | ((uint64_t)(meta[2] & 0xFFFFu) << 32);
        uint64_t m_all  = (uint64_t)(meta[2] >> 16) | ((uint64_t)meta[3] << 16);

        uint32_t sc_lo = (uint32_t)((sc_all >> shift) & 63u);
        uint32_t sc_hi = (uint32_t)((sc_all >> (shift + 6)) & 63u);
        uint32_t m_lo  = (uint32_t)((m_all  >> shift) & 63u);
        uint32_t m_hi  = (uint32_t)((m_all  >> (shift + 6)) & 63u);

        const strix_q8_block& xb_lo = xq_buf[sb * 8 + c * 2];
        const strix_q8_block& xb_hi = xq_buf[sb * 8 + c * 2 + 1];
        u32x4 x_lo = *reinterpret_cast<const u32x4*>(xb_lo.qs + half * 16);
        u32x4 x_hi = *reinterpret_cast<const u32x4*>(xb_hi.qs + half * 16);

        int32_t dot_lo = v_dot4_i8(q[0] & 0x0F0F0F0Fu, x_lo[0], 0);
        dot_lo = v_dot4_i8(q[1] & 0x0F0F0F0Fu, x_lo[1], dot_lo);
        dot_lo = v_dot4_i8(q[2] & 0x0F0F0F0Fu, x_lo[2], dot_lo);
        dot_lo = v_dot4_i8(q[3] & 0x0F0F0F0Fu, x_lo[3], dot_lo);

        int32_t dot_hi = v_dot4_i8((q[0] >> 4) & 0x0F0F0F0Fu, x_hi[0], 0);
        dot_hi = v_dot4_i8((q[1] >> 4) & 0x0F0F0F0Fu, x_hi[1], dot_hi);
        dot_hi = v_dot4_i8((q[2] >> 4) & 0x0F0F0F0Fu, x_hi[2], dot_hi);
        dot_hi = v_dot4_i8((q[3] >> 4) & 0x0F0F0F0Fu, x_hi[3], dot_hi);

        float s_lo = half ? xb_lo.s1 : xb_lo.s0;
        float s_hi = half ? xb_hi.s1 : xb_hi.s0;
        float term_d = (float)sc_lo * xb_lo.d * (float)dot_lo + (float)sc_hi * xb_hi.d * (float)dot_hi;
        float term_m = (float)m_lo * s_lo + (float)m_hi * s_hi;
        acc = fmaf(d, term_d, fmaf(-dmin, term_m, acc));
    }
    return wave16_sum(acc);
}

static __device__ __forceinline__ float q6k_wave_dot(
    const u32x4* __restrict__ row_ql,
    const u32x2* __restrict__ row_qh,
    const int8_t* __restrict__ row_sc,
    const uint16_t* __restrict__ row_d,
    const strix_q8_block* __restrict__ xq_buf,
    uint32_t nb,
    uint32_t lane)
{
    uint32_t sb_off = lane >> 3;
    uint32_t g      = lane & 7;
    float acc = 0.0f;

    if (nb == 8) {
        #pragma unroll
        for (uint32_t sb_base = 0; sb_base < 8; sb_base += 4) {
            uint32_t sb = sb_base + sb_off;
            u32x4 ql = row_ql[sb * 8 + g];
            u32x2 qh = row_qh[sb * 8 + g];
            int32_t sc0 = (int32_t)row_sc[sb * 16 + g * 2];
            int32_t sc1 = (int32_t)row_sc[sb * 16 + g * 2 + 1];
            float d = half_to_f32(row_d[sb]);

            const strix_q8_block& xb = xq_buf[sb * 8 + g];
            u32x4 x0 = *reinterpret_cast<const u32x4*>(xb.qs);
            u32x4 x1 = *reinterpret_cast<const u32x4*>(xb.qs + 16);

            uint32_t h0 = qh[0];
            uint32_t q0 = (ql[0] & 0x0F0F0F0Fu) | ((h0 << 4) & 0x30303030u);
            uint32_t q1 = (ql[1] & 0x0F0F0F0Fu) | ((h0 << 2) & 0x30303030u);
            uint32_t q2 = (ql[2] & 0x0F0F0F0Fu) | ( h0       & 0x30303030u);
            uint32_t q3 = (ql[3] & 0x0F0F0F0Fu) | ((h0 >> 2) & 0x30303030u);
            int32_t dot0 = v_dot4_i8(q0, x0[0], 0);
            dot0 = v_dot4_i8(q1, x0[1], dot0);
            dot0 = v_dot4_i8(q2, x0[2], dot0);
            dot0 = v_dot4_i8(q3, x0[3], dot0);

            uint32_t h1 = qh[1];
            uint32_t r0 = ((ql[0] >> 4) & 0x0F0F0F0Fu) | ((h1 << 4) & 0x30303030u);
            uint32_t r1 = ((ql[1] >> 4) & 0x0F0F0F0Fu) | ((h1 << 2) & 0x30303030u);
            uint32_t r2 = ((ql[2] >> 4) & 0x0F0F0F0Fu) | ( h1       & 0x30303030u);
            uint32_t r3 = ((ql[3] >> 4) & 0x0F0F0F0Fu) | ((h1 >> 2) & 0x30303030u);
            int32_t dot1 = v_dot4_i8(r0, x1[0], 0);
            dot1 = v_dot4_i8(r1, x1[1], dot1);
            dot1 = v_dot4_i8(r2, x1[2], dot1);
            dot1 = v_dot4_i8(r3, x1[3], dot1);

            float t0 = (float)sc0 * fmaf(xb.d, (float)dot0, -32.0f * xb.s0);
            float t1 = (float)sc1 * fmaf(xb.d, (float)dot1, -32.0f * xb.s1);
            acc = fmaf(d, t0 + t1, acc);
        }
        return wave32_sum(acc);
    }

    for (uint32_t sb_base = 0; sb_base < nb; sb_base += 4) {
        uint32_t sb = sb_base + sb_off;
        if (sb < nb) {
            u32x4 ql = row_ql[sb * 8 + g];
            u32x2 qh = row_qh[sb * 8 + g];
            int32_t sc0 = (int32_t)row_sc[sb * 16 + g * 2];
            int32_t sc1 = (int32_t)row_sc[sb * 16 + g * 2 + 1];
            float d = half_to_f32(row_d[sb]);

            const strix_q8_block& xb = xq_buf[sb * 8 + g];
            u32x4 x0 = *reinterpret_cast<const u32x4*>(xb.qs);
            u32x4 x1 = *reinterpret_cast<const u32x4*>(xb.qs + 16);

            uint32_t h0 = qh[0];
            uint32_t q0 = (ql[0] & 0x0F0F0F0Fu) | ((h0 << 4) & 0x30303030u);
            uint32_t q1 = (ql[1] & 0x0F0F0F0Fu) | ((h0 << 2) & 0x30303030u);
            uint32_t q2 = (ql[2] & 0x0F0F0F0Fu) | ( h0       & 0x30303030u);
            uint32_t q3 = (ql[3] & 0x0F0F0F0Fu) | ((h0 >> 2) & 0x30303030u);

            int32_t dot0 = v_dot4_i8(q0, x0[0], 0);
            dot0 = v_dot4_i8(q1, x0[1], dot0);
            dot0 = v_dot4_i8(q2, x0[2], dot0);
            dot0 = v_dot4_i8(q3, x0[3], dot0);

            uint32_t h1 = qh[1];
            uint32_t r0 = ((ql[0] >> 4) & 0x0F0F0F0Fu) | ((h1 << 4) & 0x30303030u);
            uint32_t r1 = ((ql[1] >> 4) & 0x0F0F0F0Fu) | ((h1 << 2) & 0x30303030u);
            uint32_t r2 = ((ql[2] >> 4) & 0x0F0F0F0Fu) | ( h1       & 0x30303030u);
            uint32_t r3 = ((ql[3] >> 4) & 0x0F0F0F0Fu) | ((h1 >> 2) & 0x30303030u);

            int32_t dot1 = v_dot4_i8(r0, x1[0], 0);
            dot1 = v_dot4_i8(r1, x1[1], dot1);
            dot1 = v_dot4_i8(r2, x1[2], dot1);
            dot1 = v_dot4_i8(r3, x1[3], dot1);

            float t0 = (float)sc0 * fmaf(xb.d, (float)dot0, -32.0f * xb.s0);
            float t1 = (float)sc1 * fmaf(xb.d, (float)dot1, -32.0f * xb.s1);
            acc = fmaf(d, t0 + t1, acc);
        }
    }
    return wave32_sum(acc);
}

static __device__ __forceinline__ float q6k_halfwave_dot_nb6(
    const u32x4* __restrict__ row_ql,
    const u32x2* __restrict__ row_qh,
    const int8_t* __restrict__ row_sc,
    const uint16_t* __restrict__ row_d,
    const strix_q8_block* __restrict__ xq_buf,
    uint32_t sub_lane)
{
    uint32_t sb_off = sub_lane >> 3;
    uint32_t g      = sub_lane & 7;
    float acc = 0.0f;

    #pragma unroll
    for (uint32_t sb_base = 0; sb_base < 6; sb_base += 2) {
        uint32_t sb = sb_base + sb_off;
        u32x4 ql = row_ql[sb * 8 + g];
        u32x2 qh = row_qh[sb * 8 + g];
        int32_t sc0 = (int32_t)row_sc[sb * 16 + g * 2];
        int32_t sc1 = (int32_t)row_sc[sb * 16 + g * 2 + 1];
        float d = half_to_f32(row_d[sb]);

        const strix_q8_block& xb = xq_buf[sb * 8 + g];
        u32x4 x0 = *reinterpret_cast<const u32x4*>(xb.qs);
        u32x4 x1 = *reinterpret_cast<const u32x4*>(xb.qs + 16);

        uint32_t h0 = qh[0];
        uint32_t q0 = (ql[0] & 0x0F0F0F0Fu) | ((h0 << 4) & 0x30303030u);
        uint32_t q1 = (ql[1] & 0x0F0F0F0Fu) | ((h0 << 2) & 0x30303030u);
        uint32_t q2 = (ql[2] & 0x0F0F0F0Fu) | ( h0       & 0x30303030u);
        uint32_t q3 = (ql[3] & 0x0F0F0F0Fu) | ((h0 >> 2) & 0x30303030u);

        int32_t dot0 = v_dot4_i8(q0, x0[0], 0);
        dot0 = v_dot4_i8(q1, x0[1], dot0);
        dot0 = v_dot4_i8(q2, x0[2], dot0);
        dot0 = v_dot4_i8(q3, x0[3], dot0);

        uint32_t h1 = qh[1];
        uint32_t r0 = ((ql[0] >> 4) & 0x0F0F0F0Fu) | ((h1 << 4) & 0x30303030u);
        uint32_t r1 = ((ql[1] >> 4) & 0x0F0F0F0Fu) | ((h1 << 2) & 0x30303030u);
        uint32_t r2 = ((ql[2] >> 4) & 0x0F0F0F0Fu) | ( h1       & 0x30303030u);
        uint32_t r3 = ((ql[3] >> 4) & 0x0F0F0F0Fu) | ((h1 >> 2) & 0x30303030u);

        int32_t dot1 = v_dot4_i8(r0, x1[0], 0);
        dot1 = v_dot4_i8(r1, x1[1], dot1);
        dot1 = v_dot4_i8(r2, x1[2], dot1);
        dot1 = v_dot4_i8(r3, x1[3], dot1);

        float t0 = (float)sc0 * fmaf(xb.d, (float)dot0, -32.0f * xb.s0);
        float t1 = (float)sc1 * fmaf(xb.d, (float)dot1, -32.0f * xb.s1);
        acc = fmaf(d, t0 + t1, acc);
    }
    return wave16_sum(acc);
}

// Keep test_kernels signatures (128 threads, 4 rows/WG) + fast 64-thread production kernels!
extern "C" __global__ void __launch_bounds__(128)
strix_gemv_q8_0(
    const int8_t* __restrict__ d_qs,
    const uint16_t* __restrict__ d_d,
    const strix_q8_block* __restrict__ d_xq,
    float* __restrict__ d_y,
    uint32_t N,
    uint32_t K)
{
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 4 + wave;
    if (row >= N) return;

    uint32_t nb = K >> 5;
    const u32x4* row_qs = reinterpret_cast<const u32x4*>(d_qs + (uint64_t)row * K);
    const uint16_t* row_d = d_d + (uint64_t)row * nb;

    uint32_t b_off = lane >> 1;
    uint32_t half  = lane & 1;
    float acc = 0.0f;
    for (uint32_t b_base = 0; b_base < nb; b_base += 16) {
        uint32_t b = b_base + b_off;
        if (b < nb) {
            u32x4 wq = row_qs[b * 2 + half];
            float dw = half_to_f32(row_d[b]);
            u32x4 xq = *reinterpret_cast<const u32x4*>(d_xq[b].qs + half * 16);
            int32_t dot = v_dot4_i8(wq[0], xq[0], 0);
            dot = v_dot4_i8(wq[1], xq[1], dot);
            dot = v_dot4_i8(wq[2], xq[2], dot);
            dot = v_dot4_i8(wq[3], xq[3], dot);
            acc = fmaf((float)dot, dw * d_xq[b].d, acc);
        }
    }
    acc = wave32_sum(acc);
    if (lane == 0) d_y[row] = acc;
}

// Zero-tail-wave 8-lane/row Q8_0 GEMV for QKV_a [1344 x 2048]:
// 8 lanes/row -> 4 rows/wave -> 8 rows/WG (Block 64, Grid 168 = 336 waves = 8.4 waves/CU -> 1 SINGLE GENERATION!)
extern "C" __global__ void __launch_bounds__(64, 16)
strix_gemv_q8_0_k2048_8lane_b64(
    const int8_t* __restrict__ d_qs,
    const uint16_t* __restrict__ d_d,
    const strix_q8_block* __restrict__ d_xq,
    float* __restrict__ d_y,
    uint32_t N)
{
    uint32_t tid = threadIdx.x;
    uint32_t row_in_wg = tid >> 3; // 0..7
    uint32_t lane8     = tid & 7;  // 0..7
    uint32_t row = blockIdx.x * 8 + row_in_wg;
    if (row >= N) return;

    const u32x4* row_qs = reinterpret_cast<const u32x4*>(d_qs + (uint64_t)row * 2048);
    const uint16_t* row_d = d_d + (uint64_t)row * 64;
    float acc = 0.0f;

    #pragma unroll
    for (uint32_t step = 0; step < 8; step++) {
        uint32_t b = step * 8 + lane8;
        u32x4 w0 = row_qs[b * 2];
        u32x4 w1 = row_qs[b * 2 + 1];
        float dw = half_to_f32(row_d[b]);
        const strix_q8_block& xb = d_xq[b];
        u32x4 x0 = *reinterpret_cast<const u32x4*>(xb.qs);
        u32x4 x1 = *reinterpret_cast<const u32x4*>(xb.qs + 16);
        int32_t dot = v_dot4_i8(w0[0], x0[0], 0);
        dot = v_dot4_i8(w0[1], x0[1], dot);
        dot = v_dot4_i8(w0[2], x0[2], dot);
        dot = v_dot4_i8(w0[3], x0[3], dot);
        dot = v_dot4_i8(w1[0], x1[0], dot);
        dot = v_dot4_i8(w1[1], x1[1], dot);
        dot = v_dot4_i8(w1[2], x1[2], dot);
        dot = v_dot4_i8(w1[3], x1[3], dot);
        acc = fmaf((float)dot, dw * xb.d, acc);
    }
    acc += __shfl_xor(acc, 1, 32);
    acc += __shfl_xor(acc, 2, 32);
    acc += __shfl_xor(acc, 4, 32);
    if (lane8 == 0) d_y[row] = acc;
}

// High-occupancy Block(64) Q8_0 GEMV for QKV_a [1344 x 2048] (Grid 672, ZERO LDS, cached!)
extern "C" __global__ void __launch_bounds__(64)
strix_gemv_q8_0_b64(
    const int8_t* __restrict__ d_qs,
    const uint16_t* __restrict__ d_d,
    const strix_q8_block* __restrict__ d_xq,
    float* __restrict__ d_y,
    uint32_t N,
    uint32_t K)
{
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 2 + wave;
    if (row >= N) return;

    uint32_t nb = K >> 5;
    const u32x4* row_qs = reinterpret_cast<const u32x4*>(d_qs + (uint64_t)row * K);
    const uint16_t* row_d = d_d + (uint64_t)row * nb;

    uint32_t b_off = lane >> 1;
    uint32_t half  = lane & 1;
    float acc = 0.0f;
    if (nb == 64) {
        #pragma unroll
        for (uint32_t b_base = 0; b_base < 64; b_base += 16) {
            uint32_t b = b_base + b_off;
            u32x4 wq = row_qs[b * 2 + half];
            float dw = half_to_f32(row_d[b]);
            u32x4 xq = *reinterpret_cast<const u32x4*>(d_xq[b].qs + half * 16);
            int32_t dot = v_dot4_i8(wq[0], xq[0], 0);
            dot = v_dot4_i8(wq[1], xq[1], dot);
            dot = v_dot4_i8(wq[2], xq[2], dot);
            dot = v_dot4_i8(wq[3], xq[3], dot);
            acc = fmaf((float)dot, dw * d_xq[b].d, acc);
        }
    } else {
        for (uint32_t b_base = 0; b_base < nb; b_base += 16) {
            uint32_t b = b_base + b_off;
            if (b < nb) {
                u32x4 wq = row_qs[b * 2 + half];
                float dw = half_to_f32(row_d[b]);
                u32x4 xq = *reinterpret_cast<const u32x4*>(d_xq[b].qs + half * 16);
                int32_t dot = v_dot4_i8(wq[0], xq[0], 0);
                dot = v_dot4_i8(wq[1], xq[1], dot);
                dot = v_dot4_i8(wq[2], xq[2], dot);
                dot = v_dot4_i8(wq[3], xq[3], dot);
                acc = fmaf((float)dot, dw * d_xq[b].d, acc);
            }
        }
    }
    acc = wave32_sum(acc);
    if (lane == 0) d_y[row] = acc;
}

extern "C" __global__ void __launch_bounds__(128)
strix_gemv_q4_k(
    const uint8_t* __restrict__ d_qs,
    const uint32_t* __restrict__ d_meta,
    const strix_q8_block* __restrict__ d_xq,
    float* __restrict__ d_y,
    uint32_t N,
    uint32_t K)
{
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 4 + wave;
    if (row >= N) return;
    uint32_t nb = K >> 8;
    const u32x4* row_qs   = reinterpret_cast<const u32x4*>(d_qs   + (uint64_t)row * nb * 128);
    const u32x4* row_meta = reinterpret_cast<const u32x4*>(d_meta + (uint64_t)row * nb * 4);
    float acc = q4k_wave_dot(row_qs, row_meta, d_xq, nb, lane);
    if (lane == 0) d_y[row] = acc;
}

// Zero-tail-wave 16-lane/row Q4_K + Residual Add for O_proj [2048 x 5120] (nb=20):
// 16 lanes/row -> 2 rows/wave -> 4 rows/WG (Block 64, Grid 512 = 1024 waves <= 1280 -> 1 SINGLE GENERATION!)
extern "C" __global__ void __launch_bounds__(64, 16)
strix_gemv_q4_k_res_k5120_16lane_b64(
    const uint8_t* __restrict__ d_qs,
    const uint32_t* __restrict__ d_meta,
    const strix_q8_block* __restrict__ d_xq,
    float* __restrict__ d_x,
    uint32_t N)
{
    uint32_t tid = threadIdx.x;
    uint32_t row_in_wg = tid >> 4; // 0..3
    uint32_t sub_lane  = tid & 15; // 0..15
    uint32_t row = blockIdx.x * 4 + row_in_wg;
    if (row >= N) return;

    const u32x4* row_qs   = reinterpret_cast<const u32x4*>(d_qs   + (uint64_t)row * 20 * 128);
    const u32x4* row_meta = reinterpret_cast<const u32x4*>(d_meta + (uint64_t)row * 20 * 4);

    uint32_t sb_off = sub_lane >> 3;
    uint32_t c      = (sub_lane >> 1) & 3;
    uint32_t half   = sub_lane & 1;
    uint32_t shift  = c * 12;
    float acc = 0.0f;

    #pragma unroll
    for (uint32_t sb_base = 0; sb_base < 20; sb_base += 2) {
        uint32_t sb = sb_base + sb_off;
        u32x4 q    = row_qs[sb * 8 + c * 2 + half];
        u32x4 meta = row_meta[sb];
        float d    = half_to_f32((uint16_t)(meta[0] & 0xFFFFu));
        float dmin = half_to_f32((uint16_t)(meta[0] >> 16));
        uint64_t sc_all = (uint64_t)meta[1] | ((uint64_t)(meta[2] & 0xFFFFu) << 32);
        uint64_t m_all  = (uint64_t)(meta[2] >> 16) | ((uint64_t)meta[3] << 16);
        uint32_t sc_lo = (uint32_t)((sc_all >> shift) & 63u);
        uint32_t sc_hi = (uint32_t)((sc_all >> (shift + 6)) & 63u);
        uint32_t m_lo  = (uint32_t)((m_all  >> shift) & 63u);
        uint32_t m_hi  = (uint32_t)((m_all  >> (shift + 6)) & 63u);

        const strix_q8_block& xb_lo = d_xq[sb * 8 + c * 2];
        const strix_q8_block& xb_hi = d_xq[sb * 8 + c * 2 + 1];
        u32x4 x_lo = *reinterpret_cast<const u32x4*>(xb_lo.qs + half * 16);
        u32x4 x_hi = *reinterpret_cast<const u32x4*>(xb_hi.qs + half * 16);

        int32_t dot_lo = v_dot4_i8(q[0] & 0x0F0F0F0Fu, x_lo[0], 0);
        dot_lo = v_dot4_i8(q[1] & 0x0F0F0F0Fu, x_lo[1], dot_lo);
        dot_lo = v_dot4_i8(q[2] & 0x0F0F0F0Fu, x_lo[2], dot_lo);
        dot_lo = v_dot4_i8(q[3] & 0x0F0F0F0Fu, x_lo[3], dot_lo);

        int32_t dot_hi = v_dot4_i8((q[0] >> 4) & 0x0F0F0F0Fu, x_hi[0], 0);
        dot_hi = v_dot4_i8((q[1] >> 4) & 0x0F0F0F0Fu, x_hi[1], dot_hi);
        dot_hi = v_dot4_i8((q[2] >> 4) & 0x0F0F0F0Fu, x_hi[2], dot_hi);
        dot_hi = v_dot4_i8((q[3] >> 4) & 0x0F0F0F0Fu, x_hi[3], dot_hi);

        float s_lo = half ? xb_lo.s1 : xb_lo.s0;
        float s_hi = half ? xb_hi.s1 : xb_hi.s0;
        float term_d = (float)sc_lo * xb_lo.d * (float)dot_lo + (float)sc_hi * xb_hi.d * (float)dot_hi;
        float term_m = (float)m_lo * s_lo + (float)m_hi * s_hi;
        acc = fmaf(d, term_d, fmaf(-dmin, term_m, acc));
    }
    acc = wave16_sum(acc);
    if (sub_lane == 0) d_x[row] += acc;
}

// High-occupancy Block(64) Q4_K + Residual Add for O_proj [2048 x 5120] (Grid 1024, ZERO LDS!)
extern "C" __global__ void __launch_bounds__(64)
strix_gemv_q4_k_res_add_b64(
    const uint8_t* __restrict__ d_qs,
    const uint32_t* __restrict__ d_meta,
    const strix_q8_block* __restrict__ d_xq,
    float* __restrict__ d_x,
    uint32_t N,
    uint32_t K)
{
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 2 + wave;
    if (row >= N) return;
    uint32_t nb = K >> 8;
    const u32x4* row_qs   = reinterpret_cast<const u32x4*>(d_qs   + (uint64_t)row * nb * 128);
    const u32x4* row_meta = reinterpret_cast<const u32x4*>(d_meta + (uint64_t)row * nb * 4);
    float acc = q4k_wave_dot(row_qs, row_meta, d_xq, nb, lane);
    if (lane == 0) d_x[row] += acc;
}

extern "C" __global__ void __launch_bounds__(128)
strix_gemv_q6_k(
    const uint8_t* __restrict__ d_ql,
    const uint8_t* __restrict__ d_qh,
    const int8_t* __restrict__ d_scales,
    const uint16_t* __restrict__ d_d,
    const strix_q8_block* __restrict__ d_xq,
    float* __restrict__ d_y,
    uint32_t N,
    uint32_t K)
{
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 4 + wave;
    if (row >= N) return;
    uint32_t nb = K >> 8;
    const u32x4* row_ql = reinterpret_cast<const u32x4*>(d_ql + (uint64_t)row * nb * 128);
    const u32x2* row_qh = reinterpret_cast<const u32x2*>(d_qh + (uint64_t)row * nb * 64);
    const int8_t* row_sc = d_scales + (uint64_t)row * nb * 16;
    const uint16_t* row_d = d_d + (uint64_t)row * nb;
    float acc = q6k_wave_dot(row_ql, row_qh, row_sc, row_d, d_xq, nb, lane);
    if (lane == 0) d_y[row] = acc;
}

extern "C" __global__ void __launch_bounds__(64)
strix_gemv_q6_k_b64(
    const uint8_t* __restrict__ d_ql,
    const uint8_t* __restrict__ d_qh,
    const int8_t* __restrict__ d_scales,
    const uint16_t* __restrict__ d_d,
    const strix_q8_block* __restrict__ d_xq,
    float* __restrict__ d_y,
    uint32_t N,
    uint32_t K)
{
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 2 + wave;
    if (row >= N) return;
    uint32_t nb = K >> 8;
    const u32x4* row_ql = reinterpret_cast<const u32x4*>(d_ql + (uint64_t)row * nb * 128);
    const u32x2* row_qh = reinterpret_cast<const u32x2*>(d_qh + (uint64_t)row * nb * 64);
    const int8_t* row_sc = d_scales + (uint64_t)row * nb * 16;
    const uint16_t* row_d = d_d + (uint64_t)row * nb;
    float acc = q6k_wave_dot(row_ql, row_qh, row_sc, row_d, d_xq, nb, lane);
    if (lane == 0) d_y[row] = acc;
}

extern "C" __global__ void __launch_bounds__(64)
strix_gemv_q6_k_res_add_b64(
    const uint8_t* __restrict__ d_ql,
    const uint8_t* __restrict__ d_qh,
    const int8_t* __restrict__ d_scales,
    const uint16_t* __restrict__ d_d,
    const strix_q8_block* __restrict__ d_xq,
    float* __restrict__ d_x,
    uint32_t N,
    uint32_t K)
{
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 2 + wave;
    if (row >= N) return;
    uint32_t nb = K >> 8;
    const u32x4* row_ql = reinterpret_cast<const u32x4*>(d_ql + (uint64_t)row * nb * 128);
    const u32x2* row_qh = reinterpret_cast<const u32x2*>(d_qh + (uint64_t)row * nb * 64);
    const int8_t* row_sc = d_scales + (uint64_t)row * nb * 16;
    const uint16_t* row_d = d_d + (uint64_t)row * nb;
    float acc = q6k_wave_dot(row_ql, row_qh, row_sc, row_d, d_xq, nb, lane);
    if (lane == 0) d_x[row] += acc;
}

extern "C" __global__ void __launch_bounds__(128)
strix_gemv_q4_k_gate_up_swiglu(
    const uint8_t* __restrict__ d_qs_g,
    const uint32_t* __restrict__ d_meta_g,
    const uint8_t* __restrict__ d_qs_u,
    const uint32_t* __restrict__ d_meta_u,
    const strix_q8_block* __restrict__ d_xq,
    float* __restrict__ d_y,
    uint32_t N,
    uint32_t K)
{
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 4 + wave;
    if (row >= N) return;
    uint32_t nb = K >> 8;
    const u32x4* rg_qs = reinterpret_cast<const u32x4*>(d_qs_g   + (uint64_t)row * nb * 128);
    const u32x4* rg_m  = reinterpret_cast<const u32x4*>(d_meta_g + (uint64_t)row * nb * 4);
    const u32x4* ru_qs = reinterpret_cast<const u32x4*>(d_qs_u   + (uint64_t)row * nb * 128);
    const u32x4* ru_m  = reinterpret_cast<const u32x4*>(d_meta_u + (uint64_t)row * nb * 4);
    float acc_g = q4k_wave_dot(rg_qs, rg_m, d_xq, nb, lane);
    float acc_u = q4k_wave_dot(ru_qs, ru_m, d_xq, nb, lane);
    if (lane == 0) d_y[row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
}

// =========================================================================
// 4. HIGH-OCCUPANCY ZERO-LDS MLA ATTENTION KERNELS (v3 TUNED!)
// =========================================================================

extern "C" __global__ void __launch_bounds__(256)
strix_mla_post_a_decode(
    const float* __restrict__ qkv_a,
    const float* __restrict__ w_qa_norm,
    const float* __restrict__ w_kv_norm,
    const float* __restrict__ rope_inv,
    const strix_decode_state* __restrict__ d_state,
    strix_q8_block* __restrict__ d_qa_q8,
    uint16_t* __restrict__ d_kv_cache_layer,
    float eps)
{
    uint32_t tid  = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31;
    __shared__ float smem[8];

    if (blockIdx.x == 0) {
        float ss = 0.0f;
        for (uint32_t i = tid; i < 768; i += 256) { float v = qkv_a[i]; ss = fmaf(v, v, ss); }
        ss = wave32_sum(ss);
        if (lane == 0) smem[wave] = ss;
        __syncthreads();
        if (wave == 0) {
            float t = (lane < 8) ? smem[lane] : 0.0f;
            t = wave32_sum(t);
            if (lane == 0) smem[0] = rsqrtf(t / 768.0f + eps);
        }
        __syncthreads();
        float inv = smem[0];
        for (uint32_t b = wave; b < 24; b += 8) {
            uint32_t idx = b * 32 + lane;
            wave32_store_q8_block(qkv_a[idx] * inv * w_qa_norm[idx], d_qa_q8 + b, lane);
        }
    } else {
        uint32_t pos = (uint32_t)d_state->pos;
        if (pos >= (uint32_t)d_state->max_ctx) return;
        const float* c_kv = qkv_a + 768;
        const float* k_pe = qkv_a + 768 + 512;
        uint16_t* dst = d_kv_cache_layer + (uint64_t)pos * 576;

        float ss = 0.0f;
        for (uint32_t i = tid; i < 512; i += 256) { float v = c_kv[i]; ss = fmaf(v, v, ss); }
        ss = wave32_sum(ss);
        if (lane == 0) smem[wave] = ss;
        __syncthreads();
        if (wave == 0) {
            float t = (lane < 8) ? smem[lane] : 0.0f;
            t = wave32_sum(t);
            if (lane == 0) smem[0] = rsqrtf(t / 512.0f + eps);
        }
        __syncthreads();
        float inv = smem[0];
        for (uint32_t i = tid; i < 512; i += 256) dst[i] = f32_to_half(c_kv[i] * inv * w_kv_norm[i]);
        if (tid < 32) {
            float ang = (float)pos * rope_inv[tid];
            float s, c; sincosf(ang, &s, &c);
            float a = k_pe[tid * 2], b = k_pe[tid * 2 + 1];
            dst[512 + tid * 2]     = f32_to_half(a * c - b * s);
            dst[512 + tid * 2 + 1] = f32_to_half(a * s + b * c);
        }
    }
}

// Q_b [5120 x 768] Q8_0: ZERO LDS, ZERO idle lanes (8 lanes/row * 3 blocks = 24 blocks exact!)
// Block(64) = 8 rows/WG -> Grid(640) WGs across 40 CUs!
extern "C" __global__ void __launch_bounds__(64)
strix_mla_qb_q8_0_b64(
    const int8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    const strix_q8_block* __restrict__ d_qa_q8,
    float* __restrict__ d_q)
{
    uint32_t tid = threadIdx.x;
    uint32_t row_in_wg = tid >> 3; // 0..7
    uint32_t lane8     = tid & 7;  // 0..7
    uint32_t row = blockIdx.x * 8 + row_in_wg;
    if (row >= 5120) return;

    const u32x4* row_qs = reinterpret_cast<const u32x4*>(w_qs + (uint64_t)row * 768);
    const uint16_t* row_d = w_d + (uint64_t)row * 24;
    float acc = 0.0f;
    #pragma unroll
    for (uint32_t step = 0; step < 3; step++) {
        uint32_t b = step * 8 + lane8;
        u32x4 w0 = row_qs[b * 2];
        u32x4 w1 = row_qs[b * 2 + 1];
        float dw = half_to_f32(row_d[b]);
        const strix_q8_block& xb = d_qa_q8[b];
        u32x4 x0 = *reinterpret_cast<const u32x4*>(xb.qs);
        u32x4 x1 = *reinterpret_cast<const u32x4*>(xb.qs + 16);
        int32_t dot = v_dot4_i8(w0[0], x0[0], 0);
        dot = v_dot4_i8(w0[1], x0[1], dot);
        dot = v_dot4_i8(w0[2], x0[2], dot);
        dot = v_dot4_i8(w0[3], x0[3], dot);
        dot = v_dot4_i8(w1[0], x1[0], dot);
        dot = v_dot4_i8(w1[1], x1[1], dot);
        dot = v_dot4_i8(w1[2], x1[2], dot);
        dot = v_dot4_i8(w1[3], x1[3], dot);
        acc = fmaf((float)dot, dw * xb.d, acc);
    }
    acc += __shfl_xor(acc, 1, 32);
    acc += __shfl_xor(acc, 2, 32);
    acc += __shfl_xor(acc, 4, 32);
    if (lane8 == 0) d_q[row] = acc;
}

// Q prep: Grid (20), Block (256)
extern "C" __global__ void __launch_bounds__(256)
strix_mla_q_prep_decode(
    const float* __restrict__ d_q,
    const float* __restrict__ rope_inv,
    const strix_decode_state* __restrict__ d_state,
    strix_q8_block* __restrict__ d_qnope_q8,
    float* __restrict__ d_q_abs)
{
    uint32_t h = blockIdx.x;
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    const float* qh = d_q + h * 256;

    if (wave < 6) {
        wave32_store_q8_block(qh[wave * 32 + lane], d_qnope_q8 + h * 6 + wave, lane);
    } else if (wave == 6) {
        uint32_t pos = (uint32_t)d_state->pos;
        float ang = (float)pos * rope_inv[lane];
        float s, c; sincosf(ang, &s, &c);
        float a = qh[192 + lane * 2], b = qh[192 + lane * 2 + 1];
        float* dst = d_q_abs + h * 576 + 512;
        dst[lane * 2]     = a * c - b * s;
        dst[lane * 2 + 1] = a * s + b * c;
    }
}

// K_b Absorb [20 x 512 x 192] Q8_0: ZERO LDS, Block(64) = 8 rows/WG -> Grid(64, 20) = 1280 WGs!
extern "C" __global__ void __launch_bounds__(64)
strix_mla_kb_q8_0_b64(
    const int8_t* __restrict__ d_qs,
    const uint16_t* __restrict__ d_d,
    const strix_q8_block* __restrict__ d_qnope_q8,
    float* __restrict__ d_q_abs)
{
    uint32_t h = blockIdx.y;
    uint32_t tid = threadIdx.x;
    uint32_t row_in_wg = tid >> 3; // 0..7
    uint32_t lane8     = tid & 7;  // 0..5 active
    uint32_t row = blockIdx.x * 8 + row_in_wg;

    float acc = 0.0f;
    if (lane8 < 6) {
        uint64_t blk_idx = ((uint64_t)h * 512 + row) * 6 + lane8;
        const u32x4* w_ptr = reinterpret_cast<const u32x4*>(d_qs + blk_idx * 32);
        u32x4 w0 = w_ptr[0];
        u32x4 w1 = w_ptr[1];
        float dw = half_to_f32(d_d[blk_idx]);

        const strix_q8_block& xb = d_qnope_q8[h * 6 + lane8];
        u32x4 x0 = *reinterpret_cast<const u32x4*>(xb.qs);
        u32x4 x1 = *reinterpret_cast<const u32x4*>(xb.qs + 16);

        int32_t dot = v_dot4_i8(w0[0], x0[0], 0);
        dot = v_dot4_i8(w0[1], x0[1], dot);
        dot = v_dot4_i8(w0[2], x0[2], dot);
        dot = v_dot4_i8(w0[3], x0[3], dot);
        dot = v_dot4_i8(w1[0], x1[0], dot);
        dot = v_dot4_i8(w1[1], x1[1], dot);
        dot = v_dot4_i8(w1[2], x1[2], dot);
        dot = v_dot4_i8(w1[3], x1[3], dot);
        acc = (float)dot * dw * xb.d;
    }
    acc += __shfl_xor(acc, 1, 32);
    acc += __shfl_xor(acc, 2, 32);
    acc += __shfl_xor(acc, 4, 32);
    if (lane8 == 0) d_q_abs[h * 576 + row] = acc;
}

// 1-Stage Online FlashAttention MLA Decode + Direct Q8 Output (Block 128 = 4 waves -> ONLY 8 KB LDS!)
// Grid: (20), Block: (128)
// Split-K (4 splits -> 80 WGs across ALL 40 CUs, Block 128 = 8 KB LDS!) Online FlashAttention MLA Decode!
extern "C" __global__ void __launch_bounds__(128)
strix_mla_flash_decode_split4(
    const float* __restrict__ d_q_abs,
    const uint16_t* __restrict__ d_kv_cache_layer,
    const strix_decode_state* __restrict__ d_state,
    float* __restrict__ d_split_out, // [20 * 4 * 512]
    float* __restrict__ d_split_ml)  // [20 * 4 * 2]
{
    uint32_t h = blockIdx.x; // 0..19
    uint32_t s = blockIdx.y; // 0..3
    uint32_t wave = threadIdx.x >> 5; // 0..3
    uint32_t lane = threadIdx.x & 31;

    uint32_t max_ctx = (uint32_t)d_state->max_ctx;
    uint32_t seq_len = (uint32_t)d_state->pos + 1;
    if (seq_len > max_ctx) seq_len = max_ctx;
    uint32_t chunk   = (seq_len + 3) >> 2;
    uint32_t t_start = s * chunk;
    uint32_t t_end   = t_start + chunk;
    if (t_end > seq_len) t_end = seq_len;

    const float* qh = d_q_abs + h * 576;
    float q_nope[16];
    #pragma unroll
    for (int j = 0; j < 16; j++) q_nope[j] = qh[lane * 16 + j];
    float q_pe0 = qh[512 + lane * 2];
    float q_pe1 = qh[512 + lane * 2 + 1];

    float o_reg[16];
    #pragma unroll
    for (int j = 0; j < 16; j++) o_reg[j] = 0.0f;
    float m_val = -1e30f;
    float l_val = 0.0f;
    const float scale = 0.0625f;

    for (uint32_t t = t_start + wave; t < t_end; t += 4) {
        const uint16_t* kv = d_kv_cache_layer + (uint64_t)t * 576;
        const u32x4* kv_v4 = reinterpret_cast<const u32x4*>(kv + lane * 16);
        u32x4 raw0 = kv_v4[0];
        u32x4 raw1 = kv_v4[1];
        uint32_t raw_pe = *reinterpret_cast<const uint32_t*>(kv + 512 + lane * 2);

        float kv_f[16];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            uint32_t p0 = raw0[k], p1 = raw1[k];
            kv_f[k * 2 + 0]     = half_to_f32((uint16_t)(p0 & 0xFFFFu));
            kv_f[k * 2 + 1]     = half_to_f32((uint16_t)(p0 >> 16));
            kv_f[8 + k * 2 + 0] = half_to_f32((uint16_t)(p1 & 0xFFFFu));
            kv_f[8 + k * 2 + 1] = half_to_f32((uint16_t)(p1 >> 16));
        }
        float k_pe0 = half_to_f32((uint16_t)(raw_pe & 0xFFFFu));
        float k_pe1 = half_to_f32((uint16_t)(raw_pe >> 16));

        float dot = fmaf(q_pe0, k_pe0, q_pe1 * k_pe1);
        #pragma unroll
        for (int j = 0; j < 16; j++) dot = fmaf(q_nope[j], kv_f[j], dot);

        float score = wave32_sum(dot) * scale;
        float m_new = fmaxf(m_val, score);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float p     = expf(score - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;
        #pragma unroll
        for (int j = 0; j < 16; j++) o_reg[j] = fmaf(o_reg[j], alpha, p * kv_f[j]);
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][512];

    if (lane == 0) { s_m[wave] = m_val; s_l[wave] = l_val; }
    #pragma unroll
    for (int j = 0; j < 16; j++) s_o[wave][lane * 16 + j] = o_reg[j];
    __syncthreads();

    float g_m = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; w++) if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
    float g_l = 0.0f;
    float w_scale[4];
    #pragma unroll
    for (int w = 0; w < 4; w++) {
        w_scale[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - g_m) : 0.0f;
        g_l += s_l[w] * w_scale[w];
    }

    uint32_t tid = threadIdx.x;
    float* out_dst = d_split_out + (h * 4 + s) * 512;
    #pragma unroll
    for (uint32_t d = tid; d < 512; d += 128) {
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; w++) acc = fmaf(w_scale[w], s_o[w][d], acc);
        out_dst[d] = acc;
    }
    if (tid == 0) {
        d_split_ml[(h * 4 + s) * 2 + 0] = g_m;
        d_split_ml[(h * 4 + s) * 2 + 1] = g_l;
    }
}

extern "C" __global__ void __launch_bounds__(256)
strix_mla_flash_reduce_q8(
    const float* __restrict__ d_split_out,
    const float* __restrict__ d_split_ml,
    strix_q8_block* __restrict__ d_ctx_q8)
{
    uint32_t h = blockIdx.x;
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;

    float m_s[4], l_s[4];
    float g_m = -1e30f;
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        m_s[s] = d_split_ml[(h * 4 + s) * 2 + 0];
        l_s[s] = d_split_ml[(h * 4 + s) * 2 + 1];
        if (l_s[s] > 0.0f) g_m = fmaxf(g_m, m_s[s]);
    }
    float g_l = 0.0f;
    float sc[4];
    #pragma unroll
    for (int s = 0; s < 4; s++) {
        sc[s] = (l_s[s] > 0.0f) ? expf(m_s[s] - g_m) : 0.0f;
        g_l += l_s[s] * sc[s];
    }
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    #pragma unroll
    for (uint32_t b = wave; b < 16; b += 8) {
        uint32_t dim = b * 32 + lane;
        float v = 0.0f;
        #pragma unroll
        for (int s = 0; s < 4; s++) v = fmaf(sc[s], d_split_out[(h * 4 + s) * 512 + dim], v);
        wave32_store_q8_block(v * inv_l, d_ctx_q8 + h * 16 + b, lane);
    }
}

extern "C" __global__ void __launch_bounds__(128)
strix_mla_flash_decode_1stage_q8(
    const float* __restrict__ d_q_abs,
    const uint16_t* __restrict__ d_kv_cache_layer,
    const strix_decode_state* __restrict__ d_state,
    strix_q8_block* __restrict__ d_ctx_q8)
{
    uint32_t h = blockIdx.x;
    uint32_t wave = threadIdx.x >> 5; // 0..3
    uint32_t lane = threadIdx.x & 31;
    uint32_t max_ctx = (uint32_t)d_state->max_ctx;
    uint32_t seq_len = (uint32_t)d_state->pos + 1;
    if (seq_len > max_ctx) seq_len = max_ctx;

    const float* qh = d_q_abs + h * 576;
    float q_nope[16];
    #pragma unroll
    for (int j = 0; j < 16; j++) q_nope[j] = qh[lane * 16 + j];
    float q_pe0 = qh[512 + lane * 2];
    float q_pe1 = qh[512 + lane * 2 + 1];

    float o_reg[16];
    #pragma unroll
    for (int j = 0; j < 16; j++) o_reg[j] = 0.0f;
    float m_val = -1e30f;
    float l_val = 0.0f;
    const float scale = 0.0625f;

    for (uint32_t t = wave; t < seq_len; t += 4) {
        const uint16_t* kv = d_kv_cache_layer + (uint64_t)t * 576;
        const u32x4* kv_v4 = reinterpret_cast<const u32x4*>(kv + lane * 16);
        u32x4 raw0 = kv_v4[0];
        u32x4 raw1 = kv_v4[1];
        uint32_t raw_pe = *reinterpret_cast<const uint32_t*>(kv + 512 + lane * 2);

        float kv_f[16];
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            uint32_t p0 = raw0[k], p1 = raw1[k];
            kv_f[k * 2 + 0]     = half_to_f32((uint16_t)(p0 & 0xFFFFu));
            kv_f[k * 2 + 1]     = half_to_f32((uint16_t)(p0 >> 16));
            kv_f[8 + k * 2 + 0] = half_to_f32((uint16_t)(p1 & 0xFFFFu));
            kv_f[8 + k * 2 + 1] = half_to_f32((uint16_t)(p1 >> 16));
        }
        float k_pe0 = half_to_f32((uint16_t)(raw_pe & 0xFFFFu));
        float k_pe1 = half_to_f32((uint16_t)(raw_pe >> 16));

        float dot = fmaf(q_pe0, k_pe0, q_pe1 * k_pe1);
        #pragma unroll
        for (int j = 0; j < 16; j++) dot = fmaf(q_nope[j], kv_f[j], dot);

        float score = wave32_sum(dot) * scale;
        float m_new = fmaxf(m_val, score);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float p     = expf(score - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;
        #pragma unroll
        for (int j = 0; j < 16; j++) o_reg[j] = fmaf(o_reg[j], alpha, p * kv_f[j]);
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][512]; // ONLY 8 KB LDS!

    if (lane == 0) { s_m[wave] = m_val; s_l[wave] = l_val; }
    #pragma unroll
    for (int j = 0; j < 16; j++) s_o[wave][lane * 16 + j] = o_reg[j];
    __syncthreads();

    float g_m = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; w++) if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
    float g_l = 0.0f;
    float w_scale[4];
    #pragma unroll
    for (int w = 0; w < 4; w++) {
        w_scale[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - g_m) : 0.0f;
        g_l += s_l[w] * w_scale[w];
    }
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    #pragma unroll
    for (uint32_t b = wave; b < 16; b += 4) {
        uint32_t d = b * 32 + lane;
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; w++) acc = fmaf(w_scale[w], s_o[w][d], acc);
        wave32_store_q8_block(acc * inv_l, d_ctx_q8 + h * 16 + b, lane);
    }
}

// V_b [20 x 256 x 512] Q8_0: ZERO LDS, Block(64) = 2 rows/WG -> Grid(128, 20) = 2560 WGs!
extern "C" __global__ void __launch_bounds__(64)
strix_mla_vb_q8_0_b64(
    const int8_t* __restrict__ d_qs,
    const uint16_t* __restrict__ d_d,
    const strix_q8_block* __restrict__ d_ctx_q8,
    float* __restrict__ d_vout)
{
    uint32_t h = blockIdx.y;
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 2 + wave;

    uint32_t b = lane >> 1;
    uint32_t half = lane & 1;
    uint64_t row_idx = (uint64_t)h * 256 + row;

    const u32x4* w_ptr = reinterpret_cast<const u32x4*>(d_qs + row_idx * 512);
    u32x4 wq = w_ptr[b * 2 + half];
    float dw = half_to_f32(d_d[row_idx * 16 + b]);

    const strix_q8_block& xb = d_ctx_q8[h * 16 + b];
    u32x4 xq = *reinterpret_cast<const u32x4*>(xb.qs + half * 16);

    int32_t dot = v_dot4_i8(wq[0], xq[0], 0);
    dot = v_dot4_i8(wq[1], xq[1], dot);
    dot = v_dot4_i8(wq[2], xq[2], dot);
    dot = v_dot4_i8(wq[3], xq[3], dot);

    float acc = wave32_sum((float)dot * dw * xb.d);
    if (lane == 0) d_vout[row_idx] = acc;
}

// =========================================================================
// 5. HIGH-OCCUPANCY ZERO-SPILL ZERO-LDS MoE KERNELS (v3 TUNED!)
// =========================================================================

// ZERO-SPILL Single-Kernel Fused FFN RMSNorm->Q8 + 64-WG Router GEMV + Atomic Top-4!
// (Fixed private_segment_fixed_size: 272 -> 0 by mutating __shared__ s_score directly!)
extern "C" __global__ void __launch_bounds__(256)
strix_fused_ffn_norm_router_topk4(
    const float* __restrict__ d_x,
    const float* __restrict__ w_ffn_norm,
    const float* __restrict__ w_router,
    const float* __restrict__ w_router_bias,
    strix_q8_block* __restrict__ d_xq,
    float* __restrict__ d_router_logits,
    int32_t* __restrict__ d_done_cnt,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_wts,
    float eps,
    float scale)
{
    __shared__ float smem[8];
    __shared__ int32_t s_is_last;
    uint32_t e    = blockIdx.x; // 0..63
    uint32_t tid  = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31;

    float ss = 0.0f;
    #pragma unroll
    for (uint32_t i = tid; i < 2048; i += 256) {
        float v = d_x[i];
        ss = fmaf(v, v, ss);
    }
    ss = wave32_sum(ss);
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        t = wave32_sum(t);
        if (lane == 0) smem[0] = rsqrtf(t * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    const float* wr = w_router + (uint64_t)e * 2048;
    float dot = 0.0f;
    if (e == 0) {
        #pragma unroll
        for (uint32_t b = wave; b < 64; b += 8) {
            uint32_t idx = b * 32 + lane;
            float nv = d_x[idx] * inv_rms * w_ffn_norm[idx];
            wave32_store_q8_block(nv, d_xq + b, lane);
            dot = fmaf(nv, wr[idx], dot);
        }
    } else {
        const float4* xf = reinterpret_cast<const float4*>(d_x);
        const float4* wf = reinterpret_cast<const float4*>(w_ffn_norm);
        const float4* rf = reinterpret_cast<const float4*>(wr);
        #pragma unroll
        for (uint32_t i = tid; i < 512; i += 256) {
            float4 xv = xf[i], wv = wf[i], rv = rf[i];
            dot = fmaf(xv.x * wv.x, rv.x, dot);
            dot = fmaf(xv.y * wv.y, rv.y, dot);
            dot = fmaf(xv.z * wv.z, rv.z, dot);
            dot = fmaf(xv.w * wv.w, rv.w, dot);
        }
        dot *= inv_rms;
    }

    dot = wave32_sum(dot);
    if (lane == 0) smem[wave] = dot;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        t = wave32_sum(t);
        if (lane == 0) {
            __hip_atomic_store(&d_router_logits[e], t, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            int32_t prev = __hip_atomic_fetch_add(d_done_cnt, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            s_is_last = (prev == 63) ? 1 : 0;
        }
    }
    __syncthreads();

    if (s_is_last) {
        __shared__ float s_prob[64];
        __shared__ float s_score[64];
        if (tid < 64) {
            float lv = __hip_atomic_load(&d_router_logits[tid], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            float p = 1.0f / (1.0f + expf(-lv));
            s_prob[tid] = p;
            s_score[tid] = p + w_router_bias[tid];
        }
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_store(d_done_cnt, 0, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            int32_t ids[4] = {0, 0, 0, 0};
            float sum = 0.0f;
            for (int k = 0; k < 4; k++) {
                int best = 0;
                float best_v = -1e30f;
                for (int i = 0; i < 64; i++) {
                    if (s_score[i] > best_v) { best_v = s_score[i]; best = i; }
                }
                ids[k] = best;
                s_score[best] = -1e30f; // mutate in LDS -> ZERO private stack spill!
                sum += s_prob[best];
            }
            float denom = fmaxf(sum, 6.103515625e-5f);
            for (int k = 0; k < 4; k++) {
                out_ids[k] = ids[k];
                out_wts[k] = (s_prob[ids[k]] / denom) * scale;
            }
        }
    }
}

// PROVEN 198+ GB/s 5-Expert Gate+Up+SwiGLU: hardcoded NB=8 (K=2048), __launch_bounds__(64, 16) -> 32 waves/CU!
extern "C" __global__ void __launch_bounds__(64, 16)
strix_moe_5exp_gu_swiglu_b64(
    const uint8_t* __restrict__ g_exps_qs,
    const uint32_t* __restrict__ g_exps_meta,
    const uint8_t* __restrict__ u_exps_qs,
    const uint32_t* __restrict__ u_exps_meta,
    const uint8_t* __restrict__ g_sh_qs,
    const uint32_t* __restrict__ g_sh_meta,
    const uint8_t* __restrict__ u_sh_qs,
    const uint32_t* __restrict__ u_sh_meta,
    const int32_t* __restrict__ route_ids,
    const strix_q8_block* __restrict__ d_xq,
    float* __restrict__ d_moe_act,
    uint32_t N_exp,
    uint32_t K)
{
    (void)K;
    uint32_t slot = blockIdx.y;
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 2 + wave;
    if (row >= N_exp) return;

    const u32x4 *rg_qs, *rg_m, *ru_qs, *ru_m;
    if (slot < 4) {
        uint64_t exp_row = (uint64_t)(uint32_t)route_ids[slot] * N_exp + row;
        rg_qs = reinterpret_cast<const u32x4*>(g_exps_qs   + exp_row * 1024);
        rg_m  = reinterpret_cast<const u32x4*>(g_exps_meta + exp_row * 32);
        ru_qs = reinterpret_cast<const u32x4*>(u_exps_qs   + exp_row * 1024);
        ru_m  = reinterpret_cast<const u32x4*>(u_exps_meta + exp_row * 32);
    } else {
        rg_qs = reinterpret_cast<const u32x4*>(g_sh_qs   + (uint64_t)row * 1024);
        rg_m  = reinterpret_cast<const u32x4*>(g_sh_meta + (uint64_t)row * 32);
        ru_qs = reinterpret_cast<const u32x4*>(u_sh_qs   + (uint64_t)row * 1024);
        ru_m  = reinterpret_cast<const u32x4*>(u_sh_meta + (uint64_t)row * 32);
    }
    float acc_g = q4k_wave_dot_fixed<8>(rg_qs, rg_m, d_xq, lane);
    float acc_u = q4k_wave_dot_fixed<8>(ru_qs, ru_m, d_xq, lane);
    if (lane == 0) d_moe_act[slot * N_exp + row] = (acc_g / (1.0f + expf(-acc_g))) * acc_u;
}

// High-occupancy ZERO-LDS 5-Expert Down+Combine+Residual: __launch_bounds__(64, 16) forces <=64 VGPRs -> ALL 1024 waves fit in 1 gen!
extern "C" __global__ void __launch_bounds__(64, 16)
strix_moe_5exp_down_combine_res_b64(
    const void* __restrict__ exp_p0,
    const void* __restrict__ exp_p1,
    const void* __restrict__ exp_p2,
    const void* __restrict__ exp_p3,
    uint32_t exp_is_q4k,
    const void* __restrict__ sh_p0,
    const void* __restrict__ sh_p1,
    const void* __restrict__ sh_p2,
    const void* __restrict__ sh_p3,
    uint32_t sh_is_q4k,
    const int32_t* __restrict__ route_ids,
    const float* __restrict__ route_wts,
    const strix_q8_block* __restrict__ d_moe_act_q8,
    float* __restrict__ d_x,
    uint32_t N_out,
    uint32_t K_exp)
{
    uint32_t tid = threadIdx.x;
    uint32_t row_in_wg = tid >> 4; // 0..3 (4 rows/WG!)
    uint32_t sub_lane  = tid & 15; // 0..15
    uint32_t row = blockIdx.x * 4 + row_in_wg;
    if (row >= N_out) return;

    const uint32_t nb = 6;
    float total = 0.0f;

    #pragma unroll
    for (uint32_t slot = 0; slot < 4; slot++) {
        uint32_t eid = (uint32_t)route_ids[slot];
        float wt = route_wts[slot];
        uint64_t exp_row = (uint64_t)eid * N_out + row;
        const strix_q8_block* xq = d_moe_act_q8 + slot * 48;
        float v;
        if (exp_is_q4k) {
            const u32x4* rqs = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(exp_p0) + exp_row * nb * 128);
            const u32x4* rm  = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint32_t*>(exp_p1) + exp_row * nb * 4);
            v = q4k_halfwave_dot_nb6(rqs, rm, xq, sub_lane);
        } else {
            const u32x4* rql = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(exp_p0) + exp_row * nb * 128);
            const u32x2* rqh = reinterpret_cast<const u32x2*>(reinterpret_cast<const uint8_t*>(exp_p1) + exp_row * nb * 64);
            const int8_t* rsc = reinterpret_cast<const int8_t*>(exp_p2) + exp_row * nb * 16;
            const uint16_t* rd = reinterpret_cast<const uint16_t*>(exp_p3) + exp_row * nb;
            v = q6k_halfwave_dot_nb6(rql, rqh, rsc, rd, xq, sub_lane);
        }
        total = fmaf(wt, v, total);
    }

    {
        const strix_q8_block* xq = d_moe_act_q8 + 4 * 48;
        float v;
        if (sh_is_q4k) {
            const u32x4* rqs = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(sh_p0) + (uint64_t)row * nb * 128);
            const u32x4* rm  = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint32_t*>(sh_p1) + (uint64_t)row * nb * 4);
            v = q4k_halfwave_dot_nb6(rqs, rm, xq, sub_lane);
        } else {
            const u32x4* rql = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(sh_p0) + (uint64_t)row * nb * 128);
            const u32x2* rqh = reinterpret_cast<const u32x2*>(reinterpret_cast<const uint8_t*>(sh_p1) + (uint64_t)row * nb * 64);
            const int8_t* rsc = reinterpret_cast<const int8_t*>(sh_p2) + (uint64_t)row * nb * 16;
            const uint16_t* rd = reinterpret_cast<const uint16_t*>(sh_p3) + (uint64_t)row * nb;
            v = q6k_halfwave_dot_nb6(rql, rqh, rsc, rd, xq, sub_lane);
        }
        total += v;
    }

    if (sub_lane == 0) d_x[row] += total;
}

// =========================================================================
// 6. GPU Argmax + State Step
// =========================================================================

extern "C" __global__ void __launch_bounds__(256)
strix_argmax_stage1(
    const float* __restrict__ logits,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    uint32_t V)
{
    uint32_t tid = threadIdx.x;
    uint32_t bid = blockIdx.x;
    uint32_t stride = gridDim.x * 256;

    float best_v = -1e30f;
    int32_t best_i = 0;
    for (uint32_t i = bid * 256 + tid; i < V; i += stride) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = (int32_t)i; }
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = best_v; si[tid] = best_i;
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) { part_val[bid] = sv[0]; part_idx[bid] = si[0]; }
}

extern "C" __global__ void __launch_bounds__(256)
strix_argmax_stage2_step(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    strix_decode_state* __restrict__ d_state,
    int32_t* __restrict__ d_out_tokens,
    uint32_t write_output)
{
    uint32_t tid = threadIdx.x;
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = part_val[tid]; si[tid] = part_idx[tid];
    __syncthreads();
    for (uint32_t s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid] || (sv[tid + s] == sv[tid] && si[tid + s] < si[tid])) {
                sv[tid] = sv[tid + s]; si[tid] = si[tid + s];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        int32_t tok = si[0];
        if (write_output && d_out_tokens && (uint32_t)d_state->step < (uint32_t)d_state->max_ctx) {
            d_out_tokens[d_state->step] = tok;
            d_state->step += 1;
        }
        d_state->token_id = tok;
        if (d_state->pos < d_state->max_ctx) d_state->pos += 1;
    }
}

// =========================================================================
// 7. SPLIT-K HIGH-WAVE ZERO-TAIL DECODE KERNELS (210+ GB/s ON SMALL N!)
// =========================================================================

// RMSNorm(d_x[2048]) -> d_xq[64] + FREE zeroing of d_zero[zero_n_f4 * 4]!
extern "C" __global__ void __launch_bounds__(256)
strix_rmsnorm_q8_and_zero(
    const float* __restrict__ x,
    const float* __restrict__ w,
    strix_q8_block* __restrict__ out_q8,
    float* __restrict__ d_zero,
    uint32_t N,
    uint32_t zero_n_f4,
    float eps)
{
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31;

    // Free zeroing of next kernel Split-K output buffer (e.g. 1344 floats = 336 float4s!)
    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4* zp = reinterpret_cast<float4*>(d_zero);
    for (uint32_t i = tid; i < zero_n_f4; i += 256) zp[i] = z;

    float ss = 0.0f;
    for (uint32_t i = tid; i < N; i += 256) { float v = x[i]; ss = fmaf(v, v, ss); }
    ss = wave32_sum(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        t = wave32_sum(t);
        if (lane == 0) smem[0] = rsqrtf(t / (float)N + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    uint32_t nb = N >> 5;
    for (uint32_t b = wave; b < nb; b += 8) {
        uint32_t idx = b * 32 + lane;
        wave32_store_q8_block(x[idx] * inv_rms * w[idx], out_q8 + b, lane);
    }
}

// QKV_a [1344 x 2048] Split-K=4: 16 Q8_0 blocks/split = 1 SINGLE UNROLLED WAVE32 STEP!
// Grid: (672, 4) = 2688 WGs (5376 waves -> ZERO tail starvation!), Block: (64)
extern "C" __global__ void __launch_bounds__(64, 16)
strix_gemv_q8_0_k2048_splitk4_b64(
    const int8_t* __restrict__ d_qs,
    const uint16_t* __restrict__ d_d,
    const strix_q8_block* __restrict__ d_xq,
    float* __restrict__ d_y,
    uint32_t N)
{
    uint32_t sk   = blockIdx.y; // 0..3
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 2 + wave;
    if (row >= N) return;

    uint32_t b = sk * 16 + (lane >> 1);
    uint32_t half = lane & 1;

    const u32x4* row_qs = reinterpret_cast<const u32x4*>(d_qs + (uint64_t)row * 2048);
    const uint16_t* row_d = d_d + (uint64_t)row * 64;

    u32x4 wq = row_qs[b * 2 + half];
    float dw = half_to_f32(row_d[b]);
    const strix_q8_block& xb = d_xq[b];
    u32x4 xq = *reinterpret_cast<const u32x4*>(xb.qs + half * 16);

    int32_t dot = v_dot4_i8(wq[0], xq[0], 0);
    dot = v_dot4_i8(wq[1], xq[1], dot);
    dot = v_dot4_i8(wq[2], xq[2], dot);
    dot = v_dot4_i8(wq[3], xq[3], dot);

    float acc = wave32_sum((float)dot * dw * xb.d);
    if (lane == 0) atomicAdd(&d_y[row], acc);
}

// O_proj [2048 x 5120] Q4_K + Residual Add Split-K=5: 4 superblocks/split = 1 SINGLE WAVE32 STEP!
// Grid: (1024, 5) = 5120 WGs (10240 waves = EXACT 8.00x of 1280!), Block: (64) -> ZERO buffer zeroing!
extern "C" __global__ void __launch_bounds__(64, 16)
strix_gemv_q4_k_res_k5120_splitk5_b64(
    const uint8_t* __restrict__ d_qs,
    const uint32_t* __restrict__ d_meta,
    const strix_q8_block* __restrict__ d_xq,
    float* __restrict__ d_x,
    uint32_t N)
{
    uint32_t sk   = blockIdx.y; // 0..4
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 2 + wave;
    if (row >= N) return;

    uint32_t sb   = sk * 4 + (lane >> 3);
    uint32_t c    = (lane >> 1) & 3;
    uint32_t half = lane & 1;
    uint32_t shift = c * 12;

    const u32x4* row_qs   = reinterpret_cast<const u32x4*>(d_qs   + (uint64_t)row * 20 * 128);
    const u32x4* row_meta = reinterpret_cast<const u32x4*>(d_meta + (uint64_t)row * 20 * 4);

    u32x4 q    = row_qs[sb * 8 + c * 2 + half];
    u32x4 meta = row_meta[sb];
    float d    = half_to_f32((uint16_t)(meta[0] & 0xFFFFu));
    float dmin = half_to_f32((uint16_t)(meta[0] >> 16));
    uint64_t sc_all = (uint64_t)meta[1] | ((uint64_t)(meta[2] & 0xFFFFu) << 32);
    uint64_t m_all  = (uint64_t)(meta[2] >> 16) | ((uint64_t)meta[3] << 16);
    uint32_t sc_lo = (uint32_t)((sc_all >> shift) & 63u);
    uint32_t sc_hi = (uint32_t)((sc_all >> (shift + 6)) & 63u);
    uint32_t m_lo  = (uint32_t)((m_all  >> shift) & 63u);
    uint32_t m_hi  = (uint32_t)((m_all  >> (shift + 6)) & 63u);

    const strix_q8_block& xb_lo = d_xq[sb * 8 + c * 2];
    const strix_q8_block& xb_hi = d_xq[sb * 8 + c * 2 + 1];
    u32x4 x_lo = *reinterpret_cast<const u32x4*>(xb_lo.qs + half * 16);
    u32x4 x_hi = *reinterpret_cast<const u32x4*>(xb_hi.qs + half * 16);

    int32_t dl = v_dot4_i8(q[0] & 0x0F0F0F0Fu, x_lo[0], 0);
    dl = v_dot4_i8(q[1] & 0x0F0F0F0Fu, x_lo[1], dl);
    dl = v_dot4_i8(q[2] & 0x0F0F0F0Fu, x_lo[2], dl);
    dl = v_dot4_i8(q[3] & 0x0F0F0F0Fu, x_lo[3], dl);

    int32_t dh = v_dot4_i8((q[0] >> 4) & 0x0F0F0F0Fu, x_hi[0], 0);
    dh = v_dot4_i8((q[1] >> 4) & 0x0F0F0F0Fu, x_hi[1], dh);
    dh = v_dot4_i8((q[2] >> 4) & 0x0F0F0F0Fu, x_hi[2], dh);
    dh = v_dot4_i8((q[3] >> 4) & 0x0F0F0F0Fu, x_hi[3], dh);

    float s_lo = half ? xb_lo.s1 : xb_lo.s0;
    float s_hi = half ? xb_hi.s1 : xb_hi.s0;
    float acc = fmaf(d, (float)sc_lo * xb_lo.d * (float)dl + (float)sc_hi * xb_hi.d * (float)dh,
                     -dmin * ((float)m_lo * s_lo + (float)m_hi * s_hi));
    acc = wave32_sum(acc);
    if (lane == 0) atomicAdd(&d_x[row], acc);
}

// 5-Expert Down Split-5 (blockIdx.y = 0..4): Grid(512, 5) = 2560 WGs (5120 waves = EXACT 4.00x of 1280!)
// Each wave computes ONLY 1 expert (half the VGPRs, 5x parallelism!) + L2 atomicAdd into d_x[row]!
extern "C" __global__ void __launch_bounds__(64, 16)
strix_moe_5exp_down_split5_b64(
    const void* __restrict__ exp_p0,
    const void* __restrict__ exp_p1,
    const void* __restrict__ exp_p2,
    const void* __restrict__ exp_p3,
    uint32_t exp_is_q4k,
    const void* __restrict__ sh_p0,
    const void* __restrict__ sh_p1,
    const void* __restrict__ sh_p2,
    const void* __restrict__ sh_p3,
    uint32_t sh_is_q4k,
    const int32_t* __restrict__ route_ids,
    const float* __restrict__ route_wts,
    const strix_q8_block* __restrict__ d_moe_act_q8,
    float* __restrict__ d_x,
    uint32_t N_out,
    uint32_t K_exp)
{
    (void)K_exp;
    uint32_t slot = blockIdx.y; // 0..3 routed, 4 shared
    uint32_t tid = threadIdx.x;
    uint32_t row_in_wg = tid >> 4; // 0..3
    uint32_t sub_lane  = tid & 15; // 0..15
    uint32_t row = blockIdx.x * 4 + row_in_wg;
    if (row >= N_out) return;

    const uint32_t nb = 6;
    const strix_q8_block* xq = d_moe_act_q8 + slot * 48;
    float v;
    float wt = 1.0f;

    if (slot < 4) {
        uint32_t eid = (uint32_t)route_ids[slot];
        wt = route_wts[slot];
        uint64_t exp_row = (uint64_t)eid * N_out + row;
        if (exp_is_q4k) {
            const u32x4* rqs = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(exp_p0) + exp_row * nb * 128);
            const u32x4* rm  = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint32_t*>(exp_p1) + exp_row * nb * 4);
            v = q4k_halfwave_dot_nb6(rqs, rm, xq, sub_lane);
        } else {
            const u32x4* rql = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(exp_p0) + exp_row * nb * 128);
            const u32x2* rqh = reinterpret_cast<const u32x2*>(reinterpret_cast<const uint8_t*>(exp_p1) + exp_row * nb * 64);
            const int8_t* rsc = reinterpret_cast<const int8_t*>(exp_p2) + exp_row * nb * 16;
            const uint16_t* rd = reinterpret_cast<const uint16_t*>(exp_p3) + exp_row * nb;
            v = q6k_halfwave_dot_nb6(rql, rqh, rsc, rd, xq, sub_lane);
        }
    } else {
        if (sh_is_q4k) {
            const u32x4* rqs = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(sh_p0) + (uint64_t)row * nb * 128);
            const u32x4* rm  = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint32_t*>(sh_p1) + (uint64_t)row * nb * 4);
            v = q4k_halfwave_dot_nb6(rqs, rm, xq, sub_lane);
        } else {
            const u32x4* rql = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(sh_p0) + (uint64_t)row * nb * 128);
            const u32x2* rqh = reinterpret_cast<const u32x2*>(reinterpret_cast<const uint8_t*>(sh_p1) + (uint64_t)row * nb * 64);
            const int8_t* rsc = reinterpret_cast<const int8_t*>(sh_p2) + (uint64_t)row * nb * 16;
            const uint16_t* rd = reinterpret_cast<const uint16_t*>(sh_p3) + (uint64_t)row * nb;
            v = q6k_halfwave_dot_nb6(rql, rqh, rsc, rd, xq, sub_lane);
        }
    }
    if (sub_lane == 0) atomicAdd(&d_x[row], wt * v);
}
