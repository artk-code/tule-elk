#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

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

// 1. Fused Deterministic 5-Split Residual Add + RMSNorm -> d_xq[64] (and optional d_fnorm[2048])!
// If d_part5 != NULL: x[i] += part[0][i] + part[1][i] + part[2][i] + part[3][i] + part[4][i] BEFORE RMSNorm!
extern "C" __global__ void __launch_bounds__(1024)
strix_res5_rmsnorm_q8(
    float* __restrict__ d_x,
    const float* __restrict__ d_x_alt,
    const float* __restrict__ d_part5,
    const float* __restrict__ w,
    strix_q8_block* __restrict__ out_q8,
    float* __restrict__ out_f32,
    uint32_t N,
    float eps)
{
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5; // 0..31
    uint32_t lane = tid & 31;

    // N = 2048 -> 2 elements per thread in registers!
    float v0, v1;
    uint32_t i0 = tid, i1 = tid + 1024;
    if (d_part5) {
        v0 = d_x_alt[i0] + d_part5[i0] + d_part5[N + i0] + d_part5[2 * N + i0] + d_part5[3 * N + i0] + d_part5[4 * N + i0];
        v1 = d_x_alt[i1] + d_part5[i1] + d_part5[N + i1] + d_part5[2 * N + i1] + d_part5[3 * N + i1] + d_part5[4 * N + i1];
        d_x[i0] = v0;
        d_x[i1] = v1;
    } else {
        v0 = d_x[i0];
        v1 = d_x[i1];
    }
    float ss = wave32_sum(fmaf(v0, v0, v1 * v1));
    __shared__ float smem[32];
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    if (wave == 0) {
        float t = wave32_sum(smem[lane]);
        if (lane == 0) smem[0] = rsqrtf(t * (1.0f / 2048.0f) + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    float nv0 = v0 * inv_rms * w[i0];
    float nv1 = v1 * inv_rms * w[i1];
    if (out_f32) { out_f32[i0] = nv0; out_f32[i1] = nv1; }
    wave32_store_q8_block(nv0, out_q8 + wave, lane);
    wave32_store_q8_block(nv1, out_q8 + wave + 32, lane);
}

// 2. Deterministic Split-K=4 QKV_a [1344 x 2048] Q8_0 -> writes d_part4[sk * N + row] (ZERO atomicAdd!)
// Grid: (672, 4) = 2688 WGs (5376 waves), Block: (64)
extern "C" __global__ void __launch_bounds__(64, 16)
strix_qkv_a_splitk4_det(
    const int8_t* __restrict__ d_qs,
    const uint16_t* __restrict__ d_d,
    const strix_q8_block* __restrict__ d_xq,
    float* __restrict__ d_part4,
    uint32_t N)
{
    uint32_t sk   = blockIdx.y; // 0..3
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 2 + wave;
    if (row >= N) return;

    uint32_t b_local = lane >> 1; // 0..15
    uint32_t b_global = sk * 16 + b_local;
    uint32_t half = lane & 1;
    uint64_t srow = (uint64_t)sk * N + row;

    const u32x4* row_qs = reinterpret_cast<const u32x4*>(d_qs + srow * 512);
    const uint16_t* row_d = d_d + srow * 16;

    u32x4 wq = row_qs[b_local * 2 + half];
    float dw = half_to_f32(row_d[b_local]);
    const strix_q8_block& xb = d_xq[b_global];
    u32x4 xq = *reinterpret_cast<const u32x4*>(xb.qs + half * 16);

    int32_t dot = v_dot4_i8(wq[0], xq[0], 0);
    dot = v_dot4_i8(wq[1], xq[1], dot);
    dot = v_dot4_i8(wq[2], xq[2], dot);
    dot = v_dot4_i8(wq[3], xq[3], dot);

    float acc = wave32_sum((float)dot * dw * xb.d);
    if (lane == 0) d_part4[sk * N + row] = acc;
}

// 3. Post-A summing 4 deterministic splits of qkv_a[1344]!
extern "C" __global__ void __launch_bounds__(256)
strix_mla_post_a_sum4(
    const float* __restrict__ qkv_part4, // [4 * 1344]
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
    __shared__ float s_vec[768];
    const uint32_t S = 1344;

    if (blockIdx.x == 0) {
        float ss = 0.0f;
        for (uint32_t i = tid; i < 768; i += 256) {
            float v = qkv_part4[i] + qkv_part4[S + i] + qkv_part4[2 * S + i] + qkv_part4[3 * S + i];
            s_vec[i] = v;
            ss = fmaf(v, v, ss);
        }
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
            wave32_store_q8_block(s_vec[idx] * inv * w_qa_norm[idx], d_qa_q8 + b, lane);
        }
    } else {
        uint32_t pos = (uint32_t)d_state->pos;
        if (pos >= (uint32_t)d_state->max_ctx) return;
        uint16_t* dst = d_kv_cache_layer + (uint64_t)pos * 576;

        float ss = 0.0f;
        for (uint32_t i = tid; i < 512; i += 256) {
            uint32_t idx = 768 + i;
            float v = qkv_part4[idx] + qkv_part4[S + idx] + qkv_part4[2 * S + idx] + qkv_part4[3 * S + idx];
            s_vec[i] = v;
            ss = fmaf(v, v, ss);
        }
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
        for (uint32_t i = tid; i < 512; i += 256) dst[i] = f32_to_half(s_vec[i] * inv * w_kv_norm[i]);
        if (tid < 32) {
            uint32_t i0 = 1280 + tid * 2, i1 = i0 + 1;
            float a = qkv_part4[i0] + qkv_part4[S + i0] + qkv_part4[2 * S + i0] + qkv_part4[3 * S + i0];
            float b = qkv_part4[i1] + qkv_part4[S + i1] + qkv_part4[2 * S + i1] + qkv_part4[3 * S + i1];
            float ang = (float)pos * rope_inv[tid];
            float s, c; sincosf(ang, &s, &c);
            dst[512 + tid * 2]     = f32_to_half(a * c - b * s);
            dst[512 + tid * 2 + 1] = f32_to_half(a * s + b * c);
        }
    }
}

// 4. Zero-LDS Fused Q_b [20x256x768] + q_nope->Q8 + RoPE(q_pe)->d_q_abs (kills 47 q_prep barriers!)
// Grid: (8, 20) = 160 WGs, Block: (256) (32 rows in PARALLEL, ZERO serial loop!)
extern "C" __global__ void __launch_bounds__(256)
strix_qb_prep_fused_nolds(
    const int8_t* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    const strix_q8_block* __restrict__ d_qa_q8,
    const float* __restrict__ rope_inv,
    const strix_decode_state* __restrict__ d_state,
    strix_q8_block* __restrict__ d_qnope_q8,
    float* __restrict__ d_q_abs)
{
    __shared__ float s_out[32];
    uint32_t h  = blockIdx.y;
    uint32_t bx = blockIdx.x; // 0..5 q_nope, 6..7 q_pe
    uint32_t tid = threadIdx.x;
    uint32_t row_in_wg = tid >> 3; // 0..31
    uint32_t lane8     = tid & 7;  // 0..7
    uint32_t row = h * 256 + bx * 32 + row_in_wg;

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
    if (lane8 == 0) s_out[row_in_wg] = acc;
    __syncthreads();

    if (tid < 32) {
        if (bx < 6) {
            wave32_store_q8_block(s_out[tid], d_qnope_q8 + h * 6 + bx, tid);
        } else if (tid < 16) {
            uint32_t pair_idx = (bx - 6) * 16 + tid;
            uint32_t pos = (uint32_t)d_state->pos;
            float ang = (float)pos * rope_inv[pair_idx];
            float s, c; sincosf(ang, &s, &c);
            float a = s_out[tid * 2], b = s_out[tid * 2 + 1];
            float* dst = d_q_abs + h * 576 + 512 + (bx - 6) * 32;
            dst[tid * 2]     = a * c - b * s;
            dst[tid * 2 + 1] = a * s + b * c;
        }
    }
}

// 5. Zero-Loop Fused V_b [20x256x512] -> Direct Q8_1 (kills 47 quant_x barriers!)
// Block(512) = 16 waves = 32 half-waves = 32 rows IN PARALLEL (16 lanes/row, K=512 = 16 blocks exact!)
// Grid: (8, 20) = 160 WGs x 16 waves = 2560 waves!
extern "C" __global__ void __launch_bounds__(512)
strix_vb_q8_fused_b512(
    const int8_t* __restrict__ d_qs,
    const uint16_t* __restrict__ d_d,
    const strix_q8_block* __restrict__ d_ctx_q8,
    strix_q8_block* __restrict__ d_vout_q8)
{
    __shared__ float s_out[32];
    uint32_t h  = blockIdx.y;
    uint32_t bx = blockIdx.x; // 0..7
    uint32_t tid = threadIdx.x;
    uint32_t row_in_wg = tid >> 4; // 0..31
    uint32_t b         = tid & 15; // 0..15 (1 block of 32 per lane!)

    uint64_t row_idx = (uint64_t)h * 256 + bx * 32 + row_in_wg;
    const u32x4* w_ptr = reinterpret_cast<const u32x4*>(d_qs + row_idx * 512);
    u32x4 w0 = w_ptr[b * 2];
    u32x4 w1 = w_ptr[b * 2 + 1];
    float dw = half_to_f32(d_d[row_idx * 16 + b]);

    const strix_q8_block& xb = d_ctx_q8[h * 16 + b];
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

    float acc = wave16_sum((float)dot * dw * xb.d);
    if (b == 0) s_out[row_in_wg] = acc;
    __syncthreads();

    if (tid < 32) {
        wave32_store_q8_block(s_out[tid], d_vout_q8 + h * 8 + bx, tid);
    }
}

// 6. Deterministic Split-K=5 O_proj [2048 x 5120] Q4_K -> writes d_part5[sk * 2048 + row] (ZERO atomicAdd!)
// Grid: (1024, 5) = 5120 WGs (10240 waves = EXACT 8.00x of 1280!), Block: (64)
extern "C" __global__ void __launch_bounds__(64, 16)
strix_oproj_splitk5_det(
    const uint8_t* __restrict__ d_qs,
    const uint32_t* __restrict__ d_meta,
    const strix_q8_block* __restrict__ d_xq,
    float* __restrict__ d_part5,
    uint32_t N)
{
    uint32_t sk   = blockIdx.y; // 0..4
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 2 + wave;
    if (row >= N) return;

    uint32_t sb    = sk * 4 + (lane >> 3);
    uint32_t c     = (lane >> 1) & 3;
    uint32_t half  = lane & 1;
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
    if (lane == 0) d_part5[sk * N + row] = acc;
}

// 7. Fused 5-Split O_proj Sum + FFN RMSNorm->Q8 + 64-WG Router + Atomic Top-4!
extern "C" __global__ void __launch_bounds__(256)
strix_res5_ffn_norm_router_topk4(
    const float* __restrict__ d_x_in,
    float* __restrict__ d_x_out,
    const float* __restrict__ d_oproj_part5, // [5 * 2048]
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
    __shared__ float s_x[2048];
    __shared__ int32_t s_is_last;
    uint32_t e    = blockIdx.x; // 0..63
    uint32_t tid  = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31;

    float ss = 0.0f;
    #pragma unroll
    for (uint32_t i = tid; i < 2048; i += 256) {
        float v = d_x_in[i] + d_oproj_part5[i] + d_oproj_part5[2048 + i] + d_oproj_part5[4096 + i]
                            + d_oproj_part5[6144 + i] + d_oproj_part5[8192 + i];
        s_x[i] = v;
        ss = fmaf(v, v, ss);
    }
    if (e < 8) d_x_out[e * 256 + tid] = s_x[e * 256 + tid];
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

    // Spread the 64 Q8 blocks across WGs 0..7 (1 block per wave -> ZERO WG0 bottleneck!)
    if (e < 8) {
        uint32_t b = e * 8 + wave;
        uint32_t idx = b * 32 + lane;
        wave32_store_q8_block(s_x[idx] * inv_rms * w_ffn_norm[idx], d_xq + b, lane);
    }

    const float* wr = w_router + (uint64_t)e * 2048;
    float dot = 0.0f;
    {
        const float4* xf = reinterpret_cast<const float4*>(s_x);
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
                int best = 0; float best_v = -1e30f;
                for (int i = 0; i < 64; i++) if (s_score[i] > best_v) { best_v = s_score[i]; best = i; }
                ids[k] = best; s_score[best] = -1e30f; sum += s_prob[best];
            }
            float denom = fmaxf(sum, 6.103515625e-5f);
            for (int k = 0; k < 4; k++) {
                out_ids[k] = ids[k];
                out_wts[k] = (s_prob[ids[k]] / denom) * scale;
            }
        }
    }
}

// 8. Deterministic 5-Expert Down Split-5 -> writes d_part5[slot * 2048 + row] (ZERO atomicAdd!)
// Supports launching slots [slot_offset .. slot_offset + gridDim.y - 1] so Shared Expert (slot 4)
// can run CONCURRENTLY on stream_aux while Router+Top-4 runs on stream_main!!
extern "C" __global__ void __launch_bounds__(64, 16)
strix_moe_down_split_det(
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
    float* __restrict__ d_part5,
    uint32_t N_out,
    uint32_t slot_offset)
{
    uint32_t slot = slot_offset + blockIdx.y; // 0..3 routed, 4 shared
    uint32_t tid = threadIdx.x;
    uint32_t row_in_wg = tid >> 4; // 0..3
    uint32_t sub_lane  = tid & 15; // 0..15
    uint32_t row = blockIdx.x * 4 + row_in_wg;
    if (row >= N_out) return;

    const uint32_t nb = 6;
    const strix_q8_block* xq = d_moe_act_q8 + slot * 48;
    uint32_t sb_off = sub_lane >> 3;
    uint32_t g      = sub_lane & 7;
    uint32_t c      = (sub_lane >> 1) & 3;
    uint32_t half   = sub_lane & 1;
    uint32_t shift  = c * 12;

    float wt = 1.0f;
    uint64_t target_row = row;
    uint32_t use_q4k = sh_is_q4k;
    const void *p0 = sh_p0, *p1 = sh_p1, *p2 = sh_p2, *p3 = sh_p3;

    if (slot < 4) {
        uint32_t eid = (uint32_t)route_ids[slot];
        wt = route_wts[slot];
        target_row = (uint64_t)eid * N_out + row;
        use_q4k = exp_is_q4k;
        p0 = exp_p0; p1 = exp_p1; p2 = exp_p2; p3 = exp_p3;
    }

    float acc = 0.0f;
    if (use_q4k) {
        const u32x4* rqs = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(p0) + target_row * nb * 128);
        const u32x4* rm  = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint32_t*>(p1) + target_row * nb * 4);
        #pragma unroll
        for (uint32_t sb_base = 0; sb_base < 6; sb_base += 2) {
            uint32_t sb = sb_base + sb_off;
            u32x4 q    = rqs[sb * 8 + c * 2 + half];
            u32x4 meta = rm[sb];
            float d    = half_to_f32((uint16_t)(meta[0] & 0xFFFFu));
            float dmin = half_to_f32((uint16_t)(meta[0] >> 16));
            uint64_t sc_all = (uint64_t)meta[1] | ((uint64_t)(meta[2] & 0xFFFFu) << 32);
            uint64_t m_all  = (uint64_t)(meta[2] >> 16) | ((uint64_t)meta[3] << 16);
            uint32_t sc_lo = (uint32_t)((sc_all >> shift) & 63u);
            uint32_t sc_hi = (uint32_t)((sc_all >> (shift + 6)) & 63u);
            uint32_t m_lo  = (uint32_t)((m_all  >> shift) & 63u);
            uint32_t m_hi  = (uint32_t)((m_all  >> (shift + 6)) & 63u);
            const strix_q8_block& xb_lo = xq[sb * 8 + c * 2];
            const strix_q8_block& xb_hi = xq[sb * 8 + c * 2 + 1];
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
            acc = fmaf(d, (float)sc_lo * xb_lo.d * (float)dl + (float)sc_hi * xb_hi.d * (float)dh,
                       fmaf(-dmin, (float)m_lo * s_lo + (float)m_hi * s_hi, acc));
        }
    } else {
        const u32x4* rql = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(p0) + target_row * nb * 128);
        const u32x2* rqh = reinterpret_cast<const u32x2*>(reinterpret_cast<const uint8_t*>(p1) + target_row * nb * 64);
        const int8_t* rsc = reinterpret_cast<const int8_t*>(p2) + target_row * nb * 16;
        const uint16_t* rd = reinterpret_cast<const uint16_t*>(p3) + target_row * nb;
        #pragma unroll
        for (uint32_t sb_base = 0; sb_base < 6; sb_base += 2) {
            uint32_t sb = sb_base + sb_off;
            u32x4 ql = rql[sb * 8 + g];
            u32x2 qh = rqh[sb * 8 + g];
            int32_t sc0 = (int32_t)rsc[sb * 16 + g * 2];
            int32_t sc1 = (int32_t)rsc[sb * 16 + g * 2 + 1];
            float d = half_to_f32(rd[sb]);
            const strix_q8_block& xb = xq[sb * 8 + g];
            u32x4 x0 = *reinterpret_cast<const u32x4*>(xb.qs);
            u32x4 x1 = *reinterpret_cast<const u32x4*>(xb.qs + 16);
            uint32_t h0 = qh[0];
            int32_t dot0 = v_dot4_i8((ql[0] & 0x0F0F0F0Fu) | ((h0 << 4) & 0x30303030u), x0[0], 0);
            dot0 = v_dot4_i8((ql[1] & 0x0F0F0F0Fu) | ((h0 << 2) & 0x30303030u), x0[1], dot0);
            dot0 = v_dot4_i8((ql[2] & 0x0F0F0F0Fu) | ( h0       & 0x30303030u), x0[2], dot0);
            dot0 = v_dot4_i8((ql[3] & 0x0F0F0F0Fu) | ((h0 >> 2) & 0x30303030u), x0[3], dot0);
            uint32_t h1 = qh[1];
            int32_t dot1 = v_dot4_i8(((ql[0] >> 4) & 0x0F0F0F0Fu) | ((h1 << 4) & 0x30303030u), x1[0], 0);
            dot1 = v_dot4_i8(((ql[1] >> 4) & 0x0F0F0F0Fu) | ((h1 << 2) & 0x30303030u), x1[1], dot1);
            dot1 = v_dot4_i8(((ql[2] >> 4) & 0x0F0F0F0Fu) | ( h1       & 0x30303030u), x1[2], dot1);
            dot1 = v_dot4_i8(((ql[3] >> 4) & 0x0F0F0F0Fu) | ((h1 >> 2) & 0x30303030u), x1[3], dot1);
            float t0 = (float)sc0 * fmaf(xb.d, (float)dot0, -32.0f * xb.s0);
            float t1 = (float)sc1 * fmaf(xb.d, (float)dot1, -32.0f * xb.s1);
            acc = fmaf(d, t0 + t1, acc);
        }
    }
    acc = wave16_sum(acc);
    if (sub_lane == 0) d_part5[slot * N_out + row] = wt * acc;
}
