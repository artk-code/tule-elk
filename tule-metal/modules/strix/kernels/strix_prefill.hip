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
    if (lane == 0) { dst->d = d; dst->s0 = d * (float)qs; dst->_pad = 0.0f; }
    else if (lane == 16) { dst->s1 = d * (float)qs; }
}

// 1. Batched Embedding Lookup: Grid (K/256, B), Block (32)
extern "C" __global__ void __launch_bounds__(32)
strix_embed_q4k_batch(
    const uint8_t* __restrict__ emb_qs,
    const uint32_t* __restrict__ emb_meta,
    const int32_t* __restrict__ d_tokens,
    float* __restrict__ d_x_batch,
    uint32_t K)
{
    uint32_t sb  = blockIdx.x;
    uint32_t b   = blockIdx.y;
    uint32_t nb  = K >> 8;
    uint32_t lane = threadIdx.x;
    uint32_t tok = (uint32_t)d_tokens[b];

    uint64_t sb_idx = (uint64_t)tok * nb + sb;
    const uint8_t* qs = emb_qs + sb_idx * 128;
    u32x4 meta = *reinterpret_cast<const u32x4*>(emb_meta + sb_idx * 4);

    float d    = half_to_f32((uint16_t)(meta[0] & 0xFFFFu));
    float dmin = half_to_f32((uint16_t)(meta[0] >> 16));
    uint64_t sc_all = (uint64_t)meta[1] | ((uint64_t)(meta[2] & 0xFFFFu) << 32);
    uint64_t m_all  = (uint64_t)(meta[2] >> 16) | ((uint64_t)meta[3] << 16);

    float* out = d_x_batch + (uint64_t)b * K + sb * 256;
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

// 2. Multi-Token TM=8 Quantized Q8_0 GEMM (reuses weights across up to 8 tokens -> 8x less weight BW!)
// Note: for w_qkv_a transposed [4 splits, N, 512], pass transposed_sk4 = 1!
// Grid: ((N+1)/2, (B+7)/8), Block: (64)
extern "C" __global__ void __launch_bounds__(64)
strix_gemm_q8_0_tm8(
    const int8_t* __restrict__ d_qs,
    const uint16_t* __restrict__ d_d,
    const strix_q8_block* __restrict__ d_xq_batch, // [B, K/32]
    float* __restrict__ d_y_batch,                 // [B, N]
    uint32_t B,
    uint32_t N,
    uint32_t K,
    uint32_t transposed_sk4)
{
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 2 + wave;
    if (row >= N) return;

    uint32_t t0 = blockIdx.y * 16;
    uint32_t tm = (t0 + 16 <= B) ? 16 : (B - t0);
    uint32_t nb = K >> 5;
    uint32_t b_off = lane >> 1;
    uint32_t half  = lane & 1;

    float acc[16] = {0};

    for (uint32_t b_base = 0; b_base < nb; b_base += 16) {
        uint32_t b = b_base + b_off;
        if (b < nb) {
            u32x4 wq;
            float dw;
            if (transposed_sk4) {
                uint32_t sk = b >> 4;
                uint32_t bl = b & 15;
                uint64_t srow = (uint64_t)sk * N + row;
                wq = reinterpret_cast<const u32x4*>(d_qs + srow * 512)[bl * 2 + half];
                dw = half_to_f32((d_d + srow * 16)[bl]);
            } else {
                wq = reinterpret_cast<const u32x4*>(d_qs + (uint64_t)row * K)[b * 2 + half];
                dw = half_to_f32((d_d + (uint64_t)row * nb)[b]);
            }
            for (uint32_t m = 0; m < tm; m++) {
                const strix_q8_block& xb = d_xq_batch[(uint64_t)(t0 + m) * nb + b];
                u32x4 xq = *reinterpret_cast<const u32x4*>(xb.qs + half * 16);
                int32_t dot = v_dot4_i8(wq[0], xq[0], 0);
                dot = v_dot4_i8(wq[1], xq[1], dot);
                dot = v_dot4_i8(wq[2], xq[2], dot);
                dot = v_dot4_i8(wq[3], xq[3], dot);
                acc[m] = fmaf((float)dot, dw * xb.d, acc[m]);
            }
        }
    }
    for (uint32_t m = 0; m < tm; m++) {
        float s = wave32_sum(acc[m]);
        if (lane == 0) d_y_batch[(uint64_t)(t0 + m) * N + row] = s;
    }
}

// 3. Batched MLA Post-A + Batched Q-Prep + Batched K_b + Batched Causal MLA + Batched V_b!
// Grid: (2, B), Block: (256)
extern "C" __global__ void __launch_bounds__(256)
strix_mla_post_a_batch(
    const float* __restrict__ qkv_batch, // [B, 1344]
    const float* __restrict__ w_qa_norm,
    const float* __restrict__ w_kv_norm,
    const float* __restrict__ rope_inv,
    uint32_t start_pos,
    uint32_t max_ctx,
    strix_q8_block* __restrict__ d_qa_q8_batch, // [B, 24]
    uint16_t* __restrict__ d_kv_cache_layer,
    float eps)
{
    uint32_t b    = blockIdx.y;
    uint32_t pos  = start_pos + b;
    const float* qkv_a = qkv_batch + (uint64_t)b * 1344;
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
        strix_q8_block* dst_q8 = d_qa_q8_batch + (uint64_t)b * 24;
        for (uint32_t blk = wave; blk < 24; blk += 8) {
            uint32_t idx = blk * 32 + lane;
            wave32_store_q8_block(qkv_a[idx] * inv * w_qa_norm[idx], dst_q8 + blk, lane);
        }
    } else {
        if (pos >= max_ctx) return;
        const float* c_kv = qkv_a + 768;
        const float* k_pe = qkv_a + 1280;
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
            float x0 = k_pe[tid * 2], x1 = k_pe[tid * 2 + 1];
            dst[512 + tid * 2]     = f32_to_half(x0 * c - x1 * s);
            dst[512 + tid * 2 + 1] = f32_to_half(x0 * s + x1 * c);
        }
    }
}

// Grid: (20, B), Block: (256)
extern "C" __global__ void __launch_bounds__(256)
strix_mla_q_prep_batch(
    const float* __restrict__ d_q_batch, // [B, 5120]
    const float* __restrict__ rope_inv,
    uint32_t start_pos,
    strix_q8_block* __restrict__ d_qnope_q8_batch, // [B, 20 * 6]
    float* __restrict__ d_q_abs_batch)             // [B, 20 * 576]
{
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t pos = start_pos + b;
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    const float* qh = d_q_batch + (uint64_t)b * 5120 + h * 256;

    if (wave < 6) {
        wave32_store_q8_block(qh[wave * 32 + lane], d_qnope_q8_batch + ((uint64_t)b * 20 + h) * 6 + wave, lane);
    } else if (wave == 6) {
        float ang = (float)pos * rope_inv[lane];
        float s, c; sincosf(ang, &s, &c);
        float a0 = qh[192 + lane * 2], a1 = qh[192 + lane * 2 + 1];
        float* dst = d_q_abs_batch + ((uint64_t)b * 20 + h) * 576 + 512;
        dst[lane * 2]     = a0 * c - a1 * s;
        dst[lane * 2 + 1] = a0 * s + a1 * c;
    }
}

// Batched K_b absorb TM=8: reuses K_b[h] weights across 8 tokens!
// Grid: (512/8 = 64, 20, (B+7)/8), Block: (64)
extern "C" __global__ void __launch_bounds__(64)
strix_mla_kb_tm8(
    const int8_t* __restrict__ d_qs,
    const uint16_t* __restrict__ d_d,
    const strix_q8_block* __restrict__ d_qnope_q8_batch,
    float* __restrict__ d_q_abs_batch,
    uint32_t B)
{
    uint32_t h  = blockIdx.y;
    uint32_t t0 = blockIdx.z * 16;
    uint32_t tm = (t0 + 16 <= B) ? 16 : (B - t0);
    uint32_t tid = threadIdx.x;
    uint32_t row = blockIdx.x * 8 + (tid >> 3);
    uint32_t lane8 = tid & 7;

    float acc[16] = {0};
    if (lane8 < 6) {
        uint64_t blk_idx = ((uint64_t)h * 512 + row) * 6 + lane8;
        const u32x4* w_ptr = reinterpret_cast<const u32x4*>(d_qs + blk_idx * 32);
        u32x4 w0 = w_ptr[0], w1 = w_ptr[1];
        float dw = half_to_f32(d_d[blk_idx]);
        for (uint32_t m = 0; m < tm; m++) {
            const strix_q8_block& xb = d_qnope_q8_batch[((uint64_t)(t0 + m) * 20 + h) * 6 + lane8];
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
            acc[m] = (float)dot * dw * xb.d;
        }
    }
    for (uint32_t m = 0; m < tm; m++) {
        float s = acc[m];
        s += __shfl_xor(s, 1, 32); s += __shfl_xor(s, 2, 32); s += __shfl_xor(s, 4, 32);
        if (lane8 == 0) d_q_abs_batch[((uint64_t)(t0 + m) * 20 + h) * 576 + row] = s;
    }
}

// Batched Causal Online FlashAttention MLA -> Direct Q8_1 d_ctx_q8_batch [B, 20 * 16]
// Grid: (20, B), Block: (128) (4 waves = 8 KB LDS -> 2000 WGs for B=100, saturates ALL 40 CUs!)
extern "C" __global__ void __launch_bounds__(128)
strix_mla_causal_flash_batch_q8(
    const float* __restrict__ d_q_abs_batch,
    const uint16_t* __restrict__ d_kv_cache_layer,
    uint32_t start_pos,
    uint32_t max_ctx,
    strix_q8_block* __restrict__ d_ctx_q8_batch)
{
    uint32_t h = blockIdx.x;
    uint32_t b = blockIdx.y;
    uint32_t seq_len = start_pos + b + 1;
    if (seq_len > max_ctx) seq_len = max_ctx;
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;

    const float* qh = d_q_abs_batch + ((uint64_t)b * 20 + h) * 576;
    float q_nope[16];
    #pragma unroll
    for (int j = 0; j < 16; j++) q_nope[j] = qh[lane * 16 + j];
    float q_pe0 = qh[512 + lane * 2], q_pe1 = qh[512 + lane * 2 + 1];

    float o_reg[16];
    #pragma unroll
    for (int j = 0; j < 16; j++) o_reg[j] = 0.0f;
    float m_val = -1e30f, l_val = 0.0f;

    for (uint32_t t = wave; t < seq_len; t += 4) {
        const uint16_t* kv = d_kv_cache_layer + (uint64_t)t * 576;
        const u32x4* kv_v4 = reinterpret_cast<const u32x4*>(kv + lane * 16);
        u32x4 raw0 = kv_v4[0], raw1 = kv_v4[1];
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
        float dot = fmaf(q_pe0, half_to_f32((uint16_t)(raw_pe & 0xFFFFu)),
                         q_pe1 * half_to_f32((uint16_t)(raw_pe >> 16)));
        #pragma unroll
        for (int j = 0; j < 16; j++) dot = fmaf(q_nope[j], kv_f[j], dot);

        float score = wave32_sum(dot) * 0.0625f;
        float m_new = fmaxf(m_val, score);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float p     = expf(score - m_new);
        l_val = l_val * alpha + p;
        m_val = m_new;
        #pragma unroll
        for (int j = 0; j < 16; j++) o_reg[j] = fmaf(o_reg[j], alpha, p * kv_f[j]);
    }

    __shared__ float s_m[4], s_l[4], s_o[4][512];
    if (lane == 0) { s_m[wave] = m_val; s_l[wave] = l_val; }
    #pragma unroll
    for (int j = 0; j < 16; j++) s_o[wave][lane * 16 + j] = o_reg[j];
    __syncthreads();

    float g_m = -1e30f;
    #pragma unroll
    for (int w = 0; w < 4; w++) if (s_l[w] > 0.0f) g_m = fmaxf(g_m, s_m[w]);
    float g_l = 0.0f, w_sc[4];
    #pragma unroll
    for (int w = 0; w < 4; w++) {
        w_sc[w] = (s_l[w] > 0.0f) ? expf(s_m[w] - g_m) : 0.0f;
        g_l += s_l[w] * w_sc[w];
    }
    float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;

    strix_q8_block* dst = d_ctx_q8_batch + ((uint64_t)b * 20 + h) * 16;
    #pragma unroll
    for (uint32_t blk = wave; blk < 16; blk += 4) {
        uint32_t d = blk * 32 + lane;
        float acc = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; w++) acc = fmaf(w_sc[w], s_o[w][d], acc);
        wave32_store_q8_block(acc * inv_l, dst + blk, lane);
    }
}

// Batched V_b TM=16 + Fused Q8_1 Store: reuses V_b[h] weights across 16 tokens
// and stores d_vout_q8_batch[B, 160] directly via wave32_store_q8_block (eliminates 47 quant_x launches)!
// Grid: (8, 20, (B+15)/16), Block: (1024) (32 rows = 32 Wave32s per WG, exact wave32_sum parity!)
extern "C" __global__ void __launch_bounds__(1024)
strix_mla_vb_tm8(
    const int8_t* __restrict__ d_qs,
    const uint16_t* __restrict__ d_d,
    const strix_q8_block* __restrict__ d_ctx_q8_batch,
    strix_q8_block* __restrict__ d_vout_q8_batch, // [B, 160]
    uint32_t B)
{
    __shared__ float s_out[16][33];
    uint32_t bx = blockIdx.x; // 0..7
    uint32_t h  = blockIdx.y; // 0..19
    uint32_t t0 = blockIdx.z * 16;
    if (t0 >= B) return;
    uint32_t tm = (t0 + 16 <= B) ? 16 : (B - t0);

    uint32_t wave = threadIdx.x >> 5; // 0..31 (row_in_wg)
    uint32_t lane = threadIdx.x & 31; // 0..31
    uint32_t row  = bx * 32 + wave;
    uint32_t b    = lane >> 1;        // 0..15
    uint32_t half = lane & 1;         // 0..1

    uint64_t row_idx = (uint64_t)h * 256 + row;
    u32x4 wq = reinterpret_cast<const u32x4*>(d_qs + row_idx * 512)[b * 2 + half];
    float dw = half_to_f32((d_d + row_idx * 16)[b]);

    for (uint32_t m = 0; m < tm; m++) {
        const strix_q8_block& xb = d_ctx_q8_batch[((uint64_t)(t0 + m) * 20 + h) * 16 + b];
        u32x4 xq = *reinterpret_cast<const u32x4*>(xb.qs + half * 16);
        int32_t dot = v_dot4_i8(wq[0], xq[0], 0);
        dot = v_dot4_i8(wq[1], xq[1], dot);
        dot = v_dot4_i8(wq[2], xq[2], dot);
        dot = v_dot4_i8(wq[3], xq[3], dot);
        float acc = wave32_sum((float)dot * dw * xb.d);
        if (lane == 0) s_out[m][wave] = acc;
    }
    __syncthreads();

    if (wave < tm) {
        wave32_store_q8_block(
            s_out[wave][lane],
            d_vout_q8_batch + (uint64_t)(t0 + wave) * 160 + h * 8 + bx,
            lane);
    }
}

// 4. Multi-Token TM=8 Q4_K & Q6_K GEMMs (O_proj, Dense Layer 0, Shared Expert!)
static __device__ __forceinline__ void q4k_tm8_row(
    const u32x4* __restrict__ row_qs,
    const u32x4* __restrict__ row_meta,
    const strix_q8_block* __restrict__ xq_batch,
    uint32_t x_stride_blks,
    uint32_t t0,
    uint32_t tm,
    uint32_t nb,
    uint32_t lane,
    float acc[16])
{
    uint32_t sb_off = lane >> 3;
    uint32_t c      = (lane >> 1) & 3;
    uint32_t half   = lane & 1;
    uint32_t shift  = c * 12;

    for (uint32_t sb_base = 0; sb_base < nb; sb_base += 4) {
        uint32_t sb = sb_base + sb_off;
        if (sb < nb) {
            u32x4 q    = row_qs[sb * 8 + c * 2 + half];
            u32x4 meta = row_meta[sb];
            float d    = half_to_f32((uint16_t)(meta[0] & 0xFFFFu));
            float dmin = half_to_f32((uint16_t)(meta[0] >> 16));
            uint64_t sc_all = (uint64_t)meta[1] | ((uint64_t)(meta[2] & 0xFFFFu) << 32);
            uint64_t m_all  = (uint64_t)(meta[2] >> 16) | ((uint64_t)meta[3] << 16);
            float sc_lo = (float)((sc_all >> shift) & 63u);
            float sc_hi = (float)((sc_all >> (shift + 6)) & 63u);
            float m_lo  = (float)((m_all  >> shift) & 63u);
            float m_hi  = (float)((m_all  >> (shift + 6)) & 63u);

            uint32_t ql0 = q[0] & 0x0F0F0F0Fu, ql1 = q[1] & 0x0F0F0F0Fu, ql2 = q[2] & 0x0F0F0F0Fu, ql3 = q[3] & 0x0F0F0F0Fu;
            uint32_t qh0 = (q[0] >> 4) & 0x0F0F0F0Fu, qh1 = (q[1] >> 4) & 0x0F0F0F0Fu, qh2 = (q[2] >> 4) & 0x0F0F0F0Fu, qh3 = (q[3] >> 4) & 0x0F0F0F0Fu;

            for (uint32_t m = 0; m < tm; m++) {
                const strix_q8_block* xq = xq_batch + (uint64_t)(t0 + m) * x_stride_blks;
                const strix_q8_block& xb_lo = xq[sb * 8 + c * 2];
                const strix_q8_block& xb_hi = xq[sb * 8 + c * 2 + 1];
                u32x4 x_lo = *reinterpret_cast<const u32x4*>(xb_lo.qs + half * 16);
                u32x4 x_hi = *reinterpret_cast<const u32x4*>(xb_hi.qs + half * 16);
                int32_t dl = v_dot4_i8(ql0, x_lo[0], 0);
                dl = v_dot4_i8(ql1, x_lo[1], dl); dl = v_dot4_i8(ql2, x_lo[2], dl); dl = v_dot4_i8(ql3, x_lo[3], dl);
                int32_t dh = v_dot4_i8(qh0, x_hi[0], 0);
                dh = v_dot4_i8(qh1, x_hi[1], dh); dh = v_dot4_i8(qh2, x_hi[2], dh); dh = v_dot4_i8(qh3, x_hi[3], dh);
                float s_lo = half ? xb_lo.s1 : xb_lo.s0;
                float s_hi = half ? xb_hi.s1 : xb_hi.s0;
                acc[m] = fmaf(d, sc_lo * xb_lo.d * (float)dl + sc_hi * xb_hi.d * (float)dh,
                              fmaf(-dmin, m_lo * s_lo + m_hi * s_hi, acc[m]));
            }
        }
    }
}

static __device__ __forceinline__ void q6k_tm8_row(
    const u32x4* __restrict__ row_ql,
    const u32x2* __restrict__ row_qh,
    const int8_t* __restrict__ row_sc,
    const uint16_t* __restrict__ row_d,
    const strix_q8_block* __restrict__ xq_batch,
    uint32_t x_stride_blks,
    uint32_t t0,
    uint32_t tm,
    uint32_t nb,
    uint32_t lane,
    float acc[16])
{
    uint32_t sb_off = lane >> 3;
    uint32_t g      = lane & 7;
    for (uint32_t sb_base = 0; sb_base < nb; sb_base += 4) {
        uint32_t sb = sb_base + sb_off;
        if (sb < nb) {
            u32x4 ql = row_ql[sb * 8 + g];
            u32x2 qh = row_qh[sb * 8 + g];
            float sc0 = (float)row_sc[sb * 16 + g * 2];
            float sc1 = (float)row_sc[sb * 16 + g * 2 + 1];
            float d   = half_to_f32(row_d[sb]);

            uint32_t h0 = qh[0], h1 = qh[1];
            uint32_t q0 = (ql[0] & 0x0F0F0F0Fu) | ((h0 << 4) & 0x30303030u);
            uint32_t q1 = (ql[1] & 0x0F0F0F0Fu) | ((h0 << 2) & 0x30303030u);
            uint32_t q2 = (ql[2] & 0x0F0F0F0Fu) | ( h0       & 0x30303030u);
            uint32_t q3 = (ql[3] & 0x0F0F0F0Fu) | ((h0 >> 2) & 0x30303030u);
            uint32_t r0 = ((ql[0] >> 4) & 0x0F0F0F0Fu) | ((h1 << 4) & 0x30303030u);
            uint32_t r1 = ((ql[1] >> 4) & 0x0F0F0F0Fu) | ((h1 << 2) & 0x30303030u);
            uint32_t r2 = ((ql[2] >> 4) & 0x0F0F0F0Fu) | ( h1       & 0x30303030u);
            uint32_t r3 = ((ql[3] >> 4) & 0x0F0F0F0Fu) | ((h1 >> 2) & 0x30303030u);

            for (uint32_t m = 0; m < tm; m++) {
                const strix_q8_block& xb = xq_batch[(uint64_t)(t0 + m) * x_stride_blks + sb * 8 + g];
                u32x4 x0 = *reinterpret_cast<const u32x4*>(xb.qs);
                u32x4 x1 = *reinterpret_cast<const u32x4*>(xb.qs + 16);
                int32_t dot0 = v_dot4_i8(q0, x0[0], 0);
                dot0 = v_dot4_i8(q1, x0[1], dot0); dot0 = v_dot4_i8(q2, x0[2], dot0); dot0 = v_dot4_i8(q3, x0[3], dot0);
                int32_t dot1 = v_dot4_i8(r0, x1[0], 0);
                dot1 = v_dot4_i8(r1, x1[1], dot1); dot1 = v_dot4_i8(r2, x1[2], dot1); dot1 = v_dot4_i8(r3, x1[3], dot1);
                float t_0 = sc0 * fmaf(xb.d, (float)dot0, -32.0f * xb.s0);
                float t_1 = sc1 * fmaf(xb.d, (float)dot1, -32.0f * xb.s1);
                acc[m] = fmaf(d, t_0 + t_1, acc[m]);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(64)
strix_gemm_q4_k_res_tm8(
    const uint8_t* __restrict__ d_qs,
    const uint32_t* __restrict__ d_meta,
    const strix_q8_block* __restrict__ xq_batch,
    float* __restrict__ d_x_batch,
    uint32_t B, uint32_t N, uint32_t K, uint32_t add_res)
{
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 2 + wave;
    if (row >= N) return;
    uint32_t t0 = blockIdx.y * 16;
    uint32_t tm = (t0 + 16 <= B) ? 16 : (B - t0);
    uint32_t nb = K >> 8;
    float acc[16] = {0};
    q4k_tm8_row(reinterpret_cast<const u32x4*>(d_qs + (uint64_t)row * nb * 128),
                reinterpret_cast<const u32x4*>(d_meta + (uint64_t)row * nb * 4),
                xq_batch, K >> 5, t0, tm, nb, lane, acc);
    for (uint32_t m = 0; m < tm; m++) {
        float s = wave32_sum(acc[m]);
        if (lane == 0) {
            uint64_t idx = (uint64_t)(t0 + m) * N + row;
            d_x_batch[idx] = add_res ? (d_x_batch[idx] + s) : s;
        }
    }
}

extern "C" __global__ void __launch_bounds__(64)
strix_gemm_q4_k_gu_swiglu_tm8(
    const uint8_t* __restrict__ g_qs, const uint32_t* __restrict__ g_meta,
    const uint8_t* __restrict__ u_qs, const uint32_t* __restrict__ u_meta,
    const strix_q8_block* __restrict__ xq_batch,
    float* __restrict__ y_batch,
    uint32_t B, uint32_t N, uint32_t K)
{
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 2 + wave;
    if (row >= N) return;
    uint32_t t0 = blockIdx.y * 16;
    uint32_t tm = (t0 + 16 <= B) ? 16 : (B - t0);
    uint32_t nb = K >> 8;
    float ag[16] = {0}, au[16] = {0};
    q4k_tm8_row(reinterpret_cast<const u32x4*>(g_qs + (uint64_t)row * nb * 128),
                reinterpret_cast<const u32x4*>(g_meta + (uint64_t)row * nb * 4),
                xq_batch, K >> 5, t0, tm, nb, lane, ag);
    q4k_tm8_row(reinterpret_cast<const u32x4*>(u_qs + (uint64_t)row * nb * 128),
                reinterpret_cast<const u32x4*>(u_meta + (uint64_t)row * nb * 4),
                xq_batch, K >> 5, t0, tm, nb, lane, au);
    for (uint32_t m = 0; m < tm; m++) {
        float g = wave32_sum(ag[m]), u = wave32_sum(au[m]);
        if (lane == 0) y_batch[(uint64_t)(t0 + m) * N + row] = (g / (1.0f + expf(-g))) * u;
    }
}

extern "C" __global__ void __launch_bounds__(64)
strix_gemm_q6_k_res_tm8(
    const uint8_t* __restrict__ d_ql, const uint8_t* __restrict__ d_qh,
    const int8_t* __restrict__ d_sc, const uint16_t* __restrict__ d_d,
    const strix_q8_block* __restrict__ xq_batch,
    float* __restrict__ d_x_batch,
    uint32_t B, uint32_t N, uint32_t K, uint32_t add_res)
{
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 2 + wave;
    if (row >= N) return;
    uint32_t t0 = blockIdx.y * 16;
    uint32_t tm = (t0 + 16 <= B) ? 16 : (B - t0);
    uint32_t nb = K >> 8;
    float acc[16] = {0};
    q6k_tm8_row(reinterpret_cast<const u32x4*>(d_ql + (uint64_t)row * nb * 128),
                reinterpret_cast<const u32x2*>(d_qh + (uint64_t)row * nb * 64),
                d_sc + (uint64_t)row * nb * 16, d_d + (uint64_t)row * nb,
                xq_batch, K >> 5, t0, tm, nb, lane, acc);
    for (uint32_t m = 0; m < tm; m++) {
        float s = wave32_sum(acc[m]);
        if (lane == 0) {
            uint64_t idx = (uint64_t)(t0 + m) * N + row;
            d_x_batch[idx] = add_res ? (d_x_batch[idx] + s) : s;
        }
    }
}

// 5. Batched MoE Router + Expert-Grouped TM=8 Execution (reads each hit expert ONCE per 8 tokens!)
// Grid: (B), Block: (64) -> computes 64 router logits + Top-4 per token!
extern "C" __global__ void __launch_bounds__(256)
strix_router_topk4_batch(
    const float* __restrict__ fnorm_batch, // [B, 2048]
    const float* __restrict__ w_router,    // [64, 2048]
    const float* __restrict__ bias,        // [64]
    int32_t* __restrict__ out_ids,         // [B, 4]
    float* __restrict__ out_wts,           // [B, 4]
    float scale)
{
    uint32_t b = blockIdx.x;
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5; // 0..7
    uint32_t lane = tid & 31;
    const float4* xf = reinterpret_cast<const float4*>(fnorm_batch + (uint64_t)b * 2048);
    __shared__ float s_prob[64], s_score[64];

    for (uint32_t e = wave; e < 64; e += 8) {
        const float4* wf = reinterpret_cast<const float4*>(w_router + (uint64_t)e * 2048);
        float dot = 0.0f;
        for (uint32_t i = lane; i < 512; i += 32) {
            float4 xv = xf[i], wv = wf[i];
            dot = fmaf(xv.x, wv.x, dot);
            dot = fmaf(xv.y, wv.y, dot);
            dot = fmaf(xv.z, wv.z, dot);
            dot = fmaf(xv.w, wv.w, dot);
        }
        dot = wave32_sum(dot);
        if (lane == 0) {
            float p = 1.0f / (1.0f + expf(-dot));
            s_prob[e]  = p;
            s_score[e] = p + bias[e];
        }
    }
    __syncthreads();
    uint32_t e = tid;

    if (e == 0) {
        int32_t ids[4] = {0,0,0,0};
        float sum = 0.0f;
        for (int k = 0; k < 4; k++) {
            int best = 0; float bv = -1e30f;
            for (int i = 0; i < 64; i++) if (s_score[i] > bv) { bv = s_score[i]; best = i; }
            ids[k] = best; s_score[best] = -1e30f; sum += s_prob[best];
        }
        float denom = fmaxf(sum, 6.103515625e-5f);
        for (int k = 0; k < 4; k++) {
            out_ids[b * 4 + k] = ids[k];
            out_wts[b * 4 + k] = (s_prob[ids[k]] / denom) * scale;
        }
    }
}

// Build flat tiles of up to 8 (token, slot_idx, weight) items grouped by expert 0..63!
// Max tiles for B<=256, 64 experts = 256*4/8 + 64 = 192 tiles!
struct strix_moe_tile {
    uint32_t expert_id;
    uint32_t count;        // 1..32
    uint32_t tok_idx[32];
    uint32_t pair_idx[32];
    float    wt[32];
};

extern "C" __global__ void __launch_bounds__(64)
strix_moe_build_tiles(
    const int32_t* __restrict__ route_ids,
    const float* __restrict__ route_wts,
    uint32_t B,
    strix_moe_tile* __restrict__ tiles,
    uint32_t* __restrict__ n_tiles_out)
{
    uint32_t e = threadIdx.x;
    __shared__ uint32_t s_cnt[64];
    __shared__ uint32_t s_ntiles[64];
    __shared__ uint32_t s_tile_off[64];

    uint32_t cnt = 0;
    uint32_t total_assign = B * 4;
    for (uint32_t a = 0; a < total_assign; a++) {
        if ((uint32_t)route_ids[a] == e) cnt++;
    }
    s_cnt[e] = cnt;
    s_ntiles[e] = (cnt + 31) >> 5;
    __syncthreads();

    if (e == 0) {
        uint32_t off = 0;
        for (int i = 0; i < 64; i++) { s_tile_off[i] = off; off += s_ntiles[i]; }
        *n_tiles_out = off;
        for (uint32_t t = off; t < 96; t++) tiles[t].count = 0;
    }
    __syncthreads();

    if (cnt > 0) {
        uint32_t cur_tile = s_tile_off[e];
        uint32_t in_tile  = 0;
        for (uint32_t a = 0; a < total_assign; a++) {
            if ((uint32_t)route_ids[a] == e) {
                if (in_tile == 0) tiles[cur_tile].expert_id = e;
                tiles[cur_tile].tok_idx[in_tile]  = a >> 2;
                tiles[cur_tile].pair_idx[in_tile] = a;
                tiles[cur_tile].wt[in_tile]       = route_wts[a];
                in_tile++;
                if (in_tile == 32) {
                    tiles[cur_tile].count = 32;
                    cur_tile++;
                    in_tile = 0;
                }
            }
        }
        if (in_tile > 0) tiles[cur_tile].count = in_tile;
    }
}

// Low-VGPR helper: 1 Q4_K row against tm<=32 routed tokens in chunks of 8!
static __device__ __forceinline__ float q4k_grouped_chunk8(
    const u32x4* __restrict__ r_qs,
    const u32x4* __restrict__ r_m,
    const strix_q8_block* __restrict__ xq_batch,
    const uint32_t* __restrict__ tok_ids,
    uint32_t m_base, uint32_t m_cnt, uint32_t lane,
    float out_chunk[8])
{
    uint32_t sb_off = lane >> 3, c = (lane >> 1) & 3, half = lane & 1, shift = c * 12;
    #pragma unroll
    for (int k = 0; k < 8; k++) out_chunk[k] = 0.0f;

    #pragma unroll
    for (uint32_t sb_base = 0; sb_base < 8; sb_base += 4) {
        uint32_t sb = sb_base + sb_off;
        u32x4 q = r_qs[sb * 8 + c * 2 + half], meta = r_m[sb];
        float d = half_to_f32((uint16_t)(meta[0] & 0xFFFFu)), dm = half_to_f32((uint16_t)(meta[0] >> 16));
        uint64_t sc_a = (uint64_t)meta[1] | ((uint64_t)(meta[2] & 0xFFFFu) << 32);
        uint64_t m_a  = (uint64_t)(meta[2] >> 16) | ((uint64_t)meta[3] << 16);
        float sc_l = (float)((sc_a >> shift) & 63u), sc_h = (float)((sc_a >> (shift + 6)) & 63u);
        float m_l  = (float)((m_a  >> shift) & 63u), m_h  = (float)((m_a  >> (shift + 6)) & 63u);
        uint32_t ql0 = q[0]&0x0F0F0F0Fu, ql1 = q[1]&0x0F0F0F0Fu, ql2 = q[2]&0x0F0F0F0Fu, ql3 = q[3]&0x0F0F0F0Fu;
        uint32_t qh0 = (q[0]>>4)&0x0F0F0F0Fu, qh1 = (q[1]>>4)&0x0F0F0F0Fu, qh2 = (q[2]>>4)&0x0F0F0F0Fu, qh3 = (q[3]>>4)&0x0F0F0F0Fu;

        for (uint32_t m = 0; m < m_cnt; m++) {
            const strix_q8_block* xq = xq_batch + (uint64_t)tok_ids[m_base + m] * 64;
            const strix_q8_block& xb_lo = xq[sb * 8 + c * 2], &xb_hi = xq[sb * 8 + c * 2 + 1];
            u32x4 x_lo = *reinterpret_cast<const u32x4*>(xb_lo.qs + half * 16);
            u32x4 x_hi = *reinterpret_cast<const u32x4*>(xb_hi.qs + half * 16);
            int32_t dl = v_dot4_i8(ql0, x_lo[0], 0);
            dl = v_dot4_i8(ql1, x_lo[1], dl); dl = v_dot4_i8(ql2, x_lo[2], dl); dl = v_dot4_i8(ql3, x_lo[3], dl);
            int32_t dh = v_dot4_i8(qh0, x_hi[0], 0);
            dh = v_dot4_i8(qh1, x_hi[1], dh); dh = v_dot4_i8(qh2, x_hi[2], dh); dh = v_dot4_i8(qh3, x_hi[3], dh);
            float s_lo = half ? xb_lo.s1 : xb_lo.s0, s_hi = half ? xb_hi.s1 : xb_hi.s0;
            out_chunk[m] = fmaf(d, sc_l * xb_lo.d * (float)dl + sc_h * xb_hi.d * (float)dh,
                                fmaf(-dm, m_l * s_lo + m_h * s_hi, out_chunk[m]));
        }
    }
    return 0.0f;
}

extern "C" __global__ void __launch_bounds__(64)
strix_moe_grouped_gu_tm8(
    const uint8_t* __restrict__ g_exps_qs, const uint32_t* __restrict__ g_exps_meta,
    const uint8_t* __restrict__ u_exps_qs, const uint32_t* __restrict__ u_exps_meta,
    const strix_moe_tile* __restrict__ tiles,
    const uint32_t* __restrict__ n_tiles_ptr,
    const strix_q8_block* __restrict__ xq_batch,
    float* __restrict__ pair_act_out,
    uint32_t N_exp, uint32_t K)
{
    (void)K;
    uint32_t tile_id = blockIdx.y;
    if (tile_id >= *n_tiles_ptr) return;
    const strix_moe_tile& tile = tiles[tile_id];
    uint32_t tm = tile.count;
    if (tm == 0) return;

    uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 2 + wave;
    if (row >= N_exp) return;

    uint64_t erow = (uint64_t)tile.expert_id * N_exp + row;
    const u32x4* rg_qs = reinterpret_cast<const u32x4*>(g_exps_qs   + erow * 1024);
    const u32x4* rg_m  = reinterpret_cast<const u32x4*>(g_exps_meta + erow * 32);
    const u32x4* ru_qs = reinterpret_cast<const u32x4*>(u_exps_qs   + erow * 1024);
    const u32x4* ru_m  = reinterpret_cast<const u32x4*>(u_exps_meta + erow * 32);

    // Load weights ONCE if tm<=8 (90% of tiles!), or chunk by 8 keeping VGPRs <= 56!
    for (uint32_t m_base = 0; m_base < tm; m_base += 8) {
        uint32_t mc = (m_base + 8 <= tm) ? 8 : (tm - m_base);
        float ag[8], au[8];
        q4k_grouped_chunk8(rg_qs, rg_m, xq_batch, tile.tok_idx, m_base, mc, lane, ag);
        q4k_grouped_chunk8(ru_qs, ru_m, xq_batch, tile.tok_idx, m_base, mc, lane, au);
        for (uint32_t m = 0; m < mc; m++) {
            float g = wave32_sum(ag[m]), u = wave32_sum(au[m]);
            if (lane == 0) pair_act_out[(uint64_t)tile.pair_idx[m_base + m] * N_exp + row] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

extern "C" __global__ void __launch_bounds__(64)
strix_moe_grouped_down_tm8(
    const void* __restrict__ p0, const void* __restrict__ p1,
    const void* __restrict__ p2, const void* __restrict__ p3,
    uint32_t is_q4k,
    const strix_moe_tile* __restrict__ tiles,
    const uint32_t* __restrict__ n_tiles_ptr,
    const strix_q8_block* __restrict__ pair_act_q8,
    float* __restrict__ pair_down_out,
    uint32_t N_out, uint32_t K_exp)
{
    uint32_t tile_id = blockIdx.y;
    if (tile_id >= *n_tiles_ptr) return;
    const strix_moe_tile& tile = tiles[tile_id];
    uint32_t tm = tile.count;
    if (tm == 0) return;

    uint32_t wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t row  = blockIdx.x * 2 + wave;
    if (row >= N_out) return;

    uint32_t nb = K_exp >> 8; // 6
    uint64_t erow = (uint64_t)tile.expert_id * N_out + row;

    for (uint32_t m_base = 0; m_base < tm; m_base += 8) {
        uint32_t mc = (m_base + 8 <= tm) ? 8 : (tm - m_base);
        float acc[8] = {0,0,0,0,0,0,0,0};
        if (is_q4k) {
            const u32x4* rqs = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(p0) + erow * nb * 128);
            const u32x4* rm  = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint32_t*>(p1) + erow * nb * 4);
            uint32_t sb_off = lane >> 3, c = (lane >> 1) & 3, half = lane & 1, shift = c * 12;
            for (uint32_t sb_base = 0; sb_base < nb; sb_base += 4) {
                uint32_t sb = sb_base + sb_off;
                if (sb < nb) {
                    u32x4 q = rqs[sb * 8 + c * 2 + half], meta = rm[sb];
                    float d = half_to_f32((uint16_t)(meta[0] & 0xFFFFu)), dmin = half_to_f32((uint16_t)(meta[0] >> 16));
                    uint64_t sc_a = (uint64_t)meta[1] | ((uint64_t)(meta[2] & 0xFFFFu) << 32);
                    uint64_t m_a  = (uint64_t)(meta[2] >> 16) | ((uint64_t)meta[3] << 16);
                    float sc_l = (float)((sc_a >> shift) & 63u), sc_h = (float)((sc_a >> (shift + 6)) & 63u);
                    float m_l  = (float)((m_a  >> shift) & 63u), m_h  = (float)((m_a  >> (shift + 6)) & 63u);
                    for (uint32_t m = 0; m < mc; m++) {
                        const strix_q8_block* xq = pair_act_q8 + (uint64_t)tile.pair_idx[m_base + m] * 48;
                        const strix_q8_block& xb_lo = xq[sb * 8 + c * 2], &xb_hi = xq[sb * 8 + c * 2 + 1];
                        u32x4 x_lo = *reinterpret_cast<const u32x4*>(xb_lo.qs + half * 16);
                        u32x4 x_hi = *reinterpret_cast<const u32x4*>(xb_hi.qs + half * 16);
                        int32_t dl = v_dot4_i8(q[0]&0x0F0F0F0Fu, x_lo[0], 0);
                        dl = v_dot4_i8(q[1]&0x0F0F0F0Fu, x_lo[1], dl); dl = v_dot4_i8(q[2]&0x0F0F0F0Fu, x_lo[2], dl); dl = v_dot4_i8(q[3]&0x0F0F0F0Fu, x_lo[3], dl);
                        int32_t dh = v_dot4_i8((q[0]>>4)&0x0F0F0F0Fu, x_hi[0], 0);
                        dh = v_dot4_i8((q[1]>>4)&0x0F0F0F0Fu, x_hi[1], dh); dh = v_dot4_i8((q[2]>>4)&0x0F0F0F0Fu, x_hi[2], dh); dh = v_dot4_i8((q[3]>>4)&0x0F0F0F0Fu, x_hi[3], dh);
                        float s_lo = half ? xb_lo.s1 : xb_lo.s0, s_hi = half ? xb_hi.s1 : xb_hi.s0;
                        acc[m] = fmaf(d, sc_l * xb_lo.d * (float)dl + sc_h * xb_hi.d * (float)dh,
                                      fmaf(-dmin, m_l * s_lo + m_h * s_hi, acc[m]));
                    }
                }
            }
        } else {
            const u32x4* rql = reinterpret_cast<const u32x4*>(reinterpret_cast<const uint8_t*>(p0) + erow * nb * 128);
            const u32x2* rqh = reinterpret_cast<const u32x2*>(reinterpret_cast<const uint8_t*>(p1) + erow * nb * 64);
            const int8_t* rsc = reinterpret_cast<const int8_t*>(p2) + erow * nb * 16;
            const uint16_t* rd = reinterpret_cast<const uint16_t*>(p3) + erow * nb;
            uint32_t sb_off = lane >> 3, g = lane & 7;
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
                    for (uint32_t m = 0; m < mc; m++) {
                        const strix_q8_block& xb = pair_act_q8[(uint64_t)tile.pair_idx[m_base + m] * 48 + sb * 8 + g];
                        u32x4 x0 = *reinterpret_cast<const u32x4*>(xb.qs), x1 = *reinterpret_cast<const u32x4*>(xb.qs + 16);
                        int32_t dot0 = v_dot4_i8(q0, x0[0], 0);
                        dot0 = v_dot4_i8(q1, x0[1], dot0); dot0 = v_dot4_i8(q2, x0[2], dot0); dot0 = v_dot4_i8(q3, x0[3], dot0);
                        int32_t dot1 = v_dot4_i8(r0, x1[0], 0);
                        dot1 = v_dot4_i8(r1, x1[1], dot1); dot1 = v_dot4_i8(r2, x1[2], dot1); dot1 = v_dot4_i8(r3, x1[3], dot1);
                        float t_0 = sc0 * fmaf(xb.d, (float)dot0, -32.0f * xb.s0);
                        float t_1 = sc1 * fmaf(xb.d, (float)dot1, -32.0f * xb.s1);
                        acc[m] = fmaf(d, t_0 + t_1, acc[m]);
                    }
                }
            }
        }
        for (uint32_t m = 0; m < mc; m++) {
            float s = wave32_sum(acc[m]);
            if (lane == 0) pair_down_out[(uint64_t)tile.pair_idx[m_base + m] * N_out + row] = tile.wt[m_base + m] * s;
        }
    }
}

extern "C" __global__ void __launch_bounds__(256)
strix_moe_add_4pairs_batch(
    const float* __restrict__ pair_down_out,
    const float* __restrict__ sh_down_out,
    float* __restrict__ d_x_batch,
    uint32_t N_out)
{
    uint32_t b   = blockIdx.y;
    uint32_t col = blockIdx.x * 256 + threadIdx.x;
    if (col >= N_out) return;
    uint64_t x_idx = (uint64_t)b * N_out + col;
    const float* p = pair_down_out + (uint64_t)b * 4 * N_out;
    d_x_batch[x_idx] = d_x_batch[x_idx] + p[col] + p[N_out + col] + p[2 * N_out + col] + p[3 * N_out + col] + sh_down_out[x_idx];
}
