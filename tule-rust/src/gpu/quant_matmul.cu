// Tule Elk's own CUDA/HIP kernels. The weights are original encoded GGUF bytes.
// NVRTC and HIPRTC compile this source for the explicitly selected device.
#if defined(__HIPCC_RTC__)
#include <hip/hip_runtime.h>
#endif
typedef unsigned int u32;
typedef unsigned char u8;
__device__ __forceinline__ u32 read16(const u8 *p) {
    return (u32)p[0] | ((u32)p[1] << 8);
}
__device__ __forceinline__ float bits_float(u32 value) {
    union { u32 bits; float value; } result;
    result.bits = value;
    return result.value;
}
__device__ __forceinline__ float read32(const u8 *p) {
    return bits_float(read16(p) | (read16(p + 2) << 16));
}
__device__ __forceinline__ float read_half(const u8 *p) {
    u32 value = read16(p), sign = (value & 0x8000u) << 16;
    u32 exponent = (value >> 10) & 31u, mantissa = value & 1023u;
    if (exponent == 0) {
        float result = (float)mantissa * 5.9604644775390625e-8f;
        return sign ? -result : result;
    }
    if (exponent == 31) return bits_float(sign | 0x7f800000u | (mantissa << 13));
    return bits_float(sign | ((exponent + 112u) << 23) | (mantissa << 13));
}
__device__ __forceinline__ float signed_byte(u8 value) {
    return (float)((int)(value ^ 128u) - 128);
}
__device__ __forceinline__ float decode_weight(const u8 *weights, u32 row, u32 col,
                                              u32 kind, u32 row_bytes) {
    const u8 *p = weights + (unsigned long long)row * row_bytes;
    if (kind == 0) return read32(p + 4u * col);
    if (kind == 1) return read_half(p + 2u * col);
    if (kind == 30) return bits_float(read16(p + 2u * col) << 16);
    if (kind == 20) {
        const int levels[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        const u8 *b = p + (col / 32u) * 18u;
        u32 packed = b[2u + col % 16u];
        u32 index = (packed >> (((col % 32u) / 16u) * 4u)) & 15u;
        return read_half(b) * (float)levels[index];
    }
    if (kind == 8) {
        const u8 *b = p + (col / 32u) * 34u;
        return signed_byte(b[2u + col % 32u]) * read_half(b);
    }
    if (kind == 2 || kind == 3 || kind == 6 || kind == 7) {
        bool affine = kind == 3 || kind == 7, five = kind == 6 || kind == 7;
        u32 stride = kind == 2 ? 18u : kind == 3 ? 20u : kind == 6 ? 22u : 24u;
        const u8 *b = p + (col / 32u) * stride;
        u32 j = col % 32u, high_start = affine ? 4u : 2u;
        u32 low_start = high_start + (five ? 4u : 0u);
        u32 q = (b[low_start + j % 16u] >> ((j / 16u) * 4u)) & 15u;
        if (five) {
            u32 high = read16(b + high_start) | (read16(b + high_start + 2u) << 16);
            q += ((high >> j) & 1u) * 16u;
        }
        float value = (float)((int)q - (affine ? 0 : five ? 16 : 8)) * read_half(b);
        return affine ? value + read_half(b + 2) : value;
    }
    if (kind == 12 || kind == 13) {
        const u8 *b = p + (col / 256u) * (kind == 12 ? 144u : 176u);
        const u8 *scales = b + 4;
        u32 group = (col % 256u) / 32u, j = col % 32u;
        u32 scale, minimum;
        if (group < 4u) { scale = scales[group] & 63u; minimum = scales[group + 4u] & 63u; }
        else {
            scale = (scales[group + 4u] & 15u) | ((scales[group - 4u] >> 6u) << 4u);
            minimum = (scales[group + 4u] >> 4u) | ((scales[group] >> 6u) << 4u);
        }
        u32 low_start = kind == 12 ? 16u : 48u;
        u32 q = (b[low_start + (group / 2u) * 32u + j] >> ((group % 2u) * 4u)) & 15u;
        if (kind == 13 && (b[16u + j] & (1u << group))) q += 16u;
        return (read_half(b) * (float)scale) * (float)q - read_half(b + 2) * (float)minimum;
    }
    const u8 *b = p + (col / 256u) * 210u;
    u32 within = col % 256u, half = within / 128u;
    u32 quarter = (within % 128u) / 32u, j = within % 32u;
    u32 low = (b[half * 64u + j + (quarter % 2u) * 32u] >> ((quarter / 2u) * 4u)) & 15u;
    u32 high = ((b[128u + half * 32u + j] >> (quarter * 2u)) & 3u) << 4u;
    int q = (int)(low | high) - 32;
    float scale = signed_byte(b[192u + half * 8u + quarter * 2u + j / 16u]);
    return (read_half(b + 208) * scale) * (float)q;
}

extern "C" __global__ void tuleelk_matmul(const u8 *weights, const float *inputs,
    float *outputs, u32 width, u32 height, u32 batch, u32 kind, u32 row_bytes) {
    __shared__ float tile_weights[512];
    __shared__ float tile_inputs[256];
    u32 lane = threadIdx.y * 16u + threadIdx.x;
    u32 row = blockIdx.x * 16u + threadIdx.x, token = blockIdx.y * 8u + threadIdx.y;
    float sum = 0.0f;
    for (u32 base = 0; base < width; base += 32) {
        for (u32 item = lane; item < 512; item += 128) {
            u32 r = blockIdx.x * 16u + item / 32u, k = base + item % 32u;
            tile_weights[item] = r < height && k < width ? decode_weight(weights, r, k, kind, row_bytes) : 0.0f;
        }
        for (u32 item = lane; item < 256; item += 128) {
            u32 b = blockIdx.y * 8u + item / 32u, k = base + item % 32u;
            tile_inputs[item] = b < batch && k < width ? inputs[(unsigned long long)b * width + k] : 0.0f;
        }
        __syncthreads();
        for (u32 k = 0; k < 32; ++k)
            sum += tile_weights[threadIdx.x * 32u + k] * tile_inputs[threadIdx.y * 32u + k];
        __syncthreads();
    }
    if (row < height && token < batch) outputs[(unsigned long long)token * height + row] = sum;
}

extern "C" __global__ void tuleelk_matvec(const u8 *weights, const float *inputs,
    float *outputs, u32 width, u32 height, u32 batch, u32 kind, u32 row_bytes) {
    __shared__ float partials[128];
    u32 row = blockIdx.x * 4u + threadIdx.y, token = blockIdx.y;
    u32 lane = threadIdx.y * 32u + threadIdx.x;
    float sum = 0.0f;
    if (row < height) for (u32 k = threadIdx.x; k < width; k += 32)
        sum += decode_weight(weights, row, k, kind, row_bytes) * inputs[(unsigned long long)token * width + k];
    partials[lane] = sum;
    __syncthreads();
    for (u32 step = 16; step > 0; step /= 2) {
        if (threadIdx.x < step) partials[lane] += partials[lane + step];
        __syncthreads();
    }
    if (row < height && threadIdx.x == 0) outputs[(unsigned long long)token * height + row] = partials[lane];
}
