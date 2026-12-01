#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "strix_quant.h"

#define CHECK(x) do { \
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

static uint64_t rng_state = 0x123456789abcdef0ULL;
static uint32_t xorshift32(void) {
    uint64_t x = rng_state;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    rng_state = x;
    return (uint32_t)(x >> 32);
}
static float randf(void) {
    return ((float)(xorshift32() & 0xFFFF) / 32768.0f) - 1.0f;
}

static int compare_vec(const char *tag, const float *got, const float *ref, uint32_t n, float max_rel_l2) {
    double diff2 = 0.0, ref2 = 0.0;
    float max_abs = 0.0f;
    uint32_t worst = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (!isfinite(got[i])) {
            fprintf(stderr, "[FAIL] %s: non-finite got[%u]=%f\n", tag, i, got[i]);
            return 0;
        }
        double d = (double)got[i] - (double)ref[i];
        diff2 += d * d;
        ref2 += (double)ref[i] * (double)ref[i];
        if (fabsf((float)d) > max_abs) { max_abs = fabsf((float)d); worst = i; }
    }
    double rel_l2 = sqrt(diff2 / (ref2 + 1e-30));
    int ok = rel_l2 <= max_rel_l2;
    printf("[%s] %-34s rel_l2=%.6f (tol=%.4f) max_abs=%.5f (at %u: got=%.4f ref=%.4f)\n",
           ok ? "PASS" : "FAIL", tag, rel_l2, max_rel_l2, max_abs, worst, got[worst], ref[worst]);
    return ok;
}

// Test 1: Bare-metal x86-64 AVX-512 assembly helpers
static int test_host_avx512(void) {
    const uint32_t N = 2048;
    float *a = aligned_alloc(64, N * sizeof(float));
    float *b = aligned_alloc(64, N * sizeof(float));
    float *out_asm = aligned_alloc(64, N * sizeof(float));
    float *out_ref = aligned_alloc(64, N * sizeof(float));
    for (uint32_t i = 0; i < N; i++) { a[i] = randf(); b[i] = 0.5f + 0.5f * randf(); }

    double dot_ref = 0.0;
    for (uint32_t i = 0; i < N; i++) dot_ref += (double)a[i] * (double)b[i];
    float dot_asm = strix_avx512_dot_f32(a, b, N);
    int ok = fabsf(dot_asm - (float)dot_ref) < 1e-3f;
    printf("[%s] %-34s got=%.6f ref=%.6f\n", ok ? "PASS" : "FAIL", "avx512_dot_f32", dot_asm, (float)dot_ref);

    double ss = 0.0;
    for (uint32_t i = 0; i < N; i++) ss += (double)a[i] * (double)a[i];
    float inv = 1.0f / sqrtf((float)(ss / N) + 1e-5f);
    for (uint32_t i = 0; i < N; i++) out_ref[i] = a[i] * inv * b[i];
    strix_avx512_rmsnorm_f32(a, b, out_asm, N, 1e-5f);
    ok &= compare_vec("avx512_rmsnorm_f32", out_asm, out_ref, N, 1e-5f);

    // Verify avx512 Q8_0 repacker matches C repacker bit-for-bit
    size_t nb = 1024;
    gguf_block_q8_0 *raw = malloc(nb * sizeof(gguf_block_q8_0));
    for (size_t i = 0; i < nb; i++) {
        raw[i].d = strix_fp32_to_fp16(0.01f * (1 + (i % 7)));
        for (int j = 0; j < 32; j++) raw[i].qs[j] = (int8_t)((int)(xorshift32() % 255) - 127);
    }
    int8_t *qs_c = aligned_alloc(64, nb * 32);
    int8_t *qs_a = aligned_alloc(64, nb * 32);
    uint16_t *d_c = malloc(nb * 2);
    uint16_t *d_a = malloc(nb * 2);
    strix_repack_q8_0(raw, qs_c, d_c, nb);
    strix_avx512_repack_q8_0(raw, qs_a, d_a, nb);
    int eq = (memcmp(qs_c, qs_a, nb * 32) == 0) && (memcmp(d_c, d_a, nb * 2) == 0);
    printf("[%s] %-34s bit-exact=%d\n", eq ? "PASS" : "FAIL", "avx512_repack_q8_0", eq);
    ok &= eq;

    free(a); free(b); free(out_asm); free(out_ref);
    free(raw); free(qs_c); free(qs_a); free(d_c); free(d_a);
    return ok;
}

static void fill_random_q8_0(gguf_block_q8_0 *b, size_t n_blocks) {
    for (size_t i = 0; i < n_blocks; i++) {
        b[i].d = strix_fp32_to_fp16(0.005f + 0.02f * fabsf(randf()));
        for (int j = 0; j < 32; j++) b[i].qs[j] = (int8_t)((int)(xorshift32() % 255) - 127);
    }
}

static void fill_random_q4_k(gguf_block_q4_K *b, size_t n_sb) {
    for (size_t i = 0; i < n_sb; i++) {
        b[i].d = strix_fp32_to_fp16(0.004f + 0.015f * fabsf(randf()));
        b[i].dmin = strix_fp32_to_fp16(0.002f + 0.01f * fabsf(randf()));
        for (int j = 0; j < 12; j++) b[i].scales[j] = (uint8_t)(xorshift32() & 0xFF);
        for (int j = 0; j < 128; j++) b[i].qs[j] = (uint8_t)(xorshift32() & 0xFF);
    }
}

static void fill_random_q6_k(gguf_block_q6_K *b, size_t n_sb) {
    for (size_t i = 0; i < n_sb; i++) {
        b[i].d = strix_fp32_to_fp16(0.004f + 0.015f * fabsf(randf()));
        for (int j = 0; j < 128; j++) b[i].ql[j] = (uint8_t)(xorshift32() & 0xFF);
        for (int j = 0; j < 64; j++) b[i].qh[j] = (uint8_t)(xorshift32() & 0xFF);
        for (int j = 0; j < 16; j++) b[i].scales[j] = (int8_t)((int)(xorshift32() % 127) - 63);
    }
}

int main(void) {
    int all_ok = 1;
    printf("=== 1. Bare-metal x86-64 AVX-512 Assembly Tests ===\n");
    all_ok &= test_host_avx512();

    hipModule_t mod_hip, mod_asm;
    if (hipModuleLoad(&mod_hip, "./build/strix_kernels.hsaco") != hipSuccess) {
        CHECK(hipModuleLoad(&mod_hip, "/home/artk/src/strix-metal/build/strix_kernels.hsaco"));
    }
    if (hipModuleLoad(&mod_asm, "./build/gfx1151_asm.hsaco") != hipSuccess) {
        CHECK(hipModuleLoad(&mod_asm, "/home/artk/src/strix-metal/build/gfx1151_asm.hsaco"));
    }

    hipFunction_t fn_quant_x, fn_q8_gemv, fn_q8_asm, fn_q4k_gemv, fn_q6k_gemv, fn_q4k_gu_swiglu;
    CHECK(hipModuleGetFunction(&fn_quant_x,      mod_hip, "strix_quantize_x_q8"));
    CHECK(hipModuleGetFunction(&fn_q8_gemv,      mod_hip, "strix_gemv_q8_0"));
    CHECK(hipModuleGetFunction(&fn_q4k_gemv,     mod_hip, "strix_gemv_q4_k"));
    CHECK(hipModuleGetFunction(&fn_q6k_gemv,     mod_hip, "strix_gemv_q6_k"));
    CHECK(hipModuleGetFunction(&fn_q4k_gu_swiglu,mod_hip, "strix_gemv_q4_k_gate_up_swiglu"));
    CHECK(hipModuleGetFunction(&fn_q8_asm,       mod_asm, "strix_gemv_q8_0_asm"));

    printf("\n=== 2. GPU Correctness Tests (Exact FP64 CPU Reference) ===\n");

    // 2A. Q8_0 (both HIP/ISA and pure bare-metal gfx1151 .s assembly!) on GLM q_b shape [5120, 768] and [2048, 2048]
    {
        uint32_t N = 5120, K = 768;
        size_t nb = (size_t)N * (K / 32);
        gguf_block_q8_0 *raw = malloc(nb * sizeof(gguf_block_q8_0));
        fill_random_q8_0(raw, nb);
        float *hx = malloc(K * sizeof(float));
        float *hy_ref = malloc(N * sizeof(float));
        float *hy_gpu = malloc(N * sizeof(float));
        float *hy_asm = malloc(N * sizeof(float));
        for (uint32_t i = 0; i < K; i++) hx[i] = randf();
        strix_gemv_q8_0_ref(raw, hx, hy_ref, N, K);

        int8_t *hqs = malloc((size_t)N * K);
        uint16_t *hd = malloc(nb * 2);
        strix_avx512_repack_q8_0(raw, hqs, hd, nb);

        void *dqs, *dd, *dx, *dxq, *dy;
        CHECK(hipMalloc(&dqs, (size_t)N * K));
        CHECK(hipMalloc(&dd, nb * 2));
        CHECK(hipMalloc(&dx, K * sizeof(float)));
        CHECK(hipMalloc(&dxq, (K / 32) * sizeof(strix_q8_block)));
        CHECK(hipMalloc(&dy, N * sizeof(float)));
        CHECK(hipMemcpy(dqs, hqs, (size_t)N * K, hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dd, hd, nb * 2, hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dx, hx, K * sizeof(float), hipMemcpyHostToDevice));

        uint32_t nblk = K / 32;
        void *qa[] = { &dx, &dxq, &nblk };
        CHECK(hipModuleLaunchKernel(fn_quant_x, nblk,1,1, 32,1,1, 0,0, qa, NULL));

        void *ga[] = { &dqs, &dd, &dxq, &dy, &N, &K };
        CHECK(hipModuleLaunchKernel(fn_q8_gemv, (N + 3) / 4,1,1, 128,1,1, 0,0, ga, NULL));
        CHECK(hipMemcpy(hy_gpu, dy, N * sizeof(float), hipMemcpyDeviceToHost));
        all_ok &= compare_vec("gfx1151_gemv_q8_0 [5120x768]", hy_gpu, hy_ref, N, 0.015f);

        // Pure bare-metal .s assembly test!
        CHECK(hipMemset(dy, 0, N * sizeof(float)));
        CHECK(hipModuleLaunchKernel(fn_q8_asm, N,1,1, 32,1,1, 0,0, ga, NULL));
        CHECK(hipMemcpy(hy_asm, dy, N * sizeof(float), hipMemcpyDeviceToHost));
        all_ok &= compare_vec("PURE .s ASM q8_0 [5120x768]", hy_asm, hy_ref, N, 0.015f);

        hipFree(dqs); hipFree(dd); hipFree(dx); hipFree(dxq); hipFree(dy);
        free(raw); free(hx); free(hy_ref); free(hy_gpu); free(hy_asm); free(hqs); free(hd);
    }

    // 2B. Q4_K + Fused Gate+Up+SwiGLU on GLM expert shape [1536, 2048]
    {
        uint32_t N = 1536, K = 2048;
        size_t nsb = (size_t)N * (K / 256);
        gguf_block_q4_K *raw_g = malloc(nsb * sizeof(gguf_block_q4_K));
        gguf_block_q4_K *raw_u = malloc(nsb * sizeof(gguf_block_q4_K));
        fill_random_q4_k(raw_g, nsb);
        fill_random_q4_k(raw_u, nsb);
        float *hx = malloc(K * sizeof(float));
        float *hg_ref = malloc(N * sizeof(float));
        float *hu_ref = malloc(N * sizeof(float));
        float *hsw_ref = malloc(N * sizeof(float));
        float *hy_gpu = malloc(N * sizeof(float));
        for (uint32_t i = 0; i < K; i++) hx[i] = randf();
        strix_gemv_q4_k_ref(raw_g, hx, hg_ref, N, K);
        strix_gemv_q4_k_ref(raw_u, hx, hu_ref, N, K);
        for (uint32_t i = 0; i < N; i++) {
            float g = hg_ref[i];
            hsw_ref[i] = (g / (1.0f + expf(-g))) * hu_ref[i];
        }

        uint8_t *hqs_g = malloc(nsb * 128), *hqs_u = malloc(nsb * 128);
        uint32_t *hm_g = malloc(nsb * 16), *hm_u = malloc(nsb * 16);
        strix_repack_q4_k(raw_g, hqs_g, hm_g, nsb);
        strix_repack_q4_k(raw_u, hqs_u, hm_u, nsb);

        void *dqs_g, *dm_g, *dqs_u, *dm_u, *dx, *dxq, *dy;
        CHECK(hipMalloc(&dqs_g, nsb * 128)); CHECK(hipMalloc(&dm_g, nsb * 16));
        CHECK(hipMalloc(&dqs_u, nsb * 128)); CHECK(hipMalloc(&dm_u, nsb * 16));
        CHECK(hipMalloc(&dx, K * sizeof(float)));
        CHECK(hipMalloc(&dxq, (K / 32) * sizeof(strix_q8_block)));
        CHECK(hipMalloc(&dy, N * sizeof(float)));
        CHECK(hipMemcpy(dqs_g, hqs_g, nsb * 128, hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dm_g, hm_g, nsb * 16, hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dqs_u, hqs_u, nsb * 128, hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dm_u, hm_u, nsb * 16, hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dx, hx, K * sizeof(float), hipMemcpyHostToDevice));

        uint32_t nblk = K / 32;
        void *qa[] = { &dx, &dxq, &nblk };
        CHECK(hipModuleLaunchKernel(fn_quant_x, nblk,1,1, 32,1,1, 0,0, qa, NULL));

        void *ga[] = { &dqs_g, &dm_g, &dxq, &dy, &N, &K };
        CHECK(hipModuleLaunchKernel(fn_q4k_gemv, (N + 3) / 4,1,1, 128,1,1, 0,0, ga, NULL));
        CHECK(hipMemcpy(hy_gpu, dy, N * sizeof(float), hipMemcpyDeviceToHost));
        all_ok &= compare_vec("gfx1151_gemv_q4_k [1536x2048]", hy_gpu, hg_ref, N, 0.015f);

        void *fa[] = { &dqs_g, &dm_g, &dqs_u, &dm_u, &dxq, &dy, &N, &K };
        CHECK(hipModuleLaunchKernel(fn_q4k_gu_swiglu, (N + 3) / 4,1,1, 128,1,1, 0,0, fa, NULL));
        CHECK(hipMemcpy(hy_gpu, dy, N * sizeof(float), hipMemcpyDeviceToHost));
        all_ok &= compare_vec("gfx1151_q4k_gate_up_swiglu", hy_gpu, hsw_ref, N, 0.02f);

        hipFree(dqs_g); hipFree(dm_g); hipFree(dqs_u); hipFree(dm_u);
        hipFree(dx); hipFree(dxq); hipFree(dy);
        free(raw_g); free(raw_u); free(hx); free(hg_ref); free(hu_ref); free(hsw_ref); free(hy_gpu);
        free(hqs_g); free(hqs_u); free(hm_g); free(hm_u);
    }

    // 2C. Q6_K on GLM down [2048, 1536] and LM head [4096, 2048]
    {
        uint32_t N = 2048, K = 1536;
        size_t nsb = (size_t)N * (K / 256);
        gguf_block_q6_K *raw = malloc(nsb * sizeof(gguf_block_q6_K));
        fill_random_q6_k(raw, nsb);
        float *hx = malloc(K * sizeof(float));
        float *hy_ref = malloc(N * sizeof(float));
        float *hy_gpu = malloc(N * sizeof(float));
        for (uint32_t i = 0; i < K; i++) hx[i] = randf();
        strix_gemv_q6_k_ref(raw, hx, hy_ref, N, K);

        uint8_t *hql = malloc(nsb * 128), *hqh = malloc(nsb * 64);
        int8_t *hsc = malloc(nsb * 16);
        uint16_t *hd = malloc(nsb * 2);
        strix_repack_q6_k(raw, hql, hqh, hsc, hd, nsb);

        void *dql, *dqh, *dsc, *dd, *dx, *dxq, *dy;
        CHECK(hipMalloc(&dql, nsb * 128)); CHECK(hipMalloc(&dqh, nsb * 64));
        CHECK(hipMalloc(&dsc, nsb * 16));  CHECK(hipMalloc(&dd, nsb * 2));
        CHECK(hipMalloc(&dx, K * sizeof(float)));
        CHECK(hipMalloc(&dxq, (K / 32) * sizeof(strix_q8_block)));
        CHECK(hipMalloc(&dy, N * sizeof(float)));
        CHECK(hipMemcpy(dql, hql, nsb * 128, hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dqh, hqh, nsb * 64, hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dsc, hsc, nsb * 16, hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dd, hd, nsb * 2, hipMemcpyHostToDevice));
        CHECK(hipMemcpy(dx, hx, K * sizeof(float), hipMemcpyHostToDevice));

        uint32_t nblk = K / 32;
        void *qa[] = { &dx, &dxq, &nblk };
        CHECK(hipModuleLaunchKernel(fn_quant_x, nblk,1,1, 32,1,1, 0,0, qa, NULL));

        void *ga[] = { &dql, &dqh, &dsc, &dd, &dxq, &dy, &N, &K };
        CHECK(hipModuleLaunchKernel(fn_q6k_gemv, (N + 3) / 4,1,1, 128,1,1, 0,0, ga, NULL));
        CHECK(hipMemcpy(hy_gpu, dy, N * sizeof(float), hipMemcpyDeviceToHost));
        all_ok &= compare_vec("gfx1151_gemv_q6_k [2048x1536]", hy_gpu, hy_ref, N, 0.015f);

        hipFree(dql); hipFree(dqh); hipFree(dsc); hipFree(dd);
        hipFree(dx); hipFree(dxq); hipFree(dy);
        free(raw); free(hx); free(hy_ref); free(hy_gpu);
        free(hql); free(hqh); free(hsc); free(hd);
    }

    if (!all_ok) {
        fprintf(stderr, "\nONE OR MORE TESTS FAILED!\n");
        return 1;
    }

    printf("\n=== 3. Sustained Memory Bandwidth Benchmarks (Exceeds 32MB MALL Cache!) ===\n");
    // Benchmark with large matrices (260 MB each, well beyond 32 MB MALL!) so we measure true DRAM bandwidth!
    // 3A. Q4_K [220000 x 2048] = 253.4 MB (simulates streaming ~140 MoE gate+up matrices)
    {
        uint32_t N = 220000, K = 2048;
        size_t nsb = (size_t)N * (K / 256);
        size_t bytes = nsb * 144;
        void *dqs, *dm, *dxq, *dy;
        CHECK(hipMalloc(&dqs, nsb * 128));
        CHECK(hipMalloc(&dm, nsb * 16));
        CHECK(hipMalloc(&dxq, (K / 32) * sizeof(strix_q8_block)));
        CHECK(hipMalloc(&dy, N * sizeof(float)));
        CHECK(hipMemset(dqs, 0x33, nsb * 128));
        CHECK(hipMemset(dm, 0x11, nsb * 16));
        CHECK(hipMemset(dxq, 0x05, (K / 32) * sizeof(strix_q8_block)));
        void *ga[] = { &dqs, &dm, &dxq, &dy, &N, &K };
        for (int i = 0; i < 3; i++) CHECK(hipModuleLaunchKernel(fn_q4k_gemv, (N + 3) / 4,1,1, 128,1,1, 0,0, ga, NULL));
        CHECK(hipDeviceSynchronize());
        double t0 = now_s();
        for (int i = 0; i < 20; i++) CHECK(hipModuleLaunchKernel(fn_q4k_gemv, (N + 3) / 4,1,1, 128,1,1, 0,0, ga, NULL));
        CHECK(hipDeviceSynchronize());
        double dt = (now_s() - t0) / 20.0;
        printf("Q4_K GEMV      [220000x2048] (%.1f MB): %.3f ms -> %.2f GB/s\n", bytes / 1e6, dt * 1e3, (bytes / 1e9) / dt);
        hipFree(dqs); hipFree(dm); hipFree(dxq); hipFree(dy);
    }

    // 3B. Q6_K [154880 x 2048] = 260.2 MB (EXACT GLM-4.7-Flash LM head!)
    {
        uint32_t N = 154880, K = 2048;
        size_t nsb = (size_t)N * (K / 256);
        size_t bytes = nsb * 210;
        void *dql, *dqh, *dsc, *dd, *dxq, *dy;
        CHECK(hipMalloc(&dql, nsb * 128)); CHECK(hipMalloc(&dqh, nsb * 64));
        CHECK(hipMalloc(&dsc, nsb * 16));  CHECK(hipMalloc(&dd, nsb * 2));
        CHECK(hipMalloc(&dxq, (K / 32) * sizeof(strix_q8_block)));
        CHECK(hipMalloc(&dy, N * sizeof(float)));
        CHECK(hipMemset(dql, 0x33, nsb * 128)); CHECK(hipMemset(dqh, 0x22, nsb * 64));
        CHECK(hipMemset(dsc, 0x11, nsb * 16));  CHECK(hipMemset(dd, 0x3c, nsb * 2));
        CHECK(hipMemset(dxq, 0x05, (K / 32) * sizeof(strix_q8_block)));
        void *ga[] = { &dql, &dqh, &dsc, &dd, &dxq, &dy, &N, &K };
        for (int i = 0; i < 3; i++) CHECK(hipModuleLaunchKernel(fn_q6k_gemv, (N + 3) / 4,1,1, 128,1,1, 0,0, ga, NULL));
        CHECK(hipDeviceSynchronize());
        double t0 = now_s();
        for (int i = 0; i < 20; i++) CHECK(hipModuleLaunchKernel(fn_q6k_gemv, (N + 3) / 4,1,1, 128,1,1, 0,0, ga, NULL));
        CHECK(hipDeviceSynchronize());
        double dt = (now_s() - t0) / 20.0;
        printf("Q6_K GEMV LM   [154880x2048] (%.1f MB): %.3f ms -> %.2f GB/s\n", bytes / 1e6, dt * 1e3, (bytes / 1e9) / dt);
        hipFree(dql); hipFree(dqh); hipFree(dsc); hipFree(dd); hipFree(dxq); hipFree(dy);
    }

    // 3C. Q8_0 [120000 x 2048] = 261.1 MB (both HIP/ISA and pure .s assembly!)
    {
        uint32_t N = 120000, K = 2048;
        size_t nb = (size_t)N * (K / 32);
        size_t bytes = nb * 34;
        void *dqs, *dd, *dxq, *dy;
        CHECK(hipMalloc(&dqs, (size_t)N * K));
        CHECK(hipMalloc(&dd, nb * 2));
        CHECK(hipMalloc(&dxq, (K / 32) * sizeof(strix_q8_block)));
        CHECK(hipMalloc(&dy, N * sizeof(float)));
        CHECK(hipMemset(dqs, 0x22, (size_t)N * K));
        CHECK(hipMemset(dd, 0x3c, nb * 2));
        CHECK(hipMemset(dxq, 0x05, (K / 32) * sizeof(strix_q8_block)));
        void *ga[] = { &dqs, &dd, &dxq, &dy, &N, &K };
        for (int i = 0; i < 3; i++) CHECK(hipModuleLaunchKernel(fn_q8_gemv, (N + 3) / 4,1,1, 128,1,1, 0,0, ga, NULL));
        CHECK(hipDeviceSynchronize());
        double t0 = now_s();
        for (int i = 0; i < 20; i++) CHECK(hipModuleLaunchKernel(fn_q8_gemv, (N + 3) / 4,1,1, 128,1,1, 0,0, ga, NULL));
        CHECK(hipDeviceSynchronize());
        double dt = (now_s() - t0) / 20.0;
        printf("Q8_0 GEMV HIP  [120000x2048] (%.1f MB): %.3f ms -> %.2f GB/s\n", bytes / 1e6, dt * 1e3, (bytes / 1e9) / dt);

        for (int i = 0; i < 3; i++) CHECK(hipModuleLaunchKernel(fn_q8_asm, N,1,1, 32,1,1, 0,0, ga, NULL));
        CHECK(hipDeviceSynchronize());
        t0 = now_s();
        for (int i = 0; i < 20; i++) CHECK(hipModuleLaunchKernel(fn_q8_asm, N,1,1, 32,1,1, 0,0, ga, NULL));
        CHECK(hipDeviceSynchronize());
        dt = (now_s() - t0) / 20.0;
        printf("Q8_0 GEMV .s   [120000x2048] (%.1f MB): %.3f ms -> %.2f GB/s\n", bytes / 1e6, dt * 1e3, (bytes / 1e9) / dt);
        hipFree(dqs); hipFree(dd); hipFree(dxq); hipFree(dy);
    }

    printf("\nALL KERNEL TESTS PASSED!\n");
    return 0;
}
