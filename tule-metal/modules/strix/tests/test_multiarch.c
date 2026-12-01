#define __HIP_PLATFORM_AMD__ 1
#define _GNU_SOURCE
#include <fcntl.h>
#include <hip/hip_runtime_api.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "strix_massive.h"
#include "strix_quant.h"
#include "strix_safetensors.h"

#define CHECK(x) do { \
    hipError_t _e = (x); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", _e, hipGetErrorString(_e), __FILE__, __LINE__); \
        return 1; \
    } \
} while (0)

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static uint32_t xorshift32(void) {
    uint64_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    g_rng = x;
    return (uint32_t)(x >> 32);
}
static float rand_signed(void) {
    return ((float)(xorshift32() & 0xFFFFu) / 32768.0f) - 1.0f;
}

static uint64_t mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int load_hsaco_with_fallback(hipModule_t *mod) {
    const char *candidates[] = {
        "./build/strix_gqa_moe.hsaco",
        "/tmp/strix-crew-4/build/strix_gqa_moe.hsaco",
    };
    for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
        struct stat sb;
        if (stat(candidates[i], &sb) == 0 && S_ISREG(sb.st_mode)) {
            if (hipModuleLoad(mod, candidates[i]) == hipSuccess) {
                printf("[strix-test] Loaded kernel module: %s\n", candidates[i]);
                return 0;
            }
        }
    }
    fprintf(stderr, "Failed to load ./build/strix_gqa_moe.hsaco (or fallback /tmp/strix-crew-4/build/strix_gqa_moe.hsaco)\n");
    return -1;
}

static int check_accuracy(const char *label, const float *got, const float *ref, uint32_t n, float max_rel_l2, float max_abs_tol) {
    double diff2 = 0.0, ref2 = 0.0;
    float max_abs = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        if (!isfinite(got[i])) {
            printf("[FAIL] %-46s non-finite at %u (%f)\n", label, i, got[i]);
            return 0;
        }
        double d = (double)got[i] - (double)ref[i];
        diff2 += d * d;
        ref2  += (double)ref[i] * (double)ref[i];
        float ad = fabsf((float)d);
        if (ad > max_abs) max_abs = ad;
    }
    double rel_l2 = sqrt(diff2 / (ref2 + 1e-30));
    int pass = (rel_l2 <= (double)max_rel_l2) && (max_abs_tol <= 0.0f || max_abs <= max_abs_tol);
    printf("[%s] %-46s rel_l2=%.6f max_abs=%.6f\n", pass ? "PASS" : "FAIL", label, rel_l2, max_abs);
    return pass;
}

static int write_full_file(const char *path, const void *buf, size_t nbytes) {
    int fd = open(path, O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (fd < 0) return -1;
    const uint8_t *p = (const uint8_t *)buf;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t w = write(fd, p + done, nbytes - done);
        if (w <= 0) { close(fd); return -1; }
        done += (size_t)w;
    }
    return fd;
}

// ============================================================================
// Test 1: Direct ROCm gfx1151 UMA hipHostMallocMapped -> hipHostFree(dev_ptr)
// ============================================================================
static int test_hip_host_mapped_free(hipModule_t mod) {
    hipFunction_t fn_gemv;
    if (hipModuleGetFunction(&fn_gemv, mod, "strix_universal_gemv") != hipSuccess) return 0;

    const uint32_t N = 32, K = 128;
    size_t w_bytes = (size_t)N * K * sizeof(float);
    void *h_ptr = NULL, *dev_ptr = NULL;
    if (hipHostMalloc(&h_ptr, w_bytes, hipHostMallocMapped) != hipSuccess || !h_ptr) {
        printf("[FAIL] hipHostMallocMapped allocation failed\n");
        return 0;
    }
    if (hipHostGetDevicePointer(&dev_ptr, h_ptr, 0) != hipSuccess || !dev_ptr) {
        hipHostFree(h_ptr);
        printf("[FAIL] hipHostGetDevicePointer failed\n");
        return 0;
    }

    float *hw = (float *)h_ptr;
    float hx[128], hy_ref[32], hy_gpu[32];
    for (uint32_t c = 0; c < K; c++) hx[c] = sinf((float)c * 0.11f);
    for (uint32_t r = 0; r < N; r++) {
        double acc = 0.0;
        for (uint32_t c = 0; c < K; c++) {
            float v = cosf((float)(r * 3 + c) * 0.07f);
            hw[r * K + c] = v;
            acc += (double)v * (double)hx[c];
        }
        hy_ref[r] = (float)acc;
    }

    void *dx = NULL, *dy = NULL;
    if (hipMalloc(&dx, sizeof(hx)) != hipSuccess || hipMalloc(&dy, sizeof(hy_gpu)) != hipSuccess) return 0;
    (void)hipMemcpy(dx, hx, sizeof(hx), hipMemcpyHostToDevice);
    uint32_t dt = 0, acc0 = 0;
    void *args[] = { &dev_ptr, &dt, &dx, &dy, (void *)&N, (void *)&K, &acc0 };
    if (hipModuleLaunchKernel(fn_gemv, N / 2, 1, 1, 64, 1, 1, 0, 0, args, NULL) != hipSuccess) return 0;
    (void)hipMemcpy(hy_gpu, dy, sizeof(hy_gpu), hipMemcpyDeviceToHost);
    hipFree(dx);
    hipFree(dy);

    // Explicitly verify hipHostFree(dev_ptr) succeeds directly on gfx1151 UMA!
    hipError_t free_rc = hipHostFree(dev_ptr);
    float max_err = 0.0f;
    for (uint32_t r = 0; r < N; r++) max_err = fmaxf(max_err, fabsf(hy_gpu[r] - hy_ref[r]));
    int ok = (free_rc == hipSuccess) && (max_err < 1e-5f);
    printf("[%s] %-46s same_ptr=%d free_rc=%d max_err=%.6g\n",
           ok ? "PASS" : "FAIL",
           "hipHostMallocMapped -> GPU -> hipHostFree(dev)",
           (h_ptr == dev_ptr), (int)free_rc, max_err);
    return ok;
}

// ============================================================================
// Test 2: Multi-Chunk (> 32 MiB) strix_massive_upload_repacked (VRAM + Host Spill)
// ============================================================================
static int run_one_repacked_case(
    hipFunction_t fn_fast_gemv,
    const char *tag,
    uint32_t dtype,
    uint32_t N,
    uint32_t K,
    const void *raw_w,
    size_t raw_bytes,
    const float *hx,
    const float *hy_ref,
    const void *dx,
    const void *dxq,
    void *dy,
    float rel_tol,
    float abs_tol)
{
    const char *tmp_path = "/tmp/strix_crew4_repack_stream.bin";
    // Prepend a non-page-aligned 384-byte header offset to test unaligned file_offset + page-cache eviction!
    const uint64_t file_off = 384;
    int fd = open(tmp_path, O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (fd < 0) return 0;
    uint8_t pad[384] = {0};
    if (write(fd, pad, sizeof(pad)) != (ssize_t)sizeof(pad)) { close(fd); unlink(tmp_path); return 0; }
    const uint8_t *src = (const uint8_t *)raw_w;
    size_t wr = 0;
    while (wr < raw_bytes) {
        ssize_t n = write(fd, src + wr, raw_bytes - wr);
        if (n <= 0) { close(fd); unlink(tmp_path); return 0; }
        wr += (size_t)n;
    }

    float *hy_vram = (float *)malloc(N * sizeof(float));
    float *hy_host = (float *)malloc(N * sizeof(float));
    int ok = 1;

    // 2A. VRAM Tier (84 GiB cap -> resident in fast VRAM, repacked = 1, in_host = 0)
    {
        strix_massive_ctx mc;
        strix_massive_init(&mc, 1, 84.0, 12.0);
        void *p0 = NULL, *p1 = NULL, *p2 = NULL, *p3 = NULL;
        uint32_t repacked = 0;
        int in_host = -1;
        int rc = strix_massive_upload_repacked(&mc, fd, file_off, dtype, N, K, 1,
                                               &p0, &p1, &p2, &p3, &repacked, &in_host);
        int meta_ok = (rc == 0 && repacked == 1 && in_host == 0 &&
                       mc.vram_alloc_bytes == raw_bytes && mc.host_alloc_bytes == 0 &&
                       p0 != NULL && p1 != NULL && (dtype != 14 || (p2 != NULL && p3 != NULL)));
        if (meta_ok) {
            uint32_t acc0 = 0;
            void *args[] = { &p0, &p1, &p2, &p3, &dtype, &repacked, (void *)&dxq, (void *)&dx, &dy, &N, &K, &acc0 };
            if (hipMemset(dy, 0, N * sizeof(float)) != hipSuccess ||
                hipModuleLaunchKernel(fn_fast_gemv, (N + 1) / 2, 1, 1, 64, 1, 1, 0, 0, args, NULL) != hipSuccess ||
                hipMemcpy(hy_vram, dy, N * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                meta_ok = 0;
            }
        }
        strix_massive_free_planes(p0, p1, p2, p3, in_host);
        char lbl[96];
        snprintf(lbl, sizeof(lbl), "%s VRAM (%.1f MiB, 2-chunk)", tag, raw_bytes / (1024.0 * 1024.0));
        ok &= meta_ok && check_accuracy(lbl, hy_vram, hy_ref, N, rel_tol, abs_tol);
    }

    // 2B. Host-Spill Tier (tiny 1 MiB VRAM cap -> spills to hipHostMallocMapped, repacked = 1, in_host = 1!)
    {
        strix_massive_ctx mc;
        strix_massive_init(&mc, 1, 0.001, 1.0);
        mc.vram_alloc_bytes = mc.vram_cap_bytes; // force immediate spill even if sysfs vram_used is tiny
        void *p0 = NULL, *p1 = NULL, *p2 = NULL, *p3 = NULL;
        uint32_t repacked = 0;
        int in_host = -1;
        int rc = strix_massive_upload_repacked(&mc, fd, file_off, dtype, N, K, 1,
                                               &p0, &p1, &p2, &p3, &repacked, &in_host);
        int meta_ok = (rc == 0 && repacked == 1 && in_host == 1 &&
                       mc.host_alloc_bytes == raw_bytes && mc.spilled_tensors == 1 &&
                       p0 != NULL && p1 != NULL && (dtype != 14 || (p2 != NULL && p3 != NULL)));
        if (meta_ok) {
            uint32_t acc0 = 0;
            void *args[] = { &p0, &p1, &p2, &p3, &dtype, &repacked, (void *)&dxq, (void *)&dx, &dy, &N, &K, &acc0 };
            if (hipMemset(dy, 0, N * sizeof(float)) != hipSuccess ||
                hipModuleLaunchKernel(fn_fast_gemv, (N + 1) / 2, 1, 1, 64, 1, 1, 0, 0, args, NULL) != hipSuccess ||
                hipMemcpy(hy_host, dy, N * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
                meta_ok = 0;
            }
        }
        strix_massive_free_planes(p0, p1, p2, p3, in_host);
        int bit_exact_tiers = meta_ok && (memcmp(hy_vram, hy_host, N * sizeof(float)) == 0);
        char lbl[96];
        snprintf(lbl, sizeof(lbl), "%s Host-Spill (%.1f MiB, exact=%d)", tag, raw_bytes / (1024.0 * 1024.0), bit_exact_tiers);
        ok &= meta_ok && bit_exact_tiers && check_accuracy(lbl, hy_host, hy_ref, N, rel_tol, abs_tol);
    }

    (void)hx;
    free(hy_vram);
    free(hy_host);
    close(fd);
    unlink(tmp_path);
    return ok;
}

static int test_massive_repacked_upload(hipModule_t mod) {
    hipFunction_t fn_fast_gemv;
    if (hipModuleGetFunction(&fn_fast_gemv, mod, "strix_fast_umat_gemv") != hipSuccess) return 0;

    int ok = 1;
    const uint32_t max_K = 32768, N = 2048;
    float *hx = (float *)malloc(max_K * sizeof(float));
    float *hy_ref = (float *)malloc(N * sizeof(float));
    strix_q8_block *hxq = (strix_q8_block *)aligned_alloc(64, (max_K / 32) * sizeof(strix_q8_block));
    for (uint32_t i = 0; i < max_K; i++) hx[i] = rand_signed();
    strix_quantize_x_q8_ref(hx, hxq, max_K);

    void *dx = NULL, *dxq = NULL, *dy = NULL;
    if (hipMalloc(&dx, max_K * sizeof(float)) != hipSuccess ||
        hipMalloc(&dxq, (max_K / 32) * sizeof(strix_q8_block)) != hipSuccess ||
        hipMalloc(&dy, N * sizeof(float)) != hipSuccess) return 0;
    (void)hipMemcpy(dx, hx, max_K * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(dxq, hxq, (max_K / 32) * sizeof(strix_q8_block), hipMemcpyHostToDevice);

    // 1. Q8_0 [2048 x 16384] = 1,048,576 blocks = 35.65 MiB (> 32 MiB -> 2 streaming chunks!)
    {
        uint32_t K = 16384;
        size_t nb = (size_t)N * (K / 32);
        gguf_block_q8_0 *raw = (gguf_block_q8_0 *)malloc(nb * sizeof(gguf_block_q8_0));
        for (size_t i = 0; i < nb; i++) {
            raw[i].d = strix_fp32_to_fp16(0.004f + 0.012f * (float)(i % 11) / 11.0f);
            for (int j = 0; j < 32; j++) raw[i].qs[j] = (int8_t)((int)((i * 13 + (size_t)j * 7) % 251) - 125);
        }
        strix_gemv_q8_0_ref(raw, hx, hy_ref, N, K);
        ok &= run_one_repacked_case(fn_fast_gemv, "Massive Repack Q8_0", 8, N, K,
                                    raw, nb * sizeof(gguf_block_q8_0), hx, hy_ref, dx, dxq, dy, 0.015f, 0.0f);
        free(raw);
    }

    // 2. Q4_K [2048 x 32768] = 262,144 superblocks = 37.75 MiB (> 32 MiB -> 2 streaming chunks!)
    {
        uint32_t K = 32768;
        size_t nsb = (size_t)N * (K / 256);
        gguf_block_q4_K *raw = (gguf_block_q4_K *)malloc(nsb * sizeof(gguf_block_q4_K));
        for (size_t i = 0; i < nsb; i++) {
            raw[i].d    = strix_fp32_to_fp16(0.003f + 0.01f * (float)(i % 13) / 13.0f);
            raw[i].dmin = strix_fp32_to_fp16(0.002f + 0.006f * (float)(i % 7) / 7.0f);
            for (int j = 0; j < 12; j++)  raw[i].scales[j] = (uint8_t)((i * 5 + (size_t)j * 19) & 0xFFu);
            for (int j = 0; j < 128; j++) raw[i].qs[j]     = (uint8_t)((i * 17 + (size_t)j * 31) & 0xFFu);
        }
        strix_gemv_q4_k_ref(raw, hx, hy_ref, N, K);
        ok &= run_one_repacked_case(fn_fast_gemv, "Massive Repack Q4_K", 12, N, K,
                                    raw, nsb * sizeof(gguf_block_q4_K), hx, hy_ref, dx, dxq, dy, 0.015f, 0.0f);
        free(raw);
    }

    // 3. Q6_K [2048 x 24576] = 196,608 superblocks = 41.29 MiB (> 32 MiB -> 2 streaming chunks!)
    {
        uint32_t K = 24576;
        size_t nsb = (size_t)N * (K / 256);
        gguf_block_q6_K *raw = (gguf_block_q6_K *)malloc(nsb * sizeof(gguf_block_q6_K));
        for (size_t i = 0; i < nsb; i++) {
            raw[i].d = strix_fp32_to_fp16(0.003f + 0.009f * (float)(i % 9) / 9.0f);
            for (int j = 0; j < 128; j++) raw[i].ql[j]     = (uint8_t)((i * 23 + (size_t)j * 11) & 0xFFu);
            for (int j = 0; j < 64; j++)  raw[i].qh[j]     = (uint8_t)((i * 29 + (size_t)j * 13) & 0xFFu);
            for (int j = 0; j < 16; j++)  raw[i].scales[j] = (int8_t)((int)((i * 7 + (size_t)j * 17) % 121) - 60);
        }
        strix_gemv_q6_k_ref(raw, hx, hy_ref, N, K);
        ok &= run_one_repacked_case(fn_fast_gemv, "Massive Repack Q6_K", 14, N, K,
                                    raw, nsb * sizeof(gguf_block_q6_K), hx, hy_ref, dx, dxq, dy, 0.015f, 0.0f);
        free(raw);
    }

    // 4. Leak-free round-trip & Host-cap guardrail check
    {
        const char *lp = "/tmp/strix_crew4_leak_rt.bin";
        gguf_block_q6_K tiny[16];
        memset(tiny, 0x2A, sizeof(tiny));
        int lfd = write_full_file(lp, tiny, sizeof(tiny));
        int rt_ok = (lfd >= 0);
        for (int it = 0; it < 16 && rt_ok; it++) {
            strix_massive_ctx mc;
            strix_massive_init(&mc, 1, (it & 1) ? 0.001 : 84.0, 0.5);
            if (it & 1) mc.vram_alloc_bytes = mc.vram_cap_bytes;
            void *p0 = NULL, *p1 = NULL, *p2 = NULL, *p3 = NULL;
            uint32_t rep = 0; int ih = 0;
            if (strix_massive_upload_repacked(&mc, lfd, 0, 14, 16, 256, 1, &p0, &p1, &p2, &p3, &rep, &ih) != 0) rt_ok = 0;
            if (rep != 1 || ih != (it & 1)) rt_ok = 0;
            strix_massive_free_planes(p0, p1, p2, p3, ih);
        }
        // Verify host cap refusal when both VRAM and host caps are exhausted
        strix_massive_ctx mc_cap;
        strix_massive_init(&mc_cap, 1, 0.001, 0.001);
        mc_cap.vram_alloc_bytes = mc_cap.vram_cap_bytes;
        mc_cap.host_alloc_bytes = mc_cap.host_cap_bytes;
        void *p0 = NULL, *p1 = NULL, *p2 = NULL, *p3 = NULL;
        uint32_t rep = 0; int ih = 0;
        int saved_err = dup(STDERR_FILENO);
        int dn = open("/dev/null", O_WRONLY);
        if (dn >= 0) { dup2(dn, STDERR_FILENO); close(dn); }
        int cap_refused = (strix_massive_upload_repacked(&mc_cap, lfd, 0, 14, 16, 256, 1, &p0, &p1, &p2, &p3, &rep, &ih) != 0 && p0 == NULL);
        if (saved_err >= 0) { dup2(saved_err, STDERR_FILENO); close(saved_err); }
        if (lfd >= 0) close(lfd);
        unlink(lp);
        rt_ok &= cap_refused;
        printf("[%s] %-46s iters=16 cap_guardrail=%d\n",
               rt_ok ? "PASS" : "FAIL", "strix_massive_free_planes + cap guardrail", cap_refused);
        ok &= rt_ok;
    }

    hipFree(dx);
    hipFree(dxq);
    hipFree(dy);
    free(hx);
    free(hy_ref);
    free(hxq);
    return ok;
}

// ============================================================================
// Test 3: Live Rate-Limited Runtime Thermal & VRAM Watchdog
// ============================================================================
static int test_watchdog_poll(void) {
    strix_massive_ctx mc;
    strix_massive_init(&mc, 1, 84.0, 12.0);

    int rc0 = strix_hw_watchdog_poll(&mc, 92.0f);
    uint64_t poll0 = mc.last_poll_ns;
    float temp0 = mc.last_temp_c;

    // Measure fast-path no-op latency across 2,000,000 calls inside 250ms window
    const int ITERS = 2000000;
    int acc_rc = 0;
    uint64_t t0 = mono_ns();
    for (int i = 0; i < ITERS; i++) {
        acc_rc |= strix_hw_watchdog_poll(&mc, 92.0f);
    }
    uint64_t t1 = mono_ns();
    double ns_per_call = (double)(t1 - t0) / (double)ITERS;
    int cached_unchanged = (mc.last_poll_ns == poll0);

    // Wait > 250 ms and verify sysfs is re-polled
    usleep(260000);
    int rc1 = strix_hw_watchdog_poll(&mc, 92.0f);
    int repolled = (mc.last_poll_ns > poll0);

    // Verify abort threshold triggers -1 cleanly when abort_c < ambient temp
    mc.last_poll_ns = 0;
    int saved_err = dup(STDERR_FILENO);
    int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) { dup2(devnull, STDERR_FILENO); close(devnull); }
    int rc_abort = strix_hw_watchdog_poll(&mc, 5.0f);
    if (saved_err >= 0) { dup2(saved_err, STDERR_FILENO); close(saved_err); }

    int ok = (rc0 == 0 && acc_rc == 0 && rc1 == 0 &&
              temp0 > 5.0f && temp0 < 92.0f &&
              ns_per_call < 15.0 && cached_unchanged && repolled && rc_abort == -1);
    printf("[%s] %-46s fast=%.2f ns (<15ns target) temp=%.1fC abort_rc=%d\n",
           ok ? "PASS" : "FAIL", "strix_hw_watchdog_poll rate-limit & thermal",
           ns_per_call, temp0, rc_abort);
    return ok;
}

// ============================================================================
// Test 4: Zero-Full-mmap Sharded Safetensors + HF->GGUF Mapper + BF16/F16 GEMV
// ============================================================================
static int test_safetensors_and_mapper(hipModule_t mod) {
    hipFunction_t fn_gemv;
    if (hipModuleGetFunction(&fn_gemv, mod, "strix_universal_gemv") != hipSuccess) return 0;

    int ok = 1;

    // 4A. Canonical HF -> GGUF Tensor Name Mapper
    static const struct { const char *hf; const char *gguf; } cases[] = {
        { "model.embed_tokens.weight",                           "token_embd.weight" },
        { "lm_head.weight",                                      "output.weight" },
        { "model.norm.weight",                                   "output_norm.weight" },
        { "model.layers.0.input_layernorm.weight",               "blk.0.attn_norm.weight" },
        { "model.layers.7.post_attention_layernorm.weight",      "blk.7.ffn_norm.weight" },
        { "model.layers.3.self_attn.q_proj.weight",              "blk.3.attn_q.weight" },
        { "model.layers.3.self_attn.k_proj.weight",              "blk.3.attn_k.weight" },
        { "model.layers.3.self_attn.v_proj.weight",              "blk.3.attn_v.weight" },
        { "model.layers.3.self_attn.o_proj.weight",              "blk.3.attn_output.weight" },
        { "model.layers.3.self_attn.q_norm.weight",              "blk.3.attn_q_norm.weight" },
        { "model.layers.3.self_attn.k_norm.weight",              "blk.3.attn_k_norm.weight" },
        { "model.layers.12.mlp.gate_proj.weight",                "blk.12.ffn_gate.weight" },
        { "model.layers.12.mlp.up_proj.weight",                  "blk.12.ffn_up.weight" },
        { "model.layers.12.mlp.down_proj.weight",                "blk.12.ffn_down.weight" },
        { "model.layers.12.mlp.gate.weight",                     "blk.12.ffn_gate_inp.weight" },
        { "model.layers.12.mlp.gate.e_score_correction_bias",    "blk.12.exp_probs_b.bias" },
        { "model.layers.12.mlp.experts.gate_up_proj.weight",     "blk.12.ffn_gate_up_exps.weight" },
        { "model.layers.12.mlp.experts.down_proj.weight",        "blk.12.ffn_down_exps.weight" },
        { "model.layers.12.mlp.shared_experts.down_proj.weight", "blk.12.ffn_down_shexp.weight" },
        { "model.layers.5.mlp.experts.42.gate_proj.weight",      "blk.5.ffn_gate.42.weight" },
        { "model.layers.1.self_attn.q_a_proj.weight",            "blk.1.attn_q_a.weight" },
        { "model.layers.1.self_attn.kv_a_proj_with_mqa.weight",  "blk.1.attn_kv_a_mqa.weight" },
        { "language_model.model.layers.2.pre_feedforward_layernorm_2.weight", "blk.2.pre_ffw_norm_2.weight" },
    };
    int map_ok = 1;
    char gbuf[160];
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        if (strix_hf_tensor_to_gguf(cases[i].hf, gbuf, sizeof(gbuf)) != 0 ||
            strcmp(gbuf, cases[i].gguf) != 0) {
            printf("[FAIL] Mapper mismatch for '%s': got '%s', expected '%s'\n",
                   cases[i].hf, gbuf, cases[i].gguf);
            map_ok = 0;
        }
    }
    if (strix_hf_tensor_to_gguf("not.a.valid.tensor", gbuf, sizeof(gbuf)) == 0) map_ok = 0;
    printf("[%s] %-46s verified=%zu mappings\n",
           map_ok ? "PASS" : "FAIL", "strix_hf_tensor_to_gguf canonical mapper",
           sizeof(cases) / sizeof(cases[0]));
    ok &= map_ok;

    // 4B. Zero-full-mmap 2-shard Safetensors + config.json + BF16 & F16 GPU GEMV
    const char *dir = "/tmp/strix_crew4_hf_sharded";
    mkdir(dir, 0755);

    const char *cfg_json =
        "{\n"
        "  \"model_type\": \"qwen3_moe\",\n"
        "  \"hidden_size\": 256,\n"
        "  \"num_hidden_layers\": 24,\n"
        "  \"num_attention_heads\": 8,\n"
        "  \"num_key_value_heads\": 2,\n"
        "  \"intermediate_size\": 1024,\n"
        "  \"vocab_size\": 151936,\n"
        "  \"rms_norm_eps\": 1e-6,\n"
        "  \"rope_theta\": 1000000.0,\n"
        "  \"tie_word_embeddings\": true,\n"
        "  \"num_experts\": 128,\n"
        "  \"num_experts_per_tok\": 8,\n"
        "  \"moe_intermediate_size\": 768,\n"
        "  \"sliding_window\": 4096,\n"
        "  \"max_position_embeddings\": 131072\n"
        "}\n";
    FILE *cf = fopen("/tmp/strix_crew4_hf_sharded/config.json", "wb");
    fwrite(cfg_json, 1, strlen(cfg_json), cf);
    fclose(cf);

    const uint32_t N = 64, K = 256;
    float hx[256], hy_bf16_ref[64], hy_f16_ref[64], hy_gpu[64];
    for (uint32_t i = 0; i < K; i++) hx[i] = sinf((float)i * 0.13f);

    uint16_t bf_w[64 * 256], f16_w[64 * 256];
    for (uint32_t r = 0; r < N; r++) {
        for (uint32_t c = 0; c < K; c++) {
            float f0 = cosf((float)(r * 7 + c) * 0.05f) * 0.25f;
            float f1 = sinf((float)(r * 5 + c) * 0.09f) * 0.30f;
            bf_w[r * K + c]  = strix_fp32_to_bf16(f0);
            f16_w[r * K + c] = strix_fp32_to_fp16(f1);
        }
    }
    strix_gemv_bf16_ref(bf_w, hx, hy_bf16_ref, N, K);
    strix_gemv_f16_ref(f16_w, hx, hy_f16_ref, N, K);

    const char *h1 = "{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[64,256],\"data_offsets\":[0,32768]}}   ";
    const char *h2 = "{\"model.layers.0.mlp.down_proj.weight\":{\"dtype\":\"F16\",\"shape\":[64,256],\"data_offsets\":[0,32768]}}      ";
    uint64_t hl1 = strlen(h1), hl2 = strlen(h2);

    FILE *s1 = fopen("/tmp/strix_crew4_hf_sharded/model-00001-of-00002.safetensors", "wb");
    fwrite(&hl1, 8, 1, s1); fwrite(h1, 1, hl1, s1); fwrite(bf_w, 1, sizeof(bf_w), s1);
    // Sparse-extend shard 1 past 64 MiB (uses 0 extra RAM blocks!) to verify >64 MiB mmap guardrail!
    if (ftruncate(fileno(s1), (off_t)(65ULL * 1024ULL * 1024ULL)) != 0) ok = 0;
    fclose(s1);

    FILE *s2 = fopen("/tmp/strix_crew4_hf_sharded/model-00002-of-00002.safetensors", "wb");
    fwrite(&hl2, 8, 1, s2); fwrite(h2, 1, hl2, s2); fwrite(f16_w, 1, sizeof(f16_w), s2);
    fclose(s2);

    const char *idx_json =
        "{\"weight_map\":{"
        "\"model.layers.0.self_attn.q_proj.weight\":\"model-00001-of-00002.safetensors\","
        "\"model.layers.0.mlp.down_proj.weight\":\"model-00002-of-00002.safetensors\""
        "}}";
    FILE *ixf = fopen("/tmp/strix_crew4_hf_sharded/model.safetensors.index.json", "wb");
    fwrite(idx_json, 1, strlen(idx_json), ixf);
    fclose(ixf);

    strix_safetensors_dir st;
    int rc = strix_safetensors_open(&st, dir);
    int zero_mmap_ok = (rc == 0 && st.n_shards == 2 &&
                        st.shards[0].mmap_base == NULL &&
                        st.shards[1].mmap_base == NULL);
    int cfg_ok = (rc == 0 &&
                  strcmp(st.model_type, "qwen3_moe") == 0 &&
                  st.tie_word_embeddings == 1 &&
                  st.num_experts == 128 &&
                  st.num_experts_per_tok == 8 &&
                  st.moe_intermediate_size == 768 &&
                  st.sliding_window == 4096 &&
                  st.max_position_embeddings == 131072);

    const strix_st_tensor *t_bf16 = strix_safetensors_find(&st, "model.layers.0.self_attn.q_proj.weight");
    const strix_st_tensor *t_f16  = strix_safetensors_find(&st, "blk.0.ffn_down.weight"); // lookup via canonical GGUF name!

    // Verify >64 MiB shard refuses full mmap via strix_safetensors_ptr(), while <=64 MiB shard lazy-maps cleanly
    int saved_err = dup(STDERR_FILENO);
    int dn = open("/dev/null", O_WRONLY);
    if (dn >= 0) { dup2(dn, STDERR_FILENO); close(dn); }
    const void *large_ptr = strix_safetensors_ptr(&st, t_bf16);
    if (saved_err >= 0) { dup2(saved_err, STDERR_FILENO); close(saved_err); }
    const void *small_ptr = strix_safetensors_ptr(&st, t_f16);
    int ptr_guard_ok = (large_ptr == NULL && st.shards[0].mmap_base == NULL && small_ptr != NULL);

    void *dx = NULL, *dy = NULL;
    CHECK(hipMalloc(&dx, sizeof(hx)));
    CHECK(hipMalloc(&dy, sizeof(hy_gpu)));
    CHECK(hipMemcpy(dx, hx, sizeof(hx), hipMemcpyHostToDevice));

    strix_massive_ctx mc;
    strix_massive_init(&mc, 1, 84.0, 12.0);
    void *d_bf16 = NULL, *d_f16 = NULL;
    int ih_bf16 = 0, ih_f16 = 0;
    int up_ok = (t_bf16 && t_f16 &&
                 strix_safetensors_upload_tensor(&st, t_bf16, &mc, 0, &d_bf16, &ih_bf16) == 0 &&
                 strix_safetensors_upload_tensor(&st, t_f16,  &mc, 1, &d_f16,  &ih_f16)  == 0);

    printf("[%s] %-46s zero_mmap=%d cfg=%d >64M_guard=%d\n",
           (zero_mmap_ok && cfg_ok && ptr_guard_ok && up_ok) ? "PASS" : "FAIL",
           "Sharded Safetensors zero-mmap + config.json",
           zero_mmap_ok, cfg_ok, ptr_guard_ok);
    ok &= (zero_mmap_ok && cfg_ok && ptr_guard_ok && up_ok);

    if (up_ok) {
        uint32_t dt_bf = t_bf16->dtype, dt_f16 = t_f16->dtype, acc0 = 0;
        void *a_bf[]  = { &d_bf16, &dt_bf,  &dx, &dy, (void *)&N, (void *)&K, &acc0 };
        void *a_f16[] = { &d_f16,  &dt_f16, &dx, &dy, (void *)&N, (void *)&K, &acc0 };

        CHECK(hipModuleLaunchKernel(fn_gemv, N / 2, 1, 1, 64, 1, 1, 0, 0, a_bf, NULL));
        CHECK(hipMemcpy(hy_gpu, dy, sizeof(hy_gpu), hipMemcpyDeviceToHost));
        ok &= check_accuracy("HF Sharded BF16 Streaming + GPU GEMV", hy_gpu, hy_bf16_ref, N, 1e-5f, 1e-4f);

        CHECK(hipModuleLaunchKernel(fn_gemv, N / 2, 1, 1, 64, 1, 1, 0, 0, a_f16, NULL));
        CHECK(hipMemcpy(hy_gpu, dy, sizeof(hy_gpu), hipMemcpyDeviceToHost));
        ok &= check_accuracy("HF Sharded F16  Streaming + GPU GEMV", hy_gpu, hy_f16_ref, N, 1e-5f, 1e-4f);
    }

    strix_massive_free_ptr(d_bf16, ih_bf16);
    strix_massive_free_ptr(d_f16, ih_f16);
    hipFree(dx);
    hipFree(dy);
    strix_safetensors_close(&st);

    unlink("/tmp/strix_crew4_hf_sharded/config.json");
    unlink("/tmp/strix_crew4_hf_sharded/model.safetensors.index.json");
    unlink("/tmp/strix_crew4_hf_sharded/model-00001-of-00002.safetensors");
    unlink("/tmp/strix_crew4_hf_sharded/model-00002-of-00002.safetensors");
    rmdir(dir);
    return ok;
}

// ============================================================================
// Test 5: All 7 Low-Bit Quants (MXFP4, Q5_1, Q5_K, Q2_K, Q3_K, Q4_0, IQ4_NL) vs FP64
// ============================================================================
static int test_lowbit_quants_fp64(hipModule_t mod) {
    hipFunction_t fn_gemv, fn_fast_gemv;
    if (hipModuleGetFunction(&fn_gemv, mod, "strix_universal_gemv") != hipSuccess) return 0;
    if (hipModuleGetFunction(&fn_fast_gemv, mod, "strix_fast_umat_gemv") != hipSuccess) return 0;

    const uint32_t N = 128, K = 512;
    float hx[512], hy_gpu[128], hy_ref[128];
    strix_q8_block hxq[512 / 32];
    for (uint32_t i = 0; i < K; i++) hx[i] = sinf((float)i * 0.13f) + 0.3f * cosf((float)i * 0.29f);
    strix_quantize_x_q8_ref(hx, hxq, K);

    void *dx = NULL, *dxq = NULL, *dy = NULL;
    CHECK(hipMalloc(&dx, sizeof(hx)));
    CHECK(hipMalloc(&dxq, sizeof(hxq)));
    CHECK(hipMalloc(&dy, sizeof(hy_gpu)));
    CHECK(hipMemcpy(dx, hx, sizeof(hx), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(dxq, hxq, sizeof(hxq), hipMemcpyHostToDevice));

    int ok = 1;
    uint32_t acc0 = 0;

    // 5A. MXFP4 (dtype=39, 17 B/block, tests both normal e >= 2 and subnormal e < 2!)
    {
        gguf_block_mxfp4 raw[128 * 16];
        for (size_t i = 0; i < 128 * 16; i++) {
            raw[i].e = (i % 19 == 0) ? (uint8_t)(i % 2) : (uint8_t)(125 + (i % 5));
            for (int j = 0; j < 16; j++) raw[i].qs[j] = (uint8_t)(xorshift32() & 0xFFu);
        }
        strix_gemv_mxfp4_ref(raw, hx, hy_ref, N, K);
        void *dw = NULL; CHECK(hipMalloc(&dw, sizeof(raw)));
        CHECK(hipMemcpy(dw, raw, sizeof(raw), hipMemcpyHostToDevice));
        uint32_t dt = STRIX_TYPE_MXFP4;
        void *a[] = { &dw, &dt, &dx, &dy, (void *)&N, (void *)&K, &acc0 };
        CHECK(hipModuleLaunchKernel(fn_gemv, N / 2, 1, 1, 64, 1, 1, 0, 0, a, NULL));
        CHECK(hipMemcpy(hy_gpu, dy, sizeof(hy_gpu), hipMemcpyDeviceToHost));
        ok &= check_accuracy("Low-Bit MXFP4  (dtype=39) vs FP64", hy_gpu, hy_ref, N, 1e-5f, 1e-3f);
        hipFree(dw);
    }

    // 5B. Q5_1 (dtype=7, 24 B/block: both raw universal_gemv AND fast v_dot4_i32_i8!)
    {
        gguf_block_q5_1 raw[128 * 16];
        for (size_t i = 0; i < 128 * 16; i++) {
            raw[i].d = strix_fp32_to_fp16(0.015f + 0.01f * (float)(i % 7) / 7.0f);
            raw[i].m = strix_fp32_to_fp16(-0.12f + 0.03f * (float)(i % 5) / 5.0f);
            for (int j = 0; j < 4; j++)  raw[i].qh[j] = (uint8_t)(xorshift32() & 0xFFu);
            for (int j = 0; j < 16; j++) raw[i].qs[j] = (uint8_t)(xorshift32() & 0xFFu);
        }
        strix_gemv_q5_1_ref(raw, hx, hy_ref, N, K);
        void *dw = NULL, *np = NULL; CHECK(hipMalloc(&dw, sizeof(raw)));
        CHECK(hipMemcpy(dw, raw, sizeof(raw), hipMemcpyHostToDevice));
        uint32_t dt = STRIX_TYPE_Q5_1, rep0 = 0;
        void *a1[] = { &dw, &dt, &dx, &dy, (void *)&N, (void *)&K, &acc0 };
        CHECK(hipModuleLaunchKernel(fn_gemv, N / 2, 1, 1, 64, 1, 1, 0, 0, a1, NULL));
        CHECK(hipMemcpy(hy_gpu, dy, sizeof(hy_gpu), hipMemcpyDeviceToHost));
        ok &= check_accuracy("Low-Bit Q5_1   (dtype=7, exact) vs FP64", hy_gpu, hy_ref, N, 1e-5f, 1e-3f);

        void *a2[] = { &dw, &np, &np, &np, &dt, &rep0, &dxq, &dx, &dy, (void *)&N, (void *)&K, &acc0 };
        CHECK(hipModuleLaunchKernel(fn_fast_gemv, N / 2, 1, 1, 64, 1, 1, 0, 0, a2, NULL));
        CHECK(hipMemcpy(hy_gpu, dy, sizeof(hy_gpu), hipMemcpyDeviceToHost));
        ok &= check_accuracy("Low-Bit Q5_1   (dtype=7, v_dot4) vs FP64", hy_gpu, hy_ref, N, 0.015f, 0.2f);
        hipFree(dw);
    }

    // 5C. Q5_K (dtype=13, 176 B/superblock)
    {
        gguf_block_q5_K raw[128 * 2];
        for (size_t i = 0; i < 128 * 2; i++) {
            raw[i].d    = strix_fp32_to_fp16(0.006f + 0.01f * (float)(i % 9) / 9.0f);
            raw[i].dmin = strix_fp32_to_fp16(0.004f + 0.007f * (float)(i % 5) / 5.0f);
            for (int j = 0; j < 12; j++)  raw[i].scales[j] = (uint8_t)(xorshift32() & 0xFFu);
            for (int j = 0; j < 32; j++)  raw[i].qh[j]     = (uint8_t)(xorshift32() & 0xFFu);
            for (int j = 0; j < 128; j++) raw[i].qs[j]     = (uint8_t)(xorshift32() & 0xFFu);
        }
        strix_gemv_q5_k_ref(raw, hx, hy_ref, N, K);
        void *dw = NULL; CHECK(hipMalloc(&dw, sizeof(raw)));
        CHECK(hipMemcpy(dw, raw, sizeof(raw), hipMemcpyHostToDevice));
        uint32_t dt = STRIX_TYPE_Q5_K;
        void *a[] = { &dw, &dt, &dx, &dy, (void *)&N, (void *)&K, &acc0 };
        CHECK(hipModuleLaunchKernel(fn_gemv, N / 2, 1, 1, 64, 1, 1, 0, 0, a, NULL));
        CHECK(hipMemcpy(hy_gpu, dy, sizeof(hy_gpu), hipMemcpyDeviceToHost));
        ok &= check_accuracy("Low-Bit Q5_K   (dtype=13) vs FP64", hy_gpu, hy_ref, N, 1e-5f, 1e-3f);
        hipFree(dw);
    }

    // 5D. Q2_K (dtype=10, 84 B/superblock)
    {
        gguf_block_q2_K raw[128 * 2];
        for (size_t i = 0; i < 128 * 2; i++) {
            raw[i].d    = strix_fp32_to_fp16(0.02f + 0.01f * (float)(i % 7) / 7.0f);
            raw[i].dmin = strix_fp32_to_fp16(0.01f + 0.005f * (float)(i % 5) / 5.0f);
            for (int j = 0; j < 16; j++) raw[i].scales[j] = (uint8_t)(xorshift32() & 0xFFu);
            for (int j = 0; j < 64; j++) raw[i].qs[j]     = (uint8_t)(xorshift32() & 0xFFu);
        }
        strix_gemv_q2_k_ref(raw, hx, hy_ref, N, K);
        void *dw = NULL; CHECK(hipMalloc(&dw, sizeof(raw)));
        CHECK(hipMemcpy(dw, raw, sizeof(raw), hipMemcpyHostToDevice));
        uint32_t dt = STRIX_TYPE_Q2_K;
        void *a[] = { &dw, &dt, &dx, &dy, (void *)&N, (void *)&K, &acc0 };
        CHECK(hipModuleLaunchKernel(fn_gemv, N / 2, 1, 1, 64, 1, 1, 0, 0, a, NULL));
        CHECK(hipMemcpy(hy_gpu, dy, sizeof(hy_gpu), hipMemcpyDeviceToHost));
        ok &= check_accuracy("Low-Bit Q2_K   (dtype=10) vs FP64", hy_gpu, hy_ref, N, 1e-5f, 1e-3f);
        hipFree(dw);
    }

    // 5E. Q3_K (dtype=11, 110 B/superblock)
    {
        gguf_block_q3_K raw[128 * 2];
        for (size_t i = 0; i < 128 * 2; i++) {
            raw[i].d = strix_fp32_to_fp16(0.012f + 0.008f * (float)(i % 11) / 11.0f);
            for (int j = 0; j < 32; j++) raw[i].hmask[j]  = (uint8_t)(xorshift32() & 0xFFu);
            for (int j = 0; j < 64; j++) raw[i].qs[j]     = (uint8_t)(xorshift32() & 0xFFu);
            for (int j = 0; j < 12; j++) raw[i].scales[j] = (uint8_t)(xorshift32() & 0xFFu);
        }
        strix_gemv_q3_k_ref(raw, hx, hy_ref, N, K);
        void *dw = NULL; CHECK(hipMalloc(&dw, sizeof(raw)));
        CHECK(hipMemcpy(dw, raw, sizeof(raw), hipMemcpyHostToDevice));
        uint32_t dt = STRIX_TYPE_Q3_K;
        void *a[] = { &dw, &dt, &dx, &dy, (void *)&N, (void *)&K, &acc0 };
        CHECK(hipModuleLaunchKernel(fn_gemv, N / 2, 1, 1, 64, 1, 1, 0, 0, a, NULL));
        CHECK(hipMemcpy(hy_gpu, dy, sizeof(hy_gpu), hipMemcpyDeviceToHost));
        ok &= check_accuracy("Low-Bit Q3_K   (dtype=11) vs FP64", hy_gpu, hy_ref, N, 1e-5f, 1e-3f);
        hipFree(dw);
    }

    // 5F. Q4_0 (dtype=2, 18 B/block)
    {
        gguf_block_q4_0 raw[128 * 16];
        for (size_t i = 0; i < 128 * 16; i++) {
            raw[i].d = strix_fp32_to_fp16(0.025f + 0.015f * (float)(i % 7) / 7.0f);
            for (int j = 0; j < 16; j++) raw[i].qs[j] = (uint8_t)(xorshift32() & 0xFFu);
        }
        strix_gemv_q4_0_ref(raw, hx, hy_ref, N, K);
        void *dw = NULL; CHECK(hipMalloc(&dw, sizeof(raw)));
        CHECK(hipMemcpy(dw, raw, sizeof(raw), hipMemcpyHostToDevice));
        uint32_t dt = STRIX_TYPE_Q4_0;
        void *a[] = { &dw, &dt, &dx, &dy, (void *)&N, (void *)&K, &acc0 };
        CHECK(hipModuleLaunchKernel(fn_gemv, N / 2, 1, 1, 64, 1, 1, 0, 0, a, NULL));
        CHECK(hipMemcpy(hy_gpu, dy, sizeof(hy_gpu), hipMemcpyDeviceToHost));
        ok &= check_accuracy("Low-Bit Q4_0   (dtype=2)  vs FP64", hy_gpu, hy_ref, N, 1e-5f, 1e-3f);
        hipFree(dw);
    }

    // 5G. IQ4_NL (dtype=20, 18 B/block non-linear codebook)
    {
        gguf_block_q4_0 raw[128 * 16];
        for (size_t i = 0; i < 128 * 16; i++) {
            raw[i].d = strix_fp32_to_fp16(0.0025f + 0.0015f * (float)(i % 9) / 9.0f);
            for (int j = 0; j < 16; j++) raw[i].qs[j] = (uint8_t)(xorshift32() & 0xFFu);
        }
        strix_gemv_iq4_nl_ref(raw, hx, hy_ref, N, K);
        void *dw = NULL; CHECK(hipMalloc(&dw, sizeof(raw)));
        CHECK(hipMemcpy(dw, raw, sizeof(raw), hipMemcpyHostToDevice));
        uint32_t dt = STRIX_TYPE_IQ4_NL;
        void *a[] = { &dw, &dt, &dx, &dy, (void *)&N, (void *)&K, &acc0 };
        CHECK(hipModuleLaunchKernel(fn_gemv, N / 2, 1, 1, 64, 1, 1, 0, 0, a, NULL));
        CHECK(hipMemcpy(hy_gpu, dy, sizeof(hy_gpu), hipMemcpyDeviceToHost));
        ok &= check_accuracy("Low-Bit IQ4_NL (dtype=20) vs FP64", hy_gpu, hy_ref, N, 1e-5f, 1e-3f);
        hipFree(dw);
    }

    hipFree(dx);
    hipFree(dxq);
    hipFree(dy);
    return ok ? 0 : 1;
}

// ============================================================================
// Test 6: CPUID-Guarded Host SIMD Wrappers & Portable Fallbacks
// ============================================================================
static int test_cpuid_host_simd(void) {
    int has_avx512 = strix_cpu_has_avx512();
    const size_t lengths[] = { 0, 7, 16, 31, 64, 1037, 2048 };
    float a[2048], b[2048], out_w[2048], out_p[2048], out_ref[2048];
    for (size_t i = 0; i < 2048; i++) {
        a[i] = rand_signed();
        b[i] = 0.5f + 0.4f * rand_signed();
    }

    int ok = 1;
    for (size_t li = 0; li < sizeof(lengths) / sizeof(lengths[0]); li++) {
        size_t n = lengths[li];
        double ref_dot = 0.0;
        for (size_t i = 0; i < n; i++) ref_dot += (double)a[i] * (double)b[i];
        float dw = strix_avx512_dot_f32(a, b, n);
        float dp = strix_dot_f32_portable(a, b, n);
        if (fabsf(dw - (float)ref_dot) > 1e-3f || fabsf(dp - (float)ref_dot) > 1e-3f) ok = 0;

        if (n > 0) {
            double ss = 0.0;
            for (size_t i = 0; i < n; i++) ss += (double)a[i] * (double)a[i];
            float inv = 1.0f / sqrtf((float)(ss / (double)n) + 1e-5f);
            for (size_t i = 0; i < n; i++) out_ref[i] = a[i] * inv * b[i];
            strix_avx512_rmsnorm_f32(a, b, out_w, n, 1e-5f);
            strix_rmsnorm_f32_portable(a, b, out_p, n, 1e-5f);
            for (size_t i = 0; i < n; i++) {
                if (fabsf(out_w[i] - out_ref[i]) > 1e-4f || fabsf(out_p[i] - out_ref[i]) > 1e-4f) ok = 0;
            }
        }
    }

    gguf_block_q8_0 raw[259];
    for (size_t i = 0; i < 259; i++) {
        raw[i].d = strix_fp32_to_fp16(0.01f * (float)(1 + (i % 9)));
        for (int j = 0; j < 32; j++) raw[i].qs[j] = (int8_t)((int)(xorshift32() % 251) - 125);
    }
    int8_t qs_w[259 * 32], qs_c[259 * 32];
    uint16_t d_w[259], d_c[259];
    strix_avx512_repack_q8_0(raw, qs_w, d_w, 259);
    strix_repack_q8_0(raw, qs_c, d_c, 259);
    if (memcmp(qs_w, qs_c, sizeof(qs_w)) != 0 || memcmp(d_w, d_c, sizeof(d_w)) != 0) ok = 0;

    printf("[%s] %-46s avx512f=%d asm_linked=%d\n",
           ok ? "PASS" : "FAIL", "CPUID-safe SIMD wrappers + C fallbacks",
           has_avx512, (strix_avx512_dot_f32_asm != NULL));
    return ok;
}

int main(void) {
    printf("=== Multi-Arch, Massive-Mode Repack, Watchdog & HF Safetensors Verification ===\n");
    strix_hw_telemetry hw;
    strix_hw_probe(&hw);
    strix_hw_print_banner(&hw);

    hipModule_t mod;
    if (load_hsaco_with_fallback(&mod) != 0) return 1;

    int all_ok = 1;
    all_ok &= test_hip_host_mapped_free(mod);
    all_ok &= test_massive_repacked_upload(mod);
    all_ok &= test_watchdog_poll();
    all_ok &= test_safetensors_and_mapper(mod);
    all_ok &= (test_lowbit_quants_fp64(mod) == 0);
    all_ok &= test_cpuid_host_simd();

    (void)hipModuleUnload(mod);
    if (all_ok) {
        printf("\nALL MULTI-ARCH, MASSIVE-MODE REPACK, WATCHDOG & SAFETENSORS TESTS PASSED!\n");
        return 0;
    }
    fprintf(stderr, "\nONE OR MORE MULTI-ARCH TESTS FAILED!\n");
    return 1;
}
