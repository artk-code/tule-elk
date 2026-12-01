#ifndef STRIX_MASSIVE_H
#define STRIX_MASSIVE_H

#define __HIP_PLATFORM_AMD__ 1
#include <hip/hip_runtime_api.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    size_t vram_total_bytes;
    size_t vram_used_bytes;
    size_t gtt_total_bytes;
    size_t host_avail_bytes;
    float  edge_temp_c;
    float  tctl_temp_c;
} strix_hw_telemetry;

typedef struct {
    int      enabled;           // --massive-mode
    size_t   vram_cap_bytes;    // default 84 GiB (near-max line; max 90-92 GiB at-line)
    size_t   host_cap_bytes;    // default 12 GiB pinned host-RAM spill cap (hard <= 12 GiB)
    size_t   vram_alloc_bytes;
    size_t   host_alloc_bytes;
    uint32_t spilled_tensors;
    uint64_t last_poll_ns;      // CLOCK_MONOTONIC cached timestamp for < 15 ns watchdog fast-path
    uint64_t last_warn_ns;      // rate-limit timestamp for >= 85.0C warning prints
    float    last_temp_c;       // max(edge_temp_c, tctl_temp_c) at last sysfs poll
    size_t   last_vram_used;    // sysfs vram_used_bytes at last poll
} strix_massive_ctx;

void strix_hw_probe(strix_hw_telemetry *t);
void strix_hw_print_banner(const strix_hw_telemetry *t);
int  strix_hw_check_thermal_safe(float abort_c);

// Rate-limited runtime thermal & VRAM watchdog:
// < 15 ns monotonic clock check unless >= 250 ms elapsed since mc->last_poll_ns.
// Prints [strix-metal THERMAL WARN] if >= 85.0C (rate-limited),
// [CRITICAL STRIX HALO TEMP >= 110.0C — PING USER] if >= 110.0C,
// and returns -1 if >= abort_c (92.0C default when abort_c <= 0.0f).
int  strix_hw_watchdog_poll(strix_massive_ctx *mc, float abort_c);

void strix_massive_init(strix_massive_ctx *mc, int enabled, double vram_cap_gib, double host_cap_gib);

// Tiered raw weight upload: streams in 32 MiB chunks via pread + POSIX_FADV_DONTNEED (< 64 MiB Linux page cache!)
// Places hot weights in VRAM up to vram_cap_bytes; if allow_host_spill && massive_mode, spills cold experts to 12 GiB pinned host RAM mapped into gfx1151 GPU VA!
int strix_massive_upload_raw(
    strix_massive_ctx *mc,
    int fd,
    uint64_t file_offset,
    size_t nbytes,
    int allow_host_spill,
    void **d_out_gpu_ptr,
    int *out_in_host);

// Chunked lossless SoA-repacked upload for --massive-mode (fixes the massive-mode repacking cliff!):
// Streams block-aligned ~32 MiB chunks via pread + POSIX_FADV_DONTNEED, repacks across up to 16 pthreads
// (Q8_0 -> p0..p1, Q4_K -> p0..p1, Q6_K -> p0..p3) into VRAM or 12 GiB hipHostMallocMapped GPU-VA memory!
// Falls back cleanly to raw upload (*out_repacked = 0) for non-repackable dtypes/shapes.
int strix_massive_upload_repacked(
    strix_massive_ctx *mc,
    int fd,
    uint64_t file_offset,
    uint32_t dtype,
    uint32_t n_rows,
    uint32_t n_cols,
    int allow_host_spill,
    void **p0,
    void **p1,
    void **p2,
    void **p3,
    uint32_t *out_repacked,
    int *out_in_host);

void strix_massive_free_ptr(void *ptr, int in_host);
void strix_massive_free_planes(void *p0, void *p1, void *p2, void *p3, int in_host);

#ifdef __cplusplus
}
#endif
#endif
