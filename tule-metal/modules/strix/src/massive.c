#define _GNU_SOURCE
#include "strix_massive.h"
#include "strix_quant.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define STRIX_HARD_VRAM_CAP_BYTES ((size_t)(94ULL * 1024ULL * 1024ULL * 1024ULL))
#define STRIX_HARD_HOST_CAP_BYTES ((size_t)(12ULL * 1024ULL * 1024ULL * 1024ULL))
#define STRIX_STREAM_CHUNK_BYTES  ((size_t)(32ULL * 1024ULL * 1024ULL))
#define STRIX_WATCHDOG_PERIOD_NS  (250000000ULL)
#define STRIX_WARN_COOLDOWN_NS    (2000000000ULL)
#define STRIX_REPACK_THREADS      16

// ============================================================================
// Fast Cached Sysfs Discovery & Zero-Malloc Sysfs Readers
// ============================================================================

static pthread_once_t g_sysfs_once = PTHREAD_ONCE_INIT;
static char g_vram_total_path[320];
static char g_vram_used_path[320];
static char g_gtt_total_path[320];
static char g_edge_temp_path[320];
static char g_tctl_temp_path[320];

static uint64_t read_u64_sysfs(const char *path) {
    if (!path || !path[0]) return 0;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    char buf[64];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return 0;
    buf[n] = '\0';
    uint64_t v = 0;
    const char *p = buf;
    while (*p == ' ' || *p == '\t') p++;
    while (*p >= '0' && *p <= '9') {
        v = v * 10ULL + (uint64_t)(*p - '0');
        p++;
    }
    return v;
}

static int read_str_sysfs(const char *path, char *out, size_t cap) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    ssize_t n = read(fd, out, cap - 1);
    close(fd);
    if (n <= 0) return -1;
    while (n > 0 && (out[n - 1] == '\n' || out[n - 1] == '\r' || out[n - 1] == ' ')) n--;
    out[n] = '\0';
    return 0;
}

static void init_sysfs_paths_once(void) {
    uint64_t best_vram = 0;
    for (int c = 0; c < 8; c++) {
        char p[256];
        snprintf(p, sizeof(p), "/sys/class/drm/card%d/device/mem_info_vram_total", c);
        uint64_t tot = read_u64_sysfs(p);
        if (tot > best_vram) {
            best_vram = tot;
            snprintf(g_vram_total_path, sizeof(g_vram_total_path), "%s", p);
            snprintf(g_vram_used_path,  sizeof(g_vram_used_path),  "/sys/class/drm/card%d/device/mem_info_vram_used", c);
            snprintf(g_gtt_total_path,  sizeof(g_gtt_total_path),  "/sys/class/drm/card%d/device/mem_info_gtt_total", c);

            char hwdir[128];
            snprintf(hwdir, sizeof(hwdir), "/sys/class/drm/card%d/device/hwmon", c);
            DIR *d = opendir(hwdir);
            if (d) {
                struct dirent *de;
                while ((de = readdir(d)) != NULL) {
                    if (strncmp(de->d_name, "hwmon", 5) != 0) continue;
                    char tp[320];
                    snprintf(tp, sizeof(tp), "%s/%.64s/temp1_input", hwdir, de->d_name);
                    if (read_u64_sysfs(tp) > 0) {
                        snprintf(g_edge_temp_path, sizeof(g_edge_temp_path), "%s", tp);
                        break;
                    }
                }
                closedir(d);
            }
        }
    }

    DIR *hd = opendir("/sys/class/hwmon");
    if (hd) {
        struct dirent *de;
        while ((de = readdir(hd)) != NULL) {
            if (strncmp(de->d_name, "hwmon", 5) != 0) continue;
            char np[320], name[64];
            snprintf(np, sizeof(np), "/sys/class/hwmon/%.64s/name", de->d_name);
            if (read_str_sysfs(np, name, sizeof(name)) != 0) continue;
            if (strcmp(name, "amdgpu") == 0 && !g_edge_temp_path[0]) {
                char tp[320];
                snprintf(tp, sizeof(tp), "/sys/class/hwmon/%.64s/temp1_input", de->d_name);
                if (read_u64_sysfs(tp) > 0) snprintf(g_edge_temp_path, sizeof(g_edge_temp_path), "%s", tp);
            } else if ((strcmp(name, "k10temp") == 0 || strcmp(name, "zenpower") == 0) && !g_tctl_temp_path[0]) {
                char tp[320];
                snprintf(tp, sizeof(tp), "/sys/class/hwmon/%.64s/temp1_input", de->d_name);
                if (read_u64_sysfs(tp) > 0) snprintf(g_tctl_temp_path, sizeof(g_tctl_temp_path), "%s", tp);
            }
        }
        closedir(hd);
    }
}

static void probe_sysfs_fast(strix_hw_telemetry *t) {
    pthread_once(&g_sysfs_once, init_sysfs_paths_once);
    t->vram_total_bytes = (size_t)read_u64_sysfs(g_vram_total_path);
    t->vram_used_bytes  = (size_t)read_u64_sysfs(g_vram_used_path);
    t->gtt_total_bytes  = (size_t)read_u64_sysfs(g_gtt_total_path);
    t->edge_temp_c      = (float)read_u64_sysfs(g_edge_temp_path) / 1000.0f;
    t->tctl_temp_c      = (float)read_u64_sysfs(g_tctl_temp_path) / 1000.0f;
    if (t->edge_temp_c <= 0.0f && t->tctl_temp_c > 0.0f) t->edge_temp_c = t->tctl_temp_c;
}

void strix_hw_probe(strix_hw_telemetry *t) {
    memset(t, 0, sizeof(*t));
    probe_sysfs_fast(t);

    FILE *mf = fopen("/proc/meminfo", "r");
    if (mf) {
        char line[256];
        while (fgets(line, sizeof(line), mf)) {
            unsigned long long kb = 0;
            if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                t->host_avail_bytes = (size_t)kb * 1024ULL;
                break;
            }
        }
        fclose(mf);
    }
}

void strix_hw_print_banner(const strix_hw_telemetry *t) {
    printf("[strix-metal hw] VRAM carveout: %.2f / %.2f GiB used | GTT: %.2f GiB | Host RAM avail: %.2f GiB | Edge/Tctl temp: %.1f / %.1f C\n",
           t->vram_used_bytes / (1024.0 * 1024.0 * 1024.0),
           t->vram_total_bytes / (1024.0 * 1024.0 * 1024.0),
           t->gtt_total_bytes / (1024.0 * 1024.0 * 1024.0),
           t->host_avail_bytes / (1024.0 * 1024.0 * 1024.0),
           t->edge_temp_c,
           t->tctl_temp_c);
}

int strix_hw_check_thermal_safe(float abort_c) {
    if (abort_c <= 0.0f) abort_c = 92.0f;
    strix_hw_telemetry t;
    memset(&t, 0, sizeof(t));
    probe_sysfs_fast(&t);
    float hot_c = (t.edge_temp_c >= t.tctl_temp_c) ? t.edge_temp_c : t.tctl_temp_c;
    if (hot_c >= 110.0f) {
        fprintf(stderr, "[CRITICAL STRIX HALO TEMP >= 110.0C — PING USER] Edge=%.1f C Tctl=%.1f C!\n",
                t.edge_temp_c, t.tctl_temp_c);
    }
    if (hot_c >= abort_c) {
        fprintf(stderr, "[strix-metal THERMAL STOP] Temp %.1f C (edge=%.1f C, Tctl=%.1f C) >= %.1f C limit!\n",
                hot_c, t.edge_temp_c, t.tctl_temp_c, abort_c);
        return -1;
    }
    if (hot_c >= 85.0f) {
        fprintf(stderr, "[strix-metal THERMAL WARN] Temp %.1f C (edge=%.1f C, Tctl=%.1f C) >= 85.0 C warning line\n",
                hot_c, t.edge_temp_c, t.tctl_temp_c);
    }
    return 0;
}

int strix_hw_watchdog_poll(strix_massive_ctx *mc, float abort_c) {
    if (abort_c <= 0.0f) abort_c = 92.0f;
    struct timespec ts;
#ifdef CLOCK_MONOTONIC_COARSE
    clock_gettime(CLOCK_MONOTONIC_COARSE, &ts);
#else
    clock_gettime(CLOCK_MONOTONIC, &ts);
#endif
    uint64_t now_ns = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;

    if (mc && mc->last_poll_ns != 0 && (now_ns - mc->last_poll_ns) < STRIX_WATCHDOG_PERIOD_NS) {
        return (mc->last_temp_c >= abort_c) ? -1 : 0;
    }

    strix_hw_telemetry t;
    memset(&t, 0, sizeof(t));
    probe_sysfs_fast(&t);

    float hot_c = (t.edge_temp_c >= t.tctl_temp_c) ? t.edge_temp_c : t.tctl_temp_c;
    if (mc) {
        mc->last_poll_ns   = now_ns ? now_ns : 1ULL;
        mc->last_temp_c    = hot_c;
        mc->last_vram_used = t.vram_used_bytes;
    }

    if (hot_c >= 110.0f) {
        fprintf(stderr, "[CRITICAL STRIX HALO TEMP >= 110.0C — PING USER] Edge=%.1f C Tctl=%.1f C | VRAM=%.2f/%.2f GiB!\n",
                t.edge_temp_c, t.tctl_temp_c,
                t.vram_used_bytes / (1024.0 * 1024.0 * 1024.0),
                t.vram_total_bytes / (1024.0 * 1024.0 * 1024.0));
    }
    if (hot_c >= 85.0f) {
        if (!mc || mc->last_warn_ns == 0 || (now_ns - mc->last_warn_ns) >= STRIX_WARN_COOLDOWN_NS) {
            if (mc) mc->last_warn_ns = now_ns ? now_ns : 1ULL;
            fprintf(stderr, "[strix-metal THERMAL WARN] Temp %.1f C (edge=%.1f C, Tctl=%.1f C) >= 85.0 C | VRAM=%.2f/%.2f GiB\n",
                    hot_c, t.edge_temp_c, t.tctl_temp_c,
                    t.vram_used_bytes / (1024.0 * 1024.0 * 1024.0),
                    t.vram_total_bytes / (1024.0 * 1024.0 * 1024.0));
        }
    }
    if (hot_c >= abort_c) {
        fprintf(stderr, "[strix-metal THERMAL STOP] Temp %.1f C (edge=%.1f C, Tctl=%.1f C) >= %.1f C abort limit!\n",
                hot_c, t.edge_temp_c, t.tctl_temp_c, abort_c);
        return -1;
    }
    return 0;
}

void strix_massive_init(strix_massive_ctx *mc, int enabled, double vram_cap_gib, double host_cap_gib) {
    memset(mc, 0, sizeof(*mc));
    mc->enabled = enabled;
    if (vram_cap_gib <= 0.0) vram_cap_gib = 84.0; // Strix Halo near-max line
    if (vram_cap_gib > 92.0) vram_cap_gib = 92.0; // Guardrail below 96 GiB carveout
    if (host_cap_gib <= 0.0) host_cap_gib = 12.0; // Strix Halo safe GTT/pinned-host cap
    if (host_cap_gib > 12.0) host_cap_gib = 12.0; // Hard 12.0 GiB host cap
    mc->vram_cap_bytes = (size_t)(vram_cap_gib * 1024.0 * 1024.0 * 1024.0);
    mc->host_cap_bytes = (size_t)(host_cap_gib * 1024.0 * 1024.0 * 1024.0);
}

// ============================================================================
// Safe Mapped-Host Pointer Tracking (if dev_ptr != host_ptr on any ROCm stack)
// ============================================================================

typedef struct {
    void *dev_ptr;
    void *host_ptr;
} host_map_entry_t;

static pthread_mutex_t   g_hmap_mu = PTHREAD_MUTEX_INITIALIZER;
static host_map_entry_t *g_hmap    = NULL;
static size_t            g_hmap_len = 0;
static size_t            g_hmap_cap = 0;

static int alloc_mapped_host(size_t nbytes, void **out_host, void **out_dev) {
    void *h = NULL;
    if (hipHostMalloc(&h, nbytes, hipHostMallocMapped) != hipSuccess || !h) return -1;
    void *d = NULL;
    if (hipHostGetDevicePointer(&d, h, 0) != hipSuccess || !d) d = h;
    if (d != h) {
        pthread_mutex_lock(&g_hmap_mu);
        if (g_hmap_len == g_hmap_cap) {
            size_t nc = g_hmap_cap ? g_hmap_cap * 2 : 64;
            host_map_entry_t *nm = (host_map_entry_t *)realloc(g_hmap, nc * sizeof(host_map_entry_t));
            if (nm) { g_hmap = nm; g_hmap_cap = nc; }
        }
        if (g_hmap_len < g_hmap_cap) {
            g_hmap[g_hmap_len++] = (host_map_entry_t){ d, h };
        }
        pthread_mutex_unlock(&g_hmap_mu);
    }
    *out_host = h;
    *out_dev  = d;
    return 0;
}

static void free_mapped_host(void *ptr) {
    if (!ptr) return;
    void *real_host = ptr;
    pthread_mutex_lock(&g_hmap_mu);
    for (size_t i = 0; i < g_hmap_len; i++) {
        if (g_hmap[i].dev_ptr == ptr || g_hmap[i].host_ptr == ptr) {
            real_host = g_hmap[i].host_ptr;
            g_hmap[i] = g_hmap[--g_hmap_len];
            break;
        }
    }
    pthread_mutex_unlock(&g_hmap_mu);
    hipHostFree(real_host);
}

// ============================================================================
// Chunked I/O Helpers & Tier Placement Decision
// ============================================================================

static int pread_full(int fd, void *buf, size_t nbytes, uint64_t offset) {
    uint8_t *dst = (uint8_t *)buf;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = pread(fd, dst + done, nbytes - done, (off_t)(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static void drop_page_cache_range(int fd, uint64_t offset, size_t len, int is_final_chunk) {
    uint64_t start_pg = offset & ~(uint64_t)4095ULL;
    uint64_t end_raw  = offset + (uint64_t)len;
    uint64_t end_pg   = is_final_chunk ? end_raw : (end_raw & ~(uint64_t)4095ULL);
    if (end_pg > start_pg) {
        (void)posix_fadvise(fd, (off_t)start_pg, (off_t)(end_pg - start_pg), POSIX_FADV_DONTNEED);
    }
}

static int decide_tier(const strix_massive_ctx *mc, size_t total_bytes, int allow_host_spill, int *out_use_host) {
    *out_use_host = 0;
    strix_hw_telemetry hw;
    memset(&hw, 0, sizeof(hw));
    probe_sysfs_fast(&hw);

    size_t tracked_vram = mc ? mc->vram_alloc_bytes : 0;
    size_t eff_vram     = (tracked_vram > hw.vram_used_bytes) ? tracked_vram : hw.vram_used_bytes;

    if (mc && mc->enabled && allow_host_spill &&
        (eff_vram + total_bytes > mc->vram_cap_bytes || tracked_vram + total_bytes > mc->vram_cap_bytes)) {
        size_t host_cap = (mc->host_cap_bytes > 0 && mc->host_cap_bytes <= STRIX_HARD_HOST_CAP_BYTES)
                        ? mc->host_cap_bytes : STRIX_HARD_HOST_CAP_BYTES;
        if (mc->host_alloc_bytes + total_bytes > host_cap ||
            mc->host_alloc_bytes + total_bytes > STRIX_HARD_HOST_CAP_BYTES) {
            fprintf(stderr, "[massive-mode] Exceeded BOTH %.2f GiB VRAM cap AND %.2f GiB pinned-host spill cap!\n",
                    mc->vram_cap_bytes / (1024.0 * 1024.0 * 1024.0),
                    host_cap / (1024.0 * 1024.0 * 1024.0));
            return -1;
        }
        *out_use_host = 1;
        return 0;
    }

    if ((hw.vram_total_bytes > 0 && hw.vram_used_bytes + total_bytes > STRIX_HARD_VRAM_CAP_BYTES) ||
        (tracked_vram + total_bytes > STRIX_HARD_VRAM_CAP_BYTES)) {
        fprintf(stderr, "[strix-metal GUARDRAIL] Refusing VRAM alloc of %.2f MiB near 96 GiB hard stop (sysfs=%.2f GiB, tracked=%.2f GiB)\n",
                total_bytes / (1024.0 * 1024.0),
                hw.vram_used_bytes / (1024.0 * 1024.0 * 1024.0),
                tracked_vram / (1024.0 * 1024.0 * 1024.0));
        return -1;
    }
    return 0;
}

int strix_massive_upload_raw(
    strix_massive_ctx *mc,
    int fd,
    uint64_t file_offset,
    size_t nbytes,
    int allow_host_spill,
    void **d_out_gpu_ptr,
    int *out_in_host)
{
    if (!d_out_gpu_ptr || nbytes == 0 || fd < 0) return -1;
    *d_out_gpu_ptr = NULL;
    if (out_in_host) *out_in_host = 0;

    int use_host = 0;
    if (decide_tier(mc, nbytes, allow_host_spill, &use_host) != 0) return -1;

    if (use_host) {
        void *h_pinned = NULL, *dev_ptr = NULL;
        if (alloc_mapped_host(nbytes, &h_pinned, &dev_ptr) != 0) return -1;
        size_t done = 0;
        while (done < nbytes) {
            size_t step = (nbytes - done > STRIX_STREAM_CHUNK_BYTES) ? STRIX_STREAM_CHUNK_BYTES : (nbytes - done);
            if (pread_full(fd, (uint8_t *)h_pinned + done, step, file_offset + done) != 0) {
                free_mapped_host(dev_ptr);
                return -1;
            }
            drop_page_cache_range(fd, file_offset + done, step, (done + step == nbytes));
            done += step;
        }
        *d_out_gpu_ptr = dev_ptr;
        if (out_in_host) *out_in_host = 1;
        if (mc) {
            mc->host_alloc_bytes += nbytes;
            mc->spilled_tensors++;
        }
        return 0;
    }

    void *d_ptr = NULL;
    if (hipMalloc(&d_ptr, nbytes) != hipSuccess) return -1;
    size_t stage_sz = (nbytes < STRIX_STREAM_CHUNK_BYTES) ? nbytes : STRIX_STREAM_CHUNK_BYTES;
    void *stage = NULL;
    int stage_pinned = (hipHostMalloc(&stage, stage_sz, hipHostMallocDefault) == hipSuccess && stage != NULL);
    if (!stage_pinned) {
        stage = malloc(stage_sz);
        if (!stage) { hipFree(d_ptr); return -1; }
    }

    size_t done = 0;
    while (done < nbytes) {
        size_t step = (nbytes - done > stage_sz) ? stage_sz : (nbytes - done);
        if (pread_full(fd, stage, step, file_offset + done) != 0) {
            if (stage_pinned) hipHostFree(stage); else free(stage);
            hipFree(d_ptr);
            return -1;
        }
        if (!mc || mc->enabled) {
            drop_page_cache_range(fd, file_offset + done, step, (done + step == nbytes));
        }
        if (hipMemcpy((uint8_t *)d_ptr + done, stage, step, hipMemcpyHostToDevice) != hipSuccess) {
            if (stage_pinned) hipHostFree(stage); else free(stage);
            hipFree(d_ptr);
            return -1;
        }
        done += step;
    }

    if (stage_pinned) hipHostFree(stage);
    else              free(stage);

    *d_out_gpu_ptr = d_ptr;
    if (mc) mc->vram_alloc_bytes += nbytes;
    return 0;
}

// ============================================================================
// Chunked 16-Pthread Repacked Upload (Fixes --massive-mode Repacking Cliff!)
// ============================================================================

typedef struct {
    int            kind; // 0 = Q8_0, 1 = Q4_K, 2 = Q6_K
    const uint8_t *src;
    void          *p0, *p1, *p2, *p3;
    size_t         start;
    size_t         count;
} massive_repack_job_t;

static void *massive_repack_worker(void *arg) {
    massive_repack_job_t *j = (massive_repack_job_t *)arg;
    if (j->kind == 0) {
        strix_avx512_repack_q8_0(
            j->src + j->start * 34,
            (int8_t *)j->p0 + j->start * 32,
            (uint16_t *)j->p1 + j->start,
            j->count);
    } else if (j->kind == 1) {
        strix_repack_q4_k(
            j->src + j->start * 144,
            (uint8_t *)j->p0 + j->start * 128,
            (uint32_t *)j->p1 + j->start * 4,
            j->count);
    } else {
        strix_repack_q6_k(
            j->src + j->start * 210,
            (uint8_t *)j->p0 + j->start * 128,
            (uint8_t *)j->p1 + j->start * 64,
            (int8_t *)j->p2 + j->start * 16,
            (uint16_t *)j->p3 + j->start,
            j->count);
    }
    return NULL;
}

static void massive_repack_parallel(int kind, const void *src, void *p0, void *p1, void *p2, void *p3, size_t nb) {
    if (nb == 0) return;
    if (nb < 4096) {
        massive_repack_job_t j = { kind, (const uint8_t *)src, p0, p1, p2, p3, 0, nb };
        massive_repack_worker(&j);
        return;
    }
    pthread_t th[STRIX_REPACK_THREADS];
    massive_repack_job_t jobs[STRIX_REPACK_THREADS];
    size_t chunk = (nb + STRIX_REPACK_THREADS - 1) / STRIX_REPACK_THREADS;
    int nt = 0;
    for (int t = 0; t < STRIX_REPACK_THREADS; t++) {
        size_t s = (size_t)t * chunk;
        if (s >= nb) break;
        size_t c = (s + chunk <= nb) ? chunk : (nb - s);
        jobs[t] = (massive_repack_job_t){ kind, (const uint8_t *)src, p0, p1, p2, p3, s, c };
        if (pthread_create(&th[t], NULL, massive_repack_worker, &jobs[t]) == 0) {
            nt++;
        } else {
            massive_repack_worker(&jobs[t]);
        }
    }
    for (int t = 0; t < nt; t++) pthread_join(th[t], NULL);
}

static size_t dtype_raw_nbytes(uint32_t dtype, uint64_t ne) {
    switch (dtype) {
        case 0:  return (size_t)ne * 4;
        case 1:  return (size_t)ne * 2;
        case 2:  return (size_t)(ne / 32) * 18;
        case 3:  return (size_t)(ne / 32) * 20;
        case 6:  return (size_t)(ne / 32) * 22;
        case 7:  return (size_t)(ne / 32) * 24;
        case 8:  return (size_t)(ne / 32) * 34;
        case 10: return (size_t)(ne / 256) * 84;
        case 11: return (size_t)(ne / 256) * 110;
        case 12: return (size_t)(ne / 256) * 144;
        case 13: return (size_t)(ne / 256) * 176;
        case 14: return (size_t)(ne / 256) * 210;
        case 15: return (size_t)(ne / 256) * 292;
        case 18: return (size_t)(ne / 256) * 98;
        case 20: return (size_t)(ne / 32) * 18;
        case 23: return (size_t)(ne / 256) * 136;
        case 30: return (size_t)ne * 2;
        case 39: return (size_t)(ne / 32) * 17;
        default: return 0;
    }
}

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
    int *out_in_host)
{
    if (!p0 || fd < 0 || n_rows == 0 || n_cols == 0) return -1;
    *p0 = NULL;
    if (p1) *p1 = NULL;
    if (p2) *p2 = NULL;
    if (p3) *p3 = NULL;
    if (out_repacked) *out_repacked = 0;
    if (out_in_host)  *out_in_host  = 0;

    int kind = -1;
    size_t raw_blk = 0, total_blocks = 0;
    size_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;

    if (dtype == 8 && (n_cols % 32 == 0) && p1 != NULL) {
        kind = 0;
        raw_blk = 34;
        total_blocks = (size_t)n_rows * (n_cols / 32);
        s0 = 32; s1 = 2;
    } else if (dtype == 12 && (n_cols % 256 == 0) && p1 != NULL) {
        kind = 1;
        raw_blk = 144;
        total_blocks = (size_t)n_rows * (n_cols / 256);
        s0 = 128; s1 = 16;
    } else if (dtype == 14 && (n_cols % 256 == 0) && p1 != NULL && p2 != NULL && p3 != NULL) {
        kind = 2;
        raw_blk = 210;
        total_blocks = (size_t)n_rows * (n_cols / 256);
        s0 = 128; s1 = 64; s2 = 16; s3 = 2;
    } else {
        size_t nbytes = dtype_raw_nbytes(dtype, (uint64_t)n_rows * (uint64_t)n_cols);
        if (nbytes == 0) return -1;
        return strix_massive_upload_raw(mc, fd, file_offset, nbytes, allow_host_spill, p0, out_in_host);
    }

    size_t b0 = total_blocks * s0;
    size_t b1 = total_blocks * s1;
    size_t b2 = total_blocks * s2;
    size_t b3 = total_blocks * s3;
    size_t total_bytes = total_blocks * raw_blk; // exact lossless byte parity: b0+b1+b2+b3 == total_bytes

    int use_host = 0;
    if (decide_tier(mc, total_bytes, allow_host_spill, &use_host) != 0) return -1;

    // Align chunk block count to 64 blocks (~32 MiB) so every plane slice is >= 128-byte aligned
    size_t max_chunk_blks = (STRIX_STREAM_CHUNK_BYTES / raw_blk) & ~(size_t)63ULL;
    if (max_chunk_blks == 0) max_chunk_blks = 64;
    size_t chunk_blks = (total_blocks < max_chunk_blks) ? total_blocks : max_chunk_blks;

    size_t raw_buf_sz = ((chunk_blks * raw_blk) + 63ULL) & ~(size_t)63ULL;
    uint8_t *raw_buf = (uint8_t *)aligned_alloc(64, raw_buf_sz);
    if (!raw_buf) return -1;

    if (use_host) {
        void *h0 = NULL, *h1 = NULL, *h2 = NULL, *h3 = NULL;
        void *d0 = NULL, *d1 = NULL, *d2 = NULL, *d3 = NULL;
        if (alloc_mapped_host(b0, &h0, &d0) != 0 ||
            alloc_mapped_host(b1, &h1, &d1) != 0 ||
            (b2 > 0 && alloc_mapped_host(b2, &h2, &d2) != 0) ||
            (b3 > 0 && alloc_mapped_host(b3, &h3, &d3) != 0)) {
            free(raw_buf);
            strix_massive_free_planes(d0, d1, d2, d3, 1);
            return -1;
        }

        size_t blk_done = 0;
        while (blk_done < total_blocks) {
            size_t step_blks  = (total_blocks - blk_done > chunk_blks) ? chunk_blks : (total_blocks - blk_done);
            size_t step_bytes = step_blks * raw_blk;
            uint64_t cur_off  = file_offset + (uint64_t)blk_done * raw_blk;

            if (pread_full(fd, raw_buf, step_bytes, cur_off) != 0) {
                free(raw_buf);
                strix_massive_free_planes(d0, d1, d2, d3, 1);
                return -1;
            }
            drop_page_cache_range(fd, cur_off, step_bytes, (blk_done + step_blks == total_blocks));

            massive_repack_parallel(
                kind,
                raw_buf,
                (uint8_t *)h0 + blk_done * s0,
                (uint8_t *)h1 + blk_done * s1,
                b2 ? ((uint8_t *)h2 + blk_done * s2) : NULL,
                b3 ? ((uint8_t *)h3 + blk_done * s3) : NULL,
                step_blks);

            blk_done += step_blks;
        }

        free(raw_buf);
        *p0 = d0;
        *p1 = d1;
        if (p2) *p2 = d2;
        if (p3) *p3 = d3;
        if (out_repacked) *out_repacked = 1;
        if (out_in_host)  *out_in_host  = 1;
        if (mc) {
            mc->host_alloc_bytes += total_bytes;
            mc->spilled_tensors++;
        }
        return 0;
    }

    // Fast VRAM tier: allocate destination SoA planes in VRAM + <= 32 MiB pinned host repack staging buffer
    void *d0 = NULL, *d1 = NULL, *d2 = NULL, *d3 = NULL;
    if (hipMalloc(&d0, b0) != hipSuccess ||
        hipMalloc(&d1, b1) != hipSuccess ||
        (b2 > 0 && hipMalloc(&d2, b2) != hipSuccess) ||
        (b3 > 0 && hipMalloc(&d3, b3) != hipSuccess)) {
        free(raw_buf);
        strix_massive_free_planes(d0, d1, d2, d3, 0);
        return -1;
    }

    size_t st_p0_sz = (chunk_blks * s0 + 63ULL) & ~(size_t)63ULL;
    size_t st_p1_sz = (chunk_blks * s1 + 63ULL) & ~(size_t)63ULL;
    size_t st_p2_sz = (chunk_blks * s2 + 63ULL) & ~(size_t)63ULL;
    size_t st_p3_sz = (chunk_blks * s3 + 63ULL) & ~(size_t)63ULL;
    size_t stage_total = st_p0_sz + st_p1_sz + st_p2_sz + st_p3_sz;

    void *stage = NULL;
    int stage_pinned = (hipHostMalloc(&stage, stage_total, hipHostMallocDefault) == hipSuccess && stage != NULL);
    if (!stage_pinned) {
        stage = aligned_alloc(64, stage_total);
        if (!stage) {
            free(raw_buf);
            strix_massive_free_planes(d0, d1, d2, d3, 0);
            return -1;
        }
    }

    uint8_t *sp0 = (uint8_t *)stage;
    uint8_t *sp1 = sp0 + st_p0_sz;
    uint8_t *sp2 = sp1 + st_p1_sz;
    uint8_t *sp3 = sp2 + st_p2_sz;

    size_t blk_done = 0;
    while (blk_done < total_blocks) {
        size_t step_blks  = (total_blocks - blk_done > chunk_blks) ? chunk_blks : (total_blocks - blk_done);
        size_t step_bytes = step_blks * raw_blk;
        uint64_t cur_off  = file_offset + (uint64_t)blk_done * raw_blk;

        if (pread_full(fd, raw_buf, step_bytes, cur_off) != 0) {
            if (stage_pinned) hipHostFree(stage); else free(stage);
            free(raw_buf);
            strix_massive_free_planes(d0, d1, d2, d3, 0);
            return -1;
        }
        if (!mc || mc->enabled) {
            drop_page_cache_range(fd, cur_off, step_bytes, (blk_done + step_blks == total_blocks));
        }

        massive_repack_parallel(kind, raw_buf, sp0, sp1, b2 ? sp2 : NULL, b3 ? sp3 : NULL, step_blks);

        if (hipMemcpy((uint8_t *)d0 + blk_done * s0, sp0, step_blks * s0, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy((uint8_t *)d1 + blk_done * s1, sp1, step_blks * s1, hipMemcpyHostToDevice) != hipSuccess ||
            (b2 > 0 && hipMemcpy((uint8_t *)d2 + blk_done * s2, sp2, step_blks * s2, hipMemcpyHostToDevice) != hipSuccess) ||
            (b3 > 0 && hipMemcpy((uint8_t *)d3 + blk_done * s3, sp3, step_blks * s3, hipMemcpyHostToDevice) != hipSuccess)) {
            if (stage_pinned) hipHostFree(stage); else free(stage);
            free(raw_buf);
            strix_massive_free_planes(d0, d1, d2, d3, 0);
            return -1;
        }

        blk_done += step_blks;
    }

    if (stage_pinned) hipHostFree(stage);
    else              free(stage);
    free(raw_buf);

    *p0 = d0;
    *p1 = d1;
    if (p2) *p2 = d2;
    if (p3) *p3 = d3;
    if (out_repacked) *out_repacked = 1;
    if (out_in_host)  *out_in_host  = 0;
    if (mc) mc->vram_alloc_bytes += total_bytes;
    return 0;
}

void strix_massive_free_ptr(void *ptr, int in_host) {
    if (!ptr) return;
    if (in_host) free_mapped_host(ptr);
    else         hipFree(ptr);
}

void strix_massive_free_planes(void *p0, void *p1, void *p2, void *p3, int in_host) {
    if (p0) strix_massive_free_ptr(p0, in_host);
    if (p1 && p1 != p0) strix_massive_free_ptr(p1, in_host);
    if (p2 && p2 != p0 && p2 != p1) strix_massive_free_ptr(p2, in_host);
    if (p3 && p3 != p0 && p3 != p1 && p3 != p2) strix_massive_free_ptr(p3, in_host);
}
