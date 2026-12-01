#define _GNU_SOURCE
#include "strix_gguf.h"
#include "strix_quant.h"

#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
} reader_t;

static int r_read(reader_t *r, void *dst, size_t n) {
    if ((size_t)(r->end - r->p) < n) return -1;
    memcpy(dst, r->p, n);
    r->p += n;
    return 0;
}

static int r_u32(reader_t *r, uint32_t *out) { return r_read(r, out, 4); }
static int r_u64(reader_t *r, uint64_t *out) { return r_read(r, out, 8); }
static int r_f32(reader_t *r, float *out)    { return r_read(r, out, 4); }

static int r_str_buf(reader_t *r, char *buf, size_t cap) {
    uint64_t n = 0;
    if (r_u64(r, &n) != 0 || (size_t)(r->end - r->p) < n) return -1;
    size_t copy = n < cap - 1 ? (size_t)n : cap - 1;
    memcpy(buf, r->p, copy);
    buf[copy] = '\0';
    r->p += n;
    return 0;
}

static int r_str_alloc(reader_t *r, char **out) {
    uint64_t n = 0;
    if (r_u64(r, &n) != 0 || (size_t)(r->end - r->p) < n) return -1;
    free(*out);
    char *s = (char *)malloc((size_t)n + 1);
    if (!s) return -1;
    if (n > 0) memcpy(s, r->p, (size_t)n);
    s[n] = '\0';
    r->p += n;
    *out = s;
    return 0;
}

// Two-pass contiguous arena reader for large string arrays (vocab + merges)
static int r_str_array_arena(reader_t *r, char ***out_ptrs, char **out_arena, uint32_t *out_cnt) {
    uint32_t et = 0;
    uint64_t cnt = 0;
    if (r_u32(r, &et) != 0 || r_u64(r, &cnt) != 0 || et != 8) return -1;

    const uint8_t *scan = r->p;
    size_t arena_bytes = 0;
    for (uint64_t i = 0; i < cnt; i++) {
        if ((size_t)(r->end - scan) < 8) return -1;
        uint64_t ln = 0;
        memcpy(&ln, scan, 8);
        scan += 8;
        if ((size_t)(r->end - scan) < ln) return -1;
        scan += ln;
        arena_bytes += (size_t)ln + 1;
    }

    free(*out_arena);
    free(*out_ptrs);
    *out_arena = NULL;
    *out_ptrs  = NULL;
    *out_cnt   = 0;

    char **ptrs = (char **)malloc((cnt ? (size_t)cnt : 1) * sizeof(char *));
    char *arena = (char *)malloc(arena_bytes ? arena_bytes : 1);
    if (!ptrs || !arena) {
        free(ptrs);
        free(arena);
        return -1;
    }

    const uint8_t *p = r->p;
    char *dst = arena;
    for (uint64_t i = 0; i < cnt; i++) {
        uint64_t ln = 0;
        memcpy(&ln, p, 8);
        p += 8;
        ptrs[i] = dst;
        if (ln > 0) memcpy(dst, p, (size_t)ln);
        dst[ln] = '\0';
        dst += (size_t)ln + 1;
        p += ln;
    }
    r->p = p;
    *out_ptrs  = ptrs;
    *out_arena = arena;
    *out_cnt   = (uint32_t)cnt;
    return 0;
}

static size_t gguf_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

static int skip_val(reader_t *r, uint32_t vt) {
    if (vt == 8) {
        uint64_t n = 0;
        if (r_u64(r, &n) != 0 || (size_t)(r->end - r->p) < n) return -1;
        r->p += n;
        return 0;
    }
    if (vt == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (r_u32(r, &et) != 0 || r_u64(r, &cnt) != 0) return -1;
        if (et == 8) {
            for (uint64_t i = 0; i < cnt; i++) {
                uint64_t ln = 0;
                if (r_u64(r, &ln) != 0 || (size_t)(r->end - r->p) < ln) return -1;
                r->p += ln;
            }
            return 0;
        }
        size_t es = gguf_scalar_size(et);
        if (es == 0 || (size_t)(r->end - r->p) / es < cnt) return -1;
        r->p += es * (size_t)cnt;
        return 0;
    }
    size_t s = gguf_scalar_size(vt);
    if (s == 0 || (size_t)(r->end - r->p) < s) return -1;
    r->p += s;
    return 0;
}

static int read_uint_val(reader_t *r, uint32_t vt, uint64_t *out) {
    if (vt == 4) { uint32_t v; if (r_u32(r, &v)) return -1; *out = v; return 0; }
    if (vt == 5) { int32_t v;  if (r_read(r, &v, 4)) return -1; *out = (uint64_t)(int64_t)v; return 0; }
    if (vt == 10){ uint64_t v; if (r_u64(r, &v)) return -1; *out = v; return 0; }
    if (vt == 11){ int64_t v;  if (r_read(r, &v, 8)) return -1; *out = (uint64_t)v; return 0; }
    if (vt == 7) { uint8_t v;  if (r_read(r, &v, 1)) return -1; *out = v; return 0; }
    if (vt == 0) { uint8_t v;  if (r_read(r, &v, 1)) return -1; *out = v; return 0; }
    if (vt == 1) { int8_t v;   if (r_read(r, &v, 1)) return -1; *out = (uint64_t)(int64_t)v; return 0; }
    if (vt == 2) { uint16_t v; if (r_read(r, &v, 2)) return -1; *out = v; return 0; }
    if (vt == 3) { int16_t v;  if (r_read(r, &v, 2)) return -1; *out = (uint64_t)(int64_t)v; return 0; }
    return skip_val(r, vt);
}

static int read_float_val(reader_t *r, uint32_t vt, float *out) {
    if (vt == 6) { return r_f32(r, out); }
    if (vt == 12){ double d; if (r_read(r, &d, 8)) return -1; *out = (float)d; return 0; }
    if (vt == 4) { uint32_t u; if (r_u32(r, &u)) return -1; *out = (float)u; return 0; }
    if (vt == 5) { int32_t i;  if (r_read(r, &i, 4)) return -1; *out = (float)i; return 0; }
    return skip_val(r, vt);
}

static size_t tensor_nbytes(uint32_t type, uint64_t ne) {
    switch (type) {
        case 0:  return (size_t)ne * 4;             // F32
        case 1:  return (size_t)ne * 2;             // F16
        case 2:  return (size_t)(ne / 32) * 18;     // Q4_0
        case 3:  return (size_t)(ne / 32) * 20;     // Q4_1
        case 6:  return (size_t)(ne / 32) * 22;     // Q5_0
        case 7:  return (size_t)(ne / 32) * 24;     // Q5_1
        case 8:  return (size_t)(ne / 32) * 34;     // Q8_0
        case 9:  return (size_t)(ne / 32) * 36;     // Q8_1
        case 10: return (size_t)(ne / 256) * 84;    // Q2_K
        case 11: return (size_t)(ne / 256) * 110;   // Q3_K
        case 12: return (size_t)(ne / 256) * 144;   // Q4_K
        case 13: return (size_t)(ne / 256) * 176;   // Q5_K
        case 14: return (size_t)(ne / 256) * 210;   // Q6_K
        case 15: return (size_t)(ne / 256) * 292;   // Q8_K
        case 16: return (size_t)(ne / 256) * 66;    // IQ2_XXS
        case 17: return (size_t)(ne / 256) * 74;    // IQ2_XS
        case 18: return (size_t)(ne / 256) * 98;    // IQ3_XXS
        case 19: return (size_t)(ne / 256) * 50;    // IQ1_S
        case 20: return (size_t)(ne / 32) * 18;     // IQ4_NL
        case 21: return (size_t)(ne / 256) * 110;   // IQ3_S
        case 22: return (size_t)(ne / 256) * 82;    // IQ2_S
        case 23: return (size_t)(ne / 256) * 136;   // IQ4_XS
        case 29: return (size_t)(ne / 256) * 56;    // IQ1_M
        case 30: return (size_t)ne * 2;             // BF16
        case 39: return (size_t)(ne / 32) * 17;     // MXFP4
        default: return 0;
    }
}

static const char *arch_suffix(const char *key, const char *arch) {
    size_t al = strlen(arch);
    if (al > 0 && strncmp(key, arch, al) == 0 && key[al] == '.') return key + al + 1;
    const char *dot = strchr(key, '.');
    if (dot && strncmp(key, "general.", 8) != 0 && strncmp(key, "tokenizer.", 10) != 0 && strncmp(key, "quantize.", 9) != 0)
        return dot + 1;
    return NULL;
}

static int default_add_bos_for(const char *tok_model, const char *tok_pre) {
    if (strcmp(tok_model, "llama") == 0 ||
        strcmp(tok_model, "gemma4") == 0 ||
        strcmp(tok_model, "bert") == 0) {
        return 1;
    }
    if (strcmp(tok_model, "gpt2") == 0) {
        if (strcmp(tok_pre, "llama-bpe") == 0 ||
            strcmp(tok_pre, "llama3") == 0 ||
            strcmp(tok_pre, "llama-v3") == 0 ||
            strcmp(tok_pre, "falcon3") == 0 ||
            strcmp(tok_pre, "falcon-h1") == 0 ||
            strcmp(tok_pre, "midm-2.0") == 0 ||
            strcmp(tok_pre, "jina-v5-nano") == 0 ||
            strcmp(tok_pre, "lfm2") == 0 ||
            strcmp(tok_pre, "tekken") == 0 ||
            strcmp(tok_pre, "tekken-num3") == 0 ||
            strcmp(tok_pre, "pixtral") == 0 ||
            strcmp(tok_pre, "chameleon") == 0 ||
            strcmp(tok_pre, "nemotron-3.5-embed") == 0) {
            return 1;
        }
    }
    return 0;
}

static int default_ignore_merges_for(const char *tok_pre) {
    if (strcmp(tok_pre, "llama-bpe") == 0 ||
        strcmp(tok_pre, "llama3") == 0 ||
        strcmp(tok_pre, "llama-v3") == 0 ||
        strcmp(tok_pre, "glm4") == 0 ||
        strcmp(tok_pre, "glm5") == 0 ||
        strcmp(tok_pre, "falcon3") == 0 ||
        strcmp(tok_pre, "falcon-h1") == 0 ||
        strcmp(tok_pre, "midm-2.0") == 0 ||
        strcmp(tok_pre, "jina-v5-nano") == 0 ||
        strcmp(tok_pre, "lfm2") == 0 ||
        strcmp(tok_pre, "tekken") == 0 ||
        strcmp(tok_pre, "tekken-num3") == 0 ||
        strcmp(tok_pre, "pixtral") == 0 ||
        strcmp(tok_pre, "youtu") == 0 ||
        strcmp(tok_pre, "minicpm5") == 0) {
        return 1;
    }
    return 0;
}

int strix_gguf_open(strix_gguf_file *g, const char *path) {
    return strix_gguf_open_ex(g, path, 0);
}

int strix_gguf_open_ex(strix_gguf_file *g, const char *path, int header_only_no_full_mmap) {
    memset(g, 0, sizeof(*g));
    g->fd = -1;
    g->alignment = 32;
    g->hp.add_bos = -1;
    g->hp.add_space_prefix = -1;
    g->hp.ignore_merges = -1;
    g->hp.eot_token_id = -1;
    g->hp.eom_token_id = -1;
    g->hp.unk_token_id = -1;
    g->hp.pad_token_id = -1;
    g->hp.rope_base = 10000.0f;
    g->hp.rope_base_swa = 10000.0f;
    g->hp.rms_eps = 1e-5f;
    g->hp.expert_weight_scale = 1.0f;
    g->hp.expert_weights_norm = 1;

    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror("open gguf"); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { perror("fstat"); close(fd); return -1; }
    g->fd = fd;
    g->file_size = (size_t)st.st_size;

    // Map min(file_size, 1 GiB) during header/KV/tensor-table parsing when header_only_no_full_mmap is set.
    // Linux only faults pages up to data_offset, and we munmap immediately after parsing.
    const size_t k_hdr_cap = 1024ULL * 1024 * 1024;
    size_t map_len = header_only_no_full_mmap
        ? ((g->file_size < k_hdr_cap) ? g->file_size : k_hdr_cap)
        : g->file_size;
    void *base = mmap(NULL, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { perror("mmap"); close(fd); g->fd = -1; return -1; }
    g->mmap_base = (uint8_t *)base;

    reader_t r = { g->mmap_base, g->mmap_base + map_len };
    char magic[4];
    uint32_t ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (r_read(&r, magic, 4) || memcmp(magic, "GGUF", 4) != 0 ||
        r_u32(&r, &ver) || r_u64(&r, &n_tensors) || r_u64(&r, &n_kv)) {
        fprintf(stderr, "Invalid GGUF header\n");
        goto fail;
    }

    char key[256];
    for (uint64_t i = 0; i < n_kv; i++) {
        uint32_t vt = 0;
        if (r_str_buf(&r, key, sizeof(key)) || r_u32(&r, &vt)) goto fail;

        uint64_t uv = 0;
        float fv = 0.0f;
        const char *suf = arch_suffix(key, g->hp.arch);

        if (strcmp(key, "general.architecture") == 0 && vt == 8) {
            if (r_str_buf(&r, g->hp.arch, sizeof(g->hp.arch))) goto fail;
        } else if (strcmp(key, "general.alignment") == 0) {
            if (read_uint_val(&r, vt, &uv)) goto fail;
            g->alignment = (uint32_t)uv;
        } else if (strcmp(key, "tokenizer.ggml.model") == 0 && vt == 8) {
            if (r_str_buf(&r, g->hp.tok_model, sizeof(g->hp.tok_model))) goto fail;
        } else if (strcmp(key, "tokenizer.ggml.pre") == 0 && vt == 8) {
            if (r_str_buf(&r, g->hp.tok_pre, sizeof(g->hp.tok_pre))) goto fail;
        } else if (strcmp(key, "tokenizer.ggml.add_bos_token") == 0) {
            if (read_uint_val(&r, vt, &uv)) goto fail;
            g->hp.add_bos = uv ? 1 : 0;
        } else if (strcmp(key, "tokenizer.ggml.add_eos_token") == 0) {
            if (read_uint_val(&r, vt, &uv)) goto fail;
            g->hp.add_eos = uv ? 1 : 0;
        } else if (strcmp(key, "tokenizer.ggml.add_space_prefix") == 0) {
            if (read_uint_val(&r, vt, &uv)) goto fail;
            g->hp.add_space_prefix = uv ? 1 : 0;
        } else if (strcmp(key, "tokenizer.ggml.ignore_merges") == 0) {
            if (read_uint_val(&r, vt, &uv)) goto fail;
            g->hp.ignore_merges = uv ? 1 : 0;
        } else if (strcmp(key, "tokenizer.ggml.bos_token_id") == 0) {
            if (read_uint_val(&r, vt, &uv)) goto fail;
            g->hp.bos_token_id = (uint32_t)uv;
            g->hp.has_bos_id = 1;
        } else if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0) {
            if (read_uint_val(&r, vt, &uv)) goto fail;
            g->hp.eos_token_id = (uint32_t)uv;
            g->hp.has_eos_id = 1;
        } else if (strcmp(key, "tokenizer.ggml.eot_token_id") == 0) {
            if (read_uint_val(&r, vt, &uv)) goto fail;
            g->hp.eot_token_id = (int32_t)uv;
        } else if (strcmp(key, "tokenizer.ggml.eom_token_id") == 0) {
            if (read_uint_val(&r, vt, &uv)) goto fail;
            g->hp.eom_token_id = (int32_t)uv;
        } else if (strcmp(key, "tokenizer.ggml.unknown_token_id") == 0) {
            if (read_uint_val(&r, vt, &uv)) goto fail;
            g->hp.unk_token_id = (int32_t)uv;
        } else if (strcmp(key, "tokenizer.ggml.padding_token_id") == 0) {
            if (read_uint_val(&r, vt, &uv)) goto fail;
            g->hp.pad_token_id = (int32_t)uv;
        } else if (strcmp(key, "tokenizer.ggml.eos_token_ids") == 0 && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (r_u32(&r, &et) || r_u64(&r, &cnt)) goto fail;
            g->hp.n_eog_ids = 0;
            for (uint64_t k = 0; k < cnt; k++) {
                uint64_t v = 0;
                if (read_uint_val(&r, et, &v)) goto fail;
                if (g->hp.n_eog_ids < STRIX_MAX_EOG_IDS) {
                    g->hp.eog_ids[g->hp.n_eog_ids++] = (int32_t)v;
                }
            }
        } else if (strcmp(key, "tokenizer.chat_template") == 0 && vt == 8) {
            if (r_str_alloc(&r, &g->chat_template)) goto fail;
        } else if (strcmp(key, "tokenizer.ggml.tokens") == 0 && vt == 9) {
            if (r_str_array_arena(&r, &g->vocab, &g->vocab_arena, &g->vocab_len)) goto fail;
            if (g->hp.n_vocab == 0) g->hp.n_vocab = g->vocab_len;
        } else if (strcmp(key, "tokenizer.ggml.merges") == 0 && vt == 9) {
            if (r_str_array_arena(&r, &g->merges, &g->merges_arena, &g->merges_len)) goto fail;
        } else if (strcmp(key, "tokenizer.ggml.scores") == 0 && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (r_u32(&r, &et) || r_u64(&r, &cnt)) goto fail;
            free(g->tok_scores);
            g->tok_scores = (float *)calloc(cnt ? (size_t)cnt : 1, sizeof(float));
            if (!g->tok_scores) goto fail;
            if (et == 6) {
                if ((size_t)(r.end - r.p) / 4 < cnt) goto fail;
                if (cnt > 0) memcpy(g->tok_scores, r.p, (size_t)cnt * 4);
                r.p += (size_t)cnt * 4;
            } else {
                for (uint64_t k = 0; k < cnt; k++) {
                    if (read_float_val(&r, et, &g->tok_scores[k])) goto fail;
                }
            }
        } else if (strcmp(key, "tokenizer.ggml.token_type") == 0 && vt == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (r_u32(&r, &et) || r_u64(&r, &cnt)) goto fail;
            free(g->tok_types);
            g->tok_types = (int32_t *)calloc(cnt ? (size_t)cnt : 1, sizeof(int32_t));
            if (!g->tok_types) goto fail;
            if (et == 4 || et == 5) {
                if ((size_t)(r.end - r.p) / 4 < cnt) goto fail;
                if (cnt > 0) memcpy(g->tok_types, r.p, (size_t)cnt * 4);
                r.p += (size_t)cnt * 4;
            } else {
                for (uint64_t k = 0; k < cnt; k++) {
                    uint64_t v = 0;
                    if (read_uint_val(&r, et, &v)) goto fail;
                    g->tok_types[k] = (int32_t)v;
                }
            }
        } else if (suf) {
            if (strcmp(suf, "block_count") == 0)                 { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.n_layer = (uint32_t)uv; }
            else if (strcmp(suf, "embedding_length") == 0)       { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.n_embd = (uint32_t)uv; }
            else if (strcmp(suf, "feed_forward_length") == 0 && vt != 9) { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.n_ff = (uint32_t)uv; }
            else if (strcmp(suf, "context_length") == 0)         { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.n_ctx = (uint32_t)uv; }
            else if (strcmp(suf, "vocab_size") == 0)             { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.n_vocab = (uint32_t)uv; }
            else if (strcmp(suf, "attention.head_count") == 0 && vt != 9) { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.n_head = (uint32_t)uv; }
            else if (strcmp(suf, "attention.head_count_kv") == 0) {
                if (vt == 9) {
                    uint32_t et = 0; uint64_t cnt = 0;
                    if (r_u32(&r, &et) || r_u64(&r, &cnt)) goto fail;
                    g->hp.has_head_kv_arr = 1;
                    for (uint64_t k = 0; k < cnt; k++) {
                        uint64_t v = 0;
                        if (read_uint_val(&r, et, &v)) goto fail;
                        if (k < STRIX_MAX_LAYERS) g->hp.n_head_kv_arr[k] = (uint32_t)v;
                        if (k == 0) g->hp.n_head_kv = (uint32_t)v;
                    }
                } else {
                    if (read_uint_val(&r, vt, &uv)) goto fail;
                    g->hp.n_head_kv = (uint32_t)uv;
                }
            }
            else if (strcmp(suf, "attention.key_length") == 0)     { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.head_dim = (uint32_t)uv; }
            else if (strcmp(suf, "attention.value_length") == 0)   { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.value_dim = (uint32_t)uv; }
            else if (strcmp(suf, "attention.key_length_swa") == 0) { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.head_dim_swa = (uint32_t)uv; }
            else if (strcmp(suf, "attention.q_lora_rank") == 0)    { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.q_lora_rank = (uint32_t)uv; }
            else if (strcmp(suf, "attention.kv_lora_rank") == 0)   { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.kv_lora_rank = (uint32_t)uv; }
            else if (strcmp(suf, "attention.sliding_window") == 0) { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.swa_window = (uint32_t)uv; }
            else if (strcmp(suf, "attention.shared_kv_layers") == 0) { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.shared_kv_layers = (uint32_t)uv; }
            else if (strcmp(suf, "attention.sliding_window_pattern") == 0 && vt == 9) {
                uint32_t et = 0; uint64_t cnt = 0;
                if (r_u32(&r, &et) || r_u64(&r, &cnt)) goto fail;
                g->hp.has_swa_pattern = 1;
                for (uint64_t k = 0; k < cnt; k++) {
                    uint64_t v = 0;
                    if (read_uint_val(&r, et, &v)) goto fail;
                    if (k < STRIX_MAX_LAYERS) g->hp.swa_pattern[k] = (uint8_t)(v ? 1 : 0);
                }
            }
            else if (strcmp(suf, "rope.dimension_count") == 0)     { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.rope_dim = (uint32_t)uv; }
            else if (strcmp(suf, "rope.dimension_count_swa") == 0) { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.rope_dim_swa = (uint32_t)uv; }
            else if (strcmp(suf, "rope.freq_base") == 0)           { if (read_float_val(&r, vt, &fv)) goto fail; g->hp.rope_base = fv; }
            else if (strcmp(suf, "rope.freq_base_swa") == 0)       { if (read_float_val(&r, vt, &fv)) goto fail; g->hp.rope_base_swa = fv; }
            else if (strcmp(suf, "attention.layer_norm_rms_epsilon") == 0) { if (read_float_val(&r, vt, &fv)) goto fail; g->hp.rms_eps = fv; }
            else if (strcmp(suf, "final_logit_softcapping") == 0)  { if (read_float_val(&r, vt, &fv)) goto fail; g->hp.final_logit_softcap = fv; }
            else if (strcmp(suf, "leading_dense_block_count") == 0){ if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.n_dense_lead = (uint32_t)uv; }
            else if (strcmp(suf, "expert_count") == 0)             { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.n_expert = (uint32_t)uv; }
            else if (strcmp(suf, "expert_used_count") == 0)        { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.n_expert_used = (uint32_t)uv; }
            else if (strcmp(suf, "expert_feed_forward_length") == 0 && vt != 9) { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.n_ff_exp = (uint32_t)uv; }
            else if (strcmp(suf, "expert_shared_count") == 0)      { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.n_expert_shared = (uint32_t)uv; }
            else if (strcmp(suf, "expert_gating_func") == 0)       { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.expert_gating_func = (uint32_t)uv; }
            else if (strcmp(suf, "expert_weights_scale") == 0)     { if (read_float_val(&r, vt, &fv)) goto fail; g->hp.expert_weight_scale = fv; }
            else if (strcmp(suf, "expert_weights_norm") == 0)      { if (read_uint_val(&r, vt, &uv)) goto fail; g->hp.expert_weights_norm = (int)uv; }
            else { if (skip_val(&r, vt) != 0) goto fail; }
        } else {
            if (skip_val(&r, vt) != 0) goto fail;
        }
    }

    // Resolve tokenizer defaults matching llama.cpp (llama-vocab.cpp)
    if (strcmp(g->hp.tok_model, "llama") == 0) {
        if (!g->hp.has_bos_id && g->vocab_len > 1) { g->hp.bos_token_id = 1; g->hp.has_bos_id = 1; }
        if (!g->hp.has_eos_id && g->vocab_len > 2) { g->hp.eos_token_id = 2; g->hp.has_eos_id = 1; }
    } else if (strcmp(g->hp.tok_model, "gpt2") == 0) {
        if (!g->hp.has_bos_id &&
            strcmp(g->hp.tok_pre, "glm4") != 0 &&
            strcmp(g->hp.tok_pre, "glm5") != 0 &&
            strcmp(g->hp.tok_pre, "chatglm-bpe") != 0 &&
            g->vocab_len > 11) {
            g->hp.bos_token_id = 11;
            g->hp.has_bos_id = 1;
        }
        if (!g->hp.has_eos_id && g->vocab_len > 11) {
            g->hp.eos_token_id = 11;
            g->hp.has_eos_id = 1;
        }
    }
    if (g->hp.add_bos < 0) {
        g->hp.add_bos = default_add_bos_for(g->hp.tok_model, g->hp.tok_pre);
    }
    if (strcmp(g->hp.tok_model, "gemma4") == 0 || strcmp(g->hp.tok_pre, "gemma4") == 0) {
        g->hp.add_bos = 1;
    }
    if (g->hp.ignore_merges < 0) {
        g->hp.ignore_merges = default_ignore_merges_for(g->hp.tok_pre);
    }

    // Fill architecture hparam defaults when omitted
    if (g->hp.n_head_kv == 0) g->hp.n_head_kv = g->hp.n_head;
    if (g->hp.head_dim == 0 && g->hp.n_head > 0) g->hp.head_dim = g->hp.n_embd / g->hp.n_head;
    if (g->hp.value_dim == 0) g->hp.value_dim = g->hp.head_dim;
    if (g->hp.rope_dim == 0)  g->hp.rope_dim  = g->hp.head_dim;

    g->n_tensors = (uint32_t)n_tensors;
    g->tensors = (strix_gguf_tensor *)calloc(n_tensors ? (size_t)n_tensors : 1, sizeof(strix_gguf_tensor));
    if (!g->tensors) goto fail;
    for (uint64_t i = 0; i < n_tensors; i++) {
        strix_gguf_tensor *t = &g->tensors[i];
        if (r_str_buf(&r, t->name, sizeof(t->name)) || r_u32(&r, &t->n_dims) || t->n_dims > 4) goto fail;
        uint64_t ne = 1;
        for (uint32_t d = 0; d < t->n_dims; d++) {
            if (r_u64(&r, &t->dims[d])) goto fail;
            ne *= t->dims[d];
        }
        if (r_u32(&r, &t->type) || r_u64(&r, &t->offset)) goto fail;
        t->nbytes = tensor_nbytes(t->type, ne);
    }

    uint64_t pos = (uint64_t)(r.p - g->mmap_base);
    uint64_t align = g->alignment ? g->alignment : 32;
    g->data_offset = (pos + align - 1) & ~(align - 1);

    if (header_only_no_full_mmap) {
        munmap(g->mmap_base, map_len);
        g->mmap_base = NULL; // Keep fd open for zero-OOM pread + POSIX_FADV_DONTNEED streaming!
    }
    return 0;

fail:
    munmap(base, map_len);
    g->mmap_base = NULL;
    strix_gguf_close(g);
    return -1;
}

void strix_gguf_close(strix_gguf_file *g) {
    if (!g) return;
    if (g->vocab_arena) {
        free(g->vocab_arena);
    } else if (g->vocab) {
        for (uint32_t i = 0; i < g->vocab_len; i++) free(g->vocab[i]);
    }
    free(g->vocab);

    if (g->merges_arena) {
        free(g->merges_arena);
    } else if (g->merges) {
        for (uint32_t i = 0; i < g->merges_len; i++) free(g->merges[i]);
    }
    free(g->merges);

    free(g->tok_scores);
    free(g->tok_types);
    free(g->chat_template);
    free(g->tensors);

    if (g->mmap_base && g->mmap_base != MAP_FAILED) munmap(g->mmap_base, g->file_size);
    if (g->fd >= 0) close(g->fd);
    memset(g, 0, sizeof(*g));
    g->fd = -1;
}

const strix_gguf_tensor *strix_gguf_find(const strix_gguf_file *g, const char *name) {
    for (uint32_t i = 0; i < g->n_tensors; i++) {
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    }
    return NULL;
}

const void *strix_gguf_tensor_ptr(const strix_gguf_file *g, const strix_gguf_tensor *t) {
    return g->mmap_base ? (g->mmap_base + g->data_offset + t->offset) : NULL;
}
