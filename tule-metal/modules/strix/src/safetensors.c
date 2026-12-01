#define _GNU_SOURCE
#include "strix_safetensors.h"

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define STRIX_ST_LAZY_MMAP_MAX_BYTES (64ULL * 1024ULL * 1024ULL)
#define STRIX_ST_MAX_HDR_BYTES       (128ULL * 1024ULL * 1024ULL)

static int st_pread_full(int fd, void *buf, size_t nbytes, uint64_t offset) {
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

static uint32_t parse_st_dtype(const char *s) {
    if (strcmp(s, "BF16") == 0)    return 30;
    if (strcmp(s, "F16")  == 0)    return 1;
    if (strcmp(s, "F32")  == 0)    return 0;
    if (strcmp(s, "I8")   == 0)    return 24;
    if (strcmp(s, "U8")   == 0)    return 25;
    if (strcmp(s, "I32")  == 0)    return 26;
    if (strcmp(s, "I64")  == 0)    return 27;
    if (strncmp(s, "F8_E4M3", 7) == 0) return 40;
    return 999;
}

static const char *skip_ws(const char *p) {
    while (*p && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) p++;
    return p;
}

static const char *parse_json_str(const char *p, char *out, size_t cap) {
    p = skip_ws(p);
    if (*p != '"') return NULL;
    p++;
    size_t i = 0;
    while (*p && *p != '"') {
        if (*p == '\\' && p[1]) p++;
        if (i + 1 < cap) out[i++] = *p;
        p++;
    }
    if (cap > 0) out[i] = '\0';
    return (*p == '"') ? (p + 1) : NULL;
}

static const char *skip_json_val(const char *p) {
    p = skip_ws(p);
    if (*p == '"') {
        p++;
        while (*p && *p != '"') { if (*p == '\\' && p[1]) p++; p++; }
        return *p ? p + 1 : p;
    }
    if (*p == '{' || *p == '[') {
        char open = *p, close = (open == '{') ? '}' : ']';
        int depth = 1;
        p++;
        while (*p && depth > 0) {
            if (*p == '"') {
                p++;
                while (*p && *p != '"') { if (*p == '\\' && p[1]) p++; p++; }
                if (*p) p++;
                continue;
            }
            if (*p == open) depth++;
            else if (*p == close) depth--;
            p++;
        }
        return p;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']') p++;
    return p;
}

// ============================================================================
// Hugging Face -> Canonical GGUF Tensor Name Mapper
// ============================================================================

static int write_gguf_out(char *dst, size_t cap, const char *s) {
    int n = snprintf(dst, cap, "%s", s);
    return (n > 0 && (size_t)n < cap) ? 0 : -1;
}

int strix_hf_tensor_to_gguf(const char *hf_name, char *gguf_name, size_t cap) {
    if (!hf_name || !gguf_name || cap == 0) return -1;
    gguf_name[0] = '\0';

    const char *s = hf_name;
    // Strip multimodal wrapper prefixes (e.g., Gemma 3/4, Qwen-VL, Llama-Vision)
    if (strncmp(s, "language_model.", 15) == 0) s += 15;
    if (strncmp(s, "model.language_model.", 21) == 0) {
        // Normalize "model.language_model.X" -> treat remainder after "model.language_model." as under "model."
        s += 21;
        if (strcmp(s, "embed_tokens.weight") == 0) return write_gguf_out(gguf_name, cap, "token_embd.weight");
        if (strcmp(s, "norm.weight") == 0)         return write_gguf_out(gguf_name, cap, "output_norm.weight");
    }

    // 1. Top-level global tensors
    if (strcmp(s, "model.embed_tokens.weight") == 0 ||
        strcmp(s, "transformer.wte.weight") == 0 ||
        strcmp(s, "embed_tokens.weight") == 0) {
        return write_gguf_out(gguf_name, cap, "token_embd.weight");
    }
    if (strcmp(s, "lm_head.weight") == 0 ||
        strcmp(s, "model.lm_head.weight") == 0) {
        return write_gguf_out(gguf_name, cap, "output.weight");
    }
    if (strcmp(s, "model.norm.weight") == 0 ||
        strcmp(s, "transformer.ln_f.weight") == 0) {
        return write_gguf_out(gguf_name, cap, "output_norm.weight");
    }
    if (strcmp(s, "model.norm.bias") == 0 ||
        strcmp(s, "transformer.ln_f.bias") == 0) {
        return write_gguf_out(gguf_name, cap, "output_norm.bias");
    }
    if (strcmp(s, "model.rotary_emb.inv_freq") == 0) {
        return write_gguf_out(gguf_name, cap, "rope_freqs.weight");
    }

    // 2. Per-layer tensors: model.layers.<L>.<rest> or layers.<L>.<rest> or transformer.h.<L>.<rest>
    const char *lp = NULL;
    if (strncmp(s, "model.layers.", 13) == 0)      lp = s + 13;
    else if (strncmp(s, "layers.", 7) == 0)        lp = s + 7;
    else if (strncmp(s, "transformer.h.", 14) == 0) lp = s + 14;
    if (!lp || !isdigit((unsigned char)*lp)) return -1;

    char *endp = NULL;
    unsigned long layer_ul = strtoul(lp, &endp, 10);
    if (!endp || *endp != '.') return -1;
    uint32_t l = (uint32_t)layer_ul;
    const char *rest = endp + 1;

    // Extract parameter suffix (.weight, .bias, .scale, .weight_scale) where applicable
    static const struct { const char *hf; const char *gguf; } exact_layer_map[] = {
        // Norms (Llama / Qwen / DeepSeek / GLM / Mixtral / Gemma 4)
        { "input_layernorm.weight",              "attn_norm.weight" },
        { "input_layernorm.bias",                "attn_norm.bias" },
        { "post_attention_layernorm.weight",     "ffn_norm.weight" },
        { "post_attention_layernorm.bias",       "ffn_norm.bias" },
        { "pre_feedforward_layernorm.weight",    "ffn_norm.weight" },
        { "post_attention_norm.weight",          "post_attention_norm.weight" },
        { "post_feedforward_layernorm.weight",   "post_ffw_norm.weight" },
        { "post_feedforward_layernorm_1.weight", "post_ffw_norm_1.weight" },
        { "pre_feedforward_layernorm_2.weight",  "pre_ffw_norm_2.weight" },
        { "post_feedforward_layernorm_2.weight", "post_ffw_norm_2.weight" },
        { "layer_scalar",                        "layer_output_scale.weight" },
        { "layer_output_scale.weight",           "layer_output_scale.weight" },

        // GQA / MHA Self-Attention
        { "self_attn.q_proj.weight",             "attn_q.weight" },
        { "self_attn.q_proj.bias",               "attn_q.bias" },
        { "self_attn.k_proj.weight",             "attn_k.weight" },
        { "self_attn.k_proj.bias",               "attn_k.bias" },
        { "self_attn.v_proj.weight",             "attn_v.weight" },
        { "self_attn.v_proj.bias",               "attn_v.bias" },
        { "self_attn.o_proj.weight",             "attn_output.weight" },
        { "self_attn.o_proj.bias",               "attn_output.bias" },
        { "self_attn.qkv_proj.weight",           "attn_qkv.weight" },
        { "self_attn.qkv_proj.bias",             "attn_qkv.bias" },
        { "self_attn.q_norm.weight",             "attn_q_norm.weight" },
        { "self_attn.q_layernorm.weight",        "attn_q_norm.weight" },
        { "self_attn.k_norm.weight",             "attn_k_norm.weight" },
        { "self_attn.k_layernorm.weight",        "attn_k_norm.weight" },
        { "self_attn.rotary_emb.inv_freq",       "rope_freqs.weight" },

        // MLA (DeepSeek-V2/V3 / GLM-4-MoE-Lite)
        { "self_attn.q_a_proj.weight",           "attn_q_a.weight" },
        { "self_attn.q_a_layernorm.weight",      "attn_q_a_norm.weight" },
        { "self_attn.q_b_proj.weight",           "attn_q_b.weight" },
        { "self_attn.kv_a_proj_with_mqa.weight", "attn_kv_a_mqa.weight" },
        { "self_attn.kv_a_layernorm.weight",     "attn_kv_a_norm.weight" },
        { "self_attn.kv_b_proj.weight",          "attn_kv_b.weight" },
        { "self_attn.k_b_proj.weight",           "attn_k_b.weight" },
        { "self_attn.v_b_proj.weight",           "attn_v_b.weight" },

        // Dense MLP
        { "mlp.gate_proj.weight",                "ffn_gate.weight" },
        { "mlp.gate_proj.bias",                  "ffn_gate.bias" },
        { "mlp.up_proj.weight",                  "ffn_up.weight" },
        { "mlp.up_proj.bias",                    "ffn_up.bias" },
        { "mlp.down_proj.weight",                "ffn_down.weight" },
        { "mlp.down_proj.bias",                  "ffn_down.bias" },
        { "mlp.gate_up_proj.weight",             "ffn_up.weight" },

        // MoE Router & Bias / Scales
        { "mlp.gate.weight",                     "ffn_gate_inp.weight" },
        { "mlp.gate.bias",                       "exp_probs_b.bias" },
        { "mlp.gate.e_score_correction_bias",    "exp_probs_b.bias" },
        { "mlp.gate.scale",                      "ffn_gate_inp.scale" },
        { "block_sparse_moe.gate.weight",        "ffn_gate_inp.weight" },
        { "moe.router.weight",                   "ffn_gate_inp.weight" },
        { "moe.router.scale",                    "ffn_gate_inp.scale" },

        // Fused 3D MoE Experts (Qwen3-MoE / Gemma-4 / GPT-OSS)
        { "mlp.experts.gate_up_proj",            "ffn_gate_up_exps.weight" },
        { "mlp.experts.gate_up_proj.weight",     "ffn_gate_up_exps.weight" },
        { "mlp.experts.gate_proj",               "ffn_gate_exps.weight" },
        { "mlp.experts.gate_proj.weight",        "ffn_gate_exps.weight" },
        { "mlp.experts.up_proj",                 "ffn_up_exps.weight" },
        { "mlp.experts.up_proj.weight",          "ffn_up_exps.weight" },
        { "mlp.experts.down_proj",               "ffn_down_exps.weight" },
        { "mlp.experts.down_proj.weight",        "ffn_down_exps.weight" },
        { "mlp.experts.down_proj.scale",         "ffn_down_exps.scale" },

        // Shared Experts (DeepSeek / Qwen2-MoE / GLM-4-MoE)
        { "mlp.shared_experts.gate_proj.weight", "ffn_gate_shexp.weight" },
        { "mlp.shared_experts.up_proj.weight",   "ffn_up_shexp.weight" },
        { "mlp.shared_experts.down_proj.weight", "ffn_down_shexp.weight" },
        { "mlp.shared_expert.gate_proj.weight",  "ffn_gate_shexp.weight" },
        { "mlp.shared_expert.up_proj.weight",    "ffn_up_shexp.weight" },
        { "mlp.shared_expert.down_proj.weight",  "ffn_down_shexp.weight" },
        { "mlp.shared_expert_gate.weight",       "ffn_gate_inp_shexp.weight" },
    };

    for (size_t i = 0; i < sizeof(exact_layer_map) / sizeof(exact_layer_map[0]); i++) {
        if (strcmp(rest, exact_layer_map[i].hf) == 0) {
            int n = snprintf(gguf_name, cap, "blk.%u.%s", l, exact_layer_map[i].gguf);
            return (n > 0 && (size_t)n < cap) ? 0 : -1;
        }
    }

    // Per-expert unmerged HF tensors: mlp.experts.<E>.{gate,up,down}_proj.weight or block_sparse_moe.experts.<E>.{w1,w3,w2}.weight
    const char *ep = NULL;
    if (strncmp(rest, "mlp.experts.", 12) == 0)                  ep = rest + 12;
    else if (strncmp(rest, "block_sparse_moe.experts.", 25) == 0) ep = rest + 25;
    if (ep && isdigit((unsigned char)*ep)) {
        char *eend = NULL;
        unsigned long eid = strtoul(ep, &eend, 10);
        if (eend && *eend == '.') {
            const char *erest = eend + 1;
            const char *gsub = NULL;
            if (strcmp(erest, "gate_proj.weight") == 0 || strcmp(erest, "w1.weight") == 0)      gsub = "ffn_gate";
            else if (strcmp(erest, "up_proj.weight") == 0 || strcmp(erest, "w3.weight") == 0)   gsub = "ffn_up";
            else if (strcmp(erest, "down_proj.weight") == 0 || strcmp(erest, "w2.weight") == 0) gsub = "ffn_down";
            if (gsub) {
                int n = snprintf(gguf_name, cap, "blk.%u.%s.%lu.weight", l, gsub, eid);
                return (n > 0 && (size_t)n < cap) ? 0 : -1;
            }
        }
    }

    return -1;
}

// ============================================================================
// Zero-Full-mmap Shard Header Parser & Config Parser
// ============================================================================

static int add_shard_file(strix_safetensors_dir *st, const char *filepath, uint32_t shard_idx, uint32_t *t_cap) {
    int fd = open(filepath, O_RDONLY | O_CLOEXEC);
    if (fd < 0) { perror(filepath); return -1; }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || sb.st_size < 8) { close(fd); return -1; }

    // Read ONLY the 8-byte header size + JSON header via pread (NO full-shard mmap!)
    uint64_t hdr_len = 0;
    if (st_pread_full(fd, &hdr_len, 8, 0) != 0 ||
        hdr_len == 0 ||
        hdr_len > STRIX_ST_MAX_HDR_BYTES ||
        8ULL + hdr_len > (uint64_t)sb.st_size) {
        close(fd);
        return -1;
    }

    char *hdr = (char *)malloc((size_t)hdr_len + 1);
    if (!hdr) { close(fd); return -1; }
    if (st_pread_full(fd, hdr, (size_t)hdr_len, 8) != 0) {
        free(hdr);
        close(fd);
        return -1;
    }
    hdr[hdr_len] = '\0';

    st->shards[shard_idx] = (strix_st_shard){
        .fd          = fd,
        .mmap_base   = NULL,
        .file_size   = (size_t)sb.st_size,
        .data_offset = 8ULL + hdr_len,
    };

    const char *p = skip_ws(hdr);
    if (*p != '{') { free(hdr); close(fd); st->shards[shard_idx].fd = -1; return -1; }
    p++;
    char key[160];
    while (*p) {
        p = skip_ws(p);
        if (*p == '}' || !*p) break;
        if (*p == ',') { p++; continue; }
        p = parse_json_str(p, key, sizeof(key));
        if (!p) break;
        p = skip_ws(p);
        if (*p != ':') break;
        p = skip_ws(p + 1);

        if (strcmp(key, "__metadata__") == 0 || *p != '{') {
            p = skip_json_val(p);
            continue;
        }

        const char *obj_end = skip_json_val(p);
        char dtype_s[32] = {0};
        uint64_t shape_hf[4] = {1, 1, 1, 1};
        uint32_t nd = 0;
        uint64_t off0 = 0, off1 = 0;

        const char *q = p + 1;
        while (q < obj_end && *q && *q != '}') {
            q = skip_ws(q);
            if (*q == ',') { q++; continue; }
            char fkey[64];
            q = parse_json_str(q, fkey, sizeof(fkey));
            if (!q) break;
            q = skip_ws(q);
            if (*q == ':') q++;
            q = skip_ws(q);
            if (strcmp(fkey, "dtype") == 0) {
                q = parse_json_str(q, dtype_s, sizeof(dtype_s));
            } else if (strcmp(fkey, "shape") == 0 && *q == '[') {
                q++;
                while (*q && *q != ']') {
                    q = skip_ws(q);
                    if (*q == ',') { q++; continue; }
                    if (*q == ']') break;
                    char *e = NULL;
                    uint64_t v = strtoull(q, &e, 10);
                    if (e == q) break;
                    if (nd < 4) shape_hf[nd++] = v;
                    q = e;
                }
                if (*q == ']') q++;
            } else if (strcmp(fkey, "data_offsets") == 0 && *q == '[') {
                q++;
                char *e = NULL;
                off0 = strtoull(q, &e, 10);
                q = skip_ws(e);
                if (*q == ',') q++;
                off1 = strtoull(q, &e, 10);
                q = strchr(e, ']');
                if (q) q++;
            } else {
                q = skip_json_val(q);
            }
        }

        if (st->n_tensors == *t_cap) {
            uint32_t nc = (*t_cap == 0) ? 256 : (*t_cap * 2);
            strix_st_tensor *nt = (strix_st_tensor *)realloc(st->tensors, nc * sizeof(strix_st_tensor));
            if (!nt) { free(hdr); return -1; }
            st->tensors = nt;
            *t_cap = nc;
        }
        strix_st_tensor *t = &st->tensors[st->n_tensors++];
        memset(t, 0, sizeof(*t));
        snprintf(t->name, sizeof(t->name), "%s", key);
        (void)strix_hf_tensor_to_gguf(key, t->gguf_name, sizeof(t->gguf_name));
        t->dtype = parse_st_dtype(dtype_s);
        t->n_dims = nd;
        // Reverse HF row-major [N, K] -> GGUF convention dims[0]=K, dims[1]=N!
        for (uint32_t d = 0; d < nd; d++) t->dims[d] = shape_hf[nd - 1 - d];
        t->shard_idx  = shard_idx;
        t->data_start = off0;
        t->data_end   = off1;
        p = obj_end;
    }
    free(hdr);
    return 0;
}

// Finds `"key" : <val>` outside of string values and returns pointer to `<val>`
static const char *find_json_key_val(const char *js, const char *key) {
    size_t klen = strlen(key);
    const char *p = js;
    while (*p) {
        if (*p == '"') {
            const char *s_start = p + 1;
            p++;
            while (*p && *p != '"') {
                if (*p == '\\' && p[1]) p++;
                p++;
            }
            size_t slen = (size_t)(p - s_start);
            if (*p == '"') p++;
            const char *after = skip_ws(p);
            if (*after == ':' && slen == klen && strncmp(s_start, key, klen) == 0) {
                return skip_ws(after + 1);
            }
            continue;
        }
        p++;
    }
    return NULL;
}

static int json_get_u32(const char *js, const char *key, uint32_t *out) {
    const char *v = find_json_key_val(js, key);
    if (!v || !isdigit((unsigned char)*v)) return 0;
    *out = (uint32_t)strtoul(v, NULL, 10);
    return 1;
}

static int json_get_bool(const char *js, const char *key, int *out) {
    const char *v = find_json_key_val(js, key);
    if (!v) return 0;
    if (strncmp(v, "true", 4) == 0 || *v == '1')  { *out = 1; return 1; }
    if (strncmp(v, "false", 5) == 0 || *v == '0') { *out = 0; return 1; }
    return 0;
}

static void parse_hf_config_json(strix_safetensors_dir *st, const char *cfg_path) {
    FILE *f = fopen(cfg_path, "rb");
    if (!f) return;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 4 * 1024 * 1024) { fclose(f); return; }
    char *js = (char *)malloc((size_t)sz + 1);
    if (!js) { fclose(f); return; }
    if (fread(js, 1, (size_t)sz, f) != (size_t)sz) { free(js); fclose(f); return; }
    js[sz] = '\0';
    fclose(f);

    st->rms_norm_eps = 1e-6f;
    st->rope_theta   = 10000.0f;

    (void)json_get_u32(js, "hidden_size",             &st->hidden_size);
    (void)json_get_u32(js, "num_hidden_layers",       &st->num_hidden_layers);
    (void)json_get_u32(js, "num_attention_heads",     &st->num_attention_heads);
    (void)json_get_u32(js, "num_key_value_heads",     &st->num_key_value_heads);
    (void)json_get_u32(js, "head_dim",                &st->head_dim);
    (void)json_get_u32(js, "intermediate_size",       &st->intermediate_size);
    (void)json_get_u32(js, "vocab_size",              &st->vocab_size);
    (void)json_get_bool(js, "tie_word_embeddings",    &st->tie_word_embeddings);

    if (!json_get_u32(js, "num_experts", &st->num_experts)) {
        if (!json_get_u32(js, "num_local_experts", &st->num_experts)) {
            (void)json_get_u32(js, "n_routed_experts", &st->num_experts);
        }
    }
    if (!json_get_u32(js, "num_experts_per_tok", &st->num_experts_per_tok)) {
        (void)json_get_u32(js, "num_selected_experts", &st->num_experts_per_tok);
    }
    (void)json_get_u32(js, "moe_intermediate_size",   &st->moe_intermediate_size);
    (void)json_get_u32(js, "sliding_window",          &st->sliding_window);
    (void)json_get_u32(js, "max_position_embeddings", &st->max_position_embeddings);

    const char *mt = find_json_key_val(js, "model_type");
    if (mt) (void)parse_json_str(mt, st->model_type, sizeof(st->model_type));

    const char *re = find_json_key_val(js, "rms_norm_eps");
    if (re) st->rms_norm_eps = strtof(re, NULL);
    const char *rt = find_json_key_val(js, "rope_theta");
    if (rt && (*rt == '-' || *rt == '+' || isdigit((unsigned char)*rt))) st->rope_theta = strtof(rt, NULL);

    if (st->num_key_value_heads == 0) st->num_key_value_heads = st->num_attention_heads;
    if (st->head_dim == 0 && st->num_attention_heads > 0) st->head_dim = st->hidden_size / st->num_attention_heads;
    free(js);
}

static int open_from_index_json(strix_safetensors_dir *st, const char *dir_path, const char *idx_path, uint32_t *t_cap) {
    FILE *f = fopen(idx_path, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > 16 * 1024 * 1024) { fclose(f); return -1; }
    char *js = (char *)malloc((size_t)sz + 1);
    if (!js) { fclose(f); return -1; }
    if (fread(js, 1, (size_t)sz, f) != (size_t)sz) { free(js); fclose(f); return -1; }
    js[sz] = '\0';
    fclose(f);

    const char *wm = find_json_key_val(js, "weight_map");
    if (!wm || *wm != '{') { free(js); return -1; }

    char (*shard_names)[256] = NULL;
    uint32_t n_sh = 0, cap_sh = 0;
    const char *p = wm + 1;
    char tkey[256], sfile[256];
    while (*p) {
        p = skip_ws(p);
        if (*p == '}' || !*p) break;
        if (*p == ',') { p++; continue; }
        p = parse_json_str(p, tkey, sizeof(tkey));
        if (!p) break;
        p = skip_ws(p);
        if (*p != ':') break;
        p = parse_json_str(p + 1, sfile, sizeof(sfile));
        if (!p) break;

        int seen = 0;
        for (uint32_t i = 0; i < n_sh; i++) {
            if (strcmp(shard_names[i], sfile) == 0) { seen = 1; break; }
        }
        if (!seen) {
            if (n_sh == cap_sh) {
                cap_sh = cap_sh ? cap_sh * 2 : 16;
                void *nn = realloc(shard_names, cap_sh * sizeof(*shard_names));
                if (!nn) { free(shard_names); free(js); return -1; }
                shard_names = nn;
            }
            snprintf(shard_names[n_sh++], 256, "%s", sfile);
        }
    }
    free(js);
    if (n_sh == 0) { free(shard_names); return -1; }

    st->n_shards = n_sh;
    st->shards = (strix_st_shard *)calloc(n_sh, sizeof(strix_st_shard));
    for (uint32_t i = 0; i < n_sh; i++) st->shards[i].fd = -1;

    char pbuf[768];
    for (uint32_t i = 0; i < n_sh; i++) {
        snprintf(pbuf, sizeof(pbuf), "%s/%s", dir_path, shard_names[i]);
        if (add_shard_file(st, pbuf, i, t_cap) != 0) {
            free(shard_names);
            strix_safetensors_close(st);
            return -1;
        }
    }
    free(shard_names);
    return 0;
}

int strix_safetensors_open(strix_safetensors_dir *st, const char *path_or_dir) {
    memset(st, 0, sizeof(*st));
    struct stat sb;
    if (stat(path_or_dir, &sb) != 0) return -1;

    uint32_t t_cap = 0;
    if (S_ISREG(sb.st_mode)) {
        st->n_shards = 1;
        st->shards = (strix_st_shard *)calloc(1, sizeof(strix_st_shard));
        st->shards[0].fd = -1;
        if (add_shard_file(st, path_or_dir, 0, &t_cap) != 0) {
            strix_safetensors_close(st);
            return -1;
        }
        return 0;
    }

    char pbuf[512];
    snprintf(pbuf, sizeof(pbuf), "%s/config.json", path_or_dir);
    parse_hf_config_json(st, pbuf);

    snprintf(pbuf, sizeof(pbuf), "%s/model.safetensors", path_or_dir);
    if (stat(pbuf, &sb) == 0 && S_ISREG(sb.st_mode)) {
        st->n_shards = 1;
        st->shards = (strix_st_shard *)calloc(1, sizeof(strix_st_shard));
        st->shards[0].fd = -1;
        if (add_shard_file(st, pbuf, 0, &t_cap) != 0) {
            strix_safetensors_close(st);
            return -1;
        }
        return 0;
    }

    // Prefer model.safetensors.index.json when present
    snprintf(pbuf, sizeof(pbuf), "%s/model.safetensors.index.json", path_or_dir);
    if (stat(pbuf, &sb) == 0 && S_ISREG(sb.st_mode)) {
        if (open_from_index_json(st, path_or_dir, pbuf, &t_cap) == 0) return 0;
    }

    // Check sharded model-00001-of-0000N.safetensors up to 512 shards
    for (uint32_t n = 1; n <= 512; n++) {
        snprintf(pbuf, sizeof(pbuf), "%s/model-00001-of-%05u.safetensors", path_or_dir, n);
        if (stat(pbuf, &sb) == 0) {
            st->n_shards = n;
            st->shards = (strix_st_shard *)calloc(n, sizeof(strix_st_shard));
            for (uint32_t s = 0; s < n; s++) st->shards[s].fd = -1;
            for (uint32_t s = 0; s < n; s++) {
                snprintf(pbuf, sizeof(pbuf), "%s/model-%05u-of-%05u.safetensors", path_or_dir, s + 1, n);
                if (add_shard_file(st, pbuf, s, &t_cap) != 0) {
                    strix_safetensors_close(st);
                    return -1;
                }
            }
            return 0;
        }
    }
    return -1;
}

void strix_safetensors_close(strix_safetensors_dir *st) {
    if (st->shards) {
        for (uint32_t i = 0; i < st->n_shards; i++) {
            if (st->shards[i].mmap_base && st->shards[i].mmap_base != MAP_FAILED)
                munmap(st->shards[i].mmap_base, st->shards[i].file_size);
            if (st->shards[i].fd >= 0) close(st->shards[i].fd);
        }
        free(st->shards);
    }
    free(st->tensors);
    memset(st, 0, sizeof(*st));
}

const strix_st_tensor *strix_safetensors_find(const strix_safetensors_dir *st, const char *name) {
    if (!st || !name) return NULL;
    for (uint32_t i = 0; i < st->n_tensors; i++) {
        if (strcmp(st->tensors[i].name, name) == 0) return &st->tensors[i];
    }
    for (uint32_t i = 0; i < st->n_tensors; i++) {
        if (st->tensors[i].gguf_name[0] && strcmp(st->tensors[i].gguf_name, name) == 0) return &st->tensors[i];
    }
    return NULL;
}

const void *strix_safetensors_ptr(const strix_safetensors_dir *st, const strix_st_tensor *t) {
    if (!st || !t || t->shard_idx >= st->n_shards) return NULL;
    strix_st_shard *sh = &st->shards[t->shard_idx];
    if (!sh->mmap_base) {
        if (sh->file_size > STRIX_ST_LAZY_MMAP_MAX_BYTES) {
            fprintf(stderr, "[strix-safetensors] Refusing full mmap on %.2f MiB shard (> 64 MiB); use strix_safetensors_upload_tensor()!\n",
                    sh->file_size / (1024.0 * 1024.0));
            return NULL;
        }
        void *base = mmap(NULL, sh->file_size, PROT_READ, MAP_PRIVATE, sh->fd, 0);
        if (base == MAP_FAILED) return NULL;
        sh->mmap_base = (uint8_t *)base;
    }
    return sh->mmap_base + sh->data_offset + t->data_start;
}

int strix_safetensors_upload_tensor(
    const strix_safetensors_dir *st,
    const strix_st_tensor *t,
    strix_massive_ctx *mc,
    int allow_host_spill,
    void **d_out_gpu_ptr,
    int *out_in_host)
{
    if (!st || !t || !d_out_gpu_ptr || t->shard_idx >= st->n_shards || t->data_end <= t->data_start) return -1;
    const strix_st_shard *sh = &st->shards[t->shard_idx];
    size_t nbytes = (size_t)(t->data_end - t->data_start);
    uint64_t off  = sh->data_offset + t->data_start;
    if (off + nbytes > sh->file_size) return -1;
    return strix_massive_upload_raw(mc, sh->fd, off, nbytes, allow_host_spill, d_out_gpu_ptr, out_in_host);
}

int strix_safetensors_read_tensor(
    const strix_safetensors_dir *st,
    const strix_st_tensor *t,
    void *dst,
    size_t nbytes)
{
    if (!st || !t || !dst || t->shard_idx >= st->n_shards) return -1;
    size_t avail = (size_t)(t->data_end - t->data_start);
    if (nbytes > avail) return -1;
    const strix_st_shard *sh = &st->shards[t->shard_idx];
    return st_pread_full(sh->fd, dst, nbytes, sh->data_offset + t->data_start);
}
