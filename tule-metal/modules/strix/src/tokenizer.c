#define _GNU_SOURCE
#include "strix_tokenizer.h"
#include "uc_table.inc"

#include <ctype.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Per-token O(1) flags stored in tok->tok_flags[id]
#define STRIX_TF_EOG          (1u << 0)
#define STRIX_TF_CONTROL_UNK  (1u << 1)
#define STRIX_TF_USER_DEFINED (1u << 2)
#define STRIX_TF_UNUSED       (1u << 3)
#define STRIX_TF_BYTE         (1u << 4)

// Unicode category nibble values in k_unicode_ranges[] (entry = (cp_start << 4) | cat)
#define UC_OTHER 0x01u
#define UC_NUM   0x02u
#define UC_LET   0x04u
#define UC_MARK  0x08u
#define UC_WS    0x10u

#define UC_OUT_OF_RANGE 0xFFFFFFFFu

static inline int uc_is_whitespace(uint32_t cp) {
    if (cp <= 0x20u) return cp == 0x20u || (cp >= 0x09u && cp <= 0x0Du);
    if (cp <= 0xA0u) return cp == 0x85u || cp == 0xA0u;
    if (cp < 0x1680u) return 0;
    if (cp == 0x1680u) return 1;
    if (cp >= 0x2000u && cp <= 0x200Au) return 1;
    return cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u;
}

static inline uint32_t uc_flags(uint32_t cp) {
    if (cp < 0x80u) {
        if (cp >= '0' && cp <= '9') return UC_NUM;
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return UC_LET;
        if (cp == 0x20u || (cp >= 0x09u && cp <= 0x0Du)) return UC_OTHER | UC_WS;
        return UC_OTHER;
    }
    if (cp >= 0x110000u) return 0u;

    uint32_t lo = 0, hi = 1903;
    while (lo < hi) {
        uint32_t mid = (lo + hi + 1u) >> 1;
        if ((k_unicode_ranges[mid] >> 4) <= cp) lo = mid;
        else hi = mid - 1u;
    }
    uint32_t f = k_unicode_ranges[lo] & 0xFu;
    if (uc_is_whitespace(cp)) f |= UC_WS;
    return f;
}

static inline uint32_t ascii_tolower_cp(uint32_t cp) {
    return (cp >= 'A' && cp <= 'Z') ? (cp + 32u) : cp;
}

static inline size_t utf8_head_len(uint8_t b) {
    static const uint8_t k_len[16] = { 1,1,1,1, 1,1,1,1, 1,1,1,1, 2,2,3,4 };
    return k_len[b >> 4];
}

static inline size_t cp_to_utf8(uint32_t cp, char out[4]) {
    if (cp <= 0x7Fu) {
        out[0] = (char)cp;
        return 1;
    }
    if (cp <= 0x7FFu) {
        out[0] = (char)(0xC0u | ((cp >> 6) & 0x1Fu));
        out[1] = (char)(0x80u | (cp & 0x3Fu));
        return 2;
    }
    if (cp <= 0xFFFFu) {
        out[0] = (char)(0xE0u | ((cp >> 12) & 0x0Fu));
        out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[2] = (char)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    if (cp <= 0x10FFFFu) {
        out[0] = (char)(0xF0u | ((cp >> 18) & 0x07u));
        out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
        out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
        out[3] = (char)(0x80u | (cp & 0x3Fu));
        return 4;
    }
    out[0] = (char)0xEF; out[1] = (char)0xBF; out[2] = (char)0xBD;
    return 3;
}

// Decode UTF-8 matching llama.cpp unicode_cpts_from_utf8 (invalid byte -> U+FFFD, advance 1)
static size_t decode_utf8_cpts(const char *s, size_t len, uint32_t *out_cpts) {
    size_t n = 0, off = 0;
    const uint8_t *p = (const uint8_t *)s;
    while (off < len) {
        uint8_t b0 = p[off];
        if (!(b0 & 0x80u)) {
            out_cpts[n++] = b0;
            off += 1;
        } else if (!(b0 & 0x40u)) {
            out_cpts[n++] = 0xFFFDu;
            off += 1;
        } else if (!(b0 & 0x20u)) {
            if (off + 1 < len && (p[off + 1] & 0xC0u) == 0x80u) {
                uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(p[off + 1] & 0x3Fu);
                if (cp >= 0x80u) { out_cpts[n++] = cp; off += 2; continue; }
            }
            out_cpts[n++] = 0xFFFDu;
            off += 1;
        } else if (!(b0 & 0x10u)) {
            if (off + 2 < len && (p[off + 1] & 0xC0u) == 0x80u && (p[off + 2] & 0xC0u) == 0x80u) {
                uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) |
                              ((uint32_t)(p[off + 1] & 0x3Fu) << 6) |
                              (uint32_t)(p[off + 2] & 0x3Fu);
                if (cp >= 0x800u) { out_cpts[n++] = cp; off += 3; continue; }
            }
            out_cpts[n++] = 0xFFFDu;
            off += 1;
        } else if (!(b0 & 0x08u)) {
            if (off + 3 < len &&
                (p[off + 1] & 0xC0u) == 0x80u &&
                (p[off + 2] & 0xC0u) == 0x80u &&
                (p[off + 3] & 0xC0u) == 0x80u) {
                uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18) |
                              ((uint32_t)(p[off + 1] & 0x3Fu) << 12) |
                              ((uint32_t)(p[off + 2] & 0x3Fu) << 6) |
                              (uint32_t)(p[off + 3] & 0x3Fu);
                if (cp >= 0x10000u && cp <= 0x10FFFFu) { out_cpts[n++] = cp; off += 4; continue; }
            }
            out_cpts[n++] = 0xFFFDu;
            off += 1;
        } else {
            out_cpts[n++] = 0xFFFDu;
            off += 1;
        }
    }
    return n;
}

static inline uint64_t fnv1a_bytes(const char *s, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static inline uint64_t hash_u64_pair(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

static int32_t vocab_lookup(const strix_tokenizer *tok, const char *s, size_t len) {
    if (!tok->hash_cap) return -1;
    uint32_t mask = tok->hash_cap - 1u;
    uint32_t idx  = (uint32_t)fnv1a_bytes(s, len) & mask;
    for (uint32_t step = 0; step < tok->hash_cap; step++) {
        int32_t id = tok->hash_ids[idx];
        if (id < 0) return -1;
        if (tok->hash_lens[idx] == (uint32_t)len &&
            memcmp(tok->gguf->vocab[id], s, len) == 0) {
            return id;
        }
        idx = (idx + 1u) & mask;
    }
    return -1;
}

static inline int merge_lookup(const strix_tokenizer *tok, int32_t left_id, int32_t right_id,
                               int32_t *out_rank, int32_t *out_merged_id) {
    if (!tok->merge_hash_cap || left_id < 0 || right_id < 0) return 0;
    uint64_t key  = ((uint64_t)(uint32_t)left_id << 32) | (uint32_t)right_id;
    uint32_t mask = tok->merge_hash_cap - 1u;
    uint32_t idx  = (uint32_t)hash_u64_pair(key) & mask;
    for (uint32_t step = 0; step < tok->merge_hash_cap; step++) {
        uint64_t cur = tok->merge_keys[idx];
        if (cur == UINT64_MAX) return 0;
        if (cur == key) {
            *out_rank      = tok->merge_ranks[idx];
            *out_merged_id = tok->merge_out_ids[idx];
            return 1;
        }
        idx = (idx + 1u) & mask;
    }
    return 0;
}

static int cmp_special_desc(const void *pa, const void *pb) {
    const strix_special_tok *a = (const strix_special_tok *)pa;
    const strix_special_tok *b = (const strix_special_tok *)pb;
    if (a->len != b->len) return (a->len > b->len) ? -1 : 1;
    return (a->id < b->id) ? -1 : (a->id > b->id ? 1 : 0);
}

static void mark_first_matching(const strix_tokenizer *tok, const char * const *cands, size_t n_cands, uint8_t bits) {
    for (size_t i = 0; i < n_cands; i++) {
        int32_t id = vocab_lookup(tok, cands[i], strlen(cands[i]));
        if (id >= 0) {
            tok->tok_flags[id] |= bits;
            return;
        }
    }
}

int strix_tokenizer_init(strix_tokenizer *tok, const strix_gguf_file *g) {
    if (!tok || !g || !g->vocab || g->vocab_len == 0) return -1;
    memset(tok, 0, sizeof(*tok));
    tok->gguf = g;

    const char *tm = g->hp.tok_model;
    const char *tp = g->hp.tok_pre;

    tok->is_spm = (strcmp(tm, "llama") == 0 || (g->merges_len == 0 && strcmp(tm, "gpt2") != 0 && strcmp(tm, "gemma4") != 0)) ? 1 : 0;
    tok->is_gpt2_bpe = (!tok->is_spm &&
                        strcmp(tm, "gemma4") != 0 &&
                        strcmp(tp, "gemma4") != 0 &&
                        strcmp(tp, "sarvam-moe") != 0 &&
                        strcmp(tp, "mmbert") != 0) ? 1 : 0;
    tok->escape_whitespaces = tok->is_gpt2_bpe ? 0 : 1;

    if (tok->is_spm) {
        tok->add_space_prefix = (g->hp.add_space_prefix < 0) ? 1 : (g->hp.add_space_prefix ? 1 : 0);
    } else {
        tok->add_space_prefix = (g->hp.add_space_prefix > 0) ? 1 : 0;
    }

    tok->add_bos       = (g->hp.add_bos > 0) ? 1 : 0;
    tok->add_eos       = (g->hp.add_eos > 0) ? 1 : 0;
    tok->ignore_merges = (g->hp.ignore_merges > 0) ? 1 : 0;
    tok->bos_id        = g->hp.has_bos_id ? (int32_t)g->hp.bos_token_id : -1;
    tok->eos_id        = g->hp.has_eos_id ? (int32_t)g->hp.eos_token_id : -1;

    if (strcmp(tm, "gemma4") == 0 || strcmp(tp, "gemma4") == 0 ||
        strcmp(tp, "sarvam-moe") == 0 || strcmp(tp, "mmbert") == 0) {
        tok->pre_type = 4; // [^\n]+|[\n]+
    } else if (strcmp(tp, "qwen35") == 0) {
        tok->pre_type = 3;
    } else if (strcmp(tp, "qwen2") == 0 || strcmp(tp, "deepseek-r1-qwen") == 0 ||
               strcmp(tp, "stablelm2") == 0 || strcmp(tp, "kormo") == 0 ||
               strcmp(tp, "f2llmv2") == 0 || strcmp(tp, "hunyuan") == 0 ||
               strcmp(tp, "solar-open") == 0) {
        tok->pre_type = 2;
    } else if (strcmp(tp, "llama-bpe") == 0 || strcmp(tp, "llama3") == 0 ||
               strcmp(tp, "llama-v3") == 0 || strcmp(tp, "glm4") == 0 ||
               strcmp(tp, "glm5") == 0 || strcmp(tp, "chatglm-bpe") == 0 ||
               strcmp(tp, "dbrx") == 0 || strcmp(tp, "smaug-bpe") == 0 ||
               strcmp(tp, "falcon3") == 0 || strcmp(tp, "falcon-h1") == 0 ||
               strcmp(tp, "midm-2.0") == 0 || strcmp(tp, "jina-v5-nano") == 0 ||
               strcmp(tp, "lfm2") == 0) {
        tok->pre_type = 1;
    } else {
        tok->pre_type = 0; // gpt2
    }

    // Build GPT-2 byte <-> codepoint tables
    for (int i = 0; i < 512; i++) tok->gpt2_cp_to_byte[i] = -1;
    for (int i = 0; i < 256; i++) tok->byte_ids[i] = -1;
    uint16_t shifted = 0;
    for (int b = 0; b < 256; b++) {
        uint16_t cp;
        if ((b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)) {
            cp = (uint16_t)b;
        } else {
            cp = (uint16_t)(256u + shifted++);
        }
        tok->gpt2_byte_to_cp[b] = cp;
        tok->gpt2_cp_to_byte[cp] = (int16_t)b;
    }

    // Build open-addressed vocab hash table
    uint32_t vcap = 1u;
    while (vcap < g->vocab_len * 2u) vcap <<= 1;
    tok->hash_cap  = vcap;
    tok->hash_ids  = (int32_t *)malloc((size_t)vcap * sizeof(int32_t));
    tok->hash_lens = (uint32_t *)calloc(vcap, sizeof(uint32_t));
    tok->tok_flags = (uint8_t *)calloc(g->vocab_len, sizeof(uint8_t));
    if (!tok->hash_ids || !tok->hash_lens || !tok->tok_flags) {
        strix_tokenizer_free(tok);
        return -1;
    }
    for (uint32_t i = 0; i < vcap; i++) tok->hash_ids[i] = -1;

    uint32_t vmask = vcap - 1u;
    for (uint32_t i = 0; i < g->vocab_len; i++) {
        const char *s = g->vocab[i];
        if (!s) continue;
        size_t slen = strlen(s);
        uint32_t idx = (uint32_t)fnv1a_bytes(s, slen) & vmask;
        while (tok->hash_ids[idx] >= 0) {
            int32_t ex = tok->hash_ids[idx];
            if (tok->hash_lens[idx] == (uint32_t)slen && memcmp(g->vocab[ex], s, slen) == 0) break;
            idx = (idx + 1u) & vmask;
        }
        if (tok->hash_ids[idx] < 0) {
            tok->hash_ids[idx]  = (int32_t)i;
            tok->hash_lens[idx] = (uint32_t)slen;
        }

        int32_t tt = g->tok_types ? g->tok_types[i] : 1;
        uint8_t fl = 0;
        if (tt == 2 || tt == 3) {
            fl |= STRIX_TF_CONTROL_UNK;
            if (tt == 3 && strstr(s, "unused") != NULL) fl |= STRIX_TF_UNUSED;
        } else if (tt == 4) {
            fl |= STRIX_TF_USER_DEFINED;
        } else if (tt == 5) {
            fl |= STRIX_TF_UNUSED;
        } else if (tt == 6) {
            fl |= STRIX_TF_BYTE;
        }
        tok->tok_flags[i] = fl;
    }

    // Populate byte_ids[0..255]
    for (int b = 0; b < 256; b++) {
        if (tok->is_gpt2_bpe) {
            char u[4];
            size_t ul = cp_to_utf8(tok->gpt2_byte_to_cp[b], u);
            tok->byte_ids[b] = vocab_lookup(tok, u, ul);
        } else {
            char hex[8];
            snprintf(hex, sizeof(hex), "<0x%02X>", (unsigned)b);
            tok->byte_ids[b] = vocab_lookup(tok, hex, 6);
            if (tok->byte_ids[b] < 0 && b != 0) {
                char raw = (char)b;
                tok->byte_ids[b] = vocab_lookup(tok, &raw, 1);
            }
        }
    }

    // Apply llama-vocab.cpp canonical FIM & EOG control/EOG promotions
    static const char * const k_fim_pre[] = {
        "<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", "<｜fim▁begin｜>",
        "<PRE>", "▁<PRE>", "<|code_prefix|>", "<|prefix|>", "<|plamo:fim_prefix|>"
    };
    static const char * const k_fim_suf[] = {
        "<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", "<｜fim▁hole｜>",
        "<SUF>", "▁<SUF>", "<|code_suffix|>", "<|suffix|>", "<|plamo:fim_suffix|>"
    };
    static const char * const k_fim_mid[] = {
        "<|fim_middle|>", "<fim-middle>", "<fim_middle>", "<｜fim▁end｜>",
        "<MID>", "▁<MID>", "<|code_middle|>", "<|middle|>", "<|plamo:fim_middle|>"
    };
    static const char * const k_fim_pad[] = {
        "<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"
    };
    static const char * const k_fim_rep[] = {
        "<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"
    };
    static const char * const k_fim_sep[] = {
        "<|file_sep|>", "<|plamo:file_separator|>"
    };
    mark_first_matching(tok, k_fim_pre, sizeof(k_fim_pre)/sizeof(k_fim_pre[0]), STRIX_TF_CONTROL_UNK);
    mark_first_matching(tok, k_fim_suf, sizeof(k_fim_suf)/sizeof(k_fim_suf[0]), STRIX_TF_CONTROL_UNK);
    mark_first_matching(tok, k_fim_mid, sizeof(k_fim_mid)/sizeof(k_fim_mid[0]), STRIX_TF_CONTROL_UNK);
    mark_first_matching(tok, k_fim_pad, sizeof(k_fim_pad)/sizeof(k_fim_pad[0]), STRIX_TF_CONTROL_UNK | STRIX_TF_EOG);
    mark_first_matching(tok, k_fim_rep, sizeof(k_fim_rep)/sizeof(k_fim_rep[0]), STRIX_TF_CONTROL_UNK | STRIX_TF_EOG);
    mark_first_matching(tok, k_fim_sep, sizeof(k_fim_sep)/sizeof(k_fim_sep[0]), STRIX_TF_CONTROL_UNK | STRIX_TF_EOG);

    static const char * const k_eog_strs[] = {
        "<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>",
        "<|flush|>", "<|calls|>", "<end_of_turn>", "<|endoftext|>", "</s>",
        "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>",
        "<end_of_utterance>", "<eos>", "<turn|>", "<|tool_response>",
        "<｜end▁of▁sentence｜>", "[e~[", "<|ifm|im_end|>"
    };
    for (size_t i = 0; i < sizeof(k_eog_strs)/sizeof(k_eog_strs[0]); i++) {
        int32_t id = vocab_lookup(tok, k_eog_strs[i], strlen(k_eog_strs[i]));
        if (id >= 0) tok->tok_flags[id] |= (STRIX_TF_EOG | STRIX_TF_CONTROL_UNK);
    }

    // gpt-oss user-defined overrides
    static const char * const k_gpt_oss_ud[] = { "<|channel|>", "<|message|>", "<|start|>", "<|constrain|>" };
    for (size_t i = 0; i < sizeof(k_gpt_oss_ud)/sizeof(k_gpt_oss_ud[0]); i++) {
        int32_t id = vocab_lookup(tok, k_gpt_oss_ud[i], strlen(k_gpt_oss_ud[i]));
        if (id >= 0) tok->tok_flags[id] = (tok->tok_flags[id] & ~STRIX_TF_CONTROL_UNK) | STRIX_TF_USER_DEFINED;
    }

    // Explicit GGUF EOG/EOS/EOT/EOM IDs
    if (tok->eos_id >= 0 && (uint32_t)tok->eos_id < g->vocab_len)
        tok->tok_flags[tok->eos_id] |= STRIX_TF_EOG;
    if (g->hp.eot_token_id >= 0 && (uint32_t)g->hp.eot_token_id < g->vocab_len)
        tok->tok_flags[g->hp.eot_token_id] |= STRIX_TF_EOG;
    if (g->hp.eom_token_id >= 0 && (uint32_t)g->hp.eom_token_id < g->vocab_len)
        tok->tok_flags[g->hp.eom_token_id] |= STRIX_TF_EOG;
    for (uint32_t k = 0; k < g->hp.n_eog_ids; k++) {
        int32_t eid = g->hp.eog_ids[k];
        if (eid >= 0 && (uint32_t)eid < g->vocab_len) tok->tok_flags[eid] |= STRIX_TF_EOG;
    }

    // o200k_harmony / solar-open: demote <|end|> from EOG when <|return|>+<|call|> present
    int32_t id_end   = vocab_lookup(tok, "<|end|>", 7);
    int32_t id_ret   = vocab_lookup(tok, "<|return|>", 10);
    int32_t id_call  = vocab_lookup(tok, "<|call|>", 8);
    int32_t id_calls = vocab_lookup(tok, "<|calls|>", 9);
    int32_t id_flush = vocab_lookup(tok, "<|flush|>", 9);
    if (id_end >= 0 && ((id_ret >= 0 && (id_call >= 0 || id_calls >= 0)) ||
                        ((id_call >= 0 || id_calls >= 0) && id_flush >= 0))) {
        tok->tok_flags[id_end] = STRIX_TF_USER_DEFINED;
    }

    // Gemma 4 / PLaMo / Beam: "</s>" is a normal HTML/text token, not EOG/CONTROL
    int32_t id_slash_s = vocab_lookup(tok, "</s>", 4);
    if (id_slash_s >= 0 &&
        (vocab_lookup(tok, "<|tool_response>", 16) >= 0 ||
         vocab_lookup(tok, "<|plamo:eos|>", 13) >= 0 ||
         vocab_lookup(tok, "<rfl:parameter name=\"", 21) >= 0)) {
        int32_t orig_tt = g->tok_types ? g->tok_types[id_slash_s] : 1;
        if (orig_tt == 1) tok->tok_flags[id_slash_s] = 0;
    }

    // Build pre-sorted special tokens array (CONTROL | UNKNOWN | USER_DEFINED)
    uint32_t n_spec = 0;
    for (uint32_t i = 0; i < g->vocab_len; i++) {
        if ((tok->tok_flags[i] & (STRIX_TF_CONTROL_UNK | STRIX_TF_USER_DEFINED)) &&
            g->vocab[i] && g->vocab[i][0] != '\0') {
            n_spec++;
        }
    }
    tok->n_specials = n_spec;
    if (n_spec > 0) {
        tok->specials = (strix_special_tok *)malloc((size_t)n_spec * sizeof(strix_special_tok));
        if (!tok->specials) {
            strix_tokenizer_free(tok);
            return -1;
        }
        uint32_t w = 0;
        for (uint32_t i = 0; i < g->vocab_len; i++) {
            uint8_t fl = tok->tok_flags[i];
            if ((fl & (STRIX_TF_CONTROL_UNK | STRIX_TF_USER_DEFINED)) &&
                g->vocab[i] && g->vocab[i][0] != '\0') {
                const char *s = g->vocab[i];
                uint32_t sl = (uint32_t)strlen(s);
                tok->specials[w].id = (int32_t)i;
                tok->specials[w].len = sl;
                tok->specials[w].is_control_or_unk = (fl & STRIX_TF_CONTROL_UNK) ? 1u : 0u;
                uint8_t fb = (uint8_t)s[0];
                uint8_t lb = (uint8_t)s[sl - 1u];
                tok->special_first_mask[fb >> 6] |= (1ULL << (fb & 63u));
                tok->special_last_mask[lb >> 6]  |= (1ULL << (lb & 63u));
                w++;
            }
        }
        qsort(tok->specials, n_spec, sizeof(strix_special_tok), cmp_special_desc);
    }

    // Build BPE merge hash table: (left_id, right_id) -> (rank, merged_id)
    if (!tok->is_spm && g->merges_len > 0 && g->merges) {
        uint32_t mcap = 1u;
        while (mcap < g->merges_len * 2u) mcap <<= 1;
        tok->merge_hash_cap = mcap;
        tok->merge_keys    = (uint64_t *)malloc((size_t)mcap * sizeof(uint64_t));
        tok->merge_ranks   = (int32_t *)malloc((size_t)mcap * sizeof(int32_t));
        tok->merge_out_ids = (int32_t *)malloc((size_t)mcap * sizeof(int32_t));
        if (!tok->merge_keys || !tok->merge_ranks || !tok->merge_out_ids) {
            strix_tokenizer_free(tok);
            return -1;
        }
        for (uint32_t i = 0; i < mcap; i++) tok->merge_keys[i] = UINT64_MAX;

        uint32_t mmask = mcap - 1u;
        size_t comb_cap = 1024;
        char *comb = (char *)malloc(comb_cap);
        if (!comb) {
            strix_tokenizer_free(tok);
            return -1;
        }

        for (uint32_t r = 0; r < g->merges_len; r++) {
            const char *rule = g->merges[r];
            if (!rule || !*rule) continue;
            const char *sep = strchr(rule + 1, ' ');
            if (!sep) continue;
            size_t ll = (size_t)(sep - rule);
            const char *rhs = sep + 1;
            size_t rl = strlen(rhs);

            int32_t lid = vocab_lookup(tok, rule, ll);
            int32_t rid = vocab_lookup(tok, rhs, rl);
            if (lid < 0 || rid < 0) continue;

            if (ll + rl + 1 > comb_cap) {
                comb_cap = (ll + rl + 1) * 2;
                char *nc = (char *)realloc(comb, comb_cap);
                if (!nc) { free(comb); strix_tokenizer_free(tok); return -1; }
                comb = nc;
            }
            memcpy(comb, rule, ll);
            memcpy(comb + ll, rhs, rl);
            int32_t mid = vocab_lookup(tok, comb, ll + rl);
            if (mid < 0) continue;

            uint64_t key = ((uint64_t)(uint32_t)lid << 32) | (uint32_t)rid;
            uint32_t idx = (uint32_t)hash_u64_pair(key) & mmask;
            while (tok->merge_keys[idx] != UINT64_MAX && tok->merge_keys[idx] != key) {
                idx = (idx + 1u) & mmask;
            }
            if (tok->merge_keys[idx] == UINT64_MAX) {
                tok->merge_keys[idx]    = key;
                tok->merge_ranks[idx]   = (int32_t)r;
                tok->merge_out_ids[idx] = mid;
            }
        }
        free(comb);
    }

    return 0;
}

void strix_tokenizer_free(strix_tokenizer *tok) {
    if (!tok) return;
    free(tok->hash_ids);
    free(tok->hash_lens);
    free(tok->merge_keys);
    free(tok->merge_ranks);
    free(tok->merge_out_ids);
    free(tok->specials);
    free(tok->tok_flags);
    memset(tok, 0, sizeof(*tok));
}

int strix_tokenizer_is_eog(const strix_tokenizer *tok, int32_t id) {
    if (!tok || !tok->gguf || !tok->tok_flags || id < 0 || (uint32_t)id >= tok->gguf->vocab_len) return 0;
    return (tok->tok_flags[id] & STRIX_TF_EOG) ? 1 : 0;
}

// ============================================================================
// Special-token partitioning (exact match to llama_vocab::impl::tokenizer_st_partition)
// ============================================================================

typedef struct {
    size_t  off;
    size_t  len;
    int32_t token_id; // -1 = raw text slice [off, off+len), >=0 = matched special token
} st_frag_t;

static int frag_ensure(st_frag_t **arr, size_t *cap, size_t need) {
    if (need <= *cap) return 0;
    size_t ncap = (*cap == 0) ? 16 : (*cap * 2);
    while (ncap < need) ncap *= 2;
    st_frag_t *na = (st_frag_t *)realloc(*arr, ncap * sizeof(st_frag_t));
    if (!na) return -1;
    *arr = na;
    *cap = ncap;
    return 0;
}

static size_t partition_specials(const strix_tokenizer *tok, const char *text, size_t text_len,
                                 int parse_special, st_frag_t **out_frags) {
    *out_frags = NULL;
    if (text_len == 0) return 0;

    size_t cap = 8, cnt = 1;
    st_frag_t *frags = (st_frag_t *)malloc(cap * sizeof(st_frag_t));
    if (!frags) return 0;
    frags[0].off = 0;
    frags[0].len = text_len;
    frags[0].token_id = -1;

    if (tok->n_specials == 0) {
        *out_frags = frags;
        return cnt;
    }

    // Build 256-bit byte-presence filter over input text for O(1) special rejection
    uint64_t tmask[4] = {0, 0, 0, 0};
    for (size_t i = 0; i < text_len; i++) {
        uint8_t b = (uint8_t)text[i];
        tmask[b >> 6] |= (1ULL << (b & 63u));
    }
    if (((tmask[0] & tok->special_first_mask[0]) |
         (tmask[1] & tok->special_first_mask[1]) |
         (tmask[2] & tok->special_first_mask[2]) |
         (tmask[3] & tok->special_first_mask[3])) == 0ULL ||
        ((tmask[0] & tok->special_last_mask[0]) |
         (tmask[1] & tok->special_last_mask[1]) |
         (tmask[2] & tok->special_last_mask[2]) |
         (tmask[3] & tok->special_last_mask[3])) == 0ULL) {
        *out_frags = frags;
        return cnt;
    }

    for (uint32_t s = 0; s < tok->n_specials; s++) {
        const strix_special_tok *sp = &tok->specials[s];
        if (!parse_special && sp->is_control_or_unk) continue;
        if (sp->len > text_len) continue;

        const char *pat = tok->gguf->vocab[sp->id];
        uint8_t fb = (uint8_t)pat[0];
        uint8_t lb = (uint8_t)pat[sp->len - 1u];
        if (!(tmask[fb >> 6] & (1ULL << (fb & 63u))) ||
            !(tmask[lb >> 6] & (1ULL << (lb & 63u)))) {
            continue;
        }

        for (size_t fi = 0; fi < cnt; fi++) {
            if (frags[fi].token_id >= 0 || frags[fi].len < sp->len) continue;

            const char *m = (const char *)memmem(text + frags[fi].off, frags[fi].len, pat, sp->len);
            if (!m) continue;

            size_t match_off = (size_t)(m - text);
            size_t orig_off  = frags[fi].off;
            size_t orig_end  = orig_off + frags[fi].len;
            size_t left_len  = match_off - orig_off;
            size_t right_off = match_off + sp->len;
            size_t right_len = orig_end - right_off;

            size_t extra = (left_len > 0 ? 1u : 0u) + (right_len > 0 ? 1u : 0u);
            if (extra > 0) {
                if (frag_ensure(&frags, &cap, cnt + extra) != 0) {
                    *out_frags = frags;
                    return cnt;
                }
                memmove(&frags[fi + 1 + extra], &frags[fi + 1], (cnt - (fi + 1)) * sizeof(st_frag_t));
                cnt += extra;
            }

            size_t w = fi;
            if (left_len > 0) {
                frags[w].off = orig_off;
                frags[w].len = left_len;
                frags[w].token_id = -1;
                w++;
            }
            frags[w].off = match_off;
            frags[w].len = sp->len;
            frags[w].token_id = sp->id;
            fi = w; // If right_len > 0, next loop iteration fi+1 will scan right remainder!
            if (right_len > 0) {
                frags[w + 1].off = right_off;
                frags[w + 1].len = right_len;
                frags[w + 1].token_id = -1;
            }
        }
    }

    *out_frags = frags;
    return cnt;
}

// ============================================================================
// Pre-tokenizer custom regex splitters (exact parity with unicode.cpp)
// ============================================================================

static size_t pretokenize_cpts(int pre_type, const uint32_t *cpts, const uint32_t *flgs,
                               size_t n_cpts, size_t *out_lens) {
    size_t nw = 0;
    if (n_cpts == 0) return 0;

    if (pre_type == 4) {
        // Gemma 4: [^\n]+|[\n]+
        size_t pos = 0;
        while (pos < n_cpts) {
            int is_nl = (cpts[pos] == '\n');
            size_t start = pos;
            while (pos < n_cpts && (cpts[pos] == '\n') == is_nl) pos++;
            out_lens[nw++] = pos - start;
        }
        return nw;
    }

    size_t prev_end = 0;
    #define GET_CPT(p) ((p) < n_cpts ? cpts[p] : UC_OUT_OF_RANGE)
    #define GET_FLG(p) ((p) < n_cpts ? flgs[p] : 0u)
    #define ADD_TOK(end_pos) do { \
        size_t _e = (end_pos); \
        if (_e > prev_end) { out_lens[nw++] = _e - prev_end; prev_end = _e; } \
    } while (0)

    if (pre_type == 0) {
        // GPT-2: 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
        for (size_t pos = 0; pos < n_cpts; ) {
            uint32_t cpt = GET_CPT(pos);
            uint32_t f   = GET_FLG(pos);

            if (cpt == '\'' && pos + 1 < n_cpts) {
                uint32_t c1 = GET_CPT(pos + 1);
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    pos += 2; ADD_TOK(pos); continue;
                }
                if (pos + 2 < n_cpts) {
                    uint32_t c2 = GET_CPT(pos + 2);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        pos += 3; ADD_TOK(pos); continue;
                    }
                }
            }

            uint32_t f2 = (cpt == ' ') ? GET_FLG(pos + 1) : f;
            if (f2 & UC_LET) {
                pos += (cpt == ' ');
                while (f2 & UC_LET) { pos++; f2 = GET_FLG(pos); }
                ADD_TOK(pos); continue;
            }
            if (f2 & UC_NUM) {
                pos += (cpt == ' ');
                while (f2 & UC_NUM) { pos++; f2 = GET_FLG(pos); }
                ADD_TOK(pos); continue;
            }
            if (!(f2 & (UC_WS | UC_LET | UC_NUM)) && f2 != 0u) {
                pos += (cpt == ' ');
                while (!(f2 & (UC_WS | UC_LET | UC_NUM)) && f2 != 0u) { pos++; f2 = GET_FLG(pos); }
                ADD_TOK(pos); continue;
            }

            size_t n_ws = 0;
            while (GET_FLG(pos + n_ws) & UC_WS) n_ws++;
            if (n_ws > 1 && GET_CPT(pos + n_ws) != UC_OUT_OF_RANGE) {
                pos += n_ws - 1; ADD_TOK(pos); continue;
            }
            if (n_ws > 0) {
                pos += n_ws; ADD_TOK(pos); continue;
            }
            pos++;
            ADD_TOK(pos);
        }
        return nw;
    }

    // pre_type 1 (llama3 / glm4: \p{N}{1,3}), 2 (qwen2: \p{N}), 3 (qwen35: [\p{L}\p{M}]+, \p{N})
    const uint32_t let_mask = (pre_type == 3) ? (UC_LET | UC_MARK) : UC_LET;
    const uint32_t non_word_excl = (pre_type == 3) ? (UC_WS | UC_LET | UC_MARK | UC_NUM)
                                                   : (UC_WS | UC_LET | UC_NUM);

    for (size_t pos = 0; pos < n_cpts; ) {
        uint32_t cpt = GET_CPT(pos);
        uint32_t f   = GET_FLG(pos);

        // (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if (cpt == '\'' && pos + 1 < n_cpts) {
            uint32_t c1 = ascii_tolower_cp(GET_CPT(pos + 1));
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                pos += 2; ADD_TOK(pos); continue;
            }
            if (pos + 2 < n_cpts) {
                uint32_t c2 = ascii_tolower_cp(GET_CPT(pos + 2));
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    pos += 3; ADD_TOK(pos); continue;
                }
            }
        }

        // [^\r\n\p{L}\p{N}]?\p{L}+ (or [\p{L}\p{M}]+ for qwen35)
        if (!(cpt == '\r' || cpt == '\n' || (f & UC_NUM))) {
            if ((f & let_mask) || (GET_FLG(pos + 1) & let_mask)) {
                pos++;
                while (GET_FLG(pos) & let_mask) pos++;
                ADD_TOK(pos);
                continue;
            }
        }

        // \p{N}{1,3} (pre_type == 1) or \p{N} (pre_type == 2, 3)
        if (f & UC_NUM) {
            if (pre_type == 1) {
                size_t ini = pos;
                while (GET_FLG(pos) & UC_NUM) {
                    if (++pos - ini >= 3) {
                        ADD_TOK(pos);
                        ini = pos;
                    }
                }
                ADD_TOK(pos);
            } else {
                pos++;
                ADD_TOK(pos);
            }
            continue;
        }

        //  ?[^\s\p{L}\p{N}]+[\r\n]*
        uint32_t f2 = (cpt == ' ') ? GET_FLG(pos + 1) : f;
        if (!(f2 & non_word_excl) && f != 0u) {
            pos += (cpt == ' ');
            while (!(f2 & non_word_excl) && f2 != 0u) {
                pos++;
                f2 = GET_FLG(pos);
            }
            uint32_t cpt2 = GET_CPT(pos);
            while (cpt2 == '\r' || cpt2 == '\n') {
                pos++;
                cpt2 = GET_CPT(pos);
            }
            ADD_TOK(pos);
            continue;
        }

        // Whitespace rules: \s*[\r\n]+ | \s+(?!\S) | \s+
        size_t n_ws = 0;
        size_t last_end_rn = 0;
        while (GET_FLG(pos + n_ws) & UC_WS) {
            uint32_t cpt2 = GET_CPT(pos + n_ws);
            if (cpt2 == '\r' || cpt2 == '\n') {
                last_end_rn = pos + n_ws + 1;
            }
            n_ws++;
        }
        if (last_end_rn > 0) {
            pos = last_end_rn;
            ADD_TOK(pos);
            continue;
        }
        if (n_ws > 1 && GET_CPT(pos + n_ws) != UC_OUT_OF_RANGE) {
            pos += n_ws - 1;
            ADD_TOK(pos);
            continue;
        }
        if (n_ws > 0) {
            pos += n_ws;
            ADD_TOK(pos);
            continue;
        }

        pos++;
        ADD_TOK(pos);
    }

    #undef GET_CPT
    #undef GET_FLG
    #undef ADD_TOK
    return nw;
}

// ============================================================================
// Rank-ordered BPE & Score-ordered SentencePiece merge engines
// ============================================================================

typedef struct {
    uint32_t off;
    uint32_t len;
    int32_t  prev;
    int32_t  next;
    int32_t  id;
    int32_t  split_l; // used only by SPM resegment (-1 if unmerged leaf)
    int32_t  split_r;
} bpe_sym_t;

typedef struct {
    int32_t  rank;
    float    score;   // used only by SPM
    int32_t  left;
    int32_t  right;
    uint32_t left_len;
    uint32_t right_len;
    int32_t  merged_id;
} bpe_bigram_t;

typedef struct {
    bpe_sym_t    *syms;
    size_t        syms_cap;
    bpe_bigram_t *heap;
    size_t        heap_len;
    size_t        heap_cap;
    char         *word_buf;
    size_t        word_cap;
} bpe_work_t;

static inline int bpe_less(const bpe_bigram_t *a, const bpe_bigram_t *b) {
    if (a->rank != b->rank) return a->rank < b->rank;
    return a->left < b->left;
}

static inline int spm_better(const bpe_bigram_t *a, const bpe_bigram_t *b) {
    if (a->score != b->score) return a->score > b->score;
    return a->left < b->left;
}

static int work_ensure_syms(bpe_work_t *w, size_t need) {
    if (need <= w->syms_cap) return 0;
    size_t ncap = w->syms_cap ? w->syms_cap * 2 : 256;
    while (ncap < need) ncap *= 2;
    bpe_sym_t *ns = (bpe_sym_t *)realloc(w->syms, ncap * sizeof(bpe_sym_t));
    if (!ns) return -1;
    w->syms = ns;
    w->syms_cap = ncap;
    return 0;
}

static int heap_push(bpe_work_t *w, bpe_bigram_t item, int is_spm) {
    if (w->heap_len >= w->heap_cap) {
        size_t ncap = w->heap_cap ? w->heap_cap * 2 : 256;
        bpe_bigram_t *nh = (bpe_bigram_t *)realloc(w->heap, ncap * sizeof(bpe_bigram_t));
        if (!nh) return -1;
        w->heap = nh;
        w->heap_cap = ncap;
    }
    size_t i = w->heap_len++;
    w->heap[i] = item;
    while (i > 0) {
        size_t p = (i - 1u) >> 1;
        int win = is_spm ? spm_better(&w->heap[i], &w->heap[p])
                         : bpe_less(&w->heap[i], &w->heap[p]);
        if (!win) break;
        bpe_bigram_t tmp = w->heap[p];
        w->heap[p] = w->heap[i];
        w->heap[i] = tmp;
        i = p;
    }
    return 0;
}

static bpe_bigram_t heap_pop(bpe_work_t *w, int is_spm) {
    bpe_bigram_t top = w->heap[0];
    size_t n = --w->heap_len;
    if (n > 0) {
        w->heap[0] = w->heap[n];
        size_t i = 0;
        for (;;) {
            size_t l = (i << 1) + 1u;
            size_t r = l + 1u;
            size_t best = i;
            if (l < n && (is_spm ? spm_better(&w->heap[l], &w->heap[best])
                                 : bpe_less(&w->heap[l], &w->heap[best]))) best = l;
            if (r < n && (is_spm ? spm_better(&w->heap[r], &w->heap[best])
                                 : bpe_less(&w->heap[r], &w->heap[best]))) best = r;
            if (best == i) break;
            bpe_bigram_t tmp = w->heap[i];
            w->heap[i] = w->heap[best];
            w->heap[best] = tmp;
            i = best;
        }
    }
    return top;
}

static inline void emit_tok(int32_t id, int32_t *out_ids, size_t max_ids, size_t *io_cnt) {
    size_t c = *io_cnt;
    if (out_ids) {
        if (c < max_ids) {
            out_ids[c] = id;
            *io_cnt = c + 1;
        }
    } else {
        *io_cnt = c + 1;
    }
}

static void bpe_try_push(const strix_tokenizer *tok, bpe_work_t *w, int32_t left, int32_t right) {
    if (left < 0 || right < 0) return;
    int32_t rank = -1, mid = -1;
    if (!merge_lookup(tok, w->syms[left].id, w->syms[right].id, &rank, &mid)) return;
    bpe_bigram_t bg;
    bg.rank      = rank;
    bg.score     = 0.0f;
    bg.left      = left;
    bg.right     = right;
    bg.left_len  = w->syms[left].len;
    bg.right_len = w->syms[right].len;
    bg.merged_id = mid;
    heap_push(w, bg, 0);
}

static void bpe_encode_word(const strix_tokenizer *tok, bpe_work_t *w,
                            const char *word, size_t wlen,
                            int32_t *out_ids, size_t max_ids, size_t *io_cnt) {
    if (wlen == 0) return;

    // 1. ignore_merges fast path (Llama3, GLM4, etc.)
    if (tok->ignore_merges) {
        int32_t wid = vocab_lookup(tok, word, wlen);
        if (wid >= 0) {
            emit_tok(wid, out_ids, max_ids, io_cnt);
            return;
        }
    } else if (tok->pre_type == 4) {
        // Gemma 4 multi-newline shortcut (llama.cpp PR #21343)
        size_t k = 0;
        while (k < wlen && word[k] == '\n') k++;
        if (k == wlen) {
            int32_t nid = vocab_lookup(tok, word, wlen);
            if (nid >= 0) {
                emit_tok(nid, out_ids, max_ids, io_cnt);
                return;
            }
        }
    }

    // 2. Split word into initial UTF-8 codepoint symbols
    if (work_ensure_syms(w, wlen) != 0) return;
    int32_t n_syms = 0;
    size_t off = 0;
    while (off < wlen) {
        size_t clen = utf8_head_len((uint8_t)word[off]);
        if (off + clen > wlen) clen = wlen - off;
        bpe_sym_t *s = &w->syms[n_syms];
        s->off  = (uint32_t)off;
        s->len  = (uint32_t)clen;
        s->prev = n_syms - 1;
        s->next = (off + clen == wlen) ? -1 : (n_syms + 1);
        s->id   = vocab_lookup(tok, word + off, clen);
        off += clen;
        n_syms++;
    }

    if (n_syms == 1) {
        if (w->syms[0].id >= 0) {
            emit_tok(w->syms[0].id, out_ids, max_ids, io_cnt);
        } else {
            for (size_t j = 0; j < wlen; j++) {
                int32_t bid = tok->byte_ids[(uint8_t)word[j]];
                if (bid >= 0) emit_tok(bid, out_ids, max_ids, io_cnt);
            }
        }
        return;
    }

    // 3. Seed min-heap with adjacent mergeable pairs
    w->heap_len = 0;
    for (int32_t i = 1; i < n_syms; i++) {
        bpe_try_push(tok, w, i - 1, i);
    }

    // 4. Merge lowest-rank pairs (tie-breaking on smallest left index)
    while (w->heap_len > 0) {
        bpe_bigram_t bg = heap_pop(w, 0);
        bpe_sym_t *ls = &w->syms[bg.left];
        bpe_sym_t *rs = &w->syms[bg.right];

        if (ls->len == 0 || rs->len == 0 ||
            ls->next != bg.right ||
            ls->len != bg.left_len || rs->len != bg.right_len) {
            continue;
        }

        ls->len += rs->len;
        ls->id   = bg.merged_id;
        rs->len  = 0;
        ls->next = rs->next;
        if (rs->next >= 0) {
            w->syms[rs->next].prev = bg.left;
        }

        bpe_try_push(tok, w, ls->prev, bg.left);
        bpe_try_push(tok, w, bg.left, ls->next);
    }

    // 5. Emit final symbol chain (with <0xXX> / byte_ids fallback when id < 0)
    for (int32_t i = 0; i != -1; i = w->syms[i].next) {
        const bpe_sym_t *s = &w->syms[i];
        if (s->len == 0) continue;
        if (s->id >= 0) {
            emit_tok(s->id, out_ids, max_ids, io_cnt);
        } else {
            for (uint32_t j = 0; j < s->len; j++) {
                int32_t bid = tok->byte_ids[(uint8_t)word[s->off + j]];
                if (bid >= 0) emit_tok(bid, out_ids, max_ids, io_cnt);
            }
        }
    }
}

static void spm_try_push(const strix_tokenizer *tok, bpe_work_t *w, const char *seg,
                         int32_t left, int32_t right) {
    if (left < 0 || right < 0) return;
    uint32_t tot_len = w->syms[left].len + w->syms[right].len;
    int32_t tid = vocab_lookup(tok, seg + w->syms[left].off, tot_len);
    if (tid < 0 || (uint32_t)tid >= tok->gguf->vocab_len) return;
    bpe_bigram_t bg;
    bg.rank      = 0;
    bg.score     = tok->gguf->tok_scores ? tok->gguf->tok_scores[tid] : 0.0f;
    bg.left      = left;
    bg.right     = right;
    bg.left_len  = w->syms[left].len;
    bg.right_len = w->syms[right].len;
    bg.merged_id = tid;
    heap_push(w, bg, 1);
}

static void spm_encode_segment(const strix_tokenizer *tok, bpe_work_t *w,
                               const char *seg, size_t slen,
                               int32_t *out_ids, size_t max_ids, size_t *io_cnt) {
    if (slen == 0) return;
    if (work_ensure_syms(w, slen * 2 + 8) != 0) return;

    int32_t n_syms = 0;
    size_t off = 0;
    while (off < slen) {
        size_t clen = utf8_head_len((uint8_t)seg[off]);
        if (off + clen > slen) clen = slen - off;
        bpe_sym_t *s = &w->syms[n_syms];
        s->off     = (uint32_t)off;
        s->len     = (uint32_t)clen;
        s->prev    = n_syms - 1;
        s->next    = (off + clen == slen) ? -1 : (n_syms + 1);
        s->id      = vocab_lookup(tok, seg + off, clen);
        s->split_l = -1;
        s->split_r = -1;
        off += clen;
        n_syms++;
    }

    w->heap_len = 0;
    for (int32_t i = 1; i < n_syms; i++) {
        spm_try_push(tok, w, seg, i - 1, i);
    }

    while (w->heap_len > 0) {
        bpe_bigram_t bg = heap_pop(w, 1);
        bpe_sym_t *ls = &w->syms[bg.left];
        bpe_sym_t *rs = &w->syms[bg.right];
        if (ls->len == 0 || rs->len == 0 ||
            ls->next != bg.right ||
            ls->len != bg.left_len || rs->len != bg.right_len) {
            continue;
        }
        ls->len += rs->len;
        ls->id   = bg.merged_id;
        rs->len  = 0;
        ls->next = rs->next;
        if (rs->next >= 0) w->syms[rs->next].prev = bg.left;

        spm_try_push(tok, w, seg, ls->prev, bg.left);
        spm_try_push(tok, w, seg, bg.left, ls->next);
    }

    for (int32_t i = 0; i != -1; i = w->syms[i].next) {
        const bpe_sym_t *s = &w->syms[i];
        if (s->len == 0) continue;
        if (s->id >= 0) {
            emit_tok(s->id, out_ids, max_ids, io_cnt);
        } else {
            for (uint32_t j = 0; j < s->len; j++) {
                int32_t bid = tok->byte_ids[(uint8_t)seg[s->off + j]];
                if (bid >= 0) emit_tok(bid, out_ids, max_ids, io_cnt);
            }
        }
    }
}

size_t strix_tokenize_ex(const strix_tokenizer *tok, const char *text, int add_special,
                         int parse_special, int32_t *out_ids, size_t max_ids) {
    if (!tok || !tok->gguf || !text) return 0;
    if (out_ids && max_ids == 0) return 0;

    size_t cnt = 0;
    if (add_special && tok->add_bos && tok->bos_id >= 0) {
        emit_tok(tok->bos_id, out_ids, max_ids, &cnt);
    }

    size_t text_len = strlen(text);
    if (text_len == 0) {
        if (add_special && tok->add_eos && tok->eos_id >= 0) {
            emit_tok(tok->eos_id, out_ids, max_ids, &cnt);
        }
        return cnt;
    }

    st_frag_t *frags = NULL;
    size_t n_frags = partition_specials(tok, text, text_len, parse_special, &frags);

    bpe_work_t work;
    memset(&work, 0, sizeof(work));

    uint32_t *cpts     = NULL;
    uint32_t *flgs     = NULL;
    size_t   *wlens    = NULL;
    size_t    cpts_cap = 0;
    char     *esc_buf  = NULL;
    size_t    esc_cap  = 0;

    int is_prev_special = 1;

    for (size_t fi = 0; fi < n_frags; fi++) {
        if (out_ids && cnt >= max_ids) break;

        if (frags[fi].token_id >= 0) {
            emit_tok(frags[fi].token_id, out_ids, max_ids, &cnt);
            is_prev_special = 1;
            continue;
        }

        const char *raw = text + frags[fi].off;
        size_t rlen     = frags[fi].len;
        if (rlen == 0) continue;

        if (tok->is_spm) {
            // SentencePiece: optional leading space after special/start, escape ' ' -> ▁ (E2 96 81)
            size_t need_esc = rlen * 3u + 8u;
            if (need_esc > esc_cap) {
                char *ne = (char *)realloc(esc_buf, need_esc);
                if (!ne) break;
                esc_buf = ne;
                esc_cap = need_esc;
            }
            size_t elen = 0;
            if (tok->add_space_prefix && is_prev_special) {
                esc_buf[elen++] = (char)0xE2;
                esc_buf[elen++] = (char)0x96;
                esc_buf[elen++] = (char)0x81;
            }
            for (size_t i = 0; i < rlen; i++) {
                if (raw[i] == ' ') {
                    esc_buf[elen++] = (char)0xE2;
                    esc_buf[elen++] = (char)0x96;
                    esc_buf[elen++] = (char)0x81;
                } else {
                    esc_buf[elen++] = raw[i];
                }
            }
            spm_encode_segment(tok, &work, esc_buf, elen, out_ids, max_ids, &cnt);
            is_prev_special = 0;
            continue;
        }

        // BPE path (GPT-2 byte-level BPE or Gemma 4 escaped-space BPE)
        const char *seg = raw;
        size_t slen     = rlen;
        if (tok->escape_whitespaces) {
            size_t need_esc = rlen * 3u + 8u;
            if (need_esc > esc_cap) {
                char *ne = (char *)realloc(esc_buf, need_esc);
                if (!ne) break;
                esc_buf = ne;
                esc_cap = need_esc;
            }
            size_t elen = 0;
            for (size_t i = 0; i < rlen; i++) {
                if (raw[i] == ' ') {
                    esc_buf[elen++] = (char)0xE2;
                    esc_buf[elen++] = (char)0x96;
                    esc_buf[elen++] = (char)0x81;
                } else {
                    esc_buf[elen++] = raw[i];
                }
            }
            seg  = esc_buf;
            slen = elen;
        }

        if (slen + 1u > cpts_cap) {
            size_t ncap = (slen + 1u) * 2u;
            uint32_t *nc = (uint32_t *)realloc(cpts, ncap * sizeof(uint32_t));
            uint32_t *nf = (uint32_t *)realloc(flgs, ncap * sizeof(uint32_t));
            size_t   *nw = (size_t *)realloc(wlens, ncap * sizeof(size_t));
            if (!nc || !nf || !nw) {
                if (nc) cpts = nc;
                if (nf) flgs = nf;
                if (nw) wlens = nw;
                break;
            }
            cpts = nc; flgs = nf; wlens = nw;
            cpts_cap = ncap;
        }

        size_t n_cpts = decode_utf8_cpts(seg, slen, cpts);
        if (tok->pre_type != 4) {
            for (size_t i = 0; i < n_cpts; i++) flgs[i] = uc_flags(cpts[i]);
        }
        size_t n_words = pretokenize_cpts(tok->pre_type, cpts, flgs, n_cpts, wlens);

        size_t cp_idx = 0;
        for (size_t wi = 0; wi < n_words; wi++) {
            if (out_ids && cnt >= max_ids) break;
            size_t wcpts = wlens[wi];
            // Worst-case UTF-8 / GPT-2 byte-encoded word length is wcpts * 8 bytes
            size_t need_wb = wcpts * 8u + 8u;
            if (need_wb > work.word_cap) {
                char *nwb = (char *)realloc(work.word_buf, need_wb);
                if (!nwb) break;
                work.word_buf = nwb;
                work.word_cap = need_wb;
            }

            size_t wbytes = 0;
            if (tok->is_gpt2_bpe) {
                for (size_t k = 0; k < wcpts; k++) {
                    char raw_u8[4];
                    size_t rl = cp_to_utf8(cpts[cp_idx + k], raw_u8);
                    for (size_t b = 0; b < rl; b++) {
                        wbytes += cp_to_utf8(tok->gpt2_byte_to_cp[(uint8_t)raw_u8[b]],
                                             work.word_buf + wbytes);
                    }
                }
            } else {
                for (size_t k = 0; k < wcpts; k++) {
                    wbytes += cp_to_utf8(cpts[cp_idx + k], work.word_buf + wbytes);
                }
            }
            cp_idx += wcpts;

            bpe_encode_word(tok, &work, work.word_buf, wbytes, out_ids, max_ids, &cnt);
        }
        is_prev_special = 0;
    }

    if (add_special && tok->add_eos && tok->eos_id >= 0) {
        emit_tok(tok->eos_id, out_ids, max_ids, &cnt);
    }

    free(esc_buf);
    free(cpts);
    free(flgs);
    free(wlens);
    free(work.syms);
    free(work.heap);
    free(work.word_buf);
    free(frags);
    return cnt;
}

size_t strix_tokenize(const strix_tokenizer *tok, const char *text, int add_special,
                      int32_t *out_ids, size_t max_ids) {
    return strix_tokenize_ex(tok, text, add_special, 1, out_ids, max_ids);
}

// ============================================================================
// Detokenization (lossless UTF-8 piece & sequence decoding)
// ============================================================================

static inline int hex_nibble(uint8_t c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;
}

size_t strix_detokenize_piece(const strix_tokenizer *tok, int32_t id, char *buf, size_t cap, int skip_special) {
    if (buf && cap > 0) buf[0] = '\0';
    if (!tok || !tok->gguf || !tok->tok_flags || id < 0 || (uint32_t)id >= tok->gguf->vocab_len) return 0;

    uint8_t fl = tok->tok_flags[id];
    if (skip_special && (fl & STRIX_TF_CONTROL_UNK)) return 0;

    const char *vs = tok->gguf->vocab[id];
    if (!vs) return 0;

    #define PUT_BYTE(ch) do { \
        if (buf && cap > 0) { \
            if (out + 1u < cap) buf[out++] = (char)(ch); \
        } else { \
            out++; \
        } \
    } while (0)

    size_t out = 0;

    // Special / user-defined tokens store literal UTF-8 strings
    if (fl & (STRIX_TF_CONTROL_UNK | STRIX_TF_USER_DEFINED)) {
        for (const unsigned char *p = (const unsigned char *)vs; *p; p++) {
            PUT_BYTE(*p);
        }
        if (buf && cap > 0) buf[out] = '\0';
        return out;
    }

    // Byte fallback tokens (<0xXX>)
    if ((fl & STRIX_TF_BYTE) ||
        (!tok->is_gpt2_bpe && vs[0] == '<' && vs[1] == '0' && vs[2] == 'x' && vs[5] == '>' && vs[6] == '\0')) {
        int hi = hex_nibble((uint8_t)vs[3]);
        int lo = hex_nibble((uint8_t)vs[4]);
        if (hi >= 0 && lo >= 0) {
            PUT_BYTE((uint8_t)((hi << 4) | lo));
            if (buf && cap > 0) buf[out] = '\0';
            return out;
        }
    }

    if (tok->is_gpt2_bpe) {
        const uint8_t *p = (const uint8_t *)vs;
        size_t slen = strlen(vs);
        size_t off = 0;
        while (off < slen) {
            uint8_t b0 = p[off];
            uint32_t cp;
            if (!(b0 & 0x80u)) {
                cp = b0;
                off += 1;
            } else if ((b0 & 0xE0u) == 0xC0u && off + 1 < slen && (p[off + 1] & 0xC0u) == 0x80u) {
                cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(p[off + 1] & 0x3Fu);
                off += 2;
            } else if ((b0 & 0xF0u) == 0xE0u && off + 2 < slen) {
                cp = ((uint32_t)(b0 & 0x0Fu) << 12) |
                     ((uint32_t)(p[off + 1] & 0x3Fu) << 6) |
                     (uint32_t)(p[off + 2] & 0x3Fu);
                off += 3;
            } else if ((b0 & 0xF8u) == 0xF0u && off + 3 < slen) {
                cp = ((uint32_t)(b0 & 0x07u) << 18) |
                     ((uint32_t)(p[off + 1] & 0x3Fu) << 12) |
                     ((uint32_t)(p[off + 2] & 0x3Fu) << 6) |
                     (uint32_t)(p[off + 3] & 0x3Fu);
                off += 4;
            } else {
                PUT_BYTE(b0);
                off += 1;
                continue;
            }

            if (cp < 512u && tok->gpt2_cp_to_byte[cp] >= 0) {
                PUT_BYTE((uint8_t)tok->gpt2_cp_to_byte[cp]);
            } else {
                char u8[4];
                size_t ul = cp_to_utf8(cp, u8);
                for (size_t k = 0; k < ul; k++) PUT_BYTE(u8[k]);
            }
        }
    } else {
        // Gemma 4 / SentencePiece: unescape U+2581 (E2 96 81) -> ' '
        const uint8_t *p = (const uint8_t *)vs;
        while (*p) {
            if (p[0] == 0xE2u && p[1] == 0x96u && p[2] == 0x81u) {
                PUT_BYTE(' ');
                p += 3;
            } else {
                PUT_BYTE(*p);
                p += 1;
            }
        }
    }

    #undef PUT_BYTE
    if (buf && cap > 0) buf[out] = '\0';
    return out;
}

size_t strix_detokenize_one(const strix_tokenizer *tok, int32_t id, char *buf, size_t cap) {
    return strix_detokenize_piece(tok, id, buf, cap, 1);
}

size_t strix_detokenize(const strix_tokenizer *tok, const int32_t *ids, size_t n_ids,
                        char *buf, size_t cap, int skip_special) {
    if (buf && cap > 0) buf[0] = '\0';
    if (!tok || !tok->gguf || !ids || n_ids == 0) return 0;

    size_t start = 0, end = n_ids;
    int remove_lead_space = tok->add_space_prefix ? 1 : 0;

    if (skip_special && tok->add_bos && start < end && ids[start] == tok->bos_id) {
        remove_lead_space = 0;
        start++;
    }
    if (skip_special && tok->add_eos && start < end && ids[end - 1] == tok->eos_id) {
        end--;
    }

    size_t total = 0;
    char stack_piece[512];

    for (size_t i = start; i < end; i++) {
        size_t need = strix_detokenize_piece(tok, ids[i], NULL, 0, skip_special);
        if (need == 0) continue;

        char *pbuf = stack_piece;
        char *heap_piece = NULL;
        if (need + 1u > sizeof(stack_piece)) {
            heap_piece = (char *)malloc(need + 1u);
            if (!heap_piece) break;
            pbuf = heap_piece;
        }
        size_t plen = strix_detokenize_piece(tok, ids[i], pbuf, need + 1u, skip_special);
        const char *src = pbuf;
        if (remove_lead_space && plen > 0 && src[0] == ' ') {
            src++;
            plen--;
        }
        remove_lead_space = 0;

        if (buf && cap > 0) {
            size_t avail = (total + 1u < cap) ? (cap - 1u - total) : 0u;
            size_t copy = (plen < avail) ? plen : avail;
            if (copy > 0) {
                memcpy(buf + total, src, copy);
                total += copy;
            }
        } else {
            total += plen;
        }

        free(heap_piece);
        if (buf && cap > 0 && total + 1u >= cap) break;
    }

    if (buf && cap > 0) buf[total] = '\0';
    return total;
}

// ============================================================================
// Canonical single-turn chat prompt formatter
// ============================================================================

int strix_format_chat_prompt(const strix_gguf_file *g, const char *user_msg, char *out_buf, size_t out_cap) {
    if (!g || !user_msg || !out_buf || out_cap == 0) return -1;

    const char *arch = g->hp.arch;
    const char *tm   = g->hp.tok_model;
    const char *tp   = g->hp.tok_pre;
    const char *tmpl = g->chat_template;
    const char *fmt  = "%s";

    if (strcmp(arch, "glm4moelite") == 0 || strcmp(arch, "glm4") == 0 ||
        strcmp(tp, "glm4") == 0 || strcmp(tp, "glm5") == 0) {
        fmt = "[gMASK]<sop><|user|>\n%s<|assistant|>\n</think>\n";
    } else if (strcmp(arch, "gemma4") == 0 || strcmp(tm, "gemma4") == 0 ||
               (tmpl && strstr(tmpl, "<|turn>"))) {
        fmt = "<|turn>user\n%s<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";
    } else if (strncmp(arch, "gemma", 5) == 0 || (tmpl && strstr(tmpl, "<start_of_turn>"))) {
        fmt = "<start_of_turn>user\n%s<end_of_turn>\n<start_of_turn>model\n";
    } else if (strncmp(arch, "qwen3", 5) == 0) {
        if (tmpl && strstr(tmpl, "<|im_start|>assistant\\n<think>\\n")) {
            fmt = "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n";
        } else {
            fmt = "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n";
        }
    } else if (strncmp(arch, "qwen", 4) == 0 || (tmpl && strstr(tmpl, "<|im_start|>"))) {
        fmt = "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n";
    } else if (strcmp(arch, "llama") == 0 || (tmpl && strstr(tmpl, "<|start_header_id|>"))) {
        if (tmpl && strstr(tmpl, "[INST]") && !strstr(tmpl, "<|start_header_id|>")) {
            fmt = "[INST] %s [/INST]";
        } else {
            fmt = "<|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n";
        }
    }

    int n = snprintf(out_buf, out_cap, fmt, user_msg);
    if (n < 0 || (size_t)n >= out_cap) {
        out_buf[0] = '\0';
        return -1;
    }
    return n;
}
