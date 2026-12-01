#define _GNU_SOURCE
#include "strix_gguf.h"
#include "strix_tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MAX_TEST_TOKENS 8192

typedef struct {
    const char *name;
    const char *gguf_path;
} model_spec_t;

static const model_spec_t k_models[] = {
    {
        "Llama-3.2-1B",
        "/home/artk/.ollama/models/blobs/sha256-74701a8c35f6c8d9a4b91f3f3497643001d63e0c7a84e085bed452548fa88d45"
    },
    {
        "Qwen3-30B-A3B",
        "/home/artk/.ollama/models/blobs/sha256-58574f2e94b99fb9e4391408b57e5aeaaaec10f6384e9a699fc2cb43a5c8eabf"
    },
    {
        "Gemma-4-26B-A4B",
        "/home/artk/.ollama/models/blobs/sha256-a8bdd07a49b895083bb1420bb895ad9ab3e3b8f7d5cc42c7582ca0fa765eede2"
    },
    {
        "GLM-4.7-Flash",
        "/home/artk/.ollama/models/blobs/sha256-9eba2761cf0b88b8bc11a065a7b5b47f1b13ce820e8e492cb1010b450f9ec950"
    },
};

static const char * const k_raw_prompts[] = {
    "",
    "Hello — 世界 🚀",
    "   \t  \n\n  \r\n   ",
    "Leading and trailing spaces   ",
    "  Two  spaces   between\t\twords\r\nand\n\n\ntriple newlines!\n",
    "I'm don't won't they're we've you'll she'd IT'S DON'T WE'RE YOU'LL 'tis 'hello rock'n'roll",
    "0 7 42 123 1234 12345 123456 1234567890 3.14159265358979 -273.15 0xDEADBEEF 123abc²³½",
    "Café naïve résumé — Καλημέρα κόσμε! Привет мир! こんにちは世界 🧑‍💻🔥✨",
    "Non-breaking\xC2\xA0space\xE3\x80\x80ideographic\xE2\x80\x83" "em-space",
    "Rare PUA byte-fallback: \xEE\x80\x80 \xEF\xA3\xBF \xF3\xB0\x80\x81 end!",
    "#include <stdint.h>\nint main(void) {\n    const char *s = \"</s>\\n\";\n    float sum = 0.0f;\n    for (int i = 0; i < 1024; ++i) {\n        sum += (i % 2 == 0) ? (float)i * 3.5f : -1.0f;\n    }\n    return (int)sum;\n}\n",
};

static const char * const k_special_prompts[] = {
    "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHello — 世界 🚀<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
    "<|im_start|>user\nSolve 12345 + 67890.<|im_end|>\n<|im_start|>assistant\n<think>\nLet's add.\n</think>\n\n80235<|im_end|>",
    "<|turn>user\nHello — 世界 🚀<turn|>\n<|turn>model\n<|channel>thought\n<channel|>Hello!<turn|>\n",
    "[gMASK]<sop><|user|>\nWrite C code<|assistant|>\n</think>\n<|code_prefix|>int x = 1;<|code_suffix|>return x;<|code_middle|><|endoftext|>",
};

static int run_llama_tokenize_ref(const char *gguf_path, const char *prompt,
                                  int add_special, int parse_special,
                                  int32_t *out_ids, size_t max_ids, size_t *out_n) {
    char tmp_path[128];
    snprintf(tmp_path, sizeof(tmp_path), "/tmp/strix_tok_prompt_%d.txt", (int)getpid());

    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) return -1;
    size_t plen = strlen(prompt);
    if (plen > 0 && fwrite(prompt, 1, plen, fp) != plen) {
        fclose(fp);
        unlink(tmp_path);
        return -1;
    }
    fclose(fp);

    const char *bin = "/tmp/strix-crew-2/build/llama-tokenize";
    const char *ld  = "/home/artk/src/llama.cpp-b12177/build-vulkan/bin";
    char cmd[1024];
    snprintf(cmd, sizeof(cmd),
             "LD_LIBRARY_PATH=%s %s -m '%s' --ids --no-escape -f '%s'%s%s 2>/dev/null",
             ld, bin, gguf_path, tmp_path,
             add_special ? "" : " --no-bos",
             parse_special ? "" : " --no-parse-special");

    FILE *pipe = popen(cmd, "r");
    if (!pipe) {
        unlink(tmp_path);
        return -1;
    }

    size_t cap = 65536, used = 0;
    char *out = (char *)malloc(cap);
    if (!out) { pclose(pipe); unlink(tmp_path); return -1; }

    size_t nr;
    while ((nr = fread(out + used, 1, cap - 1 - used, pipe)) > 0) {
        used += nr;
        if (used + 1 >= cap) {
            cap *= 2;
            char *no = (char *)realloc(out, cap);
            if (!no) { free(out); pclose(pipe); unlink(tmp_path); return -1; }
            out = no;
        }
    }
    out[used] = '\0';
    int rc = pclose(pipe);
    unlink(tmp_path);
    if (rc != 0) { free(out); return -1; }

    const char *lb = strchr(out, '[');
    const char *rb = lb ? strchr(lb, ']') : NULL;
    if (!lb || !rb) { free(out); return -1; }

    size_t n = 0;
    const char *p = lb + 1;
    while (p < rb) {
        while (p < rb && (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r' || *p == '\t')) p++;
        if (p >= rb) break;
        char *endp = NULL;
        long val = strtol(p, &endp, 10);
        if (endp == p) break;
        if (n < max_ids) out_ids[n] = (int32_t)val;
        n++;
        p = endp;
    }

    free(out);
    *out_n = n;
    return 0;
}

static int verify_parity_case(const char *model_name, const char *gguf_path,
                              const strix_tokenizer *tok, const char *label,
                              const char *prompt, int add_special, int parse_special) {
    int32_t got[MAX_TEST_TOKENS];
    int32_t ref[MAX_TEST_TOKENS];
    size_t n_got = strix_tokenize_ex(tok, prompt, add_special, parse_special, got, MAX_TEST_TOKENS);
    size_t n_ref = 0;

    if (run_llama_tokenize_ref(gguf_path, prompt, add_special, parse_special,
                               ref, MAX_TEST_TOKENS, &n_ref) != 0) {
        fprintf(stderr, "[FAIL] %s (%s): llama-tokenize invocation failed\n", model_name, label);
        return -1;
    }

    if (n_got != n_ref || (n_got > 0 && memcmp(got, ref, n_got * sizeof(int32_t)) != 0)) {
        fprintf(stderr, "[FAIL] %s (%s, add_special=%d, parse_special=%d): got %zu tokens, ref %zu tokens\n",
                model_name, label, add_special, parse_special, n_got, n_ref);
        fprintf(stderr, "  GOT: [");
        for (size_t i = 0; i < n_got && i < 32; i++) fprintf(stderr, "%s%d", i ? ", " : "", got[i]);
        fprintf(stderr, "]\n  REF: [");
        for (size_t i = 0; i < n_ref && i < 32; i++) fprintf(stderr, "%s%d", i ? ", " : "", ref[i]);
        fprintf(stderr, "]\n");
        return -1;
    }

    // Verify NULL count-query mode matches exactly
    size_t n_query = strix_tokenize_ex(tok, prompt, add_special, parse_special, NULL, 0);
    if (n_query != n_got) {
        fprintf(stderr, "[FAIL] %s (%s): NULL size query %zu != %zu\n", model_name, label, n_query, n_got);
        return -1;
    }
    return 0;
}

static int verify_lossless_detok(const char *model_name, const strix_tokenizer *tok,
                                 const char *label, const char *orig) {
    int32_t ids[MAX_TEST_TOKENS];
    size_t n_ids = strix_tokenize_ex(tok, orig, 1, 0, ids, MAX_TEST_TOKENS);

    char detok[16384];
    size_t dlen = strix_detokenize(tok, ids, n_ids, detok, sizeof(detok), 1);
    size_t olen = strlen(orig);
    if (dlen != olen || memcmp(detok, orig, olen) != 0) {
        fprintf(stderr, "[FAIL] %s (%s): strix_detokenize mismatch (got %zu B vs expected %zu B)\n",
                model_name, label, dlen, olen);
        fprintf(stderr, "  GOT: '%s'\n  EXP: '%s'\n", detok, orig);
        return -1;
    }

    // Also verify streaming piece-by-piece via strix_detokenize_one
    char stream_buf[16384];
    size_t spos = 0;
    stream_buf[0] = '\0';
    size_t start = (tok->add_bos && n_ids > 0 && ids[0] == tok->bos_id) ? 1 : 0;
    for (size_t i = start; i < n_ids; i++) {
        char piece[512];
        size_t plen = strix_detokenize_one(tok, ids[i], piece, sizeof(piece));
        if (plen != strlen(piece)) {
            // Valid only if token contains no NUL byte; all test strings have no embedded NUL
            fprintf(stderr, "[FAIL] %s (%s): piece NUL-termination mismatch (%zu vs %zu)\n",
                    model_name, label, plen, strlen(piece));
            return -1;
        }
        memcpy(stream_buf + spos, piece, plen);
        spos += plen;
    }
    stream_buf[spos] = '\0';
    if (spos != olen || memcmp(stream_buf, orig, olen) != 0) {
        fprintf(stderr, "[FAIL] %s (%s): streaming strix_detokenize_one mismatch\n", model_name, label);
        return -1;
    }
    return 0;
}

static int verify_eog_and_specials(const char *model_name, const strix_gguf_file *g,
                                   const strix_tokenizer *tok) {
    if (tok->eos_id >= 0 && !strix_tokenizer_is_eog(tok, tok->eos_id)) {
        fprintf(stderr, "[FAIL] %s: eos_id=%d not marked EOG\n", model_name, tok->eos_id);
        return -1;
    }
    for (uint32_t k = 0; k < g->hp.n_eog_ids; k++) {
        if (!strix_tokenizer_is_eog(tok, g->hp.eog_ids[k])) {
            fprintf(stderr, "[FAIL] %s: hp.eog_ids[%u]=%d not marked EOG\n",
                    model_name, k, g->hp.eog_ids[k]);
            return -1;
        }
    }

    // Control token suppression in strix_detokenize_one vs full render in strix_detokenize_piece(..., 0)
    if (tok->eos_id >= 0) {
        char buf[256] = "dirty";
        size_t l_skip = strix_detokenize_one(tok, tok->eos_id, buf, sizeof(buf));
        if (l_skip != 0 || buf[0] != '\0') {
            fprintf(stderr, "[FAIL] %s: eos_id=%d not suppressed by strix_detokenize_one (len=%zu, buf='%s')\n",
                    model_name, tok->eos_id, l_skip, buf);
            return -1;
        }
        size_t l_keep = strix_detokenize_piece(tok, tok->eos_id, buf, sizeof(buf), 0);
        const char *exp = g->vocab[tok->eos_id];
        if (l_keep != strlen(exp) || strcmp(buf, exp) != 0) {
            fprintf(stderr, "[FAIL] %s: strix_detokenize_piece(eos, skip=0) got '%s' vs '%s'\n",
                    model_name, buf, exp);
            return -1;
        }
    }

    if (strcmp(g->hp.arch, "gemma4") == 0) {
        // <eos>=1, <turn|>=106, <|tool_response>=50 must be EOG; </s>=212 must NOT be EOG
        if (!strix_tokenizer_is_eog(tok, 1) ||
            !strix_tokenizer_is_eog(tok, 106) ||
            !strix_tokenizer_is_eog(tok, 50) ||
            strix_tokenizer_is_eog(tok, 212)) {
            fprintf(stderr, "[FAIL] %s: Gemma 4 EOG flags mismatch (1=%d, 106=%d, 50=%d, 212=%d)\n",
                    model_name,
                    strix_tokenizer_is_eog(tok, 1),
                    strix_tokenizer_is_eog(tok, 106),
                    strix_tokenizer_is_eog(tok, 50),
                    strix_tokenizer_is_eog(tok, 212));
            return -1;
        }
    } else if (strcmp(g->hp.arch, "glm4moelite") == 0) {
        int32_t req[3] = { 154820, 154827, 154829 };
        for (int i = 0; i < 3; i++) {
            if (!strix_tokenizer_is_eog(tok, req[i])) {
                fprintf(stderr, "[FAIL] %s: GLM-4.7 EOG %d missing\n", model_name, req[i]);
                return -1;
            }
        }
    }

    return 0;
}

int main(void) {
    size_t total_parity_checks = 0;
    size_t total_detok_checks  = 0;

    for (size_t m = 0; m < sizeof(k_models)/sizeof(k_models[0]); m++) {
        const char *name = k_models[m].name;
        const char *path = k_models[m].gguf_path;

        strix_gguf_file g;
        if (strix_gguf_open_ex(&g, path, 1) != 0) {
            fprintf(stderr, "[FAIL] Could not open GGUF: %s (%s)\n", name, path);
            return 1;
        }

        strix_tokenizer tok;
        if (strix_tokenizer_init(&tok, &g) != 0) {
            fprintf(stderr, "[FAIL] strix_tokenizer_init failed on %s\n", name);
            strix_gguf_close(&g);
            return 1;
        }

        printf("=== [%s] arch=%s tok_model=%s tok_pre=%s vocab=%u merges=%u add_bos=%d ignore_merges=%d specials=%u ===\n",
               name, g.hp.arch, g.hp.tok_model, g.hp.tok_pre,
               g.vocab_len, g.merges_len, tok.add_bos, tok.ignore_merges, tok.n_specials);

        // 1. Raw text prompts (default add_special=1/parse_special=1, --no-bos, plus lossless UTF-8 detok)
        for (size_t i = 0; i < sizeof(k_raw_prompts)/sizeof(k_raw_prompts[0]); i++) {
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "raw[%zu]", i);
            // Note: llama-tokenize CLI skips tokenization when prompt is empty "", so test "" against expected BOS/empty directly
            if (k_raw_prompts[i][0] == '\0') {
                int32_t empty_ids[8];
                size_t ne1 = strix_tokenize(&tok, "", 1, empty_ids, 8);
                size_t exp1 = (tok.add_bos && tok.bos_id >= 0) ? 1u : 0u;
                size_t ne0 = strix_tokenize(&tok, "", 0, empty_ids, 8);
                if (ne1 != exp1 || (ne1 == 1 && empty_ids[0] != tok.bos_id) || ne0 != 0) {
                    fprintf(stderr, "[FAIL] %s: empty string tokenization mismatch\n", name);
                    strix_tokenizer_free(&tok);
                    strix_gguf_close(&g);
                    return 1;
                }
            } else {
                if (verify_parity_case(name, path, &tok, lbl, k_raw_prompts[i], 1, 1) != 0) {
                    strix_tokenizer_free(&tok); strix_gguf_close(&g); return 1;
                }
                total_parity_checks++;
                if (verify_parity_case(name, path, &tok, lbl, k_raw_prompts[i], 0, 1) != 0) {
                    strix_tokenizer_free(&tok); strix_gguf_close(&g); return 1;
                }
                total_parity_checks++;
            }

            if (verify_lossless_detok(name, &tok, lbl, k_raw_prompts[i]) != 0) {
                strix_tokenizer_free(&tok); strix_gguf_close(&g); return 1;
            }
            total_detok_checks++;
        }

        // 2. Special token prompts (both parse_special=1 AND parse_special=0)
        for (size_t i = 0; i < sizeof(k_special_prompts)/sizeof(k_special_prompts[0]); i++) {
            char lbl[64];
            snprintf(lbl, sizeof(lbl), "special[%zu]", i);
            if (verify_parity_case(name, path, &tok, lbl, k_special_prompts[i], 1, 1) != 0 ||
                verify_parity_case(name, path, &tok, lbl, k_special_prompts[i], 1, 0) != 0) {
                strix_tokenizer_free(&tok); strix_gguf_close(&g); return 1;
            }
            total_parity_checks += 2;

            if (verify_lossless_detok(name, &tok, lbl, k_special_prompts[i]) != 0) {
                strix_tokenizer_free(&tok); strix_gguf_close(&g); return 1;
            }
            total_detok_checks++;
        }

        // 3. strix_format_chat_prompt parity + non-empty sanity
        char chat_buf[2048];
        int clen = strix_format_chat_prompt(&g, "Hello — 世界 🚀! Compute 12345 * 6789.", chat_buf, sizeof(chat_buf));
        if (clen <= 0 || (size_t)clen != strlen(chat_buf)) {
            fprintf(stderr, "[FAIL] %s: strix_format_chat_prompt returned %d\n", name, clen);
            strix_tokenizer_free(&tok); strix_gguf_close(&g); return 1;
        }
        if (verify_parity_case(name, path, &tok, "chat_prompt", chat_buf, 1, 1) != 0) {
            strix_tokenizer_free(&tok); strix_gguf_close(&g); return 1;
        }
        total_parity_checks++;

        // 4. EOG & special-piece behavior + max_ids truncation safety
        if (verify_eog_and_specials(name, &g, &tok) != 0) {
            strix_tokenizer_free(&tok); strix_gguf_close(&g); return 1;
        }
        {
            int32_t guard_buf[5] = { -99, -99, -99, -99, -99 };
            size_t nt = strix_tokenize(&tok, "Hello — 世界 🚀 1234567890!", 1, guard_buf, 3);
            if (nt != 3 || guard_buf[3] != -99 || guard_buf[4] != -99) {
                fprintf(stderr, "[FAIL] %s: max_ids=3 bounds check failed (nt=%zu, g3=%d)\n",
                        name, nt, guard_buf[3]);
                strix_tokenizer_free(&tok); strix_gguf_close(&g); return 1;
            }
        }

        // Print sample UTF-8 parity line for visibility
        int32_t utf8_ids[64];
        size_t nu = strix_tokenize(&tok, "Hello — 世界 🚀", 1, utf8_ids, 64);
        printf("  PASS %s: \"Hello — 世界 🚀\" -> [", name);
        for (size_t k = 0; k < nu; k++) printf("%s%d", k ? ", " : "", utf8_ids[k]);
        printf("] + chat_prompt (%d B) + EOG + lossless detok OK\n", clen);

        strix_tokenizer_free(&tok);
        strix_gguf_close(&g);
    }

    printf("\nALL TESTS PASSED: %zu/4-model llama-tokenize exact parity checks + %zu lossless UTF-8 detokenization checks!\n",
           total_parity_checks, total_detok_checks);
    return 0;
}
