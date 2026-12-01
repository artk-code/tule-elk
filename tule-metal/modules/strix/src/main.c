#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "strix_glm.h"
#include "strix_universal.h"
#include "strix_safetensors.h"

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int parse_json_int_array(const char *json, const char *key, int32_t **out_arr, size_t *out_len) {
    const char *p = strstr(json, key);
    if (!p) return -1;
    p = strchr(p, '[');
    if (!p) return -1;
    p++;
    size_t cap = 256, len = 0;
    int32_t *arr = (int32_t *)malloc(cap * sizeof(int32_t));
    while (*p && *p != ']') {
        while (*p && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t' || *p == ',')) p++;
        if (*p == ']' || !*p) break;
        char *end = NULL;
        long v = strtol(p, &end, 10);
        if (end == p) break;
        if (len == cap) { cap *= 2; arr = (int32_t *)realloc(arr, cap * sizeof(int32_t)); }
        arr[len++] = (int32_t)v;
        p = end;
    }
    *out_arr = arr;
    *out_len = len;
    return 0;
}

static char *read_entire_file(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen"); return NULL; }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fclose(f); free(buf); return NULL; }
    buf[sz] = '\0';
    fclose(f);
    return buf;
}

static int peek_gguf_arch(const char *path, char *arch_out, size_t cap) {
    strix_gguf_file g;
    if (strix_gguf_open_ex(&g, path, 1) != 0) return -1;
    snprintf(arch_out, cap, "%s", g.hp.arch);
    strix_gguf_close(&g);
    return 0;
}

static int run_hf_inspect(const char *hf_path) {
    strix_safetensors_dir st;
    if (strix_safetensors_open(&st, hf_path) != 0) {
        fprintf(stderr, "Failed to open Hugging Face safetensors at %s\n", hf_path);
        return 1;
    }
    printf("[strix-metal HF] Opened %s (zero-mmap): shards=%u tensors=%u model_type=%s hidden=%u layers=%u heads=%u/%u vocab=%u\n",
           hf_path, st.n_shards, st.n_tensors, st.model_type[0] ? st.model_type : "(raw)",
           st.hidden_size, st.num_hidden_layers, st.num_attention_heads, st.num_key_value_heads, st.vocab_size);
    for (uint32_t i = 0; i < st.n_tensors && i < 16; i++) {
        const strix_st_tensor *t = &st.tensors[i];
        printf("  [%2u] %-42s -> %-30s dtype=%2u dims=[%llu,%llu] bytes=%llu\n",
               i, t->name, t->gguf_name[0] ? t->gguf_name : "(unmapped)", t->dtype,
               (unsigned long long)t->dims[0], (unsigned long long)t->dims[1],
               (unsigned long long)(t->data_end - t->data_start));
    }
    strix_safetensors_close(&st);
    return 0;
}

static int run_universal_cli(const char *model_path, const char *kernel_dir, const char *prompt_str,
                             int raw_prompt, int n_predict, int massive_mode, double vram_cap_gib, uint32_t max_ctx) {
    strix_universal_engine eng;
    if (strix_universal_load(&eng, model_path, max_ctx, kernel_dir, massive_mode, vram_cap_gib) != 0) {
        fprintf(stderr, "Failed to load universal GGUF model\n");
        return 1;
    }

    size_t fmt_cap = strlen(prompt_str) + 1024;
    char *fmt_buf = (char *)malloc(fmt_cap);
    const char *eff_prompt = prompt_str;
    if (!raw_prompt && strix_format_chat_prompt(&eng.gguf, prompt_str, fmt_buf, fmt_cap) > 0) {
        eff_prompt = fmt_buf;
    }

    int32_t *prompt_ids = (int32_t *)malloc((size_t)max_ctx * sizeof(int32_t));
    size_t n_prompt = strix_tokenize_ex(&eng.tok, eff_prompt, 1, 1, prompt_ids, max_ctx > 2 ? max_ctx - 2 : 1);
    free(fmt_buf);
    if (n_prompt == 0) {
        fprintf(stderr, "Prompt tokenized to 0 tokens\n");
        free(prompt_ids);
        strix_universal_free(&eng);
        return 1;
    }

    printf("[strix-metal] Prompt (%zu tokens%s): ", n_prompt, raw_prompt ? ", raw" : ", chat-templated");
    for (size_t i = 0; i < n_prompt && i < 16; i++) printf("%d ", prompt_ids[i]);
    printf("\n--- Output ---\n");

    double tp0 = now_s();
    int32_t next_tok = strix_universal_prefill_batch(&eng, prompt_ids, (uint32_t)n_prompt, 0);
    double tp1 = now_s();
    free(prompt_ids);

    if (next_tok < 0) {
        fprintf(stderr, "\n[strix-metal] Prefill aborted (bounds or thermal guardrail)\n");
        strix_universal_free(&eng);
        return 1;
    }

    char piece[256];
    if (!strix_tokenizer_is_eog(&eng.tok, next_tok)) {
        size_t plen = strix_detokenize_one(&eng.tok, next_tok, piece, sizeof(piece) - 1);
        piece[plen] = '\0';
        fputs(piece, stdout); fflush(stdout);
    }

    double td0 = now_s();
    int gen_cnt = 1;
    int32_t cur = next_tok;
    for (int k = 1; k < n_predict; k++) {
        if (strix_tokenizer_is_eog(&eng.tok, cur)) break;
        uint32_t pos = (uint32_t)(n_prompt - 1 + (size_t)k);
        if (pos >= max_ctx) break;
        cur = strix_universal_step(&eng, cur, pos, 1);
        if (cur < 0) break;
        gen_cnt++;
        if (strix_tokenizer_is_eog(&eng.tok, cur)) break;
        size_t plen = strix_detokenize_one(&eng.tok, cur, piece, sizeof(piece) - 1);
        piece[plen] = '\0';
        fputs(piece, stdout); fflush(stdout);
    }
    double td1 = now_s();

    double dec_steps = (gen_cnt > 1) ? (double)(gen_cnt - 1) : 1.0;
    double dec_ms    = (td1 - td0) * 1e3;
    printf("\n--- End Output ---\n");
    printf("[strix-metal %s] prompt %zut in %.2f ms (%.1f tok/s) | decode %dt in %.2f ms (%.2f tok/s, %.2f ms/tok)\n",
           eng.hp.arch, n_prompt, (tp1 - tp0) * 1e3, ((double)n_prompt / (tp1 - tp0)),
           gen_cnt - 1, dec_ms, (dec_steps * 1000.0) / (dec_ms > 0.0 ? dec_ms : 1e-6), dec_ms / dec_steps);

    strix_universal_free(&eng);
    return 0;
}

int main(int argc, char **argv) {
    const char *model_path   = "/home/artk/.ollama/models/blobs/sha256-9eba2761cf0b88b8bc11a065a7b5b47f1b13ce820e8e492cb1010b450f9ec950";
    const char *fixture_path = "/home/artk/src/tuleelk/docs/benchmarks/2026-11-29-glm47-single-c/matched-chat/fixture.json";
    const char *kernel_dir   = (access("./build/gfx1151_asm.hsaco", R_OK) == 0) ? "./build" : "/home/artk/src/strix-metal/build";
    const char *prompt_str   = NULL;
    const char *hf_inspect   = NULL;
    int n_trials = 3;
    int n_predict = 64;
    int do_profile = 0;
    int use_graph = 1;
    int prefill_1by1 = 0;
    int raw_prompt = 0;
    int print_text = 0;
    int massive_mode = 0;
    double vram_cap_gib = 84.0;
    uint32_t max_ctx = 4096;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--fixture") == 0 && i + 1 < argc) fixture_path = argv[++i];
        else if (strcmp(argv[i], "--kernels") == 0 && i + 1 < argc) kernel_dir = argv[++i];
        else if (strcmp(argv[i], "--prompt") == 0 && i + 1 < argc) prompt_str = argv[++i];
        else if (strcmp(argv[i], "--raw-prompt") == 0) raw_prompt = 1;
        else if (strcmp(argv[i], "--prefill-1by1") == 0) prefill_1by1 = 1;
        else if (strcmp(argv[i], "--n-predict") == 0 && i + 1 < argc) n_predict = atoi(argv[++i]);
        else if (strcmp(argv[i], "--trials") == 0 && i + 1 < argc) n_trials = atoi(argv[++i]);
        else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) max_ctx = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "--profile") == 0) do_profile = 1;
        else if (strcmp(argv[i], "--no-graph") == 0) use_graph = 0;
        else if (strcmp(argv[i], "--print") == 0) print_text = 1;
        else if (strcmp(argv[i], "--massive-mode") == 0) massive_mode = 1;
        else if (strcmp(argv[i], "--vram-cap-gib") == 0 && i + 1 < argc) vram_cap_gib = atof(argv[++i]);
        else if (strcmp(argv[i], "--inspect-hf") == 0 && i + 1 < argc) hf_inspect = argv[++i];
    }

    if (hf_inspect) return run_hf_inspect(hf_inspect);

    char arch[64] = {0};
    if (peek_gguf_arch(model_path, arch, sizeof(arch)) != 0) return 1;

    // Route non-glm4moelite architectures (llama, qwen2, qwen3, qwen3moe, gemma4, etc.) to Universal Engine!
    if (strcmp(arch, "glm4moelite") != 0) {
        if (!prompt_str) prompt_str = "Write concise C functions int add(int a, int b) and int mul(int a, int b).";
        return run_universal_cli(model_path, kernel_dir, prompt_str, raw_prompt, n_predict, massive_mode, vram_cap_gib, max_ctx);
    }

    // If --prompt passed on GLM-4.7-Flash, format chat template, tokenize, and generate!
    if (prompt_str) {
        strix_glm_engine eng;
        if (strix_glm_load_ex(&eng, model_path, max_ctx, kernel_dir, massive_mode, vram_cap_gib) != 0) return 1;
        strix_tokenizer tok;
        strix_tokenizer_init(&tok, &eng.gguf);

        size_t fmt_cap = strlen(prompt_str) + 1024;
        char *fmt_buf = (char *)malloc(fmt_cap);
        const char *eff_prompt = prompt_str;
        if (!raw_prompt && strix_format_chat_prompt(&eng.gguf, prompt_str, fmt_buf, fmt_cap) == 0) {
            eff_prompt = fmt_buf;
        }
        int32_t *pids = (int32_t *)malloc((size_t)max_ctx * sizeof(int32_t));
        size_t np = strix_tokenize_ex(&tok, eff_prompt, 1, 1, pids, max_ctx > 2 ? max_ctx - 2 : 1);
        free(fmt_buf);
        if (np == 0) { free(pids); strix_tokenizer_free(&tok); strix_glm_free(&eng); return 1; }

        double tp0 = now_s();
        if (strix_glm_prefill_batch(&eng, pids, (uint32_t)np, 0) != 0) {
            free(pids); strix_tokenizer_free(&tok); strix_glm_free(&eng); return 1;
        }
        hipStreamSynchronize(eng.stream);
        double tp1 = now_s();
        free(pids);

        char piece[256];
        int32_t cur = 0;
        hipMemcpy(&cur, &eng.d_state->token_id, 4, hipMemcpyDeviceToHost);
        if (!strix_tokenizer_is_eog(&tok, cur)) {
            size_t plen = strix_detokenize_one(&tok, cur, piece, sizeof(piece) - 1);
            piece[plen] = '\0';
            fputs(piece, stdout); fflush(stdout);
        }

        double td0 = now_s();
        int gen = 1;
        for (int k = 1; k < n_predict; k++) {
            if (strix_tokenizer_is_eog(&tok, cur)) break;
            if ((uint32_t)(np - 1 + (size_t)k) >= max_ctx) break;
            if (strix_glm_step_decode(&eng, use_graph) != 0) break;
            hipMemcpyAsync(&cur, &eng.d_state->token_id, 4, hipMemcpyDeviceToHost, eng.stream);
            hipStreamSynchronize(eng.stream);
            gen++;
            if (strix_tokenizer_is_eog(&tok, cur)) break;
            size_t plen = strix_detokenize_one(&tok, cur, piece, sizeof(piece) - 1);
            piece[plen] = '\0';
            fputs(piece, stdout); fflush(stdout);
        }
        double td1 = now_s();
        double dms = (td1 - td0) * 1e3;
        double dsteps = (gen > 1) ? (double)(gen - 1) : 1.0;
        printf("\n[strix-metal glm4moelite] prefill %zut in %.2f ms (%.1f tok/s) | decode %dt in %.2f ms (%.2f tok/s, %.2f ms/tok)\n",
               np, (tp1 - tp0) * 1e3, (double)np / (tp1 - tp0), gen - 1, dms,
               (dsteps * 1000.0) / (dms > 0.0 ? dms : 1e-6), dms / dsteps);
        strix_tokenizer_free(&tok);
        strix_glm_free(&eng);
        return 0;
    }

    // Default GLM-4.7-Flash matched fixture benchmark
    char *fjson = read_entire_file(fixture_path);
    if (!fjson) return 1;
    int32_t *prompt = NULL, *expected = NULL;
    size_t n_prompt = 0, n_expected = 0;
    if (parse_json_int_array(fjson, "\"prompt_tokens\"", &prompt, &n_prompt) != 0 ||
        parse_json_int_array(fjson, "\"continuation_tokens\"", &expected, &n_expected) != 0) {
        fprintf(stderr, "Failed to parse fixture JSON\n");
        free(fjson);
        return 1;
    }
    free(fjson);
    printf("[strix-metal] Fixture loaded: %zu prompt tokens, %zu expected continuation tokens\n", n_prompt, n_expected);

    strix_glm_engine eng;
    if (strix_glm_load_ex(&eng, model_path, max_ctx, kernel_dir, massive_mode, vram_cap_gib) != 0) return 1;
    strix_tokenizer tok;
    strix_tokenizer_init(&tok, &eng.gguf);

    int32_t *gen_tokens = (int32_t *)calloc(n_expected, sizeof(int32_t));

    for (int trial = 0; trial < n_trials; trial++) {
        double tp0 = now_s();
        if (prefill_1by1) {
            for (size_t i = 0; i + 1 < n_prompt; i++) {
                if (strix_glm_step_kv_only(&eng, prompt[i], (int32_t)i, use_graph) != 0) return 1;
            }
            strix_decode_state st0 = { prompt[n_prompt - 1], (int32_t)(n_prompt - 1), (int32_t)max_ctx, 0 };
            hipMemcpyAsync(eng.d_state, &st0, sizeof(st0), hipMemcpyHostToDevice, eng.stream);
            if (strix_glm_step_decode(&eng, use_graph) != 0) return 1;
        } else {
            if (strix_glm_prefill_batch(&eng, prompt, (uint32_t)n_prompt, 0) != 0) return 1;
        }
        hipStreamSynchronize(eng.stream);
        double tp1 = now_s();

        double td0 = now_s();
        int32_t cur_tok = 0;
        hipMemcpy(&cur_tok, &eng.d_state->token_id, sizeof(int32_t), hipMemcpyDeviceToHost);
        gen_tokens[0] = cur_tok;

        for (size_t k = 1; k < n_expected; k++) {
            if (strix_glm_step_decode(&eng, use_graph) != 0) return 1;
            hipMemcpyAsync(&cur_tok, &eng.d_state->token_id, sizeof(int32_t), hipMemcpyDeviceToHost, eng.stream);
            hipStreamSynchronize(eng.stream);
            gen_tokens[k] = cur_tok;
        }
        double td1 = now_s();

        size_t exact = 0;
        int first_diff = -1;
        for (size_t k = 0; k < n_expected; k++) {
            if (gen_tokens[k] == expected[k]) exact++;
            else if (first_diff < 0) first_diff = (int)k;
        }

        double prefill_ms = (tp1 - tp0) * 1e3;
        double decode_ms  = (td1 - td0) * 1e3;
        double ms_per_tok = decode_ms / (double)(n_expected - 1);
        double tok_per_s  = 1000.0 / ms_per_tok;

        printf("Trial %d (%s): %s %zut=%.2f ms (%.1f tok/s) | STREAM decode %zut=%.2f ms (%.2f tok/s, %.2f ms/tok) | match=%zu/%zu | WALL=%.3fs",
               trial, use_graph ? "hipGraph" : "direct", prefill_1by1 ? "1BY1-PREFILL" : "BAT-PREFILL",
               n_prompt, prefill_ms, (n_prompt * 1000.0) / prefill_ms,
               n_expected - 1, decode_ms, tok_per_s, ms_per_tok, exact, n_expected, (tp1 - tp0) + (td1 - td0));
        if (first_diff >= 0) printf(" [diff@%d]", first_diff);
        printf("\n");
    }

    if (print_text) {
        printf("--- Generated text preview ---\n");
        char piece[256];
        for (size_t i = 0; i < n_expected; i++) {
            size_t plen = strix_detokenize_one(&tok, gen_tokens[i], piece, sizeof(piece) - 1);
            piece[plen] = '\0';
            fputs(piece, stdout);
        }
        printf("\n--- End preview ---\n");
    }

    if (do_profile) strix_glm_profile_decode(&eng, gen_tokens[0], (int32_t)(n_prompt + 10));

    strix_tokenizer_free(&tok);
    free(gen_tokens);
    free(prompt);
    free(expected);
    strix_glm_free(&eng);
    return 0;
}
