#ifndef STRIX_TOKENIZER_H
#define STRIX_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>
#include "strix_gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t  id;
    uint32_t len;
    uint8_t  is_control_or_unk; // 1 = CONTROL(3) or UNKNOWN(2), 0 = USER_DEFINED(4)
} strix_special_tok;

typedef struct {
    const strix_gguf_file *gguf;
    int      is_gpt2_bpe;       // 1 = gpt2 byte-level BPE (Llama3, Qwen, GLM), 0 = Gemma4 / SentencePiece (▁ space)
    int      is_spm;            // 1 = scores-based SentencePiece (merges_len == 0), 0 = merge-rank BPE
    int      pre_type;          // 0=gpt2, 1=llama3/glm4 (1-3 digits), 2=qwen2 (1 digit), 3=qwen35, 4=gemma4 (newlines)
    int      add_bos;
    int      add_eos;
    int      add_space_prefix;
    int      escape_whitespaces;
    int      ignore_merges;
    int32_t  bos_id;
    int32_t  eos_id;

    // Open-addressed hash table for vocab string -> token_id
    uint32_t  hash_cap;
    int32_t  *hash_ids;
    uint32_t *hash_lens;

    // Open-addressed hash table for BPE pair (left_id, right_id) -> (merge_rank, merged_id)
    uint32_t  merge_hash_cap;
    uint64_t *merge_keys;       // ((uint64_t)left_id << 32) | (uint32_t)right_id, UINT64_MAX = empty
    int32_t  *merge_ranks;
    int32_t  *merge_out_ids;

    // Byte fallback / single-byte token lookup [0..255] -> token_id (-1 if absent)
    int32_t   byte_ids[256];

    // Exact 512-entry GPT-2 unicode codepoint <-> raw byte tables
    uint16_t  gpt2_byte_to_cp[256];
    int16_t   gpt2_cp_to_byte[512];

    // Pre-sorted special/control/user-defined tokens (longest first) + 256-bit first/last byte filter
    strix_special_tok *specials;
    uint32_t           n_specials;
    uint64_t           special_first_mask[4];
    uint64_t           special_last_mask[4];

    // O(1) per-token flags (bit0=EOG, bit1=CONTROL/UNK, bit2=USER_DEFINED, bit3=UNUSED, bit4=BYTE)
    uint8_t  *tok_flags;
} strix_tokenizer;

int  strix_tokenizer_init(strix_tokenizer *tok, const strix_gguf_file *g);
void strix_tokenizer_free(strix_tokenizer *tok);

// Rank-ordered BPE / Gemma4 / SentencePiece encode of UTF-8 text into out_ids (returns token count)
size_t strix_tokenize(const strix_tokenizer *tok, const char *text, int add_special, int32_t *out_ids, size_t max_ids);
size_t strix_tokenize_ex(const strix_tokenizer *tok, const char *text, int add_special, int parse_special, int32_t *out_ids, size_t max_ids);

// End-of-generation check across eos_id, hp.eog_ids[], token_type, and canonical EOG strings
int strix_tokenizer_is_eog(const strix_tokenizer *tok, int32_t id);

// Detokenize a single token_id into clean UTF-8 bytes (strix_detokenize_one suppresses CONTROL tokens)
size_t strix_detokenize_piece(const strix_tokenizer *tok, int32_t id, char *buf, size_t cap, int skip_special);
size_t strix_detokenize_one(const strix_tokenizer *tok, int32_t id, char *buf, size_t cap);
size_t strix_detokenize(const strix_tokenizer *tok, const int32_t *ids, size_t n_ids, char *buf, size_t cap, int skip_special);

// Render canonical single-turn chat prompt for glm4moelite, qwen2/qwen3/qwen3moe, gemma4/gemma3/gemma2, and llama
int strix_format_chat_prompt(const strix_gguf_file *g, const char *user_msg, char *out_buf, size_t out_cap);

#ifdef __cplusplus
}
#endif
#endif
