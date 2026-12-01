#ifndef STRIX_GGUF_H
#define STRIX_GGUF_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STRIX_MAX_LAYERS  128
#define STRIX_MAX_EOG_IDS 16

typedef struct {
    char     name[128];
    uint32_t n_dims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t offset; // relative to data_offset
    size_t   nbytes;
} strix_gguf_tensor;

typedef struct {
    char     arch[64];
    char     tok_model[32];
    char     tok_pre[64];
    int      add_bos;
    int      add_eos;
    int      add_space_prefix; // -1 when absent in GGUF
    int      ignore_merges;
    int      has_bos_id;
    int      has_eos_id;
    uint32_t bos_token_id;
    uint32_t eos_token_id;
    int32_t  eot_token_id;
    int32_t  eom_token_id;
    int32_t  unk_token_id;
    int32_t  pad_token_id;
    int32_t  eog_ids[STRIX_MAX_EOG_IDS];
    uint32_t n_eog_ids;

    uint32_t n_layer;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_ctx;
    uint32_t n_vocab;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_head_kv_arr[STRIX_MAX_LAYERS];
    int      has_head_kv_arr;

    uint32_t head_dim;      // attention.key_length
    uint32_t value_dim;     // attention.value_length
    uint32_t head_dim_swa;  // gemma4 attention.key_length_swa
    uint32_t q_lora_rank;   // MLA
    uint32_t kv_lora_rank;  // MLA
    uint32_t rope_dim;
    uint32_t rope_dim_swa;
    float    rope_base;
    float    rope_base_swa;
    float    rms_eps;

    uint32_t swa_window;
    uint8_t  swa_pattern[STRIX_MAX_LAYERS];
    int      has_swa_pattern;
    uint32_t shared_kv_layers;
    float    final_logit_softcap;

    uint32_t n_dense_lead;
    uint32_t n_expert;
    uint32_t n_expert_used;
    uint32_t n_ff_exp;
    uint32_t n_expert_shared;
    uint32_t expert_gating_func; // 0/1=softmax, 2=sigmoid
    float    expert_weight_scale;
    int      expert_weights_norm;
} strix_hparams;

typedef struct {
    int                fd;
    uint8_t           *mmap_base; // NULL in --massive-mode zero-mmap streaming!
    size_t             file_size;
    uint64_t           data_offset;
    uint32_t           alignment;
    strix_hparams      hp;
    uint32_t           n_tensors;
    strix_gguf_tensor *tensors;
    char             **vocab;
    uint32_t           vocab_len;
    char              *vocab_arena;
    char             **merges;
    uint32_t           merges_len;
    char              *merges_arena;
    float             *tok_scores;
    int32_t           *tok_types;
    char              *chat_template;
} strix_gguf_file;

int strix_gguf_open(strix_gguf_file *g, const char *path);
int strix_gguf_open_ex(strix_gguf_file *g, const char *path, int header_only_no_full_mmap);
void strix_gguf_close(strix_gguf_file *g);
const strix_gguf_tensor *strix_gguf_find(const strix_gguf_file *g, const char *name);
const void *strix_gguf_tensor_ptr(const strix_gguf_file *g, const strix_gguf_tensor *t);

#ifdef __cplusplus
}
#endif
#endif
