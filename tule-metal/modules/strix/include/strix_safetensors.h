#ifndef STRIX_SAFETENSORS_H
#define STRIX_SAFETENSORS_H

#include <stddef.h>
#include <stdint.h>
#include "strix_massive.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    char     name[160];
    char     gguf_name[160]; // canonical GGUF tensor name (empty if unmapped)
    uint32_t dtype;          // maps directly to strix_dtype (F32=0, F16=1, BF16=30)
    uint32_t n_dims;
    uint64_t dims[4];        // reversed to GGUF convention (dims[0] = innermost K, dims[1] = N)
    uint32_t shard_idx;
    uint64_t data_start;     // byte offset inside shard's data payload
    uint64_t data_end;
} strix_st_tensor;

typedef struct {
    int      fd;
    uint8_t *mmap_base;   // NULL by default (zero full-shard mmap!); only lazy-mapped if shard <= 64 MiB and strix_safetensors_ptr() called
    size_t   file_size;
    uint64_t data_offset; // 8 + header_len
} strix_st_shard;

typedef struct {
    uint32_t         n_shards;
    strix_st_shard  *shards;
    uint32_t         n_tensors;
    strix_st_tensor *tensors;
    // Parsed HF config.json fields (when model_dir/config.json is present)
    char             model_type[64];
    uint32_t         hidden_size;
    uint32_t         num_hidden_layers;
    uint32_t         num_attention_heads;
    uint32_t         num_key_value_heads;
    uint32_t         head_dim;
    uint32_t         intermediate_size;
    uint32_t         vocab_size;
    float            rms_norm_eps;
    float            rope_theta;
    int              tie_word_embeddings;
    uint32_t         num_experts;
    uint32_t         num_experts_per_tok;
    uint32_t         moe_intermediate_size;
    uint32_t         sliding_window;
    uint32_t         max_position_embeddings;
} strix_safetensors_dir;

// Opens either a single .safetensors file OR a Hugging Face directory (model.safetensors / sharded index + config.json)
// Reads ONLY the 8-byte header size + JSON header via pread (zero full-shard mmap -> safe on 150+ GB BF16 models on 30 GiB host RAM!).
int strix_safetensors_open(strix_safetensors_dir *st, const char *path_or_dir);
void strix_safetensors_close(strix_safetensors_dir *st);
const strix_st_tensor *strix_safetensors_find(const strix_safetensors_dir *st, const char *name);

// Lazy-maps ONLY small (< 64 MiB) test shards on demand; returns NULL on shards >= 64 MiB (use strix_safetensors_upload_tensor!).
const void *strix_safetensors_ptr(const strix_safetensors_dir *st, const strix_st_tensor *t);

// Zero-OOM chunked pread + POSIX_FADV_DONTNEED upload of a safetensors weight tensor into VRAM or 12 GiB hipHostMallocMapped spill!
int strix_safetensors_upload_tensor(
    const strix_safetensors_dir *st,
    const strix_st_tensor *t,
    strix_massive_ctx *mc,
    int allow_host_spill,
    void **d_out_gpu_ptr,
    int *out_in_host);

// Direct host pread into caller buffer without mmap
int strix_safetensors_read_tensor(
    const strix_safetensors_dir *st,
    const strix_st_tensor *t,
    void *dst,
    size_t nbytes);

// Maps Hugging Face tensor names (model.embed_tokens.weight, lm_head.weight, model.layers.%u.*, etc.)
// to canonical GGUF tensor names (token_embd.weight, output.weight, blk.%u.*, etc.). Returns 0 on success, -1 if unmapped.
int strix_hf_tensor_to_gguf(const char *hf_name, char *gguf_name, size_t cap);

#ifdef __cplusplus
}
#endif
#endif
