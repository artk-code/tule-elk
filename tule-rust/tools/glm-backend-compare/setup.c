// Aggregate model/context parameters follow the pinned headers. Rust owns the hot loop.
#include "llama.h"
#include "ggml-backend.h"
#include <string.h>
struct llama_model * open_model(const char * path, const char * plugin_dir) {
    ggml_backend_load_all_from_path(plugin_dir);
    llama_backend_init();
    ggml_backend_dev_t devs[] = { ggml_backend_dev_by_name("Vulkan0"), NULL };
    if (!devs[0]) return NULL;
    struct llama_model_params p = llama_model_default_params();
    p.devices = devs;
    p.n_gpu_layers = 999;
    return llama_model_load_from_file(path, p);
}
struct llama_context * new_context(struct llama_model * m) {
    struct llama_context_params c = llama_context_default_params();
    c.n_ctx = 4096; c.n_batch = 256; c.n_ubatch = 256;
    c.n_threads = 8; c.n_threads_batch = 8;
    c.n_outputs_max = 1; c.n_outputs_max_per_seq = 1;
    return llama_init_from_model(m, c);
}
