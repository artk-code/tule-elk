// Regenerate the full per-position logit references with a CPU build of llama.cpp b12177.
#include "llama.h"
#include "ggml-backend.h"
#include <array>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char **argv) {
    if (argc != 3) throw std::runtime_error("usage: reference CPU_BACKEND_DIRECTORY FIXTURE.gguf");
    ggml_backend_load_all_from_path(argv[1]);
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    auto *model = llama_model_load_from_file(argv[2], model_params);
    if (!model) throw std::runtime_error("could not load model");
    auto params = llama_context_default_params();
    params.n_ctx = 64;
    params.n_batch = 16;
    params.n_threads = params.n_threads_batch = 1;
    params.type_k = params.type_v = GGML_TYPE_F32;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto *ctx = llama_init_from_model(model, params);
    if (!ctx) throw std::runtime_error("could not create context");
    const auto vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(model));
    std::array<llama_token, 5> tokens = {7, 4, 12, 9, 21};
    std::cout << std::setprecision(9) << "[\n";
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (llama_decode(ctx, llama_batch_get_one(&tokens[i], 1)) != 0)
            throw std::runtime_error("decode failed");
        const float *logits = llama_get_logits_ith(ctx, -1);
        std::cout << "  [";
        for (int j = 0; j < vocab_size; ++j) std::cout << (j ? ", " : "") << logits[j];
        std::cout << (i + 1 < tokens.size() ? "],\n" : "]\n");
    }
    std::cout << "]\n";
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
