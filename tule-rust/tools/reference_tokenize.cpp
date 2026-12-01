// Independent validation helper only. Tule Elk never links or invokes this
// executable during inference. Link it against a separately built libllama.
#include "llama.h"
#include "json.hpp"
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 2) throw std::runtime_error("usage: reference_tokenize MODEL.gguf < requests.json");
    llama_backend_init();
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], params);
    if (!model) throw std::runtime_error("reference model vocabulary load failed");
    auto * vocab = llama_model_get_vocab(model);
    nlohmann::json input;
    std::cin >> input;
    auto result = nlohmann::json::array();
    for (const auto & request : input) {
        const auto text = request.at("content").get<std::string>();
        const bool add = request.value("add_special", false);
        const bool parse = request.value("parse_special", false);
        int n = llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, add, parse);
        std::vector<llama_token> tokens(n < 0 ? -n : n);
        n = llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), add, parse);
        if (n < 0) throw std::runtime_error("reference tokenization allocation mismatch");
        tokens.resize(n);
        result.push_back({{"tokens", tokens}});
    }
    std::cout << result.dump() << std::endl;
    llama_model_free(model);
    llama_backend_free();
}
