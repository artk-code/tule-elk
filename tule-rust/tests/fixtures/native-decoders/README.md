# Native decoder logit fixtures

These two-layer float32 GGUFs exercise the standard full-attention Qwen2, Qwen3, Qwen3MoE, and Llama/Mixtral decoder graphs. Each has 32 vocabulary entries. Qwen2 has nonzero Q/K/V and output biases. Both Qwen3 models use per-head Q/K gains and twice as many projected query channels as residual channels. The dense Qwen3 checkpoint ties its input and output embeddings. Qwen3MoE selects two of four experts. Mixtral selects two of eight, and its full banks exceed the size of every individual GPU projection in the fixture.

Each JSON file contains the complete vocabulary logits for each successive prefix of token IDs `7,4,12,9,21`. The CPU build of llama.cpp b12177 produced them with float32 keys and values, Flash Attention disabled, and one thread. The Rust integration test checks every scalar decode and compares batched prefill and rewound caches with the same reference positions.

`generate_inkling.py` also writes `inkling2-serving.gguf`, a 640-token test checkpoint with a complete byte fallback vocabulary. The runtime uses it to test 512-row prompt batches and generation after a prefix fork.

Run `cargo test --locked --test native_decoders` from the repository root. The ordinary test reads the checked-in GGUFs and JSON. To reproduce the fixture weights and references from this directory, set `LLAMA_SRC` to the pinned llama.cpp source and `LLAMA_CPU_LIB` to its built CPU shared-library directory.

```sh
python3 generate.py
c++ -std=c++17 -O2 -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
    reference.cpp -L"$LLAMA_CPU_LIB" -Wl,-rpath,"$LLAMA_CPU_LIB" \
    -lllama -lggml -o /tmp/tule-native-decoder-reference
for model in qwen2 qwen3 qwen3moe mixtral; do
    /tmp/tule-native-decoder-reference "$LLAMA_CPU_LIB" "$model.gguf" > "$model.json"
done
```
