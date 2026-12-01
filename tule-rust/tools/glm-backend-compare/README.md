# GLM backend comparison from Rust

This benchmark compares native Tule Vulkan and llama.cpp Vulkan using the same Rust timer, input token IDs and greedy full-vocabulary argmax. A third mode generates until the first end-of-generation token using the llama.cpp C API. The tested C ABI and Vulkan libraries came from the local b12177 build. Use matching headers and shared libraries. [Measured results and traces](../../docs/benchmarks/2026-11-29-glm47-single-c/README.md)

## Build and run

From the Tule repository root, set LLAMA_ROOT to the llama.cpp source checkout containing the Vulkan shared libraries in build-vulkan/bin, and MODEL to the GLM-4.7-Flash Q4_K_M GGUF. The fixture contains 100 prompt IDs and 128 continuation IDs. The benchmark uses a 4,096-token context, batch 256 and eight CPU threads. Run one process at a time on an idle GPU.

```bash
export LLAMA_ROOT=/path/to/llama.cpp
export MODEL=/path/to/GLM-4.7-Flash-Q4_K_M.gguf
export GGML_PLUGIN_DIR="$LLAMA_ROOT/build-vulkan/bin"
export LD_LIBRARY_PATH="$GGML_PLUGIN_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export GGML_VK_VISIBLE_DEVICES=0

manifest=tools/glm-backend-compare/Cargo.toml
fixture=docs/benchmarks/2026-11-29-glm47-single-c/matched-chat/fixture.json

cargo build --release --locked --manifest-path "$manifest"
for mode in llama tule ggml-generate; do
    cargo run --release --locked --manifest-path "$manifest" -- \
        "$mode" "$MODEL" "$fixture" 3 > "$mode.json"
done
```

Each output contains the individual trials. Use the first for warming the loaded model. For the MoeServe library comparison, run llama mode with GGML_PLUGIN_DIR and LD_LIBRARY_PATH pointing to the compatible MoeServe engine-runtime/lib directory. For the native KV comparison, run tule mode with TULEELK_MLA_KV=f16. The checked-in report records all settings and the separate serving measurements. To reconstruct its numerical summary from the saved observations, run the following from the repository root.

```bash
python3 docs/benchmarks/2026-11-29-glm47-single-c/summarize.py
```
