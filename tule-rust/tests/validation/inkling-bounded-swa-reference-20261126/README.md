# Replaying the Grok opening with Ollama’s serving cache layout

Ollama 0.40.18 evaluated the 13,697-token opening in 33.34 seconds. With matching sliding-window cache settings, its standalone libllama replay took 33.62 seconds on the Radeon 8060S. An earlier replay implicitly inherited the library's full-cache default and took 54.71 seconds. Both replay runs used the same model, tokens, Vulkan backend, context of 32,768, batch and microbatch of 512, eight CPU workers and a single output-logits row. Model load and context initialization precede the timers. The HTTP server used 16 threads.

| Measurement | Earlier standalone | Corrected standalone | HTTP server |
|---|---:|---:|---:|
| Global KV cells | 32,768 | 32,768 | 32,768 |
| Local KV cells | 32,768 | 1,536 | 1,536 |
| Global Vulkan KV allocation | 1,024 MiB | 1,024 MiB | 1,024 MiB |
| Local Vulkan KV allocation | 5,120 MiB | 240 MiB | 240 MiB |
| Prompt wall time | 54.71 s | 33.62 s | 33.34 s |

The library sets `llama_context_params.swa_full` to true by default. The server overrides it to false, so the local KV cache holds the 1,024-token model window plus the 512-token physical batch. The library’s first and next top-ranked IDs were 200001 and 200008 with both cache configurations. Their scores differed slightly. The earlier operator breakdown measured a different cache layout from the serving benchmark. Raw measurements and grouped GPU operator times · Corrected first 512-token Vulkan trace · Corrected full-opening Vulkan trace

## Shader selection

On the first full 512-row batch, Vulkan bound `quantize_q8_1_x4`, `matmul_id_subgroup_iq4_nl_q8_1_1` and `matmul_id_subgroup_q8_0_q8_1_1`. Both indexed kernels used 128 threads, a 64-output by 64-route tile and 16×16×16 signed INT8 cooperative matrix instructions. Their accumulators are signed INT32 within each quantization block. A Vulkan procedure interceptor observed the installed library binding the actual pipelines and decoded the SPIR-V types, operations and specialization constants at creation. The scalar integer dot instruction did not appear in either indexed shader. Captured kernel identities

## Reproduction

The probe uses the installed Ollama libllama and Vulkan plugin, the b12651 llama.cpp headers and the Inkling 2 Mini model blob with SHA-256 `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4`. Set `LLAMA_SRC`, `OLLAMA_LIB`, and `MODEL` to those local paths. Run from this directory with exclusive access to the GPU.

```sh
tar xOf ../inkling-render-parity-20261126/stock/captures.tar.gz \
    render-parity-bench/stock/forced-ids.json > /tmp/inkling-opening-ids.json
g++ -O2 -std=c++17 -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
    -I"$LLAMA_SRC/vendor/nlohmann" stock_probe.cpp -L"$OLLAMA_LIB" \
    -Wl,-rpath-link,"$OLLAMA_LIB" -lllama -lggml -lggml-base -o /tmp/stock-probe
export LD_LIBRARY_PATH="$OLLAMA_LIB:$OLLAMA_LIB/vulkan" GGML_VK_VISIBLE_DEVICES=0
/tmp/stock-probe "$MODEL" /tmp/inkling-opening-ids.json 13697 1 512 "$OLLAMA_LIB"
```

For operator traces set `GGML_VK_PERF_LOGGER=1` and `GGML_VK_PERF_LOGGER_FREQUENCY=1` before running. The first 27 timing blocks cover the prompt and the final block covers one forced decode. The saved first block measures 512 prompt tokens with no requested logits. Vulkan timestamp timings and serving wall times measure different scopes.
