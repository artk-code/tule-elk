# Inkling single-C decode on Radeon 8060S

The fixture contains the 112 IDs rendered independently by the Tule and Ollama chat endpoints and the next 256 IDs returned by the Ollama 0.40.18 runner at temperature zero. The prompt bytes and prompt IDs matched. Both renderers encoded “Thinking effort level: 0”. Both generated a thinking channel. The checkpoint SHA-256 is `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4`. The context limit was 4,096. The first score row predicts the first generated token. The final row predicts the next token after the fixed continuation.

## Release measurements

| Path | Forward ms/token | Host waits/token | Direct dispatch recordings/token |
|---|---:|---:|---:|
| Stock Ollama libraries | 35.32 | 1 | 7,192 |
| Tule default, two fresh processes | 49.65, 49.83 | 97 | 785 |
| Tule fused handoff, two fresh processes | 49.30, 49.20 | 80 | 802 |
| Tule original opt-in handoff, one fresh process | 49.14 | — | — |

The default and fused configurations ran in alternating-pair order (default, fused, fused, default). The new variant gained 0.49 ms/token on average in this series. The original handoff was similarly fast. An earlier two-by-two series comparing the old handoff shader with the fused shader measured 49.14 and 49.32 ms/token respectively. There is no repeatable advantage for fused products in these trials. All five final Tule runs reproduced the same 257 full vocabulary rows byte for byte. The stock reference reproduced its independently captured full-score tape. A separate stock timing probe measured 34.40 ms/token.

In the default Tule phase trace, attention accounted for 20.92 ms/token and experts for 19.63 ms/token, including their waits. The fused run attributed 13.04 ms/token to the combined expert-to-attention path. Host feedback projection was 2.81 and 2.78 ms/token respectively. The fused path still submits the producer and consumer separately. It changes when the host waits, then uses a device dispatch for the consumer mix. The fused-products variant combines product generation with writes to workgroup memory inside that existing consumer dispatch.

## Replay

Build the Vulkan example and run it with the saved fixture. The harness below expects Bash, jq, the checkpoint path in `MODEL`, and the repository root as the working directory.

```bash
case_dir=tests/validation/inkling-short-c-decode
cargo build --release --features gpu-vulkan --example inkling_decode_replay
mapfile -t settings < <(jq -r 'to_entries[] | "\(.key)=\(.value)"' "$case_dir/settings.json")
env "${settings[@]}" TULEELK_INKLING_EXPERT_HANDOFF=0 TULE_BENCH_RAW=tule.f32 \
  target/release/examples/inkling_decode_replay "$MODEL" "$case_dir/fixture.json" > tule.json
```

Set `TULEELK_INKLING_EXPERT_HANDOFF=fused` to keep eligible residuals on device and compute the next reduction products while generating the mixed activations. Setting it to `1` selects the original ordered device handoff. Omission selects the ordinary serving path. These modes require full resident attention to exercise the handoff. Unsupported shapes use the existing fallback.

For the stock reference, set `LLAMA_SRC` to the b12651 llama.cpp source tree and `OLLAMA_LIB` to the installed Ollama 0.40.18 library directory containing the Vulkan and zen4 plugins. Both probes write native little-endian FP32 score rows on this machine. Each tape requires about 196 MiB. The clocks in the portable probes exclude score capture and model load.

```bash
c++ -O2 -std=c++17 -I"$LLAMA_SRC/include" -I"$LLAMA_SRC/ggml/include" \
  -I"$LLAMA_SRC/vendor/nlohmann" "$case_dir/ollama_replay.cpp" \
  -L"$OLLAMA_LIB" -Wl,-rpath,"$OLLAMA_LIB" -lllama -lggml -lggml-base -o ollama_replay
GGML_VK_VISIBLE_DEVICES=0 LD_LIBRARY_PATH="$OLLAMA_LIB:$OLLAMA_LIB/vulkan" \
  ./ollama_replay "$MODEL" "$case_dir/fixture.json" "$OLLAMA_LIB" stock.f32 > stock.json
python3 "$case_dir/compare.py" "$case_dir/fixture.json" stock.f32 tule.f32
```

The first 76 greedy choices agree. At output 77 Ollama scores the piece “ token” 0.1493 above “ label”, and Tule scores “ label” 0.1459 above “ token”. This also appears in the served reasoning text. Over the common trajectory the offline winners agree on 252 of 257 rows. The offline stock runner reproduces 253 of 256 served stock choices, so later comparisons describe the forced trajectory. Detailed scores

The queue counters cover only the 256 decode steps. Direct dispatch counts are API command recordings. One host wait may overlap required GPU execution. Multiplying time spent in waits by the number removed would overestimate the attainable speedup. The two phase profiles use exclusive host clocks. Enabling the handoff moves time previously labeled attention or experts into the combined expert-to-attention phase. Measurements
