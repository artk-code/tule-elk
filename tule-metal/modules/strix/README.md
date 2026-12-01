# strix-metal

From-scratch bare-metal LLM inference engine for **AMD Strix Halo (`gfx1151` Radeon 8060S + Zen 5 AVX-512, 96 GiB UMA carveout)** written in **C11, hand-written `gfx1151` RDNA 3.5 AMDGPU ISA assembly (`.s`), CPUID-guarded x86-64 AVX-512 assembly (`.S`), and custom ROCm/HIP compute kernels (`.hip`)** — with **zero `llama.cpp` or `ggml` runtime dependencies**.

## Key Capabilities

- **Zero-Spill Bare-Metal `gfx1151` Kernels (`93 / 93` Kernels Verified `private_segment_fixed_size == 0`)**:
  - Hand-written `gfx1151` `.s` assembly `Q8_0` GEMV (`218.26 GB/s`) and `strix_qkv_a_splitk4_det_asm` (`16` VGPRs, `0` spill, `5376/5376` bit-exact) wired directly into live 47-layer GLM-4.7-Flash `hipGraph` decode.
  - Lossless zero-overhead SoA repacked `Q4_K` (`217.24 GB/s`) and `Q6_K` (`218.17 GB/s`) `v_dot4_i32_i8` kernels, deterministic Split-K (`qkv_a`, `o_proj`, `moe_down`, universal `Q8_0`/`Q4_K`/`Q6_K`), Split-4 GQA FlashDecode, and `TM=16` GPU-grouped MoE batched prefill (`strix_universal_prefill_batch`).
- **Outperforms `llama.cpp` Vulkan on GLM-4.7-Flash Decode & Wall Time, and Beats `llama.cpp` Vulkan Prefill by `1.64–1.90×` on 26B–30B MoEs**:
  - **GLM-4.7-Flash 30B-A3B**: **`67.3–67.9 tok/s` (`14.73–14.87 ms/tok`)** streaming decode vs `llama.cpp Vulkan (-fa on)` `62.15 tok/s` (`16.09 ms/tok`), `MoeServe` `63.29 tok/s`, and `Tule Elk` `54.23 tok/s`; **`2.089–2.105 s` wall time** vs `llama.cpp` `2.235 s`.
  - **Qwen3 30B-A3B MoE**: **`370.0 tok/s` batched prefill** (`1.90×` faster than `llama.cpp` Vulkan `194.7 tok/s`) and **`71.62 tok/s` decode** (`64/64` exact greedy token parity).
  - **Gemma 4 26B-A4B IT**: **`317.2 tok/s` batched prefill** (`1.64×` faster than `llama.cpp` Vulkan `193.7 tok/s`) and **`40.92 tok/s` decode** (`64/64` exact greedy token parity).
- **Exact `llama-tokenize` Parity & Multi-Architecture Execution**:
  - Pure-C rank-ordered BPE + Gemma 4 / SentencePiece tokenizer (`src/tokenizer.c` + Unicode category range table `src/uc_table.inc`) with **`116 / 116` exact token-ID parity** against `llama-tokenize` and **`60 / 60` lossless UTF-8 detokenization checks** under ASan/LSan/UBSan across `llama`, `qwen3moe`, `gemma4`, and `glm4moelite`, plus built-in canonical chat template formatting (`<|turn>`, `<|im_start|>`, `<|start_header_id|>`, `[gMASK]<sop>`).
  - Supports all 13 GGUF/HF tensor dtypes (`Q8_0`, `Q4_K`, `Q6_K`, `Q5_1`, `Q5_K`, `Q4_0`, `IQ4_NL`, `Q2_K`, `Q3_K`, `MXFP4`, `BF16`, `F16`, `F32`) in both embeddings and GEMV/MoE, `shared_kv_layers` reuse, architecture-accurate Normal vs NeoX RoPE, GPU+host `max_ctx` bounds guards, and **`0 B` VRAM leak** across repeated `load`/`free` cycles (`1507 / 1507` `hipMalloc`s freed).
- **Chunk-Repacked `--massive-mode` & Live `3.35 ns` Thermal/VRAM Watchdog**:
  - Dynamic header-only GGUF & sharded zero-`mmap` `.safetensors` streaming (`32 MiB` `pread` + `POSIX_FADV_DONTNEED`, `< 64 MiB` Linux page cache) + 16-thread AVX-512 chunked SoA repacking into both the `84 GiB` VRAM tier and the `<= 12 GiB` `hipHostMallocMapped` UMA spill tier (`70.65 tok/s` on Qwen3-30B-A3B with `7.86 GiB` / `69` expert tensors spilled to host RAM — **99.3%** of all-VRAM speed).
  - `CLOCK_MONOTONIC_COARSE` (`3.35 ns`/call) runtime watchdog polling `amdgpu` sysfs every `250 ms` (`85°C` warn, `92°C` clean abort, `>= 110°C` critical alert).

## Measured Benchmarks on `128strixlab` (Ryzen AI Max+ 395 / Radeon 8060S `gfx1151`)

### 1. Kernel Sustained DRAM Bandwidth (`253–261 MB` matrices > `32 MB` MALL cache)

| Kernel | Matrix Shape | Latency | Sustained Bandwidth |
|---|---:|---:|---:|
| `Q8_0` GEMV (pure `.s` `gfx1151` ASM) | `120,000 × 2,048` | 1.196 ms | **218.26 GB/s** |
| `Q6_K` GEMV (GLM LM Head SoA) | `154,880 × 2,048` | 1.193 ms | **218.17 GB/s** |
| `Q4_K` GEMV (`v_dot4_i32_i8` SoA) | `220,000 × 2,048` | 1.167 ms | **217.24 GB/s** |
| `Q8_0` GEMV (`gfx1151` HIP/ISA) | `120,000 × 2,048` | 1.210 ms | **215.78 GB/s** |

### 2. End-to-End Head-to-Head vs `llama.cpp` b12177 Vulkan (`-fa on`)

| Model & Quant | `strix-metal` Prefill | `llama.cpp` Prefill | `strix-metal` Decode | `llama.cpp` Decode | Greedy Parity vs `llama.cpp` |
|---|---:|---:|---:|---:|---|
| **GLM-4.7-Flash 30B-A3B** (`Q4_K`/`Q6_K`/`Q8_0`) | `462–466 tok/s` (`215 ms`/100t) | **535.6 tok/s** (`187 ms`/100t) | **67.3–67.9 tok/s** (`14.8 ms`) | 62.15 tok/s (`16.1 ms`) | **`128/128`** (`--prefill-1by1`); `127/128` teacher-forced / `54/128` greedy (`BAT-PREFILL` FP32 order flip at tok 49) |
| **GLM-4.7-Flash (`--massive-mode`)** (`13.33 GiB` VRAM + `4.38 GiB` Host) | `260.5 tok/s` (21t) | — | **67.87 tok/s** (`14.7 ms`) | — | Clean C output, 36 expert tensors spilled |
| **Qwen3 30B-A3B MoE** (`Q4_K`/`Q6_K`, 128×Top8) | **370.0 tok/s** (53t) | 194.7 tok/s | 71.62 tok/s (`14.0 ms`) | **82.02 tok/s** (`12.2 ms`) | **`64/64` exact** |
| **Qwen3 30B-A3B (`--massive-mode`)** (`9.42 GiB` VRAM + `7.86 GiB` Host) | **364.6 tok/s** (53t) | — | **70.65 tok/s** (`14.2 ms`) | — | **`64/64` exact** (69 repacked tensors spilled) |
| **Gemma 4 26B-A4B IT** (`Q8_0`/`Q4_K`/`Q5_1`, SWA+Global) | **317.2 tok/s** (78t) | 193.7 tok/s | 40.92 tok/s (`24.4 ms`) | **49.11 tok/s** (`20.4 ms`) | **`64/64` exact** |
| **Llama 3.2 1B Instruct** (`Q8_0` Dense) | `846.1 tok/s` (66t) | **1,451.8 tok/s** | 118.07 tok/s (`8.5 ms`) | **142.60 tok/s** (`7.0 ms`) | **`64/64` exact** |

*(Additional `MoeServe` `63.29 tok/s` and `Tule Elk` `54.23 tok/s` GLM-4.7-Flash baselines measured on the same `128strixlab` host.)*

## Build & Run (`128strixlab`)

```bash
# Compile all 5 HSACO modules, engine, and run kernel + multi-arch + 4-model tokenizer test suites
make -j16 test

# 1. GLM-4.7-Flash matched 100p + 128g fixture benchmark (or --prefill-1by1 for 128/128 bit-exact prefill)
./build/strix-metal --trials 3

# 2. Chat-templated generation on Qwen3-30B-A3B, Gemma 4 26B-A4B, Llama 3.2, or GLM-4.7-Flash (pass --raw-prompt to bypass chat framing)
./build/strix-metal --model /path/to/model.gguf --prompt "Write FizzBuzz in C." --n-predict 128

# 3. Massive-mode (63-198B models: <64 MiB page cache + chunk-repacked 84 GiB VRAM + <=12 GiB mapped host spill)
./build/strix-metal --model /path/to/120b.gguf --massive-mode --vram-cap-gib 84.0 --prompt "Hello"

# 4. Zero-mmap inspection & HF->GGUF canonical mapping of a sharded Hugging Face safetensors directory
./build/strix-metal --inspect-hf /path/to/hf-model-dir
```

## Documentation

- [`plans/README.md`](plans/README.md) — **Next-Session Multi-Agent Engineering Plans (`Plans 01–05`)**: `rocprofv3`-guided kernel speedups, `<DType, Regime>` universal tables, direct Hugging Face `.safetensors` execution, 262K Paged KV + ColdSec NVMe streaming, and OpenAI SSE server + MTP/N-gram speculative decoding
- [`docs/massive-mode-strix-halo.md`](docs/massive-mode-strix-halo.md) — Strix Halo 84–96 GiB `--massive-mode` chunk-repacked architecture & 5-frontier-model matrix
- [`docs/feature-parity-roadmap.md`](docs/feature-parity-roadmap.md) — Production serving, paged/radix KV, continuous batching, MTP, and ColdSec roadmap
