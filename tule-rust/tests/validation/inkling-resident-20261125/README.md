# Inkling resident experts and forked-turn memory

These measurements use Inkling 2 Mini IQ4_NL and an integrated Radeon 8060S. The default release moves biased top-eight selection, expert multiplication, ordered reduction, post-expert causal convolution and residual addition onto Vulkan for fully resident single-token decode. It caches the convolution weights and shares host attention history across forked turns. [Implementation](../../../src/gpu/vulkan/inkling_experts/resident.rs) · [Forked-turn measurements](../inkling-shared-kv-20261125/README.md)

## Full Grok three-language task

The real Grok CLI received the same task and 24-tool schema. The validator compiled and executed each source and checked its output. Task wall time and peak memory include the CLI and tool loop. The score multiplies wall seconds by peak driver VRAM in GiB, with Ollama’s score set to 1.00×. Peak driver VRAM and whole-machine Linux RAM overlap on this integrated GPU. A 1.6 GiB nominal build target in tmpfs contributed to this session’s machine-wide RAM. Peak server RSS is separately sampled. Request and event traces · [Prior paired engine traces](../inkling-speed-20261125/README.md)

| Build | Valid programs | CLI completed | Wall | Peak VRAM, GiB | Peak Linux RAM, GiB | Peak server RSS, GiB | Wall × VRAM, GiB·s | Relative to Ollama |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Ollama 0.40.18, prior run | 3/3 | yes | 7m 07.8s | 21.93 | 13.90 | — | 9,381 | 1.00× |
| Tule a6651f3, prior run | 3/3 | yes | 23m 29.4s | 20.78 | 18.46 | 10.03 | 29,286 | 3.12× |
| Tule 2686c50, batch 128 | 3/3 | yes | 28m 29.0s | 21.94 | 19.52 | 9.34 | 37,502 | 4.00× |
| Tule 0d6be85, packed IQ4 and batch 512 | 3/3 | yes | 26m 32.1s | 22.65 | 19.08 | 8.87 | 36,063 | 3.84× |
| Tule, cooperative matrix prefill and paired decode at batch 512 | 3/3 | yes | 14m 52.0s | 22.47 | 17.68 | 7.48 | 20,043 | 2.14× |

The cooperative matrix run finished 36.7% sooner than the prior Tule run and generated 8,156 reported output tokens versus 9,462. Peak server RSS fell from 10.03 to 7.48 GiB while peak VRAM rose by 1.69 GiB. The fixed-token replay below isolates the kernel improvement. [Cooperative matrix comparison and shader equivalence](../inkling-cooperative-prefill-20261125/README.md)

The native runs used eight workers, a 32,768-token context and CPU decode feedback. The packed configuration used the ordinary host-routed prefill. The separate GPU prefill switch was evaluated independently. Wall time depends on how much code and reasoning the model generates. A failed validation receives no score.

| Build | Total opening forward time | Cold opening expert time | Cold opening attention time | First tool-bearing response output tokens | All reported output tokens |
|---|---:|---:|---:|---:|---:|
| Prior Tule a6651f3 | 183.0 s | 108.6 s | 42.7 s | 793 | 9,462 |
| Resident experts 2686c50 | 183.1 s | 110.6 s | 40.8 s | 2,992 | 14,566 |
| Packed IQ4, batch 512 | 145.2 s | 80.6 s | 32.8 s | 1,397 | 16,263 |
| Cooperative matrix, batch 512 | 112.3 s | 48.8 s | 32.4 s | 1,630 | 8,156 |

## Identical-token replay

Each run processes 2,047 prompt IDs without logits, evaluates the last prompt ID separately and forces the same next 32 IDs. This follows the native serving path and excludes tool behavior and sampling from timing. Values are single observations for each batch. Raw times and counters

| Build | Batch | 2,048 prompt IDs | 32 decode IDs | Readbacks per decode ID | Dispatches per decode ID | Upload / download per decode ID |
|---|---:|---:|---:|---:|---:|---:|
| Prior Tule a6651f3 | 128 | 26.56 s | 2.34 s | 193 | 641 | 3.16 / 3.21 MiB |
| Prior Tule a6651f3 | 512 | 22.00 s | 2.56 s | 193 | 641 | 3.16 / 3.21 MiB |
| Resident experts 2686c50 | 128 | 27.67 s | 2.31 s | 145 | 689 | 4.45 / 3.61 MiB |
| Resident experts 2686c50 | 512 | 21.70 s | 2.29 s | 145 | 689 | 4.45 / 3.61 MiB |

Tule retained the first and last winning IDs of the replay, 31442 and 3079. Decode now submits one extra selection dispatch per layer visit and reads back both the updated residual and the raw expert output required for rewind. With CPU-side residual inputs and convolution history uploads, this trades fewer synchronizations for more bytes transferred. The prior installed Ollama replay of the same IDs at batch 512 took 4.10 s for the prompt and 1.16 s for decode. Its libllama call scores the last row of the full final batch. [Stock replay method](../inkling-speed-20261125/README.md)

## Shipping Radeon decode kernel

On AMD PCI 1002:1586 with RADV, the final release reads two consecutive IQ4_NL blocks together while retaining the scalar FP32 accumulation order. Relative to scalar resident decode in the same executable, this increased throughput by 9.5% after a 128-token prompt (64 forced steps) and 11.3% after a 2,048-token prompt (32 forced steps). Across those prompts, the standalone Rust prompt, fork continuations and parent continuations, the 110 recorded rows of 200,058 logits matched byte for byte. The resident and packed full Grok runs preceded this optimization. The cooperative matrix run used paired decode. Full-vocabulary checksums and timings

## Cooperative matrix prompt kernel

With `TULEELK_INKLING_IQ4_PREFILL=matrix`, the expert kernel uses half-precision inputs and weights with FP32 accumulation. On the same release binary, two 2,048-token prompts at batch 512 took 15.59 and 16.07 s with the option enabled, versus 21.32 and 21.55 s with it disabled (26.1% less time by the mean). The option uses the host router, and the single-token decoder uses the paired FP32 kernel. The different prompt arithmetic can change logits. On the standalone Rust task under the same 512-token setting, the matrix build generated valid Rust starting with `use std::fmt::Write;` and the control needed compiler feedback. This is one fixture. Exact requests, responses and standalone validation

## Standalone code and numerical behavior

| Build | First pass C/C++/Rust | After feedback | Median wall for fixed 128-token answer |
|---|---|---|---:|
| Prior Tule a6651f3 | pass/pass/fail | pass/pass/pass | 10.57 s |
| Resident experts 2686c50 | pass/pass/fail | pass/pass/pass | 9.92 s |
| Packed IQ4 candidate | pass/pass/fail | pass/pass/pass | 9.30 s |
| Paired IQ4 default eb17ccd | pass/pass/fail | pass/pass/pass | 9.17 s |
| Paired IQ4, batch 512 | pass/pass/fail | pass/pass/pass | 9.15 s |
| Cooperative matrix, batch 512 | pass/pass/pass | pass/pass/pass | 9.17 s |

On the original standalone Rust prefix, the direct probes reproduce Tule’s first token `I` (ID 40) and Ollama’s `fn` (ID 3446). The first complete batch of 128 Rust prompt positions already differs in its top-eight expert set at 3 positions on the first layer visit. At the last visit, 54 positions differ. The raw router logits differ before top-eight selection. Tule’s selected IDs were reconstructed from its FP32 logits and layer bias, and Ollama’s IDs were read from its argsort operator. The median stock gap between ranks eight and nine on the three first-layer disagreements was 0.000205. Changing mask precision in a detached control moved the first token to ID 627 and still required a compiler repair. The release keeps the original attention arithmetic. Layer-by-layer trace

The optional prompt path cuts host router synchronization. Attention still downloads about 4.00 GiB of the 6.53 GiB of prompt activations, including 2.25 GiB of queries and gates. Keeping that projection output on-device through clipping, KV update, attention and output projection is the next measurable opportunity. [Tensor-level byte attribution](../inkling-routed-prefill-20261125/README.md)

Default-path test binary SHA-256 `0174f1bfaeb5b443f6e2f072b337491504df76168b63fa1284890e506f998f0a`. The packed full run used `0d6be85`, SHA-256 `c4173c627f06e482209a55a9e0e291c0a2302ebaa8e6c6e07734d56c3f0704fa`. The matrix full run used SHA-256 `cf417d64b934a8da8e92d40d17d0806c760e06d1495ee7f06d05dd4f61c2ccbe`. The canonical release at `b5dd28c` has SHA-256 `81f97db34084d92e048ba0df579d966af50781c84f93532ca1e89d648622e232`. Trace archive checksum

## Reproduce the fastest configuration

Set `MODEL` to the published Inkling 2 Mini IQ4_NL GGUF. From the repository root, run the release server with the configuration used for the cooperative matrix Grok test.

```sh
TULEELK_INKLING_IQ4_PREFILL=matrix TULEELK_INKLING_CPU_FEEDBACK=decode \
  ./target/release/tuleelk serve --model "$MODEL" --name inkling-2-mini:latest \
  --backend vulkan --ctx 32768 --threads 8 --prefill-batch 512 --fit-output-to-context
```
