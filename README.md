# Tule Elk

New inference engines. Rust when you need stability, C and asm when you need efficiency.

<p align="center">
  <img src="tule-rust/docs/assets/tuleelk-mascot.png" width="640" alt="Tule Elk, a golden elk with cyan circuit antlers">
</p>

Tule Elk is a multipurpose inference engine for running language models locally. Use the Rust engine to serve models and manage independent conversations. Use the C engine to get the most out of a supported GPU. The two commands can be installed side by side.

| Choose | When to use it |
| --- | --- |
| [`tule` · Rust](tule-rust/README.md) | **Safety, reliability, and session isolation.** The loader validates model metadata and tensor shapes. Forked conversations can reuse a common prefix while keeping subsequent changes in their own session. Use `tule` for interactive generation or HTTP serving. |
| [`tulec` · C](tule-metal/README.md) | **Power and speed on AMD Strix Halo.** The Strix implementation pairs C with hand-written assembly and HIP kernels tuned for the Radeon 8060S. Use `tulec` when prompt throughput or token latency is the priority. See the [per-model benchmarks](tule-metal/modules/strix/README.md). |

## Install and run

From the repository root, install the Rust engine with Vulkan support and inspect a GGUF model. For a CPU build, omit `--features gpu-vulkan`.

```sh
cargo install --locked --path tule-rust --root ~/.local --features gpu-vulkan
~/.local/bin/tule inspect /path/to/model.gguf
```

On Strix Halo with the ROCm toolchain, build the C engine and generate a short response. Set `ROCM` on the make command line if your SDK is in a different location from the Strix Makefile default.

```sh
make -C tule-metal install
~/.local/bin/tulec --model /path/to/model.gguf --prompt "Say hello" --n-predict 16
```

The [Strix Halo C source](tule-metal/modules/strix/src), [GPU kernels](tule-metal/modules/strix/kernels), and [tests](tule-metal/modules/strix/tests) are included in this repository. blackwell (NVIDIA) and battleimage (Intel) are reserved for future development.
