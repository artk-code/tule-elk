# tule-metal

The C engine for [Tule Elk](../README.md) runs as `tulec`. Choose it for hardware-specific performance. On AMD Strix Halo, C code manages inference and dispatches HIP and assembly kernels for prompt processing and token generation.

| Module | Hardware | Status |
| --- | --- | --- |
| [`modules/strix`](modules/strix) | AMD Strix Halo | Implemented in this repository |
| [`modules/battleimage`](modules/battleimage) | Intel | Reserved for future development |
| [`modules/blackwell`](modules/blackwell) | NVIDIA | Reserved for future development |

The [Strix C implementation](modules/strix/src), [GPU kernels](modules/strix/kernels), and [tests](modules/strix/tests) build from a regular clone. Run `make -C tule-metal install` from the repository root to install `tulec`. See the [Strix README](modules/strix/README.md) for model support and benchmarks.
