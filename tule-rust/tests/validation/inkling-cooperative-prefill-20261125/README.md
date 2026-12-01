# Inkling cooperative IQ4_NL prompt tiles on Radeon 8060S

This measurement uses the published Inkling 2 Mini GGUF on AMD Radeon 8060S. One production release binary loaded identical weights for both conditions. The matrix condition enabled `TULEELK_INKLING_IQ4_PREFILL=matrix`. The scalar condition left that variable unset. Both used host routing, eight workers and `TULEELK_INKLING_CPU_FEEDBACK=decode`.

| Same 2,048 prompt IDs and 32 forced decode IDs | Scalar | Cooperative matrix |
| --- | ---: | ---: |
| Median prompt wall time | 21.435 s | 15.830 s |
| Prompt throughput | 95.55 tok/s | 129.38 tok/s |
| Median decode wall time | 2.102 s | 2.112 s |

The replay used a 32,768-token context and 512-token prompt batches. GPU runs were exclusive and used scalar, matrix, matrix, scalar order. Each process loaded the same model before measuring inference. Prompt wall time fell 26.2% across these four runs. Both conditions picked the same highest-scoring token at the end of the prompt and after 32 forced decode IDs. Their top-64 sets shared 60 entries at each checkpoint.

A separate published-layer control used distinct pseudorandom input rows for the actual layer 12 weights. At batch 128, eight-row cooperative tiles completed in 16.67 ms versus 22.28 ms with the original tile. Relative RMS deviation over all 294,912 finite output elements was 0.0475%. Sixteen-row tiles took 24.41 ms on this sparse batch and 15.76 s on a separate 512-batch network replay versus 18.30 s for eight-row tiles. The opt-in selects eight rows for prompt batches of 64–255 and sixteen from 256 onward. The precise crossover between 128 and 512 has not been measured.

The standalone `/v1/completions` checks used the same production executable, a 4,096-token context, 512-token batches, and disabled prefix caching. The scalar run passed C and C++, and its Rust response failed. The matrix run passed all three compilers and output verifiers without a feedback turn. The Rust response started with `use std::fmt::Write;`. Wall time across the three independently generated programs was 39.74 s scalar and 42.04 s matrix. The two runs produced different text. In the independent 185-ID Rust logits probe, scalar ranked ID 40 first and matrix ranked ID 627 first. These samples establish that FP16 arithmetic can change the generated program.

The measured executable was built before a shader readability edit. The four SPIR-V modules compiled from its WGSL and from the committed WGSL were byte-identical with Naga, SPIR-V 1.5, debug names disabled, and tile-row overrides 8 and 16. Replay measurements, output hashes and SPIR-V checksums
