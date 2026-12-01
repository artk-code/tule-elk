# Tule Elk inference plan review — 2026-11-17

Historical review of the catalog-only starting point. The native Rust execution milestone implemented later on the same date is described in `../README.md` and `COMPATIBILITY.md`; the initial-state limitations below are retained as review history.

Scope correction: Tule Elk is a **new Rust inference engine**. Honcho, Hermes integration, authentication and AD are outside this project. Existing auth research remains separate and is not a dependency.

## References actually reviewed

- Uploaded `llama.cpp Rust Port- Component Breakdown _ Architectural Plan.pdf`, all extracted sections: architecture, execution pipeline, layer/component tables, Rust crate design, engineering decisions and five-phase roadmap. Its text is retained as `uploaded-plan.txt`; the original PDF remains in the November 17 workspace attachments.
- `../moeserve/README.md`, native `src/engine/catalog.cpp`, current GGML type IDs and GGUF reader in `/home/artk/src/llama.cpp-b12177`.
- `../moeserve/tests/benchmarks/ddr-four-modes-20261109-135006/REPORT.md` and earlier transcript requirements. The final four-mode harness did not produce three correct programs in any mode. Lower memory use is not evidence of preserved answer quality.

## Keep from the PDF

Flat tensor/graph handles; graph-lifetime allocation planning; encoded quantized weights; distinct prefill and decode paths; backend buffers/events rather than device-specific logic in model handlers; tokenizer/template metadata from the model; explicit sequence state and prefix ownership. Keep API/UI orchestration outside the numerical core.

## Corrections before implementation

1. **GGUF payload alignment is not page alignment.** Default tensor alignment is 32 bytes. Mapping offsets must separately obey the OS mapping granularity. Validate tensor ranges, overlap, quant block row dimensions and checked integer arithmetic.
2. **Safe Rust does not make mutable mmap input safe.** Concurrent truncation can cause SIGBUS; external modifications can change results. Specify file lifetime/immutability or snapshot behavior before exposing borrowed mapped weights. The initial reader streams metadata and does not mmap yet.
3. **Quant block bytes can be exact; optimized floating-point reduction generally cannot.** Compare encoded layouts and dequantization exactly where defined; use documented tolerances for scalar/SIMD/GPU logits. FMA/reduction order and sampler implementations can change token decisions. Byte-identical output is a useful constrained test, not a universal architecture guarantee.
4. **Zero allocations and zero copies are measured properties.** Arena descriptors do not remove runtime scheduling, staging, sampler, KV or driver allocations. Instrument both allocation and device transfer counts.
5. **The backend effort estimate and threadpool verdict are unsupported.** The PDF's 70%+ estimate and blanket dismissal of Rayon are hypotheses. Establish a scalar reference and measure before committing to a custom spin/futex pool or physical-core pinning.
6. **Unsafe boundaries include SIMD and FFI.** The PDF both confines unsafe to mmap/hardware crates and proposes unsafe CPU intrinsics in quant crates. Isolate optimized CPU code explicitly; safe Rust kernels remain the reference. Architecture-specific GPU SDKs are still required; Rust does not make cross-compilation effortless.
7. **CUDA and ROCm are separate backend implementations/toolchains.** Do not assume a CUDA wrapper also implements HIP. Native APIs for NVIDIA, AMD and Intel must be validated separately. Vulkan is the first cross-vendor candidate; a supported API name is not a successful hardware test. Add Metal for Apple Silicon later.
8. **A replacement Jinja engine needs compatibility tests.** Minijinja is a candidate, not a proven drop-in for llama.cpp's template extensions, tool-call formatting, special tokens and reasoning boundaries. Tokenizer, prompt formatting, BOS/EOS and sampling differences must be separated from numerical differences.
9. **Split GGUF is a shard-set problem.** A single shard is not a complete model; reject declared multi-shard input until the set is validated. Raw safetensors and Unsloth training checkpoints are not interchangeable with GGUF exports.
10. **Retain MoE and platform goals in the roadmap.** The PDF postpones MoE and accelerator work too far for this project. Validate MoE tensor inventory/placement now, then a small dense CPU vertical slice, followed promptly by resident MoE and Vulkan before elaborate server/multimodal work.
11. **Avoid premature crate proliferation.** Start with focused modules. Split backend/mmap/optimized code into independently auditable crates when real implementations require it. No placeholder backend can report successful inference.
12. **No universal quality guarantee from unchanged weights.** Routing, normalization, RoPE, attention masks, accumulation, KV restore and templates can still be wrong. Keep all original experts, but verify the entire pipeline.

## Lessons carried from MoeServe and Ollama

- Default: dense ordinary loading and resident MoE. Expert movement is explicit and optional. A full expert cache can duplicate host/device backing and save no VRAM; do not promote it as a default.
- Separate encoded weights, cache duplication, KV committed/reserved capacity, activations, staging and driver overhead. Resident bytes in a proposal are not actual measured VRAM.
- Treat coherent UMA/shared memory differently from discrete GPU PCIe transfers. Shared physical RAM still has GPU heap/registration/synchronization costs. Strix measurements do not prove 16 GiB discrete GPU behavior.
- Start with demand-driven selected-expert execution and correct transfer lifetimes; add bounded multi-prefetch only after transfer/compute overlap is measured. Avoid gzip as a hot-path default given the earlier decompression cost.
- Exact-token prefix reuse must include model/template/tokenizer identity and sequence ownership. KV cache and expert cache are separate systems. Long-history prefill needs its own benchmark and restore accounting.
- Compare direct native runs separately from Ollama server orchestration and Grok tool workflows. The four-mode task had different token counts, retries, truncation and failed programs; wall time cannot rank successful-task speed there.
- Preserve the existing fixtures and baseline binaries as references. Use identical warmup, model bytes, context, prompt, template and sampler settings; validate all FizzBuzz lines independently. Record peak and moving-average VRAM, host counters and sample gaps without blindly adding overlapping RSS/GTT.

## Implementation sequence

1. **Started:** Rust GGUF catalog with checked storage layouts, unsupported-type errors, payload bounds/overlap checks and split-file refusal; whole-layer exact-weight host placement proposal; allocation-free caller-buffer scalar F32 matvec/RMSNorm references. Actual inference is not implemented yet.
2. Next: exhaustive/fuzzed container tests and per-tensor comparison to upstream, mapped backing with an explicit file-safety policy, flat tensor IDs and graph-lifetime planner. Add scalar quantized kernels with reference vectors before SIMD.
3. Dense CPU vertical slice: tokenizer/template equivalence, embeddings, attention/RoPE, KV state, greedy logits, then sampling. First checkpoint is the existing Llama 3.2 1B GGUF. No server wrapper can stand in for executing this path.
4. Resident MoE: preserve exact top-k routing and shared experts; exercise GLM MLA and one additional MoE family through separate architecture handlers. Add Vulkan with reusable shader artifacts as an explicit dependency where appropriate; distinguish native Rust orchestration from reused kernels.
5. Capacity modes: bounded expert cache, transfer events/pinned staging on discrete GPUs, optional registered shared backing on supported UMA. Require allocation readback and correctness before throughput claims.
6. Serving/UI: continuous batching, cancellation, prefix retention and OpenAI-compatible HTTP streaming. Reuse the existing desktop UI only after the engine API is real. Multimodal, speculative decoding and training/conversion tools follow the validated inference path.

## What the first build proves

Five container/placement tests initially passed; three scalar-kernel tests and two quant-format rejection tests were then added (10 passing in the final run). The real Llama catalog is 147 tensors / 1,313,251,456 encoded bytes; GLM is 844 tensors / 19,009,178,112 bytes. Both counts and totals match the existing MoeServe catalog. A 12 GiB host proposal selects GLM layers 1–34: 12,693,012,480 bytes host and 6,316,165,632 bytes remaining resident. These are encoded payload calculations, not allocations or throughput results.

Remaining limitations: selected GGUF v3 numeric formats and a 256 MiB header limit only; unknown quant types are rejected. No token generation, tokenizer, graph scheduler, mmap, GPU kernel, KV cache or model handler is claimed by this build. Ordinary F32 math reference functions are the beginning of execution, not a transformer implementation.
