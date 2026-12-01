# Tule Elk native Rust validation — 17–18 November 2026

This milestone adds actual model execution in Rust, a local text inference API and optional outbound AWS SigV4. Model execution does not delegate to Ollama, llama.cpp or GGML. The requested broader engine is still unfinished: this build runs a narrow dense Llama CPU profile; MoE execution and GPU backends are not implemented. Performance benchmarking remains on hold.

## Implemented

- GGUF metadata/tensor loading with execution checks; encoded weight storage; tied or separate output projection.
- Native CPU grouped-query causal attention, file-provided RoPE factors, RMS normalization, SwiGLU, F32 KV state and row-parallel matrix operations. Prefill is sequential; intermediate prompt tokens skip the vocabulary projection. KV and attention-score storage grow with the active prefix instead of eagerly allocating the configured maximum.
- F32, F16, Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K and Q6_K decoding/matrix operations. Quantized matrices stay encoded; scratch is bounded per worker.
- One retained exact-token KV prefix, optional `--no-prefix-cache`, fresh grammar/sampling per request, and actual cache-token usage counters.
- Llama 3 byte-level BPE, model Jinja prompt rendering, sampling, stop strings, cancellation and streaming.
- Models, legacy Completions, Chat Completions, Responses create/retrieve/delete and generic hidden-state embeddings. Inbound bearer authentication, explicit validation errors, a single active inference job and bounded in-memory response storage.
- Modern and legacy function-call declarations, matched call/result histories, one call per assistant turn, buffered tool streaming and schema validation. Required/named choices mask the name/call envelope and full argument schema where supported; every call passes its complete compiled schema validator before exposure. Automatic selection remains model-driven; functions execute in the client.
- JSON object/schema output for Chat and Responses, including streaming. Constraints operate on decoded token bytes. Invalid schemas fail with HTTP 400 before SSE headers; output-budget exhaustion remains incomplete.
- Optional official Rust AWS SigV4 signing and explicit `aws-request` transport. Exact body bytes are signed and transmitted; redirects/automatic retries are disabled. This does not make inbound Tule Elk authentication AWS IAM-compatible.

See [the compatibility matrix](../../../docs/COMPATIBILITY.md) for exact endpoint, schema, model and hardware limits, and [SigV4 notes](../../../docs/SIGV4.md) for authentication details.

## Test environment

| Item | Value |
| --- | --- |
| Host | `128strixlab`, Linux x86_64 |
| Execution | Native Rust CPU, eight threads; separate Vulkan reference used only for correctness diagnosis |
| Toolchain | Rust/Cargo 1.93.1, Rust 2021 edition |
| Real checkpoint | Local Llama 3.2 1B Instruct Q8_0, `moeserve/models/llama3.2-1b.gguf` |
| Checkpoint SHA256 | `74701a8c35f6c8d9a4b91f3f3497643001d63e0c7a84e085bed452548fa88d45` |
| Checkpoint profile | 16 layers; 2,048 hidden dimensions; 32 attention / 8 KV heads; 128,256 tokens; tied output weights |
| Encoded model weight bytes | 1,313,251,456; this is weight payload size, not measured process RSS |
| Local APIs | `127.0.0.1:18088` and `:18089`, model-maximum context 131,072, bearer authentication enabled |
| Functional-test output budget | 16,384 tokens for generation; labelled negative/numerical diagnostics use small limits to exercise failures |

The maximum window is configured by default, and short requests retain only their used KV prefix. The 1B checkpoint would need 8 GiB of F32 KV plus 16 MiB of attention scores at a completely filled 131,072-token window. A small-dimensional regression exercises position 131071 and rejection of the next token; this does not establish full-window answer quality.

The evidence manifests record source and release binary hashes. Evidence records the core, default-budget, strict-response and prefix-cache validation phases. The final build includes exact-token prefix reuse; numerical kernels and model weights are unchanged. Default-budget behavior, strict response schemas and cached/fresh equivalence are checked separately. Model weights, dependency caches and binaries are excluded from Git. Existing Ollama services on ports 11434 and 11435 were not restarted or reconfigured.

## Verification results

| Check | Result |
| --- | --- |
| Default-feature Rust tests | 78 library tests, 1 CLI context regression and 8 quantization integration tests passed |
| All-feature Rust tests | 85 library tests, 1 CLI context regression and 8 quantization integration tests passed |
| Real-model tests, explicitly enabled in release mode | 4 passed: finite logits, real cached/disabled equivalence, tokenizer golden fixtures and chat-template golden fixtures |
| Quantization reference fixtures | 13,440 decoded values across 105 blocks match independent GGML output bit for bit; all seven additional formats pass |
| Tokenizer investigation | 3,033 fixed/random comparisons against the local llama.cpp tokenizer had no mismatches; 33 selected cases are committed as regression fixtures |
| Chat formatting | Six plain/tool/history fixtures match reference prompt bytes and token IDs, including retaining declarations for `tool_choice=none` |
| Numerical comparison | Three token prefixes match reference top-1 and all top-16 IDs; maximum common top-16 log-probability difference below 0.001 against F32-expanded reference weights |
| JSON constraints | Six real-model SDK checks passed: schema/Unicode/end-token bias, Chat SSE, Responses, Responses SSE, JSON-object mode and incomplete output on token exhaustion |
| Full Grok tool inventory | Passed with all 24 declarations unchanged and enabled: 10,977-token initial prompt, valid directory call, actual file-list result, 11,034-token follow-up and final filename reply |
| Prefix reuse | Follow-up reused 11,007 input positions and computed 27 new ones; actual cached/disabled short outputs match, and CLI disabling gives zero reads/writes |
| SDK error paths | Seven checks passed: 401/404/400 validation, 502 truncated call, Chat streaming exception and typed Responses failed event; a separate live busy check returned 429 |
| Function-call round trips | Five passed at full context/output budget: modern, legacy, Chat SSE, Responses and Responses SSE; tools remain enabled during replies |
| OpenAI SDK versions | 27 checks passed across 0.28.1 (3), 1.109.1 (8), 2.0.0 (8) and 3.55.0 (8), including legacy SSE; strict mode is used where the SDK types permit; generation uses 131,072 configured context and a 16,384 output budget |
| Omitted output cap | Default-budget build completed a 393-token constrained JSON reply with no cap supplied; default is now 16,384 |
| Benchmark helper tests | 33 Python tests passed for memory sampling, Rust challenge validation, harness preflight and transparent authenticated proxy behavior |
| AWS signing | Six offline signer tests passed, including the official fixed signing vector; bounded transport body-read test passed |

Default/all-feature test runs intentionally skip four checkpoint-dependent tests; the separate release command explicitly enables and passes them. No live AWS invocation, IAM permission check or SSO refresh test was performed. Two local server processes run independent functional checks; their timing is not a throughput or memory comparison.

The F32 numerical reference was expanded from the exact same Q8_0 scale/integer values by `examples/dequantize_reference.rs`, avoiding GGML's separate Q8 activation quantization when checking numerical operations. The disposable expanded checkpoint was removed after comparison. The reference was the locally modified b12177-derived llama.cpp source, identified by binary hash, rather than a claimed pristine upstream checkout. The original Q8 CPU comparison is also retained separately. These small comparisons are correctness evidence, not an exhaustive quality guarantee.

## Bugs caught and corrected

Read-only `/api/show` calls confirmed that both installed regular and slotted Ollama services advertise GLM context 202,752 and completion/tools/thinking capabilities. The other saved Grok profiles are a configuration inventory, not proof that every referenced model is currently installed.

The initial 1,024-context checks were short development smokes and are superseded by the final model-maximum checks. Saved Grok profiles require 262,144, 202,752 or 131,072 tokens according to the model, and a 16,384-token completion budget. Harness preflight now checks the configured window, actual rendered prompt counts, remaining history/output space, unchanged enabled tool declarations and retained tool replies. The new proxy preserves Authorization and exact payload bytes. It does not inject smaller caps or change tools.

Tool definitions were previously removed when a follow-up specified `tool_choice=none`, which lost the context needed for interpreting a tool result. Rendering now retains them and matches the reference fixtures. Model-produced Llama JSON function dialects are explicitly parsed; arbitrary surrounding code/text is not repaired or executed. Required/named choices now constrain generation rather than hoping a free-form answer will be a call. Full argument validators remain mandatory even when the grammar compiler uses an envelope-only mask.

Review also found that the grammar compiler treats unknown JSON Schema keywords as annotations. Tule Elk now rejects unknown/mistyped keywords, unsupported declared drafts, compiler extensions and remote refs before compilation. Every configured end-of-generation token is tested for premature rejection and acceptance after valid JSON. Parser failures are not treated as completion. Automatic tool detection now leaves ordinary JSON answers such as `{"name":"Alice","age":30}` as text.

Strict SDK validation also caught missing Responses configuration/usage fields. Lifecycle, final and failure objects now share actual accepted request settings and complete cache/reasoning usage details. Responses failures are typed `response.failed` events rather than Chat-style SDK exceptions. SDK typing limitations for legacy streaming and base64 embeddings are documented in the compatibility matrix.

The original 24-tool smoke expected final text after one call and did not retain the follow-up call fields. Its empty-text assertion failed. The independent same-prompt llama.cpp diagnosis requested `read_file`, so another call was a plausible explanation rather than proof of a broken engine. The corrected mini-client retains every raw chunk and can handle directory/file calls. Its native rerun completed a directory call and final filename reply with all 24 tools enabled. The rerun used a fresh temporary directory, so it does not establish the exact missing native output from the original case. This is a protocol fixture, not the full Grok/FizzBuzz harness.

## Reproduction

With Rust 1.93 or newer installed:

```sh
cargo test --locked --all-targets
cargo test --locked --all-features --all-targets
cargo build --release --locked --all-features
TULEELK_TEST_MODEL=/path/to/the/exact/model.gguf \
TULEELK_LLAMA3_GGUF=/path/to/the/exact/model.gguf \
  cargo test --release --locked --all-features --all-targets -- --ignored
python3 -m unittest discover -s tests -p 'test_*.py' -v
```

The development machine can substitute `bash tools/cargo-local.sh` for `cargo`. To repeat SDK checks, start the native server:

```sh
export TULEELK_SMOKE_KEY=local-test-key
target/release/tuleelk serve --model /path/to/the/exact/model.gguf \
  --listen 127.0.0.1:18088 --ctx max --threads 8 \
  --api-key-env TULEELK_SMOKE_KEY
```

Use `--strict` with supported modern SDK checks (legacy SSE decoding remains ordinary for the documented SDK type limitation). Run `tools/smoke_errors_sdk.py` for intentional failure cases. Run `tools/smoke_openai_sdk.py`, `tools/smoke_tools_sdk.py`, `tools/smoke_structured_sdk.py`, `tools/smoke_defaults_sdk.py` and `tools/smoke_grok_tools.py` using an environment containing the desired OpenAI SDK; each requires `--out DIRECTORY`. The legacy 0.28 client uses `tools/smoke_legacy_sdk.py` and NumPy. Run clients sequentially because the server admits one inference job at a time. No smoke script calls a cloud model.

## What remains before the requested comparison

The engine does not yet execute the MoE checkpoint used by the Grok/FizzBuzz harness. Native cold prefill remains token-by-token; batched prefill is not implemented. Exact-token prefix reuse now avoids recomputing matching history on follow-ups, with fresh grammar/sampling state and an explicit disable switch. MoE routing/expert operations and the CUDA/ROCm/Vulkan hardware paths must be implemented and validated before that comparison is meaningful. No fresh Grok/FizzBuzz model benchmark, wall-time ranking, DDR/VRAM comparison or speedup claim is included here.

OpenAI compatibility covers the implemented text inference subset and selected SDK releases, not every historical/future SDK or the entire hosted platform. Multimodal inference, hosted tools, Files, Batches, fine-tuning, durable Conversations, `previous_response_id`, logprobs and parallel tool calls remain unsupported. Raw Safetensors loading and other tokenizer/model families are also unfinished. Generic Llama hidden states are not a trained retrieval embedding model. Trie/grammar setup repeats per constrained request; arbitrary additional-property keys are not guaranteed unique.
