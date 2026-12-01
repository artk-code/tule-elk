# Plan 05: Full Sampler Chain, Speculative Grammar, OpenAI Tool-Call Server & MTP Speculative Decoding

## Objective

Turn `strix-metal` from a single-request greedy (`argmax`) CLI benchmark into a **drop-in, ultra-low-latency OpenAI-compatible inference server** on `128strixlab` (`0.0.0.0:11436`) capable of replacing `ollama-slot` (`0.0.0.0:11435`) for Hermes Agent, `groklocalqwen`, and `qwenlocal` tool-calling loops — while pushing single-stream GLM-4.7-Flash decode from **`68 tok/s` to `110–135+ tok/s`** via speculative decoding.

---

## 1. Composable GPU+CPU Sampler Chain (`include/strix_sampler.h`, `src/sampler.c`)

Currently `src/glm_model.c` and `src/universal_model.c` end with `strix_argmax_stage1` + `strix_argmax_stage2_step` (greedy `temperature = 0` only).

### Exact Architecture (Zero Full-Vocab PCIe/UMA Copy!)
Copying `262,144 × 4 B = 1.05 MiB` of FP32 logits to host CPU every token wastes `~0.15 ms` and breaks `hipGraph` overlap. Instead:
1. **Fast Greedy Path (`temp <= 0.0f` and no grammar/penalties)**: Keep existing GPU `strix_argmax_stage1/2` (`4 B` D2H).
2. **GPU Top-256 Candidate Extraction Kernel (`strix_logits_penalize_and_top256`)**:
   - Applies recent-token `repeat_penalty` / `frequency_penalty` / `presence_penalty` directly in VRAM over a compact `d_recent_tokens[penalty_last_n]` buffer (`<= 1024` ints).
   - Reduces `d_logits[V]` (`V <= 262,144`) down to the **top 256 `(val, id)` candidates** (`2 KB` total D2H copy!).
3. **Host AVX-512 Exact Filter Chain over Top-256 (`< 5 µs` on Zen 5!)**:
   - Apply Ollama/llama.cpp-compatible filter order: `top_k` -> `temperature` -> Softmax -> `min_p` (default `0.05`) -> `top_p` -> `xtc` / `dry` -> deterministic `Xoroshiro128+` multinomial draw (`seed`).
   - *(Fallback to full-vocab D2H only when an active GBNF grammar rejects all top-256 candidates!)*

---

## 2. Speculative O(1) Grammar & Tool-Schema Masking (`src/grammar.c`)

Full-vocab GBNF scanning across `154,880–262,144` tokens on CPU takes `2–8 ms/tok` if run naively on every token, destroying `68–120 tok/s` bare-metal speed.
1. **Lazy Trigger Mode for Tool Calling**:
   - Run unconstrained (`0 µs` overhead) during normal prose and `<think>...</think>` reasoning!
   - Activate JSON-schema / GBNF state machine **only** when the stream emits `<tool_call>` (Qwen3 / GLM-4.7) or `<|tool_call>` (Gemma 4).
2. **Speculative O(1) Token Acceptance**:
   - First test the GPU's top-1 / top-16 sampled candidate IDs against the DFA (`< 2 µs` for 1 token string!). In structured JSON (`{"path": "/home/...`), `>92%` of tokens are already valid on the first try — compute the full vocab bitmask **only on the `<8%` of steps where top candidates fail validation**!

---

## 3. Pure-C `epoll` OpenAI HTTP/SSE Server + Tool-Call Parser (`src/http_server.c`)

Make `strix-metal --serve --host 0.0.0.0 --port 11436` a zero-dependency C11 server matching the exact wire expectations of Hermes Agent, `groklocalqwen` (`/home/artk/moe-baseline/harness.py`, `202,752` ctx, `16,384` max completion), and `qwenlocal`:

1. **Endpoints**:
   - `GET /health` & `GET /v1/models` (reports loaded GGUF/HF model, `max_ctx`, VRAM/spill telemetry, edge temp).
   - `POST /v1/chat/completions` (streaming `text/event-stream` SSE + non-streaming JSON; `messages[]`, `tools[]`, `tool_choice`, `response_format`, `reasoning_effort` / `thinking_budget`).
   - `POST /v1/tokenize` & `POST /v1/detokenize` (for harness token budgeting).
2. **Multi-Turn Jinja-Equivalent Chat Renderer + Streaming `<tool_call>` State Machine**:
   - Render multi-turn `system` + `user` + `assistant` (`reasoning_content` + `tool_calls`) + `tool` role arrays natively for:
     - **GLM-4.7-Flash** (`glm4moelite` native XML/JSON `<tool_call>func_name\n<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` AND Qwen-style JSON `<tool_call>{"name":...}</tool_call>` — note Ollama's GLM blob replaced the native template with ChatML, so detect both!).
     - **Qwen3 / Qwen3.5** (`<|im_start|>` + `<think>...</think>` split into `delta.reasoning_content` + `<tool_call>{...}</tool_call>` split into OpenAI `delta.tool_calls[]`!).
     - **Gemma 4** (`<|turn>user...<turn|>` + `<|channel>thought\n...<channel|>` split into `delta.reasoning_content` + `<|tool_call>...<tool_call|>`).
     - **Llama 3.x** (`<|python_tag|>` / JSON tool calls).
3. **Iteration-Level Continuous Batching (`M ∈ {1, 2, 4, 8}` Pre-Captured `hipGraph`s)**:
   - Pre-capture decode `hipGraph`s for batch buckets `M = 1, 2, 4, 8` reading `d_batch_tokens[M]` and `d_batch_pos[M]`, with chunked prefill (`chunk = 512`) interleaved between decode steps so long prefills never stall concurrent streams.

---

## 4. Breaking the Memory Wall: GLM-4.7 MTP & Zero-Weight N-Gram Speculative Decoding (`src/speculative.c`)

Single-stream GLM-4.7-Flash decode (`68 tok/s` = `14.7 ms/tok` reading `2.525 GB` active weights) is already at ~79% of physical LPDDR5X DRAM ceiling. The **only** way to reach **`110–135+ tok/s`** (`7–9 ms/tok`) on a `256 GB/s` bus is verifying `K = 3..4` tokens in a single weight read (`M = 4` `TM=4/8` GEMV takes `~16.5 ms` for 4 tokens instead of `4 × 14.7 = 58.8 ms`!).

### Dual Speculator Strategy (Critical Ollama Blob Caveat!)
- **Caveat discovered on `128strixlab`**: The live Ollama GLM-4.7-Flash blob (`sha256-9eba2761...`, `47` layers `0..46`) **stripped NextN/MTP layer 47**, whereas full Hugging Face / Unsloth GGUFs include `blk.47.*` (`eh_proj`, `enorm`, `hnorm`, shared `embed`/`lm_head`, 1 MLA+MoE MTP layer = `+3.5%` compute per draft!).
- **Implement BOTH in `src/speculative.c`**:
  1. **Zero-Weight Prompt + Output N-Gram / Suffix Automaton Draft (`--spec-ngram`, works on EVERY model & stripped Ollama blobs TODAY!)**:
     - Maintain an `O(1)` rolling suffix hash table over all prompt + generated tokens. On coding / tool-call / refactoring tasks (`FizzBuzz`, JSON schemas, file edits), `3–5`-gram suffix matches hit `40–65%` acceptance at **`0.00 ms` draft cost** -> instant **`1.4–1.9×` decode speedup (`95–125 tok/s`)** on the existing Ollama GLM/Qwen3/Gemma4 blobs!
  2. **Native GLM-4.7 / DeepSeek / Qwen3.5 MTP Layer (`--spec-mtp`, when `blk.<n_layer>.*` exists in GGUF/HF)**:
     - Draft `K = 3` tokens via `blk.47` (`~0.55 ms/draft`), verify all `1 + K = 4` tokens in **one `M = 4` forward pass** (`strix_glm_verify_m4`, reusing loaded expert weights across the 4 draft positions + tree/causal attention mask), and apply exact lossless rejection sampling (`accept` + bonus token `>= 1` guaranteed token per verify step!).

---

## 5. Verification Criteria

1. Sampler unit test (`tests/test_sampler.c`): deterministic seed reproducibility + distribution chi-squared check on `top_k`, `top_p`, `min_p`, and `repeat_penalty`.
2. Speculative decoding parity test: with `temperature = 0` (`greedy`), `--spec-ngram` (and `--spec-mtp` on unstripped GGUF) **must produce `128 / 128` 100% bit-identical token IDs** to non-speculative greedy decode while achieving **`>= 95 tok/s`** on coding prompts!
3. End-to-end harness test: point `groklocalqwen` (`/home/artk/moe-baseline/harness.py`) or Hermes OpenAI provider at `http://10.0.0.72:11436/v1` and pass a full multi-turn C/Rust tool-call loop (`read_file` -> `write_file` -> `compile` -> `verify`) with zero malformed tool calls and `0 B` VRAM leak!
