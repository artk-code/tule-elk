# API and model compatibility

Tule Elk's implementation is native Rust. OpenAI compatibility is evaluated separately from model execution, tokenizer support and hardware support. This matrix describes implemented behavior, not the requested final scope.

## HTTP surface

| Surface | Current behavior |
| --- | --- |
| `GET /health` | Local liveness and execution identity |
| `GET /capabilities` | Authenticated implementation/feature inventory |
| `GET /v1/models` and `/v1/models/{id}` | The configured model and standard model objects |
| `POST /v1/completions` | Text prompt, sampling, stop sequences, token usage, SSE |
| `POST /v1/chat/completions` | Text messages, model chat template, function tools, JSON output constraints, sampling, usage, SSE |
| `POST /v1/responses` | Text input/instructions, function-call items, JSON output constraints, usage, SSE lifecycle |
| `GET /v1/responses/{id}` | Retrieve a retained response from this process |
| `DELETE /v1/responses/{id}` | Delete a retained response |
| `POST /v1/embeddings` | Text/token-ID input and batches; L2-normalized last-token hidden state; float or base64 output |
| Native `POST /tokenize`, `/detokenize`, `/apply-template` | Authenticated token conversion and exact prompt/tool rendering/counting; no inference |
| Other API versions/endpoints | Explicit unsupported response; no fabricated success |

Chat Completions and Responses have different schemas and stream events. Responses is not implemented by simply renaming a Chat Completions URL. Chat streaming terminates with `[DONE]`; Responses emits typed lifecycle events. Output-budget exhaustion is reported as length/incomplete rather than successful completion.

The server supports one loaded model, one compute worker and up to 64 pending requests. Inkling admits up to three resident sessions in FIFO order and rotates their decode work. A single request builds its prompt prefix at a time and lets existing decoders proceed between prefill batches. `TULEELK_INKLING_SERVING_SLOTS=1|2|3` selects the resident limit. Each live session retains its own generation state and KV history. With a single slot, a request keeps the worker until completion. Other model families use that single-slot policy. The capabilities endpoint reports the configured limits, number of resident and queued requests, and decode quantum. The server returns HTTP 429 once the inference queue is full. Response storage is in memory, capped at 128 retained records, and disappears at restart. Clients can request `store=false`. It is not a durable Conversations service or background job queue.

Supported sampling includes temperature, top-p, top-k, min-p, deterministic seeds, stop strings, frequency/presence penalties, repetition penalty and token logit bias. Stop lists contain at most four nonempty strings, each at most 1024 bytes. Prompt plus requested output must fit the configured context. Nonfinite and invalid parameters are refused.

The native sampler applies top-k, temperature and top-p in that order. All three generation APIs also accept `min_p` from 0 to 1. It retains candidates whose probability at temperature 1 reaches that fraction of the most likely token's probability. The nucleus includes the mass of candidates subsequently dropped by min-p. Zero disables min-p. A zero temperature selects the highest scoring token.

`--glm-sampler ollama` on `serve` or `generate` selects the Ollama GLM-4.7-Flash filter order. It computes top-k, top-p and min-p before applying temperature to the surviving logits. Its defaults match the published Ollama `glm-4.7-flash` configuration with temperature 1, top-k 40, top-p 0.95 and min-p 0.01. Explicit request values override each default, with a nonpositive integer disabling top-k, top-p 1 disabling the nucleus filter, and min-p 0 disabling its cutoff. `/capabilities` reports the active profile and values. Both profiles use Tule's seeded random draw and break equal scores by token ID. Each engine's logits, tie handling and random number generator can affect generated tokens.

For GLM-4.7, `tuleelk serve --glm-tool-format ollama` renders one Ollama-style declaration per line inside the template's `<tools>` block. The default `native` uses the checkpoint's declarations. The compatibility option requires the standard GLM-4.7 declaration loop. On Chat Completions, property names follow the request order. On Responses, this option sorts property names recursively to match Ollama 0.40.14. Tool order and arrays such as required field names follow the request order. For the model, the Ollama format shows function names and descriptions, ordered properties, required arguments, and recognized property types, items, enums and `anyOf` alternatives. Other schema fields such as bounds, `oneOf`, `additionalProperties` and defaults can be omitted from the prompt. Both formats compile the original parameter schemas and validate every returned call against them. `GET /capabilities` reports the selected `glm_tool_format`.

Qwen3 Chat and Responses return thinking separately from visible text. The Qwen3 30B A3B Thinking 2507 checkpoint opens every assistant reply inside a thinking span. For a named or required function on a Qwen JSON tool template, callers can set Chat `reasoning_effort: "none"` or Responses `reasoning.effort: "none"` to begin directly inside the tool call. Tule prefills the function-call marker and constrains the name and arguments. Other requests for `none` on this thinking-only checkpoint return a validation error. The Qwen3 0.6B template can prefill an empty, closed span and start directly in the answer. Positive effort values allow that model to emit its own opening token. A token limit reached during reasoning returns the partial reasoning and its usage. The standard CLI prints the visible answer.

Qwen3 checkpoints with the JSON tool template support automatic calls inside their dedicated tool tokens. A tool opener can close the thinking channel. Tule validates every completed argument object against the declared function before publishing any call. Modern clients can request parallel calls and replay results by call ID. The numeric reasoning-token count includes the model's actual closing thinking token when present.

Inkling 2 Chat and Responses use the checkpoint's typed text, thinking and JSON tool blocks. Chat exposes thinking through `reasoning`. Responses streams each thinking or text block as its own output item, with the same item ID and index in the final response. Replaying the returned items and a matching `function_call_output` preserves the original assistant turn. Its effort settings are `none`, `minimal`, `low`, `medium`, `high`, `xhigh` and `max`. The checkpoint defaults to 0.9. Automatic tool selection supports multiple validated calls, subject to `parallel_tool_calls`. A named or required choice opens one native tool block and constrains its JSON body. Structured text opens the text block and constrains its JSON value. Both constrained modes start directly in the selected channel.

GLM-4.7 chat starts with the checkpoint's native thinking prefix. To skip thinking, send `"reasoning_effort":"none"` to Chat Completions or `"reasoning":{"effort":"none"}` to Responses. The model has an on/off switch. The positive effort values `minimal`, `low`, `medium`, `high` and `xhigh` all enable it. Required and named tool choices start directly under the tool grammar by default. When you request a positive effort with either choice, GLM can reason before the grammar constrains the tool call. JSON-formatted text starts directly under its grammar. `/apply-template` reports the effective Chat setting as `thinking_enabled`.

Thinking uses the same output-token budget as the final answer. The server waits for the closing GLM delimiter before streaming visible text or parsing tools. Chat sends GLM thinking through the Ollama-compatible `delta.reasoning` field as it is generated and returns `message.reasoning` for a nonstreaming request. Clients can send that field or `reasoning_content` back on an assistant message. Responses returns local GLM thinking as a typed `reasoning` output item before assistant prose or calls. Its `content` contains the generated `reasoning_text` and its `summary` is empty. Streaming delivers the same text through `response.reasoning_text.delta`. Copy the output items into the next request's `input`, followed by the matching `function_call_output` items, to retain the thought during the current user turn. The GLM template clears earlier reasoning when a new user message begins.

When replaying another provider's Responses history, Tule uses the full `reasoning_text` if available. If only readable `summary_text` is available, Tule uses the summary as context. A summary may omit details of the original reasoning. An item with only opaque encrypted reasoning requires the originating provider.

Clients can check `features.responses_reasoning_text` at `/capabilities`. Local GLM emits plaintext reasoning even when clients request optional encrypted content or a reasoning summary. The server accepts the `reasoning.encrypted_content` selector and `auto`, `concise` or `detailed` summary preferences. It omits `encrypted_content` and returns an empty `summary` array. Chat and Responses include thinking tokens in the completion total and report them in `completion_tokens_details.reasoning_tokens` or `output_tokens_details.reasoning_tokens`, respectively. A Responses request that exhausts its cap during thinking can return just an incomplete reasoning item.

Completions, Chat Completions, and Responses accept an optional `prompt_cache_key` of 1 to 64 UTF-8 bytes. Reuse the key for turns in the same conversation and supply a separate key when forking a subagent. The runtime verifies exact token prefixes across slots and keeps all named slots within the regular cache limit.

The default context is the model's declared maximum, and generation defaults to unlimited output up to the remaining context. Omitted/null/-1 limits mean unlimited; explicit positive limits cap development requests. `--ctx max`/`auto` select that window; a positive count explicitly selects a smaller one. Capabilities and model metadata report configured and model limits. KV and attention-score storage grow with the active prefix; no input truncation or automatic context shift is performed. The runtime retains up to 16 exact-token prefixes by default. The longest retained prefix can reach the full configured window, and additional idle histories have a total budget of 4 GiB. A fork can reuse shared KV while preserving a separate continuation. Model identity or context changes invalidate the cache. Each request starts with fresh grammar, counts and RNG. `--no-prefix-cache` disables reuse and releases retained KV. Embeddings use independent sessions. Cached/read and cache-write prompt counts are reported in usage. Harness preflight requires the maximum window, unlimited output, and actual rendered tools/history with remaining output space. A finite token cap cannot qualify as a baseline. Saved Grok profiles use 262,144, 202,752 or 131,072 tokens according to the model.

Only text input parts are supported. Image, audio and video inputs are rejected rather than silently dropped. Unsupported request fields and operations return explicit errors. Logprobs, multi-choice generation, token-array/batched completion inputs, `previous_response_id` continuation, durable Conversations, Files, Batches, fine-tuning, audio/image/video generation and hosted tools are not implemented. Clients can resubmit explicit text/tool history for the supported conversation path.

## Function tools and JSON output

Chat accepts modern `tools`/`tool_choice` and legacy `functions`/`function_call`. Responses accepts flat function declarations and `function_call`/`function_call_output` history items. On GLM-4.7, a modern tool turn can return multiple calls. The default `--glm-tool-stream batch` validates the full turn, then sends each call with its own ID and index. Clients can send the results back in any order using those IDs. The server places the results in call order when rendering GLM's positional tool responses. Set `parallel_tool_calls=false` to allow at most one new call in the turn. A `null` value for `limits.max_tool_calls_per_turn` in `/capabilities` means the model's output budget bounds the batch size. Llama and the legacy functions interface use a single-call format.

On GLM Chat Completions, `tuleelk serve --glm-tool-stream call` delivers each complete, schema-validated XML call as soon as it closes in an automatic, parallel tool turn. Each delta carries the full arguments, an index and a stable call ID. A later sibling error or token limit can still fail that turn after an earlier valid call was delivered. Clients needing all-or-nothing delivery can use the default batch mode. Required, named, legacy and single-call requests use full-turn validation in both modes. The `glm_chat_tool_stream` field on `/capabilities` reports the configured mode.

An agent client such as Grok executes the tools and manages its child agents. It can dispatch multiple calls from one turn and send child inference requests to the same server. Each child supplies its own history. On Inkling, children admitted together can each begin streaming before the others finish.

Required and named tool choices constrain the declared names and JSON call structure before sampling. With parallel calls enabled, GLM can generate one call object or a nonempty array of calls. A named choice applies to every call. Tule uses full argument masks when llguidance supports the schema. Otherwise, it constrains the call structure and validates every argument against the full schema before returning the batch. `/apply-template` reports the chosen constraint mode. With automatic selection, the model chooses tool calls and the server validates them. New calls must name a declared function and pass its full argument schema. Invalid or truncated calls produce a model-output error. Clients can continue a completed tool exchange after removing its function from the current tool list. Historical arguments must still be JSON objects and tool replies must match the original call IDs. Chat accepts tool results as strings or arrays of text parts. If a declaration is present, its schema also checks the historical arguments.

Tool argument schemas use native compiled value validators and an explicit Draft 7/2020-12 keyword subset: unions, bounds, patterns, nullable types, combinators including `not`, properties, homogeneous items and local schema refs/definitions are covered. Both saved Grok inventories (20 and 24 declarations) are accepted unchanged in Chat, Responses and legacy forms. `default` and `format` are annotations for tool arguments: defaults are not inserted, values are not coerced, and format annotations are removed only from the private grammar copy. Rendered declarations and full validators retain the originals. Unsupported keywords, Draft 7 tuple items, external refs, percent-escaped local refs and refs into annotation data are rejected. Declarations are limited to 32 functions and nesting to 64 levels. With automatic tools, Chat and Responses stream unambiguous introductory prose during generation. They hold potential tool syntax, JSON envelopes and ambiguous whitespace until the parser can identify the final content. Responses preserves the order of introductory prose and its following function calls.

Structured text uses Chat `response_format` or Responses `text.format`, with `text`, `json_object` or `json_schema` formats. JSON masks operate on exact decoded token bytes; no output repair or foreign inference engine is involved. Schema compilation can reject unsupported/invalid schemas or grammar limits, and no remote schema fetcher is enabled. A constrained request can still exhaust its output budget or be cancelled; that is reported as incomplete/cancelled, not a guaranteed complete JSON document. Stop strings cannot be combined with constrained JSON. Structured text output and enabled function-tool calling cannot be requested together.

Structured text accepts common Draft 7/2020-12 assertions and the compiler-supported subset: type unions, enum/const, object properties/patternProperties/required/additionalProperties, homogeneous array items (2020-12 prefixItems), bounds, multipleOf, pattern/supported formats, combinators and local schema refs/definitions. Unknown keywords, malformed values, compiler extensions, unsupported drafts, external refs and unsupported grammar assertions such as `not` fail explicitly. Structured text never falls back to the tool-envelope path. Invalid schemas return HTTP 400 before streaming headers. Property order follows schema order; arbitrary additional-property keys are not guaranteed unique. Trie/compiler setup currently repeats per request.

The schema compiler and endpoint implementation are not a claim to support every JSON Schema feature or every OpenAI structured-output feature. Constraint tests and the explicit tool-schema subset define the currently exercised behavior.

The embeddings endpoint exposes a mathematical hidden state, not a claim that Llama 3.2 has been trained or evaluated as a retrieval embedding model. It uses final-token pooling and L2 normalization. There is no dimension reduction or retrieval-quality promise.

Stream disconnects cancel generation at native token boundaries. Client backpressure is included in the runtime's reported decode duration; it is not pure kernel execution time. Inbound bearer authentication and outbound AWS signing are separate mechanisms.

## Native model profile

| Component | Current execution support |
| --- | --- |
| Architecture | Narrow validated dense Llama text profile |
| Verified real artifact | Local Llama 3.2 1B Instruct Q8_0 |
| Weight execution encodings | F32, F16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K |
| Tokenizer | GGUF Llama 3 byte-level BPE and validated equivalent merge tables |
| Attention | Causal grouped-query attention, F32 KV, sequential prefill |
| Position encoding | Adjacent-pair RoPE and supported file-provided frequency factors |
| FFN | Dense SwiGLU |
| Output | Separate projection or tied embedding weights |
| Hardware | CPU, native Rust, Rayon row parallelism |
| MoE, GPU, multimodal, recurrent/hybrid models | Not implemented |
| Other quantization formats | Catalog inspection only where recognized; execution rejected |

Unrecognized execution metadata/tensors fail at model load. GGUF support does not imply raw Safetensors support or all model families used by Ollama/Unsloth. No model weights are altered, requantized or fine-tuned by the normal inference path.

## Client validation scope

SDK smoke checks cover selected OpenAI Python versions `0.28.1`, `1.109.1`, `2.0.0` and `3.55.0`, using the local native model and recorded Python environments. This is sampled client coverage, not an all-versions guarantee. Older SDKs may require an older compatible Python interpreter; SDK/interpreter errors must be distinguished from server errors. The final validation records identify completed checks and environments. Strict response checks also cover lifecycle snapshots, actual tool choices/declarations and detailed usage. Legacy Completions nonterminal chunks correctly use `finish_reason:null`, which conflicts with the SDK strict enum; that path uses ordinary SDK decoding. The SDK base64 embedding post-decoder also conflicts with strict float-list validation, so strict checks explicitly request float output and ordinary checks cover default base64 decoding.

## Sources for API behavior

- [OpenAI Chat Completions reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- [OpenAI Responses migration guide](https://developers.openai.com/api/docs/guides/migrate-to-responses)
- [OpenAI Responses streaming events](https://developers.openai.com/api/reference/resources/responses/streaming-events)
- [AWS OpenAI-compatible Bedrock Chat Completions](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-chat-completions.html)

Compatibility with an HTTP schema does not supply unavailable modalities, hosted tools or account-level platform services. Those remain explicit roadmap work rather than implicit capabilities.

For clients that repeat the same maximum output length on every turn, start the server with `--fit-output-to-context`. Tule then uses the smaller of that maximum and the space left after the complete prompt. `/apply-template` reports the effective output allowance. A prompt that fills the entire window still returns a context error.
