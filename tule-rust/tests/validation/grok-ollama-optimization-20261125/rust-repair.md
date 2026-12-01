# GLM Rust repair on the Radeon 8060S

The final Tule build repaired the captured failing Rust source in two writes and 28.60 seconds. Stock Ollama repaired the same source in five writes and 59.02 seconds. In a separate full Grok session, Tule produced working C, C++ and Rust on its first batch of writes and finished the task in 83.10 seconds.

## Matched automatic repair

Each row used the same first request bytes, seed source files, GLM-4.7-Flash Q4_K_M checkpoint, 202,752-token context, seed 1234, temperature 0, 4,096-token output limit, write tool and independent validator. The original opening had already produced passing C and C++ and a Rust file with five type errors. Each engine served its own isolated instance. The timer covered the repair client, its initial check, and each write and validation. Model startup and stock’s preload were outside that interval. All three engines/builds passed all three programs before the six-attempt limit.

| Engine | Rust writes | Wall | Peak VRAM | Peak GTT | Peak Linux RAM used | Wall × peak VRAM | Relative score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tule final | 2 | 28.60 s | 9.16 GiB | 9.80 GiB | 17.67 GiB | 261.97 GiB·s | 0.156× |
| Tule prior engine with the new repair client | 5 | 65.68 s | 9.97 GiB | 9.81 GiB | 18.37 GiB | 655.00 GiB·s | 0.390× |
| Stock Ollama 0.40.14 | 5 | 59.02 s | 28.44 GiB | 0.33 GiB | 8.75 GiB | 1,678.67 GiB·s | 1.000× |

The score is wall seconds multiplied by peak sampled device VRAM in GiB. Lower is better. The relative score divides by the stock run in the table. The host sampled machine-wide counters every 50 ms. VRAM, host-mapped GTT, and Linux used RAM overlap on this integrated GPU. These are single runs per configuration. An earlier stock replay solved the repair on turn two, so the current wall ratio depends on the generated repair path. The final release built from `daa2da6` has executable SHA-256 `0c3134051fc00d8f9d352dcc34826f7d8dfa8f44fe6c36a79146897139e67127`.

## Repeated failures and tool history

In the six-attempt historical automatic replay, Tule compiled its second Rust write, which printed 3,300 bytes. Writes three through six repeated the same 1,286 source bytes and the same 437 stdout bytes. The divisor branches advanced a pointer without storing the letters. The first wrong line contained a digit and NUL bytes where the validator expected `Fizz`. The historical client forwarded that output mismatch after each write. Giving the prior engine the new client prompted a fresh implementation after write four and it passed on write five. The final engine passed before reaching that trigger. Its successful Rust repair returned an owned `String`.

The client appends one follow-up when successive writes have the same validated source and observed failure, retaining each genuine tool receipt. A frozen turn-five replay with the production follow-up passed on the immediately following write. Replaying the unmodified turn on either engine still failed. Another generic wording needed a second attempt. Each of the six shipped client runs verified the completed SSE items against their argument deltas before writing the source.

The previous API rejected a stock reasoning item with a readable summary and no raw reasoning content. It also rejected explicit thinking on a named tool choice. Both returned HTTP 400 in the saved controls. The final engine accepted the stock history on the first write and accepted named calls with explicit thinking. The CPU render comparison found the first old prompt-token difference at index 124 in the ordering of the `write` schema’s properties. Fifteen of the 24 full-opening declarations previously differed. After the change, all compared declaration bytes matched the pinned Ollama renderer, including nested schemas. The archived repair streams contain the chosen output tokens and text; candidate logits were unavailable. The device and host greedy controls produced identical text across the first 24 reasoning tokens.

| Final Tule request | Writes | Wall | Peak VRAM | Peak Linux RAM used | Wall × peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Named `write` | 2 | 31.21 s | 9.33 GiB | 18.25 GiB | 291.19 GiB·s |
| Named `write` with explicit low reasoning | 4 | 72.39 s | 9.97 GiB | 17.87 GiB | 721.74 GiB·s |
| Resume stock’s recorded second request | 1 | 16.83 s | 9.46 GiB | 17.88 GiB | 159.11 GiB·s |

These request histories differ from the matched auto comparison. On held-out inputs, Tule repaired a Rust signed-integer sort/dedup program in one write and 15.04 seconds of response time. It repaired a C++ run-length program in one write and 14.14 seconds. Both passed all six independent stdin cases, including empty input. Their seeds passed three and one of those cases, respectively.

## Full Grok session

The real Grok client used its 24-tool Responses configuration with temperature 0.6, top-p 0.95, a 16,384-token output limit and up to 16 agent turns. The title request and all three coding requests completed with verified streaming tool arguments. The model wrote all three sources, issued three compile/run commands, and returned its final response. Each program compiled, exited successfully and printed the exact 413 bytes, including all 100 newlines. The entire task took 83.10 seconds and peaked at 10.71 GiB of VRAM, 9.80 GiB of GTT and 17.33 GiB of Linux used RAM for 889.95 GiB·s. The previous Tule full run took 112.57 seconds and seven coding requests. Grok closed a later dashboard-summary stream on exit after three events. The first full stock Ollama run was interrupted during the initial coding response. It had streamed 14,205 reasoning-summary delta events, emitted no completed writes, and has no score.

### Matched full-session comparison

The first 24-tool coding requests matched after omitting the per-session cache identifier. Ollama spent 469.74 s on that request and returned `response.completed` with one reasoning item, 16,384 output tokens and zero tool calls. Grok exited with status 1 after 470.17 s of process wall time and reported `empty response from model (reasoning_only)`. The validator found all three sources missing. Peak usage was 28.45 GiB of VRAM, 0.34 GiB of GTT and 7.75 GiB of Linux RAM. Only process wall time is available for this failed task. A relative full-session score requires validated output from both engines.

Tule’s source and transcript also show two unmet prompt requirements. All three final programs store labels in an array or vector but still explicitly test `% 3` and `% 5`. Grok included a prose writeup after the tool calls. The validator measures compilation and byte-exact output. The score uses those behavioral checks.

The report gives each turn’s input and output tokens, stream checks, source digests, compiler status, and stdout. The trace archive includes the original requests, full SSE and returned source, stdout/stderr, 50 ms memory samples, case launch settings, frozen CPU-rendered prompts and per-file SHA-256 checksums. Report · Trace archive · Archive checksum · [Reproduction instructions](repair-fixture/README.md)
