# Inkling Grok prompt and sampling parity

The revised three-language opening reaches both engines as the same 13,697 token IDs. Previously Tule inserted five redundant `"required":[]` fields into the model-facing tool declarations. The first difference was at byte 9,601, token 3,170, in the `get_command_or_subagent_output` parameters. The combined difference was 70 UTF-8 bytes and 30 tokens. The actual HTTP request and the schema used to validate calls retain the original fields. [Stock renderer capture](stock/README.md) · Per-request comparison

| Captured request | Previous Tule tokens | Updated Tule tokens | Ollama tokens | Updated comparison |
|---|---:|---:|---:|---|
| Parent opening | 13,727 | 13,697 | 13,697 | Exact |
| Parent tool follow-up | 13,935 | 13,905 | 13,905 | Exact |
| Worker opening | 10,414 | 10,396 | 10,396 | Exact |
| Worker follow-up | 10,745 | 10,727 | 10,727 | Exact |
| Forced title call | 448 | 448 | 446 | Two extra control tokens in Tule |

Tule prefixes a forced named call with the model-role and tool-invocation tokens to enforce the caller's tool choice. Ollama's renderer leaves its response channel open. The original Ollama title requests reached the 100-token limit. The observed differences on the synthetic schema capture also include Ollama dropping an empty property enum. Tule preserves that constraint in both its declarations and validator.

## Seeded sampling

In the captured opening, both HTTP clients specified temperature 0.6, top-p 0.95 and seed 1234. Ollama additionally obtained top-k 50 from the model, applied nucleus filtering before temperature, and used the llama.cpp MT19937 distribution draw. Tule's default used unlimited top-k, temperature before nucleus filtering and a different seeded generator. The new optional Inkling profile uses the measured order and draw. The original Tule and GLM profiles retain their existing behavior.

The test used the same 13,697 IDs followed by 32 actual Ollama tokens. Each engine produced 33 full vocabulary score rows, 200,058 floats per row. All 33 top-ranked tokens agreed between engines. At the first reasoning word, the top-two score gap was 0.277 in stock and 1.207 in Tule. Matching inputs and winners still leave a distributional difference. Stock reference and per-row statistics

| Input scores and target | Native filters and draw | Ollama filters, native draw | Native filters, MT draw | Ollama filters and MT draw |
|---|---:|---:|---:|---:|
| Stock scores vs installed library, 33 rows | 30/33 | 30/33 | 33/33 | 33/33 |
| Tule scores vs actual served Ollama tokens, 32 rows | 29/32 | 29/32 | 32/32 | 32/32 |

Filters can still affect lower-probability candidates. On these rows, changing the draw accounted for the difference in selected IDs. All candidate counts and selected tokens from the compatible sampler matched the installed library on stock scores; this was also checked with a 20-step synthetic distribution including single-candidate steps. The separately run stock library replay matched 31/32 actual HTTP output tokens on its own captured score rows. Forced-token agreement describes behavior along this fixed trajectory. Sampling records · Oracle, source and regression fixtures
