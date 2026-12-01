# Installed Ollama renderer capture

These captures use Ollama 0.40.18's installed Inkling renderer with the Inkling 2 Mini GGUF. The actual HTTP completion request from Ollama to its matching llama-server contains the fully rendered prompt string. A local recording shim saves that request and asks the shipped llama-server to tokenize the string with special tokens enabled. No inference is needed to inspect the input. For render-only calls, the shim returns an intentional HTTP 400 after recording. The fixture server and runner were started in a temporary installation layout against existing read-only model data. The installed executable and libraries were unchanged. Captures and scripts

| Upstream fixture | Tule before the rendering change | Stock tokens | First differing token index | Source of difference |
|---|---:|---:|---:|---|
| Named session title, 0001 | 448 | 446 | 446 | Tule appends the model role and forced tool channel |
| Parent opening, 0002 | 13,727 | 13,697 | 3,170 | Empty required fields in five tool schemas |
| Parent continuation, 0003 | 13,935 | 13,905 | 3,170 | Same five fields |
| Worker opening, 0008 | 10,414 | 10,396 | 3,137 | Empty required fields in three tool schemas |
| Worker continuation, 0011 | 10,745 | 10,727 | 3,137 | Same three fields |

The first difference in the parent opening is at UTF-8 byte 9,601, and at Unicode character 9,595. All indices start at zero. Removing the five extra serialized fields from Tule's original opening gives byte-for-byte equality across the complete 43,978-byte stock prompt. The stock length also agrees with the prompt-token count in the live Ollama benchmark. The named-title request used a forced tool in Tule and completed in 42 tokens. Stock's title request stopped at its 100-token limit. Per-input lengths, hashes and differences

In parent requests, the five affected definitions were `get_command_or_subagent_output`, `scheduler_create`, `scheduler_list`, `enter_plan_mode` and `exit_plan_mode`. The worker has only the first three. Synthetic payloads distinguished the root parameter object's treatment of an empty required list from property objects' treatment of empty descriptions, enums and required lists. Stock kept nested `properties: {}` and `additionalProperties: false`. Data under `examples`, `default` and unknown keys survived unchanged. Inspect the input and rendered schema fixtures in the archive for additional cases.

The fixed continuation probe submits the archived opening parameters to the stock runner with a 32-token output cap and requests the generated token IDs. Its first generated message begins `Let me look at the workspace first.`, as in the archived opening. The direct scoring replay uses that exact prompt and all 32 continuation IDs, 512-token batches, eight CPU workers, a 32,768-token context and the Vulkan backend shipped with Ollama. The recording helper captures each full vocabulary row before any sampler runs. The archive includes the input IDs, score hashes and commands. Stock argmax, scored IDs and full-row hash

For reproduction, extract the archive in the benchmark workspace. Run `python3 render-parity-bench/stock/capture.py` to capture the five prompts; use `continuation` to obtain the 32-token completion and `schema` to run the synthetic property-scope experiment. Build `dump_rows.c` with `cc -Wall -Wextra -O2 -shared -fPIC dump_rows.c -o dump_rows.so -ldl` in that directory. Run `python3 render-parity-bench/stock/derive_ids.py` then `render-parity-bench/stock/forced.sh` on the local GPU. The score binary used here is identified in the summary. Archive and summary hashes
