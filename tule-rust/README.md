# tule-rust

<p align="center">
  <img src="docs/assets/tuleelk-mascot.png" width="640" alt="Tule Elk mascot: a golden low-poly elk with cyan circuit antlers">
</p>

**tule-rust** is the native Rust inference engine in the [Tule Elk project](../README.md). Its executable is `tule` and its Cargo package is `tule-rust`.

Use `tule` when safety, reliability, and isolation between conversation histories matter. It runs GGUF text decoders in native Rust. Its original dense Llama path handles tied output heads and file-supplied RoPE factors. The dense and routed decoder now also supports Qwen2 (including Qwen2.5), Qwen3, Qwen3MoE and conventional Mixtral checkpoints. GLM-4 MoE Lite has its own attention and Vulkan implementation. The loader checks each architecture's execution metadata and tensor shapes.

Inkling 2 and fixed-depth Inkling 2 Loop have a native text decoder. Inkling 2 Mini visits 24 stored layers 48 times per token. Each visit keeps its own attention and convolution state. The decoder implements learned feedback between passes, hybrid local/global attention, and routed SITU experts. On Vulkan, compatible devices keep routed SITU activations on-device through expert reduction and combine the loop controller projections in one submission. The hybrid attention kernel uses packed F16 keys and values, with a sliding window for local layers. CPU attention handles short requests and configurations outside the GPU memory budget. On compatible Vulkan devices with all 128 expert planes resident, single-token decode selects eight experts on the GPU and combines their outputs with the post-expert convolution and residual addition before one readback. Explicit weight budgets and unsupported devices use the portable path. Sampling runs on the CPU. Forked turns share 128-token pages of host attention history and copy the tail when a branch writes to it. [Forked-turn memory measurements](tests/validation/inkling-shared-kv-20261125/README.md)

Inkling accepts `--prefill-batch` values from 1 to 2,048 and defaults to 128. Larger batches process more prompt tokens per forward pass and can use more temporary memory. Prefix rewind checkpoints stay 128 tokens apart. [Inkling resident experts, timings and three-language Grok validation](tests/validation/inkling-resident-20261125/README.md)

For an Inkling server, `--inkling-secondary-cache-mib 24576` permits up to 24 GiB of combined host history and device mirrors for idle secondary workers. The default is 4096 MiB except on the verified large-carveout Radeon described below. The server allocates storage as histories grow, protects the longest idle history separately, and retains at most 16 idle histories in all. Model weights, active requests and the protected history are outside this budget. The numeric environment setting is `TULEELK_INKLING_SECONDARY_TOTAL_MIB`. The command-line option takes precedence. An optional `TULEELK_INKLING_SECONDARY_HOST_MIB` further limits the host portion. Inspect `/capabilities` under `prefix_cache` for the effective budgets and retained bytes.

Use `--inkling-secondary-cache-mib auto` to size the idle cache after weight placement and refresh it whenever a prefix returns. Linux probes available RAM and cgroup v2 limits. GPU runs also require a unique matching AMD DRM device. The allowance uses the smaller host or device headroom after reserving 15% of each capacity and working space for two prefill batches (at least 1 GiB). A RADV Radeon 1002:1586 whose DRM VRAM carveout exceeds physical Linux RAM instead gets independently enforced host and device allowances. Device pressure releases secondary mirrors, and host pressure evicts secondary histories. Missing telemetry gives zero secondary allowance. The protected primary, active fork growth and other processes can still take utilization above 85% between probes. In `/capabilities`, `prefix_cache.automatic_budget` shows each sampled limit, the working reserve and the computed allowance.

On that large-carveout Radeon, Inkling serving defaults to GPU-first idle archives and automatic split cache sizing. An explicit numeric host or total cap takes precedence. The max-VRAM profile also enables GPU-first archives on other Vulkan devices with validated headroom. The balanced profile keeps mixed host history and device mirrors, and the max-system profile keeps canonical host history. CPU serving keeps host history. Each proposed archive must fit after device reserves. Inspect `prefix_cache.archive_placement` for the selected mode, admission estimate and measured room. For a one-shot chat or completion, send `"cache_prompt": false` to skip both history lookup and archive creation for that request. Other workers keep their cached turns.


On Vulkan devices with FP16 cooperative matrices, `TULEELK_INKLING_IQ4_PREFILL=matrix` enables the host-routed Inkling IQ4_NL prompt kernel for batches of at least 64 tokens. It uses eight routed rows per expert tile below 256 tokens and sixteen from 256 tokens onward. The kernel multiplies FP16 operands and accumulates in FP32, which can change logits and generated text. The default prompt kernel uses FP32. Unsupported devices and shader compilation failures use the existing prompt path.

For Inkling with fully resident Vulkan expert weights, set `TULEELK_INKLING_IQ4_DECODE=packed` to use four lanes per IQ4_NL block during single-token expert projections. It uses FP32 vector dot products with a different summation order, which can change logits and generated text. The default preserves the original FP32 reduction order. On Radeon 8060S with RADV it reads consecutive pairs of IQ4_NL blocks together for aligned rows. Set `TULEELK_INKLING_IQ4_DECODE=scalar` to compare the original kernel. Q8_0 projections, prompt batches, and CPU or budget-limited placement keep their existing kernels.

With all 128 Inkling experts resident on Vulkan, `TULEELK_INKLING_GPU_PREFILL=1` enables experimental on-device top-eight prompt routing. IQ4_NL routes are grouped into eight-token tiles on the GPU. Q8_0 uses sparse products. Mixed placement, explicit weight budgets, and adapters without the required descriptor capacity use the existing prompt path.

With fully resident Vulkan attention and GPU prefill already enabled, set `TULEELK_INKLING_PROMPT_BRIDGE=1` to run the measured Inkling prompt schedule. Attention and expert kernels share activations on the GPU, feedback controllers feed normalized inputs directly to attention and expert routing, and the host receives the checkpoints needed for fork and rewind. On local recurrent layers, also set `TULEELK_INKLING_SHARED_FEEDBACK_CURRENT=1` to upload the common Q/K/V controller input once. Set `TULEELK_INKLING_PARALLEL_FEEDBACK_UPLOAD=1` to use a bounded worker pool for large feedback uploads. Both the default and deterministic local expert routers support these settings. For short forced-tool responses, the prompt schedule lets a ready decoder finish a bounded burst before yielding to a long prefill. Set `TULEELK_INKLING_SHORT_TOOL_BURST=0` to use the original rotation. The existing CPU and split-placement paths handle ineligible work. [Cold-opening measurements and validation](tests/validation/inkling-prompt-scheduling-20261128/README.md)

On the Radeon 8060S RADV backend, set `TULEELK_INKLING_GLOBAL_EIGHT=1` to reuse each packed KV load across eight query positions during eligible long-context global prefill. [Eight-query benchmark and remaining memory targets](tests/validation/inkling-eight-query-prefill-20261128/README.md)

Set `TULEELK_INKLING_DETERMINISTIC_ROUTER=1` before starting Tule for repeatable local Inkling expert routing on identical input activations. This mode fixes the router dot-product order across prompt and decode batches, ranks the bias-adjusted probabilities with lower expert IDs winning ties, and normalizes the eight selected weights in rank order. The accelerated selector requires Vulkan shader FP64. Portable Rust handles unsupported routing configurations. Other layers, prompt histories and sampling can still change generated text. The default uses the faster native scoring path. [Router measurements](tests/validation/inkling-router-numerics-20261127/README.md)

Set `TULEELK_INKLING_EXPERT_HANDOFF=1` before starting Tule to keep the single-token expert residual on the GPU through the next compatible local attention projection. The experimental path requires resident experts, an x86-64 GNU build and Vulkan hardware with shader FP64 and sufficient shared memory. Loop restarts, feedback layers and incompatible devices use the existing path. [Measured kernel and handoff results](tests/validation/inkling-parity-execution-20261127/README.md)

Set `TULEELK_INKLING_PROFILE=1` to log per-phase wall time for each forward pass. `TULEELK_INKLING_CPU_FEEDBACK=decode` caches the small F32 loop controllers in system RAM for single-token steps. For the measured Inkling 2 Mini checkpoint the decode cache uses 54 MiB of host weights on AVX-512F CPUs. Other CPUs use 108 MiB. Each controller retains F32 storage when any coefficient needs the lower 16 bits. `TULEELK_INKLING_GROUPED_PROJECTIONS=0` selects individual projections for comparison. The separate image projector requires a vision backend.

For Inkling on fully resident Vulkan, `TULEELK_INKLING_RESIDENT_ATTENTION=full` keeps the query, relative-position, sink, gate and K/V projections on the device through attention and its output projection. The same submission returns the layer output, packed K/V and convolution history needed to resume a fork. Set the option to `1` to move only the query, relative-position, sink and gate path onto Vulkan. The default (`0`) uses host preparation. The experimental modes can change logits. [Matched replay, GPU timestamps and validation](tests/validation/inkling-resident-attention-20261126/README.md)

Inkling renders optional tool parameters without empty `required` lists in model-facing declarations. The original schemas validate tool calls. For seeded Ollama comparisons, `--inkling-sampler ollama` selects GGUF sampling defaults, applies top-k and nucleus filtering before temperature, and uses the seeded MT19937 distribution draw. Inkling 2 Mini supplies top-k 50, top-p 1, min-p 0 and temperature 1. Explicit HTTP sampling settings override these defaults. The default sampler is `native`. [Prompt token and sampling comparisons](tests/validation/inkling-render-parity-20261126/README.md)

Set `TULEELK_INKLING_GPU_TIMESTAMPS=1` on a Vulkan adapter with in-pass timestamp support to log GPU microseconds for each grouped projection and attention dispatch. Resident query clipping includes the transitions between compute passes. The `inkling_gpu` JSON records give tensor offsets for grouped projections and stage names for attention. Combine this flag with `TULEELK_INKLING_PROFILE=1` to associate records with forward passes. Timestamp collection adds a profiling readback per measured submission. Use uninstrumented runs to compare wall time. Use `TULEELK_INKLING_GPU_TIMESTAMPS=buffered` to pack timestamp results into a 1 MiB page. The backend reads the page when statistics are requested, the page fills, or the backend shuts down. Collect statistics at phase boundaries to keep diagnostic map waits out of the per-operation timing interval.

Supported matrix encodings include F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q4_K, Q5_K, Q6_K and IQ4_NL. The runtime uses the checkpoint's byte BPE or Llama SentencePiece BPE. The `/v1/completions` prompt accepts ordinary text or an explicit token ID sequence. The latter can replay a rendered prompt with its exact control tokens. The architecture checks and hardware runs are described in the [model support benchmark](tests/validation/native-model-support-20261125/README.md).

## Build

Install Rust/Cargo 1.93 or newer, then:

```sh
cargo test --all-targets
cargo build --release --locked
```

`./build-local.sh` performs the tests and release build. On the development machine, `tools/cargo-local.sh` can use the ignored local Cargo installation and the earlier MoeServe compiler package; that fallback is not required by a normal Cargo installation. Model files and binaries are not included in Git.

## Generate and serve

```sh
target/release/tule generate \
  --model /path/to/llama3.2-1b.gguf \
  --prompt 'Say hello.' --ctx max --threads 8

target/release/tule serve \
  --model /path/to/llama3.2-1b.gguf \
  --name tuleelk-local --listen 127.0.0.1:8080 --ctx max --threads 8

curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"tuleelk-local","messages":[{"role":"user","content":"Say hello."}],"temperature":0,"stream":true}'
```

Use `generate --raw` for an untemplated completion. Chat generation uses the GGUF chat template through MiniJinja and explicit model control tokens. Inkling serves up to three resident requests through a single compute worker. One request prepares a prompt at a time so that later requests can reuse its cached prefix. Between prompt batches, existing decoders can run. Active decoders rotate after their first sampled token and then at most every eight tokens. Set `TULEELK_INKLING_SERVING_SLOTS=1`, `2` or `3` before starting the server to bound the number of resident KV histories. One slot serves whole requests in FIFO order. Other model families use one slot. Up to 64 additional requests may queue. Once the queue is full, further requests receive HTTP 429. Requests must fit the configured context, including their output budget. The default context is the checkpoint's full declared window (`--ctx max` or `auto`); an explicit positive count selects a smaller limit. KV and attention-score storage grow as tokens arrive, so enabling a large window does not eagerly allocate its entire cache. Inputs are never silently truncated or shifted. CLI and API generation default to unlimited output until the model stops or the remaining context is exhausted. Omit output-limit fields (or use null/-1); CLI accepts `--max-tokens unlimited`. Explicit positive caps are available for development. Context exhaustion is reported as incomplete (`length`), never as successful completion.

The default listener is loopback. Set `--api-key-env NAME_OF_SECRET_ENVIRONMENT_VARIABLE` to require a bearer token. Binding to a non-loopback address requires that option. TLS termination is separate.

The API implements an explicit text-inference subset: streaming Chat Completions, Responses, legacy Completions, function-tool round trips and last-token hidden-state embeddings. JSON output constraints run in Rust using llguidance over the model's decoded token bytes. Required/named choices constrain the call envelope, using full argument masks when supported and full argument validation in every case; automatic selection remains model-driven. Tools are executed by the client, never by the server. See [the compatibility matrix](docs/COMPATIBILITY.md) for supported fields and limitations. Hosted OpenAI services and unsupported modalities remain outside this implementation.

`GET /capabilities` reports the current execution identity and API limitations. It uses the same bearer authentication as the inference endpoints when authentication is configured.

Eligible dense models use a resident Vulkan graph with device-side attention, on-demand KV, and file-backed weight upload. The original 128-wide dense Llama path uses compensated matrix-core projections on supported adapters. Set `TULEELK_DENSE_GEMM=scalar` to compare F32 projections. On the Radeon 8060S with RADV, the measured Llama 3.2 1B, Qwen2.5 0.5B and Qwen3 0.6B geometries use resident F32 projections. Set `TULEELK_DENSE_GPU=matrix` to compare matrix execution or `extended` to test other dense geometries with 64- or 128-wide heads and up to eight query heads per KV head.

On the Vulkan matrix path, Tule groups query, key and value projections for qualified Qwen2, Qwen3, Qwen3MoE and Llama shapes and encodings on Radeon 8060S RADV. They share an input upload and a readback. Set `TULEELK_GROUPED_QKV=0` to compare separate projections or `1` to try grouping on other Vulkan matrix configurations. The grouped executor runs the projections individually when their combined buffers or weights exceed the budget.

On Radeon 8060S RADV, the qualified Qwen3-0.6B dense graph uses compensated cooperative matrix multiplication for prompt batches and specialized Q4_K matrix-vector products during decode. At 128–4,096 active tokens the qualified graph uses subgroup decode attention. Set `TULEELK_QWEN_SUBGROUP_ATTENTION=0` to compare the streaming attention kernel. Set `TULEELK_QWEN_REFINED_PREFILL=0` or `TULEELK_QWEN_Q4_DECODE=0` to compare the original paths.

With all weights resident on Radeon 8060S RADV, Qwen3-30B-A3B Q4_K_M uses a native Vulkan graph for attention, KV history, top-eight expert selection and the residual updates. The CLI defaults to 512 prompt tokens per batch on this resident graph. At 256 or more tokens, supported Radeon devices use signed INT8 cooperative matrix instructions for routed Q4_K gate/up and Q4_K or Q6_K down projections. Each 32-slot tile shares weight loads and uses two signed-byte activation planes with FP32 scaling. Gate and up reuse the same activation fragment. Empty halves of a routed tile skip the matrix product. Smaller batches use the existing expert kernels. Use `TULEELK_QWEN_MOE_EXPERTS=indexed` to compare the packed-dot path. The `backend.resident.qwen_cooperative_expert_dispatches` counter records actual matrix dispatches. FP16 prompt attention gives each subgroup 16 query rows and shares 32 keys and values across the workgroup. Set `TULEELK_QWEN_MOE_ATTENTION=tiled` to compare the portable cooperative kernel. On complete 64-token batches, compensated Q4_K and Q6_K attention projections use 128 output rows per workgroup. Set `TULEELK_QWEN_MOE_PROJECTIONS=portable` to compare the previous tile size. The eight-head decode kernel uses 64-key shards at 4,097 through 32,768 tokens. Sampling runs on the CPU. `GET /capabilities` identifies the resident graph under `backend.matrix_execution`. For numerical comparisons, `TULEELK_QWEN_MOE_KV=f32` selects FP32 history, `TULEELK_QWEN_MOE_ATTENTION=f32` selects the portable FP32 attention calculation, and `TULEELK_QWEN_MOE_EXPERTS=f32` uses FP32 expert activations. GPU reduction and rounding can change a close next-token decision.

Resident Qwen3-30B-A3B workers share a contiguous GPU KV bank when their prompts have at least 512 common tokens. The active worker decodes on that bank. On a worker switch, Tule can store the outgoing branch’s divergent rows in host RAM and restore the incoming branch. A branch with the same buffers can reuse the recorded GPU bindings. Host snapshots have a 1 GiB aggregate budget per Vulkan backend. Set `TULEELK_QWEN_HOST_KV_MIB` to change it. A value of `0` keeps divergent tails in GPU memory. A full host pool or low system or cgroup RAM also preserves the outgoing tail in GPU memory. Set `TULEELK_QWEN_SHARED_KV=0` to use independent GPU histories. `GET /capabilities` reports live host bytes, transfers, switches and recorded-plan hits under `backend.resident`.

With a smaller weight budget or `TULEELK_DENSE_GPU=matrix`, this Qwen MoE uses CPU attention and expert selection with GPU matrix products. `TULEELK_QWEN_DEVICE_ROUTES=0` selects host packing and reduction on the matrix path, and `TULEELK_QWEN_EXPERT_MATVEC=0` compares its expert kernel selection.

Set `TULEELK_DENSE_Q4_GATE=3` to enable three-plane INT8 projections on supported Vulkan adapters. During prefill this covers eligible Q4_K gate, up, down, query and attention-output projections and Q6_K down. It also enables packed Q4_K single-token FFN projections and subgroup attention through 4,096 active tokens. Other shapes use the resident Vulkan kernels.

## Optional AWS signing

```sh
cargo build --release --locked --features aws-sigv4

target/release/tule aws-request \
  --url https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/chat/completions \
  --aws-region us-east-1 --aws-service bedrock \
  --body-file request.json
```

This explicit outbound command uses the AWS credential provider chain and signs the final request bytes. It never replaces local native model execution. It supports streamed response bodies, disables redirects and automatic transport retries, and does not log signing headers. Offline tests cover signing behavior; no live IAM, SSO or Bedrock integration is claimed. See [SigV4 details](docs/SIGV4.md).

## Inspect and plan

```sh
target/release/tule inspect /path/to/model.gguf
target/release/tule plan /path/to/model.gguf 12288
```

`plan` proposes an encoded expert host budget in MiB. It does not allocate or execute expert weights; its resident-byte arithmetic excludes KV, workspace, caches and driver allocations. Dense tensors remain resident in that proposal.

## Validation

### GLM Vulkan milestones

1. With `--glm-vulkan-ops fused`, Vulkan runs the Q/K/V projections, normalization, rotary application, and causal MLA in one submission per GLM attention block. The latent KV grows on demand and stays on the device across prefix reuse. Decode includes the router projection in that submission when the weights fit together. Supported adapters project the selected experts together during decode. Grouped experts combine their rows on the device when their weights and scratch fit. Expert selection and token sampling run on the CPU. The `batched` mode preserves ordered CPU MLA for reference comparisons. The `matrix` mode uses a readback per matrix.
2. Replay identical token IDs through both Vulkan paths at 8 and 16 GiB sampled peak VRAM. For the complete Grok coding task, give Tule Elk and MoeServe the same checkpoint, prompt, sampling settings, warmup and deadline. Compile the unchanged Rust result and check all 100 output lines. Score valid completions by peak GiB multiplied by wall seconds. Record prefill, decode and CPU memory separately.

```sh
cargo build --release --locked --features gpu-vulkan --example glm_replay
python3 tools/benchmark_glm_replay.py --model /path/to/glm.gguf --vram-gib 8 16 --out /path/to/new-results
```

The replay gives each mode the same encoded-weight cache budget and measures actual sampled VRAM over load, warmup, and replay. The default leaves 3,584 MiB outside the weight cache. On the Radeon 8060S, a 7 GiB cache used about 9.74 GiB of sampled peak VRAM during the batched replay. A 4.5 GiB cache brought that peak to 6.92 GiB. Adjust `--reserve-mib` for the workload and GPU. The Grok runner accepts `peak_vram_limit_gib` and `task_timeout_seconds` in its case config. It records warmed peak VRAM and scores only completed, verified runs within both limits.

CPU inference can retain frequently reused encoded weight ranges. On Linux, Qwen3 MoE Q4_K_M and Llama-family MoE Q4_0 checkpoints default to a 512 MiB ceiling. Set `TULEELK_HOST_WEIGHT_CACHE_MIB=0` for minimum resident CPU memory, or set a positive MiB ceiling for a conventional routed model, GLM or Inkling. The cache admits a range after its second use and samples available system and cgroup RAM once per active second. Low or unavailable headroom releases retained entries. Dense resident CPU execution and GPU-resident weights bypass this cache. [CPU measurements and memory tradeoff](tests/validation/host-weight-cache-20261128/README.md)

On integrated Vulkan GPUs with mappable storage, `--gpu-host-expert-budget-mib` places routed gate/up pairs in host-mappable buffers. `--gpu-weight-budget-mib` separately bounds encoded weights in the device cache. Host and device caches populate on demand with the host placement enabled. `/capabilities` reports each encoded weight total and budget. GPU workspace and driver allocations appear in machine telemetry.

`--gpu-vram-mib` is the speed versus VRAM setting for GLM Vulkan. It selects fused attention unless another Vulkan mode is specified. Smaller values keep a smaller device weight cache, which can increase weight reloads and wall time. The engine subtracts live device KV and an allowance for workspaces and driver allocations before computing the weight cache budget. The allowance scales with the target up to 3,584 MiB. `/capabilities` reports the target, allowance, live device KV, effective weight cache budget, and execution counters. The target guides Tule Elk allocations. Actual VRAM also depends on the GPU driver and its other clients.

```sh
target/release/tule serve --model /path/to/glm.gguf --backend vulkan --ctx max \
  --gpu-vram-mib 8192 --gpu-host-expert-budget-mib 11264
```

This example uses host-mappable expert weights on an integrated GPU. Those weights consume system memory. To retain more weights on the device, raise the VRAM target, for example to `12288`. If the active KV and required matrices exhaust the target, increase the target or use a shorter context. Fused GPU reductions can change floating-point results relative to the ordered CPU path.

### Memory profiles

`--memory-profile` works with `serve`, `generate` and `eval`. For example, start a GLM server with balanced weight placement using `tule serve --model /path/to/glm.gguf --memory-profile 2`.

| Switch | Name | Weight placement |
| --- | --- | --- |
| `--memory-profile 1` | `max-vram` | Keeps weights in device VRAM where they fit. |
| `--memory-profile 2` | `balanced` | Targets half of the encoded model weights in GPU-readable system RAM on supported resident Vulkan graphs. |
| `--memory-profile 3` | `max-system` | Places as many encoded weights as fit in GPU-readable system RAM. The full graph still runs its kernels on the GPU. |

The names also work as flag values. The Vulkan planner uses the selected adapter's heap budgets and, where available, Linux free VRAM, GTT, RAM and cgroup limits. It preserves room for the host process, prefers routed gate/up weights for mapped storage and places whole weight matrices. KV and work buffers for the resident graph use VRAM. The observed split can differ from the requested fraction.

On GPU matrix backends without mapped weight placement, balanced limits the device weight cache to about half the model. Max-system sizes the cache for the largest required matrix. For Inkling and conventional routed models this accounts for individual expert slices within a GGUF tensor. Max-system also works with `--backend cpu`. Explicit MiB limits can further bound the presets. `GET /capabilities` reports the requested `memory_profile`, backend execution, and the actual device and host weight bytes under `backend.resident`.

With a supported dense or Qwen3 MoE Vulkan graph, `--gpu-weight-budget-mib` alone or with `--memory-profile 1` keeps the entire graph resident when its encoded matrices fit. A smaller cap uses the on-demand matrix cache. The cap covers encoded weights. KV, workspace and driver allocations use additional memory. Balanced placement first tries a resident graph split across VRAM and GPU-readable system RAM. The Vulkan GPU reads permanently bound expert banks in either heap. The max-system profile continues to use the bounded matrix cache on native Qwen and dense models.

For a native Qwen MoE or dense Vulkan server, `--resident-placement vram` requires device-resident graph weights. `--resident-placement mixed` requires a full graph and targets a balanced split. Both fail at startup if the selected device, graph or available budgets cannot satisfy the request. `--resident-placement stream` selects on-demand GPU matrix products and host-side attention and routing. These switches select a placement directly and are alternatives to `--memory-profile`. Use `--gpu-weight-budget-mib` for the device weight cap and `--gpu-host-expert-budget-mib` to limit mapped weights in mixed or balanced placement. The default tries VRAM first and allows GPU-readable shared weights when free VRAM is tight. On `GET /capabilities`, inspect `backend.full_gpu`, `backend.weight_placement`, and `backend.resident` for the graph selected, uploads, evictions, and encoded bytes in each heap.

On a Radeon 8060S with GLM-4.7-Flash Q4_K_M, the three presets placed 0.00, 8.85 and 13.41 GiB of the 17.70 GiB of encoded weights in system RAM. All three passed the full Grok C, C++ and Rust test. [Measured memory profiles](tests/validation/grok-ollama-optimization-20261125/README.md#numbered-memory-profiles)

### Full GPU throughput mode

With the Vulkan build, `tule serve --model /path/to/glm.gguf` can choose resident execution on Linux Radeon devices with identifiable memory counters. On supported integrated GPUs it places complete gate/up expert banks in GPU-readable shared RAM according to available GTT and host memory. KV grows with the live sequence. If the resident graph cannot fit, the projection cache populates on demand within the measured device budget. `/capabilities` reports the selected execution and weight placement.

```sh
cargo build --release --locked --features gpu-vulkan
target/release/tule serve --model /path/to/glm.gguf --backend vulkan --ctx max \
  --glm-vulkan-ops full --gpu-vram-mib 24576
```

Full mode loads the encoded weight banks and initial rotary window at startup. Embeddings, attention, routing, expert computation, and the output projection run on the GPU. Large prefill batches submit at most 12 layers at a time, using batch size times active context to estimate the work. A device loss or unfinished long prefill submission produces an error. With all-device weights, the VRAM target must fit the complete model, workspace, and live KV.

Prompt batches used for generation upload token IDs. With temperature zero and default penalties and token bias, each successive greedy step reuses its token and position on the GPU. Full Vulkan overlaps CPU recording with GPU work and reads the four-byte token IDs back in groups of up to eight. Stops and cancellation discard the unused predictions and rewind the speculative KV tail. Set `TULEELK_GREEDY_BURST=1` for a readback after each step. Sampling, grammar constraints, and embedding requests transfer the results they use. `/capabilities` reports graph submissions, token reuse, position uploads, and readback counts.

The runtime keeps up to 16 exact-token histories for clients that send their conversation history on each turn. A continuation reuses its own KV. A fork can copy shared KV into its own session, using device-to-device copies when attention runs on Vulkan. The GLM-4.7 Flash fallback template keeps the prompt prefix stable as user turns are added. The longest retained prefix can grow to the configured context. The default allowance for additional histories is 4 GiB. Resident Vulkan graphs on the verified large-carveout Radeon use measured host and device allowances with default or max-VRAM placement. Set `--secondary-cache-mib auto|N` at startup to select automatic sizing or a numeric MiB cap. When a chat appends messages, the server can rewind the prior session past its generation delimiter in place. Reuse checks every token ID. Under pressure the cache favors independent workers over branches whose prompts are covered elsewhere. With a Vulkan memory target, older device histories can be evicted to make room for active work. A short, unrelated request can use a temporary session. `GET /capabilities` reports retained entries and bytes. Disable reuse and release the cache with `--no-prefix-cache`.

Agent clients can provide a `prompt_cache_key` of 1 to 64 bytes for each conversation. A child with its own key can reuse an exact prefix from the parent. Advancing the child updates its own slot. The same cache limits apply to named slots.

Resident GLM reserves the known prompt extent when KV and scratch fit the device budget. Aligning the KV extent lets the matrix attention kernel serve tail batches without an extra allocation. Full Vulkan supports explicit `--prefill-batch` values up to 256 and reduces the layers per submission for wider long batches.

Radeon 8060S uses subgroup shuffles for longer single-token GLM attention with packed F16 KV. Four heads share cache reads and preserve the existing sixteen-key FP32 softmax and value accumulation order. `TULEELK_MLA_GROUPED_DECODE=0` selects the ungrouped path for comparison.

The vectorized F32 GLM decode kernel handles 64-key shards up to 16,384 context tokens on supported hardware. `TULEELK_MLA_LONG_DECODE=0` selects the original geometry. The same geometry with F16 KV is experimental and requires `TULEELK_MLA_LONG_DECODE=1`. Full Vulkan compacts sampled logits on the device when the request uses unmodified scores at temperatures from 0.05 to 1.0. The CPU still performs seeded sampling with full readback for broad distributions, score adjustments, and JSON grammar constraints.

On an integrated Vulkan device with mappable storage, full mode can put complete gate/up expert banks in GPU-readable system memory:

```sh
target/release/tule serve --model /path/to/glm.gguf --backend vulkan --ctx max \
  --glm-vulkan-ops full --gpu-vram-mib 12288 --gpu-host-expert-budget-mib 11264
```

The host budget admits complete bank pairs in layer order. Weights stay resident in their assigned memory for the lifetime of the graph, and expert selection and inference stay on the GPU. `/capabilities` reports device and shared weight allocations separately.

Vulkan selects projection kernels by quant format, tensor shape, and prompt batch size. Eligible devices use a packed dot for aligned Q8_0 projections and batch-one Q4_K expert projections. These kernels read the original GGUF blocks and keep F32 activation and accumulation. Short single-token attention can use vector loads and subgroup reductions. For benchmarking, select the corresponding generic kernels with `TULEELK_Q8_MATVEC=generic`, `TULEELK_EXPERT_GEMV=generic`, or `TULEELK_MLA_FAST_DECODE=0`.

On the Radeon 8060S, GLM prefill batches of at least 32 tokens select kernels for the measured attention and router shapes. The output, query A/B and KV projections broadcast activations across a subgroup. The head-wise key and value projections reuse weights across a 64-token tile. Both paths accumulate in ascending input-column order. Use `TULEELK_GLM_PROJECTION_TILES=wide` to reproduce the previous projection path on this adapter.

For the F16 KV configuration, `TULEELK_MLA_KV=f16 TULEELK_MLA_PREFILL=matrix` also selects native fragment accumulation on supported Strix Halo devices. The kernel retains attention values in GPU registers as it processes 64 cached keys at a time. Use `TULEELK_MLA_FRAGMENT=0` to compare the WGSL implementation at the same KV precision. The default KV format remains F32.

The Strix indexed expert kernels reuse each packed activation panel across four groups of gate/up output channels and calculate two Q6_K down rows together. For a same-precision comparison, `TULEELK_EXPERT_GATE=wide-vector` selects one channel group and `TULEELK_INDEXED_Q6=single-row` selects the previous Q6 kernel.

The batch-one F32 router uses a vectorized projection and a specialized selector for the 2,048-input, 64-expert, top-four shape on subgroup devices. Use `TULEELK_ROUTER=scalar` for an A/B run against the general kernels.

On eligible GLM-4.7-Flash shapes and batches of at least 16 rows, grouped Q4_K gate/up prefill shares each decoded weight across up to four rows routed to the same expert. Set `TULEELK_EXPERT_PREFILL=generic` to select the original kernels. The `packed` setting selects the faster packed experiment, which exceeded the existing winning-logit tolerance on a 2,048-token replay.

The grouped prefill route map also lets eligible Q6_K down projections share each decoded weight across four rows. Set `TULEELK_EXPERT_DOWN=generic` to compare against per-row down projections.

On Vulkan devices with accelerated packed signed-byte dot products and sufficient compute scratch, the GLM prefill path packs each activation block once. The indexed GEMM shares the packed panel across output rows, and gate and up use the same panel. Three signed-byte planes retain activation precision with F32 scaling and accumulation. `TULEELK_EXPERT_PREFILL=grouped` selects the F32 reference for replay comparisons.

For GLM-4.7-Flash attention, decode targets 32 keys per shard when device limits allow. `TULEELK_MLA_DECODE_TILES` selects a target from one to four 16-key tiles. `TULEELK_EXPERT_THREADS` and `TULEELK_Q8_THREADS` allow 64, 128, or 256 threads for the packed expert and projection kernels on devices that support the requested size.

On Strix Halo, single-token GLM-4.7-Flash decode uses specialized Q4_K output and Q8_0 attention projections. Set `TULEELK_GLM_DECODE_PROJECTIONS=0` to compare the original kernels. Set `TULEELK_Q8_THREADS` to tune the original packed Q8_0 path independently.

On Strix Halo, GLM-4.7 short decode with packed F16 KV uses two heads per workgroup once the padded attention grid covers at least 512 keys. Smaller grids and the experimental long-decode geometry use one head per workgroup. Both kernels use the same FP32 dot and softmax reductions.

Eligible GLM prefill batches reuse each latent KV load across four heads at the same prompt position. The grouped shader keeps the attention arithmetic order within each head. Set `TULEELK_MLA_GROUP_HEADS=0` to compare against the single-head path.

The release comparison for commit `7254b7a` measured exact FizzBuzz on a Radeon 8060S with GLM-4.7-Flash Q4_K_M and a configured context of 202,752 tokens. Each row uses the median of three warm requests with prefix reuse disabled and the highest sampled VRAM across those requests.

| Weight placement | Previous build | `7254b7a` | Peak VRAM at `7254b7a` |
| --- | ---: | ---: | ---: |
| Mixed VRAM and shared memory | 4.606 s | 3.936 s | 8.95 GiB |
| All VRAM | 4.548 s | 3.848 s | 18.65 GiB |

Two experiments are available for full Vulkan. `TULEELK_BATCHED_PROMPT_TAIL=1` computes the first prediction from the last prompt batch when it has at least 16 rows. `TULEELK_MLA_KV=f16` halves the latent KV allocation with F32 attention accumulation. F32 KV is the default because the half-width cache changes logits in full-model replay.

Set `TULEELK_VULKAN_PROFILE=1` to log GPU stage timings for prompt batches and every sixteenth decode position on devices with Vulkan timestamps. Use an ordinary run to measure request wall time, since capturing timestamps adds work to the graph.

The standard `cargo build --release --locked --features gpu-vulkan` build reuses Vulkan command buffers for resident Qwen3-30B-A3B single-token decode on Linux Strix Halo with RADV. Its first eligible token records a secondary command buffer. Subsequent tokens submit that buffer and their own logits readback together. A change in attention shard count, bound resources or kernel layout triggers a new recording. GPU timestamp samples and unsupported devices use the ordinary compute pass. This uses the bundled [wgpu-hal 30.0.2 patch](vendor/README.md).

Set `TULEELK_QWEN_NATIVE_INDIRECT=1` to reuse the same recording when only the number of attention shards changes. Each attention dispatch then reads three workgroup counts from the existing per-token upload. Changes to the attention kernel or its bindings still require recording. The default uses direct dispatch. The host profile identifies indirect recordings with `native_dynamic_shards`.

Set `TULEELK_QWEN_NATIVE_GRAPH=0` to disable native replay. For the portable pipeline and bind-group cache on resident Qwen3 MoE, select `TULEELK_QWEN_NATIVE_GRAPH=0 TULEELK_QWEN_DECODE_PLAN=1`. If an eligible device cannot capture a complete native pass, Tule automatically continues with that portable cache. Set `TULEELK_QWEN_DECODE_HOST_PROFILE=1` to log per-token capture, replay, encoding, submission, and readback. On Linux, the profile includes elapsed time and inference-thread CPU time from `CLOCK_THREAD_CPUTIME_ID`. These settings are read when the model loads.

Unit tests cover encoded weight decoding, dense attention, grouped-query heads, cached positions, RoPE factors, output tying, sampling, JSON constraints, metadata refusal, tokenizer behavior, tool parsing, HTTP validation and streaming. Explicit model-dependent tests are ignored unless their fixture path is provided:

```sh
TULEELK_LLAMA3_GGUF=/path/to/llama3.2-1b.gguf \
  cargo test --test tokenizer_parity -- --ignored

TULEELK_LLAMA3_GGUF=/path/to/llama3.2-1b.gguf \
  cargo test --test chat_template_parity -- --ignored

TULEELK_TEST_MODEL=/path/to/llama3.2-1b.gguf \
  cargo test --release model::tests::real_checkpoint_finite_logits_smoke -- --ignored
```

Reference comparison helpers are in `examples/`. They are validation tools, not an inference dependency. The numerical comparison records distinguish the original Q8 CPU reference from a reference expanded into F32 from the exact same encoded values. Small fixture agreement is not a universal quality or performance guarantee.

The SDK smoke tooling covers selected OpenAI Python SDK releases from the 0.x, 1.x, 2.x and 3.x series. The recorded interpreter/version combinations matter: passing selected releases does not establish compatibility with every historical or future SDK. Final run records are the authority for which checks completed.

The Grok Rust challenge and memory-sampling helpers are in `tools/`. Their Python tests run with `python3 -m unittest discover -s tests -p 'test_*.py'`. The fixed-token replay and the Grok task measure different work and produce separate reports.

The original architecture review is retained in [docs/PLAN_REVIEW.md](docs/PLAN_REVIEW.md). Its initial-milestone section describes the earlier catalog-only implementation; this README describes the current executable path.

## Harness configuration

An application that already has a complete set of independent assignments can dispatch them on the opening turn. The caller creates one plan for that conversation and gives its tool executor the resulting assistant message.

```python
from tools.caller_delegation import DelegationPlan

plan = DelegationPlan(
    task="Review API.md and CLI.md independently for broken examples.",
    assignments=[
        {"description": "Review API examples", "prompt": "Check each example in API.md and report any failures."},
        {"description": "Review CLI examples", "prompt": "Check each example in CLI.md and report any failures."},
    ],
)

def next_assistant(request, model_completion):
    calls = plan.tool_calls_for(request)
    if calls is None:
        return model_completion(request)
    return {"role": "assistant", "content": None, "tool_calls": calls}
```

The request must contain the exact opening user message and advertise Grok's `spawn_subagent` tool. If the conversation has a system prompt or other opening context, pass the trusted message list from your configuration as `context=`. Grok executes the foreground calls together and returns the actual worker results. Further turns, including repairs and timeouts, go through the caller's ordinary coordinator. For an HTTP adapter, `plan.respond(request)` produces the equivalent chat or SSE response with model `caller-delegation` and zero inference tokens.

Performance harnesses must use the verified model window and unlimited output. They omit all output-token and agent-turn caps; finite caps label development runs and are rejected by baseline preflight. The saved Grok profiles use 262,144, 202,752 (GLM) or 131,072 tokens (including the current Llama 3.2 checkpoint), rather than a universal window. A configured maximum is distinct from actually filling that many input tokens. `tools/harness_preflight.py` checks context, output/headroom, complete tool definitions and tool-result history before any measured run. `POST /apply-template` renders and counts the exact chat/tool prompt without model execution; `/tokenize` and `/detokenize` expose native token conversion. These native helper endpoints require the same configured bearer token. SDK checks refuse a reduced server window and leave tool selection enabled during tool-result replies.
