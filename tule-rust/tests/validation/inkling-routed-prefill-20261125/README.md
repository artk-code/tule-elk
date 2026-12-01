# Inkling on-device prompt routing

The Vulkan experiment runs the router, top-eight selection and expert products in one submission for each prompt layer visit. It groups IQ4_NL routes by expert on the GPU and dispatches eight-row tiles. The four Q8_0 visits use sparse products. The 24 physical layers include 12 visited three times, yielding 48 visits per row. The control is the existing host-routed SITU implementation. Set `TULEELK_INKLING_GPU_PREFILL=1` to select the experiment with fully resident weights. [Expert routing implementation](../../../src/gpu/vulkan/inkling_experts/prefill.rs)

## What still comes back to the host

The batch-512 replay returned **7,010,088,424 activation bytes** from the GPU while processing its 2,048 input IDs. Attention alone accounts for 61.2% of the remaining transfers from GPU to host. These byte counts describe logical readbacks on the integrated Radeon. They do not measure the time spent waiting or physical bus traffic. Recorded replay

| Downloaded activation | GiB |
|---|---:|
| Attention queries and gates | 2.250 |
| Attention keys and values before CPU convolution | 0.750 |
| Relative channels, sink and dynamic convolution taps | 0.153 |
| Projected attention outputs | 0.844 |
| Four loop feedback blends on the 24 revisits | 1.687 |
| Expert outputs including final-row convolution history | 0.844 |
| Final unpadded logits | 0.00075 |
| Total | 6.529 |

The replay processes 2,047 IDs using `prefill_no_logits` and evaluates ID 2,048 separately to get logits. Prompt feedback executes on Vulkan. The single final ID uses CPU feedback, and its resident expert tail returns both the updated residual and raw values needed by the convolution history. Attention returns six projection outputs per visit, plus two dynamic tap projections on global layers and the final projected embedding. The calculation reads the widths from the GGUF directory and counts four bytes per F32 per token. Its byte total must equal the measured counter delta for the invocation to succeed. [Calculation](readbacks.py) · Exact byte counts by role

```sh
python3 readbacks.py /path/to/inkling-2-mini.gguf batch512-enabled.json
```

## Matched prompt replay

Both runs used the same release executable (SHA-256 `58300c810f752cdb431d2cfffef3d08ec4d9aa7eb017b85bc730560e3f6d7a11`), checkpoint `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4`, 32,768-token context, eight CPU workers and CPU feedback on single-token steps. Each ran in a fresh process with exclusive GPU access. The first 2,048 Grok input IDs and subsequent 32 teacher-forced IDs were identical. The binary uses the arithmetic of `6fb43f0` and predates its fallback-only device-size check. Preparation and model load are excluded from the prompt times. Each cell reports one run. [Input ID source and earlier engine comparison](../inkling-speed-20261125/README.md)

| Batch | Prompt routing | Prompt seconds | Prompt tok/s | GPU dispatches | Sync readbacks | 32 forced steps, seconds |
|---:|---|---:|---:|---:|---:|---:|
| 128 | Host control | 27.110 | 75.55 | 25,613 | 3,985 | 2.304 |
| 128 | GPU | 27.638 | 74.10 | 19,249 | 3,217 | 2.291 |
| 512 | Host control | 21.055 | 97.27 | 7,349 | 1,105 | 2.301 |
| 512 | GPU | 21.893 | 93.55 | 5,329 | 913 | 2.266 |

At batch 512, the GPU experiment took 4.0% longer to process the prompt. It saved 192 synchronization points, 48.0 MiB of downloads and 876.7 MiB of uploads. Both predicted ID 31442 after the opening and ID 3079 after the final forced step. The top-64 overlap was 62 at the opening and 63 after the final step. Across the 32 forced IDs, the mean absolute logit difference was 0.218 and the maximum was 1.089. The default retains host prompt routing. Control trace · GPU trace

At batch 128, the GPU experiment took 1.9% longer and saved 768 synchronization points. The same opening and final winners matched. The top-64 overlaps were 63 and 60. Across the forced IDs, the mean absolute logit difference was 0.110 and the maximum was 0.536. The on-device download attribution above also sums to the measured bytes at batch 128. Control trace · GPU trace

The post-prefill driver VRAM samples were 17.2602 GiB for host routing and 17.2603 GiB for GPU routing at batch 128. Process RSS high-water was 0.7631 and 0.7626 GiB respectively. At batch 512 the corresponding VRAM readings were 17.4516 and 17.4517 GiB, with RSS high-water of 0.7964 and 0.7968 GiB. The driver values are point samples at the end of prefill.

The ignored hardware regression compares CPU-prepared expert routes with GPU routing and rank-ordered summation for Q8_0 and IQ4_NL, checks tied ranks, configured-budget fallback and one result readback. It passed on the Radeon for 2, 17, 128 and 257 rows. The release unit suite passed 175 tests with 33 gated tests skipped. [Hardware test](../../../src/gpu/vulkan/inkling_experts/tests.rs)
