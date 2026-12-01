# Inkling expert selection on Radeon 8060S

The oracle submits recorded and synthetic 128-expert logits directly to Tule's production Vulkan selectors. It compares expert IDs in rank order and all eight F32 weight bit patterns between a single-token dispatch and prompt batches. Prompt copies are shuffled across token positions. The compact paths use tiles of 8, 16 and 32 rows. The oracle restores results by their output slots, checks that each slot has one result, and verifies bank grouping and padding. Atomic scatter can change the physical order of tokens inside an expert group.

## Results

At physical layer 7 of the recorded Rust turn, both selectors returned all 48 recorded bank IDs, and the fast selector reproduced the running Tule release's 24 route weights exactly. Of the 48 weights across the stock- and Tule-derived input rows, 26 differed from native Rust by at most two ULPs. The deterministic selectors and their canonical CPU reference matched all 48 weights bit for bit. [Fixture provenance](../../fixtures/inkling/router-layer7.md)

In 2,048 synthetic rows, seven experts were clear winners and two competed for the eighth rank with logits one F32 ULP apart. The fast GPU and CPU paths chose different eighth experts on 251 of these deliberately difficult rows. For example, assign logits of 16 to bank IDs 0 through 6, assign bit patterns `0xbf9aaa21` and `0xbf9aaa20` to IDs 8 and 77, set all other logits to −20, and use zero biases. The native Rust selector picked ID 8. Both fast GPU selectors picked ID 77 on this Radeon. This measures a boundary condition and does not estimate how often routing differs on user prompts.

The deterministic GPU path matched the canonical CPU path on **all 16,384 rank and weight pairs**. Shuffling rows and changing the compact tile size preserved all restored routes. Tests also cover signed-zero logits and biases, saturated probabilities, score ties, and a score difference of exactly one ULP at rank eight.

An early deterministic shader lost binary32 subnormal probabilities. On inputs near −88.72 and −88.0, its CPU and GPU normalized weights differed on 16 of 64 rank entries across the saturation suite. Keeping subnormals as bit patterns through selection, summation and weight normalization restored exact CPU/GPU parity. With seven leading banks and logits −88.5 and −88.0 at banks 8 and 77, respectively, the initial GPU shader chose bank 7 with zero weight. Both corrected shaders select bank 77 and return the CPU weight bits `0x004b58e0` for that rank.

## GPU timestamps

The table gives median microseconds for the **selection dispatch**. Each cell is the midpoint of the two round medians in an A/B/B/A sequence. Each round used 31 GPU-timed repetitions and discarded the first. Input rows cycled through the six recorded witnesses. GPU timestamps were buffered until every dispatch in a round had finished. The prompt selector includes its per-bank atomic counts for a 32-row compact tile.

| Selector implementation | 1 decode row | 64 prompt rows | 1,024 prompt rows |
|---|---:|---:|---:|
| Fast path on the corrected build | 7.53 | 7.96 | 23.81 |
| Deterministic before gradual underflow, `c4199de` | 8.45 | 9.34 | 41.56 |
| Deterministic with gradual underflow, `2e5bec4` | 10.10 | 11.88 | 73.63 |
| Deterministic with normal-range fast paths, `d90585f` | 9.46 | 9.82 | 42.38 |

The optimized deterministic kernel reduced the corrected selector time by 42.4% at 1,024 rows and retained exact results on the complete oracle. Its independent layout and scatter dispatches took approximately 18.5 and 2.48 µs at 1,024 rows. At one decode row the optimized deterministic selector cost 1.92 µs more than the fast mode, about 0.092 ms over 48 layer visits. These measurements isolate selection after projection and before expert multiplication. They exclude command construction, projection, readback, and model inference. Per-round medians · Raw Vulkan timestamps

## Reproduction

Run the ignored component tests with the Vulkan backend and hardware F64 enabled.

```sh
TULEELK_INKLING_DETERMINISTIC_ROUTER=1 cargo test --release --lib --features gpu-vulkan \
  inkling_experts::router_tests:: -- --ignored --test-threads=1 --nocapture
```

For the separate timestamp experiment, append the supplied test to `src/gpu/vulkan/inkling_experts/router_tests.rs` in a scratch checkout and run the same command with `TULEELK_INKLING_GPU_TIMESTAMPS=1` and the test filter `router_selector_timestamps`. The timing harness uses the same shader modules and common inputs as the oracle. Timestamp harness
