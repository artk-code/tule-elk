# Inkling attention numerical regression

The real-checkpoint control used the 185 prompt token IDs from the standalone Rust task, then forced its next token. Each process used the same Inkling 2 Mini weights, eight CPU workers, a 32,768-token context, 512-token batches, cooperative IQ4 prompt tiles and CPU feedback during decode. The first attention dispatch covers 184 tokens. The replay evaluates the final prompt token separately to obtain logits.

| First physical layer | Q and relative rows after clipping | Packed keys | Packed values | Gated attention output |
| --- | ---: | ---: | ---: | ---: |
| Resident queries, host KV | Exact | Exact | Exact | Exact |
| Resident queries and KV, native half pack | Exact | 94,354 of 188,416 differ | 94,437 of 188,416 differ | 565,212 of 565,248 differ |
| Resident queries and KV, canonical half pack | Exact | Exact | Exact | Exact |

Every differing half in that first layer was exactly one binary16 step closer to zero with native packing. The largest absolute change was 0.0078125. That altered the first gated attention output by up to 0.0024513 and the output projection by up to 0.00080848. The source, gains, raw projections, clipped projections, sink and gate were already bit-identical when the first K/V mismatch appeared. The canonical pack uses round-to-nearest, ties-to-even. The fixed path and the host reference agreed on all captured fields for the first six physical layers and on every output logit for both Rust checkpoints. Numerical results and hashes

The hardware unit test exercises one-, five- and 64-token batches, negative gains, zero rows, unclipped rows, and both head widths. The original native square root and division produced 332 bit differences in the first 2,592 clipped outputs. Correcting both operations with fused residuals restored identical bits for all 30,240 outputs in the test and for an additional 1,769,472 outputs in a separate randomized 4,096-token stress run. A positive-float integer square-root and division reference also matched the host bits in both runs. The committed test compares FP32 bits directly and checks that the sink and gate planes remain intact.

## Reproduce the captured tensors

Use a disposable checkout of `c6a396a` or a compatible revision. The capture patch adds readbacks before and after clipping and after attention. It records the first six physical layers in the directory named by `TULE_CLIP_CAPTURE`. Timing collected with this instrumentation includes the extra transfers.

From the checkout root, set `MODEL` to the published Inkling 2 Mini GGUF and `OUT` to an empty output directory outside the checkout. Obtain the fixed-token replay example from the sibling replay archive.

```sh
v=tests/validation/inkling-resident-attention-20261126
git apply "$v/numerics/capture.patch"
tar -xOzf "$v/replay/traces.tar.gz" attention-resident-bench/replay.rs > examples/clip_trace.rs
cargo build --locked --release --features gpu-vulkan --example clip_trace
export RAYON_NUM_THREADS=8 TULEELK_INKLING_CPU_FEEDBACK=decode TULEELK_INKLING_IQ4_PREFILL=matrix
for mode in 0 1 full; do
    mkdir -p "$OUT/$mode"
    TULE_CLIP_CAPTURE="$OUT/$mode" TULE_BENCH_RAW="$OUT/$mode/logits.f32" \
        TULEELK_INKLING_RESIDENT_ATTENTION="$mode" \
        target/release/examples/clip_trace "$MODEL" "$v/numerics/rust-ids.json" \
        185 1 512 32768 > "$OUT/$mode/result.json"
done
cmp "$OUT/0/00-k.f16" "$OUT/full/00-k.f16"
cmp "$OUT/0/logits.f32" "$OUT/full/logits.f32"
```

To reproduce the historical failing control in the disposable checkout, change the last assignment in `device_kv.wgsl` to `packed[row * 64u + lane] = pack2x16float(vec2(a, b));`, rebuild the example, and run the full mode into a fresh directory.
