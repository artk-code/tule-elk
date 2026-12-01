// Single local layer, single source shared by all Q/K/V projections.
override fused_products: bool = false;
struct MixData {
    width: u32, blocks: u32, epsilon: f32, dot_scale: f32, zero_mask: u32,
    fixed_scores: array<f32>,
}
@group(0) @binding(0) var<storage, read> prior: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> projection_input: array<f32>;
@group(0) @binding(4) var<storage, read> stored: array<f32>;
@group(0) @binding(5) var<storage, read> data: MixData;
var<workgroup> products: array<f32, 3072>;
var<workgroup> scratch: array<f32, 3072>;
var<workgroup> scores: array<f32, 32>;
var<workgroup> factor: f32;

fn state(block: u32, col: u32) -> f32 {
    if block == data.blocks { return scratch[col]; }
    return stored[(data.blocks - 1u - block) * data.width + col];
}
// Producers publish their next reduction product alongside the mixed value.
fn ordered_sum(lane: u32) -> f32 {
    workgroupBarrier();
    var total = 0.0;
    if lane == 0u {
        var col = 0u;
        for (; col + 7u < data.width; col += 8u) {
            total += products[col];
            total += products[col + 1u];
            total += products[col + 2u];
            total += products[col + 3u];
            total += products[col + 4u];
            total += products[col + 5u];
            total += products[col + 6u];
            total += products[col + 7u];
        }
        for (; col < data.width; col++) { total += products[col]; }
    }
    if !fused_products { workgroupBarrier(); }
    return total;
}

@compute @workgroup_size(128)
fn mix(@builtin(local_invocation_index) lane: u32) {
    for (var col = lane; col < data.width; col += 128u) { products[col] = prior[col] * prior[col]; }
    let norm = ordered_sum(lane);
    if lane == 0u {
        factor = corrected_div(1.0, corrected_sqrt(corrected_div(norm, f32(data.width)) + 1e-6));
    }
    workgroupBarrier();
    for (var col = lane; col < data.width; col += 128u) {
        let value = prior[col] * factor;
        scratch[col] = value;
        if fused_products { products[col] = value * weights[col]; }
    }
    if !fused_products {
        workgroupBarrier();
        for (var col = lane; col < data.width; col += 128u) { products[col] = scratch[col] * weights[col]; }
    }
    let score = ordered_sum(lane);
    if lane == 0u {
        scores[data.blocks] = score * data.dot_scale;
        for (var i = 0u; i < data.blocks; i++) { scores[i] = data.fixed_scores[i]; }
        var peak = scores[0];
        for (var i = 1u; i <= data.blocks; i++) { peak = max(peak, scores[i]); }
        var sum = 0.0;
        for (var i = 0u; i <= data.blocks; i++) {
            scores[i] = host_exp(scores[i] - peak);
            sum += scores[i];
        }
        let inv = corrected_div(1.0, sum);
        for (var i = 0u; i <= data.blocks; i++) { scores[i] *= inv; }
    }
    workgroupBarrier();
    for (var col = lane; col < data.width; col += 128u) {
        var out = 0.0;
        for (var i = 0u; i <= data.blocks; i++) {
            out += bitcast<f32>(bitcast<u32>(scores[i] * state(i, col)) ^ data.zero_mask);
        }
        scratch[col] = out;
        if fused_products { products[col] = out * out; }
    }
    if !fused_products {
        workgroupBarrier();
        for (var col = lane; col < data.width; col += 128u) { products[col] = scratch[col] * scratch[col]; }
    }
    let length = ordered_sum(lane);
    if lane == 0u {
        factor = corrected_div(1.0, corrected_sqrt(corrected_div(length, f32(data.width)) + data.epsilon));
    }
    workgroupBarrier();
    for (var col = lane; col < data.width; col += 128u) {
        projection_input[col] = (scratch[col] * factor) * weights[data.width + col];
    }
}
