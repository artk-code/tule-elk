// Each workgroup owns one token or one (token, residual block) dot product.
// Products are accumulated in host column order to reproduce Rust's f32 sum.
struct Parameters {
    width: u32, rows: u32, history: u32, blocks: u32,
    add_residual: u32, epsilon: f32, conv_scale: f32, dot_scale: f32, zero_mask: u32, tail_history: u32,
}
@group(0) @binding(0) var<storage, read> attention: array<f32>;
@group(0) @binding(1) var<storage, read> p: Parameters;
@group(0) @binding(2) var<storage, read> prior: array<f32>;
@group(0) @binding(3) var<storage, read> weights: array<f32>;
@group(0) @binding(4) var<storage, read> blocks: array<f32>;
@group(0) @binding(5) var<storage, read_write> residual: array<f32>;
@group(0) @binding(6) var<storage, read_write> ffn: array<f32>;
@group(0) @binding(7) var<storage, read_write> scores: array<f32>;

var<workgroup> products: array<f32, 3072>;
var<workgroup> scalars: array<f32, 32>;
var<workgroup> factor: f32;

// Prevent contraction of a product into its subsequent addition.
fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ p.zero_mask);
}
fn sum_columns() -> f32 {
    var sum = 0.0;
    var col = 0u;
    for (; col + 7u < p.width; col += 8u) {
        sum += products[col]; sum += products[col+1u]; sum += products[col+2u]; sum += products[col+3u];
        sum += products[col+4u]; sum += products[col+5u]; sum += products[col+6u]; sum += products[col+7u];
    }
    for (; col < p.width; col++) { sum += products[col]; }
    return sum;
}
fn rms_factor(epsilon: f32) -> f32 {
    return corrected_div(1.0, corrected_sqrt(corrected_div(sum_columns(), f32(p.width)) + epsilon));
}
fn state(token: u32, rank: u32, col: u32) -> f32 {
    if rank == p.blocks { return ffn[token*p.width+col]; }
    return blocks[((p.blocks-1u-rank)*p.rows+token)*p.width+col];
}

fn convolved(token:u32, col:u32, history:u32, history_base:u32) -> f32 {
    let raw = attention[token*p.width+col];
    var value = rounded(raw*weights[3u*p.width+col]);
    let keep = min(3u, history + token);
    for (var age=keep; age>0u; age--) {
        var old: f32;
        if age <= token { old = attention[(token-age)*p.width+col]; }
        else { old = prior[history_base+(history+token-age)*p.width+col]; }
        value += rounded(old * weights[(3u-age)*p.width+col]);
    }
    return rounded((value+raw)*p.conv_scale);
}

@compute @workgroup_size(128)
fn convolve(@builtin(local_invocation_index) lane:u32, @builtin(workgroup_id) group:vec3<u32>) {
    let token = group.x;
    let base = token*p.width;
    for (var col=lane; col<p.width; col+=128u) {
        let convolution = convolved(token, col, p.history, 0u);
        var out = convolution;
        if p.add_residual != 0u { out += prior[3u*p.width+base+col]; }
        residual[base+col] = out;
        products[col] = out*out;
    }
    workgroupBarrier();
    if lane == 0u { factor = rms_factor(1e-6); }
    workgroupBarrier();
    for (var col=lane; col<p.width; col+=128u) {
        ffn[base+col] = residual[base+col]*factor;
    }
}

@compute @workgroup_size(128)
fn score(@builtin(local_invocation_index) lane:u32, @builtin(workgroup_id) group:vec3<u32>) {
    let token = group.x;
    let rank = group.y;
    for (var col=lane; col<p.width; col+=128u) {
        products[col] = state(token,rank,col)*weights[4u*p.width+col];
    }
    workgroupBarrier();
    if lane == 0u { scores[token*(p.blocks+1u)+rank] = sum_columns()*p.dot_scale; }
}

@compute @workgroup_size(128)
fn mix(@builtin(local_invocation_index) lane:u32, @builtin(workgroup_id) group:vec3<u32>) {
    let token = group.x;
    let base = token*p.width;
    if lane == 0u {
        var peak = scores[token*(p.blocks+1u)];
        for (var rank=1u; rank<=p.blocks; rank++) { peak = max(peak, scores[token*(p.blocks+1u)+rank]); }
        var sum = 0.0;
        for (var rank=0u; rank<=p.blocks; rank++) {
            let value = host_exp(scores[token*(p.blocks+1u)+rank]-peak);
            scalars[rank] = value;
            sum += value;
        }
        let inv = corrected_div(1.0, sum);
        for (var rank=0u; rank<=p.blocks; rank++) { scalars[rank] *= inv; }
    }
    workgroupBarrier();
    for (var col=lane; col<p.width; col+=128u) {
        var value = 0.0;
        for (var rank=0u; rank<=p.blocks; rank++) {
            value += rounded(scalars[rank] * state(token,rank,col));
        }
        ffn[base+col] = value;
        products[col] = value*value;
    }
    workgroupBarrier();
    if lane == 0u { factor = rms_factor(p.epsilon); }
    workgroupBarrier();
    for (var col=lane; col<p.width; col+=128u) {
        ffn[base+col] = (ffn[base+col]*factor)*weights[5u*p.width+col];
    }
}

@compute @workgroup_size(128)
fn expert_tail(@builtin(local_invocation_index) lane:u32, @builtin(workgroup_id) group:vec3<u32>) {
    let token = group.x;
    let base = token*p.width;
    let history_base = (3u + p.add_residual*p.rows)*p.width;
    for (var col=lane; col<p.width; col+=128u) {
        residual[base+col] += convolved(token, col, p.tail_history, history_base);
    }
}
