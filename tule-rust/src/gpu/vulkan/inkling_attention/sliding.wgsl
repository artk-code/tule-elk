// One workgroup handles 64 keys and three query heads that share a KV head.
// The host selects this kernel for a full 1024-key window and 24:8 GQA.
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<vec4<u32>>;
@group(0) @binding(2) var<storage, read> values: array<u32>;
@group(0) @binding(3) var<storage, read> relative: array<f32>;
@group(0) @binding(4) var<storage, read_write> partials: array<f32>;
@group(0) @binding(6) var<uniform> p: Parameters;

var<workgroup> scores: array<vec3<f32>, 64>;
var<workgroup> weights: array<vec3<f32>, 64>;

fn ring_row(tile_start: u32, offset: u32) -> u32 {
    let row = tile_start + offset;
    return select(row, row - p.capacity, row >= p.capacity);
}

fn value_at(row0: u32, n: u32, offset: u32) -> vec2<f32> {
    return unpack2x16float(values[ring_row(row0, n) * 512u + offset]);
}

@compute @workgroup_size(192)
fn attend_sliding(@builtin(workgroup_id) group: vec3<u32>,
                  @builtin(subgroup_id) wave: u32, @builtin(subgroup_size) wave_size: u32,
                  @builtin(subgroup_invocation_id) wave_lane: u32) {
    let lane = wave * wave_size + wave_lane;
    let feature = wave_lane % 16u;
    let first_head = group.y * 3u;
    let rel = p.rel_offset + first_head * 16u + feature;
    let r = vec3<f32>(input[rel], input[rel + 16u], input[rel + 32u]);
    let sink_at = p.sink_offset + first_head;
    let sink = vec3<f32>(input[sink_at], input[sink_at + 1u], input[sink_at + 2u]);
    var q: array<vec3<f32>, 8>;
    for (var c = 0u; c < 8u; c++) {
        let i = first_head * 128u + feature * 8u + c;
        q[c] = vec3<f32>(input[i], input[i + 128u], input[i + 256u]);
    }

    let tile = group.x * 64u;
    let row0 = (p.first + tile) % p.capacity;
    for (var n = lane / 16u; n < 64u; n += 12u) {
        let words = keys[(ring_row(row0, n) * 8u + group.y) * 16u + feature];
        var dot = vec3<f32>(0.0);
        for (var pair = 0u; pair < 4u; pair++) {
            let key = unpack2x16float(words[pair]);
            dot += q[2u * pair] * key.x + q[2u * pair + 1u] * key.y;
        }
        let distance = 1023u - tile - n;
        var score = dot * 0.08838834764831844 + r * relative[distance * 16u + feature];
        score += subgroupShuffleXor(score, 8u);
        score += subgroupShuffleXor(score, 4u);
        score += subgroupShuffleXor(score, 2u);
        score += subgroupShuffleXor(score, 1u);
        if feature == 0u { scores[n] = score - sink; }
    }
    workgroupBarrier();

    var local_max = vec3<f32>(0.0);
    for (var n = wave_lane; n < 64u; n += wave_size) {
        local_max = max(local_max, scores[n]);
    }
    let peak = subgroupMax(local_max);
    var subtotal = vec3<f32>(0.0);
    for (var n = wave_lane; n < 64u; n += wave_size) {
        let weight = exp(scores[n] - peak);
        subtotal += weight;
        if wave == 0u { weights[n] = weight; }
    }
    let mass = subgroupAdd(subtotal);
    workgroupBarrier();

    // Each group of 64 lanes accumulates two output features per lane for
    // one query head. Keep the original summation order over the 64 keys.
    let head_in_group = lane / 64u;
    let col = lane % 64u;
    var sum = vec2<f32>(0.0);
    let offset = group.y * 64u + col;
    // Issue independent packed-value loads ahead of the dependent sum.
    for (var n = 0u; n < 64u; n += 8u) {
        let v0 = value_at(row0, n + 0u, offset);
        let v1 = value_at(row0, n + 1u, offset);
        let v2 = value_at(row0, n + 2u, offset);
        let v3 = value_at(row0, n + 3u, offset);
        let v4 = value_at(row0, n + 4u, offset);
        let v5 = value_at(row0, n + 5u, offset);
        let v6 = value_at(row0, n + 6u, offset);
        let v7 = value_at(row0, n + 7u, offset);
        let w0 = weights[n + 0u][head_in_group];
        let w1 = weights[n + 1u][head_in_group];
        let w2 = weights[n + 2u][head_in_group];
        let w3 = weights[n + 3u][head_in_group];
        let w4 = weights[n + 4u][head_in_group];
        let w5 = weights[n + 5u][head_in_group];
        let w6 = weights[n + 6u][head_in_group];
        let w7 = weights[n + 7u][head_in_group];
        sum += v0 * w0;
        sum += v1 * w1;
        sum += v2 * w2;
        sum += v3 * w3;
        sum += v4 * w4;
        sum += v5 * w5;
        sum += v6 * w6;
        sum += v7 * w7;
    }
    let base = ((first_head + head_in_group) * 16u + group.x) * 130u;
    if col == 0u {
        partials[base] = peak[head_in_group];
        partials[base + 1u] = mass[head_in_group];
    }
    partials[base + 2u + 2u * col] = sum.x;
    partials[base + 3u + 2u * col] = sum.y;
}
