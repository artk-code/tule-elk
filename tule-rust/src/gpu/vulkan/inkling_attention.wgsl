// Four query heads share each fetched KV row during decode. Prefill instead
// shares each row across four token positions, each with its own causal mask.
override GROUP_TOKENS: bool = false;
override PRELOAD_VALUES: bool = false;
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read> vals: array<u32>;
@group(0) @binding(3) var<storage, read> relative: array<f32>;
@group(0) @binding(4) var<storage, read_write> partials: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;
@group(0) @binding(6) var<uniform> p: Parameters;

var<workgroup> scores: array<vec4<f32>, 64>;
var<workgroup> weights: array<vec4<f32>, 64>;
const LOW: f32 = -3.4e38;
const INV_DIM: f32 = 0.08838834764831844; // 1/sqrt(128)

fn key_address(key: u32, head: u32) -> u32 {
    var row = key;
    if p.ring != 0u { row = row % p.capacity; }
    return (row * p.kv_heads + head) * 64u;
}
fn gated(value: f32, row: u32, col: u32) -> f32 {
    let gate = input[p.gate_offset + row * 128u + col];
    return value / (1.0 + exp(-gate));
}
fn bias_at(pos: u32, key: u32, channel: u32) -> f32 {
    let distance = pos - key;
    if key > pos || distance >= p.extent { return 0.0; }
    return relative[distance * 16u + channel];
}

@compute @workgroup_size(64)
fn attend(@builtin(workgroup_id) group: vec3<u32>,
          @builtin(subgroup_id) wave: u32, @builtin(subgroup_size) wave_size: u32,
          @builtin(subgroup_invocation_id) wave_lane: u32) {
    let lane = wave * wave_size + wave_lane;
    let feature = wave_lane % 16u;
    let per_kv = p.heads / p.kv_heads;
    let groups_per_kv = (per_kv + 3u) / 4u;
    let kh = select(group.y / groups_per_kv, group.y / per_kv, GROUP_TOKENS);
    let head0 = kh * per_kv + (group.y % groups_per_kv) * 4u;
    var rows: vec4<u32>;
    var positions: vec4<u32>;
    var valid: vec4<bool>;
    var firsts: vec4<u32>;
    var q: array<vec4<f32>, 8>;
    var r: vec4<f32>;
    var sink: vec4<f32>;
    for (var j = 0u; j < 4u; j++) {
        var token = group.z;
        var head = head0 + j;
        if GROUP_TOKENS { token = group.z * 4u + j; head = group.y; }
        valid[j] = token < p.batch && head < (kh + 1u) * per_kv;
        token = min(token, p.batch - 1u);
        head = min(head, (kh + 1u) * per_kv - 1u);
        let row = token * p.heads + head;
        rows[j] = row;
        let pos = p.start + token;
        positions[j] = pos;
        firsts[j] = select(0u, pos + 1u - min(pos + 1u, p.window), p.window != 0u);
        r[j] = input[p.rel_offset + row * 16u + feature];
        sink[j] = input[p.sink_offset + row];
        for (var c = 0u; c < 8u; c++) { q[c][j] = input[row * 128u + feature * 8u + c]; }
    }
    var tau = vec4<f32>(1.0);
    if p.window == 0u {
        tau += p.log_alpha * log(max(vec4<f32>(1.0), vec4<f32>(positions + 1u) / p.log_floor));
    }
    var peak = vec4<f32>(0.0);
    var mass = vec4<f32>(0.0);
    var low = vec4<f32>(0.0);
    var high = vec4<f32>(0.0);
    let shard_begin = p.first + group.x * p.span;
    let begin = max(shard_begin, firsts.x);
    let end = min(shard_begin + p.span, positions.w + 1u);
    for (var tile = begin; tile < end; tile += 64u) {
        let count = min(64u, end - tile);
        for (var n = lane / 16u; n < 64u; n += 4u) {
            let key = tile + n;
            var dot_qk = vec4<f32>(0.0);
            var dot_rel = vec4<f32>(0.0);
            if n < count {
                let base = key_address(key, kh) + feature * 4u;
                for (var pair = 0u; pair < 4u; pair++) {
                    let kv = unpack2x16float(keys[base + pair]);
                    dot_qk += q[pair * 2u] * kv.x + q[pair * 2u + 1u] * kv.y;
                }
                if GROUP_TOKENS {
                    for (var j = 0u; j < 4u; j++) { dot_rel[j] = r[j] * bias_at(positions[j], key, feature); }
                } else {
                    dot_rel = r * bias_at(positions.x, key, feature);
                }
            }
            var value = dot_qk * INV_DIM + dot_rel;
            value += subgroupShuffleXor(value, 8u);
            value += subgroupShuffleXor(value, 4u);
            value += subgroupShuffleXor(value, 2u);
            value += subgroupShuffleXor(value, 1u);
            if feature == 0u {
                let present = (vec4<u32>(key) >= firsts) & (vec4<u32>(key) <= positions) & vec4<bool>(n < count);
                scores[n] = select(vec4<f32>(LOW), value * tau - sink, present);
            }
        }
        workgroupBarrier();
        var tile_peak = peak;
        for (var n = wave_lane; n < 64u; n += wave_size) { tile_peak = max(tile_peak, scores[n]); }
        let next_peak = subgroupMax(tile_peak);
        let scale = exp(peak - next_peak);
        var subtotal = vec4<f32>(0.0);
        for (var n = wave_lane; n < 64u; n += wave_size) {
            let weight = exp(scores[n] - next_peak);
            subtotal += weight;
            if wave == 0u { weights[n] = weight; }
        }
        mass = mass * scale + subgroupAdd(subtotal);
        peak = next_peak;
        low *= scale;
        high *= scale;
        workgroupBarrier();
        var n = 0u;
        if PRELOAD_VALUES {
            // Issue eight independent KV reads before consuming their ordered contributions.
            for (; n + 8u <= count; n += 8u) {
                let v0 = unpack2x16float(vals[key_address(tile + n + 0u, kh) + lane]);
                let v1 = unpack2x16float(vals[key_address(tile + n + 1u, kh) + lane]);
                let v2 = unpack2x16float(vals[key_address(tile + n + 2u, kh) + lane]);
                let v3 = unpack2x16float(vals[key_address(tile + n + 3u, kh) + lane]);
                let v4 = unpack2x16float(vals[key_address(tile + n + 4u, kh) + lane]);
                let v5 = unpack2x16float(vals[key_address(tile + n + 5u, kh) + lane]);
                let v6 = unpack2x16float(vals[key_address(tile + n + 6u, kh) + lane]);
                let v7 = unpack2x16float(vals[key_address(tile + n + 7u, kh) + lane]);
                let w0 = weights[n + 0u];
                low += v0.x * w0;
                high += v0.y * w0;
                let w1 = weights[n + 1u];
                low += v1.x * w1;
                high += v1.y * w1;
                let w2 = weights[n + 2u];
                low += v2.x * w2;
                high += v2.y * w2;
                let w3 = weights[n + 3u];
                low += v3.x * w3;
                high += v3.y * w3;
                let w4 = weights[n + 4u];
                low += v4.x * w4;
                high += v4.y * w4;
                let w5 = weights[n + 5u];
                low += v5.x * w5;
                high += v5.y * w5;
                let w6 = weights[n + 6u];
                low += v6.x * w6;
                high += v6.y * w6;
                let w7 = weights[n + 7u];
                low += v7.x * w7;
                high += v7.y * w7;
            }
        }
        for (; n < count; n++) {
            let value = unpack2x16float(vals[key_address(tile + n, kh) + lane]);
            low += value.x * weights[n];
            high += value.y * weights[n];
        }
    }
    for (var j = 0u; j < 4u; j++) {
        if !valid[j] { continue; }
        let row = rows[j];
        let col = lane * 2u;
        if p.shards == 1u {
            let denominator = mass[j] + exp(-peak[j]); // one zero-valued learned sink
            output[row * 128u + col] = gated(low[j] / denominator, row, col);
            output[row * 128u + col + 1u] = gated(high[j] / denominator, row, col + 1u);
        } else {
            let base = (row * p.shards + group.x) * 130u;
            if lane == 0u { partials[base] = peak[j]; partials[base + 1u] = mass[j]; }
            partials[base + 2u + col] = low[j];
            partials[base + 3u + col] = high[j];
        }
    }
}

@compute @workgroup_size(64)
fn combine(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let row = group.x;
    let first = row * p.shards * 130u;
    var peak = 0.0;
    for (var k = 0u; k < p.shards; k++) { peak = max(peak, partials[first + k * 130u]); }
    var mass = exp(-peak);
    var value = vec2<f32>(0.0);
    let col = lane * 2u;
    for (var k = 0u; k < p.shards; k++) {
        let base = first + k * 130u;
        let scale = exp(partials[base] - peak);
        mass += scale * partials[base + 1u];
        value += scale * vec2<f32>(partials[base + 2u + col], partials[base + 3u + col]);
    }
    output[row * 128u + col] = gated(value.x / mass, row, col);
    output[row * 128u + col + 1u] = gated(value.y / mass, row, col + 1u);
}

// Decode reuses each shard's softmax statistics across a whole subgroup.
// Keep the original ordered accumulation for the denominator and values.
override SIXTEEN_SHARDS: bool = false;
@compute @workgroup_size(64)
fn combine_wave(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32,
                @builtin(subgroup_invocation_id) wave_lane: u32, @builtin(subgroup_size) width: u32) {
    let row = group.x;
    let shards = select(p.shards, 16u, SIXTEEN_SHARDS);
    let chunk = select(min(width, 64u), 16u, SIXTEEN_SHARDS);
    let rank = wave_lane % chunk;
    let first = row * shards * 130u;
    var peak = 0.0;
    for (var i = rank; i < shards; i += chunk) {
        peak = max(peak, partials[first + i * 130u]);
    }
    peak = subgroupMax(peak);
    var mass = exp(-peak);
    var value = vec2<f32>(0.0);
    let col = lane * 2u;
    for (var i = 0u; i < shards; i += chunk) {
        let idx = min(i + rank, shards - 1u);
        let header_index = first + idx * 130u;
        let shard_scale = exp(partials[header_index] - peak);
        let shard_mass = partials[header_index + 1u];
        let count = min(chunk, shards - i);
        for (var j = 0u; j < count; j++) {
            let feature = first + (i + j) * 130u + 2u + col;
            let scale = subgroupShuffle(shard_scale, j);
            mass += scale * subgroupShuffle(shard_mass, j);
            value += scale * vec2<f32>(partials[feature], partials[feature + 1u]);
        }
    }
    output[row * 128u + col] = gated(value.x / mass, row, col);
    output[row * 128u + col + 1u] = gated(value.y / mass, row, col + 1u);
}
