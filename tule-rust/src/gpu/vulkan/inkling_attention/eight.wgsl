// Eight consecutive causal queries share each packed key/value load. Work in
// two vec4 halves to preserve the four-query kernel's FP32 reduction order.
var<workgroup> scores0: array<vec4<f32>, 64>;
var<workgroup> weights0: array<vec4<f32>, 64>;
var<workgroup> scores1: array<vec4<f32>, 64>;
var<workgroup> weights1: array<vec4<f32>, 64>;

struct QueryHalf {
    rows: vec4<u32>,
    positions: vec4<u32>,
    q: array<vec4<f32>, 8>,
    rel: vec4<f32>,
    sink: vec4<f32>,
    tau: vec4<f32>,
}
fn query_half(first: u32, head: u32, feature: u32) -> QueryHalf {
    var result: QueryHalf;
    for (var j = 0u; j < 4u; j++) {
        let token = min(first + j, p.batch - 1u);
        let row = token * p.heads + head;
        result.rows[j] = row;
        result.positions[j] = p.start + token;
        result.rel[j] = input[p.rel_offset + row * 16u + feature];
        result.sink[j] = input[p.sink_offset + row];
        for (var c = 0u; c < 8u; c++) {
            result.q[c][j] = input[row * 128u + feature * 8u + c];
        }
    }
    result.tau = vec4<f32>(1.0) + p.log_alpha * log(max(vec4<f32>(1.0), vec4<f32>(result.positions + 1u) / p.log_floor));
    return result;
}
fn store_half(first: u32, rows: vec4<u32>, shard: u32, lane: u32,
              peak: vec4<f32>, mass: vec4<f32>, low: vec4<f32>, high: vec4<f32>) {
    for (var j = 0u; j < 4u; j++) {
        if first + j >= p.batch { break; }
        let base = (rows[j] * p.shards + shard) * 130u;
        if lane == 0u {
            partials[base] = peak[j];
            partials[base + 1u] = mass[j];
        }
        partials[base + 2u + lane * 2u] = low[j];
        partials[base + 3u + lane * 2u] = high[j];
    }
}
@compute @workgroup_size(64)
fn attend_eight(@builtin(workgroup_id) group: vec3<u32>,
          @builtin(subgroup_id) wave: u32, @builtin(subgroup_size) wave_size: u32,
          @builtin(subgroup_invocation_id) wave_lane: u32) {
    let lane = wave * wave_size + wave_lane;
    let feature = wave_lane % 16u;
    let per_kv = p.heads / p.kv_heads;
    let kh = group.y / per_kv;
    let first = group.z * 8u;
    let a = query_half(first, group.y, feature);
    let b = query_half(first + 4u, group.y, feature);
    var peak0 = vec4<f32>(0.0);
    var mass0 = vec4<f32>(0.0);
    var low0 = vec4<f32>(0.0);
    var high0 = vec4<f32>(0.0);
    var peak1 = vec4<f32>(0.0);
    var mass1 = vec4<f32>(0.0);
    var low1 = vec4<f32>(0.0);
    var high1 = vec4<f32>(0.0);
    let begin = p.first + group.x * p.span;
    let end = min(begin + p.span, b.positions.w + 1u);
    for (var tile = begin; tile < end; tile += 64u) {
        let count = min(64u, end - tile);
        for (var n = lane / 16u; n < 64u; n += 4u) {
            let key = tile + n;
            var dot_qk0 = vec4<f32>(0.0);
            var dot_rel0 = vec4<f32>(0.0);
            var dot_qk1 = vec4<f32>(0.0);
            var dot_rel1 = vec4<f32>(0.0);
            if n < count {
                let base = key_address(key, kh) + feature * 4u;
                for (var pair = 0u; pair < 4u; pair++) {
                    let kv = unpack2x16float(keys[base + pair]);
                    dot_qk0 += a.q[pair * 2u] * kv.x + a.q[pair * 2u + 1u] * kv.y;
                    dot_qk1 += b.q[pair * 2u] * kv.x + b.q[pair * 2u + 1u] * kv.y;
                }
                for (var j = 0u; j < 4u; j++) { dot_rel0[j] = a.rel[j] * bias_at(a.positions[j], key, feature); }
                for (var j = 0u; j < 4u; j++) { dot_rel1[j] = b.rel[j] * bias_at(b.positions[j], key, feature); }
            }
            var value0 = dot_qk0 * INV_DIM + dot_rel0;
            value0 += subgroupShuffleXor(value0, 8u);
            value0 += subgroupShuffleXor(value0, 4u);
            value0 += subgroupShuffleXor(value0, 2u);
            value0 += subgroupShuffleXor(value0, 1u);
            if feature == 0u {
                let present = (vec4<u32>(key) <= a.positions) & vec4<bool>(n < count);
                scores0[n] = select(vec4<f32>(LOW), value0 * a.tau - a.sink, present);
            }
            var value1 = dot_qk1 * INV_DIM + dot_rel1;
            value1 += subgroupShuffleXor(value1, 8u);
            value1 += subgroupShuffleXor(value1, 4u);
            value1 += subgroupShuffleXor(value1, 2u);
            value1 += subgroupShuffleXor(value1, 1u);
            if feature == 0u {
                let present = (vec4<u32>(key) <= b.positions) & vec4<bool>(n < count);
                scores1[n] = select(vec4<f32>(LOW), value1 * b.tau - b.sink, present);
            }
        }
        workgroupBarrier();
        var tile_peak0 = peak0;
        for (var n = wave_lane; n < 64u; n += wave_size) { tile_peak0 = max(tile_peak0, scores0[n]); }
        let next_peak0 = subgroupMax(tile_peak0);
        let scale0 = exp(peak0 - next_peak0);
        var subtotal0 = vec4<f32>(0.0);
        for (var n = wave_lane; n < 64u; n += wave_size) {
            let weight0 = exp(scores0[n] - next_peak0);
            subtotal0 += weight0;
            if wave == 0u { weights0[n] = weight0; }
        }
        mass0 = mass0 * scale0 + subgroupAdd(subtotal0);
        peak0 = next_peak0;
        low0 *= scale0;
        high0 *= scale0;
        var tile_peak1 = peak1;
        for (var n = wave_lane; n < 64u; n += wave_size) { tile_peak1 = max(tile_peak1, scores1[n]); }
        let next_peak1 = subgroupMax(tile_peak1);
        let scale1 = exp(peak1 - next_peak1);
        var subtotal1 = vec4<f32>(0.0);
        for (var n = wave_lane; n < 64u; n += wave_size) {
            let weight1 = exp(scores1[n] - next_peak1);
            subtotal1 += weight1;
            if wave == 0u { weights1[n] = weight1; }
        }
        mass1 = mass1 * scale1 + subgroupAdd(subtotal1);
        peak1 = next_peak1;
        low1 *= scale1;
        high1 *= scale1;
        workgroupBarrier();
        var n = 0u;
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
            let w0 = weights0[n + 0u];
            low0 += v0.x * w0;
            high0 += v0.y * w0;
            let w1 = weights0[n + 1u];
            low0 += v1.x * w1;
            high0 += v1.y * w1;
            let w2 = weights0[n + 2u];
            low0 += v2.x * w2;
            high0 += v2.y * w2;
            let w3 = weights0[n + 3u];
            low0 += v3.x * w3;
            high0 += v3.y * w3;
            let w4 = weights0[n + 4u];
            low0 += v4.x * w4;
            high0 += v4.y * w4;
            let w5 = weights0[n + 5u];
            low0 += v5.x * w5;
            high0 += v5.y * w5;
            let w6 = weights0[n + 6u];
            low0 += v6.x * w6;
            high0 += v6.y * w6;
            let w7 = weights0[n + 7u];
            low0 += v7.x * w7;
            high0 += v7.y * w7;
            let u0 = weights1[n + 0u];
            low1 += v0.x * u0;
            high1 += v0.y * u0;
            let u1 = weights1[n + 1u];
            low1 += v1.x * u1;
            high1 += v1.y * u1;
            let u2 = weights1[n + 2u];
            low1 += v2.x * u2;
            high1 += v2.y * u2;
            let u3 = weights1[n + 3u];
            low1 += v3.x * u3;
            high1 += v3.y * u3;
            let u4 = weights1[n + 4u];
            low1 += v4.x * u4;
            high1 += v4.y * u4;
            let u5 = weights1[n + 5u];
            low1 += v5.x * u5;
            high1 += v5.y * u5;
            let u6 = weights1[n + 6u];
            low1 += v6.x * u6;
            high1 += v6.y * u6;
            let u7 = weights1[n + 7u];
            low1 += v7.x * u7;
            high1 += v7.y * u7;
        }
        for (; n < count; n++) {
            let value = unpack2x16float(vals[key_address(tile + n, kh) + lane]);
            low0 += value.x * weights0[n];
            high0 += value.y * weights0[n];
            low1 += value.x * weights1[n];
            high1 += value.y * weights1[n];
        }
    }
    store_half(first, a.rows, group.x, lane, peak0, mass0, low0, high0);
    store_half(first + 4u, b.rows, group.x, lane, peak1, mass1, low1, high1);
}
