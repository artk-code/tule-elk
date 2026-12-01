// Two GLM heads share a packed KV read. A physical group of sixteen lanes
// retains the dot order and the two subgroup sums of the short decode path.
var<workgroup> pair_scores: array<vec2<f32>, 64>;
var<workgroup> pair_weights: array<vec2<f32>, 64>;

struct PairedValues {
    a_low: vec4<f32>,
    a_high: vec4<f32>,
    b_low: vec4<f32>,
    b_high: vec4<f32>,
}

fn add_pair(v: PairedValues, row: u32, w: vec2<f32>) -> PairedValues {
    let low = cache_vector(row);
    let high = cache_vector(row + 64u);
    return PairedValues(v.a_low + w.x * low, v.a_high + w.x * high,
                        v.b_low + w.y * low, v.b_high + w.y * high);
}

fn write_pair_head(head: u32, shard: u32, lane: u32, maximum: f32, denominator: f32,
                   lower: vec4<f32>, upper: vec4<f32>) {
    var low = lower;
    var high = upper;
    var offset = head * 512u;
    if p.shards == 1u {
        low /= denominator;
        high /= denominator;
    } else {
        let row = (head * p.shards + shard) * 514u;
        if lane == 0u {
            output[row] = maximum;
            output[row + 1u] = denominator;
        }
        offset = row + 2u;
    }
    let dest = offset + 4u * lane;
    for (var i = 0u; i < 4u; i++) {
        output[dest + i] = low[i];
        output[dest + 256u + i] = high[i];
    }
}

@compute @workgroup_size(64)
fn attend_paired_short(@builtin(workgroup_id) group: vec3<u32>,
                       @builtin(subgroup_id) wave: u32,
                       @builtin(subgroup_size) wave_size: u32,
                       @builtin(subgroup_invocation_id) wave_lane: u32) {
    let lane = wave * wave_size + wave_lane;
    let head = group.x * 2u;
    let begin = group.y * p.shard_size;
    let count = min(p.start + 1u - begin, p.shard_size);
    let feature = wave_lane % 16u;
    var qa: array<vec4<f32>, 9>;
    var qb: array<vec4<f32>, 9>;
    for (var i = 0u; i < 8u; i++) {
        let col = feature + i * 16u;
        qa[i] = plain[head * 128u + col];
        qb[i] = plain[(head + 1u) * 128u + col];
    }
    qa[8] = rotary(head, feature);
    qb[8] = rotary(head + 1u, feature);
    for (var base = 0u; base < count; base += 4u) {
        let key = base + lane / 16u;
        var partial = vec2<f32>(0.0);
        if key < count {
            let row = (begin + key) * 144u + feature;
            for (var col = 0u; col < 9u; col++) {
                let kv = cache_vector(row + col * 16u);
                partial += vec2<f32>(dot(qa[col], kv), dot(qb[col], kv));
            }
        }
        partial += subgroupShuffleXor(partial, 8u);
        partial += subgroupShuffleXor(partial, 4u);
        partial += subgroupShuffleXor(partial, 2u);
        partial += subgroupShuffleXor(partial, 1u);
        if feature == 0u && key < count { pair_scores[key] = partial * p.scale; }
    }
    workgroupBarrier();

    // Every wave computes the same max and sum for up to 64 keys. Only wave 0
    // needs to publish the weights, and no wave reads them before the barrier.
    let hi = wave_lane + wave_size;
    var sa = vec2<f32>(NEG_INF);
    var sb = vec2<f32>(NEG_INF);
    if wave_lane < count { sa = pair_scores[wave_lane]; }
    if hi < count { sb = pair_scores[hi]; }
    let maximum = subgroupMax(max(sa, sb));
    var pa = vec2<f32>(0.0);
    var pb = vec2<f32>(0.0);
    if wave_lane < count { pa = exp(sa - maximum); }
    if hi < count { pb = exp(sb - maximum); }
    let denominator = subgroupAdd(pa) + subgroupAdd(pb);
    if wave == 0u {
        if wave_lane < count { pair_weights[wave_lane] = pa; }
        if hi < count { pair_weights[hi] = pb; }
    }
    workgroupBarrier();

    var values: PairedValues;
    var i = 0u;
    for (; i + 4u <= count; i += 4u) {
        let row = (begin + i) * 144u + lane;
        values = add_pair(values, row, pair_weights[i]);
        values = add_pair(values, row + 144u, pair_weights[i + 1u]);
        values = add_pair(values, row + 288u, pair_weights[i + 2u]);
        values = add_pair(values, row + 432u, pair_weights[i + 3u]);
    }
    for (; i < count; i++) {
        values = add_pair(values, (begin + i) * 144u + lane, pair_weights[i]);
    }
    write_pair_head(head, group.y, lane, maximum.x, denominator.x, values.a_low, values.a_high);
    write_pair_head(head + 1u, group.y, lane, maximum.y, denominator.y, values.b_low, values.b_high);
}
