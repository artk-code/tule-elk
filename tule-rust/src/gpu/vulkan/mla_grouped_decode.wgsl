// On Strix Halo four heads share each packed KV read. Physical eight-lane
// teams form the same ordered dot partials as attend_grouped. The first
// subgroup computes the sixteen softmax weights together.
var<workgroup> decode_queries: array<vec4<f32>, 576>;
var<workgroup> decode_scores: array<vec4<f32>, 16>;
var<workgroup> decode_max: vec4<f32>;
var<workgroup> decode_carry: vec4<f32>;

fn add_cache_pair(acc: vec4<f32>, row: u32, word: u32) -> vec4<f32> {
    let kv = cache_word(row + word);
    let first = acc + decode_queries[2u * word] * kv.x;
    return first + decode_queries[2u * word + 1u] * kv.y;
}

struct DecodeSums {
    denominator: vec4<f32>,
    values: array<vec4<f32>, 4>,
}

fn accumulate_value(sums: ptr<function, DecodeSums>, token: u32, tile: u32, lane: u32) {
    let probability = decode_scores[token];
    let row = (tile + token) * 288u + lane;
    let low = cache_word(row);
    let high = cache_word(row + 128u);
    (*sums).denominator += probability;
    (*sums).values[0] += probability * low.x;
    (*sums).values[1] += probability * low.y;
    (*sums).values[2] += probability * high.x;
    (*sums).values[3] += probability * high.y;
}

// Six independent packed loads let the driver overlap fetches while preserving
// the accumulation order of a lane's strided dot product.
fn add_six_cache_pairs(acc: vec4<f32>, row: u32, word: u32) -> vec4<f32> {
    var partial = acc;
    partial = add_cache_pair(partial, row, word);
    partial = add_cache_pair(partial, row, word + 8u);
    partial = add_cache_pair(partial, row, word + 16u);
    partial = add_cache_pair(partial, row, word + 24u);
    partial = add_cache_pair(partial, row, word + 32u);
    partial = add_cache_pair(partial, row, word + 40u);
    return partial;
}

@compute @workgroup_size(128)
fn attend_grouped_decode(@builtin(workgroup_id) group: vec3<u32>,
                         @builtin(subgroup_id) wave: u32,
                         @builtin(subgroup_invocation_id) wave_lane: u32,
                         @builtin(subgroup_size) wave_size: u32) {
    let lane = wave * wave_size + wave_lane;
    let head = group.x * 4u;
    let begin = group.y * p.shard_size;
    let end = min(p.start + 1u, begin + p.shard_size);
    for (var column = lane; column < 576u; column += 128u) {
        if column < 512u {
            let offset = head * 512u + column;
            decode_queries[column] = vec4<f32>(plain[offset], plain[offset + 512u],
                plain[offset + 1024u], plain[offset + 1536u]);
        } else {
            let rope = column - 512u;
            decode_queries[column] = vec4<f32>(rotary(head, 0u, rope), rotary(head + 1u, 0u, rope),
                rotary(head + 2u, 0u, rope), rotary(head + 3u, 0u, rope));
        }
    }
    workgroupBarrier();

    let feature = wave_lane % 8u;
    let leader = wave_lane - feature;
    var maximum = vec4<f32>(NEG_INF);
    var sums: DecodeSums;
    for (var base = begin; base < end; base += 16u) {
        let count = min(16u, end - base);
        let key_lane = lane / 8u;
        var partial = vec4<f32>(0.0);
        if key_lane < count {
            let row = (base + key_lane) * 288u;
            // Eight lanes interleave the 288 packed words of a key row.
            partial = add_six_cache_pairs(partial, row, feature);
            partial = add_six_cache_pairs(partial, row, feature + 48u);
            partial = add_six_cache_pairs(partial, row, feature + 96u);
            partial = add_six_cache_pairs(partial, row, feature + 144u);
            partial = add_six_cache_pairs(partial, row, feature + 192u);
            partial = add_six_cache_pairs(partial, row, feature + 240u);
        }
        var dot = vec4<f32>(0.0);
        for (var i = 0u; i < 8u; i++) {
            dot += subgroupShuffle(partial, leader + i);
        }
        if feature == 0u && key_lane < count {
            decode_scores[key_lane] = dot * p.scale;
        }
        workgroupBarrier();

        var score = vec4<f32>(NEG_INF);
        if lane < count {
            score = decode_scores[lane];
        }
        let next_max = max(maximum, subgroupMax(score));
        if lane == 0u {
            decode_max = next_max;
            decode_carry = exp(maximum - next_max);
        }
        if lane < count {
            decode_scores[lane] = exp(score - next_max);
        }
        workgroupBarrier();

        maximum = decode_max;
        let carry = decode_carry;
        sums.denominator *= carry;
        for (var column = 0u; column < 4u; column++) {
            sums.values[column] *= carry;
        }
        // Schedule eight value rows at a time. A partial final tile follows
        // the same ordered recurrence.
        var key = 0u;
        for (; key + 8u <= count; key += 8u) {
            accumulate_value(&sums, key, base, lane);
            accumulate_value(&sums, key + 1u, base, lane);
            accumulate_value(&sums, key + 2u, base, lane);
            accumulate_value(&sums, key + 3u, base, lane);
            accumulate_value(&sums, key + 4u, base, lane);
            accumulate_value(&sums, key + 5u, base, lane);
            accumulate_value(&sums, key + 6u, base, lane);
            accumulate_value(&sums, key + 7u, base, lane);
        }
        for (; key < count; key++) {
            accumulate_value(&sums, key, base, lane);
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < 4u; i++) {
        var offset = (head + i) * 512u;
        if p.shards > 1u {
            let row = ((head + i) * p.shards + group.y) * 514u;
            if lane == 0u {
                output[row] = maximum[i];
                output[row + 1u] = sums.denominator[i];
            }
            offset = row + 2u;
        }
        for (var v = 0u; v < 4u; v++) {
            let column = lane * 2u + (v / 2u) * 256u + v % 2u;
            var value = sums.values[v][i];
            if p.shards == 1u {
                value /= sums.denominator[i];
            }
            output[offset + column] = value;
        }
    }
}
