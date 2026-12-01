// Decode scores for one short key shard, then normalize once for the shard.
const DECODE_KEYS: u32 = 64u;
var<workgroup> shard_scores: array<vec4<f32>, DECODE_KEYS>;
var<workgroup> subgroup_maxima: array<vec4<f32>, 4>;
var<workgroup> subgroup_totals: array<vec4<f32>, 4>;

@compute @workgroup_size(128)
fn attend_decode(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
    @builtin(subgroup_id) wave: u32,
    @builtin(subgroup_size) size: u32,
    @builtin(subgroup_invocation_id) invocation: u32,
) {
    let kv_head = group.x;
    let heads_per_kv = p.heads / p.kv_heads;
    let first = group.z * 4u;
    let head_group = min(4u, heads_per_kv - first);
    let head = kv_head * heads_per_kv + first;
    if lane < p.head_dim {
        let q = head * p.head_dim + lane;
        head_q[lane] = vec4<f32>(
            input[q], input[q + min(1u, head_group - 1u) * p.head_dim],
            input[q + min(2u, head_group - 1u) * p.head_dim],
            input[q + min(3u, head_group - 1u) * p.head_dim],
        );
    }
    workgroupBarrier();

    let begin = group.y * p.shard_size;
    let count = min(p.shard_size, p.start + 1u - begin);
    let kv_column = kv_head * p.head_dim;
    let stride = 2u * p.kv_width;
    let logical_lane = wave * size + invocation;
    let feature = invocation % DOT_LANES;
    // All lanes participate in the subgroup reductions, including unused keys.
    for (var base = 0u; base < p.shard_size; base += KEY_TILE) {
        let id = base + logical_lane / DOT_LANES;
        var dot = vec4<f32>(0.0);
        if id < count {
            let key = (begin + id) * stride + kv_column;
            for (var column = feature; column < p.head_dim; column += DOT_LANES) {
                dot += head_q[column] * f32(cache[key + column]);
            }
        }
        dot += subgroupShuffleXor(dot, 4u);
        dot += subgroupShuffleXor(dot, 2u);
        dot += subgroupShuffleXor(dot, 1u);
        if feature == 0u && id < count {
            shard_scores[id] = dot * p.attention_scale;
        }
    }
    workgroupBarrier();

    var score = vec4<f32>(NEGATIVE);
    if lane < count { score = shard_scores[lane]; }
    let wave_maximum = subgroupMax(score);
    if invocation == 0u { subgroup_maxima[wave] = wave_maximum; }
    workgroupBarrier();

    let waves = LANES / size;
    var maximum = vec4<f32>(NEGATIVE);
    for (var i = 0u; i < waves; i++) { maximum = max(maximum, subgroup_maxima[i]); }
    let probability = select(vec4<f32>(0.0), exp(score - maximum), lane < count);
    if lane < count { shard_scores[lane] = probability; }
    let wave_total = subgroupAdd(probability);
    if invocation == 0u { subgroup_totals[wave] = wave_total; }
    workgroupBarrier();

    var denominator = vec4<f32>(0.0);
    for (var i = 0u; i < waves; i++) { denominator += subgroup_totals[i]; }
    if lane >= p.head_dim { return; }
    var result = vec4<f32>(0.0);
    let value = kv_column + p.kv_width + lane;
    for (var i = 0u; i < count; i++) {
        result += shard_scores[i] * f32(cache[(begin + i) * stride + value]);
    }
    for (var i = 0u; i < head_group; i++) {
        let row = head + i;
        if p.shards == 1u {
            output[row * p.head_dim + lane] = result[i] / denominator[i];
        } else {
            let first = (row * p.shards + group.y) * (p.head_dim + 2u);
            if lane == 0u {
                output[first] = maximum[i];
                output[first + 1u] = denominator[i];
            }
            output[first + 2u + lane] = result[i];
        }
    }
}
