// Short single-token MLA. A subgroup computes independent QK scores in
// sixteen-lane teams. The shard fits in one softmax, then each invocation
// accumulates four contiguous latent features from vector loads.
struct Mla {
    batch: u32,
    heads: u32,
    head_dim: u32,
    q_rank: u32,
    rank: u32,
    rope_dim: u32,
    start: u32,
    shards: u32,
    shard_size: u32,
    embedding: u32,
    scale: f32,
    epsilon: f32,
    factor_offset: u32,
}

@group(0) @binding(0) var<storage, read> plain: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> queries: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> factors: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;
@group(0) @binding(5) var<uniform> p: Mla;

const LANES: u32 = 128u;
const DOT_LANES: u32 = 16u;
const KEYS_PER_ROUND: u32 = LANES / DOT_LANES;
const MAX_KEYS: u32 = 64u;
const NEG_INF: f32 = -3.402823e38;

var<workgroup> query_tile: array<vec4<f32>, 512>;
var<workgroup> scores: array<f32, MAX_KEYS>;
var<workgroup> wave_max: array<f32, 4>;
var<workgroup> wave_sum: array<f32, 4>;

fn rotary(query: u32, column: u32) -> vec4<f32> {
    let v = queries[query * (p.head_dim / 4u) + (p.head_dim - p.rope_dim) / 4u + column];
    let f = factors[p.factor_offset / 4u + column];
    return vec4<f32>(
        v.x * f.x - v.y * f.y, v.x * f.y + v.y * f.x,
        v.z * f.z - v.w * f.w, v.z * f.w + v.w * f.z,
    );
}

@compute @workgroup_size(128)
fn attend_decode(@builtin(workgroup_id) group: vec3<u32>,
                 @builtin(subgroup_id) wave: u32,
                 @builtin(subgroup_size) wave_size: u32,
                 @builtin(subgroup_invocation_id) wave_lane: u32) {
    let lane = wave * wave_size + wave_lane;
    let query = group.x;
    let begin = group.y * p.shard_size;
    let end = min(p.start + 1u, begin + p.shard_size);
    let count = end - begin;
    let latent = p.rank / 4u;
    let width = (p.rank + p.rope_dim) / 4u;

    for (var column = lane; column < width; column += LANES) {
        if column < latent {
            query_tile[column] = plain[query * latent + column];
        } else {
            query_tile[column] = rotary(query, column - latent);
        }
    }
    workgroupBarrier();

    let key_lane = lane / DOT_LANES;
    let feature = wave_lane % DOT_LANES;
    for (var base = 0u; base < count; base += KEYS_PER_ROUND) {
        let key = base + key_lane;
        var score = 0.0;
        if key < count {
            let row = (begin + key) * width;
            for (var column = feature; column < width; column += DOT_LANES) {
                score += dot(query_tile[column], cache_vector(row + column));
            }
        }
        score += subgroupShuffleXor(score, 8u);
        score += subgroupShuffleXor(score, 4u);
        score += subgroupShuffleXor(score, 2u);
        score += subgroupShuffleXor(score, 1u);
        if feature == 0u && key < count {
            scores[key] = score * p.scale;
        }
    }
    workgroupBarrier();

    var score = NEG_INF;
    if lane < count {
        score = scores[lane];
    }
    let local_max = subgroupMax(score);
    if wave_lane == 0u {
        wave_max[wave] = local_max;
    }
    workgroupBarrier();
    let waves = LANES / wave_size;
    var maximum = wave_max[0];
    for (var i = 1u; i < waves; i += 1u) {
        maximum = max(maximum, wave_max[i]);
    }

    var weight = 0.0;
    if lane < count {
        weight = exp(score - maximum);
        scores[lane] = weight;
    }
    let local_sum = subgroupAdd(weight);
    if wave_lane == 0u {
        wave_sum[wave] = local_sum;
    }
    workgroupBarrier();
    var denominator = wave_sum[0];
    for (var i = 1u; i < waves; i += 1u) {
        denominator += wave_sum[i];
    }

    if lane < latent {
        var value = vec4<f32>(0.0);
        for (var key = 0u; key < count; key += 1u) {
            value += scores[key] * cache_vector((begin + key) * width + lane);
        }
        var dest = query * p.rank + lane * 4u;
        if p.shards == 1u {
            value /= denominator;
        } else {
            let row = (query * p.shards + group.y) * (p.rank + 2u);
            dest = row + 2u + lane * 4u;
            if lane == 0u {
                output[row] = maximum;
                output[row + 1u] = denominator;
            }
        }
        output[dest] = value.x;
        output[dest + 1u] = value.y;
        output[dest + 2u] = value.z;
        output[dest + 3u] = value.w;
    }
}
