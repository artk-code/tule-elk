enable f16;
enable wgpu_cooperative_matrix;

// GLM 512-channel latent and 64-channel rotary MLA. A workgroup reuses a
// query tile across the complete causal prefix. Scores and probabilities
// stay in workgroup memory, and each lane keeps its output columns online.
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
@group(0) @binding(3) var<storage, read> cache: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read_write> output: array<vec4<f32>>;
@group(0) @binding(5) var<uniform> p: Mla;

const QUERY_ROWS: u32 = 16u;
const KEY_ROWS: u32 = 64u;
const MATRIX_ROWS: u32 = 16u;
const KEY_STRIDE: u32 = 144u;
const QUERY_STRIDE: u32 = KEY_STRIDE + 2u;
const PROBABILITY_STRIDE: u32 = KEY_ROWS / 4u + 2u;
const SCORE_STRIDE: u32 = KEY_ROWS / 4u;
const THREADS: u32 = 128u;
const NEGATIVE_MAX: f32 = -3.402823e38;

var<workgroup> query_tile: array<vec4<f16>, QUERY_ROWS * QUERY_STRIDE>;
var<workgroup> score_tile: array<vec4<f32>, QUERY_ROWS * SCORE_STRIDE>;
var<workgroup> probabilities: array<vec4<f16>, QUERY_ROWS * PROBABILITY_STRIDE>;
var<workgroup> products: array<vec4<f32>, QUERY_ROWS * SCORE_STRIDE>;

fn rotated_vector(query: u32, token: u32, vector: u32) -> vec4<f32> {
    let rope = queries[query * 64u + 48u + vector];
    let angle = factors[p.factor_offset / 4u + token * 16u + vector];
    return vec4<f32>(
        rope.x * angle.x - rope.y * angle.y,
        rope.x * angle.y + rope.y * angle.x,
        rope.z * angle.z - rope.w * angle.w,
        rope.z * angle.w + rope.w * angle.z,
    );
}

fn row_maximum(value: f32) -> f32 {
    let two = max(value, subgroupShuffleXor(value, 1u));
    let four = max(two, subgroupShuffleXor(two, 2u));
    return max(four, subgroupShuffleXor(four, 4u));
}

fn row_sum(value: f32) -> f32 {
    let two = value + subgroupShuffleXor(value, 1u);
    let four = two + subgroupShuffleXor(two, 2u);
    return four + subgroupShuffleXor(four, 4u);
}

@compute @workgroup_size(128)
fn attend_tiled(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(subgroup_id) wave: u32,
    @builtin(subgroup_size) wave_size: u32,
) {
    let first_query = group.x * QUERY_ROWS;
    let query_count = p.batch * p.heads;
    let final_query = min(first_query + QUERY_ROWS, query_count) - 1u;
    let last_key = p.start + final_query / p.heads;
    let wave_count = THREADS / wave_size;

    for (var i = lane; i < QUERY_ROWS * KEY_STRIDE; i += THREADS) {
        let row = i / KEY_STRIDE;
        let vector = i % KEY_STRIDE;
        let query = first_query + row;
        var value = vec4<f32>(0.0);
        if query < query_count {
            if vector < 128u {
                value = plain[query * 128u + vector];
            } else {
                value = rotated_vector(query, query / p.heads, vector - 128u);
            }
        }
        query_tile[row * QUERY_STRIDE + vector] = vec4<f16>(value * p.scale);
    }
    workgroupBarrier();

    let row = lane / 8u;
    let stripe = lane % 8u;
    let query = first_query + row;
    let causal_key = p.start + query / p.heads;
    var maximum = NEGATIVE_MAX;
    var denominator = 0.0;
    var value_accum: array<vec4<f32>, 16>;

    for (var key = 0u; key <= last_key; key += KEY_ROWS) {
        for (var tile = wave; tile < 4u; tile += wave_count) {
            let key_row = key + tile * MATRIX_ROWS;
            var scores = coop_mat16x16<f32, C>();
            for (var feature = 0u; feature < KEY_STRIDE; feature += 4u) {
                let q = coopLoadT<coop_mat16x16<f16, A>>(&query_tile[feature], QUERY_STRIDE);
                let k = coopLoad<coop_mat16x16<f16, B>>(&cache[key_row * KEY_STRIDE + feature], KEY_STRIDE);
                scores = coopMultiplyAdd(q, k, scores);
            }
            coopStoreT(scores, &score_tile[tile * 4u], SCORE_STRIDE);
        }
        workgroupBarrier();

        let index = row * SCORE_STRIDE + stripe;
        let key_index = key + stripe * 4u;
        let key_indices = vec4<u32>(key_index) + vec4<u32>(0u, 1u, 2u, 3u);
        let left = select(vec4<f32>(NEGATIVE_MAX), score_tile[index], key_indices <= vec4<u32>(causal_key));
        let right = select(vec4<f32>(NEGATIVE_MAX), score_tile[index + 8u], key_indices + vec4<u32>(32u) <= vec4<u32>(causal_key));
        let pairs = max(left, right);
        let next_max = max(maximum, row_maximum(max(max(pairs.x, pairs.y), max(pairs.z, pairs.w))));
        let carry = exp(maximum - next_max);
        let left_prob = exp(left - vec4<f32>(next_max));
        let right_prob = exp(right - vec4<f32>(next_max));
        let local_probs = left_prob + right_prob;
        denominator = denominator * carry + row_sum(dot(local_probs, vec4<f32>(1.0)));
        maximum = next_max;
        let probability_index = row * PROBABILITY_STRIDE + stripe;
        probabilities[probability_index] = vec4<f16>(left_prob);
        probabilities[probability_index + 8u] = vec4<f16>(right_prob);
        workgroupBarrier();

        for (var columns = 0u; columns < 8u; columns += 1u) {
            for (var tile = wave; tile < 4u; tile += wave_count) {
                let value_column = columns * SCORE_STRIDE + tile * 4u;
                var product = coop_mat16x16<f32, C>();
                for (var chunk = 0u; chunk < 4u; chunk += 1u) {
                    let k = coopLoadT<coop_mat16x16<f16, A>>(&probabilities[chunk * 4u], PROBABILITY_STRIDE);
                    let v = coopLoadT<coop_mat16x16<f16, B>>(
                        &cache[(key + chunk * MATRIX_ROWS) * KEY_STRIDE + value_column],
                        KEY_STRIDE,
                    );
                    product = coopMultiplyAdd(k, v, product);
                }
                coopStoreT(product, &products[tile * 4u], SCORE_STRIDE);
            }
            workgroupBarrier();
            value_accum[2u * columns] = value_accum[2u * columns] * carry + products[index];
            value_accum[2u * columns + 1u] = value_accum[2u * columns + 1u] * carry + products[index + 8u];
            workgroupBarrier();
        }
    }

    if query < query_count {
        let result = query * 128u + stripe;
        for (var columns = 0u; columns < 8u; columns += 1u) {
            output[result + columns * 16u] = value_accum[2u * columns] / denominator;
            output[result + columns * 16u + 8u] = value_accum[2u * columns + 1u] / denominator;
        }
    }
}
