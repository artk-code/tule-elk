// Causal absorbed attention. Each group streams one query's key range and
// keeps its softmax numerator and denominator online. Decode can split a long
// key range across groups without materializing a query-by-context tensor.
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

@group(0) @binding(0) var<storage, read> plain: array<f32>;
@group(0) @binding(1) var<storage, read> queries: array<f32>;
@group(0) @binding(2) var<storage, read> factors: array<f32>;
@group(0) @binding(4) var<storage, read_write> output: array<f32>;
@group(0) @binding(5) var<uniform> p: Mla;
@group(0) @binding(6) var<storage, read> partials: array<f32>;

const LANES: u32 = 128u;
const KEY_TILE: u32 = 16u;
const DOT_LANES: u32 = 8u;
const MAX_STRIPES: u32 = 8u;
const MAX_WIDTH: u32 = 2048u;
const MAX_SHARDS: u32 = 64u;
const NEG_INF: f32 = -3.402823e38;

var<workgroup> query_tile: array<f32, MAX_WIDTH>;
var<workgroup> dot_tile: array<f32, LANES>;
var<workgroup> tile_scores: array<f32, MAX_SHARDS>;
var<workgroup> merge_scores: array<f32, 256>;
var<workgroup> maximum: f32;
var<workgroup> denominator: f32;
var<workgroup> carry: f32;

fn rotary(query: u32, token: u32, column: u32) -> f32 {
    let even = column & ~1u;
    let factor = p.factor_offset + token * p.rope_dim + even;
    let i = query * p.head_dim + p.head_dim - p.rope_dim + even;
    let a = queries[i];
    let b = queries[i + 1u];
    let c = factors[factor];
    let s = factors[factor + 1u];
    return select(a * c - b * s, a * s + b * c, column != even);
}

@compute @workgroup_size(128)
fn attend(@builtin(local_invocation_index) lane: u32,
          @builtin(workgroup_id) group: vec3<u32>) {
    let query = group.x;
    let token = query / p.heads;
    let shard = group.y;
    let width = p.rank + p.rope_dim;
    let row_words = width / CACHE_COLUMNS;
    let rank_words = p.rank / CACHE_COLUMNS;
    let begin = shard * p.shard_size;
    let end = min(p.start + token + 1u, begin + p.shard_size);
    let stripes = (rank_words + LANES - 1u) / LANES;
    var values: array<f32, MAX_STRIPES>;
    for (var column = lane; column < width; column += LANES) {
        if column < p.rank {
            query_tile[column] = plain[query * p.rank + column];
        } else {
            query_tile[column] = rotary(query, token, column - p.rank);
        }
    }
    if lane == 0u {
        maximum = NEG_INF;
        denominator = 0.0;
    }
    workgroupBarrier();

    let key_lane = lane / DOT_LANES;
    let feature = lane % DOT_LANES;
    for (var base = begin; base < end; base += KEY_TILE) {
        let count = min(KEY_TILE, end - base);
        var dot = 0.0;
        if key_lane < count {
            let row = (base + key_lane) * row_words;
            for (var word = feature; word < row_words; word += DOT_LANES) {
                let value = cache_word(row + word);
                let column = word * CACHE_COLUMNS;
                dot += query_tile[column] * value.x;
                if CACHE_COLUMNS == 2u {
                    dot += query_tile[column + 1u] * value.y;
                }
            }
        }
        dot_tile[lane] = dot;
        workgroupBarrier();
        if lane < count {
            var score = 0.0;
            for (var i = 0u; i < DOT_LANES; i += 1u) {
                score += dot_tile[lane * DOT_LANES + i];
            }
            tile_scores[lane] = score * p.scale;
        }
        workgroupBarrier();
        if lane == 0u {
            var next_max = maximum;
            for (var i = 0u; i < count; i += 1u) {
                next_max = max(next_max, tile_scores[i]);
            }
            carry = exp(maximum - next_max);
            var next_sum = denominator * carry;
            for (var i = 0u; i < count; i += 1u) {
                let probability = exp(tile_scores[i] - next_max);
                tile_scores[i] = probability;
                next_sum += probability;
            }
            maximum = next_max;
            denominator = next_sum;
        }
        workgroupBarrier();
        for (var stripe = 0u; stripe < stripes; stripe += 1u) {
            let word = lane + stripe * LANES;
            if word < rank_words {
                let index = stripe * CACHE_COLUMNS;
                var first = values[index] * carry;
                var second = 0.0;
                if CACHE_COLUMNS == 2u {
                    second = values[index + 1u] * carry;
                }
                for (var i = 0u; i < count; i += 1u) {
                    let value = cache_word((base + i) * row_words + word);
                    first += tile_scores[i] * value.x;
                    if CACHE_COLUMNS == 2u {
                        second += tile_scores[i] * value.y;
                    }
                }
                values[index] = first;
                if CACHE_COLUMNS == 2u {
                    values[index + 1u] = second;
                }
            }
        }
        workgroupBarrier();
    }

    var offset = query * p.rank;
    let split = p.shards > 1u;
    if split {
        offset = (query * p.shards + shard) * (p.rank + 2u);
        if lane == 0u {
            output[offset] = maximum;
            output[offset + 1u] = denominator;
        }
        offset += 2u;
    }
    for (var stripe = 0u; stripe < stripes; stripe += 1u) {
        let word = lane + stripe * LANES;
        if word < rank_words {
            let column = word * CACHE_COLUMNS;
            let index = stripe * CACHE_COLUMNS;
            var first = values[index];
            if !split {
                first /= denominator;
            }
            output[offset + column] = first;
            if CACHE_COLUMNS == 2u {
                var second = values[index + 1u];
                if !split {
                    second /= denominator;
                }
                output[offset + column + 1u] = second;
            }
        }
    }
}

@compute @workgroup_size(128)
fn merge(@builtin(local_invocation_index) lane: u32,
         @builtin(workgroup_id) group: vec3<u32>) {
    let query = group.x;
    let stride = p.rank + 2u;
    let base = query * p.shards * stride;
    if p.shards > MAX_SHARDS {
        var lane_max = NEG_INF;
        for (var shard = lane; shard < p.shards; shard += LANES) {
            lane_max = max(lane_max, partials[base + shard * stride]);
        }
        dot_tile[lane] = lane_max;
        workgroupBarrier();
        for (var width = LANES / 2u; width > 0u; width /= 2u) {
            if lane < width {
                dot_tile[lane] = max(dot_tile[lane], dot_tile[lane + width]);
            }
            workgroupBarrier();
        }
        let max_score = dot_tile[0];
        workgroupBarrier();
        var weighted_sum = 0.0;
        for (var shard = lane; shard < p.shards; shard += LANES) {
            let offset = base + shard * stride;
            let weight = exp(partials[offset] - max_score);
            merge_scores[shard] = weight;
            weighted_sum += weight * partials[offset + 1u];
        }
        dot_tile[lane] = weighted_sum;
        workgroupBarrier();
        for (var width = LANES / 2u; width > 0u; width /= 2u) {
            if lane < width {
                dot_tile[lane] += dot_tile[lane + width];
            }
            workgroupBarrier();
        }
        if lane == 0u {
            denominator = dot_tile[0];
        }
    } else if lane == 0u {
        var max_score = NEG_INF;
        for (var shard = 0u; shard < p.shards; shard += 1u) {
            max_score = max(max_score, partials[base + shard * stride]);
        }
        var total = 0.0;
        for (var shard = 0u; shard < p.shards; shard += 1u) {
            let offset = base + shard * stride;
            let weight = exp(partials[offset] - max_score);
            merge_scores[shard] = weight;
            total += weight * partials[offset + 1u];
        }
        denominator = total;
    }
    workgroupBarrier();
    for (var column = lane; column < p.rank; column += LANES) {
        var value = 0.0;
        for (var shard = 0u; shard < p.shards; shard += 1u) {
            value += merge_scores[shard] * partials[base + shard * stride + 2u + column];
        }
        output[query * p.rank + column] = value / denominator;
    }
}
