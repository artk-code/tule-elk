// Dense decoder norms, rotary transforms, grouped-query attention and residuals.
struct Step {
    batch: u32,
    start: u32,
    embedding: u32,
    kv_width: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    intermediate: u32,
    factor_offset: u32,
    shards: u32,
    shard_size: u32,
    epsilon: f32,
    attention_scale: f32,
    head_norm: u32,
}

@group(0) @binding(0) var<uniform> p: Step;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<storage, read_write> query: array<f32>;
@group(0) @binding(5) var<storage, read> keys: array<f32>;
@group(0) @binding(6) var<storage, read> values: array<f32>;
@group(0) @binding(7) var<storage, read_write> cache: array<KvScalar>;
@group(0) @binding(8) var<storage, read> partials: array<f32>;
@group(0) @binding(9) var<storage, read> transform: array<f32>;

const LANES: u32 = 128u;
const KEY_TILE: u32 = 16u;
const DOT_LANES: u32 = 8u;
const NEGATIVE: f32 = -3.402823e38;

var<workgroup> squares: array<f32, LANES>;

fn norm_row(lane: u32, row: u32, dst: u32) {
    let first = row * p.embedding;
    var sum = 0.0;
    for (var column = lane; column < p.embedding; column += LANES) {
        let x = input[first + column];
        sum += x * x;
    }
    squares[lane] = sum;
    workgroupBarrier();
    for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {
        if lane < stride { squares[lane] += squares[lane + stride]; }
        workgroupBarrier();
    }
    let inv = inverseSqrt(squares[0] / f32(p.embedding) + p.epsilon);
    for (var column = lane; column < p.embedding; column += LANES) {
        output[dst + column] = (input[first + column] * inv) * weights[column];
    }
}

@compute @workgroup_size(128)
fn normalize(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    norm_row(lane, group.x, group.x * p.embedding);
}

@compute @workgroup_size(128)
fn normalize_last(@builtin(local_invocation_index) lane: u32) {
    norm_row(lane, p.batch - 1u, 0u);
}

fn rotate(ab: vec2<f32>, cs: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(ab.x * cs.x - ab.y * cs.y, ab.x * cs.y + ab.y * cs.x);
}

@compute @workgroup_size(128)
fn rotate_and_append(@builtin(global_invocation_id) id: vec3<u32>) {
    let column = id.x * 2u;
    let query_width = p.heads * p.head_dim;
    if column >= query_width { return; }
    let factor = p.factor_offset + id.y * p.head_dim + column % p.head_dim;
    let cs = vec2<f32>(weights[factor], weights[factor + 1u]);
    let q = id.y * query_width + column;
    let qr = rotate(vec2<f32>(query[q], query[q + 1u]), cs);
    query[q] = qr.x;
    query[q + 1u] = qr.y;
    if column < p.kv_width {
        let k = id.y * p.kv_width + column;
        let dst = (p.start + id.y) * 2u * p.kv_width + column;
        let kr = rotate(vec2<f32>(keys[k], keys[k + 1u]), cs);
        cache[dst] = KvScalar(kr.x);
        cache[dst + 1u] = KvScalar(kr.y);
        cache[dst + p.kv_width] = KvScalar(values[k]);
        cache[dst + p.kv_width + 1u] = KvScalar(values[k + 1u]);
    }
}

// Qwen uses split-half rotary pairs. A workgroup owns one Q head and
// the first kv_heads workgroups also write one K/V head each. Each lane
// owns one pair, so both inputs are read before either coordinate is replaced.
var<workgroup> qk_squares: array<vec2<f32>, 64>;

@compute @workgroup_size(64)
fn qwen_rotate_and_append(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    let half_dim = p.head_dim / 2u;
    let q_width = p.heads * p.head_dim;
    let head_col = group.x * p.head_dim + lane;
    let qpos = group.y * q_width + head_col;
    let kpos = group.y * p.kv_width + head_col;
    var qpair = vec2<f32>(0.0);
    var kpair = vec2<f32>(0.0);
    if lane < half_dim {
        qpair = vec2<f32>(query[qpos] + transform[head_col],
                          query[qpos + half_dim] + transform[head_col + half_dim]);
        if group.x < p.kv_heads {
            kpair = vec2<f32>(keys[kpos] + transform[q_width + head_col],
                              keys[kpos + half_dim] + transform[q_width + head_col + half_dim]);
        }
    }
    if p.head_norm != 0u {
        qk_squares[lane] = vec2<f32>(dot(qpair, qpair), dot(kpair, kpair));
        workgroupBarrier();
        for (var stride = 32u; stride > 0u; stride /= 2u) {
            if lane < stride { qk_squares[lane] += qk_squares[lane + stride]; }
            workgroupBarrier();
        }
        if lane < half_dim {
            let inv = inverseSqrt(qk_squares[0] / f32(p.head_dim) + vec2<f32>(p.epsilon));
            let gain = q_width + 2u * p.kv_width + lane;
            qpair = (qpair * inv.x) * vec2<f32>(transform[gain], transform[gain + half_dim]);
            let kg = gain + p.head_dim;
            kpair = (kpair * inv.y) * vec2<f32>(transform[kg], transform[kg + half_dim]);
        }
    }
    if lane >= half_dim { return; }
    let factor = p.factor_offset + group.y * p.head_dim + 2u * lane;
    let cs = vec2<f32>(weights[factor], weights[factor + 1u]);
    let qr = rotate(qpair, cs);
    query[qpos] = qr.x;
    query[qpos + half_dim] = qr.y;
    if group.x < p.kv_heads {
        let dst = (p.start + group.y) * 2u * p.kv_width + head_col;
        let kr = rotate(kpair, cs);
        cache[dst] = KvScalar(kr.x);
        cache[dst + half_dim] = KvScalar(kr.y);
        let bias = q_width + p.kv_width + head_col;
        cache[dst + p.kv_width] = KvScalar(values[kpos] + transform[bias]);
        cache[dst + p.kv_width + half_dim] = KvScalar(values[kpos + half_dim] + transform[bias + half_dim]);
    }
}

var<workgroup> head_q: array<vec4<f32>, LANES>;
var<workgroup> dot_parts: array<vec4<f32>, LANES>;
var<workgroup> probability: array<vec4<f32>, KEY_TILE>;
var<workgroup> maximum: vec4<f32>;
var<workgroup> denominator: vec4<f32>;
var<workgroup> carry: vec4<f32>;

@compute @workgroup_size(128)
fn attend(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    let token = group.x / p.kv_heads;
    let kv_head = group.x % p.kv_heads;
    let heads_per_kv = p.heads / p.kv_heads;
    let first = group.z * 4u;
    let head_group = min(4u, heads_per_kv - first);
    let head = kv_head * heads_per_kv + first;
    if lane < p.head_dim {
        let q = token * p.heads * p.head_dim + head * p.head_dim + lane;
        head_q[lane] = vec4<f32>(
            input[q], input[q + min(1u, head_group - 1u) * p.head_dim],
            input[q + min(2u, head_group - 1u) * p.head_dim],
            input[q + min(3u, head_group - 1u) * p.head_dim],
        );
    }
    if lane == 0u {
        maximum = vec4<f32>(NEGATIVE);
        denominator = vec4<f32>(0.0);
    }
    workgroupBarrier();

    let begin = group.y * p.shard_size;
    let end = min(p.start + token + 1u, begin + p.shard_size);
    let key_lane = lane / DOT_LANES;
    let feature = lane % DOT_LANES;
    let kv_column = kv_head * p.head_dim;
    let stride = 2u * p.kv_width;
    var accumulated = vec4<f32>(0.0);
    for (var base = begin; base < end; base += KEY_TILE) {
        let count = min(KEY_TILE, end - base);
        var dot = vec4<f32>(0.0);
        if key_lane < count {
            let key = (base + key_lane) * stride + kv_column;
            for (var column = feature; column < p.head_dim; column += DOT_LANES) {
                dot += head_q[column] * f32(cache[key + column]);
            }
        }
        dot_parts[lane] = dot;
        workgroupBarrier();
        if lane < count {
            var score = vec4<f32>(0.0);
            for (var i = 0u; i < DOT_LANES; i++) {
                score += dot_parts[lane * DOT_LANES + i];
            }
            probability[lane] = score * p.attention_scale;
        }
        workgroupBarrier();
        if lane == 0u {
            var next = maximum;
            for (var i = 0u; i < count; i++) { next = max(next, probability[i]); }
            carry = exp(maximum - next);
            let prior = denominator * carry;
            var sum = prior;
            for (var i = 0u; i < count; i++) {
                let weight = exp(probability[i] - next);
                probability[i] = weight;
                sum += weight;
            }
            maximum = next;
            denominator = sum;
        }
        workgroupBarrier();

        accumulated *= carry;
        let v = kv_column + p.kv_width + lane;
        if lane < p.head_dim {
            for (var i = 0u; i < count; i++) {
                accumulated += probability[i] * f32(cache[(base + i) * stride + v]);
            }
        }
        workgroupBarrier();
    }

    if lane >= p.head_dim { return; }
    for (var i = 0u; i < head_group; i++) {
        let row = token * p.heads + head + i;
        if p.shards == 1u {
            output[row * p.head_dim + lane] = accumulated[i] / denominator[i];
        } else {
            let first = (row * p.shards + group.y) * (p.head_dim + 2u);
            if lane == 0u {
                output[first] = maximum[i];
                output[first + 1u] = denominator[i];
            }
            output[first + 2u + lane] = accumulated[i];
        }
    }
}

@compute @workgroup_size(128)
fn merge_attention(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) group: vec3<u32>) {
    if lane >= p.head_dim { return; }
    let stride = p.head_dim + 2u;
    let first = group.x * p.shards * stride;
    var max_score = NEGATIVE;
    for (var shard = 0u; shard < p.shards; shard++) {
        max_score = max(max_score, partials[first + shard * stride]);
    }
    var sum = 0.0;
    var result = 0.0;
    for (var shard = 0u; shard < p.shards; shard++) {
        let key = first + shard * stride;
        if partials[key + 1u] > 0.0 {
            let weight = exp(partials[key] - max_score);
            sum += weight * partials[key + 1u];
            result += weight * partials[key + 2u + lane];
        }
    }
    output[group.x * p.head_dim + lane] = result / sum;
}

@compute @workgroup_size(128)
fn residual(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < p.embedding * p.batch { output[id.x] += input[id.x]; }
}

@compute @workgroup_size(128)
fn swiglu_dense(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < p.intermediate * p.batch {
        let activation = output[id.x];
        output[id.x] = (activation / (1.0 + exp(-activation))) * input[id.x];
    }
}
