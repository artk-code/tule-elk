// F32 GLM normalization and cache writes. One workgroup owns each token.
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

@group(0) @binding(0) var<storage, read> input_rows: array<f32>;
@group(0) @binding(1) var<storage, read> gains: array<f32>;
@group(0) @binding(2) var<storage, read> factors: array<f32>;
@group(0) @binding(3) var<storage, read_write> destination: array<f32>;
@group(0) @binding(4) var<uniform> p: Mla;
@group(0) @binding(5) var<storage, read> attention: array<f32>;
@group(0) @binding(6) var<storage, read_write> packed_destination: array<u32>;

var<workgroup> square_sums: array<f32, 128>;

fn finish_rms(lane: u32, width: u32, squares: f32) -> f32 {
    square_sums[lane] = squares;
    workgroupBarrier();
    for (var step = 64u; step > 0u; step /= 2u) {
        if lane < step {
            square_sums[lane] += square_sums[lane + step];
        }
        workgroupBarrier();
    }
    return 1.0 / sqrt(square_sums[0] / f32(width) + p.epsilon);
}

fn row_multiplier(lane: u32, offset: u32, width: u32) -> f32 {
    // Preserve the original addition order during batched prompt ingestion.
    if p.batch > 1u {
        if lane == 0u {
            var ordered = 0.0;
            for (var column = 0u; column < width; column++) {
                let value = input_rows[offset + column];
                ordered += value * value;
            }
            square_sums[0] = 1.0 / sqrt(ordered / f32(width) + p.epsilon);
        }
        workgroupBarrier();
        return square_sums[0];
    }
    var squares = 0.0;
    for (var column = lane; column < width; column += 128u) {
        let value = input_rows[offset + column];
        squares += value * value;
    }
    return finish_rms(lane, width, squares);
}

fn normalize(lane: u32, token: u32, width: u32, gain_start: u32) {
    let offset = token * width;
    let multiplier = row_multiplier(lane, offset, width);
    for (var column = lane; column < width; column += 128u) {
        destination[offset + column] =
            input_rows[offset + column] * multiplier * gains[gain_start + column];
    }
}

@compute @workgroup_size(128)
fn normalize_input(@builtin(local_invocation_index) lane: u32,
                   @builtin(workgroup_id) group: vec3<u32>) {
    normalize(lane, group.x, p.embedding, 0u);
}

@compute @workgroup_size(128)
fn normalize_query(@builtin(local_invocation_index) lane: u32,
                   @builtin(workgroup_id) group: vec3<u32>) {
    normalize(lane, group.x, p.q_rank, p.embedding);
}

@compute @workgroup_size(128)
fn normalize_ffn(@builtin(local_invocation_index) lane: u32,
                 @builtin(workgroup_id) group: vec3<u32>) {
    let start = group.x * p.embedding;
    let gain_start = p.embedding + p.q_rank + p.rank;
    var squares = 0.0;
    for (var column = lane; column < p.embedding; column += 128u) {
        let i = start + column;
        let value = input_rows[i] + attention[i];
        squares += value * value;
    }
    let multiplier = finish_rms(lane, p.embedding, squares);
    for (var column = lane; column < p.embedding; column += 128u) {
        let i = start + column;
        destination[i] = (input_rows[i] + attention[i]) * multiplier * gains[gain_start + column];
    }
}

fn rotated_cache_pair(token: u32, source: u32, pair: u32) -> vec2<f32> {
    let factor = p.factor_offset + token * p.rope_dim + pair;
    let cosine = factors[factor];
    let sine = factors[factor + 1u];
    let a = input_rows[source + p.rank + pair];
    let b = input_rows[source + p.rank + pair + 1u];
    return vec2<f32>(a * cosine - b * sine, a * sine + b * cosine);
}

@compute @workgroup_size(128)
fn cache_keys(@builtin(local_invocation_index) lane: u32,
              @builtin(workgroup_id) group: vec3<u32>) {
    let token = group.x;
    let width = p.rank + p.rope_dim;
    let source = token * width;
    let dest = (p.start + token) * width;
    let gain_start = p.embedding + p.q_rank;
    let multiplier = row_multiplier(lane, source, p.rank);
    for (var column = lane; column < p.rank; column += 128u) {
        destination[dest + column] =
            input_rows[source + column] * multiplier * gains[gain_start + column];
    }
    for (var pair = lane * 2u; pair < p.rope_dim; pair += 256u) {
        let rotated = rotated_cache_pair(token, source, pair);
        destination[dest + p.rank + pair] = rotated.x;
        destination[dest + p.rank + pair + 1u] = rotated.y;
    }
}

fn half_bits(value: f32) -> u32 {
    // Convert to binary16 with round-to-nearest, ties to even. The Vulkan
    // pack intrinsic can truncate on this path.
    let bits = bitcast<u32>(value);
    let sign = (bits >> 16u) & 0x8000u;
    let magnitude = bits & 0x7fffffffu;
    if magnitude >= 0x477ff000u {
        // 65520 is the first value whose nearest half overflows to infinity.
        return sign | select(0x7c00u, 0x7e00u, magnitude > 0x7f800000u);
    }
    if magnitude >= 0x38800000u {
        let rounded = magnitude + 0xfffu + ((magnitude >> 13u) & 1u);
        return sign | ((rounded - 0x38000000u) >> 13u);
    }
    if magnitude < 0x33000000u {
        return sign;
    }
    // Half subnormals have an implicit exponent of -14 and no hidden bit.
    let shift = 126u - (magnitude >> 23u);
    let mantissa = (magnitude & 0x7fffffu) | 0x800000u;
    let bias = (1u << (shift - 1u)) - 1u;
    return sign | ((mantissa + bias + ((mantissa >> shift) & 1u)) >> shift);
}

fn pack_half_pair(values: vec2<f32>) -> u32 {
    return half_bits(values.x) | (half_bits(values.y) << 16u);
}

@compute @workgroup_size(128)
fn cache_keys_f16(@builtin(local_invocation_index) lane: u32,
                  @builtin(workgroup_id) group: vec3<u32>) {
    let token = group.x;
    let width = p.rank + p.rope_dim;
    let source = token * width;
    let dest = (p.start + token) * (width / 2u);
    let gain_start = p.embedding + p.q_rank;
    let multiplier = row_multiplier(lane, source, p.rank);
    for (var pair = lane * 2u; pair < p.rank; pair += 256u) {
        let a = input_rows[source + pair] * multiplier * gains[gain_start + pair];
        let b = input_rows[source + pair + 1u] * multiplier * gains[gain_start + pair + 1u];
        packed_destination[dest + pair / 2u] = pack_half_pair(vec2<f32>(a, b));
    }
    for (var pair = lane * 2u; pair < p.rope_dim; pair += 256u) {
        let rotated = rotated_cache_pair(token, source, pair);
        packed_destination[dest + (p.rank + pair) / 2u] = pack_half_pair(rotated);
    }
}
