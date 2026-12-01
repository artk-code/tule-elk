

struct ExpertBank { words: array<u32> }
struct Route { bank: u32, token: u32, slot: u32, weight: f32 }
struct Shape {
    emb: u32, hidden: u32, up_kind: u32, up_stride: u32,
    down_kind: u32, down_stride: u32, beta: f32, linear_beta: f32,
    used: u32, tokens: u32, pad0: u32, pad1: u32, routes: array<Route>,
}

@group(0) @binding(0) var<storage, read> weights: binding_array<ExpertBank, BANK_COUNT>;
@group(0) @binding(1) var<storage, read> inputs: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputs: array<f32>;
@group(0) @binding(3) var<storage, read> p: Shape;

fn weight_word(bank: u32, index: u32) -> u32 { return weights[bank].words[index]; }

// Four lanes share a 32-column IQ4_NL block. Each lane unpacks four bytes
// and applies both nibbles to the corresponding four-column input vectors.
override packed_iq4: bool = false;
override paired_iq4: bool = false;

// Two consecutive 18-byte blocks share nine aligned words. Separating the
// scale and nibble positions here preserves the scalar per-lane accumulation.
fn iq4_paired(matrix: WeightMatrix, row: u32, lane: u32, input: u32) -> f32 {
    let row_word = (row * matrix.row_bytes) >> 2u;
    let byte = lane % 16u;
    let nibble = (lane / 16u) * 4u;
    let left_word = (2u + byte) >> 2u;
    let left_shift = ((2u + byte) & 3u) * 8u + nibble;
    let right_word = 5u + byte / 4u;
    let right_shift = (byte & 3u) * 8u + nibble;
    var sum = 0.0;
    for (var pair = 0u; pair < matrix.width / 64u; pair++) {
        let pos = row_word + 9u * pair;
        let x = input + 64u * pair + lane;
        let scale0 = unpack2x16float(weight_word(matrix.bank, pos)).x;
        let scale1 = unpack2x16float(weight_word(matrix.bank, pos + 4u)).y;
        let q0 = (weight_word(matrix.bank, pos + left_word) >> left_shift) & 15u;
        let q1 = (weight_word(matrix.bank, pos + right_word) >> right_shift) & 15u;
        sum += (scale0 * f32(IQ4_NL_LEVELS[q0])) * inputs[x];
        sum += (scale1 * f32(IQ4_NL_LEVELS[q1])) * inputs[x + 32u];
    }
    return sum;
}

// The two expert planes consume the same activation values in identical order.
fn iq4_gate_up(matrix: WeightMatrix, row: u32, hidden: u32, lane: u32, input: u32) -> vec2<f32> {
    let gate_row = (row * matrix.row_bytes) >> 2u;
    let up_row = ((row + hidden) * matrix.row_bytes) >> 2u;
    let byte = lane % 16u;
    let nibble = (lane / 16u) * 4u;
    let left_word = (2u + byte) >> 2u;
    let left_shift = ((2u + byte) & 3u) * 8u + nibble;
    let right_word = 5u + byte / 4u;
    let right_shift = (byte & 3u) * 8u + nibble;
    var sum = vec2<f32>(0.0);
    for (var pair = 0u; pair < matrix.width / 64u; pair++) {
        let g = gate_row + 9u * pair;
        let u = up_row + 9u * pair;
        let x = input + 64u * pair + lane;
        let scale0 = vec2(unpack2x16float(weight_word(matrix.bank, g)).x,
                          unpack2x16float(weight_word(matrix.bank, u)).x);
        let scale1 = vec2(unpack2x16float(weight_word(matrix.bank, g + 4u)).y,
                          unpack2x16float(weight_word(matrix.bank, u + 4u)).y);
        let q0 = vec2(weight_word(matrix.bank, g + left_word), weight_word(matrix.bank, u + left_word)) >> vec2(left_shift);
        let q1 = vec2(weight_word(matrix.bank, g + right_word), weight_word(matrix.bank, u + right_word)) >> vec2(right_shift);
        sum += scale0 * vec2<f32>(f32(IQ4_NL_LEVELS[q0.x & 15u]), f32(IQ4_NL_LEVELS[q0.y & 15u])) * inputs[x];
        sum += scale1 * vec2<f32>(f32(IQ4_NL_LEVELS[q1.x & 15u]), f32(IQ4_NL_LEVELS[q1.y & 15u])) * inputs[x + 32u];
    }
    return sum;
}

fn iq4_levels(word: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(IQ4_NL_LEVELS[word & 15u]),
        f32(IQ4_NL_LEVELS[(word >> 8u) & 15u]),
        f32(IQ4_NL_LEVELS[(word >> 16u) & 15u]),
        f32(IQ4_NL_LEVELS[(word >> 24u) & 15u])
    );
}

fn expert_dot(matrix: WeightMatrix, row: u32, lane: u32, input: u32) -> f32 {
    if paired_iq4 && projection_kind == 20u && matrix.row_bytes % 4u == 0u && matrix.width % 64u == 0u {
        return iq4_paired(matrix, row, lane, input);
    }
    if !packed_iq4 || projection_kind != 20u {
        return dot_lane(matrix, row, lane, input);
    }
    let first = row * matrix.row_bytes;
    let column = (lane % 4u) * 4u;
    var sum = 0.0;
    for (var block = lane / 4u; block < matrix.width / 32u; block += 8u) {
        let base = first + block * 18u;
        let scales = unpack2x16float(weight_word(matrix.bank, base >> 2u));
        let scale = select(scales.x, scales.y, (base & 2u) != 0u);
        let pos = base + 2u + column;
        let word = pos >> 2u;
        var packed = weight_word(matrix.bank, word);
        if (pos & 2u) != 0u {
            packed = (packed >> 16u) | (weight_word(matrix.bank, word + 1u) << 16u);
        }
        let x = input + block * 32u + column;
        let low = vec4<f32>(inputs[x], inputs[x + 1u], inputs[x + 2u], inputs[x + 3u]);
        let high = vec4<f32>(inputs[x + 16u], inputs[x + 17u], inputs[x + 18u], inputs[x + 19u]);
        sum += scale * (dot(iq4_levels(packed), low) + dot(iq4_levels(packed >> 4u), high));
    }
    return sum;
}

fn reduce_row(value: f32) -> f32 {
    var sum = value;
    sum += subgroupShuffleXor(sum, 16u);
    sum += subgroupShuffleXor(sum, 8u);
    sum += subgroupShuffleXor(sum, 4u);
    sum += subgroupShuffleXor(sum, 2u);
    sum += subgroupShuffleXor(sum, 1u);
    return sum;
}

// f32 tanh rounds to one at large magnitudes. Keep device implementations
// that use exponentials for tanh away from overflow on trained activations.
fn bounded_tanh(x: f32) -> f32 {
    if abs(x) > 10.0 { return sign(x); }
    return tanh(x);
}

@compute @workgroup_size(128)
fn gate_up_situ(@builtin(workgroup_id) group: vec3<u32>,
                @builtin(subgroup_id) subgroup: u32,
                @builtin(subgroup_size) size: u32,
                @builtin(subgroup_invocation_id) invocation: u32) {
    let route = p.routes[group.y];
    let lane = invocation % 32u;
    let row = group.x * 4u + subgroup * (size / 32u) + invocation / 32u;
    let matrix = WeightMatrix(route.bank, p.up_kind, p.emb, p.up_stride);
    let offset = route.token * p.emb;
    var g = 0.0;
    var u = 0.0;
    if row < p.hidden && paired_iq4 && projection_kind == 20u && matrix.width % 64u == 0u && matrix.row_bytes % 4u == 0u {
        let pair = iq4_gate_up(matrix, row, p.hidden, lane, offset);
        g = pair.x;
        u = pair.y;
    } else if row < p.hidden {
        g = expert_dot(matrix, row, lane, offset);
        u = expert_dot(matrix, p.hidden + row, lane, offset);
    }
    g = reduce_row(g);
    u = reduce_row(u);
    if row < p.hidden && lane == 0u {
        let gate = (p.beta * bounded_tanh(g / p.beta)) * (1.0 / (1.0 + exp(-g)));
        let up = p.linear_beta * bounded_tanh(u / p.linear_beta);
        outputs[route.slot * p.hidden + row] = gate * up;
    }
}

@compute @workgroup_size(128)
fn weighted_down(@builtin(workgroup_id) group: vec3<u32>,
                 @builtin(subgroup_id) subgroup: u32,
                 @builtin(subgroup_size) size: u32,
                 @builtin(subgroup_invocation_id) invocation: u32) {
    let route = p.routes[group.y];
    let lane = invocation % 32u;
    let row = group.x * 4u + subgroup * (size / 32u) + invocation / 32u;
    var x = 0.0;
    if row < p.emb {
        x = expert_dot(WeightMatrix(route.bank, p.down_kind, p.hidden, p.down_stride),
                     row, lane, route.slot * p.hidden);
    }
    x = reduce_row(x);
    if row < p.emb && lane == 0u {
        // Round each weighted contribution before adding it in rank order.
        outputs[route.slot * p.emb + row] = route.weight * x;
    }
}

@compute @workgroup_size(128)
fn combine_ranks(@builtin(global_invocation_id) item: vec3<u32>) {
    let column = item.x;
    let token = item.y;
    if column < p.emb && token < p.tokens {
        var sum = 0.0;
        for (var rank = 0u; rank < p.used; rank++) {
            sum += inputs[(token * p.used + rank) * p.emb + column];
        }
        outputs[token * p.emb + column] = sum;
    }
}
