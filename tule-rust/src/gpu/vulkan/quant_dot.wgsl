// GGUF row decoding shared by dense and routed Vulkan projections.
struct WeightMatrix {
    bank: u32,
    kind: u32,
    width: u32,
    row_bytes: u32,
}

fn byte_at(matrix: WeightMatrix, index: u32) -> u32 {
    return (weight_word(matrix.bank, index / 4u) >> ((index % 4u) * 8u)) & 255u;
}
fn unsigned16(matrix: WeightMatrix, index: u32) -> u32 {
    return byte_at(matrix, index) | (byte_at(matrix, index + 1u) << 8u);
}
fn unsigned32(matrix: WeightMatrix, index: u32) -> u32 {
    return unsigned16(matrix, index) | (unsigned16(matrix, index + 2u) << 16u);
}
fn half_at(matrix: WeightMatrix, index: u32) -> f32 {
    return unpack2x16float(unsigned16(matrix, index)).x;
}
fn signed8(value: u32) -> f32 {
    return f32(i32(value ^ 128u) - 128);
}
fn scale_min(matrix: WeightMatrix, index: u32, group: u32) -> vec2<u32> {
    if group < 4u {
        return vec2<u32>(byte_at(matrix, index + group) & 63u,
                         byte_at(matrix, index + group + 4u) & 63u);
    }
    return vec2<u32>((byte_at(matrix, index + group + 4u) & 15u) |
                         ((byte_at(matrix, index + group - 4u) >> 6u) << 4u),
                    (byte_at(matrix, index + group + 4u) >> 4u) |
                         ((byte_at(matrix, index + group) >> 6u) << 4u));
}
const IQ4_NL_LEVELS = array<i32, 16>(-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113);

fn decode(matrix: WeightMatrix, row: u32, col: u32) -> f32 {
    if matrix.kind == 0u { return bitcast<f32>(weight_word(matrix.bank, row * matrix.width + col)); }
    if matrix.kind == 1u {
        let index = row * matrix.width + col;
        let values = unpack2x16float(weight_word(matrix.bank, index / 2u));
        return select(values.x, values.y, (index & 1u) != 0u);
    }
    let start = row * matrix.row_bytes;
    if matrix.kind == 30u {
        return bitcast<f32>(unsigned16(matrix, start + col * 2u) << 16u);
    }
    if matrix.kind == 20u {
        let base = start + (col / 32u) * 18u;
        let packed = byte_at(matrix, base + 2u + col % 16u);
        let index = (packed >> (((col % 32u) / 16u) * 4u)) & 15u;
        return half_at(matrix, base) * f32(IQ4_NL_LEVELS[index]);
    }
    if matrix.kind == 8u {
        let base = start + (col / 32u) * 34u;
        return signed8(byte_at(matrix, base + 2u + col % 32u)) * half_at(matrix, base);
    }
    if matrix.kind == 2u || matrix.kind == 3u || matrix.kind == 6u || matrix.kind == 7u {
        let affine = matrix.kind == 3u || matrix.kind == 7u;
        let five_bits = matrix.kind == 6u || matrix.kind == 7u;
        var stride = 18u;
        if matrix.kind == 3u { stride = 20u; }
        if matrix.kind == 6u { stride = 22u; }
        if matrix.kind == 7u { stride = 24u; }
        let base = start + (col / 32u) * stride;
        let j = col % 32u;
        let high_start = select(2u, 4u, affine);
        let low_start = high_start + select(0u, 4u, five_bits);
        var q = (byte_at(matrix, base + low_start + j % 16u) >> ((j / 16u) * 4u)) & 15u;
        if five_bits { q += ((unsigned32(matrix, base + high_start) >> j) & 1u) * 16u; }
        var center = select(8, 16, five_bits);
        if affine { center = 0; }
        let value = f32(i32(q) - center) * half_at(matrix, base);
        if affine { return value + half_at(matrix, base + 2u); }
        return value;
    }
    if matrix.kind == 12u || matrix.kind == 13u {
        let base = start + (col / 256u) * select(144u, 176u, matrix.kind == 13u);
        let within = col % 256u;
        let group = within / 32u;
        let j = within % 32u;
        let sm = scale_min(matrix, base + 4u, group);
        let low_start = select(16u, 48u, matrix.kind == 13u);
        var q = (byte_at(matrix, base + low_start + (group / 2u) * 32u + j) >>
                       ((group % 2u) * 4u)) & 15u;
        if matrix.kind == 13u && (byte_at(matrix, base + 16u + j) & (1u << group)) != 0u {
            q += 16u;
        }
        // Q4_K and Q5_K block strides and rows are word aligned.
        let scales = unpack2x16float(weight_word(matrix.bank, base / 4u));
        return (scales.x * f32(sm.x)) * f32(q) - scales.y * f32(sm.y);
    }
    // Q6_K: 128 low-nibble bytes, 64 high-bit bytes, 16 signed scales, f16 d.
    let base = start + (col / 256u) * 210u;
    let within = col % 256u;
    let half = within / 128u;
    let quarter = (within % 128u) / 32u;
    let j = within % 32u;
    let low = (byte_at(matrix, base + half * 64u + j + (quarter % 2u) * 32u) >>
                    ((quarter / 2u) * 4u)) & 15u;
    let high = ((byte_at(matrix, base + 128u + half * 32u + j) >> (quarter * 2u)) & 3u) << 4u;
    let q = i32(low | high) - 32;
    let scale = signed8(byte_at(matrix, base + 192u + half * 8u + quarter * 2u + j / 16u));
    return (half_at(matrix, base + 208u) * scale) * f32(q);
}

fn dot_q45_k(matrix: WeightMatrix, row: u32, lane: u32, input: u32, five_bits: bool) -> f32 {
    let stride = select(144u, 176u, five_bits);
    let low_start = select(16u, 48u, five_bits);
    var sum = 0.0;
    for (var block = 0u; block < matrix.width / 256u; block++) {
        let base = row * matrix.row_bytes + block * stride;
        let x = input + block * 256u + lane;
        let scales = unpack2x16float(weight_word(matrix.bank, base / 4u));
        var high = 0u;
        if five_bits { high = byte_at(matrix, base + 16u + lane); }
        for (var pair = 0u; pair < 4u; pair++) {
            let group = pair * 2u;
            let low = byte_at(matrix, base + low_start + pair * 32u + lane);
            let a = scale_min(matrix, base + 4u, group);
            let b = scale_min(matrix, base + 4u, group + 1u);
            let qa = (low & 15u) | (((high >> group) & 1u) << 4u);
            let qb = (low >> 4u) | (((high >> (group + 1u)) & 1u) << 4u);
            sum += ((scales.x * f32(a.x)) * f32(qa) - scales.y * f32(a.y)) *
                inputs[x + group * 32u];
            sum += ((scales.x * f32(b.x)) * f32(qb) - scales.y * f32(b.y)) *
                inputs[x + (group + 1u) * 32u];
        }
    }
    return sum;
}

fn dot_q6_k(matrix: WeightMatrix, row: u32, lane: u32, input: u32) -> f32 {
    var sum = 0.0;
    for (var block = 0u; block < matrix.width / 256u; block++) {
        let base = row * matrix.row_bytes + block * 210u;
        let d = half_at(matrix, base + 208u);
        for (var half = 0u; half < 2u; half++) {
            let low0 = byte_at(matrix, base + half * 64u + lane);
            let low1 = byte_at(matrix, base + half * 64u + lane + 32u);
            let high = byte_at(matrix, base + 128u + half * 32u + lane);
            let index = base + 192u + half * 8u + lane / 16u;
            let x = input + block * 256u + half * 128u + lane;
            let qa = f32(i32((low0 & 15u) | ((high & 3u) << 4u)) - 32);
            let qb = f32(i32((low1 & 15u) | ((high & 12u) << 2u)) - 32);
            let qc = f32(i32((low0 >> 4u) | (high & 48u)) - 32);
            let qd = f32(i32((low1 >> 4u) | ((high & 192u) >> 2u)) - 32);
            sum += ((d * signed8(byte_at(matrix, index))) * qa) * inputs[x];
            sum += ((d * signed8(byte_at(matrix, index + 2u))) * qb) * inputs[x + 32u];
            sum += ((d * signed8(byte_at(matrix, index + 4u))) * qc) * inputs[x + 64u];
            sum += ((d * signed8(byte_at(matrix, index + 6u))) * qd) * inputs[x + 96u];
        }
    }
    return sum;
}

// Each Q8_0 block contains a half scale followed by one byte per lane.
// The 34-byte stride keeps the scale aligned to one half of its word.
fn dot_q8_0(matrix: WeightMatrix, row: u32, lane: u32, input: u32) -> f32 {
    var sum = 0.0;
    let first = row * matrix.row_bytes;
    for (var block = 0u; block < matrix.width / 32u; block++) {
        let base = first + block * 34u;
        let scales = unpack2x16float(weight_word(matrix.bank, base / 4u));
        let scale = select(scales.x, scales.y, (base & 2u) != 0u);
        let value = signed8(byte_at(matrix, base + 2u + lane)) * scale;
        sum += value * inputs[input + block * 32u + lane];
    }
    return sum;
}

override projection_kind: u32 = 0xffffffffu;

fn dot_iq4_nl(matrix: WeightMatrix, row: u32, lane: u32, input: u32) -> f32 {
    let first = row * matrix.row_bytes;
    let shift = (lane / 16u) * 4u;
    var sum = 0.0;
    for (var block = 0u; block < matrix.width / 32u; block++) {
        let base = first + block * 18u;
        let halves = unpack2x16float(weight_word(matrix.bank, base / 4u));
        let scale = select(halves.x, halves.y, (base & 2u) != 0u);
        let packed = byte_at(matrix, base + 2u + lane % 16u);
        let level = IQ4_NL_LEVELS[(packed >> shift) & 15u];
        sum += (scale * f32(level)) * inputs[input + block * 32u + lane];
    }
    return sum;
}

fn dot_lane(weight: WeightMatrix, row: u32, lane: u32, input: u32) -> f32 {
    let kind = select(weight.kind, projection_kind, projection_kind != 0xffffffffu);
    let matrix = WeightMatrix(weight.bank, kind, weight.width, weight.row_bytes);
    // Keep column order within each lane so the packed path preserves the
    // reduction used by matvec for the other GGUF encodings.
    switch matrix.kind {
        case 0u: {
            var sum = 0.0;
            let first = row * matrix.width;
            for (var k = lane; k < matrix.width; k += 32u) {
                sum += bitcast<f32>(weight_word(matrix.bank, first + k)) * inputs[input + k];
            }
            return sum;
        }
        case 8u: { return dot_q8_0(matrix, row, lane, input); }
        case 12u: { return dot_q45_k(matrix, row, lane, input, false); }
        case 13u: { return dot_q45_k(matrix, row, lane, input, true); }
        case 14u: { return dot_q6_k(matrix, row, lane, input); }
        case 20u: { return dot_iq4_nl(matrix, row, lane, input); }
        default: {
            var sum = 0.0;
            for (var k = lane; k < matrix.width; k += 32u) {
                sum += decode(matrix, row, k) * inputs[input + k];
            }
            return sum;
        }
    }
}
