// Sixteen lanes cover one native GGUF block. A lane owns four adjacent
// columns in four groups and reads two packed 32-bit quant words.
override packed_workgroup_size: u32 = 128u;

struct Inputs4 {
    a: vec4<f32>,
    b: vec4<f32>,
    c: vec4<f32>,
    d: vec4<f32>,
}

fn reduce_packed(partial: vec2<f32>) -> vec2<f32> {
    var sum = partial;
    sum += subgroupShuffleXor(sum, 8u);
    sum += subgroupShuffleXor(sum, 4u);
    sum += subgroupShuffleXor(sum, 2u);
    sum += subgroupShuffleXor(sum, 1u);
    return sum;
}

fn q4_inputs(offset: u32, block: u32, lane: u32) -> Inputs4 {
    let x = offset / 4u + block * 64u + (lane / 8u) * 16u + lane % 8u;
    return Inputs4(inputs4[x], inputs4[x + 8u], inputs4[x + 32u], inputs4[x + 40u]);
}

fn sum4(x: vec4<f32>) -> f32 {
    return (x.x + x.y) + (x.z + x.w);
}

fn q4_partial(bank: u32, base: u32, lane: u32, x: Inputs4, xs: vec4<f32>) -> f32 {
    let half = lane / 8u;
    let shift = half * 16u;
    let low = ((weight_word(bank, base + 1u) >> shift) & 0xffffu) |
              (((weight_word(bank, base + 2u) >> shift) & 0xffffu) << 16u);
    let mixed = weight_word(bank, base + 3u) >> shift;
    let high = ((low >> 2u) & 0x30303030u) | (mixed & 0x0f0fu) |
               (((mixed >> 4u) & 0x0f0fu) << 16u);
    let scale0 = vec4<f32>(unpack4xU8(low & 0x3f3f3f3fu));
    let scale1 = vec4<f32>(unpack4xU8(high));
    let word = base + 4u + lane;
    let q0 = weight_word(bank, word);
    let q1 = weight_word(bank, word + 16u);
    let a = dot(vec4<f32>(unpack4xU8(q0 & 0x0f0f0f0fu)), x.a);
    let b = dot(vec4<f32>(unpack4xU8((q0 >> 4u) & 0x0f0f0f0fu)), x.b);
    let c = dot(vec4<f32>(unpack4xU8(q1 & 0x0f0f0f0fu)), x.c);
    let d = dot(vec4<f32>(unpack4xU8((q1 >> 4u) & 0x0f0f0f0fu)), x.d);
    let decoded = fma(a, scale0.x, fma(b, scale0.y, fma(c, scale1.x, d * scale1.y)));
    let offset = fma(xs.x, scale0.z, fma(xs.y, scale0.w, fma(xs.z, scale1.z, xs.w * scale1.w)));
    let dm = unpack2x16float(weight_word(bank, base));
    return fma(dm.x, decoded, -dm.y * offset);
}

fn q4_sums(x: Inputs4) -> vec4<f32> {
    return vec4<f32>(sum4(x.a), sum4(x.b), sum4(x.c), sum4(x.d));
}

fn q4_packed_dot(bank: u32, first: u32, blocks: u32, input: u32, lane: u32) -> f32 {
    var result = 0.0;
    for (var i = 0u; i < blocks; i++) {
        let x = q4_inputs(input, i, lane);
        result += q4_partial(bank, first + i * 36u, lane, x, q4_sums(x));
    }
    return result;
}

fn packed_row(group: vec3<u32>, subgroup: u32, size: u32, invocation: u32) -> u32 {
    return group.x * (packed_workgroup_size / 16u) +
        subgroup * (size / 16u) + invocation / 16u;
}
