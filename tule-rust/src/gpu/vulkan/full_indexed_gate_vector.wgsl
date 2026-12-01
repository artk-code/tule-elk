// A Q4_K block is nine contiguous 16-byte records. The header and each
// four-word code fragment can be loaded before issuing the packed dots.
struct VectorWeights {
    words: array<vec4<u32>>,
}
@group(0) @binding(0) var<storage, read> vector_weights: binding_array<VectorWeights, 4>;

struct PlaneDots {
    gate_high: vec4<i32>,
    up_high: vec4<i32>,
    gate_middle: vec4<i32>,
    up_middle: vec4<i32>,
    gate_low: vec4<i32>,
    up_low: vec4<i32>,
}

fn header_scales(header: vec4<u32>, group: u32) -> vec2<u32> {
    let shift = 8u * (group % 4u);
    let values = vec2<u32>(header.y, header.z) >> vec2<u32>(shift);
    let packed = (header.w >> shift) & 255u;
    let upper = (((values & vec2<u32>(255u)) >> vec2<u32>(6u)) << vec2<u32>(4u))
        | vec2<u32>(packed & 15u, packed >> 4u);
    return select(values & vec2<u32>(63u), upper, group >= 4u);
}

fn add_code_pair(gate: u32, up: u32, x: u32, dots: ptr<function, PlaneDots>) {
    let high = panel[x];
    let middle = panel[x + 8u];
    let low = panel[x + 16u];
    (*dots).gate_high += dot4_slots(gate, high);
    (*dots).up_high += dot4_slots(up, high);
    (*dots).gate_middle += dot4_slots(gate, middle);
    (*dots).up_middle += dot4_slots(up, middle);
    (*dots).gate_low += dot4_slots(gate, low);
    (*dots).up_low += dot4_slots(up, low);
}

fn q4_gate_up_vector(work: WideGateWork) -> GatePair {
    let row = work.expert * 1536u + work.row;
    let group = work.k_group;
    let shift = vec4<u32>((group % 2u) * 4u);
    let mask = vec4<u32>(0x0f0f0f0fu);
    var result = GatePair(vec4<f32>(0), vec4<f32>(0));
    for (var block = 0u; block < 8u; block++) {
        let start = row * 72u + block * 9u;
        let header_g = vector_weights[work.bank].words[start];
        let header_u = vector_weights[work.bank + 2u].words[start];
        let dm_g = unpack2x16float(header_g.x);
        let dm_u = unpack2x16float(header_u.x);
        let scale_g = header_scales(header_g, group);
        let scale_u = header_scales(header_u, group);
        let x = work.panel_base + (block * 8u + group) * PANEL_STRIDE;
        let d = bitcast<vec4<f32>>(panel[x]);
        let sum = bitcast<vec4<f32>>(panel[x + 1u]);
        var dots = PlaneDots(vec4<i32>(0), vec4<i32>(0), vec4<i32>(0), vec4<i32>(0), vec4<i32>(0), vec4<i32>(0));
        for (var fragment = 0u; fragment < 2u; fragment++) {
            let code = start + 1u + (group / 2u) * 2u + fragment;
            let g = (vector_weights[work.bank].words[code] >> shift) & mask;
            let u = (vector_weights[work.bank + 2u].words[code] >> shift) & mask;
            let input = x + 2u + 4u * fragment;
            add_code_pair(g.x, u.x, input, &dots);
            add_code_pair(g.y, u.y, input + 1u, &dots);
            add_code_pair(g.z, u.z, input + 2u, &dots);
            add_code_pair(g.w, u.w, input + 3u, &dots);
        }
        result.gate += (dm_g.x * f32(scale_g.x)) * (combined_dot(dots.gate_high, dots.gate_middle, dots.gate_low) * d)
            - (dm_g.y * f32(scale_g.y)) * sum;
        result.up += (dm_u.x * f32(scale_u.x)) * (combined_dot(dots.up_high, dots.up_middle, dots.up_low) * d)
            - (dm_u.y * f32(scale_u.y)) * sum;
    }
    return result;
}

// A packed eight-slot panel costs 53,248 bytes of input reads. Each output
// channel group finishes its reduction before the next reuses the same panel.
@compute @workgroup_size(LANES)
fn indexed_gate_wide_vector(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(subgroup_id) wave: u32,
    @builtin(subgroup_size) wave_size: u32,
    @builtin(subgroup_invocation_id) invocation: u32,
) {
    let first_group = vec3<u32>(group.x * GATE_CHANNEL_GROUPS, group.y, group.z);
    var work = prepare_wide_gate(first_group, local, wave, wave_size, invocation);
    for (var channel_group = 0u; channel_group < GATE_CHANNEL_GROUPS; channel_group++) {
        finish_wide_gate(work, q4_gate_up_vector(work));
        work.row += LANES / 16u;
    }
}
