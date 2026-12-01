@group(0) @binding(8) var<storage, read> routes: array<u32>;

fn grouped_q4_dot(matrix: WeightMatrix, row: u32, lane: u32, input: vec4<u32>) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    for (var block = 0u; block < matrix.width / 256u; block++) {
        let base = row * matrix.row_bytes + block * 144u;
        let x = input + vec4<u32>(block * 256u + lane);
        let scales = unpack2x16float(weight_word(matrix.bank, base / 4u));
        for (var pair = 0u; pair < 4u; pair++) {
            let group = pair * 2u;
            let low = byte_at(matrix, base + 16u + pair * 32u + lane);
            let a = scale_min(matrix, base + 4u, group);
            let b = scale_min(matrix, base + 4u, group + 1u);
            let wa = (scales.x * f32(a.x)) * f32(low & 15u) - scales.y * f32(a.y);
            let wb = (scales.x * f32(b.x)) * f32(low >> 4u) - scales.y * f32(b.y);
            let i = x + vec4<u32>(group * 32u);
            let j = i + vec4<u32>(32u);
            // Preserve each lane's scalar K accumulation order.
            sum += wa * vec4<f32>(inputs[i.x], inputs[i.y], inputs[i.z], inputs[i.w]);
            sum += wb * vec4<f32>(inputs[j.x], inputs[j.y], inputs[j.z], inputs[j.w]);
        }
    }
    return sum;
}

@compute @workgroup_size(128)
fn grouped_gate(@builtin(workgroup_id) group: vec3<u32>,
                @builtin(subgroup_id) wave: u32,
                @builtin(subgroup_size) wave_size: u32,
                @builtin(subgroup_invocation_id) invocation: u32) {
    let row = group.x * 4u + wave * (wave_size / 32u) + invocation / 32u;
    let lane = invocation % 32u;
    let tile = routes[0] + group.y * 5u;
    let expert = routes[tile];
    let bank = u32(expert != 0u);
    let expert_id = max(1u, expert) - 1u;
    let slots = vec4<u32>(routes[tile + 1u], routes[tile + 2u], routes[tile + 3u], routes[tile + 4u]);
    let valid = slots != vec4<u32>(0xffffffffu);
    let input = (select(vec4<u32>(slots.x), slots, valid) / vec4<u32>(p.slots)) * p.embedding;
    let gate = p.matrices[bank];
    let up = p.matrices[bank + 2u];
    let g = subgroup_four(grouped_q4_dot(WeightMatrix(bank, gate.w, gate.x, gate.z),
        expert_id * gate.y + row, lane, input));
    let u = subgroup_four(grouped_q4_dot(WeightMatrix(bank + 2u, up.w, up.x, up.z),
        expert_id * up.y + row, lane, input));
    if lane == 0u {
        for (var i = 0u; i < 4u; i++) {
            if valid[i] {
                let slot = slots[i];
                store_gate(vec3<u32>(0u, slot / p.slots, slot % p.slots), row, vec2<f32>(g[i], u[i]));
            }
        }
    }
}
