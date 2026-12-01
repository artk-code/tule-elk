override GROUPED_DOWN_THREADS: u32 = 128u;
override GROUPED_DOWN_MIXED: bool = false;

// Share each Q6_K weight across four rows, with independent F32 accumulation
// in the same order as the scalar kernel.
fn grouped_q6_dot(matrix: WeightMatrix, row: u32, lane: u32, input: vec4<u32>) -> vec4<f32> {
    var sum = vec4<f32>(0.0);
    for (var block = 0u; block < matrix.width / 256u; block++) {
        let base = row * matrix.row_bytes + block * 210u;
        let d = half_at(matrix, base + 208u);
        for (var half = 0u; half < 2u; half++) {
            let low0 = byte_at(matrix, base + half * 64u + lane);
            let low1 = byte_at(matrix, base + half * 64u + lane + 32u);
            let high = byte_at(matrix, base + 128u + half * 32u + lane);
            let index = base + 192u + half * 8u + lane / 16u;
            let x = input + vec4<u32>(block * 256u + half * 128u + lane);
            let qa = f32(i32((low0 & 15u) | ((high & 3u) << 4u)) - 32);
            let qb = f32(i32((low1 & 15u) | ((high & 12u) << 2u)) - 32);
            let qc = f32(i32((low0 >> 4u) | (high & 48u)) - 32);
            let qd = f32(i32((low1 >> 4u) | ((high & 192u) >> 2u)) - 32);
            sum += ((d * signed8(byte_at(matrix, index))) * qa) *
                vec4<f32>(inputs[x.x], inputs[x.y], inputs[x.z], inputs[x.w]);
            sum += ((d * signed8(byte_at(matrix, index + 2u))) * qb) *
                vec4<f32>(inputs[x.x + 32u], inputs[x.y + 32u], inputs[x.z + 32u], inputs[x.w + 32u]);
            sum += ((d * signed8(byte_at(matrix, index + 4u))) * qc) *
                vec4<f32>(inputs[x.x + 64u], inputs[x.y + 64u], inputs[x.z + 64u], inputs[x.w + 64u]);
            sum += ((d * signed8(byte_at(matrix, index + 6u))) * qd) *
                vec4<f32>(inputs[x.x + 96u], inputs[x.y + 96u], inputs[x.z + 96u], inputs[x.w + 96u]);
        }
    }
    return sum;
}

@compute @workgroup_size(GROUPED_DOWN_THREADS)
fn grouped_down_q6(@builtin(workgroup_id) group: vec3<u32>,
                   @builtin(subgroup_id) wave: u32,
                   @builtin(subgroup_size) wave_size: u32,
                   @builtin(subgroup_invocation_id) invocation: u32) {
    let row = group.x * (GROUPED_DOWN_THREADS / 32u) + wave * (wave_size / 32u) + invocation / 32u;
    let lane = invocation % 32u;
    let tile = routes[0] + group.y * 5u;
    let expert = routes[tile];
    let bank = u32(expert != 0u);
    let expert_id = max(1u, expert) - 1u;
    let slots = vec4<u32>(routes[tile + 1u], routes[tile + 2u], routes[tile + 3u], routes[tile + 4u]);
    let valid = slots != vec4<u32>(0xffffffffu);
    let input = select(vec4<u32>(slots.x), slots, valid) * p.intermediate;
    let shape = p.matrices[bank];
    var partial = vec4<f32>(0.0);
    if row < shape.y {
        let matrix = WeightMatrix(bank, shape.w, shape.x, shape.z);
        let weight_row = expert_id * shape.y + row;
        if GROUPED_DOWN_MIXED && shape.w == 12u {
            partial = grouped_q4_dot(matrix, weight_row, lane, input);
        } else {
            partial = grouped_q6_dot(matrix, weight_row, lane, input);
        }
    }
    let value = subgroup_four(partial);
    if lane == 0u {
        for (var i = 0u; i < 4u; i++) {
            if valid[i] {
                let slot = slots[i];
                store_down(vec3<u32>(0u, slot / p.slots, slot % p.slots), row, value[i]);
            }
        }
    }
}
