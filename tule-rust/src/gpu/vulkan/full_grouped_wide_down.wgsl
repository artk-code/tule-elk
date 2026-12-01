struct WideDownSums {
    first: vec4<f32>,
    second: vec4<f32>,
}

struct WideDownInputs {
    first: vec4<u32>,
    second: vec4<u32>,
    has_second: bool,
}

fn wide_down_input(base: vec4<u32>, column: u32) -> vec4<f32> {
    let i = base + vec4<u32>(column);
    return vec4<f32>(inputs[i.x], inputs[i.y], inputs[i.z], inputs[i.w]);
}

fn accumulate_wide_down(sum: ptr<function, WideDownSums>, base: WideDownInputs, weight: f32, column: u32) {
    (*sum).first += weight * wide_down_input(base.first, column);
    if base.has_second {
        (*sum).second += weight * wide_down_input(base.second, column);
    }
}

// Match the original 32-lane down kernel's K traversal and F32 operations.
// A single decoded weight contributes to up to eight routed activations.
fn wide_q4_down(matrix: WeightMatrix, row: u32, lane: u32, base: WideDownInputs) -> WideDownSums {
    var sum = WideDownSums(vec4<f32>(0.0), vec4<f32>(0.0));
    for (var block = 0u; block < matrix.width / 256u; block++) {
        let weight = row * matrix.row_bytes + block * 144u;
        let x = block * 256u + lane;
        let scales = unpack2x16float(weight_word(matrix.bank, weight / 4u));
        for (var pair = 0u; pair < 4u; pair++) {
            let group = pair * 2u;
            let low = byte_at(matrix, weight + 16u + pair * 32u + lane);
            let a = scale_min(matrix, weight + 4u, group);
            let b = scale_min(matrix, weight + 4u, group + 1u);
            let wa = (scales.x * f32(a.x)) * f32(low & 15u) - scales.y * f32(a.y);
            let wb = (scales.x * f32(b.x)) * f32(low >> 4u) - scales.y * f32(b.y);
            accumulate_wide_down(&sum, base, wa, x + group * 32u);
            accumulate_wide_down(&sum, base, wb, x + group * 32u + 32u);
        }
    }
    return sum;
}

fn wide_q6_down(matrix: WeightMatrix, row: u32, lane: u32, base: WideDownInputs) -> WideDownSums {
    var sum = WideDownSums(vec4<f32>(0.0), vec4<f32>(0.0));
    for (var block = 0u; block < matrix.width / 256u; block++) {
        let weight = row * matrix.row_bytes + block * 210u;
        let d = half_at(matrix, weight + 208u);
        for (var half = 0u; half < 2u; half++) {
            let low0 = byte_at(matrix, weight + half * 64u + lane);
            let low1 = byte_at(matrix, weight + half * 64u + lane + 32u);
            let high = byte_at(matrix, weight + 128u + half * 32u + lane);
            let scale = weight + 192u + half * 8u + lane / 16u;
            let x = block * 256u + half * 128u + lane;
            let qa = f32(i32((low0 & 15u) | ((high & 3u) << 4u)) - 32);
            let qb = f32(i32((low1 & 15u) | ((high & 12u) << 2u)) - 32);
            let qc = f32(i32((low0 >> 4u) | (high & 48u)) - 32);
            let qd = f32(i32((low1 >> 4u) | ((high & 192u) >> 2u)) - 32);
            accumulate_wide_down(&sum, base, (d * signed8(byte_at(matrix, scale))) * qa, x);
            accumulate_wide_down(&sum, base, (d * signed8(byte_at(matrix, scale + 2u))) * qb, x + 32u);
            accumulate_wide_down(&sum, base, (d * signed8(byte_at(matrix, scale + 4u))) * qc, x + 64u);
            accumulate_wide_down(&sum, base, (d * signed8(byte_at(matrix, scale + 6u))) * qd, x + 96u);
        }
    }
    return sum;
}

fn store_wide_down(slots: vec4<u32>, row: u32, value: vec4<f32>) {
    for (var i = 0u; i < 4u; i++) {
        let slot = slots[i];
        if slot != 0xffffffffu {
            store_down(vec3<u32>(0u, slot / p.slots, slot % p.slots), row, value[i]);
        }
    }
}

@compute @workgroup_size(GROUPED_DOWN_THREADS)
fn grouped_down_wide(@builtin(workgroup_id) group: vec3<u32>,
                     @builtin(subgroup_id) wave: u32,
                     @builtin(subgroup_size) wave_size: u32,
                     @builtin(subgroup_invocation_id) invocation: u32) {
    let row = group.x * (GROUPED_DOWN_THREADS / 32u) + wave * (wave_size / 32u) + invocation / 32u;
    let lane = invocation % 32u;
    let batch = (routes[0] - 1u) / 65u;
    let wide_base = routes[0] + 5u * ((batch * p.slots + 3u) / 4u + 65u);
    let tile = wide_base + group.y * 9u;
    let expert = routes[tile];
    let bank = u32(expert != 0u);
    let expert_id = max(1u, expert) - 1u;
    let first = vec4<u32>(routes[tile + 1u], routes[tile + 2u], routes[tile + 3u], routes[tile + 4u]);
    let second = vec4<u32>(routes[tile + 5u], routes[tile + 6u], routes[tile + 7u], routes[tile + 8u]);
    let safe_first = select(vec4<u32>(first.x), first, first != vec4<u32>(0xffffffffu));
    let safe_second = select(vec4<u32>(first.x), second, second != vec4<u32>(0xffffffffu));
    let has_second = second.x != 0xffffffffu;
    let base = WideDownInputs(safe_first * p.intermediate, safe_second * p.intermediate, has_second);
    let shape = p.matrices[bank];
    let matrix = WeightMatrix(bank, shape.w, shape.x, shape.z);
    let weight_row = expert_id * shape.y + row;
    var sum: WideDownSums;
    if shape.w == 12u {
        sum = wide_q4_down(matrix, weight_row, lane, base);
    } else {
        sum = wide_q6_down(matrix, weight_row, lane, base);
    }
    let first_value = subgroup_four(sum.first);
    let second_value = subgroup_four(sum.second);
    if lane == 0u {
        store_wide_down(first, row, first_value);
        if has_second { store_wide_down(second, row, second_value); }
    }
}
