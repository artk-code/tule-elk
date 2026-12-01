// Four routed tokens share each decoded Q8_0 weight. Each token keeps the
// original 32-lane accumulation order and FP32 reduction.
fn q8_weight(bank: u32, row: u32, stride: u32, block: u32, lane: u32) -> f32 {
    let base = row * stride + block * 34u;
    let scales = unpack2x16float(weight_word(bank, base / 4u));
    let scale = select(scales.x, scales.y, (base & 2u) != 0u);
    let at = base + 2u + lane;
    let byte = (weight_word(bank, at / 4u) >> ((at % 4u) * 8u)) & 255u;
    return signed8(byte) * scale;
}

fn q8_batch(group: vec3<u32>, subgroup: u32, size: u32, invocation: u32, joined: bool) {
    let lane = invocation % 32u;
    let row = group.x * 4u + subgroup * (size / 32u) + invocation / 32u;
    let width = select(p.hidden, p.emb, joined);
    let height = select(p.emb, p.hidden, joined);
    let stride = select(p.down_stride, p.up_stride, joined);
    var offsets: array<u32, 4>;
    let first = group.y * 4u;
    let bank = p.routes[first].bank;
    for (var i = 0u; i < 4u; i++) {
        let route = p.routes[first + i];
        offsets[i] = select(0u, select(route.slot, route.token, joined) * width,
                            route.token != 0xffffffffu);
    }
    var g = vec4<f32>(0);
    var u = vec4<f32>(0);
    if row < height {
        for (var block = 0u; block < width / 32u; block++) {
            let col = 32u * block + lane;
            let x = vec4<f32>(inputs[offsets[0] + col], inputs[offsets[1] + col],
                              inputs[offsets[2] + col], inputs[offsets[3] + col]);
            g += q8_weight(bank, row, stride, block, lane) * x;
            if joined { u += q8_weight(bank, height + row, stride, block, lane) * x; }
        }
    }
    for (var bit = 16u; bit > 0u; bit >>= 1u) {
        g += subgroupShuffleXor(g, bit);
        if joined { u += subgroupShuffleXor(u, bit); }
    }
    if row < height && lane == 0u {
        for (var i = 0u; i < 4u; i++) {
            let route = p.routes[first + i];
            if route.token != 0xffffffffu {
                var v = g[i];
                if joined {
                    let gate = (p.beta * bounded_tanh(v / p.beta)) * (1.0 / (1.0 + exp(-v)));
                    v = gate * (p.linear_beta * bounded_tanh(u[i] / p.linear_beta));
                } else { v *= route.weight; }
                outputs[route.slot * height + row] = v;
            }
        }
    }
}

@compute @workgroup_size(128)
fn gate_up_tile(@builtin(workgroup_id) group: vec3<u32>, @builtin(subgroup_id) subgroup: u32,
                @builtin(subgroup_size) size: u32, @builtin(subgroup_invocation_id) invocation: u32) {
    q8_batch(group, subgroup, size, invocation, true);
}
@compute @workgroup_size(128)
fn down_tile(@builtin(workgroup_id) group: vec3<u32>, @builtin(subgroup_id) subgroup: u32,
             @builtin(subgroup_size) size: u32, @builtin(subgroup_invocation_id) invocation: u32) {
    q8_batch(group, subgroup, size, invocation, false);
}
