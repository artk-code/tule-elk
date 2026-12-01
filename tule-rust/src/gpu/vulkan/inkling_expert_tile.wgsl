// One indexed IQ4_NL weight panel serves eight tokens routed to the same expert.
// The 33-float pitch avoids shared-memory bank conflicts when transposing K.
var<workgroup> tile_gate: array<f32, 32u * 33u>;
var<workgroup> tile_up: array<f32, 32u * 33u>;
var<workgroup> tile_inputs: array<f32, 8u * 32u>;

fn iq4_nl_column(bank: u32, row: u32, stride: u32, block: u32, column: u32) -> f32 {
    let base = row * stride + block * 18u;
    let scales = unpack2x16float(weight_word(bank, base / 4u));
    let scale = select(scales.x, scales.y, (base & 2u) != 0u);
    let qbyte = base + 2u + column % 16u;
    let packed = weight_word(bank, qbyte / 4u);
    let shift = (qbyte % 4u) * 8u + (column / 16u) * 4u;
    return scale * f32(IQ4_NL_LEVELS[(packed >> shift) & 15u]);
}

fn indexed_tile(group: vec3<u32>, local: vec3<u32>, joined: bool) {
    let k_width = select(p.hidden, p.emb, joined);
    let height = select(p.emb, p.hidden, joined);
    let stride = select(p.down_stride, p.up_stride, joined);
    let bank = p.routes[group.y * 8u].bank;
    let first_output = group.x * 32u;
    let output_row = first_output + local.x;
    let route_a = p.routes[group.y * 8u + local.y];
    let route_b = p.routes[group.y * 8u + local.y + 4u];
    var acc = vec2(0.0);
    var acc_up = vec2(0.0);
    for (var block = 0u; block < k_width / 32u; block++) {
        for (var ry = local.y; ry < 32u; ry += 4u) {
            let row = first_output + ry;
            var w = 0.0;
            var u = 0.0;
            if row < height {
                w = iq4_nl_column(bank, row, stride, block, local.x);
                if joined { u = iq4_nl_column(bank, height + row, stride, block, local.x); }
            }
            let at = local.x * 33u + ry;
            tile_gate[at] = w;
            if joined { tile_up[at] = u; }
        }
        let k = block * 32u + local.x;
        var a = 0.0;
        var b = 0.0;
        if route_a.token != 0xffffffffu {
            a = inputs[select(route_a.slot, route_a.token, joined) * k_width + k];
        }
        if route_b.token != 0xffffffffu {
            b = inputs[select(route_b.slot, route_b.token, joined) * k_width + k];
        }
        tile_inputs[local.y * 32u + local.x] = a;
        tile_inputs[(local.y + 4u) * 32u + local.x] = b;
        workgroupBarrier();
        for (var col = 0u; col < 32u; col++) {
            let x = vec2(tile_inputs[local.y * 32u + col], tile_inputs[(local.y + 4u) * 32u + col]);
            let wi = col * 33u + local.x;
            acc += x * tile_gate[wi];
            if joined { acc_up += x * tile_up[wi]; }
        }
        workgroupBarrier();
    }
    if output_row < height {
        let routes = array<Route, 2>(route_a, route_b);
        for (var i = 0u; i < 2u; i++) {
            let r = routes[i];
            if r.token != 0xffffffffu {
                var value = acc[i];
                if joined {
                    let gate = (p.beta * bounded_tanh(value / p.beta)) * (1.0 / (1.0 + exp(-value)));
                    value = gate * (p.linear_beta * bounded_tanh(acc_up[i] / p.linear_beta));
                } else { value *= r.weight; }
                outputs[r.slot * height + output_row] = value;
            }
        }
    }
}

@compute @workgroup_size(32, 4)
fn gate_up_tile(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    indexed_tile(group, local, true);
}

@compute @workgroup_size(32, 4)
fn down_tile(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
    indexed_tile(group, local, false);
}
