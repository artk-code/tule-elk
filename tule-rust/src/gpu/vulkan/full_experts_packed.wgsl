// Gate and up share the activation vectors. Weights stay in GGUF and inputs in F32.
@group(0) @binding(4) var<storage, read> inputs4: array<vec4<f32>>;

fn q4_gate(group: vec3<u32>, row: u32, lane: u32) -> vec2<f32> {
    let bank = u32(group.z != 0u);
    let gate = p.matrices[bank];
    if row >= gate.y { return vec2<f32>(0.0); }
    let up = p.matrices[bank + 2u];
    let expert = picks[group.y * p.slots + group.z].expert;
    let gate_row = (expert * gate.y + row) * (gate.z / 4u);
    let up_row = (expert * up.y + row) * (up.z / 4u);
    var result = vec2<f32>(0.0);
    for (var i = 0u; i < gate.x / 256u; i++) {
        let x = q4_inputs(group.y * p.embedding, i, lane);
        let sums = q4_sums(x);
        result += vec2<f32>(
            q4_partial(bank, gate_row + i * 36u, lane, x, sums),
            q4_partial(bank + 2u, up_row + i * 36u, lane, x, sums),
        );
    }
    return result;
}

fn q4_down(group: vec3<u32>, row: u32, lane: u32) -> f32 {
    let bank = u32(group.z != 0u);
    let shape = p.matrices[bank];
    if row >= shape.y { return 0.0; }
    let slot = group.y * p.slots + group.z;
    let expert = picks[slot].expert;
    let first = (expert * shape.y + row) * (shape.z / 4u);
    return q4_packed_dot(bank, first, shape.x / 256u, slot * p.intermediate, lane);
}

@compute @workgroup_size(packed_workgroup_size)
fn packed_gate(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(subgroup_id) subgroup: u32,
               @builtin(subgroup_size) size: u32,
               @builtin(subgroup_invocation_id) invocation: u32) {
    let lane = invocation % 16u;
    let row = packed_row(group, subgroup, size, invocation);
    let value = reduce_packed(q4_gate(group, row, lane));
    if lane == 0u { store_gate(group, row, value); }
}

@compute @workgroup_size(packed_workgroup_size)
fn packed_down_q4(@builtin(workgroup_id) group: vec3<u32>,
                  @builtin(subgroup_id) subgroup: u32,
                  @builtin(subgroup_size) size: u32,
                  @builtin(subgroup_invocation_id) invocation: u32) {
    let lane = invocation % 16u;
    let row = packed_row(group, subgroup, size, invocation);
    let value = reduce_packed(vec2<f32>(q4_down(group, row, lane), 0.0));
    if lane == 0u { store_down(group, row, value.x); }
}
