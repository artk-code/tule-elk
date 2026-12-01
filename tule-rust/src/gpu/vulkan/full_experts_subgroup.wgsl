// Assign a separate 32-lane reduction to each output row.
fn subgroup_pair(partial: vec2<f32>) -> vec2<f32> {
    var sum = partial;
    sum += subgroupShuffleXor(sum, 16u);
    sum += subgroupShuffleXor(sum, 8u);
    sum += subgroupShuffleXor(sum, 4u);
    sum += subgroupShuffleXor(sum, 2u);
    sum += subgroupShuffleXor(sum, 1u);
    return sum;
}

// Reduce four independent token slots with the same F32 order.
fn subgroup_four(partial: vec4<f32>) -> vec4<f32> {
    var sum = partial;
    sum += subgroupShuffleXor(sum, 16u);
    sum += subgroupShuffleXor(sum, 8u);
    sum += subgroupShuffleXor(sum, 4u);
    sum += subgroupShuffleXor(sum, 2u);
    sum += subgroupShuffleXor(sum, 1u);
    return sum;
}

@compute @workgroup_size(128)
fn resident_gate_subgroup(@builtin(workgroup_id) group: vec3<u32>,
                          @builtin(subgroup_id) subgroup: u32,
                          @builtin(subgroup_size) size: u32,
                          @builtin(subgroup_invocation_id) invocation: u32) {
    let lane = invocation % 32u;
    let row = group.x * 4u + subgroup * (size / 32u) + invocation / 32u;
    let value = subgroup_pair(gate_dot(group, row, lane));
    if lane == 0u { store_gate(group, row, value); }
}

@compute @workgroup_size(128)
fn resident_down_subgroup(@builtin(workgroup_id) group: vec3<u32>,
                          @builtin(subgroup_id) subgroup: u32,
                          @builtin(subgroup_size) size: u32,
                          @builtin(subgroup_invocation_id) invocation: u32) {
    let lane = invocation % 32u;
    let row = group.x * 4u + subgroup * (size / 32u) + invocation / 32u;
    let value = subgroup_pair(vec2<f32>(down_dot(group, row, lane), 0.0));
    if lane == 0u { store_down(group, row, value.x); }
}
