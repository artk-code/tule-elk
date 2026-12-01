fn reduce_matvec_row(value: f32) -> f32 {
    var sum = value;
    sum += subgroupShuffleXor(sum, 16u);
    sum += subgroupShuffleXor(sum, 8u);
    sum += subgroupShuffleXor(sum, 4u);
    sum += subgroupShuffleXor(sum, 2u);
    sum += subgroupShuffleXor(sum, 1u);
    return sum;
}

@compute @workgroup_size(128)
fn matvec_subgroup(@builtin(workgroup_id) group: vec3<u32>,
                   @builtin(subgroup_id) subgroup: u32,
                   @builtin(subgroup_size) size: u32,
                   @builtin(subgroup_invocation_id) invocation: u32) {
    // Wave32 and wave64 use one and two independent 32-lane rows respectively.
    let lane = invocation % 32u;
    let local_row = group.x * 4u + subgroup * (size / 32u) + invocation / 32u;
    let row = group.z * p.rows_per_head + local_row;
    let token = group.y;
    var sum = 0.0;
    if local_row < p.rows_per_head {
        sum = dot_lane(matrix_view(), row, lane, token * p.input_stride + group.z * p.input_head_stride);
    }
    sum = reduce_matvec_row(sum);
    if local_row < p.rows_per_head && lane == 0u {
        outputs[token * p.height + row] = sum;
    }
}

// Small router matrices have too few four-row workgroups to fill the device.
// A workgroup per row exposes more independent work with the same dot order.
@compute @workgroup_size(32)
fn matvec_router(@builtin(workgroup_id) group: vec3<u32>,
                 @builtin(local_invocation_index) lane: u32) {
    let row = group.z * p.rows_per_head + group.x;
    let input = group.y * p.input_stride + group.z * p.input_head_stride;
    let sum = reduce_matvec_row(dot_lane(matrix_view(), row, lane, input));
    if lane == 0u { outputs[group.y * p.height + row] = sum; }
}
