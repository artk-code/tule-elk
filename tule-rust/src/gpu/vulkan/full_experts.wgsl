// The GGUF contains a contiguous bank for each expert projection. A route
// selects a row range in that bank, so all experts can stay resident.
@group(0) @binding(4) var<storage, read> inputs: array<f32>;

fn project(bank: u32, row: u32, expert: u32, lane: u32, input: u32) -> f32 {
    let shape = p.matrices[bank];
    if row >= shape.y { return 0.0; }
    let matrix = WeightMatrix(bank, shape.w, shape.x, shape.z);
    return dot_lane(matrix, expert * shape.y + row, lane, input);
}

fn gate_dot(group: vec3<u32>, row: u32, lane: u32) -> vec2<f32> {
    let slot = group.y * p.slots + group.z;
    let bank = u32(group.z != 0u);
    let expert = picks[slot].expert;
    let first = group.y * p.embedding;
    return vec2<f32>(
        project(bank, row, expert, lane, first),
        project(bank + 2u, row, expert, lane, first),
    );
}

fn down_dot(group: vec3<u32>, row: u32, lane: u32) -> f32 {
    let slot = group.y * p.slots + group.z;
    return project(u32(group.z != 0u), row, picks[slot].expert, lane, slot * p.intermediate);
}

var<workgroup> sums: array<vec2<f32>, 128>;

fn reduce_pair(local: vec3<u32>, partial: vec2<f32>) -> vec2<f32> {
    let index = local.y * 32u + local.x;
    sums[index] = partial;
    workgroupBarrier();
    for (var stride = 16u; stride > 0u; stride /= 2u) {
        if local.x < stride { sums[index] += sums[index + stride]; }
        workgroupBarrier();
    }
    return sums[index];
}

@compute @workgroup_size(32, 4)
fn resident_gate(@builtin(workgroup_id) group: vec3<u32>,
                 @builtin(local_invocation_id) local: vec3<u32>) {
    let row = group.x * 4u + local.y;
    let value = reduce_pair(local, gate_dot(group, row, local.x));
    if local.x == 0u { store_gate(group, row, value); }
}

@compute @workgroup_size(32, 4)
fn resident_down(@builtin(workgroup_id) group: vec3<u32>,
                 @builtin(local_invocation_id) local: vec3<u32>) {
    let row = group.x * 4u + local.y;
    let value = reduce_pair(local, vec2<f32>(down_dot(group, row, local.x), 0.0));
    if local.x == 0u { store_down(group, row, value.x); }
}
