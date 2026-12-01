// One 128-lane workgroup projects each router row. Adjacent columns
// share a vec4 load so a lane can accumulate four values at once.
@group(0) @binding(0) var<storage, read> router_weights4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> router_inputs4: array<vec4<f32>>;
var<workgroup> router_partials: array<f32, 4>;

fn router_vec4_dot(row: u32, input: u32, lane: u32) -> f32 {
    let chunks = p.width / 4u;
    let row_base = row * chunks;
    var partial = vec4<f32>(0.0);
    for (var i = lane; i < chunks; i += 128u) {
        partial = fma(router_weights4[row_base + i], router_inputs4[input / 4u + i], partial);
    }
    return dot(partial, vec4<f32>(1.0));
}

@compute @workgroup_size(128)
fn matvec_router_vector(@builtin(workgroup_id) group: vec3<u32>,
                         @builtin(local_invocation_index) lane: u32,
                         @builtin(subgroup_id) subgroup: u32,
                         @builtin(subgroup_invocation_id) subgroup_lane: u32,
                         @builtin(subgroup_size) size: u32) {
    let row = group.z * p.rows_per_head + group.x;
    let input = group.y * p.input_stride + group.z * p.input_head_stride;
    let sum = subgroupAdd(router_vec4_dot(row, input, lane));
    if subgroup_lane == 0u { router_partials[subgroup] = sum; }
    workgroupBarrier();
    if lane == 0u {
        var total = 0.0;
        for (var i = 0u; i < 128u / size; i++) { total += router_partials[i]; }
        outputs[group.y * p.height + row] = total;
    }
}
