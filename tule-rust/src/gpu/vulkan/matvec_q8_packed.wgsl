@group(0) @binding(1) var<storage, read> q8_inputs: array<vec4<f32>>;
override q8_workgroup_size: u32 = 128u;

fn dot_q8_packed(row: u32, lane: u32, input: u32) -> f32 {
    // Each eight-lane team reads four adjacent quants and activations per
    // lane. Four teams in a row operate on different quantization blocks.
    let column = lane % 8u;
    let first = row * p.row_bytes;
    var sum = 0.0;
    for (var block = lane / 8u; block < p.width / 32u; block += 4u) {
        let base = first + block * 34u;
        let halves = unpack2x16float(weights[base / 4u]);
        let scale = select(halves.x, halves.y, (base & 2u) != 0u);
        let start = base + 2u + column * 4u;
        let word = start / 4u;
        var encoded = weights[word];
        if (start & 2u) != 0u {
            encoded = (encoded >> 16u) | (weights[word + 1u] << 16u);
        }
        let quants = vec4<f32>(unpack4xI8(encoded));
        let values = q8_inputs[input / 4u + block * 8u + column];
        sum += dot(quants, values) * scale;
    }
    return sum;
}

@compute @workgroup_size(q8_workgroup_size)
fn matvec_q8_packed(@builtin(workgroup_id) group: vec3<u32>,
                    @builtin(subgroup_id) subgroup: u32,
                    @builtin(subgroup_size) size: u32,
                    @builtin(subgroup_invocation_id) invocation: u32) {
    let lane = invocation % 32u;
    let local_row = group.x * (q8_workgroup_size / 32u) + subgroup * (size / 32u) + invocation / 32u;
    let row = group.z * p.rows_per_head + local_row;
    let input = group.y * p.input_stride + group.z * p.input_head_stride;
    var sum = 0.0;
    if local_row < p.rows_per_head { sum = dot_q8_packed(row, lane, input); }
    sum = reduce_matvec_row(sum);
    if local_row < p.rows_per_head && lane == 0u {
        outputs[group.y * p.height + row] = sum;
    }
}
