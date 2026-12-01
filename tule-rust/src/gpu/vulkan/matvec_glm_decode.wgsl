// The 5120-column GLM output projection has 20 Q4_K blocks per row.
// Each packed pair contributes two 32-lane groups in the original dot order.
fn glm_q4_pair(sum: f32, scales: vec2<f32>, scale_bytes: u32, min_bytes: u32,
               quants: u32, input: u32) -> f32 {
    let low = (scales.x * f32(scale_bytes & 63u)) * f32(quants & 15u)
        - scales.y * f32(min_bytes & 63u);
    let high = (scales.x * f32((scale_bytes >> 8u) & 63u)) * f32((quants >> 4u) & 15u)
        - scales.y * f32((min_bytes >> 8u) & 63u);
    return (sum + low * inputs[input]) + high * inputs[input + 32u];
}

override q4_blocks: u32 = 20u;

@compute @workgroup_size(64)
fn matvec_glm_q4_output(@builtin(workgroup_id) group: vec3<u32>,
                        @builtin(subgroup_id) subgroup: u32,
                        @builtin(subgroup_size) size: u32,
                        @builtin(subgroup_invocation_id) invocation: u32) {
    let lane = invocation % 32u;
    let row = group.x * 2u + subgroup * (size / 32u) + invocation / 32u;
    let shift = (lane % 4u) * 8u;
    var sum = 0.0;
    for (var block = 0u; block < q4_blocks; block++) {
        let base = row * (q4_blocks * 36u) + block * 36u;
        let header = vec4<u32>(weights[base], weights[base + 1u], weights[base + 2u], weights[base + 3u]);
        let scales = unpack2x16float(header.x);
        let scale_low = header.y & 0x3f3f3f3fu;
        let min_low = header.z & 0x3f3f3f3fu;
        let scale_high = (header.w & 0x0f0f0f0fu) | ((header.y >> 2u) & 0x30303030u);
        let min_high = ((header.w >> 4u) & 0x0f0f0f0fu) | ((header.z >> 2u) & 0x30303030u);
        let input = group.y * p.input_stride + block * 256u + lane;
        let word = base + 4u + lane / 4u;
        sum = glm_q4_pair(sum, scales, scale_low, min_low, weights[word] >> shift, input);
        sum = glm_q4_pair(sum, scales, scale_low >> 16u, min_low >> 16u,
                          weights[word + 8u] >> shift, input + 64u);
        sum = glm_q4_pair(sum, scales, scale_high, min_high, weights[word + 16u] >> shift, input + 128u);
        sum = glm_q4_pair(sum, scales, scale_high >> 16u, min_high >> 16u,
                          weights[word + 24u] >> shift, input + 192u);
    }
    sum = reduce_matvec_row(sum);
    if lane == 0u { outputs[group.y * p.height + row] = sum; }
}

override glm_q8_threads: u32 = 64u;

@compute @workgroup_size(glm_q8_threads)
fn matvec_glm_q8_shuffle(@builtin(workgroup_id) group: vec3<u32>,
                         @builtin(subgroup_id) subgroup: u32,
                         @builtin(subgroup_size) size: u32,
                         @builtin(subgroup_invocation_id) invocation: u32) {
    let lane = invocation % 32u;
    let wave_base = invocation - lane;
    let local_row = group.x * (glm_q8_threads / 32u) + subgroup * (size / 32u) + invocation / 32u;
    let row = group.z * p.rows_per_head + local_row;
    let row_start = row * p.row_bytes / 4u;
    let input = (group.y * p.input_stride + group.z * p.input_head_stride) / 4u;
    let team = lane / 8u;
    let col = lane % 8u;
    let odd = (team & 1u) != 0u;
    let header_word = team * 17u / 2u;
    let quant_word = header_word + select(0u, 1u, odd) + col;
    let tiles = p.width / 128u;
    var sum = 0.0;
    for (var tile = 0u; tile < tiles; tile++) {
        // Four Q8_0 blocks occupy 34 words. Load them contiguously, then
        // give each eight-lane team its scale and four signed bytes per lane.
        let base = row_start + tile * 34u;
        let word = weights[base + lane];
        let tail = weights[base + 32u + (lane & 1u)];
        let scale = unpack2x16float(subgroupShuffle(word, wave_base + header_word));
        let current = subgroupShuffle(word, wave_base + (quant_word & 31u));
        let next = subgroupShuffle(word, wave_base + ((quant_word + 1u) & 31u));
        let even_quants = (current >> 16u) | (next << 16u);
        let quants = select(even_quants, select(current, tail, quant_word >= 32u), odd);
        let values = input_vectors[input + tile * 32u + lane];
        sum += dot(vec4<f32>(unpack4xI8(quants)), values) * select(scale.x, scale.y, odd);
    }
    // The 192-column key projection ends with two blocks. Read only the
    // active teams' blocks so the last row never addresses a missing word.
    let block = tiles * 4u + team;
    if block < p.width / 32u {
        let base = row_start + block * 17u / 2u;
        let scale = unpack2x16float(weights[base]);
        let word = base + select(0u, 1u, odd) + col;
        var quants = weights[word];
        if !odd { quants = (quants >> 16u) | (weights[word + 1u] << 16u); }
        let values = input_vectors[input + block * 8u + col];
        sum += dot(vec4<f32>(unpack4xI8(quants)), values) * select(scale.x, scale.y, odd);
    }
    sum = reduce_matvec_row(sum);
    if lane == 0u { outputs[group.y * p.height + row] = sum; }
}
