@group(0) @binding(1) var<storage, read> packed_input: array<u32>;

const ROW_LANES: u32 = 16u;
const THREADS: u32 = 128u;
const GROUPS_PER_BLOCK: u32 = 8u;
const WORDS_PER_GROUP: u32 = 26u;
const COLUMNS_PER_LANE: u32 = 64u / ROW_LANES;

fn q4_row_dot(row: u32, lane: u32) -> f32 {
    let group = lane % GROUPS_PER_BLOCK;
    let first = (lane / GROUPS_PER_BLOCK) * COLUMNS_PER_LANE;
    let matrix = matrix_view();
    var result = 0.0;
    for (var block = 0u; block < p.width / 256u; block++) {
        let source = (block * GROUPS_PER_BLOCK + group) * WORDS_PER_GROUP;
        let weight = row * p.row_bytes + block * 144u;
        let dm = unpack2x16float(weights[weight / 4u]);
        let sm = vec2<f32>(scale_min(matrix, weight + 4u, group));
        var dots = vec3<i32>(0);
        for (var i = 0u; i < COLUMNS_PER_LANE; i++) {
            let col = first + i;
            let w = q4_word(0u, weight, group, col);
            let pos = source + 2u + col;
            dots.x += dot4I8Packed(w, packed_input[pos]);
            dots.y += dot4I8Packed(w, packed_input[pos + 8u]);
            dots.z += dot4I8Packed(w, packed_input[pos + 16u]);
        }
        let value = f32(dots.x) * 65536.0 + f32(dots.y * 256 + dots.z);
        let activation_scale = bitcast<f32>(packed_input[source]);
        let correction = select(0.0, dm.y * sm.y * bitcast<f32>(packed_input[source + 1u]), first == 0u);
        result += (dm.x * sm.x) * (value * activation_scale) - correction;
    }
    return result;
}

@compute @workgroup_size(128)
fn q4_decode(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(subgroup_id) wave: u32,
    @builtin(subgroup_size) size: u32,
    @builtin(subgroup_invocation_id) invocation: u32,
) {
    let lane = invocation % ROW_LANES;
    let row = group.x * (THREADS / ROW_LANES) + wave * (size / ROW_LANES) + invocation / ROW_LANES;
    var sum = 0.0;
    if row < p.height { sum = q4_row_dot(row, lane); }
    for (var stride = ROW_LANES / 2u; stride > 0u; stride /= 2u) {
        sum += subgroupShuffleXor(sum, stride);
    }
    if lane == 0u && row < p.height { outputs[row] = sum; }
}
