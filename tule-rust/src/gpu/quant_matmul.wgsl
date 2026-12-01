// Native encoded GGUF weights. No requantization or floating-point weight copy.
// Each 16 x 8 output tile shares decoded weights across eight prompt tokens.
struct Parameters {
    width: u32,
    height: u32,
    batch: u32,
    kind: u32,
    row_bytes: u32,
    rows_per_head: u32,
    input_stride: u32,
    input_head_stride: u32,
}
@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> inputs: array<f32>;
@group(0) @binding(1) var<storage, read> input_vectors: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> outputs: array<f32>;
@group(0) @binding(3) var<uniform> p: Parameters;
@group(0) @binding(4) var<storage, read> token_ids: array<u32>;

fn weight_word(_bank: u32, index: u32) -> u32 {
    return weights[index];
}

fn matrix_view() -> WeightMatrix {
    return WeightMatrix(0u, p.kind, p.width, p.row_bytes);
}

@compute @workgroup_size(128)
fn embedding_rows(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < p.width && id.y < p.batch {
        outputs[id.y * p.width + id.x] = decode(matrix_view(), token_ids[id.y], id.x);
    }
}

var<workgroup> tile_weights: array<f32, 512>;
var<workgroup> tile_inputs: array<f32, 256>;

@compute @workgroup_size(16, 8, 1)
fn matmul(@builtin(local_invocation_id) local: vec3<u32>,
          @builtin(workgroup_id) group: vec3<u32>) {
    let lane = local.y * 16u + local.x;
    let head_row = group.z * p.rows_per_head;
    let local_row = group.x * 16u + local.x;
    let token = group.y * 8u + local.y;
    var sum = 0.0;
    for (var base = 0u; base < p.width; base += 32u) {
        for (var item = lane; item < 512u; item += 128u) {
            let r = group.x * 16u + item / 32u;
            let k = base + item % 32u;
            var value = 0.0;
            if r < p.rows_per_head && k < p.width { value = decode(matrix_view(), head_row + r, k); }
            tile_weights[item] = value;
        }
        for (var item = lane; item < 256u; item += 128u) {
            let b = group.y * 8u + item / 32u;
            let k = base + item % 32u;
            var value = 0.0;
            if b < p.batch && k < p.width {
                value = inputs[b * p.input_stride + group.z * p.input_head_stride + k];
            }
            tile_inputs[item] = value;
        }
        workgroupBarrier();
        for (var k = 0u; k < 32u; k += 1u) {
            sum += tile_weights[local.x * 32u + k] * tile_inputs[local.y * 32u + k];
        }
        workgroupBarrier();
    }
    if local_row < p.rows_per_head && token < p.batch {
        outputs[token * p.height + head_row + local_row] = sum;
    }
}

// At larger prompt batches, each lane owns four outputs. The wider tile
// reuses each decoded weight across sixteen tokens and keeps K accumulation
// in the same order within every output.
// Pad the K stride so lanes reading the same column from different rows
// spread their reads across the local-memory banks.
var<workgroup> wide_weights: array<f32, 1056>;
var<workgroup> wide_inputs: array<f32, 528>;

@compute @workgroup_size(16, 8, 1)
fn matmul_wide(@builtin(local_invocation_id) local: vec3<u32>,
               @builtin(workgroup_id) group: vec3<u32>) {
    let lane = local.y * 16u + local.x;
    let head_row = group.z * p.rows_per_head;
    let row_base = group.x * 32u;
    let token_base = group.y * 16u;
    let row0 = row_base + local.x;
    let row1 = row0 + 16u;
    let token0 = token_base + local.y;
    let token1 = token0 + 8u;
    let view = matrix_view();
    var sum = vec4<f32>(0.0);
    for (var base = 0u; base < p.width; base += 32u) {
        for (var item = lane; item < 1024u; item += 128u) {
            let row = row_base + item / 32u;
            let column = base + item % 32u;
            var weight = 0.0;
            if row < p.rows_per_head && column < p.width {
                weight = decode(view, head_row + row, column);
            }
            wide_weights[(item / 32u) * 33u + item % 32u] = weight;
        }
        for (var item = lane; item < 512u; item += 128u) {
            let token = token_base + item / 32u;
            let column = base + item % 32u;
            var value = 0.0;
            if token < p.batch && column < p.width {
                value = inputs[token * p.input_stride + group.z * p.input_head_stride + column];
            }
            wide_inputs[(item / 32u) * 33u + item % 32u] = value;
        }
        workgroupBarrier();
        for (var column = 0u; column < 32u; column++) {
            let a0 = wide_weights[local.x * 33u + column];
            let a1 = wide_weights[(local.x + 16u) * 33u + column];
            let b0 = wide_inputs[local.y * 33u + column];
            let b1 = wide_inputs[(local.y + 8u) * 33u + column];
            sum += vec4<f32>(a0, a1, a0, a1) * vec4<f32>(b0, b0, b1, b1);
        }
        workgroupBarrier();
    }
    if token0 < p.batch {
        if row0 < p.rows_per_head { outputs[token0 * p.height + head_row + row0] = sum.x; }
        if row1 < p.rows_per_head { outputs[token0 * p.height + head_row + row1] = sum.y; }
    }
    if token1 < p.batch {
        if row0 < p.rows_per_head { outputs[token1 * p.height + head_row + row0] = sum.z; }
        if row1 < p.rows_per_head { outputs[token1 * p.height + head_row + row1] = sum.w; }
    }
}

override GLM_WIDE_WEIGHT_KIND: u32 = 12u;
const GLM_WIDE_K: u32 = 64u;
var<workgroup> glm_wide_weights: array<vec2<f32>, GLM_WIDE_K * 16u>;
var<workgroup> glm_wide_inputs: array<vec4<f32>, GLM_WIDE_K * 8u>;

fn glm_unpack_quad(word: u32) -> vec4<u32> {
    return (vec4<u32>(word) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u);
}

fn glm_decode_quad(view: WeightMatrix, row: u32, col: u32) -> vec4<f32> {
    if GLM_WIDE_WEIGHT_KIND == 0u {
        let at = row * (view.row_bytes / 4u) + col;
        return bitcast<vec4<f32>>(vec4<u32>(weights[at], weights[at + 1u], weights[at + 2u], weights[at + 3u]));
    }
    if GLM_WIDE_WEIGHT_KIND == 8u {
        let block = row * view.row_bytes + (col / 32u) * 34u;
        let byte = block + 2u + col % 32u;
        let offset = byte / 4u;
        var packed = weights[offset];
        if (byte & 2u) != 0u {
            packed = (packed >> 16u) | (weights[offset + 1u] << 16u);
        }
        let signed = vec4<i32>(glm_unpack_quad(packed) ^ vec4<u32>(128u)) - vec4<i32>(128);
        return vec4<f32>(signed) * half_at(view, block);
    }
    if GLM_WIDE_WEIGHT_KIND == 12u {
        let block = row * view.row_bytes + (col / 256u) * 144u;
        let group = (col % 256u) / 32u;
        let code = (block + 16u + (group / 2u) * 32u + col % 32u) / 4u;
        let quant = glm_unpack_quad(weights[code] >> ((group % 2u) * 4u)) & vec4<u32>(15u);
        let sm = scale_min(view, block + 4u, group);
        let scales = unpack2x16float(weights[block / 4u]);
        return (scales.x * f32(sm.x)) * vec4<f32>(quant) - vec4<f32>(scales.y * f32(sm.y));
    }
    return vec4<f32>(decode(view, row, col), decode(view, row, col + 1u),
                     decode(view, row, col + 2u), decode(view, row, col + 3u));
}

fn glm_input_vector(row: u32, vector: u32) -> vec4<f32> {
    if row < p.batch {
        return input_vectors[row * (p.input_stride / 4u) + vector];
    }
    return vec4<f32>(0.0);
}

@compute @workgroup_size(16, 8, 1)
fn matmul_glm_wide(@builtin(local_invocation_id) local: vec3<u32>,
                   @builtin(workgroup_id) group: vec3<u32>) {
    let lane = local.y * 16u + local.x;
    let row_base = group.z * p.rows_per_head + group.x * 32u;
    let token_base = group.y * 32u;
    let view = WeightMatrix(0u, GLM_WIDE_WEIGHT_KIND, p.width, p.row_bytes);
    var first = vec4<f32>(0.0);
    var second = vec4<f32>(0.0);
    let input_head = group.z * (p.input_head_stride / 4u);
    let vectors_per_row = GLM_WIDE_K / 4u;
    for (var base = 0u; base < p.width; base += GLM_WIDE_K) {
        // Pack the rows each lane will multiply into a single shared-memory load.
        for (var item = lane; item < 16u * vectors_per_row; item += 128u) {
            let row = item / vectors_per_row;
            let column = (item % vectors_per_row) * 4u;
            let lo = glm_decode_quad(view, row_base + row, base + column);
            let hi = glm_decode_quad(view, row_base + row + 16u, base + column);
            for (var element = 0u; element < 4u; element++) {
                glm_wide_weights[(column + element) * 16u + row] =
                    vec2<f32>(lo[element], hi[element]);
            }
        }
        let row = lane / vectors_per_row;
        let column = lane % vectors_per_row;
        let vector = input_head + base / 4u + column;
        let v0 = glm_input_vector(token_base + row, vector);
        let v1 = glm_input_vector(token_base + row + 8u, vector);
        let v2 = glm_input_vector(token_base + row + 16u, vector);
        let v3 = glm_input_vector(token_base + row + 24u, vector);
        for (var element = 0u; element < 4u; element++) {
            glm_wide_inputs[(column * 4u + element) * 8u + row] =
                vec4<f32>(v0[element], v1[element], v2[element], v3[element]);
        }
        workgroupBarrier();
        // Keep the ordinary dense GEMM's ascending K accumulation order.
        for (var column = 0u; column < GLM_WIDE_K; column++) {
            let values = glm_wide_inputs[column * 8u + local.y];
            let weight = glm_wide_weights[column * 16u + local.x];
            first += weight.x * values;
            second += weight.y * values;
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < 4u; i++) {
        let token = token_base + local.y + 8u * i;
        if token < p.batch {
            let base = token * p.height + row_base + local.x;
            outputs[base] = first[i];
            outputs[base + 16u] = second[i];
        }
    }
}

// Decode is bandwidth dominated: parallelize each row across 32 lanes instead
// of paying for eight mostly empty prompt rows in the prefill GEMM tile.
var<workgroup> partials: array<f32, 128>;
@compute @workgroup_size(32, 4, 1)
fn matvec(@builtin(local_invocation_id) local: vec3<u32>,
          @builtin(workgroup_id) group: vec3<u32>) {
    let local_row = group.x * 4u + local.y;
    let row = group.z * p.rows_per_head + local_row;
    let token = group.y;
    let lane = local.y * 32u + local.x;
    var sum = 0.0;
    if local_row < p.rows_per_head {
        sum = dot_lane(matrix_view(), row, local.x, token * p.input_stride + group.z * p.input_head_stride);
    }
    partials[lane] = sum;
    workgroupBarrier();
    for (var step = 16u; step > 0u; step /= 2u) {
        if local.x < step { partials[lane] += partials[lane + step]; }
        workgroupBarrier();
    }
    if local_row < p.rows_per_head && local.x == 0u {
        outputs[token * p.height + row] = partials[lane];
    }
}

@compute @workgroup_size(128)
fn swiglu(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i < p.height * p.batch {
        let gate = outputs[i];
        outputs[i] = (gate / (1.0 + exp(-gate))) * inputs[i];
    }
}
