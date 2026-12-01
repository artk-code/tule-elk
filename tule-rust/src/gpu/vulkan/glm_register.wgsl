// One group writes 64 output rows x 64 tokens. Each invocation accumulates
// four rows x eight tokens, with the dot product in ascending input-column order.
override GLM_REGISTER_KIND: u32 = 12u;
var<workgroup> register_weights: array<vec4<f32>, 64 * 16>;
var<workgroup> register_inputs: array<vec4<f32>, 64 * 16>;

struct RegisterTile {
    row0a: vec4<f32>, row0b: vec4<f32>,
    row1a: vec4<f32>, row1b: vec4<f32>,
    row2a: vec4<f32>, row2b: vec4<f32>,
    row3a: vec4<f32>, row3b: vec4<f32>,
}

fn register_step(s: RegisterTile, row: u32, token: u32, k: u32) -> RegisterTile {
    let w = register_weights[k * 16u + row];
    let a = register_inputs[k * 16u + token];
    let b = register_inputs[k * 16u + token + 8u];
    return RegisterTile(s.row0a + w.x * a, s.row0b + w.x * b,
                        s.row1a + w.y * a, s.row1b + w.y * b,
                        s.row2a + w.z * a, s.row2b + w.z * b,
                        s.row3a + w.w * a, s.row3b + w.w * b);
}

fn register_row_words(at: u32, stride: u32) -> vec4<u32> {
    return vec4<u32>(weights[at], weights[at + stride], weights[at + 2u * stride], weights[at + 3u * stride]);
}

fn register_half4(word: vec4<u32>, high: bool) -> vec4<f32> {
    let a = unpack2x16float(word.x);
    let b = unpack2x16float(word.y);
    let c = unpack2x16float(word.z);
    let d = unpack2x16float(word.w);
    return select(vec4<f32>(a.x, b.x, c.x, d.x), vec4<f32>(a.y, b.y, c.y, d.y), high);
}

fn register_q4_tile(row: u32, first: u32, stride: u32, column: u32, word: u32) {
    let start = first + (column / 256u) * 36u;
    let header = register_row_words(start, stride);
    let scales = register_half4(header, false);
    let minima = register_half4(header, true);
    let s = register_row_words(start + 1u, stride);
    let m = register_row_words(start + 2u, stride);
    let sm = register_row_words(start + 3u, stride);
    // Upper groups store the low four bits in sm and the top two bits in s/m.
    let s_high = (sm & vec4<u32>(0x0f0f0f0fu)) | ((s >> vec4<u32>(2u)) & vec4<u32>(0x30303030u));
    let m_high = ((sm >> vec4<u32>(4u)) & vec4<u32>(0x0f0f0f0fu)) | ((m >> vec4<u32>(2u)) & vec4<u32>(0x30303030u));
    let pair = (column / 64u) % 4u;
    let shift = vec4<u32>((pair % 2u) * 16u);
    let s_pair = select(s, s_high, pair >= 2u) >> shift;
    let m_pair = select(m, m_high, pair >= 2u) >> shift;
    let code = register_row_words(start + 4u + 8u * pair + word, stride);
    let scale0 = scales * vec4<f32>(s_pair & vec4<u32>(63u));
    let scale1 = scales * vec4<f32>((s_pair >> vec4<u32>(8u)) & vec4<u32>(63u));
    let min0 = minima * vec4<f32>(m_pair & vec4<u32>(63u));
    let min1 = minima * vec4<f32>((m_pair >> vec4<u32>(8u)) & vec4<u32>(63u));
    for (var e = 0u; e < 4u; e++) {
        let k = 4u * word + e;
        let byte = code >> vec4<u32>(8u * e);
        register_weights[k * 16u + row] = scale0 * vec4<f32>(byte & vec4<u32>(15u)) - min0;
        register_weights[(k + 32u) * 16u + row] = scale1 * vec4<f32>((byte >> vec4<u32>(4u)) & vec4<u32>(15u)) - min1;
    }
}

fn register_q8_tile(row: u32, first: u32, stride: u32, column: u32, word: u32) {
    // The first Q8 block's bytes start half a word in. After its 32 codes and
    // the next F16 scale, the second block's codes start on a word boundary.
    let start = first + (column / 64u) * 17u;
    let d0 = register_half4(register_row_words(start, stride), false);
    let d1 = register_half4(register_row_words(start + 8u, stride), true);
    let lo = register_row_words(start + word, stride);
    let hi = register_row_words(start + word + 1u, stride);
    let code0 = (lo >> vec4<u32>(16u)) | (hi << vec4<u32>(16u));
    let code1 = register_row_words(start + 9u + word, stride);
    for (var e = 0u; e < 4u; e++) {
        let k = 4u * word + e;
        let shift = vec4<u32>(24u - 8u * e);
        let signed0 = bitcast<vec4<i32>>(code0 << shift) >> vec4<u32>(24u);
        let signed1 = bitcast<vec4<i32>>(code1 << shift) >> vec4<u32>(24u);
        register_weights[k * 16u + row] = vec4<f32>(signed0) * d0;
        register_weights[(k + 32u) * 16u + row] = vec4<f32>(signed1) * d1;
    }
}

fn register_store(token: u32, row: u32, a: f32, b: f32, c: f32, d: f32) {
    if token < p.batch {
        let at = token * p.height + row;
        outputs[at] = a;
        outputs[at + 16u] = b;
        outputs[at + 32u] = c;
        outputs[at + 48u] = d;
    }
}

@compute @workgroup_size(16, 8, 1)
fn matmul_glm_register64(@builtin(local_invocation_id) local: vec3<u32>,
                         @builtin(workgroup_id) group: vec3<u32>) {
    let lane = local.y * 16u + local.x;
    let row_base = group.z * p.rows_per_head + group.x * 64u;
    let token_base = group.y * 64u;
    let first = (row_base + lane / 8u) * (p.row_bytes / 4u);
    let stride = 16u * (p.row_bytes / 4u);
    let input_head = group.z * (p.input_head_stride / 4u);
    var sums: RegisterTile;
    for (var base = 0u; base < p.width; base += 64u) {
        if GLM_REGISTER_KIND == 12u {
            register_q4_tile(lane / 8u, first, stride, base, lane % 8u);
        } else {
            register_q8_tile(lane / 8u, first, stride, base, lane % 8u);
        }
        for (var item = lane; item < 256u; item += 128u) {
            let pack = item / 16u;
            let token = token_base + pack % 8u + (pack / 8u) * 32u;
            let column = item % 16u;
            let vector = input_head + base / 4u + column;
            let a = glm_input_vector(token, vector);
            let b = glm_input_vector(token + 8u, vector);
            let c = glm_input_vector(token + 16u, vector);
            let d = glm_input_vector(token + 24u, vector);
            for (var e = 0u; e < 4u; e++) {
                register_inputs[(column * 4u + e) * 16u + pack] = vec4<f32>(a[e], b[e], c[e], d[e]);
            }
        }
        workgroupBarrier();
        for (var k = 0u; k < 64u; k += 8u) {
            sums = register_step(sums, local.x, local.y, k);
            sums = register_step(sums, local.x, local.y, k + 1u);
            sums = register_step(sums, local.x, local.y, k + 2u);
            sums = register_step(sums, local.x, local.y, k + 3u);
            sums = register_step(sums, local.x, local.y, k + 4u);
            sums = register_step(sums, local.x, local.y, k + 5u);
            sums = register_step(sums, local.x, local.y, k + 6u);
            sums = register_step(sums, local.x, local.y, k + 7u);
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < 4u; i++) {
        let token = token_base + local.y + i * 8u;
        let row = row_base + local.x;
        register_store(token, row, sums.row0a[i], sums.row1a[i], sums.row2a[i], sums.row3a[i]);
        register_store(token + 32u, row, sums.row0b[i], sums.row1b[i], sums.row2b[i], sums.row3b[i]);
    }
}
