// Each lane owns independent output rows and broadcasts one input column to
// the other lanes. Accumulate the columns in the original FP32 order.
override GLM_WAVE_KIND: u32 = 12u;
override GLM_WAVE_ROWS: u32 = 4u;   // rows per logical lane, one of 1, 2, 4, 8
override GLM_WAVE_TOKENS: u32 = 16u; // 8 or 16
struct WaveTokens { a: vec4<f32>, b: vec4<f32>, c: vec4<f32>, d: vec4<f32>, }
struct WaveTile {
    a: WaveTokens, b: WaveTokens, c: WaveTokens, d: WaveTokens,
    e: WaveTokens, f: WaveTokens, g: WaveTokens, h: WaveTokens,
}
struct WaveQ4Header {
    scale: vec4<f32>, minimum: vec4<f32>, scale_low: vec4<u32>, scale_high: vec4<u32>,
    min_low: vec4<u32>, min_high: vec4<u32>,
}
struct WaveScale { scale: vec4<f32>, bias: vec4<f32>, }
struct WaveCodes { a: vec4<u32>, b: vec4<u32>, }

fn wave_rows(first: u32, stride: u32) -> vec4<u32> {
    return vec4<u32>(weights[first],
        weights[first + min(1u, GLM_WAVE_ROWS - 1u) * stride],
        weights[first + min(2u, GLM_WAVE_ROWS - 1u) * stride],
        weights[first + min(3u, GLM_WAVE_ROWS - 1u) * stride]);
}
fn wave_half4(v: vec4<u32>, high: bool) -> vec4<f32> {
    let a = unpack2x16float(v.x); let b = unpack2x16float(v.y);
    let c = unpack2x16float(v.z); let d = unpack2x16float(v.w);
    return select(vec4<f32>(a.x, b.x, c.x, d.x), vec4<f32>(a.y, b.y, c.y, d.y), high);
}
fn wave_header(first: u32, stride: u32) -> WaveQ4Header {
    let h = wave_rows(first, stride);
    let s = wave_rows(first + 1u, stride);
    let m = wave_rows(first + 2u, stride);
    let sm = wave_rows(first + 3u, stride);
    let sh = (sm & vec4<u32>(0x0f0f0f0fu)) | ((s >> vec4<u32>(2u)) & vec4<u32>(0x30303030u));
    let mh = ((sm >> vec4<u32>(4u)) & vec4<u32>(0x0f0f0f0fu)) | ((m >> vec4<u32>(2u)) & vec4<u32>(0x30303030u));
    return WaveQ4Header(wave_half4(h, false), wave_half4(h, true), s, sh, m, mh);
}
fn wave_scale(h: WaveQ4Header, first: u32, stride: u32, group: u32) -> WaveScale {
    if GLM_WAVE_KIND == 12u {
        let shift = vec4<u32>((group % 4u) * 8u);
        let s = (select(h.scale_low, h.scale_high, group >= 4u) >> shift) & vec4<u32>(63u);
        let m = (select(h.min_low, h.min_high, group >= 4u) >> shift) & vec4<u32>(63u);
        return WaveScale(h.scale * vec4<f32>(s), h.minimum * vec4<f32>(m));
    }
    let high = group % 2u != 0u;
    let at = first + (group / 2u) * 17u + select(0u, 8u, high);
    return WaveScale(wave_half4(wave_rows(at, stride), high), vec4<f32>(0.0));
}
fn wave_codes4(first: u32, stride: u32, group: u32, word: u32) -> vec4<u32> {
    if GLM_WAVE_KIND == 12u {
        return wave_rows(first + 4u + (group / 2u) * 8u + word, stride) >> vec4<u32>((group % 2u) * 4u);
    }
    let at = first + (group / 2u) * 17u + word;
    if group % 2u != 0u { return wave_rows(at + 9u, stride); }
    return (wave_rows(at, stride) >> vec4<u32>(16u)) | (wave_rows(at + 1u, stride) << vec4<u32>(16u));
}
fn wave_decode(code: vec4<u32>, scales: WaveScale, byte: u32) -> vec4<f32> {
    if GLM_WAVE_KIND == 12u {
        let q = (code >> vec4<u32>(8u * byte)) & vec4<u32>(15u);
        return scales.scale * vec4<f32>(q) - scales.bias;
    }
    let q = bitcast<vec4<i32>>(code << vec4<u32>(24u - byte * 8u)) >> vec4<u32>(24u);
    return scales.scale * vec4<f32>(q);
}
fn wave_read_input(token: u32, k: u32) -> f32 {
    if token < p.batch { return inputs[token * p.input_stride + k]; }
    return 0.0;
}
fn wave_inputs4(token: u32, k: u32) -> vec4<f32> {
    return vec4<f32>(wave_read_input(token, k), wave_read_input(token + 1u, k),
                     wave_read_input(token + 2u, k), wave_read_input(token + 3u, k));
}
fn wave_accumulate_row(s: WaveTokens, x: WaveTokens, w: f32) -> WaveTokens {
    var result = WaveTokens(s.a + w * x.a, s.b + w * x.b, s.c, s.d);
    if GLM_WAVE_TOKENS == 16u { result.c += w * x.c; result.d += w * x.d; }
    return result;
}
fn wave_column(s: ptr<function, WaveTile>, code: WaveCodes, scale_a: WaveScale, scale_b: WaveScale,
               byte: u32, x: WaveTokens) {
    let a = wave_decode(code.a, scale_a, byte);
    (*s).a = wave_accumulate_row((*s).a, x, a.x);
    if GLM_WAVE_ROWS >= 2u { (*s).b = wave_accumulate_row((*s).b, x, a.y); }
    if GLM_WAVE_ROWS >= 4u {
        (*s).c = wave_accumulate_row((*s).c, x, a.z);
        (*s).d = wave_accumulate_row((*s).d, x, a.w);
    }
    if GLM_WAVE_ROWS == 8u {
        let b = wave_decode(code.b, scale_b, byte);
        (*s).e = wave_accumulate_row((*s).e, x, b.x);
        (*s).f = wave_accumulate_row((*s).f, x, b.y);
        (*s).g = wave_accumulate_row((*s).g, x, b.z);
        (*s).h = wave_accumulate_row((*s).h, x, b.w);
    }
}
fn wave_read_codes(first: u32, stride: u32, group: u32, word: u32) -> WaveCodes {
    var code: WaveCodes;
    code.a = wave_codes4(first, stride, group, word);
    if GLM_WAVE_ROWS == 8u { code.b = wave_codes4(first + 4u * stride, stride, group, word); }
    return code;
}
fn wave_store4(row: u32, token: u32, values: vec4<f32>) {
    for (var i = 0u; i < 4u; i++) {
        if token + i < p.batch { outputs[(token + i) * p.height + row] = values[i]; }
    }
}
fn wave_store(row: u32, token: u32, values: WaveTokens) {
    wave_store4(row, token, values.a);
    wave_store4(row, token + 4u, values.b);
    if GLM_WAVE_TOKENS == 16u {
        wave_store4(row, token + 8u, values.c);
        wave_store4(row, token + 12u, values.d);
    }
}

fn wave_project(row: u32, token: u32, lane: u32, head: u32) {
    let stride = 32u * (p.row_bytes / 4u);
    var sums: WaveTile;
    for (var block = 0u; block * 256u < p.width; block++) {
        let first = row * (p.row_bytes / 4u) + block * select(68u, 36u, GLM_WAVE_KIND == 12u);
        var h_a: WaveQ4Header;
        var h_b: WaveQ4Header;
        if GLM_WAVE_KIND == 12u {
            h_a = wave_header(first, stride);
            if GLM_WAVE_ROWS == 8u { h_b = wave_header(first + 4u * stride, stride); }
        }
        // The 192-wide head projection has six 32-value sections in its block.
        for (var group = 0u; group < min(8u, (p.width - block * 256u) / 32u); group++) {
            let k = head * p.input_head_stride + block * 256u + group * 32u + lane;
            var x = WaveTokens(wave_inputs4(token, k), wave_inputs4(token + 4u, k),
                               vec4<f32>(0.0), vec4<f32>(0.0));
            if GLM_WAVE_TOKENS == 16u { x.c = wave_inputs4(token + 8u, k); x.d = wave_inputs4(token + 12u, k); }
            let a = wave_scale(h_a, first, stride, group);
            var b: WaveScale;
            if GLM_WAVE_ROWS == 8u { b = wave_scale(h_b, first + 4u * stride, stride, group); }
            // WGSL requires literal lane IDs for subgroupBroadcast. Each group of
            // four calls consumes the next four model columns from one weight word.
            let w0 = wave_read_codes(first, stride, group, 0u);
            wave_column(&sums, w0, a, b, 0u, WaveTokens(
                subgroupBroadcast(x.a, 0u), subgroupBroadcast(x.b, 0u),
                subgroupBroadcast(x.c, 0u), subgroupBroadcast(x.d, 0u)));
            wave_column(&sums, w0, a, b, 1u, WaveTokens(
                subgroupBroadcast(x.a, 1u), subgroupBroadcast(x.b, 1u),
                subgroupBroadcast(x.c, 1u), subgroupBroadcast(x.d, 1u)));
            wave_column(&sums, w0, a, b, 2u, WaveTokens(
                subgroupBroadcast(x.a, 2u), subgroupBroadcast(x.b, 2u),
                subgroupBroadcast(x.c, 2u), subgroupBroadcast(x.d, 2u)));
            wave_column(&sums, w0, a, b, 3u, WaveTokens(
                subgroupBroadcast(x.a, 3u), subgroupBroadcast(x.b, 3u),
                subgroupBroadcast(x.c, 3u), subgroupBroadcast(x.d, 3u)));
            let w1 = wave_read_codes(first, stride, group, 1u);
            wave_column(&sums, w1, a, b, 0u, WaveTokens(
                subgroupBroadcast(x.a, 4u), subgroupBroadcast(x.b, 4u),
                subgroupBroadcast(x.c, 4u), subgroupBroadcast(x.d, 4u)));
            wave_column(&sums, w1, a, b, 1u, WaveTokens(
                subgroupBroadcast(x.a, 5u), subgroupBroadcast(x.b, 5u),
                subgroupBroadcast(x.c, 5u), subgroupBroadcast(x.d, 5u)));
            wave_column(&sums, w1, a, b, 2u, WaveTokens(
                subgroupBroadcast(x.a, 6u), subgroupBroadcast(x.b, 6u),
                subgroupBroadcast(x.c, 6u), subgroupBroadcast(x.d, 6u)));
            wave_column(&sums, w1, a, b, 3u, WaveTokens(
                subgroupBroadcast(x.a, 7u), subgroupBroadcast(x.b, 7u),
                subgroupBroadcast(x.c, 7u), subgroupBroadcast(x.d, 7u)));
            let w2 = wave_read_codes(first, stride, group, 2u);
            wave_column(&sums, w2, a, b, 0u, WaveTokens(
                subgroupBroadcast(x.a, 8u), subgroupBroadcast(x.b, 8u),
                subgroupBroadcast(x.c, 8u), subgroupBroadcast(x.d, 8u)));
            wave_column(&sums, w2, a, b, 1u, WaveTokens(
                subgroupBroadcast(x.a, 9u), subgroupBroadcast(x.b, 9u),
                subgroupBroadcast(x.c, 9u), subgroupBroadcast(x.d, 9u)));
            wave_column(&sums, w2, a, b, 2u, WaveTokens(
                subgroupBroadcast(x.a, 10u), subgroupBroadcast(x.b, 10u),
                subgroupBroadcast(x.c, 10u), subgroupBroadcast(x.d, 10u)));
            wave_column(&sums, w2, a, b, 3u, WaveTokens(
                subgroupBroadcast(x.a, 11u), subgroupBroadcast(x.b, 11u),
                subgroupBroadcast(x.c, 11u), subgroupBroadcast(x.d, 11u)));
            let w3 = wave_read_codes(first, stride, group, 3u);
            wave_column(&sums, w3, a, b, 0u, WaveTokens(
                subgroupBroadcast(x.a, 12u), subgroupBroadcast(x.b, 12u),
                subgroupBroadcast(x.c, 12u), subgroupBroadcast(x.d, 12u)));
            wave_column(&sums, w3, a, b, 1u, WaveTokens(
                subgroupBroadcast(x.a, 13u), subgroupBroadcast(x.b, 13u),
                subgroupBroadcast(x.c, 13u), subgroupBroadcast(x.d, 13u)));
            wave_column(&sums, w3, a, b, 2u, WaveTokens(
                subgroupBroadcast(x.a, 14u), subgroupBroadcast(x.b, 14u),
                subgroupBroadcast(x.c, 14u), subgroupBroadcast(x.d, 14u)));
            wave_column(&sums, w3, a, b, 3u, WaveTokens(
                subgroupBroadcast(x.a, 15u), subgroupBroadcast(x.b, 15u),
                subgroupBroadcast(x.c, 15u), subgroupBroadcast(x.d, 15u)));
            let w4 = wave_read_codes(first, stride, group, 4u);
            wave_column(&sums, w4, a, b, 0u, WaveTokens(
                subgroupBroadcast(x.a, 16u), subgroupBroadcast(x.b, 16u),
                subgroupBroadcast(x.c, 16u), subgroupBroadcast(x.d, 16u)));
            wave_column(&sums, w4, a, b, 1u, WaveTokens(
                subgroupBroadcast(x.a, 17u), subgroupBroadcast(x.b, 17u),
                subgroupBroadcast(x.c, 17u), subgroupBroadcast(x.d, 17u)));
            wave_column(&sums, w4, a, b, 2u, WaveTokens(
                subgroupBroadcast(x.a, 18u), subgroupBroadcast(x.b, 18u),
                subgroupBroadcast(x.c, 18u), subgroupBroadcast(x.d, 18u)));
            wave_column(&sums, w4, a, b, 3u, WaveTokens(
                subgroupBroadcast(x.a, 19u), subgroupBroadcast(x.b, 19u),
                subgroupBroadcast(x.c, 19u), subgroupBroadcast(x.d, 19u)));
            let w5 = wave_read_codes(first, stride, group, 5u);
            wave_column(&sums, w5, a, b, 0u, WaveTokens(
                subgroupBroadcast(x.a, 20u), subgroupBroadcast(x.b, 20u),
                subgroupBroadcast(x.c, 20u), subgroupBroadcast(x.d, 20u)));
            wave_column(&sums, w5, a, b, 1u, WaveTokens(
                subgroupBroadcast(x.a, 21u), subgroupBroadcast(x.b, 21u),
                subgroupBroadcast(x.c, 21u), subgroupBroadcast(x.d, 21u)));
            wave_column(&sums, w5, a, b, 2u, WaveTokens(
                subgroupBroadcast(x.a, 22u), subgroupBroadcast(x.b, 22u),
                subgroupBroadcast(x.c, 22u), subgroupBroadcast(x.d, 22u)));
            wave_column(&sums, w5, a, b, 3u, WaveTokens(
                subgroupBroadcast(x.a, 23u), subgroupBroadcast(x.b, 23u),
                subgroupBroadcast(x.c, 23u), subgroupBroadcast(x.d, 23u)));
            let w6 = wave_read_codes(first, stride, group, 6u);
            wave_column(&sums, w6, a, b, 0u, WaveTokens(
                subgroupBroadcast(x.a, 24u), subgroupBroadcast(x.b, 24u),
                subgroupBroadcast(x.c, 24u), subgroupBroadcast(x.d, 24u)));
            wave_column(&sums, w6, a, b, 1u, WaveTokens(
                subgroupBroadcast(x.a, 25u), subgroupBroadcast(x.b, 25u),
                subgroupBroadcast(x.c, 25u), subgroupBroadcast(x.d, 25u)));
            wave_column(&sums, w6, a, b, 2u, WaveTokens(
                subgroupBroadcast(x.a, 26u), subgroupBroadcast(x.b, 26u),
                subgroupBroadcast(x.c, 26u), subgroupBroadcast(x.d, 26u)));
            wave_column(&sums, w6, a, b, 3u, WaveTokens(
                subgroupBroadcast(x.a, 27u), subgroupBroadcast(x.b, 27u),
                subgroupBroadcast(x.c, 27u), subgroupBroadcast(x.d, 27u)));
            let w7 = wave_read_codes(first, stride, group, 7u);
            wave_column(&sums, w7, a, b, 0u, WaveTokens(
                subgroupBroadcast(x.a, 28u), subgroupBroadcast(x.b, 28u),
                subgroupBroadcast(x.c, 28u), subgroupBroadcast(x.d, 28u)));
            wave_column(&sums, w7, a, b, 1u, WaveTokens(
                subgroupBroadcast(x.a, 29u), subgroupBroadcast(x.b, 29u),
                subgroupBroadcast(x.c, 29u), subgroupBroadcast(x.d, 29u)));
            wave_column(&sums, w7, a, b, 2u, WaveTokens(
                subgroupBroadcast(x.a, 30u), subgroupBroadcast(x.b, 30u),
                subgroupBroadcast(x.c, 30u), subgroupBroadcast(x.d, 30u)));
            wave_column(&sums, w7, a, b, 3u, WaveTokens(
                subgroupBroadcast(x.a, 31u), subgroupBroadcast(x.b, 31u),
                subgroupBroadcast(x.c, 31u), subgroupBroadcast(x.d, 31u)));
        }
    }
    wave_store(row, token, sums.a);
    if GLM_WAVE_ROWS >= 2u { wave_store(row + 32u, token, sums.b); }
    if GLM_WAVE_ROWS >= 4u {
        wave_store(row + 64u, token, sums.c); wave_store(row + 96u, token, sums.d);
    }
    if GLM_WAVE_ROWS == 8u {
        wave_store(row + 128u, token, sums.e); wave_store(row + 160u, token, sums.f);
        wave_store(row + 192u, token, sums.g); wave_store(row + 224u, token, sums.h);
    }
}

// A 32-invocation grid gives narrow projections more independently schedulable
// workgroups. Never broadcast from an inactive lane in a partial hardware wave.
@compute @workgroup_size(32)
fn matmul_glm_wave32(@builtin(local_invocation_index) local: u32,
                     @builtin(subgroup_invocation_id) invocation: u32,
                     @builtin(workgroup_id) grid: vec3<u32>) {
    let mask = subgroupBallot(true);
    let row_base = grid.z * p.rows_per_head + grid.x * (GLM_WAVE_ROWS * 32u);
    let token = grid.y * GLM_WAVE_TOKENS;
    if mask.x == 0xffffffffu {
        wave_project(row_base + invocation, token, invocation, grid.z);
        return;
    }
    // Preserve every output if an adapter places active invocations elsewhere.
    let matrix = WeightMatrix(0u, GLM_WAVE_KIND, p.width, p.row_bytes);
    for (var r = 0u; r < GLM_WAVE_ROWS; r++) {
        let row = row_base + local + 32u * r;
        for (var t = 0u; t < GLM_WAVE_TOKENS && token + t < p.batch; t++) {
            var sum = 0.0;
            for (var k = 0u; k < p.width; k++) {
                sum += decode(matrix, row, k) * inputs[(token + t) * p.input_stride + grid.z * p.input_head_stride + k];
            }
            outputs[(token + t) * p.height + row] = sum;
        }
    }
}
