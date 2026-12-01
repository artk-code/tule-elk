fn store_iq4_word(packed: u32, scale: f32, dest: u32) {
    let bytes = unpack4xU8(packed);
    let lo = bytes & vec4<u32>(15u);
    let hi = bytes >> vec4<u32>(4u);
    weight_tile[dest] = vec4<f16>(scale * vec4<f32>(
        f32(IQ4_NL_LEVELS[lo.x]), f32(IQ4_NL_LEVELS[lo.y]),
        f32(IQ4_NL_LEVELS[lo.z]), f32(IQ4_NL_LEVELS[lo.w])));
    weight_tile[dest + 4u] = vec4<f16>(scale * vec4<f32>(
        f32(IQ4_NL_LEVELS[hi.x]), f32(IQ4_NL_LEVELS[hi.y]),
        f32(IQ4_NL_LEVELS[hi.z]), f32(IQ4_NL_LEVELS[hi.w])));
}
// Each cooperative fragment covers 16 tokens. Eight-row tiles mask the upper half.
// A 32-row tile reuses the same staged weights in a second fragment.
// Gate and up projections share the input tile. Both accumulate half products in FP32.
override TILE_ROWS: u32 = 8u;
const K_VECS: u32 = 16u;
// STRIDE is the per-row shared-memory pitch in vec4<f16> elements.
var<workgroup> input_tile: array<vec4<f16>, STORAGE_ROWS * STRIDE>;
var<workgroup> weight_tile: array<vec4<f16>, 64u * STRIDE>;
var<workgroup> products: array<vec4<f32>, STORAGE_ROWS * 16u>;

var<workgroup> group_wave_width: u32;

fn tile_product(group: vec3<u32>, lane: u32, wave: u32, wave_size: u32, joined: bool) {
    if lane == 0u { group_wave_width = wave_size; }
    // Cooperative operations require workgroup-uniform control flow in WGSL.
    let uniform_width = workgroupUniformLoad(&group_wave_width);
    let width = select(p.hidden, p.emb, joined);
    let height = select(p.emb, p.hidden, joined);
    let stride = select(p.down_stride, p.up_stride, joined);
    let bank = p.routes[group.y * TILE_ROWS].bank;
    // A 64-lane subgroup computes a second 16-column stripe.
    var sum = coop_mat16x16<f32, C>();
    var extra_sum = coop_mat16x16<f32, C>();
    var high_sum = coop_mat16x16<f32, C>();
    var high_extra = coop_mat16x16<f32, C>();
    // Large IQ4 down tiles use all four stripes for independent output columns.
    let wide_down = !joined && TILE_ROWS >= 16u && projection_kind == 20u;
    let output_columns = select(32u, 64u, wide_down);
    let stripe_count = select(2u, 4u, joined || wide_down);
    // Each lane stages four input columns from rows spaced eight tokens apart.
    // Routes are invariant across the reduction dimension.
    let input_row = lane / K_VECS;
    let input_col = lane % K_VECS;
    let first_route = p.routes[group.y * TILE_ROWS + input_row];
    let second_route = p.routes[group.y * TILE_ROWS + min(input_row + 8u, TILE_ROWS - 1u)];
    let first_base = select(first_route.slot, first_route.token, joined) * width + 4u * input_col;
    let second_base = select(second_route.slot, second_route.token, joined) * width + 4u * input_col;
    var third_base = 0u;
    var fourth_base = 0u;
    var valid_third = false;
    var valid_fourth = false;
    if TILE_ROWS == 32u {
        let third = p.routes[group.y * TILE_ROWS + input_row + 16u];
        let fourth = p.routes[group.y * TILE_ROWS + input_row + 24u];
        third_base = select(third.slot, third.token, joined) * width + 4u * input_col;
        fourth_base = select(fourth.slot, fourth.token, joined) * width + 4u * input_col;
        valid_third = third.token != 0xffffffffu;
        valid_fourth = fourth.token != 0xffffffffu;
    }
    for (var k = 0u; k < width; k += 64u) {
        // Two IQ4_NL blocks occupy nine aligned words. Each lane unpacks
        // four bytes once for both halves of each block.
        if projection_kind == 20u && (width & 63u) == 0u {
            for (var i = lane; i < stripe_count * 16u * 4u; i += 128u) {
                let row = i / 4u;
                let x = i % 4u;
                let output = group.x * output_columns + row % output_columns;
                let offset = (output + (row / output_columns) * height) * (stride / 4u) + k / 64u * 9u;
                var first_word = 0u;
                var second_word = 0u;
                var first_scale = 0.0;
                var second_scale = 0.0;
                if output < height {
                    let v0 = weight_word(bank, offset + x);
                    let v1 = weight_word(bank, offset + x + 1u);
                    first_word = (v0 >> 16u) | (v1 << 16u);
                    second_word = weight_word(bank, offset + 5u + x);
                    first_scale = unpack2x16float(weight_word(bank, offset)).x;
                    second_scale = unpack2x16float(weight_word(bank, offset + 4u)).y;
                }
                store_iq4_word(first_word, first_scale, row * STRIDE + x);
                store_iq4_word(second_word, second_scale, row * STRIDE + x + 8u);
            }
        } else {
            for (var i = lane; i < stripe_count * 16u * K_VECS; i += 128u) {
                let row = i / K_VECS;
                let col = i % K_VECS;
                let output = group.x * output_columns + row % output_columns;
                var weight_values = vec4<f32>(0.0);
                if output < height && k + 4u * col < width {
                    let matrix_row = output + (row / output_columns) * height;
                    let block = (k + 4u * col) / 32u;
                    let block_bytes = select(18u, 34u, projection_kind == 8u);
                    let block_offset = matrix_row * stride + block * block_bytes;
                    let scales = unpack2x16float(weight_word(bank, block_offset / 4u));
                    let scale = select(scales.x, scales.y, (block_offset & 2u) != 0u);
                    let byte_col = select(col % 4u, col % 8u, projection_kind == 8u);
                    let byte_offset = block_offset + 2u + byte_col * 4u;
                    let low_word = weight_word(bank, byte_offset / 4u);
                    var packed = low_word;
                    if (byte_offset & 2u) != 0u {
                        packed = (low_word >> 16u) | (weight_word(bank, byte_offset / 4u + 1u) << 16u);
                    }
                    if projection_kind == 8u {
                        weight_values = scale * vec4<f32>(unpack4xI8(packed));
                    } else {
                        let value = unpack4xU8(packed >> ((col / 4u % 2u) * 4u)) & vec4<u32>(15u);
                        weight_values = scale * vec4<f32>(
                            f32(IQ4_NL_LEVELS[value.x]), f32(IQ4_NL_LEVELS[value.y]),
                            f32(IQ4_NL_LEVELS[value.z]), f32(IQ4_NL_LEVELS[value.w]));
                    }
                }
                weight_tile[row * STRIDE + col] = vec4<f16>(weight_values);
            }
        }
        var first_value = vec4<f32>(0);
        var second_value = vec4<f32>(0);
        if k + 4u * input_col < width {
            if first_route.token != 0xffffffffu {
                let j = first_base + k;
                first_value = vec4<f32>(inputs[j], inputs[j + 1u], inputs[j + 2u], inputs[j + 3u]);
            }
            if input_row + 8u < TILE_ROWS && second_route.token != 0xffffffffu {
                let j = second_base + k;
                second_value = vec4<f32>(inputs[j], inputs[j + 1u], inputs[j + 2u], inputs[j + 3u]);
            }
        }
        input_tile[input_row * STRIDE + input_col] = vec4<f16>(first_value);
        input_tile[(input_row + 8u) * STRIDE + input_col] = vec4<f16>(second_value);
        if TILE_ROWS == 32u {
            var third = vec4<f16>(0.0);
            var fourth = vec4<f16>(0.0);
            if valid_third && k + 4u * input_col < width {
                let j = third_base + k;
                third = vec4<f16>(vec4<f32>(inputs[j], inputs[j + 1u], inputs[j + 2u], inputs[j + 3u]));
            }
            if valid_fourth && k + 4u * input_col < width {
                let j = fourth_base + k;
                fourth = vec4<f16>(vec4<f32>(inputs[j], inputs[j + 1u], inputs[j + 2u], inputs[j + 3u]));
            }
            input_tile[(input_row + 16u) * STRIDE + input_col] = third;
            input_tile[(input_row + 24u) * STRIDE + input_col] = fourth;
        }
        workgroupBarrier();
        for (var c = 0u; c < K_VECS; c += 4u) {
            let x = coopLoadT<coop_mat16x16<f16, A>>(&input_tile[c], STRIDE);
            {
                let w = coopLoad<coop_mat16x16<f16, B>>(&weight_tile[(wave % stripe_count) * 16u * STRIDE + c], STRIDE);
                sum = coopMultiplyAdd(x, w, sum);
                if TILE_ROWS == 32u {
                    let high = coopLoadT<coop_mat16x16<f16, A>>(&input_tile[16u * STRIDE + c], STRIDE);
                    high_sum = coopMultiplyAdd(high, w, high_sum);
                }
            }
            if uniform_width == 64u {
                let w = coopLoad<coop_mat16x16<f16, B>>(&weight_tile[((wave + 2u) % stripe_count) * 16u * STRIDE + c], STRIDE);
                extra_sum = coopMultiplyAdd(x, w, extra_sum);
                if TILE_ROWS == 32u {
                    let high = coopLoadT<coop_mat16x16<f16, A>>(&input_tile[16u * STRIDE + c], STRIDE);
                    high_extra = coopMultiplyAdd(high, w, high_extra);
                }
            }
        }
        workgroupBarrier();
    }
    { coopStoreT(sum, &products[wave * 4u], 16u); }
    if uniform_width == 64u { coopStoreT(extra_sum, &products[(wave + 2u) * 4u], 16u); }
    if TILE_ROWS == 32u {
        coopStoreT(high_sum, &products[256u + wave * 4u], 16u);
        if uniform_width == 64u {
            coopStoreT(high_extra, &products[256u + (wave + 2u) * 4u], 16u);
        }
    }
    workgroupBarrier();
    for (var i = lane; i < TILE_ROWS * output_columns; i += 128u) {
        let row = i / output_columns;
        let col = i % output_columns;
        let output = group.x * output_columns + col;
        let route = p.routes[group.y * TILE_ROWS + row];
        if output < height && route.token != 0xffffffffu {
            var value = products[row * 16u + col / 4u][col % 4u];
            if joined {
                let up = products[row * 16u + 8u + col / 4u][col % 4u];
                value = p.beta * bounded_tanh(value / p.beta) * (1.0 / (1.0 + exp(-value)))
                    * (p.linear_beta * bounded_tanh(up / p.linear_beta));
            } else { value *= route.weight; }
            outputs[route.slot * height + output] = value;
        }
    }
}
@compute @workgroup_size(128)
fn gate_up_tile(
    @builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32,
    @builtin(subgroup_id) wave: u32, @builtin(subgroup_size) size: u32,
) {
    tile_product(group, lane, wave, size, true);
}
@compute @workgroup_size(128)
fn down_tile(
    @builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32,
    @builtin(subgroup_id) wave: u32, @builtin(subgroup_size) size: u32,
) {
    tile_product(group, lane, wave, size, false);
}
