struct Matrix {
    width: u32,
    height: u32,
    batch: u32,
    kind: u32,
    row_bytes: u32,
    rows_per_head: u32,
    input_stride: u32,
    input_head_stride: u32,
}

@group(0) @binding(0) var<storage, read> encoded: array<u32>;
@group(0) @binding(1) var<storage, read> inputs: array<f32>;
@group(0) @binding(1) var<storage, read> vectors: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> result: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> p: Matrix;

fn weight_word(_bank: u32, index: u32) -> u32 { return encoded[index]; }

override KIND: u32;
override REFINED: bool = true;
const TILE: u32 = 32u;
const OUTPUT_COLUMNS: u32 = TILE * OUTPUT_TILES;
const FRAGMENT: u32 = 16u;
const KEY_COLUMNS: u32 = 32u;
const VECTORS: u32 = KEY_COLUMNS / 4u;
const STRIDE: u32 = VECTORS + 2u;
const LANES: u32 = 128u;
override RESIDUAL_SCALE: f32 = 65536.0;

var<workgroup> weights_hi: array<vec4<f16>, OUTPUT_COLUMNS * STRIDE>;
var<workgroup> weights_lo: array<vec4<f16>, OUTPUT_COLUMNS * STRIDE>;
var<workgroup> inputs_hi: array<vec4<f16>, TILE * STRIDE>;
var<workgroup> inputs_lo: array<vec4<f16>, TILE * STRIDE>;
var<workgroup> products: array<vec4<f32>, TILE * (OUTPUT_COLUMNS / 4u)>;
var<workgroup> residual_products: array<vec4<f32>, TILE * (OUTPUT_COLUMNS / 4u)>;

fn rounded_half(x: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(
        unpack2x16float(pack2x16float(x.xy)),
        unpack2x16float(pack2x16float(x.zw)),
    );
}

// One lane decodes a 16-column sector. All four vector loads reuse its
// GGUF scale and offset instead of decoding the same metadata four times.
fn stage_weight(row: u32, vector: u32, slot: u32, valid: bool) {
    let view = WeightMatrix(0u, KIND, p.width, p.row_bytes);
    if !valid {
        for (var i = 0u; i < 4u; i++) {
            weights_hi[slot + i] = vec4<f16>(0);
            if REFINED { weights_lo[slot + i] = vec4<f16>(0); }
        }
        return;
    }
    let group = (vector % 64u) / 8u;
    let sub = vector % 8u;
    var begin = row * p.row_bytes;
    var scale = 0.0;
    var offset = 0.0;
    if KIND == 8u {
        begin += (vector / 8u) * 34u;
        scale = half_at(view, begin);
    } else if KIND == 12u {
        begin += (vector / 64u) * 144u;
        let dm = unpack2x16float(weight_word(0u, begin / 4u));
        let sm = scale_min(view, begin + 4u, group);
        scale = dm.x * f32(sm.x);
        offset = dm.y * f32(sm.y);
    } else {
        begin += (vector / 64u) * 210u;
        scale = half_at(view, begin + 208u) *
            signed8(byte_at(view, begin + 192u + group * 2u + sub / 4u));
    }
    for (var i = 0u; i < 4u; i++) {
        var q = vec4<f32>(0);
        if KIND == 8u {
            let word = unaligned_word(0u, begin + 2u + (sub + i) * 4u);
            q = vec4<f32>(unpack4xI8(word));
        } else if KIND == 12u {
            q = vec4<f32>(unpack4xU8(q4_word(0u, begin, group, sub + i)));
        } else {
            q = vec4<f32>(unpack4xI8(q6_word(0u, begin, group, sub + i)));
        }
        let w = scale * q - vec4<f32>(offset);
        if REFINED {
            let rounded = rounded_half(w);
            weights_hi[slot + i] = vec4<f16>(rounded);
            weights_lo[slot + i] = vec4<f16>((w - rounded) * RESIDUAL_SCALE);
        } else {
            weights_hi[slot + i] = vec4<f16>(w);
        }
    }
}

fn accumulate(
    tile: u32, column: u32, sum: coop_mat16x16<f32, C>,
    correction: ptr<function, coop_mat16x16<f32, C>>,
    wide: ptr<function, coop_mat16x16<f32, C>>,
) -> coop_mat16x16<f32, C> {
    let input_offset = (tile / 2u) * FRAGMENT * STRIDE + column;
    let weight_offset = (tile % 2u) * FRAGMENT * STRIDE + column;
    let x = coopLoadT<coop_mat16x16<f16, A>>(&inputs_hi[input_offset], STRIDE);
    let w = coopLoad<coop_mat16x16<f16, B>>(&weights_hi[weight_offset], STRIDE);
    if REFINED {
        let lx = coopLoadT<coop_mat16x16<f16, A>>(&inputs_lo[input_offset], STRIDE);
        let lw = coopLoad<coop_mat16x16<f16, B>>(&weights_lo[weight_offset], STRIDE);
        *correction = coopMultiplyAdd(lx, w, *correction);
        *correction = coopMultiplyAdd(x, lw, *correction);
    }
    if OUTPUT_TILES == 2u {
        // The second output panel consumes the same already loaded input fragment.
        let right = coopLoad<coop_mat16x16<f16, B>>(&weights_hi[TILE * STRIDE + weight_offset], STRIDE);
        *wide = coopMultiplyAdd(x, right, *wide);
    }
    return coopMultiplyAdd(x, w, sum);
}

fn store(tile: u32, panel: u32, sum: coop_mat16x16<f32, C>, correction: coop_mat16x16<f32, C>) {
    let first = (tile / 2u) * FRAGMENT * (OUTPUT_COLUMNS / 4u) + panel * (TILE / 4u) + (tile % 2u) * (FRAGMENT / 4u);
    coopStoreT(sum, &products[first], OUTPUT_COLUMNS / 4u);
    if REFINED {
        coopStoreT(correction, &residual_products[first], OUTPUT_COLUMNS / 4u);
    }
}

@compute @workgroup_size(128)
fn cooperative_gemm(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(subgroup_id) wave: u32,
    @builtin(subgroup_size) wave_size: u32,
) {
    let first_out = group.x * OUTPUT_COLUMNS;
    let first_token = group.y * TILE;
    let second = wave + 2u;
    var wide = coop_mat16x16<f32, C>();
    var wide_extra = coop_mat16x16<f32, C>();
    var sum = coop_mat16x16<f32, C>();
    var correction = coop_mat16x16<f32, C>();
    var extra_sum = coop_mat16x16<f32, C>();
    var extra_correction = coop_mat16x16<f32, C>();
    for (var key = 0u; key < p.width / 4u; key += VECTORS) {
        for (var i = lane; i < OUTPUT_COLUMNS * (VECTORS / 4u); i += LANES) {
            let row = i / (VECTORS / 4u);
            let column = (i % (VECTORS / 4u)) * 4u;
            let out_row = first_out + row;
            stage_weight(out_row, key + column, row * STRIDE + column, out_row < p.height);
        }
        for (var i = lane; i < TILE * VECTORS; i += LANES) {
            let row = i / VECTORS;
            let column = i % VECTORS;
            let slot = row * STRIDE + column;
            var x = vec4<f32>(0);
            if first_token + row < p.batch {
                x = vectors[(first_token + row) * (p.input_stride / 4u) + key + column];
            }
            if REFINED {
                let rounded = rounded_half(x);
                inputs_hi[slot] = vec4<f16>(rounded);
                inputs_lo[slot] = vec4<f16>((x - rounded) * RESIDUAL_SCALE);
            } else {
                inputs_hi[slot] = vec4<f16>(x);
            }
        }
        workgroupBarrier();
        for (var column = 0u; column < VECTORS; column += 4u) {
            sum = accumulate(wave, column, sum, &correction, &wide);
            if wave_size == 64u {
                extra_sum = accumulate(second, column, extra_sum, &extra_correction, &wide_extra);
            }
        }
        workgroupBarrier();
    }
    store(wave, 0u, sum, correction);
    if OUTPUT_TILES == 2u { store(wave, 1u, wide, correction); }
    if wave_size == 64u {
        store(second, 0u, extra_sum, extra_correction);
        if OUTPUT_TILES == 2u { store(second, 1u, wide_extra, extra_correction); }
    }
    workgroupBarrier();
    for (var i = lane; i < TILE * (OUTPUT_COLUMNS / 4u); i += LANES) {
        let row = first_token + i / (OUTPUT_COLUMNS / 4u);
        let column = first_out / 4u + i % (OUTPUT_COLUMNS / 4u);
        if row < p.batch && column < p.height / 4u {
            var value = products[i];
            if REFINED { value += residual_products[i] * (1.0 / RESIDUAL_SCALE); }
            result[row * (p.height / 4u) + column] = value;
        }
    }
}
