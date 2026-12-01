// Indexed Q4_K gate/up and Q6_K down GEMMs. A tile groups slots routed to
// the same expert. Each output-row workgroup shares a packed activation panel.
@group(0) @binding(4) var<storage, read> packed: array<u32>;
@group(0) @binding(8) var<storage, read> routes: array<u32>;

override PLANES: u32 = 1u;
override WORDS: u32 = 2u + 8u * PLANES;
const TILE_ROWS: u32 = 4u;
override LANES: u32 = 128u;
override OUTPUT_ROWS: u32 = LANES / 8u;
override FIXED_Q6_DOWN: bool = false;
override Q4_DOWN: bool = false;
const INVALID_SLOT: u32 = 0xffffffffu;

// Interleave the four routed rows in shared memory, so a load fetches
// all four operands. The odd stride distributes adjacent K groups over banks.
override PANEL_STRIDE: u32 = WORDS + 1u;
override PANELS: u32 = 1u;
const WIDE_TILE_ROWS: u32 = 8u;
override INDEXED_PANEL_GROUPS: u32 = 64u;
var<workgroup> panel: array<vec4<u32>, PANELS * INDEXED_PANEL_GROUPS * PANEL_STRIDE>;

fn stage_rows(local: u32, slots: vec4<u32>, row_words: u32, panel_base: u32) {
    for (var i = local; i < row_words; i += LANES) {
        let source = slots * vec4<u32>(row_words) + vec4<u32>(i);
        let destination = panel_base + (i / WORDS) * PANEL_STRIDE + i % WORDS;
        panel[destination] = vec4<u32>(packed[source.x], packed[source.y], packed[source.z], packed[source.w]);
    }
}

fn combined_dot(high: vec4<i32>, middle: vec4<i32>, low: vec4<i32>) -> vec4<f32> {
    if PLANES == 3u {
        return vec4<f32>(high) * 65536.0 + vec4<f32>(middle * vec4<i32>(256) + low);
    }
    if PLANES == 2u {
        return vec4<f32>(high * vec4<i32>(256) + middle);
    }
    return vec4<f32>(high);
}

fn dot4_slots(weight: u32, x: vec4<u32>) -> vec4<i32> {
    return vec4<i32>(
        dot4I8Packed(weight, x.x), dot4I8Packed(weight, x.y),
        dot4I8Packed(weight, x.z), dot4I8Packed(weight, x.w),
    );
}

fn reduction8(value: vec4<f32>) -> vec4<f32> {
    let two = value + subgroupShuffleXor(value, 1u);
    let four = two + subgroupShuffleXor(two, 2u);
    return four + subgroupShuffleXor(four, 4u);
}

struct GatePair {
    gate: vec4<f32>,
    up: vec4<f32>,
}

fn q4_gate_up(
    bank: u32, row: u32, up_row: u32, group: u32, panel_base: u32,
) -> GatePair {
    let g = p.matrices[bank];
    let u = p.matrices[bank + 2u];
    let gate = WeightMatrix(bank, g.w, g.x, g.z);
    let up = WeightMatrix(bank + 2u, u.w, u.x, u.z);
    var result = GatePair(vec4<f32>(0), vec4<f32>(0));
    for (var block = 0u; block < g.x / 256u; block++) {
        let start_g = row * g.z + block * 144u;
        let start_u = up_row * u.z + block * 144u;
        let x = panel_base + (block * 8u + group) * PANEL_STRIDE;
        let d = bitcast<vec4<f32>>(panel[x]);
        let sum = bitcast<vec4<f32>>(panel[x + 1u]);
        let dm_g = unpack2x16float(weight_word(bank, start_g / 4u));
        let dm_u = unpack2x16float(weight_word(bank + 2u, start_u / 4u));
        let scale_g = scale_min(gate, start_g + 4u, group);
        let scale_u = scale_min(up, start_u + 4u, group);
        var dots_g = vec4<i32>(0);
        var dots_u = vec4<i32>(0);
        var middle_g = vec4<i32>(0);
        var middle_u = vec4<i32>(0);
        var low_g = vec4<i32>(0);
        var low_u = vec4<i32>(0);
        for (var column = 0u; column < 8u; column++) {
            let wg = q4_word(bank, start_g, group, column);
            let wu = q4_word(bank + 2u, start_u, group, column);
            let hi = panel[x + 2u + column];
            dots_g += dot4_slots(wg, hi);
            dots_u += dot4_slots(wu, hi);
            if PLANES >= 2u {
                let middle = panel[x + 10u + column];
                middle_g += dot4_slots(wg, middle);
                middle_u += dot4_slots(wu, middle);
            }
            if PLANES == 3u {
                let low = panel[x + 18u + column];
                low_g += dot4_slots(wg, low);
                low_u += dot4_slots(wu, low);
            }
        }
        result.gate += (dm_g.x * f32(scale_g.x)) * (combined_dot(dots_g, middle_g, low_g) * d)
            - (dm_g.y * f32(scale_g.y)) * sum;
        result.up += (dm_u.x * f32(scale_u.x)) * (combined_dot(dots_u, middle_u, low_u) * d)
            - (dm_u.y * f32(scale_u.y)) * sum;
    }
    return result;
}

fn q6_down(bank: u32, row: u32, group: u32) -> vec4<f32> {
    let shape = p.matrices[bank];
    let matrix = WeightMatrix(bank, shape.w, shape.x, shape.z);
    var result = vec4<f32>(0);
    for (var block = 0u; block < shape.x / 256u; block++) {
        let start = row * shape.z + block * 210u;
        let d = half_at(matrix, start + 208u);
        let x = (block * 8u + group) * PANEL_STRIDE;
        let dx = bitcast<vec4<f32>>(panel[x]);
        let scale_byte = start + 192u + group * 2u;
        for (var section = 0u; section < 2u; section++) {
            let scale = d * signed8(byte_at(matrix, scale_byte + section));
            var dots = vec4<i32>(0);
            var middle = vec4<i32>(0);
            var low = vec4<i32>(0);
            for (var k = 0u; k < 4u; k++) {
                let column = section * 4u + k;
                let w = q6_word(bank, start, group, column);
                let hi = panel[x + 2u + column];
                dots += dot4_slots(w, hi);
                if PLANES >= 2u {
                    middle += dot4_slots(w, panel[x + 10u + column]);
                }
                if PLANES == 3u {
                    low += dot4_slots(w, panel[x + 18u + column]);
                }
            }
            result += scale * (combined_dot(dots, middle, low) * dx);
        }
    }
    return result;
}

fn q6_contiguous_words(bank: u32, address: u32, shifted: bool) -> vec4<u32> {
    let words = vec4<u32>(
        weight_word(bank, address), weight_word(bank, address + 1u),
        weight_word(bank, address + 2u), weight_word(bank, address + 3u),
    );
    if shifted {
        // A half-word shifted 16-byte strip spans five words. Adjacent
        // fragments reuse the three overlapping words.
        let next = vec4<u32>(words.yzw, weight_word(bank, address + 4u));
        return (words >> vec4<u32>(16u)) | (next << vec4<u32>(16u));
    }
    return words;
}

fn q6_fixed_block(
    result: vec4<f32>, bank: u32, weight: u32, group: u32, x: u32, shifted: bool,
) -> vec4<f32> {
    var value = result;
    let halves = unpack2x16float(weight_word(bank, weight + 52u));
    let d = select(halves.x, halves.y, shifted);
    let meta_byte = group * 2u + select(0u, 2u, shifted);
    let scale_bytes = weight_word(bank, weight + 48u + meta_byte / 4u) >> ((meta_byte % 4u) * 8u);
    let dx = bitcast<vec4<f32>>(panel[x]);
    let half = group / 4u;
    let quarter = group % 4u;
    let low_start = weight + half * 16u + (quarter % 2u) * 8u;
    let high_start = weight + 32u + half * 8u;

    for (var section = 0u; section < 2u; section++) {
        let scale = d * signed8((scale_bytes >> (section * 8u)) & 255u);
        let column_start = section * 4u;
        let low = q6_contiguous_words(bank, low_start + column_start, shifted);
        let high = q6_contiguous_words(bank, high_start + column_start, shifted);
        let quant = ((low >> vec4<u32>((quarter / 2u) * 4u)) & vec4<u32>(0x0f0f0f0fu))
            | (((high >> vec4<u32>(quarter * 2u)) & vec4<u32>(0x03030303u)) << vec4<u32>(4u));
        let sign = quant ^ vec4<u32>(0x20202020u);
        let words = sign | ((sign & vec4<u32>(0x20202020u)) * vec4<u32>(6u));
        var dots = vec4<i32>(0);
        var middle = vec4<i32>(0);
        var lower = vec4<i32>(0);
        for (var k = 0u; k < 4u; k++) {
            let column = column_start + k;
            let w = words[k];
            dots += dot4_slots(w, panel[x + 2u + column]);
            if PLANES >= 2u {
                middle += dot4_slots(w, panel[x + 10u + column]);
            }
            if PLANES == 3u {
                lower += dot4_slots(w, panel[x + 18u + column]);
            }
        }
        value += scale * (combined_dot(dots, middle, lower) * dx);
    }
    return value;
}

fn q6_down_fixed(bank: u32, row: u32, group: u32) -> vec4<f32> {
    // A 1536-column Q6_K row consists of three pairs of 210-byte blocks.
    // The first block starts on a word boundary, the second two bytes into a word.
    var value = vec4<f32>(0);
    for (var pair = 0u; pair < 3u; pair++) {
        let weight = row * 315u + pair * 105u;
        let x = (pair * 16u + group) * PANEL_STRIDE;
        value = q6_fixed_block(value, bank, weight, group, x, false);
        value = q6_fixed_block(value, bank, weight + 52u, group, x + 8u * PANEL_STRIDE, true);
    }
    return value;
}

fn tile_slots(tile: u32) -> vec4<u32> {
    return vec4<u32>(routes[tile + 1u], routes[tile + 2u], routes[tile + 3u], routes[tile + 4u]);
}

@compute @workgroup_size(LANES)
fn indexed_gate_up(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(subgroup_id) wave: u32,
    @builtin(subgroup_size) wave_size: u32,
    @builtin(subgroup_invocation_id) invocation: u32,
) {
    let tile = routes[0] + group.y * (TILE_ROWS + 1u);
    let expert = routes[tile];
    let bank = u32(expert != 0u);
    let expert_id = max(1u, expert) - 1u;
    let slots = tile_slots(tile);
    let valid = slots != vec4<u32>(INVALID_SLOT);
    let safe_slots = select(vec4<u32>(slots.x), slots, valid);
    let row_words = (p.embedding / 32u) * WORDS;
    stage_rows(local, safe_slots / vec4<u32>(p.slots), row_words, 0u);
    workgroupBarrier();

    let k_group = invocation % 8u;
    let row = group.x * OUTPUT_ROWS + (wave * wave_size + invocation) / 8u;
    let dot = q4_gate_up(
        bank, expert_id * p.matrices[bank].y + row,
        expert_id * p.matrices[bank + 2u].y + row, k_group, 0u,
    );
    let g = reduction8(dot.gate);
    let u = reduction8(dot.up);
    if k_group == 0u {
        for (var i = 0u; i < TILE_ROWS; i++) {
            if valid[i] {
                let slot = slots[i];
                store_gate(vec3<u32>(0u, slot / p.slots, slot % p.slots), row, vec2<f32>(g[i], u[i]));
            }
        }
    }
}

struct WideGateWork {
    bank: u32,
    expert: u32,
    row: u32,
    k_group: u32,
    panel_base: u32,
    slots: vec4<u32>,
}

fn prepare_wide_gate(
    group: vec3<u32>, local: u32, wave: u32, wave_size: u32, invocation: u32,
) -> WideGateWork {
    let short_base = routes[0];
    let batch = (short_base - 1u) / 65u;
    let wide_base = short_base + 5u * ((batch * p.slots + 3u) / 4u + 65u);
    let tile = wide_base + group.y * (WIDE_TILE_ROWS + 1u);
    let expert = routes[tile];
    let bank = u32(expert != 0u);
    let expert_id = max(1u, expert) - 1u;
    let first = tile_slots(tile);
    let second = tile_slots(tile + 4u);
    let padding = vec4<u32>(first.x);
    let stride = 64u * PANEL_STRIDE;
    let row_words = (p.embedding / 32u) * WORDS;
    let slot_count = vec4<u32>(p.slots);
    stage_rows(local, select(padding, first, first != vec4<u32>(INVALID_SLOT)) / slot_count, row_words, 0u);
    stage_rows(local, select(padding, second, second != vec4<u32>(INVALID_SLOT)) / slot_count, row_words, stride);
    workgroupBarrier();

    // Two adjacent eight-lane groups read the same weight words for eight
    // routed rows. Each retains the original four-row arithmetic and XOR sum.
    let second_panel = (invocation & 8u) != 0u;
    let k_group = invocation % 8u;
    let row = group.x * (LANES / 16u) + (wave * wave_size + invocation) / 16u;
    return WideGateWork(bank, expert_id, row, k_group, select(0u, stride, second_panel), select(first, second, second_panel));
}

fn finish_wide_gate(work: WideGateWork, dot: GatePair) {
    let g = reduction8(dot.gate);
    let u = reduction8(dot.up);
    if work.k_group == 0u {
        for (var i = 0u; i < TILE_ROWS; i++) {
            if work.slots[i] != INVALID_SLOT {
                let slot = work.slots[i];
                store_gate(vec3<u32>(0u, slot / p.slots, slot % p.slots), work.row, vec2<f32>(g[i], u[i]));
            }
        }
    }
}

@compute @workgroup_size(LANES)
fn indexed_gate_wide(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(subgroup_id) wave: u32,
    @builtin(subgroup_size) wave_size: u32,
    @builtin(subgroup_invocation_id) invocation: u32,
) {
    let work = prepare_wide_gate(group, local, wave, wave_size, invocation);
    let dot = q4_gate_up(
        work.bank, work.expert * p.matrices[work.bank].y + work.row,
        work.expert * p.matrices[work.bank + 2u].y + work.row, work.k_group, work.panel_base,
    );
    finish_wide_gate(work, dot);
}

@compute @workgroup_size(LANES)
fn indexed_down(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(subgroup_id) wave: u32,
    @builtin(subgroup_size) wave_size: u32,
    @builtin(subgroup_invocation_id) invocation: u32,
) {
    let tile = routes[0] + group.y * (TILE_ROWS + 1u);
    let expert = routes[tile];
    let bank = u32(expert != 0u);
    let expert_id = max(1u, expert) - 1u;
    let slots = tile_slots(tile);
    let valid = slots != vec4<u32>(INVALID_SLOT);
    let row_words = (p.intermediate / 32u) * WORDS;
    stage_rows(local, select(vec4<u32>(slots.x), slots, valid), row_words, 0u);
    workgroupBarrier();

    let k_group = invocation % 8u;
    let row = group.x * OUTPUT_ROWS + (wave * wave_size + invocation) / 8u;
    let weight_row = expert_id * p.matrices[bank].y + row;
    var dot: vec4<f32>;
    if Q4_DOWN {
        // The Qwen down bank uses the same Q4_K dot as gate. Only the gate
        // component is consumed, so no second weight or accumulation is needed.
        dot = q4_gate_up(bank, weight_row, weight_row, k_group, 0u).gate;
    } else if FIXED_Q6_DOWN {
        dot = q6_down_fixed(bank, weight_row, k_group);
    } else {
        dot = q6_down(bank, weight_row, k_group);
    }
    let value = reduction8(dot);
    if k_group == 0u {
        for (var i = 0u; i < TILE_ROWS; i++) {
            if valid[i] {
                let slot = slots[i];
                store_down(vec3<u32>(0u, slot / p.slots, slot % p.slots), row, value[i]);
            }
        }
    }
}

// Two output channels consume the same four-slot activation vector. Each
// lane keeps the original per-block, per-section FP32 accumulation sequence.
struct Q6RowPair {
    first: vec4<f32>,
    second: vec4<f32>,
}

fn q6_pair_codes(bank: u32, base: u32, group: u32, column: u32, shifted: bool) -> vec4<u32> {
    let half = group / 4u;
    let quarter = group % 4u;
    let lo = q6_contiguous_words(bank, base + half * 16u + (quarter % 2u) * 8u + column, shifted);
    let hi = q6_contiguous_words(bank, base + 32u + half * 8u + column, shifted);
    let q = ((lo >> vec4<u32>((quarter / 2u) * 4u)) & vec4<u32>(0x0f0f0f0fu))
          | (((hi >> vec4<u32>(quarter * 2u)) & vec4<u32>(0x03030303u)) << vec4<u32>(4u));
    // 0..63 + 96 fits a byte, then XOR 128 yields the signed byte q - 32.
    return (q + vec4<u32>(0x60606060u)) ^ vec4<u32>(0x80808080u);
}

fn q6_pair_scales(bank: u32, base: u32, group: u32, shifted: bool) -> vec2<f32> {
    let ds = unpack2x16float(weight_word(bank, base + 52u));
    let d = select(ds.x, ds.y, shifted);
    let byte = group * 2u + select(0u, 2u, shifted);
    let scales = weight_word(bank, base + 48u + byte / 4u) >> ((byte % 4u) * 8u);
    return d * vec2<f32>(signed8(scales & 255u), signed8((scales >> 8u) & 255u));
}

fn q6_pair_block(sum: Q6RowPair, bank: u32, base: u32, group: u32, x: u32, shifted: bool) -> Q6RowPair {
    let next = base + OUTPUT_ROWS * 315u;
    let scale0 = q6_pair_scales(bank, base, group, shifted);
    let scale1 = q6_pair_scales(bank, next, group, shifted);
    let dx = bitcast<vec4<f32>>(panel[x]);
    var value = sum;
    for (var section = 0u; section < 2u; section++) {
        let first = q6_pair_codes(bank, base, group, section * 4u, shifted);
        let second = q6_pair_codes(bank, next, group, section * 4u, shifted);
        var h0 = vec4<i32>(0); var h1 = vec4<i32>(0);
        var m0 = vec4<i32>(0); var m1 = vec4<i32>(0);
        var l0 = vec4<i32>(0); var l1 = vec4<i32>(0);
        for (var k = 0u; k < 4u; k++) {
            let at = x + 2u + section * 4u + k;
            let h = panel[at];
            let m = panel[at + 8u];
            let l = panel[at + 16u];
            h0 += dot4_slots(first[k], h);   h1 += dot4_slots(second[k], h);
            m0 += dot4_slots(first[k], m);   m1 += dot4_slots(second[k], m);
            l0 += dot4_slots(first[k], l);   l1 += dot4_slots(second[k], l);
        }
        value.first += scale0[section] * (combined_dot(h0, m0, l0) * dx);
        value.second += scale1[section] * (combined_dot(h1, m1, l1) * dx);
    }
    return value;
}

@compute @workgroup_size(LANES)
fn indexed_q6_paired_rows(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
    @builtin(subgroup_id) wave: u32,
    @builtin(subgroup_size) wave_size: u32,
    @builtin(subgroup_invocation_id) invocation: u32,
) {
    let tile = routes[0] + group.y * (TILE_ROWS + 1u);
    let expert = routes[tile];
    let bank = u32(expert != 0u);
    let expert_id = max(1u, expert) - 1u;
    let slots = tile_slots(tile);
    let valid = slots != vec4<u32>(INVALID_SLOT);
    stage_rows(local, select(vec4<u32>(slots.x), slots, valid), 48u * WORDS, 0u);
    workgroupBarrier();

    let kg = invocation % 8u;
    let row = group.x * (OUTPUT_ROWS * 2u) + (wave * wave_size + invocation) / 8u;
    let first = (expert_id * 2048u + row) * 315u;
    var dots = Q6RowPair(vec4<f32>(0.0), vec4<f32>(0.0));
    for (var pair = 0u; pair < 3u; pair++) {
        let w = first + pair * 105u;
        let x = (pair * 16u + kg) * PANEL_STRIDE;
        dots = q6_pair_block(dots, bank, w, kg, x, false);
        dots = q6_pair_block(dots, bank, w + 52u, kg, x + 8u * PANEL_STRIDE, true);
    }
    let lower = reduction8(dots.first);
    let upper = reduction8(dots.second);
    if kg == 0u {
        for (var i = 0u; i < TILE_ROWS; i++) {
            if valid[i] {
                let slot = slots[i];
                let address = vec3<u32>(0u, slot / p.slots, slot % p.slots);
                store_down(address, row, lower[i]);
                store_down(address, row + OUTPUT_ROWS, upper[i]);
            }
        }
    }
}
