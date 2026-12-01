// Qwen3-30B-A3B. The eight routes are stored in descending probability
// order. An equal probability selects the lower expert ID, as on the CPU.
struct Step {
    batch: u32, start: u32, embedding: u32, kv_width: u32,
    heads: u32, kv_heads: u32, head_dim: u32, intermediate: u32,
}
struct Pick { expert: u32, weight: f32 }
@group(0) @binding(0) var<uniform> step: Step;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> picks: array<Pick>;
@group(0) @binding(3) var<storage, read_write> routes: array<u32>;
@group(0) @binding(4) var<storage, read_write> args: array<u32>;
@group(0) @binding(5) var<storage, read> products: array<f32>;
@group(0) @binding(6) var<storage, read_write> hidden: array<f32>;

override GATE_ROWS: u32 = 4u;
override DOWN_ROWS: u32 = 4u;
override TILE_SLOTS: u32 = 4u;
const EXPERTS = 128u;
const TOP = 8u;
var<workgroup> scores: array<f32, EXPERTS>;
var<workgroup> denominator: f32;

// One subgroup owns a token. Keep four candidates per lane and reduce the
// winning score and then ID across lanes, preserving the lower-ID tie break.
@compute @workgroup_size(32)
fn top_eight(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) wg: vec3<u32>) {
    var values: array<f32, 4>;
    var finite = true;
    var local_max = -3.402823466e38;
    for (var i = 0u; i < 4u; i++) {
        let v = logits[wg.x * EXPERTS + 32u * i + lane];
        finite = finite && (bitcast<u32>(v) & 0x7f800000u) != 0x7f800000u;
        local_max = max(local_max, v);
        values[i] = v;
    }
    let peak = subgroupMax(local_max);
    let valid = subgroupAll(finite);
    for (var i = 0u; i < 4u; i++) {
        values[i] = exp(values[i] - peak);
        scores[32u * i + lane] = values[i];
    }
    workgroupBarrier();
    // Match the original probability normalization and rounding before ranking.
    if lane == 0u {
        var sum = 0.0;
        for (var i = 0u; i < EXPERTS; i++) { sum += scores[i]; }
        denominator = sum;
    }
    workgroupBarrier();
    for (var i = 0u; i < 4u; i++) { values[i] /= denominator; }
    var kept = 0.0;
    var chosen = 0u;
    var weight = 0.0;
    for (var k = 0u; k < TOP; k++) {
        var local_id = lane;
        var best = values[0];
        for (var i = 1u; i < 4u; i++) {
            if values[i] > best { best = values[i]; local_id = 32u * i + lane; }
        }
        let prob = subgroupMax(best);
        let id = subgroupMin(select(0xffffffffu, local_id, best == prob));
        if lane == k { chosen = id; weight = prob; }
        if local_id == id { values[local_id / 32u] = -1.0; }
        kept += prob;
    }
    if lane < TOP {
        picks[wg.x * TOP + lane] = Pick(select(lane, chosen, valid),
            select(bitcast<f32>(0x7fc00000u), weight / max(kept, 1.0/16384.0), valid));
    }
}

var<workgroup> tile_counts: array<u32, EXPERTS>;
// Each lane owns one expert. It emits disjoint slot tiles for the
// existing grouped gate and down kernels, which reserve tile expert ID 0.
@compute @workgroup_size(128)
fn group_routes(@builtin(local_invocation_index) expert: u32) {
    let first = 1u + expert * step.batch;
    var count = 0u;
    for (var token=0u; token<step.batch; token++) {
        for (var k=0u; k<TOP; k++) {
            let slot = token * TOP + k;
            if picks[slot].expert == expert {
                routes[first + count] = slot;
                count++;
                break;
            }
        }
    }
    tile_counts[expert] = (count + TILE_SLOTS - 1u) / TILE_SLOTS;
    workgroupBarrier();
    var tile = 0u;
    for (var i=0u; i<expert; i++) { tile += tile_counts[i]; }
    let base = 1u + EXPERTS * step.batch;
    for (var i=0u; i<count; i+=TILE_SLOTS) {
        let dst = base + tile * (1u + TILE_SLOTS);
        routes[dst] = expert + 1u;
        for (var j=0u; j<TILE_SLOTS; j++) {
            var slot = 0xffffffffu;
            if i+j < count { slot = routes[first+i+j]; }
            routes[dst+j+1u] = slot;
        }
        tile++;
    }
    if expert == EXPERTS-1u {
        routes[0] = base;
        args[0] = step.intermediate / GATE_ROWS;
        args[1] = tile;
        args[2] = 1u;
        args[3] = step.embedding / DOWN_ROWS;
        args[4] = tile;
        args[5] = 1u;
    }
}

@compute @workgroup_size(128)
fn add_routed(@builtin(global_invocation_id) id: vec3<u32>) {
    let column = id.x;
    if column >= step.embedding { return; }
    var total = 0.0;
    for (var k=0u; k<TOP; k++) {
        total += products[(id.y * TOP + k) * step.embedding + column];
    }
    hidden[id.y * step.embedding + column] += total;
}
