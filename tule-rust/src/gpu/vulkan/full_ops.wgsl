// The full GLM graph exchanges token IDs or requested results with the host.
// Router choices and residuals never leave storage buffers between layers.
struct Shape {
    embedding: u32,
    batch: u32,
    experts: u32,
    expert_top: u32,
    normalize: u32,
    vocab: u32,
    router_scale: f32,
    epsilon: f32,
}

struct Pick {
    expert: u32,
    weight: f32,
}

struct Candidate {
    id: u32,
    score: u32,
}

struct CompactLogits {
    count: atomic<u32>,
    entries: array<vec2<u32>>,
}

@group(0) @binding(0) var<uniform> p: Shape;
@group(0) @binding(1) var<storage, read> input: array<f32>;
@group(0) @binding(2) var<storage, read> extra: array<f32>;
@group(0) @binding(3) var<storage, read_write> dest: array<f32>;
@group(0) @binding(4) var<storage, read_write> picks: array<Pick>;
@group(0) @binding(5) var<storage, read_write> status: atomic<u32>;
@group(0) @binding(6) var<storage, read_write> candidates: array<Candidate>;
@group(0) @binding(7) var<storage, read_write> selected_token: array<u32>;
@group(0) @binding(8) var<storage, read_write> attention_step: array<u32>;
@group(0) @binding(9) var<storage, read_write> compact: CompactLogits;

const LANES: u32 = 128u;
const MAX_EXPERTS: u32 = 256u;
const ARGMAX_TILE: u32 = 1024u;
const INVALID_ID: u32 = 0xffffffffu;
var<workgroup> probabilities: array<f32, MAX_EXPERTS>;
var<workgroup> expert_scores: array<u32, MAX_EXPERTS>;
var<workgroup> maxima: array<Candidate, LANES>;
var<workgroup> sums: array<f32, LANES>;
var<workgroup> compact_count: atomic<u32>;
var<workgroup> compact_offset: u32;

fn finite(value: f32) -> bool {
    return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

fn ordered(value: f32) -> u32 {
    let bits = bitcast<u32>(value);
    return select(bits ^ 0x80000000u, ~bits, (bits & 0x80000000u) != 0u);
}

fn better(a: Candidate, b: Candidate) -> Candidate {
    if b.score > a.score || (b.score == a.score && b.id < a.id) {
        return b;
    }
    return a;
}

fn best_in_group(lane: u32, current: Candidate) -> Candidate {
    maxima[lane] = current;
    workgroupBarrier();
    for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {
        if lane < stride { maxima[lane] = better(maxima[lane], maxima[lane + stride]); }
        workgroupBarrier();
    }
    let best = maxima[0];
    workgroupBarrier();
    return best;
}

fn store_sorted_picks(first: u32, sum: f32) {
    let denom = select(1.0, max(sum, 0.00006103515625), p.normalize != 0u);
    picks[first] = Pick(0u, 1.0);
    // Retain ascending expert IDs for the weighted accumulation.
    for (var slot = 1u; slot <= p.expert_top; slot++) {
        var pick = picks[first + slot];
        pick.weight = (pick.weight / denom) * p.router_scale;
        var dest_slot = slot;
        while dest_slot > 1u && picks[first + dest_slot - 1u].expert > pick.expert {
            picks[first + dest_slot] = picks[first + dest_slot - 1u];
            dest_slot--;
        }
        picks[first + dest_slot] = pick;
    }
}

@compute @workgroup_size(128)
fn route(@builtin(workgroup_id) group: vec3<u32>,
         @builtin(local_invocation_index) lane: u32) {
    let token = group.x;
    let first = token * (p.expert_top + 1u);
    for (var expert = lane; expert < p.experts; expert += LANES) {
        let logit = input[token * p.experts + expert];
        let valid = finite(logit) && finite(extra[expert]);
        if !valid { atomicOr(&status, 1u); }
        let probability = 1.0 / (1.0 + exp(-select(0.0, logit, valid)));
        probabilities[expert] = probability;
        expert_scores[expert] = ordered(probability + select(0.0, extra[expert], valid));
    }
    workgroupBarrier();
    var sum = 0.0;
    for (var slot = 1u; slot <= p.expert_top; slot++) {
        var local = Candidate(INVALID_ID, 0u);
        for (var expert = lane; expert < p.experts; expert += LANES) {
            let score = expert_scores[expert];
            if score != 0u { local = better(local, Candidate(expert, score)); }
        }
        let best = best_in_group(lane, local);
        if lane == 0u {
            let probability = probabilities[best.id];
            picks[first + slot] = Pick(best.id, probability);
            sum += probability;
            expert_scores[best.id] = 0u;
        }
        workgroupBarrier();
    }
    if lane == 0u { store_sorted_picks(first, sum); }
}

@compute @workgroup_size(128)
fn add_dense(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i < p.embedding * p.batch {
        let hidden = (dest[i] + input[i]) + extra[i];
        if !finite(hidden) { atomicOr(&status, 1u); }
        dest[i] = hidden;
    }
}

fn routed_hidden(token: u32, column: u32) -> f32 {
    let i = token * p.embedding + column;
    let first = token * (p.expert_top + 1u) * p.embedding + column;
    var sum = extra[first];
    for (var slot = 1u; slot <= p.expert_top; slot++) {
        sum += extra[first + slot * p.embedding];
    }
    return (dest[i] + input[i]) + sum;
}

@compute @workgroup_size(128)
fn add_experts(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x < p.embedding && id.y < p.batch {
        let hidden = routed_hidden(id.y, id.x);
        if !finite(hidden) { atomicOr(&status, 1u); }
        dest[id.y * p.embedding + id.x] = hidden;
    }
}

@compute @workgroup_size(128)
fn normalize_last(@builtin(local_invocation_index) lane: u32) {
    let first = (p.batch - 1u) * p.embedding;
    var squares = 0.0;
    for (var i = lane; i < p.embedding; i += LANES) {
        let v = input[first + i];
        if !finite(v) { atomicOr(&status, 1u); }
        squares += v * v;
    }
    sums[lane] = squares;
    workgroupBarrier();
    for (var stride = LANES / 2u; stride > 0u; stride /= 2u) {
        if lane < stride { sums[lane] += sums[lane + stride]; }
        workgroupBarrier();
    }
    let scale = 1.0 / sqrt(sums[0] / f32(p.embedding) + p.epsilon);
    for (var i = lane; i < p.embedding; i += LANES) {
        let value = input[first + i] * scale * extra[i];
        if !finite(value) { atomicOr(&status, 1u); }
        dest[i] = value;
    }
}

@compute @workgroup_size(128)
fn best_logits(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(local_invocation_index) lane: u32) {
    let first = group.x * ARGMAX_TILE;
    let end = min(first + ARGMAX_TILE, p.vocab);
    var best = Candidate(INVALID_ID, 0u);
    for (var i = first + lane; i < end; i += LANES) {
        let value = input[i];
        if finite(value) {
            // The CPU sampler adds +0.0 for an unset token bias.
            best = better(best, Candidate(i, ordered(select(value, 0.0, value == 0.0))));
        } else {
            atomicOr(&status, 1u);
        }
    }
    let winner = best_in_group(lane, best);
    if lane == 0u { candidates[group.x] = winner; }
}

@compute @workgroup_size(128)
fn finish_greedy(@builtin(local_invocation_index) lane: u32) {
    let count = (p.vocab + ARGMAX_TILE - 1u) / ARGMAX_TILE;
    var best = Candidate(INVALID_ID, 0u);
    for (var i = lane; i < count; i += LANES) { best = better(best, candidates[i]); }
    let winner = best_in_group(lane, best);
    if lane == 0u {
        selected_token[0] = select(winner.id, INVALID_ID, atomicLoad(&status) != 0u);
        // Prepare the next single-token graph, including after a prompt batch.
        let batch = attention_step[0];
        let position = attention_step[6] + batch;
        let tiles = (position + 16u) / 16u;
        let max_shards = clamp(1024u / attention_step[1], 1u, 64u);
        let tiles_target = max(attention_step[13], 1u);
        let preferred = min((tiles + tiles_target - 1u) / tiles_target, max_shards);
        var tiles_per_shard = (tiles + preferred - 1u) / preferred;
        let long_decode_limit = attention_step[14];
        if tiles_per_shard > 4u && tiles <= long_decode_limit * 4u {
            tiles_per_shard = 4u;
        }
        attention_step[0] = 1u;
        attention_step[6] = position;
        attention_step[7] = (tiles + tiles_per_shard - 1u) / tiles_per_shard;
        attention_step[8] = tiles_per_shard * 16u;
        attention_step[12] += batch * attention_step[5];
    }
}

@compute @workgroup_size(128)
fn compact_logits(@builtin(global_invocation_id) invocation: vec3<u32>,
                  @builtin(local_invocation_index) lane: u32) {
    let best = selected_token[0];
    if lane == 0u {
        atomicStore(&compact_count, 0u);
    }
    workgroupBarrier();

    let token = invocation.x;
    var index = INVALID_ID;
    var value = 0.0;
    if token < p.vocab && best < p.vocab {
        value = input[token];
        let temperature = bitcast<f32>(attention_step[15]);
        // After the largest weight (1.0), exp(-20) is too small to
        // change even the smallest possible positive f32 cumulative sum.
        // Keep headroom for device rounding at the filter boundary.
        if (value - input[best]) / temperature >= -20.0 {
            index = atomicAdd(&compact_count, 1u);
        }
    }
    workgroupBarrier();
    if lane == 0u {
        let count = atomicLoad(&compact_count);
        compact_offset = 0u;
        if count != 0u {
            compact_offset = atomicAdd(&compact.count, count);
        }
    }
    workgroupBarrier();
    if index != INVALID_ID && compact_offset + index < arrayLength(&compact.entries) {
        compact.entries[compact_offset + index] = vec2<u32>(token, bitcast<u32>(value));
    }
}
