// One subgroup owns the token and keeps each lane's candidates in registers.
// Keep exactly the same biased sigmoid score, stable tie break and weights.
const ROUTE_LANES: u32 = 32u;
const EXPERTS_PER_LANE: u32 = MAX_EXPERTS / ROUTE_LANES;

@compute @workgroup_size(32)
fn route_subgroup(@builtin(workgroup_id) group: vec3<u32>,
                  @builtin(local_invocation_index) lane: u32) {
    let first = group.x * (p.expert_top + 1u);
    var local_probs: array<f32, EXPERTS_PER_LANE>;
    var local_keys: array<u32, EXPERTS_PER_LANE>;
    for (var i = 0u; i < EXPERTS_PER_LANE; i++) {
        let expert = i * ROUTE_LANES + lane;
        if expert < p.experts {
            let logit = input[group.x * p.experts + expert];
            let valid = finite(logit) && finite(extra[expert]);
            if !valid { atomicOr(&status, 1u); }
            let probability = 1.0 / (1.0 + exp(-select(0.0, logit, valid)));
            local_probs[i] = probability;
            local_keys[i] = ordered(probability + select(0.0, extra[expert], valid));
        }
    }
    var sum = 0.0;
    for (var slot = 1u; slot <= p.expert_top; slot++) {
        var best = Candidate(INVALID_ID, 0u);
        for (var i = 0u; i < EXPERTS_PER_LANE; i++) {
            let key = local_keys[i];
            if key != 0u { best = better(best, Candidate(i * ROUTE_LANES + lane, key)); }
        }
        let score = subgroupMax(best.score);
        let expert = subgroupMin(select(INVALID_ID, best.id, best.score == score));
        let owner = best.id == expert;
        var local_probability = 0.0;
        if owner {
            let i = expert / ROUTE_LANES;
            local_probability = local_probs[i];
            local_keys[i] = 0u;
        }
        let probability = subgroupAdd(local_probability);
        if lane == 0u {
            picks[first + slot] = Pick(expert, probability);
            sum += probability;
        }
    }
    if lane == 0u { store_sorted_picks(first, sum); }
}
