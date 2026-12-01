// A wave keeps exactly two candidates per lane for the 64-expert router.
fn take_router_pick(lane: u32, keys: ptr<function, vec2<u32>>, probs: vec2<f32>) -> Pick {
    let best = better(Candidate(lane, (*keys).x), Candidate(lane + 32u, (*keys).y));
    let score = subgroupMax(best.score);
    let expert = subgroupMin(select(INVALID_ID, best.id, best.score == score));
    let owns_low = expert == lane;
    let owns_high = expert == lane + 32u;
    let probability = subgroupAdd(select(0.0, probs.x, owns_low) + select(0.0, probs.y, owns_high));
    if owns_low { (*keys).x = 0u; }
    if owns_high { (*keys).y = 0u; }
    return Pick(expert, probability);
}

fn sort_router_picks(a: ptr<function, Pick>, b: ptr<function, Pick>) {
    if (*b).expert < (*a).expert {
        let small = *b;
        *b = *a;
        *a = small;
    }
}

@compute @workgroup_size(32)
fn route_64(@builtin(workgroup_id) group: vec3<u32>,
             @builtin(local_invocation_index) lane: u32) {
    let row = group.x * 64u + lane;
    let low = input[row];
    let high = input[row + 32u];
    let low_bias = extra[lane];
    let high_bias = extra[lane + 32u];
    let valid = vec2<bool>(finite(low) && finite(low_bias), finite(high) && finite(high_bias));
    if !all(valid) { atomicOr(&status, 1u); }
    let probability = vec2<f32>(1.0) / (vec2<f32>(1.0) +
        exp(-select(vec2<f32>(0.0), vec2<f32>(low, high), valid)));
    let biased = probability + select(vec2<f32>(0.0), vec2<f32>(low_bias, high_bias), valid);
    var keys = vec2<u32>(ordered(biased.x), ordered(biased.y));
    var a = take_router_pick(lane, &keys, probability);
    var b = take_router_pick(lane, &keys, probability);
    var c = take_router_pick(lane, &keys, probability);
    var d = take_router_pick(lane, &keys, probability);

    if lane == 0u {
        let sum = ((a.weight + b.weight) + c.weight) + d.weight;
        let denominator = select(1.0, max(sum, 0.00006103515625), p.normalize != 0u);
        sort_router_picks(&a, &b);
        sort_router_picks(&c, &d);
        sort_router_picks(&a, &c);
        sort_router_picks(&b, &d);
        sort_router_picks(&b, &c);
        let first = group.x * 5u;
        picks[first] = Pick(0u, 1.0);
        picks[first + 1u] = Pick(a.expert, (a.weight / denominator) * p.router_scale);
        picks[first + 2u] = Pick(b.expert, (b.weight / denominator) * p.router_scale);
        picks[first + 3u] = Pick(c.expert, (c.weight / denominator) * p.router_scale);
        picks[first + 4u] = Pick(d.expert, (d.weight / denominator) * p.router_scale);
    }
}
