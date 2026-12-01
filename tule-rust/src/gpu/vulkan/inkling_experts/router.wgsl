// One 128-lane workgroup selects the ordered top eight for one Inkling token.
struct Route { bank: u32, token: u32, slot: u32, weight: f32 }

var<workgroup> scores: array<u32, 128>;
var<workgroup> probabilities: array<u32, 128>;
var<workgroup> selected: array<u32, 8>;

fn select_top_eight(id: u32, logit: f32, bias: f32) {
    let probability = router_probability(logit);
    probabilities[id] = probability;
    // Keep the host's f32::total_cmp ordering on biased scores, then lowest ID.
    let bits = router_add(probability, bitcast<u32>(bias));
    let score = select(bits ^ 0x80000000u, ~bits, (bits >> 31u) != 0u);
    scores[id] = score;
    workgroupBarrier();

    var rank = 0u;
    for (var j = 0u; j < 128u; j++) {
        if scores[j] > score || (scores[j] == score && j < id) { rank++; }
    }
    if rank < 8u { selected[rank] = id; }
    workgroupBarrier();
}

fn ranked_route(token: u32, rank: u32, scale: f32) -> Route {
    // The bias only affects selection. Sum the original probabilities in rank order.
    var mass = 0u;
    for (var j = 0u; j < 8u; j++) { mass = router_add(mass, probabilities[selected[j]]); }
    let expert = selected[rank];
    let weight = router_weight(probabilities[expert], router_add(mass, bitcast<u32>(1e-20f)), scale);
    return Route(expert, token, token * 8u + rank, weight);
}
