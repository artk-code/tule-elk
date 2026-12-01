// Each selected rank gets a unique destination slot before grouping by expert.
// The products later restore rank order by addressing outputs with that slot.
struct Controls { header: array<u32,12>, routes: array<Route> }
struct Plan {
    bias: array<f32,128>,
    counts: array<atomic<u32>,128>,
    offsets: array<u32,128>,
    temporary: array<Route>,
}
@group(0) @binding(0) var<storage,read> logits: array<f32>;
@group(0) @binding(1) var<storage,read_write> p: Controls;
@group(0) @binding(2) var<storage,read_write> plan: Plan;
@group(0) @binding(3) var<storage,read_write> indirect: array<u32>;
@compute @workgroup_size(128)
fn choose(@builtin(local_invocation_index) id: u32, @builtin(workgroup_id) group: vec3<u32>) {
    let token = group.x;
    select_top_eight(id, logits[token * 128u + id], plan.bias[id]);
    if id < 8u {
        let route = ranked_route(token, id, bitcast<f32>(p.header[10]));
        if p.header[11] == 0u {
            p.routes[route.slot] = route;
        } else {
            // Only the within-expert packing order depends on scheduling. Scatter
            // restores the original token/rank slot for the weighted reduction.
            let local_slot = atomicAdd(&plan.counts[route.bank], 1u);
            plan.temporary[route.slot] = Route(route.bank, token, local_slot, route.weight);
        }
    }
}
@compute @workgroup_size(128)
fn layout_tiles(@builtin(local_invocation_index) expert:u32) {
    let rows = p.header[11];
    let mask = rows - 1u;
    var start = 0u;
    for(var i=0u; i<expert; i++) {
        start += (atomicLoad(&plan.counts[i]) + mask) & ~mask;
    }
    let count = atomicLoad(&plan.counts[expert]);
    let padded = (count + mask) & ~mask;
    plan.offsets[expert] = start;
    for(var i=count; i<padded; i++) { p.routes[start+i] = Route(expert,0xffffffffu,0u,0.0); }
    if expert == 127u {
        let tiles = (start+padded)/rows;
        indirect[0]=(p.header[1]+31u)/32u; indirect[1]=tiles; indirect[2]=1u;
        // The large cooperative IQ4 tiles compute 64 output columns on the down projection.
        let down_columns = select(32u, 64u, rows >= 16u && p.header[2] == 20u);
        indirect[3]=(p.header[0]+down_columns-1u)/down_columns; indirect[4]=tiles; indirect[5]=1u;
    }
}
@compute @workgroup_size(128)
fn scatter(@builtin(global_invocation_id) gid:vec3<u32>) {
    let slot=gid.x;
    if slot < p.header[9]*8u {
        let r = plan.temporary[slot];
        p.routes[plan.offsets[r.bank]+r.slot] = Route(r.bank,r.token,slot,r.weight);
    }
}
