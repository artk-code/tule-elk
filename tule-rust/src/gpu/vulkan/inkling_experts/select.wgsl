struct Controls { header: array<u32,12>, routes: array<Route,8>, bias: array<f32,128> }
@group(0) @binding(0) var<storage,read> logits: array<f32>;
@group(0) @binding(1) var<storage,read_write> p: Controls;
@compute @workgroup_size(128)
fn select_experts(@builtin(local_invocation_index) id: u32) {
    select_top_eight(id, logits[id], p.bias[id]);
    if id < 8u {
        p.routes[id] = ranked_route(0u, id, bitcast<f32>(p.header[10]));
    }
}
