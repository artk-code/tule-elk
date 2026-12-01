// Score the 64 router rows in small tiles so one prompt batch occupies more workgroups.
@group(0) @binding(0) var<storage, read> router_weight_vectors: array<vec4<f32>>;

override ORDERED_ROUTER_FMA: bool = false;

fn router_accumulate_quad(acc: f32, w: vec4<f32>, x: vec4<f32>) -> f32 {
    if ORDERED_ROUTER_FMA {
        let a = fma(w.x, x.x, acc);
        let b = fma(w.y, x.y, a);
        let c = fma(w.z, x.z, b);
        return fma(w.w, x.w, c);
    }
    var sum = acc + w.x * x.x;
    sum += w.y * x.y;
    sum += w.z * x.z;
    return sum + w.w * x.w;
}

const ROUTER_K_VECTORS: u32 = 32u;
// A padded row pitch separates the banks for lanes reading the same column.
const ROUTER_PITCH: u32 = ROUTER_K_VECTORS + 1u;
var<workgroup> router_tile_weights: array<vec4<f32>, 8u * ROUTER_PITCH>;
var<workgroup> router_tile_inputs: array<vec4<f32>, 8u * ROUTER_PITCH>;

@compute @workgroup_size(8, 8, 1)
fn matmul_glm_router_tile(@builtin(local_invocation_id) local: vec3<u32>,
                          @builtin(workgroup_id) group: vec3<u32>) {
    let lane = local.y * 8u + local.x;
    let row_base = group.x * 8u;
    let token_base = group.y * 8u;
    let vectors = p.width / 4u;
    let input_stride = p.input_stride / 4u;
    var sum = 0.0;
    for (var base = 0u; base < vectors; base += ROUTER_K_VECTORS) {
        for (var i = lane; i < 8u * ROUTER_K_VECTORS; i += 64u) {
            let row = i / ROUTER_K_VECTORS;
            let col = i % ROUTER_K_VECTORS;
            let at = row * ROUTER_PITCH + col;
            router_tile_weights[at] = router_weight_vectors[(row_base + row) * vectors + base + col];
            var x = vec4<f32>(0.0);
            if token_base + row < p.batch {
                x = input_vectors[(token_base + row) * input_stride + base + col];
            }
            router_tile_inputs[at] = x;
        }
        workgroupBarrier();
        for (var k = 0u; k < ROUTER_K_VECTORS; k += 8u) {
            let wi = local.x * ROUTER_PITCH + k;
            let xi = local.y * ROUTER_PITCH + k;
            sum = router_accumulate_quad(sum, router_tile_weights[wi + 0u], router_tile_inputs[xi + 0u]);
            sum = router_accumulate_quad(sum, router_tile_weights[wi + 1u], router_tile_inputs[xi + 1u]);
            sum = router_accumulate_quad(sum, router_tile_weights[wi + 2u], router_tile_inputs[xi + 2u]);
            sum = router_accumulate_quad(sum, router_tile_weights[wi + 3u], router_tile_inputs[xi + 3u]);
            sum = router_accumulate_quad(sum, router_tile_weights[wi + 4u], router_tile_inputs[xi + 4u]);
            sum = router_accumulate_quad(sum, router_tile_weights[wi + 5u], router_tile_inputs[xi + 5u]);
            sum = router_accumulate_quad(sum, router_tile_weights[wi + 6u], router_tile_inputs[xi + 6u]);
            sum = router_accumulate_quad(sum, router_tile_weights[wi + 7u], router_tile_inputs[xi + 7u]);
        }
        workgroupBarrier();
    }
    let token = token_base + local.y;
    if token < p.batch {
        outputs[token * p.height + row_base + local.x] = sum;
    }
}


// Single-token specialization. Each workgroup owns one scalar dot so all
// columns retain their original FMA order; its 32 lanes stage contiguous rows.
var<workgroup> single_weights: array<vec4<f32>, 64>;
var<workgroup> single_input: array<vec4<f32>, 64>;

@compute @workgroup_size(32)
fn inkling_ordered_single(@builtin(local_invocation_index) lane: u32,
                          @builtin(workgroup_id) group: vec3<u32>) {
    let row = group.x;
    let width = p.width / 4u;
    var sum = 0.0;
    for (var base = 0u; base < width; base += 64u) {
        let start = row * width + base + lane;
        single_weights[lane] = router_weight_vectors[start];
        single_weights[32u + lane] = router_weight_vectors[start + 32u];
        single_input[lane] = input_vectors[base + lane];
        single_input[32u + lane] = input_vectors[base + lane + 32u];
        workgroupBarrier();
        if lane == 0u {
            for (var k = 0u; k < 64u; k += 4u) {
                sum = router_accumulate_quad(sum, single_weights[k], single_input[k]);
                sum = router_accumulate_quad(sum, single_weights[k+1u], single_input[k+1u]);
                sum = router_accumulate_quad(sum, single_weights[k+2u], single_input[k+2u]);
                sum = router_accumulate_quad(sum, single_weights[k+3u], single_input[k+3u]);
            }
        }
        workgroupBarrier();
    }
    if lane == 0u { outputs[row] = sum; }
}
