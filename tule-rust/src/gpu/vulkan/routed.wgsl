struct Shape {
    input_width: u32,
    output_width: u32,
    tokens: u32,
    rows: u32,
    ranked: u32,
}

@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read> routes: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> p: Shape;

@compute @workgroup_size(128)
fn gather(@builtin(global_invocation_id) item: vec3<u32>) {
    let column = item.x;
    let row = item.y;
    if column < p.input_width && row < p.rows {
        let dest = routes[row * 4u];
        let token = routes[row * 4u + 1u];
        output[dest + column] = source[token * p.input_width + column];
    }
}

// Store each F32 product before the ordered sum. This keeps a multiply-add
// contraction from changing a near-tied route in a later layer.
@compute @workgroup_size(128)
fn scale_experts(@builtin(global_invocation_id) item: vec3<u32>) {
    let column = item.x;
    let row = item.y;
    if column < p.output_width && (p.ranked != 0u || row >= p.tokens) && row < p.rows {
        let offset = routes[row * 4u + 2u] + column;
        output[offset] *= bitcast<f32>(routes[row * 4u + 3u]);
    }
}

@compute @workgroup_size(128)
fn combine(@builtin(global_invocation_id) item: vec3<u32>) {
    let column = item.x;
    let token = item.y;
    if column < p.output_width && token < p.tokens {
        let offset = token * p.output_width + column;
        var value = 0.0;
        if p.ranked == 0u { value = source[offset]; }
        let end = routes[token + 1u];
        for (var i = routes[token]; i < end; i += 1u) {
            value += source[routes[i] + column];
        }
        output[offset] = value;
    }
}
