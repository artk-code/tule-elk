// One lane owns one embedding coordinate. Each selected contribution has
// already been weighted by its router probability.
struct Tail {
    width: u32,
    ranks: u32,
    taps: u32,
    history: u32,
    scale: f32,
    data: array<f32>,
}
@group(0) @binding(0) var<storage, read> weighted: array<f32>;
@group(0) @binding(1) var<storage, read> tail: Tail;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;

@group(0) @binding(3) var<storage, read> weights: array<f32>;

@compute @workgroup_size(128)
fn combine_residual(@builtin(global_invocation_id) id: vec3<u32>) {
    let col = id.x;
    if col >= tail.width { return; }
    var raw = 0.0;
    for (var rank = 0u; rank < tail.ranks; rank++) {
        raw += weighted[rank * tail.width + col];
    }
    // The residual precedes oldest-to-newest history in the dynamic input.
    var value = raw * weights[(tail.taps - 1u) * tail.width + col];
    for (var row = 0u; row < tail.history; row++) {
        let old = tail.data[(1u + row) * tail.width + col];
        let weight = weights[(tail.taps - 1u - tail.history + row) * tail.width + col];
        value += old * weight;
    }
    result[col] = tail.data[col] + (value + raw) * tail.scale;
    result[tail.width + col] = raw;
}
