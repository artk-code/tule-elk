// Projection rows are token-major within each plane. Only the Q and relative
// planes are bound, so the following sink and gate planes stay intact.
@group(0) @binding(0) var<storage, read_write> projected: array<f32>;
@group(0) @binding(1) var<storage, read> parameters: array<f32>;
var<workgroup> squares: array<f32, 128>;
var<workgroup> factor: f32;

@compute @workgroup_size(128)
fn clip_heads(
    @builtin(local_invocation_index) lane: u32,
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) groups: vec3<u32>,
) {
    let relative = group.z == 1u;
    let width = select(128u, 16u, relative);
    let heads = groups.x;
    let rows = heads * groups.y;
    let row = group.y * heads + group.x;
    let offset = select(0u, rows * 128u, relative) + row * width;
    let gain = 2u + select(0u, heads * 128u, relative) + group.x * width;
    var gained = 0.0;
    if lane < width {
        gained = projected[offset + lane] * parameters[gain + lane];
        squares[lane] = gained * gained;
    }
    workgroupBarrier();
    if lane == 0u {
        // Rust dot() adds separately rounded squares in increasing column order.
        var total = 0.0;
        for (var col = 0u; col < width; col++) {
            total += squares[col];
        }
        let denominator = corrected_sqrt(total) + 1e-6;
        factor = min(1.0, corrected_div(parameters[group.z], denominator));
    }
    workgroupBarrier();
    if lane < width {
        projected[offset + lane] = gained * factor;
    }
}
