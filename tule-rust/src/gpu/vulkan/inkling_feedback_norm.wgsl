@group(0) @binding(0) var<storage, read> raw: array<f32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read_write> normalized: array<f32>;

// The raw current/message planes also feed the post-projection residual blend.
// Only the down projection expects adjacent current/message rows per token.
@compute @workgroup_size(128)
fn normalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = arrayLength(&raw);
    if i >= n { return; }
    let width = n / arrayLength(&scales);
    let row = i / width;
    let input = (row & 1u) * (n / 2u) + (row / 2u) * width + i % width;
    normalized[i] = raw[input] * scales[row];
}
