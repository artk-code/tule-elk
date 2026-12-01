@group(0) @binding(0) var<storage, read> message: array<f32>;
@group(0) @binding(1) var<storage, read> scales: array<f32>;
@group(0) @binding(2) var<storage, read_write> normalized: array<f32>;
@group(0) @binding(3) var<storage, read> current: array<f32>;
@compute @workgroup_size(128)
fn normalize(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = arrayLength(&current) * 2u;
    if i >= n { return; }
    let width = n / arrayLength(&scales);
    let row = i / width;
    let at = (row / 2u) * width + i % width;
    var value: f32;
    if (row & 1u) == 0u { value = current[at]; } else { value = message[at]; }
    normalized[i] = value * scales[row];
}
