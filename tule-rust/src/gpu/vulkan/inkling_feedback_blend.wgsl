@group(0) @binding(0) var<storage, read> raw_pair: array<f32>;
@group(0) @binding(1) var<storage, read> gain: array<f32>;
@group(0) @binding(2) var<storage, read> forget: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(128)
fn blend(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = arrayLength(&output);
    if i < n {
        let current = raw_pair[i];
        output[i] = (current - tanh(forget[i]) * current) + tanh(gain[i]) * raw_pair[n + i];
    }
}
