// The two projections share one 64-element gate. Blend each result before it
// leaves the workgroup, so neither expanded branch needs a storage buffer.
@group(0) @binding(0) var<storage, read> gain: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> forget: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gates: array<vec4<f32>>;

@group(0) @binding(4) var<storage, read_write> output: array<f32>;

var<workgroup> g: array<vec4<f32>, 32u * 17u>;
var<workgroup> f: array<vec4<f32>, 32u * 17u>;
var<workgroup> x: array<vec4<f32>, 16u * 17u>;

@compute @workgroup_size(16, 8)
fn expand(@builtin(local_invocation_id) id: vec3<u32>, @builtin(workgroup_id) group: vec3<u32>) {
    let lane = id.y * 16u + id.x;
    let batch = arrayLength(&gates) / 16u;
    let width = arrayLength(&gain) / 16u;
    let row = group.x * 32u;
    let token = group.y * 16u;
    for (var j = lane; j < 512u; j += 128u) {
        let r = j / 16u;
        let k = j % 16u;
        g[r * 17u + k] = gain[(row + r) * 16u + k];
        f[r * 17u + k] = forget[(row + r) * 16u + k];
    }
    for (var j = lane; j < 256u; j += 128u) {
        let t = j / 16u;
        let k = j % 16u;
        var v = vec4<f32>(0);
        if token + t < batch { v = gates[(token + t) * 16u + k]; }
        x[t * 17u + k] = v;
    }
    workgroupBarrier();
    var gs = vec4<f32>(0);
    var fs = vec4<f32>(0);
    for (var j = 0u; j < 16u; j++) {
        let a = g[id.x * 17u + j];
        let b = g[(id.x + 16u) * 17u + j];
        let c = f[id.x * 17u + j];
        let d = f[(id.x + 16u) * 17u + j];
        let left = x[id.y * 17u + j];
        let right = x[(id.y + 8u) * 17u + j];
        for (var k = 0u; k < 4u; k++) {
            let v = vec4<f32>(left[k], left[k], right[k], right[k]);
            gs += vec4<f32>(a[k], b[k], a[k], b[k]) * v;
            fs += vec4<f32>(c[k], d[k], c[k], d[k]) * v;
        }
    }
    gs = tanh(gs);
    fs = tanh(fs);
    let n = arrayLength(&output);
    for (var k = 0u; k < 4u; k++) {
        let t = token + id.y + (k / 2u) * 8u;
        let at = t * width + row + id.x + (k % 2u) * 16u;
        if t < batch {
            let cur = current_at(at);
            output[at] = (cur - fs[k] * cur) + gs[k] * message_at(at, n);
        }
    }
}
