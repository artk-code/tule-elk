// Shared immutable geometry for the resident expert-bank kernels.
struct Experts {
    // width, rows per expert, row bytes, quantization kind
    matrices: array<vec4<u32>, 4>,
    slots: u32,
    intermediate: u32,
    embedding: u32,
    _padding: u32,
}
struct Pick {
    expert: u32,
    weight: f32,
}

@group(0) @binding(5) var<storage, read_write> outputs: array<f32>;
@group(0) @binding(6) var<storage, read> picks: array<Pick>;
@group(0) @binding(7) var<storage, read> p: Experts;

fn store_gate(group: vec3<u32>, row: u32, value: vec2<f32>) {
    if row < p.matrices[u32(group.z != 0u)].y {
        let slot = group.y * p.slots + group.z;
        let silu = value.x / (1.0 + exp(-value.x));
        outputs[slot * p.intermediate + row] = silu * value.y;
    }
}

fn store_down(group: vec3<u32>, row: u32, value: f32) {
    if row < p.embedding {
        let slot = group.y * p.slots + group.z;
        outputs[slot * p.embedding + row] = value * picks[slot].weight;
    }
}
