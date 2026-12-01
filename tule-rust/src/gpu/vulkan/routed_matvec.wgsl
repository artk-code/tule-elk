enable wgpu_binding_array;

// A workgroup processes rows of one selected expert. All gate/up projections
// read the same token, and each down projection reads its own SwiGLU segment.
struct ExpertProjection {
    kind: u32,
    width: u32,
    row_bytes: u32,
    rows: u32,
    input_offset: u32,
    output_offset: u32,
    scale: f32,
}

struct EncodedWeights {
    words: array<u32>,
}

const SLOTS: u32 = 8u;
@group(0) @binding(0) var<storage, read> weights: binding_array<EncodedWeights, 16>;
@group(0) @binding(1) var<storage, read> inputs: array<f32>;
@group(0) @binding(2) var<storage, read_write> outputs: array<f32>;
@group(0) @binding(3) var<storage, read> projections: array<ExpertProjection>;

fn weight_word(bank: u32, index: u32) -> u32 {
    return weights[bank].words[index];
}

fn project(p: ExpertProjection, bank: u32, row: u32, lane: u32) -> f32 {
    var sum = 0.0;
    if row < p.rows {
        sum = dot_lane(WeightMatrix(bank, p.kind, p.width, p.row_bytes), row, lane, p.input_offset);
    }
    sum += subgroupShuffleXor(sum, 16u);
    sum += subgroupShuffleXor(sum, 8u);
    sum += subgroupShuffleXor(sum, 4u);
    sum += subgroupShuffleXor(sum, 2u);
    sum += subgroupShuffleXor(sum, 1u);
    return sum;
}

@compute @workgroup_size(128)
fn project_experts(@builtin(workgroup_id) group: vec3<u32>,
                   @builtin(subgroup_id) subgroup: u32,
                   @builtin(subgroup_size) size: u32,
                   @builtin(subgroup_invocation_id) invocation: u32) {
    let p = projections[group.z];
    let lane = invocation % 32u;
    let row = group.x * 4u + subgroup * (size / 32u) + invocation / 32u;
    let sum = project(p, group.z, row, lane);
    if row < p.rows && lane == 0u {
        outputs[p.output_offset + row] = sum * p.scale;
    }
}

@compute @workgroup_size(128)
fn gate_and_up(@builtin(workgroup_id) group: vec3<u32>,
               @builtin(subgroup_id) subgroup: u32,
               @builtin(subgroup_size) size: u32,
               @builtin(subgroup_invocation_id) invocation: u32) {
    let p = projections[group.z];
    let lane = invocation % 32u;
    let row = group.x * 4u + subgroup * (size / 32u) + invocation / 32u;
    let gate = project(p, group.z, row, lane);
    let up_slot = SLOTS + group.z;
    let up = project(projections[up_slot], up_slot, row, lane);
    if row < p.rows && lane == 0u {
        outputs[p.output_offset + row] = (gate / (1.0 + exp(-gate))) * up;
    }
}
