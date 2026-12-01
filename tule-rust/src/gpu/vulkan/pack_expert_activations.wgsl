requires packed_4x8_integer_dot_product;

// Eight lanes pack one 32-element activation group. Additional signed
// byte planes retain more of the input mantissa for the same integer GEMM.
override PLANES: u32 = 1u;
const GROUPS_PER_WORKGROUP: u32 = 16u;
override WORDS: u32 = 2u + 8u * PLANES;

@group(0) @binding(0) var<storage, read> activations: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read_write> packed: array<u32>;

fn maximum8(value: f32) -> f32 {
    let two = max(value, subgroupShuffleXor(value, 1u));
    let four = max(two, subgroupShuffleXor(two, 2u));
    return max(four, subgroupShuffleXor(four, 4u));
}

fn sum8(value: f32) -> f32 {
    let two = value + subgroupShuffleXor(value, 1u);
    let four = two + subgroupShuffleXor(two, 2u);
    return four + subgroupShuffleXor(four, 4u);
}

@compute @workgroup_size(128)
fn pack_expert_activations(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(subgroup_id) wave: u32,
    @builtin(subgroup_size) wave_size: u32,
    @builtin(subgroup_invocation_id) invocation: u32,
) {
    let lane = invocation % 8u;
    let local_group = (wave * wave_size + invocation) / 8u;
    let block = (group.y * grid.x + group.x) * GROUPS_PER_WORKGROUP + local_group;
    let x = activations[block * 8u + lane];
    let a = abs(x);
    let maximum = maximum8(max(max(a.x, a.y), max(a.z, a.w)));
    let bound = select(select(127.0, 32639.0, PLANES == 2u), 8355711.0, PLANES == 3u);
    let scale = maximum / bound;
    var codes = vec4<i32>(0);
    if scale > 0.0 {
        codes = vec4<i32>(round(clamp(x / scale, vec4<f32>(-bound), vec4<f32>(bound))));
    }
    let sum = sum8((x.x + x.y) + (x.z + x.w));
    let first = block * WORDS;
    if lane == 0u {
        packed[first] = bitcast<u32>(scale);
        packed[first + 1u] = bitcast<u32>(sum);
    }
    if PLANES == 1u {
        packed[first + 2u + lane] = pack4xI8(codes);
    } else {
        let upper = (codes + vec4<i32>(128)) >> vec4<u32>(8u);
        let low = codes - upper * vec4<i32>(256);
        if PLANES == 2u {
            packed[first + 2u + lane] = pack4xI8(upper);
            packed[first + 10u + lane] = pack4xI8(low);
        } else {
            let high = (upper + vec4<i32>(128)) >> vec4<u32>(8u);
            let middle = upper - high * vec4<i32>(256);
            packed[first + 2u + lane] = pack4xI8(high);
            packed[first + 10u + lane] = pack4xI8(middle);
            packed[first + 18u + lane] = pack4xI8(low);
        }
    }
}
