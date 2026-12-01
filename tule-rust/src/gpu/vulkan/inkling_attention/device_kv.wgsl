// Source offsets index separate projection planes. History rows precede this batch.
@group(0) @binding(0) var<storage, read> projections: array<f32>;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> metadata: array<u32>;
@group(0) @binding(3) var<storage, read_write> packed: array<u32>;

var<workgroup> conv: array<f32, 128>;
var<workgroup> squares: array<f32, 128>;
var<workgroup> factor: f32;

fn input_at(plane: u32, token: u32, age: u32, width: u32, channel: u32) -> f32 {
    if age <= token {
        return projections[metadata[plane] + (token - age) * width + channel];
    }
    let history_len = metadata[5];
    let history_row = history_len - (age - token);
    return bitcast<f32>(metadata[12u + (plane * history_len + history_row) * width + channel]);
}

// Rust rounds each product to f32 before the subsequent addition. The zero
// bitmask comes from the buffer, so the driver cannot contract this into FMA.
fn product(x: f32, y: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(x * y) ^ metadata[11]);
}

// The driver's native pack2x16float can truncate. Canonical host KV uses
// IEEE binary16 round-to-nearest, ties-to-even, including subnormal rows.
fn canonical_half(value: f32) -> u32 {
    let bits = bitcast<u32>(value);
    let sign = (bits >> 16u) & 0x8000u;
    let exp = (bits >> 23u) & 255u;
    let mantissa = bits & 0x7fffffu;
    if exp == 255u {
        return sign | 0x7c00u | select(0u, 0x200u | (mantissa >> 13u), mantissa != 0u);
    }
    if exp >= 143u { return sign | 0x7c00u; }
    if exp >= 113u {
        let biased = ((exp - 112u) << 23u) | mantissa;
        return sign | ((biased + 0xfffu + ((biased >> 13u) & 1u)) >> 13u);
    }
    if exp < 102u { return sign; }
    let shift = 126u - exp;
    let significand = mantissa | 0x800000u;
    let below_half = (1u << (shift - 1u)) - 1u;
    return sign | ((significand + below_half + ((significand >> shift) & 1u)) >> shift);
}

@compute @workgroup_size(128)
fn preprocess(@builtin(local_invocation_index) lane: u32,
              @builtin(workgroup_id) group: vec3<u32>,
              @builtin(num_workgroups) groups: vec3<u32>) {
    let head = group.x;
    let token = group.y;
    let plane = group.z;
    let width = groups.x * 128u;
    let taps = metadata[4];
    let prior = min(metadata[5] + token, taps - 1u);
    let channel = head * 128u + lane;
    let x = input_at(plane, token, 0u, width, channel);
    let end_weight = (plane * taps + taps - 1u) * width + channel;
    var sum = product(x, weights[end_weight]);
    // Static weights run oldest to newest after the current tap.
    for (var age = prior; age > 0u; age--) {
        sum += product(input_at(plane, token, age, width, channel), weights[end_weight - age * width]);
    }
    sum += x;
    if metadata[6] != 0u {
        let c = metadata[2u + plane] + (token * groups.x + head) * taps;
        // Dynamic coefficients are current to oldest.
        sum += product(x, projections[c]);
        for (var age = 1u; age <= prior; age++) {
            sum += product(input_at(plane, token, age, width, channel), projections[c + age]);
        }
    }
    let value = product(sum, bitcast<f32>(metadata[7]));
    conv[lane] = value;
    squares[lane] = product(value, value);
    workgroupBarrier();

    if lane == 0u {
        var total = 0.0;
        for (var i = 0u; i < 128u; i++) { total += squares[i]; }
        if plane == 0u {
            factor = min(1.0, corrected_div(bitcast<f32>(metadata[8]), corrected_sqrt(total) + 1e-6));
        } else {
            factor = corrected_div(1.0, corrected_sqrt(total * (1.0 / 128.0) + bitcast<f32>(metadata[9])));
        }
    }
    workgroupBarrier();
    if lane < 64u {
        let a = conv[2u*lane] * factor;
        let b = conv[2u*lane+1u] * factor;
        let row = (plane * groups.y + token) * groups.x + head;
        packed[row * 64u + lane] = canonical_half(a) | (canonical_half(b) << 16u);
    }
}
