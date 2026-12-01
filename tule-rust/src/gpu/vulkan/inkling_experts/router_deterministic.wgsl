// Native shader arithmetic may flush binary32 subnormals. Carry their bits
// across workgroup memory and use FP64 for exact intermediate calculations.
fn widen_router_float(bits: u32) -> f64 {
    if (bits & 0x7f800000u) == 0u {
        let magnitude = f64(bits & 0x007fffffu) * 0x1p-149lf;
        return select(magnitude, -magnitude, (bits >> 31u) != 0u);
    }
    return f64(bitcast<f32>(bits));
}

fn round_router_float(value: f64) -> u32 {
    if abs(value) < 0x1p-126lf {
        let units = abs(value) * 0x1p149lf;
        let integer = u32(units);
        let fraction = units - f64(integer);
        let up = fraction > 0.5lf || (fraction == 0.5lf && (integer & 1u) != 0u);
        let sign = bitcast<u32>(f32(value)) & 0x80000000u;
        return sign | (integer + u32(up));
    }
    return bitcast<u32>(f32(value));
}

fn router_probability(logit: f32) -> u32 {
    if (bitcast<u32>(logit) & 0x7fffffffu) > 0x7f800000u { return 0x7fc00000u; }
    if logit >= 17.0 { return 0x3f800000u; }
    let denominator = 1.0f + host_exp(-logit);
    return round_router_float(1.0lf / f64(denominator));
}

fn router_add(a: u32, b: u32) -> u32 {
    return round_router_float(widen_router_float(a) + widen_router_float(b));
}

fn router_weight(probability: u32, denominator: u32, scale: f32) -> f32 {
    let normalized = round_router_float(widen_router_float(probability) / widen_router_float(denominator));
    let product = widen_router_float(normalized) * widen_router_float(bitcast<u32>(scale));
    return bitcast<f32>(round_router_float(product));
}
