fn router_probability(logit: f32) -> u32 {
    return bitcast<u32>(1.0 / (1.0 + exp(-logit)));
}

fn router_add(a: u32, b: u32) -> u32 {
    return bitcast<u32>(bitcast<f32>(a) + bitcast<f32>(b));
}

fn router_weight(probability: u32, denominator: u32, scale: f32) -> f32 {
    return (bitcast<f32>(probability) / bitcast<f32>(denominator)) * scale;
}
