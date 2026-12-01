// Vulkan permits approximate sqrt and division. Correct the rounded result
// from its fused residual before using it in attention normalization.
fn corrected_sqrt(value: f32) -> f32 {
    let root = sqrt(value);
    if root > 0.0 && root < bitcast<f32>(0x7f800000u) {
        let residual = fma(-root, root, value);
        return fma(residual, 0.5 / root, root);
    }
    return root;
}

fn corrected_div(numerator: f32, denominator: f32) -> f32 {
    let quotient = numerator / denominator;
    if quotient > 0.0 && quotient < bitcast<f32>(0x7f800000u) {
        let residual = fma(-quotient, denominator, numerator);
        return fma(residual, 1.0 / denominator, quotient);
    }
    return quotient;
}
