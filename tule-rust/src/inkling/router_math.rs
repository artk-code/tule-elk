//! Deterministic Inkling router arithmetic. Keep the range reduction and rounding
//! points aligned with the GPU implementation in inkling_host_exp.wgsl.
const POW2_32: [f64; 32] = [
    1.0, 1.0218971486541166, 1.0442737824274138, 1.0671404006768237,
    1.0905077326652577, 1.1143867425958924, 1.1387886347566916, 1.1637248587775775,
    1.189207115002721, 1.215247359980469, 1.241857812073484, 1.2690509571917332,
    1.2968395546510096, 1.3252366431597413, 1.3542555469368927, 1.383909881963832,
    1.4142135623730951, 1.4451808069770467, 1.4768261459394993, 1.5091644275934228,
    1.5422108254079407, 1.5759808451078865, 1.6104903319492543, 1.6457554781539649,
    1.681792830507429, 1.7186192981224779, 1.7562521603732995, 1.7947090750031072,
    1.8340080864093424, 1.8741676341103, 1.9152065613971474, 1.9571441241754002
];

pub(crate) fn probability(logit: f32) -> f32 {
    if logit.is_nan() { return f32::NAN; }
    let x = -f64::from(logit);
    if x >= 88.72283935546875 { return 0.; }
    // expf(x) falls below half an ulp at 1.0f for all x <= -17.
    if x <= -17. { return 1.; }
    let inverse = 46.16624130844683;
    let shift = 6755399441055744.;
    let k = x.mul_add(inverse, shift) - shift;
    let remainder = x.mul_add(inverse, -k);
    let n = k as i32;
    let two_to_e = f64::from_bits(((1023 + (n >> 5)) as u64) << 52);
    let factor = POW2_32[(n & 31) as usize] * two_to_e;
    let high = 1.6938359250920212e-6_f64.mul_add(remainder, 0.00023459809789509004);
    let low = 0.021660849396613134_f64.mul_add(remainder, 1.);
    let exponential = (factor * high.mul_add(remainder * remainder, low)) as f32;
    (1. / f64::from(1. + exponential)) as f32
}

pub(crate) fn weight(probability: f32, denominator: f32, scale: f32) -> f32 {
    let normalized = (f64::from(probability) / f64::from(denominator)) as f32;
    normalized * scale
}
