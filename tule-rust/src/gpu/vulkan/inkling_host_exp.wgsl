// Match the GNU x86-64 host expf rounding used by the validated Inkling
// residual mix. Use 1/32-octave range reduction and FP64 for the cubic. A
// correctly rounded mathematical exp can differ from the actual host expf.
const POW2_32 = array<f64, 32>(
    1.0lf, 1.0218971486541166lf, 1.0442737824274138lf, 1.0671404006768237lf,
    1.0905077326652577lf, 1.1143867425958924lf, 1.1387886347566916lf, 1.1637248587775775lf,
    1.189207115002721lf, 1.215247359980469lf, 1.241857812073484lf, 1.2690509571917332lf,
    1.2968395546510096lf, 1.3252366431597413lf, 1.3542555469368927lf, 1.383909881963832lf,
    1.4142135623730951lf, 1.4451808069770467lf, 1.4768261459394993lf, 1.5091644275934228lf,
    1.5422108254079407lf, 1.5759808451078865lf, 1.6104903319492543lf, 1.6457554781539649lf,
    1.681792830507429lf, 1.7186192981224779lf, 1.7562521603732995lf, 1.7947090750031072lf,
    1.8340080864093424lf, 1.8741676341103lf, 1.9152065613971474lf, 1.9571441241754002lf
);
fn host_exp(x: f32) -> f32 {
    if x < -104.0 { return 0.0; }
    if x >= 88.72283935546875 { return bitcast<f32>(0x7f800000u); }
    let inv = 46.16624130844683lf;
    let shift = 6755399441055744.0lf;
    let k = fma(f64(x), inv, shift) - shift;
    let r = fma(f64(x), inv, -k);
    let n = i32(k);
    let e = n >> 5u;
    var scale = POW2_32[u32(n) & 31u];
    if e < -126i {
        scale *= f64(bitcast<f32>(u32(e + 253i) << 23u)) * f64(bitcast<f32>(1u << 23u));
    } else if e > 127i {
        scale *= 340282366920938463463374607431768211456.0lf;
    } else {
        scale *= f64(bitcast<f32>(u32(e + 127i) << 23u));
    }
    let high = fma(1.6938359250920212e-6lf, r, 0.00023459809789509004lf);
    let low = fma(0.021660849396613134lf, r, 1.0lf);
    return f32(scale * fma(high, r * r, low));
}
