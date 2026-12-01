//! Scalar reference operations. Optimized backends must be checked against these.
use rayon::prelude::*;
use std::io;
fn bad() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "invalid shape or normalization parameters",
    )
}
pub fn matvec(weights: &[f32], input: &[f32], output: &mut [f32]) -> io::Result<()> {
    if input.is_empty() || input.len().checked_mul(output.len()) != Some(weights.len()) {
        return Err(bad());
    }
    for (row, out) in weights.chunks_exact(input.len()).zip(output) {
        *out = row.iter().zip(input).fold(0.0, |sum, (a, b)| sum + a * b);
    }
    Ok(())
}
pub fn rms_norm(input: &[f32], gain: &[f32], epsilon: f32, output: &mut [f32]) -> io::Result<()> {
    if input.is_empty()
        || input.len() != gain.len()
        || input.len() != output.len()
        || !epsilon.is_finite()
        || epsilon <= 0.0
    {
        return Err(bad());
    }
    let mean = input.iter().fold(0.0, |sum, v| sum + v * v) / input.len() as f32;
    let scale = (mean + epsilon).sqrt().recip();
    for ((x, g), out) in input.iter().zip(gain).zip(output) {
        *out = x * scale * g;
    }
    Ok(())
}
/// Independent token rows; the reduction order within each row is identical to
/// `rms_norm`. The gain vector is shared, never repeated for every token.
pub fn rms_norm_batch(
    input: &[f32],
    gain: &[f32],
    epsilon: f32,
    output: &mut [f32],
) -> io::Result<()> {
    if gain.is_empty()
        || input.is_empty()
        || input.len() != output.len()
        || input.len() % gain.len() != 0
        || !epsilon.is_finite()
        || epsilon <= 0.0
    {
        return Err(bad());
    }
    input
        .par_chunks_exact(gain.len())
        .zip(output.par_chunks_exact_mut(gain.len()))
        .try_for_each(|(input, output)| rms_norm(input, gain, epsilon, output))
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matrix_rows_do_not_mix() {
        let mut y = [0.; 2];
        matvec(&[1., 2., 3., 4., 5., 6.], &[2., 0., 1.], &mut y).unwrap();
        assert_eq!(y, [5., 14.]);
    }
    #[test]
    fn invalid_shape_does_not_modify_output() {
        let mut y = [42.; 2];
        assert!(matvec(&[1.], &[1., 2.], &mut y).is_err());
        assert_eq!(y, [42.; 2]);
    }
    #[test]
    fn rms_reference() {
        let mut y = [0.; 2];
        rms_norm(&[3., 4.], &[1., 2.], 1e-6, &mut y).unwrap();
        assert!((y[0] - 3.0 / 12.500001f32.sqrt()).abs() < 1e-6);
        assert!((y[1] - 8.0 / 12.500001f32.sqrt()).abs() < 1e-6);
    }
}
