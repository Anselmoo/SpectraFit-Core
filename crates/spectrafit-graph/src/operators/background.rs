//! The running integral of the Shirley background.

/// The trapezoidal integral of `f` from each point to the last one, in units of the step. `f`
/// starts at the first point of `out`; a point at or beyond the last value of `f` has the
/// integral 0.
pub(super) fn integral_to_the_end(f: &[f64], out: &mut [f64]) {
    out.fill(0.0);
    let mut sum = 0.0;
    for i in (0..f.len().saturating_sub(1)).rev() {
        sum += 0.5 * (f[i] + f[i + 1]);
        if let Some(slot) = out.get_mut(i) {
            *slot = sum;
        }
    }
}
