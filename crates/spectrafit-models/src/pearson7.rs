use crate::Partials;
use std::f64::consts::LN_2;

use crate::numdiff::size_or;
use crate::{DerivativeRule, Model};

/// Pearson VII peak: `A / [1 + ((x − c)/σ)² · (2^{1/m} − 1)]^m`.
///
/// Parameters (in order): `[amplitude, center, sigma, m]`
///
/// - `amplitude` is the peak height attained at `x == center`.
/// - `center` is the peak location.
/// - `sigma` is the half-width at half-maximum (the `2^{1/m}−1` factor normalizes
///   so `σ` is the HWHM for any shape exponent).
/// - `m` is the shape exponent: `m → 1` gives a Lorentzian, `m → ∞` a Gaussian.
///
/// The numpy benchmark oracle is identical —
/// `A / (1 + ((x−c)/σ)² · (2**(1/m) − 1))**m` — so numpy↔Rust parity is exact.
pub struct Pearson7;

/// Shape and slopes of one Pearson VII side at the reduced position `z`:
/// `(g, −A·∂g/∂z, A·∂g/∂m)` with `g = B^(−m)`, `B = 1 + z²w`, `w = 2^(1/m) − 1`.
///
/// `exp_m1` and `ln_1p` keep the digits of `w` at large `m` and of `ln B` at small `z`.
#[inline]
pub(crate) fn side(a: f64, z: f64, m: f64) -> (f64, f64, f64) {
    let w = (LN_2 / m).exp_m1();
    let z2 = z * z;
    let base = 1.0 + z2 * w;
    let g = base.powf(-m);
    let slope = 2.0 * a * m * w * z * g / base;
    let dm = a * g * (z2 * (w + 1.0) * LN_2 / (m * base) - (z2 * w).ln_1p());
    (g, slope, dm)
}

impl Model for Pearson7 {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (a, c, sigma, m) = (params[0], params[1], params[2], params[3]);
        let z = (x[0] - c) / sigma;
        let base = 1.0 + z * z * (2.0_f64.powf(1.0 / m) - 1.0);
        a / base.powf(m)
    }

    /// `∂f/∂c = −(∂f/∂z)/σ` and `∂f/∂σ = z·∂f/∂c`, with the parts of [`side`].
    #[inline]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, c, sigma, m) = (params[0], params[1], params[2], params[3]);
        let z = (x[0] - c) / sigma;
        let (g, slope, dm) = side(a, z, m);
        out.set(0, || g);
        out.set(1, || slope / sigma);
        out.set(2, || slope * z / sigma);
        out.set(3, || dm);
    }

    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let (a, sigma, m) = (params[0], params[2].abs(), params[3]);
        vec![size_or(a, 1.0), sigma, sigma, size_or(m, 1.0)]
    }

    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0), None, None, None]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec![
            "amplitude".into(),
            "center".into(),
            "sigma".into(),
            "m".into(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn eval_at_center_equals_amplitude() {
        // At x == center, z = 0 ⇒ base = 1, so value == amplitude for any m.
        let m = Pearson7;
        assert_relative_eq!(m.eval(&[1.5], &[3.0, 1.5, 0.8, 2.0]), 3.0, epsilon = 1e-12);
    }

    #[test]
    fn sigma_is_hwhm() {
        // At |x − c| == sigma the normalization gives exactly half-maximum.
        let m = Pearson7;
        let v = m.eval(&[2.3], &[4.0, 1.5, 0.8, 2.5]); // x = c + sigma
        assert_relative_eq!(v, 2.0, epsilon = 1e-12); // A/2
    }

    #[test]
    fn param_names_are_canonical() {
        assert_eq!(
            Pearson7
                .param_names()
                .iter()
                .map(|c| c.as_ref())
                .collect::<Vec<_>>(),
            &["amplitude", "center", "sigma", "m"]
        );
    }

    #[test]
    fn jacobian_shape_and_amplitude() {
        let j = Pearson7.jacobian(&[1.5], &[3.0, 1.5, 0.8, 2.0]);
        assert_eq!(j.len(), 4);
        // ∂/∂amplitude at x == center is 1/base = 1.
        assert_relative_eq!(j[0], 1.0, epsilon = 1e-6);
        // ∂/∂center at the peak is 0 (stationary).
        assert_relative_eq!(j[1], 0.0, epsilon = 1e-6);
    }

    #[test]
    fn the_gaussian_limit_keeps_its_exponent_derivative() {
        // For large m, ∂f/∂m → f·L²·z²(1 − z²)/(2m²) with f → 2^(−z²) and L = ln 2.
        let (m, z2) = (1e4, 4.0_f64);
        let j = Pearson7.jacobian(&[2.0], &[1.0, 0.0, 1.0, m]);
        let want = (-z2 * LN_2).exp() * LN_2 * LN_2 * z2 * (1.0 - z2) / (2.0 * m * m);
        assert_relative_eq!(j[3], want, max_relative = 1e-3);
    }
}
