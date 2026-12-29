use crate::numdiff::size_or;
use crate::Partials;
use crate::{Break, DerivativeRule, Model};

/// Kohlrausch–Williams–Watts (KWW) stretched exponential: `A · exp(−(x/τ)^β)`.
///
/// Parameters (in order): `[amplitude, tau, beta]`
///
/// - `amplitude` (`A`) is the value at `x == 0` (where `(0/τ)^β = 0` ⇒ `exp(0) = 1`).
/// - `tau` (`τ > 0`) is the characteristic relaxation time.
/// - `beta` (`0 < β ≤ 1`) is the stretching exponent: `β = 1` recovers a plain
///   exponential, `β < 1` gives a stretched (multi-timescale) relaxation.
///
/// Defined for `x ≥ 0`. For `x < 0` the base `x/τ` is negative and a fractional `β`
/// would yield a NaN, so the kernel returns `0.0` there. The numpy benchmark formula is
/// identical — `np.where(x >= 0, A·exp(−(x/τ)^β), 0)` — so numpy↔Rust parity is exact.
pub struct Kww;

impl Model for Kww {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (a, tau, beta) = (params[0], params[1], params[2]);
        if x[0] >= 0.0 {
            a * (-(x[0] / tau).powf(beta)).exp()
        } else {
            0.0
        }
    }

    /// With `r = (x/τ)^β`: `∂f/∂τ = f·r·β/τ` and `∂f/∂β = −f·r·ln(x/τ)`. At `x = 0`
    /// both are 0, their limit for `β > 0`, and at `x < 0` the model is 0 for every
    /// parameter value. Where the exponential underflows, `r` may have overflowed and
    /// the two products are 0.
    #[inline]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, tau, beta) = (params[0], params[1], params[2]);
        if x[0] > 0.0 {
            let ratio = x[0] / tau;
            let r = ratio.powf(beta);
            let g = (-r).exp();
            // A curve that has decayed to 0 has the partial 0, not 0 · ∞.
            let decaying = |partial: f64| if g != 0.0 { partial } else { 0.0 };
            out.set(0, || g);
            out.set(1, || decaying(a * g * r * beta / tau));
            out.set(2, || decaying(-a * g * r * ratio.ln()));
        } else {
            let start = f64::from(x[0] == 0.0);
            out.set(0, || start);
            out.set(1, || 0.0);
            out.set(2, || 0.0);
        }
    }

    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        vec![
            size_or(params[0], 1.0),
            params[1].abs(),
            size_or(params[2], 1.0),
        ]
    }

    /// `amplitude` is the value at `x = 0`.
    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0), None, None]
    }

    /// The jump at 0, with a power law behind it.
    fn breaks(&self, params: &[f64], _moves: &[bool]) -> Vec<Break> {
        vec![Break::of_power(0.0, params[2])]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["amplitude".into(), "tau".into(), "beta".into()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn value_at_zero_equals_amplitude() {
        // (0/τ)^β = 0 ⇒ exp(0) = 1 ⇒ value == amplitude.
        let m = Kww;
        assert_relative_eq!(m.eval(&[0.0], &[3.0, 2.0, 0.7]), 3.0, epsilon = 1e-12);
    }

    #[test]
    fn beta_one_is_plain_exponential() {
        // β = 1 ⇒ A·exp(−x/τ). At x = τ that is A·exp(−1).
        let m = Kww;
        assert_relative_eq!(
            m.eval(&[2.0], &[3.0, 2.0, 1.0]),
            3.0 * (-1.0_f64).exp(),
            epsilon = 1e-12
        );
    }

    #[test]
    fn negative_x_is_zero() {
        let m = Kww;
        assert_eq!(m.eval(&[-1.0], &[3.0, 2.0, 0.7]), 0.0);
    }

    #[test]
    fn param_names_are_canonical() {
        assert_eq!(
            Kww.param_names()
                .iter()
                .map(|c| c.as_ref())
                .collect::<Vec<_>>(),
            &["amplitude", "tau", "beta"]
        );
    }

    #[test]
    fn jacobian_shape_and_amplitude() {
        let m = Kww;
        let j = m.jacobian(&[2.0], &[3.0, 2.0, 0.7]);
        assert_eq!(j.len(), 3);
        // ∂/∂amplitude = exp(−(x/τ)^β).
        let expected = (-(2.0_f64 / 2.0).powf(0.7)).exp();
        assert_relative_eq!(j[0], expected, epsilon = 1e-6);
    }

    // ----- Limiting-case asymptotic (ground-truth verification) -----
    //
    // KWW reduces to a plain single exponential when β = 1:
    //
    //     A · exp(−(x/τ)^β)  with β = 1  ≡  A · exp(−x/τ)
    //
    // Test at several x to pin the identity, not just the happy-path point.

    #[test]
    fn beta_one_equals_single_exponential() {
        let m = Kww;
        let a = 2.5_f64;
        let tau = 1.7_f64;
        let p = [a, tau, 1.0]; // β = 1 collapse
        for &xi in &[0.0_f64, 0.5, 1.0, 2.0, 5.0] {
            let kww_val = m.eval(&[xi], &p);
            let single_exp = a * (-xi / tau).exp();
            assert_relative_eq!(kww_val, single_exp, epsilon = 1e-12);
        }
    }

    #[test]
    fn derivative_at_and_below_zero_and_past_overflow() {
        let m = Kww;
        assert_eq!(m.jacobian(&[0.0], &[3.0, 2.0, 0.7]), [1.0, 0.0, 0.0]);
        assert_eq!(m.jacobian(&[-1.0], &[3.0, 2.0, 0.7]), [0.0; 3]);
        // (x/τ)^β overflows; the curve and its derivatives are 0.
        assert_eq!(m.jacobian(&[1e200], &[3.0, 2.0, 2.0]), [0.0; 3]);
        // At x = τ the derivative in β is 0 and the one in τ is A·β/(e·τ).
        let j = m.jacobian(&[2.0], &[3.0, 2.0, 0.7]);
        assert_relative_eq!(j[1], 3.0 * 0.7 / 2.0 / 1.0_f64.exp(), max_relative = 1e-15);
        assert_eq!(j[2], 0.0);
    }
}
