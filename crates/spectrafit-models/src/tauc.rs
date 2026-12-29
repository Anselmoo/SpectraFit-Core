use crate::numdiff::size_or;
use crate::reach::span;
use crate::Partials;
use crate::{Break, DerivativeRule, Model};

/// Tauc optical band-gap edge: `A · ((x − e_gap) · H(x − e_gap))^p`.
///
/// Parameters (in order): `[amplitude, e_gap, exponent]`
///
/// - `amplitude` (`A`) scales the absorption above the gap.
/// - `e_gap` is the optical band-gap energy: the edge onset. Below it the model is
///   exactly `0` (Heaviside `H(x − e_gap)`); at and above it the absorption rises as a
///   power law in the excess energy `(x − e_gap)`.
/// - `exponent` (`p`) is the Tauc power (`p = 2` for an allowed indirect transition,
///   `p = 1/2` for an allowed direct one). The classic Tauc plot fits `(α·hν)^{1/p}`
///   linearly in `hν`; here we expose the forward edge `A·(hν − E_g)^p` directly.
///
/// The kernel is `0` for `x ≤ e_gap` (where the base `(x − e_gap)` is non-positive and
/// a fractional `exponent` would otherwise be NaN). The numpy benchmark formula is
/// identical — `np.where(x > e_gap, A·(x − e_gap)^p, 0)` — so numpy↔Rust parity is exact.
pub struct Tauc;

impl Model for Tauc {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (a, e_gap, exponent) = (params[0], params[1], params[2]);
        let excess = x[0] - e_gap;
        if excess > 0.0 {
            a * excess.powf(exponent)
        } else {
            0.0
        }
    }

    /// With `u = x − e_gap`: `∂f/∂e_gap = −A·p·u^(p−1)` and `∂f/∂p = f·ln u`. All are 0
    /// for `u ≤ 0`, where the model is 0 for every parameter value.
    #[inline]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, e_gap, exponent) = (params[0], params[1], params[2]);
        let u = x[0] - e_gap;
        if u > 0.0 {
            let power = u.powf(exponent);
            out.set(0, || power);
            out.set(1, || -a * exponent * u.powf(exponent - 1.0));
            out.set(2, || a * power * u.ln());
        } else {
            out.fill(0.0);
        }
    }

    /// A power law has no length of its own, so `e_gap` has the length of one unit of
    /// `x`. A difference with it is valid from about 0.01 above the edge.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        vec![size_or(params[0], 1.0), 1.0, size_or(params[2], 1.0)]
    }

    /// What an edge at the start of the axis reaches at its end, wherever `e_gap` lies. For
    /// `exponent = 1` that is the reach of a slope.
    fn linear_reach(&self, params: &[f64], axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(span(axis).powf(params[2])), None, None]
    }

    /// The gap.
    fn breaks(&self, params: &[f64], _moves: &[bool]) -> Vec<Break> {
        vec![Break::of_power(params[1], params[2])]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["amplitude".into(), "e_gap".into(), "exponent".into()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn below_gap_is_zero() {
        let m = Tauc;
        assert_eq!(m.eval(&[1.0], &[2.0, 1.5, 2.0]), 0.0);
        assert_eq!(m.eval(&[1.5], &[2.0, 1.5, 2.0]), 0.0); // exactly at the gap
    }

    #[test]
    fn above_gap_power_law() {
        // (x − e_gap) = 2.0, p = 2 ⇒ A·4.0.
        let m = Tauc;
        assert_relative_eq!(m.eval(&[3.5], &[2.0, 1.5, 2.0]), 2.0 * 4.0, epsilon = 1e-12);
    }

    #[test]
    fn param_names_are_canonical() {
        assert_eq!(
            Tauc.param_names()
                .iter()
                .map(|c| c.as_ref())
                .collect::<Vec<_>>(),
            &["amplitude", "e_gap", "exponent"]
        );
    }

    #[test]
    fn jacobian_shape_and_amplitude() {
        let m = Tauc;
        let j = m.jacobian(&[3.5], &[2.0, 1.5, 2.0]);
        assert_eq!(j.len(), 3);
        // ∂/∂amplitude above the gap is (x − e_gap)^p = 4.0.
        assert_relative_eq!(j[0], 4.0, epsilon = 1e-6);
    }

    #[test]
    fn derivative_is_zero_up_to_the_edge() {
        let p = [2.0, 1.5, 0.5];
        assert_eq!(Tauc.jacobian(&[1.0], &p), [0.0; 3]);
        assert_eq!(Tauc.jacobian(&[1.5], &p), [0.0; 3]);
        let above = Tauc.jacobian(&[1.5_f64.next_up()], &p);
        assert!(
            above.iter().all(|v| v.is_finite() && *v != 0.0),
            "{above:?}"
        );
    }
}
