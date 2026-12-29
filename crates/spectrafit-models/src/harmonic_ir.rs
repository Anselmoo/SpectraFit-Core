use crate::numdiff::size_or;
use crate::Partials;
use crate::{DerivativeRule, Model};

/// Driven damped harmonic-oscillator IR absorption: `A / ((c² − x²)² + (σ·x)²)`.
///
/// Parameters (in order): `[amplitude, center, sigma]` — `center` is the resonance frequency,
/// `sigma` the damping; `amplitude` is a scale (peak ≠ A). Reuses the canonical
/// amplitude/center/sigma names. numpy oracle identical: `A / ((c**2 - x**2)**2 + (σ*x)**2)`.
pub struct HarmonicIr;

impl Model for HarmonicIr {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (a, c, sigma) = (params[0], params[1], params[2]);
        let d = c * c - x[0] * x[0];
        a / (d * d + (sigma * x[0]) * (sigma * x[0]))
    }

    /// With `d = (c − x)(c + x)` and `D = d² + (σx)²`: `∂f/∂c = −4Acd/D²` and
    /// `∂f/∂σ = −2Aσx²/D²`. The factored `d` keeps its digits near the resonance.
    #[inline]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, c, sigma) = (params[0], params[1], params[2]);
        let x = x[0];
        let d = (c - x) * (c + x);
        let denominator = d * d + (sigma * x) * (sigma * x);
        out.set(0, || 1.0 / denominator);
        out.set(1, || -4.0 * a * c * d / denominator / denominator);
        out.set(2, || -2.0 * a * sigma * x * x / denominator / denominator);
    }

    /// The resonance is `sigma` wide. Without damping `center` is the only length.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let width = size_or(params[2], params[1].abs());
        vec![size_or(params[0], 1.0), width, width]
    }

    /// Per unit of `amplitude` the curve is `1/(σc)²` high at the resonance, and `1/c⁴` at `x = 0`,
    /// which is the larger one when the damping exceeds the resonance frequency.
    fn linear_reach(&self, params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        let (c2, sigma) = (params[1] * params[1], params[2]);
        let height = (1.0 / (sigma * sigma * c2)).max(1.0 / (c2 * c2));
        vec![Some(height), None, None]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["amplitude".into(), "center".into(), "sigma".into()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn eval_at_resonance() {
        // At x == center: A / ((0)² + (σ·c)²) = A / (σ·c)². With A=1,c=2,σ=0.5 → 1/1 = 1.
        assert_relative_eq!(
            HarmonicIr.eval(&[2.0], &[1.0, 2.0, 0.5]),
            1.0,
            epsilon = 1e-12
        );
    }

    #[test]
    fn param_names_and_jacobian() {
        assert_eq!(
            HarmonicIr
                .param_names()
                .iter()
                .map(|c| c.as_ref())
                .collect::<Vec<_>>(),
            &["amplitude", "center", "sigma"]
        );
        assert_eq!(HarmonicIr.jacobian(&[1.0], &[1.0, 2.0, 0.5]).len(), 3);
    }

    // ----- Limiting-case asymptotic (ground-truth verification) -----
    //
    // The undamped limit (σ = 0) reduces to a closed-form rational:
    //
    //     HarmonicIr(A, c, σ=0)  =  A / (c² − x²)²   for x ≠ ±c
    //
    // The denominator vanishes at x = ±c (the resonance), so test only at
    // off-resonance points. Catches: wrong squaring of the damping term,
    // missing parenthesization that would couple σ into the undamped form.

    #[test]
    fn sigma_zero_undamped_matches_closed_form() {
        let m = HarmonicIr;
        let a = 2.0_f64;
        let c = 1.5_f64;
        let p = [a, c, 0.0]; // undamped
        for &xi in &[0.5_f64, 1.0, 2.0, 3.0, 5.0] {
            let d = c * c - xi * xi;
            let expected = a / (d * d);
            assert_relative_eq!(m.eval(&[xi], &p), expected, epsilon = 1e-12);
        }
    }

    #[test]
    fn centre_derivative_changes_sign_at_the_resonance() {
        let p = [1.0, 2.0, 0.5];
        assert_eq!(HarmonicIr.jacobian(&[2.0], &p)[1], 0.0);
        assert!(HarmonicIr.jacobian(&[2.1], &p)[1] > 0.0);
        assert!(HarmonicIr.jacobian(&[1.9], &p)[1] < 0.0);
    }
}
