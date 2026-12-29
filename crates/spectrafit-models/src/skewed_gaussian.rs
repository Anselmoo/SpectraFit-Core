use crate::numdiff::size_or;
use crate::Partials;
use crate::{DerivativeRule, Model};

/// Skewed Gaussian: a Gaussian modulated by an error-function skew factor.
///
/// `A · exp(−½((x−c)/σ)²) · (1 + erf(γ·(x−c)/(σ·√2)))`
///
/// Parameters (in order): `[amplitude, center, sigma, gamma]`
///
/// - `gamma` is the skewness: `0` ⇒ symmetric Gaussian, `γ>0` ⇒ tail toward high
///   `x`, `γ<0` ⇒ tail toward low `x`. Uses `libm::erf`.
pub struct SkewedGaussian;

impl Model for SkewedGaussian {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (a, c, sigma, gamma) = (params[0], params[1], params[2], params[3]);
        let dx = x[0] - c;
        let g = (-0.5 * (dx / sigma) * (dx / sigma)).exp();
        let beta = gamma / (sigma * std::f64::consts::SQRT_2);
        a * g * (1.0 + libm::erf(beta * dx))
    }

    /// Analytical Jacobian of the skewed Gaussian.
    ///
    /// Let `g = exp(−½(dx/σ)²)`, `β = γ/(σ√2)`, `skew = 1 + erf(β·dx)`,
    /// `erf_d = (2/√π)·exp(−(β·dx)²)` (the erf derivative factor).
    ///
    /// ∂f/∂A      = g · skew
    /// ∂f/∂center = A·g · [  dx/σ² · skew − β · erf_d ]   (∂dx/∂c = −1)
    /// ∂f/∂sigma  = A·g · [ dx²/σ³ · skew − β·dx/σ · erf_d ]
    /// ∂f/∂gamma  = A·g · [ dx/(σ√2) · erf_d ]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, c, sigma, gamma) = (params[0], params[1], params[2], params[3]);
        let sqrt2 = std::f64::consts::SQRT_2;
        let dx = x[0] - c;
        let inv_sigma = 1.0 / sigma;
        let u = dx * inv_sigma; // dx/σ
        let g = (-0.5 * u * u).exp();
        let beta = gamma / (sigma * sqrt2); // γ/(σ√2)
        let beta_dx = beta * dx;
        let skew = 1.0 + libm::erf(beta_dx);
        // erf_d = (2/√π)·exp(−(β·dx)²)
        let erf_d = (2.0 / std::f64::consts::PI.sqrt()) * (-beta_dx * beta_dx).exp();

        let da = g * skew;
        // ∂f/∂c = A·g·[dx/σ²·skew − β·erf_d]
        // Note: ∂g/∂c = g·u/σ (positive for dx>0, ∂(−½u²)/∂c = u·(−∂u/∂c) = u/σ);
        //       ∂skew/∂c = erf_d·β·(∂dx/∂c) = erf_d·β·(−1)
        let dc = a * g * (u * inv_sigma * skew - beta * erf_d);
        // ∂f/∂σ: ∂g/∂σ = g·u²/σ; ∂(β·dx)/∂σ = −β·u
        let ds = a * g * (u * u * inv_sigma * skew - beta * dx * inv_sigma * erf_d);
        // ∂f/∂γ: ∂(β·dx)/∂γ = dx/(σ√2)
        let dg = a * g * (dx / (sigma * sqrt2)) * erf_d;

        out.set(0, || da);
        out.set(1, || dc);
        out.set(2, || ds);
        out.set(3, || dg);
    }

    /// The error-function edge is `1 + |gamma|` times narrower than the Gaussian. `gamma` is the argument of `erf` at one `sigma`.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let (a, sigma, gamma) = (params[0], params[2].abs(), params[3].abs());
        vec![size_or(a, 1.0), sigma / (1.0 + gamma), sigma, 1.0]
    }

    /// The peak is between 1 and 2 times `amplitude` high.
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
            "gamma".into(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numdiff::difference_errors;
    use approx::assert_relative_eq;

    #[test]
    fn gamma_zero_reduces_to_gaussian() {
        // erf(0)=0 ⇒ factor (1+0)=1 ⇒ pure Gaussian (value A at center).
        let m = SkewedGaussian;
        assert_relative_eq!(m.eval(&[0.0], &[3.0, 0.0, 1.0, 0.0]), 3.0, epsilon = 1e-12);
    }

    #[test]
    fn positive_skew_lifts_high_side() {
        // γ>0: the high-x side is enhanced relative to the symmetric mirror point.
        let m = SkewedGaussian;
        let hi = m.eval(&[1.0], &[1.0, 0.0, 1.0, 1.5]);
        let lo = m.eval(&[-1.0], &[1.0, 0.0, 1.0, 1.5]);
        assert!(hi > lo);
    }

    #[test]
    fn jacobian_matches_central_difference_across_regimes() {
        let m = SkewedGaussian;
        let param_sets = [
            [3.0, 0.0, 1.0, 1.5],   // nominal, positive skew
            [1e-3, 0.0, 0.05, 0.5], // small amplitude and width
            [5.0, -2.0, 3.0, -2.0], // offset centre, wide, negative skew
        ];
        for p in param_sets {
            for &u in &[-3.0_f64, -0.5, 0.0, 0.5, 1.0, 2.0] {
                let x = p[1] + u * p[2];
                let errors = difference_errors(&m, &[x], &p);
                assert!(
                    errors.iter().all(|e| *e < 1e-6),
                    "{p:?} at {x:?}: {errors:?}"
                );
            }
        }
    }
}
