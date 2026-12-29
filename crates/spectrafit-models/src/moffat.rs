use crate::numdiff::size_or;
use crate::Partials;
use crate::{DerivativeRule, Model};

/// Moffat peak: `A / (((x − c)/σ)² + 1)^β`.
///
/// Parameters (in order): `[amplitude, center, sigma, beta]`. `amplitude` is the peak
/// height at `x == center`; `beta` controls the wings (β→∞ Gaussian-like, small β heavier
/// tails). numpy oracle identical: `A / (((x-c)/σ)**2 + 1)**β`.
pub struct Moffat;

impl Model for Moffat {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (a, c, sigma, beta) = (params[0], params[1], params[2], params[3]);
        let z = (x[0] - c) / sigma;
        a / (z * z + 1.0).powf(beta)
    }

    /// With `z = (x − c)/σ` and `B = 1 + z²`, `f = A·B^(−β)`:
    ///
    /// - `∂f/∂c = 2Aβz·B^(−β−1)/σ`, `∂f/∂σ = z·∂f/∂c`
    /// - `∂f/∂β = −f·ln B`, through `ln_1p` for small `z`
    #[inline]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, c, sigma, beta) = (params[0], params[1], params[2], params[3]);
        let z = (x[0] - c) / sigma;
        let base = 1.0 + z * z;
        let g = base.powf(-beta);
        let dc = 2.0 * a * beta * z * g / base / sigma;
        out.set(0, || g);
        out.set(1, || dc);
        out.set(2, || dc * z);
        out.set(3, || -a * g * (z * z).ln_1p());
    }

    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let (a, sigma, beta) = (params[0], params[2].abs(), params[3]);
        vec![size_or(a, 1.0), sigma, sigma, size_or(beta, 1.0)]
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
            "beta".into(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn eval_at_center_equals_amplitude() {
        assert_relative_eq!(
            Moffat.eval(&[1.5], &[3.0, 1.5, 0.8, 2.0]),
            3.0,
            epsilon = 1e-12
        );
    }

    #[test]
    fn param_names_and_jacobian() {
        assert_eq!(
            Moffat
                .param_names()
                .iter()
                .map(|c| c.as_ref())
                .collect::<Vec<_>>(),
            &["amplitude", "center", "sigma", "beta"]
        );
        let j = Moffat.jacobian(&[1.5], &[3.0, 1.5, 0.8, 2.0]);
        assert_eq!(j.len(), 4);
        assert_relative_eq!(j[0], 1.0, epsilon = 1e-6); // ∂/∂A at center = 1
    }
}
