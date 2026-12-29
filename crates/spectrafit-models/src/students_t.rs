use crate::numdiff::size_or;
use crate::Partials;
use crate::{DerivativeRule, Model};

/// Student's-t peak: `A / (1 + ((x − c)/σ)²/ν)^((ν+1)/2)`.
///
/// Parameters (in order): `[amplitude, center, sigma, nu]`. `amplitude` is the peak height
/// at `x == center`; `nu` is the degrees-of-freedom (ν→∞ Gaussian, small ν heavy tails).
/// numpy oracle identical: `A / (1 + ((x-c)/σ)**2/ν)**((ν+1)/2)`.
pub struct StudentsT;

impl Model for StudentsT {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (a, c, sigma, nu) = (params[0], params[1], params[2], params[3]);
        let z = (x[0] - c) / sigma;
        a / (1.0 + z * z / nu).powf((nu + 1.0) / 2.0)
    }

    /// With `z = (x − c)/σ`, `k = (ν + 1)/2` and `B = 1 + z²/ν`, `f = A·B^(−k)`:
    ///
    /// - `∂f/∂c = 2Ak·(z/ν)·B^(−k−1)/σ`, `∂f/∂σ = z·∂f/∂c`
    /// - `∂f/∂ν = f·(k·z²/(ν²B) − ½·ln B)`
    #[inline]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, c, sigma, nu) = (params[0], params[1], params[2], params[3]);
        let z = (x[0] - c) / sigma;
        let z2 = z * z;
        let k = (nu + 1.0) / 2.0;
        let base = 1.0 + z2 / nu;
        let g = base.powf(-k);
        let dc = 2.0 * a * k * z / nu * g / base / sigma;
        out.set(0, || g);
        out.set(1, || dc);
        out.set(2, || dc * z);
        out.set(3, || {
            a * g * (k * z2 / (nu * nu * base) - 0.5 * (z2 / nu).ln_1p())
        });
    }

    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let (a, sigma, nu) = (params[0], params[2].abs(), params[3]);
        vec![size_or(a, 1.0), sigma, sigma, size_or(nu, 1.0)]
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
            "nu".into(),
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
            StudentsT.eval(&[1.5], &[3.0, 1.5, 0.8, 3.0]),
            3.0,
            epsilon = 1e-12
        );
    }

    #[test]
    fn param_names_and_jacobian() {
        assert_eq!(
            StudentsT
                .param_names()
                .iter()
                .map(|c| c.as_ref())
                .collect::<Vec<_>>(),
            &["amplitude", "center", "sigma", "nu"]
        );
        let j = StudentsT.jacobian(&[1.5], &[3.0, 1.5, 0.8, 3.0]);
        assert_eq!(j.len(), 4);
        assert_relative_eq!(j[0], 1.0, epsilon = 1e-6);
    }
}
