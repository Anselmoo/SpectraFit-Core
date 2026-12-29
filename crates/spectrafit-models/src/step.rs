use crate::numdiff::size_or;
use crate::Partials;
use crate::{DerivativeRule, Model};

/// Arctan step: `A · (½ + (1/π) · arctan((x − x₀) / σ))`
///
/// Parameters (in order): `[amplitude, center, sigma]`
///
/// ∂/∂amplitude = (½ + (1/π)·arctan(ε))
/// ∂/∂center    = −A / (π · σ · (1 + ε²))       [ε = (x−x₀)/σ]
/// ∂/∂sigma     = −A · ε / (π · σ · (1 + ε²))
pub struct ArctanStep;

impl Model for ArctanStep {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (a, x0, sigma) = (params[0], params[1], params[2]);
        let eps = (x[0] - x0) / sigma;
        a * (0.5 + eps.atan() / std::f64::consts::PI)
    }

    #[inline]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, x0, sigma) = (params[0], params[1], params[2]);
        let pi = std::f64::consts::PI;
        let eps = (x[0] - x0) / sigma;
        let eps2_1 = 1.0 + eps * eps;
        out.set(0, || 0.5 + eps.atan() / pi);
        out.set(1, || -a / (pi * sigma * eps2_1));
        out.set(2, || -a * eps / (pi * sigma * eps2_1));
    }

    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let (a, sigma) = (params[0], params[2]);
        vec![size_or(a, 1.0), sigma.abs(), sigma.abs()]
    }

    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0), None, None]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn varpro_columns(&self) -> Option<Vec<usize>> {
        Some(vec![0])
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["amplitude".into(), "center".into(), "sigma".into()]
    }
}

/// Tanh step: `(A / 2) · (1 + tanh((x − x₀) / σ))`
///
/// Parameters (in order): `[amplitude, center, sigma]`
///
/// ∂/∂amplitude = ½ · (1 + tanh(ε))
/// ∂/∂center    = −A / (2σ) · sech²(ε)
/// ∂/∂sigma     = −A · ε / (2σ) · sech²(ε)
pub struct TanhStep;

impl Model for TanhStep {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (a, x0, sigma) = (params[0], params[1], params[2]);
        let eps = (x[0] - x0) / sigma;
        a * 0.5 * (1.0 + eps.tanh())
    }

    #[inline]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, x0, sigma) = (params[0], params[1], params[2]);
        let eps = (x[0] - x0) / sigma;
        let t = eps.tanh();
        let sech2 = 1.0 - t * t;
        out.set(0, || 0.5 * (1.0 + t));
        out.set(1, || -a * sech2 / (2.0 * sigma));
        out.set(2, || -a * eps * sech2 / (2.0 * sigma));
    }

    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let (a, sigma) = (params[0], params[2]);
        vec![size_or(a, 1.0), sigma.abs(), sigma.abs()]
    }

    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0), None, None]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn varpro_columns(&self) -> Option<Vec<usize>> {
        Some(vec![0])
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["amplitude".into(), "center".into(), "sigma".into()]
    }
}

/// Erfc step: `(A / 2) · erfc((x − x₀) / (σ · √2))`
///
/// Parameters (in order): `[amplitude, center, sigma]`
///
/// Uses `libm::erfc`. Commonly used for XANES / XPS pre-edge backgrounds.
///
/// ∂/∂amplitude = ½ · erfc(u)
/// ∂/∂center    = A / (σ · √(2π)) · exp(−u²)    [u = (x−x₀)/(σ√2)]
/// ∂/∂sigma     = A · u / (σ · √(2π)) · exp(−u²)
pub struct ErfcStep;

impl Model for ErfcStep {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (a, x0, sigma) = (params[0], params[1], params[2]);
        let u = (x[0] - x0) / (sigma * std::f64::consts::SQRT_2);
        0.5 * a * libm::erfc(u)
    }

    #[inline]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, x0, sigma) = (params[0], params[1], params[2]);
        let sqrt2 = std::f64::consts::SQRT_2;
        let u = (x[0] - x0) / (sigma * sqrt2);
        let gauss = (-u * u).exp() / (sigma * (2.0 * std::f64::consts::PI).sqrt());
        out.set(0, || 0.5 * libm::erfc(u));
        out.set(1, || a * gauss);
        out.set(2, || a * u * gauss * sqrt2);
    }

    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let (a, sigma) = (params[0], params[2]);
        vec![size_or(a, 1.0), sigma.abs(), sigma.abs()]
    }

    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0), None, None]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn varpro_columns(&self) -> Option<Vec<usize>> {
        Some(vec![0])
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["amplitude".into(), "center".into(), "sigma".into()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numdiff::difference_errors;
    use approx::assert_relative_eq;

    // ── ArctanStep ────────────────────────────────────────────────────────────

    #[test]
    fn arctan_at_center_is_half_amplitude() {
        let v = ArctanStep.eval(&[0.0], &[2.0, 0.0, 1.0]);
        assert_relative_eq!(v, 1.0, epsilon = 1e-12); // A/2 = 1
    }

    #[test]
    fn arctan_large_x_approaches_amplitude() {
        let v = ArctanStep.eval(&[1e6], &[1.0, 0.0, 1.0]);
        assert_relative_eq!(v, 1.0, epsilon = 1e-6);
    }

    #[test]
    fn arctan_jacobian_shape() {
        let j = ArctanStep.jacobian(&[0.5], &[1.0, 0.0, 1.0]);
        assert_eq!(j.len(), 3);
    }

    #[test]
    fn arctan_jacobian_finite_diff_check() {
        let param_sets = [
            [2.0, 0.5, 0.8],   // nominal
            [1e-3, 0.0, 0.05], // small amplitude/width
            [5.0, -2.0, 3.0],  // offset centre, wide
        ];
        for p in param_sets {
            let (c, sigma) = (p[1], p[2]);
            for &mult in &[-3.0_f64, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0] {
                let x = [c + mult * sigma];
                let errors = difference_errors(&ArctanStep, &x, &p);
                assert!(
                    errors.iter().all(|e| *e < 1e-6),
                    "{p:?} at {x:?}: {errors:?}"
                );
            }
        }
    }

    // ── TanhStep ──────────────────────────────────────────────────────────────

    #[test]
    fn tanh_at_center_is_half_amplitude() {
        let v = TanhStep.eval(&[0.0], &[2.0, 0.0, 1.0]);
        assert_relative_eq!(v, 1.0, epsilon = 1e-12);
    }

    #[test]
    fn tanh_large_x_approaches_amplitude() {
        let v = TanhStep.eval(&[1e2], &[1.0, 0.0, 1.0]);
        assert_relative_eq!(v, 1.0, epsilon = 1e-6);
    }

    #[test]
    fn tanh_jacobian_finite_diff_check() {
        let param_sets = [
            [1.5, 1.0, 0.5],   // nominal
            [1e-3, 0.0, 0.05], // small amplitude/width
            [5.0, -2.0, 3.0],  // offset centre, wide
        ];
        for p in param_sets {
            let (c, sigma) = (p[1], p[2]);
            for &mult in &[-3.0_f64, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0] {
                let x = [c + mult * sigma];
                let errors = difference_errors(&TanhStep, &x, &p);
                assert!(
                    errors.iter().all(|e| *e < 1e-6),
                    "{p:?} at {x:?}: {errors:?}"
                );
            }
        }
    }

    // ── ErfcStep ──────────────────────────────────────────────────────────────

    #[test]
    fn erfc_at_center_is_half_amplitude() {
        // erfc(0) = 1 → A/2
        let v = ErfcStep.eval(&[0.0], &[2.0, 0.0, 1.0]);
        assert_relative_eq!(v, 1.0, epsilon = 1e-12);
    }

    #[test]
    fn erfc_large_neg_x_approaches_amplitude() {
        let v = ErfcStep.eval(&[-1e6], &[1.0, 0.0, 1.0]);
        assert_relative_eq!(v, 1.0, epsilon = 1e-6);
    }

    #[test]
    fn erfc_jacobian_finite_diff_check() {
        let param_sets = [
            [1.0, 0.0, 1.0],   // nominal
            [1e-3, 0.0, 0.05], // small amplitude/width
            [5.0, -2.0, 3.0],  // offset centre, wide
        ];
        for p in param_sets {
            let (c, sigma) = (p[1], p[2]);
            for &mult in &[-3.0_f64, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0] {
                let x = [c + mult * sigma];
                let errors = difference_errors(&ErfcStep, &x, &p);
                assert!(
                    errors.iter().all(|e| *e < 1e-6),
                    "{p:?} at {x:?}: {errors:?}"
                );
            }
        }
    }
}
