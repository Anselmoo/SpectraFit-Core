use crate::math_backend::exp_in_pieces;
use crate::numdiff::size_or;
use crate::partials::{for_rows, Partials, Tangent};
use crate::{DerivativeRule, Model};

/// Gaussian kernel: `A * exp(-(x₀ - c)² / (2σ²))`
///
/// Parameters (in order): `[amplitude, center, sigma]`
pub struct Gaussian;

impl Model for Gaussian {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (a, c, sigma) = (params[0], params[1], params[2]);
        let z = -(x[0] - c).powi(2) / (2.0 * sigma * sigma);
        a * z.exp()
    }

    #[inline]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, c, sigma) = (params[0], params[1], params[2]);
        let dx = x[0] - c;
        let s2 = sigma * sigma;
        let g = (-dx * dx / (2.0 * s2)).exp();
        out.set(0, || g);
        out.set(1, || a * g * dx / s2);
        out.set(2, || a * g * dx * dx / (s2 * sigma));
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

    fn eval_slice_into(&self, xs: &[f64], params: &[f64], out: &mut [f64]) {
        debug_assert_eq!(out.len(), xs.len());
        let (a, c, sigma) = (params[0], params[1], params[2]);
        let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
        let argument = |x: f64| {
            let dx = x - c;
            [-(dx * dx) * inv_2s2]
        };
        exp_in_pieces(xs, argument, |at, [exps]| {
            for (slot, e) in out[at].iter_mut().zip(exps) {
                *slot = e * a;
            }
        });
    }

    fn jac_slice_into(&self, xs: &[f64], params: &[f64], tangents: &[Tangent], out: &mut [f64]) {
        debug_assert_eq!(out.len(), xs.len() * tangents.len());
        let (a, c, sigma) = (params[0], params[1], params[2]);
        let s2 = sigma * sigma;
        let inv_2s2 = 0.5 / s2;
        let inv_s2 = 1.0 / s2;
        let inv_s3 = inv_s2 / sigma;
        let argument = |x: f64| {
            let dx = x - c;
            [-(dx * dx) * inv_2s2]
        };
        // Fill Jacobian row-major: [∂/∂amplitude, ∂/∂center, ∂/∂sigma].
        exp_in_pieces(xs, argument, |at, [exps]| {
            let rows = &mut out[3 * at.start..3 * at.end];
            for_rows::<3, _>(
                xs[at].iter().zip(exps),
                tangents,
                rows,
                |(&xi, &gi), out| {
                    let dx = xi - c;
                    out.set(0, || gi);
                    out.set(1, || a * gi * dx * inv_s2);
                    out.set(2, || a * gi * dx * dx * inv_s3);
                },
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numdiff::difference_errors;
    use approx::assert_relative_eq;

    #[test]
    fn eval_at_center() {
        // At x=center the Gaussian equals amplitude.
        let g = Gaussian;
        let v = g.eval(&[0.0], &[1.0, 0.0, 1.0]);
        assert_relative_eq!(v, 1.0, epsilon = 1e-12);
    }

    #[test]
    fn eval_at_sigma_offset() {
        // At x = center + σ the Gaussian equals A * exp(-0.5) = A / sqrt(e).
        let g = Gaussian;
        let v = g.eval(&[1.0], &[1.0, 0.0, 1.0]);
        let expected = 1.0 / std::f64::consts::E.sqrt();
        assert_relative_eq!(v, expected, epsilon = 1e-12);
    }

    #[test]
    fn jacobian_shape() {
        let g = Gaussian;
        let j = g.jacobian(&[0.5], &[2.0, 0.0, 1.0]);
        assert_eq!(j.len(), 3);
    }

    #[test]
    fn jacobian_at_center_da() {
        // ∂/∂amplitude at center: g = exp(0) = 1, so jac[0] = 1.0
        let g = Gaussian;
        let j = g.jacobian(&[0.0], &[1.0, 0.0, 1.0]);
        assert_relative_eq!(j[0], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn jacobian_at_center_dc_zero() {
        // ∂/∂center at x == center is 0 (symmetric peak).
        let g = Gaussian;
        let j = g.jacobian(&[0.0], &[1.0, 0.0, 1.0]);
        assert_relative_eq!(j[1], 0.0, epsilon = 1e-12);
    }

    const GAUSSIAN_REGIMES: [[f64; 3]; 3] = [
        [2.0, 0.0, 1.0],   // nominal
        [1e-3, 0.0, 0.05], // small amplitude/width
        [5.0, -2.0, 3.0],  // offset centre, wide
    ];

    fn check_param_central_diff(idx: usize) {
        let g = Gaussian;
        for p in GAUSSIAN_REGIMES {
            let (c, sigma) = (p[1], p[2]);
            for &mult in &[-3.0_f64, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0] {
                let x = [c + mult * sigma];
                let errors = difference_errors(&g, &x, &p);
                assert!(errors[idx] < 1e-6, "{p:?} at {x:?}: {errors:?}");
            }
        }
    }

    #[test]
    fn jacobian_numerical_check_amplitude() {
        check_param_central_diff(0);
    }

    #[test]
    fn jacobian_numerical_check_center() {
        check_param_central_diff(1);
    }

    #[test]
    fn jacobian_numerical_check_sigma() {
        check_param_central_diff(2);
    }

    // ── batch path correctness ────────────────────────────────────────────────

    #[test]
    fn eval_slice_into_matches_scalar() {
        let g = Gaussian;
        let xs: Vec<f64> = (-5..=5).map(|i| i as f64 * 0.5).collect();
        let params = [3.0f64, 0.5, 1.2];
        let mut batch_out = vec![0.0_f64; xs.len()];
        g.eval_slice_into(&xs, &params, &mut batch_out);
        for (xi, &bi) in xs.iter().zip(batch_out.iter()) {
            let scalar = g.eval(&[*xi], &params);
            assert_relative_eq!(bi, scalar, epsilon = 1e-10, max_relative = 1e-10);
        }
    }

    #[test]
    fn jac_slice_into_matches_scalar() {
        let g = Gaussian;
        let xs: Vec<f64> = (-3..=3).map(|i| i as f64 * 0.75).collect();
        let params = [2.0f64, -0.5, 0.8];
        let n = xs.len();
        let mut jac_out = vec![0.0_f64; n * 3];
        g.jac_slice_into(&xs, &params, &[Tangent::Unit; 3], &mut jac_out);
        for (i, xi) in xs.iter().enumerate() {
            let scalar = g.jacobian(&[*xi], &params);
            assert_relative_eq!(jac_out[i * 3], scalar[0], epsilon = 1e-10);
            assert_relative_eq!(jac_out[i * 3 + 1], scalar[1], epsilon = 1e-10);
            assert_relative_eq!(jac_out[i * 3 + 2], scalar[2], epsilon = 1e-10);
        }
    }
}
