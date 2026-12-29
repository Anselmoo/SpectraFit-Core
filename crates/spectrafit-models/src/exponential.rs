use crate::math_backend::exp_in_pieces;
use crate::numdiff::{largest_size, size_or};
use crate::partials::{for_rows, Partials, Tangent};
use crate::{DerivativeRule, Model};

/// Double-exponential decay: `A1·exp(-λ1·x) + A2·exp(-λ2·x)`
///
/// Parameters (in order): `[A1, lam1, A2, lam2]`
pub struct DoubleExponential;

impl Model for DoubleExponential {
    fn eval(&self, x: &[f64], p: &[f64]) -> f64 {
        let xi = x[0];
        p[0] * (-p[1] * xi).exp() + p[2] * (-p[3] * xi).exp()
    }

    fn jacobian_into(&self, x: &[f64], p: &[f64], out: &mut Partials<'_>) {
        let xi = x[0];
        let e1 = (-p[1] * xi).exp();
        let e2 = (-p[3] * xi).exp();
        out.set(0, || e1); // ∂/∂A1
        out.set(1, || -p[0] * xi * e1); // ∂/∂lam1
        out.set(2, || e2); // ∂/∂A2
        out.set(3, || -p[2] * xi * e2); // ∂/∂lam2
    }

    /// A rate of 0 is measured by the other rate.
    fn feature_scales(&self, p: &[f64]) -> Vec<f64> {
        let amplitude = largest_size(&[p[0], p[2]]);
        let (lam1, lam2) = (p[1], p[3]);
        vec![
            amplitude,
            size_or(lam1, size_or(lam2, 1.0)),
            amplitude,
            size_or(lam2, size_or(lam1, 1.0)),
        ]
    }

    /// Each amplitude is the value of its decay at `x = 0`.
    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0), None, Some(1.0), None]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["A1".into(), "lam1".into(), "A2".into(), "lam2".into()]
    }

    fn eval_slice_into(&self, xs: &[f64], params: &[f64], out: &mut [f64]) {
        debug_assert_eq!(out.len(), xs.len());
        let (a1, lam1, a2, lam2) = (params[0], params[1], params[2], params[3]);
        let arguments = |x: f64| [-lam1 * x, -lam2 * x];
        exp_in_pieces(xs, arguments, |at, [e1, e2]| {
            for ((slot, v1), v2) in out[at].iter_mut().zip(e1).zip(e2) {
                *slot = a1 * v1 + a2 * v2;
            }
        });
    }

    fn jac_slice_into(&self, xs: &[f64], params: &[f64], tangents: &[Tangent], out: &mut [f64]) {
        debug_assert_eq!(out.len(), xs.len() * tangents.len());
        let (a1, lam1, a2, lam2) = (params[0], params[1], params[2], params[3]);
        let arguments = |x: f64| [-lam1 * x, -lam2 * x];
        exp_in_pieces(xs, arguments, |at, [e1, e2]| {
            let rows = &mut out[4 * at.start..4 * at.end];
            let inputs = xs[at].iter().zip(e1.iter().zip(e2));
            for_rows::<4, _>(inputs, tangents, rows, |(xi, (&e1, &e2)), out| {
                out.set(0, || e1); // ∂/∂A1
                out.set(1, || -a1 * xi * e1); // ∂/∂lam1
                out.set(2, || e2); // ∂/∂A2
                out.set(3, || -a2 * xi * e2); // ∂/∂lam2
            });
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numdiff::difference_errors;
    use approx::assert_relative_eq;

    fn model() -> DoubleExponential {
        DoubleExponential
    }

    // A1=2, lam1=0.5, A2=1, lam2=2 at x=0: 2*1 + 1*1 = 3
    #[test]
    fn eval_at_zero() {
        let v = model().eval(&[0.0], &[2.0, 0.5, 1.0, 2.0]);
        assert_relative_eq!(v, 3.0, epsilon = 1e-12);
    }

    #[test]
    fn jacobian_shape() {
        let j = model().jacobian(&[1.0], &[2.0, 0.5, 1.0, 2.0]);
        assert_eq!(j.len(), 4);
    }

    const DOUBLE_EXP_REGIMES: [[f64; 4]; 3] = [
        [2.0, 0.5, 1.0, 2.0],     // nominal
        [1e-3, 1e-2, 1e-3, 1e-2], // small amplitudes/rates
        [5.0, -1.0, -3.0, 4.0],   // negative rates (growth), large amplitudes
    ];
    const DOUBLE_EXP_XS: [f64; 5] = [-2.0, -0.5, 0.0, 1.0, 3.0];

    fn check_double_exp_param_central_diff(idx: usize) {
        for p in DOUBLE_EXP_REGIMES {
            for &x in &DOUBLE_EXP_XS {
                let errors = difference_errors(&model(), &[x], &p);
                assert!(errors[idx] < 1e-6, "{p:?} at {x:?}: {errors:?}");
            }
        }
    }

    #[test]
    fn jacobian_numerical_a1() {
        check_double_exp_param_central_diff(0);
    }

    #[test]
    fn jacobian_numerical_lam1() {
        check_double_exp_param_central_diff(1);
    }

    #[test]
    fn jacobian_numerical_a2() {
        check_double_exp_param_central_diff(2);
    }

    #[test]
    fn jacobian_numerical_lam2() {
        check_double_exp_param_central_diff(3);
    }

    #[test]
    fn eval_slice_matches_scalar() {
        let xs: Vec<f64> = (0..10).map(|i| i as f64 * 0.5).collect();
        let p = [2.0, 0.5, 1.0, 2.0];
        let mut out = vec![0.0_f64; xs.len()];
        model().eval_slice_into(&xs, &p, &mut out);
        for (xi, &bi) in xs.iter().zip(out.iter()) {
            assert_relative_eq!(bi, model().eval(&[*xi], &p), epsilon = 1e-10);
        }
    }

    #[test]
    fn jac_slice_matches_scalar() {
        let xs: Vec<f64> = (0..8).map(|i| i as f64 * 0.5).collect();
        let p = [2.0, 0.5, 1.0, 2.0];
        let n = xs.len();
        let mut out = vec![0.0_f64; n * 4];
        model().jac_slice_into(&xs, &p, &[Tangent::Unit; 4], &mut out);
        for (i, xi) in xs.iter().enumerate() {
            let j = model().jacobian(&[*xi], &p);
            for k in 0..4 {
                assert_relative_eq!(out[i * 4 + k], j[k], epsilon = 1e-10);
            }
        }
    }
}
