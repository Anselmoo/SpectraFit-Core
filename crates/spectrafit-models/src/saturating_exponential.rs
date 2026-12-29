use crate::math_backend::exp_in_pieces;
use crate::numdiff::size_or;
use crate::partials::{for_rows, Partials, Tangent};
use crate::{DerivativeRule, Model};

/// Saturating exponential: `amplitude · (1 − exp(−rate · x))`
///
/// Parameters (in order): `[amplitude, rate]`
///
/// This is the BoxBOD model (NIST StRD): it describes processes that grow
/// toward a saturation level `amplitude` with characteristic rate `rate`.
/// For `rate > 0` and `x ≥ 0` the function rises monotonically from `0`
/// to `amplitude`.
///
/// Note: here `amplitude` is the asymptotic saturation level — the plateau the
/// curve approaches as `x → ∞` — NOT a peak-at-center value as in the
/// peak-model convention documented in `docs/reference/models/index.md`.
pub struct SaturatingExponential;

impl Model for SaturatingExponential {
    fn eval(&self, x: &[f64], p: &[f64]) -> f64 {
        let xi = x[0];
        p[0] * (1.0 - (-p[1] * xi).exp())
    }

    fn jacobian_into(&self, x: &[f64], p: &[f64], out: &mut Partials<'_>) {
        let xi = x[0];
        let e = (-p[1] * xi).exp();
        out.set(0, || 1.0 - e); // ∂y/∂amplitude = 1 − exp(−rate·x)
        out.set(1, || p[0] * xi * e); // ∂y/∂rate      = amplitude · x · exp(−rate·x)
    }

    fn feature_scales(&self, p: &[f64]) -> Vec<f64> {
        vec![size_or(p[0], 1.0), size_or(p[1], 1.0)]
    }

    /// `amplitude` is the plateau.
    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0), None]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["amplitude".into(), "rate".into()]
    }

    fn eval_slice_into(&self, xs: &[f64], params: &[f64], out: &mut [f64]) {
        debug_assert_eq!(out.len(), xs.len());
        let (amplitude, rate) = (params[0], params[1]);
        exp_in_pieces(
            xs,
            |x| [-rate * x],
            |at, [exps]| {
                for (slot, e) in out[at].iter_mut().zip(exps) {
                    *slot = amplitude * (1.0 - e);
                }
            },
        );
    }

    fn jac_slice_into(&self, xs: &[f64], params: &[f64], tangents: &[Tangent], out: &mut [f64]) {
        debug_assert_eq!(out.len(), xs.len() * tangents.len());
        let (amplitude, rate) = (params[0], params[1]);
        exp_in_pieces(
            xs,
            |x| [-rate * x],
            |at, [exps]| {
                let rows = &mut out[2 * at.start..2 * at.end];
                for_rows::<2, _>(xs[at].iter().zip(exps), tangents, rows, |(xi, e), out| {
                    out.set(0, || 1.0 - e); // ∂y/∂amplitude
                    out.set(1, || amplitude * xi * e); // ∂y/∂rate
                });
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numdiff::difference_errors;
    use approx::assert_relative_eq;

    fn model() -> SaturatingExponential {
        SaturatingExponential
    }

    // amplitude=3, rate=0.5, x=0: 3*(1-exp(0)) = 3*(1-1) = 0
    #[test]
    fn eval_at_zero() {
        let v = model().eval(&[0.0], &[3.0, 0.5]);
        assert_relative_eq!(v, 0.0, epsilon = 1e-12);
    }

    // amplitude=3, rate=0, x=2: 3*(1-exp(0)) = 0  (rate=0 → no decay)
    #[test]
    fn eval_zero_rate() {
        let v = model().eval(&[2.0], &[3.0, 0.0]);
        assert_relative_eq!(v, 0.0, epsilon = 1e-12);
    }

    // At very large x*rate the function → amplitude
    #[test]
    fn eval_saturates_to_amplitude() {
        let amplitude = 5.0;
        let v = model().eval(&[1000.0], &[amplitude, 1.0]);
        assert_relative_eq!(v, amplitude, epsilon = 1e-9);
    }

    #[test]
    fn jacobian_shape() {
        let j = model().jacobian(&[1.0], &[3.0, 0.5]);
        assert_eq!(j.len(), 2);
    }

    const SAT_EXP_REGIMES: [[f64; 2]; 3] = [
        [3.0, 0.5],   // nominal
        [1e-3, 1e-3], // small amplitude/rate
        [50.0, 2.0],  // large amplitude, fast rate
    ];
    const SAT_EXP_XS: [f64; 5] = [0.1, 0.5, 1.5, 4.0, 10.0];

    fn check_sat_exp_param_central_diff(idx: usize) {
        for p in SAT_EXP_REGIMES {
            for &x in &SAT_EXP_XS {
                let errors = difference_errors(&model(), &[x], &p);
                assert!(errors[idx] < 1e-6, "{p:?} at {x:?}: {errors:?}");
            }
        }
    }

    #[test]
    fn jacobian_numerical_amplitude() {
        check_sat_exp_param_central_diff(0);
    }

    #[test]
    fn jacobian_numerical_rate() {
        check_sat_exp_param_central_diff(1);
    }

    #[test]
    fn eval_slice_matches_scalar() {
        let xs: Vec<f64> = (0..10).map(|i| i as f64 * 0.5).collect();
        let p = [3.0, 0.5];
        let mut out = vec![0.0_f64; xs.len()];
        model().eval_slice_into(&xs, &p, &mut out);
        for (xi, &bi) in xs.iter().zip(out.iter()) {
            assert_relative_eq!(bi, model().eval(&[*xi], &p), epsilon = 1e-10);
        }
    }

    #[test]
    fn jac_slice_matches_scalar() {
        let xs: Vec<f64> = (0..8).map(|i| i as f64 * 0.5).collect();
        let p = [3.0, 0.5];
        let n = xs.len();
        let mut out = vec![0.0_f64; n * 2];
        model().jac_slice_into(&xs, &p, &[Tangent::Unit; 2], &mut out);
        for (i, xi) in xs.iter().enumerate() {
            let j = model().jacobian(&[*xi], &p);
            for k in 0..2 {
                assert_relative_eq!(out[i * 2 + k], j[k], epsilon = 1e-10);
            }
        }
    }
}
