use crate::numdiff::size_or;
use crate::partials::{for_rows, Partials, Tangent};
use crate::{DerivativeRule, Model};

/// Power-law saturation: `amplitude · (1 − (1 + rate·x/2)^(−2))`
///
/// Parameters (in order): `[amplitude, rate]`
///
/// This is the Misra1b NIST StRD model.  It describes a growth process
/// approaching a saturation level `amplitude` with a power-law rather than
/// exponential approach.  For `rate > 0` and `x ≥ 0` the function rises
/// monotonically from `0` to `amplitude`.
///
/// Analytic Jacobian:
///   Let `u = 1 + rate·x/2`.
///   - ∂y/∂amplitude = 1 − u^(−2)
///   - ∂y/∂rate      = amplitude · x · u^(−3)
///
/// Note: `amplitude` is the asymptotic saturation level, NOT a peak-at-center
/// value as in the peak-model convention documented in `docs/reference/models/index.md`.
pub struct PowerSaturation;

impl Model for PowerSaturation {
    fn eval(&self, x: &[f64], p: &[f64]) -> f64 {
        let xi = x[0];
        let u = 1.0 + p[1] * xi / 2.0;
        p[0] * (1.0 - u.powi(-2))
    }

    fn jacobian_into(&self, x: &[f64], p: &[f64], out: &mut Partials<'_>) {
        let xi = x[0];
        let u = 1.0 + p[1] * xi / 2.0;
        let u_neg2 = u.powi(-2);
        let u_neg3 = u.powi(-3);
        out.set(0, || 1.0 - u_neg2); // ∂y/∂amplitude = 1 − (1+rate·x/2)^−2
        out.set(1, || p[0] * xi * u_neg3); // ∂y/∂rate      = amplitude·x·(1+rate·x/2)^−3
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
        for (slot, &xi) in out.iter_mut().zip(xs.iter()) {
            let u = 1.0 + rate * xi / 2.0;
            *slot = amplitude * (1.0 - u.powi(-2));
        }
    }

    fn jac_slice_into(&self, xs: &[f64], params: &[f64], tangents: &[Tangent], out: &mut [f64]) {
        debug_assert_eq!(out.len(), xs.len() * tangents.len());
        let (amplitude, rate) = (params[0], params[1]);
        for_rows::<2, _>(xs.iter(), tangents, out, |&xi, out| {
            let u = 1.0 + rate * xi / 2.0;
            let u_neg2 = u.powi(-2);
            let u_neg3 = u.powi(-3);
            out.set(0, || 1.0 - u_neg2); // ∂y/∂amplitude
            out.set(1, || amplitude * xi * u_neg3); // ∂y/∂rate
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numdiff::difference_errors;
    use approx::assert_relative_eq;

    fn model() -> PowerSaturation {
        PowerSaturation
    }

    // amplitude=10, rate=0.5, x=0: 10*(1-(1+0)^-2) = 10*(1-1) = 0
    #[test]
    fn eval_at_zero() {
        let v = model().eval(&[0.0], &[10.0, 0.5]);
        assert_relative_eq!(v, 0.0, epsilon = 1e-12);
    }

    // amplitude=10, rate=0, x=5: u=1, 10*(1-1^-2) = 0  (rate=0 → no growth)
    #[test]
    fn eval_zero_rate() {
        let v = model().eval(&[5.0], &[10.0, 0.0]);
        assert_relative_eq!(v, 0.0, epsilon = 1e-12);
    }

    // At very large x*rate the function → amplitude (u → ∞, u^-2 → 0)
    #[test]
    fn eval_saturates_to_amplitude() {
        let amplitude = 5.0;
        let v = model().eval(&[1_000_000.0], &[amplitude, 1.0]);
        assert_relative_eq!(v, amplitude, epsilon = 1e-6);
    }

    #[test]
    fn jacobian_shape() {
        let j = model().jacobian(&[2.0], &[10.0, 0.5]);
        assert_eq!(j.len(), 2);
    }

    const POWER_SAT_REGIMES: [[f64; 2]; 3] = [
        [10.0, 0.001], // nominal (slow rate, mirrors Misra1b scale)
        [1e-3, 1e-4],  // small amplitude/rate
        [50.0, 2.0],   // large amplitude, fast rate
    ];
    const POWER_SAT_XS: [f64; 5] = [0.5, 3.0, 20.0, 100.0, 500.0];

    fn check_power_sat_param_central_diff(idx: usize) {
        for p in POWER_SAT_REGIMES {
            for &x in &POWER_SAT_XS {
                let errors = difference_errors(&model(), &[x], &p);
                assert!(errors[idx] < 1e-6, "{p:?} at {x:?}: {errors:?}");
            }
        }
    }

    // FD check for ∂y/∂amplitude
    #[test]
    fn jacobian_numerical_amplitude() {
        check_power_sat_param_central_diff(0);
    }

    // FD check for ∂y/∂rate
    #[test]
    fn jacobian_numerical_rate() {
        check_power_sat_param_central_diff(1);
    }

    #[test]
    fn eval_slice_matches_scalar() {
        let xs: Vec<f64> = (0..10).map(|i| i as f64 * 100.0).collect();
        let p = [300.0, 0.0004];
        let mut out = vec![0.0_f64; xs.len()];
        model().eval_slice_into(&xs, &p, &mut out);
        for (xi, &bi) in xs.iter().zip(out.iter()) {
            assert_relative_eq!(bi, model().eval(&[*xi], &p), epsilon = 1e-10);
        }
    }

    #[test]
    fn jac_slice_matches_scalar() {
        let xs: Vec<f64> = (0..8).map(|i| i as f64 * 100.0).collect();
        let p = [300.0, 0.0004];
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

    // Known value check: x=200, amplitude=337.997, rate=0.000390
    // u = 1 + 0.000390*200/2 = 1 + 0.039 = 1.039
    // y = 337.997 * (1 - 1.039^-2) = 337.997 * (1 - 0.926637) ≈ 24.79
    #[test]
    fn known_value() {
        let x = &[200.0f64];
        let p = [337.997_463_63, 3.903_909_128_7e-4];
        let y = model().eval(x, &p);
        // Approximate: u≈1.0390391, u^-2≈0.9267..., 1-u^-2≈0.0733...
        // y ≈ 337.997*0.0733 ≈ 24.78
        assert!(y > 20.0 && y < 30.0, "Known-value sanity: y={y}");
    }
}
