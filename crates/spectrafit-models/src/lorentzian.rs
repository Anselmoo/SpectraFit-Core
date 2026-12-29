use crate::numdiff::size_or;
use crate::partials::{for_rows, Partials, Tangent};
use crate::{DerivativeRule, Model};

/// Lorentzian kernel: `A / (1 + ((x₀ - c) / σ)²)`
///
/// Parameters (in order): `[amplitude, center, sigma]`
pub struct Lorentzian;

impl Model for Lorentzian {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (a, c, sigma) = (params[0], params[1], params[2]);
        let d = (x[0] - c) / sigma;
        a / (1.0 + d * d)
    }

    #[inline]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, c, sigma) = (params[0], params[1], params[2]);
        let dx = x[0] - c;
        let d = dx / sigma;
        let big_d = 1.0 + d * d;
        let big_d2 = big_d * big_d;
        let s2 = sigma * sigma;
        out.set(0, || 1.0 / big_d);
        out.set(1, || 2.0 * a * dx / (s2 * big_d2));
        out.set(2, || 2.0 * a * dx * dx / (s2 * sigma * big_d2));
    }

    fn jac_slice_into(&self, xs: &[f64], params: &[f64], tangents: &[Tangent], out: &mut [f64]) {
        for_rows::<3, _>(xs.iter(), tangents, out, |x, out| {
            self.jacobian_into(std::slice::from_ref(x), params, out);
        });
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

    #[test]
    fn eval_at_center() {
        // At x=center the Lorentzian equals amplitude.
        let l = Lorentzian;
        let v = l.eval(&[0.0], &[3.0, 0.0, 1.0]);
        assert_relative_eq!(v, 3.0, epsilon = 1e-12);
    }

    #[test]
    fn eval_at_sigma_offset() {
        // At x = center + σ: A / (1 + 1) = A/2.
        let l = Lorentzian;
        let v = l.eval(&[1.0], &[4.0, 0.0, 1.0]);
        assert_relative_eq!(v, 2.0, epsilon = 1e-12);
    }

    #[test]
    fn jacobian_shape() {
        let l = Lorentzian;
        let j = l.jacobian(&[0.5], &[1.0, 0.0, 1.0]);
        assert_eq!(j.len(), 3);
    }

    #[test]
    fn jacobian_at_center_dc_zero() {
        // ∂/∂center at x == center is 0.
        let l = Lorentzian;
        let j = l.jacobian(&[0.0], &[1.0, 0.0, 1.0]);
        assert_relative_eq!(j[1], 0.0, epsilon = 1e-12);
    }

    const LORENTZIAN_REGIMES: [[f64; 3]; 3] = [
        [2.0, 0.0, 1.5],   // nominal
        [1e-3, 0.0, 0.05], // small amplitude/width
        [5.0, -2.0, 3.0],  // offset centre, wide
    ];

    fn check_lorentzian_param_central_diff(idx: usize) {
        let l = Lorentzian;
        for p in LORENTZIAN_REGIMES {
            let (c, sigma) = (p[1], p[2]);
            for &mult in &[-3.0_f64, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0] {
                let x = [c + mult * sigma];
                let errors = difference_errors(&l, &x, &p);
                assert!(errors[idx] < 1e-6, "{p:?} at {x:?}: {errors:?}");
            }
        }
    }

    #[test]
    fn jacobian_numerical_check_amplitude() {
        check_lorentzian_param_central_diff(0);
    }

    #[test]
    fn jacobian_numerical_check_center() {
        check_lorentzian_param_central_diff(1);
    }

    #[test]
    fn jacobian_numerical_check_sigma() {
        check_lorentzian_param_central_diff(2);
    }
}
