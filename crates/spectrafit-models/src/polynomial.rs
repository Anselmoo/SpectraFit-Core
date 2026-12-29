use crate::numdiff::largest_size;
use crate::reach::span;
use crate::Partials;
use crate::{DerivativeRule, Model};

/// Constant model: `f(x) = c`
///
/// Parameters (in order): `[c]`
pub struct Constant;

impl Model for Constant {
    fn eval(&self, _x: &[f64], params: &[f64]) -> f64 {
        params[0]
    }

    #[inline]
    fn jacobian_into(&self, _x: &[f64], _params: &[f64], out: &mut Partials<'_>) {
        out.set(0, || 1.0);
    }

    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        vec![largest_size(params)]
    }

    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0)]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn varpro_columns(&self) -> Option<Vec<usize>> {
        Some(vec![0])
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["c".into()]
    }
}

/// Linear model: `f(x) = slope * x₀ + intercept`
///
/// Parameters (in order): `[slope, intercept]`
pub struct Linear;

impl Model for Linear {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        params[0] * x[0] + params[1]
    }

    #[inline]
    fn jacobian_into(&self, x: &[f64], _params: &[f64], out: &mut Partials<'_>) {
        out.set(0, || x[0]);
        out.set(1, || 1.0);
    }

    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        vec![largest_size(params); 2]
    }

    fn linear_reach(&self, _params: &[f64], axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(span(axis)), Some(1.0)]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn varpro_columns(&self) -> Option<Vec<usize>> {
        Some(vec![0, 1])
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["slope".into(), "intercept".into()]
    }
}

/// Quadratic bowl model: `f(x) = amplitude · (x₀ − center)² + offset`
///
/// A convex parabola used for the `convex_baseline` benchmark family (clean
/// quadratic objectives). Summing several of these nodes builds a sum-of-squares
/// landscape; pairing one with a `Linear` node gives a tilted bowl.
///
/// Parameters (in order): `[amplitude, center, offset]`
pub struct Quadratic;

impl Model for Quadratic {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let d = x[0] - params[1];
        params[0] * d * d + params[2]
    }

    #[inline]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let d = x[0] - params[1];
        out.set(0, || d * d);
        out.set(1, || -2.0 * params[0] * d);
        out.set(2, || 1.0);
    }

    /// A parabola has no length of its own. It is exactly quadratic in `center`, where a
    /// central difference is exact at any step, so the length is one unit of `x`.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let coefficient = largest_size(&[params[0], params[2]]);
        vec![coefficient, 1.0, coefficient]
    }

    fn linear_reach(&self, _params: &[f64], axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(span(axis).powi(2)), None, Some(1.0)]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["amplitude".into(), "center".into(), "offset".into()]
    }
}

/// Quadratic background in coefficient form about a reference point:
/// `f(x) = c0 + c1·u + c2·u²` with `u = x − x0`, `x` the axis value
///
/// Unlike [`Quadratic`], which has its vertex as a parameter, every
/// coefficient stays determined when the curvature is 0, because the model is
/// linear in all three.
///
/// `x0` is a constant the caller gives, best the middle of the axis: far from
/// the data the three columns `1, u, u²` are almost parallel. It must not vary
/// in a fit, since a shift of `x0` is the same as a change of `c0` and `c1`; the
/// solver's request check refuses a free or tied `x0`.
///
/// Parameters (in order): `[c0, c1, c2, x0]`
pub struct Polynomial2;

impl Model for Polynomial2 {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let u = x[0] - params[3];
        params[0] + u * (params[1] + params[2] * u)
    }

    #[inline]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let u = x[0] - params[3];
        out.set(0, || 1.0);
        out.set(1, || u);
        out.set(2, || u * u);
        // Doubling c2 or u on its own can overflow where the product does not.
        let half_slope = params[2] * u;
        out.set(3, || -(params[1] + (half_slope + half_slope)));
    }

    /// `x0` has the length of one unit of `x`, as the `center` of [`Quadratic`].
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let coefficient = largest_size(&params[..3]);
        vec![coefficient, coefficient, coefficient, 1.0]
    }

    /// `c1` and `c2` reach as far as `x` and `x²` change over the length of the axis,
    /// wherever `x0` lies: moving it changes neither `c2` nor its standard error.
    fn linear_reach(&self, _params: &[f64], axis: &[f64]) -> Vec<Option<f64>> {
        let length = span(axis);
        vec![Some(1.0), Some(length), Some(length.powi(2)), None]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    /// `x0` moves the centre of the powers and is no linear coefficient; no fit may vary it.
    fn varpro_columns(&self) -> Option<Vec<usize>> {
        Some(vec![0, 1, 2])
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["c0".into(), "c1".into(), "c2".into(), "x0".into()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numdiff::difference_errors;
    use approx::assert_relative_eq;

    #[test]
    fn constant_eval() {
        let c = Constant;
        assert_relative_eq!(c.eval(&[99.0], &[5.0]), 5.0, epsilon = 1e-12);
    }

    #[test]
    fn constant_jacobian() {
        let c = Constant;
        let j = c.jacobian(&[1.0], &[5.0]);
        assert_eq!(j.len(), 1);
        assert_relative_eq!(j[0], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn linear_eval() {
        let l = Linear;
        // slope=3, intercept=1, x=2 → 3*2+1 = 7
        assert_relative_eq!(l.eval(&[2.0], &[3.0, 1.0]), 7.0, epsilon = 1e-12);
    }

    #[test]
    fn linear_jacobian_shape() {
        let l = Linear;
        let j = l.jacobian(&[2.0], &[3.0, 1.0]);
        assert_eq!(j.len(), 2);
    }

    #[test]
    fn linear_jacobian_values() {
        let l = Linear;
        // jac[0] = x₀ = 2.0; jac[1] = 1.0
        let j = l.jacobian(&[2.0], &[3.0, 1.0]);
        assert_relative_eq!(j[0], 2.0, epsilon = 1e-12);
        assert_relative_eq!(j[1], 1.0, epsilon = 1e-12);
    }

    #[test]
    fn linear_eval_at_zero() {
        let l = Linear;
        // x=0 → intercept only
        assert_relative_eq!(l.eval(&[0.0], &[5.0, 3.0]), 3.0, epsilon = 1e-12);
    }

    #[test]
    fn quadratic_eval() {
        let q = Quadratic;
        // A=2, c=0.5, b=0.3, x=2 → 2*(1.5)^2 + 0.3 = 4.8
        assert_relative_eq!(q.eval(&[2.0], &[2.0, 0.5, 0.3]), 4.8, epsilon = 1e-12);
        // at the vertex x=c the bowl equals the offset
        assert_relative_eq!(q.eval(&[0.5], &[2.0, 0.5, 0.3]), 0.3, epsilon = 1e-12);
    }

    #[test]
    fn quadratic_jacobian_matches_numerical() {
        let q = Quadratic;
        let param_sets = [
            [1.8, 0.4, -0.2], // nominal
            [1e-3, 0.0, 0.0], // small amplitude, vertex at origin
            [5.0, -2.0, 3.0], // offset vertex, large amplitude
        ];
        for params in param_sets {
            let center = params[1];
            for &mult in &[-3.0_f64, -1.0, -0.1, 0.0, 0.1, 1.0, 3.0] {
                let x = [center + mult];
                let errors = difference_errors(&q, &x, &params);
                assert!(
                    errors.iter().all(|e| *e < 1e-6),
                    "{params:?} at {x:?}: {errors:?}"
                );
            }
        }
    }

    #[test]
    fn polynomial2_eval_and_jacobian() {
        let p = [2.0, -0.5, 0.25, 7150.0];
        assert_eq!(Polynomial2.eval(&[7154.0], &p), 4.0);
        assert_eq!(
            Polynomial2.jacobian(&[7154.0], &p),
            vec![1.0, 4.0, 16.0, -1.5]
        );
        // Neither the coefficient nor the distance is doubled on its own.
        let steep = Polynomial2.jacobian(&[0.0], &[0.0, 1.0, 1e308, 0.0]);
        assert_eq!(steep[3], -1.0);
        let far = Polynomial2.jacobian(&[1e308], &[0.0, 0.0, 1e-308, 0.0]);
        assert!((far[3] + 2.0).abs() < 1e-14, "{}", far[3]);
    }
}
