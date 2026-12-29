use crate::numdiff::{largest_size, size_or};
use crate::partials::{for_rows, Partials, Tangent};
use crate::reach::change;
use crate::{DerivativeRule, Model};

/// Rational function, cubic over cubic, with the denominator constant pinned at 1.
///
/// ```text
/// y = (a0 + a1·x + a2·x² + a3·x³) / (1 + b1·x + b2·x² + b3·x³)
/// ```
///
/// Parameters (in order): `[a0, a1, a2, a3, b1, b2, b3]`
///
/// One kernel covers three NIST StRD datasets because a lower-order rational is
/// this form with the unused coefficients held at zero:
/// - Hahn1 and Thurber are cubic/cubic and use all seven.
/// - Kirby2 is quadratic/quadratic: fix `a3 = 0` and `b3 = 0` and the remaining
///   five map straight onto NIST's b1..b5.
///
/// The denominator constant is pinned at 1 rather than fitted because NIST writes
/// these models that way. Fitting it too would make numerator and denominator
/// jointly scalable — `(kN)/(kD)` is the same curve — and hand the solver an exact
/// rank deficiency.
///
/// **Domain guard:** `D` must be non-zero. A rational's denominator can cross zero
/// mid-search even when the certified parameters keep it clear of the data, so
/// `D = 0` returns `f64::NAN` and the solver backs off rather than emitting an
/// infinity that would poison the residual vector.
///
/// **Analytic Jacobian** (let `N` and `D` be numerator and denominator):
/// - ∂y/∂a_k = x^k / D          for k = 0,1,2,3
/// - ∂y/∂b_k = −N · x^k / D²    for k = 1,2,3
pub struct RationalCubic;

#[inline]
fn nd(xi: f64, p: &[f64]) -> (f64, f64) {
    let x2 = xi * xi;
    let x3 = x2 * xi;
    let n = p[0] + p[1] * xi + p[2] * x2 + p[3] * x3;
    let d = 1.0 + p[4] * xi + p[5] * x2 + p[6] * x3;
    (n, d)
}

#[inline]
fn jac_at(xi: f64, p: &[f64], out: &mut Partials<'_>) {
    let x2 = xi * xi;
    let x3 = x2 * xi;
    let (n, d) = nd(xi, p);
    if d == 0.0 {
        out.fill(f64::NAN);
        return;
    }
    let inv_d = 1.0 / d;
    let scale = -n * inv_d * inv_d;
    out.set(0, || inv_d);
    out.set(1, || xi * inv_d);
    out.set(2, || x2 * inv_d);
    out.set(3, || x3 * inv_d);
    out.set(4, || scale * xi);
    out.set(5, || scale * x2);
    out.set(6, || scale * x3);
}

impl Model for RationalCubic {
    fn eval(&self, x: &[f64], p: &[f64]) -> f64 {
        let (n, d) = nd(x[0], p);
        if d == 0.0 {
            return f64::NAN;
        }
        n / d
    }

    fn jacobian_into(&self, x: &[f64], p: &[f64], out: &mut Partials<'_>) {
        jac_at(x[0], p, out);
    }

    /// The denominator changes over `x ~ 1/r`, so that the length of `b_k` is `r^k`.
    fn feature_scales(&self, p: &[f64]) -> Vec<f64> {
        let a = largest_size(&p[..4]);
        let inverse_x = size_or(
            p[4].abs().max(p[5].abs().sqrt()).max(p[6].abs().cbrt()),
            1.0,
        );
        vec![a, a, a, a, inverse_x, inverse_x.powi(2), inverse_x.powi(3)]
    }

    /// `a0` is an offset divided by the denominator. The higher coefficients reach as far as `x^k`
    /// over the denominator changes on the axis.
    fn linear_reach(&self, params: &[f64], axis: &[f64]) -> Vec<Option<f64>> {
        let column = |k: i32| axis.iter().map(move |x| x.powi(k) / nd(*x, params).1);
        let reach = |k: i32| Some(change(column(k)));
        let offset = column(0).fold(0.0, |m: f64, v| m.max(v.abs()));
        vec![Some(offset), reach(1), reach(2), reach(3), None, None, None]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec![
            "a0".into(),
            "a1".into(),
            "a2".into(),
            "a3".into(),
            "b1".into(),
            "b2".into(),
            "b3".into(),
        ]
    }

    fn eval_slice_into(&self, xs: &[f64], params: &[f64], out: &mut [f64]) {
        debug_assert_eq!(out.len(), xs.len());
        for (slot, &xi) in out.iter_mut().zip(xs.iter()) {
            let (n, d) = nd(xi, params);
            *slot = if d == 0.0 { f64::NAN } else { n / d };
        }
    }

    fn jac_slice_into(&self, xs: &[f64], params: &[f64], tangents: &[Tangent], out: &mut [f64]) {
        debug_assert_eq!(out.len(), xs.len() * tangents.len());
        for_rows::<7, _>(xs.iter(), tangents, out, |&xi, out| {
            jac_at(xi, params, out);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numdiff::difference_errors;
    use approx::assert_relative_eq;

    fn model() -> RationalCubic {
        RationalCubic
    }

    // Kirby2's certified values, carried in the quadratic/quadratic slots with the
    // cubic coefficients at zero. First observation is x=9.65, y=0.0082.
    const KIRBY2: [f64; 7] = [
        1.6745063063e00,
        -1.3927397867e-01,
        2.5961181191e-03,
        0.0,
        -1.7241811870e-03,
        2.1664802578e-05,
        0.0,
    ];

    // Anchored at two points where the certified fit tracks the data, NOT at the
    // first observation: Kirby2's x=9.65 point is the largest residual in all 151
    // observations (data 0.0082, certified fit 0.5808), so a test written there
    // measures the dataset's outlier rather than the kernel.
    #[test]
    fn eval_kirby2_matches_data_where_the_certified_fit_holds() {
        let mid = model().eval(&[100.0], &KIRBY2);
        assert!(
            (mid - 12.944).abs() < 0.25,
            "at x=100 expected ~12.94, got {mid}"
        );
        let top = model().eval(&[371.3], &KIRBY2);
        assert!(
            (top - 92.2).abs() < 0.25,
            "at x=371.3 expected ~92.2, got {top}"
        );
    }

    #[test]
    fn zero_denominator_returns_nan() {
        // D = 1 + b1·x = 0 at x = 1 when b1 = -1.
        let p = [1.0_f64, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0];
        assert!(model().eval(&[1.0], &p).is_nan());
        let j = model().jacobian(&[1.0], &p);
        assert!(j.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn constant_when_all_but_a0_vanish() {
        // N = a0, D = 1 → y = a0 for every x.
        let p = [2.5_f64, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        for x in [-3.0, 0.0, 1.0, 7.5] {
            assert_relative_eq!(model().eval(&[x], &p), 2.5, epsilon = 1e-12);
        }
    }

    #[test]
    fn jacobian_shape_and_finiteness() {
        let j = model().jacobian(&[2.0], &KIRBY2);
        assert_eq!(j.len(), 7);
        assert!(j.iter().all(|v| v.is_finite()), "{j:?}");
    }

    #[test]
    fn jacobian_matches_finite_difference() {
        // The x range spans the three NIST datasets of this kernel: Thurber (−3.07 to
        // 2.20), Kirby2 (9.65 to 371.3) and Hahn1 (14.13 to 851.61).
        let param_sets = [
            KIRBY2,                                   // certified Kirby2 fit (nominal)
            [1e-3, 1e-3, 1e-3, 0.0, 1e-3, 1e-3, 0.0], // small coefficients
            [5.0, -2.0, 3.0, -0.5, 0.2, -0.1, 0.05],  // offset/negative, cubic terms active
        ];
        let xs = [
            -3.0_f64, 0.5, 1.0, 2.0, 3.25, 5.0, 10.0, 50.0, 100.0, 300.0, 850.0,
        ];
        for p in param_sets {
            for &x in &xs {
                let (_, d0) = nd(x, &p);
                if d0 == 0.0 {
                    continue; // domain-guard boundary, covered by its own test
                }
                let errors = difference_errors(&model(), &[x], &p);
                assert!(
                    errors.iter().all(|e| *e < 1e-6),
                    "{p:?} at {x:?}: {errors:?}"
                );
            }
        }
    }

    #[test]
    fn eval_slice_matches_scalar() {
        let xs = [9.65_f64, 10.74, 20.42, 40.12, 100.5, 200.0];
        let mut out = vec![0.0_f64; xs.len()];
        model().eval_slice_into(&xs, &KIRBY2, &mut out);
        for (&xi, &got) in xs.iter().zip(out.iter()) {
            assert_relative_eq!(got, model().eval(&[xi], &KIRBY2), epsilon = 1e-12);
        }
    }

    #[test]
    fn jac_slice_matches_scalar() {
        let xs = [9.65_f64, 20.42, 100.5];
        let mut out = vec![0.0_f64; xs.len() * 7];
        model().jac_slice_into(&xs, &KIRBY2, &[Tangent::Unit; 7], &mut out);
        for (i, &xi) in xs.iter().enumerate() {
            let j = model().jacobian(&[xi], &KIRBY2);
            for k in 0..7 {
                assert_relative_eq!(out[i * 7 + k], j[k], epsilon = 1e-12);
            }
        }
    }
}
