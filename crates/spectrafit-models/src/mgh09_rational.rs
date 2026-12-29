use crate::numdiff::size_or;
use crate::partials::{for_rows, Partials, Tangent};
use crate::{DerivativeRule, Model};

/// Kowalik–Osborne rational function (NIST StRD MGH09 model).
///
/// ```text
/// y = amplitude · (x² + num_lin · x) / (x² + den_lin · x + den_const)
/// ```
///
/// Parameters (in order): `[amplitude, num_lin, den_lin, den_const]`
///
/// Mapping from NIST MGH09 b-parameters:
/// - `amplitude` = b1 (≈ 0.1928)
/// - `num_lin`   = b2 (≈ 0.1913; coefficient of x in the numerator)
/// - `den_lin`   = b3 (≈ 0.1231; coefficient of x in the denominator)
/// - `den_const` = b4 (≈ 0.1361; constant term in the denominator)
///
/// **Domain guard:** `D = x² + den_lin·x + den_const` must be non-zero.
/// The MGH09 certified parameters satisfy `discriminant = den_lin² − 4·den_const < 0`,
/// which means D > 0 for all x. If `D = 0` (or becomes zero during LM search), the
/// function returns `f64::NAN` so the solver backs off.
///
/// **Analytic Jacobian** (let `N = x² + num_lin·x`, `D = x² + den_lin·x + den_const`):
/// - ∂y/∂amplitude = N/D
/// - ∂y/∂num_lin   = amplitude · x / D
/// - ∂y/∂den_lin   = −amplitude · N · x / D²
/// - ∂y/∂den_const = −amplitude · N / D²
pub struct Mgh09Rational;

impl Model for Mgh09Rational {
    fn eval(&self, x: &[f64], p: &[f64]) -> f64 {
        let amplitude = p[0];
        let num_lin = p[1];
        let den_lin = p[2];
        let den_const = p[3];
        let xi = x[0];
        let n = xi * xi + num_lin * xi;
        let d = xi * xi + den_lin * xi + den_const;
        if d == 0.0 {
            return f64::NAN;
        }
        amplitude * n / d
    }

    fn jacobian_into(&self, x: &[f64], p: &[f64], out: &mut Partials<'_>) {
        let amplitude = p[0];
        let num_lin = p[1];
        let den_lin = p[2];
        let den_const = p[3];
        let xi = x[0];
        let n = xi * xi + num_lin * xi;
        let d = xi * xi + den_lin * xi + den_const;
        if d == 0.0 {
            out.fill(f64::NAN);
            return;
        }
        let n_over_d = n / d;
        let inv_d2 = 1.0 / (d * d);
        out.set(0, || n_over_d); // ∂y/∂amplitude = N/D
        out.set(1, || amplitude * xi / d); // ∂y/∂num_lin   = amplitude·x/D
        out.set(2, || -amplitude * n * xi * inv_d2); // ∂y/∂den_lin   = −amplitude·N·x/D²
        out.set(3, || -amplitude * n * inv_d2); // ∂y/∂den_const = −amplitude·N/D²
    }

    /// The denominator changes over `x ~ den_lin + sqrt(den_const)`, the unit of both linear coefficients.
    fn feature_scales(&self, p: &[f64]) -> Vec<f64> {
        let (num_lin, den_lin, den_const) = (p[1].abs(), p[2].abs(), p[3].abs());
        let x_length = size_or(den_lin + den_const.sqrt(), 1.0);
        vec![
            size_or(p[0], 1.0),
            num_lin + x_length,
            x_length,
            size_or(den_const, x_length * x_length),
        ]
    }

    /// `amplitude` is the plateau. `num_lin` is a length, measured by `feature_scales`.
    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0), None, None, None]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec![
            "amplitude".into(),
            "num_lin".into(),
            "den_lin".into(),
            "den_const".into(),
        ]
    }

    fn eval_slice_into(&self, xs: &[f64], params: &[f64], out: &mut [f64]) {
        debug_assert_eq!(out.len(), xs.len());
        let amplitude = params[0];
        let num_lin = params[1];
        let den_lin = params[2];
        let den_const = params[3];
        for (slot, &xi) in out.iter_mut().zip(xs.iter()) {
            let n = xi * xi + num_lin * xi;
            let d = xi * xi + den_lin * xi + den_const;
            *slot = if d == 0.0 {
                f64::NAN
            } else {
                amplitude * n / d
            };
        }
    }

    fn jac_slice_into(&self, xs: &[f64], params: &[f64], tangents: &[Tangent], out: &mut [f64]) {
        debug_assert_eq!(out.len(), xs.len() * tangents.len());
        let amplitude = params[0];
        let num_lin = params[1];
        let den_lin = params[2];
        let den_const = params[3];
        for_rows::<4, _>(xs.iter(), tangents, out, |&xi, out| {
            let n = xi * xi + num_lin * xi;
            let d = xi * xi + den_lin * xi + den_const;
            if d == 0.0 {
                out.fill(f64::NAN);
            } else {
                let inv_d2 = 1.0 / (d * d);
                out.set(0, || n / d); // ∂y/∂amplitude
                out.set(1, || amplitude * xi / d); // ∂y/∂num_lin
                out.set(2, || -amplitude * n * xi * inv_d2); // ∂y/∂den_lin
                out.set(3, || -amplitude * n * inv_d2); // ∂y/∂den_const
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numdiff::difference_errors;
    use approx::assert_relative_eq;

    fn model() -> Mgh09Rational {
        Mgh09Rational
    }

    // MGH09 certified params: b1=0.1928, b2=0.1913, b3=0.1231, b4=0.1361
    // At x=4.0 (first data point):
    //   N = 16 + 0.1913*4 = 16.7652
    //   D = 16 + 0.1231*4 + 0.1361 = 16.6285
    //   y = 0.1928 * 16.7652 / 16.6285 ≈ 0.1944  (matches NIST first obs ~0.1957)
    #[test]
    fn eval_first_mgh09_point_approx() {
        let p = [
            1.9280693458e-01_f64,
            1.9128232873e-01,
            1.2305650693e-01,
            1.3606233068e-01,
        ];
        let y = model().eval(&[4.0], &p);
        assert!((y - 0.1957).abs() < 5e-3, "Expected ~0.1957, got {y}");
    }

    // Domain guard: D = x² + den_lin·x + den_const = 0 → NaN.
    // Construct such a case: x=0, den_const=0 → D=0.
    #[test]
    fn eval_zero_denominator_returns_nan() {
        let p = [1.0_f64, 0.5, 0.0, 0.0]; // D = 0 + 0 + 0 = 0 at x=0
        let y = model().eval(&[0.0], &p);
        assert!(y.is_nan(), "Expected NaN for D=0, got {y}");
    }

    #[test]
    fn jacobian_shape() {
        let j = model().jacobian(&[2.0], &[0.19, 0.19, 0.12, 0.14]);
        assert_eq!(j.len(), 4);
        assert!(
            j.iter().all(|v| v.is_finite()),
            "Jacobian must be finite: {j:?}"
        );
    }

    // At x=0, N=0 so y=0 and ∂y/∂amplitude=0, ∂y/∂num_lin=0, ∂y/∂den_lin=0, ∂y/∂den_const=0
    #[test]
    fn jacobian_at_x_zero() {
        let p = [0.2_f64, 0.2, 0.12, 0.14];
        let j = model().jacobian(&[0.0], &p);
        assert_eq!(j.len(), 4);
        assert_relative_eq!(j[0], 0.0, epsilon = 1e-12); // N/D = 0/D = 0
        assert_relative_eq!(j[1], 0.0, epsilon = 1e-12); // amplitude·x/D = 0
        assert_relative_eq!(j[2], 0.0, epsilon = 1e-12); // -amplitude·N·x/D² = 0
        assert_relative_eq!(j[3], 0.0, epsilon = 1e-12); // -amplitude·N/D² = 0
    }

    // Regimes and x points keep x² + den_lin·x + den_const away from 0.
    const MGH09_REGIMES: [[f64; 4]; 3] = [
        [0.19, 0.19, 0.12, 0.14], // nominal (near-certified MGH09 fit)
        [1e-3, 1e-3, 1e-3, 1e-2], // small amplitude/coefficients
        [5.0, -2.0, 3.0, 8.0],    // offset/negative, wide
    ];
    const MGH09_XS: [f64; 5] = [0.1, 0.5, 1.5, 2.0, 4.0];

    fn check_mgh09_param_central_diff(idx: usize) {
        for p in MGH09_REGIMES {
            for &x in &MGH09_XS {
                let errors = difference_errors(&model(), &[x], &p);
                assert!(errors[idx] < 1e-6, "{p:?} at {x:?}: {errors:?}");
            }
        }
    }

    // FD check for ∂y/∂amplitude
    #[test]
    fn jacobian_fd_amplitude() {
        check_mgh09_param_central_diff(0);
    }

    // FD check for ∂y/∂num_lin
    #[test]
    fn jacobian_fd_num_lin() {
        check_mgh09_param_central_diff(1);
    }

    // FD check for ∂y/∂den_lin
    #[test]
    fn jacobian_fd_den_lin() {
        check_mgh09_param_central_diff(2);
    }

    // FD check for ∂y/∂den_const
    #[test]
    fn jacobian_fd_den_const() {
        check_mgh09_param_central_diff(3);
    }

    #[test]
    fn eval_slice_matches_scalar() {
        let xs: Vec<f64> = [
            4.0, 2.0, 1.0, 0.5, 0.25, 0.167, 0.125, 0.1, 0.0833, 0.0714, 0.0625,
        ]
        .to_vec();
        let p = [
            1.9280693458e-01_f64,
            1.9128232873e-01,
            1.2305650693e-01,
            1.3606233068e-01,
        ];
        let mut out = vec![0.0_f64; xs.len()];
        model().eval_slice_into(&xs, &p, &mut out);
        for (&xi, &bi) in xs.iter().zip(out.iter()) {
            assert_relative_eq!(bi, model().eval(&[xi], &p), epsilon = 1e-10);
        }
    }

    #[test]
    fn jac_slice_matches_scalar() {
        let xs: Vec<f64> = [4.0, 2.0, 1.0, 0.5, 0.25].to_vec();
        let p = [0.19_f64, 0.19, 0.12, 0.14];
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
