use crate::numdiff::size_or;
use crate::Partials;
use crate::{Break, DerivativeRule, Model};

/// Split (asymmetric) Gaussian: a Gaussian with a different width on each side of
/// the center. Covers both "asymmetric split-σ Gaussian" and "bi-Gaussian".
///
/// `f(x) = A · exp(−(x−c)² / (2σ²))` with `σ = σ_L` for `x < c`, else `σ_R`.
///
/// Parameters (in order): `[amplitude, center, sigma_l, sigma_r]`
///
/// - `amplitude` is the peak height at `x == center` (both branches equal `A` there,
///   so the curve is continuous).
/// - `center` is the peak location.
/// - `sigma_l` / `sigma_r` are the left/right Gaussian widths.
///
/// The numpy oracle is identical —
/// `np.where(x < c, A·exp(−½((x−c)/σ_L)²), A·exp(−½((x−c)/σ_R)²))` — so parity is exact.
pub struct SplitGaussian;

impl Model for SplitGaussian {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (a, c, sl, sr) = (params[0], params[1], params[2], params[3]);
        let dx = x[0] - c;
        let sigma = if x[0] < c { sl } else { sr };
        a * (-(dx * dx) / (2.0 * sigma * sigma)).exp()
    }

    /// The derivatives of a Gaussian with the width of the side `x` lies on, the right
    /// one at `x = c` as in `eval`. The column of the other width is 0.
    #[inline]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, c) = (params[0], params[1]);
        let left = x[0] < c;
        let (used, other) = if left { (2, 3) } else { (3, 2) };
        let sigma = params[used];
        let z = (x[0] - c) / sigma;
        let g = (-0.5 * z * z).exp();
        let dc = a * g * z / sigma;
        out.set(0, || g);
        out.set(1, || dc);
        out.set(used, || dc * z);
        out.set(other, || 0.0);
    }

    /// The narrower side sets the length of `center`.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let (left, right) = (params[2].abs(), params[3].abs());
        vec![size_or(params[0], 1.0), left.min(right), left, right]
    }

    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0), None, None, None]
    }

    /// The two sides have the same slope at `center`, but not the same curvature.
    fn breaks(&self, params: &[f64], moves: &[bool]) -> Vec<Break> {
        let center = moves[1].then(|| Break::plain(params[1]));
        center.into_iter().collect()
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec![
            "amplitude".into(),
            "center".into(),
            "sigma_l".into(),
            "sigma_r".into(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn eval_at_center_equals_amplitude() {
        let m = SplitGaussian;
        assert_relative_eq!(m.eval(&[1.5], &[3.0, 1.5, 0.6, 1.2]), 3.0, epsilon = 1e-12);
    }

    #[test]
    fn left_and_right_use_their_own_width() {
        // At ±σ from center the value is A·exp(−0.5) on each side, using its own σ.
        let m = SplitGaussian;
        let p = [4.0, 0.0, 0.6, 1.2];
        assert_relative_eq!(m.eval(&[-0.6], &p), 4.0 * (-0.5_f64).exp(), epsilon = 1e-12);
        assert_relative_eq!(m.eval(&[1.2], &p), 4.0 * (-0.5_f64).exp(), epsilon = 1e-12);
    }

    #[test]
    fn param_names_are_canonical() {
        assert_eq!(
            SplitGaussian
                .param_names()
                .iter()
                .map(|c| c.as_ref())
                .collect::<Vec<_>>(),
            &["amplitude", "center", "sigma_l", "sigma_r"]
        );
    }

    #[test]
    fn jacobian_shape() {
        let j = SplitGaussian.jacobian(&[0.5], &[3.0, 0.0, 0.6, 1.2]);
        assert_eq!(j.len(), 4);
        // x = 0.5 > center ⇒ right width 1.2; ∂/∂A = exp(−0.5²/(2·1.2²)).
        assert_relative_eq!(j[0], (-0.25_f64 / (2.0 * 1.44)).exp(), epsilon = 1e-6);
    }

    // ----- Limiting-case asymptotic (ground-truth verification) -----
    //
    // SplitGaussian reduces to a plain symmetric Gaussian when σ_l == σ_r:
    //
    //     A · exp(−(x−c)²/(2σ²))   with σ_l = σ_r = σ
    //
    // Both branches give the same value at any x, so the curve is identical to
    // a plain Gaussian everywhere — pin this across left/right/center points.

    #[test]
    fn symmetric_widths_equal_plain_gaussian() {
        use crate::gaussian::Gaussian;
        let split = SplitGaussian;
        let gauss = Gaussian;
        let sigma = 0.8_f64;
        let a = 3.5_f64;
        let c = 0.4_f64;
        let p_split = [a, c, sigma, sigma]; // σ_l = σ_r
        let p_gauss = [a, c, sigma];
        for &xi in &[-2.0_f64, -0.6, c, 0.6, 2.0] {
            assert_relative_eq!(
                split.eval(&[xi], &p_split),
                gauss.eval(&[xi], &p_gauss),
                epsilon = 1e-12
            );
        }
    }

    #[test]
    fn each_side_has_its_own_width_column_and_the_centre_is_right() {
        let p = [3.0, 0.5, 0.6, 1.2];
        let left = SplitGaussian.jacobian(&[0.2], &p);
        assert!(left[2] > 0.0 && left[3] == 0.0, "{left:?}");
        let right = SplitGaussian.jacobian(&[0.9], &p);
        assert!(right[3] > 0.0 && right[2] == 0.0, "{right:?}");
        assert_eq!(SplitGaussian.jacobian(&[0.5], &p), [1.0, 0.0, 0.0, 0.0]);
    }
}
