use crate::numdiff::size_or;
use crate::Partials;
use crate::{DerivativeRule, Model};

/// Asymmetric IR band: a Gaussian multiplied by a logistic sigmoid.
///
/// `f(x) = A·exp(−(x − c)²/(2σ²)) · 1/(1 + exp(−k·(x − c)))`.
///
/// Parameters (in order): `[amplitude, center, sigma, k]`. `amplitude` is the Gaussian scale
/// (peak ≈ A/2 at center because of the sigmoid); `k` is the asymmetry. The sigmoid exponent
/// is clamped to ≤ 50 to avoid overflow — the numpy oracle clamps identically
/// (`np.clip(-k*(x-c), None, 50.0)`), so numpy↔Rust parity is exact.
pub struct AsymIr;

impl Model for AsymIr {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (a, c, sigma, k) = (params[0], params[1], params[2], params[3]);
        let dx = x[0] - c;
        let g = a * (-(dx * dx) / (2.0 * sigma * sigma)).exp();
        let arg = (-(k * dx)).min(50.0);
        g / (1.0 + arg.exp())
    }

    /// With `d = x − c`, `G` the Gaussian factor, `S = 1/(1 + e)`, `e = exp(−kd)` and
    /// `t = A·G·S(1 − S) = A·G·e·S²`:
    ///
    /// - `∂f/∂c = A·G·S·d/σ² − k·t`, `∂f/∂σ = A·G·S·d²/σ³`, `∂f/∂k = d·t`
    ///
    /// `t` is 0 where the exponent `−kd` is held at 50, since the sigmoid is constant there.
    #[inline]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, c, sigma, k) = (params[0], params[1], params[2], params[3]);
        let d = x[0] - c;
        let z = d / sigma;
        let gauss = (-0.5 * z * z).exp();
        let exponent = -(k * d);
        let e = exponent.min(50.0).exp();
        let sigmoid = 1.0 / (1.0 + e);
        let t = if exponent > 50.0 {
            0.0
        } else {
            a * gauss * e * sigmoid * sigmoid
        };
        let gs = gauss * sigmoid;
        out.set(0, || gs);
        out.set(1, || a * gs * z / sigma - t * k);
        out.set(2, || a * gs * z * z / sigma);
        out.set(3, || t * d);
    }

    /// The sigmoid is `1/|k|` wide. Over one `sigma` it changes with `k` on the length
    /// `1/sigma`, also at `k = 0`.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let (a, sigma, k) = (params[0], params[2].abs(), params[3].abs());
        vec![
            size_or(a, 1.0),
            sigma / (1.0 + k * sigma),
            sigma,
            1.0 / sigma,
        ]
    }

    /// The band is between half and once `amplitude` high.
    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0), None, None, None]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec![
            "amplitude".into(),
            "center".into(),
            "sigma".into(),
            "k".into(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn eval_at_center_is_half_amplitude() {
        // At x == center, dx = 0 ⇒ Gaussian = A, sigmoid = 1/(1+1) = 0.5.
        let v = AsymIr.eval(&[1.5], &[4.0, 1.5, 0.8, 1.0]);
        assert_relative_eq!(v, 2.0, epsilon = 1e-12);
    }

    #[test]
    fn param_names_and_jacobian() {
        assert_eq!(
            AsymIr
                .param_names()
                .iter()
                .map(|c| c.as_ref())
                .collect::<Vec<_>>(),
            &["amplitude", "center", "sigma", "k"]
        );
        assert_eq!(AsymIr.jacobian(&[1.0], &[4.0, 1.5, 0.8, 1.0]).len(), 4);
    }

    // ----- Limiting-case asymptotic (ground-truth verification) -----
    //
    // At k = 0 the sigmoid collapses to a constant 1/2 (1/(1+exp(0))):
    //
    //     AsymIr(A, c, σ, k=0)  ≡  Gaussian(A/2, c, σ)   at every x
    //
    // Catches: missing/wrong constant factor in the no-asymmetry case,
    // sigmoid-evaluation bugs that break the k=0 symmetric reduction.

    #[test]
    fn k_zero_equals_half_gaussian() {
        use crate::gaussian::Gaussian;
        let asym = AsymIr;
        let gauss = Gaussian;
        let a = 5.0_f64;
        let c = 0.3_f64;
        let sigma = 0.8_f64;
        let p_asym = [a, c, sigma, 0.0]; // k = 0 → symmetric
        let p_gauss = [a / 2.0, c, sigma];
        for &xi in &[-2.0_f64, -0.5, c, 0.5, 2.0] {
            assert_relative_eq!(
                asym.eval(&[xi], &p_asym),
                gauss.eval(&[xi], &p_gauss),
                epsilon = 1e-12
            );
        }
    }

    #[test]
    fn the_sigmoid_has_no_derivative_where_its_exponent_is_held() {
        // With k = 1 the exponent is −x: 50 at x = −50, the last point that still moves.
        let p = [1.0, 0.0, 30.0, 1.0];
        let held = (-50.0_f64).next_down();
        assert_eq!(AsymIr.jacobian(&[held], &p)[3], 0.0);
        assert!(AsymIr.jacobian(&[-50.0], &p)[3] < 0.0);
        assert!(AsymIr.jacobian(&[(-50.0_f64).next_up()], &p)[3] < 0.0);
        // The Gaussian factor still moves the curve there.
        assert!(AsymIr.jacobian(&[held], &p)[2] > 0.0);
    }
}
