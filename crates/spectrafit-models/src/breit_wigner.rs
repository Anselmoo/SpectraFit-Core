use crate::numdiff::size_or;
use crate::Partials;
use crate::{DerivativeRule, Model};

/// Breit-Wigner-Fano (BWF) resonance: `A·(q·g + (x − c))² / (g² + (x − c)²)`, `g = σ/2`.
///
/// Parameters (in order): `[amplitude, center, sigma, q]`. `amplitude` is a scale factor
/// (peak ≠ A — the asymmetric Fano family, like `fano`); `q` is the asymmetry. numpy oracle
/// identical: `g = σ/2; A*(q*g + (x-c))**2 / (g*g + (x-c)**2)`.
pub struct BreitWigner;

impl Model for BreitWigner {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (a, c, sigma, q) = (params[0], params[1], params[2], params[3]);
        let g = sigma / 2.0;
        let dx = x[0] - c;
        a * (q * g + dx) * (q * g + dx) / (g * g + dx * dx)
    }

    /// With `g = σ/2`, `d = x − c`, `D = g² + d²`, `r = (qg + d)/D` and
    /// `s = (g − qd)/D`: `f = A·r²·D`, `∂f/∂c = −2Arg·s`, `∂f/∂σ = −Ards`,
    /// `∂f/∂q = 2Arg`. The form through `s` keeps its digits in the far wings, where
    /// the quotient rule subtracts two nearly equal terms.
    #[inline]
    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, c, sigma, q) = (params[0], params[1], params[2], params[3]);
        let g = sigma / 2.0;
        let d = x[0] - c;
        let denominator = g * g + d * d;
        let n = q * g + d;
        let r = n / denominator;
        let s = (g - q * d) / denominator;
        out.set(0, || n * r);
        out.set(1, || -2.0 * a * r * g * s);
        out.set(2, || -a * r * d * s);
        out.set(3, || 2.0 * a * r * g);
    }

    /// The curve is quadratic in `q`, which is added to the reduced position `2d/σ`.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let (a, sigma, q) = (params[0], params[2].abs(), params[3].abs());
        vec![size_or(a, 1.0), sigma, sigma, 1.0 + q]
    }

    /// The highest point of the resonance is `1 + q²` times `amplitude`, as for `fano`.
    fn linear_reach(&self, params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        let height = 1.0 + params[3] * params[3];
        vec![Some(height), None, None, None]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec![
            "amplitude".into(),
            "center".into(),
            "sigma".into(),
            "q".into(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn eval_at_center_is_amp_times_q_squared() {
        // At x == center, dx = 0 ⇒ A·(q·g)² / g² = A·q².
        let v = BreitWigner.eval(&[1.5], &[2.0, 1.5, 1.0, 1.7]);
        assert_relative_eq!(v, 2.0 * 1.7 * 1.7, epsilon = 1e-12);
    }

    #[test]
    fn param_names_and_jacobian() {
        assert_eq!(
            BreitWigner
                .param_names()
                .iter()
                .map(|c| c.as_ref())
                .collect::<Vec<_>>(),
            &["amplitude", "center", "sigma", "q"]
        );
        assert_eq!(BreitWigner.jacobian(&[1.0], &[2.0, 1.5, 1.0, 1.7]).len(), 4);
    }
}
