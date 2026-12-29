use crate::numdiff::size_or;
use crate::{DerivativeRule, Model, Partials};

/// Sine wave.
///
/// ```text
/// f(x) = A · sin(ω·x + φ)
/// ```
///
/// Parameters (in order): `[amplitude, omega, phase]`
///
/// - `amplitude` — half the distance between maximum and minimum.
/// - `omega` — angular frequency in radians per unit of `x`; the period is `2π/ω`.
/// - `phase` — phase at `x = 0`, in radians.
///
/// # Identifiability
///
/// - `(A, φ)` and `(−A, φ + π)` are the same curve, as are phases `2π` apart. So are
///   `(A, ω, φ)` and `(−A, −ω, −φ)`. Bound `amplitude` and `omega` by 0 and `phase` to one turn if
///   the numbers are to be compared.
/// - For `ω → 0` the curve is the constant `A·sin φ`, and amplitude and phase cannot be told apart.
/// - `omega` and `phase` are correlated the more, the further the data lie from 0. Centre `x` first.
/// - The misfit over `omega` has many minima, about `2π/(length of x)` apart. A start value has to be
///   closer than that, for example from the largest peak of a periodogram.
pub struct Sinusoid;

impl Model for Sinusoid {
    #[inline]
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        params[0] * (params[1] * x[0] + params[2]).sin()
    }

    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (sin, cos) = (params[1] * x[0] + params[2]).sin_cos();
        out.set(0, || sin);
        out.set(1, || params[0] * x[0] * cos);
        out.set(2, || params[0] * cos);
    }

    /// A phase has the length 1.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        vec![size_or(params[0], 1.0), size_or(params[1], 1.0), 1.0]
    }

    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0), None, None]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["amplitude".into(), "omega".into(), "phase".into()]
    }
}
