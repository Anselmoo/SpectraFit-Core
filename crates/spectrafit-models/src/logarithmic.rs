use crate::numdiff::size_or;
use crate::reach::change;
use crate::{Break, DerivativeRule, Model, Partials};

/// Natural logarithm of a shifted `x`.
///
/// ```text
/// f(x) = A · ln(x + x_off)
/// ```
///
/// Parameters (in order): `[amplitude, x_off]`
///
/// - `amplitude` — factor of the natural logarithm; for one to base 10 it is that factor over `ln 10`.
/// - `x_off` — shift of `x`, in units of `x`.
///
/// The domain is `x + x_off > 0`. Outside it the value and every derivative are NaN, so a fit
/// cannot take a point there for a good one. Bound `x_off` from below by minus the smallest `x`.
pub struct Logarithmic;

/// `x + x_off` inside the domain, else NaN.
#[inline]
fn argument(x: f64, x_off: f64) -> f64 {
    let u = x + x_off;
    if u > 0.0 {
        u
    } else {
        f64::NAN
    }
}

impl Model for Logarithmic {
    #[inline]
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        params[0] * argument(x[0], params[1]).ln()
    }

    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let u = argument(x[0], params[1]);
        if u.is_nan() {
            return out.fill(f64::NAN);
        }
        out.set(0, || u.ln());
        out.set(1, || params[0] / u);
    }

    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        vec![size_or(params[0], 1.0), size_or(params[1], 1.0)]
    }

    /// The curve has no position of its own, so the reach is the change of the logarithm over the axis.
    fn linear_reach(&self, params: &[f64], axis: &[f64]) -> Vec<Option<f64>> {
        let column = axis.iter().map(|x| argument(*x, params[1]).ln());
        vec![Some(change(column)), None]
    }

    /// The end of the domain.
    fn breaks(&self, params: &[f64], _moves: &[bool]) -> Vec<Break> {
        vec![Break {
            at: -params[1],
            steep: true,
        }]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["amplitude".into(), "x_off".into()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outside_its_domain_everything_is_nan() {
        for u in [0.0, -1e-300, -5.0] {
            let p = [2.0, u];
            assert!(Logarithmic.eval(&[0.0], &p).is_nan(), "{u}");
            let j = Logarithmic.jacobian(&[0.0], &p);
            assert!(j.len() == 2 && j.iter().all(|v| v.is_nan()), "{u}: {j:?}");
        }
        assert!(Logarithmic.eval(&[0.0], &[2.0, 1e-300]).is_finite());
    }
}
