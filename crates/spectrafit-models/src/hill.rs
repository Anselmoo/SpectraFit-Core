use crate::numdiff::size_or;
use crate::{Break, DerivativeRule, Model, Partials};

/// Hill curve: a sigmoid over the logarithm of `x`.
///
/// ```text
/// f(x) = A · xⁿ/(x_half^n + xⁿ) = A/(1 + (x_half/x)ⁿ)
/// ```
///
/// Parameters (in order): `[amplitude, x_half, n]`
///
/// - `amplitude` — the value far above `x_half` for `n > 0`, far below it for `n < 0`.
/// - `x_half` — the position of half that value, positive.
/// - `n` — the Hill coefficient, the steepness; at 0 the curve is `A/2` everywhere.
///
/// With a constant for the base this is the form with four parameters,
/// `base + (max − base)/(1 + (x_half/x)^rate)`.
///
/// For `x ≤ 0` the value is the limit for `x → 0`: 0 for `n > 0`, `A` for `n < 0` and `A/2` for
/// `n = 0`. There the derivative by `amplitude` is that limit for `A = 1` and the others are 0.
///
/// # Numerics
///
/// `xⁿ` overflows early, so the curve is the logistic function of `n·ln(x/x_half)`.
pub struct Hill;

/// `ln(x/x_half)`, with its digits where `x` is close to `x_half` and finite for all positive `x`.
#[inline]
fn log_ratio(x: f64, x_half: f64) -> f64 {
    let ratio = x / x_half;
    if (0.5..=2.0).contains(&ratio) {
        ((x - x_half) / x_half).ln_1p()
    } else if ratio.is_normal() {
        ratio.ln()
    } else {
        x.ln() - x_half.ln()
    }
}

/// The curve of height 1, its distance to that height, and `ln(x/x_half)`; at `x ≤ 0` the limits.
#[inline]
fn at(x: f64, x_half: f64, n: f64) -> (f64, f64, f64) {
    if x <= 0.0 {
        let limit = if n > 0.0 {
            0.0
        } else if n < 0.0 {
            1.0
        } else {
            0.5
        };
        return (limit, 0.0, 0.0);
    }
    let log = log_ratio(x, x_half);
    let t = n * log;
    // 1/(1 + e^{−t}) keeps its digits on both sides: it is small only where e^{−t} is large.
    (1.0 / (1.0 + (-t).exp()), 1.0 / (1.0 + t.exp()), log)
}

impl Model for Hill {
    #[inline]
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        params[0] * at(x[0], params[1], params[2]).0
    }

    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, x_half, n) = (params[0], params[1], params[2]);
        let (below, above, log) = at(x[0], x_half, n);
        let slope = a * below * above;
        out.set(0, || below);
        out.set(1, || -slope * n / x_half);
        out.set(2, || slope * log);
    }

    /// The curve changes over `x_half/n` along `x`, and over 1 in `n·ln x`.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let n = params[2].abs().max(1.0);
        vec![size_or(params[0], 1.0), params[1].abs() / n, n]
    }

    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0), None, None]
    }

    /// The power law starts at 0.
    fn breaks(&self, params: &[f64], _moves: &[bool]) -> Vec<Break> {
        vec![Break::of_power(0.0, params[2])]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["amplitude".into(), "x_half".into(), "n".into()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::SplitMix64;

    fn assert_finite(x: f64, p: &[f64; 3]) {
        assert!(Hill.eval(&[x], p).is_finite(), "{p:?} at {x:e}");
        let j = Hill.jacobian(&[x], p);
        assert!(j.iter().all(|v| v.is_finite()), "{p:?} at {x:e}: {j:?}");
    }

    #[test]
    fn finite_at_every_positive_x_and_every_steepness() {
        for x in [1e-300, 1e-100, 1.0, 1e100, 1e300] {
            for n in [-50.0, -1.0, 0.0, 0.5, 2.0, 50.0] {
                assert_finite(x, &[2.0, 1.5, n]);
            }
        }
        let mut draw = SplitMix64(45);
        for _ in 0..10_000 {
            let x = 10.0_f64.powf(draw.between(-300.0, 300.0));
            let x_half = 10.0_f64.powf(draw.between(-300.0, 300.0));
            assert_finite(x, &[2.0, x_half, draw.between(-50.0, 50.0)]);
        }
    }

    #[test]
    fn at_zero_and_below_it_is_the_limit() {
        for x in [0.0, -1.0] {
            for (n, limit) in [(2.0, 0.0), (-2.0, 1.0), (0.0, 0.5)] {
                let p = [3.0, 1.5, n];
                assert_eq!(Hill.eval(&[x], &p), 3.0 * limit);
                assert_eq!(Hill.jacobian(&[x], &p), [limit, 0.0, 0.0]);
            }
        }
        assert_eq!(Hill.eval(&[1e-300], &[3.0, 1.5, -2.0]), 3.0);
    }

    /// Close to `x_half` the derivative by `n` is `A·ln(1 + d)/4` with `d = (x − x_half)/x_half`, and
    /// keeps its digits; the logarithm of the rounded ratio would lose half of them.
    #[test]
    fn the_slope_over_n_keeps_its_digits_near_x_half() {
        let (a, x_half) = (2.0, 3.0);
        for step in [1e-6, -1e-6, 1e-9, -1e-9, 1e-12] {
            let x: f64 = x_half + step;
            let d = (x - x_half) / x_half;
            let exact = 0.25 * a * d * (1.0 - d * (0.5 - d / 3.0));
            let slope = Hill.jacobian(&[x], &[a, x_half, 1e-3])[2];
            assert!((slope / exact - 1.0).abs() < 1e-14, "{step:e}: {slope:e}");
        }
    }

    /// Near `n = 0` the curve is `A/2 + A·n·ln(x/x_half)/4`: with `n = 1e-9` and `x` up to a factor
    /// 1000 from `x_half` it is within `1.727e-9·A` of `A/2`, and no closer. The slope over `n` there
    /// is `A·ln(x/x_half)/4`.
    #[test]
    fn a_vanishing_steepness_is_smooth() {
        let (a, n) = (0.5, 1e-9);
        let mut worst = 0.0_f64;
        for i in 0..=60 {
            let x = 10.0_f64.powf(f64::from(i) * 0.1 - 3.0);
            let p = [a, 1.0, n];
            worst = worst.max((Hill.eval(&[x], &p) - 0.5 * a).abs());
            let slope = Hill.jacobian(&[x], &p)[2];
            let exact = 0.25 * a * x.ln();
            assert!((slope - exact).abs() <= 1e-5 * exact.abs() + 1e-15);
        }
        assert!(worst <= 1e-9, "{worst:e}");
        assert!((worst / a - 1.727e-9).abs() < 1e-12, "{:e}", worst / a);
    }
}
