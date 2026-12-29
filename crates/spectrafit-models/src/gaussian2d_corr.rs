use crate::numdiff::size_or;
use crate::{DerivativeRule, Model, Partials};

/// 2-D Gaussian peak with correlated axes, that is with a tilted ellipse as its contour.
///
/// ```text
/// f(x, y) = A · exp(−(a² − 2ρ·a·b + b²)/(2·(1 − ρ²))),   a = (x − cₓ)/σₓ,  b = (y − c_y)/σ_y
/// ```
///
/// Parameters (in order): `[amplitude, center_x, center_y, sigma_x, sigma_y, rho]`
///
/// - `amplitude` — value at the centre; the volume is `2π·A·σₓ·σ_y·√(1 − ρ²)`.
/// - `center_x`, `center_y` — position.
/// - `sigma_x`, `sigma_y` — standard deviations of the projections on each axis.
/// - `rho` — correlation, between −1 and 1. At 0 this is [`Gaussian2D`](crate::gaussian2d::Gaussian2D).
///
/// For `|ρ| ≥ 1` there is no such peak; the value and every derivative are NaN.
pub struct Gaussian2DCorr;

/// One point in units of the widths.
struct Point {
    a: f64,
    b: f64,
    /// `∂/∂a` of the negative exponent.
    by_a: f64,
    /// `∂/∂b` of the negative exponent.
    by_b: f64,
    /// `f/A`.
    unit: f64,
}

impl Point {
    #[inline]
    fn new(x: &[f64], p: &[f64]) -> Self {
        let a = (x[0] - p[1]) / p[3].abs();
        let b = (x[1] - p[2]) / p[4].abs();
        let rho = p[5];
        let free = (1.0 - rho) * (1.0 + rho);
        let free = if free > 0.0 { free } else { f64::NAN };
        // The square completed in a, so that both terms are positive.
        let across = a - rho * b;
        Self {
            a,
            b,
            by_a: across / free,
            by_b: (b - rho * a) / free,
            unit: (-0.5 * (across * across / free + b * b)).exp(),
        }
    }
}

impl Model for Gaussian2DCorr {
    #[inline]
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        params[0] * Point::new(x, params).unit
    }

    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (sx, sy) = (params[3], params[4]);
        let at = Point::new(x, params);
        let f = params[0] * at.unit;
        out.set(0, || at.unit);
        out.set(1, || f * at.by_a / sx.abs());
        out.set(2, || f * at.by_b / sy.abs());
        out.set(3, || f * at.by_a * at.a / sx);
        out.set(4, || f * at.by_b * at.b / sy);
        out.set(5, || f * at.by_a * at.by_b);
    }

    /// A strong correlation makes the peak narrow across its long axis.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let free = ((1.0 - params[5]) * (1.0 + params[5])).max(f64::EPSILON);
        let (sx, sy) = (params[3].abs(), params[4].abs());
        let narrow = free.sqrt();
        vec![
            size_or(params[0], 1.0),
            sx * narrow,
            sy * narrow,
            sx * narrow,
            sy * narrow,
            free,
        ]
    }

    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0), None, None, None, None, None]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec![
            "amplitude".into(),
            "center_x".into(),
            "center_y".into(),
            "sigma_x".into(),
            "sigma_y".into(),
            "rho".into(),
        ]
    }

    fn n_dims(&self) -> usize {
        2
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gaussian2d::Gaussian2D;
    use crate::testing::SplitMix64;

    #[test]
    fn without_correlation_it_is_the_plain_peak() {
        let mut draw = SplitMix64(47);
        for _ in 0..10_000 {
            let x = [draw.between(-5.0, 5.0), draw.between(-5.0, 5.0)];
            let p = [2.5, 0.3, -0.4, draw.between(0.3, 3.0), 1.1, 0.0];
            let difference = Gaussian2DCorr.eval(&x, &p) - Gaussian2D.eval(&x, &p[..5]);
            assert!(difference.abs() <= 1e-15 * p[0], "{p:?} at {x:?}");
        }
    }

    /// The trapezoidal rule over ±12σ converges faster than any power of the step for this integrand.
    #[test]
    fn the_volume_is_the_closed_form() {
        for rho in [-0.95, 0.0, 0.5, 0.95_f64] {
            let p = [2.5, 0.3, -0.4, 0.8, 1.7, rho];
            let (n, h) = (240, 0.1);
            let mut sum = 0.0;
            for i in -(n / 2)..=n / 2 {
                for j in -(n / 2)..=n / 2 {
                    let x = [
                        p[1] + f64::from(i) * h * p[3],
                        p[2] + f64::from(j) * h * p[4],
                    ];
                    sum += Gaussian2DCorr.eval(&x, &p);
                }
            }
            let volume = sum * h * h * p[3] * p[4];
            let want = std::f64::consts::TAU * p[0] * p[3] * p[4] * (1.0 - rho * rho).sqrt();
            assert!((volume / want - 1.0).abs() < 1e-9, "{rho}: {volume} {want}");
        }
    }

    #[test]
    fn a_correlation_of_one_or_more_is_nan() {
        for rho in [-1.0, 1.0, 1.5, f64::NAN] {
            let p = [2.5, 0.3, -0.4, 0.8, 1.7, rho];
            for x in [[0.3, -0.4], [1.0, 1.0]] {
                assert!(Gaussian2DCorr.eval(&x, &p).is_nan());
                let j = Gaussian2DCorr.jacobian(&x, &p);
                assert!(j.iter().all(|v| v.is_nan()), "{j:?}");
            }
        }
    }
}
