//! Two exponential decays convolved with each other: the peak and its integral.

use crate::numdiff::size_or;
use crate::{Break, DerivativeRule, Model, Partials};

/// Below this argument [`Moments::new`] sums a series.
const SERIES_BELOW: f64 = 1.0;

/// Moments of `exp(−t·s)` over `s` from 0 to 1, for `t ≥ 0`. All are positive, and none is formed as
/// a small difference, so they keep their digits down to `t = 0`, where two rates are equal.
#[derive(Clone, Copy)]
struct Moments {
    /// `∫ exp(−t·s) ds = (1 − e^{−t})/t`.
    zeroth: f64,
    /// `∫ s·exp(−t·s) ds = (1 − (1 + t)·e^{−t})/t²`.
    first: f64,
    /// `∫ (1 − s)·exp(−t·s) ds`.
    rest: f64,
}

impl Moments {
    #[inline]
    fn new(t: f64) -> Self {
        let zeroth = if t == 0.0 { 1.0 } else { -(-t).exp_m1() / t };
        let first = if t < SERIES_BELOW {
            // e^{−t}·Σ tⁿ/(n + 2)!, every term positive.
            let sum = (3..=18)
                .rev()
                .fold(1.0, |sum, n| 1.0 + sum * t / f64::from(n));
            0.5 * (-t).exp() * sum
        } else if t.is_infinite() {
            0.0
        } else {
            (1.0 - (1.0 + t) * (-t).exp()) / t / t
        };
        Self {
            zeroth,
            first,
            rest: zeroth - first,
        }
    }
}

/// Both curves at a distance `u ≥ 0` behind the onset, written with the slower and the faster rate.
struct After {
    u: f64,
    slow: f64,
    fast: f64,
    /// Whether `lam1` is the slower one.
    in_order: bool,
    /// `exp(−slow·u)`.
    decay: f64,
    /// Moments for `(fast − slow)·u`.
    gap: Moments,
}

impl After {
    /// `None` before the onset, where both curves are 0.
    #[inline]
    fn new(x: f64, params: &[f64]) -> Option<Self> {
        let (c, lam1, lam2) = (params[1], params[2], params[3]);
        let u = x - c;
        if u < 0.0 {
            return None;
        }
        let in_order = lam1 <= lam2;
        let (slow, fast) = if in_order { (lam1, lam2) } else { (lam2, lam1) };
        Some(Self {
            u,
            slow,
            fast,
            in_order,
            decay: (-slow * u).exp(),
            gap: Moments::new((fast - slow) * u),
        })
    }

    /// The peak of area 1.
    #[inline]
    fn peak(&self) -> f64 {
        self.slow * self.fast * (self.u * self.decay) * self.gap.zeroth
    }

    /// The integral of [`After::peak`] from the onset, as a sum of positive terms.
    #[inline]
    fn step(&self) -> f64 {
        let a = self.slow * self.u;
        if a < 0.0 {
            return self.growing_step(a);
        }
        a * a * Moments::new(a).first
            + a * self.decay * ((self.fast - self.slow) * self.u) * self.gap.rest
    }

    /// [`After::step`] for a negative rate, `a = slow·u < 0`.
    ///
    /// With `b = fast·u` the step is `a·b` times the second divided difference of `exp(−t)` at 0, `a`
    /// and `b`. Shifted by `a` it is `exp(−a)` times that at 0, `−a` and `b − a`, none negative.
    fn growing_step(&self, a: f64) -> f64 {
        let gap = (self.fast - self.slow) * self.u;
        let (near, far) = if -a <= gap { (-a, gap) } else { (gap, -a) };
        let between = far - near;
        let sum =
            near * Moments::new(near).first + (-near).exp() * between * Moments::new(between).rest;
        a * (self.fast * self.u) * self.decay * (sum / far)
    }

    /// The parameter positions of the slower and of the faster rate.
    #[inline]
    fn rates(&self) -> (usize, usize) {
        if self.in_order {
            (2, 3)
        } else {
            (3, 2)
        }
    }
}

/// `x`-independent facts of both kernels: the lengths, and their parameter names.
fn lengths(params: &[f64]) -> Vec<f64> {
    let (lam1, lam2) = (params[2].abs(), params[3].abs());
    let rate = size_or(lam1.max(lam2), 1.0);
    vec![
        size_or(params[0], 1.0),
        1.0 / rate,
        size_or(lam1, rate),
        size_or(lam2, rate),
    ]
}

fn names() -> Vec<std::borrow::Cow<'static, str>> {
    vec![
        "amplitude".into(),
        "center".into(),
        "lam1".into(),
        "lam2".into(),
    ]
}

/// Exponential decay convolved with a second one, a peak with a sharp onset.
///
/// ```text
/// f(x) = A · λ₁λ₂/(λ₂ − λ₁) · (exp(−λ₁u) − exp(−λ₂u)),   u = x − c ≥ 0
/// ```
///
/// and 0 for `u < 0`. Parameters (in order): `[amplitude, center, lam1, lam2]`
///
/// - `amplitude` — area of the peak.
/// - `center` — the onset, not the maximum, which lies `ln(λ₂/λ₁)/(λ₂ − λ₁)` behind it.
/// - `lam1`, `lam2` — the two decay rates. The curve does not change when they are
///   exchanged, so a fit cannot tell which is which; start them apart.
///
/// The rates of a decay are positive, and only then is `amplitude` an area. No bound enforces it:
/// with a negative rate the formula still holds, for a curve that grows without limit.
///
/// Equal rates are no exception: the curve is then `A·λ²·u·exp(−λu)`, and value and derivatives go
/// over into it smoothly. At the onset the slope jumps, so the derivative by `center` has
/// two sides there; the kernel gives that behind it.
pub struct ExpConvExp;

impl Model for ExpConvExp {
    #[inline]
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        After::new(x[0], params).map_or(0.0, |at| params[0] * at.peak())
    }

    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let a = params[0];
        let Some(at) = After::new(x[0], params) else {
            return out.fill(0.0);
        };
        let (slow, fast) = at.rates();
        let (u, early) = (at.u, at.slow * at.u);
        let fast_decay = (-(at.fast - at.slow) * u).exp();
        out.set(0, || at.peak());
        out.set(1, || {
            a * at.slow * at.fast * at.decay * (early * at.gap.zeroth - fast_decay)
        });
        out.set(slow, || {
            a * at.fast * (u * at.decay) * (at.gap.zeroth - early * at.gap.rest)
        });
        out.set(fast, || {
            a * at.slow * (u * at.decay) * (fast_decay - early * at.gap.first)
        });
    }

    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        lengths(params)
    }

    /// `amplitude` is an area. The peak is about `1/(1/λ₁ + 1/λ₂)` high per unit of it: the smaller
    /// rate when they are far apart, and 1.36 times its height when they are equal.
    fn linear_reach(&self, params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        let height = 1.0 / (1.0 / params[2].abs() + 1.0 / params[3].abs());
        vec![Some(height), None, None, None]
    }

    /// The onset, a kink of the curve and a jump of its derivative over `center`.
    fn breaks(&self, params: &[f64], _moves: &[bool]) -> Vec<Break> {
        vec![Break::plain(params[1])]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        names()
    }
}

/// Integral of [`ExpConvExp`] from the onset: a step from 0 to `amplitude`.
///
/// ```text
/// f(x) = A · [1 − (λ₂·exp(−λ₁u) − λ₁·exp(−λ₂u))/(λ₂ − λ₁)],   u = x − c ≥ 0
/// ```
///
/// and 0 for `u < 0`. Parameters (in order): `[amplitude, center, lam1, lam2]`, as in
/// [`ExpConvExp`], except that `amplitude` is the height of the step, which it reaches for
/// positive rates only.
pub struct ExpConvExpStep;

impl Model for ExpConvExpStep {
    #[inline]
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        After::new(x[0], params).map_or(0.0, |at| params[0] * at.step())
    }

    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let a = params[0];
        let Some(at) = After::new(x[0], params) else {
            return out.fill(0.0);
        };
        let (slow, fast) = at.rates();
        out.set(0, || at.step());
        out.set(1, || -a * at.peak());
        let u = at.u;
        out.set(slow, || a * at.fast * u * (u * at.decay) * at.gap.rest);
        out.set(fast, || a * at.slow * u * (u * at.decay) * at.gap.first);
    }

    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        lengths(params)
    }

    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0), None, None, None]
    }

    /// The onset, a kink of the curve and a jump of its derivative over `center`.
    fn breaks(&self, params: &[f64], _moves: &[bool]) -> Vec<Break> {
        vec![Break::plain(params[1])]
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        names()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::SplitMix64;

    /// `|f(λ, λ + δ) − f(λ, λ)| ≤ 10·δ·max|∂f/∂λ₂|` for 1000 draws with δ from 1e-12 to 1e-3.
    #[test]
    fn equal_rates_are_no_special_case() {
        let mut draw = SplitMix64(43);
        for _ in 0..1000 {
            let lam = draw.between(0.3, 3.0);
            let delta = 10.0_f64.powf(draw.between(-12.0, -3.0));
            let equal = [draw.between(0.5, 5.0), draw.between(-2.0, 2.0), lam, lam];
            let mut apart = equal;
            apart[3] += delta;
            let xs: Vec<f64> = (0..60)
                .map(|i| equal[1] + (f64::from(i) - 3.0) * 0.2 / lam)
                .collect();
            for kernel in [&ExpConvExp as &dyn Model, &ExpConvExpStep] {
                let slope = xs.iter().map(|x| kernel.jacobian(&[*x], &equal)[3].abs());
                let bound = 10.0 * delta * slope.fold(0.0, f64::max);
                for x in &xs {
                    let change = kernel.eval(&[*x], &apart) - kernel.eval(&[*x], &equal);
                    assert!(
                        change.abs() <= bound,
                        "{apart:?} at {x}: {change} > {bound}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_rates_can_be_exchanged() {
        let (p, q) = ([2.0, 0.3, 0.7, 1.9], [2.0, 0.3, 1.9, 0.7]);
        for kernel in [&ExpConvExp as &dyn Model, &ExpConvExpStep] {
            assert_eq!(kernel.eval(&[1.1], &p), kernel.eval(&[1.1], &q));
            let (a, b) = (kernel.jacobian(&[1.1], &p), kernel.jacobian(&[1.1], &q));
            assert_eq!([a[0], a[1], a[2], a[3]], [b[0], b[1], b[3], b[2]]);
        }
    }

    /// Both sides of the switch between the series and the closed form.
    #[test]
    fn the_moments_are_continuous() {
        let below = Moments::new(1.0 - 1e-16);
        let above = Moments::new(1.0);
        assert!((below.first / above.first - 1.0).abs() < 2e-15);
        assert!((below.rest / above.rest - 1.0).abs() < 2e-15);
        let start = Moments::new(0.0);
        assert_eq!((start.zeroth, start.first, start.rest), (1.0, 0.5, 0.5));
        let far = Moments::new(f64::INFINITY);
        assert_eq!((far.zeroth, far.first), (0.0, 0.0));
    }

    #[test]
    fn nothing_before_the_onset_and_the_slope_behind_it_at_the_onset() {
        let p = [2.0, 0.5, 0.7, 1.9];
        for kernel in [&ExpConvExp as &dyn Model, &ExpConvExpStep] {
            assert_eq!(kernel.eval(&[0.4], &p), 0.0);
            assert_eq!(kernel.jacobian(&[0.4], &p), [0.0; 4]);
            assert_eq!(kernel.eval(&[0.5], &p), 0.0);
        }
        assert_eq!(
            ExpConvExp.jacobian(&[0.5], &p),
            [0.0, -2.0 * 0.7 * 1.9, 0.0, 0.0]
        );
        assert_eq!(ExpConvExpStep.jacobian(&[0.5], &p), [0.0; 4]);
    }
}
