//! The exponentially-modified Gaussian with its tail to low `x`, and the integral of the one with its
//! tail to high `x`.
//!
//! Both use one function of `u`, the distance from the centre in the direction of the tail. With
//! `N` the Gaussian of area 1, `a = γσ`, `v = u/σ` and `w = a − v`, the curve of area 1 is `a·N·M(w)`,
//! and its derivatives are combinations of
//!
//! ```text
//! Jₙ(w) = ∫₀^∞ sⁿ·exp(−w·s − s²/2) ds,   J₀ = M = √(π/2)·erfcx(w/√2)
//! ```
//!
//! which are all positive. In the limit of a Gaussian (large `a`) the textbook form of the
//! derivatives loses digits as `a²`; these do not.

use std::f64::consts::{FRAC_1_SQRT_2, PI, SQRT_2};

use crate::faddeeva::erfcx;
use crate::numdiff::size_or;
use crate::{DerivativeRule, Model, Partials};

/// Above this `w`, `J₁/J₀` and `J₂/J₀` come from the recurrence run downwards.
const RECURRENCE_FROM: f64 = 4.0;

/// `J₁(w)` and `J₂(w)` for `w ≥ 0`, given `J₀(w)`.
///
/// `J₁ = 1 − w·J₀` and `J₂ = J₀ − w·J₁` lose digits as `w²` and `w⁴`. From 4 on the
/// recurrence `n·Jₙ₋₁ = Jₙ₊₁ + w·Jₙ` runs downwards instead, where it is stable and adds
/// positive terms only (Miller's algorithm). The start is far enough up for an error below 1e-16.
fn moments(w: f64, j0: f64) -> (f64, f64) {
    if w < RECURRENCE_FROM {
        let j1 = 1.0 - w * j0;
        return (j1, j0 - w * j1);
    }
    let start = if w < 6.0 { 40 } else { 24 };
    // Ratios Jₙ/Jₙ₋₁, which neither overflow nor underflow.
    let mut ratio = 0.0;
    let mut above = 0.0;
    for n in (1..=start).rev() {
        above = ratio;
        ratio = f64::from(n) / (w + ratio);
    }
    (j0 * ratio, j0 * ratio * above)
}

/// The curve of area 1 at one point, and what its derivatives share.
pub(crate) struct Tail {
    sigma: f64,
    gamma: f64,
    /// `γσ`.
    a: f64,
    /// `u/σ`.
    v: f64,
    /// `a − v`.
    w: f64,
    /// `exp(−v²/2)`.
    gauss: f64,
    /// `exp(a²/2 − a·v)·erfc(w/√2)`, which is `2σ·N·J₀(w)`.
    pub(crate) decay: f64,
    /// `N(u)`, the Gaussian of area 1.
    normal: f64,
    /// `N·J₀(w)`, finite where `J₀` alone is not.
    j0: f64,
    /// `N·J₁(w)`.
    pub(crate) j1: f64,
    /// `N·J₂(w)`.
    j2: f64,
}

impl Tail {
    #[inline]
    pub(crate) fn new(u: f64, sigma: f64, gamma: f64) -> Self {
        let sigma = sigma.abs();
        let (a, v) = (gamma * sigma, u / sigma);
        let w = a - v;
        // The order of the operations is that of `ExpGaussian`, so that the mirror image rounds alike.
        let gauss = (-u * u / (2.0 * sigma * sigma)).exp();
        let z = (gamma * sigma * sigma - u) / (SQRT_2 * sigma);
        let normal = gauss / (sigma * (2.0 * PI).sqrt());
        let (decay, j1, j2);
        if z >= 0.0 {
            // exp(a²/2 − a·v) overflows on this side; the product does not.
            let scaled = erfcx(z);
            let (first, second) = moments(w.max(0.0), (0.5 * PI).sqrt() * scaled);
            decay = gauss * scaled;
            j1 = normal * first;
            j2 = normal * second;
        } else {
            // J₀ overflows for w < −38; N·J₀ does not, and nothing cancels on this side.
            decay = (-gamma * u + 0.5 * a * a).exp() * libm::erfc(z);
            let j0 = 0.5 * decay / sigma;
            j1 = normal - w * j0;
            j2 = j0 - w * j1;
        }
        Self {
            sigma,
            gamma,
            a,
            v,
            w,
            gauss,
            decay,
            normal,
            j0: 0.5 * decay / sigma,
            j1,
            j2,
        }
    }

    /// The curve of area 1.
    #[inline]
    fn peak(&self) -> f64 {
        0.5 * self.gamma * self.decay
    }

    /// Its derivative by `u`, divided by `γ`: `N − a·N·J₀`.
    #[inline]
    pub(crate) fn slope(&self) -> f64 {
        if self.w >= 0.0 {
            self.j1 - self.v * self.j0
        } else {
            self.normal - self.a * self.j0
        }
    }

    /// Its derivative by `σ > 0`.
    #[inline]
    fn by_sigma(&self) -> f64 {
        self.a * self.bend() / self.sigma
    }

    /// Its derivative by `σ > 0`, divided by `γ`.
    #[inline]
    pub(crate) fn bend(&self) -> f64 {
        let (a, v) = (self.a, self.v);
        if self.w >= 0.0 {
            v * v * self.j0 - (a + v) * self.j1
        } else {
            a * a * self.j0 - (a + v) * self.normal
        }
    }

    /// Its derivative by `γ`.
    #[inline]
    fn by_gamma(&self) -> f64 {
        let part = if self.w >= 0.0 {
            self.j2 - self.v * self.j1
        } else {
            self.j0 * (1.0 + self.a * self.w) - self.a * self.normal
        };
        self.sigma * part
    }

    /// The integral of the curve from `u = −∞`.
    ///
    /// It is `Φ(v) − σ·N·J₀(w)`, a difference of almost equal numbers when the tail is long
    /// (small `a`). There it is the Taylor series of `J₀(−v) − J₀(−v + a)` in `a`, which has the
    /// coefficients `(−1)ⁿ⁺¹·Jₙ(−v)/n!`.
    #[inline]
    fn integral(&self) -> f64 {
        let (a, v) = (self.a, self.v);
        if a.abs() * v.max(1.0) >= 0.1 {
            if v < 0.0 && self.w >= 0.0 {
                // The common factor stays outside, so that its rounding is not magnified.
                let ahead = erfcx(-v * FRAC_1_SQRT_2) - erfcx(self.w * FRAC_1_SQRT_2);
                return 0.5 * self.gauss * ahead;
            }
            return 0.5 * (libm::erfc(-v * FRAC_1_SQRT_2) - self.decay);
        }
        if v < -RECURRENCE_FROM {
            return self.integral_far_left();
        }
        let phi = 0.5 * libm::erfc(-v * FRAC_1_SQRT_2);
        let gauss = self.sigma * self.normal;
        // σ·N·Jₙ(−v) for n = 0 and 1.
        let (mut before, mut now) = (phi, gauss + v * phi);
        let (mut power, mut sum) = (a, 0.0);
        for n in 1..=12 {
            let n = f64::from(n);
            sum += power * now;
            power *= -a / (n + 1.0);
            (before, now) = (now, n * before + v * now);
        }
        sum
    }

    /// [`Tail::integral`] for a long tail at `v < −4`, where the upward recurrence loses digits.
    #[cold]
    fn integral_far_left(&self) -> f64 {
        let w = -self.v;
        // Ratios Jₙ/Jₙ₋₁ from above, as in `moments`.
        let mut ratios = [0.0; 13];
        let mut ratio = 0.0;
        for n in (1..=40_u8).rev() {
            ratio = f64::from(n) / (w + ratio);
            if let Some(slot) = ratios.get_mut(usize::from(n)) {
                *slot = ratio;
            }
        }
        let (mut term, mut sum) = (-0.5 * self.gauss * erfcx(w * FRAC_1_SQRT_2), 0.0);
        for (n, ratio) in (0_u8..).zip(ratios).skip(1) {
            term *= -self.a * ratio / f64::from(n);
            sum += term;
        }
        sum
    }
}

fn lengths(params: &[f64]) -> Vec<f64> {
    let (sigma, gamma) = (params[2].abs(), params[3]);
    vec![
        size_or(params[0], 1.0),
        sigma,
        sigma,
        size_or(gamma, 1.0 / sigma),
    ]
}

fn names() -> Vec<std::borrow::Cow<'static, str>> {
    vec![
        "amplitude".into(),
        "center".into(),
        "sigma".into(),
        "gamma".into(),
    ]
}

/// Exponentially-modified Gaussian with its tail to low `x`: the mirror image of
/// [`ExpGaussian`](crate::emg::ExpGaussian) at `center`.
///
/// ```text
/// f(x) = A · (γ/2) · exp[γ(x − c) + (γσ)²/2] · erfc[(x − c + γσ²)/(σ√2)]
/// ```
///
/// Parameters (in order): `[amplitude, center, sigma, gamma]`
///
/// - `amplitude` — area of the peak.
/// - `center`, `sigma` — centre and standard deviation of the Gaussian.
/// - `gamma` — rate of the exponential, `γ > 0`; the tail is `1/γ` long.
pub struct ExpGaussianLeft;

impl Model for ExpGaussianLeft {
    #[inline]
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        params[0] * Tail::new(params[1] - x[0], params[2], params[3]).peak()
    }

    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let a = params[0];
        let at = Tail::new(params[1] - x[0], params[2], params[3]);
        out.set(0, || at.peak());
        out.set(1, || a * params[3] * at.slope());
        out.set(2, || a * at.by_sigma() * params[2].signum());
        out.set(3, || a * at.by_gamma());
    }

    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        lengths(params)
    }

    /// `amplitude` is an area; the height per unit of it is that of the mirror image.
    fn linear_reach(&self, params: &[f64], axis: &[f64]) -> Vec<Option<f64>> {
        crate::emg::ExpGaussian.linear_reach(params, axis)
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        names()
    }
}

/// Integral of [`ExpGaussian`](crate::emg::ExpGaussian) from `−∞`: a step from 0 to `amplitude`,
/// rounded by a Gaussian and followed by an exponential approach to its height.
///
/// ```text
/// f(x) = A · [Φ(v) − exp(a²/2 − a·v)·Φ(v − a)],   v = (x − c)/σ,  a = γσ
/// ```
///
/// with the normal distribution function `Φ`. Parameters (in order):
/// `[amplitude, center, sigma, gamma]`
///
/// - `amplitude` — height of the step.
/// - `center`, `sigma` — centre and standard deviation of the Gaussian.
/// - `gamma` — rate of the exponential, `γ > 0`; for large `γσ` the step is an error function.
pub struct ExpGaussianStep;

impl Model for ExpGaussianStep {
    #[inline]
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        params[0] * Tail::new(x[0] - params[1], params[2], params[3]).integral()
    }

    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let a = params[0];
        let at = Tail::new(x[0] - params[1], params[2], params[3]);
        out.set(0, || at.integral());
        out.set(1, || -a * at.peak());
        out.set(2, || a * at.a * at.slope() * params[2].signum());
        out.set(3, || a * at.sigma * at.sigma * at.j1);
    }

    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        lengths(params)
    }

    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        vec![Some(1.0), None, None, None]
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
    use crate::emg::ExpGaussian;
    use crate::testing::SplitMix64;

    /// The mirror image, to 1.5e-15 of the largest value: two forms of the curve, each within 7.5e-16 of it.
    /// The rounding of `2c − x` moves the point
    /// by up to half a spacing of the doubles there, which is why the centres stay within a few widths of 0.
    #[test]
    fn the_left_tail_is_the_mirror_image_of_the_right_one() {
        let mut draw = SplitMix64(44);
        for (c, sigma, gamma) in [(0.0, 1.0, 0.8), (1.5, 0.8, 2.0), (-2.0, 1.3, 0.3)] {
            let p = [2.5, c, sigma, gamma];
            let pairs: Vec<(f64, f64)> = (0..10_000)
                .map(|_| {
                    let x = draw.between(c - 10.0 * sigma, c + 10.0 * sigma);
                    let mirrored = ExpGaussian.eval(&[2.0 * c - x], &p);
                    (ExpGaussianLeft.eval(&[x], &p), mirrored)
                })
                .collect();
            let largest = pairs.iter().map(|(l, _)| l.abs()).fold(0.0, f64::max);
            let worst = pairs.iter().map(|(l, r)| (l - r).abs()).fold(0.0, f64::max);
            println!("{p:?}: {:.2e}", worst / largest);
            assert!(worst <= 1.5e-15 * largest, "{p:?}: {:e}", worst / largest);
        }
    }

    /// The upward and the downward recurrence where one takes over, and the three forms of the
    /// integral at their two switches.
    #[test]
    fn the_branches_meet() {
        let j0 = (0.5 * PI).sqrt() * erfcx(RECURRENCE_FROM * FRAC_1_SQRT_2);
        let (up, down) = (moments(4.0 - 1e-15, j0), moments(4.0, j0));
        assert!((up.0 / down.0 - 1.0).abs() < 1e-14);
        assert!((up.1 / down.1 - 1.0).abs() < 1e-13);
        let at = |v: f64, a: f64| Tail::new(v, 1.0, a).integral();
        for v in [-6.0_f64, -3.0, 0.5, 5.0] {
            let a = 0.1 / v.max(1.0);
            let (series, difference) = (at(v, a * (1.0 - 1e-15)), at(v, a * (1.0 + 1e-15)));
            assert!((series / difference - 1.0).abs() < 1e-13, "{v}");
        }
        let (left, right) = (at(-4.0 - 1e-15, 0.01), at(-4.0, 0.01));
        assert!((left / right - 1.0).abs() < 1e-13);
    }

    /// The step runs from 0 to its height, and its slope is the peak.
    #[test]
    fn the_step_is_the_integral_of_the_peak() {
        let p = [2.5, 0.4, 0.8, 0.9];
        assert_eq!(ExpGaussianStep.eval(&[-40.0], &p), 0.0);
        assert!((ExpGaussianStep.eval(&[60.0], &p) - 2.5).abs() < 1e-14);
        for x in [-2.0, 0.0, 0.4, 1.0, 5.0] {
            let slope = -ExpGaussianStep.jacobian(&[x], &p)[1];
            let peak = ExpGaussian.eval(&[x], &p);
            assert!((slope / peak - 1.0).abs() < 1e-13, "{x}: {slope} {peak}");
        }
    }

    #[test]
    fn far_from_the_centre_nothing_overflows() {
        for u in [-1e3, -50.0, 50.0, 1e3] {
            for gamma in [0.0, 1e-3, 1.0, 100.0] {
                let p = [1.0, 0.0, 1.0, gamma];
                for kernel in [&ExpGaussianLeft as &dyn Model, &ExpGaussianStep] {
                    assert!(kernel.eval(&[u], &p).is_finite());
                    assert!(kernel.jacobian(&[u], &p).iter().all(|v| v.is_finite()));
                }
            }
        }
    }
}
