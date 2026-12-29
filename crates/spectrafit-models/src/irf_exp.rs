//! An exponential decay seen through an instrument response of Gaussian shape.

use std::borrow::Cow;

use crate::exp_gaussian_forms::Tail;
use crate::numdiff::size_or;
use crate::{DerivativeRule, Model, Partials};

/// The convolution of a Gaussian of area 1 with a decay that starts with the height 1 at 0.
///
/// ```text
/// d(u) = ½·exp(k²σ²/2 − k·u)·erfc[(k·σ − u/σ)/√2]
/// ```
///
/// With a rate `k` of 0 it is a step. Without a width, `σ = 0`, it is the bare decay: 0 before 0 and 1 there.
/// That is the value a measurement that starts at time zero has. The limit of a width towards 0 is ½ there.
///
/// The factor `exp(…)` alone overflows from `σ ≈ 38/k` on, and `erfc` underflows there.
/// [`Tail`] forms their product with `erfcx`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Decay {
    /// The value.
    pub(crate) value: f64,
    /// The derivative by the time `u`.
    pub(crate) by_time: f64,
    /// The derivative by `σ`.
    pub(crate) by_sigma: f64,
    /// The derivative by the rate `k`.
    pub(crate) by_rate: f64,
}

impl Decay {
    /// The value alone.
    #[inline]
    pub(crate) fn value_at(u: f64, sigma: f64, rate: f64) -> f64 {
        if sigma == 0.0 {
            return Self::bare(u, rate).value;
        }
        0.5 * Tail::new(u, sigma, rate).decay
    }

    #[inline]
    pub(crate) fn new(u: f64, sigma: f64, rate: f64) -> Self {
        if sigma == 0.0 {
            return Self::bare(u, rate);
        }
        // The peak of area 1 divided by its rate; so are its derivatives.
        let at = Tail::new(u, sigma, rate);
        Self {
            value: 0.5 * at.decay,
            by_time: at.slope(),
            by_sigma: at.bend() * sigma.signum(),
            // That of the quotient collects to a single term.
            by_rate: -sigma * sigma * at.j1,
        }
    }

    fn bare(u: f64, rate: f64) -> Self {
        let value = if u < 0.0 { 0.0 } else { (-u * rate).exp() };
        Self {
            value,
            by_time: -value * rate,
            by_sigma: 0.0,
            by_rate: -value * u,
        }
    }
}

/// Exponential decay from `center` on, convolved with a Gaussian instrument response.
///
/// ```text
/// f(t) = (A/2)·exp[σ²/(2τ²) − (t − t₀)/τ]·erfc[(σ/τ − (t − t₀)/σ)/√2]
/// ```
///
/// Parameters (in order): `[amplitude, center, sigma, tau]`
///
/// - `amplitude`: height of the decay at its start, before the convolution.
/// - `center`: time zero `t₀`.
/// - `sigma`: standard deviation of the response; at 0 the bare decay, `amplitude` at `t₀` and 0 before it.
/// - `tau`: lifetime, not 0.
#[derive(Debug, Clone, Copy)]
pub struct IrfExp;

impl Model for IrfExp {
    #[inline]
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        params[0] * Decay::value_at(x[0] - params[1], params[2], params[3].recip())
    }

    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (a, rate) = (params[0], params[3].recip());
        let at = Decay::new(x[0] - params[1], params[2], rate);
        out.set(0, || at.value);
        out.set(1, || -a * at.by_time);
        out.set(2, || a * at.by_sigma);
        out.set(3, || -a * at.by_rate * rate * rate);
    }

    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let tau = size_or(params[3], 1.0);
        let sigma = size_or(params[2], tau);
        vec![size_or(params[0], 1.0), sigma, sigma, tau]
    }

    /// The maximum is about `1/(1 + √(2π)·σ/τ)`, exact in both limits, see `ExpGaussian`.
    fn linear_reach(&self, params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        let ratio = (params[2] / params[3]).abs();
        let height = 1.0 / (1.0 + (2.0 * std::f64::consts::PI).sqrt() * ratio);
        vec![Some(height), None, None, None]
    }

    fn varpro_columns(&self) -> Option<Vec<usize>> {
        Some(vec![0])
    }

    fn onset(&self, params: &[f64]) -> Option<f64> {
        (params[2] == 0.0).then_some(params[1])
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<Cow<'static, str>> {
        ["amplitude", "center", "sigma", "tau"]
            .map(Cow::from)
            .to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A width of 1e-9 lifetimes and no width give the same curve and slopes away from the onset.
    #[test]
    fn without_a_width_it_is_the_bare_decay() {
        for u in [-2.0, -0.1, 0.1, 0.9, 5.0] {
            let (narrow, bare) = (Decay::new(u, 1e-9, 1.3), Decay::new(u, 0.0, 1.3));
            assert!((narrow.value - bare.value).abs() < 1e-15);
            assert!((narrow.by_time - bare.by_time).abs() < 1e-15);
            assert!((narrow.by_sigma - bare.by_sigma).abs() < 1e-8);
            assert!((narrow.by_rate - bare.by_rate).abs() < 1e-15);
        }
        let at_zero = Decay::new(0.0, 0.0, 1.3);
        assert_eq!((at_zero.value, at_zero.by_time), (1.0, -1.3));
        assert!((Decay::new(0.0, 1e-12, 1.3).value - 0.5).abs() < 1e-11);
    }

    #[test]
    fn nothing_overflows() {
        for u in [-1e6, -50.0, 0.0, 50.0, 1e6] {
            for sigma in [0.0, 1e-3, 1.0, 1e4] {
                for rate in [0.0, 1e-6, 1.0, 1e3] {
                    let at = Decay::new(u, sigma, rate);
                    let all = [at.value, at.by_time, at.by_sigma, at.by_rate];
                    assert!(
                        all.iter().all(|v| v.is_finite()),
                        "{u} {sigma} {rate}: {at:?}"
                    );
                    assert!((0.0..=1.0).contains(&at.value));
                }
            }
        }
    }
}
