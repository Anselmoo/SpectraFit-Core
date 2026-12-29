//! The finite difference of a kernel, and the step of the solver's, both taken from the
//! kernel's own lengths ([`Model::feature_scales`]).
//!
//! A central difference with step `h` has a relative truncation error of about
//! `(h/L)²`, where `L` is the length over which the curve changes, and a
//! relative rounding error of about `ε·L/h`. Both are smallest near
//! `h = ε^(1/3)·L`, which leaves about `ε^(2/3) = 4e-11`. The value of the
//! parameter says nothing about `L`: a peak at position 7100 with width 0.01 needs
//! a step of 6e-8 for its position, and so does the same peak at position 0.

use crate::{Model, Partials};

/// Step of a central difference relative to the length of the parameter, `ε^(1/3)`.
pub(crate) fn relative_step() -> f64 {
    f64::EPSILON.cbrt()
}

/// Step of a forward difference for a parameter at `value` with length `length`, normally
/// from [`Model::feature_scales`].
///
/// The error of a forward difference with step `h` is about `h/2L` from the curvature and
/// `ε·L/h` from the rounding of the curve, equal near `h = √ε·L` (Nocedal and Wright,
/// *Numerical Optimization*, 2nd ed., 2006, §8.1).
///
/// A parameter that is rounded after the step has a second error, `ε·n·L/h`, when its value
/// lies `n` lengths from 0; the best step is then `√(n·ε)·L`. This is the case for the
/// parameters tied to the one that moves: `tied_offset` is the largest `n` among them, 0
/// without a tie. The moving parameter itself has no such error, since the quotient uses the step
/// it really took. Its own `n` counts only when `√ε·L` is below four spacings of the doubles at
/// `value`, so that it moves at all.
///
/// There is no smallest step: a length of 0 gives the step 0.
///
/// # Examples
///
/// ```
/// use spectrafit_models::forward_step;
///
/// // A peak of width 0.01 has the same step at 0 and at 7100.
/// let h = f64::EPSILON.sqrt() * 0.01;
/// assert_eq!(forward_step(0.01, 0.0, 0.0), h);
/// assert_eq!(forward_step(0.01, 7100.0, 0.0), h);
/// // Tied to another peak there, its rounding calls for a longer one.
/// assert!((forward_step(0.01, 7100.0, 7.1e5) - 1.26e-7).abs() < 1e-9);
/// ```
#[must_use]
pub fn forward_step(length: f64, value: f64, tied_offset: f64) -> f64 {
    let relative = f64::EPSILON.sqrt();
    let own_offset = value.abs() / length;
    let cannot_move = relative < 4.0 * f64::EPSILON * own_offset;
    let offset = if cannot_move && own_offset.is_finite() {
        tied_offset.max(own_offset)
    } else {
        tied_offset
    };
    if offset > 1.0 {
        relative * offset.sqrt() * length
    } else {
        relative * length
    }
}

/// The size of `value`, or `instead` when it is exactly 0 and so has no size.
///
/// This is the length of a height, a rate or an exponent. A height of 0 enters
/// its kernel linearly, so that a central difference is exact at any length.
pub(crate) fn size_or(value: f64, instead: f64) -> f64 {
    if value == 0.0 {
        instead
    } else {
        value.abs()
    }
}

/// The largest size among coefficients the curve is linear in, 1 when all are 0.
///
/// A linear coefficient has no truncation error at any step. A step as large as
/// the largest coefficient keeps the change of a small one above the rounding
/// of the others.
pub(crate) fn largest_size(coefficients: &[f64]) -> f64 {
    size_or(coefficients.iter().fold(0.0, |m, c| c.abs().max(m)), 1.0)
}

/// The step nearest to `step` that `value` can really move by, in both directions.
///
/// Adding a step to a parameter rounds the sum: at position 7100 a step of 6e-8 changes
/// by 1e-5 of itself, far more than the error the quotient should have. A step
/// below the spacing of the doubles at `value` gives `NaN`, since the parameter cannot move.
pub(crate) fn representable_step(value: f64, step: f64) -> f64 {
    let moved = (value.abs() + step.abs()) - value.abs();
    if moved == 0.0 && step != 0.0 {
        return f64::NAN;
    }
    moved.copysign(step)
}

/// `f(x, p + steps) − f(x, p − steps)`; `plus` and `minus` are scratch space.
pub(crate) fn symmetric_difference(
    model: &dyn Model,
    x: &[f64],
    params: &[f64],
    steps: &[f64],
    plus: &mut [f64],
    minus: &mut [f64],
) -> f64 {
    for (j, (p, h)) in params.iter().zip(steps).enumerate() {
        plus[j] = p + h;
        minus[j] = p - h;
    }
    model.eval(x, plus) - model.eval(x, minus)
}

/// Central-difference Jacobian of `model` at `x`, for a kernel without a formula.
///
/// `scales` holds one length per parameter, normally [`Model::feature_scales`],
/// and slot `j` of `out` receives `∂f/∂p_j` when it is asked for. The step is `ε^(1/3)·scales[j]` and the
/// quotient uses a step the parameter can really move by. The relative error is about 1e-10
/// where the curve is smooth over a step. A length of 0, or one below about 1e-11 of the
/// parameter, gives `NaN`.
///
/// The standard errors treat every kernel's Jacobian as exact to rounding
/// (`spectrafit-solver`, `covariance.rs`). A kernel that uses this function
/// needs the wider cuts of a finite-difference Jacobian there.
///
/// # Panics
///
/// Panics when `params`, `scales` or `out` is shorter than the number of
/// parameters, or `x` shorter than `model.n_dims()`.
///
/// # Examples
///
/// ```
/// use spectrafit_models::{finite_difference, model_from_str, Model, Partials};
///
/// let gaussian = model_from_str("gaussian").unwrap();
/// let p = [1.0, 7100.0, 0.01];
/// let (x, mut numeric) = ([7100.005], [0.0; 3]);
/// let mut out = Partials::all(&mut numeric);
/// finite_difference(gaussian.as_ref(), &x, &p, &gaussian.feature_scales(&p), &mut out);
/// for (n, exact) in numeric.iter().zip(gaussian.jacobian(&x, &p)) {
///     assert!((n - exact).abs() < 1e-8 * exact.abs());
/// }
/// ```
pub fn finite_difference(
    model: &dyn Model,
    x: &[f64],
    params: &[f64],
    scales: &[f64],
    out: &mut Partials<'_>,
) {
    let n = params.len();
    let (mut plus, mut minus) = (vec![0.0; n], vec![0.0; n]);
    let mut steps = vec![0.0; n];
    for j in 0..n {
        out.set(j, || {
            steps[j] = representable_step(params[j], relative_step() * scales[j]);
            let df = symmetric_difference(model, x, params, &steps, &mut plus, &mut minus);
            let slope = df / (2.0 * steps[j]);
            steps[j] = 0.0;
            slope
        });
    }
}

/// Relative error of every column of the declared Jacobian at `x` against
/// [`finite_difference`] at the kernel's own lengths.
///
/// The error of column `j` is relative to `|J_j|`, but to no less than
/// `1e-3·m/L_j`, with `m = |f| + Σ|J_i|·L_i` the size of the curve. Below that the
/// rounding of the difference, `4e-11·m/L_j`, would decide.
#[cfg(test)]
pub(crate) fn difference_errors(model: &dyn Model, x: &[f64], params: &[f64]) -> Vec<f64> {
    let scales = model.feature_scales(params);
    let exact = model.jacobian(x, params);
    let mut numeric = vec![0.0; params.len()];
    finite_difference(model, x, params, &scales, &mut Partials::all(&mut numeric));
    let size = exact
        .iter()
        .zip(&scales)
        .fold(model.eval(x, params).abs(), |m, (j, l)| m + (j * l).abs());
    exact
        .iter()
        .zip(&numeric)
        .zip(&scales)
        .map(|((j, n), l)| {
            let difference = (j - n).abs();
            if difference == 0.0 {
                0.0
            } else {
                difference / j.abs().max(1e-3 * size / l)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_from_str;

    #[test]
    fn size_of_a_value_and_of_zero() {
        assert_eq!(size_or(-3.0, 7.0), 3.0);
        assert_eq!(size_or(1e-300, 7.0), 1e-300);
        assert_eq!(size_or(0.0, 7.0), 7.0);
        assert_eq!(size_or(-0.0, 7.0), 7.0);
        assert_eq!(largest_size(&[0.5, -2.0, 0.0]), 2.0);
        assert_eq!(largest_size(&[0.0, 0.0]), 1.0);
    }

    #[test]
    fn step_is_the_cube_root_of_epsilon_times_the_length() {
        assert!((relative_step() - 6.055_454_452_393_343e-6).abs() < 1e-20);
        let line = model_from_str("linear").expect("linear");
        let (mut plus, mut minus) = ([0.0; 2], [0.0; 2]);
        let df = symmetric_difference(
            line.as_ref(),
            &[4.0],
            &[1.0, 2.0],
            &[0.5, 0.25],
            &mut plus,
            &mut minus,
        );
        assert_eq!((plus, minus), ([1.5, 2.25], [0.5, 1.75]));
        assert_eq!(df, 4.5);
    }

    #[test]
    fn a_representable_step_is_exact_in_both_directions() {
        for value in [7100.0, -7100.0, 0.0, 1.0, 8192.0] {
            for step in [6e-8, -6e-8, 1.0 / 3.0] {
                let s = representable_step(value, step);
                assert_eq!((value + s) - value, s, "{value} {step}");
                assert_eq!(value - (value - s), s, "{value} {step}");
                assert!((s - step).abs() < 2e-5 * step.abs(), "{value} {step}: {s}");
            }
        }
        assert_eq!(representable_step(7100.0, 0.0), 0.0);
        assert!(representable_step(7100.0, 1e-14).is_nan());
    }

    #[test]
    fn a_length_of_zero_gives_nan() {
        let line = model_from_str("linear").expect("linear");
        let mut out = [0.0; 2];
        finite_difference(
            line.as_ref(),
            &[4.0],
            &[1.0, 2.0],
            &[0.0, 1.0],
            &mut Partials::all(&mut out),
        );
        assert!(out[0].is_nan());
        assert!((out[1] - 1.0).abs() < 1e-9, "{}", out[1]);
    }
}
