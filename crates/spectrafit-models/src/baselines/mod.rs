//! Baselines of a spectrum that need no model of its peaks.
//!
//! Two classes. The first fits a smooth curve again and again, each time with less regard for the points
//! above it, until the fit no longer changes:
//!
//! - [`asls`], [`airpls`] and [`arpls`]: a smooth curve by penalised least squares (Whittaker,
//!   Eilers), with three rules for the weights;
//! - [`modpoly`]: a polynomial, with the data cut down to the last one.
//!
//! The second is a fixed number of minima, maxima and means over windows: [`snip`],
//! [`rolling_ball`] and [`morphological`].
//!
//! All but [`modpoly`] take the points as evenly spaced and know no axis; their widths are in points. Everything
//! runs on the calling thread in time proportional to the number of points, or, for [`snip`], to that
//! times the half window.

mod double_double;
mod modpoly;
mod whittaker;
mod windows;

use std::fmt;

pub use modpoly::modpoly;
pub use whittaker::{airpls, arpls, asls};
pub use windows::{morphological, rolling_ball, snip};

/// When a repeated fit ends.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Repeat {
    /// The most fits after the first one.
    pub max_iter: usize,
    /// The fit has converged when its measure of change is below this.
    pub tol: f64,
}

/// Why the fits of a baseline ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stop {
    /// The change fell below the tolerance.
    Converged,
    /// All allowed fits were made; the last one still changed by more than the tolerance.
    MaxIterations,
    /// Fewer than two points lie below the curve, so no weights follow from it.
    NoPointsBelow,
    /// The method has no repeated fit.
    Direct,
}

/// A baseline with one value per point.
#[derive(Debug, Clone, PartialEq)]
pub struct Baseline {
    /// The baseline at each point.
    pub values: Vec<f64>,
    /// The number of fits made; 0 for a method without a fit.
    pub fits: usize,
    /// Why the fits ended.
    pub stop: Stop,
}

/// Why there is no baseline.
#[derive(Debug, Clone, PartialEq)]
pub enum BaselineError {
    /// The method needs more points.
    TooFewPoints {
        /// The fewest points that will do.
        needed: usize,
        /// The number of points.
        got: usize,
    },
    /// The axis and the values have different lengths.
    ShapeMismatch {
        /// Points of the axis.
        axis: usize,
        /// Number of values.
        values: usize,
    },
    /// The value (or the coordinate) at this position is not finite.
    NotFinite {
        /// `"value"` or `"coordinate"`.
        what: &'static str,
        /// The position.
        index: usize,
    },
    /// A setting is out of its range; the text names it.
    InvalidOption(&'static str),
    /// The axis has too few different points for the degree of the polynomial.
    TooFewDistinctPoints,
    /// The equations of the smooth curve cannot be solved with enough digits.
    NotSolved,
    /// The baseline is too large for a floating-point number.
    Overflow,
}

impl fmt::Display for BaselineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BaselineError::TooFewPoints { needed, got } => {
                write!(f, "these settings need at least {needed} points, got {got}")
            }
            BaselineError::ShapeMismatch { axis, values } => {
                write!(
                    f,
                    "the axis has {axis} points, but there are {values} values"
                )
            }
            BaselineError::NotFinite { what, index } => {
                write!(f, "the {what} at index {index} is not finite")
            }
            BaselineError::InvalidOption(rule) => f.write_str(rule),
            BaselineError::TooFewDistinctPoints => write!(
                f,
                "the axis has too few different points for a polynomial of this degree"
            ),
            BaselineError::NotSolved => write!(
                f,
                "lam is too large for these weights: too few digits of the smooth curve are certain"
            ),
            BaselineError::Overflow => write!(f, "the baseline overflows"),
        }
    }
}

impl std::error::Error for BaselineError {}

/// Refuses a value that is not finite.
fn check_finite(v: &[f64], what: &'static str) -> Result<(), BaselineError> {
    match v.iter().position(|x| !x.is_finite()) {
        Some(index) => Err(BaselineError::NotFinite { what, index }),
        None => Ok(()),
    }
}

/// Refuses fewer than `needed` points.
fn check_points(got: usize, needed: usize) -> Result<(), BaselineError> {
    if got < needed {
        return Err(BaselineError::TooFewPoints { needed, got });
    }
    Ok(())
}

fn check_tol(repeat: Repeat) -> Result<(), BaselineError> {
    if repeat.tol.is_finite() && repeat.tol > 0.0 {
        return Ok(());
    }
    Err(BaselineError::InvalidOption(
        "tol must be positive and finite",
    ))
}

/// The Euclidean distance of `new` from `old` over the length of `old`.
fn relative_change(old: &[f64], new: &[f64]) -> f64 {
    let distance: f64 = old.iter().zip(new).map(|(a, b)| (b - a) * (b - a)).sum();
    let length: f64 = old.iter().map(|a| a * a).sum();
    distance.sqrt() / length.sqrt().max(f64::MIN_POSITIVE)
}

/// The baseline if every value of it is finite.
fn finished(values: Vec<f64>, fits: usize, stop: Stop) -> Result<Baseline, BaselineError> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(BaselineError::Overflow);
    }
    Ok(Baseline { values, fits, stop })
}

/// Values in a unit near the largest of them, so that their squares neither overflow nor vanish.
///
/// The unit is a power of two. That costs no digit, and data of ordinary size keep every bit of
/// their baseline.
struct Scaled {
    values: Vec<f64>,
    unit: f64,
}

impl Scaled {
    /// Every value of `y` is finite.
    fn new(y: &[f64]) -> Self {
        let largest = y.iter().fold(0.0_f64, |most, v| most.max(v.abs()));
        // The exponent field; 0 for a number below 2⁻¹⁰²². The bound keeps both factors normal.
        let exponent = ((largest.to_bits() >> 52) as i32 - 1023).clamp(-1000, 1000);
        let inverse = 2.0_f64.powi(-exponent);
        Scaled {
            values: y.iter().map(|v| v * inverse).collect(),
            unit: 2.0_f64.powi(exponent),
        }
    }

    /// The baseline in the unit of the data.
    fn finished(
        &self,
        mut values: Vec<f64>,
        fits: usize,
        stop: Stop,
    ) -> Result<Baseline, BaselineError> {
        values.iter_mut().for_each(|v| *v *= self.unit);
        finished(values, fits, stop)
    }
}

#[cfg(test)]
mod tests;
