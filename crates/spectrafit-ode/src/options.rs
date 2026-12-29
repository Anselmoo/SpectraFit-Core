//! Tolerances and limits of one solve.

use crate::OdeError;

/// Smallest relative tolerance that is accepted. Below it the rounding error of
/// a step is as large as the error the integrator tries to control.
const MIN_RTOL: f64 = 1e-14;

/// Start time, tolerances and step limit.
///
/// The integrator keeps the estimated error of one step below
/// `rtol * |y_i| + atol_i` in the root mean square over the states (and the
/// sensitivities, if they are computed). The error at an output time adds up over
/// the steps, so it is usually larger than `rtol`: 20 to 40 times in the tests of
/// this crate.
///
/// Sensitivities are controlled with the same numbers, applied to `c_j ∂y/∂p_j`
/// with the scale `c_j` of the parameter, see
/// [`parameter_scales`](OdeOptions::parameter_scales). As for a state, the relative
/// tolerance only counts where that product is well above `atol`; the error of
/// `∂y/∂p_j` itself is controlled to about `atol / c_j` at best.
///
/// The step size follows what the equations did so far. A short pulse in the
/// right-hand side after a long quiet stretch can be stepped over without an error,
/// also with output times inside of it, because those are interpolated.
#[derive(Debug, Clone, PartialEq)]
pub struct OdeOptions {
    /// Relative tolerance, at least `1e-14`.
    pub rtol: f64,
    /// Absolute tolerance: one value for all states, or one per state. A state
    /// that stays small needs a value well below its own size.
    pub atol: Vec<f64>,
    /// Time of the initial state. Default 0.
    pub t0: f64,
    /// One positive scale `c_j` per parameter for the error control of the
    /// sensitivities; [`solve`](crate::solve) does not use them. A larger scale is
    /// stricter and costs steps. The default `None` takes `max(|p_j|, 1)`, so a
    /// parameter close to zero is controlled like one at zero. Give the usual size
    /// of the parameters where that is far above 1 while a value is not, for example
    /// a rate of 1e12 per second that starts at zero: its derivative may otherwise
    /// lie below `atol` and be wrong without an error.
    pub parameter_scales: Option<Vec<f64>>,
    /// Largest number of accepted steps. Default 100 000.
    pub max_steps: usize,
}

impl OdeOptions {
    /// Options with the given tolerances, start time 0 and the default step limit.
    pub fn new(rtol: f64, atol: Vec<f64>) -> Self {
        Self {
            rtol,
            atol,
            t0: 0.0,
            parameter_scales: None,
            max_steps: 100_000,
        }
    }

    /// The scale of every parameter, after given ones were checked.
    pub(crate) fn checked_scales(&self, parameters: &[f64]) -> Result<Vec<f64>, OdeError> {
        let Some(scales) = &self.parameter_scales else {
            return Ok(parameters.iter().map(|p| p.abs().max(1.0)).collect());
        };
        if scales.len() != parameters.len() {
            return Err(OdeError::InvalidInput(format!(
                "parameter_scales has {} values, expected {}",
                scales.len(),
                parameters.len()
            )));
        }
        if let Some(bad) = scales.iter().find(|c| !(c.is_finite() && **c > 0.0)) {
            return Err(OdeError::InvalidInput(format!(
                "parameter_scales holds {bad}, expected a positive number"
            )));
        }
        Ok(scales.clone())
    }

    /// The absolute tolerance of every state, after all values were checked.
    pub(crate) fn checked_atol(&self, n_states: usize) -> Result<Vec<f64>, OdeError> {
        let wrong = |what: String| Err(OdeError::InvalidInput(what));
        if !(self.rtol.is_finite() && self.rtol >= MIN_RTOL) {
            return wrong(format!(
                "rtol is {}, expected at least {MIN_RTOL}",
                self.rtol
            ));
        }
        if !self.t0.is_finite() {
            return wrong(format!("t0 is {}", self.t0));
        }
        if let Some(bad) = self.atol.iter().find(|a| !(a.is_finite() && **a > 0.0)) {
            return wrong(format!("atol holds {bad}, expected a positive number"));
        }
        match self.atol.as_slice() {
            [one] => Ok(vec![*one; n_states]),
            all if all.len() == n_states => Ok(all.to_vec()),
            all => wrong(format!(
                "atol has {} values, expected 1 or {n_states}",
                all.len()
            )),
        }
    }
}
