//! The error type of the crate.

use thiserror::Error;

/// Why an initial value problem could not be solved.
#[derive(Debug, Clone, PartialEq, Error)]
#[non_exhaustive]
pub enum OdeError {
    /// The call itself is wrong: a length, a tolerance or an output time.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// The equations returned a NaN or an infinity and the integrator could not step around it.
    #[error("the equations return a value that is not finite at t = {time}")]
    NotFinite {
        /// Time of the first evaluation that was not finite.
        time: f64,
    },
    /// The step limit was reached before the last output time.
    #[error("{steps} steps reach only t = {time}; loosen the tolerances or raise max_steps")]
    TooManySteps {
        /// Time reached.
        time: f64,
        /// Accepted steps taken.
        steps: usize,
    },
    /// The integrator gave up, for example because the step size became too small.
    #[error("the integrator failed: {0}")]
    Integration(String),
}
