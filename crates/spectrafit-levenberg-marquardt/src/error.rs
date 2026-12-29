//! Error variants for the Levenberg–Marquardt step computation and its
//! configuration.
//!
//! Mirrors the workspace convention established by `spectrafit-types`,
//! `spectrafit-graph`, and `spectrafit-solver`: a crate that owns an error type
//! declares it as a `thiserror` enum in its own `error.rs`, so the type
//! implements `Display` and `std::error::Error` and can be `?`-converted by
//! callers instead of only matched structurally.

use thiserror::Error;

/// Why a step could not be computed for the current `λ`.
#[derive(Debug, Clone, Error)]
pub enum StepError {
    /// `(JᵀJ + λD²)` was not positive-definite — caller should raise `λ`.
    #[error("(JᵀJ + λD²) was not positive-definite — raise λ and retry")]
    NotPositiveDefinite,
    /// A dense factorization (SVD) failed.
    #[error("dense factorization (SVD) failed: {0}")]
    Factorization(String),
}

/// Why a [`Damping`](crate::Damping) setting was rejected.
#[derive(Debug, Clone, Copy, PartialEq, Error)]
pub enum DampingError {
    /// The floor fraction of [`Damping::Hybrid`](crate::Damping::Hybrid) was
    /// `NaN` or outside `[0, 1]`; see [`RmsFraction`](crate::RmsFraction).
    #[error("rms_fraction must lie in [0, 1], got {0}")]
    InvalidRmsFraction(f64),
}

/// Why a run cannot go on from a saved [`LmState`](crate::LmState).
#[derive(Debug, Error)]
pub enum ResumeError {
    /// The state has other numbers of parameters or bounds than the problem.
    #[error("the saved state belongs to another problem or configuration")]
    OtherProblem,
    /// The problem has no residuals at the saved point.
    #[error("no residuals at the saved point: {0}")]
    NoResiduals(spectrafit_types::CoreError),
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::error::Error;

    fn assert_is_error<E: Error + 'static>() {}

    #[test]
    fn step_error_implements_std_error() {
        assert_is_error::<StepError>();
    }

    #[test]
    fn damping_error_implements_std_error() {
        assert_is_error::<DampingError>();
    }

    #[test]
    fn invalid_rms_fraction_display_renders_the_value() {
        let err = DampingError::InvalidRmsFraction(-0.5);
        assert_eq!(
            format!("{err}"),
            "rms_fraction must lie in [0, 1], got -0.5"
        );
    }

    #[test]
    fn not_positive_definite_display_renders() {
        let err = StepError::NotPositiveDefinite;
        assert_eq!(
            format!("{err}"),
            "(JᵀJ + λD²) was not positive-definite — raise λ and retry"
        );
    }

    #[test]
    fn factorization_display_renders_with_payload() {
        let err = StepError::Factorization("rank-deficient thin SVD".to_string());
        assert_eq!(
            format!("{err}"),
            "dense factorization (SVD) failed: rank-deficient thin SVD"
        );
    }
}
