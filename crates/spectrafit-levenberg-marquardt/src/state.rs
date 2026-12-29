//! The state of a run as data: save it, load it and go on where it stood.

use faer::Mat;
use serde::{Deserialize, Serialize};
use spectrafit_trust_region::{read_floats, write_floats, Progress, TrustRegionProblem};

use crate::driver::{init_at, LmRun};
use crate::error::ResumeError;
use crate::StrategyConfig;

/// All that a run knows between two steps, beside the problem and its configuration.
///
/// The residuals and the Jacobian are not part of it: they follow from the point. JSON keeps every
/// bit; values without a number in JSON, such as the distance to an infinite bound, are
/// written by name. Only the step records write such a value as `null`, which reads back as NaN.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LmState {
    /// Cost, counters, histories and the stop reason.
    pub progress: Progress,
    /// The accepted point ([`TrustRegionProblem::checkpoint`]).
    #[serde(serialize_with = "write_floats", deserialize_with = "read_floats")]
    pub point: Vec<f64>,
    /// The damping `λ` of the next trial.
    #[serde(serialize_with = "write_floats", deserialize_with = "read_floats")]
    pub lambda: f64,
    /// The largest norm of every column of the Jacobian so far.
    #[serde(serialize_with = "write_floats", deserialize_with = "read_floats")]
    pub column_norms: Vec<f64>,
    /// The largest root mean square of the column norms so far.
    #[serde(serialize_with = "write_floats", deserialize_with = "read_floats")]
    pub column_rms: f64,
    /// For every parameter the accepted steps in a row that the boundary rule cut; empty without
    /// the rule.
    pub boundary_streak: Vec<usize>,
    /// The farthest every parameter has been from its lower and its upper bound; empty without the rule.
    #[serde(serialize_with = "write_floats", deserialize_with = "read_floats")]
    pub boundary_distance: Vec<(f64, f64)>,
}

/// Go on with a run from its saved `state`: the steps that follow are, bit for bit, those of the
/// run that was not interrupted.
///
/// `problem` and `cfg` have to be those of the saved run. The residuals at the saved point are evaluated
/// again; this evaluation is not counted.
///
/// # Errors
/// [`ResumeError`] when the state does not fit the problem, or the problem has no residuals at the
/// saved point.
pub fn resume<'p, P: TrustRegionProblem>(
    problem: &'p mut P,
    cfg: &StrategyConfig,
    state: LmState,
) -> Result<LmRun<'p, P>, ResumeError> {
    if state.column_norms.len() != problem.n_params() {
        return Err(ResumeError::OtherProblem);
    }
    problem
        .restore(&state.point)
        .map_err(|_| ResumeError::OtherProblem)?;
    let mut residuals = Mat::zeros(problem.n_residuals(), 1);
    // A run that ended at its start may have none, and needs none.
    if state.progress.termination.is_none() {
        problem
            .residuals_into(residuals.as_mut())
            .map_err(ResumeError::NoResiduals)?;
    }
    let mut run = init_at(problem, cfg, state.progress.clone(), residuals);
    if run.load(&state) {
        Ok(run)
    } else {
        Err(ResumeError::OtherProblem)
    }
}
