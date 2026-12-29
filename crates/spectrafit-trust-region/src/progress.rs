//! What every driver keeps between two steps: cost, counters, histories and the stop reason.

use faer::Mat;
use serde::{Deserialize, Serialize};
use spectrafit_types::{CoreError, IterationRecord};

use crate::exact::{read_floats, write_floats};
use crate::normal::NormalEquations;
use crate::problem::TrustRegionProblem;
use crate::report::{Report, Termination};

/// What one step of a run did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    /// A step was accepted and the run can go on.
    Accepted,
    /// The run has ended, with or without an accepted step.
    Finished(Termination),
}

/// The part of the state of a run that its [`Report`] is made of.
///
/// The histories hold one entry per Jacobian: the cost, the gradient norm and, where the driver records
/// it, the point. [`into_report`](Self::into_report) adds the end point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Progress {
    /// `½‖r‖²` at the last accepted point.
    #[serde(serialize_with = "write_floats", deserialize_with = "read_floats")]
    pub cost: f64,
    /// `‖Jᵀr‖_∞` at the last Jacobian ([`Report::gradient_norm`]).
    #[serde(serialize_with = "write_floats", deserialize_with = "read_floats")]
    pub gradient_norm: f64,
    /// Accepted steps.
    pub n_iter: usize,
    /// Residual evaluations.
    pub n_residual_evals: usize,
    /// Jacobian evaluations.
    pub n_jacobian_evals: usize,
    /// The cost at every Jacobian.
    #[serde(serialize_with = "write_floats", deserialize_with = "read_floats")]
    pub cost_history: Vec<f64>,
    /// The gradient norm at every Jacobian.
    #[serde(serialize_with = "write_floats", deserialize_with = "read_floats")]
    pub gradient_norm_history: Vec<f64>,
    /// The point of every Jacobian; empty where the driver does not record it.
    #[serde(serialize_with = "write_floats", deserialize_with = "read_floats")]
    pub params_history: Vec<Vec<f64>>,
    /// One record per accepted step; empty where the driver does not record them.
    pub iterations: Vec<IterationRecord>,
    /// Why the run ended; `None` while it can go on.
    pub termination: Option<Termination>,
}

impl Progress {
    /// Evaluate `residuals` at the start. Residuals that cannot be evaluated or have no finite
    /// cost end the run, and so do residuals that are all 0.
    pub fn at_start<P: TrustRegionProblem>(problem: &mut P, residuals: &mut Mat<f64>) -> Self {
        let mut start = Self {
            cost: f64::INFINITY,
            gradient_norm: 0.0,
            n_iter: 0,
            n_residual_evals: 0,
            n_jacobian_evals: 0,
            cost_history: Vec::new(),
            gradient_norm_history: Vec::new(),
            params_history: Vec::new(),
            iterations: Vec::new(),
            termination: None,
        };
        match start.evaluate(problem, residuals) {
            Ok(cost) => {
                start.cost = cost;
                start.termination = if !cost.is_finite() {
                    Some(Termination::NumericalError)
                } else if cost == 0.0 {
                    Some(Termination::ResidualsZero)
                } else {
                    None
                };
            }
            Err(end) => start.termination = Some(end),
        }
        start
    }

    /// The cost at the installed point, with its residuals in `residuals`. Only an evaluation
    /// that succeeds is counted.
    ///
    /// # Errors
    /// [`Termination::NumericalError`] when the problem has no residuals there.
    pub fn evaluate<P: TrustRegionProblem>(
        &mut self,
        problem: &mut P,
        residuals: &mut Mat<f64>,
    ) -> Result<f64, Termination> {
        problem
            .residuals_into(residuals.as_mut())
            .map_err(no_value)?;
        self.n_residual_evals += 1;
        Ok(0.5 * residuals.as_ref().squared_norm_l2())
    }

    /// The Jacobian at the installed point.
    ///
    /// # Errors
    /// [`Termination::NumericalError`] when the problem has none there; no gradient is known then,
    /// and its norm is 0.
    pub fn linearize<P: TrustRegionProblem>(
        &mut self,
        problem: &mut P,
        jacobian: &mut Mat<f64>,
    ) -> Result<(), Termination> {
        self.gradient_norm = 0.0;
        problem.jacobian_into(jacobian.as_mut()).map_err(no_value)?;
        self.n_jacobian_evals += 1;
        Ok(())
    }

    /// The normal equations at the installed point, in place of its Jacobian and counted as one.
    ///
    /// # Errors
    /// As [`linearize`](Self::linearize).
    pub fn normal_equations<P: TrustRegionProblem>(
        &mut self,
        problem: &mut P,
        residuals: &Mat<f64>,
    ) -> Result<NormalEquations, Termination> {
        self.gradient_norm = 0.0;
        let equations = problem.normal_equations(residuals).map_err(no_value)?;
        self.n_jacobian_evals += 1;
        Ok(equations)
    }

    /// Add the accepted point to the histories, with the norm of the gradient there.
    pub fn record(&mut self, gradient_norm: f64, point: Option<Vec<f64>>) {
        self.gradient_norm = gradient_norm;
        self.cost_history.push(self.cost);
        self.gradient_norm_history.push(gradient_norm);
        self.params_history.extend(point);
    }

    /// Whether one more evaluation is allowed.
    ///
    /// # Errors
    /// [`Termination::MaxEval`] when `max_nfev` of them are spent.
    pub fn within_evaluations(&self, max_nfev: usize) -> Result<(), Termination> {
        self.within_budget(max_nfev, usize::MAX)
    }

    /// Whether another step may be tried.
    ///
    /// # Errors
    /// [`Termination::MaxEval`] when `max_nfev` evaluations or `max_iter` accepted steps are spent.
    pub fn within_budget(&self, max_nfev: usize, max_iter: usize) -> Result<(), Termination> {
        if self.n_residual_evals >= max_nfev || self.n_iter >= max_iter {
            return Err(Termination::MaxEval);
        }
        Ok(())
    }

    /// Count an accepted step to a point with this cost.
    pub fn accept(&mut self, cost: f64) {
        self.cost = cost;
        self.n_iter += 1;
    }

    /// The stops after an accepted step from `from` to `to` that lowered the cost by `actual`.
    ///
    /// # Errors
    /// [`Termination::ResidualsZero`], [`Termination::Ftol`] or [`Termination::Xtol`], in this
    /// order, when the run has converged.
    pub fn converged(
        &self,
        actual: f64,
        from: &[f64],
        to: &[f64],
        ftol: f64,
        xtol: f64,
    ) -> Result<(), Termination> {
        if self.cost == 0.0 {
            return Err(Termination::ResidualsZero);
        }
        if actual <= ftol * self.cost.max(f64::MIN_POSITIVE) {
            return Err(Termination::Ftol);
        }
        let step_norm = distance(from, to);
        if step_norm <= xtol * (xtol + norm(to.iter().copied())) {
            return Err(Termination::Xtol);
        }
        Ok(())
    }

    /// Keep the end of a step, if it was the last one, and say what the step did.
    pub fn close_step(&mut self, taken: Result<(), Termination>) -> StepOutcome {
        match taken {
            Ok(()) => StepOutcome::Accepted,
            Err(end) => {
                self.termination = Some(end);
                StepOutcome::Finished(end)
            }
        }
    }

    /// End the run with [`Termination::Cancelled`]. A run that has ended keeps its reason.
    pub fn cancel(&mut self) {
        self.termination.get_or_insert(Termination::Cancelled);
    }

    /// The report of a run that ends here, as [`Termination::Cancelled`] when it could have gone on; `point` is the
    /// end point where the driver records points.
    ///
    /// The end point joins the histories unless its cost is the last one there, as after a stop
    /// without a step. A cost that is not finite is no point of the history.
    pub fn into_report(mut self, point: Option<Vec<f64>>) -> Report {
        if self.cost.is_finite() && self.cost_history.last() != Some(&self.cost) {
            self.record(self.gradient_norm, point);
        }
        Report {
            termination: self.termination.unwrap_or(Termination::Cancelled),
            n_iter: self.n_iter,
            n_residual_evals: self.n_residual_evals,
            n_jacobian_evals: self.n_jacobian_evals,
            cost: self.cost,
            gradient_norm: self.gradient_norm,
            cost_history: self.cost_history,
            gradient_norm_history: self.gradient_norm_history,
            params_history: self.params_history,
            iterations: self.iterations,
        }
    }
}

fn no_value(_: CoreError) -> Termination {
    Termination::NumericalError
}

/// The Euclidean norm of the step between two points.
pub fn distance(from: &[f64], to: &[f64]) -> f64 {
    norm(to.iter().zip(from).map(|(t, f)| t - f))
}

/// The Euclidean norm, summed from the first component on.
fn norm(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    for v in values {
        sum += v * v;
    }
    sum.sqrt()
}
