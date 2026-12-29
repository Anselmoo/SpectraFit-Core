//! The generic Δ-radius trust-region control loop.
//!
//! Unlike Levenberg–Marquardt (which controls step size through the damping `λ`
//! and lives in `spectrafit-levenberg-marquardt`), the dogleg and Newton-CG
//! methods are genuine trust-region methods: they maintain an explicit radius
//! `Δ`, solve the subproblem within it, and grow/shrink `Δ` from the gain ratio
//! `ρ = actual/predicted`. This module owns that shared loop; each method only
//! supplies a [`SubproblemStep`]. The classic accept/update rule is Nocedal &
//! Wright, *Numerical Optimization*, Algorithm 4.1.
//!
//! Stopping criteria (`ftol`/`xtol`/`gtol`) match the LM driver and
//! `scipy.optimize.least_squares` so methods are comparable. Bounds reflection
//! and tied-parameter application live in the problem's
//! [`set_params`](TrustRegionProblem::set_params); the driver only proposes
//! steps and reads back the applied parameters.
//!
//! # Known divergence from scipy: the `ftol` stop
//!
//! The `ftol` test here is `actual ≤ ftol · cost` evaluated on an **accepted**
//! step, and it deliberately omits the `ratio > 0.25` guard that
//! `scipy.optimize._lsq.common.check_termination` applies alongside the same
//! inequality. Consequence: an accepted but low-gain step — `ρ ∈ (eta, 0.25]`,
//! i.e. accepted because it did reduce the cost, but by much less than the
//! model predicted — with a tiny reduction stops this driver where scipy would
//! take at least one more step. It is a stop-one-step-early difference, not a
//! wrong answer: the reported point is still an accepted, cost-reducing
//! iterate. Documented rather than changed so the existing accuracy gates keep
//! measuring the solver as shipped.
//!
//! # Steps
//!
//! A run is a [`RadiusRun`]: [`init`] evaluates the start, each [`step`] takes one accepted step
//! or ends the run, [`terminate`] says why it ended, and [`postprocess`] makes the [`Report`].
//! [`minimize_tr`] is these four in a loop.
//!
//! # Global state
//!
//! This driver does not touch faer's global parallelism. Callers are expected
//! to set it (`spectrafit-solver::fit` sets `Par::Seq` for the whole fit); the
//! driver itself does not touch global state.

use faer::Mat;

use crate::optimality::scaled_cosine_optimality;
use crate::problem::TrustRegionProblem;
use crate::progress::{Progress, StepOutcome};
use crate::report::{Report, Termination};
use crate::step::{Subproblem, SubproblemStep};

/// Rounds at one Jacobian, beyond one per residual evaluation of the budget, after which a run
/// ends with [`Termination::NumericalError`], whatever kept it going.
///
/// A round evaluates a trial, which the budget `max_nfev` limits, or finds no usable step
/// and shrinks the radius to a quarter. The run ends at `4 · f64::MIN_POSITIVE`, which rounds
/// of the second kind reach from the largest finite radius after 1022, so no run with a
/// finite radius gets here.
pub(crate) const MAX_ROUNDS: usize = 1100;

/// Tuning for a single Δ-radius trust-region solve.
#[derive(Debug, Clone, Copy)]
pub struct TrustRegionConfig {
    /// Relative cost-decrease tolerance.
    pub ftol: f64,
    /// Relative step-size tolerance.
    pub xtol: f64,
    /// First-order optimality tolerance: stop when the largest scaled cosine
    /// between the residual vector and a Jacobian column,
    /// `max_i |v_i (Jᵀr)_i| / (‖J_i‖₂ ‖r‖₂)`, is at most `gtol` (the MINPACK
    /// test; see [`scaled_cosine_optimality`]). Free of units, so the same
    /// `gtol` means the same thing at any scale of the data.
    pub gtol: f64,
    /// Maximum residual evaluations.
    pub max_nfev: usize,
    /// Maximum accepted steps ([`Report::n_iter`]). A run that has taken them without
    /// converging ends in [`Termination::MaxEval`], like one out of evaluations.
    pub max_iter: usize,
    /// Initial trust radius `Δ` (scaled units); `≤ 0` ⇒ a problem-derived default.
    pub delta0: f64,
    /// Hard upper bound on `Δ`.
    pub max_delta: f64,
    /// Acceptance threshold: accept the step when `ρ > eta`.
    ///
    /// Must be `< 0.25` (debug-asserted in [`minimize_tr`]). The Δ update
    /// shrinks the radius only when `ρ < 0.25`, so an `eta ≥ 0.25` opens a band
    /// `ρ ∈ [0.25, eta]` in which a step is rejected while Δ is left unchanged
    /// — the accept/reject subloop then re-solves the identical subproblem at
    /// the identical radius until the evaluation budget runs out.
    ///
    /// The `debug_assert!` above does not run in release builds, so this
    /// crate does not itself enforce the bound outside `cfg(debug_assertions)`
    /// — callers must validate `eta` before constructing this config.
    /// `spectrafit-solver::dispatch` does, rejecting `eta >= 0.25` (or
    /// non-finite / negative `eta`) with `SolverError::InvalidEta` before it
    /// reaches this driver.
    pub eta: f64,
}

impl Default for TrustRegionConfig {
    fn default() -> Self {
        Self {
            ftol: 1e-8,
            xtol: 1e-8,
            gtol: 1e-8,
            max_nfev: 10_000,
            max_iter: usize::MAX,
            delta0: 0.0, // derive from the first scaled gradient
            max_delta: 1e3,
            eta: 1e-4,
        }
    }
}

/// Minimise `½‖r(p)‖²` over the free parameters of `problem` with an explicit
/// Δ-radius trust region, delegating the per-iteration subproblem to `step`.
///
/// The first-order stop is the MINPACK cosine of
/// [`scaled_cosine_optimality`] with the Coleman–Li factor `v` of
/// [`TrustRegionProblem::trust_scaling`] (→ 0 at an active bound, so a
/// gradient into the wall does not block convergence; `None` for an unbounded
/// problem). `v` is box-width-normalised, not scipy TRF's unnormalised
/// distance; the LM driver does the same.
///
/// On return the problem holds the best parameters found. Deterministic: no
/// RNG, no clock — identical inputs give identical iterates — given a fixed
/// faer parallelism policy; `spectrafit-solver::fit` sets `Par::Seq` for the
/// whole fit, and a caller that leaves faer on its default (potentially
/// multi-threaded) policy can see floating-point summation-order differences
/// across runs.
pub fn minimize_tr<P: TrustRegionProblem, S: SubproblemStep>(
    problem: &mut P,
    method: &S,
    cfg: &TrustRegionConfig,
) -> Report {
    let mut run = init(problem, method, cfg);
    while terminate(&run).is_none() {
        step(&mut run);
    }
    postprocess(run)
}

/// A run of a radius method between two steps. The problem holds the last accepted point.
pub struct RadiusRun<'p, P, S> {
    problem: &'p mut P,
    method: &'p S,
    cfg: TrustRegionConfig,
    progress: Progress,
    /// The radius; `None` until the first scaled gradient gives one.
    radius: Option<f64>,
    /// Moré column scaling `D_j = max over iterations of ‖J_:,j‖`, a zero column as 1; `None`
    /// before the first Jacobian.
    scaling: Option<Vec<f64>>,
    residuals: Mat<f64>,
    trial: Mat<f64>,
    jacobian: Mat<f64>,
}

impl<P, S> RadiusRun<'_, P, S> {
    /// The counters and the histories so far.
    pub fn progress(&self) -> &Progress {
        &self.progress
    }

    /// End the run where it is, between two steps: [`postprocess`] then reports
    /// [`Termination::Cancelled`] with the last accepted point. A run that has ended keeps its
    /// reason.
    pub fn cancel(&mut self) {
        self.progress.cancel();
    }
}

/// Evaluate the start. A start without finite residuals, or with residuals that are all 0, ends
/// the run.
pub fn init<'p, P: TrustRegionProblem, S: SubproblemStep>(
    problem: &'p mut P,
    method: &'p S,
    cfg: &TrustRegionConfig,
) -> RadiusRun<'p, P, S> {
    debug_assert!(
        cfg.eta < 0.25,
        "eta must be < 0.25: a rejected step only shrinks Δ when ρ < 0.25"
    );
    let (m, p) = (problem.n_residuals(), problem.n_params());
    let mut residuals = Mat::zeros(m, 1);
    let progress = Progress::at_start(problem, &mut residuals);
    RadiusRun {
        problem,
        method,
        cfg: *cfg,
        progress,
        radius: (cfg.delta0 > 0.0).then_some(cfg.delta0),
        scaling: None,
        residuals,
        trial: Mat::zeros(m, 1),
        jacobian: Mat::zeros(m, p),
    }
}

/// Take the Jacobian at the current point and shrink the radius until a step is accepted or the
/// run ends. An ended run stays as it is.
pub fn step<P: TrustRegionProblem, S: SubproblemStep>(
    run: &mut RadiusRun<'_, P, S>,
) -> StepOutcome {
    if let Some(end) = run.progress.termination {
        return StepOutcome::Finished(end);
    }
    let taken = run.advance();
    run.progress.close_step(taken)
}

/// Why the run ended, or `None` while it can go on.
pub fn terminate<P, S>(run: &RadiusRun<'_, P, S>) -> Option<Termination> {
    run.progress.termination
}

/// The report of a run. One that has not ended reports [`Termination::Cancelled`].
pub fn postprocess<P: TrustRegionProblem, S>(run: RadiusRun<'_, P, S>) -> Report {
    // This driver does not record the points of its steps.
    run.progress.into_report(None)
}

impl<P: TrustRegionProblem, S: SubproblemStep> RadiusRun<'_, P, S> {
    /// One accepted step, or the reason why the run ends.
    fn advance(&mut self) -> Result<(), Termination> {
        let (m, p) = (self.residuals.nrows(), self.jacobian.ncols());
        self.progress.linearize(self.problem, &mut self.jacobian)?;

        let j = self.jacobian.as_ref();
        let column_norms: Vec<f64> = (0..p).map(|c| j.col(c).norm_l2()).collect();
        let seen = self.scaling.take();
        let largest = |c: usize| {
            let norm = if column_norms[c] > 0.0 {
                column_norms[c]
            } else {
                1.0
            };
            seen.as_ref().map_or(norm, |d| d[c].max(norm))
        };
        let scaling: Vec<f64> = (0..p).map(largest).collect();

        let g = j.transpose() * self.residuals.as_ref();
        self.progress.record(g.as_ref().norm_max(), None);
        let residual_norm = self.residuals.norm_l2();
        let g_vec: Vec<f64> = (0..p).map(|i| g[(i, 0)]).collect();
        let opt_norm = scaled_cosine_optimality(
            &g_vec,
            self.problem.trust_scaling(&g_vec).as_deref(),
            &column_norms,
            residual_norm,
        );
        if opt_norm <= self.cfg.gtol {
            return Err(Termination::Gtol);
        }

        // Scaled subproblem: J̃ = J/D, g̃ = g/D. The trust region is the
        // Euclidean ball ‖δ̃‖ ≤ Δ; the step is mapped back via δ = δ̃/D.
        let j_scaled = Mat::from_fn(m, p, |i, c| j[(i, c)] / scaling[c]);
        let g_scaled = Mat::from_fn(p, 1, |i, _| g[(i, 0)] / scaling[i]);
        self.scaling = Some(scaling);
        // The first radius is the size of the scaled gradient.
        self.radius.get_or_insert_with(|| {
            let size = g_scaled.as_ref().squared_norm_l2().sqrt();
            if size > 0.0 {
                size
            } else {
                1.0
            }
        });

        // A search ends as soon as the budget is used up; this one is for a budget
        // that pays for the start only.
        self.progress.within_evaluations(self.cfg.max_nfev)?;
        let model = Subproblem::new(j_scaled.as_ref(), g_scaled.as_ref(), residual_norm);
        self.search(&model, &g)?;
        self.progress
            .within_budget(self.cfg.max_nfev, self.cfg.max_iter)
    }

    /// Shrink the radius at a fixed Jacobian until a step is accepted.
    ///
    /// The first radius is a norm whose square can overflow, and an infinite one stays infinite
    /// however often it is shrunk. A step that succeeds there is taken as it is. A subproblem
    /// without a usable prediction there would be solved again unchanged for ever, so it ends the
    /// run with [`Termination::NumericalError`]. A trial that is rejected at an infinite radius, or
    /// whose cost is not a number, leaves the radius as it is and is repeated until the budget
    /// `max_nfev` is used up. `max_nfev + MAX_ROUNDS` rounds end any other way to stay here.
    fn search(&mut self, model: &Subproblem<'_>, g: &Mat<f64>) -> Result<(), Termination> {
        let p_cur = self.problem.params();
        let p = p_cur.len();
        for _ in 0..self.cfg.max_nfev.saturating_add(MAX_ROUNDS) {
            let radius = self.radius.unwrap_or(1.0);
            let proposal = self.method.solve(model, radius);
            let pred = proposal.predicted_reduction;
            if !(pred.is_finite() && pred > 0.0) {
                if !radius.is_finite() {
                    return Err(Termination::NumericalError);
                }
                // Degenerate subproblem (e.g. ‖g‖≈0 model): shrink and retry.
                self.set_radius(radius * 0.25)?;
                continue;
            }

            // Unscale the step: δ = δ̃ / D.
            let scaling = self.scaling.as_deref().unwrap_or_default();
            let p_trial: Vec<f64> = (0..p)
                .map(|i| p_cur[i] + proposal.step[(i, 0)] / scaling[i])
                .collect();
            self.problem.set_params(&p_trial);
            let cost_trial = self.progress.evaluate(self.problem, &mut self.trial)?;
            let actual = self.progress.cost - cost_trial;
            // The gain ratio counts the step the problem applied: the prediction for a step that
            // was cut at a bound holds a reduction that never came.
            let p_applied = self.problem.params();
            let clipped = p_applied.iter().zip(&p_trial).any(|(a, t)| a != t);
            let pred_eff = if clipped {
                let applied = Mat::from_fn(p, 1, |i, _| p_applied[i] - p_cur[i]);
                let j_applied = self.jacobian.as_ref() * applied.as_ref();
                let slope: f64 = (0..p).map(|i| g[(i, 0)] * applied[(i, 0)]).sum();
                -slope - 0.5 * j_applied.as_ref().squared_norm_l2()
            } else {
                pred
            };
            let rho = if pred_eff.is_finite() && pred_eff > 0.0 {
                actual / pred_eff
            } else {
                0.0
            };

            // Δ update (NW Alg 4.1): shrink on a poor ratio, grow on a very good
            // boundary step, otherwise leave Δ unchanged.
            let radius = if rho < 0.25 {
                radius * 0.25
            } else if rho > 0.75 && proposal.hit_boundary {
                (2.0 * radius).min(self.cfg.max_delta)
            } else {
                radius
            };
            self.radius = Some(radius);

            if rho > self.cfg.eta {
                std::mem::swap(&mut self.residuals, &mut self.trial);
                self.progress.accept(cost_trial);
                let (ftol, xtol) = (self.cfg.ftol, self.cfg.xtol);
                return self
                    .progress
                    .converged(actual, &p_cur, &p_applied, ftol, xtol);
            }
            // Back to the last accepted point, and again with the smaller radius.
            self.problem.set_params(&p_cur);
            self.set_radius(radius)?;
            self.progress.within_evaluations(self.cfg.max_nfev)?;
        }
        Err(Termination::NumericalError)
    }

    /// Set the radius; one that has run out ends the run.
    fn set_radius(&mut self, radius: f64) -> Result<(), Termination> {
        self.radius = Some(radius);
        if radius <= f64::MIN_POSITIVE * 4.0 {
            return Err(Termination::NoImprovement);
        }
        Ok(())
    }
}
