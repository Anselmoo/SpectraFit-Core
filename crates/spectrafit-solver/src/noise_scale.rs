//! A noise scale for each dataset that carries no σ, estimated from its own
//! residuals.
//!
//! The scale of dataset `u` is `s_u = √(RSS_u/r_u)`, with its redundancy `r_u`, the
//! points less their leverages in the weighted fit
//! ([`redundancies`](crate::covariance::redundancies)). It depends on the fit, and the fit on
//! it, since the points of `u` are weighted by `1/s_u`. [`settle`] repeats fit and scales
//! until the scales stop moving. At that point they are the restricted
//! maximum-likelihood estimate (exactly for a linear model, to first order for
//! another), and the same fit results whatever the units of a dataset.
//!
//! The loop runs around any solver and knows none of them. A pass is a complete fit
//! at fixed scales, which travel in a [`NoiseModel`] beside the data and never as
//! their σ. `irls` has no such loop, and `global` searches on the likelihood with the
//! scales profiled out and runs the loop in each of its refinements.
//!
//! # When there is no scale
//! - A dataset with fewer than [`MIN_SPARE_POINTS`] spare points is refused: at 1.9
//!   the scale falls to 2 % of the truth in one of 100 data sets, and 68 % intervals cover
//!   51 to 62 %.
//! - A dataset the fit reproduces exactly is refused. Its scale is zero, which would
//!   give it all the weight.
//! - Scales that do not settle within [`MAX_PASSES`], or whose changes stop getting
//!   smaller for [`STALLED_PASSES`], or cannot be computed because the
//!   residuals overflow, leave a result without success, standard errors and covariance.
//!
//! # When it is uncertain
//! Below [`FEW_SPARE_POINTS`] spare points the result warns (the intervals cover 59 to
//! 64 % at 3 to 8 spare points, 66 to 68 % from 11 on). It also warns when the given σ are
//! far too small, with χ² above [`MAX_REDUCED_CHI2`] per degree of freedom over their
//! datasets: those then outweigh the others, and the interval of a shared parameter
//! covers 38 % at 4 and 14 % at 25.

use std::collections::{BTreeSet, HashMap};

use spectrafit_graph::CompiledGraph;
use spectrafit_types::{
    BudgetSpec, CoreError, DatasetSliceSpec, FitGraphSpec, FitResultSpec, InputError,
    MeasurementSpec, NoiseModel, NoiseModelKind, ResultWarningKind, ResultWarningSpec,
    TerminationKind,
};
use spectrafit_varpro::Effort;

use crate::dispatch::{start_failure, with_start_at};
use crate::multistart::with_free_values;
use crate::rejecting_tie::Fitted;

/// Passes after which the scales count as not settled. In a comparison of 840 fits with
/// more than 50 spare points per dataset half of them settled within 5 passes, 95 % within
/// 10 and all that settled within 50. The scales approach their values by a constant factor
/// per pass, which comes close to 1 for a few points in three datasets that contradict each other: 1 to 3 %
/// of simulated fits with 5 to 8 points per dataset need more than 60 passes, one needed 270.
pub(crate) const MAX_PASSES: usize = 500;

/// Passes without a smaller change of the scales after which they count as not settled.
/// Close to their end scales settle by changes that each are smaller than the one before;
/// scales that jitter, since the fit itself does not end in the same place, or run away would
/// cost [`MAX_PASSES`] fits for nothing. On the way there the changes can grow again for
/// a while, so a fit of a few points in contradicting datasets that would still settle can be
/// given up.
const STALLED_PASSES: usize = 60;

/// Evaluations all passes of one loop may take together, in budgets of a single fit
/// (`max_iterations × (n_free + 1)`). Evaluations of the model and of its Jacobian both count. In a
/// comparison of 4860 requests the passes of a successful fit took up to 2.0 budgets, in simulated lines through
/// datasets that contradict each other up to 5.0. Peaks through a few points in such datasets can
/// need more (39 at most in a simulation with a `max_iterations` of 200 and above) and are given up.
const BUDGETS: usize = 20;

/// Smallest `max_iterations` the budget of the loop is formed with, the default of the options. How
/// many passes the scales need does not depend on `max_iterations`, so a small one must not
/// leave the loop fewer of them.
const BUDGET_ITERATIONS: usize = 200;

/// Largest relative change of a scale from one pass to the next at which the scales
/// have settled.
pub(crate) const SETTLED: f64 = 1e-6;

/// Difference in deviance per point below which two fits count as the same solution, a
/// relative change of every residual sum of squares by as much. The tie margin of the
/// `global` search is the same.
const SAME_SOLUTION: f64 = 1e-6;

/// Spare points below which no scale is estimated.
pub(crate) const MIN_SPARE_POINTS: f64 = 2.0;

/// Spare points below which a scale is reported as uncertain.
const FEW_SPARE_POINTS: f64 = 10.0;

/// Rounding error of a redundancy per point of its dataset, `2¹⁰·ε` (2.3e-13). The
/// leverages are squared row norms of an orthonormal basis from a Householder QR and an
/// SVD, which are backward stable: each carries an error of a modest multiple of `ε`,
/// and the sum over a dataset that multiple times its points. `2¹⁰` is the margin the
/// rank cut of the covariance takes for the same decomposition
/// ([`RANK_CUT`](crate::covariance::RANK_CUT)). A redundancy that is a whole number, as
/// when a dataset alone determines its parameters, lands this close to it on either
/// side; a limit counts as reached there.
const SPARE_ROUNDING: f64 = 1024.0 * f64::EPSILON;

/// χ² per degree of freedom of the datasets that carry σ above which the σ count as too
/// small for the misfit.
const MAX_REDUCED_CHI2: f64 = 4.0;

/// Smallest scale relative to the range of the data of its dataset; at or below it the fit
/// is exact. The floor of the robust scale of `irls` is the same.
const EXACT_FIT_RANGE: f64 = 1e-12;

/// Smallest scale in units of the rounding error of the largest `|y|`; at or below
/// it the residuals are rounding errors and the fit is exact. It matters for data on a
/// large offset.
const EXACT_FIT_ULPS: f64 = 16.0;

/// How far the `y` of a dataset reach.
pub(crate) struct Extent {
    /// Largest less smallest value.
    pub(crate) range: f64,
    /// Largest absolute value.
    largest: f64,
}

impl Extent {
    pub(crate) fn of(y: &[f64]) -> Self {
        let (low, high) = y
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &v| {
                (low.min(v), high.max(v))
            });
        Self {
            range: high - low,
            largest: low.abs().max(high.abs()),
        }
    }

    /// The scale at or below which a fit of this dataset is exact.
    pub(crate) fn exact_fit_scale(&self) -> f64 {
        (EXACT_FIT_RANGE * self.range).max(EXACT_FIT_ULPS * f64::EPSILON * self.largest)
    }
}

/// The scale the first pass gives a dataset: the standard deviation of its `y`, so that
/// it carries their unit. For constant data, whose deviation would be the rounding error
/// of their mean, their absolute value. 1 when that is 0 or not finite.
pub(crate) fn starting_scale(y: &[f64]) -> f64 {
    let extent = Extent::of(y);
    let scale = if extent.range > 0.0 {
        let n = y.len() as f64;
        let mean = y.iter().sum::<f64>() / n;
        (y.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n).sqrt()
    } else {
        extent.largest
    };
    if scale.is_finite() && scale > 0.0 {
        scale
    } else {
        1.0
    }
}

/// The scale each dataset gets from the residuals of `result`: `√(RSS/redundancy)`
/// for one without σ, and its entry of `current`, which is not used, for one with.
/// `None` when a redundancy is not known or a scale not finite, as after a pass that
/// stopped on a non-finite model, or when it underflows to zero: there is nothing to go on
/// from.
///
/// # Errors
/// For the first dataset it applies to: [`InputError::TooFewSparePoints`] when there is
/// no spare point at all, and for a scale at or below [`Extent::exact_fit_scale`]
/// [`InputError::ExactFit`], or `TooFewSparePoints` when it is so small because fewer than
/// [`MIN_SPARE_POINTS`] are left.
fn next_scales(
    datasets: &[MeasurementSpec],
    result: &FitResultSpec,
    current: &[f64],
) -> Result<Option<Vec<f64>>, InputError> {
    let mut next = current.to_vec();
    for (d, (ds, slice)) in datasets.iter().zip(slices(result)).enumerate() {
        if ds.sigma.is_some() {
            continue;
        }
        let (Some(rss), Some(spare)) = (slice.rss, slice.redundancy) else {
            return Ok(None);
        };
        if !rss.is_finite() {
            return Ok(None);
        }
        let spare = Spare::new(d, spare, ds.y.len());
        if spare.is_none() {
            return Err(spare.too_few());
        }
        let exact = Extent::of(&ds.y).exact_fit_scale();
        if rss.sqrt() <= exact * spare.points.max(1.0).sqrt() {
            return Err(if spare.is_below(MIN_SPARE_POINTS) {
                spare.too_few()
            } else {
                InputError::ExactFit { dataset: d }
            });
        }
        next[d] = (rss / spare.points).sqrt();
        if !(next[d].is_finite() && next[d] > 0.0) {
            return Ok(None);
        }
    }
    Ok(Some(next))
}

/// The spare points of a dataset without σ, as the limits on them read them.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Spare {
    /// Index of the dataset.
    dataset: usize,
    /// Its redundancy.
    points: f64,
    /// The rounding error of `points`, [`SPARE_ROUNDING`] for each used point.
    rounding: f64,
}

impl Spare {
    /// The spare `points` of `dataset`, of which the fit used `used` points.
    pub(crate) fn new(dataset: usize, points: f64, used: usize) -> Self {
        Self {
            dataset,
            points,
            rounding: SPARE_ROUNDING * used as f64,
        }
    }

    /// Whether there is none, up to rounding.
    pub(crate) fn is_none(self) -> bool {
        self.points <= self.rounding
    }

    /// Whether these are fewer than `limit`, by more than their rounding error.
    pub(crate) fn is_below(self, limit: f64) -> bool {
        self.points < limit - self.rounding
    }

    /// The number for a message, rounded down to `decimals` so that it stays below a limit
    /// it is below, and a whole number up to rounding shown as that number.
    fn shown(self, decimals: usize) -> String {
        let unit = 10f64.powi(decimals as i32);
        let down = ((self.points + self.rounding) * unit).floor() / unit;
        format!("{down:.decimals$}")
    }

    /// The refusal of the dataset.
    pub(crate) fn too_few(self) -> InputError {
        InputError::TooFewSparePoints {
            dataset: self.dataset,
            spare: self.shown(2),
        }
    }
}

/// The evaluations of a single fit with `max_iterations`, at least [`BUDGET_ITERATIONS`].
fn single_fit_evaluations(max_iterations: u64, n_free: usize) -> usize {
    usize::try_from(max_iterations)
        .unwrap_or(usize::MAX)
        .max(BUDGET_ITERATIONS)
        .saturating_mul(n_free + 1)
}

/// The evaluations all passes of a loop over the scales may take together ([`BUDGETS`]).
pub(crate) fn loop_evaluations(max_iterations: u64, n_free: usize) -> usize {
    single_fit_evaluations(max_iterations, n_free).saturating_mul(BUDGETS)
}

/// One complete fit of the loop.
pub(crate) struct Pass {
    pub(crate) result: Result<Fitted, CoreError>,
    /// What it cost, when a run of the unbounded variable projection did not report it in `result`.
    pub(crate) effort: Option<Effort>,
}

/// What one pass of the loop may spend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Share {
    pub(crate) max_iterations: u64,
    /// What is left of the budget of the request, if it has one.
    pub(crate) budget: Option<BudgetSpec>,
}

/// The passes of one loop with the evaluations they may take together.
pub(crate) struct Passes<F> {
    /// One complete fit within the share it is given.
    pass: F,
    /// `max_iterations` of the request, the most one pass gets.
    max_iterations: usize,
    /// Evaluations of the model in one unit of `max_iterations`.
    per_iteration: usize,
    /// The budget of a single fit, of which the loop has [`BUDGETS`].
    single_fit: usize,
    /// Evaluations left, of the model and of the Jacobian together.
    pub(crate) left: usize,
    /// What the passes so far left of the budget of the request, if it has one.
    budget: Option<BudgetSpec>,
    /// Whether that budget is used up.
    over_budget: bool,
}

impl<F> Passes<F>
where
    F: FnMut(&FitGraphSpec, &NoiseModel, Share) -> Pass,
{
    pub(crate) fn new(max_iterations: u64, n_free: usize, pass: F) -> Self {
        let single_fit = single_fit_evaluations(max_iterations, n_free);
        Self {
            pass,
            max_iterations: usize::try_from(max_iterations).map_or(usize::MAX, |n| n.max(1)),
            per_iteration: n_free + 1,
            single_fit,
            left: loop_evaluations(max_iterations, n_free),
            budget: None,
            over_budget: false,
        }
    }

    /// These passes within the `budget` of the request, which all of them share.
    pub(crate) fn within(self, budget: Option<BudgetSpec>) -> Self {
        Self { budget, ..self }
    }

    /// One pass with `max_iterations` of the request, or with what is left when that is less.
    ///
    /// What it cost ([`Self::cost`]) is taken off.
    pub(crate) fn fit(
        &mut self,
        start: &FitGraphSpec,
        noise: &NoiseModel,
    ) -> Result<Fitted, CoreError> {
        let iterations = (self.left / self.per_iteration).clamp(1, self.max_iterations);
        let share = Share {
            max_iterations: iterations as u64,
            budget: self.budget,
        };
        let pass = (self.pass)(start, noise, share);
        self.left = self.left.saturating_sub(self.cost(&pass));
        if let Some(budget) = self.budget {
            let left = match &pass.result {
                Ok(r) => r.n_func_evals.and_then(|n| budget.after(n, r.n_iter)),
                Err(e) if start_failure(e).is_some() => budget.after(1, 0),
                Err(_) => None,
            };
            self.over_budget = left.is_none();
            self.budget = left.or(self.budget);
        }
        pass.result
    }

    /// Evaluations a pass is charged, at least one:
    /// - those of the model and of the Jacobian its result reports;
    /// - for a run of the unbounded variable projection, which has a limit of its own whatever
    ///   `max_iterations` says, the part of a single fit's budget that it used of that limit;
    /// - one for a pass that could not start ([`start_failure`]);
    /// - the whole budget of a single fit when neither is known, as for most other errors.
    fn cost(&self, pass: &Pass) -> usize {
        if pass
            .result
            .as_ref()
            .is_err_and(|e| start_failure(e).is_some())
        {
            return 1;
        }
        let reported = pass.result.as_ref().ok().and_then(|r| {
            let jacobians = r.n_jac_evals.unwrap_or(0);
            r.n_func_evals.map(|n| n.saturating_add(jacobians) as usize)
        });
        let cost = match (reported, pass.effort) {
            (Some(evaluations), _) => evaluations,
            (None, Some(effort)) => {
                let part = effort.evaluations as f64 / effort.limit as f64;
                (part * self.single_fit as f64).ceil() as usize
            }
            (None, None) => self.single_fit,
        };
        cost.max(1)
    }

    fn are_spent(&self) -> bool {
        self.left == 0 || self.over_budget
    }
}

/// The per-dataset part of `result`; every fit of more than one dataset has it.
fn slices(result: &FitResultSpec) -> &[DatasetSliceSpec] {
    result.dataset_slices.as_deref().unwrap_or_default()
}

/// The spare points of every dataset with an estimated scale.
pub(crate) fn spare_points(result: &FitResultSpec) -> impl Iterator<Item = Spare> + '_ {
    let scaled = slices(result).iter().enumerate();
    scaled.filter_map(|(dataset, s)| {
        let points = s.noise_scale.and(s.redundancy)?;
        Some(Spare::new(dataset, points, s.n_points))
    })
}

/// Fit `graph` to `datasets` with a noise scale for each of them that carries no σ.
///
/// `pass` runs one complete fit from the start values of the graph it is given, at
/// the noise levels of the model it is given. The first pass starts from `graph` with the
/// spread of each dataset as its scale; every later one from the solution of the last
/// pass that succeeded. A solver can refuse to start at its own optimum (`varpro`
/// then ends on `no_improvement`), so a pass from there that does not succeed is
/// repeated from `graph`, and the repeated one counts if it succeeds.
///
/// The first pass weights the datasets by a guess, and the basin it ends in need not be the
/// best one at the final scales. When these have settled, one more pass from `graph` checks
/// that: if its deviance is lower ([`improves`]), the loop goes on from its solution. In a
/// comparison of 337 fits this mattered for 2.
///
/// All passes together take at most [`BUDGETS`] times the evaluations of a single fit, and no more
/// than the budget of the request ([`Passes::within`]). Once they
/// are used up the scales count as not settled, even when the last pass, which may have been cut short, left
/// them where they were.
///
/// A pass that could not start at the last solution as the solver installs it, because a tie
/// cannot be evaluated there or a value is infinite in the units of its scale, is repeated from `graph` too. Where nothing is left for that, or the repeated
/// pass is an error, the last result stands as not settled and its message gives the reason.
///
/// The result is that of the last pass that counts: its counters and histories are
/// those of this pass alone, as for `irls`, and `init_fit` is the model at the caller's
/// start. The verdict of that pass stands when the scales settled. It carries a
/// `noise_scale_uncertain` warning for each of the two conditions of the module docs.
///
/// A pass from which no scale can be computed ends the loop: its residual sum of squares
/// overflows, or the model or its Jacobian is not finite. Like scales that do not settle
/// it leaves no success, no standard error and no covariance ([`withhold`]).
///
/// # Errors
/// The error of a pass, and the refusals of the module docs as [`CoreError::Input`].
pub(crate) fn settle(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    mut passes: Passes<impl FnMut(&FitGraphSpec, &NoiseModel, Share) -> Pass>,
) -> Result<Fitted, CoreError> {
    let mut scales: Vec<f64> = datasets.iter().map(|ds| starting_scale(&ds.y)).collect();
    let mut noise = NoiseModel::with_scales(datasets, &scales);
    let mut result = passes.fit(graph, &noise)?;
    let init_fit = result.init_fit.clone();
    let mut warm = result.success.then(|| restarted_at(graph, &result));
    // Whether a pass from `graph` at the current scales was already tried.
    let mut checked = true;
    let mut progress = Progress::new();
    let mut n_passes = 1;
    let mut unstartable: Option<String> = None;
    let settled = loop {
        let Some(next) = next_scales(datasets, &result, &scales)? else {
            result.init_fit = init_fit;
            withhold(
                &mut result,
                "noise_scale_not_computable (the residuals or the Jacobian of a dataset without \
                 sigma are too large or too small to compute with, or not finite)",
            );
            return Ok(result);
        };
        let change = largest_change(&scales, &next);
        let settled = change <= SETTLED;
        if passes.are_spent() {
            break false;
        }
        let give_up = n_passes >= MAX_PASSES || progress.stalled(change);
        if give_up || (settled && checked) {
            break settled;
        }
        n_passes += 1;
        if settled {
            checked = true;
            match passes.fit(graph, &noise) {
                Ok(r) if improves(&r, &result) => {
                    result = r;
                    progress = Progress::new();
                }
                _ => break !passes.are_spent(),
            }
        } else {
            scales = next;
            noise = NoiseModel::with_scales(datasets, &scales);
            let continued = warm.as_ref().map(|start| {
                let pass = passes.fit(start, &noise);
                pass.map_err(|e| with_start_at(e, "the values of the pass before it"))
            });
            (result, checked) = match continued {
                Some(Ok(r)) if r.success => (r, false),
                // Nothing is left to repeat it: the last result stands, as not settled.
                Some(Err(e)) if passes.are_spent() => {
                    unstartable = start_failure(&e).map(str::to_owned);
                    break false;
                }
                Some(other) if passes.are_spent() => (other?, false),
                Some(other) => {
                    let reason = other
                        .as_ref()
                        .err()
                        .and_then(start_failure)
                        .map(str::to_owned);
                    match (from_the_start(other, passes.fit(graph, &noise)), reason) {
                        (Err(_), Some(reason)) => {
                            unstartable = Some(reason);
                            break false;
                        }
                        (repeated, _) => (repeated?, true),
                    }
                }
                None => (passes.fit(graph, &noise)?, true),
            };
        }
        if result.success {
            warm = Some(restarted_at(graph, &result));
        }
    };
    if let Some(spare) = spare_points(&result).find(|s| s.is_below(MIN_SPARE_POINTS)) {
        return Err(spare.too_few().into());
    }
    result.init_fit = init_fit;
    if !settled {
        let no_start = unstartable.map_or(String::new(), |reason| {
            format!("; the last could not start: {reason}")
        });
        let reason = if passes.are_spent() {
            format!(
                "noise_scale_not_settled ({n_passes} passes used up the evaluations before the \
                 estimated noise scales settled{no_start})"
            )
        } else {
            format!(
                "noise_scale_not_settled (the estimated noise scales still moved after \
                 {n_passes} passes{no_start})"
            )
        };
        withhold(&mut result, &reason);
        if passes.over_budget {
            result.termination = Some(TerminationKind::BudgetExhausted);
        }
    }
    let warnings = uncertain(graph, &result, &Misfit::of(&result));
    result.warnings.extend(warnings);
    Ok(result)
}

/// Watches whether the changes of the scales still become smaller.
pub(crate) struct Progress {
    smallest: f64,
    /// Passes since `smallest`.
    since: usize,
}

impl Progress {
    pub(crate) fn new() -> Self {
        Self {
            smallest: f64::INFINITY,
            since: 0,
        }
    }

    /// Note the `change` of one more pass; whether the last [`STALLED_PASSES`] brought none
    /// smaller than the smallest before them.
    pub(crate) fn stalled(&mut self, change: f64) -> bool {
        if change < self.smallest {
            *self = Self {
                smallest: change,
                since: 0,
            };
        } else {
            self.since += 1;
        }
        self.since >= STALLED_PASSES
    }
}

/// Largest relative change between two sets of scales, on the log axis.
pub(crate) fn largest_change(old: &[f64], new: &[f64]) -> f64 {
    old.iter()
        .zip(new)
        .map(|(old, new)| (new / old).ln().abs())
        .fold(0.0, f64::max)
}

/// Whether `candidate` succeeds with a deviance below that of `current`, by more than
/// [`SAME_SOLUTION`] per point. Both are fits of the same data and model, so AIC stands
/// for the deviance.
fn improves(candidate: &FitResultSpec, current: &FitResultSpec) -> bool {
    let points: usize = slices(current).iter().map(|s| s.n_points).sum();
    candidate.success && candidate.aic < current.aic - SAME_SOLUTION * points as f64
}

/// Which of two passes at the same scales counts, when the one `continued` from the last
/// solution did not succeed: the `repeated` one if it succeeds or the other is an error.
///
/// # Errors
/// The error of `repeated` when both are errors.
fn from_the_start(
    continued: Result<Fitted, CoreError>,
    repeated: Result<Fitted, CoreError>,
) -> Result<Fitted, CoreError> {
    match (continued, repeated) {
        (_, Ok(r)) if r.success => Ok(r),
        (Ok(c), _) => Ok(c),
        (Err(_), r) => r,
    }
}

/// `graph` with the free parameters of `result` at their fitted values.
fn restarted_at(graph: &FitGraphSpec, result: &FitResultSpec) -> FitGraphSpec {
    let keys = &result.covariance_param_order;
    let values: Vec<f64> = keys.iter().map(|k| result.parameters[k].value).collect();
    with_free_values(graph, keys, &values)
}

/// Take success, the covariance and every standard error from a `result` without final
/// scales: its end point belongs to weights that are not the noise of the data. The message
/// gives the `reason` in front of the one of the last pass, and `covariance_ill_conditioned` names the free parameters
/// off their bounds in place of the warnings about standard errors that are gone.
pub(crate) fn withhold(result: &mut FitResultSpec, reason: &str) {
    result.success = false;
    result.message = format!("{reason}; {}", result.message);
    crate::postfit::withhold_errors(result);
    let mut keys = Vec::new();
    for key in &result.covariance_param_order {
        if result.parameters[key].at_bound.is_none() {
            keys.push(key.as_str());
        }
    }
    result.warnings.retain(|w| {
        !matches!(
            w.kind,
            ResultWarningKind::ParameterUnidentified
                | ResultWarningKind::CovarianceIllConditioned
                | ResultWarningKind::ParameterPoorlyDetermined
        )
    });
    let warning = ResultWarningSpec::covariance_ill_conditioned(&keys);
    result.warnings.extend(warning);
}

/// What tells whether the given σ are far too small: a χ² per degree of freedom over their
/// datasets.
pub(crate) struct Misfit {
    /// Its name in the message.
    pub(crate) name: &'static str,
    pub(crate) per_dof: f64,
}

impl Misfit {
    /// The reduced χ² of `result`.
    fn of(result: &FitResultSpec) -> Self {
        Self {
            name: "chi2",
            per_dof: result.reduced_chi2,
        }
    }
}

/// The `noise_scale_uncertain` warnings of `result`: one for the datasets whose scale rests
/// on few spare points, one for given σ far too small for the `misfit`.
pub(crate) fn uncertain(
    graph: &FitGraphSpec,
    result: &FitResultSpec,
    misfit: &Misfit,
) -> Vec<ResultWarningSpec> {
    let few: Vec<Spare> = spare_points(result)
        .filter(|s| s.is_below(FEW_SPARE_POINTS))
        .collect();
    let spare = few
        .iter()
        .map(|s| format!("dataset {} ({})", s.dataset, s.shown(1)));
    let few_message = format!(
        "noise scale from fewer than {FEW_SPARE_POINTS} spare points: {}; the scale can come out \
         too small, and the standard errors of the parameters of these datasets with it",
        spare.collect::<Vec<_>>().join(", ")
    );
    let given: Vec<usize> = (0..slices(result).len())
        .filter(|&d| slices(result)[d].noise_scale.is_none())
        .collect();
    let names = given.iter().map(|d| format!("dataset {d}"));
    let small_message = format!(
        "sigma too small for the misfit: {} is {:.1} per degree of freedom over {}; these \
         datasets outweigh the others, and the standard errors of their parameters are too small",
        misfit.name,
        misfit.per_dof,
        names.collect::<Vec<_>>().join(", ")
    );
    let small = result.noise_model == Some(NoiseModelKind::PartialSigmaScaled)
        && misfit.per_dof > MAX_REDUCED_CHI2;
    [
        (
            !few.is_empty(),
            few_message,
            few.iter().map(|s| s.dataset).collect(),
        ),
        (small, small_message, given),
    ]
    .into_iter()
    .filter(|(applies, ..)| *applies)
    .map(
        |(_, message, datasets): (_, _, Vec<usize>)| ResultWarningSpec {
            kind: ResultWarningKind::NoiseScaleUncertain,
            message,
            parameters: free_parameters_of(graph, result, &datasets),
        },
    )
    .collect()
}

/// The free parameters of `result` off their bounds that act on one of `datasets`, in
/// the order of the covariance: those of the nodes that contribute to it, and those
/// their tied parameters depend on.
fn free_parameters_of(
    graph: &FitGraphSpec,
    result: &FitResultSpec,
    datasets: &[usize],
) -> Vec<String> {
    let order = &result.covariance_param_order;
    let values: HashMap<String, f64> = result
        .parameters
        .iter()
        .map(|(k, p)| (k.clone(), p.value))
        .collect();
    let sources = CompiledGraph::compile(graph)
        .map(|cg| cg.tied_plan.gradients(&values, order))
        .unwrap_or_default();
    let acting: BTreeSet<String> = graph
        .nodes
        .iter()
        .filter(|n| n.dataset_index.is_none_or(|i| datasets.contains(&i)))
        .map(|n| (&n.id, &n.parameters))
        .chain(graph.operators.iter().map(|o| (&o.id, &o.parameters)))
        .flat_map(|(id, all)| all.keys().map(move |name| format!("{id}.{name}")))
        .flat_map(|key| {
            let through = sources
                .get(&key)
                .into_iter()
                .flat_map(|g| g.keys().cloned());
            through.chain([key.clone()]).collect::<Vec<_>>()
        })
        .collect();
    order
        .iter()
        .filter(|key| acting.contains(*key) && result.parameters[*key].at_bound.is_none())
        .cloned()
        .collect()
}

#[cfg(test)]
#[path = "noise_scale_tests.rs"]
mod tests;
