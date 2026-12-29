//! Fits of counts by the maximum of their Poisson likelihood (`objective = "poisson"`).
//!
//! The fit minimises the deviance of the counts `y` around the curve `m`
//! ([`poisson_deviance`]), `2 Σ (m − y + y ln(y/m))`: the statistic of W. Cash, Astrophys. J. 228, 939–947
//! (1979), up to a constant of the data.
//!
//! # Method
//! Fisher scoring as iteratively reweighted least squares (J. A. Nelder and R. W. M. Wedderburn,
//! J. R. Stat. Soc. A 135, 370–384, 1972). A pass is a least-squares fit with the variances `v = m` of the curve
//! before it, by the solver of the request. At the start of a pass the gradient of its sum of
//! squares is that of the deviance, so a curve that a pass leaves where it is has the largest
//! likelihood. The first pass takes `v = max(y, 1)`, which needs no curve and brings the fit near the data.
//!
//! A pass says where to go, the deviance how far: a pass that raises it is shortened, and when no part
//! of it helps, a pass of a single step follows, whose direction is one of descent. From
//! [`LENGTHEN_FROM`] passes on a pass is also lengthened as long as that helps, for a parameter that creeps
//! towards a bound or towards a curve of 0.
//!
//! The fit has settled when a pass moves the curve by at most [`STEP_TOL`] standard errors, `√(Σ Δm²/m)`. The
//! change of the deviance is no such test: a change of `t` leaves a step of `√t` standard errors.
//!
//! # A curve of 0 or below
//! Counts are impossible there: a trial with a curve below 0 at any used point, or of 0 at a point with
//! counts, is never taken, and the start does not have to pass that test as long as the first pass
//! leads to a curve that does. If neither does, the fit is refused with `curve_not_positive`. A curve of 0
//! at an empty bin is allowed. The curve of the solver and the one of the result can differ in the last bits;
//! both have to pass. An empty bin adds `2m`, whose derivative does not vanish with `m`, so such a row is a
//! working value `m − v` with the least variance `v` of [`poisson_level`].
//!
//! Where the likelihood grows until the curve is 0 at empty bins and no bound of a parameter says so, there is
//! no maximum but a limit. The values are those of the limit, and [`withhold_at_the_limit`] takes the
//! standard errors, which describe a maximum.

use spectrafit_levenberg_marquardt::TrustRegionProblem;
use spectrafit_types::{
    poisson_deviance, poisson_level, CoreError, FitOptionsSpec, FitResultSpec, InputError,
    MeasurementSpec, NoiseScaleMode, ObjectiveKind, ResultWarningKind, ResultWarningSpec,
    SpecErrorKind, TerminationKind, LEAST_POISSON_VARIANCE,
};

use crate::dispatch::{run_lm_solve, Solver};
use crate::error::SolverError;
use crate::lm_problem::LmProblem;
use crate::postfit::{withhold_errors, EndPoint, LmSolveOutcome};

/// Most passes of one fit. Most need 5 to 15.
const MAX_PASSES: usize = 200;

/// A pass that moves the curve by less than this many standard errors ends the fit.
const STEP_TOL: f64 = 1e-7;

/// The least variance in the length of a step: a curve of a millionth of a count is as good as 0.
const LEAST_IN_STEP: f64 = 1e-6;

/// The pass from which on one that helps is tried at twice its length and more.
const LENGTHEN_FROM: usize = 5;

/// How often a pass is halved or doubled.
const MAX_SCALINGS: usize = 40;

/// The part of the way to a curve of 0 that a shortened pass goes at most.
const TO_ZERO: f64 = 0.99;

/// The least mean of a bin with counts: the square of its weighted residual is still finite.
const LEAST_MEAN: f64 = 1e-150;

/// A curve below this many counts is at its limit 0.
const AT_ZERO: f64 = 1e-9;

/// The part of the information on a parameter that may come from points at the limit.
const SHARE_AT_ZERO: f64 = 1e-6;

/// Refuse options that the Poisson objective cannot honour. `with_sigma` and `with_noise` say whether a dataset
/// carries σ or a covariance of its noise.
///
/// # Errors
/// [`SolverError::PoissonWith`] naming the first of `sigma`, `noise`, `noise_scale` and `ridge`.
pub(crate) fn check_options(
    options: &FitOptionsSpec,
    with_sigma: bool,
    with_noise: bool,
) -> Result<(), SolverError> {
    if options.objective != ObjectiveKind::Poisson {
        return Ok(());
    }
    let refused = [
        (with_sigma, "sigma"),
        (with_noise, "noise"),
        (
            options.noise_scale == NoiseScaleMode::PerDataset,
            "noise_scale='per_dataset'",
        ),
        (options.ridge.is_some(), "ridge"),
    ];
    match refused.iter().find(|(given, _)| *given) {
        Some((_, what)) => Err(SolverError::PoissonWith(what)),
        None => Ok(()),
    }
}

/// Refuse a used point of `datasets` that is no count: below 0 or not a whole number. The variance of
/// a scaled or subtracted count is not its mean, and nothing in the result would show that.
///
/// # Errors
/// [`InputError::NotACount`] for the first one.
pub(crate) fn check_counts(datasets: &[MeasurementSpec]) -> Result<(), CoreError> {
    for (dataset, ds) in datasets.iter().enumerate() {
        let used = |i: usize| !ds.mask.as_ref().is_some_and(|m| m[i]);
        let is_count = |y: f64| y >= 0.0 && y.fract() == 0.0;
        if let Some(index) = (0..ds.y.len()).find(|&i| used(i) && !is_count(ds.y[i])) {
            return Err(InputError::NotACount { dataset, index }.into());
        }
    }
    Ok(())
}

/// A point the fit has been at.
struct Point {
    /// The free values in the units of the solver.
    params: Vec<f64>,
    /// The curve as the solver computes it, which its rows are built from.
    curve: Vec<f64>,
    /// The lower of `curve` and the curve the result will report. They differ in the last bits, which decides
    /// about the counts where the curve is 0.
    lowest: Vec<f64>,
    /// The deviance, `+∞` where the counts are impossible.
    deviance: f64,
}

/// The problem with what the fit has spent.
struct Run<'a, 'o> {
    problem: LmProblem<'a>,
    counts: Vec<f64>,
    solver: Solver,
    options: &'o FitOptionsSpec,
    steps: u64,
    solve_ns: u128,
}

/// How a pass or the fit ended.
struct End {
    success: bool,
    message: String,
    termination: TerminationKind,
}

impl End {
    fn exhausted(message: &str) -> Self {
        Self {
            success: false,
            message: message.to_owned(),
            termination: TerminationKind::BudgetExhausted,
        }
    }

    fn out_of_budget() -> Self {
        Self::exhausted("max_iterations")
    }
}

impl Run<'_, '_> {
    /// The options with what is left of the budget after the evaluation that follows a pass, `None` when
    /// nothing is.
    fn left(&self) -> Option<FitOptionsSpec> {
        let mut options = self.options.clone();
        if let Some(budget) = options.budget {
            let used = *self.problem.residual_count.borrow();
            options.budget = Some(budget.after(used + 1, self.steps)?);
        }
        Some(options)
    }

    /// The point the problem is at.
    fn here(&self) -> Result<Point, CoreError> {
        let curve = self.problem.curve()?;
        let mut lowest = curve.clone();
        if curve.iter().all(|m| m.is_finite()) {
            let reported = self.problem.reported_curve()?;
            for (low, m) in lowest.iter_mut().zip(reported) {
                *low = if m.is_finite() { low.min(m) } else { m };
            }
        }
        let deviance = if lowest.iter().zip(&self.counts).all(possible) {
            poisson_deviance(self.counts.iter().copied(), &curve)
        } else {
            f64::INFINITY
        };
        Ok(Point {
            params: self.problem.params.iter().copied().collect(),
            curve,
            lowest,
            deviance,
        })
    }

    /// Go to `from + part · (to − from)`, inside the bounds.
    fn go(&mut self, from: &[f64], to: &[f64], part: f64) -> Result<Point, CoreError> {
        let mut params: Vec<f64> = from
            .iter()
            .zip(to)
            .map(|(a, b)| a + part * (b - a))
            .collect();
        if let Some(bounds) = TrustRegionProblem::bounds(&self.problem) {
            for (value, (lo, hi)) in params.iter_mut().zip(bounds) {
                *value = value.max(lo).min(hi);
            }
        }
        self.problem.set_free_and_tied(&params);
        self.here()
    }

    /// Put the problem at `point` and give every row the variance of its curve.
    fn install(&mut self, point: &Point) {
        self.problem.set_free_and_tied(&point.params);
        let points = point.curve.iter().zip(&self.counts);
        // The working value whose row has the gradient `1 − y/m` of the deviance at any variance.
        let value = |(&m, &y): (&f64, &f64)| {
            if m >= LEAST_POISSON_VARIANCE {
                y
            } else {
                let ratio = if y > 0.0 { y / m } else { 0.0 };
                m + (ratio - 1.0) * LEAST_POISSON_VARIANCE
            }
        };
        self.problem.y_concat = points.map(value).collect();
        self.problem.sigma = point.curve.iter().map(|&m| poisson_level(m)).collect();
    }

    /// One weighted fit from where the problem is.
    fn pass(self, solver: Solver, options: &FitOptionsSpec) -> Result<(Self, End), CoreError> {
        let n_free = self.problem.free_keys.len();
        let outcome = run_lm_solve(self.problem, solver, options, n_free, self.counts.len())?;
        let end = End {
            success: outcome.success_val,
            message: outcome.message_val,
            termination: outcome.termination,
        };
        let run = Self {
            problem: outcome.result_problem,
            steps: self.steps + outcome.n_iter_val,
            solve_ns: self.solve_ns + outcome.solve_ns,
            ..self
        };
        Ok((run, end))
    }

    /// The point on the way from `at` to `to`, or beyond it if `lengthen`, that lowers the deviance; `None`
    /// when none does or the budget is used up.
    fn search(
        &mut self,
        at: &Point,
        to: Point,
        lengthen: bool,
    ) -> Result<Option<Point>, CoreError> {
        if to.deviance <= at.deviance + self.rounding(at) {
            let mut best = to;
            for _ in 0..MAX_SCALINGS {
                if !lengthen || self.left().is_none() {
                    break;
                }
                let further = self.go(&at.params, &best.params, 2.0)?;
                if further.deviance >= best.deviance {
                    break;
                }
                best = further;
            }
            return Ok(Some(best));
        }
        let mut part = 0.5_f64;
        if to.deviance.is_infinite() {
            let below = at.lowest.iter().zip(&to.lowest).filter(|(_, &b)| b <= 0.0);
            let to_zero = below.map(|(&a, &b)| a / (a - b)).fold(1.0, f64::min);
            if to_zero > 0.0 && to_zero < 1.0 {
                part = TO_ZERO * to_zero;
            }
        }
        for _ in 0..MAX_SCALINGS {
            if self.left().is_none() {
                break;
            }
            let trial = self.go(&at.params, &to.params, part)?;
            if trial.deviance < at.deviance {
                return Ok(Some(trial));
            }
            part *= 0.5;
        }
        Ok(None)
    }

    /// What rounding adds to the deviance of `point`.
    fn rounding(&self, point: &Point) -> f64 {
        let misfit = point.curve.iter().zip(&self.counts);
        let misfit: f64 = misfit.map(|(m, y)| (m - y).abs()).sum();
        16.0 * f64::EPSILON * (point.deviance + misfit)
    }

    /// The passes from `at` on, with the point they end at.
    fn settle(mut self, mut at: Point) -> Result<(Self, Point, End), CoreError> {
        for pass in 0..MAX_PASSES {
            let Some(left) = self.left() else {
                return Ok((self, at, End::out_of_budget()));
            };
            self.install(&at);
            let solver = self.solver;
            let (mut run, end) = self.pass(solver, &left)?;
            let to = run.here()?;
            if length(&at, &to) <= STEP_TOL {
                let held = to.deviance <= at.deviance + run.rounding(&at);
                return Ok((run, if held { to } else { at }, end));
            }
            if let Some(next) = run.search(&at, to, pass >= LENGTHEN_FROM)? {
                (self, at) = (run, next);
                continue;
            }
            let Some(mut left) = run.left() else {
                return Ok((run, at, End::out_of_budget()));
            };
            // One step along the gradient of the deviance in place of the whole pass.
            left.budget.get_or_insert_default().max_iter = Some(1);
            run.install(&at);
            (self, _) = run.pass(Solver::Lm, &left)?;
            let to = self.here()?;
            if let Some(next) = self.search(&at, to, false)? {
                at = next;
            } else {
                let end = if self.left().is_none() {
                    End::out_of_budget()
                } else {
                    End {
                        success: false,
                        message: "no_improvement_possible".to_owned(),
                        termination: TerminationKind::NoImprovement,
                    }
                };
                return Ok((self, at, end));
            }
        }
        let message = format!("max_iterations (the curve still moves after {MAX_PASSES} passes)");
        Ok((self, at, End::exhausted(&message)))
    }
}

/// Whether a bin can have its counts around this value of the curve.
fn possible((&m, &y): (&f64, &f64)) -> bool {
    m.is_finite() && m >= if y > 0.0 { LEAST_MEAN } else { 0.0 }
}

/// `√(Σ Δm²/m)`, how far `to` is from `from` in standard errors.
fn length(from: &Point, to: &Point) -> f64 {
    let square = |(a, b): (&f64, &f64)| (b - a).powi(2) / a.max(LEAST_IN_STEP);
    let sum: f64 = from.curve.iter().zip(&to.curve).map(square).sum();
    if sum.is_nan() {
        f64::INFINITY
    } else {
        sum.sqrt()
    }
}

/// Fit the counts of `problem`, which is at its start, with a `solver` of the LM family.
///
/// The problem comes back at the solution with the variances of its curve, so what is assembled from its
/// rows, the covariance and the stationarity record, is that of the likelihood. The counters cover all passes, and
/// there is no trajectory. All passes share the budget of `options`; without one each of them
/// has that of `max_iterations`.
///
/// # Errors
/// [`CoreError::Spec`] with kind `CurveNotPositive` when neither the start nor the first pass gives a curve that
/// allows the counts, and the errors of [`run_lm_solve`].
pub(crate) fn solve_poisson<'a>(
    problem: LmProblem<'a>,
    solver: Solver,
    options: &FitOptionsSpec,
) -> Result<LmSolveOutcome<'a>, CoreError> {
    let mut run = Run {
        counts: problem.y_concat.clone(),
        problem,
        solver,
        options,
        steps: 0,
        solve_ns: 0,
    };
    // Installs the ties of the start, which the problem comes without.
    let start: Vec<f64> = run.problem.params.iter().copied().collect();
    run.problem.set_free_and_tied(&start);
    let mut at = run.here()?;
    let mut end = End::out_of_budget();
    if let Some(left) = run.left() {
        run.problem.sigma = run.counts.iter().map(|y| y.max(1.0).sqrt()).collect();
        (run, end) = run.pass(solver, &left)?;
        let found = run.here()?;
        if found.deviance < at.deviance {
            at = found;
        }
    }
    if !at.deviance.is_finite() {
        return Err(curve_not_positive(&run.counts, &at));
    }
    if !start.is_empty() {
        (run, at, end) = run.settle(at)?;
    }
    run.install(&at);
    Ok(LmSolveOutcome {
        result_problem: run.problem,
        n_iter_val: run.steps,
        success_val: end.success,
        message_val: end.message,
        termination: end.termination,
        exact: false,
        solve_ns: run.solve_ns,
        cost_history: Vec::new(),
        gradient_norm_history: Vec::new(),
        params_history: Vec::new(),
        iterations: Vec::new(),
    })
}

/// The error for a start from which the fit found no curve that allows the counts.
fn curve_not_positive(counts: &[f64], at: &Point) -> CoreError {
    let mut points = at.lowest.iter().zip(counts).enumerate();
    let place = points.find(|(_, point)| !possible(*point));
    let place = place.map_or_else(String::new, |(i, (m, y))| {
        format!(": it is {m:e} at point {i} of those used, with {y} counts")
    });
    CoreError::spec(
        SpecErrorKind::CurveNotPositive,
        format!(
            "evaluation error: objective='poisson' needs a curve above 0 wherever there are counts and \
             nowhere below 0, and neither the initial values nor a least-squares fit from them give one{place}; \
             start closer to the data, or give the background a bound min=0"
        ),
    )
}

/// Take the standard errors from a `result` whose curve went to its limit 0 at empty bins that say most about
/// a parameter off its bounds, and warn about it. `end` is the end point of the fit.
///
/// Such a point has no spread around its curve, so its information grows without limit and the standard error it gives
/// goes to 0, although the counts allow other values just as well.
pub(crate) fn withhold_at_the_limit(result: &mut FitResultSpec, end: &EndPoint) {
    let Some(rows) = end.weighted_jacobian() else {
        return;
    };
    let names = result.covariance_param_order.clone();
    let off_bounds = |name: &String| {
        let entry = result.parameters.get(name);
        entry.is_some_and(|p| p.at_bound.is_none())
    };
    let at_limit = |&c: &usize| {
        let (mut all, mut near) = (0.0, 0.0);
        for (i, &m) in result.best_fit.iter().enumerate() {
            let square = rows[(i, c)].powi(2);
            all += square;
            if m < AT_ZERO {
                near += square;
            }
        }
        near > SHARE_AT_ZERO * all
    };
    let moved: Vec<usize> = (0..names.len())
        .filter(|&c| off_bounds(&names[c]))
        .collect();
    let limited: Vec<&str> = moved
        .iter()
        .filter(|c| at_limit(c))
        .map(|&c| names[c].as_str())
        .collect();
    if limited.is_empty() {
        return;
    }
    let message = format!(
        "no standard errors: the most likely curve is 0 at points without counts, which is the limit of what \
         counts allow and no maximum, for {}; a bound that keeps the curve from going below 0, such as min=0 for a \
         background, gives the others their errors",
        limited.join(", ")
    );
    let parameters = moved.iter().map(|&c| names[c].clone()).collect();
    withhold_errors(result);
    result.warnings.retain(|w| {
        !matches!(
            w.kind,
            ResultWarningKind::ParameterUnidentified
                | ResultWarningKind::CovarianceIllConditioned
                | ResultWarningKind::ParameterPoorlyDetermined
        )
    });
    result.warnings.push(ResultWarningSpec {
        kind: ResultWarningKind::CovarianceIllConditioned,
        message,
        parameters,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use spectrafit_types::{BoundSide, FitGraphSpec};

    /// A constant `c` fitted to `counts` by `solver`.
    fn constant(counts: &[f64], c: Value, solver: &str) -> Result<FitResultSpec, CoreError> {
        let graph = json!({"schema_version": "0.1", "expr_edges": [], "nodes": [
            {"id": "b", "model_type": "constant", "parameters": {"c": c}}]});
        let graph: FitGraphSpec = serde_json::from_value(graph).expect("a graph");
        let x: Vec<f64> = (0..counts.len()).map(|i| i as f64).collect();
        let data = json!({"x": [x], "y": counts});
        let data: MeasurementSpec = serde_json::from_value(data).expect("a dataset");
        let options = FitOptionsSpec {
            solver: solver.into(),
            objective: ObjectiveKind::Poisson,
            ..Default::default()
        };
        crate::fit(&graph, vec![data], &options)
    }

    fn free(value: f64) -> Value {
        json!({"value": value, "min": null, "max": null, "vary": true})
    }

    /// The check for a region where nothing changes weighs a point by the root of the curve, and a masked one not at all.
    #[test]
    fn a_row_has_the_weight_of_its_curve() {
        let result = constant(&[2.0, 6.0, 4.0], free(1.0), "trf").expect("a result");
        let data =
            json!({"x": [[0.0, 1.0, 2.0]], "y": [2.0, 6.0, 4.0], "mask": [false, true, false]});
        let data: MeasurementSpec = serde_json::from_value(data).expect("a dataset");
        let weights = crate::flat_region::row_weights(&[data], &result);
        let want = 1.0 / result.best_fit[0].sqrt();
        assert!((result.best_fit[0] - 4.0).abs() < 1e-8);
        assert_eq!(weights, [want, 0.0, want]);
    }

    /// The most likely constant is the mean `c` of the counts, with the standard error `√(c/n)`; a scale of the noise
    /// from the residuals would give another one.
    #[test]
    fn a_constant_is_the_mean_with_its_poisson_error() {
        for solver in [
            "lm",
            "lm-legacy",
            "trf",
            "geodesic",
            "dogleg",
            "newton-cg",
            "auto",
        ] {
            for (counts, start) in [
                (vec![3.0, 5.0, 4.0, 8.0], 1.0),
                (vec![0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0], 40.0),
                (vec![1e9, 1e9 + 4e4, 1e9 - 1e4], 1.0),
            ] {
                let n = counts.len() as f64;
                let mean = counts.iter().sum::<f64>() / n;
                let result = constant(&counts, free(start), solver).expect("a result");
                assert!(result.success, "{solver}: {}", result.message);
                let c = &result.parameters["b.c"];
                assert!((c.value / mean - 1.0).abs() < 1e-9, "{solver}: {}", c.value);
                let stderr = c.stderr.expect("a standard error");
                assert!((stderr / (mean / n).sqrt() - 1.0).abs() < 1e-6, "{solver}");
            }
        }
    }

    /// Without a single count the likelihood grows down to a curve of 0. A bound there is the solution, and
    /// without one no standard error is given.
    #[test]
    fn no_counts_at_all() {
        let mut bounded = free(2.0);
        bounded["min"] = json!(0.0);
        let held = constant(&[0.0; 5], bounded, "trf").expect("a result");
        assert!(held.success && held.parameters["b.c"].at_bound == Some(BoundSide::Lower));
        assert_eq!((held.parameters["b.c"].value, held.chi2), (0.0, 0.0));
        let open = constant(&[0.0; 5], free(2.0), "trf").expect("a result");
        assert!((0.0..1e-9).contains(&open.parameters["b.c"].value));
        assert!(open.covariance.is_none() && open.parameters["b.c"].stderr.is_none());
    }

    /// Nothing to fit: the deviance of the given curve, and a refusal where it is 0 below a count.
    #[test]
    fn a_curve_without_a_free_parameter() {
        let fixed = |value: f64| json!({"value": value, "min": null, "max": null, "vary": false});
        let result = constant(&[3.0], fixed(5.0), "trf").expect("a result");
        assert!((result.chi2 - 0.935_046_257_404_055_9).abs() < 1e-14);
        let refused = constant(&[0.0, 3.0], fixed(0.0), "trf").expect_err("impossible counts");
        assert_eq!(refused.kind(), "curve_not_positive");
        assert!(refused
            .to_string()
            .contains("point 1 of those used, with 3 counts"));
    }
}
