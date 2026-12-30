//! Universal post-fit statistics and result assembly.
//!
//! Everything here runs *after* a solver has converged and is **solver-agnostic**:
//! the computations depend only on the solved [`LmProblem`] (final parameters + cached
//! σ / eval counts), the compiled graph, and the data — never a branch on which
//! strategy ran. [`LmSolveOutcome`] carries per-strategy-shaped data (e.g. empty
//! trajectory histories for `lm-legacy`) as an opaque payload, not a discriminator this
//! module inspects. [`assemble_result`] takes RSS/χ²/reduced-χ²/R²/AIC/BIC from
//! [`FitStatistics`], the formulas every solver shares, computes the
//! covariance matrix and condition number (faer-native), per-parameter standard
//! errors, residuals, component curves and per-dataset slices, and packs them into a
//! [`FitResultSpec`]. The covariance, the standard errors and the identifiability
//! warning come from one thin SVD of the column-equilibrated weighted Jacobian
//! (see [`crate::covariance`]), the condition number from the singular values of the
//! unweighted one; the Gram matrix `JᵀJ` is not formed. A free parameter that ends on a finite bound of the request is flagged
//! (`at_bound`), has no standard error (`stderr_reason = at_bound`), and is held in
//! the covariance: the covariance is computed over the other free parameters, which
//! is their covariance conditional on the bound, and its row and column are zero. `dof`, AIC and BIC still count it. It also decides the final `success` flag: a convergence test
//! or a `no_improvement_possible` stop counts only at a Gauss-Newton stationary
//! end point (see `gauss_newton_decrease`), before the off-domain and
//! degenerate-fit guards.

use std::collections::{BTreeMap, HashMap, HashSet};

use spectrafit_graph::jacobian_tied_into;
use spectrafit_graph::{evaluate_compiled, evaluate_components_compiled, CompiledGraph};
use spectrafit_types::{
    dataset_slices, BoundSide, CoreError, FitGraphSpec, FitResultSpec, FitStatistics,
    IterationRecord, MeasurementSpec, NoiseModel, ParameterResultSpec, ParameterStderrReason,
    ResultWarningSpec, StationaritySpec, TerminationKind, RESULT_SCHEMA_VERSION,
};

use crate::covariance::{
    jacobian_covariance_of, redundancies, JacobianCovariance, JacobianScan, JacobianSource,
    NoiseScale, Rows,
};
use crate::free_parameters::{free_parameters, FreeParameter};
use crate::irls::RobustLoss;
use crate::lm_problem::LmProblem;
use crate::robust_noise::EndPointNoise;
use crate::row_blocks::RowsAt;

/// Outcome of running the LM-family solve — step 4 (and the tied-parameter
/// initialisation that precedes it) of `dispatch::fit`'s sequence: the
/// (possibly-rebuilt) [`LmProblem`], iteration count, success flag, a stable
/// snake_case termination message, wall-clock solve time, and the
/// per-iteration trajectories the faer-native drivers expose (empty for
/// `lm-legacy`, which does not track one). Field names mirror the original
/// inline local-variable names (`n_iter_val`/`success_val`/`message_val`).
/// Lives here (not in `dispatch`) since [`assemble_result`] is its only
/// consumer — `dispatch` constructs one and hands it off, keeping the
/// dependency one-directional (`dispatch` → `postfit`).
pub struct LmSolveOutcome<'a> {
    /// The solved problem — `node_param_bufs` are at the final parameters.
    pub result_problem: LmProblem<'a>,
    /// Outer-iteration count the solver reported.
    pub n_iter_val: u64,
    /// Whether the solve terminated successfully (pre-postfit-guards).
    pub success_val: bool,
    /// Stable snake_case termination message (pre-postfit-guards).
    pub message_val: String,
    /// Typed stop reason of the driver, reported as `FitResultSpec::termination`.
    pub termination: TerminationKind,
    /// Whether the end point solves the weighted problem exactly, as `nnls` does. The guards
    /// against a missed peak have nothing to look for then.
    pub exact: bool,
    /// Wall-clock time spent inside the solve, in nanoseconds.
    pub solve_ns: u128,
    /// Per-iteration cost trajectory (empty for `lm-legacy`/VarPro).
    pub cost_history: Vec<f64>,
    /// Per-iteration gradient-norm trajectory (empty for `lm-legacy`/VarPro).
    pub gradient_norm_history: Vec<f64>,
    /// Per-iteration free-parameter trajectory (empty for `lm-legacy`/VarPro).
    pub params_history: Vec<Vec<f64>>,
    /// One record per accepted step (empty unless the faer LM driver ran).
    pub iterations: Vec<IterationRecord>,
}

/// Read-only fit-graph/data context shared by every post-fit computation:
/// the compiled graph, its original spec, and the flattened per-point data.
/// Bundled purely to shrink [`assemble_result`]'s parameter count — each
/// field is read independently inside, not as a cohesive sub-object.
pub struct PostfitInputs<'a> {
    /// The compiled graph the solve ran against.
    pub cg: &'a CompiledGraph,
    /// The fit-graph spec of the request (model types, bounds, tied
    /// expressions). Its bounds are the ones the result reports: `min`/`max`,
    /// `at_bound`, the covariance held at a bound and the stationarity gate.
    /// They equal the solved problem's bounds except for `global`, whose
    /// refinement runs inside an internal search box (see
    /// [`crate::dispatch::fit_core_reporting`]).
    pub graph: &'a FitGraphSpec,
    /// The caller's per-dataset measurements (x/y/sigma): the σ of the
    /// reported statistics. The σ the rows were weighted by is the solved
    /// problem's, which for `irls` also holds the robust weights.
    pub datasets: &'a [MeasurementSpec],
    /// Flattened x-coordinates across all datasets, in solve order.
    pub x_all: &'a [f64],
    /// Flattened y-values across all datasets, in solve order.
    pub y_all: &'a [f64],
    /// The robust loss of an `irls` pass on data without σ on every dataset, `None`
    /// otherwise. With estimated scales in `noise` the covariance is that of [`crate::robust_noise`].
    /// With it and one common scale the σ of the solved problem are the robust weights
    /// `1/√w_i`, not the noise: the covariance is Huber's
    /// ([`NoiseScale::Robust`]) from the unweighted Jacobian and the
    /// residuals, while the stationarity gate still uses the weighted
    /// Jacobian the pass minimised.
    pub robust: Option<RobustLoss>,
    /// The noise of `datasets`: which of them carry σ, and the estimated scales of
    /// the others if the fit has any. The robust weights of `irls` are not in it.
    pub noise: &'a NoiseModel,
    /// The tolerance of the solver, for the R² of constant data.
    pub tolerance: f64,
}

/// Assemble the full [`FitResultSpec`] from a converged solve.
///
/// `outcome` holds the solved [`LmProblem`] (its `node_param_bufs` are at the
/// final parameters) plus the solve metadata (`n_iter_val`/`success_val`/
/// `message_val`/`solve_ns`/histories) the caller already has; `inputs` is
/// the shared graph/data context; `init_fit` is the pre-fit model evaluation.
/// Takes `outcome` by value (not `&mut LmProblem`) because a forced
/// finite-difference covariance re-evaluates the problem's
/// residuals, and the histories are moved into the
/// returned [`FitResultSpec`] rather than cloned.
///
/// Also returns the [`EndPoint`] the stationarity gate measured, so `irls` can
/// measure the same point again under other weights.
///
/// # Errors
/// Returns [`CoreError`] when:
/// - Re-evaluating the model at the final parameters fails
///   (`evaluate_compiled`, for `best_fit`, or `evaluate_components_compiled`,
///   for the per-component curves).
/// - Building the covariance matrix fails: the analytic Jacobian
///   (`jacobian_tied_into`), or a forced finite-difference one
///   (`fd_weighted_jacobian_rowmajor`).
pub(crate) fn assemble_result(
    mut outcome: LmSolveOutcome<'_>,
    inputs: PostfitInputs<'_>,
    init_fit: Vec<f64>,
) -> Result<(FitResultSpec, EndPoint), CoreError> {
    let result_problem = &mut outcome.result_problem;
    let PostfitInputs {
        cg,
        graph,
        datasets,
        x_all,
        y_all,
        robust,
        noise,
        tolerance,
    } = inputs;
    let n_iter_val = outcome.n_iter_val;
    let solve_ns = outcome.solve_ns;
    let success_val = outcome.success_val;
    let message_val = outcome.message_val;
    let termination = outcome.termination;
    let cost_history = outcome.cost_history;
    let gradient_norm_history = outcome.gradient_norm_history;
    let params_history = outcome.params_history;
    let free_keys = &cg.free_keys;

    let n_func_evals = *result_problem.residual_count.borrow();
    let n_jac_evals = *result_problem.jacobian_count.borrow();
    let residual_ns = *result_problem.residual_time_ns.borrow();
    let jacobian_ns = *result_problem.jacobian_time_ns.borrow();

    // ── 9. Extract final parameters ─────────────────────────────────────────
    let final_flat = result_problem.to_flat();

    let n_total: usize = datasets.iter().map(|ds| ds.y.len()).sum();
    let n_free = free_keys.len();

    let best_fit = evaluate_compiled(cg, &final_flat, x_all)?;

    // ── 11. Covariance matrix + condition number (faer-native) ───────────────
    // Free parameters on a finite bound of the request are held in the
    // covariance.
    let mut free = free_parameters(cg, graph)?;
    for parameter in &mut free {
        parameter.convex &= !noise.kind().has_estimated_scales();
    }
    let bounds: Vec<(f64, f64)> = free.iter().map(|p| (p.spec.min, p.spec.max)).collect();
    let at_bound: Vec<Option<BoundSide>> = free_keys
        .iter()
        .zip(&bounds)
        .map(|(k, &(lo, hi))| final_flat.get(k).and_then(|&v| BoundSide::of(v, lo, hi)))
        .collect();
    let held: Vec<bool> = at_bound.iter().map(Option::is_some).collect();
    let _cov_t0 = std::time::Instant::now();
    let weighted = robust.is_some() || noise.is_weighted();
    // Values in `free_keys` order, for the covariance and the stationarity gate.
    let theta: Vec<f64> = free_keys
        .iter()
        .map(|k| final_flat.get(k).copied().unwrap_or(f64::NAN))
        .collect();
    let fit_residuals: Vec<f64> = best_fit
        .iter()
        .zip(y_all.iter())
        .map(|(pred, obs)| pred - obs)
        .collect();
    let magnitude = parameter_magnitudes(&free, &theta);
    let sources = robust.filter(|_| noise.kind().has_estimated_scales());
    let robust_terms = robust
        .filter(|_| sources.is_none())
        .map(|loss| loss.standardised(&fit_residuals));
    let collapsed = robust_terms.as_ref().is_some_and(|t| t.collapsed);
    let noise_scale = match &robust_terms {
        Some(t) => NoiseScale::Robust {
            scale: t.scale,
            psi: &t.psi,
            psi_prime: &t.psi_prime,
        },
        None if noise.kind().has_estimated_scales() => NoiseScale::Estimated,
        None if weighted => NoiseScale::Sigma,
        None => NoiseScale::Residuals {
            residuals: &fit_residuals,
        },
    };
    // Same σ rule as the weighted Jacobian below.
    let weight = |s: f64| if s > 0.0 { 1.0 / s } else { 1.0 };
    // The data of the solved problem are those of the request, but for the working values of a Poisson fit.
    let mut r_w: Vec<f64> = best_fit
        .iter()
        .zip(result_problem.y_concat.iter())
        .zip(result_problem.sigma.iter())
        .map(|((pred, obs), &s)| (pred - obs) * weight(s))
        .collect();
    // `y_w` below is only the size of the data beside rounding, which has no correlation to remove.
    if let Some(whitening) = &result_problem.whitening {
        whitening.decorrelate_rows(&mut r_w, 1);
    }
    let mut robust_noise = None;
    let (estimate, condition_number, rows_w) = if let Some(loss) = &sources {
        let end = end_jacobian(result_problem, cg, x_all, &r_w, (n_free, weighted, true))?;
        let plain = end
            .as_ref()
            .and_then(|e| e.unweighted.as_ref().map(|j| (j, e.source)));
        robust_noise =
            crate::robust_noise::at_end_point(loss, datasets, noise, &fit_residuals, plain);
        let estimate =
            plain.map(|j| robust_covariance(j, robust_noise.as_ref(), &held, &magnitude));
        let (condition_number, weighted) = end.map(|e| (e.condition_number, e.weighted)).unzip();
        (estimate, condition_number.flatten(), weighted)
    } else {
        compute_covariance_and_condition(
            result_problem,
            cg,
            x_all,
            &r_w,
            CovarianceRule {
                n_free,
                noise: noise_scale,
                weighted,
                held: &held,
                magnitude: &magnitude,
            },
        )?
    };
    let source = if result_problem.fd_jacobian_forced() {
        JacobianSource::FiniteDifference
    } else {
        JacobianSource::Analytic
    };
    let (noise, redundancy) = match (sources, &robust_noise) {
        (None, _) => (
            noise,
            redundancies_of(noise, datasets, rows_w.as_ref().map(|w| &w.j), source),
        ),
        (Some(_), Some(end)) => (&end.noise, Some(end.redundancy.clone())),
        (Some(_), None) => (noise, None),
    };
    let spare = redundancy.as_deref();
    let statistics = FitStatistics::of_fit(datasets, &best_fit, n_free, noise, spare, tolerance);
    let estimate = if collapsed {
        estimate.map(withhold_estimate)
    } else {
        estimate
    };
    let cov_ns = _cov_t0.elapsed().as_nanos();

    // Per-iteration cost attribution. Enabled with `SPECTRAFIT_PROFILE=1` so the
    // hot path stays free of I/O in normal runs. Answers "where does the LM
    // wall-time go?" — solve loop (residual vs Jacobian eval) vs the one-shot
    // post-fit covariance inversion.
    if std::env::var("SPECTRAFIT_PROFILE").is_ok_and(|v| v != "0" && !v.is_empty()) {
        let per = |ns: u128, n: u64| {
            if n > 0 {
                ns as f64 / n as f64 / 1e3
            } else {
                0.0
            }
        };
        eprintln!(
            "[spectrafit-profile] solve={:.3}ms cov={:.3}ms | residual: {} calls, {:.3}ms total, {:.2}us/call | jacobian: {} calls, {:.3}ms total, {:.2}us/call | n_free={} n_points={} fd_columns={}",
            solve_ns as f64 / 1e6,
            cov_ns as f64 / 1e6,
            n_func_evals,
            residual_ns as f64 / 1e6,
            per(residual_ns, n_func_evals),
            n_jac_evals,
            jacobian_ns as f64 / 1e6,
            per(jacobian_ns, n_jac_evals),
            n_free,
            n_total,
            result_problem.fd_columns(),
        );
    }

    // ── 11. Per-parameter results ────────────────────────────────────────────
    let stderr: Vec<Option<f64>> = estimate
        .as_ref()
        .map_or_else(|| vec![None; n_free], |e| e.stderr.clone());
    let parameters = build_parameter_results(graph, &final_flat, free_keys, &stderr, &at_bound);

    // ── 11a. Parameters the data do not determine ────────────────────────────
    // The scan of the same decomposition the covariance of step 11 comes
    // from: name the parameters the data do not determine at working
    // precision, or those whose covariance fails numerically.
    let covariance = estimate.as_ref().and_then(covariance_rows);
    let numerical_rank = rank_of(estimate.as_ref());
    let identifiability = if collapsed {
        robust_collapse_warning(free_keys, &held)
    } else {
        identifiability_warning(
            free_keys,
            &parameters,
            &held,
            termination == TerminationKind::NumericalError,
            estimate.map(|e| e.scan),
        )
    };

    // ── 12. Residuals and component curves ───────────────────────────────────
    let residuals: Vec<f64> = y_all
        .iter()
        .zip(best_fit.iter())
        .map(|(obs, pred)| obs - pred)
        .collect();

    let components = evaluate_components_compiled(cg, &final_flat, x_all)?;

    // ── 13. Per-dataset slices (only populated for multi-dataset fits) ────────
    let slices = dataset_slices(datasets, &best_fit, noise, redundancy.as_deref());

    // ── 14a. Stationarity gate ────────────────────────────────────────────────
    // Success needs a convergence test or a `no_improvement_possible` stop AND
    // a Gauss-Newton stationary end point (`max_iterations` never succeeds). Measured on the objective the solver minimised,
    // Σ((ŷ − y)/σ)², with the Jacobian of step 11 at the final parameters
    // (analytic, or the forced finite difference). Runs before the guards below, so a soft stop the gate accepts
    // still faces the off-domain and degenerate-fit checks.
    let y_w: Vec<f64> = result_problem
        .y_concat
        .iter()
        .zip(result_problem.sigma.iter())
        .map(|(obs, &s)| obs * weight(s))
        .collect();
    let end_point = EndPoint {
        rows_w,
        r_w,
        y_w,
        theta,
        bounds,
    };
    let (gn_decrease, zero_residual) = end_point.measure();
    let gated = stationarity_gate(success_val, &message_val, gn_decrease, zero_residual);
    // The gate's inputs, as the result's stationarity record. Not applied
    // without a free parameter (no direction to decrease along).
    let stationarity = end_point.record(gn_decrease, zero_residual);

    // ── 14b. Success guards (off-domain runaway + degenerate peak-collapse) ───
    let guarded = match outcome.exact && free.iter().all(|p| p.convex) {
        true => &[],
        false => free.as_slice(),
    };
    let (guard_ok, message_val) = apply_postfit_guards(
        guarded,
        &final_flat,
        x_all,
        y_all,
        guard_r_squared(statistics.rss, statistics.r_squared, y_all),
        gated || success_val,
        message_val,
    );

    // ── 14c. Output finiteness guard ────────────────────────────────────────
    let success_val = gated && guard_ok && statistics.all_finite();
    let statistics = statistics.non_finite_as_nan();

    // ── 15. Assemble result ──────────────────────────────────────────────────
    let mut result = FitResultSpec {
        operators: Default::default(),
        ode_solves: Default::default(),
        relations: Default::default(),
        shared_parameters: Default::default(),
        leverage: None,
        jacobian: None,
        global_algorithm: None,
        bandwidth: None,
        kappa_lower_bound: None,
        minima: Vec::new(),
        regularisation: None,
        schema_version: RESULT_SCHEMA_VERSION.to_string(),
        parameters,
        covariance,
        // `free_keys` is the SAME ordered slice used to index the covariance
        // matrix rows/cols above (see §11). Serialising it here makes the
        // cov[i][j] ↔ param-name mapping unambiguous for any consumer — the
        // `parameters` map iterates in key order, not in this solver order, so
        // without this field a consumer cannot read cross-terms like
        // cov("g.amplitude","g.sigma") by position.
        covariance_param_order: free_keys.to_vec(),
        // Filled once by the public `fit` after every solver path finished.
        derived: BTreeMap::new(),
        derived_fold_margin_se: None,
        chi2: statistics.chi2,
        rss: statistics.rss,
        noise_model: Some(statistics.noise_model),
        reduced_chi2: statistics.reduced_chi2,
        residual_variance: statistics.residual_variance,
        r_squared: statistics.r_squared,
        dof: statistics.dof,
        aic: statistics.aic,
        bic: statistics.bic,
        diagnostics_unavailable: Vec::new(),
        n_iter: n_iter_val,
        n_func_evals: Some(n_func_evals),
        n_jac_evals: Some(n_jac_evals),
        success: success_val,
        message: message_val,
        best_fit,
        residuals,
        init_fit,
        components,
        dataset_slices: slices,
        condition_number,
        numerical_rank,
        // Direct-LM path: not a DE/global fit. The global path overwrites this
        // with the DE generation count after `lm_fit` returns (see global.rs).
        n_de_generations: None,
        // Per-iteration convergence trajectory recorded by the faer driver (empty
        // for the lm-legacy oracle / VarPro, which do not expose it).
        cost_history,
        gradient_norm_history,
        params_history,
        iterations: outcome.iterations,
        termination: Some(termination),
        stationarity,
        // Deterministic; the global path sets its record after this returns.
        rng: None,
        // Every point of `datasets` is used here, the points `dof` counts; for
        // a masked request `fit` widens the result to every point and sets
        // both counts and the mask afterwards.
        n_points: Some(n_total),
        n_points_used: Some(n_total),
        mask: None,
        warnings: ResultWarningSpec::dof_clamped(n_total, n_free)
            .into_iter()
            .chain(ResultWarningSpec::parameters_at_bound(
                &free_keys
                    .iter()
                    .zip(&at_bound)
                    .filter(|(_, side)| side.is_some())
                    .map(|(k, _)| k.as_str())
                    .collect::<Vec<_>>(),
            ))
            .chain(identifiability)
            .collect(),
    };
    crate::poorly_determined::attach(cg, datasets, &mut result);
    Ok((result, end_point))
}

/// The redundancy of each dataset ([`redundancies`]) of a fit that estimates scales,
/// from its weighted Jacobian; every point of a dataset without a free parameter
/// (`jac_w` is `None`). `None` for any other noise model, which does not need them, and
/// for a Jacobian that is not finite.
fn redundancies_of(
    noise: &NoiseModel,
    datasets: &[MeasurementSpec],
    jac_w: Option<&faer::Mat<f64>>,
    source: JacobianSource,
) -> Option<Vec<f64>> {
    if !noise.kind().has_estimated_scales() {
        return None;
    }
    let points: Vec<usize> = datasets.iter().map(|ds| ds.y.len()).collect();
    match jac_w {
        Some(j) => redundancies(j, &points, source),
        None => Some(points.iter().map(|&n| n as f64).collect()),
    }
}

/// [`FitResultSpec::numerical_rank`] of a result with this estimate.
pub(crate) fn rank_of(estimate: Option<&JacobianCovariance>) -> Option<u64> {
    estimate.and_then(|e| e.rank).map(|rank| rank as u64)
}

/// Add `rank_deficient` to the message of a `result` whose numerical rank is below its
/// number of free parameters. The message keeps its key in front, and `success` and
/// `termination` stay: the end point can be a minimum although some direction in
/// the parameters does not change the curve. A fit that ended on a numerical error is left
/// as it is: its end point is no fit, and its rank says nothing about the data.
///
/// Applied once, by [`crate::fit`] to the final result, so that no check of the solver
/// paths sees it.
pub(crate) fn name_rank_deficiency(result: &mut FitResultSpec) {
    if result.termination == Some(TerminationKind::NumericalError) {
        return;
    }
    let free = result.covariance_param_order.len();
    if let Some(rank) = result.numerical_rank.filter(|&r| r < free as u64) {
        let note = format!("; rank_deficient (numerical rank {rank} of {free} free parameters)");
        result.message.push_str(&note);
    }
}

/// The covariance of `estimate` as the rows a result stores, `None` when it has none
/// or there is no free parameter.
pub(crate) fn covariance_rows(estimate: &JacobianCovariance) -> Option<Vec<Vec<f64>>> {
    let cov = estimate.covariance.as_ref().filter(|c| c.ncols() > 0)?;
    let row = |i: usize| (0..cov.ncols()).map(|j| cov[(i, j)]).collect();
    Some((0..cov.nrows()).map(row).collect())
}

/// `estimate` with its covariance and every standard error withheld, the
/// scan kept: what a result reports when the robust fit is exact, its scale
/// vanishing against the spread of the data or against the residuals
/// ([`crate::irls::RobustTerms::collapsed`]).
fn withhold_estimate(estimate: JacobianCovariance) -> JacobianCovariance {
    JacobianCovariance {
        covariance: None,
        stderr: vec![None; estimate.stderr.len()],
        scan: estimate.scan,
        rank: estimate.rank,
    }
}

/// Withhold the covariance and every standard error of `result` when its
/// stationarity record says that its end point is not stationary: they describe
/// a minimum, and there is none. Every free parameter without a more specific reason
/// then says [`ParameterStderrReason::NotStationary`]; the reasons of tied parameters are
/// set later ([`crate::tied_stderr`]). A result without a record (no free parameter)
/// is left as it is, and so is everything but the errors and their reasons.
///
/// Applied once, by [`crate::fit`] to the final result: no pass of `irls` or of the
/// noise scales sees it, the warnings about undetermined parameters are already
/// formed, and the derived quantities and ties that follow find no covariance.
pub(crate) fn withhold_errors_unless_stationary(result: &mut FitResultSpec) {
    if result.stationarity.as_ref().is_some_and(|s| !s.stationary) {
        withhold_errors(result);
        for key in &result.covariance_param_order {
            if let Some(p) = result.parameters.get_mut(key) {
                p.stderr_reason
                    .get_or_insert(ParameterStderrReason::NotStationary);
            }
        }
    }
}

/// Take the covariance and every standard error from `result`. It states no reason: the
/// callers other than [`withhold_errors_unless_stationary`] give theirs in the message or in a
/// warning, or, for a penalised fit, in `regularisation`.
pub(crate) fn withhold_errors(result: &mut FitResultSpec) {
    result.covariance = None;
    for relation in &mut result.relations {
        relation.stderr = None;
    }
    for p in result.parameters.values_mut() {
        p.stderr = None;
    }
}

/// The warning of an exact robust fit: `covariance_ill_conditioned` naming
/// every free parameter off its bounds (all of them lose their standard
/// errors), with the exact-fit message.
fn robust_collapse_warning(free_keys: &[String], held: &[bool]) -> Option<ResultWarningSpec> {
    let keys: Vec<&str> = free_keys
        .iter()
        .enumerate()
        .filter(|&(c, _)| !held.get(c).copied().unwrap_or(false))
        .map(|(_, k)| k.as_str())
        .collect();
    ResultWarningSpec::robust_scale_collapsed(&keys)
}

/// The identifiability warning of a result: `parameter_unidentified`,
/// `covariance_ill_conditioned`, or `None`. At most one, so no parameter is
/// named by both.
///
/// `free_keys` is the column order of `held` and of the Jacobian `scan`
/// came from (`None` when there is no Jacobian). A free parameter off its
/// bounds without a finite standard error in `parameters` (a non-finite one
/// is `null` on the wire, like a missing one) is *missing*.
///
/// - `numerical_error` (the solver stopped on a non-finite value): every
///   free parameter off its bounds is `covariance_ill_conditioned`; the end
///   point is not a fit, so its standard errors are not reliable and the
///   data are not blamed.
/// - A non-finite weighted Jacobian (or a failed decomposition, or no
///   Jacobian): every free parameter off its bounds is
///   `covariance_ill_conditioned`.
/// - Columns the scan names (zero, in a null direction, or with a standard
///   error beyond `UNDETERMINED_STDERR_RATIO` times the value): those are
///   `parameter_unidentified`, whether or not a covariance was formed.
/// - Otherwise a missing parameter is `covariance_ill_conditioned`: without
///   σ the χ² that scales the covariance is not finite.
/// - Nothing otherwise: a healthy covariance is never flagged for its
///   weakest direction.
pub(crate) fn identifiability_warning(
    free_keys: &[String],
    parameters: &BTreeMap<String, ParameterResultSpec>,
    held: &[bool],
    numerical_error: bool,
    scan: Option<JacobianScan>,
) -> Option<ResultWarningSpec> {
    let off_bound = |c: &usize| !held.get(*c).copied().unwrap_or(false);
    let missing: Vec<usize> = (0..free_keys.len())
        .filter(off_bound)
        .filter(|&c| {
            parameters
                .get(&free_keys[c])
                .is_none_or(|p| !p.stderr.is_some_and(f64::is_finite))
        })
        .collect();
    let keys = |cols: &[usize]| -> Vec<&str> {
        cols.iter()
            .filter_map(|&c| free_keys.get(c).map(String::as_str))
            .collect()
    };
    let every: Vec<usize> = (0..free_keys.len()).filter(off_bound).collect();
    match scan {
        _ if numerical_error => ResultWarningSpec::covariance_ill_conditioned(&keys(&every)),
        Some(JacobianScan::NotFinite) | None => {
            ResultWarningSpec::covariance_ill_conditioned(&keys(&every))
        }
        Some(JacobianScan::Scanned(named)) if !named.is_empty() => {
            ResultWarningSpec::parameters_unidentified(&keys(&named))
        }
        Some(JacobianScan::Scanned(_)) => {
            ResultWarningSpec::covariance_ill_conditioned(&keys(&missing))
        }
    }
}

/// The weighted Jacobian `J_w` over `cg.free_keys` at the values in
/// `parameters`, `J_w[i,:] = J[i,:]/σ_i` (rows with `σ ≤ 0` unweighted), for
/// a result assembled outside [`assemble_result`]. `None` when the Jacobian
/// cannot be evaluated or has the wrong shape.
pub(crate) fn weighted_jacobian(
    cg: &CompiledGraph,
    parameters: &BTreeMap<String, ParameterResultSpec>,
    x_all: &[f64],
    sigma: &[f64],
) -> Option<nalgebra::DMatrix<f64>> {
    let flat: HashMap<String, f64> = parameters
        .iter()
        .map(|(k, p)| (k.clone(), p.value))
        .collect();
    let mut j = spectrafit_graph::jacobian_with_ties(cg, &flat, x_all).ok()?;
    if j.nrows() != sigma.len() || j.ncols() != cg.free_keys.len() {
        return None;
    }
    for (i, &s) in sigma.iter().enumerate() {
        if s > 0.0 {
            j.row_mut(i).scale_mut(1.0 / s);
        }
    }
    Some(j)
}

/// Fill the standard errors of the free parameters of a VarPro `result`
/// (assembled outside [`assemble_result`]) from [`jacobian_covariance_of`] of
/// its weighted Jacobian ([`weighted_jacobian`]) at the solution, `held`
/// (in `cg.free_keys` order) held, and return the estimate they come from, whose
/// covariance the caller stores. `graph` is the
/// request, for the start values ([`parameter_magnitudes`]). Without σ the scale
/// is RSS / (n - held - rank) of `result.residuals`. A free parameter gets no
/// standard error when the Jacobian cannot be evaluated (returns `None`).
///
/// The rows are divided by the noise levels of `noise`. When it has estimated scales the
/// statistics and the slices of `result` are completed with the redundancies from the same
/// Jacobian.
pub(crate) fn varpro_standard_errors(
    cg: &CompiledGraph,
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    noise: &NoiseModel,
    result: &mut FitResultSpec,
    held: &[bool],
    tolerance: f64,
) -> Option<JacobianCovariance> {
    let theta: Vec<f64> = cg
        .free_keys
        .iter()
        .map(|k| result.parameters.get(k).map_or(f64::NAN, |p| p.value))
        .collect();
    let magnitude = parameter_magnitudes(&free_parameters(cg, graph).ok()?, &theta);
    let levels = noise.levels(datasets);
    let x_all: Vec<f64> = datasets
        .iter()
        .flat_map(crate::dispatch::point_major_x)
        .collect();
    let j = weighted_jacobian(cg, &result.parameters, &x_all, &levels);
    if noise.kind().has_estimated_scales() {
        let jac_w = match &j {
            Some(j) => faer::Mat::from_fn(j.nrows(), j.ncols(), |i, c| j[(i, c)]),
            None => faer::Mat::full(levels.len(), theta.len(), f64::NAN),
        };
        let redundancy = redundancies_of(noise, datasets, Some(&jac_w), JacobianSource::Analytic);
        let (spare, n_free) = (redundancy.as_deref(), theta.len());
        FitStatistics::of_fit(datasets, &result.best_fit, n_free, noise, spare, tolerance)
            .store(result);
        result.dataset_slices = dataset_slices(datasets, &result.best_fit, noise, spare);
    }
    let estimate = j.as_ref().map(|j| {
        let noise = if noise.kind().has_estimated_scales() {
            NoiseScale::Estimated
        } else if noise.is_weighted() {
            NoiseScale::Sigma
        } else {
            NoiseScale::Residuals {
                residuals: &result.residuals,
            }
        };
        jacobian_covariance_of(
            Rows::of_points(j.nrows()),
            j.ncols(),
            |i, c| j[(i, c)],
            held,
            &magnitude,
            noise,
            JacobianSource::Analytic,
        )
    });
    for (c, key) in cg.free_keys.iter().enumerate() {
        if let Some(p) = result.parameters.get_mut(key) {
            p.stderr = estimate.as_ref().and_then(|e| e.stderr[c]);
        }
    }
    estimate
}

/// `max(|value|, |start|, scale)` per free parameter, the magnitude a standard error is
/// measured against when deciding whether the data determine the parameter at all. `theta`
/// holds the values; the start and `Parameter.scale` are those of the request. The scale
/// is 1 when unset (or not finite and positive),
/// the unit the finite-difference step also falls back to, so a value that
/// ends at or near zero, such as a centre at the origin, is not measured
/// against zero.
fn parameter_magnitudes(free: &[FreeParameter<'_>], theta: &[f64]) -> Vec<f64> {
    free.iter()
        .zip(theta)
        .map(|(p, &value)| {
            let scale = p
                .spec
                .scale
                .map(f64::abs)
                .filter(|s| s.is_finite() && *s > 0.0)
                .unwrap_or(1.0);
            value.abs().max(p.spec.value.abs()).max(scale)
        })
        .collect()
}

/// `(covariance estimate, condition number, weighted Jacobian)` from
/// [`compute_covariance_and_condition`].
type CovarianceAndJacobian = (
    Option<JacobianCovariance>,
    Option<f64>,
    Option<WeightedRows>,
);

/// The weighted Jacobian of an end point in physical parameter units, columns in `free_keys` order.
struct WeightedRows {
    /// One row for each point, or fewer when `r` is set.
    j: faer::Mat<f64>,
    /// `None` when the residuals that belong to `j` are those of the points. Else `[j r]` is what an orthogonal
    /// factorisation left of the Jacobian and the residuals of all points
    /// ([`RowPlan::compressed_rows`](crate::row_blocks::RowPlan::compressed_rows)).
    r: Option<Vec<f64>>,
}

impl WeightedRows {
    fn of_points(j: faer::Mat<f64>) -> Self {
        Self { j, r: None }
    }
}

/// The data and the held set that choose how the covariance is formed
/// in [`compute_covariance_and_condition`].
struct CovarianceRule<'a> {
    /// Number of free parameters.
    n_free: usize,
    /// How the covariance is scaled: [`NoiseScale::Sigma`] with σ,
    /// [`NoiseScale::Estimated`] with an estimated scale per dataset,
    /// [`NoiseScale::Residuals`] (residuals `ŷ − y`) without,
    /// [`NoiseScale::Robust`] for an `irls` pass without σ, whose covariance
    /// is formed from the unweighted Jacobian.
    noise: NoiseScale<'a>,
    /// Whether the fit weighted its points: the rows of the returned Jacobian are
    /// divided by the σ of the solved problem.
    weighted: bool,
    /// Per free parameter, in `free_keys` order: on a bound (held).
    held: &'a [bool],
    /// Per free parameter, in `free_keys` order: `max(|value|, |start|, scale)`
    /// (see [`parameter_magnitudes`]).
    magnitude: &'a [f64],
}

/// Covariance estimate + condition number (faer-native).
///
/// The Jacobian at the solution is computed once, directly from the solver's
/// `node_param_bufs` (already at `final_flat`), into a faer matrix — no
/// nalgebra `DMatrix`, no HashMap round-trip via `jacobian_compiled`.
///
/// Covariance, standard errors and identifiability scan: one thin SVD of
/// the column-equilibrated weighted Jacobian in physical parameter units
/// ([`jacobian_covariance_of`]). With per-point σ, `Σ = (J_wᵀ J_w)⁻¹`,
/// `J_w[i,:] = J[i,:]/σ_i`; with no σ (all σ = 1) the scale-from-residuals
/// estimate `Σ = (JᵀJ)⁻¹·(RSS/DOF)`; for an `irls` pass without σ
/// ([`NoiseScale::Robust`]) Huber's `Σ = f²·(JᵀJ)⁻¹` from the unweighted
/// Jacobian, the σ there being robust weights. The columns flagged in
/// `rule.held` (free parameters on a bound) are held.
///
/// Condition number: κ(J)² of the unweighted scaled Jacobian, from its
/// singular values ([`faer_condition_number`]), over every free
/// column, held ones included — `None` for an empty or rank-deficient J.
///
/// Also returns the weighted Jacobian `J_w = ∂((ŷ − y)/σ)/∂θ` in physical
/// parameter units, for the stationarity gate in [`assemble_result`]: the
/// analytic Jacobian, chain rule through ties included, with rows scaled by
/// 1/σ, or, when the caller forced finite differences, the solver's forward
/// difference with the `Parameter.scale` factor divided out. `None` when there
/// is no free parameter.
fn compute_covariance_and_condition(
    result_problem: &mut LmProblem,
    cg: &CompiledGraph,
    x_all: &[f64],
    r_w: &[f64],
    rule: CovarianceRule<'_>,
) -> Result<CovarianceAndJacobian, CoreError> {
    let CovarianceRule {
        n_free,
        noise,
        weighted,
        held,
        magnitude,
    } = rule;
    let unweighted = matches!(noise, NoiseScale::Robust { .. });
    let end = end_jacobian(
        result_problem,
        cg,
        x_all,
        r_w,
        (n_free, weighted, unweighted),
    )?;
    let Some(end) = end else {
        return Ok((None, None, None));
    };
    let j = end.unweighted.as_ref().unwrap_or(&end.weighted.j);
    let rows = Rows {
        rows: j.nrows(),
        points: r_w.len(),
    };
    let estimate = jacobian_covariance_of(
        rows,
        j.ncols(),
        |i, c| j[(i, c)],
        held,
        magnitude,
        noise,
        end.source,
    );
    Ok((Some(estimate), end.condition_number, Some(end.weighted)))
}

/// The covariance of an `irls` fit with estimated scales ([`crate::robust_noise`]) from its unweighted
/// Jacobian; no covariance and no standard error when there is no `noise` at the end point.
fn robust_covariance(
    (j, source): (&faer::Mat<f64>, JacobianSource),
    noise: Option<&EndPointNoise>,
    held: &[bool],
    magnitude: &[f64],
) -> JacobianCovariance {
    let row = |i: usize| noise.map_or(f64::NAN, |n| n.row[i]);
    jacobian_covariance_of(
        Rows::of_points(j.nrows()),
        j.ncols(),
        |i, c| j[(i, c)] * row(i),
        held,
        magnitude,
        NoiseScale::Sources {
            spread: noise.map_or(&[], |n| &n.spread),
        },
        source,
    )
}

/// The Jacobian of the model at the end point of a solve, in physical parameter units.
struct EndJacobian {
    /// Rows divided by the σ of the solved problem.
    weighted: WeightedRows,
    /// The rows as they are, when asked for. `None` for a problem with a row plan, which no robust fit has.
    unweighted: Option<faer::Mat<f64>>,
    /// κ² of the scaled Jacobian (see [`compute_covariance_and_condition`]).
    condition_number: Option<f64>,
    source: JacobianSource,
}

/// The [`EndJacobian`] of the `n_free` free parameters, `None` when there is none. Its
/// rows are divided by σ when the fit is `weighted`, and `unweighted` asks for the plain
/// rows too. `r_w` are the residuals that belong to the divided rows.
///
/// # Errors
/// The model or its Jacobian cannot be evaluated.
fn end_jacobian(
    result_problem: &mut LmProblem,
    cg: &CompiledGraph,
    x_all: &[f64],
    r_w: &[f64],
    (n_free, weighted, unweighted): (usize, bool, bool),
) -> Result<Option<EndJacobian>, CoreError> {
    if n_free == 0 {
        return Ok(None);
    }
    if result_problem.plan.is_some() {
        debug_assert!(!unweighted, "no robust fit has a row plan");
        let as_given = vec![1.0; n_free];
        let sigma = weighted.then_some(&result_problem.sigma[..]);
        let compressed = compressed_rows(result_problem, r_w, sigma, &as_given)?;
        let j = faer::Mat::from_fn(compressed.nrows(), n_free, |i, c| compressed[(i, c)]);
        let r = compressed.col_as_slice(n_free).to_vec();
        // The condition number belongs to the unweighted Jacobian in the units of the solver.
        let plain = if weighted {
            compressed_rows(result_problem, r_w, None, &result_problem.scales)?
        } else {
            let scale = |c: usize| result_problem.scales.get(c).copied().unwrap_or(1.0);
            faer::Mat::from_fn(j.nrows(), n_free, |i, c| j[(i, c)] * scale(c))
        };
        return Ok(Some(EndJacobian {
            condition_number: condition_number_of(plain.subcols(0, n_free), r_w.len()),
            weighted: WeightedRows { j, r: Some(r) },
            unweighted: None,
            source: JacobianSource::Analytic,
        }));
    }
    if result_problem.fd_jacobian_forced() {
        // A forced finite-difference Jacobian, the switch the solver used: reuse its
        // *weighted* Jacobian (J_w = J/σ) at the solution. The FD Jacobian
        // differentiates the *scaled* working variable θ'_c = θ_c / s_c, so its
        // columns already carry the `Parameter.scale` factor `s_c` — that is the
        // matrix whose conditioning the optimiser sees, hence κ comes from it
        // directly. Covariance, however, must be in *physical* units, so the
        // scaling is divided back out of each column first (a no-op when s = 1).
        // `scales` is copied out for the per-column un-scaling below.
        let scales = result_problem.scales.clone();
        let mut jw_buf: Vec<f64> = Vec::new();
        result_problem.fd_weighted_jacobian_rowmajor(&mut jw_buf)?;
        let n_pts = jw_buf.len().checked_div(n_free).unwrap_or(0);
        // Scaled Jacobian (as produced) → κ reflects the optimiser's conditioning.
        let jw_scaled = faer::Mat::from_fn(n_pts, n_free, |i, c| jw_buf[i * n_free + c]);
        // Physical Jacobian (un-scale columns) → covariance in real parameter units.
        let jw_phys = faer::Mat::from_fn(n_pts, n_free, |i, c| {
            let s = scales[c];
            if s != 1.0 {
                jw_buf[i * n_free + c] / s
            } else {
                jw_buf[i * n_free + c]
            }
        });
        let covariance_j = unweighted.then(|| unweight_rows(&jw_phys, &result_problem.sigma));
        Ok(Some(EndJacobian {
            condition_number: faer_condition_number(jw_scaled.as_ref()),
            weighted: WeightedRows::of_points(jw_phys),
            unweighted: covariance_j,
            source: JacobianSource::FiniteDifference,
        }))
    } else {
        let scales = &result_problem.scales;
        let mut jbuf: Vec<f64> = Vec::new();
        match result_problem.tie_columns() {
            Ok(ties) => {
                let values = &result_problem.node_param_bufs;
                jacobian_tied_into(cg, values, x_all, None, &ties, &mut jbuf)?;
            }
            // No derivative at the solution, so no standard errors.
            Err(_) => jbuf.resize(result_problem.y_concat.len() * n_free, f64::NAN),
        }
        // `n_free > 0` here, so the division is exact; `checked_div` keeps clippy
        // happy about pairing the zero-guard above with a divide.
        let n_pts = jbuf.len().checked_div(n_free).unwrap_or(0);
        // Effective (scaled) Jacobian column c = s_c · ∂r/∂θ_c — the matrix the
        // optimiser actually steps on, so κ is computed from it. No-op at s = 1.
        let j_scaled = faer::Mat::from_fn(n_pts, n_free, |i, c| {
            let s = scales[c];
            if s != 1.0 {
                jbuf[i * n_free + c] * s
            } else {
                jbuf[i * n_free + c]
            }
        });
        let cond = faer_condition_number(j_scaled.as_ref());
        // Covariance from the weighted physical Jacobian ∂r/∂θ (rows divided
        // by σ when σ was given; without σ every row weight is 1); condition
        // number from the unweighted *scaled* Jacobian — different matrices.
        let j_w = if weighted {
            let sig = &result_problem.sigma;
            let entry = |i: usize, c: usize| {
                let s = sig[i];
                let w = if s > 0.0 { 1.0 / s } else { 1.0 };
                jbuf[i * n_free + c] * w
            };
            match &result_problem.whitening {
                None => faer::Mat::from_fn(n_pts, n_free, entry),
                Some(whitening) => {
                    let mut rows: Vec<f64> = (0..n_pts * n_free)
                        .map(|k| entry(k / n_free, k % n_free))
                        .collect();
                    whitening.decorrelate_rows(&mut rows, n_free);
                    faer::Mat::from_fn(n_pts, n_free, |i, c| rows[i * n_free + c])
                }
            }
        } else {
            faer::Mat::from_fn(n_pts, n_free, |i, c| jbuf[i * n_free + c])
        };
        let covariance_j =
            unweighted.then(|| faer::Mat::from_fn(n_pts, n_free, |i, c| jbuf[i * n_free + c]));
        Ok(Some(EndJacobian {
            weighted: WeightedRows::of_points(j_w),
            unweighted: covariance_j,
            condition_number: cond,
            source: JacobianSource::Analytic,
        }))
    }
}

/// [`RowPlan::compressed_rows`](crate::row_blocks::RowPlan::compressed_rows) of a solved problem that has a plan, with the residuals
/// `r`, the rows divided by `sigma` and the columns multiplied by `scales`. All `NaN` when a tie has no
/// derivative at the solution.
fn compressed_rows(
    problem: &LmProblem,
    r: &[f64],
    sigma: Option<&[f64]>,
    scales: &[f64],
) -> Result<faer::Mat<f64>, CoreError> {
    let columns = scales.len() + 1;
    let (Some(plan), Ok(ties)) = (&problem.plan, problem.tie_columns()) else {
        return Ok(faer::Mat::full(columns, columns, f64::NAN));
    };
    let at = RowsAt {
        graph: problem.compiled,
        values: &problem.node_param_bufs,
        ties: &ties,
        x: &problem.x_concat,
        sigma,
        scales,
    };
    plan.compressed_rows(at, r)
}

/// `j` with row `i` multiplied by `σ_i` (a row with `σ ≤ 0` or no σ
/// unchanged): the unweighted Jacobian of the weighted one, whose rows were
/// divided by the same σ.
fn unweight_rows(j: &faer::Mat<f64>, sigma: &[f64]) -> faer::Mat<f64> {
    faer::Mat::from_fn(j.nrows(), j.ncols(), |i, c| match sigma.get(i) {
        Some(&s) if s > 0.0 => j[(i, c)] * s,
        _ => j[(i, c)],
    })
}

/// Assemble the per-parameter result map: final value + standard error.
///
/// `stderr` holds the standard error per free parameter in `free_keys`
/// order (from [`jacobian_covariance_of`]); fixed parameters get `None`. A free
/// parameter on a bound (`at_bound[idx]`, in `free_keys` order) gets `None`
/// with the reason `at_bound` and the flag.
fn build_parameter_results(
    graph: &FitGraphSpec,
    final_flat: &HashMap<String, f64>,
    free_keys: &[String],
    stderr: &[Option<f64>],
    at_bound: &[Option<BoundSide>],
) -> BTreeMap<String, ParameterResultSpec> {
    let mut parameters: BTreeMap<String, ParameterResultSpec> = BTreeMap::new();
    for (id, own) in graph.parameter_sets() {
        for (pname, pspec) in own {
            let key = format!("{id}.{pname}");
            let final_value = *final_flat.get(&key).unwrap_or(&pspec.value);

            let free_idx = if pspec.vary {
                free_keys.iter().position(|k| k == &key)
            } else {
                None
            };
            let side = free_idx.and_then(|idx| at_bound.get(idx).copied().flatten());
            // Withheld for a parameter on a bound.
            let stderr = if pspec.vary && side.is_none() {
                free_idx.and_then(|idx| stderr.get(idx).copied().flatten())
            } else {
                None
            };

            parameters.insert(
                key.clone(),
                ParameterResultSpec {
                    name: key,
                    value: final_value,
                    min: Some(pspec.min),
                    max: Some(pspec.max),
                    vary: pspec.vary,
                    expr: pspec.expr.clone(),
                    scale: pspec.scale,
                    stderr,
                    at_bound: side,
                    stderr_reason: side.map(|_| ParameterStderrReason::AtBound),
                    stderr_method: None,
                },
            );
        }
    }
    parameters
}

/// Detect a degenerate "runaway" fit: an originally-unbounded free parameter
/// whose converged value escaped a generous multiple of the data-aware domain
/// that the global search uses to seed candidates (see
/// [`crate::global::fallback_bounds`]). Returns a stable `message` string when a
/// runaway is found, else `None`.
///
/// Only parameters the user left unbounded on the relevant side are checked, and
/// the envelope is one full fallback-width beyond each side, so a legitimate
/// edge peak is never flagged — only egregious divergence (a centre far off the
/// x-domain, an amplitude orders of magnitude past the data scale).
fn detect_off_domain(
    free: &[FreeParameter<'_>],
    final_flat: &HashMap<String, f64>,
    x_all: &[f64],
    y_all: &[f64],
) -> Option<String> {
    let (x_min, x_max) = x_all
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
    if !x_min.is_finite() || !x_max.is_finite() {
        return None;
    }
    let x_span = if x_max > x_min { x_max - x_min } else { 10.0 };
    let y_max_abs = y_all
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(0.0_f64, |m, v| m.max(v.abs()));

    for &FreeParameter {
        key,
        name: param_name,
        spec: pspec,
        ..
    } in free
    {
        // Only parameters with a data-derived plausible range have a meaningful
        // "off-domain" notion: centre/position (x-range), amplitude/height
        // (y-scale), and width (x-span). Model-specific shape parameters (e.g.
        // Fano `q` asymmetry, pseudo-Voigt `fraction`) can legitimately range far
        // without being degenerate — `fallback_bounds` gives them only a generic
        // window around the initial guess, so guarding them yields false positives.
        let lname = param_name.to_ascii_lowercase();
        let data_domain_param = lname.contains("center")
            || lname.contains("position")
            || lname.contains("amplitude")
            || lname.contains("height")
            || lname.contains("sigma")
            || lname.contains("gamma")
            || lname.contains("width");
        if !data_domain_param {
            continue;
        }
        let min_unbounded = !pspec.min.is_finite();
        let max_unbounded = !pspec.max.is_finite();
        if !min_unbounded && !max_unbounded {
            continue; // user constrained this parameter on both sides — respect it.
        }
        let Some(&val) = final_flat.get(key) else {
            continue;
        };
        // Derive the plausible envelope from the data and the *initial* guess,
        // never the converged value — `fallback_bounds` scales amplitude/width
        // windows by its `value` argument, so feeding the runaway value would
        // inflate its own envelope and escape detection.
        let (lo, hi) = crate::global::fallback_bounds(
            param_name,
            pspec.value,
            x_min,
            x_max,
            x_span,
            y_max_abs,
        );
        let width = (hi - lo).abs().max(1e-12);
        let sane_lo = lo - width;
        let sane_hi = hi + width;
        if (min_unbounded && val < sane_lo) || (max_unbounded && val > sane_hi) {
            return Some(format!(
                "diverged_off_domain ({key}={val:.3e} escaped data domain \
                 [{sane_lo:.3e}, {sane_hi:.3e}])"
            ));
        }
    }
    None
}

/// Apply the post-fit success guards shared by every solver result path: downgrade
/// to `success=false` when (a) an originally-unbounded free parameter escaped the
/// data domain (off-domain runaway, [`detect_off_domain`]), or (b) the fit is a
/// degenerate peak-collapse: a free `amplitude`/`height` parameter fell below 1% of the data scale
/// AND R² says that the model explains nothing. That is an R² below −[`GN_STATIONARY_TOL`] for a
/// convex problem, whose stationary point is the best fit, and one of at most
/// +[`GN_STATIONARY_TOL`] for any other. A peak of full height that is flat at every sample is judged on
/// the final result, by [`crate::lost_peak`]. Returns the
/// possibly-downgraded `(success, message)`. Called by [`assemble_result`] (the
/// LM-family / dogleg / newton-cg path, and IRLS/global via `lm_fit`) and by the
/// VarPro dispatch arm, which builds its own result outside `assemble_result`.
/// [`assemble_result`] passes `success=true` for every end point that the
/// solver's convergence test or the stationarity gate accepted, and keeps the
/// gate's verdict as the reported success; an end point the gate refuses
/// therefore carries the guard's reason as its message when a guard fires.
pub(crate) fn apply_postfit_guards(
    free: &[FreeParameter<'_>],
    final_flat: &HashMap<String, f64>,
    x_all: &[f64],
    y_all: &[f64],
    r_squared: f64,
    mut success: bool,
    mut message: String,
) -> (bool, String) {
    // r²-quality escape: a fit that demonstrably reconstructs the data (r² ≥
    // OFF_DOMAIN_R2_FLOOR) cannot be in a degenerate basin, even if one
    // unbounded parameter looks "large" in the data-scale sense.
    //
    // The off-domain check exists to catch fits that escaped to a degenerate
    // region — those by definition have *poor* r². The amplitude check in
    // particular gives false positives for two distinct reasons, depending on
    // the model: (1) exp_gaussian's `amplitude` is genuinely the total
    // integrated area under the curve, not a peak height — the EMG kernel's
    // own normalisation identity ((γ/2)·exp(...)·erfc(...) integrates to 1
    // over all x for γ>0) makes this literal, so a well-fit EMG can carry an
    // amplitude orders of magnitude above y_max_abs with no degeneracy at
    // all. (2) skewed_gaussian / doniach_sunjic / true_voigt keep
    // `amplitude` as a genuine peak-value/height-scale parameter, matching
    // this project's general convention (docs/reference/models/index.md) — true_voigt is in fact
    // explicitly normalised so `eval(center) == amplitude` exactly — but a
    // narrow or heavily-skewed lineshape can still carry a large nominal
    // amplitude that the curve never actually attains at the sampled data
    // points, so the same r²-quality escape is still warranted for these
    // three without `amplitude` itself meaning "area" for any of them.
    // Anti-regression: CX-017 (3× exp_gaussian, difficulty 0.61) — spectrafit
    // reached r² = 0.96236 (identical to lmfit) but was downgraded because
    // p1.amplitude = 2.55e3 was outside [-3.9, 7.8]. The fit was good.
    const OFF_DOMAIN_R2_FLOOR: f64 = 0.5;
    if success && r_squared < OFF_DOMAIN_R2_FLOOR {
        if let Some(reason) = detect_off_domain(free, final_flat, x_all, y_all) {
            success = false;
            message = reason;
        }
    }
    // No r² rule converts a soft stop to success here. A
    // `no_improvement_possible` stop reaches this guard as success only through
    // the stationarity gate in `assemble_result` (a Gauss-Newton stationary end
    // point); `max_iterations` never does; r² never decides it. An
    // earlier rule upgraded a soft stop with r² ≥ 0.9 to success (it appended
    // the r² value to the message); r² measures explained variance, not
    // first-order optimality: runs upgraded like that ended at points that
    // were not stationary. Convergence-test convention: Moré (1978),
    // "The Levenberg-Marquardt algorithm: implementation and theory", and
    // MINPACK lmder, where only the ftol/xtol/gtol tests report convergence.

    // R² of a fit whose peaks have collapsed is 0 up to rounding, for data around 0 and beside a
    // free constant, whether the data hold a peak or not. Where the model is linear in
    // everything that moves and the weights are given, a stationary point is the best fit, so
    // a height of 0 is right, and R² may lie below 0 by the accuracy to which the end point is
    // stationary. For `irls` the weights are those of the last pass. In any other fit the curve of a
    // peak without height does not react to its position and width. The end point is then
    // stationary for all of them and says nothing about a peak elsewhere, so an R² that is 0 to the
    // same accuracy is no success, on either side of 0.
    if success && !free.is_empty() && r_squared <= GN_STATIONARY_TOL {
        let y_max_abs = y_all
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        let collapsed = y_max_abs > 0.0
            && free.iter().any(|p| {
                let name = p.name.to_ascii_lowercase();
                (name == "amplitude" || name == "height")
                    && (r_squared < -GN_STATIONARY_TOL || !p.convex)
                    && final_flat
                        .get(p.key)
                        .is_some_and(|&v| v.abs() / y_max_abs < COLLAPSED_REL)
            });
        if collapsed {
            success = false;
            let sign = if r_squared < 0.0 { " < 0" } else { "" };
            message =
                format!("degenerate_fit (r2={r_squared:.3e}{sign}, peak amplitude collapsed)");
        }
    }
    (success, message)
}

/// A height, or the curve of a peak, below this part of the largest `|y|` counts as collapsed.
pub(crate) const COLLAPSED_REL: f64 = 1e-2;

/// R² as [`apply_postfit_guards`] reads it: 1 for a curve that agrees with the data to rounding, else
/// `r_squared`. For data that are constant R² compares two sums of rounding errors and can have any
/// value, while a residual of 0 is the best there is, for any model. The limit is 64 ε of the size of the
/// data, root mean square; solvers stop at up to 30 ε on constant data. [`ZERO_RESIDUAL_REL`] is not strict enough here: it would hide a peak on
/// a background 10⁸ times as high.
pub(crate) fn guard_r_squared(rss: f64, r_squared: f64, y: &[f64]) -> f64 {
    let limit = (64.0 * f64::EPSILON).powi(2);
    let energy: f64 = y.iter().filter(|v| v.is_finite()).map(|v| v * v).sum();
    if rss <= limit * energy {
        1.0
    } else {
        r_squared
    }
}

/// The range of `x` and the largest `|y|` of the points a fit used: all that the
/// guards of [`apply_postfit_guards`] read from the data.
pub(crate) struct DataExtent {
    /// Smallest and largest finite `x`, over every axis.
    x: [f64; 2],
    /// Largest finite `|y|`.
    y_max_abs: f64,
}

impl DataExtent {
    /// The extent of `datasets`, which hold the used points only.
    pub(crate) fn of(datasets: &[MeasurementSpec]) -> Self {
        let finite = |v: &f64| v.is_finite();
        let (lo, hi) = datasets
            .iter()
            .flat_map(|ds| ds.x.iter().flatten())
            .copied()
            .filter(finite)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
        let y_max_abs = datasets
            .iter()
            .flat_map(|ds| ds.y.iter().copied())
            .filter(finite)
            .fold(0.0_f64, |m, v| m.max(v.abs()));
        Self {
            x: [lo, hi],
            y_max_abs,
        }
    }
}

/// Whether `result` is a budget stop whose end point passes every check made when
/// a result is assembled (the caller adds the resolution check): stationary, every statistic finite, and refused by
/// neither guard of [`apply_postfit_guards`]. A budget stop skips the guards
/// when its result is assembled, so they run here. `success` stays false.
pub(crate) fn is_sound_budget_stop(
    graph: &FitGraphSpec,
    extent: &DataExtent,
    result: &FitResultSpec,
) -> bool {
    let stationary = result.stationarity.as_ref().is_some_and(|s| s.stationary);
    if result.termination != Some(TerminationKind::BudgetExhausted) || !stationary {
        return false;
    }
    let Ok(cg) = CompiledGraph::compile(graph) else {
        return false;
    };
    let Ok(free) = free_parameters(&cg, graph) else {
        return false;
    };
    let final_flat = result
        .parameters
        .iter()
        .map(|(k, p)| (k.clone(), p.value))
        .collect();
    let (passes, _) = apply_postfit_guards(
        &free,
        &final_flat,
        &extent.x,
        &[extent.y_max_abs],
        result.r_squared,
        true,
        String::new(),
    );
    passes && FitStatistics::of_result(result).all_finite()
}

// ---------------------------------------------------------------------------
// Stationarity gate on the success flag
// ---------------------------------------------------------------------------
//
// A stop is reported as success only when (a) the solver ended on a convergence
// test or on `no_improvement_possible` (never on `max_iterations`), and (b) the end point is first-order stationary: the
// Gauss-Newton model predicts a relative decrease of at most
// `GN_STATIONARY_TOL` over the components not held at an active bound.
//
// The measure is the Gauss-Newton model decrease, the standard stationarity
// measure for nonlinear least squares (J. E. Dennis and R. B. Schnabel,
// "Numerical Methods for Unconstrained Optimization and Nonlinear Equations",
// SIAM Classics in Applied Mathematics 16, 1996, ch. 10). With the Gauss-Newton
// step δ = argmin ||J δ − r||, the predicted decrease of the RSS is ||J δ||² =
// ||P_J r||², the squared projection of the residual onto the range of J. The
// bound rule follows the projected-Newton active set of D. P. Bertsekas,
// "Projected Newton methods for optimization problems with simple
// constraints", SIAM J. Control Optim. 20(2):221-246, 1982,
// doi:10.1137/0320018: a component on a bound whose gradient points out of
// the box is held and does not count. The measure uses
// the solver's own residual and Jacobian.

/// Largest Gauss-Newton predicted decrease, relative to the RSS, at which an
/// end point counts as stationary (relative to the RSS, so it has no unit).
pub(crate) const GN_STATIONARY_TOL: f64 = 1e-6;

/// A component sits on a bound `b` when `|θ − b| ≤ ACTIVE_BOUND_REL · max(|b|, 1)`.
const ACTIVE_BOUND_REL: f64 = 1e-12;

/// Floor of the column scale `max(|θ_c|, GN_THETA_FLOOR)` of the dead-column
/// test (see [`gauss_newton_decrease`]): a column whose effect of a
/// change of its parameter by `max(|θ_c|, 1e-3)` lies below the rank cut-off
/// does not move the residuals at working precision.
const GN_THETA_FLOOR: f64 = 1e-3;

/// Zero-residual clause: an end point with weighted RSS ≤ ZERO_RESIDUAL_REL ·
/// Σ(y/σ)² counts as stationary whatever its Gauss-Newton ratio. The relative
/// measure ||P r||² / RSS is undefined at zero residual: near an exact fit
/// r ≈ J (θ − θ*), so the round-off residual left by a converged noise-free fit
/// lies almost entirely in range(J) and the ratio is ≈ 1 although nothing is
/// left to gain. ε = `f64::EPSILON` (≈ 2.2e-16) marks round-off level relative
/// to the data.
const ZERO_RESIDUAL_REL: f64 = f64::EPSILON;

/// Whether the weighted RSS `rss_w` is at round-off level relative to the
/// weighted data energy `y_w_sq = Σ(y/σ)²` (see [`ZERO_RESIDUAL_REL`]).
fn at_zero_residual(rss_w: f64, y_w_sq: f64) -> bool {
    rss_w.is_finite() && rss_w <= ZERO_RESIDUAL_REL * y_w_sq
}

/// Termination keys of a solver soft stop that the gate may turn into success:
/// the solver stopped without a convergence test firing because no step
/// reduced the cost (`no_improvement_possible`). At a stationary point that is
/// a success. A budget stop (`max_iterations`) is not in the set and never
/// yields success, even at a stationary point: the budget ended the run, not the
/// solver; `numerical_error` never does either.
const SOFT_STOP_MESSAGES: [&str; 1] = ["no_improvement_possible"];

/// Whether `message` is the termination key of a soft stop the gate accepts.
fn is_soft_stop(message: &str) -> bool {
    SOFT_STOP_MESSAGES.contains(&message)
}

/// Whether `theta` sits on the finite bound `bound` (1e-12 relative rule).
fn bound_active(theta: f64, bound: f64) -> bool {
    bound.is_finite() && (theta - bound).abs() <= ACTIVE_BOUND_REL * bound.abs().max(1.0)
}

/// Whether `theta` lies outside `[lo, hi]` by more than the [`bound_active`]
/// tolerance of the bound it crosses, or is NaN. An infinite bound is never
/// crossed by a finite value.
fn outside_bounds(theta: f64, (lo, hi): (f64, f64)) -> bool {
    let below = lo.is_finite() && theta < lo && !bound_active(theta, lo);
    let above = hi.is_finite() && theta > hi && !bound_active(theta, hi);
    theta.is_nan() || below || above
}

/// Whether any component of `theta` lies outside its box (see
/// [`outside_bounds`]); `theta` and `bounds` are in the same order. A
/// length mismatch counts as infeasible.
fn infeasible(theta: &[f64], bounds: &[(f64, f64)]) -> bool {
    theta.len() != bounds.len()
        || theta
            .iter()
            .zip(bounds)
            .any(|(&t, &b)| outside_bounds(t, b))
}

/// The gate's measure and zero-residual clause of an end point, with the
/// feasibility rule applied: a point outside the parameter box is never
/// stationary. There the measure is reported as not computable
/// (`f64::INFINITY`, recorded as `None`) and the zero-residual clause does not
/// apply (`false`), so the record keeps `stationary = measure ≤ tol or
/// zero_residual`. A feasible point passes `gn_decrease` and `zero_residual`
/// through unchanged.
fn feasibility_rule(is_infeasible: bool, gn_decrease: f64, zero_residual: bool) -> (f64, bool) {
    if is_infeasible {
        (f64::INFINITY, false)
    } else {
        (gn_decrease, zero_residual)
    }
}

/// Gauss-Newton predicted decrease relative to the RSS, `||P r||² / ||r||²`,
/// over the columns of `j` not held at an active bound.
///
/// `j` is `∂r/∂θ` (`m × n`, physical parameter units) for the residual `r`
/// the solver minimises (`(ŷ − y)/σ`); `theta` and `bounds` are the final
/// physical values and `(min, max)` per column. The gradient of the RSS is
/// `g = 2 Jᵀ r` (`−2 Jᵀ (y − ŷ)` for σ = 1); a column at its lower bound with
/// `g_c > 0`, or at its upper bound with `g_c < 0`, is held.
///
/// The projection is the full one: every direction of decrease the columns
/// span counts, a near-null (undetermined) direction included, since a step
/// along it still lowers the cost. Two numerical rules decide what "span"
/// means, both with `rcond = ε · max(m, n)` (the
/// `numpy.linalg.lstsq(rcond=None)` cut-off):
///
/// - Dead columns: a column whose norm, scaled by `max(|θ_c|, 1e-3)`, is at
///   most `rcond` times the largest such norm is dropped. Changing its
///   parameter by its own size moves the residuals by less than the rounding
///   of the largest effect, so it spans no direction at working precision.
/// - Rank: the remaining columns are scaled to unit norm (the equilibration
///   of A. van der Sluis, "Condition numbers and equilibration of matrices",
///   Numer. Math. 14, 14–23, 1969, doi:10.1007/BF02165096, within a factor
///   `√n` of the best column scaling) and the projection is taken from a thin
///   SVD, keeping singular values above `rcond · σ_max`.
///
/// The projection does not depend on the column scaling; only the rank
/// decision does. Scaling by `|θ_c|` instead let one large parameter set
/// `σ_max`: at the EELS end point of the `global` fit with two opposite
/// arctangent steps of amplitude ±2.2e7, the ridge direction (both amplitudes
/// apart) had `σ/σ_max = 1.50e-13`, just under the cut-off `1.56e-13`, so the
/// measure dropped a predicted decrease of 9.1e-4 of the RSS and reported
/// 1.0e-10. Equilibrated, that direction has `σ/σ_max ≈ 6e-12` and is kept.
///
/// Returns 0.0 for RSS = 0 and when no column is left; `f64::INFINITY`
/// (not stationary) for a non-finite RSS or J, a shape mismatch, or a failed
/// SVD.
fn gauss_newton_decrease(
    j: faer::MatRef<'_, f64>,
    r: &[f64],
    theta: &[f64],
    bounds: &[(f64, f64)],
) -> f64 {
    decrease_over(j, r, theta, bounds, j.nrows())
}

/// [`gauss_newton_decrease`] for the `points` points whose Jacobian and residuals `j` and `r` stand for:
/// themselves, or what an orthogonal factorisation left of them.
fn decrease_over(
    j: faer::MatRef<'_, f64>,
    r: &[f64],
    theta: &[f64],
    bounds: &[(f64, f64)],
    points: usize,
) -> f64 {
    let rss: f64 = r.iter().map(|v| v * v).sum();
    if !rss.is_finite() {
        return f64::INFINITY;
    }
    if rss == 0.0 {
        return 0.0;
    }
    let (m, n) = (j.nrows(), j.ncols());
    if m != r.len() || theta.len() != n || bounds.len() != n {
        return f64::INFINITY;
    }
    // Columns not held at an active bound (Bertsekas 1982).
    let free: Vec<usize> = (0..n)
        .filter(|&c| {
            let g = 2.0 * (0..m).map(|i| j[(i, c)] * r[i]).sum::<f64>();
            let (lo, hi) = bounds[c];
            let held =
                (bound_active(theta[c], lo) && g > 0.0) || (bound_active(theta[c], hi) && g < 0.0);
            !held
        })
        .collect();
    if free.is_empty() {
        return 0.0;
    }
    if free.iter().any(|&c| (0..m).any(|i| !j[(i, c)].is_finite())) {
        return f64::INFINITY;
    }
    let rcond = f64::EPSILON * points.max(free.len()) as f64;
    let norms: Vec<f64> = free.iter().map(|&c| j.col(c).norm_l2()).collect();
    let Some(live) = live_columns(&free, &norms, theta, rcond) else {
        return f64::INFINITY;
    };
    if live.is_empty() {
        return 0.0;
    }
    let js = faer::Mat::from_fn(m, live.len(), |i, k| {
        let (c, norm) = live[k];
        j[(i, c)] / norm
    });
    let Ok(svd) = js.thin_svd() else {
        return f64::INFINITY;
    };
    let s = svd.S().column_vector();
    let u = svd.U();
    let s_max = (0..s.nrows()).map(|k| s[k]).fold(0.0_f64, f64::max);
    let cutoff = rcond * s_max;
    let projected: f64 = (0..s.nrows())
        .filter(|&k| s[k] > cutoff)
        .map(|k| {
            let coef: f64 = (0..m).map(|i| u[(i, k)] * r[i]).sum();
            coef * coef
        })
        .sum();
    projected / rss
}

/// The columns of `free` that move the residuals at working precision, with
/// their Euclidean norms (`norms[k]` belongs to `free[k]`): a column is dead
/// when `norm · max(|θ_c|, 1e-3) ≤ rcond · max_k(norm_k · max(|θ_k|, 1e-3))`,
/// so every zero column is dead. `None` when an effect is not finite (a
/// norm or `norm · |θ_c|` overflowed): then no column can be judged, and the
/// caller reports the measure as not computable rather than every column as
/// dead. The norms are faer's scaled `norm_l2`, which does not overflow for
/// finite entries. See [`gauss_newton_decrease`].
fn live_columns(
    free: &[usize],
    norms: &[f64],
    theta: &[f64],
    rcond: f64,
) -> Option<Vec<(usize, f64)>> {
    let effects: Vec<f64> = (0..free.len())
        .map(|k| norms[k] * theta[free[k]].abs().max(GN_THETA_FLOOR))
        .collect();
    if effects.iter().any(|e| !e.is_finite()) {
        return None;
    }
    let largest = effects.iter().copied().fold(0.0_f64, f64::max);
    Some(
        (0..free.len())
            .filter(|&k| effects[k] > rcond * largest)
            .map(|k| (free[k], norms[k]))
            .collect(),
    )
}

/// The stationarity record of an end point: the gate's measure and its
/// verdict, without the stop-reason half of [`stationarity_gate`]. A
/// non-finite measure (not computable, see [`gauss_newton_decrease`]) is
/// reported as `None` and is not stationary.
fn stationarity_record(gn_decrease: f64, zero_residual: bool) -> StationaritySpec {
    StationaritySpec {
        gn_decrease_rel: gn_decrease.is_finite().then_some(gn_decrease),
        tolerance: GN_STATIONARY_TOL,
        zero_residual,
        stationary: is_stationary(gn_decrease, zero_residual),
    }
}

/// Whether an end point is stationary: `gn_decrease ≤ GN_STATIONARY_TOL`
/// (NaN is not) or the residual is at round-off level.
fn is_stationary(gn_decrease: f64, zero_residual: bool) -> bool {
    gn_decrease <= GN_STATIONARY_TOL || zero_residual
}

/// The success decision under the gate: a convergence test fired
/// (`solver_success`) or the solver stopped on `no_improvement_possible`, and
/// the end point is stationary: `gn_decrease ≤ GN_STATIONARY_TOL` (NaN is not
/// stationary) or the residual is at round-off level (`zero_residual`, see
/// [`ZERO_RESIDUAL_REL`]).
fn stationarity_gate(
    solver_success: bool,
    message: &str,
    gn_decrease: f64,
    zero_residual: bool,
) -> bool {
    (solver_success || is_soft_stop(message)) && is_stationary(gn_decrease, zero_residual)
}

/// The end point of a solved weighted problem, with what the stationarity gate
/// measures it by: `assemble_result` builds it and gates on
/// [`measure`](Self::measure).
///
/// Every row of `rows_w`, `r_w` and `y_w` carries the factor `1/σ_i` of the
/// weighted problem (1 for `σ_i ≤ 0`). Another weighting of the same point
/// therefore only rescales the rows, which is what [`reweighted`](Self::reweighted)
/// does: the Jacobian is the one of the solve, chain rule through ties included,
/// and nothing is evaluated again.
pub(crate) struct EndPoint {
    /// Weighted Jacobian of the residuals; `None` without a free parameter.
    rows_w: Option<WeightedRows>,
    /// Weighted residuals `(ŷ − y)/σ`.
    r_w: Vec<f64>,
    /// Weighted data `y/σ`, the scale of the zero-residual clause.
    y_w: Vec<f64>,
    /// Final physical values of the free parameters.
    theta: Vec<f64>,
    /// `(min, max)` of the request per free parameter.
    bounds: Vec<(f64, f64)>,
}

impl EndPoint {
    /// The Gauss-Newton measure and the zero-residual clause of this point,
    /// with the feasibility rule applied (a point outside the box is never
    /// stationary, whatever solver produced it). Without a free parameter there
    /// is no direction to decrease along and the measure is 0.
    fn measure(&self) -> (f64, bool) {
        let rss_w: f64 = self.r_w.iter().map(|v| v * v).sum();
        let y_w_sq: f64 = self.y_w.iter().map(|v| v * v).sum();
        let gn_decrease = self.rows_w.as_ref().map_or(0.0, |rows| {
            let r = rows.r.as_deref().unwrap_or(&self.r_w);
            let points = self.r_w.len();
            decrease_over(rows.j.as_ref(), r, &self.theta, &self.bounds, points)
        });
        feasibility_rule(
            infeasible(&self.theta, &self.bounds),
            gn_decrease,
            at_zero_residual(rss_w, y_w_sq),
        )
    }

    /// The stationarity record of a measure of this point, `None` without a
    /// free parameter.
    fn record(&self, gn_decrease: f64, zero_residual: bool) -> Option<StationaritySpec> {
        self.rows_w
            .as_ref()
            .map(|_| stationarity_record(gn_decrease, zero_residual))
    }

    /// This point under another weighting: row `i` of the weighted Jacobian,
    /// residual and data multiplied by `row_factor[i]`, the ratio of the new to
    /// the old `1/σ_i`. One factor per data point is required, and one row: `irls`, which asks, holds its
    /// Jacobian.
    pub(crate) fn reweighted(mut self, row_factor: &[f64]) -> Self {
        debug_assert_eq!(row_factor.len(), self.r_w.len());
        if let Some(WeightedRows { j, r }) = &mut self.rows_w {
            debug_assert!(r.is_none());
            *j = faer::Mat::from_fn(j.nrows(), j.ncols(), |i, c| j[(i, c)] * row_factor[i]);
        }
        for ((r, y), f) in self.r_w.iter_mut().zip(&mut self.y_w).zip(row_factor) {
            *r *= f;
            *y *= f;
        }
        self
    }

    /// The weighted Jacobian, `None` without a free parameter. One row for each point unless the fit has a
    /// `jacobian_mode`.
    pub(crate) fn weighted_jacobian(&self) -> Option<&faer::Mat<f64>> {
        self.rows_w.as_ref().map(|rows| &rows.j)
    }

    /// The gate's record of this point, as [`assemble_result`] reports it.
    pub(crate) fn stationarity(&self) -> Option<StationaritySpec> {
        let (gn_decrease, zero_residual) = self.measure();
        self.record(gn_decrease, zero_residual)
    }
}

/// Stationarity gate and record for a result assembled outside
/// [`assemble_result`] (the variable-projection path), measured exactly as
/// there: the weighted residual `(ŷ − y)/σ` at the reported best fit, the
/// analytic Jacobian of `cg` at the reported parameters with rows scaled by
/// `1/σ` (columns in `cg.free_keys` order), the reported parameter bounds in
/// the same order, and the same σ rule (`1/σ` for σ > 0, else 1).
///
/// Returns the gated success (see [`stationarity_gate`], from
/// `result.success` and `result.message`) and the record, `None` when
/// nothing is free (no direction to decrease along, as in
/// [`assemble_result`]). A Jacobian that cannot be evaluated gives a
/// non-finite measure, which is not stationary.
///
/// With a penalty `ridge·Σ c²` over the free parameters `penalised` the end point is measured as the minimum of the
/// penalised sum: each of them adds the residual `√ridge·c`.
pub(crate) fn gate_assembled_result(
    cg: &CompiledGraph,
    result: &FitResultSpec,
    x_all: &[f64],
    y_all: &[f64],
    sigma: &[f64],
    (ridge, penalised): (Option<f64>, &HashSet<String>),
) -> (bool, Option<StationaritySpec>) {
    let (solver_success, message) = (result.success, result.message.as_str());
    let parameters = &result.parameters;
    let final_flat: HashMap<String, f64> = parameters
        .iter()
        .map(|(k, p)| (k.clone(), p.value))
        .collect();
    let weight = |s: f64| if s > 0.0 { 1.0 / s } else { 1.0 };
    let mut r_w: Vec<f64> = result
        .best_fit
        .iter()
        .zip(y_all.iter())
        .zip(sigma.iter())
        .map(|((pred, obs), &s)| (pred - obs) * weight(s))
        .collect();
    let root = ridge.map_or(0.0, f64::sqrt);
    let penalties: Vec<usize> = (0..cg.free_keys.len())
        .filter(|&c| ridge.is_some() && penalised.contains(&cg.free_keys[c]))
        .collect();
    let value = |c: &usize| {
        final_flat
            .get(&cg.free_keys[*c])
            .copied()
            .unwrap_or(f64::NAN)
    };
    let n_points = r_w.len();
    r_w.extend(penalties.iter().map(|c| root * value(c)));
    let rss_w: f64 = r_w.iter().map(|v| v * v).sum();
    let y_w_sq: f64 = y_all
        .iter()
        .zip(sigma.iter())
        .map(|(obs, &s)| (obs * weight(s)).powi(2))
        .sum();
    let zero_residual = at_zero_residual(rss_w, y_w_sq);
    if cg.free_keys.is_empty() {
        let gated = stationarity_gate(solver_success, message, 0.0, zero_residual);
        return (gated, None);
    }
    let theta: Vec<f64> = cg
        .free_keys
        .iter()
        .map(|k| final_flat.get(k).copied().unwrap_or(f64::NAN))
        .collect();
    let bounds: Vec<(f64, f64)> = cg
        .free_keys
        .iter()
        .map(|k| {
            let p = parameters.get(k);
            (
                p.and_then(|p| p.min).unwrap_or(f64::NEG_INFINITY),
                p.and_then(|p| p.max).unwrap_or(f64::INFINITY),
            )
        })
        .collect();
    let gn_decrease = match spectrafit_graph::jacobian_with_ties(cg, &final_flat, x_all) {
        Ok(j) if j.nrows() == n_points && j.ncols() == cg.free_keys.len() => {
            let j_w =
                faer::Mat::from_fn(r_w.len(), j.ncols(), |i, c| match i.checked_sub(n_points) {
                    None => j[(i, c)] * weight(sigma[i]),
                    Some(k) if penalties[k] == c => root,
                    Some(_) => 0.0,
                });
            gauss_newton_decrease(j_w.as_ref(), &r_w, &theta, &bounds)
        }
        _ => f64::INFINITY,
    };
    let (gn_decrease, zero_residual) =
        feasibility_rule(infeasible(&theta, &bounds), gn_decrease, zero_residual);
    let gated = stationarity_gate(solver_success, message, gn_decrease, zero_residual);
    (gated, Some(stationarity_record(gn_decrease, zero_residual)))
}

// ---------------------------------------------------------------------------
// Condition number
// ---------------------------------------------------------------------------

/// Condition number `κ(JᵀJ) = κ(J)²` from the singular values of the triangular factor
/// of `J`. `JᵀJ` is not formed: its smallest singular value would be lost in the rounding
/// of the largest one from `κ(J)` of about 1e8 on, while here the relative error is
/// about `κ(J)·ε`.
///
/// `None` when `J` is empty, zero or not finite, or when it is rank-deficient: fewer rows
/// than columns, or `σ_min ≤ rows·ε·σ_max`, where the smallest singular value cannot be
/// told from zero. That cut is on `J` as given, in the units of its columns; the rank of
/// the result ([`JacobianCovariance::rank`]) does not depend on them.
fn faer_condition_number(j: faer::MatRef<'_, f64>) -> Option<f64> {
    condition_number_of(j, j.nrows())
}

/// [`faer_condition_number`] of the Jacobian of `points` points of which `j` is the triangular factor, or all of it.
fn condition_number_of(j: faer::MatRef<'_, f64>, points: usize) -> Option<f64> {
    let (rows, cols) = (j.nrows(), j.ncols());
    if cols == 0 || points < cols || rows < cols {
        return None;
    }
    // A common factor does not change the ratio, and keeps the squares in range.
    let scale = largest_entry(j)?;
    let a = faer::Mat::from_fn(rows, cols, |i, c| j[(i, c)] / scale);
    let s = a.qr().thin_R().singular_values().ok()?;
    let max = s.iter().fold(0.0_f64, |m, &v| m.max(v));
    let min = s.iter().fold(f64::INFINITY, |m, &v| m.min(v));
    if min.is_nan() || min <= points as f64 * f64::EPSILON * max {
        return None;
    }
    let kappa = (max / min).max(1.0);
    Some(kappa * kappa)
}

/// The largest absolute entry of `j`, `None` when it is zero or an entry is not finite.
fn largest_entry(j: faer::MatRef<'_, f64>) -> Option<f64> {
    let mut largest = 0.0_f64;
    for c in 0..j.ncols() {
        for i in 0..j.nrows() {
            if !j[(i, c)].is_finite() {
                return None;
            }
            largest = largest.max(j[(i, c)].abs());
        }
    }
    (largest > 0.0).then_some(largest)
}

#[cfg(test)]
mod tests {
    use super::faer_condition_number;

    #[test]
    fn condition_number_helper_identity_is_one() {
        // J = I_3 ⇒ JᵀJ = I_3 ⇒ all singular values 1 ⇒ κ = 1.
        let j = faer::Mat::<f64>::identity(3, 3);
        let cond = faer_condition_number(j.as_ref()).expect("identity is well-conditioned");
        assert!((cond - 1.0).abs() < 1e-9, "κ(I) should be 1.0, got {cond}");
    }

    /// The message names a rank below the number of free parameters, except after a
    /// numerical error, and only then.
    #[test]
    fn the_rank_is_named_unless_the_fit_ended_on_a_numerical_error() {
        use spectrafit_types::TerminationKind;
        let x: Vec<f64> = (0..21).map(|i| 0.3 * f64::from(i) - 3.0).collect();
        let data = spectrafit_types::MeasurementSpec {
            schema_version: None,
            y: x.iter().map(|x| 1.0 / (1.0 + x * x)).collect(),
            x: vec![x],
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        // Nine parameters, five of them tied.
        let graph = crate::allocation_tests::five_ties();
        let mut result = crate::fit(&graph, vec![data], &Default::default()).expect("fit");

        let note = "; rank_deficient (numerical rank 3 of 4 free parameters)";
        for (termination, rank, want) in [
            (TerminationKind::ConvergedFtol, 3, note),
            (TerminationKind::BudgetExhausted, 3, note),
            (TerminationKind::ConvergedFtol, 4, ""),
            (TerminationKind::NumericalError, 3, ""),
        ] {
            result.message = "key".into();
            result.termination = Some(termination);
            result.numerical_rank = Some(rank);
            super::name_rank_deficiency(&mut result);
            assert_eq!(
                result.message,
                format!("key{want}"),
                "{termination:?}, {rank}"
            );
        }
    }

    #[test]
    fn condition_number_helper_empty_is_none() {
        let j = faer::Mat::<f64>::zeros(0, 0);
        assert!(faer_condition_number(j.as_ref()).is_none());
    }

    /// `J = [[1, 1], [0, d], [0, 0]]` in units of `unit`, whose singular values have
    /// `s₁·s₂ = d` and `s₁² + s₂² = 2 + d²`.
    fn nearly_collinear(d: f64, unit: f64) -> faer::Mat<f64> {
        let rows = [[1.0, 1.0], [0.0, d], [0.0, 0.0]];
        faer::Mat::from_fn(3, 2, |i, c| rows[i][c] * unit)
    }

    /// The closed form up to `κ(J) = 2e12`; the product `JᵀJ` has no digit of it from
    /// 1e8 on. The unit of the data has no part in it, however large or small.
    #[test]
    fn condition_number_equals_its_closed_form() {
        for (k, unit) in (0..=40).flat_map(|k| [(k, 1.0), (k, 1e-200), (k, 1e200)]) {
            let d = 2.0_f64.powi(-k);
            let t = 2.0 + d * d;
            let s1_squared = 0.5 * (t + (t * t - 4.0 * d * d).sqrt());
            let kappa = s1_squared / d;
            let got = faer_condition_number(nearly_collinear(d, unit).as_ref()).expect("rank 2");
            let error = (got.sqrt() / kappa - 1.0).abs();
            assert!(
                error <= 10.0 * kappa * f64::EPSILON,
                "2^-{k}, {unit:e}: {error:.1e}"
            );
        }
    }

    /// No condition number where the smallest singular value is rounding, for fewer rows
    /// than columns, without a column, for a zero matrix and for one that is not finite.
    #[test]
    fn condition_number_is_none_without_full_rank() {
        for d in [0.0, 2.0_f64.powi(-51)] {
            assert_eq!(
                faer_condition_number(nearly_collinear(d, 1.0).as_ref()),
                None
            );
        }
        let wide = faer::Mat::<f64>::identity(2, 3);
        assert_eq!(faer_condition_number(wide.as_ref()), None);
        let zeros = faer::Mat::<f64>::zeros(3, 2);
        assert_eq!(faer_condition_number(zeros.as_ref()), None);
        for bad in [f64::NAN, f64::INFINITY] {
            assert_eq!(
                faer_condition_number(nearly_collinear(bad, 1.0).as_ref()),
                None
            );
        }
    }

    /// What a factorisation left of many points is judged by their number and not by that of its rows: a singular
    /// value of 2e-14 of the largest counts for three points and is rounding for a million.
    #[test]
    fn the_limits_on_compressed_rows_count_the_points() {
        let j = nearly_collinear(2.0_f64.powi(-45), 1.0);
        assert!(super::condition_number_of(j.as_ref(), 3).is_some());
        assert_eq!(super::condition_number_of(j.as_ref(), 1_000_000), None);
        // The residuals lie along the direction that belongs to that singular value.
        let open = [(f64::NEG_INFINITY, f64::INFINITY); 2];
        let decrease =
            |points| super::decrease_over(j.as_ref(), &[0.0, 1.0, 0.0], &[1.0, 1.0], &open, points);
        assert!(decrease(3) > 0.9, "{}", decrease(3));
        assert!(decrease(1_000_000) < 1e-9, "{}", decrease(1_000_000));
    }

    #[test]
    fn off_domain_guard_flags_runaway_but_not_well_posed_fits() {
        use super::detect_off_domain;
        use spectrafit_types::{FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec};
        use std::collections::HashMap;

        let mk = |value, min, max| ParameterSpec {
            value,
            min,
            max,
            vary: true,
            expr: None,
            scale: None,
        };
        let mut params = HashMap::new();
        params.insert("amplitude".into(), mk(1.0, 0.0, f64::INFINITY)); // max unbounded
        params.insert("center".into(), mk(0.0, f64::NEG_INFINITY, f64::INFINITY)); // unbounded
        params.insert("sigma".into(), mk(0.5, 1e-6, f64::INFINITY));
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g1".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let free_keys = vec![
            "g1.amplitude".to_string(),
            "g1.center".to_string(),
            "g1.sigma".to_string(),
        ];
        let x_all: Vec<f64> = (0..50).map(|i| -2.0 + 4.0 * i as f64 / 49.0).collect();
        let y_all: Vec<f64> = x_all
            .iter()
            .map(|&x| 8.0 * (-(x * x) / (2.0 * 0.5 * 0.5)).exp())
            .collect();

        // Well-posed converged fit (peak in-domain, amplitude ~ data scale) → no flag.
        let mut ok = HashMap::new();
        ok.insert("g1.amplitude".to_string(), 8.0);
        ok.insert("g1.center".to_string(), 0.0);
        ok.insert("g1.sigma".to_string(), 0.5);
        assert!(
            detect_off_domain(
                &crate::free_parameters::named(&graph, &free_keys),
                &ok,
                &x_all,
                &y_all
            )
            .is_none(),
            "a well-posed fit must NOT be flagged off-domain"
        );

        // Centre far outside the observed x-domain [-2, 2] → flagged.
        let mut runaway_c = ok.clone();
        runaway_c.insert("g1.center".to_string(), -7.53);
        assert!(
            detect_off_domain(
                &crate::free_parameters::named(&graph, &free_keys),
                &runaway_c,
                &x_all,
                &y_all
            )
            .is_some(),
            "an off-domain centre must be flagged"
        );

        // Amplitude orders of magnitude past the data scale → flagged (envelope is
        // anchored to the initial guess, so the runaway cannot inflate it away).
        let mut runaway_a = ok.clone();
        runaway_a.insert("g1.amplitude".to_string(), 74840.0);
        assert!(
            detect_off_domain(
                &crate::free_parameters::named(&graph, &free_keys),
                &runaway_a,
                &x_all,
                &y_all
            )
            .is_some(),
            "a runaway amplitude must be flagged"
        );
    }

    /// CX-017 anti-regression: a high-r² fit with a "large" amplitude parameter
    /// (area-normalised models like exp_gaussian) must NOT be downgraded to
    /// `success=false` by the off-domain guard. The off-domain check applies
    /// only when r² < OFF_DOMAIN_R2_FLOOR (0.5) — a fit that demonstrably
    /// reconstructs the data cannot be in a degenerate basin.
    #[test]
    fn r2_quality_escape_lets_through_large_amplitude_on_well_fit_data() {
        use super::apply_postfit_guards;
        use super::GN_STATIONARY_TOL;
        use spectrafit_types::{FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec};
        use std::collections::HashMap;

        let mk = |value, min, max| ParameterSpec {
            value,
            min,
            max,
            vary: true,
            expr: None,
            scale: None,
        };
        let mut params = HashMap::new();
        // amplitude is unbounded above — exactly the CX-017 path that the
        // pre-fix `detect_off_domain` falsely flagged for exp_gaussian models.
        params.insert("amplitude".into(), mk(1.0, 0.0, f64::INFINITY));
        params.insert("center".into(), mk(0.0, f64::NEG_INFINITY, f64::INFINITY));
        params.insert("sigma".into(), mk(0.5, 1e-6, f64::INFINITY));
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g1".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let free_keys = vec![
            "g1.amplitude".to_string(),
            "g1.center".to_string(),
            "g1.sigma".to_string(),
        ];
        let x_all: Vec<f64> = (0..50).map(|i| -2.0 + 4.0 * i as f64 / 49.0).collect();
        let y_all: Vec<f64> = x_all
            .iter()
            .map(|&x| 8.0 * (-(x * x) / (2.0 * 0.5 * 0.5)).exp())
            .collect();
        // Pretend the converged amplitude is way past y_max_abs, exactly like
        // CX-017's p1.amplitude=2.55e3 vs data [-3.9, 7.8].
        let mut final_flat = HashMap::new();
        final_flat.insert("g1.amplitude".to_string(), 74840.0);
        final_flat.insert("g1.center".to_string(), 0.0);
        final_flat.insert("g1.sigma".to_string(), 0.5);

        // r² = 0.95 → above floor → guard SKIPS the off-domain check → success
        // stays True. This is the CX-017 fix in unit form.
        let (success_high, msg_high) = apply_postfit_guards(
            &crate::free_parameters::named(&graph, &free_keys),
            &final_flat,
            &x_all,
            &y_all,
            0.95,
            true,
            "converged".to_string(),
        );
        assert!(
            success_high,
            "high-r² fit must NOT be downgraded by off-domain (got message: {msg_high})"
        );

        // r² = 0.10 (a genuinely broken fit with the same "large amplitude")
        // → off-domain check still fires → success downgraded. The fix is
        // surgical: it relaxes the guard only when the fit is demonstrably good.
        let (success_low, msg_low) = apply_postfit_guards(
            &crate::free_parameters::named(&graph, &free_keys),
            &final_flat,
            &x_all,
            &y_all,
            0.10,
            true,
            "converged".to_string(),
        );
        assert!(
            !success_low,
            "low-r² fit with runaway amplitude must STILL be flagged"
        );
        assert!(
            msg_low.contains("diverged_off_domain"),
            "low-r² runaway message must name the off-domain reason, got {msg_low}"
        );

        // A fit worse than a constant whose peak has collapsed is refused. Where only the height
        // moves, one that is as good as a constant to the accuracy of the stationarity test is
        // the right answer for data that hold no peak. Where the position moves too, it is not.
        let height_only = vec!["g1.amplitude".to_string()];
        let verdict = |keys: &[String], r_squared: f64| {
            let mut collapsed = final_flat.clone();
            collapsed.insert("g1.amplitude".to_string(), 1e-15);
            let free = crate::free_parameters::named(&graph, keys);
            let message = "converged".to_string();
            apply_postfit_guards(&free, &collapsed, &x_all, &y_all, r_squared, true, message)
        };
        for r_squared in [0.0, -2.3e-16, -3.9e-14, -GN_STATIONARY_TOL] {
            assert_eq!(
                verdict(&height_only, r_squared),
                (true, "converged".to_string()),
                "{r_squared:e}"
            );
        }
        for r_squared in [-2.3e-16, -3.8e-9, 0.0, 2.3e-16, GN_STATIONARY_TOL] {
            let (success, message) = verdict(&free_keys, r_squared);
            assert!(!success && message.starts_with("degenerate_fit"));
            assert_eq!(message.contains("< 0"), r_squared < 0.0, "{message}");
        }
        assert!(verdict(&free_keys, 1.1 * GN_STATIONARY_TOL).0);
        for r_squared in [-1.1 * GN_STATIONARY_TOL, -0.5] {
            let (success, message) = verdict(&height_only, r_squared);
            assert!(
                !success && message.contains("degenerate_fit"),
                "{r_squared:e}: {message}"
            );
        }
    }

    /// A curve that agrees with the data to rounding is the best fit whatever R² is. A peak of
    /// height 1 on a background of 10⁸ is far above rounding.
    #[test]
    fn a_curve_equal_to_the_data_to_rounding_counts_as_explained() {
        use super::guard_r_squared;
        let y = vec![1e8; 100];
        let square = |rms: f64| 100.0 * (rms * 1e8 * f64::EPSILON).powi(2);
        assert_eq!(guard_r_squared(square(63.0), -0.7, &y), 1.0);
        assert_eq!(guard_r_squared(square(65.0), -0.7, &y), -0.7);
        assert_eq!(guard_r_squared(10.0, 0.0, &y), 0.0);
        assert_eq!(guard_r_squared(0.0, f64::NAN, &[0.0]), 1.0);
        assert!(guard_r_squared(f64::NAN, f64::NAN, &y).is_nan());
    }

    /// No r² rule in `apply_postfit_guards`. A soft stop
    /// (`no_improvement_possible` / `max_iterations`) keeps `success=false` and
    /// its own message here at any r², including r² ≥ 0.9, which an earlier rule
    /// upgraded to success with the r² value appended to the message. Such
    /// runs ended at points that were not stationary. A hard failure
    /// (`numerical_error`) stays a failure, and an already-successful result
    /// passes through unchanged.
    #[test]
    fn soft_stop_stays_failure_at_any_r2() {
        use super::apply_postfit_guards;
        use spectrafit_types::{FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec};
        use std::collections::HashMap;

        let mk = |value, min, max| ParameterSpec {
            value,
            min,
            max,
            vary: true,
            expr: None,
            scale: None,
        };
        let mut params = HashMap::new();
        params.insert("amplitude".into(), mk(1.0, 0.0, f64::INFINITY));
        params.insert("center".into(), mk(0.0, f64::NEG_INFINITY, f64::INFINITY));
        params.insert("sigma".into(), mk(0.5, 1e-6, f64::INFINITY));
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g1".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let free_keys = vec![
            "g1.amplitude".to_string(),
            "g1.center".to_string(),
            "g1.sigma".to_string(),
        ];
        let x_all: Vec<f64> = (0..50).map(|i| -2.0 + 4.0 * i as f64 / 49.0).collect();
        let y_all: Vec<f64> = x_all
            .iter()
            .map(|&x| 8.0 * (-(x * x) / (2.0 * 0.5 * 0.5)).exp())
            .collect();
        let mut final_flat = HashMap::new();
        final_flat.insert("g1.amplitude".to_string(), 8.0);
        final_flat.insert("g1.center".to_string(), 0.0);
        final_flat.insert("g1.sigma".to_string(), 0.5);

        let guard = |r2: f64, success: bool, message: &str| {
            apply_postfit_guards(
                &crate::free_parameters::named(&graph, &free_keys),
                &final_flat,
                &x_all,
                &y_all,
                r2,
                success,
                message.to_string(),
            )
        };

        // Soft stops and the hard failure stay failures with their own message,
        // below, at and above the former 0.9 floor.
        for reason in [
            "no_improvement_possible",
            "max_iterations",
            "numerical_error",
        ] {
            for r2 in [0.5, 0.9, 0.99, 1.0] {
                let (success, message) = guard(r2, false, reason);
                assert!(
                    !success,
                    "{reason} at r² = {r2} must stay success=false (got message: {message})"
                );
                assert_eq!(
                    message, reason,
                    "{reason} at r² = {r2} must keep its own message"
                );
            }
        }

        // An already-successful result passes through unchanged.
        let (success, message) = guard(0.99, true, "converged_ftol");
        assert!(success);
        assert_eq!(message, "converged_ftol");
    }

    /// Boundaries of the post-fit guards in `apply_postfit_guards`:
    /// the off-domain check runs only for r² strictly
    /// below 0.5; the degenerate-fit downgrade needs success, at least one
    /// free parameter, r² strictly below 0 and a free amplitude strictly below
    /// 1 % of max |y|.
    #[test]
    fn postfit_guard_boundaries() {
        use super::apply_postfit_guards;
        use spectrafit_types::{FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec};
        use std::collections::HashMap;

        let mk = |value, min, max| ParameterSpec {
            value,
            min,
            max,
            vary: true,
            expr: None,
            scale: None,
        };
        let mut params = HashMap::new();
        params.insert("amplitude".into(), mk(1.0, 0.0, f64::INFINITY));
        params.insert("center".into(), mk(0.0, f64::NEG_INFINITY, f64::INFINITY));
        params.insert("sigma".into(), mk(0.5, 1e-6, f64::INFINITY));
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g1".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let free_keys = [
            "g1.amplitude".to_string(),
            "g1.center".to_string(),
            "g1.sigma".to_string(),
        ];
        let x_all = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
        let y_peak8 = vec![0.5, 2.0, 8.0, 2.0, 0.5]; // max |y| = 8
        let y_peak1 = vec![0.1, 0.5, 1.0, 0.5, 0.1]; // max |y| = 1
        let flat = |amplitude: f64| {
            HashMap::from([
                ("g1.amplitude".to_string(), amplitude),
                ("g1.center".to_string(), 0.0),
                ("g1.sigma".to_string(), 0.5),
            ])
        };
        let guard =
            |y: &[f64], amplitude: f64, r2: f64, n_free: usize, success: bool, msg: &str| {
                apply_postfit_guards(
                    &crate::free_parameters::named(&graph, &free_keys[..n_free]),
                    &flat(amplitude),
                    &x_all,
                    y,
                    r2,
                    success,
                    msg.to_string(),
                )
            };

        // Collapsed amplitude (0.05 / 8 < 1e-2) at r² < 0 → degenerate_fit.
        let (s, m) = guard(&y_peak8, 0.05, -0.5, 3, true, "converged_ftol");
        assert!(!s, "collapsed fit must be downgraded (got {m})");
        assert!(m.starts_with("degenerate_fit"), "got {m}");
        // Position and width are free too, so r² = 0 explains nothing → degenerate_fit.
        let (s, m) = guard(&y_peak8, 0.05, 0.0, 3, true, "converged_ftol");
        assert!(!s && m.starts_with("degenerate_fit"), "got {s}, {m}");
        // r² clearly above 0 → unchanged.
        let (s, m) = guard(&y_peak8, 0.05, 1e-3, 3, true, "converged_ftol");
        assert!(s && m == "converged_ftol", "got {s}, {m}");
        // No free parameter → unchanged.
        let (s, m) = guard(&y_peak8, 0.05, -0.5, 0, true, "converged_ftol");
        assert!(
            s && m == "converged_ftol",
            "n_free = 0 must pass (got {s}, {m})"
        );
        // An unsuccessful result keeps its own message.
        let (s, m) = guard(&y_peak8, 0.05, -0.5, 3, false, "max_iterations");
        assert!(!s && m == "max_iterations", "got {s}, {m}");
        // Amplitude exactly 1 % of max |y| is not below 1 % → unchanged.
        let (s, m) = guard(&y_peak1, 0.01, -0.5, 3, true, "converged_ftol");
        assert!(
            s && m == "converged_ftol",
            "ratio = 1e-2 must pass (got {s}, {m})"
        );
        // Off-domain runaway amplitude: checked below r² = 0.5, not at 0.5.
        let (s, m) = guard(&y_peak8, 74840.0, 0.49, 3, true, "converged_ftol");
        assert!(!s && m.starts_with("diverged_off_domain"), "got {s}, {m}");
        let (s, m) = guard(&y_peak8, 74840.0, 0.5, 3, true, "converged_ftol");
        assert!(
            s && m == "converged_ftol",
            "r² = 0.5 must skip off-domain (got {s}, {m})"
        );
    }

    /// Envelope arithmetic of `detect_off_domain`: every
    /// data-domain parameter name is checked, a one-sided bound still checks
    /// the open side, the envelope is one width beyond each side with the
    /// edge itself inside, and the x span falls back to 10 for a single point.
    #[test]
    fn off_domain_envelope_boundaries() {
        use super::detect_off_domain;
        use spectrafit_types::{FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec};
        use std::collections::HashMap;

        let mk = |value, min, max| ParameterSpec {
            value,
            min,
            max,
            vary: true,
            expr: None,
            scale: None,
        };
        let mut params = HashMap::new();
        params.insert("center".into(), mk(0.0, f64::NEG_INFINITY, f64::INFINITY));
        params.insert("position".into(), mk(0.0, f64::NEG_INFINITY, 100.0));
        for name in ["sigma", "gamma", "width"] {
            params.insert(name.into(), mk(0.5, 1e-6, f64::INFINITY));
        }
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "p".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let x_all = vec![-2.0, -1.0, 0.0, 1.0, 2.0];
        let y_all = vec![0.5, 2.0, 8.0, 2.0, 0.5];
        let flagged = |key: &str, value: f64, x: &[f64], y: &[f64]| {
            let free = vec![key.to_string()];
            let flat = HashMap::from([(key.to_string(), value)]);
            detect_off_domain(&crate::free_parameters::named(&graph, &free), &flat, x, y).is_some()
        };

        // Centre envelope [-2, 2], width 4 → sane range [-6, 6], edges inside.
        assert!(!flagged("p.center", -6.0, &x_all, &y_all));
        assert!(!flagged("p.center", 6.0, &x_all, &y_all));
        assert!(!flagged("p.center", -3.0, &x_all, &y_all));
        assert!(flagged("p.center", 7.0, &x_all, &y_all));
        assert!(flagged("p.center", -7.0, &x_all, &y_all));
        // Lower side open, upper bounded: the open side is still checked.
        assert!(flagged("p.position", -50.0, &x_all, &y_all));
        // Width-like names: envelope [1e-6, max(span 4, 4 * 0.5)] → sane hi ≈ 8.
        for key in ["p.sigma", "p.gamma", "p.width"] {
            assert!(
                flagged(key, 9.0, &x_all, &y_all),
                "{key} = 9 must be flagged"
            );
            assert!(!flagged(key, 7.0, &x_all, &y_all), "{key} = 7 must pass");
        }
        // A single x point has no span; the fallback span 10 gives sane hi ≈ 20.
        assert!(!flagged("p.sigma", 9.0, &[0.0], &[1.0]));
        assert!(flagged("p.sigma", 21.0, &[0.0], &[1.0]));
    }

    // ── Shared helpers for hand-built `LmProblem`s ──────────────────────────
    //
    // `dispatch::prepare_lm_pre_solve` / `build_node_param_buffers` build a
    // real `LmProblem` from a `FitGraphSpec` exactly the way these helpers do,
    // but both are private to `dispatch.rs` and not reusable across the module
    // boundary. The tests below need a real, correctly-wired `LmProblem` to
    // exercise `compute_covariance_and_condition` / `assemble_result` branches
    // that only fire post-solve (tied-graph covariance, the
    // `SPECTRAFIT_PROFILE` block, a shape-mismatched `sigma`) without actually
    // running an LM solve — so they rebuild the same wiring here from
    // `CompiledGraph`'s public fields (`node_free_cols`, `tied_plan`,
    // `nodes[].param_names`).

    /// Build a two-Gaussian graph where `g2.amplitude = k * g1.amplitude`
    /// (mirrors `dispatch::tests::tied_two_gaussian_graph`). `g1_amplitude_scale`
    /// optionally sets `Parameter.scale` on the free `g1.amplitude`, to drive
    /// the physical-Jacobian column de-scaling branch in
    /// `compute_covariance_and_condition`'s tied path.
    fn tied_two_gaussian_graph_with_scale(
        k: f64,
        g1_amplitude_scale: Option<f64>,
    ) -> spectrafit_types::FitGraphSpec {
        use spectrafit_types::{ExprEdge, ModelNodeSpec, ModelTypeStr, ParameterSpec};
        use std::collections::HashMap;

        let mk = |value: f64, min: f64, max: f64, vary: bool, scale: Option<f64>| ParameterSpec {
            value,
            min,
            max,
            vary,
            expr: None,
            scale,
        };
        let mut g1: HashMap<String, ParameterSpec> = HashMap::new();
        g1.insert(
            "amplitude".into(),
            mk(4.0, 0.0, f64::INFINITY, true, g1_amplitude_scale),
        );
        g1.insert(
            "center".into(),
            mk(-1.0, f64::NEG_INFINITY, f64::INFINITY, true, None),
        );
        g1.insert("sigma".into(), mk(0.5, 1e-6, f64::INFINITY, true, None));

        let mut g2: HashMap<String, ParameterSpec> = HashMap::new();
        g2.insert("amplitude".into(), mk(0.0, 0.0, f64::INFINITY, false, None));
        g2.insert(
            "center".into(),
            mk(1.0, f64::NEG_INFINITY, f64::INFINITY, true, None),
        );
        g2.insert("sigma".into(), mk(0.5, 1e-6, f64::INFINITY, true, None));

        spectrafit_types::FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "g1".into(),
                    model_type: ModelTypeStr::Gaussian,
                    dataset_index: None,
                    parameters: g1.into_iter().collect(),
                    table: None,
                },
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "g2".into(),
                    model_type: ModelTypeStr::Gaussian,
                    dataset_index: None,
                    parameters: g2.into_iter().collect(),
                    table: None,
                },
            ],
            expr_edges: vec![ExprEdge {
                target_node: "g2".into(),
                target_param: "amplitude".into(),
                expression: format!("{k} * g1.amplitude"),
            }],
        }
    }

    /// An exact robust fit (collapsed scale) withholds the covariance and every standard
    /// error but keeps the scan, and the warning names every free parameter
    /// off its bounds.
    #[test]
    fn a_collapsed_robust_scale_withholds_and_names_the_free_parameters() {
        let e = super::JacobianCovariance {
            covariance: Some(faer::Mat::from_fn(2, 2, |i, j| (i + j) as f64)),
            stderr: vec![Some(1.0), Some(2.0)],
            scan: super::JacobianScan::Scanned(vec![1]),
            rank: Some(1),
        };
        let w = super::withhold_estimate(e);
        assert!(w.covariance.is_none());
        assert_eq!(w.stderr, vec![None, None]);
        assert_eq!(w.scan, super::JacobianScan::Scanned(vec![1]));
        assert_eq!(w.rank, Some(1));
        let keys: Vec<String> = ["g.a", "g.b", "g.c"].map(String::from).to_vec();
        let warning = super::robust_collapse_warning(&keys, &[false, true, false]).expect("named");
        assert_eq!(
            warning.kind,
            spectrafit_types::ResultWarningKind::CovarianceIllConditioned
        );
        assert!(
            warning.message.contains(": g.a, g.c;"),
            "{}",
            warning.message
        );
        assert!(super::robust_collapse_warning(&keys[..1], &[true]).is_none());
    }

    /// Rows with a positive σ are multiplied by it; a row with `σ ≤ 0`, or
    /// beyond the end of `sigma`, is left as it is.
    #[test]
    fn unweight_rows_multiplies_rows_by_positive_sigma_only() {
        let j = faer::Mat::from_fn(4, 2, |i, c| (i * 2 + c + 1) as f64);
        let u = super::unweight_rows(&j, &[2.0, 0.0, -1.0]);
        let want = [[2.0, 4.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]];
        for (i, row) in want.iter().enumerate() {
            for (c, &w) in row.iter().enumerate() {
                assert_eq!(u[(i, c)], w, "({i},{c})");
            }
        }
    }

    /// The covariance rule of the tests: nothing held, no parameter value
    /// (so no column is named for the size of its standard error).
    fn rule(n_free: usize, residuals: &[f64], sigma_provided: bool) -> super::CovarianceRule<'_> {
        super::CovarianceRule {
            n_free,
            noise: if sigma_provided {
                crate::covariance::NoiseScale::Sigma
            } else {
                crate::covariance::NoiseScale::Residuals { residuals }
            },
            weighted: sigma_provided,
            held: &[],
            magnitude: &[],
        }
    }

    /// Hand-build an `LmProblem` wired against `cg`/`graph`, seeded at each
    /// parameter's initial value (never actually solved). `sigma` is taken
    /// verbatim, including intentionally-wrong lengths — callers that want to
    /// drive `residuals_compiled_indexed_into`'s `OutputBufferShape` error use
    /// that to build a deliberately-mismatched problem.
    fn build_lm_problem<'a>(
        cg: &'a spectrafit_graph::CompiledGraph,
        graph: &spectrafit_types::FitGraphSpec,
        x_all: Vec<f64>,
        y_all: Vec<f64>,
        sigma: Vec<f64>,
    ) -> super::LmProblem<'a> {
        use nalgebra::DVector;
        use std::cell::RefCell;
        use std::collections::HashMap;

        let mut all_params: HashMap<String, f64> = HashMap::new();
        for node in &graph.nodes {
            for (pname, pspec) in &node.parameters {
                all_params.insert(format!("{}.{}", node.id, pname), pspec.value);
            }
        }
        let free_keys = cg.free_keys.clone();
        let bounds: Vec<(f64, f64)> = free_keys
            .iter()
            .map(|k| {
                let (nid, pname) = k.split_once('.').expect("free key has a '.'");
                let node = graph
                    .nodes
                    .iter()
                    .find(|n| n.id == nid)
                    .expect("node exists");
                let p = &node.parameters[pname];
                (p.min, p.max)
            })
            .collect();
        let scales: Vec<f64> = free_keys
            .iter()
            .map(|k| {
                let (nid, pname) = k.split_once('.').expect("free key has a '.'");
                let node = graph
                    .nodes
                    .iter()
                    .find(|n| n.id == nid)
                    .expect("node exists");
                node.parameters[pname].scale.unwrap_or(1.0)
            })
            .collect();
        let free_to_node_param = cg.free_slots.clone();
        let tied_to_node_param = cg.tied_slots.clone();
        let node_param_bufs: Vec<Vec<f64>> = cg
            .nodes
            .iter()
            .map(|node| {
                node.param_names
                    .iter()
                    .map(|pname| {
                        *all_params
                            .get(&format!("{}.{}", node.id, pname))
                            .expect("every node param has an initial value")
                    })
                    .collect()
            })
            .collect();
        let params = DVector::from_vec(
            free_keys
                .iter()
                .zip(scales.iter())
                .map(|(k, &s)| all_params[k] / s)
                .collect::<Vec<f64>>(),
        );
        let n_free = free_keys.len();
        let n_points = y_all.len();
        super::LmProblem {
            compiled: cg,
            free_keys,
            bounds,
            all_params,
            node_param_bufs,
            free_to_node_param,
            tied_to_node_param,
            x_concat: x_all,
            y_concat: y_all,
            params,
            scales,
            sigma,
            whitening: None,
            jacobian_mode: spectrafit_types::JacobianMode::Analytic,
            residual_buf: RefCell::new(vec![0.0; n_points]),
            jacobian_buf: RefCell::new(vec![0.0; n_points * n_free]),
            plan: None,
            residual_count: RefCell::new(0),
            jacobian_count: RefCell::new(0),
            residual_time_ns: RefCell::new(0),
            jacobian_time_ns: RefCell::new(0),
            current_tie_failure: None,
            stop_tie_failure: RefCell::new(None),
            rejecting_tie: RefCell::new(None),
            tie_rejections: RefCell::new(0),
            outside_table: RefCell::new(None),
            accepted: RefCell::new(None),
            tie_scratch: RefCell::default(),
            node_curve: RefCell::default(),
        }
    }

    /// Coverage gap (line ~151): a σ vector whose length disagrees with the
    /// point count only surfaces once a forced finite-difference covariance runs
    /// `residuals_compiled_indexed_into` (via `fd_weighted_jacobian_rowmajor`)
    /// — `evaluate_compiled`, used earlier in `assemble_result` for
    /// `best_fit`, takes no `sigma` argument at all and cannot catch it. This
    /// proves the `?` after `compute_covariance_and_condition` in
    /// `assemble_result` actually propagates that error instead of panicking
    /// or being silently swallowed.
    #[test]
    fn assemble_result_propagates_covariance_sigma_shape_mismatch() {
        use super::{assemble_result, CompiledGraph, LmSolveOutcome, PostfitInputs};
        use spectrafit_types::MeasurementSpec;

        let graph = tied_two_gaussian_graph_with_scale(0.5, None);
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        assert!(
            !cg.tied_plan.is_empty(),
            "test graph must have a tied parameter"
        );

        let x_all: Vec<f64> = (0..10).map(|i| -2.0 + 4.0 * i as f64 / 9.0).collect();
        let y_all: Vec<f64> = x_all
            .iter()
            .map(|&x| (-(x * x) / (2.0 * 0.25)).exp())
            .collect();

        // Deliberately wrong length (n_points + 3, not n_points).
        let bad_sigma = vec![1.0_f64; y_all.len() + 3];
        let mut problem = build_lm_problem(&cg, &graph, x_all.clone(), y_all.clone(), bad_sigma);
        // Only the forced finite difference evaluates the weighted residuals here.
        problem.jacobian_mode = spectrafit_types::JacobianMode::FiniteDifference;

        let outcome = LmSolveOutcome {
            exact: false,
            result_problem: problem,
            n_iter_val: 1,
            success_val: true,
            message_val: "converged".to_string(),
            termination: spectrafit_types::TerminationKind::ConvergedXtol,
            solve_ns: 0,
            cost_history: vec![],
            gradient_norm_history: vec![],
            params_history: vec![],
            iterations: vec![],
        };
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![x_all.clone()],
            y: y_all.clone(),
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let init_fit = y_all.clone();

        let result = assemble_result(
            outcome,
            PostfitInputs {
                cg: &cg,
                graph: &graph,
                datasets: &[dataset],
                x_all: &x_all,
                y_all: &y_all,
                robust: None,
                noise: &spectrafit_types::NoiseModel::of(&[]),
                tolerance: 1e-12,
            },
            init_fit,
        );
        assert!(
            result.is_err(),
            "a sigma/point-count shape mismatch in the forced FD-Jacobian path must surface \
             as an error out of assemble_result, not panic or silently succeed"
        );
    }

    /// Coverage gap (line ~346): `compute_covariance_and_condition` returns
    /// `(None, None)` immediately when there are zero free parameters — a
    /// graph where every parameter is fixed (`vary = false`).
    #[test]
    fn compute_covariance_returns_none_when_no_free_parameters() {
        use super::{compute_covariance_and_condition, CompiledGraph};
        use spectrafit_types::{FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec};
        use std::collections::HashMap;

        let mk = |value| ParameterSpec {
            value,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary: false,
            expr: None,
            scale: None,
        };
        let mut params = HashMap::new();
        params.insert("amplitude".into(), mk(1.0));
        params.insert("center".into(), mk(0.0));
        params.insert("sigma".into(), mk(0.5));
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g1".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        assert_eq!(cg.free_keys.len(), 0, "every parameter is fixed");

        let x_all = vec![0.0_f64, 1.0, 2.0];
        let y_all = vec![1.0_f64, 2.0, 1.0];
        let mut problem = build_lm_problem(&cg, &graph, x_all.clone(), y_all.clone(), vec![1.0; 3]);

        let (cov, cond, jac) = compute_covariance_and_condition(
            &mut problem,
            &cg,
            &x_all,
            &[0.0; 3],
            rule(0, &[1.0], false),
        )
        .expect("n_free=0 must not error");
        assert!(cov.is_none(), "zero free params must give no covariance");
        assert!(
            cond.is_none(),
            "zero free params must give no condition number"
        );
        assert!(jac.is_none(), "zero free params must give no Jacobian");
    }

    /// The covariance of a tied graph is in physical units whatever
    /// `Parameter.scale` is, and with σ given it follows σ and not the
    /// residuals; the condition number is that of the scaled Jacobian. Both
    /// the exact and the forced finite-difference Jacobian.
    #[test]
    fn tied_covariance_is_physical_and_weighted_by_the_given_sigma() {
        use super::{compute_covariance_and_condition, CompiledGraph};
        use spectrafit_types::JacobianMode;

        let n = 40usize;
        let x_all: Vec<f64> = (0..n)
            .map(|i| -3.0 + 6.0 * i as f64 / (n - 1) as f64)
            .collect();
        let run = |scale: Option<f64>, sigma: f64, mode: JacobianMode| {
            let graph = tied_two_gaussian_graph_with_scale(0.5, scale);
            let cg = CompiledGraph::compile(&graph).expect("graph should compile");
            assert!(!cg.tied_plan.is_empty());
            let n_free = cg.free_keys.len();
            let mut problem = build_lm_problem(
                &cg,
                &graph,
                x_all.clone(),
                vec![0.0; n],
                (0..n)
                    .map(|i| sigma * (1.0 + 0.1 * (i % 3) as f64))
                    .collect(),
            );
            problem.jacobian_mode = mode;
            let start: Vec<f64> = problem.params.iter().copied().collect();
            problem.set_free_and_tied(&start);
            let rule = rule(n_free, &[7.0], true);
            let (cov, cond, _) =
                compute_covariance_and_condition(&mut problem, &cg, &x_all, &vec![0.0; n], rule)
                    .expect("cov");
            let cov = cov.and_then(|e| e.covariance).expect("determined");
            let cov: Vec<f64> = (0..n_free * n_free)
                .map(|e| cov[(e / n_free, e % n_free)])
                .collect();
            (cov, cond.expect("condition number"))
        };
        for (mode, rtol) in [
            (JacobianMode::Analytic, 1e-10),
            (JacobianMode::FiniteDifference, 1e-5),
        ] {
            let (base, cond) = run(None, 1.0, mode);
            let (scaled, scaled_cond) = run(Some(64.0), 1.0, mode);
            let (wide, _) = run(None, 3.0, mode);
            let size = base.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            for ((b, s), w) in base.iter().zip(&scaled).zip(&wide) {
                assert!((b - s).abs() <= rtol * size, "{mode:?}: {b} vs {s}");
                assert!((9.0 * b - w).abs() <= rtol * 9.0 * size, "{mode:?}");
            }
            assert!((scaled_cond / cond - 1.0).abs() > 0.1, "{mode:?}");
        }
    }

    /// The magnitude of a parameter is the largest of `|value|`, the
    /// `|start|` of the request, and its `Parameter.scale` (1 when unset).
    #[test]
    fn parameter_magnitudes_use_the_start_and_the_scale() {
        use super::parameter_magnitudes;
        use spectrafit_types::{FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec};
        let node = |id: &str, amplitude: f64, scale: Option<f64>| ModelNodeSpec {
            shared: Default::default(),
            id: id.into(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: [(
                "amplitude".to_string(),
                ParameterSpec {
                    value: amplitude,
                    min: f64::NEG_INFINITY,
                    max: f64::INFINITY,
                    vary: true,
                    expr: None,
                    scale,
                },
            )]
            .into_iter()
            .collect(),
            table: None,
        };
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![
                node("a", -2.0, None),
                node("b", 0.0, None),
                node("s", 0.0, Some(1e-3)),
                node("t", 0.0, Some(-1e3)),
                node("u", 0.0, Some(f64::NAN)),
                node("v", 0.0, Some(0.0)),
                node("w", 0.0, Some(f64::INFINITY)),
            ],
            expr_edges: vec![],
        };
        let keys = ["a", "b", "s", "s", "t", "u", "v", "w"].map(|id| format!("{id}.amplitude"));
        assert_eq!(
            parameter_magnitudes(
                &crate::free_parameters::named(&graph, &keys),
                &[0.0, -0.5, 2e-4, 0.5, 7.0, 1e-9, 1e-9, 1e-9]
            ),
            vec![2.0, 1.0, 1e-3, 0.5, 1e3, 1.0, 1.0, 1.0]
        );
    }

    /// A free parameter takes the standard error of its own column; a fixed
    /// one, a parameter on a bound and a column without a value get `None`.
    #[test]
    fn build_parameter_results_takes_the_stderr_of_its_column() {
        use super::build_parameter_results;
        use spectrafit_types::{
            BoundSide, FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
        };
        use std::collections::HashMap;

        let spec = |vary: bool| ParameterSpec {
            value: 5.0,
            min: 0.0,
            max: f64::INFINITY,
            vary,
            expr: None,
            scale: None,
        };
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g1".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: [
                    ("amplitude", spec(true)),
                    ("center", spec(true)),
                    ("sigma", spec(true)),
                    ("fixed", spec(false)),
                ]
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let final_flat: HashMap<String, f64> = HashMap::new();
        let free_keys: Vec<String> = ["g1.sigma", "g1.amplitude", "g1.center"]
            .map(String::from)
            .to_vec();
        let at_bound = [None, Some(BoundSide::Lower), None];
        // Two slots for three columns: the third has no value.
        let stderr = [Some(0.25), Some(0.5)];
        let r = build_parameter_results(&graph, &final_flat, &free_keys, &stderr, &at_bound);
        assert_eq!(r["g1.sigma"].stderr, Some(0.25));
        assert_eq!(r["g1.amplitude"].stderr, None, "on a bound");
        assert_eq!(r["g1.center"].stderr, None, "no slot");
        assert_eq!(r["g1.fixed"].stderr, None, "fixed");
    }

    /// Coverage gap (line ~580): `detect_off_domain` bails out immediately
    /// when the x-domain has no finite values at all (empty, or all
    /// NaN/±Inf) — there is no data-derived envelope to compare against.
    #[test]
    fn off_domain_guard_returns_none_for_non_finite_or_empty_x_domain() {
        use super::detect_off_domain;
        use spectrafit_types::{FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec};
        use std::collections::HashMap;

        let mut params = HashMap::new();
        params.insert(
            "amplitude".to_string(),
            ParameterSpec {
                value: 74840.0,
                min: 0.0,
                max: f64::INFINITY,
                vary: true,
                expr: None,
                scale: None,
            },
        );
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g1".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let free_keys = vec!["g1.amplitude".to_string()];
        let mut final_flat = HashMap::new();
        final_flat.insert("g1.amplitude".to_string(), 74840.0);

        let x_nonfinite = vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
        let y_any = vec![1.0, 2.0, 3.0];
        assert!(
            detect_off_domain(
                &crate::free_parameters::named(&graph, &free_keys),
                &final_flat,
                &x_nonfinite,
                &y_any
            )
            .is_none(),
            "an x-domain with no finite values must not be flagged"
        );

        let x_empty: Vec<f64> = vec![];
        let y_empty: Vec<f64> = vec![];
        assert!(
            detect_off_domain(
                &crate::free_parameters::named(&graph, &free_keys),
                &final_flat,
                &x_empty,
                &y_empty
            )
            .is_none(),
            "an empty x-domain must not be flagged"
        );
    }

    /// Coverage gaps (lines ~619, ~622): a data-domain parameter bounded on
    /// *both* sides is respected (never flagged, however "runaway"-looking
    /// its converged value) — line ~619; and a free key with no entry in
    /// `final_flat` is skipped rather than panicking — line ~622.
    #[test]
    fn off_domain_guard_skips_both_sided_bound_and_missing_final_value() {
        use super::detect_off_domain;
        use spectrafit_types::{FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec};
        use std::collections::HashMap;

        let mut params = HashMap::new();
        // Bounded on both sides: min and max both finite.
        params.insert(
            "amplitude".to_string(),
            ParameterSpec {
                value: 8.0,
                min: 0.0,
                max: 100.0,
                vary: true,
                expr: None,
                scale: None,
            },
        );
        // Unbounded (data-domain-eligible) but absent from `final_flat` below.
        params.insert(
            "center".to_string(),
            ParameterSpec {
                value: 0.0,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: true,
                expr: None,
                scale: None,
            },
        );
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g1".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let x_all: Vec<f64> = (0..10).map(|i| -2.0 + 4.0 * i as f64 / 9.0).collect();
        let y_all: Vec<f64> = vec![1.0; 10];

        // `g1.amplitude` would look "runaway" (12345 vs a data scale of ~1) if
        // it were checked at all, but it's bounded on both sides → skipped.
        // `g1.center` is unbounded but absent from `final_flat` → skipped.
        let mut final_flat = HashMap::new();
        final_flat.insert("g1.amplitude".to_string(), 12345.0);

        let free_keys = vec!["g1.amplitude".to_string(), "g1.center".to_string()];
        assert!(
            detect_off_domain(&crate::free_parameters::named(&graph, &free_keys), &final_flat, &x_all, &y_all).is_none(),
            "a both-sided-bounded parameter and a free key missing from final_flat must both be skipped"
        );
    }

    /// With a forced finite-difference Jacobian an *untied* graph takes the
    /// FD covariance path — the covariance and condition
    /// number are those of the graph-level FD Jacobian at the solution, not of
    /// the per-kernel analytic Jacobian (which the default mode keeps).
    #[test]
    fn forced_fd_jacobian_drives_the_postfit_covariance() {
        use super::{
            compute_covariance_and_condition, faer_condition_number, CompiledGraph, NoiseScale,
        };
        use spectrafit_types::JacobianMode;

        let mut graph = tied_two_gaussian_graph_with_scale(0.5, None);
        graph.expr_edges.clear();
        for node in &mut graph.nodes {
            for p in node.parameters.values_mut() {
                p.vary = true;
                if p.value == 0.0 {
                    p.value = 1.5;
                }
            }
        }
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        assert!(cg.tied_plan.is_empty(), "test graph must be untied");
        let n_free = cg.free_keys.len();

        let n = 40usize;
        let x_all: Vec<f64> = (0..n)
            .map(|i| -3.0 + 6.0 * i as f64 / (n - 1) as f64)
            .collect();
        let y_all: Vec<f64> = x_all
            .iter()
            .map(|&x| {
                4.1 * (-(x + 1.05).powi(2) / (2.0 * 0.26)).exp()
                    + 1.4 * (-(x - 0.95).powi(2) / (2.0 * 0.24)).exp()
            })
            .collect();
        let (chi2, dof) = (0.37_f64, (n - n_free) as i64);
        let residuals = [chi2.sqrt()];

        let mut fd = build_lm_problem(&cg, &graph, x_all.clone(), y_all.clone(), vec![1.0; n]);
        fd.jacobian_mode = JacobianMode::FiniteDifference;
        let (cov_fd, cond_fd, _) = compute_covariance_and_condition(
            &mut fd,
            &cg,
            &x_all,
            &vec![0.0; n],
            rule(n_free, &residuals, false),
        )
        .expect("fd covariance");

        // Reference: the FD-branch arithmetic on the problem's own FD Jacobian.
        let mut jw = Vec::new();
        fd.fd_weighted_jacobian_rowmajor(&mut jw)
            .expect("fd jacobian");
        let j = faer::Mat::from_fn(n, n_free, |i, c| jw[i * n_free + c]);
        let gram = j.as_ref().transpose() * j.as_ref();
        let noise = NoiseScale::Residuals {
            residuals: &residuals,
        };
        let cov_ref =
            crate::covariance::jacobian_covariance(n, n_free, |i, c| j[(i, c)], &[], &[], noise)
                .covariance
                .expect("invertible");
        let cov_fd = cov_fd
            .and_then(|e| e.covariance)
            .expect("fd covariance present");
        // The normal equations agree on this well-conditioned Jacobian.
        let g = nalgebra::DMatrix::from_fn(n_free, n_free, |a, b| gram[(a, b)]);
        let inv = g.try_inverse().expect("invertible") * (chi2 / dof as f64);
        for a in 0..n_free {
            for b in 0..n_free {
                assert_eq!(cov_fd[(a, b)], cov_ref[(a, b)], "cov[{a},{b}]");
                let tol = 1e-9 * (inv[(a, a)] * inv[(b, b)]).sqrt();
                assert!((cov_fd[(a, b)] - inv[(a, b)]).abs() <= tol, "cov[{a},{b}]");
            }
        }
        assert_eq!(cond_fd, faer_condition_number(j.as_ref()));

        // The default mode keeps the analytic covariance, which differs from
        // the FD one in the low digits but agrees to FD accuracy.
        let mut an = build_lm_problem(&cg, &graph, x_all.clone(), y_all, vec![1.0; n]);
        let (cov_an, _, _) = compute_covariance_and_condition(
            &mut an,
            &cg,
            &x_all,
            &vec![0.0; n],
            rule(n_free, &residuals, false),
        )
        .expect("analytic covariance");
        let cov_an = cov_an
            .and_then(|e| e.covariance)
            .expect("analytic covariance present");
        let mut differs = false;
        for a in 0..n_free {
            for b in 0..n_free {
                let (f, g) = (cov_fd[(a, b)], cov_an[(a, b)]);
                differs |= f != g;
                assert!(
                    (f - g).abs() <= 1e-4 * f.abs().max(g.abs()).max(1e-12),
                    "cov[{a},{b}]: fd {f:e} vs analytic {g:e}"
                );
            }
        }
        assert!(
            differs,
            "the forced FD covariance must not be the analytic one"
        );
    }
    // ── Stationarity gate on the success flag ───────────────────────────────
    //
    // Fixture: five points, two orthogonal columns c1 = 1, c2 = (−2, −1, 0, 1, 2)
    // and a residual direction d = (1, −2, 1, 0, 0) orthogonal to both, so the
    // Gauss-Newton decrease of r = a·c1 + d is exactly 5a² / (5a² + 6).

    const C1: [f64; 5] = [1.0, 1.0, 1.0, 1.0, 1.0];
    const C2: [f64; 5] = [-2.0, -1.0, 0.0, 1.0, 2.0];
    const D: [f64; 5] = [1.0, -2.0, 1.0, 0.0, 0.0];
    const FREE: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);

    fn jac_from_cols(cols: &[&[f64]]) -> faer::Mat<f64> {
        faer::Mat::from_fn(cols[0].len(), cols.len(), |i, c| cols[c][i])
    }

    /// `a·c1 + b·c2 + d`.
    fn residual(a: f64, b: f64) -> Vec<f64> {
        (0..5).map(|i| a * C1[i] + b * C2[i] + D[i]).collect()
    }

    fn gn(j: &faer::Mat<f64>, r: &[f64], theta: &[f64], bounds: &[(f64, f64)]) -> f64 {
        super::gauss_newton_decrease(j.as_ref(), r, theta, bounds)
    }

    /// (i) A convergence test that fires at a non-stationary point no longer
    /// reports success.
    #[test]
    fn gate_converged_stop_at_non_stationary_point_is_failure() {
        use super::stationarity_gate;
        let j = jac_from_cols(&[&C1, &C2]);
        let r = residual(0.5, 0.0);
        let g = gn(&j, &r, &[1.0, 1.0], &[FREE, FREE]);
        let expected = 1.25 / 7.25;
        assert!(
            (g - expected).abs() <= 1e-12 * expected,
            "GN decrease must be ||P r||² / RSS = {expected}, got {g}"
        );
        for msg in ["converged_xtol", "converged_ftol", "converged_gtol"] {
            assert!(
                !stationarity_gate(true, msg, g, false),
                "{msg} at GN = {g} must give success=false"
            );
        }
    }

    /// (ii) A `no_improvement_possible` stop at a stationary point is a
    /// success (the Misra1a/b case at the certified optimum); a
    /// `max_iterations` stop is not, at any GN.
    #[test]
    fn gate_soft_stop_at_stationary_point_is_success() {
        use super::stationarity_gate;
        let j = jac_from_cols(&[&C1, &C2]);
        let r = residual(0.0, 0.0);
        let g = gn(&j, &r, &[1.0, 1.0], &[FREE, FREE]);
        assert!(g <= 1e-28, "r ⟂ range(J) must give GN ≈ 0, got {g}");
        assert!(stationarity_gate(
            false,
            "no_improvement_possible",
            g,
            false
        ));
        assert!(stationarity_gate(true, "converged_ftol", g, false));
        // A budget stop never becomes a success, even at a stationary point.
        assert!(!stationarity_gate(false, "max_iterations", g, false));
        assert!(!stationarity_gate(false, "max_iterations", 0.0, false));
        // Neither a hard failure nor an unknown key becomes a success.
        assert!(!stationarity_gate(false, "numerical_error", g, false));
        assert!(!stationarity_gate(
            false,
            "diverged_off_domain (x)",
            g,
            false
        ));
        // Not stationary: a soft stop stays a failure.
        assert!(!stationarity_gate(
            false,
            "no_improvement_possible",
            0.5,
            false
        ));
        assert!(!stationarity_gate(false, "max_iterations", 0.5, false));
        // NaN is not stationary.
        assert!(!stationarity_gate(true, "converged_ftol", f64::NAN, false));
    }

    /// (iii) An optimum on a bound with the gradient pointing out of the box:
    /// the component is held, the rest is stationary, success. g = 2 Jᵀ r with
    /// the solver's residual ŷ − y, so at the lower bound g > 0 is outward and
    /// at the upper bound g < 0 is outward.
    #[test]
    fn gate_held_component_on_bound_with_outward_gradient_is_success() {
        use super::stationarity_gate;
        let j = jac_from_cols(&[&C1, &C2]);
        // Lower bound 0, θ₁ = 0, g₁ = 2·c1ᵀr = 2·(0.5·5) > 0 → outward → held.
        let r_lo = residual(0.5, 0.0);
        let g_lo = gn(&j, &r_lo, &[0.0, 1.0], &[(0.0, f64::INFINITY), FREE]);
        assert!(g_lo <= 1e-28, "held column must not count, got {g_lo}");
        assert!(stationarity_gate(true, "converged_xtol", g_lo, false));
        assert!(stationarity_gate(
            false,
            "no_improvement_possible",
            g_lo,
            false
        ));
        // Upper bound 2, θ₁ = 2, g₁ < 0 → outward → held.
        let r_hi = residual(-0.5, 0.0);
        let g_hi = gn(&j, &r_hi, &[2.0, 1.0], &[(f64::NEG_INFINITY, 2.0), FREE]);
        assert!(g_hi <= 1e-28, "held column must not count, got {g_hi}");
        assert!(stationarity_gate(true, "converged_xtol", g_hi, false));
        // Every column held → nothing left to decrease.
        let r_both = residual(0.5, 0.5);
        let g_both = gn(
            &j,
            &r_both,
            &[0.0, 0.0],
            &[(0.0, f64::INFINITY), (0.0, f64::INFINITY)],
        );
        assert_eq!(g_both, 0.0);
    }

    /// (iv) The same point when the bound is not active: the gradient points
    /// into the box, or θ is off the bound by more than 1e-12 relative. The
    /// component counts and GN > 1e-6 gives success=false.
    #[test]
    fn gate_inactive_bound_counts_the_component() {
        use super::stationarity_gate;
        let j = jac_from_cols(&[&C1, &C2]);
        let expected = 1.25 / 7.25;
        // On the lower bound, gradient inward (g₁ < 0).
        let g_in_lo = gn(
            &j,
            &residual(-0.5, 0.0),
            &[0.0, 1.0],
            &[(0.0, f64::INFINITY), FREE],
        );
        // On the upper bound, gradient inward (g₁ > 0).
        let g_in_hi = gn(
            &j,
            &residual(0.5, 0.0),
            &[2.0, 1.0],
            &[(f64::NEG_INFINITY, 2.0), FREE],
        );
        // Outward gradient but θ₁ off the bound.
        let g_off = gn(
            &j,
            &residual(0.5, 0.0),
            &[1e-3, 1.0],
            &[(0.0, f64::INFINITY), FREE],
        );
        for g in [g_in_lo, g_in_hi, g_off] {
            assert!(
                (g - expected).abs() <= 1e-12 * expected,
                "an inactive bound must not hold the column: GN = {g}"
            );
            assert!(!stationarity_gate(true, "converged_xtol", g, false));
            assert!(!stationarity_gate(
                false,
                "no_improvement_possible",
                g,
                false
            ));
        }
        // The 1e-12 relative rule: |θ − b| ≤ 1e-12 · max(|b|, 1), here 5e-12.
        let bounds = [(5.0, f64::INFINITY), FREE];
        let r = residual(0.5, 0.0);
        let g_inside_tol = gn(&j, &r, &[5.0 + 4e-12, 1.0], &bounds);
        let g_outside_tol = gn(&j, &r, &[5.0 + 6e-12, 1.0], &bounds);
        assert!(g_inside_tol <= 1e-28, "4e-12 from b = 5 is active");
        assert!(
            (g_outside_tol - expected).abs() <= 1e-12 * expected,
            "6e-12 from b = 5 is not active"
        );
        // Below 1 the rule is absolute: 1e-12 around b = 0.
        let bounds0 = [(0.0, f64::INFINITY), FREE];
        assert!(gn(&j, &r, &[0.9e-12, 1.0], &bounds0) <= 1e-28);
        assert!(gn(&j, &r, &[1.1e-12, 1.0], &bounds0) > 0.1);
    }

    /// (v) The threshold: GN ≤ 1e-6 is stationary. r = b·c2 + d with
    /// 10 b² / (10 b² + 6) = t.
    #[test]
    fn gate_threshold_is_one_in_a_million() {
        use super::stationarity_gate;
        let j = jac_from_cols(&[&C1, &C2]);
        for (t, pass) in [(0.999e-6_f64, true), (1.001e-6, false)] {
            let b = (0.6 * t / (1.0 - t)).sqrt();
            let g = gn(&j, &residual(0.0, b), &[1.0, 1.0], &[FREE, FREE]);
            assert!(
                (g - t).abs() <= 1e-9 * t,
                "GN decrease must equal {t}, got {g}"
            );
            assert_eq!(
                stationarity_gate(true, "converged_ftol", g, false),
                pass,
                "converged at GN = {g}"
            );
            assert_eq!(
                stationarity_gate(false, "no_improvement_possible", g, false),
                pass,
                "soft stop at GN = {g}"
            );
        }
    }

    /// (vi) Rank-deficient J: duplicate columns give the projection onto the
    /// range, and a column below rcond · σ_max (rcond = ε · max(m, n)) is
    /// dropped, as `numpy.linalg.lstsq(rcond=None)` does.
    #[test]
    fn gate_rank_deficient_jacobian() {
        let j_dup = jac_from_cols(&[&C1, &C1, &C2]);
        let theta = [1.0, 1.0, 1.0];
        let bounds = [FREE, FREE, FREE];
        let expected = 1.25 / 7.25;
        let g = gn(&j_dup, &residual(0.5, 0.0), &theta, &bounds);
        assert!(
            (g - expected).abs() <= 1e-10 * expected,
            "duplicate columns: GN = {g}, expected {expected}"
        );
        let g0 = gn(&j_dup, &residual(0.0, 0.0), &theta, &bounds);
        assert!(g0 <= 1e-20, "duplicate columns, r ⟂ range: GN = {g0}");
        // A column along d at 1e-20 of the others is numerically zero.
        let tiny: Vec<f64> = D.iter().map(|v| v * 1e-20).collect();
        let j_tiny = jac_from_cols(&[&C1, &C2, &tiny]);
        let g_tiny = gn(&j_tiny, &D, &theta, &bounds);
        assert!(
            g_tiny <= 1e-20,
            "a column below rcond must be dropped, GN = {g_tiny}"
        );
        // The same column at full scale is in the range: GN = 1.
        let j_full = jac_from_cols(&[&C1, &C2, &D]);
        let g_full = gn(&j_full, &D, &theta, &bounds);
        assert!((g_full - 1.0).abs() <= 1e-12, "GN = {g_full}");
    }

    /// A decrease along a near-null direction counts: one large parameter
    /// (scaled column 1e10) must not set the rank cut-off for two others whose
    /// difference spans the residual. Columns `e₁·1`, `e₂`, `e₂ + 1e-6·e₃`
    /// with `θ = (1e10, 1, 1)` and `r = e₃ + e₄`: the range holds `e₃`, so the
    /// predicted decrease is 1/2. Scaled by `|θ|` the ridge has `σ/σ_max ≈
    /// 7e-17`, below `ε·max(m, n)`, and the measure read 0.
    #[test]
    fn a_decrease_along_a_near_null_direction_counts() {
        let e = |k: usize| -> [f64; 4] { std::array::from_fn(|i| f64::from(u8::from(i == k))) };
        let b: [f64; 4] = std::array::from_fn(|i| e(1)[i] + 1e-6 * e(2)[i]);
        let j = jac_from_cols(&[&e(0), &e(1), &b]);
        let r: Vec<f64> = (0..4).map(|i| e(2)[i] + e(3)[i]).collect();
        let g = gn(&j, &r, &[1e10, 1.0, 1.0], &[FREE, FREE, FREE]);
        assert!((g - 0.5).abs() <= 1e-9, "GN = {g}");
        assert!(!super::is_stationary(g, false));
        // The same with the large column norm in J itself, at θ = 1.
        let big: [f64; 4] = std::array::from_fn(|i| 1e10 * e(0)[i]);
        let j_big = jac_from_cols(&[&big, &e(1), &b]);
        let g_big = gn(&j_big, &r, &[1.0, 1.0, 1.0], &[FREE, FREE, FREE]);
        assert!((g_big - 0.5).abs() <= 1e-9, "GN = {g_big}");
    }

    /// Huge entries do not overflow the measure: a column of 1e155 (its
    /// squares would overflow) keeps the projection of the unscaled case, and
    /// an effect `‖J_c‖·|θ_c|` that overflows makes the measure `+∞` (not
    /// stationary) instead of killing every column.
    #[test]
    fn huge_columns_never_read_as_stationary() {
        let expected = 1.25 / 7.25;
        let big: Vec<f64> = C1.iter().map(|v| v * 1e155).collect();
        let j = jac_from_cols(&[&big, &C2]);
        let g = gn(&j, &residual(0.5, 0.0), &[1.0, 1.0], &[FREE, FREE]);
        assert!((g - expected).abs() <= 1e-12 * expected, "GN = {g}");
        let j_unit = jac_from_cols(&[&C1, &C2]);
        let g_theta = gn(&j_unit, &residual(0.5, 0.0), &[1.7e308, 1.0], &[FREE, FREE]);
        assert_eq!(g_theta, f64::INFINITY);
    }

    /// The rank cut-off is `rcond · σ_max` of the equilibrated matrix. Unit
    /// columns `e₁` and `(e₁ + d e₂)/‖·‖` in 1000 rows have `σ_max ≈ √2` and
    /// `σ_min ≈ d/√2 = 1.13·rcond`, between `rcond/σ_max` and `rcond·σ_max`:
    /// the direction is cut, so `r = e₂ + e₃` has (almost) no decrease.
    #[test]
    fn the_rank_cut_scales_with_the_largest_singular_value() {
        let m = 1000;
        let rcond = f64::EPSILON * m as f64;
        let d = 1.13 * rcond * std::f64::consts::SQRT_2;
        let e = |k: usize| -> Vec<f64> { (0..m).map(|i| f64::from(u8::from(i == k))).collect() };
        let c2: Vec<f64> = (0..m).map(|i| e(0)[i] + d * e(1)[i]).collect();
        let j = jac_from_cols(&[&e(0), &c2]);
        let r: Vec<f64> = (0..m).map(|i| e(1)[i] + e(2)[i]).collect();
        let g = gn(&j, &r, &[1.0, 1.0], &[FREE, FREE]);
        assert!(g <= 1e-20, "GN = {g}");
    }

    /// A dead column (its parameter changes the residuals by less than the
    /// rounding of the largest effect) and an exactly zero column span no
    /// direction; a live column of the same shape does.
    #[test]
    fn dead_and_zero_columns_span_no_direction() {
        let live = super::live_columns(
            &[0, 1, 2, 3],
            &[1.0, 0.0, 1e-20, 1e-3],
            &[1.0, 5.0, 1.0, 1.0],
            1e-15,
        );
        assert_eq!(live, Some(vec![(0, 1.0), (3, 1e-3)]));
        // θ = 0 counts as 1e-3 (the floor): effect 1e-13, dead at 1e-12, live at 1e-14.
        let dead = super::live_columns(&[0, 1], &[1.0, 1e-10], &[1.0, 0.0], 1e-12);
        assert_eq!(dead, Some(vec![(0, 1.0)]));
        let kept = super::live_columns(&[0, 1], &[1.0, 1e-10], &[1.0, 0.0], 1e-14);
        assert_eq!(kept, Some(vec![(0, 1.0), (1, 1e-10)]));
        assert_eq!(
            super::live_columns(&[0], &[0.0], &[1.0], 1e-15),
            Some(vec![])
        );
        // The cut-off is relative to the largest effect (1e6): 1e-10 ≤ 1e-9 is dead.
        let rel = super::live_columns(&[0, 1, 2], &[1e6, 1e-10, 2e-9], &[1.0, 1.0, 1.0], 1e-15);
        assert_eq!(rel, Some(vec![(0, 1e6), (2, 2e-9)]));
        // An overflowing effect (norm or norm · |θ|) leaves nothing to judge.
        assert_eq!(
            super::live_columns(&[0, 1], &[f64::INFINITY, 1.0], &[1.0, 1.0], 1e-15),
            None
        );
        assert_eq!(
            super::live_columns(&[0, 1], &[2.0, 1.0], &[f64::MAX, 1.0], 1e-15),
            None
        );
    }

    /// (vii) RSS = 0 counts as stationary; a non-finite or malformed input
    /// does not.
    #[test]
    fn gate_zero_rss_is_stationary_and_bad_input_is_not() {
        use super::stationarity_gate;
        let j = jac_from_cols(&[&C1, &C2]);
        let g = gn(&j, &[0.0; 5], &[1.0, 1.0], &[FREE, FREE]);
        assert_eq!(g, 0.0);
        assert!(stationarity_gate(true, "residuals_zero", g, false));
        assert!(stationarity_gate(
            false,
            "no_improvement_possible",
            g,
            false
        ));
        // Zero-residual clause: RSS ≤ ε·Σ(y/σ)² is stationary at any GN, for a
        // convergence test or `no_improvement_possible`, never `max_iterations`.
        let y_sq = 100.0;
        assert!(super::at_zero_residual(0.0, y_sq));
        assert!(super::at_zero_residual(0.99 * f64::EPSILON * y_sq, y_sq));
        assert!(!super::at_zero_residual(1.01 * f64::EPSILON * y_sq, y_sq));
        assert!(!super::at_zero_residual(f64::NAN, y_sq));
        assert!(!super::at_zero_residual(f64::INFINITY, f64::INFINITY));
        assert!(stationarity_gate(true, "converged_gtol", 1.0, true));
        assert!(stationarity_gate(
            false,
            "no_improvement_possible",
            1.0,
            true
        ));
        assert!(!stationarity_gate(false, "max_iterations", 1.0, true));
        assert!(!stationarity_gate(false, "numerical_error", 1.0, true));
        assert!(!stationarity_gate(true, "converged_gtol", 1.0, false));
        // No free column: nothing to decrease.
        let j_empty = faer::Mat::<f64>::zeros(5, 0);
        assert_eq!(gn(&j_empty, &residual(0.5, 0.0), &[], &[]), 0.0);
        // Non-finite residual or Jacobian, or a row-count mismatch → ∞.
        let mut r_nan = residual(0.0, 0.0);
        r_nan[2] = f64::NAN;
        assert_eq!(gn(&j, &r_nan, &[1.0, 1.0], &[FREE, FREE]), f64::INFINITY);
        let mut j_nan = jac_from_cols(&[&C1, &C2]);
        j_nan[(1, 1)] = f64::NAN;
        assert_eq!(
            gn(&j_nan, &residual(0.0, 0.0), &[1.0, 1.0], &[FREE, FREE]),
            f64::INFINITY
        );
        assert_eq!(
            gn(&j, &[1.0, 2.0, 3.0], &[1.0, 1.0], &[FREE, FREE]),
            f64::INFINITY
        );
    }

    /// The tied two-Gaussian graph of `tied_two_gaussian_graph_with_scale` at
    /// its start on 40 points, the data off the model by a wave, assembled
    /// under `sigma`.
    fn assemble_tied(sigma: Vec<f64>) -> (spectrafit_types::FitResultSpec, super::EndPoint) {
        use super::{assemble_result, CompiledGraph, LmSolveOutcome, PostfitInputs};
        let graph = tied_two_gaussian_graph_with_scale(0.5, Some(2.0));
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        let x_all: Vec<f64> = (0..40).map(|i| -3.0 + 6.0 * i as f64 / 39.0).collect();
        let mut problem =
            build_lm_problem(&cg, &graph, x_all.clone(), vec![0.0; 40], sigma.clone());
        let p0: Vec<f64> = problem.params.iter().copied().collect();
        problem.set_free_and_tied(&p0);
        let model =
            spectrafit_graph::evaluate_compiled(&cg, &problem.to_flat(), &x_all).expect("eval");
        let y_all: Vec<f64> = model
            .iter()
            .zip(&x_all)
            .map(|(v, x)| v + 0.1 * (3.0 * x).cos())
            .collect();
        problem.y_concat.clone_from(&y_all);
        let outcome = LmSolveOutcome {
            exact: false,
            result_problem: problem,
            n_iter_val: 3,
            success_val: true,
            message_val: "converged_xtol".to_string(),
            termination: spectrafit_types::TerminationKind::ConvergedXtol,
            solve_ns: 0,
            cost_history: vec![],
            gradient_norm_history: vec![],
            params_history: vec![],
            iterations: vec![],
        };
        let dataset = spectrafit_types::MeasurementSpec {
            schema_version: None,
            x: vec![x_all.clone()],
            y: y_all.clone(),
            sigma: Some(sigma),
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        assemble_result(
            outcome,
            PostfitInputs {
                cg: &cg,
                graph: &graph,
                datasets: std::slice::from_ref(&dataset),
                x_all: &x_all,
                y_all: &y_all,
                robust: None,
                noise: &spectrafit_types::NoiseModel::of(std::slice::from_ref(&dataset)),
                tolerance: 1e-12,
            },
            vec![0.0; 40],
        )
        .expect("assembly should succeed")
    }

    /// Reweighting the end point of a tied graph gives the record the same
    /// point gets when it is assembled under the new σ from scratch: the
    /// chain-rule terms of the solver's Jacobian are kept. The σ include a pair
    /// `1e6 → 1` and back, the span of a bisquare weight of 0. The two differ
    /// by rounding only.
    #[test]
    fn a_reweighted_tied_end_point_is_the_one_assembled_under_the_new_sigma() {
        let old: Vec<f64> = (0..40)
            .map(|i| if i == 7 { 1e6 } else { 1.0 + 0.02 * i as f64 })
            .collect();
        let new: Vec<f64> = (0..40)
            .map(|i| if i == 20 { 1e6 } else { 2.0 - 0.03 * i as f64 })
            .collect();
        let factor: Vec<f64> = old.iter().zip(&new).map(|(o, n)| o / n).collect();
        let before = assemble_tied(old);
        let want = assemble_tied(new).0.stationarity.expect("free parameters");
        let got = before
            .1
            .reweighted(&factor)
            .stationarity()
            .expect("free parameters");
        let (got, want) = (
            got.gn_decrease_rel.expect("finite"),
            want.gn_decrease_rel.expect("finite"),
        );
        let old_gn = before.0.stationarity.and_then(|s| s.gn_decrease_rel);
        assert!((got / want - 1.0).abs() < 1e-5, "{got} vs {want}");
        assert!(
            (old_gn.expect("finite") / want - 1.0).abs() > 0.01,
            "the two weightings must differ for this test to say anything"
        );
    }

    /// The zero-residual clause follows the new weights on both of its sides:
    /// the residual of one point and the data of the other, each scaled alone.
    #[test]
    fn reweighting_scales_the_residual_and_the_data_of_the_zero_residual_clause() {
        let zero_residual = |r0: f64, factor: [f64; 2]| {
            let end_point = super::EndPoint {
                rows_w: None,
                r_w: vec![r0, 0.0],
                y_w: vec![0.0, 1.0],
                theta: vec![],
                bounds: vec![],
            };
            end_point.reweighted(&factor).measure().1
        };
        assert!(!zero_residual(1.0, [1.0, 1.0]));
        assert!(zero_residual(1.0, [1e-9, 1.0]));
        assert!(zero_residual(1e-9, [1.0, 1.0]));
        assert!(!zero_residual(1e-9, [1.0, 1e-3]));
        // Data energy 1e12, so a squared residual of 9e-6 is at round-off.
        assert!(zero_residual(3e-3, [1.0, 1e6]));
    }

    /// The gate through `assemble_result`: a one-parameter constant fit with
    /// the solver's weighted residual and analytic Jacobian. Run the stop
    /// through post-fit assembly at `c`, with `min` as the lower bound on `c`.
    fn assemble_constant(
        c: f64,
        min: f64,
        sigma: Option<Vec<f64>>,
        success: bool,
        message: &str,
    ) -> spectrafit_types::FitResultSpec {
        use super::{assemble_result, CompiledGraph, LmSolveOutcome, PostfitInputs};
        use spectrafit_types::{
            FitGraphSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
        };
        use std::collections::HashMap;

        let mut params = HashMap::new();
        params.insert(
            "c".to_string(),
            ParameterSpec {
                value: c,
                min,
                max: f64::INFINITY,
                vary: true,
                expr: None,
                scale: None,
            },
        );
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "k".into(),
                model_type: ModelTypeStr::Constant,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        let x_all = vec![0.0, 1.0, 2.0, 3.0];
        let y_all = vec![1.0, 2.0, 3.0, 4.0];
        let sigma_vec = sigma.clone().unwrap_or_else(|| vec![1.0; 4]);
        let problem = build_lm_problem(&cg, &graph, x_all.clone(), y_all.clone(), sigma_vec);
        let outcome = LmSolveOutcome {
            exact: false,
            result_problem: problem,
            n_iter_val: 3,
            success_val: success,
            message_val: message.to_string(),
            termination: spectrafit_types::TerminationKind::ConvergedXtol,
            solve_ns: 0,
            cost_history: vec![],
            gradient_norm_history: vec![],
            params_history: vec![],
            iterations: vec![],
        };
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![x_all.clone()],
            y: y_all.clone(),
            sigma,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        assemble_result(
            outcome,
            PostfitInputs {
                cg: &cg,
                graph: &graph,
                datasets: std::slice::from_ref(&dataset),
                x_all: &x_all,
                y_all: &y_all,
                robust: None,
                noise: &spectrafit_types::NoiseModel::of(std::slice::from_ref(&dataset)),
                tolerance: 1e-12,
            },
            vec![0.0; 4],
        )
        .map(|(result, _)| result)
        .expect("assembly should succeed")
    }

    #[test]
    fn assemble_result_applies_the_stationarity_gate() {
        let ninf = f64::NEG_INFINITY;
        // Soft stop at the optimum c = mean(y) = 2.5 → success, message kept.
        let r = assemble_constant(2.5, ninf, None, false, "no_improvement_possible");
        assert!(r.success, "soft stop at the optimum must be a success");
        assert_eq!(r.message, "no_improvement_possible");
        // Convergence test at c = 3: GN = n·mean(r)²/RSS = 1/6 → failure.
        let r = assemble_constant(3.0, ninf, None, true, "converged_xtol");
        assert!(!r.success, "converged_xtol at GN = 1/6 must be a failure");
        assert_eq!(r.message, "converged_xtol");
        // c = 3 on its lower bound, gradient 2·Σ(c − y) = 4 > 0 outward → held.
        let r = assemble_constant(3.0, 3.0, None, true, "converged_xtol");
        assert!(r.success, "held at an active bound must be a success");
        // Hard failure stays a failure at the optimum.
        let r = assemble_constant(2.5, ninf, None, false, "numerical_error");
        assert!(!r.success);
        assert_eq!(r.message, "numerical_error");
    }

    /// The result's stationarity record carries the gate's inputs: the GN
    /// measure (1/6 at c = 3, ≈ 0 at the optimum), the threshold, the
    /// zero-residual flag and the verdict; the bound-held case is stationary.
    /// `termination` is the driver's key, untouched by the gate.
    #[test]
    fn assemble_result_reports_the_stationarity_record() {
        use spectrafit_types::TerminationKind;
        let ninf = f64::NEG_INFINITY;
        let r = assemble_constant(3.0, ninf, None, true, "converged_xtol");
        let st = r.stationarity.expect("gate applied");
        let g = st.gn_decrease_rel.expect("finite measure");
        assert!((g - 1.0 / 6.0).abs() < 1e-12, "GN = {g}");
        assert_eq!(st.tolerance, 1e-6);
        assert!(!st.zero_residual);
        assert!(!st.stationary);
        assert!(!r.success);
        assert_eq!(r.termination, Some(TerminationKind::ConvergedXtol));

        let r = assemble_constant(2.5, ninf, None, false, "no_improvement_possible");
        let st = r.stationarity.expect("gate applied");
        assert!(st.gn_decrease_rel.expect("finite") <= 1e-6);
        assert!(st.stationary && r.success);

        let r = assemble_constant(3.0, 3.0, None, true, "converged_xtol");
        let st = r.stationarity.expect("gate applied");
        assert_eq!(st.gn_decrease_rel, Some(0.0), "held column leaves nothing");
        assert!(st.stationary && r.success);
    }

    /// What the record of a result decides about its errors:
    ///
    /// | record | errors |
    /// |---|---|
    /// | none | kept |
    /// | stationary | kept |
    /// | not stationary | withheld, with `not_stationary` where no other reason stands |
    #[test]
    fn errors_are_withheld_only_by_a_record_that_is_not_stationary() {
        use spectrafit_types::ParameterStderrReason;

        let fitted = assemble_constant(3.0, f64::NEG_INFINITY, None, true, "converged_xtol");
        assert!(fitted.covariance.is_some() && fitted.parameters["k.c"].stderr.is_some());
        let wire = |r: &spectrafit_types::FitResultSpec| serde_json::to_value(r).expect("json");
        for (verdict, kept) in [(None, true), (Some(true), true), (Some(false), false)] {
            let mut before = fitted.clone();
            before.stationarity = before.stationarity.filter(|_| verdict.is_some());
            if let (Some(record), Some(verdict)) = (&mut before.stationarity, verdict) {
                record.stationary = verdict;
            }
            for stated in [
                None,
                Some(ParameterStderrReason::AtBound),
                Some(ParameterStderrReason::RelationActive),
            ] {
                before.parameters.get_mut("k.c").expect("c").stderr_reason = stated;
                let (mut after, mut want) = (before.clone(), before.clone());
                super::withhold_errors_unless_stationary(&mut after);
                if !kept {
                    want.covariance = None;
                    let c = want.parameters.get_mut("k.c").expect("c");
                    c.stderr = None;
                    c.stderr_reason = stated.or(Some(ParameterStderrReason::NotStationary));
                }
                assert_eq!(wire(&after), wire(&want), "{verdict:?}, {stated:?}");
            }
        }
    }

    /// A non-finite measure is reported as `None` and is not stationary,
    /// unless the residual is at round-off level.
    #[test]
    fn stationarity_record_of_a_non_finite_measure() {
        for g in [f64::INFINITY, f64::NAN] {
            let st = super::stationarity_record(g, false);
            assert_eq!(st.gn_decrease_rel, None);
            assert!(!st.stationary);
            assert!(super::stationarity_record(g, true).stationary);
        }
        let st = super::stationarity_record(1e-6, false);
        assert_eq!(st.gn_decrease_rel, Some(1e-6));
        assert!(st.stationary, "the threshold itself is stationary");
        assert!(!super::stationarity_record(1.000_000_1e-6, false).stationary);
    }

    /// Zero-residual clause: at RSS ≤ ε·Σ(y/σ)² the relative GN measure is
    /// undefined (the round-off residual lies in range(J), GN ≈ 1), so the
    /// stop counts as stationary. Constant data y = 2.5 and c = 2.5 + offset:
    /// offset 1e-9 gives RSS/Σy² = 1e-18 ≤ ε, offset 1e-6 gives 1e-12 > ε.
    #[test]
    fn assemble_result_zero_residual_clause() {
        use super::{assemble_result, CompiledGraph, LmSolveOutcome, PostfitInputs};
        use spectrafit_types::{
            FitGraphSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
        };
        use std::collections::HashMap;

        let run = |offset: f64, message: &str, success: bool| {
            let mut params = HashMap::new();
            params.insert(
                "c".to_string(),
                ParameterSpec {
                    value: 2.5 + offset,
                    min: f64::NEG_INFINITY,
                    max: f64::INFINITY,
                    vary: true,
                    expr: None,
                    scale: None,
                },
            );
            let graph = FitGraphSpec {
                relations: Default::default(),
                operators: Default::default(),
                parameters: Default::default(),
                derived: Default::default(),
                schema_version: "0.1".into(),
                nodes: vec![ModelNodeSpec {
                    shared: Default::default(),
                    id: "k".into(),
                    model_type: ModelTypeStr::Constant,
                    dataset_index: None,
                    parameters: params.into_iter().collect(),
                    table: None,
                }],
                expr_edges: vec![],
            };
            let cg = CompiledGraph::compile(&graph).expect("graph should compile");
            let x_all = vec![0.0, 1.0, 2.0, 3.0];
            let y_all = vec![2.5; 4];
            let problem = build_lm_problem(&cg, &graph, x_all.clone(), y_all.clone(), vec![1.0; 4]);
            let outcome = LmSolveOutcome {
                exact: false,
                result_problem: problem,
                n_iter_val: 3,
                success_val: success,
                message_val: message.to_string(),
                termination: spectrafit_types::TerminationKind::ConvergedXtol,
                solve_ns: 0,
                cost_history: vec![],
                gradient_norm_history: vec![],
                params_history: vec![],
                iterations: vec![],
            };
            let dataset = MeasurementSpec {
                schema_version: None,
                x: vec![x_all.clone()],
                y: y_all.clone(),
                sigma: None,
                label: None,
                mask: None,
                nonfinite: None,
                noise: None,
            };
            assemble_result(
                outcome,
                PostfitInputs {
                    cg: &cg,
                    graph: &graph,
                    datasets: &[dataset],
                    x_all: &x_all,
                    y_all: &y_all,
                    robust: None,
                    noise: &spectrafit_types::NoiseModel::of(&[]),
                    tolerance: 1e-12,
                },
                vec![0.0; 4],
            )
            .expect("assembly should succeed")
            .0
        };
        let r = run(1e-9, "converged_gtol", true);
        assert!(r.chi2 > 0.0, "RSS must be above 0 for this test");
        assert!(r.success, "RSS at round-off level counts as stationary");
        let st = r.stationarity.expect("gate applied");
        assert!(st.zero_residual && st.stationary);
        assert!(
            !run(1e-6, "converged_gtol", true)
                .stationarity
                .expect("gate applied")
                .zero_residual
        );
        assert_eq!(r.message, "converged_gtol");
        assert!(run(1e-9, "no_improvement_possible", false).success);
        // A budget stop never succeeds, even at zero residual.
        assert!(!run(1e-9, "max_iterations", false).success);
        // Nor does a cancelled run.
        assert!(!run(1e-9, "user_cancelled", false).success);
        // Above the floor the relative GN measure decides: GN = 1 → failure.
        assert!(!run(1e-6, "converged_gtol", true).success);
    }

    /// The gate measures the objective the solver minimises, Σ((ŷ − y)/σ)²:
    /// with σ = (1, 1, 1, 0.1) the unweighted optimum 2.5 is not stationary,
    /// the weighted optimum Σ(y/σ²)/Σ(1/σ²) = 406/103 is.
    #[test]
    fn assemble_result_gate_uses_the_weighted_residual() {
        let ninf = f64::NEG_INFINITY;
        let sigma = Some(vec![1.0, 1.0, 1.0, 0.1]);
        let r = assemble_constant(2.5, ninf, sigma.clone(), false, "no_improvement_possible");
        assert!(!r.success, "unweighted optimum is not stationary under σ");
        let r = assemble_constant(406.0 / 103.0, ninf, sigma, false, "no_improvement_possible");
        assert!(r.success, "weighted optimum is stationary under σ");
    }

    /// The data side of the zero-residual clause is `Σ(y/σ)²`: with every σ at
    /// 1e9 the weighted RSS is tiny (5e-18), and so are the weighted data, so
    /// residuals as large as the data are not at round-off level.
    #[test]
    fn assemble_result_zero_residual_clause_weights_the_data() {
        let sigma = Some(vec![1e9; 4]);
        let r = assemble_constant(2.5, f64::NEG_INFINITY, sigma, true, "converged_ftol");
        let record = r.stationarity.expect("a free parameter");
        assert!(!record.zero_residual);
        assert!(record.stationary, "2.5 is the mean");
    }

    /// Tied graphs use the exact Jacobian with its chain-rule terms. A
    /// constant offset of 0.3 on two-Gaussian data is not in the range of
    /// the Gaussian columns, so a converged stop there is not stationary; at
    /// RSS = 0 it is.
    #[test]
    fn assemble_result_gate_on_tied_graph_uses_the_chain_rule() {
        use super::{assemble_result, CompiledGraph, LmSolveOutcome, PostfitInputs};
        use spectrafit_graph::evaluate_compiled;
        use spectrafit_types::MeasurementSpec;

        for (offset, expect_success) in [(0.3, false), (0.0, true)] {
            let graph = tied_two_gaussian_graph_with_scale(0.5, Some(2.0));
            let cg = CompiledGraph::compile(&graph).expect("graph should compile");
            let x_all: Vec<f64> = (0..40).map(|i| -3.0 + 6.0 * i as f64 / 39.0).collect();
            let mut problem =
                build_lm_problem(&cg, &graph, x_all.clone(), vec![0.0; 40], vec![1.0; 40]);
            let p0: Vec<f64> = problem.params.iter().copied().collect();
            problem.set_free_and_tied(&p0);
            let model = evaluate_compiled(&cg, &problem.to_flat(), &x_all).expect("eval");
            let y_all: Vec<f64> = model.iter().map(|v| v + offset).collect();
            problem.y_concat = y_all.clone();
            let outcome = LmSolveOutcome {
                exact: false,
                result_problem: problem,
                n_iter_val: 3,
                success_val: true,
                message_val: "converged_xtol".to_string(),
                termination: spectrafit_types::TerminationKind::ConvergedXtol,
                solve_ns: 0,
                cost_history: vec![],
                gradient_norm_history: vec![],
                params_history: vec![],
                iterations: vec![],
            };
            let dataset = MeasurementSpec {
                schema_version: None,
                x: vec![x_all.clone()],
                y: y_all.clone(),
                sigma: None,
                label: None,
                mask: None,
                nonfinite: None,
                noise: None,
            };
            let r = assemble_result(
                outcome,
                PostfitInputs {
                    cg: &cg,
                    graph: &graph,
                    datasets: std::slice::from_ref(&dataset),
                    x_all: &x_all,
                    y_all: &y_all,
                    robust: None,
                    noise: &spectrafit_types::NoiseModel::of(std::slice::from_ref(&dataset)),
                    tolerance: 1e-12,
                },
                vec![0.0; 40],
            )
            .expect("assembly should succeed")
            .0;
            assert_eq!(
                r.success, expect_success,
                "tied graph, offset {offset}: message {}",
                r.message
            );
            assert_eq!(r.message, "converged_xtol");
        }
    }

    /// The feasibility rule on its own: a component outside its box by more
    /// than the 1e-12 relative tolerance (or NaN) is infeasible; on the bound,
    /// inside it, or across an infinite bound is not.
    #[test]
    fn outside_bounds_uses_the_active_bound_tolerance() {
        use super::{feasibility_rule, infeasible, outside_bounds};
        let (ninf, inf) = (f64::NEG_INFINITY, f64::INFINITY);
        assert!(!outside_bounds(3.0, (3.0, inf)));
        assert!(
            !outside_bounds(3.0 - 1e-13, (3.0, inf)),
            "within the tolerance"
        );
        assert!(outside_bounds(3.0 - 1e-9, (3.0, inf)));
        assert!(outside_bounds(1.5 + 1e-9, (ninf, 1.5)));
        assert!(!outside_bounds(1.5 + 1e-13, (ninf, 1.5)));
        assert!(!outside_bounds(-1e300, (ninf, 1.5)));
        assert!(!outside_bounds(1e300, (0.0, inf)));
        assert!(outside_bounds(f64::NAN, (ninf, inf)));
        // Small bounds use the absolute floor 1e-12 · max(|b|, 1).
        assert!(!outside_bounds(-5e-13, (0.0, inf)));
        assert!(outside_bounds(-2e-12, (0.0, inf)));
        assert!(infeasible(&[0.0, 2.0], &[(0.0, 1.0), (0.0, 1.0)]));
        assert!(!infeasible(&[0.0, 1.0], &[(0.0, 1.0), (0.0, 1.0)]));
        assert!(
            infeasible(&[0.0], &[(0.0, 1.0), (0.0, 1.0)]),
            "length mismatch"
        );
        assert!(!infeasible(&[], &[]));
        assert_eq!(feasibility_rule(false, 0.25, true), (0.25, true));
        let (g, z) = feasibility_rule(true, 0.0, true);
        assert!(g.is_infinite() && !z);
    }

    /// A converged stop at the unconstrained optimum c = 2.5 that lies below
    /// `min = 3`: the point is outside the box, so it is not stationary and
    /// not a success, and the record says the measure was not computable.
    #[test]
    fn assemble_result_point_outside_the_box_is_not_stationary() {
        let r = assemble_constant(2.5, 3.0, None, true, "converged_xtol");
        let st = r.stationarity.expect("gate applied");
        assert_eq!(st.gn_decrease_rel, None);
        assert!(!st.zero_residual && !st.stationary);
        assert!(!r.success, "a point outside the box must not succeed");
        // The same point inside the box (no bound) is stationary.
        let r = assemble_constant(2.5, f64::NEG_INFINITY, None, true, "converged_xtol");
        assert!(r.success && r.stationarity.expect("gate").stationary);
        // A soft stop outside the box is no success either.
        let r = assemble_constant(2.5, 3.0, None, false, "no_improvement_possible");
        assert!(!r.success);
    }

    /// A point outside the box does not become stationary through the
    /// zero-residual clause: an exact fit c = 2.5 of constant data with
    /// `min = 3`, on the shared path and on the assembled-result path.
    #[test]
    fn zero_residual_outside_the_box_is_not_stationary() {
        use super::{assemble_result, gate_assembled_result, CompiledGraph};
        use super::{LmSolveOutcome, PostfitInputs};
        use spectrafit_types::{
            FitGraphSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
        };
        use std::collections::HashMap;

        let graph_with_min = |min: f64| {
            let mut params = HashMap::new();
            params.insert(
                "c".to_string(),
                ParameterSpec {
                    value: 2.5,
                    min,
                    max: f64::INFINITY,
                    vary: true,
                    expr: None,
                    scale: None,
                },
            );
            FitGraphSpec {
                relations: Default::default(),
                operators: Default::default(),
                parameters: Default::default(),
                derived: Default::default(),
                schema_version: "0.1".into(),
                nodes: vec![ModelNodeSpec {
                    shared: Default::default(),
                    id: "k".into(),
                    model_type: ModelTypeStr::Constant,
                    dataset_index: None,
                    parameters: params.into_iter().collect(),
                    table: None,
                }],
                expr_edges: vec![],
            }
        };
        let x_all = vec![0.0, 1.0, 2.0, 3.0];
        let y_all = vec![2.5; 4];
        let run = |min: f64| {
            let graph = graph_with_min(min);
            let cg = CompiledGraph::compile(&graph).expect("graph should compile");
            let problem = build_lm_problem(&cg, &graph, x_all.clone(), y_all.clone(), vec![1.0; 4]);
            let outcome = LmSolveOutcome {
                exact: false,
                result_problem: problem,
                n_iter_val: 1,
                success_val: true,
                message_val: "converged_gtol".to_string(),
                termination: spectrafit_types::TerminationKind::ConvergedGtol,
                solve_ns: 0,
                cost_history: vec![],
                gradient_norm_history: vec![],
                params_history: vec![],
                iterations: vec![],
            };
            let dataset = MeasurementSpec {
                schema_version: None,
                x: vec![x_all.clone()],
                y: y_all.clone(),
                sigma: None,
                label: None,
                mask: None,
                nonfinite: None,
                noise: None,
            };
            let r = assemble_result(
                outcome,
                PostfitInputs {
                    cg: &cg,
                    graph: &graph,
                    datasets: &[dataset],
                    x_all: &x_all,
                    y_all: &y_all,
                    robust: None,
                    noise: &spectrafit_types::NoiseModel::of(&[]),
                    tolerance: 1e-12,
                },
                vec![0.0; 4],
            )
            .expect("assembly should succeed")
            .0;
            let gated = gate_assembled_result(
                &cg,
                &r,
                &x_all,
                &y_all,
                &[1.0; 4],
                (None, &Default::default()),
            );
            (r, gated)
        };
        // Inside the box: zero residual, stationary on both paths.
        let (r, (gated, record)) = run(f64::NEG_INFINITY);
        assert_eq!(r.chi2, 0.0);
        assert!(r.success && r.stationarity.expect("gate").zero_residual);
        assert!(gated && record.expect("record").stationary);
        // Outside the box: never stationary.
        let (r, (gated, record)) = run(3.0);
        assert_eq!(r.chi2, 0.0);
        assert!(!r.success);
        for st in [r.stationarity.expect("gate"), record.expect("record")] {
            assert_eq!(st.gn_decrease_rel, None);
            assert!(!st.zero_residual && !st.stationary);
        }
        assert!(!gated, "the assembled-result gate must refuse it too");
    }

    // ── parameters the data do not determine ────────────────────────────────

    #[test]
    fn weighted_jacobian_divides_rows_by_a_positive_sigma_only() {
        use super::{weighted_jacobian, CompiledGraph};
        use spectrafit_types::{ModelNodeSpec, ModelTypeStr, ParameterSpec};
        let free = |value: f64| ParameterSpec {
            value,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary: true,
            expr: None,
            scale: None,
        };
        let graph = spectrafit_types::FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: [("amplitude", 2.0), ("center", 0.3), ("sigma", 0.8)]
                    .into_iter()
                    .map(|(k, v)| (k.to_string(), free(v)))
                    .collect(),
                table: None,
            }],
            expr_edges: Vec::new(),
        };
        let cg = CompiledGraph::compile(&graph).expect("compile");
        let parameters: std::collections::BTreeMap<_, _> =
            [("g.amplitude", 2.0), ("g.center", 0.3), ("g.sigma", 0.8)]
                .into_iter()
                .map(|(k, v)| {
                    let mut p = param(k, None);
                    p.value = v;
                    (k.to_string(), p)
                })
                .collect();
        let x = [-1.0, -0.2, 0.4, 1.1];
        // σ = 0 leaves its row unweighted; σ = 0.5 and 4 divide theirs.
        let sigma = [0.5, 1.0, 0.0, 4.0];
        let flat: std::collections::HashMap<String, f64> = parameters
            .iter()
            .map(|(k, p)| (k.clone(), p.value))
            .collect();
        let j = spectrafit_graph::jacobian_compiled(&cg, &flat, &x).expect("jacobian");
        let w = [2.0, 1.0, 1.0, 0.25];
        let want = nalgebra::DMatrix::from_fn(x.len(), cg.free_keys.len(), |i, c| j[(i, c)] * w[i]);
        let got = weighted_jacobian(&cg, &parameters, &x, &sigma).expect("jacobian");
        assert!(
            (&got - &want).amax() <= 1e-12 * want.amax(),
            "{got} vs {want}"
        );
        // A σ of the wrong length gives no Jacobian.
        assert!(weighted_jacobian(&cg, &parameters, &x, &sigma[..3]).is_none());
    }

    fn param(name: &str, stderr: Option<f64>) -> spectrafit_types::ParameterResultSpec {
        spectrafit_types::ParameterResultSpec {
            name: name.into(),
            value: 1.0,
            min: None,
            max: None,
            vary: true,
            expr: None,
            scale: None,
            stderr,
            at_bound: None,
            stderr_reason: None,
            stderr_method: None,
        }
    }

    #[test]
    fn identifiability_warning_splits_data_from_numerics() {
        use super::{identifiability_warning, JacobianScan};
        use spectrafit_types::ResultWarningKind::{
            CovarianceIllConditioned as Ill, ParameterUnidentified as Unid,
        };
        let keys: Vec<String> = ["n.a", "n.b", "n.c"].map(String::from).to_vec();
        let with = |se: [Option<f64>; 3]| {
            keys.iter()
                .zip(se)
                .map(|(k, s)| (k.clone(), param(k, s)))
                .collect::<std::collections::BTreeMap<_, _>>()
        };
        let scanned = |cols: &[usize]| Some(JacobianScan::Scanned(cols.to_vec()));
        let run = |se: [Option<f64>; 3], held: [bool; 3], ne: bool, s: Option<JacobianScan>| {
            identifiability_warning(&keys, &with(se), &held, ne, s).map(|w| {
                let list = w
                    .message
                    .split_once(": ")
                    .and_then(|(_, rest)| rest.split_once(';'))
                    .map(|(list, _)| list.to_string());
                (w.kind, list.unwrap_or_else(|| panic!("{}", w.message)))
            })
        };
        let all = [Some(0.1), Some(0.2), Some(0.3)];
        let no_b = [Some(0.1), None, Some(0.3)];
        let inf_b = [Some(0.1), Some(f64::INFINITY), Some(0.3)];
        let none = [None; 3];
        let free = [false; 3];
        let named = |kind, list: &str| Some((kind, list.to_string()));
        // A healthy covariance is never flagged.
        assert_eq!(run(all, free, false, scanned(&[])), None);
        // A null direction is flagged even when every stderr exists.
        assert_eq!(
            run(all, free, false, scanned(&[0, 2])),
            named(Unid, "n.a, n.c")
        );
        // A missing stderr with a null direction: the direction only.
        assert_eq!(run(none, free, false, scanned(&[1])), named(Unid, "n.b"));
        // A missing (or non-finite) stderr without one: the missing
        // parameters, as a numerical failure.
        assert_eq!(run(inf_b, free, false, scanned(&[])), named(Ill, "n.b"));
        // A non-finite Jacobian, or none: every free parameter off its
        // bounds, whatever the standard errors.
        for s in [Some(JacobianScan::NotFinite), None] {
            assert_eq!(
                run(all, free, false, s.clone()),
                named(Ill, "n.a, n.b, n.c")
            );
            assert_eq!(
                run(none, [false, true, false], false, s),
                named(Ill, "n.a, n.c")
            );
        }
        // A held parameter without a stderr is not missing.
        assert_eq!(run(no_b, [false, true, false], false, scanned(&[])), None);
        // A numerical_error stop is never blamed on the data: every free
        // parameter off its bounds, also with finite standard errors.
        assert_eq!(
            run(no_b, free, true, scanned(&[0, 1])),
            named(Ill, "n.a, n.b, n.c")
        );
        assert_eq!(
            run(none, free, true, Some(JacobianScan::NotFinite)),
            named(Ill, "n.a, n.b, n.c")
        );
        assert_eq!(
            run(all, [true, false, false], true, scanned(&[])),
            named(Ill, "n.b, n.c")
        );
        // No free parameter off its bounds: nothing to name.
        assert_eq!(run(none, [true; 3], true, None), None);
    }
}
