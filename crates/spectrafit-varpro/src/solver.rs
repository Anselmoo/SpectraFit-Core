//! VarPro solver: maps a separable graph onto variable projection and the
//! solution back to `FitResultSpec`.
//!
//! A graph without a finite bound on a free parameter runs on the `varpro`
//! crate (`SeparableProblemBuilder` + `LevMarSolver`). A graph with one, with ties, nodes
//! of one dataset, a ridge or a budget, or with a `kinetic_species` node, whose rates can be refused, runs on this crate's bounded variable projection ([`crate::projected`]: BVLS
//! for the linear coefficients, the faer Levenberg-Marquardt driver with
//! projection onto the box for the nonlinear ones), which honours
//! `FitOptionsSpec::tolerance` and `max_iterations` and reports the driver's
//! iteration counts, cost trajectory and termination key.

use std::collections::{BTreeMap, HashMap};

use nalgebra::DVector;
use spectrafit_graph::{
    evaluate_compiled, evaluate_components_compiled, CompiledGraph, GraphError,
};
use spectrafit_types::{
    dataset_slices, BoundSide, CoreError, FitGraphSpec, FitOptionsSpec, FitResultSpec,
    FitStatistics, InputError, MeasurementSpec, NoiseModel, ParameterResultSpec, ParameterSpec,
    ParameterStderrReason, ResultWarningSpec, SpecErrorKind, TerminationKind, TerminationReason,
    RESULT_SCHEMA_VERSION,
};
use varpro::model::SeparableNonlinearModel;
use varpro::{problem::SeparableProblemBuilder, solvers::levmar::LevMarSolver};

use crate::model::{GraphModelError, GraphSeparableModel};
use crate::projected::Part;

/// Evaluations a run of the `varpro` crate may take per nonlinear parameter and one more: the
/// `patience` its solver sets by default, which this crate does not change.
const PATIENCE: usize = 100;

/// What a run of the `varpro` crate cost. The result does not report it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Effort {
    /// Evaluations of the projected residuals the run took.
    pub evaluations: usize,
    /// The most it may take, whatever `max_iterations` says.
    pub limit: usize,
}

impl Effort {
    fn of(evaluations: usize, n_alpha: usize) -> Self {
        Self {
            evaluations,
            limit: PATIENCE * (n_alpha + 1),
        }
    }
}

/// Run the varpro solver on one or more datasets sharing the same separable model.
///
/// Datasets that all nodes describe are concatenated vertically before
/// building the basis matrix, so nonlinear shape parameters (α) are shared
/// across all datasets while amplitudes are solved jointly. With a node of a single
/// dataset (`dataset_index`) every dataset is projected on its own, and α is still shared.
///
/// This is the bare solver, at the noise levels it is given: σ where a dataset carries
/// it, and 1 for every point of one that does not, in the unit of its `y`. It does
/// **not** estimate a noise scale per dataset, and `options.noise_scale` is not read. So
/// with σ on some datasets only, the result depends on the unit of the others and
/// differs from that of `spectrafit_solver::fit` with `solver = "varpro"`, which repeats
/// [`solve_varpro_with_noise`] until the scales settle. Use that for a fit.
///
/// The result carries no standard errors and no covariance: the solver
/// crate's `fit` fills both (and the identifiability
/// warning) from the weighted Jacobian at the solution, with the same
/// decomposition it uses for every other solver.
///
/// # Errors
/// - The first problem of [`spectrafit_graph::validate`] if the graph has one.
/// - [`CoreError::Eval`] for a tie or a dataset scope that [`crate::unsupported_tie`] and
///   [`crate::linear_across_datasets`] name, and if the model construction or solve fails.
pub fn solve_varpro(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    all_params: &HashMap<String, ParameterSpec>,
    options: &FitOptionsSpec,
) -> Result<FitResultSpec, CoreError> {
    let noise = NoiseModel::of(datasets);
    solve_varpro_with_noise(graph, datasets, &noise, all_params, options, &mut None)
}

/// [`solve_varpro`] with the noise levels of `noise`, which may hold estimated
/// scales of datasets without σ.
///
/// With estimated scales the reduced χ² and the redundancies of the slices need the
/// Jacobian at the solution, which this function does not form: they are NaN and
/// `None` until the solver crate's post-fit step sets them, like the standard errors.
///
/// `effort` is set when the `varpro` crate ran, also when that run failed. A graph with a
/// finite bound does not run there; its result reports the counts.
///
/// # Errors
/// As [`solve_varpro`].
pub fn solve_varpro_with_noise(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    noise: &NoiseModel,
    all_params: &HashMap<String, ParameterSpec>,
    options: &FitOptionsSpec,
    effort: &mut Option<Effort>,
) -> Result<FitResultSpec, CoreError> {
    if datasets.is_empty() {
        return Err(CoreError::Eval("VarPro: no datasets provided".into()));
    }
    // Masks are applied by `spectrafit_solver::fit` (it deletes the masked
    // points before any solver runs); refuse a masked dataset rather than fit
    // its masked points.
    if let Some(dataset) = datasets.iter().position(|ds| ds.mask.is_some()) {
        return Err(InputError::MaskNotApplied { dataset }.into());
    }
    if datasets.iter().any(|ds| ds.noise.is_some()) {
        return Err(CoreError::spec(
            SpecErrorKind::UnsupportedBySolver,
            "VarPro: the projection takes the points as independent, but a dataset has correlated noise",
        ));
    }
    // The rules of a fit, which keep the type of a graph error. Among them: the
    // columns of Φ hold a model constant fixed; a free one would be taken as
    // linear.
    spectrafit_graph::check_fit_graph(graph)?;
    let mut compiled = CompiledGraph::compile(graph)?;
    if !compiled.tied_plan.is_empty() {
        if let Some((node, param)) = crate::unsupported_tie(graph) {
            return Err(CoreError::Eval(format!(
                "VarPro: {node}.{param} is tied in a way variable projection cannot follow, \
                 use solver='lm'"
            )));
        }
    }
    if let Some(node) = crate::linear_across_datasets(graph) {
        return Err(CoreError::Eval(format!(
            "VarPro: {node} has a free linear parameter and belongs to every dataset, while another \
             node belongs to one; use solver='lm'"
        )));
    }
    if let Some(node) = crate::fixed_amplitude_with_free_shape(graph) {
        return Err(CoreError::Eval(format!(
            "VarPro: {node}.amplitude is fixed while a shape parameter of {node} is free; \
             variable projection cannot hold a fixed amplitude, use solver='lm'"
        )));
    }

    // ── 0. Stack all datasets into a single synthetic MeasurementSpec ─────────
    // Shared nonlinear params (α) apply to the concatenated problem; amplitudes
    // (linear coefficients) are solved jointly across the stacked data.
    let (stacked, x_concat, y_concat) = stack_datasets(datasets, noise);

    // With one dataset every node counts for it, whatever its index.
    let scoped = datasets.len() > 1 && compiled.nodes.iter().any(|n| n.dataset_index.is_some());
    if scoped {
        for node in &compiled.nodes {
            if let Some(dataset_index) = node.dataset_index.filter(|&d| d >= datasets.len()) {
                let error = GraphError::DatasetIndexOutOfRange {
                    node: node.id.clone(),
                    dataset_index,
                    n_datasets: datasets.len(),
                };
                return Err(error.into());
            }
        }
        compiled.dataset_offsets = std::iter::once(0)
            .chain(datasets.iter().scan(0, |end, ds| {
                *end += ds.y.len();
                Some(*end)
            }))
            .collect();
    }

    // ── 1. Build the separable model, one per dataset when nodes belong to one ─
    let mut parts = Vec::new();
    if scoped {
        let mut first = 0;
        for (index, dataset) in datasets.iter().enumerate() {
            let rows = first..first + dataset.y.len();
            first = rows.end;
            let sigma = stacked.sigma.as_ref().map(|s| s[rows].to_vec());
            parts.push(part_of(&compiled, dataset, sigma, Some(index), all_params)?);
        }
    } else {
        let sigma = stacked.sigma.clone();
        parts.push(part_of(&compiled, &stacked, sigma, None, all_params)?);
    }

    // ── 2+3. Build y/weights, build the fitting problem, and solve ────────────
    // A finite bound on any free parameter selects the bounded solver, and so do ties, nodes of
    // single datasets, a ridge and a
    // budget: the `varpro` crate has a limit of its own and reports neither its steps nor,
    // when it reaches the limit, where it stopped. That crate also ends at the first trial without a value,
    // which the bounded solver rejects. Every other graph runs on that crate.
    let bounded = crate::has_finite_bound(graph)
        || crate::can_refuse_rates(graph)
        || options.budget.is_some()
        || options.ridge.is_some()
        || !compiled.tied_plan.is_empty();
    let record = match <[Part; 1]>::try_from(parts) {
        Ok([part]) if !bounded && !scoped => {
            let Part {
                model,
                y_free,
                sigma,
            } = part;
            let start = |keys: &[String]| -> Vec<f64> {
                keys.iter()
                    .map(|k| all_params.get(k).map_or(0.0, |p| p.value))
                    .collect()
            };
            let (alpha_keys, linear_keys) = (model.alpha_keys.clone(), model.linear_keys.clone());
            let (alpha0, coefficients0) = (start(&alpha_keys), start(&linear_keys));
            match solve_separable_problem(model, &y_free, sigma.as_deref(), effort)? {
                Some((alpha, coefficients, termination)) => {
                    SolveRecord::unbounded(alpha, coefficients, termination)
                }
                None => SolveRecord::numerical_failure(alpha0, coefficients0),
            }
            .named(alpha_keys, linear_keys)
        }
        Ok(part) => crate::projected::solve_bounded(part.into(), all_params, options)?,
        Err(parts) => crate::projected::solve_bounded(parts, all_params, options)?,
    };
    let SolveRecord {
        alpha_keys,
        linear_keys,
        alpha,
        coefficients,
        termination,
        success,
        message,
        n_iter,
        n_func_evals,
        n_jac_evals,
        cost_history,
        gradient_norm_history,
    } = record;

    // ── 4. Reconstruct parameters ─────────────────────────────────────────────
    let mut parameters =
        build_parameter_results(&alpha_keys, &alpha, &linear_keys, &coefficients, all_params);

    set_tied(&compiled, &mut parameters);

    // ── 5. Compute best-fit, residuals, statistics ────────────────────────────
    let FittedCurves {
        best_fit,
        init_fit,
        components,
    } = evaluate_curves(&compiled, &parameters, all_params, &x_concat)?;
    let residuals = y_concat.iter().zip(&best_fit).map(|(y, f)| y - f).collect();
    let n_free = compiled.free_keys.len();
    let tolerance = options.effective_tolerance();
    let stats = FitStatistics::of_fit(datasets, &best_fit, n_free, noise, None, tolerance);

    // ── 6. Parameters on a bound ─────────────────────────────────────────────
    // Flagged here, with no standard error of their own. The standard errors
    // of the other free parameters are filled by the solver crate's post-fit
    // step (`spectrafit_solver::fit`), from the same decomposition of the
    // weighted Jacobian the joint solvers use; this function leaves them
    // `None`.
    let held = mark_at_bound(&mut parameters, &compiled.free_keys);

    // ── 7. Per-dataset slices (only populated for multi-dataset fits) ─────────
    let slices = dataset_slices(datasets, &best_fit, noise, None);

    // The covariance/Jacobian column order is `compiled.free_keys` — the same
    // order `jacobian_compiled` emits and the same convention the LM/TRF path
    // reports (see `spectrafit-solver::postfit`). VarPro's own α-then-amplitude
    // ordering is an *internal* solve basis and must never leak here: reporting
    // it as the column order is exactly the permutation bug this replaced.
    let covariance_param_order = compiled.free_keys.clone();
    let at_bound_keys: Vec<&str> = compiled
        .free_keys
        .iter()
        .zip(&held)
        .filter(|(_, h)| **h)
        .map(|(k, _)| k.as_str())
        .collect();
    let warnings: Vec<ResultWarningSpec> =
        ResultWarningSpec::dof_clamped(y_concat.len(), compiled.free_keys.len())
            .into_iter()
            .chain(ResultWarningSpec::parameters_at_bound(&at_bound_keys))
            .collect();

    Ok(FitResultSpec {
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
        // Set by `spectrafit_solver::fit`.
        regularisation: None,
        schema_version: RESULT_SCHEMA_VERSION.to_string(),
        parameters,
        covariance: None,
        covariance_param_order,
        // Filled once by the public `fit` after the post-fit guards.
        derived: BTreeMap::new(),
        derived_fold_margin_se: None,
        chi2: stats.chi2,
        rss: stats.rss,
        noise_model: Some(stats.noise_model),
        reduced_chi2: stats.reduced_chi2,
        residual_variance: stats.residual_variance,
        r_squared: stats.r_squared,
        dof: stats.dof,
        aic: stats.aic,
        bic: stats.bic,
        diagnostics_unavailable: Vec::new(),
        n_iter,
        n_func_evals,
        n_jac_evals,
        success,
        message,
        best_fit,
        residuals,
        init_fit,
        components,
        dataset_slices: slices,
        // VarPro does not form the full JᵀJ over all parameters, so the
        // condition number is not computed on this path.
        condition_number: None,
        // Set with the standard errors by `spectrafit_solver::fit`.
        numerical_rank: None,
        // VarPro is not a DE/global path.
        n_de_generations: None,
        // The `varpro` crate exposes no per-iteration trajectory (the
        // benchmark layer reconstructs a labelled proxy from initial/final
        // cost). The bounded path records the driver's trajectory of the
        // projected problem: ½‖f‖² and ‖Jᵀf‖∞ over α. Its parameter
        // trajectory covers α only, so it is not reported.
        cost_history,
        gradient_norm_history,
        params_history: Vec::new(),
        // As the trajectory: the steps are those of α only.
        iterations: Vec::new(),
        termination: Some(termination),
        // Set with the stationarity gate by `spectrafit_solver::fit`.
        stationarity: None,
        // Deterministic: no random-number stream.
        rng: None,
        // Every point of `datasets` is used here, the points `dof` counts; for
        // a masked request `spectrafit_solver::fit` widens the result to every
        // point and sets both counts and the mask afterwards.
        n_points: Some(y_concat.len()),
        n_points_used: Some(y_concat.len()),
        mask: None,
        warnings,
    })
}

/// What a solve reports besides the parameters: the solved α and linear
/// coefficients, the stop reason and the run record that goes into the
/// result unchanged.
pub(crate) struct SolveRecord {
    /// The names of the nonlinear parameters.
    pub alpha_keys: Vec<String>,
    /// The names of the linear ones.
    pub linear_keys: Vec<String>,
    /// Solved nonlinear parameters, in `alpha_keys` order.
    pub alpha: Vec<f64>,
    /// Solved linear coefficients, in `linear_keys` order.
    pub coefficients: Vec<f64>,
    /// Typed stop reason.
    pub termination: TerminationKind,
    /// The solver's own verdict, before the post-fit gate.
    pub success: bool,
    /// Termination message.
    pub message: String,
    /// Iterations.
    pub n_iter: u64,
    /// Residual evaluations, when counted.
    pub n_func_evals: Option<u64>,
    /// Jacobian evaluations, when counted.
    pub n_jac_evals: Option<u64>,
    /// Cost per accepted iterate.
    pub cost_history: Vec<f64>,
    /// Gradient norm per accepted iterate.
    pub gradient_norm_history: Vec<f64>,
}

impl SolveRecord {
    /// This record with the names of its parameters.
    pub(crate) fn named(mut self, alpha_keys: Vec<String>, linear_keys: Vec<String>) -> Self {
        self.alpha_keys = alpha_keys;
        self.linear_keys = linear_keys;
        self
    }

    /// The record of a `varpro` crate solve: it counts nothing and keeps no
    /// trajectory, and a solve that returns reports `converged`.
    fn unbounded(alpha: Vec<f64>, coefficients: Vec<f64>, termination: TerminationKind) -> Self {
        Self {
            alpha_keys: Vec::new(),
            linear_keys: Vec::new(),
            alpha,
            coefficients,
            termination,
            success: true,
            message: TerminationReason::Converged.as_str().to_string(),
            n_iter: 0,
            n_func_evals: None,
            n_jac_evals: None,
            cost_history: Vec::new(),
            gradient_norm_history: Vec::new(),
        }
    }

    /// The record of a solve that met a non-finite model or Jacobian: stop
    /// reason `numerical_error`, no success, and the start values, since no
    /// finite iterate exists to report (the `varpro` crate does not expose
    /// its last accepted point on failure).
    pub(crate) fn numerical_failure(alpha: Vec<f64>, coefficients: Vec<f64>) -> Self {
        Self {
            alpha_keys: Vec::new(),
            linear_keys: Vec::new(),
            alpha,
            coefficients,
            termination: TerminationKind::NumericalError,
            success: false,
            message: TerminationReason::NumericalError.as_str().to_string(),
            n_iter: 0,
            n_func_evals: None,
            n_jac_evals: None,
            cost_history: Vec::new(),
            gradient_norm_history: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// solve_varpro helpers (pure structural extraction — see git log for the
// pre-extraction monolithic body if a behavior question ever arises)
// ---------------------------------------------------------------------------

/// Stack all datasets into a single synthetic `MeasurementSpec`. Shared
/// nonlinear params (α) apply to the concatenated problem; amplitudes (linear
/// coefficients) are solved jointly across the stacked data. The σ of the stack
/// are the noise levels of `noise`, `None` when it weights nothing. Returns the
/// stacked spec together with the concatenated x/y vectors, both of which are
/// used directly (not re-derived) by callers.
fn stack_datasets(
    datasets: &[MeasurementSpec],
    noise: &NoiseModel,
) -> (MeasurementSpec, Vec<f64>, Vec<f64>) {
    let x_concat: Vec<f64> = datasets
        .iter()
        .flat_map(|ds| ds.x.first().cloned().unwrap_or_default())
        .collect();
    let y_concat: Vec<f64> = datasets
        .iter()
        .flat_map(|ds| ds.y.iter().copied())
        .collect();
    let sigma_concat = noise.is_weighted().then(|| noise.levels(datasets));
    let stacked = MeasurementSpec {
        schema_version: None,
        x: vec![x_concat.clone()],
        y: y_concat.clone(),
        sigma: sigma_concat,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    };
    (stacked, x_concat, y_concat)
}

/// The model of `dataset`, of all nodes or of those in `scope`, with its data without the fixed part.
fn part_of(
    compiled: &CompiledGraph,
    dataset: &MeasurementSpec,
    sigma: Option<Vec<f64>>,
    scope: Option<usize>,
    all_params: &HashMap<String, ParameterSpec>,
) -> Result<Part, CoreError> {
    let model = GraphSeparableModel::of_compiled(compiled, dataset, scope, all_params)
        .map_err(|e| CoreError::Eval(format!("VarPro model build error: {e}")))?;
    let offset = model.fixed_offset().iter();
    let y_free = dataset.y.iter().zip(offset).map(|(y, o)| y - o).collect();
    Ok(Part {
        model,
        y_free,
        sigma,
    })
}

/// Give every tied parameter the value of its tie.
fn set_tied(compiled: &CompiledGraph, parameters: &mut BTreeMap<String, ParameterResultSpec>) {
    if compiled.tied_plan.is_empty() {
        return;
    }
    let mut values: HashMap<String, f64> = parameters
        .iter()
        .map(|(key, p)| (key.clone(), p.value))
        .collect();
    compiled.tied_plan.apply_reporting(&mut values);
    for tie in &compiled.tied_plan.order {
        if let Some(p) = parameters.get_mut(&tie.target) {
            p.value = values[&tie.target];
        }
    }
}

/// An inner solve that returned: the solved α, the linear coefficients and
/// the typed stop reason.
type Solved = (Vec<f64>, Vec<f64>, TerminationKind);

/// Build the observation vector + optional weights, build the VarPro
/// `SeparableProblem`, and run `LevMarSolver`. Returns the solved nonlinear
/// parameters (α), the linear coefficients as owned `Vec<f64>` and the typed
/// stop reason of the inner Levenberg-Marquardt run, or `None` when the run
/// met a non-finite basis matrix or Jacobian (see [`is_numerical_failure`]). `effort` is set to
/// what the run cost, however it ended.
/// The VarPro fit
/// result's `linear_coefficients()` is a view borrowed from the (function-
/// local) fit result, so it cannot outlive this function; copying to owned
/// vectors here is required, not a style choice.
fn solve_separable_problem(
    model: GraphSeparableModel,
    y_concat: &[f64],
    sigma: Option<&[f64]>,
    effort: &mut Option<Effort>,
) -> Result<Option<Solved>, CoreError> {
    // ── Build y and optional weights ──────────────────────────────────────
    let y = DVector::from_vec(y_concat.to_vec());
    let weights_opt = sigma.map(|s| {
        DVector::from_vec(
            s.iter()
                .map(|&si| if si > 0.0 { 1.0 / si } else { 1.0 })
                .collect(),
        )
    });

    let n_alpha = model.parameter_count();
    if n_alpha == 0 {
        *effort = Some(Effort::of(1, n_alpha));
        return solve_linear_only(&model, &y, weights_opt.as_ref());
    }

    // ── Build the fitting problem and solve ────────────────────────────────
    let solved = if let Some(weights) = weights_opt {
        let problem = SeparableProblemBuilder::new(model)
            .observations(y)
            .weights(weights)
            .build()
            .map_err(|e| CoreError::Eval(format!("VarPro problem build error: {e}")))?;
        LevMarSolver::default().solve(problem)
    } else {
        let problem = SeparableProblemBuilder::new(model)
            .observations(y)
            .build()
            .map_err(|e| CoreError::Eval(format!("VarPro problem build error: {e}")))?;
        LevMarSolver::default().solve(problem)
    };
    let (Ok(run) | Err(run)) = &solved;
    let evaluations = run.minimization_report.number_of_evaluations;
    *effort = Some(Effort::of(evaluations, n_alpha));
    let fit_result = match solved {
        Ok(fit_result) => fit_result,
        Err(failed) => {
            let debug = format!("{:?}", failed.minimization_report.termination);
            if is_numerical_failure(&debug) {
                return Ok(None);
            }
            return Err(solve_failed(&failed.minimization_report.termination));
        }
    };

    let termination =
        varpro_termination_kind(&format!("{:?}", fit_result.minimization_report.termination));
    let alpha: Vec<f64> = fit_result.nonlinear_parameters().iter().copied().collect();
    let coefficients: Vec<f64> = fit_result
        .linear_coefficients()
        .ok_or_else(|| CoreError::Eval("VarPro: linear coefficients unavailable".into()))?
        .iter()
        .copied()
        .collect();

    Ok(Some((alpha, coefficients, termination)))
}

/// Whether the `Debug` text of a failed inner run's
/// `levenberg_marquardt::TerminationReason` is a numerical failure: a NaN or
/// ±∞ in the residuals, the Jacobian or a step (`Numerical`), or a residual
/// or Jacobian the problem could not produce (`User`), which the `varpro`
/// crate reports when the basis matrix is refused as non-finite or its
/// linear solve fails. Every other failed run stays an error.
fn is_numerical_failure(debug: &str) -> bool {
    let name = debug
        .split(|c: char| !c.is_ascii_alphanumeric())
        .next()
        .unwrap_or("");
    matches!(name, "Numerical" | "User")
}

/// The error of a failed inner solve. It names the stop reason only: the
/// solver's own result also holds the data and the model, which do not
/// belong in an error message.
fn solve_failed(termination: &impl std::fmt::Debug) -> CoreError {
    CoreError::Eval(format!("VarPro solve failed: {termination:?}"))
}

/// Solve a problem without nonlinear parameters: Φ does not depend on α, so
/// the fit is the one weighted linear least-squares solve
/// `min ‖W (y − Φ c)‖²` (W = diag(1/σ) when `weights` is given).
///
/// The inner Levenberg-Marquardt solver refuses an empty α, so this is the
/// variable-projection result for that case: the projection itself. Uses the
/// truncated thin SVD of [`crate::lstsq`] (singular values at or below
/// `ε · max(m, n) · σ_max` treated as zero, the
/// `numpy.linalg.lstsq(rcond=None)` cut-off), so a rank-deficient Φ gives the
/// minimum-norm solution. With no column at all
/// there is nothing to solve. The stop reason is `converged_gtol`: the
/// gradient of the cost is zero at the solution, which is what the joint
/// solvers report for the same graph. A non-finite Φ (fixed shape parameters
/// at which the model is undefined at a point) returns `None`, the numerical
/// failure, before any SVD sees it.
fn solve_linear_only(
    model: &GraphSeparableModel,
    y: &DVector<f64>,
    weights: Option<&DVector<f64>>,
) -> Result<Option<Solved>, CoreError> {
    let phi = match model.eval() {
        Ok(phi) => phi,
        Err(GraphModelError::NonFiniteBasis) => return Ok(None),
        Err(e) => {
            return Err(CoreError::Eval(format!(
                "VarPro model evaluation error: {e}"
            )))
        }
    };
    if phi.ncols() == 0 {
        return Ok(Some((
            Vec::new(),
            Vec::new(),
            TerminationKind::ConvergedGtol,
        )));
    }
    let (phi_w, y_w) = match weights {
        Some(w) => {
            let mut phi_w = phi;
            for (i, wi) in w.iter().enumerate() {
                phi_w.row_mut(i).scale_mut(*wi);
            }
            (phi_w, y.component_mul(w))
        }
        None => (phi, y.clone()),
    };
    let c = crate::lstsq::min_norm_solve(&phi_w, &y_w, phi_w.nrows())
        .ok_or_else(|| CoreError::Eval("VarPro linear solve failed".into()))?;
    Ok(Some((
        Vec::new(),
        c.iter().copied().collect(),
        TerminationKind::ConvergedGtol,
    )))
}

/// Typed stop reason from the `Debug` text of the inner
/// `levenberg_marquardt::TerminationReason` that `varpro` reports.
///
/// This crate does not depend on `levenberg-marquardt` directly, so it cannot
/// name the enum; it reads the variant name of the `Debug` output instead (the
/// variant names are those of the pinned `levenberg-marquardt` 0.15). Only a
/// successful run reaches this point (`LevMarSolver::solve` returns `Err`
/// otherwise), so the reachable names are `ResidualsZero`, `Orthogonal` (the
/// gtol test) and `Converged { ftol, xtol }`, which maps to `converged_ftol`
/// when the ftol test fired and to `converged_xtol` otherwise. Every other name
/// is mapped as `spectrafit-solver` maps the lm-legacy report.
fn varpro_termination_kind(debug: &str) -> TerminationKind {
    let name = debug
        .split(|c: char| !c.is_ascii_alphanumeric())
        .next()
        .unwrap_or("");
    match name {
        "ResidualsZero" => TerminationKind::ResidualsZero,
        "Orthogonal" => TerminationKind::ConvergedGtol,
        "Converged" if debug.contains("ftol: true") => TerminationKind::ConvergedFtol,
        "Converged" => TerminationKind::ConvergedXtol,
        "LostPatience" => TerminationKind::BudgetExhausted,
        "NoImprovementPossible" => TerminationKind::NoImprovement,
        "Numerical" => TerminationKind::NumericalError,
        _ => TerminationKind::NotConverged,
    }
}

/// Reconstruct the `ParameterResultSpec` map from the solved α (nonlinear)
/// and linear coefficients, filling in every parameter VarPro did not solve
/// (fixed parameters) from `all_params` unchanged.
///
/// `alpha[i]` belongs to `alpha_keys[i]` and `coefficients[k]` to
/// `linear_keys[k]` (the column order of Φ): every solved value is mapped
/// back by its parameter key, never by node position.
fn build_parameter_results(
    alpha_keys: &[String],
    alpha: &[f64],
    linear_keys: &[String],
    coefficients: &[f64],
    all_params: &HashMap<String, ParameterSpec>,
) -> BTreeMap<String, ParameterResultSpec> {
    let mut parameters: BTreeMap<String, ParameterResultSpec> = BTreeMap::new();

    let solved = alpha_keys
        .iter()
        .zip(alpha)
        .chain(linear_keys.iter().zip(coefficients));
    for (key, &value) in solved {
        let init_spec = all_params.get(key);
        let finite = |v: f64| (!v.is_infinite()).then_some(v);
        parameters.insert(
            key.clone(),
            ParameterResultSpec {
                name: key.clone(),
                value,
                min: init_spec.and_then(|s| finite(s.min)),
                max: init_spec.and_then(|s| finite(s.max)),
                vary: true,
                expr: None,
                scale: init_spec.and_then(|s| s.scale),
                stderr: None,
                at_bound: None,
                stderr_reason: None,
                stderr_method: None,
            },
        );
    }

    for (key, spec) in all_params {
        if !parameters.contains_key(key) {
            parameters.insert(
                key.clone(),
                ParameterResultSpec {
                    name: key.clone(),
                    value: spec.value,
                    min: if spec.min.is_infinite() {
                        None
                    } else {
                        Some(spec.min)
                    },
                    max: if spec.max.is_infinite() {
                        None
                    } else {
                        Some(spec.max)
                    },
                    vary: spec.vary,
                    expr: spec.expr.clone(),
                    scale: spec.scale,
                    stderr: None,
                    at_bound: None,
                    stderr_reason: None,
                    stderr_method: None,
                },
            );
        }
    }

    parameters
}

/// The model at the solution and at the start, from [`evaluate_curves`].
struct FittedCurves {
    best_fit: Vec<f64>,
    init_fit: Vec<f64>,
    components: BTreeMap<String, Vec<f64>>,
}

/// Evaluate the model at the reconstructed `parameters` (total and per node) and
/// at the start values of `all_params`, over the stacked `x_concat`.
///
/// # Errors
/// The model cannot be evaluated at the solution. A start it cannot be
/// evaluated at gives an `init_fit` of zeros.
fn evaluate_curves(
    compiled: &CompiledGraph,
    parameters: &BTreeMap<String, ParameterResultSpec>,
    all_params: &HashMap<String, ParameterSpec>,
    x_concat: &[f64],
) -> Result<FittedCurves, CoreError> {
    let solved: HashMap<String, f64> = parameters
        .iter()
        .map(|(k, v)| (k.clone(), v.value))
        .collect();
    let mut start: HashMap<String, f64> = all_params
        .iter()
        .map(|(k, s)| (k.clone(), s.value))
        .collect();
    compiled.tied_plan.apply_reporting(&mut start);
    let best_fit = evaluate_compiled(compiled, &solved, x_concat)
        .map_err(|e| CoreError::Eval(format!("{e}")))?;
    let init_fit =
        evaluate_compiled(compiled, &start, x_concat).unwrap_or_else(|_| vec![0.0; best_fit.len()]);
    let components = evaluate_components_compiled(compiled, &solved, x_concat).unwrap_or_default();
    Ok(FittedCurves {
        best_fit,
        init_fit,
        components,
    })
}

/// Flag every free parameter (in `free_keys` order) that ends on a finite
/// bound: `at_bound` set and `stderr_reason = at_bound`. Returns the flags in
/// `free_keys` order.
fn mark_at_bound(
    parameters: &mut BTreeMap<String, ParameterResultSpec>,
    free_keys: &[String],
) -> Vec<bool> {
    free_keys
        .iter()
        .map(|key| {
            let Some(p) = parameters.get_mut(key) else {
                return false;
            };
            let side = BoundSide::of(
                p.value,
                p.min.unwrap_or(f64::NEG_INFINITY),
                p.max.unwrap_or(f64::INFINITY),
            );
            p.at_bound = side;
            p.stderr_reason = side.map(|_| ParameterStderrReason::AtBound);
            side.is_some()
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    /// A failed inner run is a numerical failure (a `numerical_error`
    /// result) only for `Numerical(..)` and `User(..)`; every other stop
    /// reason stays an error.
    #[test]
    fn numerical_failure_is_numerical_or_user_only() {
        use super::is_numerical_failure as f;
        assert!(f("Numerical(\"jacobian\")"));
        assert!(f("User(\"residuals\")"));
        for other in [
            "LostPatience",
            "NoImprovementPossible(\"gtol\")",
            "NoParameters",
            "NoResiduals",
            "WrongDimensions(\"jacobian\")",
            "",
        ] {
            assert!(!f(other), "{other} must stay an error");
        }
    }

    /// The model error names what went wrong.
    #[test]
    fn graph_model_error_messages() {
        use crate::model::GraphModelError;
        use varpro::model::errors::ModelError;
        assert_eq!(
            GraphModelError::NonFiniteBasis.to_string(),
            "the basis matrix is not finite at the current parameters"
        );
        let wrapped = GraphModelError::Model(ModelError::IncorrectParameterCount {
            expected: 2,
            actual: 1,
        });
        assert_eq!(wrapped.to_string(), "Model expects 2 parameters, but got 1");
    }

    /// The `Debug` texts below are pinned against the real enum in
    /// `spectrafit-solver::dispatch::tests::legacy_termination_debug_text_is_what_varpro_parses`.
    #[test]
    fn varpro_termination_reads_the_variant_name() {
        use super::varpro_termination_kind as k;
        use spectrafit_types::TerminationKind as K;
        assert_eq!(k("ResidualsZero"), K::ResidualsZero);
        assert_eq!(k("Orthogonal"), K::ConvergedGtol);
        assert_eq!(k("Converged { ftol: true, xtol: false }"), K::ConvergedFtol);
        assert_eq!(k("Converged { ftol: true, xtol: true }"), K::ConvergedFtol);
        assert_eq!(k("Converged { ftol: false, xtol: true }"), K::ConvergedXtol);
        assert_eq!(k("LostPatience"), K::BudgetExhausted);
        assert_eq!(k("NoImprovementPossible(\"gtol\")"), K::NoImprovement);
        assert_eq!(k("Numerical(\"jacobian\")"), K::NumericalError);
        assert_eq!(k("NoParameters"), K::NotConverged);
        assert_eq!(k("User(\"x\")"), K::NotConverged);
        assert_eq!(k(""), K::NotConverged);
    }

    use super::*;
    use approx::assert_relative_eq;
    use spectrafit_types::{
        FitGraphSpec, FitOptionsSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
    };

    // ── Fixture helpers ───────────────────────────────────────────────────────

    fn free_param(value: f64) -> ParameterSpec {
        ParameterSpec {
            value,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary: true,
            expr: None,
            scale: None,
        }
    }

    /// Generate noiseless Gaussian data: y = amp * exp(-(x-center)^2 / (2*sigma^2))
    fn gaussian_data(x: &[f64], amp: f64, center: f64, sigma: f64) -> Vec<f64> {
        x.iter()
            .map(|&xi| amp * (-(xi - center).powi(2) / (2.0 * sigma * sigma)).exp())
            .collect()
    }

    /// One free Gaussian (amplitude linear; center, sigma nonlinear) on `n`
    /// points of noiseless data.
    fn three_free_gaussian(
        n: usize,
    ) -> (
        FitGraphSpec,
        MeasurementSpec,
        HashMap<String, ParameterSpec>,
    ) {
        let x: Vec<f64> = (0..n)
            .map(|i| -1.0 + 2.0 * i as f64 / (n - 1) as f64)
            .collect();
        let y = gaussian_data(&x, 2.0, 0.1, 0.8);
        let mut node_parameters = HashMap::new();
        node_parameters.insert("amplitude".to_string(), free_param(1.5));
        node_parameters.insert("center".to_string(), free_param(0.0));
        node_parameters.insert("sigma".to_string(), free_param(0.7));
        let params: HashMap<String, ParameterSpec> = node_parameters
            .iter()
            .map(|(k, v)| (format!("g.{k}"), v.clone()))
            .collect();
        let graph = FitGraphSpec {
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
                parameters: node_parameters.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let data = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        (graph, data, params)
    }

    /// The evaluations of a run of the `varpro` crate come back beside the result, with the limit of 100
    /// for each nonlinear parameter and one more. The result itself reports none.
    ///
    /// | fit | evaluations | limit |
    /// |---|---|---|
    /// | a peak | some, below the limit | 300 |
    /// | a peak whose shape is fixed | 1, a linear solve | 100 |
    /// | a peak with a bound | none, the result has the counts | |
    #[test]
    fn the_effort_of_a_run_is_reported_beside_the_result() {
        let effort_of = |change: &dyn Fn(&mut ParameterSpec)| {
            let (mut graph, data, mut params) = three_free_gaussian(12);
            for name in ["center", "sigma"] {
                change(graph.nodes[0].parameters.get_mut(name).expect(name));
                change(params.get_mut(&format!("g.{name}")).expect(name));
            }
            let mut effort = None;
            let options = FitOptionsSpec::default();
            let noise = NoiseModel::of(std::slice::from_ref(&data));
            let r =
                solve_varpro_with_noise(&graph, &[data], &noise, &params, &options, &mut effort)
                    .expect("varpro");
            (effort, r.n_func_evals)
        };
        let (effort, reported) = effort_of(&|_| ());
        let effort = effort.expect("a run");
        assert_eq!((effort.limit, reported), (300, None));
        assert!((2..300).contains(&effort.evaluations), "{effort:?}");
        let (effort, reported) = effort_of(&|p| p.vary = false);
        let linear = Effort {
            evaluations: 1,
            limit: 100,
        };
        assert_eq!((effort, reported), (Some(linear), None));
        let (effort, reported) = effort_of(&|p| p.max = 5.0);
        assert!(effort.is_none() && reported.is_some());
    }

    /// [`PATIENCE`] is what the `varpro` crate sets by default, whatever the model.
    #[test]
    fn the_limit_of_a_run_is_the_default_of_the_crate() {
        use varpro::model::SeparableModel;
        let settings = format!("{:?}", LevMarSolver::<SeparableModel<f64>>::default());
        assert!(
            settings.contains(&format!("patience: {PATIENCE},")),
            "{settings}"
        );
    }

    /// A run that fails has an effort too: at a width of 0 the model is not finite at its centre.
    #[test]
    fn a_run_that_fails_reports_its_effort() {
        let (graph, data, mut params) = three_free_gaussian(3);
        params.get_mut("g.sigma").expect("sigma").value = 0.0;
        let mut effort = None;
        let options = FitOptionsSpec::default();
        let noise = NoiseModel::of(std::slice::from_ref(&data));
        let r = solve_varpro_with_noise(&graph, &[data], &noise, &params, &options, &mut effort)
            .expect("a numerical failure is a result");
        assert!(!r.success, "{}", r.message);
        let effort = effort.expect("a run");
        assert!(effort.evaluations >= 1 && effort.limit == 300, "{effort:?}");
    }

    /// The residuals are data less model, and the statistics follow from the model at
    /// every free parameter, the projected amplitude included.
    #[test]
    fn residuals_and_statistics_follow_from_the_best_fit() {
        let (graph, mut data, params) = three_free_gaussian(12);
        data.y[4] += 0.5;
        let r = solve_varpro(&graph, &[data.clone()], &params, &FitOptionsSpec::default())
            .expect("varpro");
        let (mut rss, mut largest) = (0.0, 0.0_f64);
        for ((residual, y), f) in r.residuals.iter().zip(&data.y).zip(&r.best_fit) {
            assert_eq!(*residual, y - f);
            rss += residual * residual;
            largest = largest.max(residual.abs());
        }
        assert!(largest > 0.1, "the outlier stays a residual");
        assert_relative_eq!(r.rss, rss, max_relative = 1e-12);
        let deviance = 12.0 * (rss / 12.0).ln();
        assert_relative_eq!(r.aic, deviance + 6.0, max_relative = 1e-12);
        assert_relative_eq!(r.bic, deviance + 3.0 * 12f64.ln(), max_relative = 1e-12);
    }

    /// Three points for three free parameters: dof is clamped to 1 and the
    /// result says so; with more points there is no warning.
    #[test]
    fn dof_clamp_is_reported_as_a_typed_warning() {
        use spectrafit_types::ResultWarningKind;
        let (graph, data, params) = three_free_gaussian(3);
        let r = solve_varpro(&graph, &[data], &params, &FitOptionsSpec::default())
            .expect("varpro on three points");
        assert_eq!(r.dof, 1);
        assert_eq!((r.n_points, r.n_points_used), (Some(3), Some(3)));
        assert_eq!(
            r.warnings.iter().map(|w| w.kind).collect::<Vec<_>>(),
            vec![ResultWarningKind::DofClamped]
        );
        let (graph, data, params) = three_free_gaussian(12);
        let r = solve_varpro(&graph, &[data], &params, &FitOptionsSpec::default())
            .expect("varpro on twelve points");
        assert_eq!(r.dof, 9);
        assert_eq!((r.n_points, r.n_points_used), (Some(12), Some(12)));
        assert!(r.warnings.is_empty());
    }

    /// A finite bound on a free parameter is fitted, not ignored: the sigma
    /// bound 0.7 (truth 0.8) is met exactly, the record carries the driver's
    /// counts, and the options' budget is honoured.
    #[test]
    fn bounded_graph_is_fitted_inside_the_box() {
        let (mut graph, data, mut params) = three_free_gaussian(12);
        let sigma = graph.nodes[0].parameters.get_mut("sigma").expect("sigma");
        sigma.max = 0.7;
        params.get_mut("g.sigma").expect("sigma").max = 0.7;
        let r = solve_varpro(
            &graph,
            std::slice::from_ref(&data),
            &params,
            &FitOptionsSpec::default(),
        )
        .expect("bounded varpro");
        assert_eq!(r.parameters["g.sigma"].value, 0.7);
        assert!(r.n_iter > 0);
        assert!(r.n_func_evals.is_some_and(|n| n > 0));
        assert!(r.n_jac_evals.is_some_and(|n| n > 0));
        assert_eq!(r.cost_history.len(), r.gradient_norm_history.len());
        assert!(!r.cost_history.is_empty());
        assert!(r.success, "{} {:?}", r.message, r.termination);
        let tight = FitOptionsSpec {
            max_iterations: 1,
            ..FitOptionsSpec::default()
        };
        let r = solve_varpro(&graph, &[data], &params, &tight).expect("one-iteration budget");
        assert!(
            r.n_func_evals.is_some_and(|n| n <= 3),
            "budget max_iterations·(n_α+1) = 3"
        );
        assert_eq!(r.termination, Some(TerminationKind::BudgetExhausted));
        assert_eq!(r.message, "max_iterations");
        assert!(!r.success);
    }

    /// A masked dataset is refused here; masks are applied by the solver's `fit`.
    #[test]
    fn masked_dataset_is_refused() {
        let (graph, mut data, params) = three_free_gaussian(12);
        data.mask = Some(vec![false; 12]);
        match solve_varpro(&graph, &[data], &params, &FitOptionsSpec::default()) {
            Err(CoreError::Input(spectrafit_types::InputError::MaskNotApplied { dataset: 0 })) => {}
            other => panic!("expected MaskNotApplied, got {other:?}"),
        }
    }

    // ── solve_varpro recovers known amplitude + sigma from 1-Gaussian ───
    //
    // Truth: amplitude = 3.5, center = 0.0 (fixed), sigma = 1.2.
    // Initial guess: amplitude = 1.0, sigma = 0.8 (20% off truth).
    // Tolerance: 1e-3 relative — loose enough for VarPro convergence on a clean
    // noiseless dataset with a 20%-off starting point, tight enough to be useful.
    // center is fixed (vary=false) because VarPro only optimises the nonlinear
    // free parameters (alpha); a known-good center allows amplitude+sigma recovery
    // to be tested in isolation.
    #[test]
    fn solve_varpro_recovers_gaussian_amplitude_and_sigma() {
        // ── 1. Truth ──────────────────────────────────────────────────────────
        let true_amp = 3.5_f64;
        let true_center = 0.0_f64;
        let true_sigma = 1.2_f64;

        // 100 points from -4 to +4
        let n = 100usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -4.0 + 8.0 * i as f64 / (n - 1) as f64)
            .collect();
        let y = gaussian_data(&x, true_amp, true_center, true_sigma);

        // ── 2. Spec: center fixed; amplitude + sigma free ─────────────────────
        let node_id = "g0";
        let mut params_map: HashMap<String, ParameterSpec> = HashMap::new();
        // Amplitude: initial guess 1.0 (will be solved as a linear coefficient)
        params_map.insert(format!("{node_id}.amplitude"), free_param(1.0));
        // Center: fixed at truth so only sigma is the nonlinear unknown
        params_map.insert(
            format!("{node_id}.center"),
            ParameterSpec {
                value: true_center,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: false,
                expr: None,
                scale: None,
            },
        );
        // Sigma: initial guess 20% off truth
        params_map.insert(format!("{node_id}.sigma"), free_param(0.8));

        let mut node_parameters = HashMap::new();
        node_parameters.insert("amplitude".into(), free_param(1.0));
        node_parameters.insert(
            "center".into(),
            ParameterSpec {
                value: true_center,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: false,
                expr: None,
                scale: None,
            },
        );
        node_parameters.insert("sigma".into(), free_param(0.8));

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: node_id.into(),
                model_type: ModelTypeStr::Gaussian,
                parameters: node_parameters.into_iter().collect(),
                dataset_index: None,
                table: None,
            }],
            expr_edges: vec![],
        };

        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };

        let options = FitOptionsSpec::default();

        // ── 3. Solve ──────────────────────────────────────────────────────────
        let result = solve_varpro(&graph, &[dataset], &params_map, &options)
            .expect("VarPro must succeed on a clean 1-Gaussian dataset");

        // ── 4. Assert recovered parameters ───────────────────────────────────
        let amp_key = format!("{node_id}.amplitude");
        let sigma_key = format!("{node_id}.sigma");

        let recovered_amp = result
            .parameters
            .get(&amp_key)
            .unwrap_or_else(|| panic!("Missing parameter {amp_key}"))
            .value;
        let recovered_sigma = result
            .parameters
            .get(&sigma_key)
            .unwrap_or_else(|| panic!("Missing parameter {sigma_key}"))
            .value;

        // Relative tolerance of 1e-3 (0.1%) — noiseless data, clean Gaussian,
        // VarPro eliminates the linear dimension so sigma convergence is robust.
        assert_relative_eq!(
            recovered_amp,
            true_amp,
            max_relative = 1e-3,
            epsilon = 1e-10
        );
        assert_relative_eq!(
            recovered_sigma,
            true_sigma,
            max_relative = 1e-3,
            epsilon = 1e-10
        );

        // Also verify R² is near 1.0 (sanity check on best_fit quality)
        assert!(
            result.r_squared > 0.9999,
            "R² should be near 1.0 on a noiseless fit, got {}",
            result.r_squared
        );
    }

    // ── Error path: no datasets ───────────────────────────────────────────────

    #[test]
    fn solve_varpro_errors_on_empty_datasets() {
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![],
            expr_edges: vec![],
        };
        let options = FitOptionsSpec::default();
        let result = solve_varpro(&graph, &[], &HashMap::new(), &options);
        assert!(result.is_err(), "VarPro with no datasets must return Err");
    }

    // ── Weighted path: dataset with sigma exercises lines 48-97 ──────────────

    #[test]
    fn solve_varpro_weighted_dataset_sigma_path() {
        let true_amp = 2.5_f64;
        let true_center = 0.0_f64;
        let true_sigma = 1.0_f64;
        let n = 80usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -4.0 + 8.0 * i as f64 / (n - 1) as f64)
            .collect();
        let y = gaussian_data(&x, true_amp, true_center, true_sigma);
        let sigma_vec = vec![0.05_f64; n];

        let node_id = "g0";
        let mut params_map: HashMap<String, ParameterSpec> = HashMap::new();
        params_map.insert(format!("{node_id}.amplitude"), free_param(1.0));
        params_map.insert(
            format!("{node_id}.center"),
            ParameterSpec {
                value: true_center,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: false,
                expr: None,
                scale: None,
            },
        );
        params_map.insert(format!("{node_id}.sigma"), free_param(0.8));

        let mut node_parameters = HashMap::new();
        node_parameters.insert("amplitude".into(), free_param(1.0));
        node_parameters.insert(
            "center".into(),
            ParameterSpec {
                value: true_center,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: false,
                expr: None,
                scale: None,
            },
        );
        node_parameters.insert("sigma".into(), free_param(0.8));

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: node_id.into(),
                model_type: ModelTypeStr::Gaussian,
                parameters: node_parameters.into_iter().collect(),
                dataset_index: None,
                table: None,
            }],
            expr_edges: vec![],
        };

        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma: Some(sigma_vec),
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };

        let options = FitOptionsSpec::default();
        let result = solve_varpro(&graph, &[dataset], &params_map, &options)
            .expect("weighted VarPro must succeed on clean noiseless data");

        assert_relative_eq!(
            result.parameters[&format!("{node_id}.amplitude")].value,
            true_amp,
            max_relative = 5e-2,
            epsilon = 1e-10
        );
        assert_relative_eq!(
            result.parameters[&format!("{node_id}.sigma")].value,
            true_sigma,
            max_relative = 5e-2,
            epsilon = 1e-10
        );
    }

    // ── Multi-dataset path: exercises dataset_slices population (lines 306-336)

    #[test]
    fn solve_varpro_multi_dataset_produces_slices() {
        let true_amp = 2.0_f64;
        let true_center = 0.0_f64;
        let true_sigma = 1.0_f64;
        let n = 40usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -3.0 + 6.0 * i as f64 / (n - 1) as f64)
            .collect();
        let y = gaussian_data(&x, true_amp, true_center, true_sigma);

        let node_id = "g0";
        let mut params_map: HashMap<String, ParameterSpec> = HashMap::new();
        params_map.insert(format!("{node_id}.amplitude"), free_param(1.0));
        params_map.insert(
            format!("{node_id}.center"),
            ParameterSpec {
                value: true_center,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: false,
                expr: None,
                scale: None,
            },
        );
        params_map.insert(format!("{node_id}.sigma"), free_param(0.8));

        let mut node_parameters = HashMap::new();
        node_parameters.insert("amplitude".into(), free_param(1.0));
        node_parameters.insert(
            "center".into(),
            ParameterSpec {
                value: true_center,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: false,
                expr: None,
                scale: None,
            },
        );
        node_parameters.insert("sigma".into(), free_param(0.8));

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: node_id.into(),
                model_type: ModelTypeStr::Gaussian,
                parameters: node_parameters.into_iter().collect(),
                dataset_index: None,
                table: None,
            }],
            expr_edges: vec![],
        };

        let make_ds = |label: &str| MeasurementSpec {
            schema_version: None,
            x: vec![x.clone()],
            y: y.clone(),
            sigma: None,
            label: Some(label.into()),
            mask: None,
            nonfinite: None,
            noise: None,
        };

        let options = FitOptionsSpec::default();
        let result = solve_varpro(
            &graph,
            &[make_ds("ds1"), make_ds("ds2")],
            &params_map,
            &options,
        )
        .expect("multi-dataset VarPro must succeed");

        let slices = result
            .dataset_slices
            .expect("dataset_slices must be Some for a 2-dataset fit");
        assert_eq!(slices.len(), 2, "expected 2 slices, one per dataset");
        assert_eq!(slices[0].n_points, n);
        assert_eq!(slices[1].n_points, n);
        assert_eq!(slices[0].n_points_used, Some(n));
        assert_eq!(slices[1].n_points_used, Some(n));
        assert_eq!(result.n_points, Some(2 * n));
        assert_eq!(result.n_points_used, Some(2 * n));
    }
}
