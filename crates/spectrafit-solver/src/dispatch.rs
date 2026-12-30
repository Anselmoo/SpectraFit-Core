//! `fit()` — the public solver entry point and dispatcher.
//!
//! Parses [`FitOptionsSpec::solver`] into a [`Solver`] and routes it: `irls`,
//! `global` and `varpro` dispatch early to their own module/crate, while the
//! Levenberg–Marquardt family (`lm`/`trf`/`geodesic`/`lm-legacy`, and `auto`'s
//! non-VarPro case) runs the shared pre-solve, solve and post-fit path here.
//!
//! Steps (LM-family path):
//!   1. Compile the graph → get `free_keys`
//!   2. Extract initial parameter vector + bounds
//!   3. Evaluate the model *before* optimisation (`init_fit`)
//!   4. Run `LevenbergMarquardt::minimize`
//!   5. Compute post-fit statistics: χ², reduced-χ², R², DOF, AIC, BIC
//!   6. Compute covariance matrix: (J_wᵀ J_w)⁻¹ when σ is user-supplied, else (JᵀJ)⁻¹ · s²
//!      with the residual variance s² of the determined parameters (see `covariance.rs`),
//!      both from a thin SVD of the column-equilibrated weighted Jacobian
//!   7. Assemble and return `FitResultSpec`

use std::cell::RefCell;
use std::collections::HashMap;
use std::ops::ControlFlow;
use std::str::FromStr;

use levenberg_marquardt::LevenbergMarquardt;
use nalgebra::DVector;
use spectrafit_graph::{check_points, evaluate_compiled, CompiledGraph};
use spectrafit_types::{
    CoreError, FitGraphSpec, FitOptionsSpec, FitResultSpec, FitStatistics, JacobianMode,
    MeasurementSpec, ModelNodeSpec, ModelTypeStr, NoiseModel, NoiseModelKind, ObjectiveKind,
    OdeSolveSpec, ParameterSpec, RegularisationSpec, ResultWarningSpec, SpecErrorKind,
    TerminationKind, TerminationReason,
};
use spectrafit_varpro::Effort;

use crate::error::SolverError;
use crate::free_parameters::free_parameters;
use crate::global::{solve_global, solve_global_traced, DeConfig};
use crate::irls::{solve_irls, RobustLoss, WeightFn, DEFAULT_MAX_OUTER_ITER, DEFAULT_TOL_WEIGHTS};
use crate::lm_problem::{compile_scoped, Limited, LmProblem};
use crate::noise_scale::{Pass, Passes, Share};
use crate::postfit::{self, LmSolveOutcome};
use crate::rejecting_tie::Fitted;

/// Flatten one dataset's `dims × points` coordinates into the **point-major**
/// (stride = n_dims) layout the executor's `coord_layout` expects: point `i`
/// occupies `x[i*n_dims .. (i+1)*n_dims]`. For the 1-D case this is exactly
/// `ds.x[0]`, so existing behaviour is unchanged; for n-D it interleaves the
/// per-dimension coordinate rows so a Gaussian2D node receives `[xᵢ, yᵢ]`.
pub(crate) fn point_major_x(ds: &MeasurementSpec) -> Vec<f64> {
    let n_dims = ds.x.len();
    if n_dims == 0 {
        return Vec::new();
    }
    let n_points = ds.x[0].len();
    let mut out = Vec::with_capacity(n_points * n_dims);
    for i in 0..n_points {
        for dim in &ds.x {
            out.push(dim[i]);
        }
    }
    out
}

/// The coordinates of all `datasets` in one vector, each as [`point_major_x`] has it. Its length is known in
/// advance, so it is allocated once.
pub(crate) fn concatenated_x(datasets: &[MeasurementSpec]) -> Vec<f64> {
    match datasets {
        [one] => point_major_x(one),
        _ => {
            let values = datasets
                .iter()
                .map(|ds| ds.x.iter().map(Vec::len).sum::<usize>());
            let mut all = Vec::with_capacity(values.sum());
            datasets.iter().for_each(|ds| all.extend(point_major_x(ds)));
            all
        }
    }
}

/// The `y` of all `datasets` in one vector, allocated once.
pub(crate) fn concatenated_y(datasets: &[MeasurementSpec]) -> Vec<f64> {
    let mut all = Vec::with_capacity(datasets.iter().map(|ds| ds.y.len()).sum());
    datasets.iter().for_each(|ds| all.extend_from_slice(&ds.y));
    all
}

// ---------------------------------------------------------------------------
// Solver dispatch
// ---------------------------------------------------------------------------

/// Every solver [`fit`] can dispatch to, parsed once from
/// [`FitOptionsSpec::solver`]. This enum + [`Solver::parse`] + the single match
/// in [`fit`] is the *one place* that answers "which solvers exist and where
/// does each one run":
///
/// * [`Lm`](Solver::Lm) / [`Trf`](Solver::Trf) / [`Geodesic`](Solver::Geodesic) /
///   [`LmLegacy`](Solver::LmLegacy) — the Levenberg–Marquardt family. All run the
///   shared pre-solve + solve below: the first three on the faer
///   `spectrafit-levenberg-marquardt` core, `LmLegacy` on the nalgebra oracle.
///   TRF differs from LM in one place only: it folds Coleman–Li
///   bound-distance scaling into the damping for parameters with two finite
///   bounds (inert for a one-sided or no bound, where TRF takes LM's steps;
///   see [`lm_strategy`]). Geodesic is LM with Transtrum acceleration.
/// * [`Irls`](Solver::Irls) / [`Global`](Solver::Global) / [`Varpro`](Solver::Varpro)
///   — distinct algorithms that dispatch early to their own module/crate.
/// * [`Nnls`](Solver::Nnls) — the exact solution of a fit that is linear in its free
///   parameters, inside the shared pre-solve and post-fit of the LM family.
/// * [`Auto`](Solver::Auto) — VarPro when the graph is separable, has no finite
///   bound on a free parameter and is untied (see [`graph_prefers_varpro`]),
///   otherwise the faer LM family (`trf`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Solver {
    /// Default faer Levenberg–Marquardt.
    Lm,
    /// nalgebra `levenberg-marquardt` parity oracle.
    LmLegacy,
    /// The faer LM core with Coleman–Li bound-distance scaling of parameters with
    /// two finite bounds; trial points are projected onto the box as in [`Lm`](Solver::Lm).
    Trf,
    /// Geodesic acceleration on the faer LM core.
    Geodesic,
    /// Powell's dogleg trust-region method.
    Dogleg,
    /// Matrix-free Newton-CG (Steihaug–Toint) trust-region method.
    NewtonCg,
    /// Iteratively-reweighted least squares (robust loss).
    Irls(WeightFn),
    /// Differential Evolution (global search).
    Global,
    /// Variable Projection (separable nonlinear least squares).
    Varpro,
    /// Bounded linear least squares, for a fit that is linear in its free parameters.
    Nnls,
    /// Choose from the graph shape at run time.
    Auto,
}

impl Solver {
    /// Parse the `FitOptionsSpec.solver` string.
    ///
    /// Unrecognised strings are rejected rather than silently defaulting to
    /// LM — previously a typo (e.g. `"lmm"`, wrong-case `"Trf"`) silently ran
    /// the LM solver instead of erroring, which could mask a misconfigured
    /// fit with a plausible-looking but unintended result.
    ///
    /// Every name is matched whole. `"irls"` alone stands for `"irls:huber"`; only
    /// after the exact prefix `"irls:"` is the rest read as a weight function, so
    /// `"irlsfoo"` is an unknown solver and `"irls:foo"` or `"irls:"` an unknown
    /// weight function.
    fn parse(s: &str) -> Result<Self, SolverError> {
        match s {
            "lm" => Ok(Solver::Lm),
            "lm-legacy" => Ok(Solver::LmLegacy),
            "trf" => Ok(Solver::Trf),
            "geodesic" | "lm-geodesic" => Ok(Solver::Geodesic),
            "dogleg" => Ok(Solver::Dogleg),
            "newton-cg" | "newton_cg" | "newtoncg" | "steihaug" => Ok(Solver::NewtonCg),
            "global" => Ok(Solver::Global),
            "varpro" => Ok(Solver::Varpro),
            "nnls" => Ok(Solver::Nnls),
            "auto" => Ok(Solver::Auto),
            "irls" => Ok(Solver::Irls(WeightFn::from_str("huber")?)),
            other => {
                let Some(weight) = other.strip_prefix("irls:") else {
                    return Err(SolverError::UnrecognisedSolver(other.to_string()));
                };
                Ok(Solver::Irls(WeightFn::from_str(weight)?))
            }
        }
    }

    /// The name of the solver in `FitOptionsSpec.solver`, the one [`parse`](Self::parse)
    /// lists first.
    pub(crate) const fn name(self) -> &'static str {
        match self {
            Solver::Lm => "lm",
            Solver::LmLegacy => "lm-legacy",
            Solver::Trf => "trf",
            Solver::Geodesic => "geodesic",
            Solver::Dogleg => "dogleg",
            Solver::NewtonCg => "newton-cg",
            Solver::Global => "global",
            Solver::Varpro => "varpro",
            Solver::Nnls => "nnls",
            Solver::Auto => "auto",
            Solver::Irls(WeightFn::Huber(_)) => "irls:huber",
            Solver::Irls(WeightFn::Bisquare(_)) => "irls:bisquare",
            Solver::Irls(WeightFn::Cauchy(_)) => "irls:cauchy",
        }
    }
}

/// The first tied parameter of a graph as `(node, parameter)` — the target of a constraint
/// expression from a graph `expr_edge` OR a per-parameter `Parameter.expr`, the edges
/// first, `None` without ties. VarPro follows a few ties only
/// ([`spectrafit_varpro::unsupported_tie`]), so every check must see BOTH surfaces
/// (checking `expr_edges` alone silently dropped `Parameter.expr` ties).
fn first_tied_target(graph: &FitGraphSpec) -> Option<(String, String)> {
    let edges = graph
        .expr_edges
        .iter()
        .map(|e| (e.target_node.as_str(), &e.target_param));
    let inline = graph.parameter_sets().flat_map(|(id, all)| {
        let tied = all.iter().filter(|(_, p)| p.expr.is_some());
        tied.map(move |(name, _)| (id, name))
    });
    edges
        .chain(inline)
        .next()
        .map(|(node, param)| (node.to_owned(), param.clone()))
}

/// Whether `solver="auto"` should choose VarPro: the graph is separable, no free
/// parameter has a finite bound (amplitudes and background coefficients
/// included; see [`spectrafit_varpro::has_finite_bound`]), there are no tied
/// parameters (via `expr_edges` or `Parameter.expr`),
/// and no peak holds a fixed amplitude with a free shape parameter (an offset that
/// moves with the shape, which the projection cannot express), and no curve moves on a table
/// with an end. A graph with any
/// finite bound is fitted with `trf`.
fn graph_prefers_varpro(graph: &FitGraphSpec) -> bool {
    graph.operators.is_empty()
        && graph.relations.is_empty()
        && first_tied_target(graph).is_none()
        // VarPro takes many such graphs when it is named; `auto` keeps the joint solvers for them.
        && graph.nodes.iter().all(|n| n.dataset_index.is_none())
        && spectrafit_varpro::is_separable(graph)
        && spectrafit_varpro::fixed_amplitude_with_free_shape(graph).is_none()
        && !spectrafit_varpro::has_finite_bound(graph)
        // A trial outside a table has no value, which the projection cannot reject and go on.
        && !graph.nodes.iter().any(|node| crate::table_end::can_leave(graph, node))
}

/// The solver a fit runs, and why.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Route {
    /// Never [`Solver::Auto`].
    pub(crate) solver: Solver,
    pub(crate) reason: &'static str,
}

/// Choose the solver of a fit of `graph` with `options`. The one place that decides it:
/// [`dispatch_solver`] runs what it returns, and `describe` reports it.
///
/// `auto` becomes `varpro` where [`graph_prefers_varpro`] and the Jacobian is analytic, else
/// `trf`. `varpro` differentiates its basis functions through the kernels and has no graph-level
/// residual Jacobian that a forced finite-difference mode could replace.
///
/// # Errors
/// A solver or weight function that does not exist, and an explicit `varpro` for a graph or
/// options it cannot honour: a graph that is not separable; a tie, from an `expr_edge` or a
/// `Parameter.expr`, other than one shape parameter that equals another; a free height in a node of all
/// datasets beside a node of one, since it projects the datasets one by one; an operator, since it solves for the curves of single nodes; a forced
/// finite-difference Jacobian; and a fixed amplitude beside a free shape. For the Poisson objective
/// `varpro`, `nnls`, `irls` and `global`, and `auto` does not choose `varpro`.
/// For every solver but `global`, `auto` included, an option of its search.
/// For a `jacobian_mode` other than the default see [`crate::jacobian_storage::route`].
/// For `nnls` see [`crate::linear::check`]. A forced finite-difference Jacobian with a `kinetic_ode`
/// node, with every solver.
///
/// `correlated` says whether the data have correlated noise. `varpro`, `irls` and `global` refuse it: `varpro`
/// projects independent points, `irls` weights them one by one, and the search of `global` is not tested with
/// such data. `auto` then takes `trf`.
pub(crate) fn route(
    graph: &FitGraphSpec,
    options: &FitOptionsSpec,
    correlated: bool,
) -> Result<Route, SolverError> {
    let named = Solver::parse(&options.solver)?;
    if let Some(option) =
        crate::search_options::search_option(options).filter(|_| named != Solver::Global)
    {
        let solver = named.name();
        return Err(SolverError::SearchOptionUnsupported { option, solver });
    }
    if !options.jacobian_mode.is_dense() {
        return crate::jacobian_storage::route(graph, options, named, correlated);
    }
    if options.jacobian == JacobianMode::FiniteDifference {
        let solved = |node: &&ModelNodeSpec| node.model_type == ModelTypeStr::KineticOde;
        if let Some(node) = graph.nodes.iter().find(solved) {
            return Err(SolverError::OdeFiniteDifferenceUnsupported(node.id.clone()));
        }
    }
    if options.objective == ObjectiveKind::Poisson {
        return match named {
            Solver::Varpro | Solver::Nnls | Solver::Irls(_) | Solver::Global => {
                Err(SolverError::PoissonUnsupported(named.name()))
            }
            Solver::Auto => Ok(Route {
                solver: Solver::Trf,
                reason: "auto: varpro minimises only sums of squares, not the Poisson objective",
            }),
            _ => Ok(Route {
                solver: named,
                reason: "the options name it",
            }),
        };
    }
    let solver = match (named, options.ridge) {
        (Solver::Auto, Some(_)) => Solver::Varpro,
        (Solver::Varpro, _) | (_, None) => named,
        _ => return Err(SolverError::RidgeUnsupported(options.solver.clone())),
    };
    if correlated {
        match solver {
            Solver::Varpro | Solver::Irls(_) | Solver::Global => {
                let solver = solver.name();
                return Err(SolverError::NoiseModelUnsupported { solver });
            }
            Solver::Auto => {
                return Ok(Route {
                    solver: Solver::Trf,
                    reason:
                        "auto: the noise is correlated, and varpro takes the points as independent",
                });
            }
            _ => {}
        }
    }
    if !graph.relations.is_empty() && matches!(solver, Solver::Varpro | Solver::Nnls) {
        return Err(SolverError::RelationsUnsupported(solver.name()));
    }
    match solver {
        Solver::Varpro => {
            if let Some(operator) = graph.operators.first() {
                return Err(SolverError::VarproOperatorsUnsupported(operator.id.clone()));
            }
            if let Some(blocking) = spectrafit_varpro::not_separable(graph) {
                return Err(SolverError::VarproNotSeparable {
                    node: blocking.id.clone(),
                    model: blocking.model_type.as_str(),
                });
            }
            if first_tied_target(graph).is_some() {
                if let Some((node, param)) = spectrafit_varpro::unsupported_tie(graph) {
                    return Err(SolverError::VarproTiesUnsupported { node, param });
                }
            }
            if let Some(node) = spectrafit_varpro::linear_across_datasets(graph) {
                return Err(SolverError::VarproDatasetScopingUnsupported(node));
            }
            if options.jacobian == JacobianMode::FiniteDifference {
                return Err(SolverError::VarproFiniteDifferenceUnsupported);
            }
            if let Some(node) = spectrafit_varpro::fixed_amplitude_with_free_shape(graph) {
                return Err(SolverError::VarproFixedAmplitudeUnsupported(node));
            }
        }
        Solver::Nnls => crate::linear::check(graph, options.jacobian)?,
        Solver::Auto if options.jacobian == JacobianMode::FiniteDifference => {
            return Ok(Route {
                solver: Solver::Trf,
                reason: "auto: a finite-difference Jacobian is asked for, which varpro cannot use",
            });
        }
        Solver::Auto if graph_prefers_varpro(graph) => {
            return Ok(Route {
                solver: Solver::Varpro,
                reason: "auto: the graph is separable, without operators, bounds, ties and per-dataset nodes",
            });
        }
        Solver::Auto if !graph.relations.is_empty() => {
            return Ok(Route {
                solver: Solver::Trf,
                reason:
                    "auto: the graph has a relation between parameters, which varpro cannot keep",
            });
        }
        Solver::Auto => {
            return Ok(Route {
                solver: Solver::Trf,
                reason: "auto: the graph is not separable, or has an operator, a bound, a tie, a \
                         per-dataset node, a fixed amplitude beside a free shape or a curve that \
                         moves on a table with an end",
            });
        }
        _ => {}
    }
    let reason = if solver == named {
        "the options name it"
    } else {
        "auto: only varpro takes a ridge"
    };
    Ok(Route { solver, reason })
}

/// Build the `ParameterSpec` map and run VarPro. Shared by the explicit
/// `solver="varpro"` arm and the `solver="auto"`→VarPro arm. `effort` is set as by
/// [`spectrafit_varpro::solve_varpro_with_noise`].
fn solve_varpro_path(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    noise: &NoiseModel,
    options: &FitOptionsSpec,
    effort: &mut Option<Effort>,
) -> Result<FitResultSpec, CoreError> {
    let mut param_specs: HashMap<String, ParameterSpec> = HashMap::new();
    for node in &graph.nodes {
        for (pname, pspec) in &node.parameters {
            param_specs.insert(format!("{}.{}", node.id, pname), pspec.clone());
        }
    }
    spectrafit_varpro::solve_varpro_with_noise(
        graph,
        datasets,
        noise,
        &param_specs,
        options,
        effort,
    )
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Run a fit of `graph` against `datasets` using the solver named by
/// `options.solver` (see `Solver::parse` for the accepted strings: `lm`,
/// `lm-legacy`, `trf`, `geodesic`, `dogleg`, `newton-cg`, `irls[:weight]`,
/// `global`, `varpro`, `auto`).
///
/// The LM family (`lm`, `lm-legacy`, `trf`, `geodesic`) plus the
/// trust-region methods (`dogleg`, `newton-cg`) and `auto`'s non-VarPro
/// fallback share one pre-solve/solve/post-fit path through this function.
/// `irls`, `global`, and `varpro` are routed to their own modules/crates in
/// `dispatch_solver` and return before that shared path runs.
///
/// Returns a fully populated [`FitResultSpec`] including parameter values,
/// standard errors, covariance matrix, and goodness-of-fit statistics.
///
/// # Errors
/// Returns [`CoreError`] when:
/// - `options.solver` does not parse (unrecognised solver name, or an
///   unrecognised `irls:<weight>` weight-function name) — `Solver::parse`.
/// - The routed non-LM-family solver fails: `irls` (`crate::irls::solve_irls`),
///   `global` (differential evolution), or `varpro` (not separable, tied
///   parameters present, or per-dataset scoping unsupported).
/// - Graph compilation or the initial model evaluation fails (malformed
///   graph, a free-key/parameter lookup miss, or a model evaluation error) —
///   `prepare_lm_pre_solve`.
/// - The LM-family solve itself fails or produces a numerically unusable
///   result (e.g. ill-conditioned Jacobian) that maps to `CoreError::Solver`.
/// - `options.eta` is set alongside `solver="dogleg"` / `"newton-cg"` but is
///   not finite and in `[0.0, 0.25)` — `SolverError::InvalidEta`.
/// - Post-fit assembly fails while re-evaluating the model or its Jacobian
///   at the solution — `postfit::assemble_result`.
///
/// - A limit of `options.budget` is 0, or its `max_nfev` is too small for the
///   first population of `global` ([`SolverError::BudgetTooSmall`]).
///
/// - A dataset is invalid (`CoreError::Input`): a non-finite `x`, `y` or
///   `sigma` value (masked or not), a `sigma` or `mask` of the wrong length,
///   `sigma <= 0` at a used point, every point of a dataset masked, or
///   `nonfinite = "mask"` (reserved), or unequal steps under an operator.
///
/// - The noise of a dataset is given twice or by a covariance matrix that is not positive definite, too close to a
///   singular one, or of a wrong shape, or it is correlated and the solver or an option does not go with that
///   ([`crate::noise`]).
///
/// - `options.objective` is Poisson and the solver, an option or a `sigma` does not go with it, a used
///   point is no count, or no curve that allows the counts was found ([`crate::poisson`]).
///
/// - The fit succeeds with a tied parameter outside its own `min` or `max`
///   ([`SolverError::TiedOutsideLimits`], see `crate::tied_limits`).
///
/// A dataset `mask` (`true` = left out) is applied before any solver runs:
/// the fit runs on the data with the masked points deleted, so every scalar,
/// parameter, standard error and the covariance equal that fit bit for bit,
/// whatever the solver. The per-point arrays then cover all points again
/// (model values at the masked points), `n_points` / `n_points_used` are set
/// and the result echoes the mask in `mask` (see `crate::mask`). A mask that
/// leaves out no point changes nothing: the result is that of the request
/// without it.
///
/// A result whose stationarity record says that its end point is not stationary
/// keeps its values and statistics and reports no standard error and no covariance.
/// So does one that stopped where the model reacts to no free parameter; its
/// termination is `not_converged` (see `crate::flat_region`).
///
/// After the solver path has finished, the derived quantities (height, area,
/// FWHM with delta-method standard errors) are computed once from the final
/// result and stored in [`FitResultSpec::derived`].
pub fn fit(
    graph: &FitGraphSpec,
    mut datasets: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
) -> Result<FitResultSpec, CoreError> {
    check_budget(options)?;
    check_ridge(options)?;
    let poisson = options.objective == ObjectiveKind::Poisson;
    let searches = crate::search_options::search_option(options).is_some();
    let correlated = crate::noise::is_correlated(&datasets);
    let in_parts = !options.jacobian_mode.is_dense();
    if poisson || searches || correlated || in_parts || !graph.relations.is_empty() {
        route(graph, options, correlated)?;
    }
    crate::search_options::check_search_options(graph, options)?;
    if poisson {
        let with_sigma = datasets.iter().any(|ds| ds.sigma.is_some());
        let with_noise = datasets.iter().any(|ds| ds.noise.is_some());
        crate::poisson::check_options(options, with_sigma, with_noise)?;
    }
    let influence = options.return_leverage || options.return_jacobian;
    if influence {
        let n_free = CompiledGraph::compile(graph)?.free_keys.len();
        let n_points = datasets.iter().map(|ds| ds.y.len()).sum();
        crate::leverage::check(options, n_free, n_points, correlated)?;
    }
    crate::mask::validate(&datasets)?;
    let correlation = crate::noise::accept(&mut datasets).map_err(CoreError::from)?;
    if poisson {
        crate::poisson::check_counts(&datasets)?;
    }
    let axes: Vec<&[f64]> = datasets
        .iter()
        .map(|ds| ds.x.first().map_or(&[][..], Vec::as_slice))
        .collect();
    let graph = &*spectrafit_graph::resolve_operators(graph, &axes)?;
    // After the operators: a kernel reads a table also beyond the ends of the data.
    let lowered = spectrafit_graph::lower_relations(graph)?;
    check_tables(lowered.as_ref().map_or(graph, |l| &l.graph), &datasets)?;
    // A copy of the data for the checks of the end point: the resolution check with its
    // one restart and the one for a flat region.
    let kept = crate::resolution::applies(graph).then(|| datasets.clone());
    let measured = influence.then(|| datasets.clone());
    let without_model = datasets_without_model(graph, datasets.len());
    let (mut result, extent) = fit_unchecked(graph, datasets, options)?;
    // A stationary budget stop keeps the standard errors of its derived
    // quantities. Not for `irls` or a fit with estimated noise scales: its weights
    // may still be moving, and its covariance with them. Not for a result of
    // the restart below either: the guards would need its start graph.
    let mut sound_budget_stop = !matches!(Solver::parse(&options.solver)?, Solver::Irls(_))
        && !has_estimated_scales(&result)
        && postfit::is_sound_budget_stop(graph, &extent, &result);
    if let Some(datasets) = kept.as_ref().filter(|_| sound_budget_stop) {
        sound_budget_stop = crate::resolution::unresolved(graph, datasets, &result).is_empty()
            && !crate::lost_peak::is_lost(graph, datasets, &result);
    }
    // Only a reported success is restarted: the trap is a false success, and a
    // failed result already says that it failed.
    if let Some(datasets) = kept.as_ref().filter(|_| result.success) {
        let flagged = crate::resolution::unresolved(graph, datasets, &result);
        if !flagged.is_empty() {
            let start = crate::resolution::restart_graph(graph, &flagged);
            let restart = match start.zip(options_after(options, &result)) {
                Some((start, options)) => {
                    let restarted = fit_unchecked(&start, datasets.clone(), &options);
                    usable_restart(restarted, has_estimated_scales(&result))?.map(|(r, _)| {
                        let still = crate::resolution::unresolved(&start, datasets, &r);
                        (r, still)
                    })
                }
                None => None,
            };
            result = crate::resolution::pick(result, &flagged, restart);
        }
    }
    if let Some(datasets) = &kept {
        crate::flat_region::refuse(graph, datasets, options, &mut result);
        crate::lost_peak::refuse(graph, datasets, &mut result);
        crate::lost_dataset::refuse(graph, datasets, &mut result);
    }
    crate::tied_limits::refuse(graph, &mut result)?;
    if let Some(datasets) = &kept {
        crate::table_end::name(graph, datasets, options, &mut result);
    }
    postfit::withhold_errors_unless_stationary(&mut result);
    if let Some(ridge) = options.ridge {
        postfit::withhold_errors(&mut result);
        result.regularisation = Some(RegularisationSpec { ridge });
    }
    postfit::name_rank_deficiency(&mut result);
    crate::minima::finish(options, &mut result);
    let t0 = std::time::Instant::now();
    crate::derived::attach_derived(graph, sound_budget_stop, &mut result);
    crate::tied_stderr::attach_tied_stderr(graph, &mut result);
    if let Some(datasets) = &measured {
        crate::leverage::attach(graph, datasets, options, &mut result)?;
    }
    if let Some(correlation) = correlation {
        correlation.report(&mut result);
    }
    let without_model = ResultWarningSpec::datasets_without_model(&without_model);
    result.warnings.extend(without_model);
    result.operators = spectrafit_graph::operator_runs(graph);
    result.ode_solves = ode_solves(graph);
    result.diagnostics_unavailable = result.unavailable_statistics();
    if profiled() {
        eprintln!(
            "[spectrafit-profile] derived={:.3}ms n_derived={}",
            t0.elapsed().as_secs_f64() * 1e3,
            result.derived.len()
        );
    }
    Ok(result.named())
}

/// The indices of the datasets, out of `n_datasets`, that no node of `graph` describes. A node without a
/// `dataset_index` describes all of them.
fn datasets_without_model(graph: &FitGraphSpec, n_datasets: usize) -> Vec<usize> {
    let described = |dataset: usize| {
        let mut nodes = graph.nodes.iter().map(|node| node.dataset_index);
        nodes.any(|index| index.is_none_or(|index| index == dataset))
    };
    (0..n_datasets).filter(|&d| !described(d)).collect()
}

/// The solver and the tolerances of every `kinetic_ode` node, as the engine reads them.
fn ode_solves(graph: &FitGraphSpec) -> Vec<OdeSolveSpec> {
    let lowered = spectrafit_graph::lower(graph);
    let of_node = |node: &ModelNodeSpec| {
        let value = |name: &str| node.parameters.get(name).map(|p| p.value);
        Some(OdeSolveSpec {
            node: node.id.clone(),
            solver: spectrafit_models::kinetic_ode::solver_id()?.to_owned(),
            rtol: value("rtol")?,
            atol: value("atol")?,
        })
    };
    let nodes = lowered.graph().nodes.iter();
    nodes
        .filter(|node| node.model_type == ModelTypeStr::KineticOde)
        .filter_map(of_node)
        .collect()
}

/// Refuse a start at which a model has no value: a point outside the table of a `reference` node, masked
/// points included, since the per-point arrays of the result hold the model at all of them, or
/// rates of a kinetic scheme that give no sum of decays.
///
/// # Errors
/// [`CoreError::OutOfTable`] with the first such point, [`CoreError::Spec`] for the rates, and the
/// errors of the graph.
fn check_tables(graph: &FitGraphSpec, datasets: &[MeasurementSpec]) -> Result<(), CoreError> {
    if !graph.nodes.iter().any(ModelNodeSpec::may_lack_a_value) {
        return Ok(());
    }
    let cg = compile_scoped(graph, datasets)?;
    let mut values = crate::bounds::start_values(graph, &cg.free_keys);
    // A tie that fails here is an error of its own, raised where the solver starts.
    if cg.tied_plan.apply_reporting(&mut values).is_some() {
        return Ok(());
    }
    check_tables_at(&cg, &values, datasets)
}

/// Refuse data with a point outside the table of a `reference` node at `values`.
///
/// # Errors
/// As [`check_tables`].
pub(crate) fn check_tables_at(
    cg: &CompiledGraph,
    values: &HashMap<String, f64>,
    datasets: &[MeasurementSpec],
) -> Result<(), CoreError> {
    let nodes: Vec<Vec<f64>> = (0..cg.nodes.len())
        .map(|i| cg.node_params(i, values))
        .collect::<Result<_, _>>()?;
    let x: Vec<f64> = datasets.iter().flat_map(point_major_x).collect();
    check_points(cg, &nodes, &x)
}

/// The model at the start values `values` as the request states them. With a node that may lack a value
/// the ties are evaluated first: the stated value of a tied shift is no place on the table.
pub(crate) fn evaluate_start(
    graph: &FitGraphSpec,
    cg: &CompiledGraph,
    values: &HashMap<String, f64>,
    x: &[f64],
) -> Result<Vec<f64>, CoreError> {
    if cg.tied_plan.is_empty() || !graph.nodes.iter().any(ModelNodeSpec::may_lack_a_value) {
        return evaluate_compiled(cg, values, x);
    }
    let mut values = values.clone();
    cg.tied_plan.apply_reporting(&mut values);
    evaluate_compiled(cg, &values, x)
}

/// Refuse a budget with a limit of 0.
///
/// # Errors
/// [`SolverError::InvalidBudget`] naming the limit.
pub(crate) fn check_budget(options: &FitOptionsSpec) -> Result<(), SolverError> {
    let budget = options.budget.unwrap_or_default();
    match (budget.max_iter, budget.max_nfev) {
        (Some(0), _) => Err(SolverError::InvalidBudget("max_iter")),
        (_, Some(0)) => Err(SolverError::InvalidBudget("max_nfev")),
        _ => Ok(()),
    }
}

/// Largest penalty accepted. Within a factor of 10 of the largest double the
/// normal equations overflow, and the fit ends in a height that is not a number.
const MAX_RIDGE: f64 = 1e300;

/// Refuse a penalty that is not above 0 and at most [`MAX_RIDGE`].
///
/// # Errors
/// [`SolverError::InvalidRidge`] with the number.
pub(crate) fn check_ridge(options: &FitOptionsSpec) -> Result<(), SolverError> {
    match options.ridge {
        Some(ridge) if !(ridge > 0.0 && ridge <= MAX_RIDGE) => {
            Err(SolverError::InvalidRidge(ridge))
        }
        _ => Ok(()),
    }
}

/// Refuse an `eta` at which the trust region would never shrink for a rejected step.
///
/// # Errors
/// [`SolverError::InvalidEta`] outside `[0.0, 0.25)`.
pub(crate) fn check_eta(options: &FitOptionsSpec) -> Result<(), SolverError> {
    match options.eta {
        Some(eta) if !(eta.is_finite() && (0.0..0.25).contains(&eta)) => {
            Err(SolverError::InvalidEta(eta))
        }
        _ => Ok(()),
    }
}

/// `options` with what the fit behind `first` left of their budget, `None` when nothing is
/// left. A fit of several passes reports the counts of the last one only, so with a
/// budget nothing counts as left after it.
fn options_after(options: &FitOptionsSpec, first: &FitResultSpec) -> Option<FitOptionsSpec> {
    let mut options = options.clone();
    if let Some(budget) = options.budget {
        let several = matches!(
            Solver::parse(&options.solver),
            Ok(Solver::Irls(_) | Solver::Global) | Err(_)
        ) || has_estimated_scales(first);
        let used = first.n_func_evals.filter(|_| !several)?;
        options.budget = Some(budget.after(used, first.n_iter)?);
    }
    Some(options)
}

/// The outcome of a restart, or `None` when its error says nothing about the
/// first fit: a refused noise scale when the first fit has one
/// (`has_scales`), or a restart that cannot start at the raised width
/// ([`start_failure`]).
///
/// # Errors
/// Any other error of the restart.
fn usable_restart<T>(
    restarted: Result<T, CoreError>,
    has_scales: bool,
) -> Result<Option<T>, CoreError> {
    match restarted {
        Err(CoreError::Input(_)) if has_scales => Ok(None),
        Err(e) if start_failure(&e).is_some() => Ok(None),
        outcome => outcome.map(Some),
    }
}

/// Whether the fit behind `result` estimated a noise scale per dataset.
fn has_estimated_scales(result: &FitResultSpec) -> bool {
    result
        .noise_model
        .is_some_and(|kind| kind.has_estimated_scales())
}

/// [`fit`] without the resolution check and the derived quantities, with the
/// extent of the points it used. The relations of `graph` are kept, and the result is one in its
/// parameters, at a minimum within the limits as far as [`leave_corners`] can tell.
fn fit_unchecked(
    graph: &FitGraphSpec,
    datasets: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
) -> Result<(Fitted, postfit::DataExtent), CoreError> {
    let Some(lowered) = spectrafit_graph::lower_relations(graph)? else {
        return fit_masked(graph, datasets, options);
    };
    let (mut result, extent) = fit_masked(&lowered.graph, datasets.clone(), options)?;
    let masked = crate::mask::MaskedRequest::new(&datasets);
    let used = masked.as_ref().map_or(&datasets, |r| &r.compacted);
    crate::relations::report(graph, &lowered, used, &mut result)?;
    let result = leave_corners(graph, &datasets, used, options, result)?;
    Ok((result, extent))
}

/// Most restarts from a corner of the limits.
const MAX_CORNERS: usize = 10;

/// `result`, or that of a restart when `result` ended where limits of relations and bounds meet and a step along
/// them still lowers the misfit ([`crate::relation_corners`]). A success that no restart leads away from
/// is taken back. `used` are the points of `datasets` that no mask leaves out.
///
/// The counters and the history are those of the last run; `init_fit` stays that of the first.
fn leave_corners(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    used: &[MeasurementSpec],
    options: &FitOptionsSpec,
    mut result: Fitted,
) -> Result<Fitted, CoreError> {
    let solver = Solver::parse(&options.solver)?;
    let robust = match solver {
        Solver::Irls(weight_fn) => Some(weight_fn),
        _ => None,
    };
    let mut options = options.clone();
    for restarts in 0..=MAX_CORNERS {
        let Some(way) = crate::relation_corners::find(graph, used, robust, &result)? else {
            break;
        };
        let left = options_after(&options, &result).filter(|_| result.success);
        let start = way.start.as_ref().filter(|_| restarts < MAX_CORNERS);
        let next = match start.zip(left) {
            Some((start, left)) => {
                options = left;
                if solver == Solver::Global {
                    // The search is done; its refinements are fits with `lm`.
                    options = crate::search_options::refinement_options(&options);
                }
                let Some(lowered) = spectrafit_graph::lower_relations(start)? else {
                    break;
                };
                let restarted = fit_masked(&lowered.graph, datasets.to_vec(), &options);
                match usable_restart(restarted, has_estimated_scales(&result))? {
                    Some((mut next, _)) => {
                        crate::relations::report(graph, &lowered, used, &mut next)?;
                        Some(next)
                    }
                    None => None,
                }
            }
            None => None,
        };
        let misfit = crate::resolution::misfit;
        // The robust loss is no number of a result, but the start lies below the end point by its measure.
        let better = |next: &FitResultSpec| robust.is_some() || misfit(next) <= misfit(&result);
        match next.filter(|next| next.success && better(next)) {
            Some(mut next) => {
                next.init_fit = std::mem::take(&mut result.init_fit);
                next.n_de_generations = result.n_de_generations;
                next.rng = result.rng.take();
                next.global_algorithm = result.global_algorithm;
                next.minima = std::mem::take(&mut result.minima);
                result = next;
            }
            None => {
                crate::relation_corners::refuse(&mut result, &way);
                break;
            }
        }
    }
    Ok(result)
}

/// Fit a graph without relations that are still to be kept, to the points that no mask leaves out.
fn fit_masked(
    graph: &FitGraphSpec,
    datasets: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
) -> Result<(Fitted, postfit::DataExtent), CoreError> {
    let masked = crate::mask::MaskedRequest::new(&datasets);
    let used = masked.as_ref().map_or(&datasets, |r| &r.compacted);
    let extent = postfit::DataExtent::of(used);
    let result = match &masked {
        None => fit_core(graph, crate::mask::strip_masks(datasets), options)?,
        Some(request) => {
            drop(datasets);
            let (mut result, start) = fit_core_traced(graph, request.compacted.clone(), options)?;
            request.expand(graph, start.as_ref().unwrap_or(graph), &mut result)?;
            result
        }
    };
    Ok((result, extent))
}

/// Whether a `SPECTRAFIT_PROFILE` value switches profiling on: set, not
/// empty and not `"0"`.
fn profile_enabled(value: Option<&str>) -> bool {
    value.is_some_and(|v| v != "0" && !v.is_empty())
}

/// Whether `SPECTRAFIT_PROFILE` asks for the times of a fit on stderr.
pub(crate) fn profiled() -> bool {
    profile_enabled(std::env::var("SPECTRAFIT_PROFILE").ok().as_deref())
}

/// With `SPECTRAFIT_PROFILE`, print the time since `started`, that of a whole call for `fits` fits without the reading of
/// the request and the writing of the result.
pub(crate) fn print_engine_time(started: std::time::Instant, fits: usize) {
    if profiled() {
        let engine = started.elapsed().as_secs_f64() * 1e3;
        eprintln!("[spectrafit-profile] engine={engine:.3}ms fits={fits}");
    }
}

/// [`fit_core`] that also returns the graph holding the start values of the
/// solver run behind the result's `init_fit`: the refined graph of the global
/// search for `solver = "global"`, `None` (the request's graph) otherwise.
fn fit_core_traced(
    graph: &FitGraphSpec,
    datasets: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
) -> Result<(Fitted, Option<FitGraphSpec>), CoreError> {
    if Solver::parse(&options.solver)? == Solver::Global {
        faer::set_global_parallelism(faer::Par::Seq);
        crate::mask::require_unmasked(&datasets)?;
        let (result, start) = solve_global_traced(graph, datasets, options, de_config(options))?;
        return Ok((result, Some(start)));
    }
    fit_core(graph, datasets, options).map(|r| (r, None))
}

/// The DE configuration of `solver = "global"`: `max_iter` of the budget, or
/// `max_iterations` without one, as the limit of the generations (the default 100 when it is
/// 0), defaults otherwise.
fn de_config(options: &FitOptionsSpec) -> DeConfig {
    // Honour the caller's iteration budget: map `max_iterations` onto the
    // number of DE generations. Without this the 500-generation budget the
    // benchmark passes for pathological cases was silently dropped and DE
    // ran with the 100-generation default.
    let limit = options.budget.and_then(|b| b.max_iter);
    let generations = limit.unwrap_or(options.max_iterations);
    DeConfig {
        max_gen: if generations > 0 {
            generations as usize
        } else {
            DeConfig::default().max_gen
        },
        ..DeConfig::default()
    }
}

/// [`fit`] without the derived quantities: the solver path alone. The `irls`
/// and `global` drivers call this for their inner fits, so the derived
/// quantities are computed once, from the result `fit` finally returns.
///
/// Masks are applied by [`fit`]; a masked dataset here is refused
/// (`InputError::MaskNotApplied`), never ignored.
pub(crate) fn fit_core(
    graph: &FitGraphSpec,
    datasets: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
) -> Result<Fitted, CoreError> {
    fit_core_reporting(graph, graph, datasets, options)
}

/// [`fit_core`] that solves on `graph` and reports against `request`, the
/// graph the caller asked for: the reported `min`/`max`, the `at_bound`
/// flags, the covariance held at a bound and the stationarity gate use the
/// bounds of `request` only. `global` refines inside a search box that
/// tightens every unbounded side of the request; that box stays internal.
/// `graph` and `request` must differ in parameter values and bounds only,
/// and `options.solver` must be of the LM family (the other solvers report
/// against `graph`).
///
/// When datasets need a noise scale of their own ([`NoiseModel::estimates_scales`]) this
/// is where it is estimated, by repeating the fit ([`crate::noise_scale::settle`]), the one
/// place for every solver but two. `irls` updates them with its robust weights ([`crate::robust_noise`]);
/// `global` comes back here with each of its refinements.
///
/// # Errors
/// The refusals of the scale estimate, and the errors of the solver.
pub(crate) fn fit_core_reporting(
    graph: &FitGraphSpec,
    request: &FitGraphSpec,
    datasets: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
) -> Result<Fitted, CoreError> {
    crate::mask::require_unmasked(&datasets)?;
    // Run faer's dense kernels serially for the whole fit (solve loop AND the
    // post-fit covariance/condition-number). Our matrices are skinny (p ≲ 150),
    // so faer's default Rayon dispatch costs more in thread-pool wake-up
    // (~30–50 µs per matmul) than the arithmetic itself — measured ~4–6×
    // slowdown overall, ~4.7× on a 50k×3 fit, including the n×p post-fit
    // Gram/SVD. What pays off in parallel are larger units: a block of points of a
    // large curve, an FD Jacobian column, a batch item.
    //
    // THIS IS THE ONLY SITE that sets faer's global parallelism. The LM and
    // trust-region drivers each used to set it again on entry to their own
    // `minimize`/`minimize_tr`; setting one process-global three times from
    // three crates made the effective policy depend on call order and left the
    // drivers quietly mutating global state their doc comments never mentioned.
    // Ownership now sits here, at the one place that already owns the whole
    // fit — faer is solver-internal in this workspace, so a single global
    // policy set at the fit boundary is safe.
    faer::set_global_parallelism(faer::Par::Seq);

    // ── 0. Solver dispatch ───────────────────────────────────────────────────
    // Route the non-LM-family solvers to their own module/crate; the LM family
    // (Lm/LmLegacy/Trf/Geodesic, and Auto's non-VarPro case) falls through to the
    // shared pre-solve + solve below.

    let solver = Solver::parse(&options.solver)?;
    let estimates = match solver {
        Solver::Irls(_) | Solver::Global => false,
        _ => NoiseModel::estimates_scales(&datasets, options.noise_scale),
    };
    if options.objective == ObjectiveKind::Poisson {
        return fit_pass(graph, request, &datasets, &NoiseModel::poisson(), options).result;
    }
    crate::jacobian_storage::check_data(graph, options, &datasets)?;
    if !estimates {
        let noise = NoiseModel::of(&datasets);
        return fit_pass(graph, request, &datasets, &noise, options).result;
    }
    let n_free = CompiledGraph::compile(graph)?.free_keys.len();
    let passes = passes(request, &datasets, options, n_free);
    crate::noise_scale::settle(graph, &datasets, passes)
}

/// The passes of the solver of `options` for the loop over the noise scales, each a [`fit_pass`].
fn passes<'a>(
    request: &'a FitGraphSpec,
    datasets: &'a [MeasurementSpec],
    options: &'a FitOptionsSpec,
    n_free: usize,
) -> Passes<impl FnMut(&FitGraphSpec, &NoiseModel, Share) -> Pass + 'a> {
    let pass = move |start: &FitGraphSpec, noise: &NoiseModel, share: Share| {
        let options = FitOptionsSpec {
            max_iterations: share.max_iterations,
            budget: share.budget,
            ..options.clone()
        };
        fit_pass(start, request, datasets, noise, &options)
    };
    Passes::new(options.max_iterations, n_free, pass).within(options.budget)
}

/// One complete fit at the noise levels of `noise`, from the start values of `graph` and
/// reported against `request` (see [`fit_core_reporting`]), with what it cost when the result
/// does not say.
fn fit_pass(
    graph: &FitGraphSpec,
    request: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    noise: &NoiseModel,
    options: &FitOptionsSpec,
) -> Pass {
    let mut effort = None;
    let solver = match dispatch_solver(graph, datasets, noise, options, &mut effort) {
        ControlFlow::Break(result) => return Pass { result, effort },
        ControlFlow::Continue(solver) => solver,
    };
    let data = FitData {
        datasets,
        noise,
        levels: noise.levels(datasets),
        robust: None,
    };
    let solved = solve_lm_family(solver, graph, request, data, options);
    Pass {
        result: solved.map(|(result, _)| result),
        effort,
    }
}

/// What an LM-family solve reads of the data besides `x` and `y`.
struct FitData<'a> {
    /// The caller's datasets, whose σ the statistics use.
    datasets: &'a [MeasurementSpec],
    /// Their noise model, with the estimated scales of the fit if it has any.
    noise: &'a NoiseModel,
    /// What the residual of each point is divided by: the levels of `noise`, or for
    /// `irls` the σ that carry the robust weights. A Poisson fit sets its own.
    levels: Vec<f64>,
    /// The loss whose covariance the result reports, `None` for a least-squares fit.
    robust: Option<RobustLoss>,
}

/// One weighted `lm` pass of `irls`, with the end point its stationarity gate
/// measured. The σ of `weighted` carry the robust weights; `datasets` are the
/// caller's, whose σ the reported statistics use, and `noise` their noise model.
///
/// With `robust` set (data without σ) the σ of `weighted` are the robust
/// weights `1/√w_i`, not noise levels, and the covariance is Huber's for that
/// loss (see [`postfit::PostfitInputs::robust`]). The mask check and faer's
/// serial mode are those of [`fit_core_reporting`], repeated for callers that
/// do not come through it. `options.solver` is not read.
pub(crate) fn fit_irls_pass(
    graph: &FitGraphSpec,
    weighted: &[MeasurementSpec],
    datasets: &[MeasurementSpec],
    noise: &NoiseModel,
    options: &FitOptionsSpec,
    robust: Option<RobustLoss>,
) -> Result<(Fitted, postfit::EndPoint), CoreError> {
    crate::mask::require_unmasked(weighted)?;
    faer::set_global_parallelism(faer::Par::Seq);
    let data = FitData {
        datasets,
        noise,
        levels: NoiseModel::of(weighted).levels(weighted),
        robust,
    };
    solve_lm_family(Solver::Lm, graph, graph, data, options)
}

/// The shared pre-solve, solve and result assembly of the LM family, with the
/// end point the stationarity gate measured. `request` is the graph the result
/// is reported against ([`fit_core_reporting`]); `data` says what the fit minimises
/// and what the statistics are formed from ([`FitData`]).
fn solve_lm_family(
    solver: Solver,
    graph: &FitGraphSpec,
    request: &FitGraphSpec,
    data: FitData<'_>,
    options: &FitOptionsSpec,
) -> Result<(Fitted, postfit::EndPoint), CoreError> {
    let FitData {
        datasets,
        noise,
        levels,
        robust,
    } = data;
    // ── 1/2/3/6/7. Compile the graph, collect free-param specs, evaluate the
    // initial model, and build the index-based node-param buffers ───────────
    let LmPreSolve {
        cg,
        free_keys,
        all_params,
        bounds,
        scales,
        x_all,
        y_all,
        init_fit,
        init_params,
        node_param_bufs,
        free_to_node_param,
        tied_to_node_param,
    } = prepare_lm_pre_solve(graph, datasets)?;

    // ── 8. Construct problem ─────────────────────────────────────────────────
    let plan = crate::jacobian_storage::plan(options, &cg)?;
    let jacobian_values = match plan {
        None => y_all.len() * free_keys.len(),
        Some(_) => 0,
    };
    let problem = LmProblem {
        compiled: &cg,
        free_keys: free_keys.clone(),
        bounds: bounds.clone(),
        all_params: all_params.clone(),
        node_param_bufs,
        free_to_node_param,
        tied_to_node_param,
        x_concat: x_all.clone(),
        y_concat: y_all.clone(),
        params: init_params,
        scales: scales.clone(),
        sigma: levels,
        whitening: noise.whitening().cloned(),
        jacobian_mode: options.jacobian,
        residual_buf: RefCell::new(vec![0.0; y_all.len()]),
        // One Jacobian row per data point (residual), not per coordinate: size by
        // the point count (y_all.len()), which equals x_all.len() only in 1-D.
        jacobian_buf: RefCell::new(vec![0.0; jacobian_values]),
        plan,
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
    };

    // ── 4/8. Initialise tied parameters and run the LM-family solve ──────────
    let poisson = noise.kind() == NoiseModelKind::Poisson;
    let outcome = if poisson {
        crate::poisson::solve_poisson(problem, solver, options)?
    } else {
        run_lm_solve(problem, solver, options, free_keys.len(), y_all.len())?
    };

    let tie = take_rejecting_tie(&outcome.result_problem, solver);

    // ── 5/6/7. Post-fit statistics, covariance, and result assembly ──────────
    let (mut result, end_point) = postfit::assemble_result(
        outcome,
        postfit::PostfitInputs {
            cg: &cg,
            graph: request,
            datasets,
            x_all: &x_all,
            y_all: &y_all,
            robust,
            noise,
            tolerance: options.effective_tolerance(),
        },
        init_fit,
    )?;
    if poisson {
        crate::poisson::withhold_at_the_limit(&mut result, &end_point);
    }
    Ok((Fitted::new(result, tie), end_point))
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

/// Run the solver [`route`] chooses when it is not part of the LM family. Step 0 of
/// [`fit`]'s sequence. `noise` holds the noise levels of the pass; `irls` and `global`, which
/// manage their own, are only handed one without estimated scales.
///
/// Returns [`ControlFlow::Break`] with the final `Result<FitResultSpec, CoreError>` for
/// `Irls` / `Global` / `Varpro` and for a refusal of [`route`], and
/// [`ControlFlow::Continue`] with the solver for the LM family, which goes on to the
/// shared pre-solve and solve. `effort` is set by VarPro only ([`solve_varpro_path`]).
fn dispatch_solver(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    noise: &NoiseModel,
    options: &FitOptionsSpec,
    effort: &mut Option<Effort>,
) -> ControlFlow<Result<Fitted, CoreError>, Solver> {
    let correlated = noise.whitening().is_some();
    let solver = match route(graph, options, correlated) {
        Ok(routed) => routed.solver,
        Err(e) => return ControlFlow::Break(Err(e.into())),
    };
    match solver {
        Solver::Irls(weight) => {
            ControlFlow::Break(solve_irls(
                graph,
                datasets.to_vec(),
                options,
                weight,
                DEFAULT_MAX_OUTER_ITER,
                // The IRLS weight-convergence tolerance is its own constant, not
                // `options.tolerance` (the LM cost/step/gradient tolerance) — see
                // `DEFAULT_TOL_WEIGHTS`.
                DEFAULT_TOL_WEIGHTS,
            ))
        }
        Solver::Global => {
            let config = de_config(options);
            ControlFlow::Break(solve_global(graph, datasets.to_vec(), options, config))
        }
        // Through the guarded tail, also when `auto` chose it, so that both report the same
        // verdict. Never call `solve_varpro_path` here: it skips `finalize_varpro_result`.
        Solver::Varpro => {
            let fitted = run_varpro_guarded(graph, datasets, noise, options, effort);
            ControlFlow::Break(fitted.map(Fitted::from))
        }
        Solver::Lm
        | Solver::LmLegacy
        | Solver::Trf
        | Solver::Geodesic
        | Solver::Dogleg
        | Solver::NewtonCg
        | Solver::Nnls
        | Solver::Auto => ControlFlow::Continue(solver),
    }
}

/// Bundle of everything the shared LM-family pre-solve step produces (steps
/// 1/2/3/6/7 of [`fit`]'s sequence: compile the graph, collect free-parameter
/// specs, evaluate the initial model, and build the index-based node-param
/// buffers). [`fit`] destructures this into the same flat local bindings the
/// original inline code used, so field names mirror the original variable
/// names exactly.
struct LmPreSolve {
    /// Compiled DAG (step 1), including `dataset_offsets` for simultaneous
    /// multi-dataset ("global analysis") fits.
    cg: CompiledGraph,
    /// `"node_id.param_name"` for every free parameter, canonical order.
    free_keys: Vec<String>,
    /// All parameters (free + fixed), keyed by `"node_id.param_name"`.
    all_params: HashMap<String, f64>,
    /// `(min, max)` bounds per free parameter.
    bounds: Vec<(f64, f64)>,
    /// Per-free-parameter `Parameter.scale` factors (identity when unset).
    scales: Vec<f64>,
    /// Point-major concatenated x across all datasets.
    x_all: Vec<f64>,
    /// Concatenated y across all datasets.
    y_all: Vec<f64>,
    /// The model evaluated at the initial parameters, before optimisation.
    init_fit: Vec<f64>,
    /// Initial free-parameter vector in the optimiser's scaled working units.
    init_params: DVector<f64>,
    /// Per-node parameter buffers (fixed pre-filled, free updated in-place).
    node_param_bufs: Vec<Vec<f64>>,
    /// free-param index → `(node_idx, param_pos)`.
    free_to_node_param: Vec<(usize, usize)>,
    /// tied-target index → `(node_idx, param_pos)`.
    tied_to_node_param: Vec<(usize, usize)>,
}

/// Compile `graph`, collect free-parameter specs, evaluate the initial model,
/// and build the index-based node-param buffers — steps 1/2/3/6/7 of [`fit`]'s
/// sequence, extracted verbatim from the original inline code (including the
/// `Parameter.scale` wiring doc comment and its `debug_assert_eq!`).
fn prepare_lm_pre_solve(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
) -> Result<LmPreSolve, CoreError> {
    // ── 1. Compile graph ────────────────────────────────────────────────────
    let mut cg = CompiledGraph::compile(graph)?;
    // Per-dataset point boundaries (cumulative, len = n_datasets + 1) so the
    // executor can scope a node with `dataset_index = Some(i)` to dataset i's
    // contiguous point-range — the primitive for simultaneous multi-dataset
    // ("global analysis") fits. Left as the single-range no-op for one dataset.
    cg.dataset_offsets = {
        let mut offs = Vec::with_capacity(datasets.len() + 1);
        let mut acc = 0usize;
        offs.push(0);
        for ds in datasets {
            acc += ds.y.len();
            offs.push(acc);
        }
        offs
    };
    let free_keys = cg.free_keys.clone();

    // ── 2/3. All-param flat map + initial values/bounds/scales for free params ─
    let (all_params, init_vals, bounds, scales) = start_of_the_fit(graph, &cg)?;

    let init_vals_clone = init_vals.clone();
    // The solver optimises the scaled working variable θ'_i = θ_i / s_i, so its
    // starting point is the physical initial value divided by the scale factor
    // (a no-op when s_i = 1.0). A start outside its box is projected onto it
    // (clamped to [min, max]), the same point `node_param_bufs` is seeded with
    // below, so the solver's first parameter vector and the model it evaluates
    // agree. Before, the vector kept the raw start while the model saw the
    // clamped one, and the first rejected trial restored the raw start through
    // the reflection of `set_params` (0 below min 1.2 became 2.4): the driver
    // then compared every trial against the cost of a point it was no longer
    // at, rejected them all and stopped after 0 iterations. A start inside the
    // box is unchanged bit for bit. `init_fit` stays the model at the start
    // as given.
    let init_params = DVector::from_vec(
        init_vals
            .iter()
            .zip(&bounds)
            .zip(scales.iter())
            .map(|((&v, &(lo, hi)), &s)| v.clamp(lo, hi) / s)
            .collect::<Vec<f64>>(),
    );

    // ── 5. Concatenated x and y for all datasets (cached in the problem) ────
    // Point-major (stride = n_dims) so the executor reads each point's full
    // coordinate; 1-D reduces to the old per-dataset `ds.x[0]` concatenation.
    let x_all = concatenated_x(datasets);
    let y_all = concatenated_y(datasets);

    // ── 6. Evaluate initial model (before optimisation) ─────────────────────
    let init_fit = evaluate_start(graph, &cg, &all_params, &x_all)?;

    // ── 7. Build index-based node param buffers ──────────────────────────────
    let node_param_bufs = build_node_param_buffers(&cg, &all_params, &bounds, &init_vals_clone);
    let free_to_node_param = cg.free_slots.clone();
    let tied_to_node_param = cg.tied_slots.clone();

    // ── 7b. Per-parameter scale normalization (Parameter.scale → LM step) ─────
    //
    // `Parameter.scale` lets a caller request that a parameter be optimised in
    // rescaled units (e.g. an amplitude ~1e6 alongside a width ~1e-3). The solver
    // operates on the rescaled variable `θ'_i = θ_i / s_i`, which equalises the
    // columns of the Jacobian and thereby reshapes — and typically improves — the
    // conditioning of `JᵀJ` (see the condition-number computation in §11). The
    // wiring is now end-to-end:
    //   1. `init_params` (above) is the physical start, projected onto its box,
    //      divided by `scales[i]`,
    //   2. `LmProblem` carries `scales`; `set_params`/`params` translate between
    //      scaled (optimiser) and physical (`node_param_bufs`) coordinates and the
    //      analytic/FD Jacobian columns are multiplied by `scales[i]` (chain rule),
    //   3. `node_param_bufs` — and hence `to_flat` / the reported result — is
    //      always physical, so the converged values come back in real units.
    // The post-fit condition number (§11 of postfit) applies the same column
    // scaling so it reflects the optimiser's effective conditioning.
    //
    // With all-default (None ⇒ 1.0) scales every step above is an exact
    // arithmetic no-op, so a fit without any `scale` set is byte-for-byte
    // unchanged — the parity oracle (`tests/parity.rs`) pins this.
    debug_assert_eq!(
        scales.len(),
        free_keys.len(),
        "one scale factor per free parameter"
    );

    Ok(LmPreSolve {
        cg,
        free_keys,
        all_params,
        bounds,
        scales,
        x_all,
        y_all,
        init_fit,
        init_params,
        node_param_bufs,
        free_to_node_param,
        tied_to_node_param,
    })
}

/// The place at the end of the message of a fit that cannot start.
pub(crate) const INITIAL_VALUES: &str = "the initial values";

/// The message of `e` when a fit could not start: a tie cannot be evaluated
/// there, or a value is infinite in the units of its `Parameter.scale`. Where
/// the solver chose the start itself, this says nothing about the request, so
/// a loop over several fits keeps an earlier result.
pub(crate) fn start_failure(e: &CoreError) -> Option<&str> {
    match e {
        CoreError::Spec {
            kind: SpecErrorKind::TieEvaluationFailed | SpecErrorKind::InvalidScale,
            message,
            ..
        } => Some(message),
        _ => None,
    }
}

/// The error `e` of a fit that the solver started itself, with `place` instead
/// of the initial values when it could not start (see [`start_failure`]).
pub(crate) fn with_start_at(mut e: CoreError, place: &str) -> CoreError {
    let moved = start_failure(&e)
        .and_then(|message| message.strip_suffix(INITIAL_VALUES))
        .map(|what| format!("{what}{place}"));
    if let (CoreError::Spec { message, .. }, Some(moved)) = (&mut e, moved) {
        *message = moved;
    }
    e
}

/// Refuse a start that is infinite in the units of its `Parameter.scale`, or
/// on the way back from them.
///
/// # Errors
/// [`CoreError::Spec`] with kind `InvalidScale`, naming the first such
/// parameter.
fn check_scaled_start(problem: &LmProblem<'_>) -> Result<(), CoreError> {
    let starts = problem.params.iter().zip(&problem.scales);
    let slots = problem.free_to_node_param.iter();
    for ((key, &(node, param)), (scaled, scale)) in problem.free_keys.iter().zip(slots).zip(starts)
    {
        if (scaled * scale).is_finite() {
            continue;
        }
        let node = &problem.compiled.nodes[node];
        return Err(CoreError::Spec {
            kind: SpecErrorKind::InvalidScale,
            node: Some(node.id.clone()),
            param: Some(node.param_names[param].clone()),
            message: format!(
                "'{key}' divided by its scale {scale:e} and multiplied by it again is \
                 infinite at {INITIAL_VALUES}"
            ),
        });
    }
    Ok(())
}

/// Initialise tied parameters from the starting free values, then dispatch
/// `solver` to the matching LM-family engine — extracted verbatim from the
/// original inline code: `lm-legacy` on the retained nalgebra
/// `levenberg-marquardt` crate (the parity oracle); `dogleg` / `newton-cg` on
/// the Δ-radius trust-region drivers; `nnls` on [`crate::linear`]; everything else (`lm` / `trf` /
/// `geodesic` / `auto`) on the faer-native LM core.
///
/// # Errors
/// [`CoreError::Spec`] when the solver cannot start: kind `InvalidScale` from
/// [`check_scaled_start`], or `TieEvaluationFailed` for a tie that cannot be
/// evaluated at the start as the solver installs it, `value / scale · scale`,
/// which can differ from the caller's `value` in the last digit. The errors of
/// the options otherwise.
pub(crate) fn run_lm_solve<'a>(
    mut problem: LmProblem<'a>,
    solver: Solver,
    options: &FitOptionsSpec,
    free_keys_len: usize,
    y_all_len: usize,
) -> Result<LmSolveOutcome<'a>, CoreError> {
    check_scaled_start(&problem)?;
    // Initialise tied parameters from the starting free values. `node_param_bufs`
    // was seeded with the tied-target *placeholders* (their spec `value`, e.g.
    // 0.0); without this the first residual/Jacobian would evaluate the model
    // with stale tied values. No-op for graphs without ties (`expr_edges` or `Parameter.expr`).
    if problem.has_tied() {
        let p0: Vec<f64> = problem.params.iter().copied().collect();
        problem.set_free_and_tied(&p0);
        if let Some(failure) = &problem.current_tie_failure {
            return Err(failure.clone().into_spec_error(INITIAL_VALUES));
        }
    }

    // Solver engine selection. The faer-native trust-region core is the default
    // for every LM-family solver string (`"lm"`, `"auto"`, `"trf"`, `"geodesic"`);
    // the proven `levenberg-marquardt` (nalgebra) crate is retained as the
    // `"lm-legacy"` oracle for parity testing until it is removed.
    let tol = options.effective_tolerance();
    let max_nfev = options.max_evaluations(free_keys_len);
    let max_iter = options.max_steps();
    let _solve_t0 = std::time::Instant::now();
    let (
        result_problem,
        n_iter_val,
        success_val,
        message_val,
        termination,
        cost_history,
        gradient_norm_history,
        params_history,
        iterations,
    ) = match solver {
        Solver::LmLegacy => {
            // Retained nalgebra `levenberg-marquardt` crate — the parity oracle.
            // It does not expose a per-iteration trajectory, so the history stays
            // empty (the benchmark layer reconstructs a labelled proxy).
            // `with_tol` is MINPACK `lmder1`: ftol = xtol = tol and gtol = 0.
            // Its patience is a multiple of `n_free + 1` evaluations. The limit in between is
            // kept by `Limited`; `n_iter` of this solver counts evaluations.
            let limit = max_nfev.min(max_iter);
            let lm = LevenbergMarquardt::new()
                .with_patience(limit.div_ceil(free_keys_len + 1))
                .with_tol(tol);
            let (limited, report) = lm.minimize(Limited::new(problem, limit));
            let (mut rp, refused) = limited.into_inner();
            rp.leave_rejected_point();
            let (message, kind) = if refused {
                (
                    TerminationReason::MaxIterations,
                    TerminationKind::BudgetExhausted,
                )
            } else {
                (
                    map_termination(&report.termination),
                    legacy_termination_kind(&report.termination),
                )
            };
            (
                rp,
                // The crate also counts the evaluation it was refused.
                (report.number_of_evaluations as u64) - u64::from(refused),
                !refused && report.termination.was_successful(),
                message.as_str().to_string(),
                kind,
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        }
        Solver::Dogleg | Solver::NewtonCg => {
            // Explicit Δ-radius trust-region methods on the shared framework loop.
            // `Report`/`Termination` are the same types the faer LM core returns.
            // Power-user knobs for the TR core: each `Option<f64>` on
            // `FitOptionsSpec` keeps the library default when `None`, so the wire
            // surface remains backward-compatible. The TR driver clamps `delta0`
            // and `max_delta` internally; we just pass through what the caller set.
            let mut cfg = spectrafit_dogleg::TrustRegionConfig {
                ftol: tol,
                xtol: tol,
                gtol: tol,
                max_nfev,
                max_iter,
                ..Default::default()
            };
            if let Some(d0) = options.delta0 {
                cfg.delta0 = d0;
            }
            if let Some(md) = options.max_delta {
                cfg.max_delta = md;
            }
            if let Some(e) = options.eta {
                // `TrustRegionConfig::eta` is only `debug_assert!`-checked by
                // the driver, which compiles out in release builds — this is
                // the check that actually enforces the bound for callers that
                // reach the Rust core directly (the JSON `fit` entrypoint),
                // not just the Pydantic `FitOptions` validator.
                check_eta(options)?;
                cfg.eta = e;
            }
            let report = if solver == Solver::Dogleg {
                spectrafit_dogleg::minimize(&mut problem, &cfg)
            } else {
                spectrafit_newton_cg::minimize(&mut problem, &cfg)
            };
            let msg = faer_termination_str(report.termination).to_string();
            (
                problem,
                report.n_iter as u64,
                report.termination.was_successful(),
                msg,
                faer_termination_kind(report.termination),
                report.cost_history,
                report.gradient_norm_history,
                report.params_history,
                report.iterations,
            )
        }
        Solver::Nnls => {
            let termination = crate::linear::solve(&mut problem, max_nfev);
            (
                problem,
                u64::from(termination == spectrafit_levenberg_marquardt::Termination::Gtol),
                termination.was_successful(),
                faer_termination_str(termination).to_string(),
                faer_termination_kind(termination),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
            )
        }
        // LM family: lm / trf / geodesic / auto on the faer LM core, configured by
        // `lm_strategy`.
        _ => {
            let kind = match problem.plan {
                None => spectrafit_levenberg_marquardt::select_regime(y_all_len, free_keys_len),
                Some(_) => spectrafit_levenberg_marquardt::StepKind::NormalBlocks,
            };
            let cfg = lm_strategy(solver, kind, tol, max_nfev, max_iter);
            let report = spectrafit_levenberg_marquardt::minimize(&mut problem, &cfg);
            let msg = faer_termination_str(report.termination).to_string();
            (
                problem,
                report.n_iter as u64,
                report.termination.was_successful(),
                msg,
                faer_termination_kind(report.termination),
                report.cost_history,
                report.gradient_norm_history,
                report.params_history,
                report.iterations,
            )
        }
    };
    let solve_ns = _solve_t0.elapsed().as_nanos();
    let (success_val, message_val, termination) =
        match end_without_step(&result_problem, solver, termination) {
            Some((message, kind)) => (false, message, kind),
            None => (success_val, message_val, termination),
        };

    Ok(LmSolveOutcome {
        result_problem,
        n_iter_val,
        success_val,
        message_val,
        termination,
        exact: solver == Solver::Nnls,
        solve_ns,
        cost_history,
        gradient_norm_history,
        params_history,
        iterations,
    })
}

/// The faer LM configuration of an LM-family `solver` (`lm`, `trf`,
/// `geodesic`, and `auto` when it does not route to VarPro).
///
/// * `kind`, `tol` (as `ftol`, `xtol` and `gtol`), `max_nfev` and `max_iter` are shared.
/// * `geodesic` turns on Transtrum acceleration (faster on sloppy, degenerate
///   multi-peak surfaces).
/// * `trf` and `auto` fold Coleman–Li bound-distance scaling into the
///   damping; it acts only on parameters with two finite bounds. `auto` lands
///   here as TRF, except for the fully unconstrained separable case and with a
///   ridge, which go to VarPro.
/// * Every solver damps with the per-column Moré scaling
///   ([`Damping::More`]), invariant under a rescaling of the data or of any
///   one parameter. The isotropic damping of the driver
///   ([`Damping::IsotropicRms`], and [`Damping::Hybrid`] with a floor large
///   enough to matter) keeps a weak component beside a strong one in its
///   basin but loses that invariance: a fit of the same data in other units,
///   or of parameters eight decades apart, stops early or elsewhere
///   (`tests/scale_invariance.rs`, `tests/parameter_scale_stress.rs`). It is
///   therefore not selected by any solver string.
/// * Every solver takes the driver's fraction-to-boundary rule at its
///   defaults (`boundary_fraction`, `boundary_release`): a step covers at most
///   a fraction of a parameter's distance to a finite bound, which keeps a
///   weak bounded component off its bound on the first step without giving
///   up that invariance. The rule only shortens a step the plain projected
///   step would also have made acceptable; a step that the projection makes
///   unacceptable is rejected, as without the rule.
///
/// So `trf` and `lm` differ only by the bound-distance scaling on two-sided
/// bounds, and take the same steps on a problem with one-sided or no bounds.
///
/// [`Damping::More`]: spectrafit_levenberg_marquardt::Damping::More
/// [`Damping::IsotropicRms`]: spectrafit_levenberg_marquardt::Damping::IsotropicRms
/// [`Damping::Hybrid`]: spectrafit_levenberg_marquardt::Damping::Hybrid
fn lm_strategy(
    solver: Solver,
    kind: spectrafit_levenberg_marquardt::StepKind,
    tol: f64,
    max_nfev: usize,
    max_iter: usize,
) -> spectrafit_levenberg_marquardt::StrategyConfig {
    spectrafit_levenberg_marquardt::StrategyConfig {
        kind,
        ftol: tol,
        xtol: tol,
        gtol: tol,
        max_nfev,
        max_iter,
        geodesic: solver == Solver::Geodesic,
        bound_scaling: matches!(solver, Solver::Trf | Solver::Auto),
        damping: spectrafit_levenberg_marquardt::Damping::More,
        boundary_fraction: boundary_fraction(),
        ..Default::default()
    }
}

#[cfg(test)]
thread_local! {
    /// Replaces the driver's default in [`boundary_fraction`] on this thread,
    /// so that a test can run the same fits with the rule off (0).
    pub(crate) static BOUNDARY_FRACTION_OVERRIDE: std::cell::Cell<Option<f64>> =
        const { std::cell::Cell::new(None) };
}

/// The fraction-to-the-boundary `τ` of the LM-family solvers: the driver's
/// default.
fn boundary_fraction() -> f64 {
    #[cfg(test)]
    if let Some(fraction) = BOUNDARY_FRACTION_OVERRIDE.get() {
        return fraction;
    }
    spectrafit_levenberg_marquardt::BOUNDARY_FRACTION
}

/// The verdict of a solve whose last trial or Jacobian request met a tie
/// that cannot be evaluated: `(message, termination)`, `None` when it did
/// not, or when the solver converged before such a request.
///
/// A trial point at which a tie fails costs `+∞` and is rejected like any
/// infeasible trial, so the tie only shapes the end of a fit whose last
/// request met it, and the termination states the true reason:
/// - the budget ran out: the budget kind and a `max_iterations` message that
///   names the tie the last trial was rejected at;
/// - no evaluable step was left: the step collapsed with every trial near
///   the accepted point failing (`no_improvement`, or for `lm-legacy` a
///   convergence test, which that solver also applies after a rejected
///   step), or the tie has no derivative at the accepted point, because it
///   can be evaluated on neither side of it or the derivative overflows
///   (`numerical_error`, for `lm-legacy` `not_converged`, the crate's word
///   for a problem that gave no Jacobian): `numerical_error` with a
///   `tie_evaluation_failed` message.
///
/// The other solvers test convergence only after an accepted step or at a
/// stationary point, so their convergence stands. That includes
/// `converged_at_floor`: the floor stop follows a rejected trial, but it
/// decides from the model reduction and the projected gradient at the
/// accepted point, never from the trial's cost, so a tie that failed at the
/// trial does not touch it. The same verdict after a search in which no trial
/// lowered the cost needs a finite cost at every trial, so a search that met
/// the tie ends in `no_improvement`.
///
/// Every driver leaves the problem at its last accepted point, so the
/// reported tied values are the ties of the reported values.
///
/// A trial point at which a model has no value is handled in the same way, with a message that starts with the
/// kind of its error: `out_of_table` for a data point outside the table of a `reference` node,
/// `kinetic_not_diagonalisable`, or `ode_not_solved`.
fn end_without_step(
    problem: &LmProblem<'_>,
    solver: Solver,
    termination: TerminationKind,
) -> Option<(String, TerminationKind)> {
    let outside = problem.outside_table.take();
    let (kind, failure) = match (problem.take_stop_tie_failure(), outside) {
        (Some(tie), _) => ("tie_evaluation_failed", tie.to_string()),
        // Which of the reasons it is follows from the error: `out_of_table`, `ode_not_solved`, …
        (None, Some(error)) => (error.kind(), error.to_string()),
        (None, None) => return None,
    };
    let no_step = || {
        Some((
            format!("{kind}: {failure}; no evaluable step remained"),
            TerminationKind::NumericalError,
        ))
    };
    match termination {
        TerminationKind::BudgetExhausted => Some((
            format!("max_iterations (the last trial was rejected: {failure})"),
            TerminationKind::BudgetExhausted,
        )),
        TerminationKind::NumericalError | TerminationKind::NoImprovement => no_step(),
        TerminationKind::ConvergedGtol
        | TerminationKind::ConvergedFtol
        | TerminationKind::ConvergedXtol
        | TerminationKind::ResidualsZero
        | TerminationKind::NotConverged
            if solver == Solver::LmLegacy =>
        {
            no_step()
        }
        TerminationKind::ConvergedGtol
        | TerminationKind::ConvergedFtol
        | TerminationKind::ConvergedXtol
        | TerminationKind::ResidualsZero
        | TerminationKind::ConvergedAtFloor
        | TerminationKind::Cancelled
        | TerminationKind::NotConverged => None,
    }
}

/// The tie to name when the run on `problem` ends without a better step ([`crate::rejecting_tie`]). `None` for
/// `lm-legacy`, which tells of a failing tie by its own rule only ([`end_without_step`]).
fn take_rejecting_tie(
    problem: &LmProblem<'_>,
    solver: Solver,
) -> Option<spectrafit_graph::TieFailure> {
    let tie = problem.rejecting_tie.take();
    tie.filter(|_| solver != Solver::LmLegacy)
}

/// `(all_params, init_vals, bounds, scales)` — see [`start_of_the_fit`].
type FreeParamSpecs = (HashMap<String, f64>, Vec<f64>, Vec<(f64, f64)>, Vec<f64>);

/// Build the flat all-parameters map (free + fixed) plus per-free-parameter
/// initial values, bounds, and scale factors.
///
/// Returns `(all_params, init_vals, bounds, scales)`, the latter three in the order of
/// `cg.free_keys`. `scales[i]` is 1.0 when `Parameter.scale` is
/// unset; a set one is positive and finite, else the graph does not compile.
fn start_of_the_fit(graph: &FitGraphSpec, cg: &CompiledGraph) -> Result<FreeParamSpecs, CoreError> {
    let mut all_params: HashMap<String, f64> = HashMap::new();
    for (id, parameters) in graph.parameter_sets() {
        for (pname, pspec) in parameters {
            let key = format!("{id}.{pname}");
            all_params.insert(key, pspec.value);
        }
    }

    let free = free_parameters(cg, graph)?;
    let init_vals = free.iter().map(|p| p.spec.value).collect();
    let bounds = free.iter().map(|p| (p.spec.min, p.spec.max)).collect();
    let scales = free.iter().map(|p| p.spec.scale.unwrap_or(1.0)).collect();
    Ok((all_params, init_vals, bounds, scales))
}

/// The parameter buffers of the nodes at the start of a fit.
///
/// `node_param_bufs[i]` holds `cg.nodes[i]`'s current param values in model
/// `param_names()` order — fixed params are pre-filled and never changed;
/// free params, clamped to their bounds here, are updated in-place by
/// `LmProblem::set_params()`.
fn build_node_param_buffers(
    cg: &CompiledGraph,
    all_params: &HashMap<String, f64>,
    bounds: &[(f64, f64)],
    init_vals: &[f64],
) -> Vec<Vec<f64>> {
    let mut node_param_bufs: Vec<Vec<f64>> = (0..cg.nodes.len())
        .map(|i| {
            cg.node_params(i, all_params)
                .unwrap_or_else(|_| vec![0.0; cg.nodes[i].param_names.len()])
        })
        .collect();
    let starts = init_vals.iter().zip(bounds);
    for (&(node, param), (value, &(lo, hi))) in cg.free_slots.iter().zip(starts) {
        node_param_bufs[node][param] = value.clamp(lo, hi);
    }
    node_param_bufs
}

/// Run the VarPro path and apply the shared post-fit success guards.
///
/// Both VarPro entry points — the explicit `Solver::Varpro` arm and the
/// `Solver::Auto` arm when `graph_prefers_varpro` — must route through here.
/// They are separate match arms because they have different *preconditions*
/// (explicit VarPro rejects non-separable/tied/dataset-scoped graphs with a
/// specific error; automatic routing only reaches VarPro when the graph already
/// qualifies), but they must share the same *postcondition*. Keeping the guard
/// in one function is what makes "the two solver strings agree on `success`"
/// structural rather than a thing to remember.
fn run_varpro_guarded(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    noise: &NoiseModel,
    options: &FitOptionsSpec,
    effort: &mut Option<Effort>,
) -> Result<FitResultSpec, CoreError> {
    let result = solve_varpro_path(graph, datasets, noise, options, effort)?;
    let result = finalize_varpro_result(graph, datasets, noise, options, result);
    Ok(result)
}

/// Apply the stationarity gate and the shared post-fit success guards
/// (off-domain runaway + degenerate peak-collapse) to a VarPro result.
///
/// The standard errors, the covariance and the identifiability scan come from one
/// decomposition of the weighted Jacobian at the solution, the one the joint
/// solvers use. Like theirs, a result without a free parameter has no covariance.
/// The covariance is stored after the warnings are formed: the message of
/// `parameter_poorly_determined` of a VarPro result names no correlated partner.
///
/// VarPro builds its own [`FitResultSpec`] outside `postfit::assemble_result`
/// (it has no `LmProblem` to hang off), so this re-derives the
/// inputs the gate and `apply_postfit_guards` need — compiled graph, free-key
/// list, flat parameter map, concatenated x/y/σ — from the already-assembled
/// `result` and applies both: the Gauss-Newton stationarity gate (its record
/// is stored in `result.stationarity`) and the guards, with success only when
/// both pass. As in `postfit::assemble_result`, the guards see an end point that the solver's own
/// test or the gate accepts, so a stop without a further step counts where the point is stationary.
/// Without this a degenerate or non-stationary VarPro fit would report false
/// success, and its result would carry no stationarity record.
fn finalize_varpro_result(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    noise: &NoiseModel,
    options: &FitOptionsSpec,
    mut result: FitResultSpec,
) -> FitResultSpec {
    let (ridge, tolerance) = (options.ridge, options.effective_tolerance());
    let x_all: Vec<f64> = datasets.iter().flat_map(point_major_x).collect();
    let y_all: Vec<f64> = datasets
        .iter()
        .flat_map(|ds| ds.y.iter().copied())
        .collect();
    let sigma_all = noise.levels(datasets);
    let compiled = crate::lm_problem::compile_scoped(graph, datasets);
    let linear = ridge.map(|_| spectrafit_varpro::linear_keys(graph));
    let penalty = (ridge, &linear.unwrap_or_default());
    let gated = match &compiled {
        Ok(cg) => {
            let (gated, record) =
                postfit::gate_assembled_result(cg, &result, &x_all, &y_all, &sigma_all, penalty);
            result.stationarity = record;
            let held: Vec<bool> = cg
                .free_keys
                .iter()
                .map(|k| {
                    result
                        .parameters
                        .get(k)
                        .is_some_and(|p| p.at_bound.is_some())
                })
                .collect();
            let estimate = postfit::varpro_standard_errors(
                cg,
                graph,
                datasets,
                noise,
                &mut result,
                &held,
                tolerance,
            );
            let covariance = estimate.as_ref().and_then(postfit::covariance_rows);
            result.numerical_rank = postfit::rank_of(estimate.as_ref());
            let identifiability = postfit::identifiability_warning(
                &cg.free_keys,
                &result.parameters,
                &held,
                result.termination == Some(spectrafit_types::TerminationKind::NumericalError),
                estimate.map(|e| e.scan),
            );
            result.warnings.extend(identifiability);
            crate::poorly_determined::attach(cg, datasets, &mut result);
            result.covariance = covariance;
            gated
        }
        Err(_) => false,
    };
    let final_flat: HashMap<String, f64> = result
        .parameters
        .iter()
        .map(|(k, p)| (k.clone(), p.value))
        .collect();
    let free = compiled
        .as_ref()
        .ok()
        .and_then(|cg| free_parameters(cg, graph).ok());
    let (success, message) = match free {
        Some(mut free) => {
            for parameter in &mut free {
                parameter.convex &= !noise.kind().has_estimated_scales();
            }
            // The message names the first offender in the order of the reported parameters.
            free.sort_by(|a, b| a.key.cmp(b.key));
            postfit::apply_postfit_guards(
                &free,
                &final_flat,
                &x_all,
                &y_all,
                postfit::guard_r_squared(result.rss, result.r_squared, &y_all),
                gated || result.success,
                result.message.clone(),
            )
        }
        // The solver compiled the same graph before; `gated` is false here.
        None => (false, result.message.clone()),
    };
    // The finiteness rule of the joint solvers' results.
    let statistics = FitStatistics::of_result(&result);
    result.success = gated && success && statistics.all_finite();
    statistics.non_finite_as_nan().store(&mut result);
    result.message = message;
    result
}

/// Stable snake_case message for a faer-native [`spectrafit_levenberg_marquardt::Termination`].
fn faer_termination_str(t: spectrafit_levenberg_marquardt::Termination) -> &'static str {
    use spectrafit_levenberg_marquardt::Termination as T;
    match t {
        T::Gtol => "converged_gtol",
        T::Ftol => "converged_ftol",
        T::Xtol => "converged_xtol",
        T::ResidualsZero => "residuals_zero",
        T::ConvergedAtFloor => "converged_at_floor",
        T::MaxEval => "max_iterations",
        T::NoImprovement => "no_improvement_possible",
        T::NumericalError => "numerical_error",
        T::Cancelled => "user_cancelled",
    }
}

/// Typed stop reason of a faer-native [`spectrafit_levenberg_marquardt::Termination`]:
/// one to one, with `MaxEval` as `budget_exhausted` and `NoImprovement` as
/// `no_improvement`.
fn faer_termination_kind(t: spectrafit_levenberg_marquardt::Termination) -> TerminationKind {
    use spectrafit_levenberg_marquardt::Termination as T;
    match t {
        T::Gtol => TerminationKind::ConvergedGtol,
        T::Ftol => TerminationKind::ConvergedFtol,
        T::Xtol => TerminationKind::ConvergedXtol,
        T::ResidualsZero => TerminationKind::ResidualsZero,
        T::ConvergedAtFloor => TerminationKind::ConvergedAtFloor,
        T::MaxEval => TerminationKind::BudgetExhausted,
        T::NoImprovement => TerminationKind::NoImprovement,
        T::NumericalError => TerminationKind::NumericalError,
        T::Cancelled => TerminationKind::Cancelled,
    }
}

/// Typed stop reason of the `levenberg_marquardt` (lm-legacy) report.
///
/// `Orthogonal` is that crate's gtol test, so it maps to `converged_gtol`.
/// `Converged { ftol, xtol }` maps to `converged_ftol` when the ftol test
/// fired (also when both fired) and to
/// `converged_xtol` otherwise. The structural stops (no parameters, no
/// residuals, wrong dimensions, a cancelled evaluation) have no convergence
/// test behind them and map to `not_converged`.
fn legacy_termination_kind(lm: &levenberg_marquardt::TerminationReason) -> TerminationKind {
    use levenberg_marquardt::TerminationReason as L;
    match lm {
        L::ResidualsZero => TerminationKind::ResidualsZero,
        L::Orthogonal => TerminationKind::ConvergedGtol,
        L::Converged { ftol: true, .. } => TerminationKind::ConvergedFtol,
        L::Converged { ftol: false, .. } => TerminationKind::ConvergedXtol,
        L::LostPatience => TerminationKind::BudgetExhausted,
        L::NoImprovementPossible(_) => TerminationKind::NoImprovement,
        L::Numerical(_) => TerminationKind::NumericalError,
        L::NoParameters | L::NoResiduals | L::WrongDimensions(_) | L::User(_) => {
            TerminationKind::NotConverged
        }
    }
}

/// Map the `levenberg_marquardt` crate's `TerminationReason` onto our own
/// stable enum so callers get a deterministic snake_case string, not a
/// debug-format blob that changes with crate versions.
fn map_termination(lm: &levenberg_marquardt::TerminationReason) -> TerminationReason {
    use levenberg_marquardt::TerminationReason as L;
    match lm {
        L::ResidualsZero => TerminationReason::ResidualsZero,
        L::Orthogonal => TerminationReason::Orthogonal,
        L::Converged { .. } => TerminationReason::Converged,
        L::LostPatience => TerminationReason::MaxIterations,
        L::NoImprovementPossible(_) => TerminationReason::NoImprovementPossible,
        L::NoParameters => TerminationReason::NoParameters,
        L::NoResiduals => TerminationReason::NoResiduals,
        L::WrongDimensions(_) => TerminationReason::WrongDimensions,
        L::Numerical(_) => TerminationReason::NumericalError,
        L::User(_) => TerminationReason::UserCancelled,
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
#[path = "tied_solve_tests.rs"]
mod tied_solve_tests;

#[cfg(test)]
mod tests {
    /// `max_iterations` is the DE generation budget; 0 falls back to 100.
    #[test]
    fn de_config_maps_the_iteration_budget() {
        use super::de_config;
        let with = |max_iterations: u64| FitOptionsSpec {
            solver: "global".into(),
            max_iterations,
            ..FitOptionsSpec::default()
        };
        assert_eq!(de_config(&with(0)).max_gen, 100);
        assert_eq!(de_config(&with(1)).max_gen, 1);
        assert_eq!(de_config(&with(37)).max_gen, 37);
    }

    #[test]
    fn faer_termination_maps_one_to_one() {
        use super::faer_termination_kind;
        use spectrafit_levenberg_marquardt::Termination as T;
        use spectrafit_types::TerminationKind as K;
        let cases = [
            (T::Gtol, K::ConvergedGtol),
            (T::Ftol, K::ConvergedFtol),
            (T::Xtol, K::ConvergedXtol),
            (T::ResidualsZero, K::ResidualsZero),
            (T::ConvergedAtFloor, K::ConvergedAtFloor),
            (T::MaxEval, K::BudgetExhausted),
            (T::NoImprovement, K::NoImprovement),
            (T::NumericalError, K::NumericalError),
            (T::Cancelled, K::Cancelled),
        ];
        for (t, k) in cases {
            assert_eq!(faer_termination_kind(t), k, "{t:?}");
        }
    }

    #[test]
    fn legacy_termination_maps_every_reason() {
        use super::legacy_termination_kind;
        use levenberg_marquardt::TerminationReason as L;
        use spectrafit_types::TerminationKind as K;
        let cases = [
            (L::ResidualsZero, K::ResidualsZero),
            (L::Orthogonal, K::ConvergedGtol),
            (
                L::Converged {
                    ftol: true,
                    xtol: false,
                },
                K::ConvergedFtol,
            ),
            (
                L::Converged {
                    ftol: true,
                    xtol: true,
                },
                K::ConvergedFtol,
            ),
            (
                L::Converged {
                    ftol: false,
                    xtol: true,
                },
                K::ConvergedXtol,
            ),
            (L::LostPatience, K::BudgetExhausted),
            (L::NoImprovementPossible("gtol"), K::NoImprovement),
            (L::Numerical("residuals"), K::NumericalError),
            (L::NoParameters, K::NotConverged),
            (L::NoResiduals, K::NotConverged),
            (L::WrongDimensions("jacobian"), K::NotConverged),
            (L::User("cancelled"), K::NotConverged),
        ];
        for (reason, kind) in cases {
            assert_eq!(legacy_termination_kind(&reason), kind, "{reason:?}");
        }
    }

    /// `spectrafit-varpro` reads the variant name of this `Debug` text (it
    /// cannot name the type); pin the text its parser expects.
    #[test]
    fn legacy_termination_debug_text_is_what_varpro_parses() {
        use levenberg_marquardt::TerminationReason as L;
        assert_eq!(format!("{:?}", L::ResidualsZero), "ResidualsZero");
        assert_eq!(format!("{:?}", L::Orthogonal), "Orthogonal");
        assert_eq!(
            format!(
                "{:?}",
                L::Converged {
                    ftol: true,
                    xtol: false
                }
            ),
            "Converged { ftol: true, xtol: false }"
        );
        assert_eq!(
            format!(
                "{:?}",
                L::Converged {
                    ftol: false,
                    xtol: true
                }
            ),
            "Converged { ftol: false, xtol: true }"
        );
        assert_eq!(format!("{:?}", L::LostPatience), "LostPatience");
        assert_eq!(
            format!("{:?}", L::NoImprovementPossible("gtol")),
            "NoImprovementPossible(\"gtol\")"
        );
        assert_eq!(
            format!("{:?}", L::Numerical("jacobian")),
            "Numerical(\"jacobian\")"
        );
    }

    #[test]
    fn profile_switch_reads_set_non_empty_non_zero() {
        use super::profile_enabled;
        assert!(profile_enabled(Some("1")));
        assert!(profile_enabled(Some("yes")));
        assert!(!profile_enabled(Some("0")));
        assert!(!profile_enabled(Some("")));
        assert!(!profile_enabled(None));
    }

    use super::*;
    use approx::assert_relative_eq;
    use spectrafit_types::{
        FitGraphSpec, FitOptionsSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
    };
    use std::collections::HashMap;

    // ── helpers ──────────────────────────────────────────────────────────────

    fn make_param(value: f64, vary: bool) -> ParameterSpec {
        ParameterSpec {
            value,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary,
            expr: None,
            scale: None,
        }
    }

    fn default_options() -> FitOptionsSpec {
        FitOptionsSpec {
            budget: None,
            ridge: None,
            de_update: Default::default(),
            de_init: None,
            de_refine_top_k: None,
            return_leverage: false,
            return_jacobian: false,
            jacobian_mode: Default::default(),
            schema_version: None,
            solver: "lm".to_string(),
            max_iterations: 200,
            tolerance: 1e-8,
            delta0: None,
            max_delta: None,
            eta: None,
            jacobian: JacobianMode::Analytic,
            seed: None,
            noise_scale: spectrafit_types::NoiseScaleMode::Common,
            objective: ObjectiveKind::LeastSquares,
        }
    }

    /// Analytical Gaussian: A · exp(−(x−c)² / (2σ²))
    fn gaussian(x: f64, amplitude: f64, center: f64, sigma: f64) -> f64 {
        amplitude * (-(x - center).powi(2) / (2.0 * sigma * sigma)).exp()
    }

    /// Peak `a` (free) and peak `b` whose `sigma` is tied by `b.sigma =
    /// a.sigma / (a.center - a.center)`, which no point can evaluate, on 41
    /// points of one unit Gaussian.
    fn unevaluable_tie_inputs() -> (FitGraphSpec, MeasurementSpec) {
        let peak = |id: &str, center: f64| ModelNodeSpec {
            shared: Default::default(),
            id: id.into(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: [
                ("amplitude".to_string(), make_param(1.0, true)),
                ("center".to_string(), make_param(center, true)),
                ("sigma".to_string(), make_param(1.0, true)),
            ]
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
            nodes: vec![peak("a", -1.0), peak("b", 1.0)],
            expr_edges: vec![spectrafit_types::ExprEdge {
                target_node: "b".into(),
                target_param: "sigma".into(),
                expression: "a.sigma / (a.center - a.center)".into(),
            }],
        };
        let x: Vec<f64> = (0..41).map(|i| -4.0 + 0.2 * f64::from(i)).collect();
        let y = x.iter().map(|&t| gaussian(t, 1.0, 0.0, 1.0)).collect();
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
        (graph, data)
    }

    /// The inner fit, which the public check of the start values does not
    /// guard (a restart or a warm start calls it directly), refuses a start at
    /// which a tie cannot be evaluated, on every solver that evaluates ties.
    #[test]
    fn inner_fit_with_a_tie_failing_at_its_start_is_a_spec_error() {
        let (graph, data) = unevaluable_tie_inputs();
        for solver in [
            "lm",
            "lm-legacy",
            "trf",
            "geodesic",
            "dogleg",
            "newton-cg",
            "irls",
        ] {
            let options = FitOptionsSpec {
                solver: solver.into(),
                ..default_options()
            };
            let e = fit_core(&graph, vec![data.clone()], &options).expect_err(solver);
            assert_eq!(
                start_failure(&e),
                Some(
                    "the tie of 'b.sigma' cannot be evaluated: expr division by zero \
                     at the initial values"
                ),
                "{solver}"
            );
        }
        let other = CoreError::Eval("no".into());
        assert_eq!(start_failure(&other), None);
    }

    /// | restart | first fit has scales | outcome |
    /// |---|---|---|
    /// | ends | either | it counts |
    /// | refused noise scale | yes | the first fit stands |
    /// | refused noise scale | no | error |
    /// | tie fails at the start | either | the first fit stands |
    /// | start infinite in its scale | either | the first fit stands |
    /// | another error | either | error |
    #[test]
    fn a_restart_error_counts_only_when_it_concerns_the_first_fit() {
        let refused = || CoreError::from(spectrafit_types::InputError::ExactFit { dataset: 0 });
        let no_start = |kind| CoreError::Spec {
            kind,
            node: None,
            param: None,
            message: "no".into(),
        };
        let tie = || no_start(SpecErrorKind::TieEvaluationFailed);
        let scale = || no_start(SpecErrorKind::InvalidScale);
        let other = || CoreError::Eval("no".into());
        let outcome = |restarted: Result<i32, CoreError>, has_scales| {
            usable_restart(restarted, has_scales).map_err(|e| e.to_string())
        };
        for has_scales in [true, false] {
            assert_eq!(outcome(Ok(1), has_scales), Ok(Some(1)));
            assert_eq!(outcome(Err(tie()), has_scales), Ok(None));
            assert_eq!(outcome(Err(scale()), has_scales), Ok(None));
            let bounds = || no_start(SpecErrorKind::InvalidBounds);
            let error = outcome(Err(bounds()), has_scales);
            assert_eq!(error, Err(bounds().to_string()));
            let error = outcome(Err(other()), has_scales);
            assert_eq!(error, Err(other().to_string()));
        }
        assert_eq!(outcome(Err(refused()), true), Ok(None));
        assert_eq!(outcome(Err(refused()), false), Err(refused().to_string()));
    }

    /// The LM-family problem `fit_core` would solve for `pre`.
    pub(super) fn problem_of(pre: &LmPreSolve) -> LmProblem<'_> {
        LmProblem {
            compiled: &pre.cg,
            free_keys: pre.free_keys.clone(),
            bounds: pre.bounds.clone(),
            all_params: pre.all_params.clone(),
            node_param_bufs: pre.node_param_bufs.clone(),
            free_to_node_param: pre.free_to_node_param.clone(),
            tied_to_node_param: pre.tied_to_node_param.clone(),
            x_concat: pre.x_all.clone(),
            y_concat: pre.y_all.clone(),
            params: pre.init_params.clone(),
            scales: pre.scales.clone(),
            sigma: vec![1.0; pre.y_all.len()],
            whitening: None,
            jacobian_mode: JacobianMode::Analytic,
            residual_buf: RefCell::new(vec![0.0; pre.y_all.len()]),
            jacobian_buf: RefCell::new(vec![0.0; pre.y_all.len() * pre.free_keys.len()]),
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

    /// The verdict of each stop after a request that met the failing tie:
    /// the budget kind for a spent budget, `numerical_error` for no evaluable
    /// step (including an `lm-legacy` convergence after a rejected step), and
    /// no change for another solver's convergence or without a record.
    #[test]
    fn end_without_step_states_the_true_reason() {
        use spectrafit_levenberg_marquardt::TrustRegionProblem;
        let (graph, data) = unevaluable_tie_inputs();
        let pre = prepare_lm_pre_solve(&graph, &[data]).expect("pre-solve");
        let mut problem = problem_of(&pre);
        assert_eq!(
            end_without_step(&problem, Solver::Lm, TerminationKind::NoImprovement),
            None
        );
        let start: Vec<f64> = problem.params.iter().copied().collect();
        problem.set_free_and_tied(&start);
        let mut r = faer::Mat::<f64>::zeros(pre.y_all.len(), 1);
        let tie = "the tie of 'b.sigma' cannot be evaluated: expr division by zero";
        let no_step = Some((
            format!("tie_evaluation_failed: {tie}; no evaluable step remained"),
            TerminationKind::NumericalError,
        ));
        let cases = [
            (Solver::Lm, TerminationKind::ConvergedFtol, None),
            (Solver::Trf, TerminationKind::ConvergedGtol, None),
            (
                Solver::Lm,
                TerminationKind::BudgetExhausted,
                Some((
                    format!("max_iterations (the last trial was rejected: {tie})"),
                    TerminationKind::BudgetExhausted,
                )),
            ),
            (Solver::Lm, TerminationKind::NoImprovement, no_step.clone()),
            (
                Solver::Dogleg,
                TerminationKind::NumericalError,
                no_step.clone(),
            ),
            (
                Solver::LmLegacy,
                TerminationKind::ConvergedXtol,
                no_step.clone(),
            ),
            (Solver::Lm, TerminationKind::NotConverged, None),
            (
                Solver::LmLegacy,
                TerminationKind::NotConverged,
                no_step.clone(),
            ),
            (Solver::Trf, TerminationKind::ConvergedAtFloor, None),
        ];
        let n_cases = cases.len() as u64;
        for (solver, termination, expected) in cases {
            TrustRegionProblem::residuals_into(&mut problem, r.as_mut()).expect("rejected");
            assert_eq!(
                end_without_step(&problem, solver, termination),
                expected,
                "{solver:?} {termination:?}"
            );
            assert!(
                problem.stop_tie_failure.borrow().is_none(),
                "record not consumed"
            );
        }
        assert!((0..pre.y_all.len()).all(|i| r[(i, 0)] == f64::INFINITY));
        assert_eq!(*problem.tie_rejections.borrow(), n_cases);
    }

    /// Every solver but `lm-legacy` hands on the tie that rejected its trials, once.
    #[test]
    fn lm_legacy_hands_on_no_rejecting_tie() {
        use spectrafit_levenberg_marquardt::TrustRegionProblem;
        let (graph, data) = unevaluable_tie_inputs();
        let pre = prepare_lm_pre_solve(&graph, &[data]).expect("pre-solve");
        let mut problem = problem_of(&pre);
        let start: Vec<f64> = problem.params.iter().copied().collect();
        problem.set_free_and_tied(&start);
        let mut r = faer::Mat::<f64>::zeros(pre.y_all.len(), 1);
        for (solver, named) in [
            (Solver::Lm, true),
            (Solver::Dogleg, true),
            (Solver::LmLegacy, false),
        ] {
            problem.residuals_into(r.as_mut()).expect("rejected");
            let tie = take_rejecting_tie(&problem, solver).map(|tie| tie.target);
            assert_eq!(tie.as_deref(), named.then_some("b.sigma"), "{solver:?}");
            assert!(problem.rejecting_tie.borrow().is_none(), "{solver:?}");
        }
    }

    /// Peaks `a`, `b` and a constant `k` with `c` in `[0, c_max]` (start
    /// `c0`) and the tie `b.sigma = a.sigma * k.c / k.c`, which equals
    /// `a.sigma` for every `c` but 0. Data: the two peaks on `baseline`.
    fn bounded_divisor_inputs(
        baseline: f64,
        c0: f64,
        c_max: f64,
    ) -> (FitGraphSpec, MeasurementSpec) {
        let p = |value: f64, min: f64, max: f64| ParameterSpec {
            value,
            min,
            max,
            vary: true,
            expr: None,
            scale: None,
        };
        let inf = f64::INFINITY;
        let peak = |id: &str, center: f64| ModelNodeSpec {
            shared: Default::default(),
            id: id.into(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: [
                ("amplitude".to_string(), p(2.0, -inf, inf)),
                ("center".to_string(), p(center, -inf, inf)),
                ("sigma".to_string(), p(0.8, 0.05, inf)),
            ]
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
                peak("a", -1.5),
                peak("b", 1.5),
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "k".into(),
                    model_type: ModelTypeStr::Constant,
                    dataset_index: None,
                    parameters: [("c".to_string(), p(c0, 0.0, c_max))].into_iter().collect(),
                    table: None,
                },
            ],
            expr_edges: vec![spectrafit_types::ExprEdge {
                target_node: "b".into(),
                target_param: "sigma".into(),
                expression: "a.sigma * k.c / k.c".into(),
            }],
        };
        let x: Vec<f64> = (0..81).map(|i| -6.0 + 12.0 * f64::from(i) / 80.0).collect();
        let y = x
            .iter()
            .map(|&t| gaussian(t, 2.0, -1.5, 0.8) + gaussian(t, 2.0, 1.5, 0.8) + baseline)
            .collect();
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
        (graph, data)
    }

    /// `(success, message, termination, trial points rejected for a tie,
    /// final k.c)` of the LM-family solve of `graph` on `data`.
    fn solve_counting(
        graph: &FitGraphSpec,
        data: &MeasurementSpec,
        solver: &str,
        max_iterations: u64,
    ) -> (bool, String, TerminationKind, u64, f64) {
        let options = FitOptionsSpec {
            solver: solver.into(),
            max_iterations,
            ..default_options()
        };
        let pre = prepare_lm_pre_solve(graph, std::slice::from_ref(data)).expect("pre-solve");
        let problem = problem_of(&pre);
        let n = pre.free_keys.len();
        let out = run_lm_solve(
            problem,
            Solver::parse(solver).expect("solver"),
            &options,
            n,
            pre.y_all.len(),
        )
        .expect("solve");
        let c = out.result_problem.to_flat()["k.c"];
        let rejections = *out.result_problem.tie_rejections.borrow();
        (
            out.success_val,
            out.message_val,
            out.termination,
            rejections,
            c,
        )
    }

    /// The LM-family solvers; each lands a trial exactly on the unevaluable
    /// tie of [`bounded_divisor_inputs`] by projection or bound parking.
    const LM_FAMILY: [&str; 6] = ["lm", "trf", "geodesic", "lm-legacy", "dogleg", "newton-cg"];

    /// Trial points at which the tie fails are rejected and the fit goes on:
    /// with the budget it needs, every LM-family driver ends on a convergence
    /// test, not on the tie.
    #[test]
    fn rejected_trials_do_not_end_a_fit_that_can_continue() {
        let (graph, data) = bounded_divisor_inputs(-1000.0, 0.5, 1.0);
        for solver in LM_FAMILY {
            let (ok, message, termination, rejections, _) =
                solve_counting(&graph, &data, solver, 200);
            assert!(rejections > 0, "{solver}: no trial met the tie");
            assert!(ok, "{solver}: {message} ({termination:?})");
            assert!(
                !message.contains("tie_evaluation_failed"),
                "{solver}: {message}"
            );
        }
    }

    /// A budget spent on trials rejected at the tie is a budget stop on every
    /// LM-family solver, never `numerical_error`.
    #[test]
    fn a_budget_spent_on_rejected_trials_is_a_budget_stop() {
        let (graph, data) = bounded_divisor_inputs(-1000.0, 0.5, 1.0);
        for solver in LM_FAMILY {
            let (ok, message, termination, rejections, _) =
                solve_counting(&graph, &data, solver, 1);
            assert!(rejections > 0, "{solver}: no trial met the tie");
            assert!(!ok, "{solver}: success on one iteration");
            assert_eq!(
                termination,
                TerminationKind::BudgetExhausted,
                "{solver}: {message}"
            );
            assert!(message.starts_with("max_iterations"), "{solver}: {message}");
        }
    }

    // ── Test 1: Gaussian parameter recovery ──────────────────────────────────

    #[test]
    fn test_gaussian_recovery() {
        // True parameters
        let (true_a, true_c, true_s) = (5.0_f64, 2.0_f64, 0.5_f64);

        // x grid: 50 points in [−1, 5]
        let n = 50usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -1.0 + 6.0 * i as f64 / (n - 1) as f64)
            .collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| gaussian(xi, true_a, true_c, true_s))
            .collect();

        // Graph with perturbed initial params
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), make_param(4.0, true));
        params.insert("center".into(), make_param(1.8, true));
        params.insert("sigma".into(), make_param(0.6, true));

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

        let result = fit(&graph, vec![dataset], &default_options()).expect("fit should not error");

        assert!(
            result.success,
            "LM should converge; message: {}",
            result.message
        );
        assert!(
            result.n_iter > 0,
            "should have done at least one evaluation"
        );
        assert!(
            result.chi2 < 1e-10,
            "chi2 = {} should be near zero",
            result.chi2
        );

        let a = result.parameters["g1.amplitude"].value;
        let c = result.parameters["g1.center"].value;
        let s = result.parameters["g1.sigma"].value;

        assert_relative_eq!(a, true_a, max_relative = 0.01);
        assert_relative_eq!(c, true_c, max_relative = 0.01);
        assert_relative_eq!(s, true_s, max_relative = 0.01);
    }

    // ── Test: unrecognised `solver`/weight-fn strings are rejected, not
    //    silently defaulted ────────────────────────────────────────────────
    //
    // Before this fix, `Solver::parse` silently mapped ANY unrecognised
    // string to `Solver::Lm` (and `WeightFn::from_str` silently mapped any
    // unrecognised name to Huber) — a typo like `solver="lmm"` ran a fit
    // with the LM solver instead of erroring, which could hide a
    // misconfigured request behind a plausible-looking successful result.

    /// The accepted spellings of `irls`, and names that only begin like a solver.
    /// `irlsfoo` used to run Huber and `irlsfoo:cauchy` Cauchy.
    #[test]
    fn solver_names_are_matched_whole() {
        for (name, weight) in [
            ("irls", WeightFn::Huber(1.345)),
            ("irls:huber", WeightFn::Huber(1.345)),
            ("irls:bisquare", WeightFn::Bisquare(4.685)),
            ("irls:biweight", WeightFn::Bisquare(4.685)),
            ("irls:cauchy", WeightFn::Cauchy(2.385)),
        ] {
            let parsed = Solver::parse(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(parsed, Solver::Irls(weight), "{name}");
        }
        let kind = |name: &str| CoreError::from(Solver::parse(name).expect_err(name)).kind();
        for name in [
            "irlsfoo",
            "irlsfoo:cauchy",
            "irls_huber",
            "irls ",
            "irl",
            "IRLS",
            "Irls:huber",
        ] {
            assert_eq!(kind(name), "unrecognised_solver", "{name:?}");
        }
        for name in [
            "irls:",
            "irls:Huber",
            "irls: huber",
            "irls:huber:",
            "irls::huber",
        ] {
            assert_eq!(kind(name), "invalid_option", "{name:?}");
        }
        for name in [
            "lm",
            "lm-legacy",
            "trf",
            "geodesic",
            "lm-geodesic",
            "dogleg",
            "newton-cg",
            "newton_cg",
            "newtoncg",
            "steihaug",
            "global",
            "varpro",
            "nnls",
            "auto",
        ] {
            Solver::parse(name).unwrap_or_else(|e| panic!("{name}: {e}"));
            for wrong in [
                format!("{name}x"),
                format!("{name}:huber"),
                name.to_uppercase(),
            ] {
                assert_eq!(kind(&wrong), "unrecognised_solver", "{wrong:?}");
            }
        }
    }

    #[test]
    fn fit_rejects_unrecognised_solver_string_instead_of_defaulting_to_lm() {
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), make_param(4.0, true));
        params.insert("center".into(), make_param(1.8, true));
        params.insert("sigma".into(), make_param(0.6, true));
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
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![vec![0.0, 1.0, 2.0]],
            y: vec![1.0, 2.0, 1.0],
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let opts = FitOptionsSpec {
            solver: "lmm".to_string(), // typo for "lm"
            ..default_options()
        };

        let err = fit(&graph, vec![dataset], &opts)
            .expect_err("a typo'd solver name must error, not silently run LM");
        let msg = err.to_string();
        assert!(
            msg.contains("lmm"),
            "error should name the offending string, got: {msg}"
        );
        assert!(
            msg.contains("expected one of"),
            "error should list valid solver names, got: {msg}"
        );
    }

    // ── Test: `eta >= 0.25` is rejected on the JSON/Rust path, not just by
    //    the Pydantic `Field(ge=0.0, lt=0.25)` validator ─────────────────────
    //
    // Before this fix, `FitOptionsSpec.eta` was only bounds-checked in
    // `python/spectrafit_core/options.py`; a caller reaching the Rust core
    // directly (the JSON `fit` entrypoint, or any non-Python consumer) could
    // set `eta >= 0.25`, which the trust-region driver only caught with a
    // `debug_assert!` that compiles out of release builds — so a release
    // build silently ran with the invalid ratio.

    #[test]
    fn fit_rejects_eta_at_or_above_a_quarter_on_dogleg() {
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), make_param(4.0, true));
        params.insert("center".into(), make_param(1.8, true));
        params.insert("sigma".into(), make_param(0.6, true));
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
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![vec![0.0, 1.0, 2.0]],
            y: vec![1.0, 2.0, 1.0],
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let opts = FitOptionsSpec {
            solver: "dogleg".to_string(),
            eta: Some(0.5),
            ..default_options()
        };

        let err = fit(&graph, vec![dataset], &opts)
            .expect_err("eta >= 0.25 must error, not silently run with an invalid ratio");
        let msg = err.to_string();
        assert!(
            msg.contains("eta"),
            "error should name the offending option, got: {msg}"
        );
    }

    #[test]
    fn fit_rejects_unrecognised_irls_weight_fn_instead_of_defaulting_to_huber() {
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), make_param(4.0, true));
        params.insert("center".into(), make_param(1.8, true));
        params.insert("sigma".into(), make_param(0.6, true));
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
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![vec![0.0, 1.0, 2.0]],
            y: vec![1.0, 2.0, 1.0],
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let opts = FitOptionsSpec {
            solver: "irls:buisquare".to_string(), // typo for "bisquare"
            ..default_options()
        };

        let err = fit(&graph, vec![dataset], &opts)
            .expect_err("a typo'd irls weight-fn name must error, not silently run Huber");
        let msg = err.to_string();
        assert!(
            msg.contains("buisquare"),
            "error should name the offending string, got: {msg}"
        );
    }

    #[test]
    fn a_solver_name_parses_back_to_the_solver() {
        for name in [
            "lm",
            "lm-legacy",
            "trf",
            "geodesic",
            "dogleg",
            "newton-cg",
            "global",
            "varpro",
            "nnls",
            "auto",
            "irls:huber",
            "irls:bisquare",
            "irls:cauchy",
        ] {
            assert_eq!(Solver::parse(name).expect("a solver").name(), name);
        }
    }

    // ── Test 2: Constant model trivial fit ────────────────────────────────────

    #[test]
    fn test_constant_recovery() {
        let n = 20usize;
        let x: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        // Tiny deterministic "noise" to avoid a perfectly flat problem
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, _)| 3.0 + 1e-6 * (i as f64 * 0.1).sin())
            .collect();

        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("c".into(), make_param(0.0, true)); // start far from 3

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "const1".into(),
                model_type: ModelTypeStr::Constant,
                dataset_index: None,
                parameters: params.into_iter().collect(),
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

        let result = fit(&graph, vec![dataset], &default_options()).expect("fit should not error");

        assert!(
            result.success,
            "LM should converge; message: {}",
            result.message
        );

        let c_val = result.parameters["const1.c"].value;
        assert!(
            (c_val - 3.0).abs() < 1e-4,
            "recovered constant = {}, expected ≈ 3.0",
            c_val
        );
    }

    // ── N-D (gaussian_nd) end-to-end fits ─────────────────────────────────────
    //
    // The compiler infers D from the node's `center_<i>` parameters and builds a
    // `GaussianND` of that dimensionality; the N-D-general executor strides the
    // coordinate buffer at stride D and the LM solver recovers every parameter.
    // Both 3-D and 5-D run, so "arbitrary N" is exercised, not extrapolated.
    fn run_gaussian_nd_recovery(d: usize) {
        let amp = 3.0_f64;
        let centers: Vec<f64> = (0..d).map(|i| -1.0 + 0.5 * i as f64).collect();
        let sigmas: Vec<f64> = (0..d).map(|i| 0.8 + 0.1 * i as f64).collect();

        // Keep the grid tiny so d=5 stays cheap (5^5 = 3125 points).
        let axis_n = if d <= 3 { 7 } else { 5 };
        let axis: Vec<f64> = (0..axis_n)
            .map(|i| -3.0 + 6.0 * i as f64 / (axis_n - 1) as f64)
            .collect();
        // Cartesian product of the axis over d dimensions → point coordinates.
        let mut coords: Vec<Vec<f64>> = vec![vec![]];
        for _dim in 0..d {
            let mut next = Vec::with_capacity(coords.len() * axis.len());
            for prefix in &coords {
                for &a in &axis {
                    let mut p = prefix.clone();
                    p.push(a);
                    next.push(p);
                }
            }
            coords = next;
        }
        let g = |pt: &[f64]| -> f64 {
            let mut z = 0.0;
            for i in 0..d {
                let dx = pt[i] - centers[i];
                z -= dx * dx / (2.0 * sigmas[i] * sigmas[i]);
            }
            amp * z.exp()
        };
        let y: Vec<f64> = coords.iter().map(|pt| g(pt)).collect();
        let n_points = coords.len();
        // Dimension-major x: x[dim] is the coordinate array for axis `dim`.
        let x: Vec<Vec<f64>> = (0..d)
            .map(|dim| (0..n_points).map(|p| coords[p][dim]).collect())
            .collect();

        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), make_param(2.0, true));
        for (i, &center) in centers.iter().enumerate() {
            params.insert(format!("center_{i}"), make_param(center + 0.3, true));
            params.insert(format!("sigma_{i}"), make_param(1.0, true));
        }
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "gnd".into(),
                model_type: ModelTypeStr::GaussianNd,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let dataset = MeasurementSpec {
            schema_version: None,
            x,
            y,
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let result =
            fit(&graph, vec![dataset], &default_options()).expect("N-D fit should not error");
        assert!(
            result.success,
            "LM should converge on {d}-D; msg: {}",
            result.message
        );
        let p = &result.parameters;
        assert_relative_eq!(p["gnd.amplitude"].value, amp, max_relative = 0.02);
        for i in 0..d {
            assert_relative_eq!(
                p[&format!("gnd.center_{i}")].value,
                centers[i],
                epsilon = 0.05
            );
            assert_relative_eq!(
                p[&format!("gnd.sigma_{i}")].value,
                sigmas[i],
                epsilon = 0.05
            );
        }
    }

    #[test]
    fn gaussian_nd_fit_recovers_3d() {
        run_gaussian_nd_recovery(3);
    }

    #[test]
    fn gaussian_nd_fit_recovers_5d_arbitrary_n() {
        run_gaussian_nd_recovery(5);
    }

    // ── TDD: tied-parameter (expr_edge) end-to-end fit ────────────────────────
    //
    // The compiler builds a dependency-ordered `tied_plan` (parse +
    // topo-order + cycle-detection). The LM solver loop calls `TiedPlan::apply`
    // on every iteration, so tied parameters are recomputed from `expr_edges` and
    // `Parameter.expr` at each step. These tests run unconditionally and pass.

    /// Build a two-Gaussian graph where `g2.amplitude = k * g1.amplitude`.
    ///
    /// The tie is expressed through the top-level `expr_edge` list only.
    /// `ParameterSpec.expr` is intentionally `None` on the tied amplitude so
    /// this helper exercises the legacy `expr_edge` path without triggering the
    /// `DuplicateExprTarget` error raised when both routes target
    /// the same parameter.
    fn tied_two_gaussian_graph(k: f64) -> FitGraphSpec {
        let mut g1: HashMap<String, ParameterSpec> = HashMap::new();
        g1.insert("amplitude".into(), make_param(4.0, true));
        g1.insert("center".into(), make_param(-1.0, true));
        g1.insert("sigma".into(), make_param(0.5, true));

        let mut g2: HashMap<String, ParameterSpec> = HashMap::new();
        // `vary = false`, `expr = None` — the tie lives in expr_edges below.
        g2.insert("amplitude".into(), make_param(0.0, false));
        g2.insert("center".into(), make_param(1.0, true));
        g2.insert("sigma".into(), make_param(0.5, true));

        FitGraphSpec {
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
            expr_edges: vec![spectrafit_types::ExprEdge {
                target_node: "g2".into(),
                target_param: "amplitude".into(),
                expression: format!("{} * g1.amplitude", k),
            }],
        }
    }

    /// A tied fit recovers `g2.amplitude == k * g1.amplitude`.
    #[test]
    fn test_tied_amplitude_fit_recovers_ratio() {
        let k = 0.5_f64;
        let (true_a, true_s) = (5.0_f64, 0.5_f64);
        let n = 80usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -3.0 + 6.0 * i as f64 / (n - 1) as f64)
            .collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| gaussian(xi, true_a, -1.0, true_s) + gaussian(xi, k * true_a, 1.0, true_s))
            .collect();

        let graph = tied_two_gaussian_graph(k);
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
        let result = fit(&graph, vec![dataset], &default_options()).unwrap();

        assert!(
            result.success,
            "tied fit should converge: {}",
            result.message
        );
        let a1 = result.parameters["g1.amplitude"].value;
        let a2 = result.parameters["g2.amplitude"].value;
        // The tied plan enforces the ratio exactly each iteration…
        assert_relative_eq!(a2, k * a1, epsilon = 1e-9);
        // …and the free amplitude is recovered.
        assert_relative_eq!(a1, true_a, max_relative = 1e-3);
    }

    /// End-to-end proof that a `Parameter.expr`-only tie (no `expr_edge`) is
    /// honoured by the solver — the tied parameter tracks its derived value at
    /// the converged solution, not its initial placeholder.
    ///
    /// The graph expresses `g2.amplitude = 0.5 * g1.amplitude` purely through
    /// `ParameterSpec.expr`; the `expr_edges` list is intentionally **empty**.
    /// The compiler folds `Parameter.expr` into the compiled `TiedPlan`, and the solver
    /// calls `set_free_and_tied` each iteration, so `g2.amplitude` is recomputed
    /// from the current `g1.amplitude` on every step.
    #[test]
    fn test_param_expr_fit_recovers_derived_value() {
        let k = 0.5_f64;
        let (true_a, true_s) = (5.0_f64, 0.5_f64);
        let n = 80usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -3.0 + 6.0 * i as f64 / (n - 1) as f64)
            .collect();
        // Synthesise data from the known-true parameters consistent with the tie.
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| gaussian(xi, true_a, -1.0, true_s) + gaussian(xi, k * true_a, 1.0, true_s))
            .collect();

        // Build a graph identical to `tied_two_gaussian_graph(k)` **except** the
        // `expr_edges` list is empty — the tie lives solely in `Parameter.expr`.
        let mut g1: HashMap<String, ParameterSpec> = HashMap::new();
        g1.insert("amplitude".into(), make_param(4.0, true));
        g1.insert("center".into(), make_param(-1.0, true));
        g1.insert("sigma".into(), make_param(0.5, true));

        let mut g2: HashMap<String, ParameterSpec> = HashMap::new();
        let mut tied_amp = make_param(0.0, false);
        tied_amp.expr = Some(format!("{} * g1.amplitude", k));
        g2.insert("amplitude".into(), tied_amp);
        g2.insert("center".into(), make_param(1.0, true));
        g2.insert("sigma".into(), make_param(0.5, true));

        let graph = FitGraphSpec {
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
            // Intentionally empty — the tie is expressed only via Parameter.expr.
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
        let result = fit(&graph, vec![dataset], &default_options()).unwrap();

        assert!(
            result.success,
            "param-expr tied fit should converge: {}",
            result.message
        );
        let a1 = result.parameters["g1.amplitude"].value;
        let a2 = result.parameters["g2.amplitude"].value;
        // `g2.amplitude` must equal `k * g1.amplitude` at the solution — not
        // the initial placeholder (0.0).
        assert!(
            a2.abs() > 1e-6,
            "tied param must not be frozen at placeholder 0.0"
        );
        assert_relative_eq!(a2, k * a1, epsilon = 1e-9);
        // The free amplitude must recover the ground truth.
        assert_relative_eq!(a1, true_a, max_relative = 1e-3);
    }

    /// The tied parameter is excluded from the free set, so the solver reports
    /// DOF = n_points − n_free with n_free reduced by the tied count.
    #[test]
    fn test_tied_fit_reduces_free_param_count() {
        let graph = tied_two_gaussian_graph(0.5);
        let cg = CompiledGraph::compile(&graph).unwrap();
        // 6 params total, 1 tied (g2.amplitude) → 5 free.
        assert_eq!(cg.free_keys.len(), 5);
        assert_eq!(cg.tied_plan.len(), 1);
    }

    // ── Helper: build a well-conditioned single-Gaussian fit problem ──────────

    /// Returns a graph + dataset that recovers a clean Gaussian. `scale` is a
    /// base `Parameter.scale` factor (`None` ⇒ all parameters unset, i.e. 1.0).
    ///
    /// When `Some(base)`, a deliberately **non-uniform** scale is applied across
    /// the three parameters — `amplitude·base`, `center` unscaled, `sigma/base`.
    /// This is intentional: a *uniform* column scaling `J → J·(s·I)` multiplies
    /// `JᵀJ` by `s²` and leaves `κ(JᵀJ) = σ_max/σ_min` exactly invariant, so it
    /// could never change the reported conditioning. Spreading the scale across
    /// the columns changes their relative norms, which is what actually reshapes
    /// `κ(JᵀJ)` (see `parameter_scale_changes_effective_conditioning`).
    fn gaussian_fit_inputs(scale: Option<f64>) -> (FitGraphSpec, MeasurementSpec) {
        let (true_a, true_c, true_s) = (5.0_f64, 2.0_f64, 0.5_f64);
        let n = 50usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -1.0 + 6.0 * i as f64 / (n - 1) as f64)
            .collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| gaussian(xi, true_a, true_c, true_s))
            .collect();

        let mk = |value: f64, scale: Option<f64>| ParameterSpec {
            value,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary: true,
            expr: None,
            scale,
        };
        // Non-uniform scale spread (see doc comment) so κ(JᵀJ) genuinely changes.
        let (sa, sc, ss) = match scale {
            None => (None, None, None),
            Some(base) => (Some(base), Some(1.0), Some(1.0 / base)),
        };
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), mk(4.0, sa));
        params.insert("center".into(), mk(1.8, sc));
        params.insert("sigma".into(), mk(0.6, ss));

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
        (graph, dataset)
    }

    // ── GREEN: condition number is computed end-to-end through the LM path ────

    #[test]
    fn condition_number_is_some_and_finite_after_gaussian_fit() {
        let (graph, dataset) = gaussian_fit_inputs(None);
        let result = fit(&graph, vec![dataset], &default_options()).expect("fit should not error");
        let cond = result
            .condition_number
            .expect("well-conditioned Gaussian fit should report a condition number");
        assert!(cond.is_finite(), "condition number must be finite: {cond}");
        assert!(cond >= 1.0, "condition number must be ≥ 1.0: {cond}");
    }

    // ── Parameter.scale is wired into the LM step / Jacobian ──────────────────

    #[test]
    fn parameter_scale_changes_effective_conditioning() {
        // Same problem, once unscaled and once with a deliberately non-uniform
        // `Parameter.scale` spread across the free parameters (see
        // `gaussian_fit_inputs`). With scale wired into the LM step and Jacobian,
        // the reported condition number must differ — the per-column scaling
        // reshapes the columns of J and hence κ(JᵀJ). (A *uniform* scale would be
        // κ-invariant, which is why the helper spreads it across columns.)
        let (g_unscaled, d_unscaled) = gaussian_fit_inputs(None);
        let (g_scaled, d_scaled) = gaussian_fit_inputs(Some(1000.0));

        let r_unscaled =
            fit(&g_unscaled, vec![d_unscaled], &default_options()).expect("unscaled fit");
        let r_scaled = fit(&g_scaled, vec![d_scaled], &default_options()).expect("scaled fit");

        let c0 = r_unscaled
            .condition_number
            .expect("unscaled fit should report κ");
        let c1 = r_scaled
            .condition_number
            .expect("scaled fit should report κ");
        assert!(
            (c0 - c1).abs() > 1e-6,
            "Parameter.scale should change effective conditioning: κ_unscaled={c0}, κ_scaled={c1}"
        );
    }

    #[test]
    fn parameter_scale_of_one_is_a_bitwise_no_op() {
        // The parity contract: `scale = Some(1.0)` on every free parameter must be
        // byte-for-byte identical to `scale = None` (the un-scaled path). Every
        // scaling operation reduces to multiply/divide by 1.0, which is exact in
        // IEEE-754, so the reported κ — and the recovered parameters — must match
        // to the last bit, not merely within a tolerance.
        let (g_none, d_none) = gaussian_fit_inputs(None);
        let g_one = {
            let mut g = g_none.clone();
            for p in g.nodes[0].parameters.values_mut() {
                p.scale = Some(1.0);
            }
            g
        };

        let r_none = fit(&g_none, vec![d_none.clone()], &default_options()).expect("none fit");
        let r_one = fit(&g_one, vec![d_none], &default_options()).expect("scale=1 fit");

        assert_eq!(
            r_none.condition_number, r_one.condition_number,
            "scale=Some(1.0) must reproduce the un-scaled κ bit-for-bit"
        );
        for (key, p_none) in &r_none.parameters {
            let p_one = &r_one.parameters[key];
            assert_eq!(
                p_none.value, p_one.value,
                "scale=1 changed converged value of {key}: {} vs {}",
                p_none.value, p_one.value
            );
        }
    }

    // ── auto-routing: non-VarPro graph → TRF ─────────────────────────────────

    #[test]
    fn auto_routes_to_trf_for_bounded_graph() {
        // A bounded sigma disqualifies the graph from VarPro (graph_prefers_varpro
        // requires every free parameter to be unbounded), so `solver="auto"` must fall
        // through to TRF. Assert auto's result is identical to an explicit trf fit
        // (and that graph_prefers_varpro is indeed false for this graph).
        let (true_a, true_c, true_s) = (5.0_f64, 2.0_f64, 0.5_f64);
        let n = 60usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -1.0 + 6.0 * i as f64 / (n - 1) as f64)
            .collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| gaussian(xi, true_a, true_c, true_s))
            .collect();

        let bounded = |value: f64, min: f64, max: f64| ParameterSpec {
            value,
            min,
            max,
            vary: true,
            expr: None,
            scale: None,
        };
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), bounded(4.0, 0.0, f64::INFINITY));
        params.insert("center".into(), make_param(1.8, true));
        params.insert("sigma".into(), bounded(0.6, 1e-6, 10.0)); // finite → not varpro-eligible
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
        assert!(
            !graph_prefers_varpro(&graph),
            "bounded sigma must disqualify the graph from VarPro"
        );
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
        let opts = |s: &str| FitOptionsSpec {
            solver: s.to_string(),
            ..default_options()
        };
        let r_auto = fit(&graph, vec![data.clone()], &opts("auto")).expect("auto fit");
        let r_trf = fit(&graph, vec![data], &opts("trf")).expect("trf fit");
        // auto routed to TRF → bit-for-bit the same outcome.
        assert_eq!(
            r_auto.n_iter, r_trf.n_iter,
            "auto should match trf iterations"
        );
        assert_relative_eq!(r_auto.chi2, r_trf.chi2, max_relative = 1e-12);
        for key in ["g1.amplitude", "g1.center", "g1.sigma"] {
            assert_relative_eq!(
                r_auto.parameters[key].value,
                r_trf.parameters[key].value,
                max_relative = 1e-12
            );
        }
    }

    // ── degenerate peak-collapse guard ───────────────────────────────────────

    #[test]
    fn degenerate_peak_collapse_is_flagged_unsuccessful() {
        // Narrow Gaussian (true centre 7) fit from centre=0 on the flat tail:
        // local LM stalls and collapses the amplitude to ~0 (R² < 0). The
        // degenerate-fit guard must downgrade success to false.
        let n = 200usize;
        let x: Vec<f64> = (0..n).map(|i| 10.0 * i as f64 / (n - 1) as f64).collect();
        let y: Vec<f64> = x.iter().map(|&xi| gaussian(xi, 3.0, 7.0, 0.3)).collect();

        let bounded = |value: f64, min: f64, max: f64| ParameterSpec {
            value,
            min,
            max,
            vary: true,
            expr: None,
            scale: None,
        };
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), bounded(1.0, 0.0, f64::INFINITY));
        params.insert("center".into(), make_param(0.0, true)); // far from 7, flat region
        params.insert("sigma".into(), bounded(0.3, 1e-6, f64::INFINITY));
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
        let r = fit(&graph, vec![data], &default_options()).expect("fit runs");
        assert!(
            !r.success,
            "a collapsed-peak fit (R²<0, amplitude≈0) must be flagged unsuccessful, got success=true r2={}",
            r.r_squared
        );
        assert!(
            r.message.contains("degenerate_fit"),
            "expected degenerate_fit message, got {:?}",
            r.message
        );
    }

    /// A collapsed-peak end point that the solver's convergence test accepts and
    /// the stationarity gate refuses reports `success=false` with the
    /// degenerate-fit reason as its message, not the bare convergence test.
    #[test]
    fn gate_refused_peak_collapse_keeps_degenerate_fit_message() {
        let n = 120usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -4.0 + 8.0 * i as f64 / (n - 1) as f64)
            .collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| gaussian(xi, 3.0, 0.3, 0.8) + 0.05 * (13.7 * xi).sin())
            .collect();
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), make_param(50.0, true));
        params.insert("center".into(), make_param(-3.9, true));
        params.insert(
            "sigma".into(),
            ParameterSpec {
                value: 0.05,
                min: 1e-3,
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
                id: "peak".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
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
        let r = fit(&graph, vec![data], &default_options()).expect("fit runs");
        assert!(
            !r.success,
            "collapsed peak reported success, r2={}",
            r.r_squared
        );
        assert!(r.r_squared < 0.0, "r2={}", r.r_squared);
        assert!(
            r.message.starts_with("degenerate_fit"),
            "expected the degenerate_fit reason, got {:?}",
            r.message
        );
    }

    // ── VarPro projects the datasets one by one ───────────────────────────────

    #[test]
    fn varpro_rejects_a_free_height_in_all_datasets_beside_a_scoped_node() {
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), make_param(1.0, true));
        params.insert("center".into(), make_param(0.0, true));
        params.insert("sigma".into(), make_param(1.0, true));
        let graph = FitGraphSpec {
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
                    dataset_index: Some(0), // per-dataset local node
                    parameters: params.into_iter().collect(),
                    table: None,
                },
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "base".into(),
                    model_type: ModelTypeStr::Constant,
                    dataset_index: None,
                    parameters: [("c".to_string(), make_param(0.0, true))].into(),
                    table: None,
                },
            ],
            expr_edges: vec![],
        };
        let x: Vec<f64> = (0..10).map(|i| i as f64).collect();
        let data = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y: vec![0.0; 10],
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let opts = FitOptionsSpec {
            solver: "varpro".into(),
            ..default_options()
        };
        let err = fit(&graph, vec![data], &opts);
        assert!(
            err.is_err(),
            "varpro must reject dataset_index-scoped graphs rather than mis-scope them"
        );
        let msg = format!("{:?}", err.unwrap_err());
        assert!(
            msg.contains("dataset_index") && msg.contains("base"),
            "error should name dataset_index and the node, got {msg}"
        );
    }

    // ── VarPro routing must honour `Parameter.expr` ties ──────────────────────

    /// Two unbounded, separable Gaussians. When `tie` is set, `g2.sigma` is tied
    /// to twice `g1.sigma` via `Parameter.expr` (no `expr_edge`), so the graph is
    /// VarPro-eligible on every axis EXCEPT the tie — isolating the tie check.
    fn two_gaussian_param_expr_graph(tie: bool) -> FitGraphSpec {
        let mut g1: HashMap<String, ParameterSpec> = HashMap::new();
        g1.insert("amplitude".into(), make_param(5.0, true));
        g1.insert("center".into(), make_param(-1.0, true));
        g1.insert("sigma".into(), make_param(0.5, true));

        let mut g2: HashMap<String, ParameterSpec> = HashMap::new();
        g2.insert("amplitude".into(), make_param(3.0, true));
        g2.insert("center".into(), make_param(1.5, true));
        // tied => vary=false and value derived from g1.sigma via Parameter.expr.
        let mut sig2 = make_param(0.5, !tie);
        if tie {
            sig2.expr = Some("2 * g1.sigma".into());
        }
        g2.insert("sigma".into(), sig2);

        FitGraphSpec {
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
            expr_edges: vec![],
        }
    }

    #[test]
    fn graph_prefers_varpro_false_for_param_expr_tie() {
        // An otherwise VarPro-eligible (separable, single
        // dataset, all nonlinear params unbounded) graph whose ONLY tie lives in
        // `Parameter.expr` must NOT auto-route to VarPro (which would silently drop
        // the tie). Before the fix this returned true (only `expr_edges` checked).
        let graph = two_gaussian_param_expr_graph(true);
        assert!(
            !graph_prefers_varpro(&graph),
            "a Parameter.expr tie must disqualify the graph from VarPro auto-routing"
        );
    }

    #[test]
    fn graph_prefers_varpro_true_for_untied_unbounded_separable() {
        // Positive control: the SAME unbounded separable graph WITHOUT a tie stays
        // VarPro-eligible — the fix must not over-reject untied graphs.
        let graph = two_gaussian_param_expr_graph(false);
        assert!(
            graph_prefers_varpro(&graph),
            "an untied, unbounded, separable graph must remain VarPro-eligible"
        );
    }

    #[test]
    fn auto_and_explicit_varpro_agree_on_success() {
        // REGRESSION. The `Solver::Auto if graph_prefers_varpro` arm used to call
        // `solve_varpro_path` raw while `Solver::Varpro` wrapped it in
        // `finalize_varpro_result`. The guards live in that wrapper, so on a
        // VarPro-eligible graph the two solver strings could disagree about
        // `success` for identical data — with `auto`, the documented default,
        // being the one that reported the false success.
        //
        // The assertion is deliberately on AGREEMENT rather than on a specific
        // verdict: whether this particular fit converges is not the point, and
        // pinning it would make the test brittle to solver tuning. What must
        // hold is that routing does not change the answer.
        let graph = two_gaussian_param_expr_graph(false);
        assert!(
            graph_prefers_varpro(&graph),
            "fixture must actually route auto -> varpro, or this proves nothing"
        );

        let n = 64usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -3.0 + 6.0 * i as f64 / (n - 1) as f64)
            .collect();
        // Data two Gaussians cannot represent: a high-frequency oscillation.
        // The fit converges but to a poor optimum, which is what puts r² under
        // OFF_DOMAIN_R2_FLOOR (0.5) so `apply_postfit_guards` actually engages.
        // A clean, well-fit dataset makes this test VACUOUS — the guard's own
        // r²-quality escape short-circuits it and both paths trivially agree.
        let y: Vec<f64> = x.iter().map(|xi| (20.0 * xi).sin()).collect();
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
        let opts = |s: &str| FitOptionsSpec {
            solver: s.to_string(),
            ..default_options()
        };

        let r_auto = fit(&graph, vec![data.clone()], &opts("auto")).expect("auto fit");
        let r_varpro = fit(&graph, vec![data], &opts("varpro")).expect("varpro fit");

        assert_eq!(
            r_auto.success, r_varpro.success,
            "auto and explicit varpro must reach the same success verdict on the \
             same graph and data; a difference means one path skipped the \
             post-fit guards in `finalize_varpro_result`"
        );
        assert_relative_eq!(r_auto.chi2, r_varpro.chi2, max_relative = 1e-12);
    }

    #[test]
    fn varpro_explicit_rejects_param_expr_tie() {
        // Explicit solver="varpro" on a `Parameter.expr`-tied graph must return the
        // tied-params-unsupported error, NOT a silently-wrong success.
        let graph = two_gaussian_param_expr_graph(true);
        let n = 64usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -3.0 + 6.0 * i as f64 / (n - 1) as f64)
            .collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| gaussian(xi, 5.0, -1.0, 0.5) + gaussian(xi, 3.0, 1.5, 0.5))
            .collect();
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
        let opts = FitOptionsSpec {
            solver: "varpro".into(),
            ..default_options()
        };
        let msg = format!(
            "{}",
            fit(&graph, vec![data], &opts).expect_err(
                "solver='varpro' with a Parameter.expr tie must error, not drop the tie"
            )
        );
        assert!(
            msg.contains("supports only tied parameters that equal") && msg.contains("' is tied"),
            "error should name the ties it supports and a target, got: {msg}"
        );
    }

    /// A node with an UNBOUNDED amplitude but a BOUNDED nonlinear
    /// param (sigma) must NOT auto-route to VarPro (which does not fit bounds). The old
    /// positional `.skip(1)` over a HashMap could skip sigma instead of amplitude
    /// and wrongly green-light VarPro — a silent bound violation.
    #[test]
    fn graph_with_unbounded_amplitude_but_bounded_sigma_is_not_varpro() {
        let bounded_sigma = ParameterSpec {
            value: 0.6,
            min: 0.1,
            max: 2.0,
            vary: true,
            expr: None,
            scale: None,
        };
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), make_param(4.0, true)); // unbounded linear coeff
        params.insert("center".into(), make_param(0.0, true)); // unbounded
        params.insert("sigma".into(), bounded_sigma); // BOUNDED nonlinear param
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
        assert!(
            !graph_prefers_varpro(&graph),
            "a bounded nonlinear param must block VarPro auto-routing (bounds would be ignored)"
        );
    }

    /// A finite bound on any free parameter keeps `auto` off VarPro: a bounded
    /// amplitude, a bounded background coefficient `c`, and one-sided bounds
    /// either way. A bound on a fixed parameter does not count.
    #[test]
    fn bounded_amplitude_or_background_is_not_varpro() {
        let with = |amp: (f64, f64), c: (f64, f64), c_vary: bool| {
            let p = |value: f64, (min, max): (f64, f64), vary: bool| ParameterSpec {
                value,
                min,
                max,
                vary,
                expr: None,
                scale: None,
            };
            let free = (f64::NEG_INFINITY, f64::INFINITY);
            let mut peak: HashMap<String, ParameterSpec> = HashMap::new();
            peak.insert("amplitude".into(), p(1.4, amp, true));
            peak.insert("center".into(), p(0.2, free, true));
            peak.insert("sigma".into(), p(1.3, free, true));
            let mut bg: HashMap<String, ParameterSpec> = HashMap::new();
            bg.insert("c".into(), p(0.0, c, c_vary));
            FitGraphSpec {
                relations: Default::default(),
                operators: Default::default(),
                parameters: Default::default(),
                derived: Default::default(),
                schema_version: "0.1".into(),
                nodes: vec![
                    ModelNodeSpec {
                        shared: Default::default(),
                        id: "p".into(),
                        model_type: ModelTypeStr::Gaussian,
                        dataset_index: None,
                        parameters: peak.into_iter().collect(),
                        table: None,
                    },
                    ModelNodeSpec {
                        shared: Default::default(),
                        id: "b".into(),
                        model_type: ModelTypeStr::Constant,
                        dataset_index: None,
                        parameters: bg.into_iter().collect(),
                        table: None,
                    },
                ],
                expr_edges: vec![],
            }
        };
        let (ninf, inf) = (f64::NEG_INFINITY, f64::INFINITY);
        assert!(graph_prefers_varpro(&with((ninf, inf), (ninf, inf), true)));
        for amp in [(ninf, 1.5), (0.0, inf), (0.0, 1.5)] {
            assert!(
                !graph_prefers_varpro(&with(amp, (ninf, inf), true)),
                "amplitude in {amp:?}"
            );
        }
        for c in [(0.0, inf), (ninf, 1.0)] {
            assert!(
                !graph_prefers_varpro(&with((ninf, inf), c, true)),
                "c in {c:?}"
            );
        }
        assert!(
            graph_prefers_varpro(&with((ninf, inf), (0.0, inf), false)),
            "a bound on a fixed parameter constrains nothing"
        );
    }

    // ------------------------------------------------------------------
    // Typed SolverError variants reach the boundary
    // ------------------------------------------------------------------

    /// A VarPro result moved off its optimum fails the stationarity gate in
    /// `finalize_varpro_result`: success turns false and the record says not
    /// stationary, while the same result at the optimum passes both.
    #[test]
    fn finalize_varpro_result_gates_a_non_stationary_end_point() {
        let (graph, _) = make_varpro_inputs();
        let x: Vec<f64> = (0..80).map(|i| -4.0 + 0.1 * i as f64).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| gaussian(xi, 2.0, 0.3, 0.9) + 0.01 * ((i as f64 * 1.7).sin()))
            .collect();
        let data = MeasurementSpec {
            schema_version: None,
            x: vec![x.clone()],
            y: y.clone(),
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let datasets = vec![data];
        let options = FitOptionsSpec {
            solver: "varpro".to_string(),
            ..default_options()
        };
        let at_optimum = solve_varpro_path(
            &graph,
            &datasets,
            &NoiseModel::of(&datasets),
            &options,
            &mut None,
        )
        .expect("varpro solve");

        let good = finalize_varpro_result(
            &graph,
            &datasets,
            &NoiseModel::of(&datasets),
            &FitOptionsSpec::default(),
            at_optimum.clone(),
        );
        assert!(good.success, "{}", good.message);
        assert!(good.stationarity.expect("record").stationary);

        // The verdict of a solver that found no further step.
        let stalled = |mut result: FitResultSpec| {
            result.success = false;
            result.message = "no_improvement_possible".to_string();
            finalize_varpro_result(
                &graph,
                &datasets,
                &NoiseModel::of(&datasets),
                &FitOptionsSpec::default(),
                result,
            )
        };
        let good = stalled(at_optimum.clone());
        assert!(good.success, "the end point is a minimum: {}", good.message);

        let mut moved = at_optimum;
        moved
            .parameters
            .get_mut("g1.center")
            .expect("g1.center")
            .value += 0.2;
        let flat: HashMap<String, f64> = moved
            .parameters
            .iter()
            .map(|(k, p)| (k.clone(), p.value))
            .collect();
        let cg = CompiledGraph::compile(&graph).expect("compile");
        moved.best_fit = evaluate_compiled(&cg, &flat, &x).expect("eval");
        moved.residuals = y.iter().zip(&moved.best_fit).map(|(a, b)| a - b).collect();
        assert!(!stalled(moved.clone()).success, "no minimum, no success");
        let bad = finalize_varpro_result(
            &graph,
            &datasets,
            &NoiseModel::of(&datasets),
            &FitOptionsSpec::default(),
            moved,
        );
        assert!(!bad.success, "a non-stationary end point must not succeed");
        let record = bad.stationarity.expect("record");
        assert!(!record.stationary, "{record:?}");
    }

    /// Build a minimal 1-D Gaussian graph + dataset for VarPro-rejection tests.
    fn make_varpro_inputs() -> (FitGraphSpec, MeasurementSpec) {
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), make_param(1.0, true));
        params.insert("center".into(), make_param(0.0, true));
        params.insert("sigma".into(), make_param(1.0, true));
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
        let x: Vec<f64> = (0..10).map(|i| i as f64 * 0.1).collect();
        let y: Vec<f64> = x.iter().map(|&xi| gaussian(xi, 1.0, 0.0, 1.0)).collect();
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
        (graph, dataset)
    }

    /// VarPro with expr_edges must surface the typed
    /// `SolverError::VarproTiesUnsupported` variant via the CoreError
    /// boundary conversion.
    #[test]
    fn varpro_with_expr_edges_emits_solver_error_variant() {
        use spectrafit_types::ExprEdge;

        let (mut graph, dataset) = make_varpro_inputs();
        // Tie one parameter to force the expr_edge check to fail.
        graph.nodes[0]
            .parameters
            .insert("amplitude".to_string(), make_param(1.0, false));
        graph.expr_edges.push(ExprEdge {
            target_node: "g1".to_string(),
            target_param: "amplitude".to_string(),
            expression: "2.0".to_string(),
        });

        let mut options = default_options();
        options.solver = "varpro".to_string();
        let err = fit(&graph, vec![dataset], &options).unwrap_err();
        let expected: CoreError = SolverError::VarproTiesUnsupported {
            node: "g1".into(),
            param: "amplitude".into(),
        }
        .into();
        assert_eq!(format!("{err}"), format!("{expected}"));
    }

    /// VarPro with a node of one dataset and a free height for all of them must surface the typed
    /// `SolverError::VarproDatasetScopingUnsupported` variant.
    #[test]
    fn varpro_with_dataset_index_emits_solver_error_variant() {
        let (mut graph, dataset) = make_varpro_inputs();
        let mut second = graph.nodes[0].clone();
        second.id = "g2".into();
        second.dataset_index = Some(0);
        let all = graph.nodes[0].id.clone();
        graph.nodes.push(second);

        let mut options = default_options();
        options.solver = "varpro".to_string();
        let err = fit(&graph, vec![dataset], &options).unwrap_err();
        let expected: CoreError = SolverError::VarproDatasetScopingUnsupported(all).into();
        assert_eq!(format!("{err}"), format!("{expected}"));
    }

    /// Explicit VarPro on a graph with a finite bound on a free parameter
    /// (amplitude, shape parameter, one or two sides) fits it inside the box:
    /// a binding bound is met exactly and the result is gated as usual.
    #[test]
    fn varpro_with_a_finite_bound_fits_inside_the_box() {
        let mut options = default_options();
        options.solver = "varpro".to_string();
        for (name, min, max) in [
            ("amplitude", f64::NEG_INFINITY, 0.9),
            ("amplitude", 0.0, f64::INFINITY),
            ("sigma", 0.5, 2.0),
        ] {
            let (mut graph, dataset) = make_varpro_inputs();
            let p = graph.nodes[0].parameters.get_mut(name).expect("param");
            p.min = min;
            p.max = max;
            let r = fit(&graph, vec![dataset], &options).expect("bounded varpro");
            for (key, p) in &r.parameters {
                let lo = p.min.unwrap_or(f64::NEG_INFINITY);
                let hi = p.max.unwrap_or(f64::INFINITY);
                assert!(lo <= p.value && p.value <= hi, "{name}: {key}");
            }
            assert!(r.stationarity.is_some(), "{name}");
        }
        // The truth amplitude is 1.0, so a maximum of 0.9 binds exactly.
        let (mut graph, dataset) = make_varpro_inputs();
        graph.nodes[0]
            .parameters
            .get_mut("amplitude")
            .expect("amplitude")
            .max = 0.9;
        let r = fit(&graph, vec![dataset], &options).expect("bounded varpro");
        assert_eq!(r.parameters["g1.amplitude"].value, 0.9);
    }

    /// The bounded variable projection reports the joint solvers' termination
    /// keys: its mapping equals `faer_termination_str` / `faer_termination_kind`
    /// for every driver termination.
    #[test]
    fn bounded_varpro_termination_keys_match_the_joint_solvers() {
        use spectrafit_levenberg_marquardt::Termination as T;
        for t in [
            T::Gtol,
            T::Ftol,
            T::Xtol,
            T::ResidualsZero,
            T::MaxEval,
            T::NoImprovement,
            T::NumericalError,
            T::Cancelled,
        ] {
            assert_eq!(
                spectrafit_varpro::lm_termination(t),
                (faer_termination_str(t), faer_termination_kind(t)),
                "{t:?}"
            );
        }
    }

    // ------------------------------------------------------------------
    // `Solver::Varpro` on a non-separable graph
    // ------------------------------------------------------------------

    /// Explicit `solver="varpro"` on a graph that `spectrafit_varpro::is_separable`
    /// rejects (e.g. `true_voigt`, which offers it no linear column) must
    /// surface `SolverError::VarproNotSeparable`, not silently fall back to
    /// another solver or panic.
    #[test]
    fn fit_rejects_varpro_on_non_separable_graph() {
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), make_param(1.0, true));
        params.insert("center".into(), make_param(0.0, true));
        params.insert("sigma".into(), make_param(1.0, true));
        params.insert("gamma".into(), make_param(1.0, true));
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "v1".into(),
                model_type: ModelTypeStr::TrueVoigt,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let x: Vec<f64> = (0..10).map(|i| i as f64 * 0.1).collect();
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y: vec![0.0; 10],
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let opts = FitOptionsSpec {
            solver: "varpro".to_string(),
            ..default_options()
        };
        let err = fit(&graph, vec![dataset], &opts).expect_err(
            "solver='varpro' on a non-separable graph (true_voigt) must error, not fall back",
        );
        let expected: CoreError = SolverError::VarproNotSeparable {
            node: "v1".into(),
            model: "true_voigt",
        }
        .into();
        assert_eq!(format!("{err}"), format!("{expected}"));
    }

    // ------------------------------------------------------------------
    // `Solver::Global`'s max_iterations → DE-generation
    // budget mapping in `dispatch_solver`
    // ------------------------------------------------------------------

    /// A cheap single-parameter constant fit through `solver="global"`, used to
    /// exercise `dispatch_solver`'s DE-generation-budget mapping without the
    /// cost of a multi-peak DE search.
    fn constant_global_fit_inputs() -> (FitGraphSpec, MeasurementSpec) {
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert(
            "c".into(),
            ParameterSpec {
                value: 0.0,
                min: -10.0,
                max: 10.0,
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
                id: "const1".into(),
                model_type: ModelTypeStr::Constant,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let n = 10usize;
        let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let y = vec![3.0; n];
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
        (graph, dataset)
    }

    /// `options.max_iterations > 0` must map onto `DeConfig::max_gen`, capping
    /// the DE search at that many generations — see the comment on
    /// `Solver::Global` in `dispatch_solver`.
    #[test]
    fn dispatch_global_solver_uses_max_iterations_as_de_generation_budget() {
        let (graph, dataset) = constant_global_fit_inputs();
        let opts = FitOptionsSpec {
            solver: "global".to_string(),
            max_iterations: 7,
            ..default_options()
        };
        let result = fit(&graph, vec![dataset], &opts).expect("global fit should not error");
        let gens = result
            .n_de_generations
            .expect("global solver must report n_de_generations");
        assert!(
            gens <= 7,
            "max_iterations=7 must cap the DE generation budget at 7, got {gens}"
        );
    }

    /// `options.max_iterations == 0` must fall back to `DeConfig::default().max_gen`
    /// (100) rather than passing a zero-generation budget through to DE.
    #[test]
    fn dispatch_global_solver_falls_back_to_default_generation_budget_when_max_iterations_is_zero()
    {
        let (graph, dataset) = constant_global_fit_inputs();
        let opts = FitOptionsSpec {
            solver: "global".to_string(),
            max_iterations: 0,
            ..default_options()
        };
        let result = fit(&graph, vec![dataset], &opts)
            .expect("global fit with max_iterations=0 must still run, using the DE default");
        let gens = result
            .n_de_generations
            .expect("global solver must report n_de_generations");
        assert!(
            gens <= DeConfig::default().max_gen as u64,
            "max_iterations=0 must fall back to DeConfig::default().max_gen (100), got {gens}"
        );
    }

    // ------------------------------------------------------------------
    // `run_lm_solve`'s tolerance/delta0/max_delta
    // fallback and override branches
    // ------------------------------------------------------------------

    /// `options.tolerance <= 0.0` must fall back to the built-in default
    /// (`FitOptionsSpec::DEFAULT_TOLERANCE`) for the shared `tol` used by every
    /// driver, the `lm-legacy` oracle included, rather than handing
    /// `LevenbergMarquardt::with_tol` a non-positive tolerance (it panics).
    #[test]
    fn run_lm_solve_falls_back_to_default_tolerance_when_non_positive() {
        let (graph, dataset) = gaussian_fit_inputs(None);
        let opts = FitOptionsSpec {
            solver: "lm-legacy".to_string(),
            tolerance: 0.0,
            ..default_options()
        };
        let result = fit(&graph, vec![dataset], &opts)
            .expect("lm-legacy fit with tolerance<=0.0 should still run on the default");
        assert!(
            result.success,
            "lm-legacy should converge on a clean Gaussian even via the default tolerance; \
             message: {}",
            result.message
        );
    }

    /// An explicit `delta0`/`max_delta` must override the trust-region driver's
    /// own defaults (the `if let Some(..)` bodies in `run_lm_solve`), not be
    /// silently ignored.
    #[test]
    fn run_lm_solve_applies_explicit_delta0_and_max_delta_overrides() {
        let (graph, dataset) = gaussian_fit_inputs(None);
        let opts = FitOptionsSpec {
            solver: "dogleg".to_string(),
            delta0: Some(0.5),
            max_delta: Some(50.0),
            ..default_options()
        };
        let result = fit(&graph, vec![dataset], &opts)
            .expect("dogleg fit with explicit delta0/max_delta should not error");
        assert!(
            result.success,
            "dogleg should converge on a clean Gaussian with an explicit \
             delta0/max_delta override; message: {}",
            result.message
        );
    }

    // ------------------------------------------------------------------
    // Termination-reason mapping helpers
    // ------------------------------------------------------------------

    /// `faer_termination_str` must map every `spectrafit_levenberg_marquardt::Termination`
    /// variant to its stable snake_case string — including `NumericalError`,
    /// which no end-to-end fit in this suite naturally triggers.
    #[test]
    fn faer_termination_str_maps_numerical_error() {
        assert_eq!(
            faer_termination_str(spectrafit_levenberg_marquardt::Termination::NumericalError),
            "numerical_error"
        );
    }

    /// `map_termination` must translate every `levenberg_marquardt::TerminationReason`
    /// variant (the `lm-legacy` oracle's own type) onto our stable
    /// `spectrafit_types::TerminationReason`, independent of any particular fit
    /// reaching that termination naturally.
    #[test]
    fn map_termination_covers_every_lm_legacy_variant() {
        use levenberg_marquardt::TerminationReason as L;

        let cases: Vec<(L, TerminationReason)> = vec![
            (L::ResidualsZero, TerminationReason::ResidualsZero),
            (L::Orthogonal, TerminationReason::Orthogonal),
            (L::LostPatience, TerminationReason::MaxIterations),
            (
                L::NoImprovementPossible("test"),
                TerminationReason::NoImprovementPossible,
            ),
            (L::NoParameters, TerminationReason::NoParameters),
            (L::NoResiduals, TerminationReason::NoResiduals),
            (
                L::WrongDimensions("test"),
                TerminationReason::WrongDimensions,
            ),
            (L::Numerical("test"), TerminationReason::NumericalError),
            (L::User("test"), TerminationReason::UserCancelled),
        ];
        for (input, expected) in cases {
            let mapped = map_termination(&input);
            assert_eq!(
                mapped, expected,
                "map_termination({input:?}) should map to {expected:?}, got {mapped:?}"
            );
        }
    }

    // ── FitOptionsSpec.jacobian = "finite_difference" ───────────────────────

    /// A single Gaussian with deterministic, non-zero residuals so the
    /// covariance (and hence `stderr`) is not degenerate.
    fn fd_mode_gaussian_inputs() -> (FitGraphSpec, MeasurementSpec) {
        let n = 60usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -1.0 + 6.0 * i as f64 / (n - 1) as f64)
            .collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| gaussian(xi, 5.0, 2.0, 0.5) + 0.02 * (7.0 * xi).sin())
            .collect();
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), make_param(4.0, true));
        params.insert("center".into(), make_param(1.8, true));
        params.insert("sigma".into(), make_param(0.6, true));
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
        (graph, dataset)
    }

    /// Every solver path that consumes a Jacobian runs with the forced FD
    /// Jacobian: the fit converges to the analytic-mode optimum (to FD
    /// accuracy) and its post-fit `stderr` comes from the FD Jacobian (so it
    /// is not bit-identical to the analytic one). `irls` and `global` reach the
    /// LM core through `..options.clone()`, so the option must survive that.
    #[test]
    fn forced_fd_jacobian_runs_on_every_jacobian_consuming_solver() {
        let (graph, dataset) = fd_mode_gaussian_inputs();
        for solver in [
            "lm",
            "lm-legacy",
            "trf",
            "geodesic",
            "dogleg",
            "newton-cg",
            "irls",
            "global",
        ] {
            let opts = |jacobian| FitOptionsSpec {
                solver: solver.into(),
                jacobian,
                ..default_options()
            };
            let an = fit(&graph, vec![dataset.clone()], &opts(JacobianMode::Analytic))
                .expect("analytic fit");
            let fd = fit(
                &graph,
                vec![dataset.clone()],
                &opts(JacobianMode::FiniteDifference),
            )
            .expect("fd fit");
            assert!(an.success, "{solver}: analytic fit must converge");
            assert!(fd.success, "{solver}: fd fit must converge: {}", fd.message);
            let mut stderr_differs = false;
            for (k, pa) in &an.parameters {
                let pf = &fd.parameters[k];
                assert!(
                    (pa.value - pf.value).abs() <= 1e-5 * pa.value.abs().max(1.0),
                    "{solver} {k}: analytic {} vs fd {}",
                    pa.value,
                    pf.value
                );
                stderr_differs |= pa.stderr != pf.stderr;
            }
            assert!(
                stderr_differs,
                "{solver}: the fd-mode stderr must come from the FD Jacobian"
            );
        }
    }

    /// The default stays analytic: omitting the option and passing
    /// `JacobianMode::Analytic` explicitly give bit-identical results.
    #[test]
    fn default_jacobian_mode_is_bit_identical_to_explicit_analytic() {
        let (graph, dataset) = fd_mode_gaussian_inputs();
        let implicit = fit(&graph, vec![dataset.clone()], &FitOptionsSpec::default()).unwrap();
        let explicit = fit(
            &graph,
            vec![dataset],
            &FitOptionsSpec {
                jacobian: JacobianMode::Analytic,
                ..FitOptionsSpec::default()
            },
        )
        .unwrap();
        for (k, p) in &implicit.parameters {
            let q = &explicit.parameters[k];
            assert_eq!(p.value.to_bits(), q.value.to_bits(), "{k} value");
            assert_eq!(
                p.stderr.map(f64::to_bits),
                q.stderr.map(f64::to_bits),
                "{k} stderr"
            );
        }
        assert_eq!(implicit.chi2.to_bits(), explicit.chi2.to_bits());
    }

    /// `auto` on a VarPro-eligible graph runs TRF under the forced FD mode:
    /// bit-identical to an explicit `trf` + FD fit.
    #[test]
    fn auto_with_forced_fd_jacobian_runs_trf_instead_of_varpro() {
        let (graph, dataset) = make_varpro_inputs();
        assert!(
            graph_prefers_varpro(&graph),
            "fixture must be VarPro-eligible"
        );
        let opts = |solver: &str| FitOptionsSpec {
            solver: solver.into(),
            jacobian: JacobianMode::FiniteDifference,
            ..default_options()
        };
        let auto = fit(&graph, vec![dataset.clone()], &opts("auto")).expect("auto fd");
        let trf = fit(&graph, vec![dataset], &opts("trf")).expect("trf fd");
        for (k, p) in &auto.parameters {
            assert_eq!(p.value.to_bits(), trf.parameters[k].value.to_bits(), "{k}");
        }
        assert_eq!(auto.chi2.to_bits(), trf.chi2.to_bits());
        assert_eq!(auto.n_iter, trf.n_iter);
    }

    /// Explicit VarPro cannot honour the forced FD mode and says so.
    #[test]
    fn varpro_rejects_forced_fd_jacobian() {
        let (graph, dataset) = make_varpro_inputs();
        let opts = FitOptionsSpec {
            solver: "varpro".into(),
            jacobian: JacobianMode::FiniteDifference,
            ..default_options()
        };
        let err = fit(&graph, vec![dataset], &opts).expect_err("varpro + fd must error");
        let msg = err.to_string();
        assert!(
            msg.contains("finite_difference") && msg.contains("varpro"),
            "unexpected message: {msg}"
        );
    }

    // ── The stationarity gate on whole fits ──────────────────────────────────
    //
    // NIST StRD Misra1a/Misra1b (https://www.itl.nist.gov/div898/strd/nls/),
    // the same data and options as `tests/scenario/nist_strd/test_misra1{a,b}.py`
    // (lm, tolerance 1e-12, max_iterations 10000, both parameters min = 0). The
    // fit reaches the certified optimum and may stop on
    // `no_improvement_possible`; at a stationary end point that is a success.

    const MISRA_X: [f64; 14] = [
        77.6, 114.9, 141.1, 190.8, 239.9, 289.0, 332.8, 378.4, 434.8, 477.3, 536.8, 593.1, 689.1,
        760.0,
    ];
    const MISRA_Y: [f64; 14] = [
        10.07, 14.73, 17.94, 23.93, 29.61, 35.18, 40.02, 44.82, 50.76, 55.05, 61.01, 66.40, 75.47,
        81.78,
    ];

    fn misra_fit(model: ModelTypeStr, b1: f64, b2: f64) -> FitResultSpec {
        let lower0 = |value: f64| ParameterSpec {
            value,
            min: 0.0,
            max: f64::INFINITY,
            vary: true,
            expr: None,
            scale: None,
        };
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), lower0(b1));
        params.insert("rate".into(), lower0(b2));
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "m".into(),
                model_type: model,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![MISRA_X.to_vec()],
            y: MISRA_Y.to_vec(),
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let options = FitOptionsSpec {
            max_iterations: 10_000,
            tolerance: 1e-12,
            ..default_options()
        };
        fit(&graph, vec![dataset], &options).expect("Misra fit should not error")
    }

    #[test]
    fn misra_fits_at_the_certified_optimum_report_success() {
        // (model, start b1, start b2, certified b1, certified b2, certified RSS)
        let cases = [
            (
                ModelTypeStr::SaturatingExponential,
                500.0,
                1.0e-4,
                2.389_421_291_8e2,
                5.501_564_318_1e-4,
                1.245_513_889_4e-1,
            ),
            (
                ModelTypeStr::SaturatingExponential,
                250.0,
                5.0e-4,
                2.389_421_291_8e2,
                5.501_564_318_1e-4,
                1.245_513_889_4e-1,
            ),
            (
                ModelTypeStr::PowerSaturation,
                500.0,
                1.0e-4,
                3.379_974_616_3e2,
                3.903_909_128_7e-4,
                7.546_468_153_3e-2,
            ),
            (
                ModelTypeStr::PowerSaturation,
                300.0,
                2.0e-4,
                3.379_974_616_3e2,
                3.903_909_128_7e-4,
                7.546_468_153_3e-2,
            ),
        ];
        for (model, s1, s2, b1, b2, rss) in cases {
            let r = misra_fit(model.clone(), s1, s2);
            let got_b1 = r.parameters["m.amplitude"].value;
            let got_b2 = r.parameters["m.rate"].value;
            assert!(
                ((got_b1 - b1) / b1).abs() < 1e-6 && ((got_b2 - b2) / b2).abs() < 1e-6,
                "{model:?} from ({s1}, {s2}): ({got_b1}, {got_b2}) is not the certified optimum"
            );
            assert!(((r.chi2 - rss) / rss).abs() < 1e-8, "RSS {}", r.chi2);
            assert!(
                r.success,
                "{model:?} from ({s1}, {s2}) at the certified optimum must be a success \
                 (message: {})",
                r.message
            );
        }
    }

    /// The fit of `test_fit_json_boundary_success_path_serialises_result`
    /// (`tests/unit/spectrafit_core/test_binding_edge_paths.py`): a Gaussian
    /// (`sigma` min = 0, the rest unbounded) on three points of y = 2^(−x), lm,
    /// max_iterations 50, tolerance 1e-8. ln y is linear in x and a Gaussian's
    /// log is a concave parabola, so the RSS has no finite minimiser: it only
    /// tends to 0 as σ grows. With three points and three parameters J is square,
    /// so at any full-rank point with RSS > 0 the Gauss-Newton step removes the
    /// whole residual (predicted decrease = RSS). The budget stop is therefore
    /// not stationary and stays `success=false` under the gate.
    #[test]
    fn three_point_gaussian_without_finite_minimiser_is_not_success() {
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), make_param(1.0, true));
        params.insert("center".into(), make_param(0.0, true));
        params.insert(
            "sigma".into(),
            ParameterSpec {
                min: 0.0,
                ..make_param(1.0, true)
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
                id: "g".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![vec![0.0, 1.0, 2.0]],
            y: vec![1.0, 0.5, 0.25],
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let options = FitOptionsSpec {
            max_iterations: 50,
            ..default_options()
        };
        let r = fit(&graph, vec![dataset], &options).expect("fit should not error");
        assert_eq!(r.message, "max_iterations");
        assert!(r.chi2 > 0.0);
        assert!(
            !r.success,
            "a non-stationary budget stop must not be a success"
        );
    }

    /// A constant, a strong Gaussian and a weak shoulder with one-sided bounds
    /// only (heights ≥ 0, widths ≥ 0.1), on 401 points with a deterministic
    /// ±0.5 ripple; the start is a few percent off.
    fn one_sided_shoulder() -> (FitGraphSpec, MeasurementSpec) {
        let x: Vec<f64> = (0..401).map(|i| 0.25 * i as f64).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| {
                let ripple = 0.5 * ((i as f64) * 2.399_963).sin();
                10.0 + gaussian(xi, 100.0, 50.0, 4.0) + gaussian(xi, 3.0, 58.0, 3.0) + ripple
            })
            .collect();
        let bounded = |value: f64, min: f64| ParameterSpec {
            min,
            ..make_param(value, true)
        };
        let peak = |id: &str, a: f64, c: f64, w: f64| ModelNodeSpec {
            shared: Default::default(),
            id: id.into(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: [
                ("amplitude".to_string(), bounded(a, 0.0)),
                ("center".to_string(), make_param(c, true)),
                ("sigma".to_string(), bounded(w, 0.1)),
            ]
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
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "bg".into(),
                    model_type: ModelTypeStr::Constant,
                    dataset_index: None,
                    parameters: [("c".to_string(), make_param(9.7, true))]
                        .into_iter()
                        .collect(),
                    table: None,
                },
                peak("main", 96.0, 50.4, 4.2),
                peak("shoulder", 3.1, 57.8, 2.9),
            ],
            expr_edges: vec![],
        };
        let data = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma: Some(vec![0.5; 401]),
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        (graph, data)
    }

    /// The iterates of the faer LM driver with `cfg` on `graph`/`data`, built
    /// through the same pre-solve as [`fit`].
    fn lm_history(
        graph: &FitGraphSpec,
        data: MeasurementSpec,
        cfg: &spectrafit_levenberg_marquardt::StrategyConfig,
    ) -> Vec<Vec<f64>> {
        faer::set_global_parallelism(faer::Par::Seq);
        let pre = prepare_lm_pre_solve(graph, &[data]).expect("pre-solve");
        let (n_y, n_free) = (pre.y_all.len(), pre.free_keys.len());
        let mut problem = LmProblem {
            compiled: &pre.cg,
            free_keys: pre.free_keys.clone(),
            bounds: pre.bounds.clone(),
            all_params: pre.all_params.clone(),
            node_param_bufs: pre.node_param_bufs.clone(),
            free_to_node_param: pre.free_to_node_param.clone(),
            tied_to_node_param: pre.tied_to_node_param.clone(),
            x_concat: pre.x_all.clone(),
            y_concat: pre.y_all.clone(),
            params: pre.init_params.clone(),
            scales: pre.scales.clone(),
            sigma: vec![1.0; pre.y_all.len()],
            whitening: None,
            jacobian_mode: JacobianMode::Analytic,
            residual_buf: RefCell::new(vec![0.0; n_y]),
            jacobian_buf: RefCell::new(vec![0.0; n_y * n_free]),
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
        };
        spectrafit_levenberg_marquardt::minimize(&mut problem, cfg).params_history
    }

    /// `trf` takes `lm`'s steps bit for bit on one-sided bounds: both damp
    /// per column (Moré) and its bound-distance scaling is inert there. With
    /// the isotropic damping of the driver it takes other steps, so on such a
    /// problem the damping is the only thing that could tell the two apart.
    #[test]
    fn trf_steps_like_lm_on_one_sided_bounds() {
        use spectrafit_levenberg_marquardt::{select_regime, Damping, StrategyConfig};
        let (graph, data) = one_sided_shoulder();
        let kind = select_regime(401, 7);
        let lm = lm_strategy(Solver::Lm, kind, 1e-8, 1600, usize::MAX);
        let trf = lm_strategy(Solver::Trf, kind, 1e-8, 1600, usize::MAX);
        assert!(trf.bound_scaling && !lm.bound_scaling);
        assert_eq!(lm.damping, Damping::More);
        assert_eq!(trf.damping, Damping::More);
        let trf_isotropic = StrategyConfig {
            damping: Damping::IsotropicRms,
            ..trf
        };

        let h_lm = lm_history(&graph, data.clone(), &lm);
        let h_trf = lm_history(&graph, data.clone(), &trf);
        let h_trf_isotropic = lm_history(&graph, data, &trf_isotropic);
        assert!(
            h_lm.len() > 2,
            "too few iterates to compare: {}",
            h_lm.len()
        );
        assert_eq!(h_trf, h_lm);
        assert_ne!(h_trf_isotropic, h_lm);
    }

    /// A constant (truth 0.4) and one Gaussian (amplitude 20, center 50,
    /// width 4) on 201 points with a deterministic ±0.05 ripple, started at
    /// `start` = (constant, amplitude, width) with center 50.3, and with
    /// `bounds` = `(min, max)` on those three parameters (the center is free).
    fn peak_on_constant(
        start: [f64; 3],
        bounds: [(f64, f64); 3],
    ) -> (FitGraphSpec, MeasurementSpec) {
        let x: Vec<f64> = (0..201).map(|i| 0.5 * i as f64).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| {
                let ripple = 0.05 * ((i as f64) * 2.399_963).sin();
                0.4 + gaussian(xi, 20.0, 50.0, 4.0) + ripple
            })
            .collect();
        let bounded = |k: usize| ParameterSpec {
            min: bounds[k].0,
            max: bounds[k].1,
            ..make_param(start[k], true)
        };
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "bg".into(),
                    model_type: ModelTypeStr::Constant,
                    dataset_index: None,
                    parameters: [("c".to_string(), bounded(0))].into_iter().collect(),
                    table: None,
                },
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "peak".into(),
                    model_type: ModelTypeStr::Gaussian,
                    dataset_index: None,
                    parameters: [
                        ("amplitude".to_string(), bounded(1)),
                        ("center".to_string(), make_param(50.3, true)),
                        ("sigma".to_string(), bounded(2)),
                    ]
                    .into_iter()
                    .collect(),
                    table: None,
                },
            ],
            expr_edges: vec![],
        };
        let data = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma: Some(vec![0.05; 201]),
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        (graph, data)
    }

    /// Asserts that `trf` takes `lm`'s steps bit for bit on `graph`/`data`,
    /// and that some iterate after the start and before the last one lies
    /// within distance 1 of a bound (so a scaling acting on one-sided bounds
    /// there would act on a step that is taken).
    ///
    /// # Panics
    ///
    /// If the parameters are scaled, no such iterate exists, or the
    /// trajectories differ.
    fn assert_trf_steps_like_lm_near_a_bound(graph: &FitGraphSpec, data: MeasurementSpec) {
        use spectrafit_levenberg_marquardt::select_regime;
        let pre = prepare_lm_pre_solve(graph, std::slice::from_ref(&data)).expect("pre-solve");
        assert!(pre.scales.iter().all(|&s| s == 1.0), "{:?}", pre.scales);
        let kind = select_regime(pre.y_all.len(), pre.free_keys.len());
        let lm = lm_strategy(Solver::Lm, kind, 1e-10, 1000, usize::MAX);
        let trf = lm_strategy(Solver::Trf, kind, 1e-10, 1000, usize::MAX);

        let h_lm = lm_history(graph, data.clone(), &lm);
        let h_trf = lm_history(graph, data, &trf);
        assert!(h_lm.len() > 2, "too few iterates: {}", h_lm.len());
        let closest = h_lm[1..h_lm.len() - 1]
            .iter()
            .flat_map(|p| {
                p.iter()
                    .zip(&pre.bounds)
                    .map(|(&x, &(lo, hi))| (x - lo).min(hi - x))
            })
            .fold(f64::INFINITY, f64::min);
        assert!(
            closest < 1.0,
            "no step was taken from within 1 of a bound: {closest}"
        );
        assert_eq!(h_trf, h_lm);
    }

    /// `trf` takes `lm`'s steps bit for bit where iterates come within
    /// distance 1 of one-sided lower bounds they move toward: the constant
    /// (start 0.9, bound 0) and the width (start 4.6, bound 3.5). A capped
    /// distance scaling `v = min(dist, 1)` on one-sided bounds would change
    /// those steps; the iterates of [`trf_steps_like_lm_on_one_sided_bounds`]
    /// stay too far from their bounds to show it.
    #[test]
    fn trf_steps_like_lm_near_one_sided_lower_bounds() {
        let inf = f64::INFINITY;
        let (graph, data) =
            peak_on_constant([0.9, 19.0, 4.6], [(0.0, inf), (0.0, inf), (3.5, inf)]);
        assert_trf_steps_like_lm_near_a_bound(&graph, data);
    }

    /// The same for one-sided upper bounds approached from below: the
    /// constant (start −0.2, bound 0.9), the amplitude (start 19, bound 20.5)
    /// and the width (start 3.4, bound 4.5), each above its truth.
    #[test]
    fn trf_steps_like_lm_near_one_sided_upper_bounds() {
        let inf = f64::INFINITY;
        let (graph, data) =
            peak_on_constant([-0.2, 19.0, 3.4], [(-inf, 0.9), (-inf, 20.5), (-inf, 4.5)]);
        assert_trf_steps_like_lm_near_a_bound(&graph, data);
    }

    /// `auto` that does not route to VarPro is configured exactly as `trf`.
    #[test]
    fn auto_takes_the_trf_strategy() {
        use spectrafit_levenberg_marquardt::{Damping, StepKind};
        let auto = lm_strategy(Solver::Auto, StepKind::NormalEqLlt, 1e-8, 100, usize::MAX);
        let trf = lm_strategy(Solver::Trf, StepKind::NormalEqLlt, 1e-8, 100, usize::MAX);
        assert_eq!(format!("{auto:?}"), format!("{trf:?}"));
        let geodesic = lm_strategy(
            Solver::Geodesic,
            StepKind::NormalEqLlt,
            1e-8,
            100,
            usize::MAX,
        );
        assert!(geodesic.geodesic && !geodesic.bound_scaling);
        assert_eq!(geodesic.damping, Damping::More);
    }

    /// A peak over two datasets without σ, far enough from the start that no solver gets there in
    /// a few evaluations, with its width bounded on request.
    fn two_datasets_without_sigma(bounded: bool) -> (FitGraphSpec, Vec<MeasurementSpec>) {
        let free = |v: f64, max: Option<f64>| serde_json::json!({"value": v, "min": null, "max": max, "vary": true});
        let graph = serde_json::from_value(serde_json::json!({
            "schema_version": "0.1", "expr_edges": [],
            "nodes": [{"id": "g", "model_type": "gaussian", "parameters": {
                "amplitude": free(1.0, None), "center": free(1.0, None),
                "sigma": free(2.0, bounded.then_some(9.0))}}],
        }))
        .expect("graph");
        let data = |ripple: f64| {
            let x: Vec<f64> = (0..25).map(|i| -3.0 + 0.25 * f64::from(i)).collect();
            let y = x
                .iter()
                .enumerate()
                .map(|(i, x)| 5.0 * (-0.5 * x * x).exp() + ripple * ((7 * i % 11) as f64 - 5.0));
            let y: Vec<f64> = y.collect();
            serde_json::from_value(serde_json::json!({"x": [x], "y": y})).expect("data")
        };
        (graph, vec![data(0.01), data(0.03)])
    }

    /// One pass of `solver` over [`two_datasets_without_sigma`] with `left` evaluations left, and what
    /// is left after it. `None` leaves the whole budget.
    fn one_pass(
        solver: &str,
        bounded: bool,
        left: Option<usize>,
    ) -> (Result<Fitted, CoreError>, usize) {
        let (graph, datasets) = two_datasets_without_sigma(bounded);
        let options = FitOptionsSpec {
            solver: solver.into(),
            max_iterations: 200,
            ..FitOptionsSpec::default()
        };
        let mut passes = passes(&graph, &datasets, &options, 3);
        let before = left.unwrap_or(passes.left);
        passes.left = before;
        let noise = NoiseModel::with_scales(&datasets, &[1.0, 1.0]);
        let result = passes.fit(&graph, &noise);
        (result, before - passes.left)
    }

    /// A pass gets what is left of the budget of the loop, not `max_iterations` of the request: 8
    /// evaluations are 2 iterations with 3 free parameters, and the solver stops there.
    #[test]
    fn a_pass_stops_at_what_is_left_of_the_budget() {
        for solver in ["lm", "lm-legacy", "trf", "dogleg", "newton-cg"] {
            let result = one_pass(solver, false, Some(8)).0.expect("a result");
            assert_eq!(result.message, "max_iterations", "{solver}");
            assert_eq!(result.n_func_evals, Some(8), "{solver}");
            let result = one_pass(solver, false, None).0.expect("a result");
            assert!(result.n_func_evals > Some(8), "{solver}");
        }
    }

    /// Every solver that enters the loop over the noise scales pays for each pass. `irls` has no such
    /// loop, and `global` enters it with the `lm` of its refinements.
    ///
    /// | solver | graph | charge |
    /// |---|---|---|
    /// | `lm` family, `auto` with a bound | any | the evaluations its result reports |
    /// | `varpro` with a bound | bounded | the evaluations its result reports |
    /// | `varpro`, `auto` | unbounded | a part of a single fit, its result reports none |
    #[test]
    fn every_solver_of_the_loop_pays_for_a_pass() {
        let family = [
            "lm",
            "lm-legacy",
            "trf",
            "geodesic",
            "dogleg",
            "newton-cg",
            "varpro",
            "auto",
        ];
        for solver in family {
            for bounded in [false, true] {
                let (result, charge) = one_pass(solver, bounded, None);
                let result = result.expect("a result");
                let counts = (result.n_func_evals, result.n_jac_evals);
                if let (Some(model), Some(jacobian)) = counts {
                    assert!(model > 0, "{solver}");
                    assert_eq!(charge as u64, model + jacobian, "{solver}");
                } else {
                    assert_eq!(counts, (None, None));
                    assert!(!bounded && ["varpro", "auto"].contains(&solver), "{solver}");
                    assert!(charge > 1 && charge < 800, "{solver}: {charge}");
                }
            }
        }
    }
}
