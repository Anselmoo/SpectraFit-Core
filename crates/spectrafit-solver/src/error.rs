//! Solver-level error type.
//!
//! [`SolverError`] is defined as the typed error shape for boundary-crossing
//! solver failures. Most functions return `CoreError`.

use spectrafit_types::{CoreError, SpecErrorKind};
use thiserror::Error;

/// Errors originating in the solver layer.
#[derive(Debug, Error)]
pub enum SolverError {
    /// A free-key or parameter lookup inside the dispatch path failed.
    ///
    /// Typically caused by malformed graph input (a `free_key` that does not
    /// match `"node_id.param_name"` format, or a node/parameter that the
    /// compiled graph promised but the spec does not contain).
    #[error("dispatch error: {0}")]
    Dispatch(String),

    /// The global optimiser (Differential Evolution) could not produce a
    /// finite-cost candidate, e.g. because all population members diverged.
    #[error("global optimisation failed: {0}")]
    GlobalFailure(String),

    /// The post-fit covariance matrix is ill-conditioned (the condition
    /// number κ was above the safe threshold). The post-fit step does not
    /// raise it: a covariance it cannot form is reported as `None` with a
    /// result warning instead.
    #[error("postfit covariance ill-conditioned: κ={kappa:e}")]
    IllConditioned {
        /// The condition number κ = σ_max / σ_min of JᵀJ at the solution.
        kappa: f64,
    },

    /// An IRLS weight-update iteration encountered a numerical failure.
    #[error("irls weight update failed: {0}")]
    IrlsFailure(String),

    /// The graph is not separable but VarPro was explicitly requested.
    #[error(
        "solver='varpro' requested but graph is not separable: the model '{model}' of node '{node}' does not \
         offer its height or another linear parameter to this solver; use solver='lm', 'trf', or 'geodesic'"
    )]
    VarproNotSeparable {
        /// The first node that is in the way.
        node: String,
        /// Its model.
        model: &'static str,
    },

    /// VarPro follows a tie only when one shape parameter equals another.
    #[error(
        "solver='varpro' supports only tied parameters that equal another one as it is, and none that it \
         solves for linearly (such as an amplitude), but '{node}.{param}' is tied; use solver='lm', 'trf', \
         or 'geodesic'"
    )]
    VarproTiesUnsupported {
        /// The node of the first tied parameter of the request.
        node: String,
        /// Its name in that node.
        param: String,
    },

    /// VarPro solves for the heights of single curves and cannot see through an operator (the payload is
    /// its id).
    #[error(
        "solver='varpro' does not support operators (convolution or background '{0}'); use \
         solver='lm', 'trf', or 'geodesic'"
    )]
    VarproOperatorsUnsupported(String),

    /// A solver that cannot keep the relations of a graph (the payload is its name).
    #[error(
        "solver='{0}' does not support relations between parameters; use solver='lm', 'trf', 'geodesic', \
         'dogleg', 'newton-cg', 'lm-legacy', 'irls', 'global' or 'auto'"
    )]
    RelationsUnsupported(&'static str),

    /// A finite-difference Jacobian was asked for in a graph with a model that a solver of
    /// differential equations evaluates (the payload is the id of the node).
    #[error(
        "jacobian='finite_difference' does not support the model 'kinetic_ode' (node '{0}'): its curve has \
         the tolerance of a solver, and a difference of two curves is that tolerance divided by the \
         step; use jacobian='analytic', which integrates the derivatives"
    )]
    OdeFiniteDifferenceUnsupported(String),

    /// VarPro projects the datasets one by one when a node belongs to one of them, which a linear parameter
    /// of all datasets does not allow (the payload is the id of its node).
    #[error(
        "solver='varpro' solves for the linear parameters of each dataset on its own when a node has a \
         dataset_index, but '{0}' has a free one for all datasets; give each dataset its own node, or use \
         solver='lm', 'trf', or 'geodesic'"
    )]
    VarproDatasetScopingUnsupported(String),

    /// `FitOptionsSpec.solver` did not match any recognised solver name.
    ///
    /// Previously an unrecognised string (e.g. a typo like `"lmm"` or a
    /// wrong-case `"Trf"`) silently fell back to the LM default instead of
    /// erroring, which could mask a misconfigured fit with a plausible-looking
    /// but unintended result.
    #[error(
        "unrecognised solver '{0}' — expected one of: \"lm\", \"lm-legacy\", \"trf\", \
         \"geodesic\", \"dogleg\", \"newton-cg\", \"varpro\", \"nnls\", \"auto\", \"global\", \
         \"irls\" (optionally \"irls:huber\"/\"irls:bisquare\"/\"irls:cauchy\")"
    )]
    UnrecognisedSolver(String),

    /// The `<weight>` suffix of an `\"irls:<weight>\"` solver string did not
    /// match any recognised robust weight function.
    ///
    /// Previously an unrecognised suffix (e.g. `\"irls:buisquare\"`) silently
    /// fell back to Huber instead of erroring.
    #[error("unrecognised irls weight function '{0}' — expected one of: \"huber\", \"bisquare\" (or \"biweight\"), \"cauchy\"")]
    UnrecognisedWeightFn(String),

    /// `FitOptionsSpec.eta` (the Dogleg / Newton-CG step-acceptance
    /// threshold) was not finite and in `[0.0, 0.25)`.
    ///
    /// `TrustRegionConfig::eta` only shrinks the trust-region radius when
    /// `ρ < 0.25`; an `eta >= 0.25` opens a band in which a step is rejected
    /// without shrinking the radius, so the driver can spin to `max_nfev`
    /// instead of failing cleanly. The driver itself only guards this with a
    /// `debug_assert!`, which compiles out of release builds, so this is the
    /// check that actually enforces the bound for callers that reach the
    /// Rust core directly (the JSON `fit` entrypoint, not just the Pydantic
    /// `FitOptions` validator).
    #[error("eta must be finite and in [0.0, 0.25); got {0}")]
    InvalidEta(f64),

    /// A limit of `FitOptionsSpec.budget` was 0. The start alone takes one evaluation.
    #[error("budget.{0} must be at least 1")]
    InvalidBudget(&'static str),

    /// `FitOptionsSpec.ridge` is not above 0 and at most 1e300.
    #[error(
        "ridge must be finite, above 0 and at most 1e300, or left out for no penalty; got {0}"
    )]
    InvalidRidge(f64),

    /// `FitOptionsSpec.ridge` with a solver that does not minimise a penalised χ² (the payload is its
    /// name).
    #[error("solver='{0}' does not support ridge; use solver='varpro' or 'auto'")]
    RidgeUnsupported(String),

    /// `budget.max_nfev` does not pay for the first population of the `global` search and
    /// as many evaluations again for the refinements.
    #[error(
        "budget.max_nfev = {given} is too small for solver='global': the search over this \
         graph needs at least {needed} evaluations"
    )]
    BudgetTooSmall {
        /// The limit of the request.
        given: usize,
        /// The smallest limit the solver accepts for this graph.
        needed: usize,
    },

    /// `solver="varpro"` was requested with `FitOptionsSpec.jacobian =
    /// "finite_difference"`. VarPro differentiates its basis functions through
    /// the kernels and has no graph-level residual Jacobian to replace, so it
    /// cannot honour the forced finite-difference mode; rejecting it keeps that
    /// mode from silently running analytic derivatives.
    #[error(
        "solver='varpro' does not support jacobian='finite_difference'; \
         use solver='lm', 'trf', or 'geodesic'"
    )]
    VarproFiniteDifferenceUnsupported,

    /// `solver="varpro"` was requested on a graph where a peak's `amplitude`
    /// is fixed while one of its shape parameters is free (the payload is the
    /// node id). Variable projection can hold a fixed term only when it does
    /// not depend on the nonlinear parameters; a fixed amplitude times a shape
    /// with a free parameter does, so it cannot honour that `vary = false`.
    #[error(
        "solver='varpro' does not support a fixed amplitude with a free shape \
         parameter (node '{0}'); use solver='lm', 'trf', or 'geodesic'"
    )]
    VarproFixedAmplitudeUnsupported(String),

    /// `solver="nnls"` was requested for a curve that is not linear in this free or tied
    /// parameter, whose model does not offer it as a linear one, or whose ties are not affine.
    #[error(
        "solver='nnls' solves a fit that is linear in its free parameters, but the curve is not \
         linear in '{node}.{param}', or its model does not offer that parameter to this solver; fix it, or \
         use solver='lm' or 'trf'"
    )]
    NnlsNonlinear {
        /// The node of the parameter.
        node: String,
        /// Its name in that node.
        param: String,
    },

    /// `solver="nnls"` was requested with `FitOptionsSpec.jacobian = "finite_difference"`. Its
    /// answer is as exact as the derivatives, so it takes the analytic ones only.
    #[error(
        "solver='nnls' does not support jacobian='finite_difference'; \
         use solver='lm', 'trf', or 'geodesic'"
    )]
    NnlsFiniteDifferenceUnsupported,

    /// An option of the search of `solver="global"` with a solver that does not search.
    #[error(
        "solver='{solver}' does not support {option}, an option of the search; use solver='global'"
    )]
    SearchOptionUnsupported {
        /// The option.
        option: &'static str,
        /// The solver of the request.
        solver: &'static str,
    },

    /// A first population for the search over a graph with relations, whose variables are not the
    /// parameters of the graph.
    #[error("de_init does not support relations between parameters; leave one of the two out")]
    PopulationWithRelations,

    /// `FitOptionsSpec.de_refine_top_k` is 0. The result itself is a minimum.
    #[error("de_refine_top_k must be at least 1, or left out for no list of minima")]
    InvalidRefineTopK,

    /// The fit ends with a tied parameter outside its own `min` or `max`, which no solver
    /// enforces.
    #[error(
        "'{node}.{param}' is tied and ends at {value:e}, outside its {limit}; a fit keeps only \
         the free parameters within their limits, so free it and tie another parameter \
         instead, or change the limit"
    )]
    TiedOutsideLimits {
        /// The node of the tied parameter.
        node: String,
        /// Its name in that node.
        param: String,
        /// Its value at the end of the fit.
        value: f64,
        /// The limit it breaks, `"min of <number>"` or `"max of <number>"`.
        limit: String,
    },

    /// The confidence level of an interval is not between 0 and 1.
    #[error("the level of an interval must be above 0 and below 1; got {0}")]
    InvalidLevel(f64),

    /// The parameter of an interval is not a free parameter of the graph (the payload is its
    /// name).
    #[error("'{0}' is not a free parameter of the graph")]
    NotFree(String),

    /// The profile of χ² needs a solver that minimises χ² from a start (the payload is the solver
    /// of the request).
    #[error(
        "solver='{0}' does not support an interval from the profile of chi2; use solver='lm', \
         'trf', or 'auto'"
    )]
    ProfileUnsupported(String),

    /// `FitOptionsSpec.objective = "poisson"` with a solver that minimises only sums of squares, or finds its
    /// own weights.
    #[error(
        "solver='{0}' does not support objective='poisson'; use 'lm', 'trf', 'geodesic', 'dogleg', \
         'newton-cg', 'lm-legacy' or 'auto'"
    )]
    PoissonUnsupported(&'static str),

    /// Correlated noise ([`NoiseSpec`](spectrafit_types::NoiseSpec)) with a solver that takes the points as
    /// independent.
    #[error("solver='{solver}' does not support correlated noise (MeasurementData.noise)")]
    NoiseModelUnsupported {
        /// The solver.
        solver: &'static str,
    },

    /// The Poisson objective beside something that says how large the noise is, or a penalty.
    #[error(
        "objective='poisson' does not go with {0}: the variance of a count is the curve itself; leave one of them out"
    )]
    PoissonWith(&'static str),

    /// `FitOptionsSpec.jacobian_mode` with a solver that has only the dense Jacobian.
    #[error("solver='{solver}' does not support jacobian_mode='{mode}'; use solver='lm', 'trf' or 'auto'")]
    JacobianModeUnsupported {
        /// The mode of the request.
        mode: &'static str,
        /// The solver.
        solver: &'static str,
    },

    /// `FitOptionsSpec.jacobian_mode` beside something that needs all rows of the Jacobian.
    #[error("jacobian_mode='{mode}' does not go with {what}, which needs the whole Jacobian; leave one of them out")]
    JacobianModeWith {
        /// The mode of the request.
        mode: &'static str,
        /// What needs all rows.
        what: &'static str,
    },

    /// `jacobian_mode = "chunked"` with a node of a single dataset (the payload is its id).
    #[error(
        "jacobian_mode='chunked' does not support node '{0}' with a dataset_index; \
         leave jacobian_mode out"
    )]
    ChunkedScoped(String),

    /// `jacobian_mode = "chunked"` with more free parameters (the payload) than the normal equations are used for.
    #[error(
        "jacobian_mode='chunked' does not support {0} free parameters: above 40 the step is taken from the \
         singular values of the whole Jacobian; leave jacobian_mode out"
    )]
    ChunkedSvd(usize),

    /// `jacobian_mode = "block_arrow"` for a graph whose parameters do not each belong to one dataset or to all.
    #[error(
        "jacobian_mode='block_arrow' needs free parameters that each belong to one of several datasets or, in nodes \
         without a dataset_index, to all of them; the graph has {0}"
    )]
    NoBlockArrow(&'static str),

    /// The rise of χ² at the end of an interval has no known distribution for this noise model.
    #[error(
        "an interval from the profile of chi2 needs sigma for all datasets or for none, and \
         noise_scale='common'"
    )]
    ProfileNoiseModel,

    /// The rise of a penalised χ² has no known distribution either.
    #[error("an interval from the profile of chi2 needs a fit without ridge")]
    ProfileRidge,

    /// The fits of a profile of χ² did not give an interval.
    #[error("no interval from the profile of chi2: {0}")]
    ProfileFailure(String),
}

/// Map [`SolverError`] to the workspace-wide [`CoreError`].
///
/// Symmetric to `From<GraphError> for CoreError` in the graph crate: the
/// solver produces typed `SolverError` variants internally; the PyO3 boundary
/// layer (`spectrafit-core`) and the rest of the workspace consume
/// `CoreError`, so this conversion lets `?` flatten without losing the
/// `Display` message.
///
/// An unknown solver or weight-function name, an `eta` out of range and the
/// VarPro capability errors are invalid specifications and become
/// [`CoreError::Spec`]; their display text stays `"evaluation error: "`
/// followed by the `SolverError` message, as before.
impl From<SolverError> for CoreError {
    fn from(value: SolverError) -> Self {
        let spec_kind = match &value {
            SolverError::UnrecognisedSolver(_) => Some(SpecErrorKind::UnrecognisedSolver),
            SolverError::UnrecognisedWeightFn(_)
            | SolverError::InvalidEta(_)
            | SolverError::InvalidBudget(_)
            | SolverError::InvalidRefineTopK
            | SolverError::InvalidRidge(_)
            | SolverError::InvalidLevel(_)
            | SolverError::ProfileNoiseModel
            | SolverError::ProfileRidge
            | SolverError::PoissonWith(_)
            | SolverError::BudgetTooSmall { .. } => Some(SpecErrorKind::InvalidOption),
            SolverError::NotFree(_) => Some(SpecErrorKind::UnknownParameter),
            SolverError::VarproNotSeparable { .. }
            | SolverError::VarproTiesUnsupported { .. }
            | SolverError::VarproOperatorsUnsupported(_)
            | SolverError::OdeFiniteDifferenceUnsupported(_)
            | SolverError::VarproDatasetScopingUnsupported(_)
            | SolverError::VarproFiniteDifferenceUnsupported
            | SolverError::VarproFixedAmplitudeUnsupported(_)
            | SolverError::NnlsNonlinear { .. }
            | SolverError::NnlsFiniteDifferenceUnsupported
            | SolverError::RidgeUnsupported(_)
            | SolverError::SearchOptionUnsupported { .. }
            | SolverError::PopulationWithRelations
            | SolverError::RelationsUnsupported(_)
            | SolverError::TiedOutsideLimits { .. }
            | SolverError::ProfileUnsupported(_)
            | SolverError::PoissonUnsupported(_)
            | SolverError::NoiseModelUnsupported { .. }
            | SolverError::JacobianModeUnsupported { .. }
            | SolverError::JacobianModeWith { .. } => Some(SpecErrorKind::UnsupportedBySolver),
            SolverError::ChunkedScoped(_) => Some(SpecErrorKind::ChunkedUnsupportedScoped),
            SolverError::NoBlockArrow(_) => Some(SpecErrorKind::BlockArrowUnsupported),
            SolverError::ChunkedSvd(_) => Some(SpecErrorKind::ChunkedUnsupportedSvd),
            _ => None,
        };
        if let Some(kind) = spec_kind {
            let (node, param) = match &value {
                SolverError::VarproNotSeparable { node, .. }
                | SolverError::VarproFixedAmplitudeUnsupported(node)
                | SolverError::ChunkedScoped(node)
                | SolverError::OdeFiniteDifferenceUnsupported(node)
                | SolverError::VarproDatasetScopingUnsupported(node)
                | SolverError::VarproOperatorsUnsupported(node) => (Some(node.clone()), None),
                SolverError::VarproTiesUnsupported { node, param }
                | SolverError::NnlsNonlinear { node, param }
                | SolverError::TiedOutsideLimits { node, param, .. } => {
                    (Some(node.clone()), Some(param.clone()))
                }
                _ => (None, None),
            };
            return CoreError::Spec {
                kind,
                node,
                param,
                message: format!("evaluation error: {value}"),
            };
        }
        match value {
            // The solver-specific failure modes map to the dedicated
            // `CoreError::Solver` variant so callers downstream can recognise
            // "the solver ran but did not produce a usable answer" as distinct
            // from a graph compilation problem.
            SolverError::GlobalFailure(_)
            | SolverError::IllConditioned { .. }
            | SolverError::ProfileFailure(_)
            | SolverError::IrlsFailure(_) => CoreError::Solver(value.to_string()),
            // Dispatch / setup-time failures (malformed graph input, VarPro
            // capability mismatches, etc.) are evaluation-domain errors.
            SolverError::Dispatch(_)
            | SolverError::VarproNotSeparable { .. }
            | SolverError::VarproTiesUnsupported { .. }
            | SolverError::VarproOperatorsUnsupported(_)
            | SolverError::OdeFiniteDifferenceUnsupported(_)
            | SolverError::VarproDatasetScopingUnsupported(_)
            | SolverError::VarproFiniteDifferenceUnsupported
            | SolverError::VarproFixedAmplitudeUnsupported(_)
            | SolverError::NnlsNonlinear { .. }
            | SolverError::NnlsFiniteDifferenceUnsupported
            | SolverError::TiedOutsideLimits { .. }
            | SolverError::UnrecognisedSolver(_)
            | SolverError::UnrecognisedWeightFn(_)
            | SolverError::InvalidRidge(_)
            | SolverError::RidgeUnsupported(_)
            | SolverError::SearchOptionUnsupported { .. }
            | SolverError::PopulationWithRelations
            | SolverError::InvalidRefineTopK
            | SolverError::RelationsUnsupported(_)
            | SolverError::InvalidEta(_)
            | SolverError::InvalidBudget(_)
            | SolverError::InvalidLevel(_)
            | SolverError::NotFree(_)
            | SolverError::ProfileUnsupported(_)
            | SolverError::PoissonUnsupported(_)
            | SolverError::NoiseModelUnsupported { .. }
            | SolverError::PoissonWith(_)
            | SolverError::JacobianModeUnsupported { .. }
            | SolverError::JacobianModeWith { .. }
            | SolverError::ChunkedScoped(_)
            | SolverError::ChunkedSvd(_)
            | SolverError::NoBlockArrow(_)
            | SolverError::ProfileNoiseModel
            | SolverError::ProfileRidge
            | SolverError::BudgetTooSmall { .. } => CoreError::Eval(value.to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varpro_not_separable_maps_to_spec() {
        let (node, model) = ("v".to_owned(), "true_voigt");
        let e: CoreError = SolverError::VarproNotSeparable { node, model }.into();
        assert_eq!(e.kind(), "unsupported_by_solver");
        assert_eq!(e.place(), (Some("v"), None));
        assert_eq!(
            e.to_string(),
            "evaluation error: solver='varpro' requested but graph is not separable: the model 'true_voigt' \
             of node 'v' does not offer its height or another linear parameter to this solver; use solver='lm', \
             'trf', or 'geodesic'"
        );
    }

    #[test]
    fn varpro_fixed_amplitude_names_the_node() {
        let e: CoreError = SolverError::VarproFixedAmplitudeUnsupported("g2".into()).into();
        match e {
            CoreError::Spec { kind, node, .. } => {
                assert_eq!(kind, SpecErrorKind::UnsupportedBySolver);
                assert_eq!(node.as_deref(), Some("g2"));
            }
            other => panic!("expected CoreError::Spec, got {other:?}"),
        }
    }

    #[test]
    fn varpro_ties_name_the_target() {
        let (node, param) = ("b".to_owned(), "sigma".to_owned());
        let e: CoreError = SolverError::VarproTiesUnsupported { node, param }.into();
        assert!(e.to_string().contains("'b.sigma' is tied"), "{e}");
        match e {
            CoreError::Spec {
                kind, node, param, ..
            } => {
                assert_eq!(kind, SpecErrorKind::UnsupportedBySolver);
                assert_eq!(node.as_deref(), Some("b"));
                assert_eq!(param.as_deref(), Some("sigma"));
            }
            other => panic!("expected CoreError::Spec, got {other:?}"),
        }
    }

    #[test]
    fn global_failure_maps_to_solver() {
        let e: CoreError = SolverError::GlobalFailure("nan".into()).into();
        match e {
            CoreError::Solver(msg) => assert!(msg.contains("nan")),
            other => panic!("expected CoreError::Solver, got {other:?}"),
        }
    }

    #[test]
    fn ill_conditioned_maps_to_solver() {
        let e: CoreError = SolverError::IllConditioned { kappa: 1e20 }.into();
        match e {
            CoreError::Solver(msg) => assert!(msg.contains("ill-conditioned")),
            other => panic!("expected CoreError::Solver, got {other:?}"),
        }
    }

    #[test]
    fn unrecognised_solver_maps_to_spec() {
        let e: CoreError = SolverError::UnrecognisedSolver("lmm".into()).into();
        assert_eq!(e.kind(), "unrecognised_solver");
        let msg = e.to_string();
        assert!(msg.starts_with("evaluation error: unrecognised solver 'lmm'"));
        assert!(msg.contains("expected one of"));
    }

    #[test]
    fn unrecognised_weight_fn_maps_to_spec() {
        let e: CoreError = SolverError::UnrecognisedWeightFn("buisquare".into()).into();
        assert_eq!(e.kind(), "invalid_option");
        let msg = e.to_string();
        assert!(msg.contains("buisquare"));
        assert!(msg.contains("expected one of"));
    }

    #[test]
    fn invalid_eta_maps_to_spec() {
        let e: CoreError = SolverError::InvalidEta(0.5).into();
        assert_eq!(e.kind(), "invalid_option");
        assert_eq!(
            e.to_string(),
            "evaluation error: eta must be finite and in [0.0, 0.25); got 0.5"
        );
    }
}
