//! `jacobian_mode`: which fits can do without the whole Jacobian, and the typed refusal of all others.
//!
//! Nothing falls back to the dense path in silence, since the caller chose the option for a problem whose
//! Jacobian may not fit into memory.

use spectrafit_graph::CompiledGraph;
use spectrafit_levenberg_marquardt::{select_regime, StepKind};
use spectrafit_types::{
    CoreError, FitGraphSpec, FitOptionsSpec, JacobianMode, JacobianStorage, MeasurementSpec,
    NoiseModel, ObjectiveKind,
};

use crate::block_arrow::BlockArrowLayout;
use crate::dispatch::{Route, Solver};
use crate::error::SolverError;
use crate::lm_problem::compile_scoped;
use crate::row_blocks::RowPlan;

/// The route of a fit whose `jacobian_mode` is not the default.
///
/// # Errors
/// [`SolverError::JacobianModeUnsupported`] for a solver other than `lm`, `trf` and `auto`,
/// [`SolverError::JacobianModeWith`] beside an option or a part of the graph that needs all rows at once, and
/// for `chunked` [`SolverError::ChunkedScoped`] and [`SolverError::ChunkedSvd`]. What `block_arrow` asks of the graph
/// depends on the number of datasets, see [`check_data`].
pub(crate) fn route(
    graph: &FitGraphSpec,
    options: &FitOptionsSpec,
    named: Solver,
    correlated: bool,
) -> Result<Route, SolverError> {
    let mode = options.jacobian_mode.as_str();
    let route = match named {
        Solver::Lm | Solver::Trf => Route {
            solver: named,
            reason: "the options name it",
        },
        Solver::Auto => Route {
            solver: Solver::Trf,
            reason: "auto: the option jacobian_mode is set, which varpro does not have",
        },
        _ => {
            let solver = named.name();
            return Err(SolverError::JacobianModeUnsupported { mode, solver });
        }
    };
    let in_the_way = [
        (
            options.jacobian == JacobianMode::FiniteDifference,
            "jacobian='finite_difference'",
        ),
        (options.ridge.is_some(), "ridge"),
        (
            options.objective == ObjectiveKind::Poisson,
            "objective='poisson'",
        ),
        (options.return_leverage, "return_leverage"),
        (options.return_jacobian, "return_jacobian"),
        (correlated, "correlated noise (MeasurementData.noise)"),
        (!graph.relations.is_empty(), "relations between parameters"),
        (!graph.operators.is_empty(), "operators"),
    ];
    if let Some(&(_, what)) = in_the_way.iter().find(|(used, _)| *used) {
        return Err(SolverError::JacobianModeWith { mode, what });
    }
    // A graph that does not compile is reported by the fit itself.
    let Ok(compiled) = CompiledGraph::compile(graph) else {
        return Ok(route);
    };
    if compiled
        .nodes
        .iter()
        .any(|n| n.primitive.needs_every_point())
    {
        let what = "a kinetic_ode node, whose equations are solved over all points";
        return Err(SolverError::JacobianModeWith { mode, what });
    }
    match options.jacobian_mode {
        JacobianStorage::Dense | JacobianStorage::BlockArrow => {}
        JacobianStorage::Chunked => {
            if let Some(node) = graph.nodes.iter().find(|n| n.dataset_index.is_some()) {
                return Err(SolverError::ChunkedScoped(node.id.clone()));
            }
            let n_free = compiled.free_keys.len();
            if select_regime(usize::MAX, n_free) == StepKind::SvdSecular {
                return Err(SolverError::ChunkedSvd(n_free));
            }
        }
    }
    Ok(route)
}

/// Refuse data that need a noise scale for each dataset, whose estimate asks for the leverage of every point, and for
/// `block_arrow` a graph that is no arrow over `datasets`.
///
/// # Errors
/// [`SolverError::JacobianModeWith`] and [`SolverError::NoBlockArrow`], or that the graph does not compile.
pub(crate) fn check_data(
    graph: &FitGraphSpec,
    options: &FitOptionsSpec,
    datasets: &[MeasurementSpec],
) -> Result<(), CoreError> {
    let mode = options.jacobian_mode;
    if mode.is_dense() {
        return Ok(());
    }
    if NoiseModel::estimates_scales(datasets, options.noise_scale) {
        let what = "a noise scale that is estimated for each dataset";
        let mode = mode.as_str();
        return Err(SolverError::JacobianModeWith { mode, what }.into());
    }
    // A dataset_index beyond the datasets is named when the start is evaluated.
    let outside = |i: Option<usize>| i.is_some_and(|i| i >= datasets.len());
    if datasets.len() < 2 || !graph.nodes.iter().any(|n| outside(n.dataset_index)) {
        plan(options, &compile_scoped(graph, datasets)?)?;
    }
    Ok(())
}

/// How the rows of a fit of `graph` are worked off, `None` when the Jacobian is held as a whole. The
/// [`dataset_offsets`](CompiledGraph::dataset_offsets) of the graph are set.
///
/// # Errors
/// [`SolverError::NoBlockArrow`].
pub(crate) fn plan(
    options: &FitOptionsSpec,
    graph: &CompiledGraph,
) -> Result<Option<RowPlan>, SolverError> {
    match options.jacobian_mode {
        JacobianStorage::Dense => Ok(None),
        JacobianStorage::Chunked => {
            let n_points = graph.dataset_offsets.last().copied().unwrap_or(0);
            Ok(Some(RowPlan::chunked(n_points, graph.free_keys.len())))
        }
        JacobianStorage::BlockArrow => {
            let layout = BlockArrowLayout::detect(graph);
            let plan = layout.and_then(|layout| layout.plan(graph));
            plan.map(Some)
                .ok_or(SolverError::NoBlockArrow(if graph.tied_plan.is_empty() {
                    "no free parameter that belongs to one of several datasets"
                } else {
                    "ties or parameters that several nodes share"
                }))
        }
    }
}
