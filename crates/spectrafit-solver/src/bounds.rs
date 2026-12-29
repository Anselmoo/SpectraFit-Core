//! The checks of a fit request that run before any solver.
//!
//! The graph itself is checked by [`spectrafit_graph::check_fit_graph`]: crossed
//! bounds, for one, would reach a solver's clamp and panic there. A start
//! outside its bounds is not an error: the solver projects it onto them.
//!
//! There must be data: at least one dataset, points in every one, and a dataset for every
//! `dataset_index` ([`check_presence`]).
//!
//! The data must fit together and fit the graph: one `y` per point, and as many
//! coordinates per point as the models read ([`check_data`]). Everything after this
//! relies on it, and each solver would fail in its own way: with a panic, a
//! `numerical_error`, or a success on part of the data.
//!
//! Every tie (an `expr_edges` entry or a `Parameter.expr`) must then evaluate
//! at the point the solver starts from. A tie that divides by zero there,
//! or whose value is infinite or not a number, is rejected as [`SpecErrorKind::TieEvaluationFailed`], naming the target.

use std::collections::HashMap;

use spectrafit_graph::CompiledGraph;
use spectrafit_types::{
    CoreError, FitGraphSpec, FitOptionsSpec, FitResultSpec, InputError, MeasurementSpec,
    SpecErrorKind,
};

/// Fit `graph` to `datasets` with the solver of `options`.
///
/// This is [`crate::dispatch::fit`] after [`check_request`], [`check_presence`] and
/// [`check_ties`]: an unsupported `schema_version`, a graph with a problem, data
/// that do not fit the graph or are missing, or a tie that cannot be evaluated at the start, is rejected before any solver
/// runs.
///
/// The solvers see a graph without shared parameters ([`spectrafit_graph::lower`]); the result
/// names each of them once. An error that arises in a solver names a place of one instead.
///
/// Every public entry point reaches this function: `fit_batch` once per
/// item and `fit_multistart` once per start, each with that item's or
/// start's values.
///
/// # Errors
/// The errors of [`check_request`] and [`check_presence`], then [`CoreError::Spec`] with kind
/// [`SpecErrorKind::TieEvaluationFailed`] from [`check_ties`], then the
/// errors of [`crate::dispatch::fit`].
pub fn fit(
    graph: &FitGraphSpec,
    datasets: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
) -> Result<FitResultSpec, CoreError> {
    let started = std::time::Instant::now();
    check_request(graph, &datasets, options)?;
    check_presence(graph, datasets.iter().map(|ds| ds.y.len()))?;
    let arena = spectrafit_graph::lower(graph);
    check_ties(arena.graph())?;
    let mut result = crate::dispatch::fit(arena.graph(), datasets, options)?;
    crate::shared::name_shared(&arena, &mut result);
    crate::dispatch::print_engine_time(started, 1);
    Ok(result)
}

/// The checks every fit entry point runs first, in this order: the
/// `schema_version` of graph, measurements and options
/// ([`spectrafit_types::check_schema_versions`]), then the rules of the graph
/// ([`spectrafit_graph::check_fit_graph`]), then the shape of the data
/// ([`check_data`]). A request that breaks several rules
/// gets the error of the first, whichever entry point it reaches.
///
/// `fit` and `fit_multistart` call it themselves. It is public for a caller of
/// [`crate::fit_batch`] that wants to refuse a request once instead of getting
/// the same error for every item. `datasets` hold `x` as one list per coordinate.
///
/// # Errors
/// [`CoreError::Spec`] with kind `UnsupportedSchemaVersion`, then the first
/// problem of [`spectrafit_graph::validate`], then the errors of [`check_data`].
pub fn check_request(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    options: &FitOptionsSpec,
) -> Result<(), CoreError> {
    spectrafit_types::check_schema_versions(graph, datasets, Some(options))?;
    spectrafit_graph::check_fit_graph(graph)?;
    check_data(graph, datasets)
}

/// Check that every dataset has one `y` per point, and as many coordinates per
/// point as the models of `graph` read ([`spectrafit_graph::check_dimensions`]).
///
/// A dataset without points (`x` and `y` both empty) passes: it has no number of coordinates to
/// compare, and in a batch it is the error of its own fit only ([`check_presence`]). The lengths of
/// `sigma` and `mask` are checked against `y` afterwards, with the values
/// ([`crate::mask::validate`]).
///
/// # Errors
/// [`CoreError::Spec`], naming the dataset: kind [`SpecErrorKind::ShapeMismatch`]
/// with both lengths for the first dataset whose `x` and `y` differ, else kind
/// [`SpecErrorKind::DimensionalityMismatch`].
fn check_data(graph: &FitGraphSpec, datasets: &[MeasurementSpec]) -> Result<(), CoreError> {
    for (dataset, ds) in datasets.iter().enumerate() {
        let n = ds.y.len();
        let lengths = ds.x.iter().map(Vec::len);
        let missing = ds.x.is_empty().then_some(0);
        if let Some(points) = lengths.chain(missing).find(|&len| len != n) {
            return Err(CoreError::spec(
                SpecErrorKind::ShapeMismatch,
                format!(
                    "input error: dataset {dataset}: x has {points} points but y has {n} entries"
                ),
            ));
        }
    }
    let with_points = datasets
        .iter()
        .enumerate()
        .filter(|(_, ds)| !ds.y.is_empty());
    spectrafit_graph::check_dimensions(graph, with_points.map(|(d, ds)| (d, ds.x.len())))
}

/// Check that one fit of `graph` has data to work on. `sizes` are the numbers of points of its datasets.
///
/// # Errors
/// [`CoreError::Spec`] with kind [`SpecErrorKind::ShapeMismatch`] without any dataset, then
/// [`InputError::EmptyDataset`] for the first one without points, then kind
/// [`SpecErrorKind::DatasetIndexOutOfRange`] for the first node of a dataset that does not exist.
pub(crate) fn check_presence(
    graph: &FitGraphSpec,
    sizes: impl IntoIterator<Item = usize>,
) -> Result<(), CoreError> {
    let sizes: Vec<usize> = sizes.into_iter().collect();
    if sizes.is_empty() {
        return Err(CoreError::spec(
            SpecErrorKind::ShapeMismatch,
            "input error: a fit needs at least one dataset",
        ));
    }
    if let Some(dataset) = sizes.iter().position(|&n| n == 0) {
        return Err(InputError::EmptyDataset { dataset }.into());
    }
    spectrafit_graph::check_dataset_indices(graph, sizes.len())
}

/// Check that every tie of `graph` evaluates at the start of the solver:
/// each parameter at its `value`, a free one projected onto `[min, max]` as
/// the solver projects it. The solver checks them again where its own
/// rounding of a `Parameter.scale` puts the start. Ties are evaluated in dependency order; the first
/// that fails is reported. A graph without ties is not compiled, and a graph
/// that does not compile is left to the fit, which reports that error.
///
/// # Errors
/// [`CoreError::Spec`] with kind [`SpecErrorKind::TieEvaluationFailed`], the
/// target's node and parameter, and a message with the target key and the
/// cause (a division by zero, or a value that is infinite or not a number).
pub(crate) fn check_ties(graph: &FitGraphSpec) -> Result<(), CoreError> {
    let tied = !graph.expr_edges.is_empty() || graph.has_parameter_expr();
    if !tied {
        return Ok(());
    }
    let Ok(cg) = CompiledGraph::compile(graph) else {
        return Ok(());
    };
    let mut values = start_values(graph, &cg.free_keys);
    match cg.tied_plan.apply_reporting(&mut values) {
        None => Ok(()),
        Some(failure) => Err(failure.into_spec_error(crate::dispatch::INITIAL_VALUES)),
    }
}

/// Check that every node of `cg`, compiled from `graph`, can have a value at the start of the solver,
/// wherever its points lie. Ties that do not evaluate there are left to [`check_ties`].
///
/// # Errors
/// What the first such node refuses with, by its id.
pub(crate) fn check_start_values(
    graph: &FitGraphSpec,
    cg: &CompiledGraph,
) -> Result<(), CoreError> {
    let mut values = start_values(graph, &cg.free_keys);
    if cg.tied_plan.apply_reporting(&mut values).is_some() {
        return Ok(());
    }
    for (i, node) in cg.nodes.iter().enumerate() {
        let params = cg.node_params(i, &values)?;
        let checked = node.primitive.check(&[], &params);
        checked.map_err(|refusal| refusal.at_node(&node.id))?;
    }
    Ok(())
}

/// Every parameter of `graph` keyed `"node.param"`, at its `value`; a free
/// one (in `free_keys`) projected onto its bounds, the point the solver
/// starts from.
pub(crate) fn start_values(graph: &FitGraphSpec, free_keys: &[String]) -> HashMap<String, f64> {
    graph
        .parameter_sets()
        .flat_map(|(id, parameters)| {
            parameters.iter().map(move |(name, p)| {
                let key = format!("{id}.{name}");
                let value = if free_keys.contains(&key) {
                    p.value.max(p.min).min(p.max)
                } else {
                    p.value
                };
                (key, value)
            })
        })
        .collect()
}
