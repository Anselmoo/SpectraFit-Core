//! Native multi-start fit: one graph, one data set, many start points, one call.
//!
//! `fit_multistart` substitutes each row of `starts` for the free-parameter
//! values of `graph` (in `free_keys` order, the order of
//! `FitResultSpec::covariance_param_order`) and runs [`crate::fit`] once per
//! start. Row `i` of the output is start `i`; rows are never reordered.
//!
//! The starts run in parallel over the caller's Rayon pool (serially on the
//! calling thread inside a [`spectrafit_graph::with_sequential`] scope, with the
//! same rows) and each inner fit
//! runs serially inside [`spectrafit_graph::with_sequential`], as in
//! [`crate::fit_batch`], so row `i` equals the single `fit` of start `i` bit for
//! bit at any pool size. A panic inside one start is caught and returned as that
//! row's error; the other rows are kept. `solver = "global"` without a seed
//! draws one seed per row, recorded in that row's `rng`; the start rerun with
//! that seed equals the row bit for bit.

use crate::batch::run_within_memory;
use spectrafit_graph::{CompiledGraph, CompiledGraphCache};
use spectrafit_types::{
    CoreError, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, SpecErrorKind,
};

/// Result of [`fit_multistart`]: the free-parameter order of the starts and
/// one outcome per start, in start order.
#[derive(Debug)]
pub struct MultistartOutcome {
    /// Free-parameter keys, in the column order of `starts`.
    pub free_keys: Vec<String>,
    /// One outcome per start, in start order.
    pub rows: Vec<Result<FitResultSpec, CoreError>>,
}

/// The free-parameter keys of `graph`, in the column order `starts` must use. A shared parameter
/// has its own name as its key.
///
/// # Errors
/// Returns [`CoreError`] when the graph does not compile.
pub fn multistart_free_keys(graph: &FitGraphSpec) -> Result<Vec<String>, CoreError> {
    let mut keys = CompiledGraph::compile(graph)?.free_keys;
    crate::shared::rename_keys(&spectrafit_graph::lower(graph).names(), &mut keys);
    Ok(keys)
}

/// Clone `graph` with the free parameters named by `free_keys` set to `values`
/// (same order). Every other parameter, and every bound, is left as it is.
///
/// A key that names no parameter of the graph is skipped.
#[must_use]
pub fn with_free_values(
    graph: &FitGraphSpec,
    free_keys: &[String],
    values: &[f64],
) -> FitGraphSpec {
    let mut out = graph.clone();
    for (key, &value) in free_keys.iter().zip(values) {
        if let Some(shared) = out.parameters.get_mut(key) {
            shared.value = value;
        }
    }
    for (id, parameters) in out.parameter_sets_mut() {
        for (pname, pspec) in parameters {
            let key = format!("{id}.{pname}");
            if let Some(pos) = free_keys.iter().position(|k| k == &key) {
                if let Some(&v) = values.get(pos) {
                    pspec.value = v;
                }
            }
        }
    }
    out
}

/// Run one fit per start point and return the outcomes in start order.
///
/// # Errors
/// Returns a [`CoreError`] for the whole call when a `schema_version` is
/// unsupported, the graph has a problem ([`spectrafit_graph::validate`]) or the
/// data do not fit together, do not fit the graph ([`crate::check_request`]) or are missing, in
/// that order, as in [`crate::fit`], and [`CoreError::Spec`] with kind
/// `ShapeMismatch` when a row of `starts` does not have one value per free parameter (the message names
/// `starts`, the row and both lengths). Errors of
/// a single fit are returned in that start's row.
pub fn fit_multistart(
    graph: &FitGraphSpec,
    starts: &[Vec<f64>],
    datasets: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
) -> Result<MultistartOutcome, CoreError> {
    crate::bounds::check_request(graph, &datasets, options)?;
    crate::bounds::check_presence(graph, datasets.iter().map(|ds| ds.y.len()))?;
    let free_keys = multistart_free_keys(graph)?;
    if let Some((row, start)) = starts
        .iter()
        .enumerate()
        .find(|(_, s)| s.len() != free_keys.len())
    {
        return Err(CoreError::spec(
            SpecErrorKind::ShapeMismatch,
            format!(
                "solver error: starts row {row} has {} values but the graph has {} free parameters ({})",
                start.len(),
                free_keys.len(),
                free_keys.join(", ")
            ),
        ));
    }
    let cache = CompiledGraphCache::current();
    let fit_start = |start: &Vec<f64>| {
        let start_graph = with_free_values(graph, &free_keys, start);
        cache.scope(|| crate::batch::fit_isolated_datasets(&start_graph, datasets.clone(), options))
    };
    let rows = if spectrafit_graph::sequential_active() {
        starts.iter().map(fit_start).collect()
    } else {
        let axes = datasets.iter().map(|ds| ds.x.first());
        let axes: Vec<&[f64]> = axes.map(|x| x.map_or(&[][..], Vec::as_slice)).collect();
        let values = spectrafit_graph::values_kept(graph, &axes);
        let fit = |(_, start): (usize, &Vec<f64>)| fit_start(start);
        run_within_memory(starts.iter().collect(), &vec![values; starts.len()], fit)
    };
    Ok(MultistartOutcome { free_keys, rows })
}
