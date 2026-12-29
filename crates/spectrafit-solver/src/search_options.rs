//! The options of a request that belong to the search of `solver = "global"` alone: which of them a request uses,
//! whether they fit the graph, and a request without them for the refinements.

use spectrafit_graph::CompiledGraph;
use spectrafit_types::{CoreError, DeUpdate, FitGraphSpec, FitOptionsSpec, SpecErrorKind};

use crate::error::SolverError;
use crate::free_parameters::free_parameters;

/// The first option of `options` that asks something of the search and is not at its default.
pub(crate) fn search_option(options: &FitOptionsSpec) -> Option<&'static str> {
    let used = [
        (!options.de_update.is_immediate(), "de_update"),
        (options.de_init.is_some(), "de_init"),
        (options.de_refine_top_k.is_some(), "de_refine_top_k"),
    ];
    used.iter().find(|(used, _)| *used).map(|(_, name)| *name)
}

/// The options of an LM fit that belongs to a request for `solver = "global"`: without those of the search.
pub(crate) fn refinement_options(options: &FitOptionsSpec) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: "lm".into(),
        de_update: DeUpdate::Immediate,
        de_init: None,
        de_refine_top_k: None,
        ..options.clone()
    }
}

/// The fewest candidates of a population: a trial is made from three others.
const MIN_POPULATION: usize = 4;

/// Refuse options of the search that do not fit `graph`: a list of no minima, and a first population that is no table of at least
/// [`MIN_POPULATION`] rows with one value per free parameter, each finite and within the bounds of its
/// parameter.
///
/// # Errors
/// [`SolverError::InvalidRefineTopK`], [`SolverError::PopulationWithRelations`], and [`CoreError::Spec`] with kind `ShapeMismatch`,
/// `NonFiniteValue` or `InvalidOption`, naming the row.
pub(crate) fn check_search_options(
    graph: &FitGraphSpec,
    options: &FitOptionsSpec,
) -> Result<(), CoreError> {
    if options.de_refine_top_k == Some(0) {
        return Err(SolverError::InvalidRefineTopK.into());
    }
    let Some(rows) = &options.de_init else {
        return Ok(());
    };
    if !graph.relations.is_empty() {
        return Err(SolverError::PopulationWithRelations.into());
    }
    let shape = |message| Err(CoreError::spec(SpecErrorKind::ShapeMismatch, message));
    let cg = CompiledGraph::compile(graph)?;
    let free = free_parameters(&cg, graph)?;
    if rows.len() < MIN_POPULATION {
        let given = rows.len();
        return shape(format!(
            "solver error: de_init needs at least {MIN_POPULATION} rows but has {given}"
        ));
    }
    for (i, row) in rows.iter().enumerate() {
        if row.len() != free.len() {
            return shape(format!(
                "solver error: de_init row {i} has {} values but the graph has {} free parameters ({})",
                row.len(),
                free.len(),
                cg.free_keys.join(", ")
            ));
        }
        for (&value, p) in row.iter().zip(&free) {
            let (min, max) = (p.spec.min, p.spec.max);
            let (kind, why) = if !value.is_finite() {
                (SpecErrorKind::NonFiniteValue, "is not finite".to_owned())
            } else if value < min || value > max {
                let why = format!("is outside its bounds [{min}, {max}]");
                (SpecErrorKind::InvalidOption, why)
            } else {
                continue;
            };
            let message = format!(
                "solver error: de_init row {i}: {value} for '{}' {why}",
                p.key
            );
            return Err(CoreError::spec(kind, message));
        }
    }
    Ok(())
}
