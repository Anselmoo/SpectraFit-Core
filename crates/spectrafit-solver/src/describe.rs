//! What a fit would do, worked out without data and without evaluating a model.
//!
//! The solver comes from [`route`], which the fit asks too, and the order of the free
//! parameters from the compiled graph, which every solver reports its covariance in.

use std::collections::HashMap;

use spectrafit_graph::CompiledGraph;
use spectrafit_types::{
    CoreError, DescriptionSpec, FitGraphSpec, FitOptionsSpec, InputError, JacobianMode,
    MeasurementSpec, NamedGraph, NoiseModel, NoiseModelKind, NoiseSpec, ObjectiveKind, ProblemSpec,
    SpecErrorKind,
};

use crate::bounds::{check_presence, check_start_values, check_ties};
use crate::dispatch::{check_budget, check_eta, check_ridge, route, Solver};
use crate::global::{generations_within, population_size};
use crate::search_options::check_search_options;

/// The shape of the data of a fit.
#[derive(Debug, Clone, Copy)]
pub struct DataShape<'a> {
    /// Points the fit uses, per dataset.
    pub sizes: &'a [usize],
    /// Coordinates per point; `None` takes the number the models read.
    pub n_dims: Option<usize>,
    /// Whether each dataset carries `sigma`, one entry per dataset.
    pub has_sigma: &'a [bool],
    /// Whether each dataset has correlated noise ([`MeasurementSpec::noise`]) with a bandwidth of at least 1, one
    /// entry per dataset; empty when none has.
    pub has_noise: &'a [bool],
}

/// Describe the fit of `graph` to data of `shape` with `options`.
///
/// No model is evaluated, so the time does not depend on the number of points. The problems
/// are those a fit would raise one at a time, as far as they do not depend on the data: those
/// of the graph by the position of the node and the name of the parameter, or, when the graph
/// has none, those of its ties and of its nodes at the start values, of the data shape and of the options.
///
/// # Errors
/// [`CoreError::Spec`] with kind `ShapeMismatch` when `has_sigma` has not one entry per
/// dataset, or `has_noise` neither that nor none.
pub fn describe(
    graph: &NamedGraph,
    shape: &DataShape,
    options: &FitOptionsSpec,
) -> Result<DescriptionSpec, CoreError> {
    let has_noise = match shape.has_noise {
        [] => vec![false; shape.sizes.len()],
        flags => flags.to_vec(),
    };
    for (name, flags) in [("has_sigma", shape.has_sigma), ("has_noise", &has_noise)] {
        if flags.len() != shape.sizes.len() {
            return Err(CoreError::spec(
                SpecErrorKind::ShapeMismatch,
                format!(
                    "input error: {name} has {} entries but there are {} datasets",
                    flags.len(),
                    shape.sizes.len()
                ),
            ));
        }
    }
    let problems = graph_problems(graph);
    if !problems.is_empty() {
        return Ok(refused(problems));
    }
    let arena = spectrafit_graph::lower(&graph.graph);
    let graph = arena.graph();
    let flags = shape.has_sigma.iter().zip(&has_noise);
    let mut datasets: Vec<MeasurementSpec> = flags.map(|(&s, &n)| placeholder(s, n)).collect();
    let correlated = crate::noise::is_correlated(&datasets);
    let noise = check_noise_flags(&mut datasets);
    let mut compiled = CompiledGraph::compile(graph)?;
    let start = check_start_values(graph, &compiled).err();
    crate::shared::rename_keys(&arena.names(), &mut compiled.free_keys);
    let n_free = compiled.free_keys.len();
    let routed = route(graph, options, correlated);
    let with_sigma = shape.has_sigma.contains(&true);
    let mut problems: Vec<CoreError> = [
        check_ties(graph).err(),
        start,
        check_shape(graph, shape).err(),
        check_budget(options).err().map(Into::into),
        check_ridge(options).err().map(Into::into),
        crate::poisson::check_options(options, with_sigma, correlated)
            .err()
            .map(Into::into),
        check_search_options(graph, options).err(),
        crate::jacobian_storage::check_data(graph, options, &datasets).err(),
        crate::leverage::check(options, n_free, shape.sizes.iter().sum(), correlated).err(),
        noise.err().map(Into::into),
    ]
    .into_iter()
    .flatten()
    .collect();
    let routed = match routed {
        Ok(routed) => {
            problems.extend(check_solver(routed.solver, options, &datasets, n_free).err());
            Some(routed)
        }
        Err(e) => {
            problems.push(e.into());
            None
        }
    };
    let routed = match routed {
        Some(routed) if problems.is_empty() => routed,
        _ => return Ok(refused(problems.into_iter().map(problem).collect())),
    };
    let n_points: usize = shape.sizes.iter().sum();
    let spare = i64::try_from(n_points).unwrap_or(i64::MAX) - n_free as i64;
    Ok(DescriptionSpec {
        problems: Vec::new(),
        solver: Some(routed.solver.name().to_owned()),
        solver_reason: Some(routed.reason.to_owned()),
        jacobian_kind: Some(options.jacobian),
        jacobian_reason: Some(jacobian_reason(options.jacobian).to_owned()),
        free_order: compiled.free_keys,
        dof: Some(spare.max(1)),
        n_dims: compiled.nodes.first().map(|node| node.signature.n_dims),
        n_points: Some(n_points),
        noise_model: Some(noise_model(options, &datasets)),
    })
}

fn refused(problems: Vec<ProblemSpec>) -> DescriptionSpec {
    DescriptionSpec {
        problems,
        ..DescriptionSpec::default()
    }
}

fn problem(error: CoreError) -> ProblemSpec {
    let kind = error.kind().to_owned();
    match error {
        CoreError::Spec {
            node,
            param,
            message,
            ..
        } => ProblemSpec {
            kind,
            node,
            param,
            message,
        },
        other => ProblemSpec {
            kind,
            node: None,
            param: None,
            message: other.to_string(),
        },
    }
}

/// The problems of the graph in the order of its nodes, then of the parameter names. A node whose
/// id was taken before counts at its own place. Problems without a node come first, those
/// on a node the graph does not have last.
fn graph_problems(named: &NamedGraph) -> Vec<ProblemSpec> {
    let graph = &named.graph;
    let unknown = |id: &str| {
        let mut positions = named.unknown_models.iter();
        positions.any(|&(position, _)| graph.nodes[position].id == id)
    };
    let mut first = HashMap::new();
    let mut repeated = HashMap::new();
    for (position, (id, _)) in graph.parameter_sets().enumerate() {
        if *first.entry(id).or_insert(position) != position {
            repeated.entry(id).or_insert(position);
        }
    }
    let mut placed: Vec<(Option<usize>, ProblemSpec)> = named
        .unknown_models
        .iter()
        .map(|(position, model)| {
            let node = &graph.nodes[*position].id;
            let found = ProblemSpec {
                kind: SpecErrorKind::UnknownModelType.as_str().to_owned(),
                node: Some(node.clone()),
                param: None,
                message: format!("unknown model type '{model}' of node '{node}'"),
            };
            (Some(*position), found)
        })
        .collect();
    for error in spectrafit_graph::validate(graph) {
        let spec_kind = match &error {
            CoreError::Spec { kind, .. } => Some(*kind),
            _ => None,
        };
        let found = problem(error);
        let id = found.node.as_deref();
        let of_the_model = matches!(
            spec_kind,
            Some(SpecErrorKind::MissingParameter | SpecErrorKind::UnknownParameter)
        );
        if of_the_model && id.is_some_and(unknown) {
            continue;
        }
        let places = match spec_kind {
            Some(SpecErrorKind::DuplicateNodeId) => &repeated,
            _ => &first,
        };
        let place = id.map(|id| places.get(id).copied().unwrap_or(usize::MAX));
        placed.push((place, found));
    }
    placed.sort_by(|(a, p), (b, q)| (a, &p.param).cmp(&(b, &q.param)));
    placed.into_iter().map(|(_, found)| found).collect()
}

/// Refuse data whose shape does not fit the graph, or that are missing, as the fit does.
fn check_shape(graph: &FitGraphSpec, shape: &DataShape) -> Result<(), CoreError> {
    let sizes = shape.sizes.iter().enumerate();
    let with_points = sizes.filter(|(_, &n)| n > 0).map(|(d, _)| d);
    let n_dims = shape.n_dims.into_iter();
    let coordinates = n_dims.flat_map(|n| with_points.clone().map(move |d| (d, n)));
    spectrafit_graph::check_dimensions(graph, coordinates)?;
    check_presence(graph, shape.sizes.iter().copied())
}

/// Refuse options the routed solver would refuse.
fn check_solver(
    solver: Solver,
    options: &FitOptionsSpec,
    datasets: &[MeasurementSpec],
    n_free: usize,
) -> Result<(), CoreError> {
    match solver {
        Solver::Dogleg | Solver::NewtonCg => Ok(check_eta(options)?),
        Solver::Global if n_free > 0 && !datasets.is_empty() => {
            let limit = options.budget.and_then(|b| b.max_nfev);
            if let Some(limit) = limit.and_then(|n| usize::try_from(n).ok()) {
                generations_within(limit, population_size(options, n_free))?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// The noise model a result would report.
fn noise_model(options: &FitOptionsSpec, datasets: &[MeasurementSpec]) -> NoiseModelKind {
    if options.objective == ObjectiveKind::Poisson {
        return NoiseModelKind::Poisson;
    }
    if NoiseModel::estimates_scales(datasets, options.noise_scale) {
        return NoiseModel::with_scales(datasets, &vec![1.0; datasets.len()]).kind();
    }
    NoiseModel::of(datasets).kind()
}

/// What a fit would refuse in the noise of `datasets`, which are placeholders.
fn check_noise_flags(datasets: &mut [MeasurementSpec]) -> Result<(), InputError> {
    for (dataset, ds) in datasets.iter().enumerate() {
        spectrafit_types::noise::check_noise(dataset, ds)?;
    }
    crate::noise::accept(datasets).map(drop)
}

/// A dataset without points that carries `sigma` and correlated noise or not: all the noise rules read.
fn placeholder(has_sigma: bool, has_noise: bool) -> MeasurementSpec {
    MeasurementSpec {
        schema_version: None,
        x: Vec::new(),
        y: Vec::new(),
        sigma: has_sigma.then(Vec::new),
        label: None,
        mask: None,
        nonfinite: None,
        noise: has_noise.then(|| NoiseSpec::Banded {
            bandwidth: 1,
            diagonals: vec![Vec::new(); 2],
        }),
    }
}

const fn jacobian_reason(mode: JacobianMode) -> &'static str {
    match mode {
        JacobianMode::Analytic => {
            "every model has exact derivatives of its own, and ties are differentiated exactly"
        }
        JacobianMode::FiniteDifference => {
            "the options ask for it (jacobian = \"finite_difference\")"
        }
    }
}
