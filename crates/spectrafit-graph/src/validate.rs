//! The semantic checks of a [`FitGraphSpec`], in one place.
//!
//! [`validate`] lists the problems of a graph to be fitted, [`check_fit_graph`]
//! the first of them; every fit entry point goes through it.
//! [`CompiledGraph::compile`](crate::CompiledGraph::compile), which evaluation uses
//! too, goes through [`check_graph`]: the same rules without the model constants.
//!
//! The rules run one after another, each over the nodes in graph order, their
//! parameters in name order, and the ties with the `expr_edges` before the
//! `Parameter.expr`:
//!
//! 1. identifiers,
//! 2. shared parameters: their bounds, values and scales, one that no node uses, names that
//!    do not exist, and places with a value or a tie of their own; then ordered bounds,
//! 3. model constants (fits only: nothing varies in an evaluation),
//! 4. duplicate node ids,
//!    then the operators: their options and their inputs,
//! 5. the form of the ties: expressions that do not parse and targets set
//!    twice, then cycles,
//! 6. tables: one that can be used at every `reference` node, none at the others,
//! 7. missing parameters,
//! 8. each parameter: known to its model, finite value, positive finite scale,
//! 9. the constants of a model that cannot be used: the ends of a domain or the knots of a
//!    spline out of order, a tolerance that is not positive,
//! 10. ties that set or refer to a parameter that does not exist,
//! 11. derived quantities: names that are not identifiers, unknown references,
//!     expressions that do not parse and cycles,
//! 12. relations: names that do not exist, limits that cannot be used, circles, and relations that
//!     cannot be kept together with the bounds of their parameters,
//! 13. models whose solver this build leaves out. It comes after all of these, so that a graph is
//!     checked in full by any build,
//! 14. a graph without nodes (fits only: its curve is 0).
//!
//! From the bounds of the nodes on, the rules see the graph as [`lower`] rewrites it, so
//! a problem in the tie of a shared parameter names a node that uses the parameter.
//!
//! The order is part of the contract, because callers see the first problem: a
//! misnamed parameter, for example, is reported as missing before it is
//! reported as unknown.
//!
//! A name of more than [`MAX_IDENTIFIER`] characters ends the list after rule 1, since the
//! later rules repeat the names for every parameter.
//!
//! One mistake is one problem: a name that is not an identifier is not also
//! unknown, and a tie on a parameter that is itself unknown or missing is not
//! reported beside it. A start outside its bounds is not a problem: the solver
//! projects it onto them.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::iter;
use std::rc::Rc;

use spectrafit_models::kinetic_ode::{self, KineticOde, Network};
use spectrafit_models::kinetic_species::Scheme;
use spectrafit_models::primitive::Primitive;
use spectrafit_models::reference::Table;
use spectrafit_models::{kernel, KernelArgs, Model};
use spectrafit_types::types::is_numbered;
use spectrafit_types::{
    CoreError, FitGraphSpec, ModelNodeSpec, ModelTypeStr, OperatorSpec, ParameterSpec,
    SpecErrorKind,
};

use crate::arena::{arena_problems, lower, shared_names, uses_shared};
use crate::derived::derived_problems;
use crate::error::GraphError;
use crate::expr::{self, TiedPlan};
use crate::operators::{operator_parameters, operator_problems};
use crate::relation::relation_problems;

/// Most characters a node id, parameter name or tie target may have. Keys and
/// messages repeat them for every parameter, so one very long name would make
/// the memory grow with the square of the graph. The rules after the identifiers
/// therefore do not run on a graph with a longer one.
pub const MAX_IDENTIFIER: usize = 1000;

/// Most text a list of problems may hold. Each problem repeats names of the
/// graph, so an unbounded list can be far larger than the graph itself.
const MAX_REPORT_BYTES: usize = 1 << 20;

/// The problems of `graph` as the graph of a fit, up to about 1 MiB of text and
/// with cycles that share no tie, in the order of the rules
/// above; empty when it can be fitted. Each is a [`CoreError::Spec`] naming the node and
/// the parameter where there is one.
#[must_use]
pub fn validate(graph: &FitGraphSpec) -> Vec<CoreError> {
    let mut size = 0;
    with_problems(graph, true, |problems| {
        problems
            .take_while(|problem| {
                let room = size < MAX_REPORT_BYTES;
                size += report_bytes(problem);
                room
            })
            .collect()
    })
}

/// The memory a problem takes in the list, in bytes of text.
fn report_bytes(problem: &CoreError) -> usize {
    match problem {
        CoreError::Spec {
            node,
            param,
            message,
            ..
        } => {
            let name = |s: &Option<String>| s.as_ref().map_or(0, String::len);
            message.len() + name(node) + name(param)
        }
        other => other.to_string().len(),
    }
}

/// Hand `read` the problems of every rule in order, each rule run when the list gets to it.
/// With a name over [`MAX_IDENTIFIER`] those of the identifier rule only.
fn with_problems<R>(
    graph: &FitGraphSpec,
    fitted: bool,
    read: impl FnOnce(&mut dyn Iterator<Item = CoreError>) -> R,
) -> R {
    if has_overlong_name(graph) {
        return read(&mut identifier_problems(graph));
    }
    if !uses_shared(graph) {
        return read(&mut identifier_problems(graph).chain(later_problems(graph, fitted)));
    }
    let lowered = lower(graph);
    let shared = arena_problems(graph).into_iter();
    let mut every = identifier_problems(graph)
        .chain(shared)
        .chain(later_problems(lowered.graph(), fitted));
    read(&mut every)
}

/// Whether a name the identifier rule checks has more than [`MAX_IDENTIFIER`] characters,
/// be it an identifier otherwise or not.
fn has_overlong_name(graph: &FitGraphSpec) -> bool {
    let operators = graph.operators.iter();
    let nodes = graph
        .nodes
        .iter()
        .map(|node| (&node.id, &node.parameters, &node.shared))
        .chain(operators.map(|o| (&o.id, &o.parameters, &o.shared)))
        .flat_map(|(id, parameters, shared)| {
            let shared = shared.iter().flat_map(|(name, id)| [name, id]);
            iter::once(id).chain(parameters.keys()).chain(shared)
        })
        .chain(graph.operators.iter().flat_map(|o| &o.inputs))
        .chain(graph.parameters.keys());
    let targets = graph
        .expr_edges
        .iter()
        .flat_map(|edge| [&edge.target_node, &edge.target_param]);
    nodes
        .chain(targets)
        .any(|name| name.chars().count() > MAX_IDENTIFIER)
}

/// The problems of the rules after the identifiers.
fn later_problems(graph: &FitGraphSpec, fitted: bool) -> impl Iterator<Item = CoreError> + '_ {
    let constants = move || fitted.then(|| constant_problems(graph));
    bounds_problems(graph)
        .chain(iter::once_with(constants).flatten().flatten())
        .chain(duplicate_id_problems(graph))
        .chain(iter::once_with(|| operator_problems(graph)).flatten())
        .chain(iter::once_with(|| tie_form_problems(&graph_ties(graph))).flatten())
        .chain(graph.nodes.iter().filter_map(table_problem))
        .chain(graph.nodes.iter().flat_map(missing_parameter_problems))
        .chain(graph.operators.iter().flat_map(missing_operator_parameters))
        .chain(graph.nodes.iter().flat_map(parameter_problems))
        .chain(graph.operators.iter().flat_map(operator_parameter_problems))
        .chain(graph.nodes.iter().filter_map(constant_value_problem))
        .chain(iter::once_with(|| tie_name_problems(graph)).flatten())
        .chain(iter::once_with(|| derived_quantity_problems(graph)).flatten())
        .chain(iter::once_with(|| all_relation_problems(graph)).flatten())
        .chain(graph.nodes.iter().filter_map(not_built_problem))
        .chain((fitted && graph.nodes.is_empty()).then(|| GraphError::NoNodes.into()))
}

/// Refuse a graph that cannot be fitted.
///
/// # Errors
/// The first problem of [`validate`].
pub fn check_fit_graph(graph: &FitGraphSpec) -> Result<(), CoreError> {
    with_problems(graph, true, |problems| first(problems))
}

/// Refuse a graph that cannot be compiled. A free model constant and a graph without nodes are no
/// reasons: they do no harm in an evaluation.
///
/// # Errors
/// The first problem of [`validate`] other than these two.
pub fn check_graph(graph: &FitGraphSpec) -> Result<(), CoreError> {
    with_problems(graph, false, |problems| first(problems))
}

/// Refuse node ids, parameter names and `expr_edge` targets that are not
/// identifiers (`^[A-Za-z_][A-Za-z0-9_]*$`) of at most [`MAX_IDENTIFIER`]
/// characters. This is the first rule of
/// [`validate`] on its own, for a caller that checks other input after the
/// identifiers and before the rest of the graph.
///
/// # Errors
/// [`CoreError::Spec`] with kind `InvalidIdentifier`, naming the identifier
/// and its node (and parameter, where there is one).
pub fn check_identifiers(graph: &FitGraphSpec) -> Result<(), CoreError> {
    first(identifier_problems(graph))
}

/// Refuse bounds that are not ordered: the bounds rule of [`validate`] on its
/// own.
///
/// # Errors
/// [`CoreError::Spec`] with kind [`SpecErrorKind::InvalidBounds`], the node
/// id and the parameter name.
pub fn check_bounds(graph: &FitGraphSpec) -> Result<(), CoreError> {
    first(bounds_problems(graph))
}

/// Refuse data that the models of `graph` cannot read: every node must take the
/// same number of coordinates per point, and every dataset must have that number.
///
/// `data` holds the index and the coordinates per point of each dataset; leave
/// out a dataset without points, which has no such number. No model ignores a
/// coordinate: the points are laid out one after another with the number the
/// models read, so data of another number would be cut into wrong points. A
/// graph without nodes takes any data.
///
/// The graph itself is expected to have passed [`check_graph`]: a
/// `gaussian_nd` node takes its number from its parameters.
///
/// # Errors
/// [`CoreError::Spec`] with kind [`SpecErrorKind::DimensionalityMismatch`]: the
/// first node that differs from the first of the graph, else the first dataset
/// that differs from the nodes. `UnknownModelType` for a model without a kernel.
pub fn check_dimensions(
    graph: &FitGraphSpec,
    data: impl IntoIterator<Item = (usize, usize)>,
) -> Result<(), CoreError> {
    let Some((first, others)) = graph.nodes.split_first() else {
        return Ok(());
    };
    let node_nd = stated_kernel(first)?.n_dims();
    for other in others {
        let second_nd = stated_kernel(other)?.n_dims();
        if second_nd != node_nd {
            return Err(GraphError::DimensionalityMismatch {
                first: first.id.clone(),
                first_nd: node_nd,
                second: other.id.clone(),
                second_nd,
            }
            .into());
        }
    }
    match data.into_iter().find(|&(_, data_nd)| data_nd != node_nd) {
        None => Ok(()),
        Some((dataset, data_nd)) => Err(GraphError::DataDimensionality {
            dataset,
            data_nd,
            node: first.id.clone(),
            node_nd,
        }
        .into()),
    }
}

/// Refuse a node whose `dataset_index` is past the last of `n_datasets` datasets.
///
/// # Errors
/// [`CoreError::Spec`] with kind [`SpecErrorKind::DatasetIndexOutOfRange`], naming the first such node.
pub fn check_dataset_indices(graph: &FitGraphSpec, n_datasets: usize) -> Result<(), CoreError> {
    let beyond = |node: &ModelNodeSpec| node.dataset_index.filter(|&index| index >= n_datasets);
    let first = graph.nodes.iter().find_map(|n| Some((n, beyond(n)?)));
    first.map_or(Ok(()), |(node, dataset_index)| {
        Err(GraphError::DatasetIndexOutOfRange {
            node: node.id.clone(),
            dataset_index,
            n_datasets,
        }
        .into())
    })
}

fn first(problems: impl IntoIterator<Item = CoreError>) -> Result<(), CoreError> {
    problems.into_iter().next().map_or(Ok(()), Err)
}

/// The kernel of `node`, built from everything the node states about it. `gaussian_nd` has no fixed
/// dimensionality: it is the number of `center_<i>` parameters of the node, at
/// least 1, so a node without any lacks `center_0`.
///
/// # Errors
/// The error of [`kernel`] when the node lacks what its kernel needs, and
/// [`SpecErrorKind::InvalidTable`] for a `reference` node without a table that can be used.
pub fn node_kernel(node: &ModelNodeSpec) -> Result<Box<dyn Model>, CoreError> {
    match node_table(node)? {
        Some(table) => kernel(&node.model_type, &KernelArgs::with_table(table)),
        None => stated_kernel(node),
    }
}

/// What `node` evaluates in a compiled graph.
///
/// # Errors
/// As [`node_kernel`].
pub(crate) fn node_primitive(node: &ModelNodeSpec) -> Result<Primitive, CoreError> {
    match node.model_type {
        ModelTypeStr::KineticOde => Ok(Primitive::Curve(KineticOde::new(network(node)))),
        _ => node_kernel(node).map(Primitive::Kernel),
    }
}

/// The reactions that the parameters of a `kinetic_ode` node state.
fn network(node: &ModelNodeSpec) -> Network {
    let names = node.parameters.keys().chain(node.shared.keys());
    Network::from_names(names.map(String::as_str))
}

/// [`node_kernel`] for its names and number of coordinates only: a `reference` node gets the
/// built-in example curve, so that its table is not prepared again.
fn stated_kernel(node: &ModelNodeSpec) -> Result<Box<dyn Model>, CoreError> {
    let args = match node.model_type {
        ModelTypeStr::GaussianNd => KernelArgs::with_dims(Some(count(node, "center_").max(1))),
        ModelTypeStr::Chebyshev => KernelArgs::with_terms(count(node, "c")),
        ModelTypeStr::BSpline => KernelArgs::with_terms(count(node, "t")),
        ModelTypeStr::KineticSpecies => {
            let names = node.parameters.keys().chain(node.shared.keys());
            KernelArgs::with_scheme(Scheme::from_names(names.map(String::as_str)))
        }
        ModelTypeStr::KineticOde => KernelArgs::with_network(network(node)),
        _ => KernelArgs::default(),
    };
    kernel(&node.model_type, &args)
}

/// The prepared table of a `reference` node, `None` for any other node.
///
/// # Errors
/// [`CoreError::Spec`] with kind [`SpecErrorKind::InvalidTable`], naming the node: a `reference`
/// without a table or with one that cannot be used, and a table at any other node.
fn node_table(node: &ModelNodeSpec) -> Result<Option<Table>, CoreError> {
    let invalid = |message: &str| CoreError::Spec {
        kind: SpecErrorKind::InvalidTable,
        node: Some(node.id.clone()),
        param: None,
        message: format!("node '{}': {message}", node.id),
    };
    match (&node.table, node.model_type == ModelTypeStr::Reference) {
        (None, false) => Ok(None),
        (None, true) => Err(invalid("a 'reference' needs a table")),
        (Some(_), false) => {
            let kind = node.model_type.as_str();
            Err(invalid(&format!("the model '{kind}' takes no table")))
        }
        (Some(table), true) => Table::new(table)
            .map(Some)
            .map_err(|e| invalid(&e.to_string())),
    }
}

/// The problem of a node that this build cannot evaluate.
fn not_built_problem(node: &ModelNodeSpec) -> Option<CoreError> {
    let missing = node.model_type == ModelTypeStr::KineticOde && !kinetic_ode::BUILT;
    missing.then(|| kinetic_ode::not_built().at_node(&node.id))
}

/// The problem with the table of `node`, or with its lack of one.
fn table_problem(node: &ModelNodeSpec) -> Option<CoreError> {
    node_table(node).err()
}

/// The number of parameters of `node` that are `prefix` followed by a number.
fn count(node: &ModelNodeSpec, prefix: &str) -> usize {
    let names = node.parameters.keys().chain(node.shared.keys());
    names.filter(|name| is_numbered(name, prefix)).count()
}

/// The problem with the constants of `node` when they are all there and finite: the ends of a
/// domain or the knots of a spline that are out of order.
fn constant_value_problem(node: &ModelNodeSpec) -> Option<CoreError> {
    let model = stated_kernel(node).ok()?;
    let names = model.param_names();
    let value =
        |name: &std::borrow::Cow<'static, str>| Some(node.parameters.get(name.as_ref())?.value);
    let values: Vec<f64> = names.iter().map(value).collect::<Option<_>>()?;
    if !values.iter().all(|v| v.is_finite()) {
        return None;
    }
    // No point is asked about, only the constants. What the free values make impossible is found where they
    // are used: a tie may give another value than the stated one.
    let problem = model.check(&[], &values).err()?;
    (!problem.is_about_values()).then(|| problem.at_node(&node.id))
}

/// Whether `s` matches `^[A-Za-z_][A-Za-z0-9_]*$`, the identifier rule of
/// the tie-expression lexer.
pub(crate) fn is_identifier(s: &str) -> bool {
    let mut chars = s.chars();
    chars
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn identifier_problems(graph: &FitGraphSpec) -> impl Iterator<Item = CoreError> + '_ {
    let invalid = |what, id: &str, node: Option<&str>, param: Option<&str>| {
        let (node, param) = (node.map(str::to_owned), param.map(str::to_owned));
        let problem = if !is_identifier(id) {
            let id = id.to_owned();
            GraphError::InvalidIdentifier {
                what,
                id,
                node,
                param,
            }
        } else if id.len() > MAX_IDENTIFIER {
            let length = id.len();
            GraphError::IdentifierTooLong {
                what,
                length,
                node,
                param,
            }
        } else {
            return None;
        };
        Some(CoreError::from(problem))
    };
    let nodes = graph.parameter_sets().zip(shared_names(graph));
    let nodes = nodes
        .enumerate()
        .flat_map(move |(position, ((id, parameters), (_, shared)))| {
            let what = if position < graph.nodes.len() {
                "node id"
            } else {
                "operator id"
            };
            let names = parameters
                .keys()
                .filter_map(move |p| invalid("parameter name", p, Some(id), Some(p)));
            let shared = shared.iter().flat_map(move |(p, shared)| {
                let name = invalid("parameter name", p, Some(id), Some(p));
                let shared = invalid("shared parameter", shared, Some(id), Some(p));
                name.into_iter().chain(shared)
            });
            invalid(what, id, Some(id), None)
                .into_iter()
                .chain(names)
                .chain(shared)
        });
    let shared = graph.parameters.keys();
    let shared = shared.filter_map(move |id| invalid("shared parameter", id, None, Some(id)));
    let edges = graph.expr_edges.iter().flat_map(move |edge| {
        let (n, p) = (edge.target_node.as_str(), edge.target_param.as_str());
        [
            invalid("expr_edge target node", n, Some(n), Some(p)),
            invalid("expr_edge target parameter", p, Some(n), Some(p)),
        ]
        .into_iter()
        .flatten()
    });
    shared.chain(nodes).chain(edges)
}

/// The parameters of `node` that its model does not have, and the values and
/// scales that are not usable.
fn parameter_problems(node: &ModelNodeSpec) -> impl Iterator<Item = CoreError> + '_ {
    let names = stated_kernel(node).ok().map(|m| m.param_names());
    let names = names.map(|names| names.iter().map(|name| name.to_string()).collect());
    let what = format!("the model '{}'", node.model_type.as_str());
    named_parameter_problems(&node.id, &node.parameters, names, what)
}

/// The parameters of an operator that it does not read, and the values and scales that are not usable.
fn operator_parameter_problems(spec: &OperatorSpec) -> impl Iterator<Item = CoreError> + '_ {
    let names = operator_parameters(spec).iter().map(|&n| n.to_owned());
    let what = format!("this '{}'", spec.kind.as_str());
    named_parameter_problems(&spec.id, &spec.parameters, Some(names.collect()), what)
}

/// The entries of `parameters` that are not in `names`, and unusable values and scales. `what` is how a
/// message calls the owner of the names.
fn named_parameter_problems<'g>(
    id: &'g str,
    parameters: &'g BTreeMap<String, ParameterSpec>,
    names: Option<Vec<String>>,
    what: String,
) -> impl Iterator<Item = CoreError> + 'g {
    let known: Option<HashSet<String>> =
        names.as_ref().map(|names| names.iter().cloned().collect());
    parameters.iter().flat_map(move |(name, p)| {
        let problem = |kind, message| CoreError::Spec {
            kind,
            node: Some(id.to_owned()),
            param: Some(name.clone()),
            message,
        };
        let unknown = known
            .as_ref()
            .is_some_and(|known| is_identifier(name) && !known.contains(name));
        let unknown = names.as_ref().filter(|_| unknown).map(|names| {
            problem(
                SpecErrorKind::UnknownParameter,
                format!(
                    "unknown parameter '{id}.{name}': {what} has {}; a constant \
                     for a tie belongs in its expression",
                    names.join(", "),
                ),
            )
        });
        let [value, scale] = value_problems(Some(id), name, p);
        [unknown, value, scale].into_iter().flatten()
    })
}

/// How a message calls the parameter `name` of `node`, or a shared parameter without a node.
fn label(node: Option<&str>, name: &str) -> String {
    node.map_or_else(|| name.to_owned(), |node| format!("{node}.{name}"))
}

/// A value and a scale of `p` that are not usable.
fn value_problems(node: Option<&str>, name: &str, p: &ParameterSpec) -> [Option<CoreError>; 2] {
    let problem = |kind, message| CoreError::Spec {
        kind,
        node: node.map(str::to_owned),
        param: Some(name.to_owned()),
        message,
    };
    let value = (!p.value.is_finite()).then(|| {
        let label = label(node, name);
        problem(
            SpecErrorKind::NonFiniteValue,
            format!("the value of '{label}' is not finite: {:?}", p.value),
        )
    });
    let unusable = p.scale.filter(|s| !(s.is_finite() && *s > 0.0));
    let scale = unusable.map(|scale| {
        let label = label(node, name);
        problem(
            SpecErrorKind::InvalidScale,
            format!("the scale of '{label}' must be positive and finite, got {scale:?}"),
        )
    });
    [value, scale]
}

/// Bounds, a value and a scale of `p` that are not usable.
pub(crate) fn number_problems(node: Option<&str>, name: &str, p: &ParameterSpec) -> Vec<CoreError> {
    let bounds = bounds_problem(node, name, p.min, p.max);
    let values = value_problems(node, name, p).into_iter().flatten();
    bounds.into_iter().chain(values).collect()
}

/// Whether every bound, value and scale of `graph` is usable: the rules of [`check_graph`] that
/// look at numbers or at which parameters vary. The others depend on the structure alone.
pub(crate) fn numbers_are_usable(graph: &FitGraphSpec) -> bool {
    let own = graph.parameter_sets().flat_map(|(_, own)| own);
    let mut all = own.chain(&graph.parameters);
    all.all(|(name, p)| {
        bounds_problem(None, name, p.min, p.max).is_none()
            && value_problems(None, name, p).iter().all(Option::is_none)
    }) && (graph.relations.is_empty() || all_relation_problems(lower(graph).graph()).is_empty())
}

fn bounds_problems(graph: &FitGraphSpec) -> impl Iterator<Item = CoreError> + '_ {
    let shared = graph.parameters.iter();
    let shared = shared.filter_map(|(id, p)| bounds_problem(None, id, p.min, p.max));
    shared.chain(graph.parameter_sets().flat_map(|(id, parameters)| {
        let own = parameters.iter();
        own.filter_map(move |(name, p)| bounds_problem(Some(id), name, p.min, p.max))
    }))
}

/// Bounds must satisfy `min <= max`, neither of them NaN, and leave a finite
/// value between them.
fn bounds_problem(node: Option<&str>, name: &str, min: f64, max: f64) -> Option<CoreError> {
    let no_finite_value = min == f64::INFINITY || max == f64::NEG_INFINITY;
    if min <= max && !no_finite_value {
        return None;
    }
    let rule = if min.is_nan() || max.is_nan() {
        format!("min ({min:?}) and max ({max:?}) must be numbers")
    } else if min <= max {
        format!("no finite value lies between min ({min:?}) and max ({max:?})")
    } else {
        format!("min ({min:?}) must not exceed max ({max:?})")
    };
    Some(CoreError::Spec {
        kind: SpecErrorKind::InvalidBounds,
        node: node.map(str::to_owned),
        param: Some(name.to_owned()),
        message: format!("invalid bounds of '{}': {rule}", label(node, name)),
    })
}

/// The model constants that vary, free or through a tie.
fn constant_problems(graph: &FitGraphSpec) -> Vec<CoreError> {
    let edge_targets: HashSet<(&str, &str)> = graph
        .expr_edges
        .iter()
        .map(|e| (e.target_node.as_str(), e.target_param.as_str()))
        .collect();
    let mut problems = Vec::new();
    for node in &graph.nodes {
        let parameters = node.parameters.iter();
        for (name, p) in parameters.filter(|(name, _)| node.model_type.is_constant(name)) {
            let tied = p.expr.is_some() || edge_targets.contains(&(&node.id, name));
            if !p.vary && !tied {
                continue;
            }
            let rule = if tied {
                "be tied"
            } else {
                "vary; set vary to false"
            };
            problems.push(CoreError::Spec {
                kind: SpecErrorKind::InvalidOption,
                node: Some(node.id.clone()),
                param: Some(name.clone()),
                message: format!(
                    "'{}.{name}' is a constant of the model '{}' and must not {rule}",
                    node.id,
                    node.model_type.as_str(),
                ),
            });
        }
    }
    problems
}

/// Every id used again by a later node. Node ids name the free keys and the
/// components, so one of two equal ids would shadow the other.
fn duplicate_id_problems(graph: &FitGraphSpec) -> impl Iterator<Item = CoreError> + '_ {
    let mut seen = HashSet::new();
    let mut reported = HashSet::new();
    graph
        .parameter_sets()
        .map(|(id, _)| id)
        .filter(move |id| !seen.insert(*id) && reported.insert(*id))
        .map(|id| GraphError::DuplicateNodeId(id.to_owned()).into())
}

/// The ties of `graph` as `("node.param" target, expression)`: the
/// `expr_edges`, then every `Parameter.expr`.
pub(crate) fn graph_ties(graph: &FitGraphSpec) -> Vec<(String, &str)> {
    let edges = graph.expr_edges.iter().map(|e| {
        let target = format!("{}.{}", e.target_node, e.target_param);
        (target, e.expression.as_str())
    });
    let params = graph.parameter_sets().flat_map(|(id, parameters)| {
        parameters.iter().filter_map(move |(name, p)| {
            let source = p.expr.as_deref()?;
            Some((format!("{id}.{name}"), source))
        })
    });
    edges.chain(params).collect()
}

/// Expressions that do not parse, targets set twice and cycles.
fn tie_form_problems(ties: &[(String, &str)]) -> Vec<CoreError> {
    let (_, problems) = TiedPlan::analyse(ties.iter().map(|(t, e)| (t.as_str(), *e)));
    problems.into_iter().map(CoreError::from).collect()
}

/// The parameters a tie may name, per node id: those the node has and those of its model.
fn parameter_names(graph: &FitGraphSpec) -> HashMap<&str, HashSet<String>> {
    let mut names: HashMap<&str, HashSet<String>> = HashMap::new();
    for node in &graph.nodes {
        let of_node = names.entry(node.id.as_str()).or_default();
        of_node.extend(node.parameters.keys().cloned());
        if let Ok(model) = stated_kernel(node) {
            of_node.extend(model.param_names().iter().map(|n| n.to_string()));
        }
    }
    for spec in &graph.operators {
        let of_operator = names.entry(spec.id.as_str()).or_default();
        of_operator.extend(spec.parameters.keys().cloned());
        of_operator.extend(operator_parameters(spec).iter().map(|&n| n.to_owned()));
    }
    for hidden in graph.hidden_variables() {
        let of_hidden = names.entry(hidden.id.as_str()).or_default();
        of_hidden.extend(hidden.parameters.keys().cloned());
    }
    names
}

/// [`derived_problems`], without a look at the parameters of a graph that has none.
fn derived_quantity_problems(graph: &FitGraphSpec) -> Vec<CoreError> {
    if graph.derived.is_empty() {
        return Vec::new();
    }
    derived_problems(graph, &parameter_names(graph))
}

/// [`relation_problems`], without a look at the parameters of a graph that has none.
fn all_relation_problems(graph: &FitGraphSpec) -> Vec<CoreError> {
    if graph.relations.iter().all(|r| r.hidden.is_some()) {
        return Vec::new();
    }
    let names = parameter_names(graph);
    relation_problems(graph, |key| {
        key.split_once('.')
            .is_some_and(|(node, name)| names.get(node).is_some_and(|n| n.contains(name)))
    })
}

/// The targets and references of `ties` that name no parameter, tie by tie,
/// each reference once per tie.
fn tie_name_problems(graph: &FitGraphSpec) -> impl Iterator<Item = CoreError> + '_ {
    let ties = graph_ties(graph);
    let names = if ties.is_empty() {
        HashMap::new()
    } else {
        parameter_names(graph)
    };
    let names = Rc::new(names);
    ties.into_iter().flat_map(move |(target, source)| {
        let names = Rc::clone(&names);
        let known = move |key: &str| {
            key.split_once('.')
                .is_some_and(|(node, name)| names.get(node).is_some_and(|n| n.contains(name)))
        };
        let unknown_target = (target.split('.').all(is_identifier) && !known(&target))
            .then(|| GraphError::UnknownTieTarget(target.clone()));
        let references = expr::parse(source).map_or_else(|_| Vec::new(), |e| e.references());
        let mut seen = HashSet::new();
        let unknown_references = references
            .into_iter()
            .filter(move |reference| !known(reference) && seen.insert(reference.clone()))
            .map(move |reference| GraphError::UnknownTieReference {
                target: target.clone(),
                reference,
            });
        unknown_target
            .into_iter()
            .chain(unknown_references)
            .map(CoreError::from)
    })
}

/// The parameters the model of `node` requires and `node` lacks, in model
/// order. A `gaussian_nd` without any `center_<i>` lacks `center_0` first: its
/// dimensionality is then not known.
fn missing_parameter_problems(node: &ModelNodeSpec) -> impl Iterator<Item = CoreError> + '_ {
    let (names, unknown_model) = match stated_kernel(node) {
        Ok(model) => (model.param_names(), None),
        Err(e) => (Vec::new(), Some(e)),
    };
    let mut missing: Vec<String> = names
        .iter()
        .filter(|name| !node.parameters.contains_key(name.as_ref()))
        .map(|name| name.to_string())
        .collect();
    if node.model_type == ModelTypeStr::GaussianNd && count(node, "center_") == 0 {
        missing.sort_by_key(|name| name != "center_0");
    }
    let missing = missing.into_iter().map(|param| {
        let node = node.id.clone();
        GraphError::MissingParameter { node, param }.into()
    });
    unknown_model.into_iter().chain(missing)
}

/// The parameters `spec` reads and lacks, in their order.
fn missing_operator_parameters(spec: &OperatorSpec) -> impl Iterator<Item = CoreError> + '_ {
    let names = operator_parameters(spec).iter();
    let missing = names.filter(|&&name| !spec.parameters.contains_key(name));
    missing.map(|&param| {
        GraphError::MissingParameter {
            node: spec.id.clone(),
            param: param.to_owned(),
        }
        .into()
    })
}
