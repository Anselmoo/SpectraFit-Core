//! What an operator may state.

use std::collections::{HashMap, HashSet};

use spectrafit_models::primitive::Signature;
use spectrafit_types::{
    BroadenKernel, CoreError, FitGraphSpec, ModelNodeSpec, OperatorKind, OperatorSpec,
};

use super::limits::{chain_problem, inputs_first};
use crate::error::GraphError;
use crate::validate::node_kernel;

/// The parameters of an operator, in the order it reads them. None for a `broaden` without a
/// kernel, which is refused.
pub(crate) fn operator_parameters(spec: &OperatorSpec) -> &'static [&'static str] {
    match (spec.kind, spec.kernel) {
        (OperatorKind::Shirley, _) => &["k"],
        (OperatorKind::Tougaard, _) => &["b", "c"],
        (OperatorKind::Broaden, Some(BroadenKernel::Gaussian)) => &["sigma"],
        (OperatorKind::Broaden, Some(BroadenKernel::Lorentzian)) => &["gamma"],
        (OperatorKind::Broaden, Some(BroadenKernel::Voigt)) => &["sigma", "gamma"],
        (OperatorKind::Broaden, Some(BroadenKernel::Tabulated) | None) => &[],
    }
}

/// The number of parameters and coordinates of an operator.
pub(crate) fn operator_signature(spec: &OperatorSpec) -> Signature {
    Signature {
        n_params: operator_parameters(spec).len(),
        n_dims: 1,
    }
}

/// What is wrong with the operators of `graph` themselves, but for their parameters.
pub(crate) fn operator_problems(graph: &FitGraphSpec) -> Vec<CoreError> {
    let mut problems = Vec::new();
    let mut refuse = |spec: &OperatorSpec, cause: String| {
        let id = spec.id.clone();
        problems.push(GraphError::InvalidOperator { id, cause }.into());
    };
    let nodes: HashMap<&str, &ModelNodeSpec> =
        graph.nodes.iter().map(|n| (n.id.as_str(), n)).collect();
    let operators: HashMap<&str, &OperatorSpec> =
        graph.operators.iter().map(|o| (o.id.as_str(), o)).collect();
    let mut broadened: HashMap<&str, &str> = HashMap::new();
    for spec in &graph.operators {
        for cause in option_problems(spec) {
            refuse(spec, cause);
        }
        if spec.inputs.is_empty() {
            refuse(spec, "it has no inputs".to_owned());
        }
        let mut seen = HashSet::new();
        for input in &spec.inputs {
            if !seen.insert(input.as_str()) {
                refuse(spec, format!("its input '{input}' is listed twice"));
                continue;
            }
            match nodes.get(input.as_str()) {
                Some(node) => {
                    if node.dataset_index.is_some() {
                        refuse(
                            spec,
                            format!(
                                "its input '{input}' has a dataset_index; an operator acts on \
                                 nodes that belong to every dataset"
                            ),
                        );
                    }
                    if let Some(n) = node_kernel(node).ok().map(|m| m.n_dims()) {
                        if n != 1 {
                            refuse(spec, format!("its input '{input}' has {n} coordinates"));
                        }
                    }
                }
                None if operators.contains_key(input.as_str()) => {}
                None => refuse(
                    spec,
                    format!("its input '{input}' is neither a node nor an operator of the graph"),
                ),
            }
            if spec.kind == OperatorKind::Broaden {
                if let Some(other) = broadened.insert(input, &spec.id) {
                    refuse(
                        spec,
                        format!("its input '{input}' is an input of the broadening '{other}' too"),
                    );
                }
            }
        }
    }
    if let Some((spec, cause)) = nesting_problem(graph) {
        refuse(spec, cause);
    }
    problems
}

/// Options that an operator needs or cannot have, and unusable numbers in them.
fn option_problems(spec: &OperatorSpec) -> Vec<String> {
    let kind = spec.kind.as_str();
    let broaden = spec.kind == OperatorKind::Broaden;
    let tabulated = spec.kernel == Some(BroadenKernel::Tabulated);
    // Each option with whether it is given, may be given and has to be.
    let options = [
        ("kernel", spec.kernel.is_some(), broaden, broaden),
        ("table", spec.table.is_some(), tabulated, tabulated),
        (
            "table_step",
            spec.table_step.is_some(),
            tabulated,
            tabulated,
        ),
        (
            "window",
            spec.window.is_some(),
            broaden && !tabulated,
            false,
        ),
        (
            "energy_axis",
            spec.energy_axis.is_some(),
            !broaden,
            !broaden,
        ),
    ];
    let mut causes = Vec::new();
    for (name, given, allowed, needed) in options {
        if needed && !given {
            causes.push(format!("a '{kind}' of this form needs '{name}'"));
        } else if given && !allowed {
            causes.push(format!("a '{kind}' of this form has no '{name}'"));
        }
    }
    let positive = |v: f64| v.is_finite() && v > 0.0;
    for (name, value) in [("table_step", spec.table_step), ("window", spec.window)] {
        if let Some(v) = value.filter(|v| !positive(*v)) {
            causes.push(format!("its {name} must be positive and finite, got {v:?}"));
        }
    }
    if let Some(table) = &spec.table {
        if table.len().is_multiple_of(2) {
            causes.push(format!(
                "its table has {} values; it needs an odd number with the centre in the middle",
                table.len()
            ));
        }
        if !(table.iter().all(|v| v.is_finite()) && positive(table.iter().sum())) {
            causes.push("the values of its table must be finite with a positive sum".to_owned());
        }
    }
    causes
}

/// What is wrong with how the operators act on each other: a circle, or too many of them for the
/// [limits](super::limits). An input that does not exist is passed over.
fn nesting_problem(graph: &FitGraphSpec) -> Option<(&OperatorSpec, String)> {
    let n_nodes = graph.nodes.len();
    let ids = graph.parameter_sets().map(|(id, _)| id);
    let sources: HashMap<&str, usize> = ids.enumerate().map(|(i, id)| (id, i)).collect();
    let of = |spec: &OperatorSpec| -> Vec<usize> {
        let inputs = spec.inputs.iter();
        inputs
            .filter_map(|i| sources.get(i.as_str()).copied())
            .collect()
    };
    let inputs: Vec<Vec<usize>> = graph.operators.iter().map(of).collect();
    let operators_of = |all: &Vec<usize>| -> Vec<usize> {
        let all = all.iter();
        all.filter_map(|i| i.checked_sub(n_nodes)).collect()
    };
    let read: Vec<Vec<usize>> = inputs.iter().map(operators_of).collect();
    let order = inputs_first(&read);
    if order.len() == read.len() {
        let (position, cause) = chain_problem(graph, &inputs, &order)?;
        return Some((&graph.operators[position], cause));
    }
    // What only stands behind a circle has no part in one.
    let settled: HashSet<usize> = order.into_iter().collect();
    let open = || (0..read.len()).filter(|p| !settled.contains(p));
    let is_input: HashSet<usize> = open().flat_map(|p| read[p].iter().copied()).collect();
    let position = open().find(|p| is_input.contains(p))?;
    let cause = "it is an input of itself through its inputs".to_owned();
    Some((&graph.operators[position], cause))
}
