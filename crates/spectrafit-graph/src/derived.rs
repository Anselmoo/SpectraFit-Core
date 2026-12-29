//! The derived quantities a graph asks for: expressions over its fitted parameters.
//!
//! `derived` maps names to expressions in the grammar of the ties, with one addition: a
//! name on its own refers to another derived quantity. The plan of the ties and the
//! quantities together ([`derived_plan`]) puts every quantity after what it refers to,
//! and [`TiedPlan::gradients`] differentiates it, through ties and other quantities, down
//! to the free parameters. Quantities have no part in the fit: they are calculated once,
//! from its result.
//!
//! In a plan the key of the quantity `ratio` is `.ratio` ([`derived_key`]): node ids are
//! never empty, so no parameter has such a key.

use std::collections::{BTreeMap, HashMap, HashSet};

use spectrafit_types::{CoreError, FitGraphSpec};

use crate::error::GraphError;
use crate::expr::{parse_derived, TiedPlan};
use crate::validate::{graph_ties, is_identifier, MAX_IDENTIFIER};

/// The key of the derived quantity `name` in a plan.
#[must_use]
pub fn derived_key(name: &str) -> String {
    format!(".{name}")
}

/// `key` as the caller wrote it: the name of a derived quantity, or `node.param`.
fn written(key: &str) -> String {
    key.strip_prefix('.').unwrap_or(key).to_owned()
}

/// The ties of `graph` and then its derived quantities, as one plan.
///
/// # Errors
/// The first structural problem, as [`TiedPlan::build`]; none for a graph that passed
/// [`check_graph`](crate::check_graph).
pub fn derived_plan(graph: &FitGraphSpec) -> Result<TiedPlan, CoreError> {
    let ties = graph_ties(graph);
    let derived: Vec<(String, &str)> = sources(&graph.derived);
    TiedPlan::build(ties.iter().chain(&derived).map(|(t, e)| (t.as_str(), *e)))
}

fn sources(derived: &BTreeMap<String, String>) -> Vec<(String, &str)> {
    derived
        .iter()
        .map(|(name, expression)| (derived_key(name), expression.as_str()))
        .collect()
}

/// The problems of the derived quantities of `graph`: names that are not identifiers,
/// expressions that do not parse, references to nothing (`parameters` holds the names of
/// the parameters of each node), and quantities that depend on each other in a circle.
pub(crate) fn derived_problems(
    graph: &FitGraphSpec,
    parameters: &HashMap<&str, HashSet<String>>,
) -> Vec<CoreError> {
    let mut problems: Vec<GraphError> = Vec::new();
    let what = "derived quantity";
    // The other problems repeat the names, so a very long one ends the list.
    if let Some(name) = graph.derived.keys().find(|n| n.len() > MAX_IDENTIFIER) {
        let too_long = GraphError::IdentifierTooLong {
            what,
            length: name.chars().count(),
            node: None,
            param: None,
        };
        return vec![too_long.into()];
    }
    for (name, source) in &graph.derived {
        if !is_identifier(name) {
            problems.push(GraphError::InvalidIdentifier {
                what,
                id: name.clone(),
                node: None,
                param: Some(name.clone()),
            });
        }
        let Ok(expr) = parse_derived(source) else {
            continue; // Listed with the cycles.
        };
        let known = |key: &str| match key.split_once('.') {
            Some(("", other)) => graph.derived.contains_key(other),
            Some((node, param)) => parameters.get(node).is_some_and(|n| n.contains(param)),
            None => false,
        };
        let mut seen = HashSet::new();
        for reference in expr.references() {
            if !known(&reference) && seen.insert(reference.clone()) {
                problems.push(GraphError::UnknownDerivedName {
                    derived: name.clone(),
                    name: written(&reference),
                });
            }
        }
    }
    let derived = sources(&graph.derived);
    let (_, structural) = TiedPlan::analyse(derived.iter().map(|(t, e)| (t.as_str(), *e)));
    problems.extend(structural.into_iter().map(|problem| match problem {
        GraphError::Cycle(path) => {
            GraphError::DerivedCycle(path.iter().map(|key| written(key)).collect())
        }
        GraphError::InvalidExpression { target, cause } => GraphError::InvalidExpression {
            cause: format!(
                "the expression of the derived quantity '{}' does not parse: {cause}",
                written(&target)
            ),
            target,
        },
        other => other,
    }));
    problems.into_iter().map(CoreError::from).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::EVALUATIONS;
    use crate::{check_graph, evaluate, validate, CompiledGraph};
    use spectrafit_types::{ExprEdge, ModelNodeSpec, ModelTypeStr, ParameterSpec, SpecErrorKind};

    /// Peaks `a` and `b`, the width of `b` tied to that of `a`.
    fn graph(derived: &[(&str, &str)]) -> FitGraphSpec {
        let parameter = |(name, value): (&str, f64)| {
            let spec = ParameterSpec {
                value,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: true,
                expr: None,
                scale: None,
            };
            (name.to_string(), spec)
        };
        let peak = |id: &str| ModelNodeSpec {
            shared: Default::default(),
            id: id.into(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: [("amplitude", 2.0), ("center", 0.5), ("sigma", 3.0)]
                .map(parameter)
                .into(),
            table: None,
        };
        let own = |&(k, v): &(&str, &str)| (k.to_string(), v.to_string());
        FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            schema_version: "0.2".into(),
            nodes: vec![peak("a"), peak("b")],
            expr_edges: vec![ExprEdge {
                target_node: "b".into(),
                target_param: "sigma".into(),
                expression: "2 * a.sigma".into(),
            }],
            derived: derived.iter().map(own).collect(),
        }
    }

    fn named(problem: &CoreError) -> (SpecErrorKind, Option<&str>, Option<&str>, &str) {
        match problem {
            CoreError::Spec {
                kind,
                node,
                param,
                message,
            } => (*kind, node.as_deref(), param.as_deref(), message),
            other => panic!("{other:?}"),
        }
    }

    /// Values and gradients through a tie and another quantity, against the closed form.
    #[test]
    fn quantities_are_calculated_after_what_they_refer_to() {
        let graph = graph(&[
            ("a_first", "last / b.sigma"),
            ("last", "b.amplitude ^ 2 * b.sigma"),
        ]);
        check_graph(&graph).expect("valid");
        let plan = derived_plan(&graph).expect("a plan");
        let mut values: HashMap<String, f64> =
            [("a.sigma", 3.0), ("b.sigma", 6.0), ("b.amplitude", 5.0)]
                .map(|(k, v)| (k.to_string(), v))
                .into();
        assert!(plan.apply_reporting(&mut values).is_none());
        assert_eq!(values[&derived_key("last")], 150.0);
        assert_eq!(values[&derived_key("a_first")], 25.0);
        let free = ["a.sigma".to_string(), "b.amplitude".to_string()];
        let gradients = plan.gradients(&values, &free);
        let of = |name: &str, key: &str| gradients[&derived_key(name)].get(key).copied();
        assert_eq!(of("last", "a.sigma"), Some(50.0));
        assert_eq!(of("last", "b.amplitude"), Some(60.0));
        assert_eq!(of("a_first", "b.amplitude"), Some(10.0));
        assert!(of("a_first", "a.sigma").is_none_or(|d| d.abs() < 1e-14));
    }

    /// Unknown names and cycles are refused when the graph is compiled, before any model
    /// is evaluated.
    #[test]
    fn unknown_names_and_cycles_are_refused_before_any_evaluation() {
        let before = EVALUATIONS.with(std::cell::Cell::get);
        let cases = [
            (
                graph(&[("ratio", "a.amplitude / c.amplitude")]),
                SpecErrorKind::UnknownDerivedName,
                (Some("c"), Some("amplitude")),
                "unknown name 'c.amplitude' in the derived quantity 'ratio'",
            ),
            (
                graph(&[("ratio", "a.amplitude / total")]),
                SpecErrorKind::UnknownDerivedName,
                (None, Some("total")),
                "unknown name 'total' in the derived quantity 'ratio'",
            ),
            (
                graph(&[("p", "q + 1"), ("q", "2 * p")]),
                SpecErrorKind::DerivedCycle,
                (None, Some("p")),
                "the derived quantities depend on each other in a circle: p -> q -> p",
            ),
            (
                graph(&[("p", "p")]),
                SpecErrorKind::DerivedCycle,
                (None, Some("p")),
                "circle: p -> p",
            ),
            (
                graph(&[("p", "a.sigma +")]),
                SpecErrorKind::InvalidExpression,
                (None, Some("p")),
                "the expression of the derived quantity 'p' does not parse",
            ),
            (
                graph(&[("a.p", "a.sigma")]),
                SpecErrorKind::InvalidIdentifier,
                (None, Some("a.p")),
                "invalid identifier 'a.p' (derived quantity)",
            ),
        ];
        for (graph, kind, (node, param), text) in cases {
            let refused = CompiledGraph::compile(&graph).map(|_| ()).expect_err(text);
            let got = named(&refused);
            assert_eq!((got.0, got.1, got.2), (kind, node, param), "{text}");
            assert!(got.3.contains(text), "{}", got.3);
            assert_eq!(validate(&graph).len(), 1, "one mistake, one problem");
        }
        assert_eq!(EVALUATIONS.with(std::cell::Cell::get), before);

        let flat = ["a", "b"]
            .into_iter()
            .flat_map(|n| ["amplitude", "center", "sigma"].map(|p| (format!("{n}.{p}"), 1.0)))
            .collect();
        evaluate(&graph(&[("ratio", "a.amplitude")]), &flat, &[0.0]).expect("a curve");
        assert!(EVALUATIONS.with(std::cell::Cell::get) > before);
    }

    /// A name on its own means a derived quantity, which a tie cannot refer to.
    #[test]
    fn a_tie_cannot_refer_to_a_derived_quantity() {
        let mut graph = graph(&[("width", "a.sigma")]);
        graph.expr_edges[0].expression = "width".into();
        let refused = check_graph(&graph).expect_err("refused");
        assert_eq!(named(&refused).0, SpecErrorKind::InvalidExpression);
    }
}
