//! Graph compilation and execution errors.
//!
//! [`GraphError`] is defined as the typed error shape we INTEND to use at
//! API boundaries. Today, public functions still return
//! `Result<_, CoreError>` — the conversion remains a follow-up, not yet
//! done. New code that needs structured graph error reporting
//! should construct GraphError variants now; legacy `CoreError::Eval(String)`
//! call sites are migrated incrementally.
//!
//! ## Invariant vs. boundary-crossing sites
//!
//! Not every `unwrap()` in this crate is a bug.  Two categories exist:
//!
//! - **Boundary-crossing**: an `unwrap()` that can be triggered by external
//!   input (malformed schema, unknown model key, missing parameter, etc.).
//!   These are converted to `Result<_, GraphError>` variants here.
//! - **Invariant**: an `unwrap()` that is protected by a prior structural
//!   guarantee (e.g. "we just inserted this key, so `.get()` must return
//!   `Some`").  These are kept but annotated with an `// INVARIANT:` comment
//!   explaining the guarantee that rules out the failure branch.

use spectrafit_types::{CoreError, SpecErrorKind};
use thiserror::Error;

/// Errors produced by the graph compiler and executor.
#[derive(Debug, Error)]
pub enum GraphError {
    /// A node referenced by ID was not found in the compiled graph.
    ///
    /// Triggered when user-supplied `params_flat` references a node that does
    /// not exist in the graph.
    #[error("unknown node id: '{0}'")]
    UnknownNode(String),

    /// A relation names a parameter that the graph does not have.
    #[error("unknown parameter '{parameter}' in {relation}: the graph has no such parameter")]
    UnknownRelationParameter {
        /// The name that is unknown.
        parameter: String,
        /// The relation in words.
        relation: String,
    },

    /// Relations put a parameter above itself. The first and the last entry are equal.
    #[error("the relations contradict each other: {}", .0.join(" < "))]
    RelationCycle(Vec<String>),

    /// A relation that cannot be kept.
    #[error("invalid relation: {cause}")]
    InvalidRelation {
        /// The parameter that is compared.
        parameter: String,
        /// What is wrong.
        cause: String,
    },

    /// Ties depend on each other in a circle.
    ///
    /// Holds the `"node.param"` keys along the cycle, each referring to the
    /// next; the first and the last are equal, so a self-reference has two.
    #[error(
        "cycle detected in expr_edge dependency graph at target '{}': {}",
        .0.first().map_or("", String::as_str),
        .0.join(" -> ")
    )]
    Cycle(Vec<String>),

    /// A tie sets a parameter that does not exist (`"node.param"` key).
    #[error("unknown tie target '{0}': the graph has no such parameter")]
    UnknownTieTarget(String),

    /// The expression of a tie refers to a parameter that does not exist.
    #[error(
        "unknown reference '{reference}' in the tie of '{target}': the graph has no such parameter"
    )]
    UnknownTieReference {
        /// `"node.param"` key the tie sets.
        target: String,
        /// `"node.param"` key that does not exist.
        reference: String,
    },

    /// The expression of a derived quantity refers to something that is neither a
    /// parameter nor a derived quantity of the graph.
    #[error(
        "unknown name '{name}' in the derived quantity '{derived}': the graph has no such \
         parameter or derived quantity"
    )]
    UnknownDerivedName {
        /// The derived quantity.
        derived: String,
        /// The unknown name, `"node.param"` or a name on its own.
        name: String,
    },

    /// Derived quantities depend on each other in a circle. Holds the names along the
    /// cycle, each referring to the next; the first and the last are equal.
    #[error("the derived quantities depend on each other in a circle: {}", .0.join(" -> "))]
    DerivedCycle(Vec<String>),

    /// The expression of the tie of `target` does not parse.
    #[error("{cause}")]
    InvalidExpression {
        /// `"node.param"` key the tie sets.
        target: String,
        /// The parser's message.
        cause: String,
    },

    /// An expression string failed to lex or parse.
    ///
    /// Triggered when an `expr_edge.expression` contains syntax that the
    /// restricted grammar does not support (unknown character, unbalanced
    /// parentheses, trailing tokens, etc.).
    #[error("malformed expression: {0}")]
    MalformedExpression(String),

    /// Two or more `expr_edges` point to the same target parameter.
    ///
    /// Each parameter may be the target of at most one `expr_edge`.
    #[error("duplicate expr_edge target: '{0}'")]
    DuplicateExprTarget(String),

    /// A required model parameter is missing from the node's `parameters` map.
    ///
    /// Triggered at compile time when the spec omits a parameter required by
    /// the model kernel.
    #[error("node '{node}' is missing required parameter '{param}'")]
    MissingParameter {
        /// Node identifier.
        node: String,
        /// Required parameter name that was absent.
        param: String,
    },

    /// Two nodes in the graph share the same `id`.
    ///
    /// Node IDs key the free-column layout and the per-node component map;
    /// a duplicate ID would silently corrupt both.
    #[error("duplicate node id '{0}': node ids must be unique within a graph")]
    DuplicateNodeId(String),

    /// A node id, parameter name or `expr_edge` target is not an identifier
    /// (`^[A-Za-z_][A-Za-z0-9_]*$`). Free keys are `"{node}.{param}"`, so a
    /// dot (or any other character the tie grammar cannot name) in either part
    /// would make keys ambiguous or the parameter unreachable from a tie.
    #[error("invalid identifier '{id}' ({what}): identifiers must match ^[A-Za-z_][A-Za-z0-9_]*$")]
    InvalidIdentifier {
        /// What the identifier names: `node id`, `parameter name`,
        /// `expr_edge target node` or `expr_edge target parameter`.
        what: &'static str,
        /// The refused identifier, verbatim.
        id: String,
        /// The node it belongs to, where there is one.
        node: Option<String>,
        /// The parameter it belongs to, where there is one.
        param: Option<String>,
    },

    /// An identifier has more than [`MAX_IDENTIFIER`](crate::MAX_IDENTIFIER)
    /// characters. It is not repeated in the message.
    #[error(
        "invalid identifier ({what}): it has {length} characters, more than {}",
        crate::MAX_IDENTIFIER
    )]
    IdentifierTooLong {
        /// What the identifier names, as in [`GraphError::InvalidIdentifier`].
        what: &'static str,
        /// The length of the refused identifier.
        length: usize,
        /// The node it belongs to, where there is one.
        node: Option<String>,
        /// The parameter it belongs to, where there is one.
        param: Option<String>,
    },

    /// The `model_type` string was not recognised by the model registry.
    #[error("unknown model type: '{0}'")]
    UnknownModelType(String),

    /// An expression evaluation failed (e.g. division by zero, missing key).
    #[error("expression evaluation failed: {0}")]
    EvalFailure(String),

    /// The `x` buffer length is not a multiple of the graph's `n_dims`.
    #[error("x buffer length {x_len} is not a multiple of n_dims {n_dims}")]
    XBufferStrideMismatch {
        /// Length of the supplied `x` slice.
        x_len: usize,
        /// Expected stride (number of coordinate components per point).
        n_dims: usize,
    },

    /// The graph mixes nodes with different coordinate dimensionalities.
    ///
    /// All nodes in a graph must share the same `n_dims`.
    #[error(
        "dimensionality mismatch: node '{first}' has n_dims={first_nd} \
         but node '{second}' has n_dims={second_nd}"
    )]
    DimensionalityMismatch {
        /// First (reference) node id.
        first: String,
        /// `n_dims` of the first node.
        first_nd: usize,
        /// Second (conflicting) node id.
        second: String,
        /// `n_dims` of the second node.
        second_nd: usize,
    },

    /// The points of a dataset have another number of coordinates than the
    /// models of the graph read.
    #[error(
        "dimensionality mismatch: dataset {dataset} has {data_nd} coordinate(s) per point \
         but node '{node}' has n_dims={node_nd}"
    )]
    DataDimensionality {
        /// Index of the dataset.
        dataset: usize,
        /// Coordinates per point of the dataset.
        data_nd: usize,
        /// The first node of the graph, whose `n_dims` all nodes share.
        node: String,
        /// `n_dims` of the nodes.
        node_nd: usize,
    },

    /// A `params_flat` entry that is required for evaluation is missing.
    ///
    /// Triggered when the caller's `params_flat` map does not contain a key
    /// for a parameter that the model requires.
    #[error("missing parameter key '{0}' in params_flat")]
    MissingParamKey(String),

    /// Division by zero occurred while evaluating a tied expression.
    #[error("expr division by zero")]
    DivisionByZero,

    /// A function in a tied expression has no real value at its operand.
    #[error("expr {0}")]
    OutsideDomain(&'static str),

    /// An expression's input was empty (no tokens after lex).
    #[error("empty expression")]
    EmptyExpression,

    /// The `dataset_index` of a node is past the last dataset.
    #[error(
        "node '{node}' has dataset_index {dataset_index}, but there {} only {n_datasets} dataset{}: they are \
         counted from 0, so the largest index is {}; change the index or add the missing data",
        if *.n_datasets == 1 { "is" } else { "are" },
        if *.n_datasets == 1 { "" } else { "s" },
        .n_datasets.saturating_sub(1)
    )]
    DatasetIndexOutOfRange {
        /// Node identifier.
        node: String,
        /// Out-of-range index value.
        dataset_index: usize,
        /// Number of recorded datasets (valid indices are `0..n_datasets`).
        n_datasets: usize,
    },

    /// An operator lacks an option or has one it cannot use, or its inputs cannot be used.
    #[error("invalid operator '{id}': {cause}")]
    InvalidOperator {
        /// The id of the operator.
        id: String,
        /// What is wrong.
        cause: String,
    },

    /// A graph with a node of one dataset is evaluated, and nothing says for which dataset.
    #[error(
        "node '{0}' belongs to one dataset (dataset_index); say with `dataset` whose curve is meant, counted \
         from 0"
    )]
    DatasetNotNamed(String),

    /// The graph of a fit has no nodes.
    #[error("the graph has no nodes, so there is nothing to fit; add at least one node")]
    NoNodes,

    /// An operator was not told the points of the datasets it is evaluated on.
    #[error(
        "the operator '{0}' does not know these datasets: pass the graph through \
         resolve_operators with their coordinates first"
    )]
    OperatorWithoutGrid(String),

    /// A residual/observation/sigma buffer length disagreed with the point count.
    #[error("residual, observation, sigma lengths must match the number of points")]
    OutputBufferShape,

    /// A reusable output buffer's length did not match the predicted point count.
    #[error("output buffer length {actual} does not match number of points {expected}")]
    OutputBufferLength {
        /// Length of the supplied buffer.
        actual: usize,
        /// Required length (= number of points).
        expected: usize,
    },
}

/// Split a `"node.param"` key at its last dot (parameter names have none). The key of a
/// derived quantity, `".name"`, has no node.
fn split_key(key: &str) -> (Option<String>, Option<String>) {
    match key.rsplit_once('.') {
        Some(("", derived)) => (None, Some(derived.to_string())),
        Some((node, param)) => (Some(node.to_string()), Some(param.to_string())),
        None => (None, None),
    }
}

/// [`split_key`], with a name without a dot as a parameter of no node.
fn split_name(name: String) -> (Option<String>, Option<String>) {
    match split_key(&name) {
        (None, None) => (None, Some(name)),
        split => split,
    }
}

/// Map [`GraphError`] to the workspace-wide [`CoreError`].
///
/// Errors in the caller's graph (a missing parameter, a duplicate node id, an
/// unknown model type, a tie that is circular, does not parse, repeats a target
/// or names an unknown parameter, an out-of-range `dataset_index`, mixed
/// dimensionalities, data of another dimensionality) become [`CoreError::Spec`] with
/// their kind and, where the variant names them, node and parameter. Every
/// other variant stays `CoreError::Eval(String)`. The display text is the same
/// for both: `"evaluation error: "` followed by the `GraphError` message.
impl From<GraphError> for CoreError {
    fn from(value: GraphError) -> Self {
        let message = format!("evaluation error: {value}");
        let (kind, node, param) = match value {
            GraphError::MissingParameter { node, param } => {
                (SpecErrorKind::MissingParameter, Some(node), Some(param))
            }
            GraphError::DuplicateNodeId(node) => (SpecErrorKind::DuplicateNodeId, Some(node), None),
            GraphError::UnknownModelType(_) => (SpecErrorKind::UnknownModelType, None, None),
            GraphError::InvalidIdentifier { node, param, .. }
            | GraphError::IdentifierTooLong { node, param, .. } => {
                (SpecErrorKind::InvalidIdentifier, node, param)
            }
            GraphError::Cycle(path) => {
                let (node, param) = path.first().map_or((None, None), |key| split_key(key));
                (SpecErrorKind::Cycle, node, param)
            }
            GraphError::UnknownRelationParameter { parameter, .. } => {
                let (node, param) = split_name(parameter);
                (SpecErrorKind::UnknownRelationParameter, node, param)
            }
            GraphError::RelationCycle(circle) => {
                let first = circle.into_iter().next().unwrap_or_default();
                let (node, param) = split_name(first);
                (SpecErrorKind::RelationCycle, node, param)
            }
            GraphError::InvalidRelation { parameter, .. } => {
                let (node, param) = split_name(parameter);
                (SpecErrorKind::InvalidRelation, node, param)
            }
            GraphError::UnknownTieTarget(target) => {
                let (node, param) = split_key(&target);
                (SpecErrorKind::UnknownTieTarget, node, param)
            }
            GraphError::UnknownTieReference { reference, .. } => {
                let (node, param) = split_key(&reference);
                (SpecErrorKind::UnknownTieReference, node, param)
            }
            GraphError::UnknownDerivedName { name, .. } => {
                let (node, param) = match name.split_once('.') {
                    Some((node, param)) => (Some(node.to_string()), param.to_string()),
                    None => (None, name),
                };
                (SpecErrorKind::UnknownDerivedName, node, Some(param))
            }
            GraphError::DerivedCycle(path) => {
                (SpecErrorKind::DerivedCycle, None, path.into_iter().next())
            }
            GraphError::InvalidExpression { target, .. } => {
                let (node, param) = split_key(&target);
                (SpecErrorKind::InvalidExpression, node, param)
            }
            GraphError::DuplicateExprTarget(target) => {
                let (node, param) = split_key(&target);
                (SpecErrorKind::DuplicateExprTarget, node, param)
            }
            GraphError::DatasetIndexOutOfRange { node, .. } => {
                (SpecErrorKind::DatasetIndexOutOfRange, Some(node), None)
            }
            GraphError::DatasetNotNamed(node) => (SpecErrorKind::InvalidOption, Some(node), None),
            GraphError::NoNodes => (SpecErrorKind::EmptyGraph, None, None),
            GraphError::DimensionalityMismatch { second: node, .. }
            | GraphError::DataDimensionality { node, .. } => {
                (SpecErrorKind::DimensionalityMismatch, Some(node), None)
            }
            GraphError::InvalidOperator { id, .. } => {
                (SpecErrorKind::InvalidOperator, Some(id), None)
            }
            other => return CoreError::Eval(other.to_string()),
        };
        CoreError::Spec {
            kind,
            node,
            param,
            message,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_error_converts_into_core_error_eval() {
        let g = GraphError::MalformedExpression("trailing token".to_string());
        let c: CoreError = g.into();
        match c {
            CoreError::Eval(msg) => {
                assert!(msg.contains("malformed expression"));
                assert!(msg.contains("trailing token"));
            }
            other => panic!("expected CoreError::Eval, got {other:?}"),
        }
    }

    #[test]
    fn specification_errors_carry_kind_node_and_param() {
        let c: CoreError = GraphError::MissingParameter {
            node: "g1".into(),
            param: "amplitude".into(),
        }
        .into();
        match &c {
            CoreError::Spec {
                kind, node, param, ..
            } => {
                assert_eq!(*kind, SpecErrorKind::MissingParameter);
                assert_eq!(node.as_deref(), Some("g1"));
                assert_eq!(param.as_deref(), Some("amplitude"));
            }
            other => panic!("expected CoreError::Spec, got {other:?}"),
        }
        // The display text is the one `CoreError::Eval` gave before.
        assert_eq!(
            c.to_string(),
            "evaluation error: node 'g1' is missing required parameter 'amplitude'"
        );

        let cases: Vec<(GraphError, &str, Option<&str>, Option<&str>)> = vec![
            (
                GraphError::DuplicateNodeId("dup".into()),
                "duplicate_node_id",
                Some("dup"),
                None,
            ),
            (
                GraphError::UnknownModelType("nonsuch".into()),
                "unknown_model_type",
                None,
                None,
            ),
            (
                GraphError::Cycle(vec!["a.b.amplitude".into(), "a.b.amplitude".into()]),
                "cycle",
                Some("a.b"),
                Some("amplitude"),
            ),
            (
                GraphError::DuplicateExprTarget("g2.center".into()),
                "duplicate_expr_target",
                Some("g2"),
                Some("center"),
            ),
            (
                GraphError::DatasetIndexOutOfRange {
                    node: "bg".into(),
                    dataset_index: 5,
                    n_datasets: 2,
                },
                "dataset_index_out_of_range",
                Some("bg"),
                None,
            ),
            (
                GraphError::DatasetNotNamed("bg".into()),
                "invalid_option",
                Some("bg"),
                None,
            ),
            (GraphError::NoNodes, "empty_graph", None, None),
            (
                GraphError::DimensionalityMismatch {
                    first: "a".into(),
                    first_nd: 1,
                    second: "b".into(),
                    second_nd: 2,
                },
                "dimensionality_mismatch",
                Some("b"),
                None,
            ),
            (
                GraphError::DataDimensionality {
                    dataset: 1,
                    data_nd: 2,
                    node: "a".into(),
                    node_nd: 1,
                },
                "dimensionality_mismatch",
                Some("a"),
                None,
            ),
        ];
        for (g, want_kind, want_node, want_param) in cases {
            let expected_text = format!("evaluation error: {g}");
            let c: CoreError = g.into();
            assert_eq!(c.kind(), want_kind);
            assert_eq!(c.to_string(), expected_text);
            match c {
                CoreError::Spec { node, param, .. } => {
                    assert_eq!(node.as_deref(), want_node, "{want_kind}");
                    assert_eq!(param.as_deref(), want_param, "{want_kind}");
                }
                other => panic!("expected CoreError::Spec, got {other:?}"),
            }
        }
    }

    #[test]
    fn graph_error_division_by_zero_renders() {
        let g = GraphError::DivisionByZero;
        assert_eq!(format!("{g}"), "expr division by zero");
    }

    #[test]
    fn graph_error_dataset_index_renders() {
        let g = GraphError::DatasetIndexOutOfRange {
            node: "bg".to_string(),
            dataset_index: 5,
            n_datasets: 2,
        };
        let s = format!("{g}");
        assert!(s.contains("'bg'"));
        assert!(s.contains("dataset_index 5"));
        assert!(s.contains("only 2 dataset"));
        assert!(s.contains("the largest index is 1;"));
    }
}
