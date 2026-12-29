//! One text for one graph, whatever the order it was put together in.

use spectrafit_types::{
    CoreError, FitGraphSpec, EXTENDED_INPUT_SCHEMA_VERSION, INPUT_SCHEMA_VERSION,
};

use crate::validate::check_graph;

/// `graph` as JSON without blanks, in one fixed form: the nodes and the operators by their id, the ties
/// by their target, the relations by their parameters, the keys of every object sorted, and the lowest `schema_version` that has the
/// fields it uses. Two graphs that differ only in the order of nodes, ties or names have the same
/// text, and the text of a text is itself.
///
/// It is for comparing, storing and hashing. A sum of nodes depends on their order in its last
/// digits, so no evaluation reads this form: a fit runs in the order it is given. Expressions
/// and names are kept as written, and a parameter that is shared by one node is another graph
/// than one in the node.
///
/// # Errors
/// The first problem of [`check_graph`]; a graph that does not compile has no such form.
pub fn to_canonical_json(graph: &FitGraphSpec) -> Result<String, CoreError> {
    check_graph(graph)?;
    let mut graph = graph.clone();
    graph.schema_version = if graph.is_extended() {
        EXTENDED_INPUT_SCHEMA_VERSION.to_owned()
    } else {
        INPUT_SCHEMA_VERSION.to_owned()
    };
    graph.nodes.sort_by(|a, b| a.id.cmp(&b.id));
    graph.operators.sort_by(|a, b| a.id.cmp(&b.id));
    graph.relations.sort_by(|a, b| {
        (&a.parameter, &a.reference, a.kind.name()).cmp(&(
            &b.parameter,
            &b.reference,
            b.kind.name(),
        ))
    });
    graph
        .expr_edges
        .sort_by(|a, b| (&a.target_node, &a.target_param).cmp(&(&b.target_node, &b.target_param)));
    // The objects of `Value` are sorted maps.
    Ok(serde_json::to_value(&graph)?.to_string())
}
