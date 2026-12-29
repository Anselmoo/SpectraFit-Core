//! Identifiers in a graph follow `^[A-Za-z_][A-Za-z0-9_]*$`: node ids,
//! parameter names and `expr_edge` targets. Anything else is refused by
//! `CompiledGraph::compile` with `SpecErrorKind::InvalidIdentifier`, naming the
//! id, and never panics. Before this, a node id `a.b` panicked in
//! `build_node_free_cols`, which split the free key `"a.b.amplitude"` at its
//! first dot.

use serde_json::{json, Value};
use spectrafit_graph::CompiledGraph;
use spectrafit_types::{CoreError, FitGraphSpec, SpecErrorKind};

fn par(value: f64) -> Value {
    json!({"value": value, "min": null, "max": null, "vary": true})
}

fn gaussian(id: &str) -> Value {
    json!({"id": id, "model_type": "gaussian", "parameters": {
        "amplitude": par(1.0), "center": par(0.0), "sigma": par(1.0)}})
}

fn spec(nodes: Vec<Value>, edges: Vec<Value>) -> FitGraphSpec {
    serde_json::from_value(json!({"schema_version": "0.1", "nodes": nodes, "expr_edges": edges}))
        .expect("valid wire JSON")
}

fn compile(graph: &FitGraphSpec) -> Result<CompiledGraph, CoreError> {
    CompiledGraph::compile(graph)
}

fn assert_invalid(err: &CoreError, id: &str) {
    match err {
        CoreError::Spec { kind, .. } => {
            assert_eq!(*kind, SpecErrorKind::InvalidIdentifier, "{err}")
        }
        other => panic!("expected a Spec error, got {other:?}"),
    }
    assert_eq!(err.kind(), "invalid_identifier");
    assert!(
        err.to_string().contains(&format!("'{id}'")),
        "message does not name '{id}': {err}"
    );
}

const BAD: &[&str] = &["a.b", "a-b", "1a", "a b", "", "é", "ab\u{e9}", "a\n"];
const GOOD: &[&str] = &["a", "_", "_a1", "A_b_9", "peak"];

#[test]
fn invalid_identifier_node_id_is_refused() {
    for id in BAD {
        let err = compile(&spec(vec![gaussian(id)], vec![]))
            .err()
            .unwrap_or_else(|| panic!("{id:?} compiled"));
        assert_invalid(&err, id);
        if let CoreError::Spec { node, .. } = &err {
            assert_eq!(node.as_deref(), Some(*id));
        }
    }
}

#[test]
fn invalid_identifier_valid_node_ids_compile() {
    for id in GOOD {
        compile(&spec(vec![gaussian(id)], vec![])).unwrap_or_else(|e| panic!("{id:?}: {e}"));
    }
}

#[test]
fn invalid_identifier_parameter_name_is_refused() {
    let mut node = gaussian("g");
    node["parameters"]["amp.litude"] = par(1.0);
    let err = compile(&spec(vec![node], vec![]))
        .err()
        .expect("parameter name with a dot");
    assert_invalid(&err, "amp.litude");
    if let CoreError::Spec { node, param, .. } = &err {
        assert_eq!(node.as_deref(), Some("g"));
        assert_eq!(param.as_deref(), Some("amp.litude"));
    }
}

#[test]
fn invalid_identifier_edge_target_is_refused() {
    for (target_node, target_param, bad) in [("a-b", "sigma", "a-b"), ("g", "si.gma", "si.gma")] {
        let edge = json!({"target_node": target_node, "target_param": target_param, "expression": "g.sigma"});
        let err = compile(&spec(vec![gaussian("g")], vec![edge]))
            .err()
            .expect("bad edge target");
        assert_invalid(&err, bad);
    }
}

/// 1000 seeded random ids over a mixed alphabet: compile returns (Ok or a
/// typed error) and never panics; a refusal is exactly an id outside the
/// grammar.
#[test]
fn invalid_identifier_random_ids_never_panic() {
    const ALPHABET: &[char] = &['a', 'Z', '_', '0', '9', '.', '-', ' ', 'é', '$'];
    let mut state: u64 = 0x05EE_D1D5;
    let mut next = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 33) as usize
    };
    for _ in 0..1000 {
        let len = next() % 5;
        let id: String = (0..len)
            .map(|_| ALPHABET[next() % ALPHABET.len()])
            .collect();
        let valid = id
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && id.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        let graph = spec(vec![gaussian(&id)], vec![]);
        let outcome = std::panic::catch_unwind(|| compile(&graph).map(|_| ()));
        match outcome {
            Err(_) => panic!("compile panicked on id {id:?}"),
            Ok(Ok(())) => assert!(valid, "{id:?} compiled"),
            Ok(Err(e)) => {
                assert!(!valid, "{id:?} refused: {e}");
                assert_invalid(&e, &id);
            }
        }
    }
}
