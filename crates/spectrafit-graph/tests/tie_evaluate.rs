//! `evaluate` and `evaluate_components` apply the ties as `fit` does: a tied
//! parameter takes the value of its expression at the given values, whatever
//! value the caller passed for it, and a tie that cannot be evaluated there
//! is `CoreError::Spec` with kind `TieEvaluationFailed`, naming the target. A
//! value that is infinite or not a number counts as one that cannot be
//! evaluated, like a division by zero.

use std::collections::HashMap;

use serde_json::json;
use spectrafit_graph::{evaluate, evaluate_components};
use spectrafit_types::{CoreError, FitGraphSpec, SpecErrorKind};

/// Constants `a` and `b` with `b.c` tied to `expression`.
fn graph(expression: &str) -> FitGraphSpec {
    let c = |v: f64| json!({"c": {"value": v, "vary": true, "min": null, "max": null}});
    serde_json::from_value(json!({
        "schema_version": "0.1",
        "nodes": [
            {"id": "a", "model_type": "constant", "parameters": c(2.0)},
            {"id": "b", "model_type": "constant", "parameters": c(0.0)}
        ],
        "expr_edges": [{"target_node": "b", "target_param": "c", "expression": expression}]
    }))
    .expect("graph")
}

fn params(a: f64, b: f64) -> HashMap<String, f64> {
    [("a.c".to_string(), a), ("b.c".to_string(), b)].into()
}

#[test]
fn a_tied_parameter_takes_its_expression_value() {
    let g = graph("3 * a.c");
    assert_eq!(
        evaluate(&g, &params(2.0, 100.0), &[0.0]).expect("evaluates"),
        vec![8.0]
    );
    let components = evaluate_components(&g, &params(2.0, 100.0), &[0.0]).expect("evaluates");
    assert_eq!(components["b"], vec![6.0]);
    let without_target: HashMap<String, f64> = [("a.c".to_string(), 2.0)].into();
    assert_eq!(
        evaluate(&g, &without_target, &[0.0]).expect("evaluates"),
        vec![8.0]
    );
}

fn assert_tie_error(e: &CoreError, cause: &str) {
    match e {
        CoreError::Spec {
            kind,
            node,
            param,
            message,
        } => {
            assert_eq!(*kind, SpecErrorKind::TieEvaluationFailed, "{e}");
            assert_eq!((node.as_deref(), param.as_deref()), (Some("b"), Some("c")));
            assert!(
                message.contains("'b.c'") && message.contains(cause),
                "{message}"
            );
            assert!(message.ends_with("at the given values"), "{message}");
        }
        other => panic!("not a spec error: {other}"),
    }
}

#[test]
fn a_tie_that_cannot_be_evaluated_is_a_spec_error() {
    let g = graph("a.c / (a.c - a.c)");
    let e = evaluate(&g, &params(2.0, 1.0), &[0.0]).expect_err("evaluated");
    assert_tie_error(&e, "division by zero");
    let e = evaluate_components(&g, &params(2.0, 1.0), &[0.0]).expect_err("evaluated");
    assert_tie_error(&e, "division by zero");
    let e = evaluate(&graph("a.width"), &params(2.0, 1.0), &[0.0]).expect_err("evaluated");
    let CoreError::Spec { node, param, .. } = &e else {
        panic!("not a spec error: {e}");
    };
    assert_eq!(
        (node.as_deref(), param.as_deref()),
        (Some("a"), Some("width"))
    );
    assert_eq!(e.kind(), "unknown_tie_reference");
    assert!(e.to_string().contains("'a.width'"), "{e}");
}

/// `(expression, a.c, cause)`, where `None` as the cause is a tie that
/// evaluates. The largest float, a subnormal number and zero are finite;
/// an overflow inside the expression counts by the value it leads to.
#[test]
fn a_tie_value_that_is_not_finite_is_a_spec_error() {
    let infinite = Some("its value is infinite");
    let nan = Some("its value is not a number");
    let half_max = f64::MAX / 2.0;
    let cases = [
        ("2 * a.c", half_max, None),
        ("2 * a.c", half_max.next_up(), infinite),
        ("-2 * a.c", half_max, None),
        ("-2 * a.c", half_max.next_up(), infinite),
        ("1e308 * 1e308", 1.0, infinite),
        ("a.c / 1e-320", 1.0, infinite),
        ("1e308 * 1e308 - 1e308 * 1e308", 1.0, nan),
        ("1e308 * 1e308 * 0 + 1", 1.0, nan),
        ("1 / (1e308 * 1e308)", 1.0, None),
        ("a.c * 1e-320", 1.0, None),
        ("a.c * 0", 1.0, None),
        ("a.c", f64::INFINITY, infinite),
        ("a.c", f64::NAN, nan),
    ];
    for (expression, a, cause) in cases {
        let (g, p) = (graph(expression), params(a, 1.0));
        let total = evaluate(&g, &p, &[0.0]);
        let parts = evaluate_components(&g, &p, &[0.0]);
        match cause {
            None => {
                assert!(total.is_ok(), "{expression} at {a:e}: {total:?}");
                let b = parts.expect("evaluates")["b"][0];
                assert!(b.is_finite(), "{expression} at {a:e}: {b}");
            }
            Some(cause) => {
                assert_tie_error(&total.expect_err(expression), cause);
                assert_tie_error(&parts.expect_err(expression), cause);
            }
        }
    }
}
