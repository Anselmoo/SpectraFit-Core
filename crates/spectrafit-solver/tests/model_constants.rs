//! A parameter that is a constant of its model may be neither free nor tied.
//!
//! `polynomial2` has one, `x0`: a shift of it is a change of `c0` and `c1`.
use std::collections::BTreeMap;

use spectrafit_solver::{fit, fit_multistart};
use spectrafit_types::{
    CoreError, ExprEdge, FitGraphSpec, FitOptionsSpec, MeasurementSpec, ModelNodeSpec,
    ModelTypeStr, ParameterSpec, SpecErrorKind,
};

fn parameter(value: f64, vary: bool) -> ParameterSpec {
    serde_json::from_value(serde_json::json!({
        "value": value, "min": null, "max": null, "vary": vary, "expr": null
    }))
    .expect("a parameter")
}

fn node(id: &str, model_type: ModelTypeStr, parameters: &[(&str, f64, bool)]) -> ModelNodeSpec {
    let parameters: BTreeMap<String, ParameterSpec> = parameters
        .iter()
        .map(|&(name, value, vary)| (name.to_string(), parameter(value, vary)))
        .collect();
    serde_json::from_value(serde_json::json!({
        "id": id, "model_type": model_type, "parameters": parameters
    }))
    .expect("a node")
}

/// `polynomial2` beside a constant, with a free or fixed `x0`.
fn graph(x0_varies: bool) -> FitGraphSpec {
    let background = [
        ("c0", 1.0, true),
        ("c1", 0.0, true),
        ("c2", 0.0, true),
        ("x0", 2.0, x0_varies),
    ];
    serde_json::from_value(serde_json::json!({
        "schema_version": spectrafit_types::SUPPORTED_SCHEMA_VERSIONS[0],
        "nodes": [
            node("k", ModelTypeStr::Constant, &[("c", 0.5, false)]),
            node("bg", ModelTypeStr::Polynomial2, &background),
        ],
        "expr_edges": []
    }))
    .expect("a graph")
}

fn data() -> MeasurementSpec {
    let x: Vec<f64> = (0..21).map(|i| 0.2 * f64::from(i)).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|x| 2.0 + 0.3 * (x - 2.0) + 0.1 * (x - 2.0).powi(2))
        .collect();
    serde_json::from_value(serde_json::json!({ "x": [x], "y": y })).expect("a measurement")
}

fn assert_refused(error: CoreError, reason: &str) {
    let CoreError::Spec {
        kind,
        node,
        param,
        message,
    } = error
    else {
        panic!("not a specification error: {error:?}");
    };
    assert_eq!(kind, SpecErrorKind::InvalidOption);
    assert_eq!(node.as_deref(), Some("bg"));
    assert_eq!(param.as_deref(), Some("x0"));
    assert!(message.ends_with(reason), "{message}");
}

#[test]
fn a_fixed_constant_is_accepted_and_kept() {
    let result = fit(&graph(false), vec![data()], &FitOptionsSpec::default()).expect("a fit");
    assert!(result.success, "{}", result.message);
    assert_eq!(result.parameters["bg.x0"].value, 2.0);
    assert!((result.parameters["bg.c2"].value - 0.1).abs() < 1e-9);
}

#[test]
fn a_free_constant_is_refused() {
    let free = "must not vary; set vary to false";
    let options = FitOptionsSpec::default();
    assert_refused(fit(&graph(true), vec![data()], &options).unwrap_err(), free);
    let error = fit_multistart(&graph(true), &[], vec![data()], &options).unwrap_err();
    assert_refused(error, free);
}

#[test]
fn a_tied_constant_is_refused() {
    let options = FitOptionsSpec::default();
    let mut by_edge = graph(false);
    by_edge.expr_edges.push(ExprEdge {
        target_node: "bg".into(),
        target_param: "x0".into(),
        expression: "k.c".into(),
    });
    assert_refused(
        fit(&by_edge, vec![data()], &options).unwrap_err(),
        "must not be tied",
    );

    let mut by_expr = graph(false);
    let x0 = by_expr.nodes[1].parameters.get_mut("x0").expect("x0");
    x0.expr = Some("k.c".into());
    assert_refused(
        fit(&by_expr, vec![data()], &options).unwrap_err(),
        "must not be tied",
    );
}

/// A tie of another node or another parameter is not a tie of the constant.
#[test]
fn other_ties_are_accepted() {
    let mut g = graph(false);
    g.expr_edges.push(ExprEdge {
        target_node: "bg".into(),
        target_param: "c0".into(),
        expression: "k.c".into(),
    });
    fit(&g, vec![data()], &FitOptionsSpec::default()).expect("a tied coefficient is fine");
}
