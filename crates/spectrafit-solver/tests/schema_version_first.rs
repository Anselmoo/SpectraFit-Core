//! `fit` refuses an unsupported `schema_version` before it compiles the graph.
//!
//! The graph used here has a node id `a.b`, which compilation refuses as
//! `invalid_identifier`. With `schema_version = "0.1"` that is the error; with
//! `"0.3"` the error is `unsupported_schema_version`, so the version check runs
//! first and a payload from an unknown version never reaches the compiler.

use serde_json::json;
use spectrafit_solver::fit;
use spectrafit_types::{CoreError, FitGraphSpec, FitOptionsSpec, MeasurementSpec};

/// A one-node Gaussian graph with the invalid node id `a.b` at `version`.
fn graph(version: &str) -> FitGraphSpec {
    let par = json!({"value": 1.0, "min": null, "max": null, "vary": true});
    serde_json::from_value(json!({
        "schema_version": version,
        "expr_edges": [],
        "nodes": [{"id": "a.b", "model_type": "gaussian", "parameters": {
            "amplitude": par, "center": par, "sigma": par}}]
    }))
    .expect("graph")
}

/// A unit Gaussian on 21 points.
fn data() -> MeasurementSpec {
    let x: Vec<f64> = (0..21).map(|i| -3.0 + 0.3 * f64::from(i)).collect();
    let y = x.iter().map(|t| (-t * t / 2.0).exp()).collect();
    MeasurementSpec {
        schema_version: None,
        x: vec![x],
        y,
        sigma: None,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

/// The `kind` string of the error `fit` returns for `graph(version)`.
fn fit_error_kind(version: &str) -> String {
    let err: CoreError = fit(&graph(version), vec![data()], &FitOptionsSpec::default())
        .expect_err("the graph must be refused");
    assert!(matches!(err, CoreError::Spec { .. }), "{err:?}");
    err.kind().to_owned()
}

#[test]
fn supported_version_reaches_the_compiler() {
    assert_eq!(fit_error_kind("0.1"), "invalid_identifier");
}

#[test]
fn unsupported_version_is_refused_before_compilation() {
    assert_eq!(fit_error_kind("0.3"), "unsupported_schema_version");
}
