//! Every entry point checks a request in the same order: `schema_version`,
//! then identifiers, then bounds, then the rest.
//!
//! The graphs here break two rules at once: the node id `a-b` is not an
//! identifier, or the version is `"0.3"`, and `amplitude` has crossed bounds.
//! Each entry point must report the earlier rule.

use std::collections::HashMap;

use serde_json::json;
use spectrafit_solver::{fit, fit_batch, fit_multistart};
use spectrafit_types::{CoreError, FitGraphSpec, FitOptionsSpec, MeasurementSpec};

/// A one-node Gaussian with node id `id` at `version`, `amplitude` bounded
/// by `min = 2 > max = 1`.
fn graph(version: &str, id: &str) -> FitGraphSpec {
    let par = json!({"value": 1.0, "min": null, "max": null, "vary": true});
    serde_json::from_value(json!({
        "schema_version": version,
        "nodes": [{"id": id, "model_type": "gaussian", "parameters": {
            "amplitude": {"value": 1.5, "min": 2.0, "max": 1.0, "vary": true},
            "center": par, "sigma": par}}]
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

fn kind(err: &CoreError) -> &'static str {
    err.kind()
}

#[test]
fn the_rules_hold_alone() {
    let err = fit(&graph("0.1", "g"), vec![data()], &FitOptionsSpec::default()).unwrap_err();
    assert_eq!(kind(&err), "invalid_bounds", "{err}");
}

#[test]
fn identifiers_come_before_bounds_in_fit() {
    let err = fit(
        &graph("0.1", "a-b"),
        vec![data()],
        &FitOptionsSpec::default(),
    )
    .unwrap_err();
    assert_eq!(kind(&err), "invalid_identifier", "{err}");
}

#[test]
fn identifiers_come_before_bounds_in_fit_multistart() {
    let starts = vec![vec![1.0, 0.0, 1.0]];
    let err = fit_multistart(
        &graph("0.1", "a-b"),
        &starts,
        vec![data()],
        &FitOptionsSpec::default(),
    )
    .unwrap_err();
    assert_eq!(kind(&err), "invalid_identifier", "{err}");
}

#[test]
fn versions_come_before_bounds_in_fit_multistart() {
    let starts = vec![vec![1.0, 0.0, 1.0]];
    let err = fit_multistart(
        &graph("0.3", "g"),
        &starts,
        vec![data()],
        &FitOptionsSpec::default(),
    )
    .unwrap_err();
    assert_eq!(kind(&err), "unsupported_schema_version", "{err}");
}

#[test]
fn identifiers_come_before_bounds_in_fit_batch() {
    let rows = fit_batch(
        &graph("0.1", "a-b"),
        vec![data(), data()],
        &FitOptionsSpec::default(),
    );
    assert_eq!(rows.len(), 2);
    for row in rows {
        assert_eq!(kind(&row.unwrap_err()), "invalid_identifier");
    }
}

#[test]
fn identifiers_come_first_in_evaluate() {
    let params: HashMap<String, f64> = HashMap::new();
    let x = [0.0, 1.0];
    let err = spectrafit_graph::evaluate(&graph("0.1", "a-b"), &params, &x).unwrap_err();
    assert_eq!(kind(&err), "invalid_identifier", "{err}");
    let err = spectrafit_graph::evaluate_components(&graph("0.1", "a-b"), &params, &x).unwrap_err();
    assert_eq!(kind(&err), "invalid_identifier", "{err}");
}

#[test]
fn check_identifiers_is_public_and_shared_with_compile() {
    let err = spectrafit_graph::check_identifiers(&graph("0.1", "a-b")).unwrap_err();
    assert_eq!(kind(&err), "invalid_identifier", "{err}");
    spectrafit_graph::check_identifiers(&graph("0.1", "g")).unwrap();
}
