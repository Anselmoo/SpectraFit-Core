//! `fit_batch` names a dataset with an unsupported `schema_version` by its
//! index in the batch, and refuses an unsupported graph or options version for
//! every item.

use serde_json::json;
use spectrafit_solver::fit_batch;
use spectrafit_types::{FitGraphSpec, FitOptionsSpec, MeasurementSpec};

/// A one-node Gaussian graph at `version`.
fn graph(version: &str) -> FitGraphSpec {
    let par = json!({"value": 1.0, "min": null, "max": null, "vary": true});
    serde_json::from_value(json!({
        "schema_version": version,
        "nodes": [{"id": "g", "model_type": "gaussian", "parameters": {
            "amplitude": par, "center": par, "sigma": par}}]
    }))
    .expect("graph")
}

/// A unit Gaussian on 21 points at `version`.
fn data(version: Option<&str>) -> MeasurementSpec {
    let x: Vec<f64> = (0..21).map(|i| -3.0 + 0.3 * f64::from(i)).collect();
    let y = x.iter().map(|t| (-t * t / 2.0).exp()).collect();
    MeasurementSpec {
        schema_version: version.map(str::to_owned),
        x: vec![x],
        y,
        sigma: None,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

#[test]
fn a_dataset_version_error_names_its_batch_index() {
    let rows = fit_batch(
        &graph("0.1"),
        vec![data(None), data(Some("0.1")), data(Some("0.3"))],
        &FitOptionsSpec::default(),
    );
    assert_eq!(rows.len(), 3);
    assert!(rows[0].is_ok() && rows[1].is_ok());
    let err = rows[2].as_ref().unwrap_err();
    assert_eq!(err.kind(), "unsupported_schema_version", "{err}");
    assert!(err.to_string().contains("measurement 2"), "{err}");
}

#[test]
fn a_graph_or_options_version_error_applies_to_every_item() {
    let datasets = || vec![data(None), data(None), data(Some("0.3"))];
    let rows = fit_batch(&graph("0.3"), datasets(), &FitOptionsSpec::default());
    for row in &rows {
        let err = row.as_ref().unwrap_err();
        assert!(err.to_string().contains("of the graph"), "{err}");
    }
    let options = FitOptionsSpec {
        schema_version: Some("0.3".into()),
        ..FitOptionsSpec::default()
    };
    let rows = fit_batch(&graph("0.1"), datasets(), &options);
    assert_eq!(rows.len(), 3);
    for row in &rows {
        let err = row.as_ref().unwrap_err();
        assert!(err.to_string().contains("of the options"), "{err}");
    }
}
