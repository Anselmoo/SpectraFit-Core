//! Every input struct is read from a JSON object only, never from an array.
//!
//! serde's derived `Deserialize` for a struct also accepts a sequence and fills
//! the fields by position; such a payload carries no field names, so
//! `deny_unknown_fields` cannot apply to it. The seven input structs refuse it,
//! at the top level and nested, through `from_str` and through `from_value`.
//! `MeasurementInput` keeps its array form, a list of measurements, whose
//! elements must be objects.

use serde::de::DeserializeOwned;
use serde_json::{json, Value};
use spectrafit_types::{
    ExprEdge, FitGraphSpec, FitOptionsSpec, MeasurementInput, MeasurementSpec, ModelNodeSpec,
    ParameterSpec, TableSpec,
};

/// Parse `payload` as `T` both from text and from a `Value`; both must fail
/// because an array was given where an object is required.
fn assert_refused<T: DeserializeOwned>(name: &str, payload: &Value) {
    let errors = [
        serde_json::from_str::<T>(&payload.to_string()).err(),
        serde_json::from_value::<T>(payload.clone()).err(),
    ];
    for (how, err) in ["from_str", "from_value"].iter().zip(errors) {
        let err = err.unwrap_or_else(|| panic!("{name}: array accepted by {how}: {payload}"));
        assert!(
            err.to_string().contains("invalid type: sequence"),
            "{name}: {how} refused the array for another reason: {err}"
        );
    }
}

/// Parse `payload` as `T` both from text and from a `Value`; both must succeed.
fn assert_accepted<T: DeserializeOwned>(name: &str, payload: &Value) {
    serde_json::from_str::<T>(&payload.to_string())
        .unwrap_or_else(|e| panic!("{name}: object refused by from_str: {e}"));
    serde_json::from_value::<T>(payload.clone())
        .unwrap_or_else(|e| panic!("{name}: object refused by from_value: {e}"));
}

fn parameter() -> Value {
    json!({"value": 1.0, "min": null, "max": null, "vary": true})
}

fn node(parameter: Value) -> Value {
    json!({"id": "g", "model_type": "gaussian",
           "parameters": {"amplitude": parameter, "center": parameter, "sigma": parameter}})
}

#[test]
fn top_level_arrays_are_refused() {
    assert_refused::<FitGraphSpec>("graph", &json!(["0.1", []]));
    assert_refused::<FitGraphSpec>("graph", &json!(["0.1", [], []]));
    assert_refused::<ModelNodeSpec>("node", &json!(["g", "gaussian", {}]));
    assert_refused::<TableSpec>("table", &json!([[0.0, 1.0], [1.0, 2.0]]));
    assert_refused::<ParameterSpec>("parameter", &json!([1.0, null, null, true]));
    assert_refused::<ExprEdge>("edge", &json!(["g", "sigma", "g.center"]));
    assert_refused::<MeasurementSpec>("measurement", &json!([null, [[0.0]], [1.0]]));
    assert_refused::<FitOptionsSpec>("options", &json!([null, "lm", 10, 1e-8]));
    let err = serde_json::from_str::<FitGraphSpec>(r#"["0.1", []]"#).unwrap_err();
    assert!(
        err.to_string().contains("expected struct FitGraphSpec"),
        "{err}"
    );
}

#[test]
fn nested_arrays_are_refused() {
    let positional_node = json!(["g", "gaussian", {}]);
    assert_refused::<FitGraphSpec>(
        "node in graph",
        &json!({"schema_version": "0.1", "nodes": [positional_node]}),
    );
    assert_refused::<FitGraphSpec>(
        "parameter in node",
        &json!({"schema_version": "0.1", "nodes": [node(json!([1.0, null, null, true]))]}),
    );
    assert_refused::<FitGraphSpec>(
        "edge in graph",
        &json!({"schema_version": "0.1", "nodes": [node(parameter())],
                "expr_edges": [["g", "sigma", "g.center"]]}),
    );
    assert_refused::<MeasurementInput>("measurement in a list", &json!([[null, [[0.0]], [1.0]]]));
}

#[test]
fn objects_are_still_accepted() {
    let graph = json!({"schema_version": "0.1", "nodes": [node(parameter())],
                       "expr_edges": [{"target_node": "g", "target_param": "sigma",
                                       "expression": "g.center"}]});
    assert_accepted::<FitGraphSpec>("graph", &graph);
    let measurement = json!({"x": [[0.0]], "y": [1.0]});
    assert_accepted::<MeasurementSpec>("measurement", &measurement);
    assert_accepted::<MeasurementInput>("single", &measurement);
    assert_accepted::<MeasurementInput>("list", &json!([measurement, measurement]));
    assert_accepted::<FitOptionsSpec>(
        "options",
        &json!({"solver": "lm", "max_iterations": 10, "tolerance": 1e-8}),
    );
}
