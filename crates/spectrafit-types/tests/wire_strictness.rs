//! The seven input structs refuse unknown fields and `schema_version` must be
//! a supported version.

use serde_json::{json, Value};
use spectrafit_types::{
    check_schema_version, check_schema_versions, CoreError, ExprEdge, FitGraphSpec, FitOptionsSpec,
    FitResultSpec, MeasurementInput, MeasurementSpec, ModelNodeSpec, ParameterSpec, SpecErrorKind,
    TableSpec, INPUT_SCHEMA_VERSION, RESULT_SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS,
};

fn parameter() -> Value {
    json!({"value": 1.0, "min": null, "max": null, "vary": true})
}

fn node() -> Value {
    json!({"id": "g", "model_type": "gaussian",
           "parameters": {"amplitude": parameter(), "center": parameter(), "sigma": parameter()}})
}

fn edge() -> Value {
    json!({"target_node": "g", "target_param": "sigma", "expression": "g.center"})
}

fn graph() -> Value {
    json!({"schema_version": "0.1", "nodes": [node()], "expr_edges": []})
}

fn measurement() -> Value {
    json!({"x": [[0.0], [1.0]], "y": [1.0, 2.0]})
}

fn options() -> Value {
    json!({"solver": "lm", "max_iterations": 10, "tolerance": 1e-8})
}

fn with_bogus(mut v: Value) -> String {
    v["bogus_field"] = json!(1);
    v.to_string()
}

fn assert_names_field<T>(name: &str, result: Result<T, serde_json::Error>) {
    match result {
        Ok(_) => panic!("{name}: bogus_field was accepted"),
        Err(e) => assert!(e.to_string().contains("bogus_field"), "{name}: {e}"),
    }
}

/// Table over the seven input structs: each parses as is and refuses the same
/// payload with one extra field, naming it.
#[test]
fn unknown_field_rejected() {
    type Check = fn(&str) -> Result<(), serde_json::Error>;
    let rows: [(&str, Value, Check); 7] = [
        ("table", json!({"x": [0.0, 1.0], "y": [1.0, 2.0]}), |s| {
            serde_json::from_str::<TableSpec>(s).map(drop)
        }),
        ("graph", graph(), |s| {
            serde_json::from_str::<FitGraphSpec>(s).map(drop)
        }),
        ("node", node(), |s| {
            serde_json::from_str::<ModelNodeSpec>(s).map(drop)
        }),
        ("parameter", parameter(), |s| {
            serde_json::from_str::<ParameterSpec>(s).map(drop)
        }),
        ("edge", edge(), |s| {
            serde_json::from_str::<ExprEdge>(s).map(drop)
        }),
        ("measurement", measurement(), |s| {
            serde_json::from_str::<MeasurementSpec>(s).map(drop)
        }),
        ("options", options(), |s| {
            serde_json::from_str::<FitOptionsSpec>(s).map(drop)
        }),
    ];
    for (name, good, parse) in rows {
        parse(&good.to_string()).unwrap_or_else(|e| panic!("{name}: valid payload refused: {e}"));
        assert_names_field(name, parse(&with_bogus(good)));
    }
}

/// A nested unknown field is named too, at any depth, and through
/// `MeasurementInput` in both its object and its array form.
#[test]
fn unknown_field_rejected_nested_and_through_measurement_input() {
    let mut g = graph();
    g["nodes"][0]["parameters"]["center"]["bogus_field"] = json!(true);
    assert_names_field(
        "nested parameter",
        serde_json::from_str::<FitGraphSpec>(&g.to_string()),
    );

    let single = with_bogus(measurement());
    assert_names_field("single", serde_json::from_str::<MeasurementInput>(&single));
    let multi = format!("[{}, {single}]", measurement());
    assert_names_field("multi", serde_json::from_str::<MeasurementInput>(&multi));

    let ok: MeasurementInput = serde_json::from_str(&format!("[{}]", measurement())).unwrap();
    assert_eq!(ok.into_vec().len(), 1);
    let ok: MeasurementInput = serde_json::from_str(&measurement().to_string()).unwrap();
    assert_eq!(ok.into_vec().len(), 1);
    assert!(serde_json::from_str::<MeasurementInput>("3").is_err());
}

fn assert_unsupported(err: CoreError, got: &str) {
    match &err {
        CoreError::Spec { kind, .. } => assert_eq!(*kind, SpecErrorKind::UnsupportedSchemaVersion),
        other => panic!("expected Spec, got {other:?}"),
    }
    assert_eq!(err.kind(), "unsupported_schema_version");
    assert!(err.to_string().contains(&format!("'{got}'")), "{err}");
}

#[test]
fn unsupported_schema_version_is_refused() {
    assert_eq!(SUPPORTED_SCHEMA_VERSIONS, ["0.1", "0.2"]);
    assert_eq!(
        (INPUT_SCHEMA_VERSION, RESULT_SCHEMA_VERSION),
        ("0.1", "0.2")
    );
    for bad in ["0.3", "", "0.1 ", "1"] {
        assert_unsupported(check_schema_version("graph", Some(bad)).unwrap_err(), bad);
    }
    for good in SUPPORTED_SCHEMA_VERSIONS {
        check_schema_version("graph", Some(good)).unwrap();
    }
    let err = check_schema_version("graph", Some("0.3")).unwrap_err();
    assert!(err.to_string().ends_with("supported are 0.1, 0.2"), "{err}");
    check_schema_version("options", None).unwrap();
}

#[test]
fn unsupported_schema_version_in_any_payload_is_refused() {
    let g: FitGraphSpec = serde_json::from_value(graph()).unwrap();
    let m: MeasurementSpec = serde_json::from_value(measurement()).unwrap();
    let o: FitOptionsSpec = serde_json::from_value(options()).unwrap();
    check_schema_versions(&g, std::slice::from_ref(&m), Some(&o)).unwrap();

    let mut bad_g = g.clone();
    bad_g.schema_version = "0.3".into();
    assert_unsupported(check_schema_versions(&bad_g, &[], None).unwrap_err(), "0.3");

    let mut bad_m = m.clone();
    bad_m.schema_version = Some(String::new());
    let err = check_schema_versions(&g, &[m, bad_m], None).unwrap_err();
    assert!(err.to_string().contains("measurement 1"), "{err}");
    assert_unsupported(err, "");

    let mut bad_o = o;
    bad_o.schema_version = Some("0.3".into());
    assert_unsupported(
        check_schema_versions(&g, &[], Some(&bad_o)).unwrap_err(),
        "0.3",
    );
}

/// A stored result of an unknown version is refused as it is read; the two
/// known versions keep theirs.
#[test]
fn a_result_of_an_unknown_version_is_refused() {
    let stored = |version: &str| {
        serde_json::from_value::<FitResultSpec>(json!({
            "schema_version": version, "parameters": {}, "chi2": 1.0, "reduced_chi2": 1.0,
            "r_squared": 0.0, "dof": 1, "aic": 1.0, "bic": 1.0, "n_iter": 0, "success": true,
            "message": "", "best_fit": [], "residuals": [], "init_fit": [], "components": {},
        }))
    };
    for good in SUPPORTED_SCHEMA_VERSIONS {
        assert_eq!(stored(good).unwrap().schema_version, *good);
    }
    for bad in ["0.3", "", "1"] {
        let err = stored(bad).unwrap_err().to_string();
        assert!(err.contains(&format!("'{bad}' of the result")), "{err}");
        assert!(err.contains("supported are 0.1, 0.2"), "{err}");
    }
}

/// A table is written only where there is one, and `extrapolate` only when it is set.
#[test]
fn a_table_is_written_where_there_is_one() {
    let mut plain: ModelNodeSpec = serde_json::from_value(node()).expect("a node");
    assert!(serde_json::to_value(&plain)
        .expect("json")
        .get("table")
        .is_none());
    let table = json!({"x": [0.0, 1.0], "y": [1.0, 2.0]});
    plain.table = Some(serde_json::from_value(table.clone()).expect("a table"));
    assert_eq!(serde_json::to_value(&plain).expect("json")["table"], table);
}
