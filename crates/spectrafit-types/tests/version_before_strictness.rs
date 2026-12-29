//! `schema_version` is read before the strict parse.
//!
//! A payload written for another wire version may carry fields this version
//! does not know. The strict parse would report the first of them as an
//! unknown field; the peek reports the version instead. A version that cannot
//! be read (bad JSON, a non-string version, an array) leaves the error to the
//! strict parse, and an omitted optional version is accepted.

use spectrafit_types::{
    peek_measurement_schema_versions, peek_schema_version, CoreError, FitGraphSpec,
    MeasurementInput,
};

fn assert_unsupported(result: Result<(), CoreError>, what: &str) {
    let err = result.expect_err("unsupported version accepted");
    assert_eq!(err.kind(), "unsupported_schema_version", "{err}");
    assert!(err.to_string().contains(what), "{err}");
}

#[test]
fn strict_parse_alone_names_the_unknown_field() {
    let json = r#"{"schema_version":"0.3","nodes":[],"bogus":1}"#;
    let err = serde_json::from_str::<FitGraphSpec>(json).unwrap_err();
    assert!(err.to_string().contains("unknown field"), "{err}");
}

#[test]
fn unsupported_version_wins_over_unknown_fields() {
    let graph = r#"{"schema_version":"0.3","nodes":[],"bogus":1}"#;
    assert_unsupported(peek_schema_version("graph", graph), "the graph");
    let options = r#"{"bogus":1,"solver":"lm","schema_version":"0.3"}"#;
    assert_unsupported(peek_schema_version("options", options), "the options");
}

#[test]
fn supported_missing_or_unreadable_versions_pass_the_peek() {
    for json in [
        r#"{"schema_version":"0.1","nodes":[],"bogus":1}"#,
        r#"{"nodes":[]}"#,
        r#"{"schema_version":5}"#,
        r#"["0.3",[]]"#,
        r#"{"schema_version":"0.3""#,
        "not json",
    ] {
        peek_schema_version("graph", json).unwrap_or_else(|e| panic!("{json}: {e}"));
    }
}

#[test]
fn measurement_versions_are_peeked_in_both_forms_with_their_index() {
    let big: Vec<f64> = (0..10_000).map(f64::from).collect();
    let x: Vec<Vec<f64>> = big.iter().map(|v| vec![*v]).collect();
    let item = |version: &str| {
        serde_json::json!({"schema_version": version, "x": x, "y": big, "bogus": 1}).to_string()
    };
    assert_unsupported(
        peek_measurement_schema_versions(&item("0.3")),
        "measurement 0",
    );
    let list = format!("[{},{},{}]", item("0.1"), item("0.1"), item("0.3"));
    assert_unsupported(peek_measurement_schema_versions(&list), "measurement 2");
    let ok = format!("[{},{}]", item("0.1"), r#"{"x":[[0.0]],"y":[1.0]}"#);
    peek_measurement_schema_versions(&ok).unwrap();
    for json in ["[[\"0.3\"]]", "3", "[", r#"{"schema_version":null}"#] {
        peek_measurement_schema_versions(json).unwrap_or_else(|e| panic!("{json}: {e}"));
    }
    assert!(serde_json::from_str::<MeasurementInput>(&item("0.1")).is_err());
}
