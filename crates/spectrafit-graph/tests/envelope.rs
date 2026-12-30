//! A refused envelope stops a request before its graph is compiled, and an accepted one changes
//! nothing about the payload.

use std::borrow::Cow;

use serde_json::{json, Value};
use spectrafit_graph::{CompiledGraph, CompiledGraphCache};
use spectrafit_types::{
    migrated_payload, open_payload, CoreError, FitGraphSpec, Migration, MigrationStep,
    SpecErrorKind, WireType,
};

const GRAPH: &str = r#"{"schema_version": "0.1", "nodes": [{"id": "c", "model_type": "constant",
    "parameters": {"c": {"value": 0.1, "min": null, "max": null, "vary": true}}}]}"#;

fn envelope(hash: &str) -> Value {
    json!({
        "magic": "sfwire",
        "wire_major": 1,
        "schema_hash": hash,
        "payload": serde_json::from_str::<Value>(GRAPH).expect("JSON"),
    })
}

fn with(key: &str, value: Value) -> String {
    let mut all = envelope(WireType::Graph.schema_hash());
    all[key] = value;
    all.to_string()
}

/// Open, decode and compile as an entry point does, and count the compilations.
fn request(json: &str, migrations: &[Migration]) -> (Result<(), CoreError>, usize) {
    let cache = CompiledGraphCache::new();
    let outcome = cache.scope(|| {
        let payload = migrated_payload(WireType::Graph, json, migrations)?;
        let graph: FitGraphSpec = serde_json::from_str(&payload)?;
        CompiledGraph::compile(&graph).map(|_| ())
    });
    (outcome, cache.compile_count())
}

fn refusal(json: &str, migrations: &[Migration]) -> (&'static str, String) {
    let (outcome, compiled) = request(json, migrations);
    let error = outcome.expect_err("the request is refused");
    assert_eq!(compiled, 0, "{error}");
    assert!(matches!(error, CoreError::Spec { .. }), "{error}");
    (error.kind(), error.to_string())
}

fn step(from: &'static str, to: &'static str, step: MigrationStep) -> Migration {
    Migration {
        wire_type: WireType::Graph,
        from,
        to,
        step,
    }
}

#[test]
fn a_bare_graph_and_a_right_envelope_are_compiled_once() {
    for json in [GRAPH, &envelope(WireType::Graph.schema_hash()).to_string()] {
        let (outcome, compiled) = request(json, &[]);
        assert!(outcome.is_ok(), "{outcome:?}");
        assert_eq!(compiled, 1);
    }
}

#[test]
fn a_wrong_envelope_is_refused_before_compilation() {
    let refused_table = [step(
        "old",
        "new",
        MigrationStep::Refused("the unit is unknown"),
    )];
    for (json, migrations, kind, words) in [
        (
            with("magic", json!("other")),
            &[][..],
            SpecErrorKind::InvalidEnvelope,
            "\"other\"",
        ),
        (
            with("wire_major", json!(99)),
            &[],
            SpecErrorKind::UnsupportedWireMajor,
            "99",
        ),
        (
            with("schema_hash", json!("f00")),
            &[],
            SpecErrorKind::UnknownSchemaHash,
            "'f00'",
        ),
        (
            with("schema_hash", json!("old")),
            &refused_table,
            SpecErrorKind::UnmigratableSchema,
            "the unit is unknown",
        ),
        (
            with("schema_hash", json!(WireType::Options.schema_hash())),
            &[],
            SpecErrorKind::UnmigratableSchema,
            "FitOptionsSpec",
        ),
    ] {
        let (got, message) = refusal(&json, migrations);
        assert_eq!(got, kind.as_str(), "{message}");
        assert!(message.contains(words), "{message}");
        assert!(message.starts_with("envelope of the graph: "), "{message}");
    }
}

#[test]
fn a_malformed_envelope_is_refused() {
    let mut lacking = envelope(WireType::Graph.schema_hash());
    lacking
        .as_object_mut()
        .expect("an object")
        .remove("payload");
    let mut no_major = envelope(WireType::Graph.schema_hash());
    no_major
        .as_object_mut()
        .expect("an object")
        .remove("wire_major");
    for json in [
        lacking.to_string(),
        no_major.to_string(),
        with("wire_major", json!("1")),
        with("schema_hash", json!(1)),
        with("magic", json!(1)),
        with("note", json!("a further field")),
    ] {
        assert_eq!(refusal(&json, &[]).0, "invalid_envelope", "{json}");
    }
    for major in [json!(1.5), json!(-1), json!(0)] {
        let json = with("wire_major", major);
        assert_eq!(refusal(&json, &[]).0, "unsupported_wire_major", "{json}");
    }
    let (kind, message) = refusal(&with("wire_major", json!(1.0)), &[]);
    assert_eq!(kind, "unsupported_wire_major");
    assert!(
        message.contains("wire_major is 1.0, supported is the integer 1"),
        "{message}"
    );
}

/// Another major version may have other fields, so the version is what is refused.
#[test]
fn another_major_version_is_refused_for_its_version() {
    let json = r#"{"magic": "sfwire", "wire_major": 2, "content": {}}"#;
    assert_eq!(refusal(json, &[]).0, "unsupported_wire_major");
}

#[test]
fn a_known_older_schema_is_brought_to_the_present_one() {
    let rename: fn(Value) -> Result<Value, String> = |mut graph| {
        let nodes = graph.get("knots").cloned().ok_or("it has no knots")?;
        let all = graph.as_object_mut().ok_or("no object")?;
        all.remove("knots");
        all.insert("nodes".into(), nodes);
        Ok(graph)
    };
    let present = WireType::Graph.schema_hash();
    let table = [
        step("second", present, MigrationStep::Rewrite(rename)),
        step("first", "second", MigrationStep::Unchanged),
    ];
    let mut old = envelope("first");
    let nodes = old["payload"]
        .as_object_mut()
        .expect("an object")
        .remove("nodes");
    old["payload"]["knots"] = nodes.expect("nodes");
    let old = old.to_string();
    let opened = migrated_payload(WireType::Graph, &old, &table).expect("a way");
    let want: Value = serde_json::from_str(GRAPH).expect("JSON");
    assert_eq!(serde_json::from_str::<Value>(&opened).expect("JSON"), want);
    assert_eq!(request(&old, &table).1, 1);

    // The step itself can refuse a payload.
    let (kind, message) = refusal(&with("schema_hash", json!("second")), &table);
    assert_eq!(kind, "unmigratable_schema");
    assert!(message.contains("it has no knots"), "{message}");
    // The table is per type.
    let e = migrated_payload(WireType::Options, &old, &table).unwrap_err();
    assert_eq!(e.kind(), "unknown_schema_hash");
}

/// A result stored by 0.2.0-alpha.1 opens as it is.
#[test]
fn a_result_of_the_first_alpha_opens_unchanged() {
    let payload = r#"{"warnings": [{"kind": "noise_ill_conditioned", "message": "m"}]}"#;
    let hash = "4fe58080b040d9dc380415cb6d44f6bb75de849a356f4cb5987b1753b59c549a";
    let stored = format!(
        r#"{{"magic": "sfwire", "wire_major": 1, "schema_hash": "{hash}", "payload": {payload}}}"#
    );
    assert_ne!(hash, WireType::Result.schema_hash());
    let opened = open_payload(WireType::Result, &stored).expect("a known schema");
    assert_eq!(opened, payload);
}

/// A list of steps that ends nowhere or turns in a circle is an error, not an endless loop.
#[test]
fn a_list_that_does_not_reach_the_present_schema_is_an_error() {
    let circle = [
        step("a", "b", MigrationStep::Unchanged),
        step("b", "a", MigrationStep::Unchanged),
    ];
    let open_end = [step("a", "b", MigrationStep::Unchanged)];
    for table in [&circle[..], &open_end] {
        assert_eq!(
            refusal(&with("schema_hash", json!("a")), table).0,
            "unmigratable_schema"
        );
    }
}

/// The payload is the text between its braces, so no digit of a number and no repeated key is lost.
#[test]
fn an_opened_payload_is_the_text_it_was() {
    let payload = "{\"y\": [0.1000000000000000055, 1E2], \"y\" : null}";
    let hash = WireType::Measurements.schema_hash();
    let json = format!(
        " {{\"payload\": {payload}, \"schema_hash\": \"{hash}\", \"wire_major\": 1, \"magic\": \"sfwire\"}}"
    );
    let opened = open_payload(WireType::Measurements, &json).expect("an envelope");
    assert_eq!(opened, payload);
}

/// What is not an envelope is handed on untouched, whatever it is.
#[test]
fn everything_else_passes_unread() {
    for json in [
        GRAPH,
        "",
        "{",
        "[1, 2]",
        r#"["magic", 1]"#,
        r#"[{"magic": "sfwire"}]"#,
        r#"{"label": "magic", "nested": {"magic": "sfwire"}}"#,
        r#"{"magic": "sfwire", "magic": "sfwire"}"#,
        r#"{"magic": "sfwire""#,
        r#"{"magic": null}"#,
    ] {
        let opened = open_payload(WireType::Graph, json).expect("handed on");
        assert!(
            matches!(opened, Cow::Borrowed(same) if same == json),
            "{json}"
        );
    }
}
