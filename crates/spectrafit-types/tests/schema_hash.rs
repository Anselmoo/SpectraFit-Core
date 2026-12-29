//! The committed wire schemas and their hashes are those of the Rust types.
//!
//! `SPECTRAFIT_UPDATE_SCHEMA=1 cargo test -p spectrafit-types --features schema --test schema_hash`
//! writes the files anew.

use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};
use spectrafit_types::json_schema::{hash_of, wire_schema};
use spectrafit_types::{schema_hashes, WireType};

fn folder() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("schema")
}

fn schema(wire_type: WireType) -> Value {
    wire_schema(wire_type).unwrap_or_else(|e| panic!("{}: {e}", wire_type.as_str()))
}

/// Compare the file with `text`, or write it when asked to.
fn check_file(name: &str, text: &str) {
    let path = folder().join(name);
    if std::env::var_os("SPECTRAFIT_UPDATE_SCHEMA").is_some() {
        std::fs::write(&path, text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        return;
    }
    let committed = std::fs::read_to_string(&path).unwrap_or_default();
    assert!(
        committed == text,
        "{name} is not that of the Rust types. If the change of the wire format is meant, write the \
         files anew with SPECTRAFIT_UPDATE_SCHEMA=1; the page docs/reference/wire-compatibility.md \
         says what else a released hash needs."
    );
}

fn pretty(value: &Value) -> String {
    serde_json::to_string_pretty(value).expect("a JSON value") + "\n"
}

#[test]
fn wire_schemas_match_committed() {
    for wire_type in WireType::ALL {
        check_file(
            &format!("{}.json", wire_type.as_str()),
            &pretty(&schema(wire_type)),
        );
    }
}

#[test]
fn wire_schema_hashes_match_committed() {
    let hashes: Map<String, Value> = WireType::ALL
        .iter()
        .map(|t| (t.as_str().to_owned(), json!(hash_of(&schema(*t)))))
        .collect();
    check_file("hashes.json", &pretty(&Value::Object(hashes)));
}

/// What the library carries is the file, and has one entry for each type.
#[test]
fn the_library_holds_one_hash_for_each_wire_type() {
    let names: Vec<&str> = schema_hashes().keys().map(String::as_str).collect();
    let mut want: Vec<&str> = WireType::ALL.iter().map(|t| t.as_str()).collect();
    want.sort_unstable();
    assert_eq!(names, want);
    for wire_type in WireType::ALL {
        assert_eq!(wire_type.schema_hash().len(), 64);
    }
}

/// Every object of a schema, with the place it stands at.
fn describe_everything(schema: &mut Value) {
    match schema {
        Value::Object(map) => {
            for (key, inner) in map.iter_mut() {
                match (key.as_str(), inner) {
                    ("properties" | "$defs", Value::Object(named)) => {
                        named.values_mut().for_each(describe_everything);
                    }
                    ("default" | "enum" | "required", _) => {}
                    (_, inner) => describe_everything(inner),
                }
            }
            map.insert("description".into(), json!("the text of a doc comment"));
        }
        Value::Array(items) => items.iter_mut().for_each(describe_everything),
        _ => {}
    }
}

/// The text of a doc comment is no part of the wire format. The schemas made here have none; one
/// that carries it as `description` has the same hash.
#[test]
fn doc_comment_leaves_schema_hashes_unchanged() {
    for wire_type in WireType::ALL {
        let mut documented = schema(wire_type);
        let plain = hash_of(&documented);
        describe_everything(&mut documented);
        assert!(documented.to_string().contains("the text of a doc comment"));
        assert_eq!(hash_of(&documented), plain, "{}", wire_type.as_str());
        assert_eq!(wire_type.schema_hash(), plain, "{}", wire_type.as_str());
    }
}
