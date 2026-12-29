//! Deterministic key order: the result's parameter and component maps
//! and the input node's parameter map are `BTreeMap`s, so iteration and
//! serialisation follow key order in every process and at any thread count.

use std::collections::BTreeMap;

use spectrafit_types::{FitResultSpec, ModelNodeSpec, ParameterResultSpec, ParameterSpec};

/// Compiles only when the argument is exactly a `&BTreeMap<K, V>`.
fn is_btreemap<K, V>(_: &BTreeMap<K, V>) {}

#[allow(dead_code)]
fn result_maps(r: &FitResultSpec, n: &ModelNodeSpec) {
    let p: &BTreeMap<String, ParameterResultSpec> = &r.parameters;
    let c: &BTreeMap<String, Vec<f64>> = &r.components;
    let q: &BTreeMap<String, ParameterSpec> = &n.parameters;
    is_btreemap(p);
    is_btreemap(c);
    is_btreemap(q);
}

#[test]
fn result_maps_are_btreemaps() {
    // The type-level check is `result_maps` above; this test also pins the
    // observable consequence: keys serialise sorted whatever the insert order.
    let json = r#"{"id":"n","model_type":"gaussian","parameters":{
        "sigma":{"value":1.0,"min":null,"max":null,"vary":true},
        "amplitude":{"value":2.0,"min":null,"max":null,"vary":true},
        "center":{"value":0.0,"min":null,"max":null,"vary":true}}}"#;
    let node: ModelNodeSpec = serde_json::from_str(json).expect("node");
    let keys: Vec<&str> = node.parameters.keys().map(String::as_str).collect();
    assert_eq!(keys, ["amplitude", "center", "sigma"]);
    let out = serde_json::to_string(&node).expect("json");
    let a = out.find("\"amplitude\"").expect("amplitude");
    let c = out.find("\"center\"").expect("center");
    let s = out.find("\"sigma\"").expect("sigma");
    assert!(a < c && c < s, "{out}");
}
