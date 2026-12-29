//! Graphs with operators, for the tests in `tests/operators.rs` and the unit tests of the
//! Jacobian check in `src/graph_jvp.rs`, which exists outside of them only with a feature.

use std::collections::{BTreeMap, HashMap};

use serde_json::{json, Value};
use spectrafit_types::FitGraphSpec;

pub(crate) type Values = HashMap<String, f64>;

pub(crate) fn parameter(value: f64) -> Value {
    json!({"value": value, "min": null, "max": null, "vary": true})
}

pub(crate) fn node(id: &str, model: &str, parameters: &[(&str, f64)]) -> Value {
    let all: BTreeMap<&str, Value> = parameters.iter().map(|&(n, v)| (n, parameter(v))).collect();
    json!({"id": id, "model_type": model, "parameters": all})
}

pub(crate) fn peak(id: &str, model: &str, amplitude: f64, center: f64, sigma: f64) -> Value {
    let all = [
        ("amplitude", amplitude),
        ("center", center),
        ("sigma", sigma),
    ];
    node(id, model, &all)
}

/// An operator with the entries of `options` and parameters.
pub(crate) fn operator(
    id: &str,
    kind: &str,
    inputs: &[&str],
    options: Value,
    parameters: &[(&str, f64)],
) -> Value {
    let all: BTreeMap<&str, Value> = parameters.iter().map(|&(n, v)| (n, parameter(v))).collect();
    let mut spec = json!({"id": id, "kind": kind, "inputs": inputs, "parameters": all});
    for (name, value) in options.as_object().expect("options") {
        spec[name] = value.clone();
    }
    spec
}

pub(crate) fn graph(nodes: Vec<Value>, operators: Vec<Value>) -> FitGraphSpec {
    let spec = json!({
        "schema_version": "0.2", "nodes": nodes, "expr_edges": [], "operators": operators,
    });
    serde_json::from_value(spec).expect("a graph")
}

/// The value of every parameter as the graph states it.
pub(crate) fn values(graph: &FitGraphSpec) -> Values {
    let sets = graph.parameter_sets();
    sets.flat_map(|(id, all)| all.iter().map(move |(n, p)| (format!("{id}.{n}"), p.value)))
        .collect()
}

/// `n` points from `from` on, `step` apart.
pub(crate) fn points(from: f64, step: f64, n: usize) -> Vec<f64> {
    (0..n).map(|i| from + i as f64 * step).collect()
}

/// Peaks that cover every kernel, both backgrounds, an operator on an operator, a tie and a shared
/// parameter.
pub(crate) fn graphs_with_operators() -> Vec<(&'static str, FitGraphSpec)> {
    let peaks = || {
        vec![
            peak("a", "gaussian", 2.0, 3.1, 0.6),
            peak("b", "lorentzian", 1.3, 5.2, 0.4),
            node("bg", "linear", &[("slope", 0.02), ("intercept", 0.3)]),
        ]
    };
    let broaden = |kernel: &str, parameters: &[(&str, f64)]| {
        operator(
            "res",
            "broaden",
            &["a", "b"],
            json!({"kernel": kernel}),
            parameters,
        )
    };
    let axis = |way: &str| json!({"energy_axis": way});
    let mut tied = graph(peaks(), vec![broaden("gaussian", &[("sigma", 0.35)])]);
    let expr =
        json!({"value": 1.0, "min": null, "max": null, "vary": false, "expr": "2 * res.sigma"});
    tied.nodes[0]
        .parameters
        .insert("sigma".into(), serde_json::from_value(expr).unwrap());
    let mut shared = graph(peaks(), vec![broaden("lorentzian", &[])]);
    let width = serde_json::from_value(parameter(0.3)).unwrap();
    shared.parameters.insert("width".into(), width);
    shared.operators[0]
        .shared
        .insert("gamma".into(), "width".into());
    shared.nodes[1].parameters.remove("sigma");
    shared.nodes[1]
        .shared
        .insert("sigma".into(), "width".into());
    vec![
        (
            "gaussian",
            graph(peaks(), vec![broaden("gaussian", &[("sigma", 0.35)])]),
        ),
        (
            "lorentzian",
            graph(peaks(), vec![broaden("lorentzian", &[("gamma", 0.25)])]),
        ),
        (
            "voigt",
            graph(
                peaks(),
                vec![broaden("voigt", &[("sigma", 0.3), ("gamma", 0.2)])],
            ),
        ),
        (
            "shirley",
            graph(
                peaks(),
                vec![operator(
                    "s",
                    "shirley",
                    &["a", "b"],
                    axis("binding"),
                    &[("k", 0.08)],
                )],
            ),
        ),
        (
            "tougaard",
            graph(
                peaks(),
                vec![operator(
                    "t",
                    "tougaard",
                    &["a", "b"],
                    axis("kinetic"),
                    &[("b", 3.0), ("c", 2.0)],
                )],
            ),
        ),
        (
            "nested",
            graph(
                peaks(),
                vec![
                    operator("s", "shirley", &["fine"], axis("kinetic"), &[("k", 0.05)]),
                    operator(
                        "fine",
                        "broaden",
                        &["a"],
                        json!({"kernel": "gaussian"}),
                        &[("sigma", 0.2)],
                    ),
                    operator(
                        "res",
                        "broaden",
                        &["fine", "s", "b"],
                        json!({"kernel": "voigt"}),
                        &[("sigma", 0.2), ("gamma", 0.1)],
                    ),
                ],
            ),
        ),
        ("tied", tied),
        ("shared", shared),
    ]
}

/// The values of [`values`] and those of the shared parameters under their own names.
pub(crate) fn at(graph: &FitGraphSpec) -> Values {
    let mut all = values(graph);
    all.extend(graph.parameters.iter().map(|(n, p)| (n.clone(), p.value)));
    all
}
