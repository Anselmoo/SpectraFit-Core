//! `fit_multistart`: one fit per start point in one call. Row `i` is
//! start `i`; each row equals the single `fit` with that start substituted, at
//! the bit level, at Rayon pool sizes 1, 2 and 8; a wrong-shaped `starts`
//! fails the whole call and names `starts`.

use std::collections::HashMap;

use spectrafit_solver::{fit, fit_multistart, multistart_free_keys, with_free_values};
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
};

fn param(value: f64, vary: bool) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary,
        expr: None,
        scale: None,
    }
}

fn graph() -> FitGraphSpec {
    let mut g = HashMap::new();
    g.insert("amplitude".to_string(), param(2.0, true));
    g.insert("center".to_string(), param(0.0, true));
    g.insert("sigma".to_string(), param(0.8, true));
    let mut c = HashMap::new();
    c.insert("c".to_string(), param(0.1, false));
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![
            ModelNodeSpec {
                shared: Default::default(),
                id: "g".to_string(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: g.into_iter().collect(),
                table: None,
            },
            ModelNodeSpec {
                shared: Default::default(),
                id: "k".to_string(),
                model_type: ModelTypeStr::Constant,
                dataset_index: None,
                parameters: c.into_iter().collect(),
                table: None,
            },
        ],
        expr_edges: vec![],
    }
}

fn dataset() -> MeasurementSpec {
    let x: Vec<f64> = (0..100).map(|i| -4.0 + 8.0 * i as f64 / 99.0).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            0.1 + 3.0 * (-(xi - 0.5).powi(2) / (2.0 * 0.6 * 0.6)).exp()
                + 0.01 * ((i * 41 % 19) as f64 / 19.0 - 0.5)
        })
        .collect();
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

fn starts(n: usize) -> Vec<Vec<f64>> {
    // free_keys order: g.amplitude, g.center, g.sigma (node id, then model order)
    (0..n)
        .map(|i| {
            let t = i as f64 / n.max(1) as f64;
            vec![1.0 + 3.0 * t, -2.0 + 4.0 * t, 0.3 + 1.2 * t]
        })
        .collect()
}

fn options() -> FitOptionsSpec {
    FitOptionsSpec {
        solver: "lm".to_string(),
        ..FitOptionsSpec::default()
    }
}

#[test]
fn free_keys_are_the_covariance_order() {
    let keys = multistart_free_keys(&graph()).expect("compile");
    assert_eq!(keys, vec!["g.amplitude", "g.center", "g.sigma"]);
    let single = fit(&graph(), vec![dataset()], &options()).expect("fit");
    assert_eq!(keys, single.covariance_param_order);
}

#[test]
fn rows_are_in_start_order_and_equal_single_fits() {
    let g = graph();
    let s = starts(32);
    let keys = multistart_free_keys(&g).expect("compile");
    let singles: Vec<String> = s
        .iter()
        .map(|start| {
            let r = fit(
                &with_free_values(&g, &keys, start),
                vec![dataset()],
                &options(),
            )
            .expect("single fit");
            serde_json::to_string(&r).expect("json")
        })
        .collect();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        let out = pool
            .install(|| fit_multistart(&g, &s, vec![dataset()], &options()))
            .expect("multistart");
        assert_eq!(out.free_keys, keys);
        assert_eq!(out.rows.len(), s.len());
        for (i, (row, single)) in out.rows.iter().zip(&singles).enumerate() {
            let row = row.as_ref().expect("row fit");
            assert_eq!(
                &serde_json::to_string(row).expect("json"),
                single,
                "row {i} at {threads} threads"
            );
        }
    }
}

/// Inside a `with_sequential` scope (the binding's `threads=1`) the starts run
/// one after another on the calling thread, with the same rows.
#[test]
fn rows_in_a_sequential_scope_equal_single_fits() {
    let g = graph();
    let s = starts(6);
    let keys = multistart_free_keys(&g).expect("compile");
    let out =
        spectrafit_graph::with_sequential(|| fit_multistart(&g, &s, vec![dataset()], &options()))
            .expect("multistart");
    for (i, (row, start)) in out.rows.iter().zip(&s).enumerate() {
        let single = fit(
            &with_free_values(&g, &keys, start),
            vec![dataset()],
            &options(),
        )
        .expect("single fit");
        assert_eq!(
            serde_json::to_string(row.as_ref().expect("row fit")).expect("json"),
            serde_json::to_string(&single).expect("json"),
            "row {i}"
        );
    }
}

#[test]
fn row_order_is_start_order_for_256_starts() {
    let g = graph();
    let s = starts(256);
    let out = fit_multistart(&g, &s, vec![dataset()], &options()).expect("multistart");
    assert_eq!(out.rows.len(), 256);
    // Each row starts where its start says: init_fit is the model at the start.
    let keys = out.free_keys.clone();
    for (i, row) in out.rows.iter().enumerate() {
        let row = row.as_ref().expect("row fit");
        let start_graph = with_free_values(&g, &keys, &s[i]);
        let at_start = fit(
            &start_graph,
            vec![dataset()],
            &FitOptionsSpec {
                max_iterations: 1,
                ..options()
            },
        )
        .expect("fit");
        assert_eq!(row.init_fit, at_start.init_fit, "row {i}");
    }
}

#[test]
fn wrong_start_width_fails_the_call_and_names_starts() {
    let mut s = starts(4);
    s[2].push(1.0);
    let err = fit_multistart(&graph(), &s, vec![dataset()], &options())
        .expect_err("a row with n_free + 1 values must be refused");
    let msg = err.to_string();
    assert!(msg.contains("starts row 2"), "{msg}");
    assert!(msg.contains("4 values") && msg.contains("3 free"), "{msg}");
}

#[test]
fn no_starts_gives_no_rows() {
    let out = fit_multistart(&graph(), &[], vec![dataset()], &options()).expect("multistart");
    assert!(out.rows.is_empty());
}

#[test]
fn with_free_values_sets_free_keys_only() {
    let g = graph();
    let keys = vec!["g.center".to_string(), "g.sigma".to_string()];
    let out = with_free_values(&g, &keys, &[1.25, 0.5]);
    let node = |id: &str| out.nodes.iter().find(|n| n.id == id).expect("node");
    assert_eq!(node("g").parameters["center"].value, 1.25);
    assert_eq!(node("g").parameters["sigma"].value, 0.5);
    assert_eq!(node("g").parameters["amplitude"].value, 2.0, "not listed");
    assert_eq!(node("k").parameters["c"].value, 0.1, "fixed untouched");
    assert!(
        node("g").parameters["center"].min.is_infinite(),
        "bounds kept"
    );
    // A key that names no parameter is skipped; a short value list stops early.
    let out = with_free_values(&g, &["x.y".to_string(), "g.center".to_string()], &[9.0]);
    assert_eq!(
        out.nodes[0].parameters["center"].value, 0.0,
        "no value for g.center"
    );
}
