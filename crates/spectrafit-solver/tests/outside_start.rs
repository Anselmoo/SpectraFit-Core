//! A start outside the box is projected onto it before the first evaluation.
//!
//! Every solver on the shared pre-solve (`lm`, `trf`, `geodesic`, `auto` when
//! it does not route to VarPro, `lm-legacy`, `dogleg`, `newton-cg`, `irls`)
//! must give, from a start outside `[min, max]`, the result it gives from the
//! projection of that start (the start clamped to the violated bound), except
//! for `init_fit`, which is the model at the start as given. Before, the
//! solver's parameter vector kept the raw start while the model was seeded with
//! the clamped one; the first rejected trial restored the raw start through the
//! reflection of `set_params` (0 below `min = 1.2` became 2.4), and `lm`, `trf`
//! and `geodesic` stopped after 0 iterations with `no_improvement_possible`.
//! The faer LM family must, in addition, converge from these starts.

use serde_json::{json, Value};
use spectrafit_solver::{fit, fit_multistart, multistart_free_keys};
use spectrafit_types::{FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec};

/// Gaussian (2, 0.5, 1) + 1 on 241 points with a fixed ±0.01 ripple, so no fit
/// is exact.
fn data() -> MeasurementSpec {
    let x: Vec<f64> = (0..241)
        .map(|i| -8.0 + 16.0 * f64::from(i) / 240.0)
        .collect();
    let y = x
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            2.0 * (-(t - 0.5) * (t - 0.5) / 2.0).exp() + 1.0 + 0.01 * (1.7 * i as f64).sin()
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

fn par(value: f64, min: Option<f64>, max: Option<f64>) -> Value {
    json!({"value": value, "vary": true, "min": min, "max": max})
}

/// Gaussian `p` + constant `k`. `(key, value, min, max)` overrides one
/// parameter of the default start (1.6, 0.2, 1.3; c = 0).
fn graph(key: &str, value: f64, min: Option<f64>, max: Option<f64>) -> FitGraphSpec {
    let pick = |k: &str, default: f64| {
        if k == key {
            par(value, min, max)
        } else {
            par(default, None, None)
        }
    };
    serde_json::from_value(json!({
        "schema_version": "0.1",
        "expr_edges": [],
        "nodes": [
            {"id": "p", "model_type": "gaussian", "parameters": {
                "amplitude": pick("p.amplitude", 1.6),
                "center": pick("p.center", 0.2),
                "sigma": pick("p.sigma", 1.3)}},
            {"id": "k", "model_type": "constant", "parameters": {"c": pick("k.c", 0.0)}}
        ]
    }))
    .expect("graph")
}

/// `(key, start outside, min, max)`; the projection is the violated bound.
const CASES: &[(&str, f64, Option<f64>, Option<f64>)] = &[
    ("k.c", 0.0, Some(1.2), None),
    ("k.c", 0.5, Some(1.2), Some(5.0)),
    ("k.c", 3.0, None, Some(0.8)),
    ("p.amplitude", 0.5, Some(2.5), None),
    ("p.amplitude", 3.0, None, Some(1.5)),
];

const SOLVERS: &[&str] = &[
    "lm",
    "trf",
    "geodesic",
    "auto",
    "lm-legacy",
    "dogleg",
    "newton-cg",
    "irls",
];

/// The solvers that must also converge from these starts.
const CONVERGING: &[&str] = &["lm", "trf", "geodesic", "auto"];

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.into(),
        max_iterations: 300,
        tolerance: 1e-12,
        ..FitOptionsSpec::default()
    }
}

/// The result as JSON without `init_fit`.
fn without_init_fit(r: &FitResultSpec) -> Value {
    let mut v = serde_json::to_value(r).expect("json");
    v.as_object_mut().expect("object").remove("init_fit");
    v
}

fn projection(start: f64, min: Option<f64>, max: Option<f64>) -> f64 {
    start.clamp(
        min.unwrap_or(f64::NEG_INFINITY),
        max.unwrap_or(f64::INFINITY),
    )
}

#[test]
fn a_start_outside_the_box_fits_as_its_projection() {
    for &(key, start, min, max) in CASES {
        let inside = projection(start, min, max);
        assert!(inside != start, "{key}: the case must start outside");
        for &solver in SOLVERS {
            let label = format!("{solver} {key} = {start} in [{min:?}, {max:?}]");
            let out = fit(&graph(key, start, min, max), vec![data()], &options(solver))
                .unwrap_or_else(|e| panic!("{label}: {e}"));
            let proj = fit(
                &graph(key, inside, min, max),
                vec![data()],
                &options(solver),
            )
            .unwrap_or_else(|e| panic!("{label} (projection): {e}"));
            assert_eq!(
                without_init_fit(&out),
                without_init_fit(&proj),
                "{label}: differs from the fit started at {inside}"
            );
            if CONVERGING.contains(&solver) {
                assert!(out.success, "{label}: {}", out.message);
                assert!(out.n_iter > 0, "{label}: no iteration");
            }
        }
    }
}

#[test]
fn a_multistart_row_outside_the_box_fits_as_its_projection() {
    let g = graph("k.c", 2.0, Some(1.2), None);
    let keys = multistart_free_keys(&g).expect("keys");
    let row = |c: f64| -> Vec<f64> {
        keys.iter()
            .map(|k| match k.as_str() {
                "k.c" => c,
                "p.amplitude" => 1.6,
                "p.center" => 0.2,
                _ => 1.3,
            })
            .collect()
    };
    for &solver in CONVERGING {
        let out = fit_multistart(&g, &[row(0.0), row(1.2)], vec![data()], &options(solver))
            .expect("multistart");
        let a = out.rows[0].as_ref().expect("row 0");
        let b = out.rows[1].as_ref().expect("row 1");
        assert_eq!(without_init_fit(a), without_init_fit(b), "{solver}");
        assert!(a.success, "{solver}: {}", a.message);
    }
}
