//! Crossed bounds are a typed error before any solver runs.
//!
//! A parameter whose `min` exceeds its `max`, or whose `min` or `max` is NaN,
//! is rejected by `fit`, `fit_batch` (per item) and `fit_multistart` (for the
//! whole call) as `CoreError::Spec` with kind `InvalidBounds`, naming the node
//! and the parameter, on every solver. Before, the request reached a solver's
//! clamp and panicked (`varpro` returned a result instead). Fixed and tied
//! parameters are checked too, and equal bounds are allowed, as in the Python
//! `Parameter` validator.

use serde_json::{json, Value};
use spectrafit_solver::{check_bounds, fit, fit_batch, fit_multistart};
use spectrafit_types::{CoreError, FitGraphSpec, FitOptionsSpec, MeasurementSpec, SpecErrorKind};

const SOLVERS: &[&str] = &[
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "global",
    "auto",
    "irls",
    "irls:cauchy",
    "varpro",
];

/// Gaussian (2, 0.5, 1) + 1 on 61 points with a fixed ripple.
fn data() -> MeasurementSpec {
    let x: Vec<f64> = (0..61).map(|i| -6.0 + 12.0 * f64::from(i) / 60.0).collect();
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

fn par(value: f64, min: Option<f64>, max: Option<f64>, vary: bool) -> Value {
    json!({"value": value, "vary": vary, "min": min, "max": max})
}

/// Gaussian `p` + constant `k`, with `center` replaced by `center`.
fn graph_with_center(center: Value) -> FitGraphSpec {
    serde_json::from_value(json!({
        "schema_version": "0.1",
        "expr_edges": [],
        "nodes": [
            {"id": "p", "model_type": "gaussian", "parameters": {
                "amplitude": par(1.6, None, None, true),
                "center": center,
                "sigma": par(1.3, None, None, true)}},
            {"id": "k", "model_type": "constant", "parameters": {"c": par(0.5, None, None, true)}}
        ]
    }))
    .expect("graph")
}

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.into(),
        max_iterations: 200,
        ..FitOptionsSpec::default()
    }
}

/// `(kind, node, param, message)` of a `CoreError::Spec`.
fn spec_parts(e: &CoreError) -> (SpecErrorKind, Option<&str>, Option<&str>, &str) {
    match e {
        CoreError::Spec {
            kind,
            node,
            param,
            message,
        } => (*kind, node.as_deref(), param.as_deref(), message.as_str()),
        other => panic!("not a spec error: {other}"),
    }
}

fn assert_invalid_bounds(e: &CoreError, node: &str, param: &str, message: &str) {
    let (kind, n, p, m) = spec_parts(e);
    assert_eq!(kind, SpecErrorKind::InvalidBounds, "{e}");
    assert_eq!(e.kind(), "invalid_bounds");
    assert_eq!((n, p), (Some(node), Some(param)), "{e}");
    assert_eq!(m, message);
}

const CROSSED: &str = "invalid bounds of 'p.center': min (2.0) must not exceed max (1.0)";

#[test]
fn crossed_bounds_are_rejected_on_every_solver_at_every_start() {
    for solver in SOLVERS {
        // Start inside neither, at the min and at the max.
        for start in [1.5, 2.0, 1.0, 0.0] {
            let g = graph_with_center(par(start, Some(2.0), Some(1.0), true));
            let err = fit(&g, vec![data()], &options(solver))
                .expect_err(&format!("{solver}, start {start}: crossed bounds fitted"));
            assert_invalid_bounds(&err, "p", "center", CROSSED);
        }
    }
}

#[test]
fn crossed_bounds_of_a_fixed_or_tied_parameter_are_rejected() {
    let fixed = graph_with_center(par(1.5, Some(2.0), Some(1.0), false));
    let mut tied = graph_with_center(par(1.5, Some(2.0), Some(1.0), true));
    tied.nodes[0]
        .parameters
        .get_mut("center")
        .expect("center")
        .expr = Some("0.5".into());
    for g in [fixed, tied] {
        for solver in SOLVERS {
            let err = fit(&g, vec![data()], &options(solver)).expect_err(solver);
            assert_invalid_bounds(&err, "p", "center", CROSSED);
        }
    }
}

#[test]
fn a_nan_bound_is_rejected() {
    let mut g = graph_with_center(par(0.5, None, None, true));
    g.nodes[1].parameters.get_mut("c").expect("c").max = f64::NAN;
    let err = fit(&g, vec![data()], &options("lm")).expect_err("NaN max fitted");
    assert_invalid_bounds(
        &err,
        "k",
        "c",
        "invalid bounds of 'k.c': min (-inf) and max (NaN) must be numbers",
    );
    let mut g = graph_with_center(par(0.5, None, None, true));
    g.nodes[0].parameters.get_mut("sigma").expect("sigma").min = f64::NAN;
    let err = check_bounds(&g).expect_err("NaN min passed");
    assert_invalid_bounds(
        &err,
        "p",
        "sigma",
        "invalid bounds of 'p.sigma': min (NaN) and max (inf) must be numbers",
    );
}

#[test]
fn the_first_crossed_parameter_in_graph_order_is_named() {
    // Node `p` comes first; within a node, parameters are in name order.
    let mut g = graph_with_center(par(1.5, Some(2.0), Some(1.0), true));
    let a = g.nodes[0].parameters.get_mut("amplitude").expect("a");
    (a.min, a.max) = (5.0, 4.0);
    let c = g.nodes[1].parameters.get_mut("c").expect("c");
    (c.min, c.max) = (3.0, -3.0);
    let err = check_bounds(&g).expect_err("crossed");
    assert_invalid_bounds(
        &err,
        "p",
        "amplitude",
        "invalid bounds of 'p.amplitude': min (5.0) must not exceed max (4.0)",
    );
}

#[test]
fn equal_and_ordered_bounds_pass_and_fit() {
    let equal = graph_with_center(par(0.5, Some(0.5), Some(0.5), true));
    let ordered = graph_with_center(par(0.4, Some(-1.0), Some(1.0), true));
    for g in [equal, ordered] {
        assert!(check_bounds(&g).is_ok());
        for solver in SOLVERS {
            let r =
                fit(&g, vec![data()], &options(solver)).unwrap_or_else(|e| panic!("{solver}: {e}"));
            assert!(r.chi2.is_finite(), "{solver}");
        }
    }
}

#[test]
fn a_batch_rejects_crossed_bounds_in_every_item() {
    let g = graph_with_center(par(1.5, Some(2.0), Some(1.0), true));
    let out = fit_batch(&g, vec![data(), data(), data()], &options("lm"));
    assert_eq!(out.len(), 3);
    for item in &out {
        let err = item.as_ref().expect_err("crossed bounds fitted");
        assert_invalid_bounds(err, "p", "center", CROSSED);
    }
}

#[test]
fn a_multistart_rejects_crossed_bounds_for_the_whole_call() {
    let g = graph_with_center(par(1.5, Some(2.0), Some(1.0), true));
    // `p.center` is free: four free parameters (k.c, p.amplitude, p.center, p.sigma).
    let starts = vec![vec![0.5, 1.6, 1.5, 1.3], vec![0.5, 1.6, 1.0, 1.3]];
    for solver in SOLVERS {
        let err = fit_multistart(&g, &starts, vec![data()], &options(solver))
            .err()
            .unwrap_or_else(|| panic!("{solver}: crossed bounds fitted"));
        assert_invalid_bounds(&err, "p", "center", CROSSED);
    }
}
