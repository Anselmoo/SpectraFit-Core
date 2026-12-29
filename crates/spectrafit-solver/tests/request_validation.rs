//! Every fit entry point refuses a semantically wrong graph before any solver
//! runs, with the first problem of `spectrafit_graph::validate`.

use serde_json::json;
use spectrafit_solver::{fit, fit_batch, fit_multistart};
use spectrafit_types::{CoreError, FitGraphSpec, FitOptionsSpec, MeasurementSpec, ParameterSpec};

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
    "varpro",
];

/// Gaussians `a` at -1.5 and `b` at 1.5.
fn graph() -> FitGraphSpec {
    let free = |value: f64| json!({"value": value, "min": null, "max": null, "vary": true});
    let node = |id: &str, amplitude: f64, center: f64, sigma: f64| {
        json!({"id": id, "model_type": "gaussian", "parameters": {
            "amplitude": free(amplitude), "center": free(center), "sigma": free(sigma)}})
    };
    serde_json::from_value(json!({
        "schema_version": "0.1",
        "nodes": [node("a", 1.6, -1.3, 1.0), node("b", 0.8, 1.4, 1.0)],
        "expr_edges": []
    }))
    .expect("graph")
}

fn tied(ties: &[(&str, &str, &str)]) -> FitGraphSpec {
    let mut g = graph();
    g.expr_edges = ties
        .iter()
        .map(|(node, param, expression)| {
            serde_json::from_value(json!({
                "target_node": node, "target_param": param, "expression": expression
            }))
            .expect("tie")
        })
        .collect();
    g
}

fn with_sigma(change: impl Fn(&mut ParameterSpec)) -> FitGraphSpec {
    let mut g = graph();
    change(g.nodes[0].parameters.get_mut("sigma").expect("sigma"));
    g
}

/// Amplitudes 2 and 1, centres -1.5 and 1.5, common width 0.8.
fn data() -> MeasurementSpec {
    let x: Vec<f64> = (0..81).map(|i| -6.0 + 0.15 * f64::from(i)).collect();
    let peak = |t: f64, c: f64| (-0.5 * ((t - c) / 0.8).powi(2)).exp();
    let y: Vec<f64> = x
        .iter()
        .map(|&t| 2.0 * peak(t, -1.5) + peak(t, 1.5))
        .collect();
    serde_json::from_value(json!({"x": [x], "y": y})).expect("data")
}

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.into(),
        ..FitOptionsSpec::default()
    }
}

fn cases() -> Vec<(&'static str, &'static str, &'static str, FitGraphSpec)> {
    let mut bogus = graph();
    let extra = bogus.nodes[0].parameters["sigma"].clone();
    bogus.nodes[0].parameters.insert("bogus".into(), extra);
    vec![
        ("unknown_parameter", "a", "bogus", bogus),
        (
            "unknown_tie_reference",
            "a",
            "width",
            tied(&[("b", "sigma", "a.width")]),
        ),
        (
            "unknown_tie_target",
            "ghost",
            "sigma",
            tied(&[("ghost", "sigma", "a.sigma")]),
        ),
        (
            "unknown_tie_target",
            "b",
            "width",
            tied(&[("b", "width", "a.sigma")]),
        ),
        (
            "cycle",
            "a",
            "sigma",
            tied(&[("a", "sigma", "b.sigma"), ("b", "sigma", "a.sigma")]),
        ),
        (
            "invalid_scale",
            "a",
            "sigma",
            with_sigma(|p| p.scale = Some(0.0)),
        ),
        (
            "invalid_scale",
            "a",
            "sigma",
            with_sigma(|p| p.scale = Some(-1.0)),
        ),
        (
            "non_finite_value",
            "a",
            "sigma",
            with_sigma(|p| p.value = f64::NAN),
        ),
    ]
}

fn assert_refused(error: &CoreError, kind: &str, node: &str, param: &str) {
    assert_eq!(error.kind(), kind, "{error}");
    let CoreError::Spec {
        node: n, param: p, ..
    } = error
    else {
        panic!("not a specification error: {error}");
    };
    assert_eq!((n.as_deref(), p.as_deref()), (Some(node), Some(param)));
}

#[test]
fn every_solver_refuses_every_case() {
    for (kind, node, param, g) in cases() {
        for solver in SOLVERS {
            let error = fit(&g, vec![data()], &options(solver))
                .expect_err(&format!("{solver} fitted a graph with {kind}"));
            assert_refused(&error, kind, node, param);
        }
    }
}

#[test]
fn batch_and_multistart_refuse_every_case() {
    let starts = [vec![1.6, -1.3, 1.0, 0.8, 1.4, 1.0]];
    for (kind, node, param, g) in cases() {
        for row in fit_batch(&g, vec![data(), data()], &options("lm")) {
            assert_refused(&row.expect_err("a fitted row"), kind, node, param);
        }
        let error = fit_multistart(&g, &starts, vec![data()], &options("lm"))
            .expect_err("a fitted multistart");
        assert_refused(&error, kind, node, param);
    }
}

/// Nodes may refer to each other as long as no parameter depends on itself.
#[test]
fn mutual_ties_of_different_parameters_recover_the_truth() {
    let g = tied(&[
        ("a", "sigma", "b.sigma"),
        ("b", "amplitude", "0.5 * a.amplitude"),
    ]);
    for solver in ["lm", "trf", "auto", "irls"] {
        let r = fit(&g, vec![data()], &options(solver)).expect("a fit");
        assert!(r.success, "{solver}: {}", r.message);
        for (key, truth) in [
            ("a.amplitude", 2.0),
            ("a.center", -1.5),
            ("a.sigma", 0.8),
            ("b.amplitude", 1.0),
            ("b.center", 1.5),
            ("b.sigma", 0.8),
        ] {
            let value = r.parameters[key].value;
            assert!((value - truth).abs() < 1e-6, "{solver}: {key} = {value}");
        }
    }
}

/// A row of starts may make a value non-finite; only that row is refused.
#[test]
fn a_non_finite_start_fails_its_own_row() {
    let good = vec![1.6, -1.3, 1.0, 0.8, 1.4, 1.0];
    let mut bad = good.clone();
    bad[2] = f64::NAN;
    let outcome =
        fit_multistart(&graph(), &[bad, good], vec![data()], &options("lm")).expect("the call");
    assert_refused(
        outcome.rows[0].as_ref().expect_err("a NaN start"),
        "non_finite_value",
        "a",
        "sigma",
    );
    assert!(outcome.rows[1].as_ref().expect("a fit").success);
}

/// A start of 50 in `[0, 10]` is fitted from 10, the point it projects onto.
#[test]
fn a_start_outside_its_bounds_is_fitted_from_its_projection() {
    let started_at = |value: f64| {
        let mut g = graph();
        let p = g.nodes[1].parameters.get_mut("amplitude").expect("p");
        (p.value, p.min, p.max) = (value, 0.0, 10.0);
        fit(&g, vec![data()], &options("trf")).expect("a fit")
    };
    let (outside, projected) = (started_at(50.0), started_at(10.0));
    assert!(outside.success, "{}", outside.message);
    let amplitude = outside.parameters["b.amplitude"].value;
    assert!((0.0..=10.0).contains(&amplitude), "{amplitude}");
    assert_eq!(amplitude, projected.parameters["b.amplitude"].value);
    assert_eq!(outside.chi2, projected.chi2);
}
