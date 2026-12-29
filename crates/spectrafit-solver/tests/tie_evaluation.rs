//! A tie whose expression cannot be evaluated is reported, never ignored.
//!
//! At the initial values, before any solver runs, every tie is evaluated in
//! dependency order: a failure is `CoreError::Spec` with kind
//! `TieEvaluationFailed`, naming the target node and parameter, with the
//! target key and the cause in the message. A value that is infinite or not a
//! number is a failure like a division by zero. During the iterations, a trial
//! point at which a tie fails ends the fit with `success == false`, the
//! target in the message and `termination == numerical_error`, and the
//! reported tied value is the tie evaluated at the reported sources, never a
//! value left over from an earlier point.

use serde_json::{json, Value};
use spectrafit_solver::{fit, fit_batch, fit_multistart};
use spectrafit_types::{
    CoreError, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, SpecErrorKind,
    TerminationKind,
};

/// Every solver the public `fit` accepts that evaluates ties.
const TIED_SOLVERS: &[&str] = &[
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "global",
    "auto",
    "irls",
];

fn par(value: f64, min: Option<f64>, vary: bool) -> Value {
    json!({"value": value, "vary": vary, "min": min, "max": null})
}

fn gaussian(id: &str, amplitude: f64, center: f64, sigma: f64) -> Value {
    json!({"id": id, "model_type": "gaussian", "parameters": {
        "amplitude": par(amplitude, None, true),
        "center": par(center, None, true),
        "sigma": par(sigma, Some(0.05), true)}})
}

/// Peaks `a` and `b` with `b.sigma` tied by an `expr_edges` entry.
fn edge_graph(expression: &str) -> FitGraphSpec {
    serde_json::from_value(json!({
        "schema_version": "0.1",
        "nodes": [gaussian("a", 2.0, -1.5, 0.8), gaussian("b", 2.0, 1.5, 0.8)],
        "expr_edges": [{"target_node": "b", "target_param": "sigma", "expression": expression}]
    }))
    .expect("graph")
}

/// The same graph with the tie written as `Parameter.expr` on `b.sigma`.
fn param_expr_graph(expression: &str) -> FitGraphSpec {
    let mut g = edge_graph(expression);
    g.expr_edges.clear();
    g.nodes[1].parameters.get_mut("sigma").expect("sigma").expr = Some(expression.into());
    g
}

/// Two unit peaks at ±1.5 (σ 0.8) on 81 points, offset by `baseline`.
fn data(baseline: f64) -> MeasurementSpec {
    let x: Vec<f64> = (0..81).map(|i| -6.0 + 12.0 * f64::from(i) / 80.0).collect();
    let peak = |t: f64, c: f64| 2.0 * (-0.5 * ((t - c) / 0.8).powi(2)).exp();
    let y = x
        .iter()
        .enumerate()
        .map(|(i, &t)| peak(t, -1.5) + peak(t, 1.5) + baseline + 0.01 * (1.7 * i as f64).sin())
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

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.into(),
        max_iterations: 200,
        ..FitOptionsSpec::default()
    }
}

/// Assert `e` is the initial-value tie error of `b.sigma`, with `cause` in
/// the message.
fn assert_tie_spec_error(e: &CoreError, cause: &str) {
    match e {
        CoreError::Spec {
            kind,
            node,
            param,
            message,
        } => {
            assert_eq!(*kind, SpecErrorKind::TieEvaluationFailed, "{e}");
            assert_eq!(e.kind(), "tie_evaluation_failed");
            assert_eq!(
                (node.as_deref(), param.as_deref()),
                (Some("b"), Some("sigma"))
            );
            assert!(message.contains("'b.sigma'"), "target missing: {message}");
            assert!(message.contains(cause), "cause missing: {message}");
        }
        other => panic!("not a spec error: {other}"),
    }
}

const DIVISION: &str = "a.sigma / (a.center - a.center)";

#[test]
fn a_tie_dividing_by_zero_at_the_start_is_a_spec_error_on_every_solver() {
    for g in [edge_graph(DIVISION), param_expr_graph(DIVISION)] {
        for solver in TIED_SOLVERS.iter().chain(&["varpro"]) {
            let err = fit(&g, vec![data(0.0)], &options(solver))
                .expect_err(&format!("{solver}: an unevaluable tie fitted"));
            assert_tie_spec_error(&err, "division by zero");
        }
    }
}

/// Expressions without a finite value at the start, and the cause reported.
const NON_FINITE: [(&str, &str); 4] = [
    ("1e308 * 1e308", "its value is infinite"),
    ("a.sigma / 1e-320", "its value is infinite"),
    ("1e308 * 1e308 - 1e308 * 1e308", "its value is not a number"),
    ("1e308 * 1e308 * 0 + 1", "its value is not a number"),
];

#[test]
fn a_tie_without_a_finite_value_at_the_start_is_a_spec_error_everywhere() {
    for (expression, cause) in NON_FINITE {
        for g in [edge_graph(expression), param_expr_graph(expression)] {
            for solver in TIED_SOLVERS.iter().chain(&["varpro"]) {
                let err = fit(&g, vec![data(0.0)], &options(solver))
                    .expect_err(&format!("{solver}: {expression} fitted"));
                assert_tie_spec_error(&err, cause);
                assert!(err.to_string().ends_with("at the initial values"), "{err}");
            }
        }
        let g = edge_graph(expression);
        for item in fit_batch(&g, vec![data(0.0), data(0.5)], &options("lm")) {
            assert_tie_spec_error(&item.expect_err("batch item fitted"), cause);
        }
        let starts = vec![vec![2.0, -1.5, 0.8, 2.0, 1.5]];
        let outcome = fit_multistart(&g, &starts, vec![data(0.0)], &options("lm")).expect("call");
        for row in outcome.rows {
            assert_tie_spec_error(&row.expect_err("multistart row fitted"), cause);
        }
    }
}

/// Zero and a subnormal number are finite, so a tie with such a value is
/// fitted: here the height of `b`.
#[test]
fn a_tie_of_zero_or_a_subnormal_value_is_fitted() {
    for (expression, factor) in [("a.amplitude * 0", 0.0), ("a.amplitude * 1e-320", 1e-320)] {
        let mut g = edge_graph(expression);
        g.expr_edges[0].target_param = "amplitude".into();
        let r = fit(&g, vec![data(0.0)], &options("lm")).expect(expression);
        let (a, b) = (&r.parameters["a.amplitude"], &r.parameters["b.amplitude"]);
        assert_eq!(b.value, a.value * factor, "{expression}");
    }
}

#[test]
fn a_tie_on_an_unknown_parameter_is_a_spec_error_naming_the_key() {
    let err = fit(
        &edge_graph("a.width * 1.0"),
        vec![data(0.0)],
        &options("lm"),
    )
    .expect_err("a tie on a missing key fitted");
    let CoreError::Spec { node, param, .. } = &err else {
        panic!("not a spec error: {err}");
    };
    assert_eq!(
        (node.as_deref(), param.as_deref()),
        (Some("a"), Some("width"))
    );
    assert_eq!(err.kind(), "unknown_tie_reference");
    assert!(err.to_string().contains("'a.width'"), "{err}");
}

/// `a.sigma` starts at 0, below its minimum 0.05; the solver starts at the
/// projected 0.05, where `b.sigma = 0.1 / a.sigma` evaluates.
#[test]
fn the_start_is_checked_where_the_solver_starts_inside_the_bounds() {
    let mut g = edge_graph("0.1 / a.sigma");
    g.nodes[0].parameters.get_mut("sigma").expect("sigma").value = 0.0;
    let r = fit(&g, vec![data(0.0)], &options("lm")).expect("projected start fits");
    assert!(r.parameters["b.sigma"].value.is_finite());
}

#[test]
fn batch_items_and_multistart_rows_report_the_start_error() {
    let g = edge_graph(DIVISION);
    for item in fit_batch(&g, vec![data(0.0), data(0.5)], &options("lm")) {
        assert_tie_spec_error(&item.expect_err("batch item fitted"), "division by zero");
    }
    let starts = vec![vec![2.0, -1.5, 0.8, 2.0, 1.5]];
    let outcome = fit_multistart(&g, &starts, vec![data(0.0)], &options("lm")).expect("call");
    for row in outcome.rows {
        assert_tie_spec_error(&row.expect_err("multistart row fitted"), "division by zero");
    }
}

/// Peaks `a` (centre in `[-1.5, ∞)`, start 0, width `width0`) and `b` with
/// the tie `b.sigma = a.sigma * (a.center + 1.5) / (a.center + 1.5)`, which
/// fails only at the bound. The data put `a` at -1.4 with width 0.8, so the
/// first steps of the projecting solvers overshoot onto the bound, where the
/// tie fails, before the fit settles inside.
fn crossing_fit(width0: f64) -> (FitGraphSpec, MeasurementSpec) {
    tie_at_bound_fit(0.0, -1.4, width0)
}

/// Peaks `a` (centre in `[-1.5, ∞)`, start `center0`, width `width0`) and
/// `b`, with the tie of [`crossing_fit`] that fails only at the bound
/// `a.center = -1.5`, on data with `a` at `peak` (width 0.8) and `b` at 1.5.
fn tie_at_bound_fit(center0: f64, peak: f64, width0: f64) -> (FitGraphSpec, MeasurementSpec) {
    let mut g: FitGraphSpec = serde_json::from_value(json!({
        "schema_version": "0.1",
        "nodes": [gaussian("a", 2.0, center0, 0.8), gaussian("b", 2.0, 1.5, 0.8)],
        "expr_edges": [{"target_node": "b", "target_param": "sigma",
            "expression": "a.sigma * (a.center - -1.5) / (a.center - -1.5)"}]
    }))
    .expect("graph");
    g.nodes[0].parameters.get_mut("center").expect("center").min = -1.5;
    g.nodes[0].parameters.get_mut("sigma").expect("sigma").value = width0;
    let mut d = data(0.0);
    let gauss = |t: f64, c: f64| 2.0 * (-0.5 * ((t - c) / 0.8).powi(2)).exp();
    d.y = d.x[0]
        .iter()
        .map(|&t| gauss(t, peak) + gauss(t, 1.5))
        .collect();
    (g, d)
}

/// The divisor of [`no_escape_fit`]'s tie: 1 where `k.c` is an integer and 0
/// everywhere else. `k.c - ((k.c + 2^52) - 2^52)` is the distance of `k.c`
/// to the nearest integer, and any non-zero distance times `1e308 · 1e308`
/// overflows, so `1 / (that + 1)` is 0 off the integers.
const INTEGER_INDICATOR: &str =
    "1 / ((k.c - ((k.c + 4503599627370496) - 4503599627370496)) * 1e308 * 1e308 + 1)";

/// Peaks `a`, `b` and a constant `k` (`c` start 1) with the tie
/// `b.sigma = a.sigma / indicator(k.c)`, which evaluates at the start and
/// fails on the whole open neighbourhood around it (every non-integer `c`):
/// no step that moves `c` can be evaluated.
fn no_escape_fit() -> (FitGraphSpec, MeasurementSpec) {
    isolated_start_fit(&format!("a.sigma / ({INTEGER_INDICATOR})"))
}

/// As [`no_escape_fit`], but off the integers the tie overflows instead of
/// dividing by zero: the divisor is 1e-320 there.
fn overflow_no_escape_fit() -> (FitGraphSpec, MeasurementSpec) {
    isolated_start_fit(&format!("a.sigma / ({INTEGER_INDICATOR} + 1e-320)"))
}

/// Peaks `a`, `b` and a constant `k` (`c` start 1) on data with a baseline
/// of 0.3, with `b.sigma` tied to `expression`.
fn isolated_start_fit(expression: &str) -> (FitGraphSpec, MeasurementSpec) {
    let k = json!({"id": "k", "model_type": "constant", "parameters": {"c": par(1.0, None, true)}});
    let g = serde_json::from_value(json!({
        "schema_version": "0.1",
        "nodes": [gaussian("a", 2.0, -1.5, 0.8), gaussian("b", 2.0, 1.5, 0.8), k],
        "expr_edges": [{"target_node": "b", "target_param": "sigma",
            "expression": expression}]
    }))
    .expect("graph");
    (g, data(0.3))
}

/// The tie of `b.sigma` evaluated at the reported values of `r` with the
/// expression's own operation order, and the reported `b.sigma`.
fn tie_consistency(r: &FitResultSpec, divisor: &str, offset: f64) -> (f64, f64) {
    let d = r.parameters[divisor].value - offset;
    (
        r.parameters["a.sigma"].value * d / d,
        r.parameters["b.sigma"].value,
    )
}

/// The solvers that project onto the box (and `irls` and `global`, whose
/// fits run on them) reject trials at the tie and still end successfully
/// with the tie consistent; the deterministic ones recover `a` at -1.4
/// (`global`, seeded, may swap the labels of the two peaks). Dogleg,
/// newton-cg and lm-legacy reflect at the bound and never land on it here;
/// their rejections are tested in the solver crate.
#[test]
fn a_fit_whose_trial_steps_cross_an_unevaluable_tie_succeeds() {
    let (graph, data) = crossing_fit(2.0);
    for solver in ["lm", "trf", "geodesic", "auto", "irls", "global"] {
        let options = FitOptionsSpec {
            seed: Some(7),
            ..options(solver)
        };
        let r =
            fit(&graph, vec![data.clone()], &options).unwrap_or_else(|e| panic!("{solver}: {e}"));
        assert!(r.success, "{solver}: {}", r.message);
        let (expected, reported) = tie_consistency(&r, "a.center", -1.5);
        assert_eq!(reported, expected, "{solver}: stale tied value");
        if solver != "global" {
            let center = r.parameters["a.center"].value;
            assert!((center + 1.4).abs() < 1e-6, "{solver}: a.center = {center}");
        }
    }
}

/// The tie `b.sigma = a.sigma + 1e-11 / (a.center + 1.5 + 1e-320)` is
/// infinite only at the bound `a.center = -1.5`, onto which the first steps
/// overshoot, and `a.sigma` to 1e-10 elsewhere near the optimum.
#[test]
fn a_fit_whose_trial_steps_cross_an_overflowing_tie_succeeds() {
    let (mut graph, data) = crossing_fit(2.0);
    graph.expr_edges[0].expression = "a.sigma + 1e-11 / (a.center - -1.5 + 1e-320)".into();
    for solver in ["lm", "trf", "geodesic", "auto", "irls"] {
        let r = fit(&graph, vec![data.clone()], &options(solver))
            .unwrap_or_else(|e| panic!("{solver}: {e}"));
        assert!(r.success, "{solver}: {}", r.message);
        let (s, c) = (&r.parameters["a.sigma"], &r.parameters["a.center"]);
        let expected = s.value + 1e-11 / (c.value - -1.5 + 1e-320);
        assert_eq!(r.parameters["b.sigma"].value, expected, "{solver}: stale");
        assert!((c.value + 1.4).abs() < 1e-6, "{solver}: {}", c.value);
    }
}

/// A budget spent on trials at the overflow is a budget stop that names the
/// tie: the trials are rejected, not accepted with an infinite width.
#[test]
fn a_budget_spent_on_overflowing_trials_names_the_tie() {
    let (mut graph, data) = tie_at_bound_fit(-0.5, -1.6, 2.0);
    graph.expr_edges[0].expression = "a.sigma + 1e-11 / (a.center - -1.5 + 1e-320)".into();
    for solver in ["lm", "trf", "geodesic", "auto"] {
        let options = FitOptionsSpec {
            max_iterations: 1,
            ..options(solver)
        };
        let r =
            fit(&graph, vec![data.clone()], &options).unwrap_or_else(|e| panic!("{solver}: {e}"));
        let end = r.termination;
        assert_eq!(end, Some(TerminationKind::BudgetExhausted), "{solver}");
        let want = "the tie of 'b.sigma' cannot be evaluated: its value is infinite";
        assert!(r.message.contains(want), "{solver}: {}", r.message);
        assert!(r.parameters["b.sigma"].value.is_finite(), "{solver}");
    }
}

/// Every solver ends with `numerical_error` and the target named, at its
/// last accepted point (an integer `k.c`, the only points that evaluate),
/// with `b.sigma` its tie there: the start for the local solvers, the best
/// candidate of the search for `global`.
#[test]
fn a_fit_without_an_evaluable_step_ends_naming_the_target() {
    ends_without_an_evaluable_step(no_escape_fit(), "division by zero");
}

/// The same end where the tie overflows around the start.
#[test]
fn a_fit_whose_every_step_overflows_a_tie_ends_naming_the_target() {
    ends_without_an_evaluable_step(overflow_no_escape_fit(), "its value is infinite");
}

/// The tie `b.sigma = a.sigma + distance(k.c) * 1e616` overflows off the
/// integers too, but it has no divisor and so a true derivative at the start:
/// the fit goes on, every trial that moves `k.c` is rejected, and it ends
/// without success at finite values that satisfy the tie.
#[test]
fn a_fit_beside_an_overflow_without_a_divisor_ends_at_finite_values() {
    let (graph, data) = isolated_start_fit(
        "a.sigma + (k.c - ((k.c + 4503599627370496) - 4503599627370496)) * 1e308 * 1e308",
    );
    for solver in TIED_SOLVERS {
        let options = FitOptionsSpec {
            seed: Some(7),
            ..options(solver)
        };
        let r =
            fit(&graph, vec![data.clone()], &options).unwrap_or_else(|e| panic!("{solver}: {e}"));
        assert!(!r.success, "{solver}: {}", r.message);
        let p = &r.parameters;
        assert!(p.values().all(|v| v.value.is_finite()), "{solver}");
        assert_eq!(p["k.c"].value.fract(), 0.0, "{solver}");
        assert_eq!(p["b.sigma"].value, p["a.sigma"].value, "{solver}");
    }
}

/// Fit with every solver that evaluates ties and assert the end described at
/// [`a_fit_without_an_evaluable_step_ends_naming_the_target`], with `cause`
/// in the message.
fn ends_without_an_evaluable_step((graph, data): (FitGraphSpec, MeasurementSpec), cause: &str) {
    for solver in TIED_SOLVERS {
        let options = FitOptionsSpec {
            seed: Some(7),
            ..options(solver)
        };
        let r =
            fit(&graph, vec![data.clone()], &options).unwrap_or_else(|e| panic!("{solver}: {e}"));
        assert!(!r.success, "{solver}: success without an evaluable step");
        assert_eq!(
            r.termination,
            Some(TerminationKind::NumericalError),
            "{solver}: {}",
            r.message
        );
        assert!(
            r.message.starts_with("tie_evaluation_failed"),
            "{solver}: {}",
            r.message
        );
        assert!(r.message.contains("'b.sigma'"), "{solver}: {}", r.message);
        assert!(r.message.contains(cause), "{solver}: {}", r.message);
        let c = r.parameters["k.c"].value;
        assert_eq!(
            c.fract(),
            0.0,
            "{solver}: k.c = {c} is not an evaluable point"
        );
        assert_eq!(
            r.parameters["b.sigma"].value, r.parameters["a.sigma"].value,
            "{solver}"
        );
        let b = &r.parameters["b.sigma"];
        assert_ne!(
            b.stderr.is_some(),
            b.stderr_reason.is_some(),
            "{solver}: b.sigma needs a standard error or a reason, not both or neither"
        );
    }
}

/// On [`crossing_fit`] a one-iteration budget (six evaluations) ends on an
/// accepted trial for `lm`, `trf` and `auto`. The first step crosses the
/// bound and, cut back by the fraction-to-the-boundary rule, has no positive
/// model reduction, so the driver raises `λ` without evaluating it. Its
/// later trials on the bound are rejected at the tie, but the sixth
/// evaluation is an accepted step inside the box, which clears the record of
/// the tie. The stop is the budget kind with a plain `max_iterations`
/// message that names no tie. (`geodesic` spends evaluations on its
/// curvature probe and still ends on a rejected trial.)
#[test]
fn a_budget_ending_on_an_accepted_step_names_no_tie() {
    let (graph, data) = crossing_fit(2.0);
    for solver in ["lm", "trf", "auto"] {
        let options = FitOptionsSpec {
            max_iterations: 1,
            ..options(solver)
        };
        let r =
            fit(&graph, vec![data.clone()], &options).unwrap_or_else(|e| panic!("{solver}: {e}"));
        assert!(!r.success, "{solver}");
        assert_eq!(
            r.termination,
            Some(TerminationKind::BudgetExhausted),
            "{solver}"
        );
        assert_eq!(r.message, "max_iterations", "{solver}");
        let (expected, reported) = tie_consistency(&r, "a.center", -1.5);
        assert_eq!(reported, expected, "{solver}: stale tied value");
    }
}

/// With a one-iteration budget the solvers that project onto the box spend
/// it on trials rejected at the tie: a budget stop, the budget kind and a
/// `max_iterations` message naming the target, never `numerical_error`
/// (dogleg, newton-cg and lm-legacy reflect at the bound and never land on
/// it here; their budget stops are tested in the solver crate). The data put
/// `a` at -1.6, beyond its bound, so the constrained optimum lies on the
/// bound: every trial heads for it, and the projected trial that the
/// driver's fraction-to-the-boundary rule evaluates before a step it cuts
/// lands on it, where the tie fails.
#[test]
fn a_budget_spent_on_rejected_trials_is_a_budget_stop() {
    let (graph, data) = tie_at_bound_fit(-0.5, -1.6, 2.0);
    for solver in ["lm", "trf", "geodesic", "auto"] {
        let options = FitOptionsSpec {
            max_iterations: 1,
            ..options(solver)
        };
        let r =
            fit(&graph, vec![data.clone()], &options).unwrap_or_else(|e| panic!("{solver}: {e}"));
        assert!(!r.success, "{solver}");
        assert_eq!(
            r.termination,
            Some(TerminationKind::BudgetExhausted),
            "{solver}"
        );
        assert!(
            r.message.starts_with("max_iterations"),
            "{solver}: {}",
            r.message
        );
        assert!(r.message.contains("'b.sigma'"), "{solver}: {}", r.message);
        let (expected, reported) = tie_consistency(&r, "a.center", -1.5);
        assert_eq!(reported, expected, "{solver}: stale tied value");
    }
}

/// A free constant `k` (start 0.1, scale 11) and a constant `t` tied to
/// `expression`, on three points with σ 1. The solver works on `k.c / 11`, so
/// it starts at [`installed_start`], one rounding error beside 0.1.
fn scaled_start_fit(expression: &str) -> (FitGraphSpec, MeasurementSpec) {
    let constant =
        |id: &str, c: Value| json!({"id": id, "model_type": "constant", "parameters": {"c": c}});
    let graph = serde_json::from_value(json!({
        "schema_version": "0.1",
        "nodes": [
            constant("k", json!({"value": 0.1, "vary": true, "min": null, "max": null, "scale": 11.0})),
            constant("t", par(0.0, None, false))
        ],
        "expr_edges": [{"target_node": "t", "target_param": "c", "expression": expression}]
    }))
    .expect("graph");
    let data = serde_json::from_value(json!({
        "x": [[0.0, 1.0, 2.0]], "y": [1.0, 1.0, 1.0], "sigma": [1.0, 1.0, 1.0]
    }))
    .expect("data");
    (graph, data)
}

fn installed_start() -> f64 {
    let (value, scale) = (0.1_f64, 11.0);
    let installed = value / scale * scale;
    assert_ne!(installed, value, "the scale must move the start");
    installed
}

/// Ties that evaluate at `k.c = 0.1` but not where the solver starts.
fn ties_failing_at_the_installed_start() -> [(String, &'static str); 2] {
    [
        (
            "((k.c - 0.1) * 1e308) * 1e308".into(),
            "its value is infinite",
        ),
        (
            format!("1 / (k.c - {:?})", installed_start()),
            "expr division by zero",
        ),
    ]
}

fn assert_start_error_of_t(e: &CoreError, cause: &str) {
    assert_eq!(e.kind(), "tie_evaluation_failed", "{e}");
    let want = format!("the tie of 't.c' cannot be evaluated: {cause} at the initial values");
    assert!(e.to_string().ends_with(&want), "{e}");
}

#[test]
fn a_tie_failing_at_the_start_as_installed_is_a_spec_error() {
    for (expression, cause) in ties_failing_at_the_installed_start() {
        let (g, d) = scaled_start_fit(&expression);
        for solver in TIED_SOLVERS.iter().filter(|s| **s != "global") {
            let e = fit(&g, vec![d.clone()], &options(solver))
                .expect_err(&format!("{solver}: {expression} fitted"));
            assert_start_error_of_t(&e, cause);
        }
        for item in fit_batch(&g, vec![d.clone(), d.clone()], &options("lm")) {
            assert_start_error_of_t(&item.expect_err("batch item fitted"), cause);
        }
        let starts = vec![vec![0.1], vec![0.0]];
        let rows = fit_multistart(&g, &starts, vec![d], &options("lm"))
            .expect("call")
            .rows;
        assert_start_error_of_t(rows[0].as_ref().expect_err("row 0 fitted"), cause);
    }
}

/// `global` starts its refinements from its own candidates, so a pole at the
/// caller's installed start does not stop it, and its values are finite.
#[test]
fn global_is_not_stopped_by_a_pole_at_the_installed_start() {
    let (g, d) = scaled_start_fit(&format!("1 / (k.c - {:?})", installed_start()));
    let options = FitOptionsSpec {
        seed: Some(7),
        ..options("global")
    };
    let r = fit(&g, vec![d], &options).expect("fits");
    assert!(r.parameters.values().all(|p| p.value.is_finite()));
}

/// A start whose `value / scale` overflows has no finite start, whatever the
/// ties refer to: no result holds an infinite free value.
#[test]
fn a_start_that_its_scale_makes_infinite_is_a_spec_error() {
    let (mut g, d) = scaled_start_fit("0.5");
    let k = g.nodes[0].parameters.get_mut("c").expect("k.c");
    (k.value, k.scale) = (1e200, Some(1e-200));
    for solver in TIED_SOLVERS.iter().filter(|s| **s != "global") {
        let e = fit(&g, vec![d.clone()], &options(solver)).expect_err(solver);
        assert_eq!(e.kind(), "invalid_scale", "{solver}: {e}");
        assert!(e.to_string().contains("'k.c'"), "{solver}: {e}");
    }
}

/// The start is judged where the solver installs it, `value / scale * scale`:
/// the largest float overflows there with scale 3 although a third of it does
/// not, and 1 with scale 1e-200 is 1 although it is 1e200 in between.
#[test]
fn a_scaled_start_is_judged_by_the_value_installed() {
    for (value, scale, refused) in [(f64::MAX, 3.0, true), (1.0, 1e-200, false)] {
        let (mut g, d) = scaled_start_fit("0.5");
        let k = g.nodes[0].parameters.get_mut("c").expect("k.c");
        (k.value, k.scale) = (value, Some(scale));
        match fit(&g, vec![d], &options("lm")) {
            Ok(r) => {
                assert!(!refused, "{value:e} / {scale:e} fitted");
                assert!(r.parameters.values().all(|p| p.value.is_finite()));
            }
            Err(e) => assert!(refused && e.kind() == "invalid_scale", "{e}"),
        }
    }
}

/// The first step of `lm-legacy` takes the rate, in units of 1e308, beyond the
/// largest float, where the curve is finite and fits better. Such a trial is
/// rejected, with ties or without: no result holds an infinite free value.
#[test]
fn a_trial_with_an_infinite_free_value_is_rejected() {
    let mut rate = par(0.0, None, true);
    rate["scale"] = json!(1e308);
    let mut graph: FitGraphSpec = serde_json::from_value(json!({
        "schema_version": "0.1",
        "nodes": [
            {"id": "e", "model_type": "saturating_exponential",
             "parameters": {"amplitude": par(1.0, None, false), "rate": rate}},
            {"id": "t", "model_type": "constant", "parameters": {"c": par(0.0, None, false)}}
        ],
        "expr_edges": [{"target_node": "t", "target_param": "c", "expression": "0"}]
    }))
    .expect("graph");
    let data: MeasurementSpec = serde_json::from_value(json!({
        "x": [[3e-308, 3.1e-308, 3.2e-308]], "y": [6.0, 6.0, 6.0], "sigma": [1.0, 1.0, 1.0]
    }))
    .expect("data");
    for _ in 0..2 {
        for solver in TIED_SOLVERS.iter().filter(|s| **s != "global") {
            let r = fit(&graph, vec![data.clone()], &options(solver)).expect(solver);
            let rate = r.parameters["e.rate"].value;
            assert!(rate.is_finite() && rate > 0.0, "{solver}: {rate}");
        }
        graph.expr_edges.clear();
    }
}

/// The caller's start evaluates, but none of the values the search ends with
/// does: the error names the search and not the initial values, for a tie and
/// for a scale in whose units every value within the bounds is infinite. In the case of the tie few iterations
/// are allowed, so that the fit from the start, which the search refines too, does not converge. With more it
/// is a success, and then it is the result.
#[test]
fn global_names_the_search_when_no_refinement_can_start() {
    let overflow = "1e9 + (1 / ((k.c - -0.19999999999999998) * 1e308 * 1e308)) * 0";
    for (expression, start, min, max, scale, kind) in [
        (overflow, 0.446, -0.2, 0.7, 11.0, "tie_evaluation_failed"),
        ("0.5", 1.5, 1.0, 1e3, 1e-308, "invalid_scale"),
    ] {
        let (mut g, mut d) = scaled_start_fit(expression);
        let k = g.nodes[0].parameters.get_mut("c").expect("k.c");
        (k.value, k.min, k.max, k.scale) = (start, min, max, Some(scale));
        // The optimum is the bound on which the tie fails, or far above the
        // largest value that is finite in the units of the scale.
        d.y = vec![
            if kind == "invalid_scale" {
                900.0
            } else {
                1e9 - 3.0
            };
            3
        ];
        let mut options = FitOptionsSpec {
            seed: Some(3),
            ..options("global")
        };
        if kind == "tie_evaluation_failed" {
            let found = fit(&g, vec![d.clone()], &options).expect("the fit from the start");
            let local = fit(&g, vec![d.clone()], &self::options("lm")).expect("lm");
            assert!(found.success && local.success);
            assert_eq!(found.parameters["k.c"].value, local.parameters["k.c"].value);
            options.max_iterations = 8;
        }
        let e = fit(&g, vec![d], &options).expect_err(kind);
        assert_eq!(e.kind(), kind, "{e}");
        let message = e.to_string();
        assert!(
            message.ends_with("at the values the global search ended with"),
            "{message}"
        );
        assert!(!message.contains("initial"), "{message}");
    }
}

/// `lm-legacy` stops with a numerical error on the subproblem after the first
/// trial, where the tie overflows: the result holds the accepted point, here
/// the start, and not that trial.
#[test]
fn a_numerical_stop_after_a_rejected_trial_reports_the_accepted_point() {
    let mut center = par(2.0, None, true);
    center["scale"] = json!(1.7e308);
    let peak = |id: &str, amplitude: f64, center: Value, sigma: Value| {
        json!({"id": id, "model_type": "lorentzian", "parameters": {
            "amplitude": par(amplitude, None, false), "center": center, "sigma": sigma}})
    };
    let graph: FitGraphSpec = serde_json::from_value(json!({
        "schema_version": "0.1",
        "nodes": [
            peak("a", 0.1, center, par(0.6, None, true)),
            peak("t", 1.0, par(1.0, None, false), par(1.0, None, false)),
            {"id": "e", "model_type": "saturating_exponential", "parameters": {
                "amplitude": par(0.0, None, false), "rate": par(-1.0, None, true)}}
        ],
        "expr_edges": [{"target_node": "t", "target_param": "center",
            "expression": "a.sigma * 1e308"}]
    }))
    .expect("graph");
    let data: MeasurementSpec = serde_json::from_value(json!({
        "x": [[0.6, 1.8]], "y": [0.9, 0.2], "sigma": [0.1, 0.1]
    }))
    .expect("data");
    for max_iterations in [1, 20] {
        let options = FitOptionsSpec {
            max_iterations,
            ..options("lm-legacy")
        };
        let r = fit(&graph, vec![data.clone()], &options).expect("fit");
        let p = &r.parameters;
        assert!(p.values().all(|v| v.value.is_finite()), "{}", r.message);
        assert_eq!(p["t.center"].value, p["a.sigma"].value * 1e308);
        assert_eq!(r.termination, Some(TerminationKind::NumericalError));
        assert!(
            r.message.starts_with("tie_evaluation_failed"),
            "{}",
            r.message
        );
        let installed = 2.0 / 1.7e308 * 1.7e308;
        let reported = (p["a.center"].value, p["a.sigma"].value);
        assert_eq!(reported, (installed, 0.6));
    }
}

/// A start on a bound near the largest float is inside its box, but
/// `value / 3 * 3` lies beyond it, and reflecting it there overflows: it stays
/// on the bound, also where the bounds leave it no room.
#[test]
fn a_start_on_a_bound_near_the_largest_float_stays_finite() {
    for (value, min, max) in [
        (1.79e308, 1.79e308, 1.79e308),
        (-1.79e308, -1.79e308, -1.79e308),
        (1.79e308, 0.0, 1.79e308),
        (-1.79e308, -1.79e308, 0.0),
    ] {
        let (mut g, d) = scaled_start_fit("0.5");
        for tied in [true, false] {
            let k = g.nodes[0].parameters.get_mut("c").expect("k.c");
            (k.value, k.min, k.max, k.scale) = (value, min, max, Some(3.0));
            for solver in TIED_SOLVERS.iter().filter(|s| **s != "global") {
                let r = fit(&g, vec![d.clone()], &options(solver)).expect(solver);
                let got = r.parameters["k.c"].value;
                assert_eq!(got, value, "{solver}, tied: {tied}");
            }
            g.expr_edges.clear();
        }
    }
}

/// The rate starts on its lower bound, but `value / scale * scale` lies below
/// it, and mirroring it back overflows. The start stays on the bound, and going
/// back to an accepted point leaves it finite: with a tie as without one, the
/// result is a point of the cost history.
#[test]
fn a_huge_start_on_its_lower_bound_stays_finite_with_a_tie() {
    let (value, scale) = (1.345e308, 2.1e306);
    let mut graph: FitGraphSpec = serde_json::from_value(json!({
        "schema_version": "0.1",
        "nodes": [
            {"id": "s", "model_type": "saturating_exponential", "parameters": {
                "amplitude": par(1.0, None, false),
                "rate": {"value": value, "vary": true, "min": value, "max": null, "scale": scale}}},
            {"id": "t", "model_type": "constant", "parameters": {"c": par(0.0, None, false)}}
        ],
        "expr_edges": [{"target_node": "t", "target_param": "c", "expression": "0"}]
    }))
    .expect("graph");
    let data: MeasurementSpec = serde_json::from_value(json!({
        "x": [[3e-309, 3.1e-309, 3.2e-309]], "y": [0.0, 0.0, 0.0], "sigma": [1.0, 1.0, 1.0]
    }))
    .expect("data");
    for tied in [true, false] {
        for solver in TIED_SOLVERS.iter().filter(|s| **s != "global") {
            let options = FitOptionsSpec {
                max_iterations: 1,
                ..options(solver)
            };
            let r = fit(&graph, vec![data.clone()], &options).expect(solver);
            let rate = r.parameters["s.rate"].value;
            assert!(rate.is_finite(), "{solver}, tied {tied}: {rate}");
            assert!(r.chi2 < 1.0, "{solver}, tied {tied}: {}", r.chi2);
            assert_eq!(rate, value, "{solver}, tied {tied}");
        }
        graph.expr_edges.clear();
    }
}
