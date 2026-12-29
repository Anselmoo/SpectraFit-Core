//! Fits of graphs with a convolution or an active background.

use std::collections::{BTreeMap, HashMap};

use serde_json::{json, Value};
use spectrafit_graph::{
    evaluate, evaluate_compiled, jacobian_compiled, residuals_compiled_indexed_into,
    resolve_operators, CompiledGraph,
};
use spectrafit_solver::{fit, fit_multistart};
use spectrafit_types::{FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec};

const TRUTH: [(&str, f64); 6] = [
    ("a.amplitude", 3.0),
    ("a.center", 4.2),
    ("a.sigma", 0.5),
    ("bg.c", 0.4),
    ("res.sigma", 0.35),
    ("s.k", 0.06),
];

fn parameter(value: f64, vary: bool) -> Value {
    json!({"value": value, "min": null, "max": null, "vary": vary})
}

/// A Lorentzian through a Gaussian of known width, its Shirley background and a constant.
fn graph(shift: f64) -> FitGraphSpec {
    let value = |key: &str| TRUTH.iter().find(|(k, _)| *k == key).expect("known").1;
    let free = |key: &str| parameter(value(key) * (1.0 + shift), true);
    let spec = json!({
        "schema_version": "0.2",
        "nodes": [
            {"id": "a", "model_type": "lorentzian", "parameters": {
                "amplitude": free("a.amplitude"), "center": parameter(4.2 + shift, true),
                "sigma": free("a.sigma")}},
            {"id": "bg", "model_type": "constant", "parameters": {"c": free("bg.c")}},
        ],
        "expr_edges": [],
        "operators": [
            {"id": "s", "kind": "shirley", "inputs": ["res"], "energy_axis": "binding",
             "parameters": {"k": free("s.k")}},
            {"id": "res", "kind": "broaden", "inputs": ["a"], "kernel": "gaussian",
             "parameters": {"sigma": parameter(value("res.sigma"), false)}},
        ],
    });
    serde_json::from_value(spec).expect("a graph")
}

fn data(n: usize) -> MeasurementSpec {
    let x: Vec<f64> = (0..n).map(|i| i as f64 * 10.0 / (n - 1) as f64).collect();
    let truth: HashMap<String, f64> = TRUTH.iter().map(|&(k, v)| (k.to_owned(), v)).collect();
    let mut y = evaluate(&graph(0.0), &truth, &x).expect("evaluates");
    for (i, y) in y.iter_mut().enumerate() {
        *y += 0.01 * (i as f64 * 2.399).sin();
    }
    let sigma = (0..n).map(|i| 0.01 + 0.005 * (i % 3) as f64).collect();
    MeasurementSpec {
        schema_version: None,
        x: vec![x],
        y,
        sigma: Some(sigma),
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
        ..Default::default()
    }
}

fn value(result: &FitResultSpec, key: &str) -> f64 {
    result.parameters[key].value
}

fn assert_truth(result: &FitResultSpec) {
    assert!(result.success, "{}", result.message);
    for (key, truth) in TRUTH {
        let got = value(result, key);
        assert!((got - truth).abs() < 0.01 * truth, "{key}: {got}");
    }
}

/// Curve, residuals and Jacobian come from one evaluation each, by the same routine, and the
/// reported curve and residuals add up to the data.
#[test]
fn convolve_single_operator_pass() {
    let data = data(1000);
    let sigma = data.sigma.clone().expect("sigma");
    let result = fit(&graph(0.1), vec![data.clone()], &options("trf")).expect("a fit");
    assert_truth(&result);
    let largest = data.y.iter().fold(0.0_f64, |m, y| m.max(y.abs()));

    let x = &data.x[0];
    let values: HashMap<String, f64> = result
        .parameters
        .iter()
        .map(|(k, p)| (k.clone(), p.value))
        .collect();
    let resolved = resolve_operators(&graph(0.1), &[x])
        .expect("equal steps")
        .into_owned();
    let compiled = CompiledGraph::compile(&resolved).expect("compiles");
    let buffers: Vec<Vec<f64>> = (0..compiled.nodes.len())
        .map(|i| compiled.node_params(i, &values).unwrap())
        .collect();
    assert_eq!(compiled.operator_passes(), Some(0));
    let curve = evaluate_compiled(&compiled, &values, x).unwrap();
    assert_eq!(compiled.operator_passes(), Some(1));
    let mut residuals = vec![0.0; x.len()];
    residuals_compiled_indexed_into(&compiled, &buffers, x, &data.y, &sigma, &mut residuals)
        .unwrap();
    assert_eq!(compiled.operator_passes(), Some(2));
    jacobian_compiled(&compiled, &values, x).unwrap();
    assert_eq!(compiled.operator_passes(), Some(3));
    for i in 0..x.len() {
        let from_residual = data.y[i] + residuals[i] * sigma[i];
        assert!(
            (result.best_fit[i] - from_residual).abs() <= 1e-14 * largest,
            "point {i}"
        );
        assert!((result.best_fit[i] - (data.y[i] - result.residuals[i])).abs() <= 1e-14 * largest);
        assert!((result.best_fit[i] - curve[i]).abs() <= 1e-14 * largest);
    }
    let parts: Vec<&str> = result.components.keys().map(String::as_str).collect();
    assert_eq!(parts, ["a", "bg", "s"]);
    let runs: BTreeMap<&str, &str> = result
        .operators
        .iter()
        .map(|r| (r.operator.as_str(), r.path.as_str()))
        .collect();
    assert_eq!(runs, BTreeMap::from([("res", "fft"), ("s", "cumulative")]));
}

#[test]
fn every_joint_solver_fits_operators() {
    for solver in [
        "lm",
        "lm-legacy",
        "trf",
        "geodesic",
        "dogleg",
        "newton-cg",
        "irls",
        "auto",
    ] {
        let result = fit(&graph(0.1), vec![data(201)], &options(solver)).expect(solver);
        assert!(result.success, "{solver}: {}", result.message);
        assert_truth(&result);
    }
    let mut bounded = graph(0.1);
    for (_, parameters) in bounded.parameter_sets_mut() {
        for p in parameters.values_mut().filter(|p| p.vary) {
            (p.min, p.max) = (0.0, 10.0);
        }
    }
    let seeded = FitOptionsSpec {
        seed: Some(1),
        ..options("global")
    };
    let result = fit(&bounded, vec![data(201)], &seeded).expect("global");
    assert_truth(&result);
}

#[test]
fn varpro_refuses_operators_and_auto_takes_another_solver() {
    let error = fit(&graph(0.1), vec![data(101)], &options("varpro"))
        .err()
        .unwrap();
    assert_eq!(error.kind(), "unsupported_by_solver");
    assert!(error.to_string().contains("'s'"), "{error}");
    let result = fit(&graph(0.1), vec![data(101)], &options("auto")).expect("a fit");
    let trf = fit(&graph(0.1), vec![data(101)], &options("trf")).expect("a fit");
    assert_eq!(value(&result, "a.sigma"), value(&trf, "a.sigma"));
}

/// The convolution reaches over masked points: the fit of a masked request is the one whose masked
/// points weigh next to nothing, and it reports the curve at them.
#[test]
fn a_mask_leaves_the_operators_as_they_are() {
    let full = data(301);
    let masked = |i: usize| (100..110).contains(&i) || i % 11 == 5 || i > 290;
    let mut heavy = full.clone();
    let mut request = full.clone();
    for i in (0..301).filter(|&i| masked(i)) {
        heavy.sigma.as_mut().unwrap()[i] = 1e9;
        request.y[i] = 1e3;
    }
    request.mask = Some((0..301).map(masked).collect());
    let weighted = fit(&graph(0.1), vec![heavy], &options("trf")).unwrap();
    let result = fit(&graph(0.1), vec![request], &options("trf")).unwrap();
    assert_truth(&result);
    for (key, _) in TRUTH {
        let (a, b) = (value(&result, key), value(&weighted, key));
        assert!((a - b).abs() <= 1e-7 * b.abs(), "{key}: {a} {b}");
    }
    for (a, b) in result.best_fit.iter().zip(&weighted.best_fit) {
        assert!((a - b).abs() < 1e-6);
    }
}

/// Every dataset has its own step, and nothing leaks from one to the next.
#[test]
fn datasets_are_convolved_one_by_one() {
    let (one, two) = (data(151), data(231));
    let joint = fit(&graph(0.1), vec![one.clone(), two.clone()], &options("trf")).unwrap();
    assert_truth(&joint);
    let steps: Vec<(usize, f64)> = joint
        .operators
        .iter()
        .filter(|r| r.operator == "res")
        .map(|r| (r.dataset, r.step))
        .collect();
    assert_eq!(steps.len(), 2);
    assert!((steps[0].1 - 10.0 / 150.0).abs() < 1e-12 && (steps[1].1 - 10.0 / 230.0).abs() < 1e-12);
    let values: HashMap<String, f64> = joint
        .parameters
        .iter()
        .map(|(k, p)| (k.clone(), p.value))
        .collect();
    let alone = [&one, &two]
        .map(|d| evaluate(&graph(0.1), &values, &d.x[0]).unwrap())
        .concat();
    for (a, b) in joint.best_fit.iter().zip(&alone) {
        assert!((a - b).abs() <= 1e-13 * 4.0);
    }
}

#[test]
fn unequal_steps_are_refused_by_the_fit() {
    let mut uneven = data(101);
    uneven.x[0][40] += 0.01;
    let error = fit(&graph(0.1), vec![data(101), uneven], &options("trf"))
        .err()
        .unwrap();
    assert_eq!(error.kind(), "non_uniform_grid");
    assert!(
        error.to_string().contains("dataset 1: the step to x[40]"),
        "{error}"
    );
}

#[test]
fn starts_set_the_parameters_of_operators() {
    let keys = ["a.amplitude", "a.center", "a.sigma", "bg.c", "s.k"];
    assert_eq!(
        spectrafit_solver::multistart_free_keys(&graph(0.1)).unwrap(),
        keys
    );
    let starts = vec![
        vec![2.5, 4.0, 0.6, 0.3, 0.05],
        vec![3.5, 4.5, 0.4, 0.5, 0.09],
    ];
    let outcome = fit_multistart(&graph(0.1), &starts, vec![data(151)], &options("trf")).unwrap();
    for row in &outcome.rows {
        assert_truth(row.as_ref().expect("a fit"));
    }
}

/// A line that fills one of the points the convolution takes from it is reported, though the
/// broadened curve looks fine.
#[test]
fn a_line_below_the_sampling_is_no_success() {
    let mut start = graph(0.0);
    for (name, value) in [("sigma", 1e-5), ("center", 4.2)] {
        let p = start.nodes[0].parameters.get_mut(name).unwrap();
        (p.value, p.vary) = (value, false);
    }
    let result = fit(&start, vec![data(151)], &options("trf")).unwrap();
    assert!(
        !result.success && result.message.contains("unresolved_line"),
        "{}",
        result.message
    );
}
