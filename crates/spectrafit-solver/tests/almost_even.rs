//! Fits of graphs with operators to points close to an even grid, such as those stored as `float32`,
//! against the same fits with a sum for every point.

use std::time::{Duration, Instant};

use serde_json::{json, Value};
use spectrafit_graph::{evaluate, resolve_operators};
use spectrafit_solver::{
    fit, fit_batch, fit_batch_aligned, fit_multistart, multistart_free_keys, profile_interval,
    ProfileEnd,
};
use spectrafit_types::{FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec};

/// A free parameter between 0 and `max`.
fn free(value: f64, max: f64) -> Value {
    json!({"value": value, "min": 0.0, "max": max, "vary": true})
}

fn held(value: f64) -> Value {
    json!({"value": value, "min": null, "max": null, "vary": false})
}

/// `lines` Gaussians on `x`, a Voigt resolution on their sum and the Shirley background of that, at the truth
/// (`off` = 0) or beside it.
fn graph(lines: usize, x: &[f64], off: f64) -> FitGraphSpec {
    let (first, last) = (x[0], x[x.len() - 1]);
    let node = |i: usize| {
        let center = first + (last - first) * (i + 1) as f64 / (lines + 1) as f64;
        json!({"id": format!("g{i}"), "model_type": "gaussian", "parameters": {
            "amplitude": free(1.2 * (1.0 - off), 10.0), "center": free(center + off, 1e3),
            "sigma": free(0.7 * (1.0 - off), 10.0)}})
    };
    let nodes: Vec<Value> = (0..lines).map(node).collect();
    let ids: Vec<String> = (0..lines).map(|i| format!("g{i}")).collect();
    let spec = json!({"schema_version": "0.2", "nodes": nodes, "expr_edges": [], "operators": [
        {"id": "res", "kind": "broaden", "inputs": ids, "kernel": "voigt",
         "parameters": {"sigma": held(0.3), "gamma": free(0.2 * (1.0 + off), 10.0)}},
        {"id": "bg", "kind": "shirley", "inputs": ["res"], "energy_axis": "binding",
         "parameters": {"k": free(0.05 * (1.0 + off), 1.0)}}]});
    serde_json::from_value(spec).expect("a graph")
}

fn single(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| f64::from((280.0 + 0.05 * i as f64) as f32))
        .collect()
}

/// `n` points of which the middle lies beside the even grid by nearly the largest offset, 1/256 of a step.
fn bow(n: usize) -> Vec<f64> {
    let middle = ((n - 1) * (n - 1)) as f64 / 4.0;
    let point = |i: usize| i as f64 + 0.999 / 256.0 * (i * (n - 1 - i)) as f64 / middle;
    (0..n).map(|i| 0.05 * point(i) - 5.0).collect()
}

/// The curve of `graph` on `x` with normal noise, the same for the same `seed`.
fn data(graph: &FitGraphSpec, x: &[f64], seed: u64) -> MeasurementSpec {
    let mut state = seed;
    let mut uniform = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let values = graph
        .parameter_sets()
        .flat_map(|(id, all)| all.iter().map(move |(n, p)| (format!("{id}.{n}"), p.value)));
    let mut y = evaluate(graph, &values.collect(), x).expect("a curve");
    for y in &mut y {
        let turn = 2.0 * std::f64::consts::PI * uniform();
        *y += 0.01 * (-2.0 * uniform().ln()).sqrt() * turn.cos();
    }
    MeasurementSpec {
        schema_version: None,
        x: vec![x.to_vec()],
        sigma: Some(vec![0.01; y.len()]),
        y,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.into(),
        max_iterations: 300,
        seed: Some(1),
        ..Default::default()
    }
}

/// `graph` with a sum for every point of `datasets`.
fn point_by_point(graph: &FitGraphSpec, datasets: &[MeasurementSpec]) -> FitGraphSpec {
    let axes: Vec<&[f64]> = datasets.iter().map(|d| &d.x[0][..]).collect();
    let resolved = resolve_operators(graph, &axes).expect("a graph");
    let mut resolved = resolved.into_owned();
    for grid in resolved.operators.iter_mut().flat_map(|o| &mut o.grids) {
        assert!(grid.lattices >= 2);
        grid.lattices = 0;
    }
    resolved
}

/// The same verdict, every parameter within 1e-3 of its standard error and every error to 1e-4. Which of its tests ends a
/// converged fit first depends on the last digits, so the reason is compared for a failure only.
fn assert_same(name: &str, got: &FitResultSpec, expected: &FitResultSpec) {
    assert_eq!(got.success, expected.success, "{name}: {}", got.message);
    if !expected.success {
        assert_eq!(got.termination, expected.termination, "{name}");
    }
    let mut errors = 0;
    for (key, expected) in &expected.parameters {
        let got = &got.parameters[key];
        let Some(error) = expected.stderr else {
            assert_eq!(got.stderr, None, "{name}: {key}");
            continue;
        };
        errors += 1;
        let apart = (got.value - expected.value).abs() / error;
        assert!(apart <= 1e-3, "{name}: {key} is {apart:e} errors apart");
        let ratio = got.stderr.expect("an error") / error - 1.0;
        assert!(
            ratio.abs() <= 1e-4,
            "{name}: the error of {key} by {ratio:e}"
        );
    }
    assert!(errors > 0, "{name}: no errors to compare");
}

/// Every solver, on one and on two datasets and with a mask.
#[test]
fn fits_agree_with_a_sum_for_every_point() {
    let x = single(81);
    let truth = graph(1, &x, 0.0);
    let start = graph(1, &x, 0.08);
    let one = vec![data(&truth, &x, 1)];
    let mut falling = single(71);
    falling.reverse();
    let two = vec![data(&truth, &x, 2), data(&truth, &falling, 3)];
    let mut masked = vec![data(&truth, &x, 4)];
    masked[0].mask = Some(
        (0..x.len())
            .map(|i| i % 9 == 0 || (30..36).contains(&i))
            .collect(),
    );
    let compare = |solver: &str, what: &str, start: &FitGraphSpec, datasets: &[MeasurementSpec]| {
        let name = format!("{solver}, {what}");
        let got = fit(start, datasets.to_vec(), &options(solver)).expect(&name);
        assert!(got.success, "{name}: {}", got.message);
        assert!(got.operators.iter().all(|o| o.path != "pointwise"));
        let slow = point_by_point(start, datasets);
        let expected = fit(&slow, datasets.to_vec(), &options(solver)).expect(&name);
        assert!(expected.operators.iter().all(|o| o.path == "pointwise"));
        assert_same(&name, &got, &expected);
    };
    for solver in [
        "lm",
        "lm-legacy",
        "trf",
        "geodesic",
        "dogleg",
        "newton-cg",
        "irls",
        "irls:bisquare",
        "auto",
    ] {
        for (what, datasets) in [("one", &one), ("two", &two), ("masked", &masked)] {
            compare(solver, what, &start, datasets);
        }
    }
    // The search takes thousands of evaluations.
    let few = single(31);
    let truth = graph(1, &few, 0.0);
    compare(
        "global",
        "few points",
        &graph(1, &few, 0.05),
        &[data(&truth, &few, 8)],
    );
}

/// Ten noisy spectra, by `trf`.
#[test]
fn noisy_fits_agree_with_a_sum_for_every_point() {
    let x = single(121);
    let (truth, start) = (graph(2, &x, 0.0), graph(2, &x, 0.08));
    for seed in 10..20 {
        let data = vec![data(&truth, &x, seed)];
        let got = fit(&start, data.clone(), &options("trf")).expect("a fit");
        let expected = fit(&point_by_point(&start, &data), data, &options("trf")).expect("a fit");
        assert!(got.success);
        assert_same(&format!("seed {seed}"), &got, &expected);
    }
}

/// Heights alone by `nnls`, several starts, a batch and the interval of one parameter.
#[test]
fn the_other_ways_to_fit_agree_too() {
    let x = single(101);
    let (truth, start) = (graph(2, &x, 0.0), graph(2, &x, 0.05));
    let data = vec![data(&truth, &x, 5)];
    let slow = point_by_point(&start, &data);
    let trf = options("trf");

    let heights = |graph: &FitGraphSpec| {
        let mut graph = graph.clone();
        for (_, all) in graph.parameter_sets_mut() {
            for (name, p) in all.iter_mut() {
                p.vary = name == "amplitude";
            }
        }
        graph
    };
    let got = fit(&heights(&truth), data.clone(), &options("nnls")).expect("nnls");
    let expected = point_by_point(&heights(&truth), &data);
    let expected = fit(&expected, data.clone(), &options("nnls")).expect("nnls");
    assert_same("nnls", &got, &expected);

    let batch = fit_batch(&start, vec![data[0].clone(); 2], &trf);
    let expected = fit(&slow, data.clone(), &trf).expect("a fit");
    for got in batch {
        assert_same("batch", &got.expect("a fit"), &expected);
    }

    let keys = multistart_free_keys(&start).expect("keys");
    let at = |graph: &FitGraphSpec| -> Vec<f64> {
        let value = |key: &String| {
            let (id, name) = key.split_once('.').expect("a key");
            let mut sets = graph.parameter_sets();
            sets.find(|(i, _)| *i == id).expect("a node").1[name].value
        };
        keys.iter().map(value).collect()
    };
    let starts = [at(&start), at(&truth)];
    let got = fit_multistart(&start, &starts, data.clone(), &trf).expect("starts");
    for row in got.rows {
        assert_same("starts", &row.expect("a fit"), &expected);
    }

    let interval = |graph: &FitGraphSpec| {
        profile_interval(graph, &data, &trf, "res.gamma", 0.68).expect("an interval")
    };
    let error = expected.parameters["res.gamma"].stderr.expect("an error");
    let (got, expected) = (interval(&start), interval(&slow));
    for (got, expected) in [(got.lower, expected.lower), (got.upper, expected.upper)] {
        let (ProfileEnd::At(got), ProfileEnd::At(expected)) = (got, expected) else {
            panic!("an end: {got:?} {expected:?}");
        };
        assert!((got - expected).abs() <= 1e-3 * error);
    }
}

/// A measured curve with a free shift through a resolution, started by the correlation with the data.
#[test]
fn an_aligned_curve_agrees_too() {
    let x = single(161);
    let wide: Vec<f64> = (0..281)
        .map(|i| f64::from((277.0 + 0.05 * i as f64) as f32))
        .collect();
    let y: Vec<f64> = wide
        .iter()
        .map(|x| (-0.5 * ((x - 284.0) / 0.4).powi(2)).exp())
        .collect();
    let graph = |shift: f64, amplitude: f64| -> FitGraphSpec {
        let free = |v: f64| json!({"value": v, "min": null, "max": null, "vary": true});
        let mut shift = free(shift);
        (shift["min"], shift["max"]) = (json!(-1.5), json!(1.5));
        let spec = json!({"schema_version": "0.2", "expr_edges": [],
            "nodes": [{"id": "t", "model_type": "reference",
                "parameters": {"amplitude": free(amplitude), "shift": shift},
                "table": {"x": wide, "y": y}}],
            "operators": [{"id": "res", "kind": "broaden", "inputs": ["t"], "kernel": "gaussian",
                "window": 1.0, "parameters": {"sigma": held(0.2)}}]});
        serde_json::from_value(spec).expect("a graph")
    };
    let data = vec![data(&graph(0.43, 1.7), &x, 6)];
    let start = graph(0.0, 1.0);
    let aligned = |graph: &FitGraphSpec| {
        let mut all =
            fit_batch_aligned(graph, "t", data.clone(), &options("trf")).expect("a batch");
        all.remove(0).expect("a fit")
    };
    let got = aligned(&start);
    assert!(got.success && (got.parameters["t.shift"].value - 0.43).abs() < 0.02);
    assert_same("aligned", &got, &aligned(&point_by_point(&start, &data)));
}

/// Fits with noise on a `float32` axis that was moved afterwards, and on one with the largest offset.
#[test]
fn fits_agree_up_to_the_largest_offset() {
    let moved: Vec<f64> = single(121).iter().map(|x| x - 285.0).collect();
    for (axis, x) in [("moved", moved), ("largest offset", bow(121))] {
        let start = graph(1, &x, 0.08);
        for seed in 1..=4 {
            let data = vec![data(&graph(1, &x, 0.0), &x, seed)];
            let slow = point_by_point(&start, &data);
            for solver in ["lm", "trf"] {
                let name = format!("{axis}, {seed}, {solver}");
                let got = fit(&start, data.clone(), &options(solver)).expect(&name);
                let expected = fit(&slow, data.clone(), &options(solver)).expect(&name);
                assert_same(&name, &got, &expected);
            }
        }
    }
}

/// Two ordinary spectra stored as `float32`: three lines on 400 points, and five on 1000. A sum for every point takes
/// more than ten times as long as the limit.
#[test]
fn rounded_points_are_not_slow() {
    let started = Instant::now();
    for (lines, n) in [(3, 400), (5, 1000)] {
        let x = single(n);
        let data = data(&graph(lines, &x, 0.0), &x, 7);
        let result = fit(&graph(lines, &x, 0.08), vec![data], &options("trf")).expect("a fit");
        assert!(result.success, "{}", result.message);
    }
    let taken = started.elapsed();
    assert!(taken < Duration::from_secs(15), "{taken:?}");
}
