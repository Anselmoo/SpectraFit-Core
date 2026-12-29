//! Operators on points that are equally spaced up to the rounding they were stored with: the shared
//! lattices against the evaluation of every point for itself.

use std::collections::{BTreeMap, HashMap};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use spectrafit_graph::{
    coordinates_read, evaluate_compiled, evaluate_components_compiled, jacobian, jacobian_compiled,
    operator_runs, resolve_operators, CompiledGraph,
};
use spectrafit_types::{CoreError, FitGraphSpec};

/// The rounding of `float32` as a part of the largest coordinate.
const EPS32: f64 = f32::EPSILON as f64;

fn parameters(all: &[(&str, f64)]) -> Value {
    let one = |v: f64| json!({"value": v, "min": null, "max": null, "vary": true});
    let all: BTreeMap<&str, Value> = all.iter().map(|&(name, v)| (name, one(v))).collect();
    json!(all)
}

fn node(id: &str, model: &str, all: &[(&str, f64)]) -> Value {
    json!({"id": id, "model_type": model, "parameters": parameters(all)})
}

fn line(id: &str, amplitude: f64, center: f64, sigma: f64) -> Value {
    let all = [
        ("amplitude", amplitude),
        ("center", center),
        ("sigma", sigma),
    ];
    node(id, "gaussian", &all)
}

/// A curve known at `x`, moved by a `shift` that is free or held.
fn table(id: &str, x: &[f64], y: &[f64], free: bool, extrapolate: bool) -> Value {
    let mut node = node(id, "reference", &[("amplitude", 1.0), ("shift", 0.0)]);
    node["parameters"]["shift"]["vary"] = json!(free);
    node["table"] = json!({"x": x, "y": y, "extrapolate": extrapolate});
    node
}

fn broaden(id: &str, inputs: &[&str], kernel: &str, window: f64, all: &[(&str, f64)]) -> Value {
    json!({"id": id, "kind": "broaden", "inputs": inputs, "kernel": kernel, "window": window,
        "parameters": parameters(all)})
}

fn shirley(id: &str, inputs: &[&str], axis: &str) -> Value {
    json!({"id": id, "kind": "shirley", "inputs": inputs, "energy_axis": axis,
        "parameters": parameters(&[("k", 0.05)])})
}

fn tougaard(id: &str, inputs: &[&str], axis: &str) -> Value {
    json!({"id": id, "kind": "tougaard", "inputs": inputs, "energy_axis": axis,
        "parameters": parameters(&[("b", 3.0), ("c", 2.0)])})
}

fn graph(nodes: Vec<Value>, operators: Vec<Value>) -> FitGraphSpec {
    let spec = json!({"schema_version": "0.2", "nodes": nodes, "expr_edges": [],
        "operators": operators});
    serde_json::from_value(spec).expect("a graph")
}

fn values(graph: &FitGraphSpec) -> HashMap<String, f64> {
    let sets = graph.parameter_sets();
    sets.flat_map(|(id, all)| all.iter().map(move |(n, p)| (format!("{id}.{n}"), p.value)))
        .collect()
}

/// `n` points as `float32` holds them.
fn single(from: f64, step: f64, n: usize) -> Vec<f64> {
    let point = |i: usize| f64::from((from + i as f64 * step) as f32);
    (0..n).map(point).collect()
}

/// `graph` with the points of `datasets` and every point evaluated for itself.
fn point_by_point(graph: &FitGraphSpec, datasets: &[&[f64]]) -> FitGraphSpec {
    let mut graph = resolve_operators(graph, datasets)
        .expect("a graph")
        .into_owned();
    for grid in graph.operators.iter_mut().flat_map(|o| &mut o.grids) {
        grid.lattices = 0;
    }
    graph
}

fn lattices(graph: &FitGraphSpec, x: &[f64]) -> usize {
    resolve_operators(graph, &[x]).expect("a graph").operators[0].grids[0].lattices
}

fn path(graph: &FitGraphSpec, x: &[f64]) -> String {
    let graph = resolve_operators(graph, &[x]).expect("a graph");
    operator_runs(&graph)[0].path.clone()
}

/// Every curve of a graph with its points: the model, the columns of the Jacobian and the components.
fn curves(graph: &FitGraphSpec, x: &[f64]) -> Result<Vec<(String, Vec<f64>)>, CoreError> {
    let compiled = CompiledGraph::compile(graph)?;
    let values = values(graph);
    let mut curves = vec![(
        "model".to_owned(),
        evaluate_compiled(&compiled, &values, x)?,
    )];
    let jacobian = jacobian(graph, &values, x)?;
    for (key, column) in compiled.free_keys.iter().zip(jacobian.column_iter()) {
        curves.push((format!("d/d {key}"), column.iter().copied().collect()));
    }
    let components = evaluate_components_compiled(&compiled, &values, x)?;
    curves.extend(components);
    Ok(curves)
}

/// The largest distance of a point from the even grid through the first and the last one.
fn offset(x: &[f64]) -> f64 {
    let step = (x[x.len() - 1] - x[0]) / (x.len() - 1) as f64;
    let grid = |i: usize| x[0] + i as f64 * step;
    let beside = x.iter().enumerate().map(|(i, x)| (x - grid(i)).abs());
    beside.fold(0.0, f64::max)
}

/// The largest distance of the shared lattices from the evaluation of every point for itself, over all curves
/// and as a part of `max|d|·max|F'|`, with the name of that curve. The slope is the steepest chord between
/// neighbours, which is no more than the largest slope. A curve is given 1e-13 of its size for the
/// rounding of its sums.
fn worst(graph: &FitGraphSpec, x: &[f64]) -> (f64, String) {
    let resolved = resolve_operators(graph, &[x]).expect("a graph");
    let got = curves(&resolved, x).expect("curves");
    let expected = curves(&point_by_point(graph, &[x]), x).expect("curves");
    let step = (x[x.len() - 1] - x[0]).abs() / (x.len() - 1) as f64;
    let mut worst = (0.0, String::new());
    for ((name, got), (_, expected)) in got.iter().zip(&expected) {
        let size = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let steps = expected.windows(2).map(|w| (w[1] - w[0]).abs());
        let slope = steps.fold(0.0, f64::max) / step;
        let apart = got.iter().zip(expected).map(|(g, e)| (g - e).abs());
        let apart = apart.fold(
            0.0,
            |m: f64, a| if a.is_nan() { f64::NAN } else { m.max(a) },
        );
        assert!(!apart.is_nan(), "{name}");
        let part = (apart - 1e-13 * size).max(0.0) / (offset(x) * slope).max(f64::MIN_POSITIVE);
        if part > worst.0 {
            worst = (part, name.clone());
        }
    }
    worst
}

/// Graphs with every kind of operator, alone and on each other, with lines of the standard deviation `s` in
/// the middle of `x`.
fn all_operators(x: &[f64], s: f64) -> Vec<(&'static str, FitGraphSpec)> {
    let (low, high) = (x[0].min(x[x.len() - 1]), x[0].max(x[x.len() - 1]));
    let at = |part: f64| low + part * (high - low);
    let step = (high - low) / (x.len() - 1) as f64;
    // A constant has no end, so the integral over it moves with the last point.
    let nodes = || {
        vec![
            line("a", 1.0, at(0.4), s),
            node(
                "b",
                "lorentzian",
                &[("amplitude", 0.6), ("center", at(0.55)), ("sigma", s)],
            ),
            node("flat", "constant", &[("c", 0.3)]),
        ]
    };
    let kernel =
        |kind: &str, all: &[(&str, f64)]| broaden("res", &["a", "b"], kind, 40.0 * step, all);
    let tabulated = json!({"id": "res", "kind": "broaden", "inputs": ["a", "b"],
        "kernel": "tabulated", "table": [1.0, 3.0, 4.0, 2.0, 1.0], "table_step": step,
        "parameters": {}});
    let cases = [
        ("gaussian", vec![kernel("gaussian", &[("sigma", 0.6 * s)])]),
        (
            "lorentzian",
            vec![kernel("lorentzian", &[("gamma", 0.6 * s)])],
        ),
        (
            "voigt",
            vec![kernel("voigt", &[("sigma", 0.5 * s), ("gamma", 0.4 * s)])],
        ),
        ("tabulated", vec![tabulated]),
        (
            "shirley binding",
            vec![shirley("bg", &["a", "flat"], "binding")],
        ),
        (
            "shirley kinetic",
            vec![shirley("bg", &["a", "flat"], "kinetic")],
        ),
        (
            "tougaard binding",
            vec![tougaard("bg", &["a", "flat"], "binding")],
        ),
        (
            "tougaard kinetic",
            vec![tougaard("bg", &["a", "flat"], "kinetic")],
        ),
        (
            "background on a broadened line",
            vec![
                kernel("voigt", &[("sigma", 0.5 * s), ("gamma", 0.4 * s)]),
                shirley("bg", &["res", "flat"], "binding"),
            ],
        ),
        (
            "broadened background",
            vec![
                tougaard("bg", &["a", "flat"], "kinetic"),
                broaden(
                    "res",
                    &["bg"],
                    "gaussian",
                    12.0 * step,
                    &[("sigma", 0.6 * s)],
                ),
            ],
        ),
    ];
    cases
        .map(|(name, operators)| (name, graph(nodes(), operators)))
        .into()
}

/// Points that are taken: `float32`, also moved, few decimals, and offsets up to the limit, rising and falling.
fn almost_even_axes() -> Vec<(&'static str, Vec<f64>)> {
    let decimals = |from: f64, step: f64, n: usize, q: i32| -> Vec<f64> {
        let power = 10.0_f64.powi(q);
        let point = |i: usize| ((from + i as f64 * step) * power).round() / power;
        (0..n).map(point).collect()
    };
    let mut falling = single(280.0, 0.05, 240);
    falling.reverse();
    // The offset in the middle is the largest one.
    let bow = |i: usize| i as f64 * 0.05 + 0.0499 / 256.0 * (i * (239 - i)) as f64 / 14280.0;
    let bow = (0..240).map(bow).collect();
    vec![
        ("float32", single(280.0, 0.05, 240)),
        ("falling", falling),
        ("across zero", single(-6.01, 0.0501, 240)),
        ("negative", single(-712.3, 0.2, 200)),
        ("5 decimals", decimals(0.0, 10.0 / 301.0, 240, 5)),
        ("6 decimals", decimals(280.0, 10.0 / 999.0, 240, 6)),
        (
            "moved float32",
            single(280.0, 0.05, 240).iter().map(|x| x - 285.0).collect(),
        ),
        ("at the limit", wave(-5.0, 0.05, 240, 0.0499 / 256.0)),
        ("at the limit, one side", bow),
    ]
}

/// Every kind of operator on every axis: with five points per width the shared lattices are off by at most 1 % of the
/// change that the offsets of the points make, for the model, each column of the Jacobian and each
/// component. With one point per width they stay below that change.
#[test]
fn shared_lattices_agree_with_every_point_for_itself() {
    for (axis, x) in almost_even_axes() {
        let step = (x[x.len() - 1] - x[0]).abs() / (x.len() - 1) as f64;
        // Five points on the full width of the Gaussian, 2.35 standard deviations.
        for (sigma, allowed) in [(2.13, 0.01), (6.0, 0.01), (0.43, 1.0)] {
            for (name, graph) in all_operators(&x, sigma * step) {
                assert!(lattices(&graph, &x) >= 2, "{axis}, {name}");
                let (part, curve) = worst(&graph, &x);
                assert!(
                    part <= allowed,
                    "{axis}, {name}, {sigma}: {part:e} in {curve}"
                );
            }
        }
    }
}

/// `n` points of an even axis with a wave of the height `by` on it. The offset of a wave through both ends of the axis is
/// its height.
fn wave(from: f64, step: f64, n: usize, by: f64) -> Vec<f64> {
    let turn = |i: usize| (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).sin();
    let point = |i: usize| from + i as f64 * step + by * turn(i);
    (0..n).map(point).collect()
}

/// The path of an axis follows from its largest offset, 1/256 of a step, whatever made it and wherever the axis lies. The
/// others keep a sum for each point.
#[test]
fn the_largest_offset_of_the_points_decides() {
    let graph = |x: &[f64]| {
        let step = (x[x.len() - 1] - x[0]).abs() / (x.len() - 1) as f64;
        let res = broaden("res", &["a"], "gaussian", 4.0 * step, &[("sigma", step)]);
        graph(vec![line("a", 1.0, x[x.len() / 2], 5.0 * step)], vec![res])
    };
    let largest = 0.05 / 256.0;
    let moved = |x: Vec<f64>, by: f64| -> Vec<f64> { x.iter().map(|x| x - by).collect() };
    let falling = |mut x: Vec<f64>| -> Vec<f64> {
        x.reverse();
        x
    };
    let mut cases = vec![
        ("float32", single(280.0, 0.05, 401), true),
        ("moved", moved(single(280.0, 0.05, 401), 285.0), true),
    ];
    for from in [-5.0, 0.0, 280.0, 1e4] {
        let on = |part: f64| wave(from, 0.05, 401, part * largest);
        cases.push(("just inside", on(0.99), true));
        cases.push(("just outside", on(1.01), false));
        cases.push(("falling, just inside", falling(on(0.99)), true));
        cases.push(("falling, just outside", falling(on(1.01)), false));
    }
    for (name, x, shared) in cases {
        let graph = graph(&x);
        assert_eq!(lattices(&graph, &x) >= 2, shared, "{name} from {}", x[0]);
        assert_eq!(path(&graph, &x) != "pointwise", shared, "{name}");
    }
    let even = wave(280.0, 0.05, 401, 0.0);
    assert_eq!(lattices(&graph(&even), &even), 0);
    assert_eq!(path(&graph(&even), &even), "direct");
}

/// Points further beside the grid give the bits of the evaluation of every point for itself, and so
/// do those that a graph without a grid would have.
#[test]
fn uneven_points_keep_their_sums() {
    let x = wave(0.0, 0.05, 150, 1.01 * 0.05 / 256.0);
    for (name, graph) in all_operators(&x, 0.2) {
        assert_eq!(path(&graph, &x), "pointwise", "{name}");
        let resolved = resolve_operators(&graph, &[&x]).expect("a graph");
        let expected = curves(&point_by_point(&graph, &[&x]), &x).expect("curves");
        assert_eq!(curves(&resolved, &x).expect("curves"), expected, "{name}");
    }
}

/// Up to nine points, fewer than a kernel is long: the points of an axis this short are taken for themselves or share
/// lattices, and the values agree.
#[test]
fn a_few_points_are_enough() {
    for n in 2..=9 {
        let x = single(280.03, 0.05, n);
        for (name, graph) in all_operators(&x, 0.11) {
            let (part, curve) = worst(&graph, &x);
            assert!(part <= 0.01, "{n} points, {name}: {part:e} in {curve}");
        }
    }
}

/// A part of the points, as a mask leaves it, and one point alone have the values they have among all
/// others, up to the error of the shared lattices.
#[test]
fn a_part_of_the_points_has_its_values() {
    let x = single(280.0, 0.05, 240);
    let left: Vec<usize> = (0..240)
        .filter(|i| i % 7 != 3 && !(80..95).contains(i))
        .collect();
    let of_left: Vec<f64> = left.iter().map(|&i| x[i]).collect();
    for (name, graph) in all_operators(&x, 0.11) {
        let resolved = resolve_operators(&graph, &[&x]).expect("a graph");
        let compiled = CompiledGraph::compile(&resolved).expect("a graph");
        let at = |x: &[f64]| evaluate_compiled(&compiled, &values(&graph), x).expect("values");
        let all = at(&x);
        let steps = all.windows(2).map(|w| (w[1] - w[0]).abs() / 0.05);
        let allowed = 0.02 * offset(&x) * steps.fold(0.0, f64::max);
        let part = at(&of_left);
        for (&i, value) in left.iter().zip(&part) {
            assert!((value - all[i]).abs() <= allowed, "{name}, point {i}");
        }
        for i in [0, 100, 239] {
            assert!(
                (at(&x[i..=i])[0] - all[i]).abs() <= allowed,
                "{name}, point {i}"
            );
        }
    }
}

/// Datasets with an even, a `float32`, a falling and an uneven axis: each is evaluated by its own points.
#[test]
fn every_dataset_has_its_own_points() {
    let even: Vec<f64> = (0..90).map(|i| 281.0 + 0.0625 * f64::from(i)).collect();
    let mut falling = single(280.0, 0.07, 120);
    falling.reverse();
    let uneven: Vec<f64> = (0..70)
        .map(|i| 280.0 + 0.1 * f64::from(i) + 5e-7 * f64::from(i * (69 - i)))
        .collect();
    let datasets = [&even[..], &single(280.0, 0.05, 150), &falling, &uneven];
    let lines = vec![
        line("a", 1.0, 283.0, 0.3),
        node("flat", "constant", &[("c", 0.3)]),
    ];
    let res = broaden(
        "res",
        &["a"],
        "voigt",
        1.0,
        &[("sigma", 0.2), ("gamma", 0.1)],
    );
    let graph = graph(lines, vec![res, shirley("bg", &["res", "flat"], "kinetic")]);
    let at = |graph: &FitGraphSpec| -> Vec<(String, Vec<f64>)> {
        let mut compiled = CompiledGraph::compile(graph).expect("a graph");
        compiled.dataset_offsets = vec![0];
        for x in &datasets {
            let end = compiled.dataset_offsets.last().expect("an end") + x.len();
            compiled.dataset_offsets.push(end);
        }
        let x = datasets.concat();
        let jacobian = jacobian_compiled(&compiled, &values(graph), &x).expect("a Jacobian");
        let model = evaluate_compiled(&compiled, &values(graph), &x).expect("a model");
        let columns = jacobian.column_iter().map(|c| c.iter().copied().collect());
        let all = compiled.free_keys.iter().cloned().zip(columns);
        all.chain([("model".to_owned(), model)]).collect()
    };
    let resolved = resolve_operators(&graph, &datasets).expect("a graph");
    let paths: Vec<String> = operator_runs(&resolved)
        .iter()
        .map(|r| r.path.clone())
        .collect();
    assert_eq!(paths[..4], ["direct", "direct", "direct", "pointwise"]);
    let (got, expected) = (at(&resolved), at(&point_by_point(&graph, &datasets)));
    let mut first = 0;
    for (dataset, x) in datasets.iter().enumerate() {
        let points = first..first + x.len();
        first = points.end;
        for ((name, got), (_, expected)) in got.iter().zip(&expected) {
            let (got, expected) = (&got[points.clone()], &expected[points.clone()]);
            if [0, 3].contains(&dataset) {
                assert_eq!(got, expected, "dataset {dataset}, {name}");
                continue;
            }
            let step = (x[1] - x[0]).abs();
            let slope = expected.windows(2).map(|w| (w[1] - w[0]).abs() / step);
            let size = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
            let allowed = 0.01 * offset(x) * slope.fold(0.0, f64::max) + 1e-13 * size;
            for (g, e) in got.iter().zip(expected) {
                assert!(
                    (g - e).abs() <= allowed,
                    "dataset {dataset}, {name}: {g:e} {e:e}"
                );
            }
        }
    }
}

/// Every model with one coordinate, its place on a point of the axis, where a jump or a kink of it falls between the
/// offsets of the points: the shared lattices keep to the bound.
#[test]
fn every_model_keeps_to_the_bound() {
    let x = single(-3.0, 0.05, 160);
    let on_a_point = x[80];
    let models: Vec<(&str, Vec<(&str, f64)>)> = vec![
        (
            "split_gaussian",
            vec![("center", on_a_point), ("sigma_l", 0.2), ("sigma_r", 0.5)],
        ),
        (
            "split_pearson7",
            vec![
                ("center", on_a_point),
                ("sigma_l", 0.2),
                ("sigma_r", 0.5),
                ("m_l", 1.5),
                ("m_r", 4.0),
            ],
        ),
        (
            "irf_exp",
            vec![("center", on_a_point), ("sigma", 0.0), ("tau", 0.8)],
        ),
        (
            "irf_exp",
            vec![("center", on_a_point), ("sigma", 0.2), ("tau", 0.8)],
        ),
        (
            "exp_conv_exp",
            vec![("center", on_a_point), ("lam1", 1.0), ("lam2", 3.0)],
        ),
        (
            "exp_conv_exp_step",
            vec![("center", on_a_point), ("lam1", 1.0), ("lam2", 3.0)],
        ),
        ("tauc", vec![("e_gap", on_a_point), ("exponent", 0.5)]),
        ("tauc", vec![("e_gap", on_a_point), ("exponent", 1.0)]),
        ("tauc", vec![("e_gap", on_a_point), ("exponent", 2.0)]),
        ("tauc", vec![("e_gap", on_a_point), ("exponent", 2.5)]),
        ("kww", vec![("tau", 1.0), ("beta", 0.6)]),
        ("kww", vec![("tau", 1.0), ("beta", 1.0)]),
        ("hill", vec![("x_half", 1.0), ("n", 1.0)]),
        ("hill", vec![("x_half", 1.0), ("n", 3.0)]),
        (
            "doniach_sunjic",
            vec![("center", on_a_point), ("sigma", 0.2), ("gamma", 0.1)],
        ),
        (
            "skewed_gaussian",
            vec![("center", on_a_point), ("sigma", 0.3), ("gamma", 2.0)],
        ),
        ("erfc_step", vec![("center", on_a_point), ("sigma", 0.3)]),
    ];
    for (model, mut all) in models {
        all.push(("amplitude", 1.3));
        for (what, operator) in [
            (
                "broaden",
                broaden("o", &["f"], "gaussian", 0.6, &[("sigma", 0.12)]),
            ),
            ("shirley", shirley("o", &["f"], "kinetic")),
        ] {
            let graph = graph(vec![node("f", model, &all)], vec![operator]);
            assert!(lattices(&graph, &x) >= 2);
            let (part, curve) = worst(&graph, &x);
            assert!(
                part <= 0.01,
                "{what} on {model} {all:?}: {part:e} in {curve}"
            );
        }
    }
}

/// Close to a place with an unbounded slope no chord is taken, also when no lattice passes it: up to 16 times the range of the
/// offsets every point is taken for itself.
#[test]
fn a_steep_place_is_kept_clear() {
    let x = single(280.0, 0.05, 160);
    let step = (x[159] - x[0]) / 159.0;
    let offsets = x.iter().enumerate();
    let offsets: Vec<f64> = offsets.map(|(i, at)| at - x[0] - i as f64 * step).collect();
    let high = offsets.iter().copied().fold(f64::MIN, f64::max);
    let low = offsets.iter().copied().fold(f64::MAX, f64::min);
    for (ranges, alone) in [(1.0, true), (15.0, true), (17.0, false)] {
        let gap = x[0] + 70.0 * step + high + ranges * (high - low);
        let all = [("amplitude", 1.3), ("e_gap", gap), ("exponent", 0.5)];
        let res = broaden("o", &["f"], "gaussian", 0.6, &[("sigma", 0.12)]);
        let graph = graph(vec![node("f", "tauc", &all)], vec![res]);
        let resolved = resolve_operators(&graph, &[&x]).expect("a graph");
        let got = curves(&resolved, &x).expect("curves");
        let expected = curves(&point_by_point(&graph, &[&x]), &x).expect("curves");
        assert_eq!(got == expected, alone, "{ranges}");
    }
}

/// A curve whose domain ends just before the first point: a shared lattice that starts beyond that end would read no
/// number there, so every point is taken for itself.
#[test]
fn the_end_of_a_domain_beside_a_point_is_not_crossed() {
    let x = single(3.0, 0.0501, 160);
    let end = x[0] - 0.05 * EPS32 * x[159];
    for (model, all) in [
        ("logarithmic", vec![("amplitude", 1.0), ("x_off", -end)]),
        (
            "power_law_offset",
            vec![("amplitude", 1.0), ("offset", -end), ("shape", 2.0)],
        ),
    ] {
        let graph = graph(
            vec![node("f", model, &all)],
            vec![shirley("o", &["f"], "kinetic")],
        );
        assert!(lattices(&graph, &x) >= 2);
        assert_eq!(worst(&graph, &x), (0.0, String::new()), "{model}");
    }
}

/// An onset held on a point: the points whose lattice passes it before, on and after it are kept apart, so the
/// jump stays a jump. The place moves by a tenth of the rounding at a time across all of them.
#[test]
fn no_chord_crosses_an_onset() {
    let x = single(-5.0, 0.01, 1000);
    for k in -12..=12 {
        let center = x[500] + f64::from(k) * 0.1 * EPS32 * 5.0;
        let decay = [
            ("amplitude", 1.0),
            ("center", center),
            ("sigma", 0.0),
            ("tau", 0.9),
        ];
        let res = broaden("res", &["d"], "gaussian", 0.2, &[("sigma", 0.04)]);
        let graph = graph(vec![node("d", "irf_exp", &decay)], vec![res]);
        let (part, curve) = worst(&graph, &x);
        assert!(part <= 0.01, "{k}: {part:e} in {curve}");
    }
}

/// The centre of a split line that is tied to a free parameter moves too, and its derivative has the same kink.
#[test]
fn a_tied_centre_has_its_kink() {
    let x = single(280.0, 0.05, 160);
    let all = [
        ("amplitude", 1.0),
        ("center", x[80]),
        ("sigma_l", 0.2),
        ("sigma_r", 0.6),
    ];
    let mut split = node("f", "split_gaussian", &all);
    split["parameters"]["center"]["expr"] = json!("a.center");
    let res = broaden("res", &["f"], "gaussian", 0.6, &[("sigma", 0.12)]);
    let graph = graph(vec![line("a", 0.0, x[80], 0.3), split], vec![res]);
    let (part, curve) = worst(&graph, &x);
    assert!(part <= 0.01, "{part:e} in {curve}");
}

/// An onset on a point needs up to six lattices. Where the limit on read values leaves two, every point is taken for
/// itself.
#[test]
fn an_onset_beyond_the_limit_is_taken_point_by_point() {
    let x = single(-5.0, 0.0501, 200);
    let decay = [
        ("amplitude", 1.0),
        ("center", x[80]),
        ("sigma", 0.0),
        ("tau", 0.9),
    ];
    let res = broaden("res", &["d"], "gaussian", 0.4, &[("sigma", 0.1)]);
    let graph = graph(vec![node("d", "irf_exp", &decay)], vec![res]);
    let expected = curves(&point_by_point(&graph, &[&x]), &x).expect("curves");
    for (lattices, same) in [(2, true), (4, true), (6, false), (8, false)] {
        let mut graph = resolve_operators(&graph, &[&x])
            .expect("a graph")
            .into_owned();
        graph.operators[0].grids[0].lattices = lattices;
        assert_eq!(
            curves(&graph, &x).expect("curves") == expected,
            same,
            "{lattices}"
        );
    }
}

/// A measured curve below an operator, on the axis of the data and on an even one, with a held and with a free
/// shift, whose derivative has a kink at every point of the table.
#[test]
fn a_measured_curve_keeps_to_the_bound() {
    let x = single(280.0, 0.05, 160);
    let wide: Vec<f64> = single(278.0, 0.05, 240);
    let even: Vec<f64> = (0..240).map(|i| 278.0 + 0.05 * f64::from(i)).collect();
    for (name, at) in [("the axis of the data", wide), ("an even axis", even)] {
        let y: Vec<f64> = at
            .iter()
            .map(|x| (-0.5 * ((x - 284.0) / 0.3).powi(2)).exp())
            .collect();
        for free in [false, true] {
            let res = broaden("res", &["t"], "gaussian", 0.6, &[("sigma", 0.12)]);
            let graph = graph(vec![table("t", &at, &y, free, false)], vec![res]);
            let (part, curve) = worst(&graph, &x);
            assert!(part <= 0.01, "{name}, free {free}: {part:e} in {curve}");
        }
    }
}

/// The table of a curve ends where the points read it last, and a little earlier. The shared lattices take and refuse
/// the same tables as the evaluation of every point for itself, with the same words.
#[test]
fn a_table_that_just_covers_the_points_is_enough() {
    let mut falling = single(280.0, 0.05, 90);
    falling.reverse();
    let mut taken = 0;
    for x in [single(280.0, 0.05, 90), single(-2.013, 0.0501, 90), falling] {
        for operator in [
            shirley("o", &["t"], "binding"),
            shirley("o", &["t"], "kinetic"),
            broaden("o", &["t"], "gaussian", 0.31, &[("sigma", 0.1)]),
        ] {
            let with = |low: f64, high: f64| {
                let at: Vec<f64> = (0..=60)
                    .map(|i| low + (high - low) * f64::from(i) / 60.0)
                    .collect();
                let y: Vec<f64> = at.iter().map(|x| 1.0 + (x - low).sin()).collect();
                graph(
                    vec![table("t", &at, &y, false, false)],
                    vec![operator.clone()],
                )
            };
            let wide = with(-1e4, 1e4);
            let resolved = resolve_operators(&wide, &[&x]).expect("a graph");
            let (low, high) = coordinates_read(&resolved, 0, 0, &x).expect("points");
            for (inside_low, inside_high) in [(0.0, 0.0), (1e-9, 0.0), (0.0, 1e-9), (2e-5, 2e-5)] {
                let graph = with(low + inside_low, high - inside_high);
                let resolved = resolve_operators(&graph, &[&x]).expect("a graph");
                let got = curves(&resolved, &x);
                match curves(&point_by_point(&graph, &[&x]), &x) {
                    Ok(_) => {
                        assert!(
                            got.is_ok(),
                            "{}",
                            got.err().map(|e| e.to_string()).unwrap_or_default()
                        );
                        let (part, curve) = worst(&graph, &x);
                        assert!(part <= 0.01, "{part:e} in {curve}");
                        taken += 1;
                    }
                    Err(refused) => {
                        assert_eq!(got.err().map(|e| e.to_string()), Some(refused.to_string()));
                    }
                }
            }
        }
    }
    assert_eq!(
        taken, 9,
        "the tables that cover all places, one per operator and axis"
    );
}

/// More lattices than two are taken as far as the limit on read values allows.
#[test]
fn the_lattices_stay_within_the_limit() {
    let x = single(280.0, 0.05, 4000);
    let with = |half: f64| {
        let decay = [
            ("amplitude", 1.0),
            ("center", 300.0),
            ("sigma", 0.0),
            ("tau", 0.9),
        ];
        let res = broaden("res", &["d"], "gaussian", half * 0.05, &[("sigma", 0.1)]);
        graph(vec![node("d", "irf_exp", &decay)], vec![res])
    };
    // An operator with 5 values at a point of its input, where the graph has 7: two lattices may read
    // 32·7·4000 values, so the input may be 22.4 times as long as the data.
    assert_eq!(lattices(&with(20.4), &x), 8);
    for (half, expected) in [(9_000.0, 8), (11_000.0, 6), (20_000.0, 4), (42_700.0, 2)] {
        assert_eq!(lattices(&with(half + 0.5), &x), expected, "{half}");
    }
    assert!(resolve_operators(&with(42_900.0), &[&x]).is_err());
}

/// The model and its Jacobian for three lines with a Voigt resolution and a Shirley background, 10 times on 400 points
/// and for five lines 10 times on 1000, all stored as `float32`. With a sum for every point this takes minutes in a
/// build without optimisation.
#[test]
fn rounded_points_are_not_slow() {
    let start = Instant::now();
    for (lines, n) in [(3, 400), (5, 1000)] {
        let x = single(280.0, 0.05, n);
        let span = 0.05 * n as f64;
        let ids: Vec<String> = (0..lines).map(|i| format!("g{i}")).collect();
        let center = |i: usize| 280.0 + span * (i + 1) as f64 / (lines + 1) as f64;
        let nodes = ids
            .iter()
            .enumerate()
            .map(|(i, id)| line(id, 1.0, center(i), 0.6));
        let ids: Vec<&str> = ids.iter().map(String::as_str).collect();
        let res = broaden(
            "res",
            &ids,
            "voigt",
            span,
            &[("sigma", 0.3), ("gamma", 0.2)],
        );
        let graph = graph(
            nodes.collect(),
            vec![res, shirley("bg", &["res"], "binding")],
        );
        let resolved = resolve_operators(&graph, &[&x]).expect("a graph");
        for _ in 0..10 {
            curves(&resolved, &x).expect("curves");
        }
    }
    let taken = start.elapsed();
    assert!(taken < Duration::from_secs(20), "{taken:?}");
}
