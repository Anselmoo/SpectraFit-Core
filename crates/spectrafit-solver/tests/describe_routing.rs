//! `describe` names the solver the fit then runs, and evaluates no model to do so.

use std::time::Instant;

use serde_json::{json, Value};
use spectrafit_solver::{describe, fit, DataShape};
use spectrafit_types::{
    DescriptionSpec, FitGraphSpec, FitOptionsSpec, JacobianMode, MeasurementSpec, NamedGraph,
};

fn param(value: f64) -> Value {
    json!({"value": value, "min": null, "max": null, "vary": true})
}

fn peak(id: &str, center: f64) -> Value {
    json!({"id": id, "model_type": "gaussian", "parameters": {
        "amplitude": param(2.0), "center": param(center), "sigma": param(0.8)}})
}

fn with(mut node: Value, name: &str, field: &str, value: Value) -> Value {
    node["parameters"][name][field] = value;
    node
}

fn scoped(mut node: Value, dataset: usize) -> Value {
    node["dataset_index"] = json!(dataset);
    node
}

/// Name, nodes, datasets, coordinates per point, finite differences, solver `auto` takes.
type Case = (&'static str, Vec<Value>, usize, usize, bool, &'static str);

fn cases() -> Vec<Case> {
    let many = (0..50).map(|i| peak(&format!("p{}", 49 - i), f64::from(i) - 24.5));
    let bounded = with(peak("g", 0.3), "center", "min", json!(-1.0));
    let fixed = with(peak("g", 0.3), "center", "vary", json!(false));
    let tied = with(peak("a", 2.0), "sigma", "expr", json!("z.sigma"));
    let linear = json!({"id": "a", "model_type": "linear", "parameters": {
        "slope": param(0.1), "intercept": param(0.2)}});
    let surface = json!({"id": "s", "model_type": "gaussian2d", "parameters": {
        "amplitude": param(2.0), "center_x": param(0.1), "center_y": param(-0.2),
        "sigma_x": param(0.9), "sigma_y": param(0.7)}});
    vec![
        ("one", vec![peak("g", 0.3)], 1, 1, false, "varpro"),
        ("fifty", many.collect(), 1, 1, false, "varpro"),
        (
            "linear",
            vec![peak("z", 0.3), linear],
            1,
            1,
            false,
            "varpro",
        ),
        ("tied", vec![peak("z", 0.3), tied], 1, 1, false, "trf"),
        (
            "two datasets",
            vec![peak("s", 0.3), scoped(peak("b", 2.0), 1)],
            2,
            1,
            false,
            "trf",
        ),
        ("surface", vec![surface], 1, 2, false, "trf"),
        (
            "separable",
            vec![peak("z", -1.5), peak("a", 1.5)],
            1,
            1,
            false,
            "varpro",
        ),
        ("bounded", vec![bounded], 1, 1, false, "trf"),
        ("fixed", vec![fixed], 1, 1, false, "varpro"),
        ("differences", vec![peak("g", 0.3)], 1, 1, true, "trf"),
    ]
}

fn graph(nodes: &[Value]) -> FitGraphSpec {
    serde_json::from_value(json!({"schema_version": "0.1", "nodes": nodes})).expect("a graph")
}

fn options(solver: &str, differences: bool) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.into(),
        max_iterations: 20,
        jacobian: if differences {
            JacobianMode::FiniteDifference
        } else {
            JacobianMode::Analytic
        },
        ..FitOptionsSpec::default()
    }
}

/// 400 points per dataset: three peaks that no graph above fits exactly.
fn data(datasets: usize, n_dims: usize) -> Vec<MeasurementSpec> {
    let grid = |i: usize| match n_dims {
        1 => vec![-5.0 + 0.025 * i as f64],
        _ => vec![-3.0 + 0.3 * (i % 20) as f64, -3.0 + 0.3 * (i / 20) as f64],
    };
    let height = |p: &[f64]| {
        let r2 = |c: f64| p.iter().map(|x| (x - c) * (x - c)).sum::<f64>();
        [-1.4, 0.35, 1.6].map(|c| (-r2(c)).exp()).iter().sum()
    };
    let one = MeasurementSpec {
        schema_version: None,
        x: (0..n_dims)
            .map(|d| (0..400).map(|i| grid(i)[d]).collect())
            .collect(),
        y: (0..400).map(|i| height(&grid(i))).collect(),
        sigma: None,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    };
    vec![one; datasets]
}

fn plan(graph: &FitGraphSpec, sizes: &[usize], options: &FitOptionsSpec) -> DescriptionSpec {
    let named = NamedGraph {
        graph: graph.clone(),
        unknown_models: Vec::new(),
    };
    let shape = DataShape {
        has_noise: &[],
        sizes,
        n_dims: None,
        has_sigma: &vec![false; sizes.len()],
    };
    describe(&named, &shape, options).expect("a description")
}

fn result(graph: &FitGraphSpec, data: &[MeasurementSpec], options: &FitOptionsSpec) -> Value {
    let result = fit(graph, data.to_vec(), options).expect("the fit runs");
    serde_json::to_value(&result).expect("JSON")
}

#[test]
fn describe_agrees_with_dispatch_on_10_graphs() {
    let cases = cases();
    assert_eq!(cases.len(), 10);
    for (name, nodes, datasets, n_dims, differences, expected) in cases {
        let graph = graph(&nodes);
        let data = data(datasets, n_dims);
        let sizes: Vec<usize> = data.iter().map(|d| d.y.len()).collect();
        let auto = options("auto", differences);
        let plan = plan(&graph, &sizes, &auto);
        assert_eq!(plan.solver.as_deref(), Some(expected), "{name}: {plan:?}");
        let ran = result(&graph, &data, &auto);
        let named = result(&graph, &data, &options(expected, differences));
        assert_eq!(ran, named, "{name}: auto did not run {expected}");
        if expected == "varpro" {
            let other = result(&graph, &data, &options("trf", differences));
            assert_ne!(ran, other, "{name}: the solvers cannot be told apart here");
        }
        assert_eq!(
            json!(plan.free_order),
            ran["covariance_param_order"],
            "{name}"
        );
        assert_eq!(json!(plan.dof), ran["dof"], "{name}");
    }
}

/// The time is limited in an optimised build only. That no model is evaluated shows in the
/// number of points: 10^12 of them take no longer than 2000.
#[test]
fn describe_timing() {
    let nodes: Vec<Value> = (0..50)
        .map(|i| peak(&format!("p{i}"), f64::from(i)))
        .collect();
    let graph = graph(&nodes);
    let options = options("auto", false);
    let cpu = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let cpu = cpu.lines().find_map(|l| l.strip_prefix("model name"));
    println!(
        "machine: {} {}, {} threads, {}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        std::thread::available_parallelism().map_or(0, usize::from),
        cpu.unwrap_or("unknown processor")
            .trim_start_matches([' ', '\t', ':'])
    );
    for points in [2000, 1_000_000_000_000] {
        let start = Instant::now();
        for _ in 0..200 {
            let plan = plan(&graph, &[points], &options);
            assert_eq!(plan.free_order.len(), 150);
        }
        let mean = start.elapsed().as_secs_f64() / 200.0;
        println!("{points} points: {:.3} ms per call", mean * 1e3);
        if !cfg!(debug_assertions) {
            assert!(mean < 0.01, "{points} points: {mean} s per call");
        }
    }
}
