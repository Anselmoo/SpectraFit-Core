//! Fits of graphs with a `kinetic_ode` node, whose curve is the solution of rate equations. Needs the
//! solver: `cargo test -p spectrafit-solver --features ode`.

use std::collections::HashMap;

use serde_json::{json, Value};
use spectrafit_graph::{
    evaluate, evaluate_compiled, evaluate_components_compiled, jacobian_compiled, CompiledGraph,
};
use spectrafit_models::kinetic_ode::solves_on_this_thread;
use spectrafit_solver::fit;
use spectrafit_types::{
    CoreError, FitGraphSpec, FitOptionsSpec, FitResultSpec, JacobianMode, JacobianStorage,
    MeasurementSpec,
};

fn parameter(value: f64, vary: bool) -> Value {
    json!({"value": value, "min": null, "max": null, "vary": vary})
}

fn at_least(value: f64, min: f64) -> Value {
    json!({"value": value, "min": min, "max": null, "vary": true})
}

/// A species that turns into a second, of which two vanish together, at 1.2 times the true rates when
/// `start` is 1.2.
fn node(id: &str, start: f64) -> Value {
    json!({"id": id, "model_type": "kinetic_ode", "parameters": {
        "amplitude_0": parameter(2.0 * start, true),
        "amplitude_1": parameter(-start, true),
        "k_0_1": at_least(1.5 * start, 0.0),
        "k_1_1_to": at_least(0.4 * start, 0.0),
        "population_0": parameter(1.0, false),
        "population_1": parameter(0.0, false),
        "center": parameter(0.3, false),
        "rtol": parameter(1e-10, false),
        "atol": parameter(1e-13, false),
    }})
}

fn graph_of(nodes: Vec<Value>, more: Value) -> FitGraphSpec {
    let mut spec = json!({"schema_version": "0.1", "nodes": nodes, "expr_edges": []});
    let fields = more.as_object().expect("fields").clone();
    spec.as_object_mut().expect("a graph").extend(fields);
    serde_json::from_value(spec).expect("a graph")
}

fn values(graph: &FitGraphSpec) -> HashMap<String, f64> {
    let nodes = graph.parameter_sets();
    let of_node = nodes.flat_map(|(id, parameters)| {
        parameters
            .iter()
            .map(move |(name, p)| (format!("{id}.{name}"), p.value))
    });
    of_node.collect()
}

/// The curve of `graph` at its stated values on `n` points from −1 to 9, with a small ripple.
fn data(graph: &FitGraphSpec, n: usize) -> MeasurementSpec {
    let x: Vec<f64> = (0..n)
        .map(|i| -1.0 + 10.0 * i as f64 / (n - 1) as f64)
        .collect();
    let y = evaluate(graph, &values(graph), &x).expect("evaluates");
    let ripple = |(i, y): (usize, f64)| y + 1e-3 * (i as f64 * 2.399).sin();
    MeasurementSpec {
        schema_version: None,
        x: vec![x],
        y: y.into_iter().enumerate().map(ripple).collect(),
        sigma: Some(vec![1e-3; n]),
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

const TRUTH: [(&str, f64); 4] = [
    ("amplitude_0", 2.0),
    ("amplitude_1", -1.0),
    ("k_0_1", 1.5),
    ("k_1_1_to", 0.4),
];

fn assert_truth(result: &FitResultSpec, node: &str, far: f64) {
    assert!(result.success, "{}", result.message);
    for (name, truth) in TRUTH {
        let got = result.parameters[&format!("{node}.{name}")].value;
        assert!(
            (got - truth).abs() < far * truth.abs(),
            "{node}.{name}: {got}"
        );
    }
}

fn alone(start: f64) -> FitGraphSpec {
    graph_of(vec![node("s", start)], json!({}))
}

fn refusal(result: Result<FitResultSpec, CoreError>) -> (String, String) {
    let error = result.expect_err("refused");
    (error.kind().to_owned(), error.to_string())
}

/// One solve per residual and one per Jacobian, whatever the number of points and parameters. A
/// curve asked for in blocks or a difference quotient would take several.
#[test]
fn a_fit_solves_once_per_evaluation() {
    let truth = alone(1.0);
    // More points than fit into one block of the executor.
    let data = data(&truth, 700);
    let before = solves_on_this_thread();
    let result = fit(&alone(1.2), vec![data], &options("trf")).expect("fits");
    let solves = solves_on_this_thread() - before;
    assert_truth(&result, "s", 0.01);
    let evaluations = result.n_func_evals.expect("counted") + result.n_jac_evals.expect("counted");
    let evaluations = evaluations as usize;
    // Around the loop: the curve at the start and at the end, each also by component, the covariance,
    // and the checks of the end point.
    println!("{solves} solves, {evaluations} evaluations");
    assert!(solves >= evaluations, "{solves} {evaluations}");
    assert!(solves <= evaluations + 8, "{solves} {evaluations}");
    assert!(evaluations <= 40, "{evaluations}");
}

/// Every way to evaluate a graph takes one solve per node, with several datasets and a tie too.
#[test]
fn every_evaluation_of_a_graph_is_one_solve() {
    let mut second = node("t", 1.1);
    second["dataset_index"] = json!(1);
    let line =
        json!({"id": "bg", "model_type": "constant", "parameters": {"c": parameter(0.2, true)}});
    let tie = json!({"expr_edges": [
        {"target_node": "t", "target_param": "k_0_1", "expression": "s.k_0_1 * 1.1"}]});
    let graph = graph_of(vec![node("s", 1.0), second, line], tie);
    let mut cg = CompiledGraph::compile(&graph).expect("compiles");
    cg.dataset_offsets = vec![0, 600, 1200];
    let once: Vec<f64> = (0..600).map(|i| -1.0 + 0.015 * f64::from(i)).collect();
    let x = [&once[..], &once[..]].concat();
    let flat = values(&graph);
    let counted = |run: &dyn Fn()| {
        let before = solves_on_this_thread();
        run();
        solves_on_this_thread() - before
    };
    let curve = counted(&|| {
        evaluate_compiled(&cg, &flat, &x).expect("evaluates");
    });
    let parts = counted(&|| {
        evaluate_components_compiled(&cg, &flat, &x).expect("evaluates");
    });
    let jacobian = counted(&|| {
        jacobian_compiled(&cg, &flat, &x).expect("differentiates");
    });
    assert_eq!((curve, parts, jacobian), (2, 2, 2));
    // The node of one dataset adds nothing to the other, and the parts add up to the curve.
    let parts = evaluate_components_compiled(&cg, &flat, &x).expect("evaluates");
    assert!(parts["t"][..600].iter().all(|v| *v == 0.0));
    let curve = evaluate_compiled(&cg, &flat, &x).expect("evaluates");
    for (i, value) in curve.iter().enumerate() {
        let sum = parts["s"][i] + parts["t"][i] + parts["bg"][i];
        assert!((value - sum).abs() < 1e-14, "{i}: {value} {sum}");
    }
}

/// The solvers that step from residuals and Jacobians take the node as any other.
#[test]
fn every_joint_solver_fits_the_node() {
    let truth = alone(1.0);
    for solver in [
        "auto",
        "trf",
        "lm",
        "lm-legacy",
        "geodesic",
        "dogleg",
        "newton-cg",
        "irls:huber",
    ] {
        let result = fit(&alone(1.2), vec![data(&truth, 120)], &options(solver));
        let result = result.unwrap_or_else(|e| panic!("{solver}: {e}"));
        assert_truth(&result, "s", 0.01);
        assert!(result.parameters["s.k_1_1_to"].stderr.is_some(), "{solver}");
    }
}

/// What the node cannot honour is refused before anything is solved.
#[test]
fn a_solver_that_cannot_take_the_node_says_so() {
    let data = data(&alone(1.0), 60);
    let before = solves_on_this_thread();
    let run = |options: &FitOptionsSpec| refusal(fit(&alone(1.2), vec![data.clone()], options));
    for solver in ["varpro", "nnls"] {
        let (kind, message) = run(&options(solver));
        assert_eq!(kind, "unsupported_by_solver", "{solver}: {message}");
    }
    for solver in ["auto", "trf", "varpro"] {
        let by_difference = FitOptionsSpec {
            jacobian: JacobianMode::FiniteDifference,
            ..options(solver)
        };
        let (kind, message) = run(&by_difference);
        assert_eq!(kind, "unsupported_by_solver", "{solver}");
        assert!(
            message.contains("node 's'") && message.contains("analytic"),
            "{message}"
        );
    }
    for jacobian_mode in [JacobianStorage::Chunked, JacobianStorage::BlockArrow] {
        let in_parts = FitOptionsSpec {
            jacobian_mode,
            ..options("trf")
        };
        let (kind, message) = run(&in_parts);
        assert_eq!(kind, "unsupported_by_solver", "{message}");
        assert!(message.contains("a kinetic_ode node"), "{message}");
    }
    let mut loose = alone(1.2);
    let rtol = loose.nodes[0].parameters.get_mut("rtol").expect("rtol");
    rtol.value = 0.0;
    let (kind, message) = refusal(fit(&loose, vec![data.clone()], &options("trf")));
    assert_eq!(kind, "invalid_option", "{message}");
    assert!(
        message.contains("node 's'") && message.contains("rtol is 0"),
        "{message}"
    );
    let mut varied = alone(1.2);
    varied.nodes[0]
        .parameters
        .get_mut("atol")
        .expect("atol")
        .vary = true;
    assert_eq!(
        refusal(fit(&varied, vec![data], &options("trf"))).0,
        "invalid_option"
    );
    assert_eq!(solves_on_this_thread(), before);
}

/// `n = 1/(1 − k·t)`: with `k` from 0.2 on, the population is infinite inside the data.
fn growth(k: f64) -> FitGraphSpec {
    let node = json!({"id": "g", "model_type": "kinetic_ode", "parameters": {
        "amplitude_0": parameter(1.0, false),
        "k_0_0_to_0_0_0": parameter(k, true),
        "population_0": parameter(1.0, false),
        "center": parameter(0.0, false),
        "rtol": parameter(1e-10, false),
        "atol": parameter(1e-13, false),
    }});
    graph_of(vec![node], json!({}))
}

fn growth_data() -> MeasurementSpec {
    let x: Vec<f64> = (0..50).map(|i| 0.1 * f64::from(i)).collect();
    MeasurementSpec {
        schema_version: None,
        y: x.iter().map(|t| 1.0 / (1.0 - 0.19 * t)).collect(),
        x: vec![x],
        sigma: Some(vec![1e-3; 50]),
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

/// A start without a solution is an error that names the node; a trial without one is a step the fit
/// does not take.
#[test]
fn a_step_to_equations_without_a_solution_is_rejected() {
    let (kind, message) = refusal(fit(&growth(0.5), vec![growth_data()], &options("trf")));
    assert_eq!(kind, "ode_not_solved", "{message}");
    assert!(message.contains("node 'g'"), "{message}");
    // From 0.01 the first step goes far beyond 0.2.
    for solver in ["trf", "lm", "lm-legacy", "geodesic", "dogleg", "newton-cg"] {
        let result = fit(&growth(0.01), vec![growth_data()], &options(solver));
        let result = result.unwrap_or_else(|e| panic!("{solver}: {e}"));
        let k = result.parameters["g.k_0_0_to_0_0_0"].value;
        assert!(k < 0.2041, "{solver}: {k}");
        assert!(result.best_fit.iter().all(|v| v.is_finite()), "{solver}");
        if result.success {
            assert!((k - 0.19).abs() < 1e-6, "{solver}: {k}");
        } else {
            println!("{solver}: {k} {}", result.message);
        }
    }
}

/// The search over a box passes over the points without a solution.
#[test]
fn the_global_search_passes_over_equations_without_a_solution() {
    let mut graph = growth(0.1);
    let k = graph.nodes[0]
        .parameters
        .get_mut("k_0_0_to_0_0_0")
        .expect("k");
    (k.min, k.max) = (0.0, 0.4);
    let result = fit(&graph, vec![growth_data()], &options("global")).expect("fits");
    let k = result.parameters["g.k_0_0_to_0_0_0"].value;
    assert!((k - 0.19).abs() < 1e-5, "{k} {}", result.message);
}

/// An instrument response, two datasets that share a rate, a tie and a mask.
#[test]
fn the_node_combines_with_operators_datasets_ties_and_masks() {
    let broaden = |start: f64| {
        let spec = json!({"schema_version": "0.2", "operators": [
            {"id": "irf", "kind": "broaden", "inputs": ["s"], "kernel": "gaussian",
             "parameters": {"sigma": parameter(0.15 * start, true)}}]});
        graph_of(vec![node("s", start)], spec)
    };
    let x: Vec<f64> = (0..200).map(|i| -1.0 + 0.05 * f64::from(i)).collect();
    let exact = broaden(1.0);
    let resolved = spectrafit_graph::resolve_operators(&exact, &[&x]).expect("a grid");
    let mut measured = data(&alone(1.0), 200);
    let truth = values(&exact);
    measured.y = evaluate(&resolved, &truth, &x).expect("evaluates");
    measured.x = vec![x];
    let result = fit(&broaden(1.1), vec![measured], &options("trf")).expect("fits");
    assert_truth(&result, "s", 1e-4);
    assert!((result.parameters["irf.sigma"].value - 0.15).abs() < 1e-5);

    let two = |start: f64| {
        let (mut a, mut b) = (node("a", start), node("b", start));
        (a["dataset_index"], b["dataset_index"]) = (json!(0), json!(1));
        let ties = ["k_0_1", "k_1_1_to"].map(|name| {
            json!({"target_node": "b", "target_param": name, "expression": format!("a.{name}")})
        });
        graph_of(vec![a, b], json!({"expr_edges": ties}))
    };
    let mut first = data(&alone(1.0), 90);
    // A point the fit does not look at.
    first.y[40] = 1e6;
    first.mask = Some((0..90).map(|i| i == 40).collect());
    let result = fit(
        &two(1.2),
        vec![first, data(&alone(1.0), 70)],
        &options("trf"),
    );
    let result = result.expect("fits");
    assert_truth(&result, "a", 0.01);
    assert_truth(&result, "b", 0.01);
    assert!(result.best_fit[40].abs() < 3.0);
}

/// On an axis stored as `float32` the points behind an instrument response share a few solves, with the onset on a point
/// and between two. The curve is that of a solve for every point, up to the tolerance of the solves.
#[test]
fn points_beside_a_grid_share_solves() {
    let x: Vec<f64> = (0..200)
        .map(|i| f64::from((-1.0 + 0.0501 * f64::from(i)) as f32))
        .collect();
    for center in [x[20], x[20] + 0.02] {
        let mut s = node("s", 1.0);
        s["parameters"]["center"]["value"] = json!(center);
        let spec = json!({"schema_version": "0.2", "operators": [
            {"id": "irf", "kind": "broaden", "inputs": ["s"], "kernel": "gaussian",
             "parameters": {"sigma": parameter(0.15, false)}}]});
        let graph = graph_of(vec![s], spec);
        let resolved = spectrafit_graph::resolve_operators(&graph, &[&x]).expect("a grid");
        let mut alone = resolved.clone().into_owned();
        assert!(alone.operators[0].grids[0].lattices >= 2);
        alone.operators[0].grids[0].lattices = 0;
        let got = evaluate(&resolved, &values(&graph), &x).expect("evaluates");
        let expected = evaluate(&alone, &values(&graph), &x).expect("evaluates");
        let largest = expected.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
        let apart = got.iter().zip(&expected).map(|(g, e)| (g - e).abs());
        let apart = apart.fold(0.0, f64::max);
        assert!(
            apart <= 1e-8 * largest,
            "{center}: {apart:e} of {largest:e}"
        );
    }
}

/// The result states what each node was solved with, also a tolerance that nodes share, and no
/// other fit has the field.
#[test]
fn the_result_states_the_solver_and_the_tolerances() {
    let mut second = node("t", 1.0);
    second["dataset_index"] = json!(1);
    second["parameters"]
        .as_object_mut()
        .expect("parameters")
        .remove("rtol");
    second["shared"] = json!({"rtol": "tolerance"});
    let graph = graph_of(
        vec![node("s", 1.0), second],
        json!({"schema_version": "0.2", "parameters": {"tolerance": parameter(1e-9, false)}}),
    );
    let data = vec![data(&alone(1.0), 60), data(&alone(1.0), 60)];
    let result = fit(&graph, data.clone(), &options("trf")).expect("fits");
    let stated: Vec<_> = result
        .ode_solves
        .iter()
        .map(|s| (s.node.as_str(), s.solver.as_str(), s.rtol, s.atol))
        .collect();
    let expected = [
        ("s", "diffsol-bdf", 1e-10, 1e-13),
        ("t", "diffsol-bdf", 1e-9, 1e-13),
    ];
    assert_eq!(stated, expected);

    let line =
        json!({"id": "bg", "model_type": "constant", "parameters": {"c": parameter(0.2, true)}});
    let result = fit(
        &graph_of(vec![line], json!({})),
        vec![data[0].clone()],
        &options("trf"),
    );
    let written = serde_json::to_value(result.expect("fits")).expect("JSON");
    assert!(written.get("ode_solves").is_none());
}
