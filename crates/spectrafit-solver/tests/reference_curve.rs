//! Fits with a measured reference curve: where its table ends, for every solver.

use std::collections::BTreeMap;

use serde_json::json;
use spectrafit_solver::{fit, fit_batch_aligned};
use spectrafit_types::{
    CoreError, ExprEdge, FitGraphSpec, FitOptionsSpec, JacobianMode, MeasurementSpec,
    ModelNodeSpec, ModelTypeStr, ParameterSpec, TableSpec,
};

const SOLVERS: [&str; 10] = [
    "auto",
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "irls",
    "global",
    "varpro",
];

fn free(value: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    }
}

fn peak(x: f64) -> f64 {
    (-0.5 * x * x).exp()
}

/// A peak at 0 on a table from -5 to 5.
fn table() -> TableSpec {
    let x: Vec<f64> = (0..=100).map(|i| -5.0 + 0.1 * f64::from(i)).collect();
    TableSpec {
        y: x.iter().map(|x| peak(*x)).collect(),
        x,
        extrapolate: false,
    }
}

fn curve(id: &str, amplitude: f64, shift: f64) -> ModelNodeSpec {
    ModelNodeSpec {
        id: id.into(),
        model_type: ModelTypeStr::Reference,
        parameters: BTreeMap::from([
            ("amplitude".to_owned(), free(amplitude)),
            ("shift".to_owned(), free(shift)),
        ]),
        dataset_index: None,
        shared: BTreeMap::new(),
        table: Some(table()),
    }
}

fn graph(nodes: Vec<ModelNodeSpec>) -> FitGraphSpec {
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        schema_version: "0.2".into(),
        nodes,
        expr_edges: Vec::new(),
        derived: Default::default(),
        parameters: BTreeMap::new(),
    }
}

/// The moved peak at 81 points from `low` to `high`, with a small fixed disturbance.
fn data(low: f64, high: f64, shift: f64) -> MeasurementSpec {
    let x: Vec<f64> = (0..81)
        .map(|i| low + (high - low) * f64::from(i) / 80.0)
        .collect();
    let y = x.iter().enumerate();
    let y = y.map(|(i, x)| 2.0 * peak(x - shift) + 1e-3 * (1.7 * i as f64).sin());
    MeasurementSpec {
        y: y.collect(),
        x: vec![x],
        schema_version: None,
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
        seed: Some(3),
        ..FitOptionsSpec::default()
    }
}

#[test]
fn every_solver_finds_the_shift() {
    for solver in SOLVERS {
        let result = fit(
            &graph(vec![curve("r", 1.0, 0.1)]),
            vec![data(-4.0, 4.0, 0.4)],
            &options(solver),
        );
        let result = result.unwrap_or_else(|e| panic!("{solver}: {e}"));
        assert!(result.success, "{solver}: {}", result.message);
        let shift = &result.parameters["r.shift"];
        assert!(
            (shift.value - 0.4).abs() < 1e-3,
            "{solver}: {}",
            shift.value
        );
        assert!(shift.stderr.is_some(), "{solver}");
    }
}

/// The first point outside is named, with its node and, of several, its dataset.
#[test]
fn a_start_outside_the_table_is_an_error() {
    for solver in SOLVERS {
        let start = graph(vec![curve("a", 1.0, 0.0), curve("b", 1.0, 1.5)]);
        match fit(&start, vec![data(-4.0, 4.0, 0.0)], &options(solver)) {
            Err(CoreError::OutOfTable {
                index,
                dataset,
                node,
                ..
            }) => {
                assert_eq!(
                    (index, dataset, node.as_deref()),
                    (0, None, Some("b")),
                    "{solver}"
                );
            }
            other => panic!("{solver}: expected OutOfTable, got {other:?}"),
        }
    }
    let start = graph(vec![curve("a", 1.0, 0.0)]);
    let sets = vec![data(-4.0, 4.0, 0.0), data(-3.0, 6.0, 0.0)];
    match fit(&start, sets, &options("trf")) {
        // 8 / 80 to a point: 5 is the point 71.1.
        Err(CoreError::OutOfTable { index, dataset, .. }) => {
            assert_eq!((index, dataset), (72, Some(1)));
        }
        other => panic!("expected OutOfTable, got {other:?}"),
    }
}

/// A masked point has a model value in the result, so it has to lie in the table too, and it
/// keeps its place in the count.
#[test]
fn a_masked_point_outside_the_table_is_an_error() {
    let mut one = data(-3.0, 6.0, 0.0);
    one.mask = Some(one.x[0].iter().map(|x| *x > 4.0 || *x < -2.0).collect());
    match fit(
        &graph(vec![curve("a", 1.0, 0.0)]),
        vec![one],
        &options("lm"),
    ) {
        Err(CoreError::OutOfTable { index, .. }) => assert_eq!(index, 72),
        other => panic!("expected OutOfTable, got {other:?}"),
    }
}

/// The best shift lies where points leave the table: every solver says so, and none ends at a
/// point outside.
#[test]
fn a_shift_beyond_the_table_is_never_a_success() {
    for solver in SOLVERS {
        let result = fit(
            &graph(vec![curve("r", 1.0, 0.0)]),
            vec![data(-4.6, 4.6, 1.2)],
            &options(solver),
        );
        let result = result.unwrap_or_else(|e| panic!("{solver}: {e}"));
        let shift = result.parameters["r.shift"].value;
        assert!(shift.abs() <= 0.4 + 1e-9, "{solver}: {shift}");
        assert!(!result.success, "{solver}: {}", result.message);
        assert!(result.best_fit.iter().all(|v| v.is_finite()), "{solver}");
        assert!(
            result.message.starts_with("out_of_table"),
            "{solver}: {}",
            result.message
        );
        assert!(result.covariance.is_none(), "{solver}");
    }
}

/// Two curves share a shift, and the table of one is too short for it. The message names that one,
/// whichever holds the shift.
#[test]
fn the_end_of_a_table_is_named_for_a_shared_shift() {
    for short in ["a", "b"] {
        let mut graph = graph(vec![curve("a", 1.0, 0.0), curve("b", 0.1, 0.0)]);
        let shift = graph.nodes[0].parameters["shift"].clone();
        graph.parameters.insert("offset".into(), shift);
        for node in &mut graph.nodes {
            node.parameters.remove("shift");
            node.shared.insert("shift".into(), "offset".into());
            let table = node.table.as_mut().expect("a table");
            if node.id != short {
                table.x = (0..=100).map(|i| -10.0 + 0.2 * f64::from(i)).collect();
                // Another width, so that the two heights are determined.
                table.y = table.x.iter().map(|x| peak(0.7 * x)).collect();
            }
        }
        let result = fit(&graph, vec![data(-4.6, 4.6, 1.2)], &options("trf")).expect("a result");
        assert!(!result.success);
        let named = format!("out_of_table (the data reach the end of the table of '{short}'");
        assert!(result.message.starts_with(&named), "{}", result.message);
    }
}

/// The same data with a table that goes on: the shift is found.
#[test]
fn an_extrapolated_table_lets_the_shift_go_on() {
    let mut node = curve("r", 1.0, 0.0);
    node.table.as_mut().expect("a table").extrapolate = true;
    let result = fit(
        &graph(vec![node]),
        vec![data(-4.6, 4.6, 1.2)],
        &options("trf"),
    );
    let result = result.expect("a result");
    assert!(result.success);
    assert!((result.parameters["r.shift"].value - 1.2).abs() < 1e-3);
}

/// The finite difference of a shift that has room on one side only is taken there.
#[test]
fn a_finite_difference_stays_inside_the_table() {
    let mut options = options("trf");
    options.jacobian = JacobianMode::FiniteDifference;
    for start in [-1.0, 1.0] {
        // The points reach from -4 to 4: at ±1 the last one is on the edge.
        let start = graph(vec![curve("r", 1.0, start)]);
        let result = fit(&start, vec![data(-4.0, 4.0, 0.4)], &options).expect("a result");
        assert!(result.success, "{}", result.message);
        assert!((result.parameters["r.shift"].value - 0.4).abs() < 1e-3);
    }
}

/// The stated value of a tied shift counts for nothing, its expression does.
#[test]
fn a_tied_shift_is_checked_where_its_expression_puts_it() {
    let mut both = graph(vec![curve("a", 1.0, 0.1), curve("b", 0.1, 99.0)]);
    both.expr_edges = vec![ExprEdge {
        target_node: "b".into(),
        target_param: "shift".into(),
        expression: "a.shift - 0.5".into(),
    }];
    let result = fit(&both, vec![data(-4.0, 4.0, 0.4)], &options("trf")).expect("a result");
    assert!(result.init_fit.iter().all(|v| v.is_finite()));
}

/// `graph` with a Gaussian resolution of `sigma` on its node "r".
fn behind_a_resolution(mut graph: FitGraphSpec, sigma: f64) -> FitGraphSpec {
    let operator = json!({"id": "res", "kind": "broaden", "inputs": ["r"], "kernel": "gaussian",
        "parameters": {"sigma": {"value": sigma, "min": null, "max": null, "vary": false}}});
    graph.operators = vec![serde_json::from_value(operator).expect("an operator")];
    graph
}

/// The peak at `shift` behind a resolution of 0.1, on 81 points from `-end` to `end`.
fn broadened(end: f64, shift: f64) -> MeasurementSpec {
    let mut data = data(-end, end, shift);
    let width = 1.0_f64.hypot(0.1);
    for (x, y) in data.x[0].iter().zip(&mut data.y) {
        *y = 2.0 / width * peak((x - shift) / width);
    }
    data
}

/// The kernel reads the curve 0.8 beyond the ends of the data. Every solver finds a shift that
/// leaves room for that, and stops where the table ends for the kernel, not for the data.
#[test]
fn a_convolution_reads_the_table_beyond_the_data() {
    let start = || behind_a_resolution(graph(vec![curve("r", 1.0, 0.0)]), 0.1);
    for solver in SOLVERS {
        let found = fit(&start(), vec![broadened(3.0, 0.4)], &options(solver));
        if solver == "varpro" {
            assert_eq!(found.unwrap_err().kind(), "unsupported_by_solver");
            continue;
        }
        let found = found.unwrap_or_else(|e| panic!("{solver}: {e}"));
        assert!(found.success, "{solver}: {}", found.message);
        let shift = found.parameters["r.shift"].value;
        assert!((shift - 0.4).abs() < 1e-3, "{solver}: {shift}");

        // The data alone would leave room for 1.0.
        let held = fit(&start(), vec![broadened(4.0, 0.8)], &options(solver));
        let held = held.unwrap_or_else(|e| panic!("{solver}: {e}"));
        let shift = held.parameters["r.shift"].value;
        assert!(shift.abs() <= 0.2 + 1e-9, "{solver}: {shift}");
        assert!(!held.success, "{solver}: {}", held.message);
        assert!(held.message.starts_with("out_of_table"), "{}", held.message);
        assert!(held.covariance.is_none(), "{solver}");
    }
    let text = fit(&start(), vec![broadened(4.5, 0.0)], &options("trf")).unwrap_err();
    assert_eq!(text.kind(), "out_of_table");
    let text = text.to_string();
    assert!(
        text.starts_with("the point 0 needs, through an operator"),
        "{text}"
    );
}

/// The start of an aligned batch stays where the kernel finds the table too.
#[test]
fn an_aligned_start_leaves_room_for_a_convolution() {
    let start = behind_a_resolution(graph(vec![curve("r", 1.0, 0.0)]), 0.1);
    // Noise-free data whose best shift is just inside the room of 0.2, on a coarse grid of shifts.
    let items = vec![broadened(4.0, 0.19), broadened(4.0, 0.9)];
    let fits = fit_batch_aligned(&start, "r", items, &options("lm")).expect("a batch");
    let near = fits[0].as_ref().expect("a fit");
    assert!(near.success, "{}", near.message);
    assert!((near.parameters["r.shift"].value - 0.19).abs() < 1e-3);
    let far = fits[1].as_ref().expect("a fit that says why it stopped");
    assert!(far.message.starts_with("out_of_table"), "{}", far.message);
}

/// With the shift and the width held, the curve is linear in the height also through an
/// operator, and `nnls` gives the answer of `lm`; a free width is refused by its name.
#[test]
fn nnls_solves_the_heights_behind_an_operator() {
    let mut fixed = curve("r", 1.0, 0.4);
    fixed.parameters.get_mut("shift").expect("a shift").vary = false;
    let mut start = behind_a_resolution(graph(vec![fixed]), 0.1);
    let exact = fit(&start, vec![broadened(3.0, 0.4)], &options("nnls")).expect("a fit");
    let lm = fit(&start, vec![broadened(3.0, 0.4)], &options("lm")).expect("a fit");
    assert!(exact.success && lm.success);
    let of = |r: &spectrafit_types::FitResultSpec| r.parameters["r.amplitude"].value;
    assert!((of(&exact) - of(&lm)).abs() < 1e-9 && (of(&exact) - 2.0).abs() < 1e-3);
    start.operators[0]
        .parameters
        .get_mut("sigma")
        .expect("sigma")
        .vary = true;
    start.nodes[0].table.as_mut().expect("a table").extrapolate = true;
    let refused = fit(&start, vec![broadened(3.0, 0.4)], &options("nnls")).unwrap_err();
    assert_eq!(refused.kind(), "unsupported_by_solver");
    assert!(refused.to_string().contains("'res.sigma'"), "{refused}");
}
