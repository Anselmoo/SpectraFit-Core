//! `solver = "nnls"`: the exact solution of a fit that is linear in its free parameters.

use std::collections::BTreeMap;

use spectrafit_solver::fit;
use spectrafit_types::{
    BoundSide, BudgetSpec, CoreError, ExprEdge, FitGraphSpec, FitOptionsSpec, FitResultSpec,
    JacobianMode, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec, TableSpec,
    TerminationKind,
};

const ROWS: usize = 50;

/// The generator of `fixtures/gen_nnls_scipy.py`.
struct Uniform(u64);

impl Uniform {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) as f64 / 4_294_967_296.0
    }
}

/// The matrix by rows and the right-hand side of one problem.
fn problem(seed: u64) -> (Vec<Vec<f64>>, Vec<f64>) {
    let mut uniform = Uniform(seed);
    let columns = 4 + (seed % 5) as usize;
    let mut a = Vec::new();
    for _ in 0..ROWS {
        let mut row: Vec<f64> = (0..columns).map(|_| uniform.next()).collect();
        if seed.is_multiple_of(10) {
            row[columns - 1] = row[columns - 2] + 1e-7 * row[columns - 1];
        }
        a.push(row);
    }
    let weights: Vec<f64> = (0..columns).map(|_| 2.0 * uniform.next() - 0.6).collect();
    let b = a
        .iter()
        .map(|row| {
            let model = row.iter().zip(&weights).fold(0.0, |s, (a, w)| s + a * w);
            model + (0.2 * uniform.next() - 0.1)
        })
        .collect();
    (a, b)
}

fn parameter(value: f64, min: f64, vary: bool) -> ParameterSpec {
    ParameterSpec {
        value,
        min,
        max: f64::INFINITY,
        vary,
        expr: None,
        scale: None,
    }
}

/// A node whose curve goes through `column` at the points 0, 1, 2, …
fn reference(j: usize, column: Vec<f64>, min: f64) -> ModelNodeSpec {
    ModelNodeSpec {
        id: format!("w{j}"),
        model_type: ModelTypeStr::Reference,
        parameters: BTreeMap::from([
            ("amplitude".to_owned(), parameter(1.0, min, true)),
            ("shift".to_owned(), parameter(0.0, f64::NEG_INFINITY, false)),
        ]),
        dataset_index: None,
        shared: BTreeMap::new(),
        table: Some(TableSpec {
            x: (0..column.len()).map(|i| i as f64).collect(),
            y: column,
            extrapolate: false,
        }),
    }
}

fn graph(a: &[Vec<f64>], min: f64) -> FitGraphSpec {
    let column = |j: usize| a.iter().map(|row| row[j]).collect();
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        schema_version: "0.2".into(),
        nodes: (0..a[0].len())
            .map(|j| reference(j, column(j), min))
            .collect(),
        expr_edges: Vec::new(),
        derived: Default::default(),
        parameters: BTreeMap::new(),
    }
}

fn data(y: Vec<f64>) -> MeasurementSpec {
    MeasurementSpec {
        x: vec![(0..y.len()).map(|i| i as f64).collect()],
        y,
        sigma: None,
        schema_version: None,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

fn nnls() -> FitOptionsSpec {
    FitOptionsSpec {
        solver: "nnls".into(),
        ..Default::default()
    }
}

fn weight(result: &FitResultSpec, j: usize) -> f64 {
    result.parameters[&format!("w{j}.amplitude")].value
}

fn norm(a: &[Vec<f64>], b: &[f64], weights: &[f64]) -> f64 {
    let row = |r: &Vec<f64>| r.iter().zip(weights).map(|(a, w)| a * w).sum::<f64>();
    let squares = a.iter().zip(b).map(|(r, b)| (row(r) - b).powi(2));
    squares.sum::<f64>().sqrt()
}

/// 200 problems against `scipy.optimize.nnls`: the norm of the residual, the weights where the
/// matrix is not close to singular, and exact zeros where SciPy has them.
#[test]
fn nnls_matches_scipy() {
    let (mut with_zero, mut compared) = (0, 0);
    for line in include_str!("fixtures/nnls_scipy.csv").lines().skip(1) {
        let fields: Vec<&str> = line.split(',').collect();
        let seed: u64 = fields[0].parse().unwrap();
        let cond: f64 = fields[2].parse().unwrap();
        let expected_norm: f64 = fields[3].parse().unwrap();
        let expected: Vec<f64> = fields[4].split(' ').map(|w| w.parse().unwrap()).collect();

        let (a, b) = problem(seed);
        let result = fit(&graph(&a, 0.0), vec![data(b.clone())], &nnls()).expect("a result");
        assert!(result.success, "{seed}: {}", result.message);
        assert_eq!(result.termination, Some(TerminationKind::ConvergedGtol));
        let got: Vec<f64> = (0..expected.len()).map(|j| weight(&result, j)).collect();
        let found = norm(&a, &b, &got);
        assert!(
            (found - expected_norm).abs() <= 1e-12 * expected_norm,
            "{seed}: residual norm {found:e} against {expected_norm:e}"
        );
        if cond < 1e6 {
            compared += 1;
            with_zero += usize::from(expected.contains(&0.0));
            for (j, (got, expected)) in got.iter().zip(&expected).enumerate() {
                assert!(
                    (got - expected).abs() <= 1e-10 * expected.abs(),
                    "{seed}: weight {j} is {got:e} against {expected:e}"
                );
                let parameter = &result.parameters[&format!("w{j}.amplitude")];
                let side = (*expected == 0.0).then_some(BoundSide::Lower);
                assert_eq!(parameter.at_bound, side, "{seed}: weight {j}");
                assert_eq!(parameter.stderr.is_none(), side.is_some(), "{seed}: {j}");
            }
        }
    }
    assert_eq!(compared, 180);
    assert!(
        with_zero >= 30,
        "{with_zero} problems with a weight at zero"
    );
}

/// The start says nothing about the answer, and neither do the units of a weight.
#[test]
fn the_start_and_the_scale_do_not_move_the_answer() {
    let (a, b) = problem(3);
    let plain = fit(&graph(&a, 0.0), vec![data(b.clone())], &nnls()).unwrap();
    let mut far = graph(&a, 0.0);
    for node in &mut far.nodes {
        node.parameters.get_mut("amplitude").unwrap().value = 1e9;
    }
    let from_far = fit(&far, vec![data(b.clone())], &nnls()).unwrap();
    // One column in units of 1e-9.
    let mut small = a.clone();
    small.iter_mut().for_each(|row| row[1] *= 1e-9);
    let other_units = fit(&graph(&small, 0.0), vec![data(b)], &nnls()).unwrap();
    for j in 0..a[0].len() {
        assert_eq!(
            weight(&plain, j).to_bits(),
            weight(&from_far, j).to_bits(),
            "{j}"
        );
        let unit = if j == 1 { 1e-9 } else { 1.0 };
        let same = weight(&other_units, j) * unit;
        assert!((same - weight(&plain, j)).abs() <= 1e-12 * weight(&plain, j).abs());
    }
}

/// Without bounds, and with an upper one, it is the same minimum the iterative solver finds.
#[test]
fn it_keeps_to_the_stated_bounds() {
    let (a, b) = problem(7);
    let mut free = graph(&a, f64::NEG_INFINITY);
    free.nodes[0].parameters.get_mut("amplitude").unwrap().max = 0.1;
    let exact = fit(&free, vec![data(b.clone())], &nnls()).unwrap();
    let trf = FitOptionsSpec {
        solver: "trf".into(),
        tolerance: 1e-14,
        ..Default::default()
    };
    let iterated = fit(&free, vec![data(b)], &trf).unwrap();
    for j in 0..a[0].len() {
        let (exact, iterated) = (weight(&exact, j), weight(&iterated, j));
        assert!(
            (exact - iterated).abs() <= 1e-7,
            "{j}: {exact} against {iterated}"
        );
    }
}

/// The last weight as one minus the others: the sum is one, to the rounding of the sum.
fn sum_to_one(a: &[Vec<f64>]) -> FitGraphSpec {
    let mut graph = graph(a, 0.0);
    let last = a[0].len() - 1;
    let others: Vec<String> = (0..last).map(|j| format!("w{j}.amplitude")).collect();
    graph.expr_edges = vec![ExprEdge {
        target_node: format!("w{last}"),
        target_param: "amplitude".into(),
        expression: format!("1 - {}", others.join(" - ")),
    }];
    graph
}

#[test]
fn a_tied_weight_keeps_the_sum() {
    let mut solved = 0;
    for seed in 0..200 {
        let (a, b) = problem(seed);
        match fit(&sum_to_one(&a), vec![data(b)], &nnls()) {
            Ok(result) => {
                solved += 1;
                let sum: f64 = (0..a[0].len()).map(|j| weight(&result, j)).sum();
                assert!((sum - 1.0).abs() <= 1e-9, "{seed}: {sum}");
                assert!((0..a[0].len()).all(|j| weight(&result, j) >= -1e-12));
            }
            Err(CoreError::Spec {
                node,
                param,
                message,
                ..
            }) => {
                assert_eq!(node, Some(format!("w{}", a[0].len() - 1)), "{message}");
                assert_eq!(param.as_deref(), Some("amplitude"));
                assert!(message.contains("tie another parameter"), "{message}");
            }
            Err(e) => panic!("{seed}: {e}"),
        }
    }
    assert!((40..200).contains(&solved), "{solved}");
}

fn refusal(graph: &FitGraphSpec, options: &FitOptionsSpec) -> (Option<String>, String) {
    let (_, b) = problem(1);
    match fit(graph, vec![data(b)], options).expect_err("a refusal") {
        e @ CoreError::Spec { .. } => {
            assert_eq!(e.kind(), "unsupported_by_solver");
            let CoreError::Spec { param, message, .. } = e else {
                unreachable!()
            };
            (param, message)
        }
        other => panic!("{other}"),
    }
}

#[test]
fn it_refuses_what_it_cannot_solve_exactly() {
    let (a, _) = problem(1);
    let mut moving = graph(&a, 0.0);
    moving.nodes[1].table.as_mut().unwrap().extrapolate = true;
    moving.nodes[1].parameters.get_mut("shift").unwrap().vary = true;
    let (param, message) = refusal(&moving, &nnls());
    assert_eq!(param.as_deref(), Some("shift"));
    assert!(message.contains("not linear in 'w1.shift'"), "{message}");

    let mut bent = sum_to_one(&a);
    bent.expr_edges[0].expression = "w0.amplitude * w1.amplitude".into();
    assert_eq!(refusal(&bent, &nnls()).0.as_deref(), Some("amplitude"));

    let numeric = FitOptionsSpec {
        jacobian: JacobianMode::FiniteDifference,
        ..nnls()
    };
    let (_, message) = refusal(&graph(&a, 0.0), &numeric);
    assert!(message.contains("finite_difference"), "{message}");
}

/// One evaluation pays for the start only.
#[test]
fn a_budget_of_one_evaluation_ends_at_the_start() {
    let (a, b) = problem(1);
    let options = FitOptionsSpec {
        budget: Some(BudgetSpec {
            max_nfev: Some(1),
            max_iter: None,
        }),
        ..nnls()
    };
    let result = fit(&graph(&a, 0.0), vec![data(b)], &options).unwrap();
    assert!(!result.success);
    assert_eq!(result.termination, Some(TerminationKind::BudgetExhausted));
    assert_eq!(result.n_func_evals, Some(1));
    assert_eq!(weight(&result, 0), 1.0);
}
