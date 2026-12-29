//! Whole solves of graphs with ties: how often the gradients of the ties are
//! calculated, and what the ties cost per iteration.

use spectrafit_types::{
    ExprEdge, FitGraphSpec, FitOptionsSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec,
};

use super::tests::problem_of;
use super::{prepare_lm_pre_solve, run_lm_solve, Solver};

/// `n` Lorentzians five apart, their widths and amplitudes about 1 and 2.
fn peaks(n: usize) -> Vec<ModelNodeSpec> {
    let parameter = |value: f64| ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    };
    let node = |i: usize| ModelNodeSpec {
        shared: Default::default(),
        id: format!("p{i}"),
        model_type: ModelTypeStr::Lorentzian,
        dataset_index: None,
        parameters: [
            ("amplitude", 2.0),
            ("center", 5.0 * i as f64 + 0.1),
            ("sigma", 1.1),
        ]
        .into_iter()
        .map(|(name, value)| (name.to_string(), parameter(value)))
        .collect(),
        table: None,
    };
    (0..n).map(node).collect()
}

fn graph(nodes: Vec<ModelNodeSpec>, ties: &[(&str, &str, &str)]) -> FitGraphSpec {
    let edge = |&(node, param, expression): &(&str, &str, &str)| ExprEdge {
        target_node: node.into(),
        target_param: param.into(),
        expression: expression.into(),
    };
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes,
        expr_edges: ties.iter().map(edge).collect(),
    }
}

fn data(x: Vec<f64>, y: impl Fn(f64) -> f64) -> MeasurementSpec {
    MeasurementSpec {
        schema_version: None,
        y: x.iter().map(|&x| y(x)).collect(),
        x: vec![x],
        sigma: None,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

/// `(iterations, Jacobians, gradient calculations, solve time in ns)` of one `lm` solve.
fn solve(graph: &FitGraphSpec, data: &MeasurementSpec, tolerance: f64) -> (u64, u64, usize, u128) {
    let options = FitOptionsSpec {
        solver: "lm".into(),
        max_iterations: 500,
        tolerance,
        ..FitOptionsSpec::default()
    };
    // unwrap-ok: test helper, the graphs below are valid
    let pre = prepare_lm_pre_solve(graph, std::slice::from_ref(data)).expect("pre-solve");
    let (n_free, n) = (pre.free_keys.len(), pre.y_all.len());
    // unwrap-ok: test helper, the graphs below are valid
    let out = run_lm_solve(problem_of(&pre), Solver::Lm, &options, n_free, n).expect("solve");
    let problem = &out.result_problem;
    let jacobians = *problem.jacobian_count.borrow();
    let builds = problem.tie_scratch.borrow().gradient_builds();
    (out.n_iter_val, jacobians, builds, out.solve_ns)
}

/// Lines fitted to boxes leave large residuals, which makes the convergence slow: more
/// than 30 iterations. The gradients of affine ties are calculated in the first of
/// them only, those of a tie with a power in each.
#[test]
fn affine_ties_are_differentiated_once_per_fit() {
    let boxes = data((0..200).map(|i| -5.0 + 0.1 * f64::from(i)).collect(), |x| {
        f64::from(u8::from((-2.0..1.0).contains(&x))) + 2.0 * f64::from(u8::from(x > 4.0))
    });
    let affine = [
        ("p1", "sigma", "2 * p0.sigma - 0.3"),
        ("p2", "sigma", "p1.sigma / 2 + 0.1 * p0.center"),
        ("p2", "amplitude", "p0.amplitude + p1.amplitude"),
    ];
    let (iterations, jacobians, builds, _) = solve(&graph(peaks(3), &affine), &boxes, 1e-15);
    assert!(
        iterations >= 30 && jacobians >= 30,
        "{iterations} {jacobians}"
    );
    assert_eq!(builds, 1);

    let mut curved = affine;
    curved[0].2 = "p0.sigma ^ 2 + 0.3";
    let (_, jacobians, builds, _) = solve(&graph(peaks(3), &curved), &boxes, 1e-15);
    assert!(
        builds > 1 && builds as u64 == jacobians,
        "{builds} {jacobians}"
    );
}

/// The time per iteration with ten ties over that without, for ten peaks on 2000
/// points, as the median of seven pairs. At most 1.10 on a quiet machine:
///
/// `cargo test --release -p spectrafit-solver tied_iteration_ratio -- --ignored --nocapture`
#[test]
#[ignore = "timing, for a quiet machine"]
fn tied_iteration_ratio() {
    let x: Vec<f64> = (0..2000).map(|i| -5.0 + 0.0275 * f64::from(i)).collect();
    let curve = |x: f64| -> f64 {
        let peak = |i: i32| 2.2 / (1.0 + (x - 5.0 * f64::from(i)).powi(2));
        (0..10).map(peak).sum::<f64>() + 0.05 * (37.0 * x).sin()
    };
    let data = data(x, curve);
    let ties = [
        ("p1", "sigma", "p0.sigma"),
        ("p2", "sigma", "2 * p0.sigma - p1.sigma"),
        ("p3", "sigma", "sqrt(p0.sigma ^ 2 + 0.01)"),
        ("p4", "sigma", "p0.sigma * p1.sigma"),
        ("p5", "sigma", "p0.sigma"),
        ("p6", "amplitude", "p0.amplitude / p0.sigma"),
        ("p7", "amplitude", "0.5 * (p0.amplitude + p1.amplitude)"),
        ("p8", "center", "p7.center + 5"),
        ("p8", "sigma", "p7.sigma"),
        ("p9", "center", "2 * p8.center - p7.center"),
    ];
    let (tied, untied) = (graph(peaks(10), &ties), graph(peaks(10), &[]));
    let per_iteration = |graph: &FitGraphSpec| {
        let (iterations, _, _, ns) = solve(graph, &data, 1e-10);
        ns as f64 / iterations as f64
    };
    let mut ratios: Vec<f64> = (0..7)
        .map(|_| per_iteration(&tied) / per_iteration(&untied))
        .collect();
    ratios.sort_by(f64::total_cmp);
    println!("tied / untied time per iteration: {ratios:.3?}");
    assert!(ratios[3] <= 1.10, "median {:.3}", ratios[3]);
}
