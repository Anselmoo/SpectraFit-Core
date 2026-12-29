//! Fits from a start so large that the trust radius or a predicted decrease overflows: every solver
//! comes to an end and says why.
//!
//! The model values and their squares are finite at amplitude 1e154, but the square of the
//! gradient is not, and with it the first radius of `dogleg` and `newton-cg`, the norm of the
//! scaled gradient, is infinite. The number of residual evaluations stands for the work; an endless
//! loop shows as a hanging test.

use serde_json::json;
use spectrafit_solver::fit;
use spectrafit_types::{FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec};

const SOLVERS: [&str; 10] = [
    "lm",
    "trf",
    "auto",
    "geodesic",
    "lm-legacy",
    "dogleg",
    "newton-cg",
    "irls",
    "varpro",
    "global",
];

/// One peak of `model` with the free parameters `(name, value, min, max)`.
fn peak(model: &str, parameters: &[(&str, f64, Option<f64>, Option<f64>)]) -> FitGraphSpec {
    let parameters: serde_json::Map<String, serde_json::Value> = parameters
        .iter()
        .map(|&(name, value, min, max)| {
            let p = json!({"value": value, "min": min, "max": max, "vary": true});
            (name.to_string(), p)
        })
        .collect();
    serde_json::from_value(json!({
        "schema_version": "0.1", "expr_edges": [],
        "nodes": [{"id": "n", "model_type": model, "parameters": parameters}],
    }))
    .expect("graph")
}

/// A gaussian of height 1e154 at 0 with width 1.
fn gaussian() -> FitGraphSpec {
    let open = |name, value| (name, value, None, None);
    let parameters = [
        open("amplitude", 1e154),
        open("center", 0.0),
        open("sigma", 1.0),
    ];
    peak("gaussian", &parameters)
}

/// A Voigt peak of height 1e154 with bounds on both widths, four free parameters.
fn voigt() -> FitGraphSpec {
    let parameters = [
        ("amplitude", 1e154, None, None),
        ("center", 1e-12, None, None),
        (
            "sigma",
            2.4275379226917995,
            Some(1.4275379226917995),
            Some(7.4275379226917995),
        ),
        (
            "gamma",
            2.8903066707191143,
            Some(1.8903066707191143),
            Some(3.8903066707191143),
        ),
    ];
    peak("true_voigt", &parameters)
}

fn run(solver: &str, graph: &FitGraphSpec, points: &[(f64, f64)]) -> Result<FitResultSpec, String> {
    let x: Vec<f64> = points.iter().map(|p| p.0).collect();
    let y: Vec<f64> = points.iter().map(|p| p.1).collect();
    let data: MeasurementSpec = serde_json::from_value(json!({"x": [x], "y": y})).expect("data");
    let options = FitOptionsSpec {
        solver: solver.into(),
        max_iterations: 20,
        seed: Some(1),
        ..FitOptionsSpec::default()
    };
    fit(graph, vec![data], &options).map_err(|e| e.to_string())
}

const POINT: (f64, f64) = (2.374315632310646, -2.0286971036685104);

/// `newton-cg` on a gaussian: the first radius is infinite and the predicted decrease not finite.
#[test]
fn newton_cg_ends_on_an_infinite_radius() {
    let points = [(0.0, 1.0), (1.0, 2.0), (2.0, 1.0), (3.0, 0.0), (4.0, 1.0)];
    let result = run("newton-cg", &gaussian(), &points).expect("a result");
    assert_eq!(result.message, "numerical_error");
    assert!(!result.success);
    assert_eq!(result.n_func_evals, Some(1), "no trial was evaluated");
}

/// `dogleg` on a single point with four free parameters.
#[test]
fn dogleg_ends_with_fewer_points_than_parameters() {
    let result = run("dogleg", &voigt(), &[POINT]).expect("a result");
    assert_eq!(result.message, "numerical_error");
    assert!(!result.success);
    assert_eq!(result.n_func_evals, Some(1), "no trial was evaluated");
}

/// Fewer points than free parameters, from the huge start, for every solver: the fit ends within
/// its budget of evaluations. Where it ends depends on rounding, so that is not checked.
#[test]
fn every_solver_ends_with_fewer_points_than_parameters() {
    let points = [POINT, (0.4118435791266726, 2.0), (0.3, -0.8)];
    for solver in SOLVERS {
        for n in 1..=points.len() {
            let result = match run(solver, &voigt(), &points[..n]) {
                Ok(result) => result,
                Err(e) => {
                    assert!(
                        solver == "varpro" && e.contains("separable"),
                        "{solver}: {e}"
                    );
                    continue;
                }
            };
            let used = result.n_func_evals.expect("counted");
            // 20 x (4 + 1), and the evaluations of the finished result.
            assert!(used <= 105, "{solver}, {n} points: {used}");
        }
    }
}
