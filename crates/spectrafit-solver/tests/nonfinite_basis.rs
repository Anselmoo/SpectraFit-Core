//! A start at which a VarPro basis column is not finite ends the fit with the
//! typed stop reason `numerical_error`, quickly, on every VarPro path.
//!
//! The case: a Gaussian whose `sigma` starts at 0 with its centre exactly on a
//! data point. There `(x − c)/σ = 0/0`, so the basis column holds one NaN.
//! An SVD of a matrix with a NaN entry does not converge, and nalgebra's
//! `svd` iterates without a cap, so before this guard the unbounded path (the
//! `varpro` crate) and the bounded path (BVLS) never returned, also inside
//! `fit_multistart`. Every fit here runs on its own thread and must answer
//! within [`WALL_CLOCK`], so a hang fails the test instead of the suite's
//! timeout.

use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use serde_json::json;
use spectrafit_solver::{fit, fit_multistart, multistart_free_keys};
use spectrafit_types::{
    CoreError, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ResultWarningKind,
    TerminationKind,
};

/// Each fit takes milliseconds; the hang it guards against did not end in
/// 600 s.
const WALL_CLOCK: Duration = Duration::from_secs(10);

/// 151 points on [−8, 8]: point 75 is exactly 0.
fn data() -> MeasurementSpec {
    let x: Vec<f64> = (0..151)
        .map(|i| -8.0 + 16.0 * f64::from(i) / 150.0)
        .collect();
    assert_eq!(x[75], 0.0, "the grid must hold the centre");
    let y = x
        .iter()
        .map(|&t| 2.0 * (-(t - 0.5) * (t - 0.5) / 2.0).exp() + 0.3 * t + 1.0)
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

/// Gaussian `p` + linear background `b`; `center` and `sigma` are the
/// Gaussian's start, `shape_vary` whether they are free, and `amplitude_min`
/// an optional lower bound on the amplitude (which selects the bounded path).
fn graph(center: f64, sigma: f64, shape_vary: bool, amplitude_min: Option<f64>) -> FitGraphSpec {
    let amplitude = match amplitude_min {
        Some(lo) => json!({"value": 1.3, "vary": true, "min": lo, "max": null}),
        None => json!({"value": 1.3, "vary": true, "min": null, "max": null}),
    };
    serde_json::from_value(json!({
        "schema_version": "0.1",
        "expr_edges": [],
        "nodes": [
            {"id": "p", "model_type": "gaussian", "parameters": {
                "amplitude": amplitude,
                "center": {"value": center, "vary": shape_vary, "min": null, "max": null},
                "sigma": {"value": sigma, "vary": shape_vary, "min": null, "max": null}}},
            {"id": "b", "model_type": "linear", "parameters": {
                "slope": {"value": 1.6, "vary": true, "min": null, "max": null},
                "intercept": {"value": 0.2, "vary": true, "min": null, "max": null}}}
        ]
    }))
    .expect("graph")
}

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.into(),
        max_iterations: 300,
        ..FitOptionsSpec::default()
    }
}

/// Run `job` on its own thread; panic when it does not answer within
/// [`WALL_CLOCK`].
fn within_wall_clock<T: Send + 'static>(
    label: &str,
    job: impl FnOnce() -> T + Send + 'static,
) -> T {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(job());
    });
    rx.recv_timeout(WALL_CLOCK)
        .unwrap_or_else(|_| panic!("{label}: no answer within {WALL_CLOCK:?}"))
}

fn assert_numerical_error(label: &str, r: &Result<FitResultSpec, CoreError>) {
    let r = r
        .as_ref()
        .unwrap_or_else(|e| panic!("{label}: an error instead of a result: {e}"));
    assert_eq!(
        r.termination,
        Some(TerminationKind::NumericalError),
        "{label}: termination"
    );
    assert!(!r.success, "{label}: success");
    assert_eq!(r.message, "numerical_error", "{label}: message");
    // The covariance is reported as a numerical failure, never as
    // parameters the data do not determine.
    let kinds: Vec<ResultWarningKind> = r.warnings.iter().map(|w| w.kind).collect();
    assert!(
        !kinds.contains(&ResultWarningKind::ParameterUnidentified),
        "{label}: {:?}",
        r.warnings
    );
    assert_eq!(
        kinds
            .iter()
            .filter(|&&k| k == ResultWarningKind::CovarianceIllConditioned)
            .count(),
        1,
        "{label}: {:?}",
        r.warnings
    );
}

fn fit_case(label: &str, solver: &'static str, g: FitGraphSpec) {
    let r = within_wall_clock(label, move || fit(&g, vec![data()], &options(solver)));
    assert_numerical_error(label, &r);
}

#[test]
fn varpro_unbounded_sigma_zero_on_a_grid_point_ends_with_numerical_error() {
    fit_case("varpro", "varpro", graph(0.0, 0.0, true, None));
}

#[test]
fn varpro_bounded_sigma_zero_on_a_grid_point_ends_with_numerical_error() {
    fit_case(
        "varpro bounded",
        "varpro",
        graph(0.0, 0.0, true, Some(-100.0)),
    );
}

#[test]
fn auto_sigma_zero_on_a_grid_point_ends_with_numerical_error() {
    fit_case("auto", "auto", graph(0.0, 0.0, true, None));
}

#[test]
fn varpro_with_fixed_shape_at_sigma_zero_ends_with_numerical_error() {
    // No nonlinear parameter: the one linear solve of the projection.
    fit_case("varpro linear-only", "varpro", graph(0.0, 0.0, false, None));
    fit_case(
        "varpro linear-only bounded",
        "varpro",
        graph(0.0, 0.0, false, Some(-100.0)),
    );
}

#[test]
fn varpro_sigma_zero_off_the_grid_ends_with_numerical_error() {
    // Centre between points: Φ is finite (a zero column), its derivative is
    // not. The same typed stop as on the grid, not an error.
    fit_case("varpro off-grid", "varpro", graph(0.2, 0.0, true, None));
    fit_case(
        "varpro off-grid bounded",
        "varpro",
        graph(0.2, 0.0, true, Some(-100.0)),
    );
}

#[test]
fn multistart_row_with_sigma_zero_on_a_grid_point_ends_with_numerical_error() {
    let g = graph(0.4, 1.3, true, None);
    let keys = multistart_free_keys(&g).expect("keys");
    let start = |center: f64, sigma: f64| -> Vec<f64> {
        keys.iter()
            .map(|k| match k.as_str() {
                "p.center" => center,
                "p.sigma" => sigma,
                "p.amplitude" => 1.3,
                "b.slope" => 0.3,
                _ => 1.0,
            })
            .collect()
    };
    let starts = vec![start(0.0, 0.0), start(0.4, 1.3)];
    for solver in ["varpro", "auto"] {
        let (g, starts) = (g.clone(), starts.clone());
        let out = within_wall_clock(solver, move || {
            fit_multistart(&g, &starts, vec![data()], &options(solver))
        })
        .expect("multistart");
        assert_numerical_error(&format!("{solver} row 0"), &out.rows[0]);
        let good = out.rows[1].as_ref().expect("row 1");
        assert!(good.success, "{solver} row 1 must still converge");
    }
}
