//! Standard errors of derived quantities at a stop on the evaluation budget.
//!
//! They are kept when the end point is stationary and the checks a converged fit
//! passes accept it, and withheld as `fit_failed` otherwise.

use spectrafit_solver::fit;
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec, StderrReason, TerminationKind,
};

const QUANTITIES: [&str; 3] = ["g.height", "g.area", "g.fwhm"];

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

fn axis() -> Vec<f64> {
    (0..101).map(|i| -5.0 + 0.1 * f64::from(i)).collect()
}

/// A Gaussian of amplitude 2 and width 1 with a fixed ripple of 0.02.
fn peak(x: f64) -> f64 {
    2.0 * (-0.5 * x * x).exp() + 0.02 * (7.0 * x).sin()
}

/// The smallest budget of `solver` (`max_iterations` 1) from `start` (amplitude, centre, width), which
/// spends the budget.
fn one_step(
    solver: &str,
    start: [f64; 3],
    x: Vec<f64>,
    y: Vec<f64>,
    mask: Option<Vec<bool>>,
) -> FitResultSpec {
    let result = run(solver, start, x, y, mask);
    assert_eq!(result.termination, Some(TerminationKind::BudgetExhausted));
    assert!(!result.success);
    result
}

fn run(
    solver: &str,
    start: [f64; 3],
    x: Vec<f64>,
    y: Vec<f64>,
    mask: Option<Vec<bool>>,
) -> FitResultSpec {
    let graph = FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![ModelNodeSpec {
            shared: Default::default(),
            id: "g".into(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: ["amplitude", "center", "sigma"]
                .into_iter()
                .zip(start)
                .map(|(name, value)| (name.to_string(), free(value)))
                .collect(),
            table: None,
        }],
        expr_edges: vec![],
    };
    let data = MeasurementSpec {
        schema_version: None,
        x: vec![x],
        y,
        sigma: None,
        label: None,
        mask,
        nonfinite: None,
        noise: None,
    };
    let options = FitOptionsSpec {
        solver: solver.into(),
        max_iterations: 1,
        tolerance: 1e-15,
        ..FitOptionsSpec::default()
    };
    fit(&graph, vec![data], &options).expect("the fit returns a result")
}

fn assert_stationary(result: &FitResultSpec) {
    let record = result.stationarity.as_ref().expect("a free parameter");
    assert!(record.stationary, "{record:?}");
    assert!(result.covariance.is_some());
}

fn assert_withheld(result: &FitResultSpec) {
    for name in QUANTITIES {
        let d = &result.derived[name];
        assert_eq!(d.stderr, None, "{name}");
        assert_eq!(d.stderr_reason, Some(StderrReason::FitFailed), "{name}");
    }
}

/// Close to the optimum of [`peak`] on [`axis`].
const NEAR: [f64; 3] = [2.0, 1e-4, 1.0001];

#[test]
fn a_stationary_budget_stop_keeps_the_errors() {
    let y = axis().into_iter().map(peak).collect();
    let start = one_step("lm", NEAR, axis(), y, None);
    let at = ["g.amplitude", "g.center", "g.sigma"].map(|k| start.parameters[k].value);
    let near = [at[0] * 1.001, at[1] + 1e-3, at[2] * 1.001];
    for solver in ["lm", "trf", "geodesic"] {
        let y = axis().into_iter().map(peak).collect();
        let result = one_step(solver, near, axis(), y, None);
        assert_stationary(&result);
        // FWHM = 2·sqrt(2 ln 2)·σ, so its error is that multiple of σ's.
        let want =
            2.0 * (2.0 * 2.0_f64.ln()).sqrt() * result.parameters["g.sigma"].stderr.expect("σ");
        let d = &result.derived["g.fwhm"];
        assert_eq!(d.stderr_reason, None, "{solver}");
        let got = d.stderr.expect("kept");
        assert!(
            (got / want - 1.0).abs() < 1e-12,
            "{solver}: {got} vs {want}"
        );
    }
}

#[test]
fn a_budget_stop_that_is_not_stationary_is_withheld() {
    let y = axis().into_iter().map(peak).collect();
    let result = one_step("lm", [1.0, 0.5, 1.5], axis(), y, None);
    assert!(!result.stationarity.as_ref().expect("free").stationary);
    assert_withheld(&result);
}

/// A dip fitted with a positive peak: the width runs away to about 7e9, where
/// the curve is a constant, stationary and with a covariance. A masked point at
/// x = 1e11 would bring that width into the range of the data.
#[test]
fn a_runaway_is_withheld_with_and_without_a_masked_point() {
    let dip = |x: f64| 5.0 - (-0.5 * x * x).exp();
    let start = [1e-9, 0.0, 1.0];
    let y: Vec<f64> = axis().into_iter().map(dip).collect();
    let plain = one_step("lm", start, axis(), y.clone(), None);
    let x: Vec<f64> = axis().into_iter().chain([1e11]).collect();
    let mask = (0..x.len()).map(|i| i == 101).collect();
    let masked = one_step("lm", start, x, [y, vec![0.0]].concat(), Some(mask));
    for result in [plain, masked] {
        assert_stationary(&result);
        let width = result.parameters["g.sigma"].value;
        assert!(width > 1e6 && width < 1e11, "{width:e}");
        assert_withheld(&result);
    }
}

/// A line narrower than the sampling: stationary, because only one sample sees it.
#[test]
fn an_unresolved_line_is_withheld() {
    let y = axis()
        .iter()
        .map(|x| if x.abs() < 1e-9 { 2.0 } else { 0.0 })
        .collect();
    let result = one_step("lm", [2.0, 0.0, 0.01], axis(), y, None);
    assert_stationary(&result);
    assert_withheld(&result);
}

/// A width too small for the sampling makes `fit` restart at a wider one. The
/// restart ends in a stationary budget stop, but its result is withheld, while the
/// same end point reached without a restart keeps its errors.
#[test]
fn a_restarted_fit_is_withheld() {
    let line = |x: f64| 2.0 * (-0.5 * (x / 0.195).powi(2)).exp() + 0.01 * (7.0 * x).sin();
    let y: Vec<f64> = axis().into_iter().map(line).collect();
    let restarted = one_step("lm", [2.0, 0.0, 0.001], axis(), y.clone(), None);
    let direct = one_step("lm", [2.0, 0.0, 0.2], axis(), y, None);
    assert_stationary(&restarted);
    let width = |r: &FitResultSpec| r.parameters["g.sigma"].value;
    assert!((width(&restarted) / width(&direct) - 1.0).abs() < 1e-9);
    assert!(direct.derived["g.fwhm"].stderr.is_some());
    assert_withheld(&restarted);
}

/// Stopped by the budget in the last of its passes, at a stationary point.
/// Which starts end like this is not predictable, so a range of them runs.
#[test]
fn an_irls_budget_stop_is_withheld() {
    let y: Vec<f64> = axis().into_iter().map(peak).collect();
    let mut seen = 0;
    for step in 1..40 {
        let off = 1e-4 * f64::from(step);
        let start = [2.0 * (1.0 + off), off, 1.0 + off];
        let result = run("irls:bisquare", start, axis(), y.clone(), None);
        let stationary = result.stationarity.as_ref().is_some_and(|s| s.stationary);
        if result.termination == Some(TerminationKind::BudgetExhausted) && stationary {
            assert_stationary(&result);
            assert!(!result.success);
            assert_withheld(&result);
            seen += 1;
        }
    }
    assert!(seen > 0, "no start ends in a stationary budget stop");
}
