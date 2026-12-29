//! Typed termination and the stationarity record on every solver path.
//!
//! `termination` is set for each of the eleven solver strings and lies in the
//! closed set of ten keys; a two-iteration budget gives `budget_exhausted`;
//! `stationarity` is present on the LM-family path (including the inner fits of
//! `irls` and `global`) and absent for `varpro` and for fits without a free
//! parameter. `message` and `success` are not touched by either field.

use std::collections::HashMap;

use spectrafit_solver::fit;
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec, TerminationKind,
};

const SOLVERS: [&str; 11] = [
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "irls:huber",
    "irls:bisquare",
    "global",
    "varpro",
    "auto",
];

fn param(value: f64, vary: bool) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary,
        expr: None,
        scale: None,
    }
}

fn gaussian_graph(a: f64, c: f64, s: f64, vary: bool) -> FitGraphSpec {
    let mut p = HashMap::new();
    p.insert("amplitude".to_string(), param(a, vary));
    p.insert("center".to_string(), param(c, vary));
    p.insert("sigma".to_string(), param(s, vary));
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![ModelNodeSpec {
            shared: Default::default(),
            id: "g".to_string(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: p.into_iter().collect(),
            table: None,
        }],
        expr_edges: vec![],
    }
}

fn dataset(scale: f64) -> MeasurementSpec {
    let x: Vec<f64> = (0..120).map(|i| -4.0 + 8.0 * i as f64 / 119.0).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| {
            let noise = 0.01 * ((i * 37 % 17) as f64 / 17.0 - 0.5);
            scale * (3.0 * (-(xi - 0.4).powi(2) / (2.0 * 0.7 * 0.7)).exp() + noise)
        })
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

fn options(solver: &str, max_iterations: u64) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.to_string(),
        max_iterations,
        seed: (solver == "global").then_some(42),
        ..FitOptionsSpec::default()
    }
}

fn run(solver: &str, max_iterations: u64) -> FitResultSpec {
    fit(
        &gaussian_graph(2.5, 0.1, 0.9, true),
        vec![dataset(1.0)],
        &options(solver, max_iterations),
    )
    .unwrap_or_else(|e| panic!("{solver}: fit failed: {e}"))
}

#[test]
fn termination_is_set_for_every_solver_string() {
    for solver in SOLVERS {
        let r = run(solver, 200);
        let t = r
            .termination
            .unwrap_or_else(|| panic!("{solver}: termination is None"));
        assert!(TerminationKind::ALL.contains(&t), "{solver}: {t:?}");
        let wire = serde_json::to_value(&r).expect("serialise");
        let key = wire["termination"].as_str().expect("termination key");
        assert_eq!(key, t.as_str(), "{solver}");
        // A converged well-posed Gaussian fit: a convergence key, never a
        // budget, numerical or structural stop.
        assert!(
            matches!(
                t,
                TerminationKind::ConvergedGtol
                    | TerminationKind::ConvergedFtol
                    | TerminationKind::ConvergedXtol
                    | TerminationKind::ResidualsZero
                    | TerminationKind::ConvergedAtFloor
                    | TerminationKind::NoImprovement
            ),
            "{solver}: {t:?} (message {})",
            r.message
        );
    }
}

#[test]
fn stationarity_is_reported_on_every_path() {
    for solver in SOLVERS {
        let r = run(solver, 200);
        let st = r
            .stationarity
            .unwrap_or_else(|| panic!("{solver}: stationarity is None"));
        assert_eq!(st.tolerance, 1e-6, "{solver}");
        let expect = st.gn_decrease_rel.is_some_and(|g| g <= st.tolerance) || st.zero_residual;
        assert_eq!(st.stationary, expect, "{solver}: record is inconsistent");
        // success on this path needs a stationary end point.
        if r.success {
            assert!(st.stationary, "{solver}: success without stationarity");
        }
    }
}

/// A start far from the optimum, so that two iterations cannot converge.
fn run_far(solver: &str, max_iterations: u64) -> FitResultSpec {
    fit(
        &gaussian_graph(0.5, -2.5, 2.5, true),
        vec![dataset(1.0)],
        &options(solver, max_iterations),
    )
    .unwrap_or_else(|e| panic!("{solver}: fit failed: {e}"))
}

#[test]
fn two_iteration_budget_gives_budget_exhausted() {
    for solver in ["lm", "trf", "geodesic", "dogleg", "newton-cg", "lm-legacy"] {
        let r = run_far(solver, 2);
        assert_eq!(
            r.termination,
            Some(TerminationKind::BudgetExhausted),
            "{solver}: message {}",
            r.message
        );
        assert_eq!(r.message, "max_iterations", "{solver}: message unchanged");
        assert!(!r.success, "{solver}: a budget stop is never a success");
    }
}

#[test]
fn budget_and_convergence_differ_on_the_wire() {
    let budget = serde_json::to_value(run_far("lm", 2)).expect("serialise");
    let converged = serde_json::to_value(run("lm", 200)).expect("serialise");
    assert_eq!(budget["termination"], "budget_exhausted");
    assert_ne!(budget["termination"], converged["termination"]);
}

#[test]
fn no_free_parameter_has_termination_but_no_stationarity() {
    for solver in ["lm", "trf", "global"] {
        let r = fit(
            &gaussian_graph(3.0, 0.4, 0.7, false),
            vec![dataset(1.0)],
            &options(solver, 200),
        )
        .unwrap_or_else(|e| panic!("{solver}: {e}"));
        assert!(r.termination.is_some(), "{solver}");
        assert!(r.stationarity.is_none(), "{solver}: gate not applied");
    }
}

#[test]
fn irls_and_global_carry_the_inner_fit_record() {
    for solver in ["irls:huber", "irls:cauchy", "global"] {
        let r = run(solver, 200);
        assert!(r.termination.is_some(), "{solver}");
        assert!(r.stationarity.is_some(), "{solver}");
    }
}

/// Data at 1e300 overflow the residual on the faer-native drivers: a
/// `numerical_error`, distinct on the wire from a budget stop and from a
/// convergence key.
#[test]
fn overflowing_data_gives_numerical_error() {
    for solver in ["lm", "trf", "geodesic", "dogleg", "newton-cg"] {
        let r = fit(
            &gaussian_graph(2.5, 0.1, 0.9, true),
            vec![dataset(1e300)],
            &options(solver, 200),
        )
        .unwrap_or_else(|e| panic!("{solver}: {e}"));
        assert_eq!(
            r.termination,
            Some(TerminationKind::NumericalError),
            "{solver}: message {}",
            r.message
        );
        assert!(!r.success);
    }
    let numerical = serde_json::to_value(
        fit(
            &gaussian_graph(2.5, 0.1, 0.9, true),
            vec![dataset(1e300)],
            &options("lm", 200),
        )
        .expect("fit"),
    )
    .expect("serialise");
    let budget = serde_json::to_value(run_far("lm", 2)).expect("serialise");
    let converged = serde_json::to_value(run("lm", 200)).expect("serialise");
    let keys = [
        &numerical["termination"],
        &budget["termination"],
        &converged["termination"],
    ];
    assert_ne!(keys[0], keys[1]);
    assert_ne!(keys[0], keys[2]);
    assert_ne!(keys[1], keys[2]);
}

/// A fit that runs until no step lowers the cost (a tolerance no step can
/// meet) ends at the minimum as `converged_at_floor` with `lm`, `trf`,
/// `geodesic`, `irls` and bounded `varpro`, and is a success.
#[test]
fn a_fit_run_to_the_rounding_of_its_cost_is_converged() {
    let mut graph = gaussian_graph(2.5, 0.1, 0.9, true);
    let sigma = graph.nodes[0].parameters.get_mut("sigma").expect("sigma");
    sigma.min = 0.01;
    let end = |solver: &str| {
        let options = FitOptionsSpec {
            tolerance: 1e-300,
            ..options(solver, 200)
        };
        fit(&graph, vec![dataset(1.0)], &options).unwrap_or_else(|e| panic!("{solver}: {e}"))
    };
    for solver in ["lm", "trf", "geodesic", "irls:huber", "varpro"] {
        let r = end(solver);
        assert_eq!(r.message, "converged_at_floor", "{solver}");
        assert_eq!(r.termination, Some(TerminationKind::ConvergedAtFloor));
        assert!(r.success, "{solver}");
    }
}
