//! Standard errors and the covariance describe a minimum. A fit whose
//! stationarity record says that its end point is not one reports neither; every
//! other fit keeps them, also one stopped by its budget or held on a bound.

use spectrafit_solver::fit;
use spectrafit_types::{
    BoundSide, ExprEdge, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec,
    ModelNodeSpec, ModelTypeStr, NoiseScaleMode, ParameterSpec, ParameterStderrReason,
    ResultWarningKind, StderrReason, TerminationKind,
};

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

fn gaussian(id: &str, [amplitude, center, sigma]: [f64; 3]) -> ModelNodeSpec {
    let values = [
        ("amplitude", amplitude),
        ("center", center),
        ("sigma", sigma),
    ];
    ModelNodeSpec {
        shared: Default::default(),
        id: id.into(),
        model_type: ModelTypeStr::Gaussian,
        parameters: values.map(|(k, v)| (k.to_string(), free(v))).into(),
        dataset_index: None,
        table: None,
    }
}

fn graph(nodes: Vec<ModelNodeSpec>) -> FitGraphSpec {
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes,
        expr_edges: Vec::new(),
    }
}

fn axis() -> Vec<f64> {
    (0..121).map(|i| -5.0 + f64::from(i) / 12.0).collect()
}

/// A Gaussian of height 2 and width 0.8 at 0 with uniform noise of width `noise`.
fn data(seed: u64, noise: f64) -> MeasurementSpec {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut draw = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let x = axis();
    let y = x
        .iter()
        .map(|x| 2.0 * (-x * x / 1.28).exp() + noise * draw())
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
        solver: solver.into(),
        max_iterations,
        tolerance: 1e-10,
        ..FitOptionsSpec::default()
    }
}

fn run(
    graph: &FitGraphSpec,
    data: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
) -> FitResultSpec {
    fit(graph, data, options).unwrap_or_else(|e| panic!("{}: {e}", options.solver))
}

fn stationary(result: &FitResultSpec) -> bool {
    result
        .stationarity
        .as_ref()
        .expect("a free parameter")
        .stationary
}

/// Nothing derived from the covariance is left in `result`, and every free parameter
/// says why it has no standard error.
fn assert_withheld(result: &FitResultSpec, tag: &str) {
    assert!(!stationary(result) && !result.success, "{tag}");
    assert!(result.covariance.is_none(), "{tag}: covariance");
    for (key, p) in &result.parameters {
        assert_eq!((p.stderr, p.stderr_method), (None, None), "{tag}: {key}");
    }
    for key in &result.covariance_param_order {
        let p = &result.parameters[key];
        let reason = match p.at_bound {
            Some(_) => ParameterStderrReason::AtBound,
            None => ParameterStderrReason::NotStationary,
        };
        assert_eq!(p.stderr_reason, Some(reason), "{tag}: {key}");
    }
    for (key, d) in &result.derived {
        assert_eq!(d.stderr, None, "{tag}: {key}");
        assert_eq!(
            d.stderr_reason,
            Some(StderrReason::FitFailed),
            "{tag}: {key}"
        );
        assert_eq!((d.fold, d.fold_distance_se), (None, None), "{tag}: {key}");
    }
}

/// Every free parameter off its bounds has a finite standard error, the root of
/// its variance.
fn assert_kept(result: &FitResultSpec, tag: &str) {
    assert!(stationary(result), "{tag}: {:?}", result.stationarity);
    let covariance = result.covariance.as_ref().expect(tag);
    for (i, key) in result.covariance_param_order.iter().enumerate() {
        let p = &result.parameters[key];
        if p.at_bound.is_none() {
            let se = p.stderr.unwrap_or_else(|| panic!("{tag}: {key}"));
            assert!(
                (covariance[i][i].sqrt() / se - 1.0).abs() < 1e-12,
                "{tag}: {key}"
            );
        }
    }
}

/// The parameters the two warnings about undetermined parameters name.
fn named(result: &FitResultSpec) -> Vec<String> {
    let mut keys: Vec<String> = result
        .warnings
        .iter()
        .filter(|w| {
            matches!(
                w.kind,
                ResultWarningKind::ParameterUnidentified
                    | ResultWarningKind::ParameterPoorlyDetermined
            )
        })
        .flat_map(|w| w.parameters.clone())
        .collect();
    keys.sort();
    keys
}

const TWIN_START: [f64; 3] = [1.0, 0.1, 0.9];

fn twins(start: [f64; 3]) -> FitGraphSpec {
    graph(vec![gaussian("a", start), gaussian("b", start)])
}

const SIX: [&str; 6] = [
    "a.amplitude",
    "a.center",
    "a.sigma",
    "b.amplitude",
    "b.center",
    "b.sigma",
];

/// Whether the two peaks of `result` still lie on each other.
fn together(result: &FitResultSpec) -> bool {
    ["center", "sigma"].iter().all(|name| {
        let value = |id: &str| result.parameters[&format!("{id}.{name}")].value;
        (value("a") - value("b")).abs() < 1e-3
    })
}

/// Two identical peaks from one start usually stay on each other, where another start
/// finds a lower minimum. Without the rule, whether a standard error appeared there changed
/// with the last bit of the data or of the start. Rounding may also part the peaks,
/// and which fits do so can depend on the host: a pair that reaches a minimum may have errors.
#[test]
fn twins_have_no_errors_whatever_the_last_bit() {
    for solver in ["lm", "trf", "irls"] {
        let mut stayed = 0;
        for seed in [5, 6, 7, 8] {
            for variant in 0..24 {
                let mut d = data(seed, 0.02);
                let mut start = TWIN_START;
                match variant {
                    0 => {}
                    v if v % 2 == 0 => d.y[5 * v] = d.y[5 * v].next_up(),
                    v => {
                        let p = &mut start[v % 3];
                        *p = (0..v).fold(*p, |p, _| p.next_up());
                    }
                }
                let tag = format!("{solver}, seed {seed}, variant {variant}");
                let result = run(&twins(start), vec![d], &options(solver, 200));
                if !stationary(&result) {
                    assert_withheld(&result, &tag);
                }
                if together(&result) {
                    stayed += 1;
                    assert!(result.covariance.is_none(), "{tag}");
                    assert!(
                        result.parameters.values().all(|p| p.stderr.is_none()),
                        "{tag}"
                    );
                    assert_eq!(named(&result), SIX, "{tag}: {:?}", result.warnings);
                }
            }
        }
        assert!(
            stayed >= 48,
            "{solver}: {stayed} of 96 pairs stayed together"
        );
    }
}

#[test]
fn a_stationary_fit_keeps_its_errors() {
    let solvers = [
        "lm",
        "lm-legacy",
        "trf",
        "geodesic",
        "dogleg",
        "newton-cg",
        "irls",
        "global",
    ];
    let g = graph(vec![gaussian("g", [1.5, 0.2, 1.0])]);
    for solver in solvers {
        let mut options = options(solver, 200);
        options.seed = Some(1);
        let result = run(&g, vec![data(5, 0.02)], &options);
        assert!(result.success, "{solver}: {}", result.message);
        assert_kept(&result, solver);
        assert!(result.derived["g.fwhm"].stderr.is_some(), "{solver}");
    }
    let result = run(&g, vec![data(5, 0.02)], &options("varpro", 200));
    assert!(stationary(&result));
    assert!(result.parameters.values().all(|p| p.stderr.is_some()));
}

/// A fit stopped early keeps its values and has no errors; continued from them to
/// the minimum, it has both.
#[test]
fn a_budget_stop_away_from_the_minimum_has_no_errors() {
    for solver in ["lm", "trf", "geodesic", "dogleg", "newton-cg"] {
        let mut g = graph(vec![gaussian("g", [1.0, 0.5, 1.5])]);
        let stopped = run(&g, vec![data(5, 0.02)], &options(solver, 1));
        assert_eq!(stopped.termination, Some(TerminationKind::BudgetExhausted));
        assert_withheld(&stopped, solver);
        for (name, p) in &mut g.nodes[0].parameters {
            p.value = stopped.parameters[&format!("g.{name}")].value;
        }
        let finished = run(&g, vec![data(5, 0.02)], &options(solver, 200));
        assert_kept(&finished, solver);
    }
}

/// The standard errors and the covariance of VarPro follow the same rule.
#[test]
fn a_varpro_fit_stopped_early_has_no_errors() {
    let g = graph(vec![
        gaussian("a", [1.0, 3.0, 0.3]),
        gaussian("b", [1.0, -3.0, 0.3]),
    ]);
    let result = run(&g, vec![data(5, 0.02)], &options("varpro", 1));
    assert_withheld(&result, "varpro");
}

/// At a minimum on a bound the cost still falls outside the box. The point is
/// stationary for the request, so the other parameters keep their errors.
#[test]
fn a_minimum_on_a_bound_keeps_the_errors_of_the_others() {
    for solver in ["lm", "trf", "geodesic", "irls"] {
        let mut g = graph(vec![gaussian("g", [1.5, 0.5, 1.0])]);
        g.nodes[0].parameters.get_mut("center").expect("center").min = 0.2;
        let result = run(&g, vec![data(5, 0.02)], &options(solver, 200));
        assert_eq!(
            result.parameters["g.center"].at_bound,
            Some(BoundSide::Lower),
            "{solver}: {:?}",
            result.parameters["g.center"]
        );
        assert_eq!(
            result.parameters["g.center"].stderr_reason,
            Some(ParameterStderrReason::AtBound)
        );
        assert_kept(&result, solver);
    }
}

#[test]
fn estimated_noise_levels_follow_the_rule() {
    let datasets = || {
        let mut louder = data(9, 0.4);
        louder.y.iter_mut().for_each(|y| *y *= 3.0);
        vec![data(5, 0.02), louder]
    };
    let mut pair = graph(vec![
        gaussian("a", [1.5, 0.2, 1.0]),
        gaussian("b", [5.0, 0.2, 1.0]),
    ]);
    for (i, node) in pair.nodes.iter_mut().enumerate() {
        node.dataset_index = Some(i);
    }
    let per_dataset = |max_iterations| FitOptionsSpec {
        noise_scale: NoiseScaleMode::PerDataset,
        ..options("lm", max_iterations)
    };
    let settled = run(&pair, datasets(), &per_dataset(200));
    assert!(settled.success, "{}", settled.message);
    assert_kept(&settled, "settled");

    let mut far = pair.clone();
    for node in &mut far.nodes {
        node.parameters.get_mut("center").expect("center").value = 2.5;
    }
    let stopped = run(&far, datasets(), &per_dataset(1));
    assert_withheld(&stopped, "stopped");

    let twins = run(
        &twins(TWIN_START),
        vec![data(5, 0.02), data(6, 0.2)],
        &per_dataset(200),
    );
    assert!(!together(&twins) || twins.covariance.is_none(), "twins");
    if !stationary(&twins) {
        assert_withheld(&twins, "twins");
    }
    let slices = twins.dataset_slices.as_ref().expect("two datasets");
    assert!(slices
        .iter()
        .all(|s| s.noise_scale.is_some() && s.redundancy.is_some()));
}

/// A tied parameter has no error once its source has none, and says so.
#[test]
fn a_tied_parameter_follows_its_source() {
    let tied = |budget| {
        let mut g = graph(vec![
            gaussian("a", [1.0, 0.5, 1.5]),
            gaussian("b", [0.1, 3.0, 1.5]),
        ]);
        g.expr_edges = vec![ExprEdge {
            target_node: "b".into(),
            target_param: "sigma".into(),
            expression: "a.sigma".into(),
        }];
        run(&g, vec![data(5, 0.02)], &options("lm", budget))
    };
    let stopped = tied(1);
    assert_withheld(&stopped, "stopped");
    assert_eq!(
        stopped.parameters["b.sigma"].stderr_reason,
        Some(ParameterStderrReason::TiedSourceWithoutStderr)
    );
    let finished = tied(200);
    assert_kept(&finished, "finished");
    assert_eq!(
        finished.parameters["b.sigma"].stderr,
        finished.parameters["a.sigma"].stderr
    );
}

/// Without a free parameter there is no record, and the rule does not apply.
#[test]
fn a_fit_without_a_free_parameter_is_untouched() {
    let mut g = graph(vec![gaussian("g", [2.0, 0.0, 0.8])]);
    for p in g.nodes[0].parameters.values_mut() {
        p.vary = false;
    }
    let result = run(&g, vec![data(5, 0.02)], &options("lm", 200));
    assert!(result.stationarity.is_none());
    assert!(result
        .parameters
        .values()
        .all(|p| p.stderr.is_none() && p.stderr_reason.is_none()));
}

/// A fit stopped on the way gives each parameter its own reason:
///
/// | parameter | reason |
/// |---|---|
/// | free, inside its box | `not_stationary` |
/// | free, on a bound | `at_bound` |
/// | fixed | none |
/// | tied to a free parameter | `tied_source_without_stderr` |
/// | tied to a fixed parameter | `tied_no_free_dependency` |
#[test]
fn each_parameter_of_a_stopped_fit_has_its_own_reason() {
    let mut g = graph(vec![
        gaussian("a", [1.0, 0.5, 1.5]),
        gaussian("b", [0.1, 3.0, 1.5]),
    ]);
    let center = g.nodes[0].parameters.get_mut("center").expect("center");
    (center.value, center.min) = (0.5, 0.5);
    g.nodes[1].parameters.get_mut("center").expect("b").vary = false;
    let tie = |param: &str, expression: &str| ExprEdge {
        target_node: "b".into(),
        target_param: param.into(),
        expression: expression.into(),
    };
    g.expr_edges = vec![tie("sigma", "a.sigma"), tie("amplitude", "0.1 * b.center")];
    let result = run(&g, vec![data(5, 0.02)], &options("lm", 1));
    assert_withheld(&result, "stopped");
    let want = [
        ("a.amplitude", Some(ParameterStderrReason::NotStationary)),
        ("a.center", Some(ParameterStderrReason::AtBound)),
        ("a.sigma", Some(ParameterStderrReason::NotStationary)),
        (
            "b.amplitude",
            Some(ParameterStderrReason::TiedNoFreeDependency),
        ),
        ("b.center", None),
        (
            "b.sigma",
            Some(ParameterStderrReason::TiedSourceWithoutStderr),
        ),
    ];
    for (key, reason) in want {
        assert_eq!(result.parameters[key].stderr_reason, reason, "{key}");
    }
    let wire = serde_json::to_value(&result.parameters["a.sigma"]).expect("json");
    assert_eq!(wire["stderr_reason"], "not_stationary");
}

/// Errors withheld for another reason at a stationary end point are not called
/// `not_stationary`: a start at which the model reacts to nothing, and a penalised fit.
#[test]
fn errors_missing_at_a_stationary_point_have_another_reason() {
    let far = graph(vec![gaussian("g", [2.0, 1000.0, 0.8])]);
    let flat = run(&far, vec![data(5, 0.02)], &options("lm", 200));
    assert_eq!(flat.termination, Some(TerminationKind::NotConverged));
    let penalised = FitOptionsSpec {
        ridge: Some(1e-3),
        ..options("varpro", 200)
    };
    let near = graph(vec![gaussian("g", [1.5, 0.2, 1.0])]);
    let ridge = run(&near, vec![data(5, 0.02)], &penalised);
    assert!(ridge.success, "{}", ridge.message);
    for (result, tag) in [(flat, "flat"), (ridge, "ridge")] {
        assert!(stationary(&result), "{tag}");
        for (key, p) in &result.parameters {
            assert_eq!((p.stderr, p.stderr_reason), (None, None), "{tag}: {key}");
        }
    }
}
