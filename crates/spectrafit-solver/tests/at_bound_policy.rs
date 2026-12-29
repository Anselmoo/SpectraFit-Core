//! The report of a fit that ends with a free parameter on a finite bound.
//!
//! The parameter on the bound is flagged (`at_bound`), has no standard error
//! (`stderr_reason = at_bound`), and is held in the covariance: the other
//! standard errors are those of the same fit with that parameter fixed at
//! the bound (with `sigma`, where no χ²/dof scale enters, they are equal),
//! and its row and column of the covariance are zero. `dof` still counts it,
//! a typed warning names it, and a derived quantity that depends on it is
//! withheld with the same reason. A fit with no parameter on a bound carries
//! none of these fields. Fits run at `tolerance = 1e-12`, so that the solvers
//! reach the same point to well within the 1e-6 comparison.

use std::collections::BTreeMap;

use spectrafit_solver::fit;
use spectrafit_types::{
    BoundSide, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec,
    ModelTypeStr, ParameterSpec, ParameterStderrReason, ResultWarningKind, StderrReason,
};

const INF: f64 = f64::INFINITY;

fn param(value: f64, max: f64, vary: bool) -> ParameterSpec {
    ParameterSpec {
        value,
        min: -INF,
        max,
        vary,
        expr: None,
        scale: None,
    }
}

/// Gaussian (amplitude `amp`, bound `amp_max`, free or fixed) plus a linear
/// background.
fn graph(amp: f64, amp_max: f64, amp_vary: bool) -> FitGraphSpec {
    let node = |id: &str, t: ModelTypeStr, ps: Vec<(&str, ParameterSpec)>| ModelNodeSpec {
        shared: Default::default(),
        id: id.into(),
        model_type: t,
        parameters: ps
            .into_iter()
            .map(|(n, p)| (n.to_string(), p))
            .collect::<BTreeMap<_, _>>()
            .into_iter()
            .collect(),
        dataset_index: None,
        table: None,
    };
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![
            node(
                "p",
                ModelTypeStr::Gaussian,
                vec![
                    ("amplitude", param(amp, amp_max, amp_vary)),
                    ("center", param(0.2, INF, true)),
                    ("sigma", param(1.3, INF, true)),
                ],
            ),
            node(
                "b",
                ModelTypeStr::Linear,
                vec![
                    ("slope", param(0.0, INF, true)),
                    ("intercept", param(0.0, INF, true)),
                ],
            ),
        ],
        expr_edges: vec![],
    }
}

/// Truth amplitude 2, centre 0.5, sigma 1, background `0.3·x + 1`, 321
/// points, σ = 0.01 and deterministic noise of that size.
fn data() -> MeasurementSpec {
    let n = 321;
    let x: Vec<f64> = (0..n)
        .map(|i| -8.0 + 16.0 * i as f64 / (n - 1) as f64)
        .collect();
    let mut seed = 977_u64;
    let y = x
        .iter()
        .map(|&xi| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (seed >> 11) as f64 / (1_u64 << 53) as f64;
            2.0 * (-(xi - 0.5).powi(2) / 2.0).exp() + 0.3 * xi + 1.0 + 0.0346 * (u - 0.5)
        })
        .collect();
    MeasurementSpec {
        schema_version: None,
        x: vec![x],
        y,
        sigma: Some(vec![0.01; n]),
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

fn run(g: &FitGraphSpec, solver: &str) -> FitResultSpec {
    let options = FitOptionsSpec {
        solver: solver.into(),
        max_iterations: 300,
        tolerance: 1e-12,
        seed: (solver == "global").then_some(42),
        ..FitOptionsSpec::default()
    };
    fit(g, vec![data()], &options).expect("fit")
}

/// Solvers whose bounded fits land exactly on an active bound (projection
/// onto the box, or the bounded variable projection).
const LANDING: [&str; 5] = ["lm", "trf", "geodesic", "auto", "varpro"];

#[test]
fn a_parameter_on_its_bound_is_flagged_and_held() {
    let fixed = run(&graph(1.5, INF, false), "lm");
    for solver in LANDING {
        let r = run(&graph(1.4, 1.5, true), solver);
        let amp = &r.parameters["p.amplitude"];
        assert_eq!(amp.value, 1.5, "{solver}");
        assert_eq!(amp.at_bound, Some(BoundSide::Upper), "{solver}");
        assert_eq!(amp.stderr, None, "{solver}");
        assert_eq!(
            amp.stderr_reason,
            Some(ParameterStderrReason::AtBound),
            "{solver}"
        );
        assert_eq!(
            r.dof,
            321 - 5,
            "{solver}: dof counts the parameter on its bound"
        );
        let w: Vec<_> = r
            .warnings
            .iter()
            .filter(|w| w.kind == ResultWarningKind::ParameterAtBound)
            .collect();
        assert_eq!(w.len(), 1, "{solver}");
        assert!(w[0].message.contains("p.amplitude"), "{solver}");
        // The others: the standard errors of the fit with the amplitude fixed
        // at the bound, unflagged.
        for key in ["p.center", "p.sigma", "b.slope", "b.intercept"] {
            let got = r.parameters[key].stderr.expect("stderr");
            let want = fixed.parameters[key].stderr.expect("stderr");
            assert!(
                (got - want).abs() <= 1e-6 * want,
                "{solver}: {key} stderr {got:e}, fixed-amplitude fit {want:e}"
            );
            assert_eq!(r.parameters[key].at_bound, None);
            assert_eq!(r.parameters[key].stderr_reason, None);
        }
        if let Some(cov) = &r.covariance {
            let i = r
                .covariance_param_order
                .iter()
                .position(|k| k == "p.amplitude")
                .expect("order");
            assert!(cov[i].iter().all(|&v| v == 0.0), "{solver}: row");
            assert!(cov.iter().all(|row| row[i] == 0.0), "{solver}: column");
        }
        // Derived quantities that depend on the amplitude are withheld.
        for q in ["p.height", "p.area"] {
            let d = &r.derived[q];
            assert_eq!(d.stderr, None, "{solver}: {q}");
            let want = if r.covariance.is_some() {
                StderrReason::AtBound
            } else {
                StderrReason::NoCovariance
            };
            assert_eq!(d.stderr_reason, Some(want), "{solver}: {q}");
        }
        if r.covariance.is_some() {
            assert!(r.derived["p.fwhm"].stderr.is_some(), "{solver}: fwhm");
        }
    }
}

/// The same report on a lower bound: `amplitude.min = 2.5` above the truth 2
/// binds, on every landing solver.
#[test]
fn a_parameter_on_its_lower_bound_is_flagged_and_held() {
    let fixed = run(&graph(2.5, INF, false), "lm");
    let mut bounded = graph(2.6, INF, true);
    bounded.nodes[0]
        .parameters
        .get_mut("amplitude")
        .expect("amplitude")
        .min = 2.5;
    for solver in LANDING {
        let r = run(&bounded, solver);
        let amp = &r.parameters["p.amplitude"];
        assert_eq!(amp.value, 2.5, "{solver}");
        assert_eq!(amp.at_bound, Some(BoundSide::Lower), "{solver}");
        assert_eq!(amp.stderr, None, "{solver}");
        assert_eq!(
            amp.stderr_reason,
            Some(ParameterStderrReason::AtBound),
            "{solver}"
        );
        assert_eq!(amp.min, Some(2.5), "{solver}");
        assert_eq!(r.dof, 321 - 5, "{solver}");
        assert_eq!(
            r.warnings.iter().map(|w| w.kind).collect::<Vec<_>>(),
            vec![ResultWarningKind::ParameterAtBound],
            "{solver}"
        );
        assert!(r.warnings[0].message.contains("p.amplitude"), "{solver}");
        for key in ["p.center", "p.sigma", "b.slope", "b.intercept"] {
            let got = r.parameters[key].stderr.expect("stderr");
            let want = fixed.parameters[key].stderr.expect("stderr");
            assert!(
                (got - want).abs() <= 1e-6 * want,
                "{solver}: {key} stderr {got:e}, fixed-amplitude fit {want:e}"
            );
            assert_eq!(r.parameters[key].at_bound, None, "{solver}: {key}");
        }
        if let Some(cov) = &r.covariance {
            let i = r
                .covariance_param_order
                .iter()
                .position(|k| k == "p.amplitude")
                .expect("order");
            assert!(cov[i].iter().all(|&v| v == 0.0), "{solver}: row");
            assert!(cov.iter().all(|row| row[i] == 0.0), "{solver}: column");
        }
        let want = if r.covariance.is_some() {
            StderrReason::AtBound
        } else {
            StderrReason::NoCovariance
        };
        for q in ["p.height", "p.area"] {
            let d = &r.derived[q];
            assert_eq!(d.stderr, None, "{solver}: {q}");
            assert_eq!(d.stderr_reason, Some(want), "{solver}: {q}");
        }
        if r.covariance.is_some() {
            assert!(r.derived["p.fwhm"].stderr.is_some(), "{solver}: fwhm");
        }
    }
}

/// Inside the box, nothing is flagged and the JSON carries none of the new
/// keys; the same request without bounds serialises identically. Every
/// solver, `global` included, reports the bounds of the request.
#[test]
fn a_fit_inside_its_box_carries_no_bound_fields() {
    for solver in LANDING.into_iter().chain(["global"]) {
        let r = run(&graph(1.4, 10.0, true), solver);
        for (key, p) in &r.parameters {
            let max = (key == "p.amplitude").then_some(10.0);
            assert_eq!(
                (finite(p.min), finite(p.max)),
                (None, max),
                "{solver}: {key}"
            );
        }
        assert!(r.parameters.values().all(|p| p.at_bound.is_none()));
        assert!(r.parameters.values().all(|p| p.stderr_reason.is_none()));
        assert!(r.warnings.is_empty(), "{solver}");
        let json = serde_json::to_string(&r).expect("json");
        assert!(!json.contains("at_bound"), "{solver}");
        assert!(!json.contains("stderr_reason\":\"at_bound"), "{solver}");
    }
}

/// `global` binds the bounds of the request like every other solver: on a
/// binding user bound the parameter is flagged and held.
#[test]
fn global_flags_a_binding_user_bound() {
    let fixed = run(&graph(1.5, INF, false), "lm");
    let r = run(&graph(1.4, 1.5, true), "global");
    let amp = &r.parameters["p.amplitude"];
    assert_eq!(amp.value, 1.5);
    assert_eq!(amp.at_bound, Some(BoundSide::Upper));
    assert_eq!(amp.stderr, None);
    assert_eq!(amp.stderr_reason, Some(ParameterStderrReason::AtBound));
    assert_eq!(amp.max, Some(1.5));
    assert_eq!(
        r.warnings.iter().map(|w| w.kind).collect::<Vec<_>>(),
        vec![ResultWarningKind::ParameterAtBound]
    );
    for key in ["p.center", "p.sigma", "b.slope", "b.intercept"] {
        let got = r.parameters[key].stderr.expect("stderr");
        let want = fixed.parameters[key].stderr.expect("stderr");
        assert!(
            (got - want).abs() <= 1e-6 * want,
            "{key} stderr {got:e}, fixed-amplitude fit {want:e}"
        );
        assert_eq!(r.parameters[key].at_bound, None);
    }
}

/// A finite reported bound, `None` for an unbounded side.
fn finite(bound: Option<f64>) -> Option<f64> {
    bound.filter(|b| b.is_finite())
}

/// A Gaussian centred at `x = 9`, seen on `[-8, 8]`: only its left tail is in
/// the data. Unbounded, the fit puts the centre beyond the data; `global`
/// searches the centre inside the observed x-range, an internal box the
/// request never set, which does not hold its refinements.
fn edge_graph(center_min: f64) -> FitGraphSpec {
    let mut g = graph(1.4, INF, true);
    g.nodes.truncate(1);
    let p = g.nodes[0]
        .parameters
        .get_mut("center")
        .expect("center parameter");
    p.value = 6.0;
    p.min = center_min;
    g
}

fn edge_data() -> MeasurementSpec {
    let mut d = data();
    let x = d.x[0].clone();
    let mut seed = 4_211_u64;
    d.y = x
        .iter()
        .map(|&xi| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (seed >> 11) as f64 / (1_u64 << 53) as f64;
            2.0 * (-(xi - 9.0).powi(2) / (2.0 * 1.5 * 1.5)).exp() + 0.0346 * (u - 0.5)
        })
        .collect();
    d
}

fn run_edge(g: &FitGraphSpec, solver: &str) -> FitResultSpec {
    let options = FitOptionsSpec {
        solver: solver.into(),
        max_iterations: 300,
        tolerance: 1e-12,
        seed: (solver == "global").then_some(42),
        ..FitOptionsSpec::default()
    };
    fit(g, vec![edge_data()], &options).expect("fit")
}

/// Only the bounds of the request count: the edge of `global`'s internal
/// search box (here the largest observed x, for an unbounded centre and for
/// a centre with only a lower bound) does not hold its refinement. The fit
/// leaves the box for the minimum beyond the data that `lm` finds, is
/// stationary for the request and a success, and reports the request's
/// `min` and `max`, with no parameter `at_bound` and none held in the
/// covariance.
#[test]
fn global_leaves_its_internal_search_box() {
    let x_max = *edge_data().x[0].last().expect("x");
    for center_min in [-INF, -5.0] {
        let g = edge_graph(center_min);
        let free = run_edge(&g, "lm");
        let free_c = free.parameters["p.center"].value;
        assert!(
            free_c > x_max,
            "{center_min}: the unboxed optimum lies beyond the data"
        );
        let r = run_edge(&g, "global");
        let c = &r.parameters["p.center"];
        assert!(c.value > x_max, "{center_min}: leaves the internal box");
        assert!(
            (c.value - free_c).abs() <= 1e-8 * free_c.abs(),
            "{center_min}: global {} against lm {free_c}",
            c.value
        );
        assert_eq!(c.at_bound, None, "{center_min}");
        assert_eq!(c.stderr_reason, None, "{center_min}");
        assert!(c.stderr.is_some_and(f64::is_finite), "{center_min}");
        assert_eq!(
            finite(c.min),
            finite(Some(center_min)),
            "{center_min}: request min"
        );
        assert_eq!(finite(c.max), None, "{center_min}: request max");
        assert!(r.parameters.values().all(|p| p.at_bound.is_none()));
        assert!(r.warnings.is_empty(), "{center_min}");
        let st = r.stationarity.as_ref().expect("stationarity record");
        assert!(st.stationary, "{center_min}: stationary for the request");
        assert!(r.success, "{center_min}: {}", r.message);
        let json = serde_json::to_string(&r).expect("json");
        assert!(!json.contains("at_bound"), "{center_min}");
        // The covariance has no held row.
        let cov = r.covariance.as_ref().expect("covariance");
        let i = r
            .covariance_param_order
            .iter()
            .position(|k| k == "p.center")
            .expect("order");
        assert!(cov[i][i] > 0.0, "{center_min}");
    }
}
