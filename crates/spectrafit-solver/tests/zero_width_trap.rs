//! The zero-width trap: a width with only a lower bound of 0 can
//! shrink until the line fits one or two near-duplicate samples (or no sample
//! at all) and the solver stops there. Such an end point must never be
//! reported as a success: its χ² is orders of magnitude above the fit with a
//! resolved line.
//!
//! The grids follow those of `zero_width_probe.rs`: merged scans (near-duplicate
//! abscissae), log-spaced axes and uniform axes, each with the width started
//! below the sample spacing.

use std::collections::HashMap;

use spectrafit_solver::fit;
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec,
};

const SOLVERS: [&str; 4] = ["lm", "trf", "geodesic", "auto"];

fn param(value: f64, min: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    }
}

/// A Gaussian plus a linear background; the Gaussian width starts at
/// `sigma0` with a lower bound of 0 (the trap's precondition).
fn model(amplitude: f64, center: f64, sigma0: f64) -> FitGraphSpec {
    let mut g = HashMap::new();
    g.insert("amplitude".to_string(), param(amplitude, f64::NEG_INFINITY));
    g.insert("center".to_string(), param(center, f64::NEG_INFINITY));
    g.insert("sigma".to_string(), param(sigma0, 0.0));
    let mut l = HashMap::new();
    l.insert("slope".to_string(), param(0.0, f64::NEG_INFINITY));
    l.insert("intercept".to_string(), param(1.0, f64::NEG_INFINITY));
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![
            ModelNodeSpec {
                shared: Default::default(),
                id: "p".into(),
                model_type: ModelTypeStr::Gaussian,
                parameters: g.into_iter().collect(),
                dataset_index: None,
                table: None,
            },
            ModelNodeSpec {
                shared: Default::default(),
                id: "bg".into(),
                model_type: ModelTypeStr::Linear,
                parameters: l.into_iter().collect(),
                dataset_index: None,
                table: None,
            },
        ],
        expr_edges: Vec::new(),
    }
}

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        schema_version: None,
        solver: solver.to_string(),
        max_iterations: 400,
        tolerance: 1e-10,
        ..Default::default()
    }
}

/// Deterministic pseudo-noise in [-0.5, 0.5) (fixed-seed LCG).
fn noise(seed: u64, n: usize) -> Vec<f64> {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect()
}

fn linspace(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n)
        .map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64)
        .collect()
}

/// `k` copies of a 101-point scan on [0, 20], copy `j` shifted by `j·dx`:
/// a merged measurement whose abscissae come in near-duplicate groups.
fn merged(k: usize, dx: f64) -> Vec<f64> {
    let mut x: Vec<f64> = (0..k)
        .flat_map(|j| {
            linspace(101, 0.0, 20.0)
                .into_iter()
                .map(move |v| v + j as f64 * dx)
        })
        .collect();
    x.sort_by(f64::total_cmp);
    x
}

/// 201 log-spaced points on [0.05, 20].
fn logspaced() -> Vec<f64> {
    let (a, b) = (0.05_f64.ln(), 20.0_f64.ln());
    linspace(201, a, b).into_iter().map(f64::exp).collect()
}

/// Truth: Gaussian (amplitude 100, center 10, sigma 0.8) on 0.1·x + 2, noise 1.
fn data(x: Vec<f64>, seed: u64) -> MeasurementSpec {
    let truth = model(100.0, 10.0, 0.8);
    let flat: HashMap<String, f64> = [
        ("p.amplitude", 100.0),
        ("p.center", 10.0),
        ("p.sigma", 0.8),
        ("bg.slope", 0.1),
        ("bg.intercept", 2.0),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    let clean = spectrafit_graph::evaluate(&truth, &flat, &x).expect("evaluate truth");
    let y = clean
        .iter()
        .zip(noise(seed, x.len()))
        .map(|(c, e)| c + e)
        .collect();
    MeasurementSpec {
        schema_version: None,
        sigma: None,
        x: vec![x],
        y,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

fn run(x: &[f64], sigma0: f64, solver: &str) -> FitResultSpec {
    fit(
        &model(80.0, 10.2, sigma0),
        vec![data(x.to_vec(), 7)],
        &options(solver),
    )
    .expect("fit")
}

/// A fit started at a resolved width (sigma0 = 1) is the reference χ².
/// A trapped start may fail, but it may never claim success with a χ²
/// above twice the reference.
fn assert_no_trapped_success(name: &str, x: &[f64], sigma0: f64) {
    let reference = run(x, 1.0, "lm");
    assert!(
        reference.success,
        "{name}: reference fit failed: {}",
        reference.message
    );
    for solver in SOLVERS {
        let r = run(x, sigma0, solver);
        let sigma = r.parameters["p.sigma"].value;
        assert!(
            !r.success || r.chi2 <= 2.0 * reference.chi2,
            "{name}/{solver}: success at sigma={sigma:e} with chi2={:e} (reference {:e}), message {}",
            r.chi2,
            reference.chi2,
            r.message
        );
    }
}

#[test]
fn merged_two_scans_near_duplicates_1e_3() {
    assert_no_trapped_success("merged2(1e-3)", &merged(2, 1e-3), 0.005);
}

#[test]
fn merged_two_scans_near_duplicates_1e_9() {
    assert_no_trapped_success("merged2(1e-9)", &merged(2, 1e-9), 1e-8);
}

#[test]
fn merged_scans_k_3_to_5() {
    for k in 3..=5 {
        assert_no_trapped_success(&format!("merged{k}(1e-3)"), &merged(k, 1e-3), 0.005);
    }
}

#[test]
fn log_spaced_axis() {
    assert_no_trapped_success("log", &logspaced(), 0.02);
}

#[test]
fn uniform_axis() {
    assert_no_trapped_success("uniform", &linspace(201, 0.0, 20.0), 0.005);
}

/// The restart at a resolved width recovers the reference fit on the
/// merged-scan grids: success, and a χ² within 1 % of the reference.
#[test]
fn restart_recovers_the_reference_on_merged_scans() {
    for (name, x, sigma0) in [
        ("merged2(1e-3)", merged(2, 1e-3), 0.005),
        ("merged2(1e-9)", merged(2, 1e-9), 1e-8),
        ("merged4(1e-3)", merged(4, 1e-3), 0.005),
    ] {
        let reference = run(&x, 1.0, "lm");
        for solver in SOLVERS {
            let r = run(&x, sigma0, solver);
            assert!(
                r.success && r.chi2 <= 1.01 * reference.chi2,
                "{name}/{solver}: success {} chi2 {:e} (reference {:e}), sigma {:e}, message {}",
                r.success,
                r.chi2,
                reference.chi2,
                r.parameters["p.sigma"].value,
                r.message
            );
        }
    }
}

/// The restart raises the width to twice the spacing at the line. A tie with
/// its pole exactly there cannot start, which must not hide the first fit: it
/// is returned as unresolved, as after any restart that does not help.
#[test]
fn a_restart_that_cannot_start_keeps_the_first_fit() {
    let x = merged(2, 1e-9);
    let mut graph = model(80.0, 10.2, 1e-8);
    let first = run(&x, 1e-8, "lm");
    let mut restarts = 0;
    for pair in x.windows(2) {
        let mut far = graph.nodes[0].clone();
        far.id = "far".into();
        for p in far.parameters.values_mut() {
            p.vary = false;
        }
        far.parameters.get_mut("sigma").expect("sigma").value = 1.0;
        graph.nodes.truncate(2);
        graph.nodes.push(far);
        graph.expr_edges = vec![spectrafit_types::ExprEdge {
            target_node: "far".into(),
            target_param: "center".into(),
            expression: format!("1e9 + 1 / (p.sigma - {:?})", 2.0 * (pair[1] - pair[0])),
        }];
        let r =
            fit(&graph, vec![data(x.clone(), 7)], &options("lm")).expect("the first fit stands");
        assert!(r.parameters.values().all(|p| p.value.is_finite()));
        restarts += usize::from(r.message.starts_with("unresolved_line"));
    }
    assert!(first.success, "the restart helps without the tie");
    assert!(restarts > 0, "no pole met the restart");
}

/// The raised width of the restart can be infinite in units of its scale
/// although the caller's width is not: the first fit stands then too, and no
/// error speaks of the caller's start.
#[test]
fn a_restart_whose_scaled_width_is_infinite_keeps_the_first_fit() {
    let x: Vec<f64> = merged(2, 1e-9).iter().map(|v| v * 1e3).collect();
    let mut graph = model(80.0, 10.2e3, 1e-5);
    let sigma = graph.nodes[0].parameters.get_mut("sigma").expect("sigma");
    sigma.scale = Some(1e-308);
    let mut d = data(merged(2, 1e-9), 7);
    d.x = vec![x];
    let mut unresolved = 0;
    for solver in ["lm", "trf", "geodesic", "dogleg", "newton-cg", "lm-legacy"] {
        for center in [10.2e3, 10.0e3, 9.9e3] {
            let c = graph.nodes[0].parameters.get_mut("center");
            c.expect("center").value = center;
            let r = fit(&graph, vec![d.clone()], &options(solver))
                .unwrap_or_else(|e| panic!("{solver} from {center}: {e}"));
            assert!(r.parameters.values().all(|p| p.value.is_finite()));
            unresolved += usize::from(r.message.starts_with("unresolved_line"));
        }
    }
    assert!(unresolved > 0, "no fit was restarted");
}
