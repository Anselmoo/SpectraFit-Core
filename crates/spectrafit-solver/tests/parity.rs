//! Parity harness: the faer-native trust-region core (the default `solver =
//! "lm"`) must match the proven `levenberg-marquardt` crate (`solver =
//! "lm-legacy"`) on the same problems, at the same tolerance.
//!
//! Asserts, per case:
//! * every free parameter agrees (tight relative/absolute tolerance),
//! * χ² agrees,
//! * the faer path does not blow up the work budget (`n_func_evals`) — the
//!   whole point is "fewer iterations, faster", so faer must not regress into
//!   many-more-iterations.
//!
//! The cases cover the normal-equations regime (`m ≫ p`) and, with many
//! peaks, the SVD regime.

#[path = "common/parity_scenarios.rs"]
mod scenarios;

use scenarios::{free_peak, gaussian, graph, grid, options, Scenario};
use spectrafit_solver::fit;
use spectrafit_types::FitResultSpec;

/// Run a graph/dataset through both engines and assert parity.
fn assert_parity(
    scenario: &Scenario,
    value_eps: f64,
    budget_ratio: f64,
) -> (FitResultSpec, FitResultSpec) {
    let Scenario {
        name: label,
        graph,
        data,
        ..
    } = scenario;
    let legacy = fit(graph, vec![data.clone()], &options("lm-legacy")).expect("legacy fit");
    let faer = fit(graph, vec![data.clone()], &options("lm")).expect("faer fit");

    assert!(
        legacy.success,
        "[{label}] legacy did not converge: {}",
        legacy.message
    );
    assert!(
        faer.success,
        "[{label}] faer did not converge: {}",
        faer.message
    );

    for (key, lp) in &legacy.parameters {
        if !lp.vary {
            continue;
        }
        let fp = faer
            .parameters
            .get(key)
            .unwrap_or_else(|| panic!("[{label}] faer missing param {key}"));
        let diff = (lp.value - fp.value).abs();
        let tol = value_eps * lp.value.abs().max(1.0);
        assert!(
            diff <= tol,
            "[{label}] param {key}: legacy={} faer={} |Δ|={diff} > {tol}",
            lp.value,
            fp.value
        );
    }

    // χ² agreement (both are tiny for clean data; compare absolute + relative).
    let chi2_diff = (legacy.chi2 - faer.chi2).abs();
    let chi2_tol = 1e-6 * legacy.chi2.abs().max(1e-9);
    assert!(
        chi2_diff <= chi2_tol,
        "[{label}] chi2: legacy={} faer={} |Δ|={chi2_diff} > {chi2_tol}",
        legacy.chi2,
        faer.chi2
    );

    // Work budget: faer must not need dramatically more residual evaluations.
    let lf = legacy.n_func_evals.unwrap_or(0);
    let ff = faer.n_func_evals.unwrap_or(0);
    assert!(
        ff <= (lf as f64 * budget_ratio).ceil() as u64 + 5,
        "[{label}] faer n_func_evals={ff} regressed vs legacy={lf} (ratio {budget_ratio})"
    );

    (legacy, faer)
}

#[test]
fn parity_single_gaussian() {
    assert_parity(&scenarios::single_gaussian(), 1e-6, 1.5);
}

#[test]
fn parity_two_gaussians() {
    assert_parity(&scenarios::two_gaussians(), 1e-5, 1.5);
}

#[test]
fn parity_gaussian_plus_constant() {
    assert_parity(&scenarios::gaussian_plus_constant(), 1e-5, 1.5);
}

#[test]
fn parity_sigma_weighted() {
    assert_parity(&scenarios::sigma_weighted(), 1e-5, 1.5);
}

/// On-demand wall-time comparison (not a CI gate — timing is machine-dependent).
/// Run with: `cargo test -p spectrafit-solver --test parity --release -- --ignored --nocapture`
#[test]
#[ignore = "timing spot-check; run manually with --ignored --nocapture"]
fn timing_large_n_single_gaussian() {
    let x = grid(50_000, -5.0, 5.0);
    let y: Vec<f64> = x.iter().map(|&xi| gaussian(xi, 5.0, 0.3, 0.9)).collect();
    let data = scenarios::data(x, y);
    let graph = graph(vec![free_peak("g", 4.0, 0.0, 1.2)]);
    for solver in ["lm-legacy", "lm"] {
        let t0 = std::time::Instant::now();
        let r = fit(&graph, vec![data.clone()], &options(solver)).unwrap();
        let dt = t0.elapsed();
        println!(
            "[timing] solver={solver:<9} {:?}  iters={} nfev={:?} chi2={:.3e} success={}",
            dt, r.n_iter, r.n_func_evals, r.chi2, r.success
        );
    }
}

#[test]
fn parity_bounded() {
    assert_parity(&scenarios::bounded_gaussian(), 1e-5, 1.5);
}

#[test]
fn varpro_follows_an_equality_and_rejects_other_ties() {
    // A width that equals another one is the same nonlinear parameter. The fit agrees with LM, the
    // standard errors with it.
    let Scenario {
        mut graph,
        mut data,
        ..
    } = scenarios::tied_pair();
    let peak = |x: f64, a: f64, c: f64| a * (-0.5 * ((x - c) / 0.6).powi(2)).exp();
    let y = |&x: &f64| peak(x, 2.0, -0.9) + peak(x, 1.2, 1.1) + 0.01 * (9.0 * x).sin();
    data.y = data.x[0].iter().map(y).collect();
    let run = |graph: &spectrafit_types::FitGraphSpec, solver| {
        fit(graph, vec![data.clone()], &options(solver))
    };
    let projected = run(&graph, "varpro").expect("an equality");
    let joint = run(&graph, "lm").expect("lm");
    assert!(projected.success && joint.success, "{}", projected.message);
    for (key, p) in &projected.parameters {
        let q = &joint.parameters[key];
        assert!((p.value - q.value).abs() < 1e-6, "{key}");
        let (a, b) = (p.stderr.unwrap_or(-1.0), q.stderr.unwrap_or(-1.0));
        assert!((a - b).abs() <= 1e-5 * b.abs() + 1e-9, "{key}: {a} {b}");
    }

    // Any other expression, and one on a height, is refused rather than fitted wrong.
    graph.expr_edges[0].expression = "2 * a.sigma".into();
    let err = run(&graph, "varpro").expect_err("a factor is refused");
    assert!(err.to_string().contains("'b.sigma' is tied"), "{err}");
    graph.expr_edges[0].target_param = "amplitude".into();
    graph.expr_edges[0].expression = "a.amplitude".into();
    let err = run(&graph, "varpro").expect_err("a tied height is refused");
    assert!(err.to_string().contains("'b.amplitude' is tied"), "{err}");

    // The other way to write a tie, on another parameter.
    let mut inline = graph;
    inline.expr_edges.clear();
    let center = inline.nodes[1].parameters.get_mut("center");
    center.expect("b.center").expr = Some("a.center + 2".into());
    let err = fit(&inline, vec![data], &options("varpro")).expect_err("a tie is refused");
    assert!(err.to_string().contains("'b.center' is tied"), "{err}");
}

#[test]
fn trf_converges_within_bounds() {
    // Bounded Gaussian recovery via `solver="trf"` (the LM core with Coleman–Li
    // bound-distance scaling). True params sit inside the box.
    let Scenario { graph, data, .. } = scenarios::inside_bounds();
    let r = fit(&graph, vec![data], &options("trf")).expect("trf fit");
    assert!(r.success, "trf should converge: {}", r.message);
    // Recovered params, and all within their bounds.
    let a = r.parameters["g.amplitude"].value;
    let c = r.parameters["g.center"].value;
    let s = r.parameters["g.sigma"].value;
    assert!((a - 5.0).abs() < 1e-2, "amplitude {a}");
    assert!((c - 2.0).abs() < 1e-2, "center {c}");
    assert!((s - 0.5).abs() < 1e-2, "sigma {s}");
    assert!((0.0..=10.0).contains(&a) && (-1.0..=5.0).contains(&c) && (0.1..=3.0).contains(&s));
    assert!(r.chi2 < 1e-6, "trf chi2 {}", r.chi2);
}

#[test]
fn parity_many_peaks_svd_regime() {
    // Looser value tol (45 params) and a lenient work budget — the SVD step is
    // correct but not yet iteration-optimised (factorises per λ-trial).
    let (legacy, faer) = assert_parity(&scenarios::many_peaks(), 1e-3, 8.0);
    assert!(faer.parameters.len() == legacy.parameters.len());
    assert!(
        faer.chi2 < 1e-6,
        "faer chi2 should be ~0 for clean data: {}",
        faer.chi2
    );
}

#[test]
fn new_trust_region_solvers_recover_single_gaussian_end_to_end() {
    // Drive dogleg and newton-cg through the full fit() dispatch + LmProblem +
    // post-fit path (not just the standalone subproblem unit tests) and confirm
    // each recovers a single Gaussian to ~machine precision.
    let (true_a, true_c, true_s) = (5.0, 2.0, 0.5);
    let s = scenarios::single_gaussian_other_steps();
    for solver in s.solvers {
        let res = fit(&s.graph, vec![s.data.clone()], &options(solver))
            .unwrap_or_else(|e| panic!("[{solver}] fit error: {e:?}"));
        assert!(res.success, "[{solver}] did not converge: {}", res.message);
        let a = res.parameters["g.amplitude"].value;
        let c = res.parameters["g.center"].value;
        let width = res.parameters["g.sigma"].value;
        assert!((a - true_a).abs() < 1e-4, "[{solver}] amplitude {a}");
        assert!((c - true_c).abs() < 1e-4, "[{solver}] center {c}");
        // σ is recovered up to its sign (the model depends on σ²).
        assert!(
            (width.abs() - true_s).abs() < 1e-4,
            "[{solver}] sigma {width}"
        );
        assert!(res.chi2 < 1e-8, "[{solver}] chi2 {}", res.chi2);
    }
}
