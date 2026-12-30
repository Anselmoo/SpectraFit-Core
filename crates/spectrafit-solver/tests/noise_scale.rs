//! Noise scales estimated per dataset: for datasets without σ beside others with one, and
//! on request when no dataset has one.
//!
//! The reference is [`line_by_hand`], which repeats a straight-line fit and the scales
//! from sums written out here, with none of the engine's linear algebra.

use serde_json::json;
use spectrafit_solver::{fit, fit_multistart};
use spectrafit_types::{
    deviance, BudgetSpec, FitGraphSpec, FitOptionsSpec, FitResultSpec, JacobianMode,
    MeasurementSpec, NoiseModelKind, NoiseScaleMode, ResultWarningKind, ResultWarningSpec,
    TerminationKind,
};

fn free(v: f64) -> serde_json::Value {
    json!({"value": v, "min": null, "max": null, "vary": true})
}

fn graph(nodes: serde_json::Value, ties: serde_json::Value) -> FitGraphSpec {
    serde_json::from_value(json!({"schema_version": "0.1", "nodes": nodes, "expr_edges": ties}))
        .expect("graph")
}

fn dataset(x: &[f64], y: Vec<f64>, sigma: Option<f64>) -> MeasurementSpec {
    let sigma = sigma.map(|s| vec![s; x.len()]);
    serde_json::from_value(json!({"x": [x], "y": y, "sigma": sigma})).expect("data")
}

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.into(),
        max_iterations: 500,
        seed: (solver == "global").then_some(5),
        ..Default::default()
    }
}

fn per_dataset(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        noise_scale: NoiseScaleMode::PerDataset,
        ..options(solver)
    }
}

fn run(g: &FitGraphSpec, data: &[MeasurementSpec], options: &FitOptionsSpec) -> FitResultSpec {
    let r = fit(g, data.to_vec(), options).expect("fit");
    assert!(r.success, "{}: {}", options.solver, r.message);
    r
}

fn rel(got: f64, want: f64) -> f64 {
    (got - want).abs() / want.abs().max(f64::MIN_POSITIVE)
}

/// A fixed sequence that looks like noise, with a spread of about 1.
fn noise(i: usize) -> f64 {
    let u = ((i * 7919 + 104_729) % 1009) as f64 / 1009.0;
    3.4 * (u - 0.5)
}

fn axis(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| -4.0 + 8.0 * i as f64 / (n - 1) as f64)
        .collect()
}

/// `n` points of the line `1 + 2x` with noise of the given size.
fn line(n: usize, size: f64, sigma: Option<f64>) -> MeasurementSpec {
    let x = axis(n);
    let y = x
        .iter()
        .enumerate()
        .map(|(i, x)| 1.0 + 2.0 * x + size * noise(i + 31 * n));
    dataset(&x, y.collect(), sigma)
}

fn line_graph() -> FitGraphSpec {
    graph(
        json!([{"id": "l", "model_type": "linear",
                "parameters": {"slope": free(1.5), "intercept": free(0.5)}}]),
        json!([]),
    )
}

/// A straight line through all datasets with one scale for each of them without σ, from
/// the normal equations: `([intercept, slope], their standard errors, scales,
/// redundancies)`.
fn line_by_hand(data: &[MeasurementSpec]) -> ([f64; 2], [f64; 2], Vec<f64>, Vec<f64>) {
    let mut scales = vec![1.0; data.len()];
    loop {
        let level = |d: usize| data[d].sigma.as_ref().map_or(scales[d], |s| s[0]);
        let (mut a, mut b) = ([0.0; 3], [0.0; 2]);
        for (d, ds) in data.iter().enumerate() {
            let w = level(d).powi(-2);
            for (x, y) in ds.x[0].iter().zip(&ds.y) {
                a = [a[0] + w, a[1] + w * x, a[2] + w * x * x];
                b = [b[0] + w * y, b[1] + w * x * y];
            }
        }
        let det = a[0] * a[2] - a[1] * a[1];
        let inverse = [a[2] / det, -a[1] / det, a[0] / det];
        let at = [
            inverse[0] * b[0] + inverse[1] * b[1],
            inverse[1] * b[0] + inverse[2] * b[1],
        ];
        let (mut next, mut spare) = (scales.clone(), vec![0.0; data.len()]);
        for (d, ds) in data.iter().enumerate() {
            let w = level(d).powi(-2);
            let lever = |x: &f64| w * (inverse[0] + 2.0 * inverse[1] * x + inverse[2] * x * x);
            spare[d] = ds.y.len() as f64 - ds.x[0].iter().map(lever).sum::<f64>();
            let points = ds.x[0].iter().zip(&ds.y);
            let rss: f64 = points.map(|(x, y)| (y - at[0] - at[1] * x).powi(2)).sum();
            if ds.sigma.is_none() {
                next[d] = (rss / spare[d]).sqrt();
            }
        }
        if scales.iter().zip(&next).all(|(s, n)| rel(*s, *n) < 1e-13) {
            let errors = [inverse[0].sqrt(), inverse[2].sqrt()];
            return (at, errors, next, spare);
        }
        scales = next;
    }
}

const SOLVERS: [&str; 9] = [
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "varpro",
    "auto",
    "global",
];

/// Every solver finds the line, its standard errors, the scales and the redundancies
/// of the fit written out by hand, with and without σ on the first dataset.
#[test]
fn every_solver_agrees_with_the_line_fitted_by_hand() {
    for sigma in [Some(0.2), None] {
        let data = [
            line(25, 0.2, sigma),
            line(14, 1.5, None),
            line(31, 0.02, None),
        ];
        let (at, errors, scales, spare) = line_by_hand(&data);
        for solver in SOLVERS {
            let r = run(&line_graph(), &data, &per_dataset(solver));
            for (i, key) in ["l.intercept", "l.slope"].iter().enumerate() {
                let p = &r.parameters[*key];
                let shift = (p.value - at[i]).abs() / errors[i];
                assert!(shift < 1e-4, "{solver} {key}: {} {}", p.value, at[i]);
                let stderr = p.stderr.expect("standard error");
                assert!(rel(stderr, errors[i]) < 1e-5, "{solver} {key}: {stderr}");
            }
            let slices = r.dataset_slices.as_ref().expect("slices");
            for (d, slice) in slices.iter().enumerate() {
                let got = slice.redundancy.expect("redundancy");
                assert!(
                    rel(got, spare[d]) < 1e-5,
                    "{solver} {d}: {got} {}",
                    spare[d]
                );
                let given = data[d].sigma.is_some();
                assert_eq!(slice.noise_scale.is_none(), given, "{solver} {d}");
                if let Some(s) = slice.noise_scale {
                    assert!(rel(s, scales[d]) < 1e-5, "{solver} {d}: {s} {}", scales[d]);
                    let again = (slice.rss.expect("rss") / got).sqrt();
                    assert!(rel(s, again) <= 1.1e-6, "{solver} {d}: not settled");
                }
            }
            let total: f64 = slices.iter().filter_map(|s| s.redundancy).sum();
            assert!(
                (total - 68.0).abs() < 1e-9,
                "{solver}: n - p is 68, got {total}"
            );
            assert!(r.warnings.is_empty(), "{solver}: {:?}", r.warnings);
        }
    }
}

/// What the statistics describe: with σ on some datasets χ² and the reduced χ² are
/// those of these datasets; without σ χ² is the RSS. AIC is the deviance with each unknown scale
/// at `rss/n`.
#[test]
fn the_statistics_say_which_datasets_they_describe() {
    for (sigma, kind) in [
        (Some(0.2), NoiseModelKind::PartialSigmaScaled),
        (None, NoiseModelKind::ScalePerDataset),
    ] {
        let data = [line(25, 0.2, sigma), line(14, 1.5, None)];
        for solver in ["lm", "varpro", "global"] {
            let r = run(&line_graph(), &data, &per_dataset(solver));
            assert_eq!(r.noise_model, Some(kind), "{solver}");
            let slices = r.dataset_slices.as_ref().expect("slices");
            let rss: Vec<f64> = slices.iter().map(|s| s.rss.expect("rss")).collect();
            assert!(rel(r.rss, rss[0] + rss[1]) < 1e-12);
            let (chi2, reduced, first) = match sigma {
                Some(s) => {
                    let chi2 = rss[0] / (s * s);
                    (chi2, chi2 / slices[0].redundancy.expect("spare"), chi2)
                }
                None => (r.rss, r.rss / 37.0, 25.0 * (rss[0] / 25.0).ln()),
            };
            assert!(rel(r.chi2, chi2) < 1e-12, "{solver}: {} {chi2}", r.chi2);
            assert!(rel(r.reduced_chi2, reduced) < 1e-12, "{solver}");
            assert_eq!(r.dof, 37);
            let want = first + 14.0 * (rss[1] / 14.0).ln();
            assert!(
                (r.aic - want - 4.0).abs() < 1e-9,
                "{solver}: {} {want}",
                r.aic
            );
            assert!((r.bic - want - 2.0 * 39f64.ln()).abs() < 1e-9, "{solver}");
            assert!((deviance(&data, &r.best_fit, kind) - want).abs() < 1e-9);
            if sigma.is_some() {
                let spare = slices[1].redundancy.expect("spare");
                assert!(
                    rel(slices[1].chi2, spare) < 3e-6,
                    "the redundancy by construction"
                );
                assert_eq!(slices[0].chi2, r.chi2);
            }
        }
    }
}

/// Peaks with nothing in common: one fit with a scale per dataset is two fits, each
/// with its own.
#[test]
fn datasets_without_a_shared_parameter_are_fitted_as_if_alone() {
    let peak = |id: &str, d: Option<usize>| {
        json!({"id": id, "model_type": "gaussian", "dataset_index": d, "parameters":
               {"amplitude": free(4.0), "center": free(0.2), "sigma": free(1.2)}})
    };
    let y = |size: f64, height: f64, seed: usize| -> Vec<f64> {
        let points = axis(40).into_iter().enumerate();
        points
            .map(|(i, x)| height * (-0.5 * x * x).exp() + size * noise(i + seed))
            .collect()
    };
    let data = [
        dataset(&axis(40), y(0.1, 5.0, 0), None),
        dataset(&axis(40), y(30.0, 900.0, 400), None),
    ];
    let mut joint = graph(json!([peak("a", Some(0)), peak("b", Some(1))]), json!([]));
    joint.nodes[1]
        .parameters
        .get_mut("amplitude")
        .expect("b")
        .value = 700.0;
    let mut alone = [
        graph(json!([peak("a", None)]), json!([])),
        graph(json!([peak("b", None)]), json!([])),
    ];
    alone[1].nodes[0]
        .parameters
        .get_mut("amplitude")
        .expect("b")
        .value = 700.0;
    let both = run(&joint, &data, &per_dataset("lm"));
    for (d, g) in alone.iter().enumerate() {
        let one = run(g, &data[d..=d], &options("lm"));
        for (key, p) in &one.parameters {
            let q = &both.parameters[key];
            let (want, got) = (p.stderr.expect("alone"), q.stderr.expect("joint"));
            assert!((q.value - p.value).abs() < 1e-5 * want, "{key}");
            assert!(rel(got, want) < 1e-5, "{key}: {got} {want}");
        }
        let slice = &both.dataset_slices.as_ref().expect("slices")[d];
        assert!((slice.redundancy.expect("spare") - 37.0).abs() < 1e-9);
        assert!(rel(slice.noise_scale.expect("scale"), one.reduced_chi2.sqrt()) < 1e-5);
    }
}

/// Two datasets that share centre and width of a peak through ties, each with its own
/// height and a background in the second, all in the unit `u` there.
fn tied_peaks(u: f64) -> FitGraphSpec {
    let held = || json!({"value": 1.0, "min": null, "max": null, "vary": false});
    let tie =
        |p: &str| json!({"target_node": "b", "target_param": p, "expression": format!("a.{p}")});
    graph(
        json!([
            {"id": "a", "model_type": "gaussian", "dataset_index": 0, "parameters":
             {"amplitude": free(9.0), "center": free(0.1), "sigma": free(1.1)}},
            {"id": "b", "model_type": "gaussian", "dataset_index": 1, "parameters":
             {"amplitude": free(9.0 * u), "center": held(), "sigma": held()}},
            {"id": "c", "model_type": "constant", "dataset_index": 1,
             "parameters": {"c": free(0.8 * u)}},
        ]),
        json!([tie("center"), tie("sigma")]),
    )
}

/// Data of [`tied_peaks`]: 60 points with σ 0.3 and `n` without, with noise `size`.
fn tied_data(n: usize, u: f64, size: f64, sigma: Option<f64>) -> [MeasurementSpec; 2] {
    let g = |x: &f64| 10.0 * (-0.5 * x * x).exp();
    let (first, second) = (axis(60), axis(n));
    let a = first.iter().enumerate().map(|(i, x)| g(x) + 0.3 * noise(i));
    let b = second
        .iter()
        .enumerate()
        .map(|(i, x)| u * (g(x) + 1.0 + size * noise(i + 99)));
    [
        dataset(&first, a.collect(), sigma),
        dataset(&second, b.collect(), None),
    ]
}

/// The unit of a dataset without σ changes the numbers in that unit and nothing else.
#[test]
fn the_unit_of_a_dataset_does_not_matter() {
    for (sigma, u) in [
        (Some(0.3), 1e3),
        (None, 1e3),
        (Some(0.3), 1e-4),
        (None, 1e-4),
    ] {
        let one = run(
            &tied_peaks(1.0),
            &tied_data(20, 1.0, 0.5, sigma),
            &per_dataset("lm"),
        );
        let other = run(
            &tied_peaks(u),
            &tied_data(20, u, 0.5, sigma),
            &per_dataset("lm"),
        );
        for (key, p) in &one.parameters {
            let q = &other.parameters[key];
            let unit = if key == "b.amplitude" || key == "c.c" {
                u
            } else {
                1.0
            };
            let (want, got) = (p.stderr.expect("error"), q.stderr.expect("error"));
            assert!(
                (q.value / unit - p.value).abs() < 1e-5 * want,
                "{key} at {u}"
            );
            assert!(rel(got / unit, want) < 1e-5, "{key} at {u}: {got} {want}");
        }
        let scale = |r: &FitResultSpec| {
            r.dataset_slices.as_ref().expect("slices")[1]
                .noise_scale
                .expect("scale")
        };
        assert!(rel(scale(&other) / u, scale(&one)) < 1e-5);
        // A deviance moves by a constant of the data, 2 n ln u.
        let shift = 2.0 * 20.0 * u.ln();
        assert!(
            (other.aic - one.aic - shift).abs() < 1e-3,
            "{}",
            other.aic - one.aic
        );
    }
}

/// A parameter on an active bound counts like a free one, as in `dof`: with one tied
/// block the redundancies still add up to `n − p`.
#[test]
fn a_parameter_on_a_bound_counts_like_a_free_one() {
    let mut g = tied_peaks(1.0);
    let c = g.nodes[2].parameters.get_mut("c").expect("c");
    (c.value, c.min) = (2.0, 1.5);
    let r = run(&g, &tied_data(20, 1.0, 0.5, Some(0.3)), &options("lm"));
    assert!(r.parameters["c.c"].at_bound.is_some());
    let slices = r.dataset_slices.as_ref().expect("slices");
    let total: f64 = slices.iter().filter_map(|s| s.redundancy).sum();
    assert!((total - 75.0).abs() < 1e-9, "{total}");
    assert_eq!(r.dof, 75);
}

/// The forced finite-difference Jacobian gives the same scales.
#[test]
fn a_finite_difference_jacobian_gives_the_same_scales() {
    let data = tied_data(20, 1.0, 0.5, Some(0.3));
    let mut fd = options("lm");
    fd.jacobian = JacobianMode::FiniteDifference;
    let (a, b) = (
        run(&tied_peaks(1.0), &data, &options("lm")),
        run(&tied_peaks(1.0), &data, &fd),
    );
    let spare = |r: &FitResultSpec| r.dataset_slices.as_ref().expect("slices")[1].redundancy;
    let (a, b) = (spare(&a).expect("spare"), spare(&b).expect("spare"));
    assert!(rel(a, b) < 1e-5, "{a} {b}");
}

/// Masked points are as if deleted: in the scale, the redundancy and everything else.
#[test]
fn a_masked_point_counts_in_no_scale() {
    for solver in ["lm", "varpro", "global"] {
        let deleted = [line(25, 0.2, Some(0.2)), line(14, 1.5, None)];
        let mut masked = deleted.clone();
        masked[1].x[0].insert(3, 0.0);
        masked[1].y.insert(3, 1e6);
        masked[1].mask = Some((0..15).map(|i| i == 3).collect());
        let (a, b) = (
            run(&line_graph(), &deleted, &options(solver)),
            run(&line_graph(), &masked, &options(solver)),
        );
        assert_eq!(a.aic, b.aic, "{solver}");
        assert_eq!(
            a.parameters["l.slope"].stderr,
            b.parameters["l.slope"].stderr
        );
        let (a, b) = (a.dataset_slices.expect("a"), b.dataset_slices.expect("b"));
        assert_eq!(a[1].noise_scale, b[1].noise_scale);
        assert_eq!((a[1].redundancy, a[1].rss), (b[1].redundancy, b[1].rss));
        assert_eq!((b[1].n_points, b[1].n_points_used), (15, Some(14)));
    }
}

/// What estimates no scale reports none, and the option changes none of it: σ on every
/// dataset, and a single dataset.
#[test]
fn the_option_changes_nothing_where_there_is_nothing_to_estimate() {
    for data in [
        vec![line(25, 0.2, Some(0.2)), line(14, 1.5, Some(1.5))],
        vec![line(25, 0.2, None)],
        vec![line(25, 0.2, Some(0.2))],
    ] {
        for solver in ["lm", "varpro", "global", "irls:huber", "irls:cauchy"] {
            let common = run(&line_graph(), &data, &options(solver));
            let each = run(&line_graph(), &data, &per_dataset(solver));
            let text = |r: &FitResultSpec| serde_json::to_string(r).expect("json");
            assert_eq!(text(&common), text(&each), "{solver}");
            for slice in common.dataset_slices.iter().flatten() {
                assert_eq!(
                    (slice.noise_scale, slice.redundancy, slice.rss),
                    (None, None, None)
                );
            }
        }
    }
}

/// Without σ the default is one common scale, and its key and slices do not change.
#[test]
fn without_sigma_the_scale_is_common_unless_asked_for() {
    let data = [line(25, 0.2, None), line(14, 1.5, None)];
    let r = run(&line_graph(), &data, &options("lm"));
    assert_eq!(r.noise_model, Some(NoiseModelKind::ScaleFromResiduals));
    assert!(r.dataset_slices.expect("slices")[0].noise_scale.is_none());
}

const ROBUST: [&str; 3] = ["irls:huber", "irls:bisquare", "irls:cauchy"];

/// `irls` estimates a robust scale for each dataset without σ, with the noise models of the other solvers,
/// and the same from finite differences.
#[test]
fn irls_estimates_a_robust_scale_per_dataset() {
    let some = [line(25, 0.2, Some(0.2)), line(24, 1.5, None)];
    let none = [line(25, 0.2, None), line(24, 1.5, None)];
    for solver in ROBUST {
        let cases = [
            (&some, options(solver), NoiseModelKind::PartialSigmaScaled),
            (&none, per_dataset(solver), NoiseModelKind::ScalePerDataset),
        ];
        for (data, analytic, kind) in cases {
            let r = run(&line_graph(), data, &analytic);
            assert_eq!(r.noise_model, Some(kind));
            assert!(r.warnings.is_empty(), "{:?}", r.warnings);
            let slices = r.dataset_slices.as_ref().expect("slices");
            assert_eq!(slices[0].noise_scale.is_none(), data[0].sigma.is_some());
            for slice in slices.iter().filter(|s| s.noise_scale.is_some()) {
                let mut sizes: Vec<f64> = slice.residuals.iter().map(|r| r.abs()).collect();
                sizes.sort_by(f64::total_cmp);
                let n = sizes.len();
                let median = 0.5 * (sizes[(n - 1) / 2] + sizes[n / 2]);
                let spare = slice.redundancy.expect("spare points");
                let want = median / 0.6745 * (n as f64 / spare).sqrt();
                assert!(
                    rel(slice.noise_scale.expect("a scale"), want) < 1e-14,
                    "{solver}"
                );
            }
            let spare: f64 = slices.iter().filter_map(|s| s.redundancy).sum();
            assert!((spare - 47.0).abs() < 1e-10);
            let differences = FitOptionsSpec {
                jacobian: JacobianMode::FiniteDifference,
                ..analytic
            };
            let other = run(&line_graph(), data, &differences);
            for key in ["l.slope", "l.intercept"] {
                let (a, b) = (&r.parameters[key], &other.parameters[key]);
                assert!(
                    rel(a.stderr.expect("a"), b.stderr.expect("b")) < 1e-5,
                    "{solver}"
                );
            }
        }
    }
}

/// A line of its own for each of two datasets, so that neither says anything about the other.
fn two_lines() -> FitGraphSpec {
    let line = |d: usize| {
        json!({"id": format!("l{d}"), "model_type": "linear", "dataset_index": d,
               "parameters": {"slope": free(1.5), "intercept": free(0.5)}})
    };
    graph(json!([line(0), line(1)]), json!([]))
}

/// The given σ count as too small from a robust scale of `r/σ` of 2 on, a robust χ² of 4 per
/// degree of freedom. Nothing else depends on the σ here, so the scale is proportional to 1/σ.
#[test]
fn irls_warns_of_a_small_sigma_from_twice_the_scatter_on() {
    let warned = |scale: f64| {
        let data = |sigma: f64| [line(25, 0.2, Some(sigma)), line(24, 1.5, None)];
        let r = run(&two_lines(), &data(1.0), &options("irls:bisquare"));
        let mut sizes: Vec<f64> = r.dataset_slices.expect("slices")[0]
            .residuals
            .iter()
            .map(|r| r.abs())
            .collect();
        sizes.sort_by(f64::total_cmp);
        let scatter = sizes[12] / 0.6745;
        let r = run(
            &two_lines(),
            &data(scatter / scale),
            &options("irls:bisquare"),
        );
        let small = |w: &&ResultWarningSpec| w.message.starts_with("sigma too small");
        r.warnings.iter().filter(small).count()
    };
    assert_eq!([1.0, 1.99, 2.01, 3.0].map(warned), [0, 0, 1, 1]);
}

/// A dataset without σ needs 2 spare points: a line of its own through 3 points leaves 1.
#[test]
fn irls_refuses_a_level_from_fewer_than_two_spare_points() {
    for solver in ROBUST {
        let bent = |y: &[f64]| dataset(&axis(y.len()), y.to_vec(), None);
        let data = |y: &[f64]| vec![line(25, 0.2, Some(0.2)), bent(y)];
        let refusal = fit(&two_lines(), data(&[0.0, 1.0, 5.0]), &options(solver))
            .expect_err("one spare point");
        assert_eq!(refusal.kind(), "too_few_spare_points", "{solver}");
        let enough = data(&[0.0, 1.0, 5.0, 6.5, 7.0]);
        assert!(
            fit(&two_lines(), enough, &options(solver)).is_ok(),
            "{solver}"
        );
    }
}

/// A budget that ends before scales and weights have settled leaves no success and no error.
#[test]
fn irls_withholds_the_errors_when_the_budget_ends_the_loop() {
    let data = [line(25, 0.2, Some(0.2)), line(24, 1.5, None)];
    for solver in ROBUST {
        let short = FitOptionsSpec {
            budget: Some(BudgetSpec {
                max_nfev: Some(9),
                ..Default::default()
            }),
            ..options(solver)
        };
        let r = fit(&line_graph(), data.to_vec(), &short).expect("a result");
        assert!(!r.success);
        assert_eq!(r.termination, Some(TerminationKind::BudgetExhausted));
        assert!(
            r.message.starts_with("noise_scale_not_settled"),
            "{}",
            r.message
        );
        assert!(r.covariance.is_none() && r.parameters["l.slope"].stderr.is_none());
    }
}

/// No scale can be had from fewer than 2 spare points or from a dataset that is
/// reproduced exactly. Every solver refuses with the same kind and names the dataset.
#[test]
fn a_scale_that_cannot_be_estimated_is_refused() {
    let exact = tied_data(20, 1.0, 0.0, Some(0.3));
    for solver in ["lm", "trf", "dogleg", "newton-cg", "global"] {
        let few = tied_data(4, 1.0, 0.5, Some(0.3));
        for (data, kind) in [(&few, "too_few_spare_points"), (&exact, "exact_fit")] {
            let e = fit(&tied_peaks(1.0), data.to_vec(), &options(solver)).expect_err(kind);
            assert_eq!(e.kind(), kind, "{solver}: {e}");
            assert!(e.to_string().contains("dataset 1:"), "{e}");
        }
    }
    for solver in ["varpro", "auto"] {
        let x = axis(20);
        let y = x.iter().map(|x| 1.0 + 2.0 * x).collect();
        let data = vec![dataset(&x, y, None), line(25, 0.2, Some(0.2))];
        let e = fit(&line_graph(), data, &options(solver)).expect_err("exact");
        assert_eq!(e.kind(), "exact_fit", "{solver}: {e}");
        assert!(e.to_string().contains("dataset 0:"), "{e}");
    }
}

/// A dataset with few spare points is fitted with a warning that names its parameters,
/// the ones it shares through ties too.
#[test]
fn few_spare_points_come_with_a_warning() {
    let r = run(
        &tied_peaks(1.0),
        &tied_data(8, 1.0, 0.5, Some(0.3)),
        &options("lm"),
    );
    let [w] = &r.warnings[..] else {
        panic!("{:?}", r.warnings)
    };
    assert_eq!(w.kind, ResultWarningKind::NoiseScaleUncertain);
    assert_eq!(w.parameters, ["a.center", "a.sigma", "b.amplitude", "c.c"]);
    assert!(w.message.contains("dataset 1 (5."), "{}", w.message);
    let r = run(
        &tied_peaks(1.0),
        &tied_data(20, 1.0, 0.5, Some(0.3)),
        &options("lm"),
    );
    assert!(r.warnings.is_empty(), "{:?}", r.warnings);
}

/// σ far too small for the misfit: the fit stands, with a warning.
#[test]
fn sigma_that_are_far_too_small_come_with_a_warning() {
    for (factor, warns) in [(0.2, true), (1.0, false)] {
        let data = tied_data(30, 1.0, 0.5, Some(0.3 * factor));
        let r = run(&tied_peaks(1.0), &data, &options("lm"));
        assert_eq!(r.reduced_chi2 > 4.0, warns, "{}", r.reduced_chi2);
        assert_eq!(r.warnings.len(), usize::from(warns), "{:?}", r.warnings);
        for w in &r.warnings {
            assert_eq!(w.kind, ResultWarningKind::NoiseScaleUncertain);
            assert_eq!(w.parameters, ["a.amplitude", "a.center", "a.sigma"]);
        }
    }
}

/// Each start of a multi-start fit is the single fit from it, scales included, and the
/// lowest AIC is the start with the lowest deviance.
#[test]
fn the_rows_of_a_multistart_fit_compare_by_aic() {
    let data = tied_data(20, 1.0, 0.5, Some(0.3));
    let g = tied_peaks(1.0);
    let starts = [vec![9.0, 0.1, 1.1, 9.0, 0.8], vec![5.0, 3.5, 0.3, 5.0, 2.0]];
    let outcome = fit_multistart(&g, &starts, data.to_vec(), &options("lm")).expect("starts");
    let rows: Vec<FitResultSpec> = outcome.rows.into_iter().filter_map(Result::ok).collect();
    assert_eq!(rows.len(), 2);
    let dev = |r: &FitResultSpec| deviance(&data, &r.best_fit, NoiseModelKind::PartialSigmaScaled);
    assert!((rows[0].aic - rows[1].aic - dev(&rows[0]) + dev(&rows[1])).abs() < 1e-9);
    let single = run(&g, &data, &options("lm"));
    assert_eq!(rows[0].aic, single.aic);
}

/// `global` finds at least the fit of `lm` from a good start, by the deviance, and its
/// record of the search stays.
#[test]
fn the_global_search_ranks_by_the_deviance() {
    for sigma in [Some(0.3), None] {
        let data = tied_data(20, 1e3, 0.5, sigma);
        let reference = run(&tied_peaks(1e3), &data, &per_dataset("lm"));
        let mut poor = tied_peaks(1e3);
        poor.nodes[0]
            .parameters
            .get_mut("center")
            .expect("center")
            .value = 3.0;
        let r = run(&poor, &data, &per_dataset("global"));
        assert!(r.aic <= reference.aic + 1e-4, "{} {}", r.aic, reference.aic);
        assert!(r.n_de_generations.is_some() && r.rng.is_some());
        let slice = &r.dataset_slices.as_ref().expect("slices")[1];
        assert!(slice.noise_scale.is_some());
    }
}

/// One constant `c` on dataset 0 and one `d` on dataset 1, or only the first.
fn levels(start: f64, second: bool) -> FitGraphSpec {
    let level = |id: &str, d: usize| {
        json!({"id": id, "model_type": "constant", "dataset_index": d,
               "parameters": {"c": free(start)}})
    };
    let nodes = [level("a", 0), level("b", 1)];
    graph(json!(nodes[..=usize::from(second)]), json!([]))
}

/// `n` points 0, 1, ..., with their own level determined by them alone leave `n − 1`
/// spare points. Rounding of the leverages puts that just beside the integer, which must
/// decide neither a refusal at 2 nor the warning at 10.
#[test]
fn a_whole_number_of_spare_points_is_judged_as_such() {
    for solver in ["lm", "trf", "dogleg", "newton-cg", "global"] {
        for n in [3usize, 4, 10, 11, 12] {
            let y: Vec<f64> = (0..n).map(|i| i as f64 - 1.0).collect();
            let given = dataset(&axis(4), vec![-1.0, 1.0, -1.0, 1.0], Some(1.0));
            let data = [given, dataset(&axis(n), y, None)];
            let r = run(&levels(0.5, true), &data, &options(solver));
            let slice = &r.dataset_slices.as_ref().expect("slices")[1];
            let spare = slice.redundancy.expect("spare");
            assert!((spare - (n - 1) as f64).abs() < 1e-12 * n as f64, "{spare}");
            assert_eq!(
                r.warnings.len(),
                usize::from(n < 11),
                "{solver} {n}: {:?}",
                r.warnings
            );
            for w in &r.warnings {
                assert!(
                    w.message.contains(&format!("({}.0)", n - 1)),
                    "{}",
                    w.message
                );
            }
        }
    }
}

/// A residual sum of squares that overflows leaves no scale to estimate. The result is no
/// fit: no success, no standard error and no covariance, from every solver that
/// returns one.
#[test]
fn a_scale_that_cannot_be_computed_withholds_the_errors() {
    let big = vec![-1e155, 1e155, -1e155, 1e155];
    let data = |sigma| {
        [
            dataset(&axis(4), vec![-1.0, 1.0, -1.0, 1.0], sigma),
            dataset(&axis(4), big.clone(), None),
        ]
    };
    for solver in ["lm", "trf", "geodesic", "dogleg", "newton-cg", "lm-legacy"] {
        for sigma in [Some(1.0), None] {
            let g = levels(0.5, false);
            let r = fit(&g, data(sigma).to_vec(), &per_dataset(solver)).expect("a result");
            assert!(!r.success && r.covariance.is_none(), "{solver}");
            assert!(
                r.parameters.values().all(|p| p.stderr.is_none()),
                "{solver}"
            );
            assert!(
                r.message.starts_with("noise_scale_not_computable ("),
                "{}",
                r.message
            );
            let kinds: Vec<_> = r.warnings.iter().map(|w| w.kind).collect();
            assert_eq!(
                kinds,
                [
                    ResultWarningKind::CovarianceIllConditioned,
                    ResultWarningKind::DatasetWithoutModel
                ],
                "{solver}"
            );
        }
    }
    // The same through a linear parameter that acts on both datasets.
    let shared = graph(
        json!([{"id": "a", "model_type": "constant", "parameters": {"c": free(0.5)}}]),
        json!([]),
    );
    for solver in ["varpro", "auto"] {
        if let Ok(r) = fit(&shared, data(Some(1.0)).to_vec(), &options(solver)) {
            assert!(!r.success && r.covariance.is_none(), "{solver}");
            assert!(
                r.parameters.values().all(|p| p.stderr.is_none()),
                "{solver}"
            );
        }
    }
}

/// A dataset that every candidate of the search reproduces is refused with the kind it has
/// from `lm`, and not as a search that diverged.
#[test]
fn the_global_search_keeps_the_kind_of_an_exact_fit() {
    let data = vec![
        dataset(&axis(4), vec![-1.0, 1.0, -1.0, 1.0], Some(1.0)),
        dataset(&axis(4), vec![0.0; 4], None),
    ];
    for solver in ["lm", "global"] {
        let e = fit(&levels(0.5, false), data.clone(), &options(solver)).expect_err("refused");
        assert_eq!(e.kind(), "exact_fit", "{solver}: {e}");
    }
}
