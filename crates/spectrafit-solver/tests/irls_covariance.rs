//! Standard errors of `irls` fits.
//!
//! Without σ, `irls` reports Huber's covariance of an M-estimator,
//! `K²·s²·[Σψ(u_i)²/(n − h − r)] / [Σψ'(u_i)/n]²·(JᵀJ)⁻¹`, with the robust
//! (MAD) scale `s`, `u_i = (y_i − ŷ_i)/s`, `K = 1 + (r/n)·var(ψ')/mean(ψ')²`
//! and the unweighted Jacobian `J`. The standard errors are therefore in data
//! units: they equal `lm`'s when every residual lies where `ψ(u) = u`, they
//! scale linearly with the data, and on data with outliers they match the
//! spread of the estimates over repeated noise draws. When the fit is exact
//! (the exact-fit property of Rousseeuw and Leroy 1987, detected as the MAD
//! scale at or below `1e-12·(max y − min y)` or at most `1e-6` times the RMS
//! of the residuals) they are withheld with a warning; an offset of the data
//! does not change that decision, and heavily contaminated data are not
//! exact fits.
//!
//! With σ the σ are the noise and the covariance of the final weighted pass
//! is taken as is: the standard errors scale with σ.

use spectrafit_solver::fit;
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, JacobianMode, MeasurementSpec, ModelNodeSpec,
    ModelTypeStr, ParameterSpec, ResultWarningKind,
};

/// Free parameters of the single-Gaussian model, in report order.
const KEYS: [&str; 3] = ["g.amplitude", "g.center", "g.sigma"];

/// The robust solvers whose covariance is tested.
const IRLS_SOLVERS: [&str; 3] = ["irls", "irls:bisquare", "irls:cauchy"];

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

/// One Gaussian started at amplitude `0.9·s`, centre 0.25, width 0.75.
fn gaussian_graph(s: f64) -> FitGraphSpec {
    gaussian_from([0.9 * s, 0.25, 0.75])
}

/// One Gaussian started at `[amplitude, center, sigma]`.
fn gaussian_from(start: [f64; 3]) -> FitGraphSpec {
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![ModelNodeSpec {
            shared: Default::default(),
            id: "g".into(),
            model_type: ModelTypeStr::Gaussian,
            parameters: [
                ("amplitude", free(start[0])),
                ("center", free(start[1])),
                ("sigma", free(start[2])),
            ]
            .into_iter()
            .map(|(k, p)| (k.to_string(), p))
            .collect(),
            dataset_index: None,
            table: None,
        }],
        expr_edges: vec![],
    }
}

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        schema_version: None,
        solver: solver.to_string(),
        max_iterations: 200,
        tolerance: 1e-10,
        ..Default::default()
    }
}

/// Fixed-seed LCG with Box–Muller: `n` standard normal deviates.
fn normal(seed: u64, n: usize) -> Vec<f64> {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut uniform = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let (u1, u2) = (uniform(), uniform());
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        })
        .collect()
}

fn grid(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| -5.0 + 10.0 * i as f64 / (n - 1) as f64)
        .collect()
}

/// The true curve: amplitude 1, centre 0.3, width 0.8.
fn truth(x: f64) -> f64 {
    (-(x - 0.3).powi(2) / (2.0 * 0.8 * 0.8)).exp()
}

/// Every eleventh point, from the fifth on, carries an outlier of `+0.4`
/// (15 of 161 points).
fn is_outlier(i: usize) -> bool {
    i % 11 == 4
}

fn measurement(y: Vec<f64>, sigma: Option<Vec<f64>>) -> MeasurementSpec {
    MeasurementSpec {
        schema_version: None,
        x: vec![grid(y.len())],
        y,
        sigma,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

/// `s·(truth + 0.01·N(0,1) + outliers)` on 161 points.
fn outlier_data(seed: u64, s: f64) -> Vec<f64> {
    let x = grid(161);
    let e = normal(seed, x.len());
    x.iter()
        .enumerate()
        .map(|(i, &xi)| {
            let spike = if is_outlier(i) { 0.4 } else { 0.0 };
            s * (truth(xi) + 0.01 * e[i] + spike)
        })
        .collect()
}

fn stderrs(r: &FitResultSpec) -> Vec<f64> {
    KEYS.iter()
        .map(|k| {
            r.parameters[*k]
                .stderr
                .unwrap_or_else(|| panic!("{k} has no stderr"))
        })
        .collect()
}

fn unidentified(r: &FitResultSpec) -> bool {
    r.warnings
        .iter()
        .any(|w| w.kind == ResultWarningKind::ParameterUnidentified)
}

fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs()
}

/// Residuals of alternating sign and equal size: the MAD scale is
/// 1.48·δ, every standardised residual 0.67, so every Huber weight is 1
/// and the robust fit is the least-squares fit.
#[test]
fn with_every_weight_one_irls_reports_the_stderrs_of_lm() {
    let x = grid(161);
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| truth(xi) + if i % 2 == 0 { 0.01 } else { -0.01 })
        .collect();
    let lm = fit(
        &gaussian_graph(1.0),
        vec![measurement(y.clone(), None)],
        &options("lm"),
    )
    .unwrap();
    let irls = fit(
        &gaussian_graph(1.0),
        vec![measurement(y, None)],
        &options("irls"),
    )
    .unwrap();
    assert!(lm.success && irls.success);
    for ((k, a), b) in KEYS.iter().zip(stderrs(&irls)).zip(stderrs(&lm)) {
        assert!(rel(a, b) < 1e-13, "{k}: irls {a} vs lm {b}");
        assert!(b > 1e-4, "{k}: lm stderr {b} is not in data units");
    }
}

/// The LM tolerances are partly absolute (the gradient falls with S²), so
/// the tolerance is set far below the default for every fit to end at
/// the same point in units of S; the covariance is what is tested here.
#[test]
fn without_sigma_irls_stderrs_scale_with_the_data() {
    let tight = FitOptionsSpec {
        tolerance: 1e-25,
        ..options("")
    };
    for solver in IRLS_SOLVERS {
        let opts = FitOptionsSpec {
            solver: solver.into(),
            ..tight.clone()
        };
        let at = |s: f64| {
            fit(
                &gaussian_graph(s),
                vec![measurement(outlier_data(3, s), None)],
                &opts,
            )
            .unwrap()
        };
        let base = at(1.0);
        assert!(base.success, "{solver}: {}", base.message);
        let se1 = stderrs(&base);
        for s in [1e-4, 1e-8, 1e-12] {
            let r = at(s);
            assert!(r.success, "{solver} S={s}: {}", r.message);
            assert!(!unidentified(&r), "{solver} S={s}: {:?}", r.warnings);
            let se = stderrs(&r);
            assert!(
                rel(se[0], s * se1[0]) < 1e-8,
                "{solver} S={s}: amplitude stderr {} vs {}",
                se[0],
                s * se1[0]
            );
            for c in 1..3 {
                assert!(
                    rel(se[c], se1[c]) < 1e-8,
                    "{solver} S={s}: {} stderr {} vs {}",
                    KEYS[c],
                    se[c],
                    se1[c]
                );
            }
        }
    }
}

/// 200 draws of the outlier data (seeds 100–299): for every parameter the
/// mean reported stderr over the empirical standard deviation of the
/// estimates lies in a band per weight function that holds Huber's
/// covariance and excludes the weighted-least-squares one
/// `Σw_i r_i²/(n − p)·(JᵀWJ)⁻¹`. On these draws Huber's form gives 1.13–1.16
/// (Huber), 0.98–1.02 (bisquare) and 0.99–1.02 (Cauchy); the
/// weighted-least-squares form gives 2.49–2.57, 0.85–0.88 and 1.18–1.21; the
/// unit-noise covariance is about 100 times too large.
#[test]
fn without_sigma_irls_stderrs_match_the_spread_over_noise_draws() {
    const DRAWS: u64 = 200;
    let bands = [(0.9, 1.3), (0.93, 1.1), (0.93, 1.1)];
    for (solver, (lo, hi)) in IRLS_SOLVERS.into_iter().zip(bands) {
        let (mut values, mut reported) = (Vec::new(), Vec::new());
        for seed in 0..DRAWS {
            let r = fit(
                &gaussian_graph(1.0),
                vec![measurement(outlier_data(100 + seed, 1.0), None)],
                &options(solver),
            )
            .unwrap();
            values.push(KEYS.map(|k| r.parameters[k].value));
            reported.push(stderrs(&r));
        }
        let n = DRAWS as f64;
        for c in 0..3 {
            let mean = values.iter().map(|v| v[c]).sum::<f64>() / n;
            let sd = (values.iter().map(|v| (v[c] - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
            let se = reported.iter().map(|s| s[c]).sum::<f64>() / n;
            assert!(
                (lo..hi).contains(&(se / sd)),
                "{solver} {}: mean stderr {se} vs empirical SD {sd}",
                KEYS[c]
            );
        }
    }
}

/// No covariance, no standard error, and only the exact-fit warning.
fn assert_withheld(r: &FitResultSpec, solver: &str) {
    assert!(r.covariance.is_none(), "{solver}");
    assert!(
        KEYS.iter().all(|k| r.parameters[*k].stderr.is_none()),
        "{solver}: {:?}",
        KEYS.map(|k| r.parameters[k].stderr)
    );
    let kinds: Vec<_> = r.warnings.iter().map(|w| w.kind).collect();
    assert_eq!(
        kinds,
        [ResultWarningKind::CovarianceIllConditioned],
        "{solver}"
    );
    assert!(
        r.warnings[0].message.starts_with("exact fit: "),
        "{solver}: {}",
        r.warnings[0].message
    );
}

/// A narrow Gaussian whose tails are exactly 0 in double precision and
/// noise-free data: more than half of the residuals are zero, the fit is
/// exact, and no covariance or standard error is reported; the result warns
/// `covariance_ill_conditioned` with the exact-fit message. Before the
/// exact-fit rule, bisquare and Cauchy reported standard errors of about
/// 1e-27 and 1e-22.
#[test]
fn without_sigma_a_collapsed_robust_scale_withholds_every_stderr() {
    let x: Vec<f64> = (0..201).map(|i| -6.0 + 12.0 * i as f64 / 200.0).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|xi| (-xi * xi / (2.0 * 0.05 * 0.05)).exp())
        .collect();
    for solver in IRLS_SOLVERS {
        let r = fit(
            &gaussian_from([0.9, 0.01, 0.06]),
            vec![MeasurementSpec {
                x: vec![x.clone()],
                ..measurement(y.clone(), None)
            }],
            &options(solver),
        )
        .unwrap();
        assert_withheld(&r, solver);
    }
}

/// Plain noise-free data (every point off zero, the fit ends a few ulp from
/// the data): the MAD scale is about 7e-15 of the spread, below the exact-fit
/// threshold, so the standard errors are withheld.
#[test]
fn without_sigma_noise_free_data_withhold_every_stderr() {
    let y: Vec<f64> = grid(161).into_iter().map(truth).collect();
    for solver in IRLS_SOLVERS {
        let r = fit(
            &gaussian_graph(1.0),
            vec![measurement(y.clone(), None)],
            &options(solver),
        )
        .unwrap();
        assert_withheld(&r, solver);
    }
}

/// The free parameters of the Gaussian plus a constant, in report order.
const OFFSET_KEYS: [&str; 4] = ["g.amplitude", "g.center", "g.sigma", "c.c"];

/// The Gaussian of [`gaussian_graph`] plus a constant started at `c`.
fn offset_graph(c: f64) -> FitGraphSpec {
    let mut g = gaussian_graph(1.0);
    g.nodes.extend([ModelNodeSpec {
        shared: Default::default(),
        id: "c".into(),
        model_type: ModelTypeStr::Constant,
        parameters: [("c".to_string(), free(c))].into_iter().collect(),
        dataset_index: None,
        table: None,
    }]);
    g
}

/// Data on a constant offset of 1e6 with noise 1e-7 (1e-13 of the largest
/// `|y|`) and outliers of 5e-6 (50 noise SD) at every eleventh point. The
/// spread of the data is 1, so the MAD scale (about 1e-7) is far above the
/// exact-fit threshold (1e-12): the standard errors are reported, and they and
/// the values match the same fit with the offset removed. The outliers get
/// the weights of the noise scale; a scale floor relative to `max |y|` (1e-6)
/// would have treated them as 5-SD points and, as an exact-fit test, withheld
/// every standard error.
#[test]
fn without_sigma_an_offset_does_not_change_the_standard_errors() {
    let x = grid(161);
    let e = normal(77, x.len());
    let shape: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| truth(xi) + 1e-7 * e[i] + if is_outlier(i) { 5e-6 } else { 0.0 })
        .collect();
    let on_offset: Vec<f64> = shape.iter().map(|v| 1e6 + v).collect();
    for solver in IRLS_SOLVERS {
        let run = |y: &[f64], c: f64| {
            fit(
                &offset_graph(c),
                vec![measurement(y.to_vec(), None)],
                &options(solver),
            )
            .unwrap()
        };
        let (with, without) = (run(&on_offset, 1e6), run(&shape, 0.0));
        assert!(with.success && without.success, "{solver}");
        assert!(with.warnings.is_empty(), "{solver}: {:?}", with.warnings);
        assert!(with.covariance.is_some(), "{solver}");
        for k in OFFSET_KEYS {
            let (a, b) = (&with.parameters[k], &without.parameters[k]);
            let (sa, sb) = (
                a.stderr.unwrap_or_else(|| panic!("{solver} {k}: withheld")),
                b.stderr.expect("offset removed"),
            );
            // The rounding of y at 1e6 (ulp 1.2e-10) moves the residuals by
            // about 1e-3 of the noise; over 300 draws the standard errors
            // differed by at most 1.5 % and the values by at most 0.1 stderr.
            assert!(rel(sa, sb) < 0.02, "{solver} {k}: {sa} vs {sb}");
            let shift = if k == "c.c" { 1e6 } else { 0.0 };
            let dv = (a.value - shift - b.value).abs();
            assert!(
                dv < 0.2 * sb,
                "{solver} {k}: values differ by {dv}, stderr {sb}"
            );
        }
    }
}

/// σ given is the noise: doubling every σ doubles every standard error,
/// whatever the residuals say. A residual-scaled covariance would not move.
#[test]
fn with_sigma_irls_stderrs_scale_with_sigma() {
    let y = outlier_data(5, 1.0);
    let at = |c: f64| {
        let sigma = vec![0.01 * c; y.len()];
        stderrs(
            &fit(
                &gaussian_graph(1.0),
                vec![measurement(y.clone(), Some(sigma))],
                &options("irls"),
            )
            .unwrap(),
        )
    };
    let (one, two) = (at(1.0), at(2.0));
    for c in 0..3 {
        assert!(
            rel(two[c], 2.0 * one[c]) < 1e-6,
            "{}: {} vs 2·{}",
            KEYS[c],
            two[c],
            one[c]
        );
    }
}

/// Two datasets, σ on one only: as for `lm`, the σ given are absolute and
/// the dataset without σ has unit σ; nothing is rescaled.
#[test]
fn irls_with_sigma_on_one_dataset_reads_sigma_as_the_noise() {
    let y = outlier_data(7, 1.0);
    let at = |c: f64| {
        let sigma = vec![0.01 * c; y.len()];
        stderrs(
            &fit(
                &gaussian_graph(1.0),
                vec![
                    measurement(y.clone(), Some(sigma)),
                    measurement(y.clone(), None),
                ],
                &options("irls"),
            )
            .unwrap(),
        )
    };
    let (one, two) = (at(1.0), at(2.0));
    assert!(rel(two[0], one[0]) > 0.1, "{} vs {}", two[0], one[0]);
}

/// The finite-difference covariance path starts from the weighted
/// Jacobian of the final pass and must remove the robust weights again.
#[test]
fn without_sigma_the_finite_difference_jacobian_gives_the_same_stderrs() {
    for solver in IRLS_SOLVERS {
        let y = outlier_data(9, 1.0);
        let run = |jacobian: JacobianMode| {
            let opts = FitOptionsSpec {
                jacobian,
                ..options(solver)
            };
            stderrs(
                &fit(
                    &gaussian_graph(1.0),
                    vec![measurement(y.clone(), None)],
                    &opts,
                )
                .unwrap(),
            )
        };
        let (analytic, fd) = (
            run(JacobianMode::Analytic),
            run(JacobianMode::FiniteDifference),
        );
        for c in 0..3 {
            assert!(
                rel(fd[c], analytic[c]) < 1e-4,
                "{solver} {}: fd {} vs analytic {}",
                KEYS[c],
                fd[c],
                analytic[c]
            );
        }
    }
}

/// No covariance, no standard error of any of `keys`, and only the exact-fit
/// warning.
fn assert_withheld_keys(r: &FitResultSpec, keys: &[&str], label: &str) {
    assert!(r.covariance.is_none(), "{label}");
    assert!(
        keys.iter().all(|k| r.parameters[*k].stderr.is_none()),
        "{label}: {:?}",
        keys.iter()
            .map(|k| r.parameters[*k].stderr)
            .collect::<Vec<_>>()
    );
    let kinds: Vec<_> = r.warnings.iter().map(|w| w.kind).collect();
    assert_eq!(
        kinds,
        [ResultWarningKind::CovarianceIllConditioned],
        "{label}"
    );
    assert!(
        r.warnings[0].message.starts_with("exact fit: "),
        "{label}: {}",
        r.warnings[0].message
    );
}

/// Whether a result carries the exact-fit warning.
fn exact_fit_warned(r: &FitResultSpec) -> bool {
    r.warnings
        .iter()
        .any(|w| w.message.starts_with("exact fit: "))
}

/// Poisson counts of a Gaussian of 3 counts at the peak (width 5 channels)
/// without background on 201 channels over [-6, 6], fitted with a Gaussian
/// plus a free constant. 179 of the 201 channels are 0; the 22 others are
/// listed as (channel, count). The robust fit pulls the constant to 0, so
/// more than half of the residuals are negligible: the fit is exact. The MAD
/// scale stops just above the floor of the scale (1e-12 of the spread of the
/// counts), so the floor test does not see it; against the RMS of the
/// residuals it is below 1e-7. Before the RMS test every weight released
/// standard errors of about 1e-10 of the true spread, with `success` and no
/// warning.
#[test]
fn without_sigma_low_counts_on_a_free_background_withhold_every_stderr() {
    const COUNTS: [(usize, f64); 22] = [
        (87, 1.0),
        (88, 1.0),
        (91, 2.0),
        (92, 2.0),
        (93, 3.0),
        (94, 4.0),
        (95, 1.0),
        (96, 2.0),
        (97, 6.0),
        (98, 4.0),
        (99, 4.0),
        (100, 4.0),
        (101, 2.0),
        (102, 1.0),
        (103, 5.0),
        (104, 3.0),
        (105, 3.0),
        (106, 2.0),
        (107, 1.0),
        (108, 1.0),
        (109, 1.0),
        (111, 2.0),
    ];
    let x: Vec<f64> = (0..201).map(|i| -6.0 + 12.0 * i as f64 / 200.0).collect();
    let mut y = vec![0.0; 201];
    for (i, c) in COUNTS {
        y[i] = c;
    }
    let mut graph = gaussian_from([2.7, 0.02, 0.28]);
    graph.nodes.extend([ModelNodeSpec {
        shared: Default::default(),
        id: "c".into(),
        model_type: ModelTypeStr::Constant,
        parameters: [("c".to_string(), free(0.1))].into_iter().collect(),
        dataset_index: None,
        table: None,
    }]);
    for solver in IRLS_SOLVERS {
        let opts = FitOptionsSpec {
            solver: solver.to_string(),
            ..Default::default()
        };
        let r = fit(
            &graph,
            vec![MeasurementSpec {
                x: vec![x.clone()],
                ..measurement(y.clone(), None)
            }],
            &opts,
        )
        .unwrap();
        assert_withheld_keys(&r, &OFFSET_KEYS, solver);
    }
}

/// Heavily contaminated data are not exact fits: a Gaussian with noise 0.01
/// and 45 % of the points moved by ±100 (1e4 noise SD), or 30 % moved up by
/// 1 (100 noise SD). The MAD scale of the residuals stays far above 1e-6 of
/// their RMS (at least 2.9e-4 and 2.3e-2 over 300 fits each of a similar
/// design), so no fit is withheld as exact.
#[test]
fn without_sigma_gross_outliers_are_not_an_exact_fit() {
    let x = grid(201);
    for seed in 0..10_u64 {
        let e = normal(1000 + seed, x.len());
        let u = normal(2000 + seed, 2 * x.len());
        let base: Vec<f64> = x
            .iter()
            .zip(&e)
            .map(|(&xi, ei)| truth(xi) + 0.01 * ei)
            .collect();
        // Standard normal deviates turned into the outlier pattern: below the
        // 45 % (30 %) quantile, about -0.126 (-0.524), a point is an outlier;
        // the sign of a second deviate sets its direction.
        let two_sided: Vec<f64> = base
            .iter()
            .enumerate()
            .map(|(i, &v)| {
                if u[2 * i] < -0.126 {
                    v + 100.0 * u[2 * i + 1].signum()
                } else {
                    v
                }
            })
            .collect();
        let one_sided: Vec<f64> = base
            .iter()
            .enumerate()
            .map(|(i, &v)| if u[2 * i] < -0.524 { v + 1.0 } else { v })
            .collect();
        for (label, y) in [("45 % two-sided", two_sided), ("30 % one-sided", one_sided)] {
            for solver in IRLS_SOLVERS {
                let r = fit(
                    &gaussian_graph(1.0),
                    vec![measurement(y.clone(), None)],
                    &options(solver),
                )
                .unwrap();
                assert!(
                    !exact_fit_warned(&r),
                    "{label}, seed {seed}, {solver}: {:?}",
                    r.warnings
                );
            }
        }
    }
}
