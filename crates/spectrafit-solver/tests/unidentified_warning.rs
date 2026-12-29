//! The `parameter_unidentified` warning: a fit whose free parameters the data
//! do not determine at working precision (a dead peak, two collinear
//! components) names them on every solver path, also when a covariance was
//! computed, and a well-identified fit never carries it, nor does a nearly
//! collinear basis the SVD resolves (raw monomials on an offset axis). The `covariance_ill_conditioned` warning takes the numerical
//! failures (a non-finite Jacobian, a `numerical_error` stop) instead. The
//! covariance comes from an SVD of the column-equilibrated weighted
//! Jacobian, so data near the limits of double precision keep their
//! standard errors, and a peak whose tail barely reaches the data gets
//! huge, finite ones and is named.

use std::collections::HashMap;

use spectrafit_solver::fit;
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec, ResultWarningKind,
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

fn node(id: &str, model_type: ModelTypeStr, values: &[(&str, f64)]) -> ModelNodeSpec {
    ModelNodeSpec {
        shared: Default::default(),
        id: id.to_string(),
        model_type,
        parameters: values
            .iter()
            .map(|&(k, v)| (k.to_string(), free(v)))
            .collect(),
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

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        schema_version: None,
        solver: solver.to_string(),
        max_iterations: 200,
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

fn grid(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n)
        .map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64)
        .collect()
}

/// The data of `truth` on `x` plus `amp`-scaled noise, with σ when asked.
fn dataset(truth: &FitGraphSpec, x: Vec<f64>, seed: u64, amp: f64, sigma: bool) -> MeasurementSpec {
    let flat: HashMap<String, f64> = truth
        .nodes
        .iter()
        .flat_map(|n| {
            n.parameters
                .iter()
                .map(move |(k, p)| (format!("{}.{k}", n.id), p.value))
        })
        .collect();
    let clean = spectrafit_graph::evaluate(truth, &flat, &x).expect("evaluate truth");
    let y: Vec<f64> = clean
        .iter()
        .zip(noise(seed, x.len()))
        .map(|(c, e)| c + amp * e)
        .collect();
    MeasurementSpec {
        schema_version: None,
        sigma: sigma.then(|| vec![amp / 12f64.sqrt(); x.len()]),
        x: vec![x],
        y,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

/// The keys the `parameter_unidentified` warnings of `r` name, in order.
fn unidentified(r: &FitResultSpec) -> Vec<Vec<String>> {
    r.warnings
        .iter()
        .filter(|w| w.kind == ResultWarningKind::ParameterUnidentified)
        .map(|w| {
            let list = w
                .message
                .split_once(": ")
                .and_then(|(_, rest)| rest.split_once(';'))
                .map(|(keys, _)| keys)
                .unwrap_or_else(|| panic!("unexpected message {}", w.message));
            list.split(", ").map(str::to_string).collect()
        })
        .collect()
}

fn ends_at_a_stationary_point(r: &FitResultSpec) -> bool {
    r.stationarity
        .as_ref()
        .expect("a free parameter")
        .stationary
}

/// The free parameters off a bound that have no standard error.
fn missing_stderr(r: &FitResultSpec) -> Vec<String> {
    r.parameters
        .values()
        .filter(|p| p.vary && p.expr.is_none() && p.at_bound.is_none() && p.stderr.is_none())
        .map(|p| p.name.clone())
        .collect()
}

/// The single `parameter_unidentified` warning of `r` names each parameter
/// once: every free parameter off a bound without a standard error (the
/// sigma-None set), and besides those only parameters whose standard error
/// exceeds 2^26 times the larger of `|value|` and 1 (the size rule).
fn names_exactly_the_missing(r: &FitResultSpec) {
    let named = unidentified(r);
    assert_eq!(named.len(), 1, "{:?}", r.warnings);
    let mut got = named[0].clone();
    got.sort();
    let before = got.len();
    got.dedup();
    assert_eq!(got.len(), before, "a key named twice: {named:?}");
    let missing = missing_stderr(r);
    for k in &missing {
        assert!(
            got.contains(k),
            "{k} has no stderr but is not named: {named:?}"
        );
    }
    for k in got.iter().filter(|k| !missing.contains(k)) {
        let p = &r.parameters[k];
        let se = p.stderr.expect("named with a stderr");
        assert!(se > 67_108_864.0 * p.value.abs().max(1.0), "{k}: {se:e}");
    }
}

/// A Gaussian centred far outside the data: its values underflow to zero on
/// every point, so its three Jacobian columns are exactly zero and no
/// solver moves it. The live peak is well determined.
fn dead_peak() -> (FitGraphSpec, Vec<MeasurementSpec>) {
    let truth = graph(vec![node(
        "a",
        ModelTypeStr::Gaussian,
        &[("amplitude", 2.0), ("center", 0.0), ("sigma", 0.8)],
    )]);
    let data = dataset(&truth, grid(121, -5.0, 5.0), 11, 0.02, false);
    let start = graph(vec![
        node(
            "a",
            ModelTypeStr::Gaussian,
            &[("amplitude", 1.8), ("center", 0.1), ("sigma", 0.9)],
        ),
        node(
            "b",
            ModelTypeStr::Gaussian,
            &[("amplitude", 1.0), ("center", 1.0e3), ("sigma", 1.0)],
        ),
    ]);
    (start, vec![data])
}

#[test]
fn a_dead_peak_is_named_on_every_local_solver() {
    let (g, d) = dead_peak();
    for solver in [
        "lm",
        "lm-legacy",
        "trf",
        "geodesic",
        "dogleg",
        "newton-cg",
        "irls",
        "auto",
    ] {
        let r = fit(&g, d.clone(), &options(solver)).unwrap_or_else(|e| panic!("{solver}: {e}"));
        // The dead peak's zero columns are named and have no standard
        // error; the live peak keeps its standard errors, from the
        // covariance on the identifiable subspace.
        assert_eq!(
            missing_stderr(&r),
            vec!["b.amplitude", "b.center", "b.sigma"],
            "{solver}"
        );
        assert_eq!(
            unidentified(&r),
            vec![vec!["b.amplitude", "b.center", "b.sigma"]],
            "{solver}: {:?}",
            r.warnings
        );
        // `auto` routes this separable graph to VarPro, which reports no
        // covariance matrix.
        match (solver, r.covariance.as_ref()) {
            ("auto", None) => {}
            (_, cov) => {
                let cov = cov.unwrap_or_else(|| panic!("{solver}: covariance on the subspace"));
                for (i, k) in r.covariance_param_order.iter().enumerate() {
                    let dead = k.starts_with("b.");
                    assert_eq!(cov[i][i].is_nan(), dead, "{solver} {k}");
                }
            }
        }
        names_exactly_the_missing(&r);
    }
}

#[test]
fn a_dead_peak_is_named_on_varpro() {
    let (g, d) = dead_peak();
    let r = fit(&g, d, &options("varpro")).expect("varpro");
    // Only the dead peak is named and loses its standard errors.
    assert_eq!(
        unidentified(&r),
        vec![vec!["b.amplitude", "b.center", "b.sigma"]],
        "{:?}",
        r.warnings
    );
    names_exactly_the_missing(&r);
}

/// Two identical Gaussians started on the same values: the solver keeps
/// them identical, so their columns are pairwise equal and the Gram matrix
/// has a three-dimensional null space with no zero column.
#[test]
fn two_collinear_components_are_named() {
    let truth = graph(vec![node(
        "t",
        ModelTypeStr::Gaussian,
        &[("amplitude", 2.0), ("center", 0.0), ("sigma", 0.8)],
    )]);
    let d = vec![dataset(&truth, grid(121, -5.0, 5.0), 5, 0.02, false)];
    let twin = |id: &str| {
        node(
            id,
            ModelTypeStr::Gaussian,
            &[("amplitude", 1.0), ("center", 0.1), ("sigma", 0.9)],
        )
    };
    let g = graph(vec![twin("a"), twin("b")]);
    for solver in ["lm", "trf"] {
        let r = fit(&g, d.clone(), &options(solver)).unwrap_or_else(|e| panic!("{solver}: {e}"));
        assert!(
            r.covariance.is_none(),
            "{solver}: covariance of a singular Gram"
        );
        let named = unidentified(&r);
        assert_eq!(named.len(), 1, "{solver}: {:?}", r.warnings);
        assert_eq!(
            named[0],
            vec![
                "a.amplitude",
                "a.center",
                "a.sigma",
                "b.amplitude",
                "b.center",
                "b.sigma"
            ],
            "{solver}"
        );
    }
}

/// One peak of a synthetic set: node id, kernel, true parameter values.
type Peak = (&'static str, ModelTypeStr, Vec<(&'static str, f64)>);

/// Well-identified two-peak spectra at S/N 50 (two Gaussians, Gaussian +
/// Lorentzian, and pseudo-Voigt + Voigt), with and without σ, on the local
/// solvers, `auto` and (for the separable set) VarPro: every free parameter has a standard error and no result carries
/// the warning.
#[test]
fn well_identified_fits_never_warn() {
    let sets: [[Peak; 2]; 3] = [
        [
            (
                "a",
                ModelTypeStr::Gaussian,
                vec![("amplitude", 1.0), ("center", -1.5), ("sigma", 0.5)],
            ),
            (
                "b",
                ModelTypeStr::Gaussian,
                vec![("amplitude", 1.0), ("center", 1.5), ("sigma", 0.4)],
            ),
        ],
        [
            (
                "g",
                ModelTypeStr::Gaussian,
                vec![("amplitude", 1.0), ("center", -1.5), ("sigma", 0.5)],
            ),
            (
                "l",
                ModelTypeStr::Lorentzian,
                vec![("amplitude", 1.0), ("center", 1.5), ("sigma", 0.4)],
            ),
        ],
        [
            (
                "p",
                ModelTypeStr::PseudoVoigt,
                vec![
                    ("amplitude", 1.0),
                    ("center", -1.5),
                    ("sigma", 0.5),
                    ("fraction", 0.4),
                ],
            ),
            (
                "v",
                ModelTypeStr::TrueVoigt,
                vec![
                    ("amplitude", 1.0),
                    ("center", 1.5),
                    ("sigma", 0.4),
                    ("gamma", 0.3),
                ],
            ),
        ],
    ];
    let mut n_fits = 0;
    for (i, set) in sets.iter().enumerate() {
        // VarPro needs a separable graph: the two-Gaussian set.
        let solvers: &[&str] = if i == 0 {
            &["lm", "trf", "varpro", "auto"]
        } else {
            &["lm", "trf", "auto"]
        };
        let truth = graph(
            set.iter()
                .map(|(id, m, v)| node(id, m.clone(), v))
                .collect(),
        );
        // Start 10 % off in amplitude and sigma.
        let start = graph(
            set.iter()
                .map(|(id, m, v)| {
                    let shifted: Vec<(&str, f64)> = v
                        .iter()
                        .map(|&(k, val)| match k {
                            "amplitude" => (k, 0.9 * val),
                            "sigma" => (k, 1.1 * val),
                            _ => (k, val),
                        })
                        .collect();
                    node(id, m.clone(), &shifted)
                })
                .collect(),
        );
        for seed in 1..=6 {
            for sigma in [false, true] {
                let d = vec![dataset(
                    &truth,
                    grid(481, -6.0, 6.0),
                    seed,
                    0.02 * 12f64.sqrt(),
                    sigma,
                )];
                for &solver in solvers {
                    let r = fit(&start, d.clone(), &options(solver))
                        .unwrap_or_else(|e| panic!("{solver}: {e}"));
                    assert!(r.success, "{solver} seed {seed}: {}", r.message);
                    assert!(missing_stderr(&r).is_empty(), "{solver} seed {seed}");
                    assert!(
                        unidentified(&r).is_empty(),
                        "{solver} seed {seed}: {:?}",
                        r.warnings
                    );
                    n_fits += 1;
                }
            }
        }
    }
    assert_eq!(n_fits, 120);
}

// ── a covariance that exists but is numerically singular, and numerical failures ──

/// The keys the `covariance_ill_conditioned` warnings of `r` name, in order.
fn ill_conditioned(r: &FitResultSpec) -> Vec<Vec<String>> {
    r.warnings
        .iter()
        .filter(|w| w.kind == ResultWarningKind::CovarianceIllConditioned)
        .map(|w| {
            let list = w
                .message
                .split_once(": ")
                .and_then(|(_, rest)| rest.split_once(';'))
                .map(|(keys, _)| keys)
                .unwrap_or_else(|| panic!("unexpected message {}", w.message));
            list.split(", ").map(str::to_string).collect()
        })
        .collect()
}

fn held(value: f64) -> ParameterSpec {
    ParameterSpec {
        vary: false,
        ..free(value)
    }
}

/// Two identical Gaussians on the data of [`two_collinear_components_are_named`]:
/// VarPro (and `auto`, which routes there) ends at amplitudes of about
/// ±33 560. The equilibrated Jacobian has a null direction (squared
/// singular value about 3e-32 of the largest), mostly the two amplitudes
/// but with shares above √ε on the centres and widths: no standard error is
/// reported (the finite ones a Gram inverse used to give were too small by
/// 6e4 for centres and widths, 2e8 for amplitudes), and all six are named.
#[test]
fn the_varpro_twin_names_both_amplitudes() {
    let truth = graph(vec![node(
        "t",
        ModelTypeStr::Gaussian,
        &[("amplitude", 2.0), ("center", 0.0), ("sigma", 0.8)],
    )]);
    let d = vec![dataset(&truth, grid(121, -5.0, 5.0), 5, 0.02, false)];
    let twin = |id: &str| {
        node(
            id,
            ModelTypeStr::Gaussian,
            &[("amplitude", 1.0), ("center", 0.1), ("sigma", 0.9)],
        )
    };
    let g = graph(vec![twin("a"), twin("b")]);
    for solver in ["varpro", "auto"] {
        let r = fit(&g, d.clone(), &options(solver)).unwrap_or_else(|e| panic!("{solver}: {e}"));
        assert_eq!(
            missing_stderr(&r).len(),
            6,
            "{solver}: no standard error of a rank-deficient Jacobian"
        );
        let named = unidentified(&r);
        assert_eq!(named.len(), 1, "{solver}: {:?}", r.warnings);
        // The null direction is mostly the two amplitudes, but the centres
        // and widths carry shares above √ε in it too: every parameter lies
        // in the null space, so none has a standard error.
        assert_eq!(
            named[0],
            vec![
                "a.amplitude",
                "a.center",
                "a.sigma",
                "b.amplitude",
                "b.center",
                "b.sigma"
            ],
            "{solver}"
        );
        names_exactly_the_missing(&r);
        assert!(ill_conditioned(&r).is_empty(), "{solver}: {:?}", r.warnings);
    }
}

/// x of an XAS-like scan around the Fe K edge.
fn xas_axis() -> Vec<f64> {
    grid(501, 7080.0, 7180.0)
}

/// The two pre-edge Gaussians of the XAS-like probes, then `extra`.
fn two_gaussians_and(scale: f64, extra: Vec<ModelNodeSpec>) -> Vec<ModelNodeSpec> {
    let mut nodes = vec![
        node(
            "g1",
            ModelTypeStr::Gaussian,
            &[("amplitude", scale), ("center", 7112.0), ("sigma", 0.6)],
        ),
        node(
            "g2",
            ModelTypeStr::Gaussian,
            &[
                ("amplitude", 0.5 * scale),
                ("center", 7114.5),
                ("sigma", 0.8),
            ],
        ),
    ];
    nodes.extend(extra);
    nodes
}

/// A line `slope·x + intercept`, scaled.
fn line(scale: f64) -> ModelNodeSpec {
    node(
        "bg",
        ModelTypeStr::Linear,
        &[("slope", 0.001 * scale), ("intercept", -6.9 * scale)],
    )
}

/// The start of a probe: values 3 % high, centres 0.3 eV off, fixed
/// parameters kept.
fn perturbed(truth: &FitGraphSpec) -> FitGraphSpec {
    let mut g = truth.clone();
    for n in &mut g.nodes {
        for (k, p) in &mut n.parameters {
            if !p.vary {
                continue;
            }
            p.value = match k.as_str() {
                "center" => p.value + 0.3,
                _ if p.value == 0.0 => 0.01,
                _ => p.value * 1.03,
            };
        }
    }
    g
}

/// The raw monomial background `a0 + a1·x + … + a_d·x^d` (the rational
/// cubic with its denominator fixed to 1 and the terms above `d` held at
/// 0) equal to `1 + 0.002·u + 1e-5·u² + 1e-7·u³` truncated at degree `d`,
/// `u = x − xc`; on the centred axis (`centred`) the coefficients of `u`.
fn monomials(d: usize, xc: f64, centred: bool) -> ModelNodeSpec {
    let b = [1.0, 0.002, 1e-5, 1e-7];
    let b: Vec<f64> = (0..4).map(|k| if k <= d { b[k] } else { 0.0 }).collect();
    let a = if centred {
        b.clone()
    } else {
        vec![
            b[0] - b[1] * xc + b[2] * xc.powi(2) - b[3] * xc.powi(3),
            b[1] - 2.0 * b[2] * xc + 3.0 * b[3] * xc.powi(2),
            b[2] - 3.0 * b[3] * xc,
            b[3],
        ]
    };
    let mut rc = node(
        "rc",
        ModelTypeStr::RationalCubic,
        &[("a0", a[0]), ("a1", a[1]), ("a2", a[2]), ("a3", a[3])],
    );
    for k in d + 1..4 {
        rc.parameters.insert(format!("a{k}"), held(0.0));
    }
    for k in ["b1", "b2", "b3"] {
        rc.parameters.insert(k.to_string(), held(0.0));
    }
    rc
}

/// The same data with x shifted by `-xc`, and the same graph with the
/// Gaussian centres shifted and the background re-expressed in `x − xc`.
fn centred(
    g: &FitGraphSpec,
    d: &MeasurementSpec,
    xc: f64,
    degree: usize,
) -> (FitGraphSpec, MeasurementSpec) {
    let mut gc = g.clone();
    for n in &mut gc.nodes {
        if n.id == "rc" {
            *n = monomials(degree, xc, true);
        } else if let Some(p) = n.parameters.get_mut("center") {
            p.value -= xc;
        }
    }
    let mut dc = d.clone();
    for row in &mut dc.x {
        for v in row.iter_mut() {
            *v -= xc;
        }
    }
    (gc, dc)
}

/// Fits `truth` on `x` from the perturbed start on the raw axis and on the
/// axis centred at `xc` (equilibrated condition number about 5): every
/// free parameter keeps its standard error with no warning on both, and
/// the Gaussians' standard errors, which do not depend on the basis of the
/// background, agree to `tol` (to 100·`tol` on IRLS, whose weights follow
/// the slightly different end points of the two fits).
fn raw_and_centred_agree(truth: &FitGraphSpec, x: Vec<f64>, xc: f64, degree: usize, tol: f64) {
    let d = dataset(truth, x, 101, 0.02 * 12f64.sqrt(), true);
    let start = perturbed(truth);
    let (start_c, d_c) = centred(&start, &d, xc, degree);
    for solver in ["lm", "trf", "irls:bisquare"] {
        let r = fit(&start, vec![d.clone()], &options(solver))
            .unwrap_or_else(|e| panic!("{solver}: {e}"));
        let c = fit(&start_c, vec![d_c.clone()], &options(solver))
            .unwrap_or_else(|e| panic!("{solver} centred: {e}"));
        for res in [&r, &c] {
            assert!(
                missing_stderr(res).is_empty(),
                "{solver}: {:?}",
                res.warnings
            );
            assert!(
                unidentified(res).is_empty() && ill_conditioned(res).is_empty(),
                "{solver}: {:?}",
                res.warnings
            );
        }
        for k in r.parameters.keys().filter(|k| k.starts_with('g')) {
            let (a, b) = (
                r.parameters[k].stderr.expect("raw stderr"),
                c.parameters[k].stderr.expect("centred stderr"),
            );
            let tol = if solver.starts_with("irls") {
                100.0 * tol
            } else {
                tol
            };
            assert!((a / b - 1.0).abs() <= tol, "{solver} {k}: {a:e} vs {b:e}");
        }
    }
}

/// A cubic background as raw monomials under two Gaussians on x ≈ 7100 eV:
/// the four monomial columns are nearly collinear (equilibrated condition
/// number 1.8e8, verified against mpmath), but the SVD resolves the
/// smallest singular value to about eight digits and the data determine
/// every parameter. The Gaussians' standard errors equal those of the same
/// fit on the centred axis (and the exact covariance from mpmath, to about
/// 1e-9), and nothing is named.
#[test]
fn a_raw_cubic_on_an_offset_axis_keeps_its_stderrs() {
    let truth = graph(two_gaussians_and(1.0, vec![monomials(3, 7130.0, false)]));
    raw_and_centred_agree(&truth, xas_axis(), 7130.0, 3, 1e-6);
}

/// A raw quadratic on a 10 eV window at 7130 eV (equilibrated condition
/// number 8.4e7): every standard error is kept and the Gaussians' equal
/// those of the centred fit.
#[test]
fn a_raw_quadratic_on_a_narrow_window_keeps_its_stderrs() {
    let xc = 7130.0;
    let mut nodes = two_gaussians_and(1.0, vec![monomials(2, xc, false)]);
    for (n, c) in nodes.iter_mut().zip([xc - 1.25, xc + 1.25]) {
        if let Some(p) = n.parameters.get_mut("center") {
            p.value = c;
        }
    }
    raw_and_centred_agree(&graph(nodes), grid(51, xc - 5.0, xc + 5.0), xc, 2, 1e-6);
}

/// Two Gaussians on a line on the XAS axis, data, noise and start scaled
/// by `scale`, no σ.
fn scaled_xas(scale: f64) -> (FitGraphSpec, Vec<MeasurementSpec>) {
    let truth = graph(two_gaussians_and(scale, vec![line(scale)]));
    let d = vec![dataset(
        &truth,
        xas_axis(),
        101,
        0.02 * 12f64.sqrt() * scale,
        false,
    )];
    (perturbed(&truth), d)
}

/// The same fit with data scaled by 1e154 or 1e-155 and no σ: `JᵀJ` and
/// χ² overflow or underflow there, but the data determine every parameter
/// (equilibrated condition number about 3e5). Started at the scaled
/// solution of the unscaled fit, the scaled fit stays there, reports every
/// standard error, raises no warning, and each standard error is the
/// unscaled one times the scale.
#[test]
fn data_near_the_limits_of_double_precision_keep_their_stderrs() {
    let unit = |k: &str, scale: f64| {
        if k.ends_with(".center") || k.ends_with(".sigma") {
            1.0
        } else {
            scale
        }
    };
    for solver in ["lm", "trf", "varpro"] {
        let (g1, d1) = scaled_xas(1.0);
        let base = fit(&g1, d1, &options(solver)).unwrap_or_else(|e| panic!("{solver}: {e}"));
        assert!(base.success, "{solver}: unscaled fit");
        for scale in [1e154, 1e-155] {
            let (mut g, d) = scaled_xas(scale);
            for n in &mut g.nodes {
                for (k, p) in &mut n.parameters {
                    let key = format!("{}.{k}", n.id);
                    p.value = base.parameters[&key].value * unit(&key, scale);
                }
            }
            let r = fit(&g, d, &options(solver)).unwrap_or_else(|e| panic!("{solver}: {e}"));
            assert!(
                missing_stderr(&r).is_empty(),
                "{solver} {scale:e}: {:?}",
                missing_stderr(&r)
            );
            assert!(
                unidentified(&r).is_empty() && ill_conditioned(&r).is_empty(),
                "{solver} {scale:e}: {:?}",
                r.warnings
            );
            for (k, p) in &r.parameters {
                let b = &base.parameters[k];
                let u = unit(k, scale);
                assert!(
                    (p.value / u - b.value).abs() <= 1e-6 * b.value.abs(),
                    "{solver} {scale:e} {k}: moved"
                );
                let (se, se0) = (p.stderr.expect("se") / u, b.stderr.expect("se0"));
                assert!(
                    (se - se0).abs() <= 1e-6 * se0,
                    "{solver} {scale:e} {k}: {se:e} vs {se0:e}"
                );
            }
        }
    }
}

/// A healthy Gaussian plus a Gaussian whose centre is fixed 22 units beyond
/// the last data point (its tail is about 5e-165 there): the data do not
/// determine the second peak. The joint solvers do not leave the start, which is
/// no minimum, so no parameter has a standard error; the two of the second peak
/// are named `parameter_unidentified`, nothing of the healthy peak is. On
/// VarPro the projection sets the far amplitude to zero (a zero column for
/// its width); both are named, nothing of the healthy peak is.
#[test]
fn a_peak_outside_the_data_is_unidentified_and_the_live_peak_keeps_its_stderrs() {
    let x = grid(634, -8.0, 9.0);
    let truth = graph(vec![node(
        "a",
        ModelTypeStr::Gaussian,
        &[("amplitude", 1.5), ("center", 0.2), ("sigma", 1.3)],
    )]);
    let mut far = node(
        "b",
        ModelTypeStr::Gaussian,
        &[("amplitude", 0.8), ("sigma", 0.8)],
    );
    far.parameters.insert("center".into(), held(9.0 + 22.0));
    let start = graph(vec![
        node(
            "a",
            ModelTypeStr::Gaussian,
            &[("amplitude", 1.4), ("center", 0.25), ("sigma", 1.25)],
        ),
        far,
    ]);
    for sigma in [false, true] {
        let d = vec![dataset(&truth, x.clone(), 7, 0.01 * 12f64.sqrt(), sigma)];
        for solver in ["lm", "trf"] {
            let r = fit(&start, d.clone(), &options(solver))
                .unwrap_or_else(|e| panic!("{solver}: {e}"));
            assert!(!r.success && !ends_at_a_stationary_point(&r), "{solver}");
            assert_eq!(missing_stderr(&r).len(), 5, "{solver} {sigma}");
            assert_eq!(
                unidentified(&r),
                vec![vec!["b.amplitude", "b.sigma"]],
                "{solver} {sigma}: {:?}",
                r.warnings
            );
            assert!(ill_conditioned(&r).is_empty(), "{solver}: {:?}", r.warnings);
        }
        // VarPro sets the far amplitude to 0, so the far width is a zero
        // column (named, no standard error) and the far amplitude has a
        // huge one (named by its size); the live peak keeps its own.
        let r = fit(&start, d, &options("varpro")).expect("varpro");
        assert_eq!(
            unidentified(&r),
            vec![vec!["b.amplitude", "b.sigma"]],
            "varpro {sigma}: {:?}",
            r.warnings
        );
        for k in ["a.amplitude", "a.center", "a.sigma"] {
            let se = r.parameters[k].stderr;
            assert!(se.is_some_and(|v| v < 0.05), "varpro {sigma} {k}: {se:?}");
        }
        names_exactly_the_missing(&r);
        assert!(ill_conditioned(&r).is_empty(), "varpro: {:?}", r.warnings);
    }
}

/// A power law with offset started where it is not defined on part of the
/// data: the solver stops with `numerical_error`. Whatever the Jacobian at
/// that point, the warning is `covariance_ill_conditioned` only, and it
/// names every free parameter: the end point is not a fit.
#[test]
fn a_numerical_error_stop_is_ill_conditioned_only() {
    let x = grid(121, -1.0, 5.0);
    let y: Vec<f64> = x
        .iter()
        .map(|&v| {
            let pl = if v + 0.12 <= 0.0 {
                0.0
            } else {
                2.0 * (v + 0.1).abs().powf(-1.0 / 1.5)
            };
            pl + 0.3 * (-(v - 3.0).powi(2) / (2.0 * 0.4 * 0.4)).exp() + 5.0
        })
        .collect();
    let d = vec![MeasurementSpec {
        schema_version: None,
        sigma: None,
        x: vec![x],
        y,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }];
    let g = graph(vec![
        node(
            "p",
            ModelTypeStr::PowerLawOffset,
            &[("amplitude", 1.8), ("offset", 0.12), ("shape", 1.4)],
        ),
        node(
            "g",
            ModelTypeStr::Gaussian,
            &[("amplitude", 0.2), ("center", 3.0), ("sigma", 0.5)],
        ),
    ]);
    for solver in ["lm", "trf"] {
        let r = fit(&g, d.clone(), &options(solver)).unwrap_or_else(|e| panic!("{solver}: {e}"));
        assert_eq!(
            r.termination,
            Some(spectrafit_types::TerminationKind::NumericalError),
            "{solver}: case changed"
        );
        assert!(unidentified(&r).is_empty(), "{solver}: {:?}", r.warnings);
        assert_eq!(
            ill_conditioned(&r),
            vec![vec![
                "g.amplitude",
                "g.center",
                "g.sigma",
                "p.amplitude",
                "p.offset",
                "p.shape"
            ]],
            "{solver}: {:?}",
            r.warnings
        );
    }
}

/// Well-determined XAS-like fits whose equilibrated Gram matrix is far from
/// singular but not small (condition numbers about 3e5 to 7e6: two
/// overlapping Gaussians, an edge step and a line on x ≈ 7100 eV; eight
/// Gaussians two widths apart on a line): no identifiability warning of
/// either kind, on the local solvers.
#[test]
fn well_conditioned_xas_fits_do_not_warn() {
    let edge = node(
        "e",
        ModelTypeStr::ErfcStep,
        &[("amplitude", 1.0), ("center", 7120.0), ("sigma", 1.5)],
    );
    let mut eight: Vec<ModelNodeSpec> = (0..8)
        .map(|i| {
            node(
                &format!("p{i}"),
                ModelTypeStr::Gaussian,
                &[
                    ("amplitude", 1.0 - 0.05 * f64::from(i)),
                    ("center", 7100.0 + 2.0 * f64::from(i)),
                    ("sigma", 0.9),
                ],
            )
        })
        .collect();
    eight.extend([line(1.0)]);
    let cases = [
        ("edge", two_gaussians_and(1.0, vec![edge, line(1.0)])),
        ("plain", two_gaussians_and(1.0, vec![line(1.0)])),
        ("eight", eight),
    ];
    for (name, nodes) in cases {
        let truth = graph(nodes);
        let start = perturbed(&truth);
        for sigma in [true, false] {
            let d = vec![dataset(&truth, xas_axis(), 101, 0.02 * 12f64.sqrt(), sigma)];
            for solver in ["lm", "trf", "auto"] {
                let r = fit(&start, d.clone(), &options(solver))
                    .unwrap_or_else(|e| panic!("{name} {solver}: {e}"));
                assert!(r.success, "{name} {solver} sigma={sigma}: {}", r.message);
                assert!(missing_stderr(&r).is_empty(), "{name} {solver}");
                assert!(
                    unidentified(&r).is_empty() && ill_conditioned(&r).is_empty(),
                    "{name} {solver} sigma={sigma}: {:?}",
                    r.warnings
                );
            }
        }
    }
}

// ── finite-difference Jacobians next to an exact twin pair ──

/// An exact twin pair of `kind` (every shape parameter fixed and equal, the
/// amplitudes 1.0 and 0.37 free) plus an independent Gaussian `c` that
/// starts at the truth, on `x`, with σ. In exact arithmetic the null
/// direction is (1, −1) on the twin amplitudes and `c` has no share in it.
fn twin_and_peak(
    kind: ModelTypeStr,
    shape: &[(&str, f64)],
    x: Vec<f64>,
    c: (f64, f64),
) -> (FitGraphSpec, Vec<MeasurementSpec>) {
    let twin = |id: &str, amplitude: f64| {
        let mut n = node(id, kind.clone(), &[("amplitude", amplitude)]);
        for &(k, v) in shape {
            n.parameters.insert(k.to_string(), held(v));
        }
        n
    };
    let peak = node(
        "c",
        ModelTypeStr::Gaussian,
        &[("amplitude", 0.7), ("center", c.0), ("sigma", c.1)],
    );
    let g = graph(vec![twin("a", 1.0), twin("b", 0.37), peak]);
    let d = vec![dataset(&g, x, 3, 0.01 * 12f64.sqrt(), true)];
    (g, d)
}

/// Only the twin amplitudes are named, so `c` has no share in the null space, and
/// `c` keeps its three standard errors, on lm and trf with the given options. A fit
/// whose forced finite-difference Jacobian splits the twins is judged not
/// stationary and has no standard errors; the names still hold there.
fn the_peak_is_kept(g: &FitGraphSpec, d: &[MeasurementSpec], opts: &FitOptionsSpec, label: &str) {
    for solver in ["lm", "trf"] {
        let o = FitOptionsSpec {
            solver: solver.to_string(),
            ..opts.clone()
        };
        let r = fit(g, d.to_vec(), &o).unwrap_or_else(|e| panic!("{label} {solver}: {e}"));
        let stationary = ends_at_a_stationary_point(&r);
        assert!(
            stationary || o.jacobian == spectrafit_types::JacobianMode::FiniteDifference,
            "{label} {solver}"
        );
        for k in ["c.amplitude", "c.center", "c.sigma"] {
            assert_eq!(
                r.parameters[k].stderr.is_some(),
                stationary,
                "{label} {solver}: {k}; {:?}",
                r.warnings
            );
        }
        assert_eq!(
            unidentified(&r),
            vec![vec!["a.amplitude", "b.amplitude"]],
            "{label} {solver}"
        );
        if stationary {
            names_exactly_the_missing(&r);
        }
    }
}

/// The solver's finite-difference Jacobian (forced, or because of a tie)
/// carries an error of about √ε that rotates the null space: the cut for
/// it must be √ε, or the decoupled peak would be withheld (shares of 3e-10
/// to 2e-9). Fails if the forced or tied path is labelled analytic.
#[test]
fn a_finite_difference_jacobian_keeps_a_decoupled_peak() {
    for sep in [3.0, 1.5, 0.8] {
        let (g, d) = twin_and_peak(
            ModelTypeStr::Gaussian,
            &[("center", 0.0), ("sigma", 1.0)],
            grid(401, -10.0, 10.0),
            (sep, 0.9),
        );
        let forced = FitOptionsSpec {
            jacobian: spectrafit_types::JacobianMode::FiniteDifference,
            ..options("lm")
        };
        the_peak_is_kept(&g, &d, &forced, &format!("forced sep={sep}"));
        // A tie (the twin's width follows c's) takes the same path.
        let mut tied = g.clone();
        if let Some(p) = tied.nodes[1].parameters.get_mut("sigma") {
            p.expr = Some("a.sigma".into());
        }
        the_peak_is_kept(&tied, &d, &options("lm"), &format!("tied sep={sep}"));
    }
}

/// A kernel, its fixed shape parameters and the x range of its data.
type KernelCase = (&'static str, &'static [(&'static str, f64)], (f64, f64));

/// An exact twin of a kernel with awkward derivatives, next to a Gaussian: the Gaussian
/// keeps its standard errors on every one of them.
#[test]
fn an_exact_twin_of_any_kernel_keeps_a_decoupled_peak() {
    let kind = |name: &str| {
        ModelTypeStr::ALL
            .iter()
            .find(|m| m.as_str() == name)
            .cloned()
            .unwrap_or_else(|| panic!("{name}"))
    };
    let cases: [KernelCase; 11] = [
        (
            "asym_ir",
            &[("center", 1.0), ("sigma", 0.8), ("k", 1.0)],
            (-2.0, 4.0),
        ),
        (
            "breit_wigner",
            &[("center", 1.5), ("sigma", 1.0), ("q", 1.7)],
            (-4.0, 6.0),
        ),
        (
            "harmonic_ir",
            &[("center", 1.5), ("sigma", 0.5)],
            (0.2, 3.0),
        ),
        ("kww", &[("tau", 1.0), ("beta", 0.7)], (0.05, 4.0)),
        ("log_normal", &[("center", 1.0), ("sigma", 0.5)], (0.1, 4.0)),
        (
            "moffat",
            &[("center", 0.0), ("sigma", 0.5), ("beta", 2.5)],
            (-3.0, 3.0),
        ),
        (
            "pearson7",
            &[("center", 0.1), ("sigma", 0.8), ("m", 2.5)],
            (-3.0, 3.0),
        ),
        (
            "split_gaussian",
            &[("center", 0.3), ("sigma_l", 0.6), ("sigma_r", 1.0)],
            (-3.0, 4.0),
        ),
        (
            "split_pearson7",
            &[
                ("center", 0.3),
                ("sigma_l", 0.6),
                ("sigma_r", 1.0),
                ("m_l", 2.0),
                ("m_r", 3.0),
            ],
            (-3.0, 4.0),
        ),
        (
            "students_t",
            &[("center", 0.0), ("sigma", 0.5), ("nu", 3.0)],
            (-3.0, 3.0),
        ),
        ("tauc", &[("e_gap", 1.0), ("exponent", 0.5)], (0.5, 3.5)),
    ];
    for (name, shape, (lo, hi)) in cases {
        let c = (lo + 0.8 * (hi - lo), (hi - lo) / 30.0);
        let (g, d) = twin_and_peak(kind(name), shape, grid(401, lo, hi), c);
        the_peak_is_kept(&g, &d, &options("lm"), name);
    }
}
