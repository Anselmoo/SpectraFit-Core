//! `solver = "varpro"` and `solver = "auto"` against `solver = "lm"` on graphs
//! whose linear unknowns are not only peak amplitudes: `constant` and `linear`
//! background nodes, fixed backgrounds, fixed amplitudes and graphs with no
//! free nonlinear parameter at all.
//!
//! Variable projection (Golub and Pereyra 1973; Kaufman 1975) eliminates every
//! parameter the model is linear in, so its minimum is the joint least-squares
//! minimum that `lm` finds over all parameters. Each case therefore asserts,
//! against the `lm` result on the same graph and data:
//!
//! * every parameter value to relative 1e-6,
//! * χ² to relative 1e-8,
//! * the free-parameter count inside AIC and BIC, read as `BIC − AIC =
//!   k·(ln n − 2)`; this difference does not depend on the deviance term, which
//!   noise-free cases determine to rounding only,
//! * equal `dof` and an equal number of free parameters,
//! * fixed parameters reported at exactly their input value,
//! * a stationarity record whose verdict is stationary and whose
//!   zero-residual flag equals lm's, and `success`.
//!
//! The starts are ones from which `lm` itself converges, so `lm` is a valid
//! reference; the zero starts are included because a background whose basis
//! column depended on the start value used to vanish there.

use std::collections::BTreeMap;

use spectrafit_solver::fit;
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    NoiseModelKind, ParameterSpec,
};

const PARAM_REL: f64 = 1e-6;
const CHI2_REL: f64 = 1e-8;

/// A parameter at `value`, free or fixed, without bounds.
fn p(value: f64, vary: bool) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary,
        expr: None,
        scale: None,
    }
}

/// A node `id` of `model_type` with `(name, value, vary)` parameters.
fn node(id: &str, model_type: ModelTypeStr, params: &[(&str, f64, bool)]) -> ModelNodeSpec {
    let parameters: BTreeMap<String, ParameterSpec> = params
        .iter()
        .map(|(name, value, vary)| ((*name).to_string(), p(*value, *vary)))
        .collect();
    ModelNodeSpec {
        shared: Default::default(),
        id: id.into(),
        model_type,
        parameters: parameters.into_iter().collect(),
        dataset_index: None,
        table: None,
    }
}

/// A graph of `nodes` without tied parameters.
fn graph(nodes: Vec<ModelNodeSpec>) -> FitGraphSpec {
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes,
        expr_edges: vec![],
    }
}

/// A Gaussian `g` (amplitude 3, centre 0, σ 1.5 as start) with every
/// parameter free.
fn gaussian_start() -> ModelNodeSpec {
    node(
        "g",
        ModelTypeStr::Gaussian,
        &[
            ("amplitude", 3.0, true),
            ("center", 0.0, true),
            ("sigma", 1.5, true),
        ],
    )
}

/// A free `linear` background `b` starting at `(slope, intercept)`.
fn linear_bg(slope: f64, intercept: f64) -> ModelNodeSpec {
    node(
        "b",
        ModelTypeStr::Linear,
        &[("slope", slope, true), ("intercept", intercept, true)],
    )
}

/// A free `constant` background `b` starting at `c`.
fn constant_bg(c: f64) -> ModelNodeSpec {
    node("b", ModelTypeStr::Constant, &[("c", c, true)])
}

/// Deterministic pseudo-noise of amplitude `scale` at point `i`.
fn noise(i: usize, scale: f64) -> f64 {
    scale * ((i as f64 * 12.9898).sin() * 43758.5453).fract()
}

/// `n` points on `[lo, hi]` of a Gaussian (height 5/√(2π) ≈ 1.995 at 0.5,
/// σ 1) plus `background(x)` plus pseudo-noise of scale 0.01.
fn dataset(n: usize, lo: f64, hi: f64, background: impl Fn(f64) -> f64) -> MeasurementSpec {
    dataset_of(n, lo, hi, |x| {
        5.0 * (-(x - 0.5_f64).powi(2) / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt()
            + background(x)
    })
}

/// `n` points on `[lo, hi]` of `curve(x)` plus pseudo-noise of scale 0.01.
fn dataset_of(n: usize, lo: f64, hi: f64, curve: impl Fn(f64) -> f64) -> MeasurementSpec {
    let x: Vec<f64> = (0..n)
        .map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64)
        .collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| curve(xi) + noise(i, 0.01))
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

/// The 201-point dataset on `[-10, 10]` with background `0.3·x + 1`.
fn linear_data() -> MeasurementSpec {
    dataset(201, -10.0, 10.0, |x| 0.3 * x + 1.0)
}

/// The 201-point dataset on `[-10, 10]` with background `1`.
fn constant_data() -> MeasurementSpec {
    dataset(201, -10.0, 10.0, |_| 1.0)
}

/// Fit options for `solver` with the defaults otherwise.
fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.to_string(),
        ..Default::default()
    }
}

/// Run `solver` on `g` and `datasets`, panicking with the case label on error.
fn run(label: &str, solver: &str, g: &FitGraphSpec, datasets: &[MeasurementSpec]) -> FitResultSpec {
    fit(g, datasets.to_vec(), &options(solver))
        .unwrap_or_else(|e| panic!("{label}: solver {solver} failed: {e}"))
}

/// Relative difference `|a − b| / max(|b|, tiny)`.
fn rel(a: f64, b: f64) -> f64 {
    (a - b).abs() / b.abs().max(f64::MIN_POSITIVE)
}

/// Number of parameters reported as free.
fn n_free(r: &FitResultSpec) -> usize {
    r.parameters.values().filter(|v| v.vary).count()
}

/// The minimised objective `Σ (r/σ)²` over the used (unmasked) points of
/// `datasets`, from the result's residuals. Where no σ is given it is the noise
/// scale `reference` estimated for the dataset, or 1 when it estimated none.
fn objective(r: &FitResultSpec, datasets: &[MeasurementSpec], reference: &FitResultSpec) -> f64 {
    let mut residuals = r.residuals.iter();
    let mut total = 0.0;
    for (d, ds) in datasets.iter().enumerate() {
        let slices = reference.dataset_slices.as_ref();
        let scale = slices.and_then(|s| s[d].noise_scale).unwrap_or(1.0);
        for i in 0..ds.y.len() {
            let res = residuals.next().expect("one residual per point");
            let masked = ds.mask.as_ref().is_some_and(|m| m[i]);
            let s = ds.sigma.as_ref().map_or(scale, |s| s[i]);
            if !masked {
                total += (res / s).powi(2);
            }
        }
    }
    total
}

/// Assert that `got` (from `solver`) equals the `lm` reference `want` on
/// every point listed in the module docs, and that the fixed parameters of
/// `g` are reported at their input values.
///
/// χ² is the minimised objective `Σ (r/σ)²`. It is the reported `chi2` unless
/// only some datasets carry σ; the reported `chi2` then leaves out the others. It
/// is not stationary at the minimum over all of them, so two converged solvers agree on it only
/// to their parameter agreement and it is not compared. The objective is, with the noise scales
/// of the reference for both.
fn assert_matches(
    label: &str,
    solver: &str,
    g: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    got: &FitResultSpec,
    want: &FitResultSpec,
) {
    let tag = format!("{label} [{solver} vs lm]");
    assert!(got.success, "{tag}: success is false ({})", got.message);
    assert!(want.success, "{tag}: the lm reference did not succeed");
    let (obj_got, obj_want) = (
        objective(got, datasets, want),
        objective(want, datasets, want),
    );
    assert!(
        rel(obj_got, obj_want) <= CHI2_REL,
        "{tag}: objective {obj_got:e} vs {obj_want:e}"
    );
    if got.noise_model != Some(NoiseModelKind::PartialSigmaScaled) {
        assert!(
            rel(got.chi2, want.chi2) <= CHI2_REL,
            "{tag}: chi2 {:e} vs {:e}",
            got.chi2,
            want.chi2
        );
    }
    let penalty = |r: &FitResultSpec| r.bic - r.aic;
    assert!(
        (penalty(got) - penalty(want)).abs() <= 1e-9 * penalty(want).abs().max(1.0),
        "{tag}: BIC - AIC {} vs {}",
        penalty(got),
        penalty(want)
    );
    assert_eq!(got.dof, want.dof, "{tag}: dof");
    assert_eq!(
        n_free(got),
        n_free(want),
        "{tag}: number of free parameters"
    );
    assert_eq!(
        got.parameters.keys().collect::<Vec<_>>(),
        want.parameters.keys().collect::<Vec<_>>(),
        "{tag}: parameter keys"
    );
    for (key, w) in &want.parameters {
        let v = got.parameters[key].value;
        assert!(
            rel(v, w.value) <= PARAM_REL,
            "{tag}: {key} = {v} vs {}",
            w.value
        );
        assert_eq!(got.parameters[key].vary, w.vary, "{tag}: {key}.vary");
    }
    for n in &g.nodes {
        for (name, spec) in &n.parameters {
            if !spec.vary {
                let key = format!("{}.{}", n.id, name);
                assert_eq!(
                    got.parameters[&key].value.to_bits(),
                    spec.value.to_bits(),
                    "{tag}: fixed {key} changed"
                );
            }
        }
    }
    if n_free(want) > 0 {
        let st = got
            .stationarity
            .as_ref()
            .unwrap_or_else(|| panic!("{tag}: no stationarity record"));
        assert!(st.stationary, "{tag}: not stationary: {st:?}");
        let lm_st = want.stationarity.as_ref().expect("lm record");
        assert_eq!(
            st.zero_residual, lm_st.zero_residual,
            "{tag}: zero_residual"
        );
    }
}

/// Fit `g` on `datasets` with `varpro` and `auto` and compare each with `lm`.
fn check_against_lm(label: &str, g: &FitGraphSpec, datasets: &[MeasurementSpec]) {
    let want = run(label, "lm", g, datasets);
    for solver in ["varpro", "auto"] {
        let got = run(label, solver, g, datasets);
        assert_matches(label, solver, g, datasets, &got, &want);
    }
}

/// The reproduction case: a linear background started at (0.01, 0.2) used
/// to come back scaled by a start-dependent factor, with χ² ≈ 9.7e13 against
/// lm's 6.94e-3 and one free parameter too many.
#[test]
fn linear_background_start_001_02_regression() {
    let g = graph(vec![gaussian_start(), linear_bg(0.01, 0.2)]);
    let ds = [linear_data()];
    let lm = run("regression", "lm", &g, &ds);
    let vp = run("regression", "varpro", &g, &ds);
    assert!(
        (lm.chi2 - 6.940_635_155_154e-3).abs() < 1e-12,
        "lm reference chi2 moved: {:e}",
        lm.chi2
    );
    assert_eq!(vp.dof, 196);
    assert_matches("regression", "varpro", &g, &ds, &vp, &lm);
}

/// Gaussian plus a free linear background from several starts, zero included.
#[test]
fn gaussian_plus_linear_background_from_several_starts() {
    for (s, i) in [
        (0.0, 0.0),
        (0.02, 0.2),
        (0.01, 0.4),
        (0.3, 1.0),
        (-1.0, 5.0),
    ] {
        let g = graph(vec![gaussian_start(), linear_bg(s, i)]);
        check_against_lm(&format!("linear start ({s}, {i})"), &g, &[linear_data()]);
    }
}

/// Gaussian plus a free constant background from several starts, zero included.
#[test]
fn gaussian_plus_constant_background_from_several_starts() {
    for c in [0.0, 0.5, 2.0, -3.0] {
        let g = graph(vec![gaussian_start(), constant_bg(c)]);
        check_against_lm(&format!("constant start {c}"), &g, &[constant_data()]);
    }
}

/// A pseudo-Voigt peak plus a linear background, and two Gaussians plus two
/// invariant nodes: a free constant and a linear node whose intercept is
/// fixed at 0 (a free intercept would be collinear with the constant).
#[test]
fn pseudo_voigt_and_two_background_nodes() {
    let pv = node(
        "p",
        ModelTypeStr::PseudoVoigt,
        &[
            ("amplitude", 1.5, true),
            ("center", 0.2, true),
            ("sigma", 1.3, true),
            ("fraction", 0.4, true),
        ],
    );
    let g = graph(vec![pv, linear_bg(0.0, 0.0)]);
    let pv_data = dataset_of(201, -10.0, 10.0, |x| {
        let u = (x - 0.5_f64).powi(2);
        2.0 * (0.3 / (1.0 + u) + 0.7 * (-u / 2.0).exp()) + 0.3 * x + 1.0
    });
    check_against_lm("pseudo_voigt + linear", &g, &[pv_data]);

    let data = dataset(301, -10.0, 10.0, |x| {
        1.5 * (-(x - 4.0_f64).powi(2) / 0.5).exp() + 0.3 * x + 1.0
    });
    let second = node(
        "h",
        ModelTypeStr::Gaussian,
        &[
            ("amplitude", 1.0, true),
            ("center", 3.8, true),
            ("sigma", 0.6, true),
        ],
    );
    let g = graph(vec![
        gaussian_start(),
        second,
        constant_bg(0.0),
        node(
            "l",
            ModelTypeStr::Linear,
            &[("slope", 0.0, true), ("intercept", 0.0, false)],
        ),
    ]);
    check_against_lm("two peaks, constant + slope", &g, &[data]);
}

/// A fixed linear background is an offset, not a solved coefficient: it is
/// reported unchanged and the peak is fitted on top of it.
#[test]
fn fixed_linear_background_is_reported_unchanged() {
    let bg = node(
        "b",
        ModelTypeStr::Linear,
        &[("slope", 0.29, false), ("intercept", 1.02, false)],
    );
    let g = graph(vec![gaussian_start(), bg]);
    check_against_lm("fixed linear bg", &g, &[linear_data()]);
}

/// One fixed and one free parameter on the same background node.
#[test]
fn partly_fixed_linear_background() {
    let bg = node(
        "b",
        ModelTypeStr::Linear,
        &[("slope", 0.3, false), ("intercept", 0.0, true)],
    );
    let g = graph(vec![gaussian_start(), bg]);
    check_against_lm("fixed slope, free intercept", &g, &[linear_data()]);
}

/// A fixed amplitude on a peak whose shape is fixed too is an offset: the
/// remaining unknowns are the background's, so there is no nonlinear
/// parameter left.
#[test]
fn fixed_amplitude_and_shape_with_free_background() {
    let peak = node(
        "g",
        ModelTypeStr::Gaussian,
        &[
            ("amplitude", 1.99, false),
            ("center", 0.5, false),
            ("sigma", 1.0, false),
        ],
    );
    let g = graph(vec![peak, linear_bg(0.0, 0.0)]);
    check_against_lm("fixed peak + free linear", &g, &[linear_data()]);
}

/// No free nonlinear parameter (centre and σ fixed): the fit is one linear
/// least-squares solve. It used to fail with the whole data vector in the
/// error text.
#[test]
fn empty_nonlinear_set_is_a_linear_solve() {
    let peak = node(
        "g",
        ModelTypeStr::Gaussian,
        &[
            ("amplitude", 3.0, true),
            ("center", 0.5, false),
            ("sigma", 1.0, false),
        ],
    );
    check_against_lm(
        "amplitude only",
        &graph(vec![peak]),
        &[dataset(201, -10.0, 10.0, |_| 0.0)],
    );
    check_against_lm(
        "background only",
        &graph(vec![linear_bg(0.0, 0.0)]),
        &[dataset(201, -10.0, 10.0, |x| 0.3 * x + 1.0)],
    );
}

/// The linear-only solve with non-uniform σ, and over two datasets of
/// unequal length (one with σ, one without) sharing the peak and the
/// background.
#[test]
fn empty_nonlinear_set_weighted_and_multi_dataset() {
    let fixed_shape_peak = || {
        node(
            "g",
            ModelTypeStr::Gaussian,
            &[
                ("amplitude", 3.0, true),
                ("center", 0.5, false),
                ("sigma", 1.0, false),
            ],
        )
    };
    let g = graph(vec![fixed_shape_peak(), linear_bg(0.0, 0.0)]);
    let mut weighted = linear_data();
    weighted.sigma = Some((0..201).map(|i| 0.01 + 0.002 * i as f64).collect());
    check_against_lm("empty alpha, sigma", &g, &[weighted]);

    let mut b = dataset(137, -6.0, 9.0, |x| 0.3 * x + 1.0);
    b.sigma = Some((0..137).map(|i| 0.03 - 0.0001 * i as f64).collect());
    check_against_lm("empty alpha, two datasets", &g, &[linear_data(), b]);
}

/// A rank-deficient linear-only problem (a free constant and a free linear
/// intercept are the same column): the direct solve gives the minimum-norm
/// split, equal halves of the total offset, and the χ² of lm.
#[test]
fn empty_nonlinear_set_with_collinear_columns_takes_the_minimum_norm_split() {
    let peak = node(
        "g",
        ModelTypeStr::Gaussian,
        &[
            ("amplitude", 1.995, false),
            ("center", 0.5, false),
            ("sigma", 1.0, false),
        ],
    );
    let g = graph(vec![peak, constant_bg(0.0), {
        let mut l = linear_bg(0.0, 0.0);
        l.id = "l".into();
        l
    }]);
    let ds = [linear_data()];
    let lm = run("collinear, empty alpha", "lm", &g, &ds);
    let vp = run("collinear, empty alpha", "varpro", &g, &ds);
    assert!(
        rel(vp.chi2, lm.chi2) <= CHI2_REL,
        "chi2 {:e} vs {:e}",
        vp.chi2,
        lm.chi2
    );
    let (c, i) = (
        vp.parameters["b.c"].value,
        vp.parameters["l.intercept"].value,
    );
    assert!(
        rel(c, i) <= 1e-9,
        "minimum-norm split: c {c} vs intercept {i}"
    );
    let total = |r: &FitResultSpec| r.parameters["b.c"].value + r.parameters["l.intercept"].value;
    assert!(rel(total(&vp), total(&lm)) <= PARAM_REL, "total offset");
    assert!(
        rel(
            vp.parameters["l.slope"].value,
            lm.parameters["l.slope"].value
        ) <= PARAM_REL,
        "slope"
    );
}

/// Two nearly collinear columns (a constant and a Gaussian of σ = 5e7, which
/// differs from 1 by at most 2e-14 on the grid): their small singular value,
/// about 1e-13, lies below the `ε · max(m, n) · σ_max` cut-off (about 1e-12),
/// so the direct solve treats them as one column and splits the offset into
/// two moderate halves instead of two coefficients of order 1e11.
#[test]
fn empty_nonlinear_set_cuts_a_singular_value_below_the_rcond_threshold() {
    let peak = node(
        "g",
        ModelTypeStr::Gaussian,
        &[
            ("amplitude", 0.0, true),
            ("center", 0.0, false),
            ("sigma", 5e7, false),
        ],
    );
    let g = graph(vec![peak, constant_bg(0.0)]);
    let ds = dataset_of(201, -10.0, 10.0, |_| 1.0);
    let vp = run("near-collinear", "varpro", &g, std::slice::from_ref(&ds));
    let (a, c) = (
        vp.parameters["g.amplitude"].value,
        vp.parameters["b.c"].value,
    );
    assert!(a.abs() < 10.0 && c.abs() < 10.0, "amplitude {a}, c {c}");
    assert!(
        rel(a, c) <= 1e-6,
        "minimum-norm split: amplitude {a} vs c {c}"
    );
    let mean = ds.y.iter().sum::<f64>() / ds.y.len() as f64;
    assert!(rel(a + c, mean) <= 1e-9, "total {} vs mean {mean}", a + c);
}

/// A solved parameter reports the finite bounds of its input and `None` for
/// an infinite one. Explicit varpro fits bounds; the fit here stays inside
/// them.
#[test]
fn solved_parameters_report_their_input_bounds() {
    let mut g = graph(vec![gaussian_start(), linear_bg(0.0, 0.0)]);
    let amplitude = g.nodes[0]
        .parameters
        .get_mut("amplitude")
        .expect("amplitude");
    amplitude.min = 0.0;
    let slope = g.nodes[1].parameters.get_mut("slope").expect("slope");
    slope.min = -10.0;
    slope.max = 10.0;
    let r = run("bounds", "varpro", &g, &[linear_data()]);
    let amp = &r.parameters["g.amplitude"];
    assert_eq!((amp.min, amp.max), (Some(0.0), None));
    let sl = &r.parameters["b.slope"];
    assert_eq!((sl.min, sl.max), (Some(-10.0), Some(10.0)));
    let ctr = &r.parameters["g.center"];
    assert_eq!((ctr.min, ctr.max), (None, None));
}

/// Every parameter fixed: nothing is solved and the input is reported.
#[test]
fn nothing_free_reports_the_input() {
    let peak = node(
        "g",
        ModelTypeStr::Gaussian,
        &[
            ("amplitude", 2.0, false),
            ("center", 0.5, false),
            ("sigma", 1.0, false),
        ],
    );
    let bg = node(
        "b",
        ModelTypeStr::Linear,
        &[("slope", 0.3, false), ("intercept", 1.0, false)],
    );
    check_against_lm("all fixed", &graph(vec![peak, bg]), &[linear_data()]);
}

/// A fixed amplitude on a peak with a free shape cannot be projected out:
/// explicit varpro refuses it with a typed error that does not carry data,
/// and auto fits it with lm.
#[test]
fn fixed_amplitude_with_free_shape_is_refused_by_varpro_and_routed_by_auto() {
    let peak = node(
        "g",
        ModelTypeStr::Gaussian,
        &[
            ("amplitude", 1.9947, false),
            ("center", 0.0, true),
            ("sigma", 1.5, true),
        ],
    );
    let g = graph(vec![peak, linear_bg(0.3, 1.0)]);
    let ds = [linear_data()];
    let err = fit(&g, ds.to_vec(), &options("varpro")).expect_err("varpro must refuse");
    let text = err.to_string();
    assert!(text.contains("fixed amplitude"), "error text: {text}");
    assert!(text.len() < 400, "error text too long: {text}");
    let want = run("fixed amplitude", "lm", &g, &ds);
    let got = run("fixed amplitude", "auto", &g, &ds);
    assert_matches("fixed amplitude", "auto", &g, &ds, &got, &want);
}

/// Non-uniform σ with a linear background.
#[test]
fn sigma_weighted_linear_background() {
    let mut ds = linear_data();
    ds.sigma = Some((0..201).map(|i| 0.01 + 0.002 * i as f64).collect());
    for (s, i) in [(0.0, 0.0), (0.01, 0.2)] {
        let g = graph(vec![gaussian_start(), linear_bg(s, i)]);
        check_against_lm(
            &format!("sigma, linear start ({s}, {i})"),
            &g,
            std::slice::from_ref(&ds),
        );
    }
    let g = graph(vec![gaussian_start(), constant_bg(0.0)]);
    let mut ds = constant_data();
    ds.sigma = Some((0..201).map(|i| 0.05 - 0.0002 * i as f64).collect());
    check_against_lm("sigma, constant start 0", &g, &[ds]);
}

/// Two datasets of unequal length sharing the peak and the background node.
#[test]
fn multi_dataset_shared_background() {
    let a = linear_data();
    let b = dataset(137, -6.0, 9.0, |x| 0.3 * x + 1.0);
    let b_constant = dataset(137, -6.0, 9.0, |_| 1.0);
    for (s, i) in [(0.0, 0.0), (0.01, 0.2)] {
        let g = graph(vec![gaussian_start(), linear_bg(s, i)]);
        check_against_lm(
            &format!("multi, linear start ({s}, {i})"),
            &g,
            &[a.clone(), b.clone()],
        );
    }
    let mut b_sigma = b_constant;
    b_sigma.sigma = Some(vec![0.02; 137]);
    let g = graph(vec![gaussian_start(), constant_bg(0.0)]);
    check_against_lm(
        "multi, constant, one sigma",
        &g,
        &[constant_data(), b_sigma],
    );
}

/// Masked points with a background node: equal to lm, and equal to the fit
/// of the data with those points deleted.
#[test]
fn masked_points_with_background() {
    let mut ds = linear_data();
    let mask: Vec<bool> = (0..201)
        .map(|i| i % 7 == 3 || (90..100).contains(&i))
        .collect();
    ds.mask = Some(mask.clone());
    let g = graph(vec![gaussian_start(), linear_bg(0.0, 0.0)]);
    check_against_lm("masked", &g, std::slice::from_ref(&ds));

    let full = linear_data();
    let keep: Vec<usize> = (0..201).filter(|&i| !mask[i]).collect();
    let deleted = MeasurementSpec {
        x: vec![keep.iter().map(|&i| full.x[0][i]).collect()],
        y: keep.iter().map(|&i| full.y[i]).collect(),
        ..full
    };
    let masked = run("masked", "varpro", &g, &[ds]);
    let del = run("deleted", "varpro", &g, &[deleted]);
    assert_eq!(masked.chi2.to_bits(), del.chi2.to_bits());
    for (key, v) in &del.parameters {
        assert_eq!(
            masked.parameters[key].value.to_bits(),
            v.value.to_bits(),
            "{key}"
        );
    }
}

/// Noise-free data with σ = 1e-6: the weighted residual is at round-off
/// level, so the stationarity record must say `zero_residual` (as lm's does)
/// and count as stationary; the parameters equal lm's.
#[test]
fn noise_free_weighted_fit_is_at_zero_residual() {
    let x: Vec<f64> = (0..201).map(|i| -10.0 + 0.1 * i as f64).collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| 2.0 * (-(xi - 0.5_f64).powi(2) / 2.0).exp() + 0.3 * xi + 1.0)
        .collect();
    let ds = MeasurementSpec {
        schema_version: None,
        x: vec![x],
        y,
        sigma: Some(vec![1e-6; 201]),
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    };
    let g = graph(vec![gaussian_start(), linear_bg(0.0, 0.0)]);
    let want = run("noise-free", "lm", &g, std::slice::from_ref(&ds));
    assert!(want.stationarity.as_ref().expect("lm record").zero_residual);
    for solver in ["varpro", "auto"] {
        let got = run("noise-free", solver, &g, std::slice::from_ref(&ds));
        assert!(got.success, "{solver}: {}", got.message);
        let st = got.stationarity.as_ref().expect("record");
        assert!(st.zero_residual && st.stationary, "{solver}: {st:?}");
        for (key, w) in &want.parameters {
            assert!(
                rel(got.parameters[key].value, w.value) <= PARAM_REL,
                "{solver}: {key}"
            );
        }
    }
}

/// A Gaussian on a Chebyshev background of 8 coefficients or on a spline of 7: the projection finds
/// what the joint solver finds.
#[test]
fn gaussian_plus_chebyshev_or_spline_background_equals_lm() {
    // No coefficient is near 0, where a relative difference says nothing.
    let truth = [1.0, -0.7, 0.9, 0.6, -0.5, 0.8, 0.4, -0.6];
    let wave = |x: f64| -> f64 {
        let angle = (x / 10.0).clamp(-1.0, 1.0).acos();
        let terms = (0..).zip(truth);
        terms.map(|(k, c)| c * (f64::from(k) * angle).cos()).sum()
    };
    let smooth = |x: f64| 2.0 + (0.4 * x).sin() + 0.02 * x * x;
    // The spline has knots so far apart that the peak looks much like it, and a solver
    // stops a little further from the minimum.
    let data = [
        (dataset(201, -10.0, 10.0, wave), 1e-9),
        (dataset(201, -10.0, 10.0, smooth), PARAM_REL),
    ];
    let coefficients = |n: usize| (0..n).map(|k| (format!("c{k}"), p(0.0, true)));
    let with_constants = |n: usize, constants: &[(&str, f64)]| -> BTreeMap<String, ParameterSpec> {
        let constants = constants.iter().map(|(k, v)| (k.to_string(), p(*v, false)));
        coefficients(n).chain(constants).collect()
    };
    let backgrounds = [
        (
            ModelTypeStr::Chebyshev,
            with_constants(8, &[("x_min", -10.0), ("x_max", 10.0)]),
        ),
        (
            ModelTypeStr::BSpline,
            with_constants(
                7,
                &[
                    ("t0", -10.0),
                    ("t1", -6.0),
                    ("t2", 0.0),
                    ("t3", 6.0),
                    ("t4", 10.0),
                ],
            ),
        ),
    ];
    for ((model, parameters), (ds, limit)) in backgrounds.into_iter().zip(data) {
        let ds = [ds];
        let label = model.as_str();
        let mut background = node("b", model, &[]);
        background.parameters = parameters;
        let g = graph(vec![gaussian_start(), background]);
        let fit = |solver| run(label, solver, &g, &ds);
        let (want, got) = (fit("lm"), fit("varpro"));
        assert_matches(label, "varpro", &g, &ds, &got, &want);
        assert_eq!(fit("auto").best_fit, got.best_fit, "{label}");
        for (key, w) in &want.parameters {
            let v = got.parameters[key].value;
            assert!(rel(v, w.value) <= limit, "{label} {key}: {v} {}", w.value);
        }
    }
}
