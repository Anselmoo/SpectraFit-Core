//! Data-scale invariance of the deterministic solvers at default options.
//!
//! Scaling the data by `S` (`y → S·y`, with the linear start values scaled
//! alike) must give the same fit in the data's new units: the same `success`,
//! the same number of iterations within one, the linear parameters
//! (amplitudes, the constant) and their standard errors scaled by `S`, and
//! the nonlinear parameters (centres, widths) unchanged. The stopping tests
//! are what decide this: an absolute `gtol` on `‖Jᵀr‖` scales as `S²` and
//! stopped a fit of data in small units at its start point, so every solver
//! here runs on the scale-free MINPACK cosine.
//!
//! `"global"` is not covered: its differential-evolution search box has
//! absolute floors, so its population depends on `S` whatever the stopping
//! tests do.

use std::collections::HashMap;

use spectrafit_solver::fit;
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec,
};

/// The solvers whose stopping rules this file pins.
const SOLVERS: [&str; 8] = [
    "lm",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "irls",
    "varpro",
    "auto",
];

/// Data scales compared with `S = 1`, from far below to far above unit data.
const SCALES: [f64; 5] = [1e-12, 1e-8, 1e-4, 1e4, 1e8];

/// Parameters that are linear in the model, so they scale with the data.
const LINEAR: [&str; 3] = ["g1.amplitude", "g2.amplitude", "c.c"];

/// Largest relative difference allowed between `value / S` (linear) or
/// `value` (nonlinear) at scale `S` and the value at `S = 1`, and the same
/// for standard errors. Not bit-exact: the residuals of a scaled problem are
/// rounded at a different binade, which perturbs the iterates by a few ulps.
/// The direct factorisations (lm, trf, geodesic, dogleg, irls) stay within
/// 5e-13; newton-cg (an iterative inner solve), varpro and auto (the VarPro
/// path's own MINPACK tolerances) within 6.4e-10, measured on these problems.
fn value_rel(solver: &str) -> f64 {
    match solver {
        "newton-cg" | "varpro" | "auto" => 1e-8,
        _ => 1e-11,
    }
}

/// The three test problems.
#[derive(Clone, Copy, Debug)]
enum Case {
    /// Two Gaussians and a constant on `[-5, 5]`, no bounds.
    Free,
    /// As [`Case::Free`], with both widths boxed to `[0.05, 5]`.
    Boxed,
    /// Two Gaussians and a constant on an energy axis at 7100–7200 (XAS-like
    /// centres at 7130 and 7150), no bounds.
    Xas,
}

fn param(value: f64, bounds: Option<(f64, f64)>) -> ParameterSpec {
    let (min, max) = bounds.unwrap_or((f64::NEG_INFINITY, f64::INFINITY));
    ParameterSpec {
        value,
        min,
        max,
        vary: true,
        expr: None,
        scale: None,
    }
}

fn node(id: &str, model_type: ModelTypeStr, params: Vec<(&str, ParameterSpec)>) -> ModelNodeSpec {
    let p: HashMap<String, ParameterSpec> = params
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
    ModelNodeSpec {
        shared: Default::default(),
        id: id.to_string(),
        model_type,
        dataset_index: None,
        parameters: p.into_iter().collect(),
        table: None,
    }
}

/// Start graph at data scale `s`: linear start values scaled by `s`.
fn graph(case: Case, s: f64) -> FitGraphSpec {
    let width_box = matches!(case, Case::Boxed).then_some((0.05, 5.0));
    let (c1, w1, c2, w2) = match case {
        Case::Free | Case::Boxed => (0.2, 0.7, 2.1, 0.6),
        Case::Xas => (7129.0, 2.5, 7151.0, 2.4),
    };
    let gaussian = |id: &str, a: f64, c: f64, w: f64| {
        node(
            id,
            ModelTypeStr::Gaussian,
            vec![
                ("amplitude", param(a * s, None)),
                ("center", param(c, None)),
                ("sigma", param(w, width_box)),
            ],
        )
    };
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![
            gaussian("g1", 0.9, c1, w1),
            gaussian("g2", 0.4, c2, w2),
            node(
                "c",
                ModelTypeStr::Constant,
                vec![("c", param(0.08 * s, None))],
            ),
        ],
        expr_edges: vec![],
    }
}

/// Deterministic noise in `[-0.5, 0.5)`, from an integer hash of the index.
fn noise(i: usize) -> f64 {
    let h = (i as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(29)
        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (h >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

fn gauss(x: f64, a: f64, c: f64, w: f64) -> f64 {
    a * (-(x - c).powi(2) / (2.0 * w * w)).exp()
}

/// Data at scale `s`: the unit-scale curve with noise (and, for the
/// `[-5, 5]` cases, an outlier every 23 points) times `s`.
fn dataset(case: Case, s: f64) -> MeasurementSpec {
    let (x, y): (Vec<f64>, Vec<f64>) = match case {
        Case::Free | Case::Boxed => (0..201)
            .map(|i| {
                let x = -5.0 + 10.0 * i as f64 / 200.0;
                let outlier = if i % 23 == 5 { 0.3 } else { 0.0 };
                let y = gauss(x, 1.0, 0.3, 0.8) + gauss(x, 0.5, 2.0, 0.5) + 0.1;
                (x, y + 0.02 * noise(i) + outlier)
            })
            .unzip(),
        Case::Xas => (0..251)
            .map(|i| {
                let x = 7100.0 + 100.0 * i as f64 / 250.0;
                let y = gauss(x, 1.0, 7130.0, 3.0) + gauss(x, 0.5, 7150.0, 2.0) + 0.1;
                (x, y + 0.02 * noise(i))
            })
            .unzip(),
    };
    MeasurementSpec {
        schema_version: None,
        x: vec![x],
        y: y.into_iter().map(|v| v * s).collect(),
        sigma: None,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

fn run(case: Case, solver: &str, s: f64) -> FitResultSpec {
    let options = FitOptionsSpec {
        solver: solver.to_string(),
        ..FitOptionsSpec::default()
    };
    fit(&graph(case, s), vec![dataset(case, s)], &options)
        .unwrap_or_else(|e| panic!("{case:?}/{solver}/S={s:e}: {e}"))
}

/// Relative difference of `got` (in units of scale `s`) against `want` (at
/// scale 1) for parameter `key`.
fn rel(key: &str, got: f64, want: f64, s: f64) -> f64 {
    let got = if LINEAR.contains(&key) { got / s } else { got };
    (got - want).abs() / want.abs().max(f64::MIN_POSITIVE)
}

/// Compare every scaled fit of one case and solver with its unit fit.
fn check(case: Case, solver: &str) -> Vec<String> {
    let reference = run(case, solver, 1.0);
    let mut misses = Vec::new();
    for s in SCALES {
        let r = run(case, solver, s);
        let tag = format!("{case:?}/{solver}/S={s:e}");
        if r.success != reference.success {
            misses.push(format!(
                "{tag}: success {} vs {} ({} vs {})",
                r.success, reference.success, r.message, reference.message
            ));
        }
        if r.n_iter.abs_diff(reference.n_iter) > 1 {
            misses.push(format!(
                "{tag}: n_iter {} vs {}",
                r.n_iter, reference.n_iter
            ));
        }
        for (key, want) in &reference.parameters {
            let got = &r.parameters[key];
            let d = rel(key, got.value, want.value, s);
            if d.is_nan() || d > value_rel(solver) {
                misses.push(format!(
                    "{tag}: {key} value {:e} vs {:e} (rel {d:e})",
                    got.value, want.value
                ));
            }
            match (got.stderr, want.stderr) {
                (Some(a), Some(b)) => {
                    let d = rel(key, a, b, s);
                    if d.is_nan() || d > value_rel(solver) {
                        misses.push(format!("{tag}: {key} stderr {a:e} vs {b:e} (rel {d:e})"));
                    }
                }
                (None, None) => {}
                (a, b) => misses.push(format!("{tag}: {key} stderr {a:?} vs {b:?}")),
            }
        }
    }
    misses
}

fn assert_invariant(case: Case) {
    let misses: Vec<String> = SOLVERS.iter().flat_map(|s| check(case, s)).collect();
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

/// Unbounded two-peak fit: every deterministic solver is scale-invariant.
#[test]
fn an_unbounded_fit_is_invariant_under_the_data_scale() {
    assert_invariant(Case::Free);
}

/// Bounded widths: the Coleman–Li factor enters the optimality measure, and
/// the bounded VarPro and `auto` paths run the LM driver.
#[test]
fn a_bounded_fit_is_invariant_under_the_data_scale() {
    assert_invariant(Case::Boxed);
}

/// Centres in the thousands (an energy axis in eV): the parameter units
/// differ by four orders of magnitude between columns.
#[test]
fn a_fit_on_an_energy_axis_is_invariant_under_the_data_scale() {
    assert_invariant(Case::Xas);
}
