//! Property test: `solver = "varpro"` agrees with `solver = "lm"` on 256
//! generated separable problems with a `constant` or `linear` background.
//!
//! Variable projection (Golub and Pereyra 1973, SIAM J. Numer. Anal.
//! 10(2), 413-432) eliminates every parameter the model is linear in (the
//! peak amplitudes and all background parameters), so its minimum is the
//! joint least-squares minimum that `lm` finds over all parameters. Each generated case is one to
//! three well-separated Gaussians on a free constant or linear background,
//! with pseudo-noise, unweighted or with per-point `sigma`, and a start near
//! the truth from which `lm` converges. For every case:
//!
//! * every parameter agrees to `1e-8 · max(|value|, 1)`,
//! * the minimised objective `Σ ((ŷ − y)/σ)²` agrees to relative 1e-10, and
//!   so does the reported `chi2` when no `sigma` is given,
//! * both solvers report success and the same number of free parameters.
//!
//! The cases come from a fixed-seed generator in this file. A case is
//! constrained only through its inputs (peak separation, widths, start
//! distance), never through the solvers' outcome, and the test asserts that
//! exactly 256 cases ran.

use std::collections::BTreeMap;

use spectrafit_solver::fit;
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec,
};

/// Number of generated cases.
const CASES: usize = 256;
/// Parameter agreement, relative to `max(|value|, 1)`.
const PARAM_TOL: f64 = 1e-8;
/// Objective agreement, relative.
const OBJECTIVE_REL: f64 = 1e-10;

/// Fixed-seed 64-bit LCG (Knuth's MMIX constants); uniform in `[0, 1)`.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in `[lo, hi)`.
    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }
}

/// A free, unbounded parameter at `value`.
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

fn node(id: &str, model_type: ModelTypeStr, params: &[(&str, f64)]) -> ModelNodeSpec {
    let parameters: BTreeMap<String, ParameterSpec> = params
        .iter()
        .map(|(name, value)| ((*name).to_string(), free(*value)))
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

fn gaussian(x: f64, amplitude: f64, center: f64, sigma: f64) -> f64 {
    amplitude * (-(x - center).powi(2) / (2.0 * sigma * sigma)).exp()
}

/// One generated problem: the graph at its start values and the data.
struct Case {
    label: String,
    graph: FitGraphSpec,
    data: MeasurementSpec,
}

/// Generate case `index` from `rng`.
///
/// Peaks: `k` in 1..=3 on `[-6, 6]`, one per slot of width `12/k`, centre
/// jittered by at most 0.5 within its slot, sigma in `[0.5, 1.2]`, amplitude
/// in `[1, 5]`. Neighbouring centres are therefore at least `12/k − 1 ≥ 3`
/// apart, at least 2.5 of the larger sigma. Background: `constant` c in
/// `[-1, 1]` or `linear` slope in `[-0.1, 0.1]`, intercept in `[-1, 1]`.
/// Data: 150 to 300 points on `[-10, 10]`, uniform pseudo-noise of half-width
/// 0.005 to 0.03, and in half of the cases a per-point sigma in `[0.5, 1.5]`.
/// Start: centre within ±0.2 of its sigma, sigma within ±15 %, amplitude
/// within ±30 % of the truth, background parameters at 0.
fn generate(index: usize, rng: &mut Lcg) -> Case {
    let k = 1 + (rng.next() * 3.0) as usize;
    let slot = 12.0 / k as f64;
    let mut truth: Vec<(f64, f64, f64)> = Vec::with_capacity(k);
    for i in 0..k {
        let center = -6.0 + slot * (i as f64 + 0.5) + rng.range(-0.5, 0.5);
        let sigma = rng.range(0.5, 1.2);
        let amplitude = rng.range(1.0, 5.0);
        truth.push((amplitude, center, sigma));
    }
    let linear = rng.next() < 0.5;
    let (slope, intercept) = if linear {
        (rng.range(-0.1, 0.1), rng.range(-1.0, 1.0))
    } else {
        (0.0, rng.range(-1.0, 1.0))
    };
    let n = 150 + (rng.next() * 151.0) as usize;
    let noise = rng.range(0.005, 0.03);
    let weighted = rng.next() < 0.5;

    let x: Vec<f64> = (0..n)
        .map(|i| -10.0 + 20.0 * i as f64 / (n - 1) as f64)
        .collect();
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            let peaks: f64 = truth.iter().map(|&(a, c, s)| gaussian(xi, a, c, s)).sum();
            peaks + slope * xi + intercept + rng.range(-noise, noise)
        })
        .collect();
    let sigma = weighted.then(|| (0..n).map(|_| rng.range(0.5, 1.5)).collect::<Vec<f64>>());

    let mut nodes: Vec<ModelNodeSpec> = truth
        .iter()
        .enumerate()
        .map(|(i, &(a, c, s))| {
            node(
                &format!("g{i}"),
                ModelTypeStr::Gaussian,
                &[
                    ("amplitude", a * rng.range(0.7, 1.3)),
                    ("center", c + s * rng.range(-0.2, 0.2)),
                    ("sigma", s * rng.range(0.85, 1.15)),
                ],
            )
        })
        .collect();
    nodes.push(if linear {
        node(
            "b",
            ModelTypeStr::Linear,
            &[("slope", 0.0), ("intercept", 0.0)],
        )
    } else {
        node("b", ModelTypeStr::Constant, &[("c", 0.0)])
    });

    Case {
        label: format!(
            "case {index}: {k} peak(s), {} background, n = {n}, {}",
            if linear { "linear" } else { "constant" },
            if weighted { "sigma" } else { "unweighted" }
        ),
        graph: FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes,
            expr_edges: vec![],
        },
        data: MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        },
    }
}

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.to_string(),
        max_iterations: 1000,
        tolerance: 1e-12,
        ..Default::default()
    }
}

/// The minimised objective `Σ ((ŷ − y)/σ)²` from the result's residuals.
fn objective(r: &FitResultSpec, data: &MeasurementSpec) -> f64 {
    r.residuals
        .iter()
        .enumerate()
        .map(|(i, res)| {
            let s = data.sigma.as_ref().map_or(1.0, |s| s[i]);
            (res / s).powi(2)
        })
        .sum()
}

/// Every violated property of `vp` against the `lm` reference `lm`.
fn violations(case: &Case, vp: &FitResultSpec, lm: &FitResultSpec) -> Vec<String> {
    let mut out = Vec::new();
    if !vp.success {
        out.push(format!("varpro success = false ({})", vp.message));
    }
    if !lm.success {
        out.push(format!("lm success = false ({})", lm.message));
    }
    let free_count = |r: &FitResultSpec| r.parameters.values().filter(|p| p.vary).count();
    if free_count(vp) != free_count(lm) {
        out.push(format!(
            "free parameters {} vs {}",
            free_count(vp),
            free_count(lm)
        ));
    }
    for (key, want) in &lm.parameters {
        let Some(got) = vp.parameters.get(key) else {
            out.push(format!("{key} missing"));
            continue;
        };
        let diff = (got.value - want.value).abs();
        if diff > PARAM_TOL * want.value.abs().max(1.0) {
            out.push(format!(
                "{key}: varpro {} vs lm {} (diff {diff:e})",
                got.value, want.value
            ));
        }
    }
    let (o_vp, o_lm) = (objective(vp, &case.data), objective(lm, &case.data));
    if (o_vp - o_lm).abs() > OBJECTIVE_REL * o_lm.max(f64::MIN_POSITIVE) {
        out.push(format!("objective {o_vp:e} vs {o_lm:e}"));
    }
    if case.data.sigma.is_none()
        && (vp.chi2 - lm.chi2).abs() > OBJECTIVE_REL * lm.chi2.max(f64::MIN_POSITIVE)
    {
        out.push(format!("chi2 {:e} vs {:e}", vp.chi2, lm.chi2));
    }
    out
}

#[test]
fn varpro_agrees_with_lm_on_256_generated_cases() {
    let mut rng = Lcg(0x5eed_0049);
    let mut ran = 0usize;
    let mut failures: Vec<String> = Vec::new();
    for index in 0..CASES {
        let case = generate(index, &mut rng);
        let lm = fit(&case.graph, vec![case.data.clone()], &options("lm"))
            .unwrap_or_else(|e| panic!("{}: lm failed: {e}", case.label));
        let vp = fit(&case.graph, vec![case.data.clone()], &options("varpro"))
            .unwrap_or_else(|e| panic!("{}: varpro failed: {e}", case.label));
        // The variable-projection path reports no outer-iteration count and
        // no cost trajectory; the joint solvers report both.
        assert!(
            vp.n_iter == 0 && vp.cost_history.is_empty() && !lm.cost_history.is_empty(),
            "{}: not a varpro run",
            case.label
        );
        ran += 1;
        let v = violations(&case, &vp, &lm);
        if !v.is_empty() {
            failures.push(format!("{}:\n  {}", case.label, v.join("\n  ")));
        }
    }
    assert_eq!(ran, CASES, "every generated case must run");
    assert!(
        failures.is_empty(),
        "{} of {CASES} cases differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
