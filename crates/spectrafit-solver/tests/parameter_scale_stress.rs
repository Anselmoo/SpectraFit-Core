//! Parameter-scale stress: a Cauchy dispersion curve whose parameters span
//! eight decades.
//!
//! `n(x) = a + b/x² + c/x⁴` with `a = 1.5`, `b = 4e3`, `c = 1e8` (a glass, `x`
//! in nm) on 301 points over `[400, 1000]` under Gaussian noise of SD 1e-4,
//! fitted with the true SD as σ. The weighted Jacobian columns `1/σ`,
//! `1/(σx²)`, `1/(σx⁴)` span about eleven decades, so a damping that is not
//! per column (the driver's isotropic damping) damps `b` and `c` far more
//! than `a` and stops after one step. The fit must reach the least-squares
//! minimum: the model is
//! linear in its parameters, so `lm` (per-column Moré damping, invariant under
//! a rescaling of a parameter) is the reference, and every LM-family solver
//! must end within `χ²` 1e-6 of it from starts 5 % off the truth.

use std::collections::HashMap;

use spectrafit_solver::fit;
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec,
};

/// True `(a, b, c)`.
const TRUTH: [f64; 3] = [1.5, 4.0e3, 1.0e8];

/// Noise SD, also the σ the fit is given.
const SIGMA: f64 = 1.0e-4;

/// Number of start/noise replicates.
const REPLICATES: u64 = 20;

/// Largest `χ²` (weighted) a solver may end above the `lm` reference.
const MAX_CHI2_GAP: f64 = 1e-6;

/// SplitMix64: a self-contained, seeded generator for the noise and starts.
struct SplitMix(u64);

impl SplitMix {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform on `(0, 1]`.
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 1.0) / (1u64 << 53) as f64
    }

    /// Standard normal (Box–Muller, cosine branch).
    fn normal(&mut self) -> f64 {
        let (u1, u2) = (self.uniform(), self.uniform());
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

fn cauchy(x: f64, p: &[f64]) -> f64 {
    let x2 = x * x;
    p[0] + p[1] / x2 + p[2] / (x2 * x2)
}

fn axis() -> Vec<f64> {
    (0..301).map(|i| 400.0 + 2.0 * i as f64).collect()
}

/// Data and start of replicate `seed`: starts at `truth · (1 + 0.05 z)`.
fn replicate(seed: u64) -> (Vec<f64>, [f64; 3]) {
    let mut rng = SplitMix(seed);
    let y = axis()
        .iter()
        .map(|&x| cauchy(x, &TRUTH) + SIGMA * rng.normal())
        .collect();
    let start = TRUTH.map(|t| t * (1.0 + 0.05 * rng.normal()));
    (y, start)
}

fn run(y: &[f64], start: &[f64; 3], solver: &str) -> FitResultSpec {
    let free = |value: f64| ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    };
    let graph = FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![ModelNodeSpec {
            shared: Default::default(),
            id: "n".to_string(),
            model_type: ModelTypeStr::CauchyDispersion,
            dataset_index: None,
            parameters: HashMap::from([
                ("a".to_string(), free(start[0])),
                ("b".to_string(), free(start[1])),
                ("c".to_string(), free(start[2])),
            ])
            .into_iter()
            .collect(),
            table: None,
        }],
        expr_edges: vec![],
    };
    let data = MeasurementSpec {
        schema_version: None,
        x: vec![axis()],
        y: y.to_vec(),
        sigma: Some(vec![SIGMA; y.len()]),
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    };
    let options = FitOptionsSpec {
        solver: solver.to_string(),
        max_iterations: 200,
        tolerance: 1e-8,
        ..FitOptionsSpec::default()
    };
    fit(&graph, vec![data], &options).unwrap_or_else(|e| panic!("{solver}: {e}"))
}

/// Weighted `χ²` of the end point of `r`.
fn chi2(y: &[f64], r: &FitResultSpec) -> f64 {
    let p = ["n.a", "n.b", "n.c"].map(|k| r.parameters[k].value);
    axis()
        .iter()
        .zip(y)
        .map(|(&x, &yi)| ((cauchy(x, &p) - yi) / SIGMA).powi(2))
        .sum()
}

/// Every LM-family solver reaches the `lm` minimum on the eight-decade problem.
#[test]
fn lm_family_reaches_the_minimum_across_eight_decades_of_parameter_scale() {
    let mut misses = Vec::new();
    for seed in 0..REPLICATES {
        let (y, start) = replicate(seed);
        let reference = chi2(&y, &run(&y, &start, "lm"));
        for solver in ["trf", "auto", "geodesic"] {
            let r = run(&y, &start, solver);
            let gap = chi2(&y, &r) - reference;
            if !r.success || gap > MAX_CHI2_GAP {
                misses.push(format!(
                    "seed {seed} / {solver}: success {} ({}), chi2 gap {gap:.3e}, n_iter {}",
                    r.success, r.message, r.n_iter
                ));
            }
        }
    }
    assert!(misses.is_empty(), "{} misses: {misses:#?}", misses.len());
}
