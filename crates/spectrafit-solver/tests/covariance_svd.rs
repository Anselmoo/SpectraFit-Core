//! Standard errors and covariance from the SVD of the column-equilibrated
//! weighted Jacobian: on well-conditioned fits they equal the normal
//! equations `(J_wᵀJ_w)⁻¹` (the earlier method) within that method's own
//! rounding error (the exact comparison is the mpmath oracle of
//! `tests/unit/spectrafit_core/test_covariance_svd.py`), VarPro takes
//! them from the same decomposition, and each standard error lands on its
//! own parameter, also on VarPro, whose internal basis orders the linear
//! coefficients last.

use std::collections::HashMap;

use faer::linalg::solvers::DenseSolveCore;
use spectrafit_graph::{evaluate_compiled, jacobian_compiled, CompiledGraph};
use spectrafit_solver::fit;
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec,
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

fn flat(r: &FitResultSpec) -> HashMap<String, f64> {
    r.parameters
        .iter()
        .map(|(k, p)| (k.clone(), p.value))
        .collect()
}

/// Two Gaussians and a line on x ≈ 7100 eV at S/N 50, with σ when asked.
fn xas(sigma: bool) -> (FitGraphSpec, FitGraphSpec, MeasurementSpec) {
    let truth = graph(vec![
        node(
            "g1",
            ModelTypeStr::Gaussian,
            &[("amplitude", 1.0), ("center", 7112.0), ("sigma", 0.6)],
        ),
        node(
            "g2",
            ModelTypeStr::Gaussian,
            &[("amplitude", 0.5), ("center", 7114.5), ("sigma", 0.8)],
        ),
        node(
            "bg",
            ModelTypeStr::Linear,
            &[("slope", 0.001), ("intercept", -6.9)],
        ),
    ]);
    let mut start = truth.clone();
    for n in &mut start.nodes {
        for (k, p) in &mut n.parameters {
            p.value = if k == "center" {
                p.value + 0.3
            } else {
                p.value * 1.03
            };
        }
    }
    let x = grid(501, 7080.0, 7180.0);
    let cg = CompiledGraph::compile(&truth).expect("compile");
    let truth_flat: HashMap<String, f64> = truth
        .nodes
        .iter()
        .flat_map(|n| {
            n.parameters
                .iter()
                .map(move |(k, p)| (format!("{}.{k}", n.id), p.value))
        })
        .collect();
    let clean = evaluate_compiled(&cg, &truth_flat, &x).expect("evaluate");
    let amp = 0.02 * 12f64.sqrt();
    let y = clean
        .iter()
        .zip(noise(101, x.len()))
        .map(|(c, e)| c + amp * e)
        .collect();
    let d = MeasurementSpec {
        schema_version: None,
        sigma: sigma.then(|| vec![0.02; x.len()]),
        x: vec![x],
        y,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    };
    (truth, start, d)
}

/// `(J_wᵀJ_w)⁻¹` (times RSS/dof without σ) at the parameters of `r`, by a
/// Cholesky inverse of the formed Gram matrix: the method the SVD replaced.
fn normal_equations(g: &FitGraphSpec, d: &MeasurementSpec, r: &FitResultSpec) -> faer::Mat<f64> {
    let cg = CompiledGraph::compile(g).expect("compile");
    let x = &d.x[0];
    let j = jacobian_compiled(&cg, &flat(r), x).expect("jacobian");
    let w: Vec<f64> = match &d.sigma {
        Some(s) => s.iter().map(|v| 1.0 / v).collect(),
        None => vec![1.0; x.len()],
    };
    let p = cg.free_keys.len();
    let jw = faer::Mat::from_fn(x.len(), p, |i, c| j[(i, c)] * w[i]);
    let gram = jw.as_ref().transpose() * jw.as_ref();
    let mut cov = gram
        .llt(faer::Side::Lower)
        .expect("positive definite")
        .inverse();
    if d.sigma.is_none() {
        let rss: f64 = r.residuals.iter().map(|v| v * v).sum();
        let s = rss / r.dof as f64;
        for a in 0..p {
            for b in 0..p {
                cov[(a, b)] *= s;
            }
        }
    }
    cov
}

/// A well-conditioned XAS fit (equilibrated condition number about 3e5):
/// every standard error equals the normal-equations one to 1e-10, and so
/// does every covariance entry relative to `sqrt(C_aa·C_bb)`. The bound is
/// the rounding error of the normal equations (about `κ_eq·ε`; measured
/// 1.4e-12 to 4.4e-12 against mpmath here, where the SVD is within 2.4e-14).
/// VarPro reports both from the same decomposition.
#[test]
fn well_conditioned_xas_fit_matches_the_normal_equations() {
    for sigma in [true, false] {
        let (truth, start, d) = xas(sigma);
        for solver in ["lm", "trf", "varpro"] {
            let r = fit(&start, vec![d.clone()], &options(solver))
                .unwrap_or_else(|e| panic!("{solver}: {e}"));
            assert!(r.success, "{solver}: {}", r.message);
            let want = normal_equations(&truth, &d, &r);
            let order = &r.covariance_param_order;
            let mut worst = 0.0_f64;
            for (a, ka) in order.iter().enumerate() {
                let se = r.parameters[ka].stderr.expect("stderr");
                let rel = (se - want[(a, a)].sqrt()).abs() / want[(a, a)].sqrt();
                worst = worst.max(rel);
                let cov = r.covariance.as_ref().expect("covariance");
                for b in 0..order.len() {
                    let scale = (want[(a, a)] * want[(b, b)]).sqrt();
                    worst = worst.max((cov[a][b] - want[(a, b)]).abs() / scale);
                }
            }
            assert!(
                worst <= 1e-10,
                "{solver} sigma={sigma}: largest relative change {worst:e}"
            );
        }
    }
}

/// The covariance of `r` between the parameters `a` and `b`, by name.
fn entry(r: &FitResultSpec, a: &str, b: &str) -> f64 {
    let at = |key: &str| {
        let order = &r.covariance_param_order;
        order.iter().position(|k| k == key).expect("a free key")
    };
    r.covariance.as_ref().expect("covariance")[at(a)][at(b)]
}

/// At the same minimum VarPro reports the covariance of `lm`, entry by entry and by
/// name, with the squares of its own standard errors on the diagonal.
fn assert_covariance_of_lm(start: &FitGraphSpec, d: &MeasurementSpec, solver: &str) {
    let r = fit(start, vec![d.clone()], &options(solver)).expect(solver);
    let lm = fit(start, vec![d.clone()], &options("lm")).expect("lm");
    assert!(r.success && lm.success, "{solver}: {}", r.message);
    for a in &lm.covariance_param_order {
        let p = &r.parameters[a];
        assert_eq!(p.at_bound, lm.parameters[a].at_bound, "{solver} {a}");
        let square = p.stderr.map_or(0.0, |s| s * s);
        let diagonal = entry(&r, a, a);
        assert!(
            (diagonal - square).abs() <= 4.0 * f64::EPSILON * square,
            "{solver} {a}"
        );
        for b in &lm.covariance_param_order {
            let scale = (entry(&lm, a, a) * entry(&lm, b, b)).sqrt();
            let apart = (entry(&r, a, b) - entry(&lm, a, b)).abs();
            assert!(
                apart <= 1e-5 * scale,
                "{solver} {a}, {b}: {apart:e} of {scale:e}"
            );
        }
    }
}

#[test]
fn varpro_reports_the_covariance_of_lm() {
    for sigma in [true, false] {
        let (_, start, d) = xas(sigma);
        for solver in ["varpro", "auto"] {
            assert_covariance_of_lm(&start, &d, solver);
        }
    }
}

/// A parameter on a bound is held: its row and column are zero and the others are
/// conditional on it, as in `lm`.
#[test]
fn varpro_holds_a_parameter_on_a_bound_in_the_covariance() {
    let (_, mut start, d) = xas(true);
    let p = start.nodes[1].parameters.get_mut("sigma").expect("sigma");
    (p.value, p.min, p.max) = (0.6, 0.1, 0.7);
    assert_covariance_of_lm(&start, &d, "varpro");
    let r = fit(&start, vec![d], &options("varpro")).expect("varpro");
    assert!(r.parameters["g2.sigma"].at_bound.is_some());
    for key in &r.covariance_param_order {
        assert_eq!(entry(&r, "g2.sigma", key), 0.0, "{key}");
        assert_eq!(entry(&r, key, "g2.sigma"), 0.0, "{key}");
    }
}

/// The rows and columns of the parameters the data do not determine are `NaN`, those
/// of the others finite: here a peak a thousand units off the axis.
#[test]
fn varpro_marks_undetermined_parameters_in_the_covariance() {
    let peak = |id: &str, center: f64, sigma: f64| {
        let values = [("amplitude", 1.8), ("center", center), ("sigma", sigma)];
        node(id, ModelTypeStr::Gaussian, &values)
    };
    let x = grid(121, -6.0, 6.0);
    let y = x.iter().zip(noise(5, 121));
    let d = MeasurementSpec {
        schema_version: None,
        y: y.map(|(t, e)| 2.0 * (-0.5 * t * t).exp() + 0.01 * e)
            .collect(),
        x: vec![x],
        sigma: None,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    };
    let g = graph(vec![peak("a", 0.1, 0.9), peak("b", 1000.0, 1.0)]);
    let r = fit(&g, vec![d], &options("varpro")).expect("varpro");
    assert!(r.success, "{}", r.message);
    for a in &r.covariance_param_order {
        for b in &r.covariance_param_order {
            let determined = a.starts_with("a.") && b.starts_with("a.");
            assert_eq!(entry(&r, a, b).is_finite(), determined, "{a}, {b}");
        }
    }
}

/// Without a free parameter there is no covariance, on VarPro as on `lm`.
#[test]
fn a_fit_without_a_free_parameter_has_no_covariance() {
    let (_, mut g, d) = xas(true);
    let parameters = g.nodes.iter_mut().flat_map(|n| n.parameters.values_mut());
    parameters.for_each(|p| p.vary = false);
    for solver in ["lm", "varpro"] {
        let r = fit(&g, vec![d.clone()], &options(solver)).expect(solver);
        assert!(r.covariance.is_none(), "{solver}");
    }
}

/// The standard errors of a VarPro fit belong to the parameters they are
/// keyed by: the reference is a central-difference Jacobian built by name in
/// `free_keys` order, `Σ = (JᵀJ)⁻¹·(RSS/dof)`. Amplitude and centre errors
/// differ by about 2.6× here, so a permutation fails.
#[test]
fn varpro_stderr_is_not_permuted() {
    let n = 400usize;
    let x: Vec<f64> = (0..n).map(|i| 4.0 * i as f64 / (n - 1) as f64).collect();
    let mut seed = 12_345_u64;
    let y: Vec<f64> = x
        .iter()
        .map(|&xi| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let u = (seed >> 11) as f64 / (1_u64 << 53) as f64;
            5.0 * (-(xi - 2.0).powi(2) / (2.0 * 0.49)).exp() + 0.08 * (u - 0.5)
        })
        .collect();
    let g = graph(vec![node(
        "g0",
        ModelTypeStr::Gaussian,
        &[("amplitude", 1.0), ("center", 1.8), ("sigma", 0.5)],
    )]);
    let d = MeasurementSpec {
        schema_version: None,
        x: vec![x.clone()],
        y,
        sigma: None,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    };
    let r = fit(&g, vec![d], &options("varpro")).expect("varpro");
    let cg = CompiledGraph::compile(&g).expect("compile");
    assert_eq!(r.covariance_param_order, cg.free_keys);
    let base = flat(&r);
    let keys = &cg.free_keys;
    let mut j = nalgebra::DMatrix::<f64>::zeros(n, keys.len());
    for (col, key) in keys.iter().enumerate() {
        let v0 = base[key];
        let h = 1e-6 * v0.abs().max(1.0);
        let mut up = base.clone();
        up.insert(key.clone(), v0 + h);
        let mut dn = base.clone();
        dn.insert(key.clone(), v0 - h);
        let fu = evaluate_compiled(&cg, &up, &x).expect("eval up");
        let fd = evaluate_compiled(&cg, &dn, &x).expect("eval down");
        for row in 0..n {
            j[(row, col)] = (fu[row] - fd[row]) / (2.0 * h);
        }
    }
    let cov = (j.transpose() * &j).try_inverse().expect("invertible") * (r.chi2 / r.dof as f64);
    for (col, key) in keys.iter().enumerate() {
        let want = cov[(col, col)].sqrt();
        let got = r.parameters[key].stderr.expect("stderr");
        assert!(
            (got - want).abs() <= 1e-4 * want,
            "{key}: {got:e} vs {want:e}"
        );
    }
    let amp = r.parameters["g0.amplitude"].stderr.expect("amplitude");
    let ctr = r.parameters["g0.center"].stderr.expect("center");
    assert!(amp > ctr, "amplitude {amp} must exceed centre {ctr} here");
}

/// The standard errors of a fit are the same bits whatever the thread
/// count of the call.
#[test]
fn stderr_is_bit_identical_across_thread_counts() {
    let (_, start, d) = xas(true);
    for solver in ["lm", "varpro"] {
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .expect("pool");
            pool.install(|| fit(&start, vec![d.clone()], &options(solver)).expect("fit"))
        };
        let one = run(1);
        for threads in [2, 4] {
            let other = run(threads);
            for (k, p) in &one.parameters {
                assert_eq!(
                    p.stderr.map(f64::to_bits),
                    other.parameters[k].stderr.map(f64::to_bits),
                    "{solver} {threads} threads: {k}"
                );
            }
            assert_eq!(one.covariance, other.covariance, "{solver} {threads}");
        }
    }
}
