//! `fit_batch`: one independent fit per dataset, input order kept,
//! each item bitwise equal to a single `fit` call at pool sizes 1, 2 and 8, and
//! a bad item isolated as an error while the others succeed.

use std::collections::HashMap;

use spectrafit_solver::{fit, fit_batch};
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec,
};

fn param(value: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    }
}

fn node(id: &str, a: f64, c: f64, s: f64) -> ModelNodeSpec {
    let mut p = HashMap::new();
    p.insert("amplitude".to_string(), param(a));
    p.insert("center".to_string(), param(c));
    p.insert("sigma".to_string(), param(s));
    ModelNodeSpec {
        shared: Default::default(),
        id: id.to_string(),
        model_type: ModelTypeStr::Gaussian,
        dataset_index: None,
        parameters: p.into_iter().collect(),
        table: None,
    }
}

fn three_gaussian_graph() -> FitGraphSpec {
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![
            node("a", 4.0, -2.1, 0.6),
            node("b", 2.5, 0.2, 0.5),
            node("c", 3.0, 2.2, 0.7),
        ],
        expr_edges: vec![],
    }
}

fn options() -> FitOptionsSpec {
    FitOptionsSpec {
        schema_version: None,
        solver: "lm".to_string(),
        max_iterations: 200,
        tolerance: 1e-10,
        ..Default::default()
    }
}

fn gaussian(x: f64, a: f64, c: f64, s: f64) -> f64 {
    a * (-(x - c).powi(2) / (2.0 * s * s)).exp()
}

/// Deterministic pseudo-noise (no RNG crate): a fixed-seed LCG in [-0.5, 0.5).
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

/// Spectrum `seed` with `n` points; lengths differ between items on purpose.
fn dataset(seed: u64, n: usize) -> MeasurementSpec {
    let x: Vec<f64> = (0..n)
        .map(|i| -5.0 + 10.0 * i as f64 / (n - 1) as f64)
        .collect();
    let shift = 0.01 * seed as f64;
    let eps = noise(seed, n);
    let y = x
        .iter()
        .zip(&eps)
        .map(|(&xi, e)| {
            gaussian(xi, 5.0, -2.0 + shift, 0.5)
                + gaussian(xi, 3.0, 0.0 - shift, 0.6)
                + gaussian(xi, 4.0, 2.0 + shift, 0.8)
                + 0.02 * e
        })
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

/// Bit pattern of every fitted value, χ² and `n_iter`, keyed by parameter name.
fn digest(r: &FitResultSpec) -> Vec<(String, u64)> {
    let mut v: Vec<(String, u64)> = r
        .parameters
        .iter()
        .map(|(k, p)| (k.clone(), p.value.to_bits()))
        .collect();
    v.sort();
    v.push(("chi2".into(), r.chi2.to_bits()));
    v.push(("n_iter".into(), r.n_iter));
    v
}

/// Inside a `with_sequential` scope (the binding's `threads=1`) the items run
/// one after another on the calling thread, with the same bits and order.
#[test]
fn batch_in_a_sequential_scope_equals_single_fits_bitwise() {
    let graph = three_gaussian_graph();
    let data: Vec<MeasurementSpec> = (0..6u64)
        .map(|s| dataset(s, 300 + 37 * s as usize))
        .collect();
    let single: Vec<_> = data
        .iter()
        .map(|d| digest(&fit(&graph, vec![d.clone()], &options()).expect("single fit")))
        .collect();
    let batch = spectrafit_graph::with_sequential(|| fit_batch(&graph, data, &options()));
    let got: Vec<_> = batch
        .iter()
        .map(|r| digest(r.as_ref().expect("batch item")))
        .collect();
    assert_eq!(got, single);
}

#[test]
fn batch_equals_single_fits_bitwise_at_any_pool_size() {
    let graph = three_gaussian_graph();
    let data: Vec<MeasurementSpec> = (0..24u64)
        .map(|s| dataset(s, 300 + 37 * s as usize))
        .collect();
    let single: Vec<_> = data
        .iter()
        .map(|d| digest(&fit(&graph, vec![d.clone()], &options()).expect("single fit")))
        .collect();
    for n in [1usize, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("pool");
        let batch = pool.install(|| fit_batch(&graph, data.clone(), &options()));
        assert_eq!(batch.len(), data.len());
        let got: Vec<_> = batch
            .iter()
            .map(|r| digest(r.as_ref().expect("batch item")))
            .collect();
        assert_eq!(got, single, "pool size {n}");
    }
}

#[test]
fn batch_keeps_order_and_isolates_a_bad_item() {
    let graph = three_gaussian_graph();
    let mut data: Vec<MeasurementSpec> = (0..8u64).map(|s| dataset(s, 200)).collect();
    data[3].sigma = Some(vec![1.0; 5]); // σ length mismatch: must be an item error
    let out = fit_batch(&graph, data.clone(), &options());
    assert_eq!(out.len(), 8);
    assert!(out[3].is_err(), "item 3 must fail");
    for (i, r) in out.iter().enumerate() {
        if i == 3 {
            continue;
        }
        let want = fit(&graph, vec![data[i].clone()], &options()).expect("single fit");
        assert_eq!(
            digest(r.as_ref().expect("good item")),
            digest(&want),
            "item {i}"
        );
    }
}

/// The serialised result of every batch item is one and the same string at
/// pool sizes 1, 2 and 8, and equal to the single `fit` call's string: the
/// result maps serialise in key order.
#[test]
fn batch_raw_result_strings_are_equal_across_pool_sizes() {
    let graph = three_gaussian_graph();
    let data: Vec<MeasurementSpec> = (0..12u64)
        .map(|s| dataset(s, 200 + 29 * s as usize))
        .collect();
    let single: Vec<String> = data
        .iter()
        .map(|d| {
            let r = fit(&graph, vec![d.clone()], &options()).expect("single fit");
            serde_json::to_string(&r).expect("json")
        })
        .collect();
    for n in [1usize, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("pool");
        let raw: Vec<String> = pool
            .install(|| fit_batch(&graph, data.clone(), &options()))
            .iter()
            .map(|r| serde_json::to_string(r.as_ref().expect("batch item")).expect("json"))
            .collect();
        assert_eq!(raw, single, "pool size {n}");
    }
}

#[test]
fn empty_batch_returns_empty() {
    assert!(fit_batch(&three_gaussian_graph(), vec![], &options()).is_empty());
}

/// Every bit a fit reports per point or per parameter: values, stderr,
/// chi2, n_iter and the whole best-fit curve.
/// Parameter name with the bits of its value and stderr.
type ParamBits = (String, u64, Option<u64>);

/// Parameters, chi2 bits, n_iter and best-fit bits of one result.
type FullDigest = (Vec<ParamBits>, u64, u64, Vec<u64>);

fn full_digest(r: &FitResultSpec) -> FullDigest {
    let mut params: Vec<ParamBits> = r
        .parameters
        .iter()
        .map(|(k, p)| (k.clone(), p.value.to_bits(), p.stderr.map(f64::to_bits)))
        .collect();
    params.sort();
    let best_fit = r.best_fit.iter().map(|v| v.to_bits()).collect();
    (params, r.chi2.to_bits(), r.n_iter, best_fit)
}

/// One item large enough for the parallel branches of a single `fit`: with 3 nodes the
/// residual pass needs n * 3 >= 1.5e6 (n >= 500k) and n >= 512 * threads
/// (`executor.rs` `should_parallel`). The Jacobian of this graph, with one coordinate
/// and no ties, always runs on one thread.
/// Pool size 1 runs every pass serially, 2 and 8 split the residuals of the single fit into
/// blocks of points; all must agree bit for bit with each other and with the single `fit`.
#[test]
fn large_item_is_bitwise_equal_across_pool_sizes() {
    // Starts next to the generating values of `dataset(5, ..)` keep the
    // iteration count, and so the debug-build runtime, small.
    let graph = FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![
            node("a", 5.0, -1.95, 0.5),
            node("b", 3.0, -0.05, 0.6),
            node("c", 4.0, 2.05, 0.8),
        ],
        expr_edges: vec![],
    };
    let data = vec![dataset(5, 600_000), dataset(6, 400)];
    let single = full_digest(&fit(&graph, vec![data[0].clone()], &options()).expect("single fit"));
    for n in [1usize, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("pool");
        let batch = pool.install(|| fit_batch(&graph, data.clone(), &options()));
        let got = full_digest(batch[0].as_ref().expect("large item"));
        assert_eq!(got, single, "pool size {n}");
        assert!(batch[1].is_ok(), "small item, pool size {n}");
    }
}
