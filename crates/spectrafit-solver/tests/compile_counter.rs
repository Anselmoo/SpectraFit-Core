//! How often fits build the structure of a graph: once for all that differ in numbers only.

use std::collections::BTreeMap;

use spectrafit_graph::{CompiledGraph, CompiledGraphCache};
use spectrafit_solver::{fit, fit_batch, fit_multistart};
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
};

fn parameter(value: f64, min: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    }
}

fn peak(id: &str, center: f64, dataset_index: Option<usize>) -> ModelNodeSpec {
    let parameters = [
        ("amplitude", parameter(1.5, 0.0)),
        ("center", parameter(center, f64::NEG_INFINITY)),
        ("sigma", parameter(0.9, 0.05)),
    ];
    ModelNodeSpec {
        id: id.into(),
        model_type: ModelTypeStr::Gaussian,
        parameters: parameters.map(|(n, p)| (n.to_string(), p)).into(),
        dataset_index,
        shared: BTreeMap::new(),
        table: None,
    }
}

fn graph(nodes: Vec<ModelNodeSpec>) -> FitGraphSpec {
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        schema_version: "0.1".into(),
        nodes,
        expr_edges: vec![],
        derived: BTreeMap::new(),
        parameters: BTreeMap::new(),
    }
}

/// Two peaks at ±1.5 on 60 points, with a small deterministic disturbance.
fn data(height: f64) -> MeasurementSpec {
    let x: Vec<f64> = (0..60).map(|i| f64::from(i) * 0.1 - 3.0).collect();
    let at = |x: f64, c: f64| (-0.5 * ((x - c) / 0.7_f64).powi(2)).exp();
    let y = x
        .iter()
        .enumerate()
        .map(|(i, &x)| height * at(x, -1.5) + 1.2 * at(x, 1.5) + 0.01 * (i as f64 * 2.3).sin());
    let request = serde_json::json!({ "y": y.collect::<Vec<_>>(), "x": [x.clone()] });
    serde_json::from_value(request).expect("a measurement")
}

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.into(),
        max_iterations: 200,
        tolerance: 1e-10,
        seed: Some(7),
        ..Default::default()
    }
}

/// `cache` as the one of the thread for `work`, and how many structures it built meanwhile.
fn counted<T>(cache: &std::sync::Arc<CompiledGraphCache>, work: impl FnOnce() -> T) -> (T, usize) {
    let before = cache.compile_count();
    let out = cache.scope(work);
    (out, cache.compile_count() - before)
}

/// The variant `i` of `base`: another choice of free parameters and other bounds.
fn variant(base: &FitGraphSpec, i: usize) -> FitGraphSpec {
    let mut graph = base.clone();
    let parameters = graph
        .nodes
        .iter_mut()
        .flat_map(|n| n.parameters.values_mut());
    for (bit, p) in parameters.enumerate() {
        p.vary = bit == 0 || (i >> (bit - 1)) & 1 == 0;
        p.max = p.value + 1.0 + i as f64 / 50.0;
    }
    graph
}

#[test]
fn variants_share_one_compile() {
    let base = graph(vec![peak("b", -1.2, None), peak("a", 1.2, None)]);
    let cache = CompiledGraphCache::new();
    let mut masks = std::collections::HashSet::new();
    let ((), compile_count_delta) = counted(&cache, || {
        for i in 0..100 {
            let compiled = CompiledGraph::compile(&variant(&base, i)).expect("compiles");
            masks.insert(compiled.free_keys);
        }
    });
    assert_eq!(compile_count_delta, 1);
    assert_eq!(masks.len(), 32);

    // One gaussian more is another structure.
    let mut more = base.clone();
    more.nodes.push(peak("c", 0.0, None));
    let (compiled, compile_count_delta) = counted(&cache, || CompiledGraph::compile(&more));
    assert_eq!(compiled.expect("compiles").nodes.len(), 3);
    assert_eq!(compile_count_delta, 1);
    // Both stay known.
    let (_, compile_count_delta) = counted(&cache, || {
        (CompiledGraph::compile(&more), CompiledGraph::compile(&base))
    });
    assert_eq!(compile_count_delta, 0);
}

/// Whole fits too, whatever the solver does in between; and what a fit found before does not
/// change the next one.
#[test]
fn fits_of_variants_share_one_compile_and_keep_their_bits() {
    let base = graph(vec![peak("b", -1.2, None), peak("a", 1.2, None)]);
    let cache = CompiledGraphCache::new();
    let mut count = 0;
    for (i, solver) in [
        "lm",
        "trf",
        "geodesic",
        "irls:huber",
        "global",
        "varpro",
        "auto",
    ]
    .into_iter()
    .cycle()
    .take(28)
    .enumerate()
    {
        let mut graph = variant(&base, i);
        if solver == "varpro" {
            let parameters = graph
                .nodes
                .iter_mut()
                .flat_map(|n| n.parameters.values_mut());
            parameters.for_each(|p| p.vary = true);
        }
        let run = || fit(&graph, vec![data(2.0)], &options(solver)).expect("a result");
        let (kept, delta) = counted(&cache, run);
        let (alone, one) = counted(&CompiledGraphCache::new(), run);
        assert_eq!(one, 1, "{solver}");
        count += delta;
        let text = |r| serde_json::to_string(r).expect("JSON");
        assert_eq!(text(&kept), text(&alone), "{solver} {i}");
    }
    assert_eq!(count, 1);
}

/// A joint fit of 24 datasets with one peak each and a shared width.
#[test]
fn a_joint_fit_of_24_datasets_compiles_once() {
    let mut nodes: Vec<_> = (0..24)
        .flat_map(|i| {
            [(-1.2, "l"), (1.2, "r")].map(|(c, side)| peak(&format!("{side}{i}"), c, Some(i)))
        })
        .collect();
    for node in &mut nodes {
        node.parameters.remove("sigma");
        node.shared.insert("sigma".into(), "width".into());
    }
    let mut graph = graph(nodes);
    graph
        .parameters
        .insert("width".into(), parameter(0.9, 0.05));
    let datasets: Vec<_> = (0..24).map(|i| data(1.0 + f64::from(i) / 8.0)).collect();
    let cache = CompiledGraphCache::new();
    let run = || fit(&graph, datasets, &options("lm"));
    let (result, compile_count) = counted(&cache, run);
    let result = result.expect("a result");
    assert!(result.success, "{}", result.message);
    assert!((result.parameters["width"].value - 0.7).abs() < 0.01);
    assert_eq!(compile_count, 1);
}

/// The items of a batch and the starts of a multi-start run on other threads.
#[test]
fn a_batch_and_a_multi_start_compile_once() {
    let graph = graph(vec![peak("b", -1.2, None), peak("a", 1.2, None)]);
    let datasets: Vec<_> = (0..24).map(|i| data(1.0 + f64::from(i) / 8.0)).collect();
    let cache = CompiledGraphCache::new();
    let (rows, count) = counted(&cache, || fit_batch(&graph, datasets, &options("trf")));
    assert!(rows.iter().all(Result::is_ok));
    assert_eq!(count, 1);
    let starts: Vec<Vec<f64>> = (0..24)
        .map(|i| vec![1.0, 1.0 + f64::from(i) / 50.0, 0.8, 1.0, -1.2, 0.8])
        .collect();
    let run = || fit_multistart(&graph, &starts, vec![data(2.0)], &options("lm"));
    let (outcome, count) = counted(&cache, run);
    assert_eq!(outcome.expect("an outcome").rows.len(), 24);
    assert_eq!(count, 0);
}
