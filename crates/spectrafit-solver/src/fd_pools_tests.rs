//! The finite-difference Jacobian does not depend on the number of threads.
//!
//! The recording in `tests/fixtures/fd_jacobian.json` was made with an earlier version, where one
//! thread evaluated one column after the other. It holds a digest of every column and of a whole
//! fit. The bits hold on the recording processor. On another one a row of the Jacobian agrees to
//! the accuracy of the differences, and the numbers of threads agree with each other bit for bit.
//!
//! Recording: `cargo test -p spectrafit-solver --lib record_fd_jacobian -- --ignored`, with the commit in
//! the environment variable `RECORDED_AT`.

#[path = "../../spectrafit-graph/tests/common/bits.rs"]
mod bits;

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use spectrafit_graph::CompiledGraph;
use spectrafit_types::noise::Whitening;
use spectrafit_types::{
    ExprEdge, FitGraphSpec, FitOptionsSpec, JacobianMode, MeasurementSpec, ModelNodeSpec,
    ModelTypeStr, NoiseSpec, ParameterSpec,
};

use crate::allocation_tests::five_ties;
use crate::jacobian_mode_tests::{
    data_for, fixture as kernel, flat_params, kinds, problem, single_node_graph,
};
use crate::lm_problem::LmProblem;
use crate::recorded;

/// The numbers of threads every result is compared at.
const POOLS: [usize; 3] = [1, 2, 8];
const POINTS: usize = 2000;
/// The free parameter with `Parameter.scale = 10`.
const SCALED: &str = "p0.amplitude";
/// The free parameter that starts on its upper bound.
const ON_BOUND: &str = "p1.sigma";
/// The row of the Jacobian that is recorded as plain numbers.
const ROW: usize = 700;

#[derive(Serialize, Deserialize)]
struct Recording {
    commit: String,
    host: String,
    /// A digest of every column of the Jacobian at the start.
    columns: Vec<String>,
    row: Vec<f64>,
    /// A digest of the fit with finite differences.
    fit: String,
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fd_jacobian.json")
}

/// A number in `[-1, 1)` from the seed `i` (SplitMix64).
fn noise(i: u64) -> f64 {
    let mut z = i.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
}

/// Ten peaks, five of them with a tied parameter: 25 free parameters.
fn ten_peaks() -> FitGraphSpec {
    let nodes = (0..10_u64).map(|k| {
        let values = [
            ("amplitude", 3.0 + noise(3 * k)),
            ("center", 2.0 * k as f64 + 0.3 * noise(3 * k + 1)),
            ("sigma", 0.5 + 0.1 * noise(3 * k + 2)),
        ];
        let id = format!("p{k}");
        let parameter = |(name, value): (&str, f64)| {
            let key = format!("{id}.{name}");
            let spec = ParameterSpec {
                value,
                min: f64::NEG_INFINITY,
                max: if key == ON_BOUND {
                    value
                } else {
                    f64::INFINITY
                },
                vary: true,
                expr: None,
                scale: (key == SCALED).then_some(10.0),
            };
            (name.to_string(), spec)
        };
        ModelNodeSpec {
            shared: Default::default(),
            id: id.clone(),
            model_type: match k % 2 {
                0 => ModelTypeStr::Gaussian,
                _ => ModelTypeStr::Lorentzian,
            },
            dataset_index: None,
            parameters: values.into_iter().map(parameter).collect(),
            table: None,
        }
    });
    let tie = |node: &str, param: &str, expression: &str| ExprEdge {
        target_node: node.into(),
        target_param: param.into(),
        expression: expression.into(),
    };
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: nodes.collect(),
        expr_edges: vec![
            tie("p5", "sigma", "p0.sigma"),
            tie("p6", "sigma", "1.2 * p1.sigma"),
            tie("p7", "amplitude", "0.5 * p2.amplitude + 0.1"),
            tie("p8", "center", "p3.center + 10"),
            tie("p9", "sigma", "sqrt(p4.sigma * p0.sigma)"),
        ],
    }
}

fn axis() -> Vec<f64> {
    (0..POINTS)
        .map(|i| -2.0 + 22.0 * i as f64 / (POINTS - 1) as f64)
        .collect()
}

/// Noise around a curve near the one of [`ten_peaks`].
fn data() -> MeasurementSpec {
    let x = axis();
    let near = |x: f64, k: u64| {
        let (height, center) = (3.2 + noise(3 * k), 2.0 * k as f64 + 0.3 * noise(3 * k + 1));
        height * (-(x - center - 0.05).powi(2) / 0.5).exp()
    };
    let y = x.iter().enumerate().map(|(i, &x)| {
        let curve: f64 = (0..10).map(|k| near(x, k)).sum();
        curve + 0.05 * noise(1000 + i as u64)
    });
    MeasurementSpec {
        schema_version: None,
        y: y.collect(),
        x: vec![x],
        sigma: Some((0..POINTS).map(|i| 0.05 + 1e-5 * i as f64).collect()),
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

/// The problem of `graph`, with the scales and bounds of its parameters.
fn problem_of<'a>(
    graph: &FitGraphSpec,
    cg: &'a CompiledGraph,
    data: &MeasurementSpec,
) -> LmProblem<'a> {
    let spec = |key: &String| {
        let (node, name) = key.split_once('.').expect("node.parameter");
        let node = graph.nodes.iter().find(|n| n.id == node).expect("a node");
        &node.parameters[name]
    };
    let free = &cg.free_keys;
    let bounds = free.iter().map(|k| (spec(k).min, spec(k).max)).collect();
    let scales = free.iter().map(|k| spec(k).scale.unwrap_or(1.0)).collect();
    let sigma = data.sigma.clone().expect("sigma");
    problem(
        cg,
        &flat_params(graph),
        (bounds, scales),
        (data.x[0].clone(), data.y.clone(), sigma),
        JacobianMode::FiniteDifference,
    )
}

fn in_pool<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
    pool.build().expect("a pool").install(work)
}

fn bits_of(values: &[f64]) -> Vec<u64> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The Jacobian of the fixture, which leaves the parameters and the buffers of the nodes as they were.
fn jacobian(threads: usize) -> Vec<f64> {
    in_pool(threads, || {
        let graph = ten_peaks();
        let cg = CompiledGraph::compile(&graph).expect("compiles");
        assert_eq!((cg.free_keys.len(), cg.tied_plan.len()), (25, 5));
        let p = problem_of(&graph, &cg, &data());
        let state = |p: &LmProblem| {
            let bufs: Vec<_> = p.node_param_bufs.iter().map(|b| bits_of(b)).collect();
            (bits_of(p.params.as_slice()), bufs)
        };
        let before = state(&p);
        let mut out = Vec::new();
        p.fd_weighted_jacobian_rowmajor(&mut out).expect("jacobian");
        assert_eq!(state(&p), before, "{threads} threads");
        out
    })
}

/// A digest of every number of a whole fit with finite differences.
fn fit_digest(threads: usize) -> String {
    let options = FitOptionsSpec {
        solver: "lm".into(),
        max_iterations: 100,
        tolerance: 1e-8,
        jacobian: JacobianMode::FiniteDifference,
        ..Default::default()
    };
    let result = in_pool(threads, || crate::fit(&ten_peaks(), vec![data()], &options));
    let result = result.expect("a fit");
    assert!(result.success, "{:?}", result.message);
    assert!(result.n_iter > 2);
    let mut parameters: Vec<_> = result.parameters.iter().collect();
    parameters.sort_by_key(|(key, _)| (*key).clone());
    let of_parameters = parameters
        .iter()
        .flat_map(|(_, p)| [p.value, p.stderr.unwrap_or(f64::NAN)]);
    let rest = [
        result.chi2,
        result.n_iter as f64,
        result.n_func_evals.expect("counted") as f64,
    ];
    bits::digest(of_parameters.chain(rest).chain(result.best_fit.clone()))
}

fn columns(jacobian: &[f64]) -> Vec<String> {
    (0..25)
        .map(|k| bits::digest(jacobian.iter().skip(k).step_by(25).copied()))
        .collect()
}

fn recording() -> Recording {
    let text = std::fs::read_to_string(fixture()).expect("a recording");
    serde_json::from_str(&text).expect("a recording")
}

#[test]
fn fd_jacobian_bitwise_across_pools() {
    let want = recording();
    let serial = jacobian(1);
    assert_eq!(serial.len(), POINTS * 25);
    for threads in POOLS {
        let got = jacobian(threads);
        assert_eq!(bits_of(&got), bits_of(&serial), "{threads} threads");
    }
    let compared = recorded::comparison("fd_jacobian_bitwise_across_pools", Some(&want.host));
    if compared == recorded::Compared::Bits {
        assert_eq!(columns(&serial), want.columns);
    }
    let row = &serial[ROW * 25..(ROW + 1) * 25];
    assert_eq!(want.row.len(), row.len());
    for (k, (w, g)) in want.row.iter().zip(row).enumerate() {
        assert!((w - g).abs() <= 1e-5 * w.abs().max(1.0), "{k}: {w} vs {g}");
    }
}

#[test]
fn a_tied_fit_with_finite_differences_is_bitwise_equal_across_pools() {
    let want = recording();
    let serial = fit_digest(1);
    for threads in POOLS {
        assert_eq!(fit_digest(threads), serial, "{threads} threads");
    }
    let test = "a_tied_fit_with_finite_differences_is_bitwise_equal_across_pools";
    if recorded::comparison(test, Some(&want.host)) == recorded::Compared::Bits {
        assert_eq!(serial, want.fit);
    }
}

/// The columns are shared out over the threads of the pool where the work pays for it, and over none in a
/// sequential scope, as inside of a batch.
#[test]
fn the_columns_are_shared_out_over_the_pool() {
    let threads_used = |points: usize| {
        let graph = ten_peaks();
        let cg = CompiledGraph::compile(&graph).expect("compiles");
        let mut data = data();
        data.x[0].truncate(points);
        data.y.truncate(points);
        data.sigma.as_mut().expect("sigma").truncate(points);
        let p = problem_of(&graph, &cg, &data);
        p.fd_weighted_jacobian_rowmajor(&mut Vec::new())
            .expect("jacobian");
        let used = p.tie_scratch.borrow().workers.len();
        used
    };
    for threads in POOLS {
        assert_eq!(in_pool(threads, || threads_used(POINTS)), threads);
        assert_eq!(in_pool(threads, || threads_used(100)), 1);
        let sequential = in_pool(threads, || {
            spectrafit_graph::with_sequential(|| threads_used(POINTS))
        });
        assert_eq!(sequential, 1);
    }
    assert_eq!(
        in_pool(32, || threads_used(POINTS)),
        25,
        "one thread per column"
    );
}

/// The Jacobian of `p`, the tie it names, the error of a model it records, and the state of the
/// problem after it.
type Found = (Vec<u64>, Option<String>, Option<String>, Vec<Vec<u64>>);

fn found(p: &LmProblem, threads: usize) -> Found {
    let mut out = Vec::new();
    *p.outside_table.borrow_mut() = None;
    let tie = p.fd_jacobian_on(threads, &mut out).expect("jacobian");
    let outside = p.outside_table.borrow().as_ref().map(ToString::to_string);
    let bufs = p.node_param_bufs.iter().map(|b| bits_of(b)).collect();
    (bits_of(&out), tie.map(|t| t.to_string()), outside, bufs)
}

/// The rounds with 1, 2, 3 and 8 columns at a time agree.
fn assert_equal_on_all_threads(p: &LmProblem, what: &str) -> Found {
    let one = found(p, 1);
    for threads in [2, 3, 8] {
        assert_eq!(found(p, threads), one, "{what}, {threads} threads");
    }
    one
}

/// Every kernel, with a scale, correlated noise, and one parameter that cannot move.
#[test]
fn every_kernel_has_the_same_columns_on_every_number_of_threads() {
    for kind in kinds() {
        let fx = kernel(kind);
        let graph = single_node_graph(kind, &fx.params);
        let cg = CompiledGraph::compile(&graph).expect("compiles");
        let flat = flat_params(&graph);
        let (y, sigma) = data_for(&cg, &flat, &fx.x);
        let n = cg.free_keys.len();
        let mut bounds = vec![(f64::NEG_INFINITY, f64::INFINITY); n];
        let fixed = flat[&cg.free_keys[n - 1]];
        bounds[n - 1] = (fixed, fixed);
        let mut measured = data();
        measured.sigma = None;
        measured.noise = Some(NoiseSpec::Banded {
            bandwidth: 1,
            diagonals: vec![vec![1.0; y.len()], vec![0.3; y.len() - 1]],
        });
        measured.y.clone_from(&y);
        let settings = (bounds, vec![0.3; n]);
        let data = (fx.x.clone(), y, sigma);
        let mut p = problem(&cg, &flat, settings, data, JacobianMode::FiniteDifference);
        p.whitening = Whitening::of(&[measured]);
        assert!(p.whitening.is_some());
        assert_equal_on_all_threads(&p, &format!("{kind:?}"));
    }
}

/// Ties that fail on one side or on both, and a table that is left on both sides: the first tie and
/// the last model without a value are reported, as by one thread.
#[test]
fn a_column_without_a_value_is_reported_the_same_on_every_number_of_threads() {
    let mut graph = five_ties();
    graph.expr_edges[0].expression = "sqrt(0 - (b.center - 0.5) ^ 2)".into();
    graph.expr_edges[1].expression = "sqrt(a.sigma - 0.5)".into();
    graph.expr_edges[2].expression = "sqrt(0 - (a.center + 1) ^ 2)".into();
    graph.expr_edges[3].expression = "a.center + 3".into();
    graph.expr_edges[4].expression = "a.amplitude".into();
    let cg = CompiledGraph::compile(&graph).expect("compiles");
    let n = cg.free_keys.len();
    let x: Vec<f64> = (0..50).map(|i| 0.1 * f64::from(i) - 2.0).collect();
    let free = (vec![(f64::NEG_INFINITY, f64::INFINITY); n], vec![1.0; n]);
    let data = (x, vec![0.0; 50], vec![1.0; 50]);
    let p = problem(
        &cg,
        &flat_params(&graph),
        free,
        data,
        JacobianMode::FiniteDifference,
    );
    let (_, tie, outside, _) = assert_equal_on_all_threads(&p, "ties");
    let tie = tie.expect("a tie without a value");
    let first = cg.free_keys.iter().find(|k| k.ends_with("center"));
    assert_eq!(first.expect("a center"), "a.center");
    assert!(tie.contains("c.sigma"), "{tie}");
    assert_eq!(outside, None);

    let kind = ModelTypeStr::Reference;
    let mut graph = single_node_graph(&kind, &[("amplitude", 2.0), ("shift", 0.0)]);
    let mut second = graph.nodes[0].clone();
    second.id = "other".into();
    graph.nodes.push(second);
    let cg = CompiledGraph::compile(&graph).expect("compiles");
    let x: Vec<f64> = (-20..=20).map(|i| 0.4 * f64::from(i)).collect();
    let n = x.len();
    let free = (vec![(f64::NEG_INFINITY, f64::INFINITY); 4], vec![1.0; 4]);
    let data = (x, vec![0.0; n], vec![1.0; n]);
    let p = problem(
        &cg,
        &flat_params(&graph),
        free,
        data,
        JacobianMode::FiniteDifference,
    );
    let (_, tie, outside, _) = assert_equal_on_all_threads(&p, "tables");
    assert_eq!(tie, None);
    let outside = outside.expect("a table without a value");
    assert!(outside.contains("other"), "{outside}");
}

#[test]
#[ignore = "writes the recording"]
fn record_fd_jacobian() {
    let jacobian = jacobian(1);
    let recording = Recording {
        commit: std::env::var("RECORDED_AT").expect("RECORDED_AT"),
        host: recorded::host_fingerprint(),
        columns: columns(&jacobian),
        row: jacobian[ROW * 25..(ROW + 1) * 25].to_vec(),
        fit: fit_digest(1),
    };
    let text = serde_json::to_string_pretty(&recording).expect("json");
    std::fs::write(fixture(), text + "\n").expect("written");
}
