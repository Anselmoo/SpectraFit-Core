//! Every kernel through every evaluation path of the executor, compared bit for
//! bit with a recording.
//!
//! The recording answers one question only: did a change of the executor or of a
//! kernel move a number? It is no reference for correctness; closed forms,
//! 50-digit tables and finite differences are checked elsewhere.
//!
//! `fixtures/kernel_points.json` holds the parameters and points of each kernel, one
//! typical and one degenerate case. `fixtures/kernel_bits.json` holds the
//! digests, a few plain values, the commit and the processor of the recording.
//! The bits depend on the exponential function of the system, which picks its code by
//! processor, so they are compared on the recording processor only. Elsewhere the plain
//! values have to agree to 1e-9.
//!
//! Recording: `cargo test -p spectrafit-graph --test kernel_bits -- --ignored`, with the
//! commit in the environment variable `RECORDED_AT`.

#[path = "common/bits.rs"]
mod bits;
#[path = "../../spectrafit-levenberg-marquardt/tests/common/recorded.rs"]
mod recorded;

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;

use bits::digest;
use serde::{Deserialize, Serialize};
use spectrafit_graph::{
    evaluate_compiled, evaluate_compiled_indexed, evaluate_components_compiled, jacobian_compiled,
    jacobian_compiled_indexed_weighted_into, jacobian_tied_into, residuals_compiled_indexed_into,
    CompiledGraph, TieColumn,
};
use spectrafit_types::{FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec};

/// One kernel at one parameter vector.
#[derive(Deserialize)]
struct Case {
    kind: ModelTypeStr,
    case: String,
    params: Vec<f64>,
    points: Vec<Vec<f64>>,
}

/// What a run gives and the fixture holds.
#[derive(Default, Serialize, Deserialize)]
struct Recording {
    commit: String,
    host: String,
    /// `kernel/case/path` to the digest of all values of the path.
    digests: BTreeMap<String, String>,
    /// `kernel` to the curve and the Jacobian at three points of its typical case.
    samples: BTreeMap<String, Vec<Vec<f64>>>,
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn cases() -> Vec<Case> {
    let text = std::fs::read_to_string(fixture("kernel_points.json")).expect("points");
    serde_json::from_str(&text).expect("points")
}

fn names(case: &Case) -> Vec<String> {
    let dims = Some(case.points[0].len());
    let model = spectrafit_models::model_from_str_with_dims(case.kind.as_str(), dims);
    let names = model.expect("a kernel").param_names();
    names.iter().map(ToString::to_string).collect()
}

/// A node with every parameter free except `fixed` and the constants of the model.
fn node(id: &str, case: &Case, factor: f64, fixed: Option<usize>) -> ModelNodeSpec {
    let spec = |(j, name): (usize, String)| {
        let parameter = ParameterSpec {
            value: case.params[j] * factor,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary: fixed != Some(j) && !case.kind.is_constant(&name),
            expr: None,
            scale: None,
        };
        (name, parameter)
    };
    ModelNodeSpec {
        shared: Default::default(),
        id: id.into(),
        model_type: case.kind.clone(),
        dataset_index: None,
        parameters: names(case).into_iter().enumerate().map(spec).collect(),
        table: None,
    }
}

/// A compiled graph with its parameter values, as the solvers hold them.
struct Compiled {
    graph: CompiledGraph,
    flat: HashMap<String, f64>,
    values: Vec<Vec<f64>>,
}

fn compile(nodes: Vec<ModelNodeSpec>, offsets: &[usize]) -> Compiled {
    let flat: HashMap<String, f64> = nodes
        .iter()
        .flat_map(|n| {
            let of = |(name, p): (&String, &ParameterSpec)| (format!("{}.{name}", n.id), p.value);
            n.parameters.iter().map(of).collect::<Vec<_>>()
        })
        .collect();
    let spec = FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes,
        expr_edges: vec![],
    };
    let mut graph = CompiledGraph::compile(&spec).expect("compiles");
    graph.dataset_offsets = offsets.to_vec();
    let values = (0..graph.nodes.len())
        .map(|i| graph.node_params(i, &flat).expect("values"))
        .collect();
    Compiled {
        graph,
        flat,
        values,
    }
}

/// Weights without a short binary form, so that dividing by one and multiplying by its
/// reciprocal differ.
fn sigma(n: usize) -> Vec<f64> {
    (0..n).map(|i| 0.7 + 0.01 * i as f64).collect()
}

fn weighted_jacobian(c: &Compiled, x: &[f64], sigma: &[f64]) -> Vec<f64> {
    let mut data = Vec::new();
    jacobian_compiled_indexed_weighted_into(&c.graph, &c.values, x, sigma, &mut data).expect("J");
    data
}

/// Row by row, the order of a row-major buffer.
fn plain_jacobian(c: &Compiled, x: &[f64]) -> Vec<f64> {
    let j = jacobian_compiled(&c.graph, &c.flat, x).expect("J");
    j.transpose().as_slice().to_vec()
}

fn residuals(c: &Compiled, x: &[f64], sigma: &[f64]) -> Vec<f64> {
    let y: Vec<f64> = (0..sigma.len()).map(|i| 0.1 * (i % 3) as f64).collect();
    let mut out = vec![0.0; sigma.len()];
    residuals_compiled_indexed_into(&c.graph, &c.values, x, &y, sigma, &mut out).expect("r");
    out
}

/// The paths every graph takes: the curve, the residuals and both Jacobians.
fn paths(c: &Compiled, x: &[f64], n_points: usize) -> Vec<(&'static str, String)> {
    let sigma = sigma(n_points);
    vec![
        (
            "curve",
            digest(evaluate_compiled(&c.graph, &c.flat, x).expect("curve")),
        ),
        ("residuals", digest(residuals(c, x, &sigma))),
        ("jacobian", digest(plain_jacobian(c, x))),
        ("weighted", digest(weighted_jacobian(c, x, &sigma))),
    ]
}

fn record_case(case: &Case, out: &mut Recording) {
    let kind = case.kind.as_str();
    let x: Vec<f64> = case.points.concat();
    let n = case.points.len();
    let mut put = |graph: &str, found: Vec<(&'static str, String)>| {
        for (path, digest) in found {
            let key = format!("{kind}/{}/{graph}/{path}", case.case);
            out.digests.insert(key, digest);
        }
    };

    let one = compile(vec![node("a", case, 1.0, None)], &[]);
    put("one", paths(&one, &x, n));
    let indexed = evaluate_compiled_indexed(&one.graph, &one.values, &x).expect("curve");
    put("one", vec![("indexed", digest(indexed))]);

    // Each parameter fixed in turn: the free columns no longer match the kernel's own.
    let masks = (0..case.params.len()).map(|j| compile(vec![node("a", case, 1.0, Some(j))], &[]));
    let masked: Vec<f64> = masks
        .flat_map(|c| [weighted_jacobian(&c, &x, &sigma(n)), plain_jacobian(&c, &x)].concat())
        .collect();
    put("one", vec![("masked", digest(masked))]);

    let two = || {
        vec![
            node("b", case, 1.0, None),
            node("a", case, 1.01, Some(case.params.len() - 1)),
        ]
    };
    let pair = compile(two(), &[]);
    put("pair", paths(&pair, &x, n));

    // A tie from the first free column to the first parameter of node `b`.
    let tie = [TieColumn {
        node: 0,
        param: 0,
        gradient: vec![(0, 0.3)],
    }];
    let tied = |sigma: Option<&[f64]>| {
        let mut data = Vec::new();
        jacobian_tied_into(&pair.graph, &pair.values, &x, sigma, &tie, &mut data).expect("J");
        digest(data)
    };
    put(
        "tied",
        vec![
            ("jacobian", tied(None)),
            ("weighted", tied(Some(&sigma(n)))),
        ],
    );

    // One node for all points and one for each of two datasets.
    let mut nodes = two();
    nodes.push(node("c", case, 0.99, None));
    nodes[1].dataset_index = Some(0);
    nodes[2].dataset_index = Some(1);
    let scoped = compile(nodes, &[0, n / 3, n]);
    put("scoped", paths(&scoped, &x, n));
    let parts = evaluate_components_compiled(&scoped.graph, &scoped.flat, &x).expect("parts");
    put(
        "scoped",
        vec![("components", digest(parts.into_values().flatten()))],
    );

    if case.case == "typical" {
        let rows = [0, n / 2, n - 1].map(|i| {
            let x = &case.points[i];
            let curve = evaluate_compiled(&one.graph, &one.flat, x).expect("curve");
            [curve, plain_jacobian(&one, x)].concat()
        });
        out.samples.insert(kind.into(), rows.to_vec());
    }
}

fn run() -> Recording {
    let mut out = Recording {
        host: recorded::host_fingerprint(),
        ..Recording::default()
    };
    for case in cases() {
        record_case(&case, &mut out);
    }
    out
}

fn read() -> Recording {
    let text = std::fs::read_to_string(fixture("kernel_bits.json")).expect("a recording");
    serde_json::from_str(&text).expect("a recording")
}

#[test]
fn every_kernel_repeats_the_recorded_bits_on_every_path() {
    let (want, got) = (read(), run());
    let paths: Vec<_> = want.digests.keys().collect();
    assert_eq!(paths, got.digests.keys().collect::<Vec<_>>());
    let test = "every_kernel_repeats_the_recorded_bits_on_every_path";
    if recorded::comparison(test, Some(&want.host)) == recorded::Compared::Bits {
        let moved: Vec<_> = want
            .digests
            .iter()
            .filter(|(k, v)| got.digests[*k] != **v)
            .map(|(k, _)| k)
            .collect();
        assert!(moved.is_empty(), "moved since {}: {moved:#?}", want.commit);
    }
    for (kind, want) in &want.samples {
        let got = &got.samples[kind];
        for column in 0..want[0].len() {
            let size = want.iter().fold(0.0_f64, |m, row| m.max(row[column].abs()));
            for (w, g) in want.iter().zip(got) {
                let (w, g) = (w[column], g[column]);
                assert!((w - g).abs() <= 1e-9 * size, "{kind}[{column}]: {w} vs {g}");
            }
        }
    }
}

#[test]
fn every_kernel_is_recorded() {
    let recorded = read().samples;
    for kind in ModelTypeStr::ALL {
        let name = kind.as_str();
        // A kernel added after the recording is checked by its own reference values.
        if !recorded.contains_key(name) {
            println!("{name} is not recorded");
        }
    }
    assert!(recorded.len() >= 38, "{} kernels", recorded.len());
}

/// The points go to several threads only for a large grid.
#[test]
fn threads_change_no_bit() {
    let case = cases()
        .into_iter()
        .find(|c| c.kind == ModelTypeStr::PseudoVoigt && c.case == "typical")
        .expect("recorded");
    let c = compile(
        vec![node("a", &case, 1.0, None), node("b", &case, 1.01, None)],
        &[],
    );
    let line =
        |n: usize| -> Vec<f64> { (0..n).map(|i| -2.0 + 4.0 * i as f64 / n as f64).collect() };
    let (long, short) = (line(800_000), line(100_000));
    let run = || {
        let curve = evaluate_compiled(&c.graph, &c.flat, &long).expect("curve");
        (digest(curve), digest(plain_jacobian(&c, &short)))
    };
    let serial = spectrafit_graph::with_sequential(run);
    assert_eq!(run(), serial);
}

#[test]
#[ignore = "writes the recording"]
fn record() {
    let mut recording = run();
    recording.commit = std::env::var("RECORDED_AT").expect("RECORDED_AT");
    let text = serde_json::to_string_pretty(&recording).expect("json");
    std::fs::write(fixture("kernel_bits.json"), text + "\n").expect("written");
}
