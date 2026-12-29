//! `jacobian_mode = "block_arrow"`: a joint fit with parameters of each dataset and shared ones is the dense fit, on any
//! number of threads, or a typed refusal.

#[path = "common/requests.rs"]
mod requests;

use requests::{global_fit, in_pool, options};
use spectrafit_solver::fit;
use spectrafit_types::{
    CoreError, ExprEdge, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec,
    SpecErrorKind,
};

fn close(a: f64, b: f64, rtol: f64) -> bool {
    (a - b).abs() <= rtol * a.abs().max(b.abs())
}

fn covariance(result: &FitResultSpec) -> Vec<f64> {
    let rows = result.covariance.as_ref().expect("a covariance");
    rows.iter().flatten().copied().collect()
}

/// Values and covariance as the block elimination has to reproduce them, everything else that a verdict hangs on exactly.
fn assert_same_fit(got: &FitResultSpec, want: &FitResultSpec) {
    assert!(want.success, "{}", want.message);
    assert_eq!(got.success, want.success, "{}", got.message);
    assert_eq!(
        (got.dof, got.numerical_rank),
        (want.dof, want.numerical_rank)
    );
    assert_eq!(got.warnings.len(), want.warnings.len());
    for (key, want) in &want.parameters {
        let got = &got.parameters[key];
        assert!(
            close(got.value, want.value, 1e-9),
            "{key}: {} {}",
            got.value,
            want.value
        );
        assert_eq!(got.at_bound, want.at_bound, "{key}");
        assert_eq!(got.stderr.is_some(), want.stderr.is_some(), "{key}");
    }
    assert_eq!(got.covariance_param_order, want.covariance_param_order);
    let (got_cov, want_cov) = (covariance(got), covariance(want));
    let norm = |v: &mut dyn Iterator<Item = f64>| v.map(|x| x * x).sum::<f64>().sqrt();
    let off = norm(&mut got_cov.iter().zip(&want_cov).map(|(a, b)| a - b));
    let size = norm(&mut want_cov.iter().copied());
    assert!(off <= 1e-8 * size, "covariance: {:e}", off / size);
    let kappa = |r: &FitResultSpec| r.condition_number.expect("a condition number");
    assert!(close(kappa(got), kappa(want), 1e-8));
}

#[test]
fn block_arrow_fit_matches_dense() {
    let (graph, data) = global_fit(20, 300);
    let run = |mode| fit(&graph, data.clone(), &options("lm", mode)).expect("a fit");
    let (dense, blocks) = (run("dense"), run("block_arrow"));
    assert_eq!(dense.covariance_param_order.len(), 110);
    assert_same_fit(&blocks, &dense);
}

#[test]
fn block_arrow_fit_has_the_same_bits_on_any_number_of_threads() {
    let (graph, data) = global_fit(20, 300);
    let run = |threads| {
        let result = in_pool(threads, || {
            fit(&graph, data.clone(), &options("lm", "block_arrow"))
        });
        let result = result.expect("a fit");
        let values = result.parameters.values().map(|p| p.value);
        let numbers = values.chain(covariance(&result)).chain([result.chi2]);
        numbers.map(f64::to_bits).collect::<Vec<_>>()
    };
    let one = run(1);
    assert_eq!(run(2), one);
    assert_eq!(run(8), one);
}

/// Datasets of very different length, one longer than a chunk and one shorter than its number of parameters, noise
/// levels, scales, a mask and an active bound.
#[test]
fn uneven_datasets_bounds_and_scales_are_the_dense_fit() {
    let (mut graph, mut data) = global_fit(4, 9_000);
    for (ds, (step, points)) in data
        .iter_mut()
        .zip([(1, 9_000), (225, 40), (18, 500), (225, 4)])
    {
        let thin = |v: &[f64]| {
            v.iter()
                .step_by(step)
                .take(points)
                .copied()
                .collect::<Vec<_>>()
        };
        (ds.x, ds.y) = (vec![thin(&ds.x[0])], thin(&ds.y));
        ds.sigma = Some(
            (0..ds.y.len())
                .map(|i| 0.02 + 0.001 * (i % 5) as f64)
                .collect(),
        );
    }
    data[2].mask = Some((0..data[2].y.len()).map(|i| i % 11 == 0).collect());
    for node in &mut graph.nodes {
        match node.id.as_str() {
            // Four points at the end of the axis say nothing about a peak.
            "own3" => node.parameters.values_mut().for_each(|p| p.vary = false),
            "own1" => {
                let width = node.parameters.get_mut("sigma").expect("a width");
                (width.min, width.max, width.value) = (0.75, 3.0, 0.9);
            }
            "all0" => {
                let height = node.parameters.get_mut("amplitude").expect("a height");
                (height.min, height.max, height.scale) = (0.0, 10.0, Some(8.0));
            }
            _ => {}
        }
    }
    for solver in ["lm", "trf"] {
        let run = |mode| fit(&graph, data.clone(), &options(solver, mode)).expect("a fit");
        let (dense, blocks) = (run("dense"), run("block_arrow"));
        assert!(
            dense.parameters["own1.sigma"].at_bound.is_some(),
            "{solver}"
        );
        assert_same_fit(&blocks, &dense);
    }
}

/// The verdicts of a fit whose data say nothing about some parameter, and of one in which they say nothing about any.
#[test]
fn a_peak_outside_the_data_gets_the_verdict_of_the_dense_fit() {
    let (mut one_lost, data) = global_fit(3, 300);
    let away = |graph: &mut FitGraphSpec, ids: &[&str]| {
        for node in graph.nodes.iter_mut().filter(|n| ids.contains(&&*n.id)) {
            node.parameters.get_mut("center").expect("a center").value = 1e4;
        }
    };
    away(&mut one_lost, &["own1"]);
    let mut all_lost = one_lost.clone();
    all_lost
        .nodes
        .retain(|n| ["all0", "own1"].contains(&&*n.id));
    away(&mut all_lost, &["all0"]);
    for graph in [one_lost, all_lost] {
        let run = |mode| fit(&graph, data.clone(), &options("lm", mode)).expect("a fit");
        let (dense, blocks) = (run("dense"), run("block_arrow"));
        assert_eq!(
            blocks.success, dense.success,
            "{} | {}",
            blocks.message, dense.message
        );
        assert_eq!(blocks.termination, dense.termination);
        assert_eq!(blocks.numerical_rank, dense.numerical_rank);
        let kinds = |r: &FitResultSpec| r.warnings.iter().map(|w| w.kind).collect::<Vec<_>>();
        assert_eq!(kinds(&blocks), kinds(&dense));
        for (key, p) in &dense.parameters {
            assert_eq!(
                blocks.parameters[key].stderr.is_some(),
                p.stderr.is_some(),
                "{key}"
            );
        }
    }
}

fn refusal(
    graph: &FitGraphSpec,
    data: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
) -> (SpecErrorKind, String) {
    match fit(graph, data, options) {
        Err(CoreError::Spec { kind, message, .. }) => (kind, message),
        other => panic!("expected a refusal, got {other:?}"),
    }
}

#[test]
fn a_graph_that_is_no_arrow_is_refused() {
    let (graph, data) = global_fit(3, 100);
    let blocks = options("lm", "block_arrow");

    let mut tied = graph.clone();
    tied.expr_edges.push(ExprEdge {
        target_node: "own1".into(),
        target_param: "sigma".into(),
        expression: "own0.sigma".into(),
    });
    let (kind, message) = refusal(&tied, data.clone(), &blocks);
    assert_eq!(kind, SpecErrorKind::BlockArrowUnsupported);
    assert!(message.contains("ties"), "{message}");

    let mut shared_only = graph.clone();
    shared_only.nodes.retain(|n| n.dataset_index.is_none());
    let (kind, _) = refusal(&shared_only, data.clone(), &blocks);
    assert_eq!(kind, SpecErrorKind::BlockArrowUnsupported);

    let mut one = graph.clone();
    one.nodes.retain(|n| n.dataset_index.is_none_or(|d| d == 0));
    let (kind, _) = refusal(&one, data[..1].to_vec(), &blocks);
    assert_eq!(kind, SpecErrorKind::BlockArrowUnsupported);

    let mut outside = graph;
    outside.nodes[5].dataset_index = Some(7);
    let (kind, _) = refusal(&outside, data, &blocks);
    assert_eq!(kind, SpecErrorKind::DatasetIndexOutOfRange);
}
