//! Every fit entry point refuses missing data before any solver runs, with one error for all solvers: no
//! dataset at all, a dataset without points, and a node of a dataset that does not exist.

use serde_json::json;
use spectrafit_solver::{describe, fit, fit_batch, fit_multistart, DataShape};
use spectrafit_types::{CoreError, FitGraphSpec, FitOptionsSpec, MeasurementSpec, NamedGraph};

const SOLVERS: &[&str] = &[
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "global",
    "auto",
    "irls:huber",
    "varpro",
];

/// A Gaussian `p` that belongs to `dataset`.
fn graph(dataset: Option<usize>) -> FitGraphSpec {
    let free = |value: f64| json!({"value": value, "min": null, "max": null, "vary": true});
    serde_json::from_value(
        json!({"schema_version": "0.1", "expr_edges": [], "nodes": [{
        "id": "p", "model_type": "gaussian", "dataset_index": dataset, "parameters": {
            "amplitude": free(1.5), "center": free(0.1), "sigma": free(1.1)}}]}),
    )
    .expect("graph")
}

fn data(points: usize) -> MeasurementSpec {
    let x: Vec<f64> = (0..points).map(|i| -3.0 + 0.2 * i as f64).collect();
    let y = x
        .iter()
        .map(|t| 2.0 * (-0.5 * t * t).exp() + 0.01 * (9.0 * t).cos());
    serde_json::from_value(json!({"y": y.collect::<Vec<_>>(), "x": [x]})).expect("data")
}

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.into(),
        seed: Some(1),
        ..FitOptionsSpec::default()
    }
}

/// The refusal of `graph` with datasets of `sizes` points, the same from both fits and from the plan.
fn refusal(graph: &FitGraphSpec, sizes: &[usize], solver: &str) -> Option<(&'static str, String)> {
    let datasets = || sizes.iter().map(|&n| data(n)).collect::<Vec<_>>();
    let told = |e: CoreError| (e.kind(), e.to_string());
    let one = fit(graph, datasets(), &options(solver)).err().map(told);
    let starts = vec![vec![1.5, 0.1, 1.1]];
    let many = fit_multistart(graph, &starts, datasets(), &options(solver));
    assert_eq!(many.err().map(told), one, "{solver}");
    let shape = DataShape {
        sizes,
        n_dims: Some(1),
        has_sigma: &vec![false; sizes.len()],
        has_noise: &[],
    };
    let named = NamedGraph {
        graph: graph.clone(),
        unknown_models: Vec::new(),
    };
    let plan = describe(&named, &shape, &options(solver)).expect("plan");
    let planned = plan.problems.first().map(|p| p.kind.clone());
    assert_eq!(planned.as_deref(), one.as_ref().map(|(kind, _)| *kind));
    one
}

#[test]
fn a_dataset_without_points_is_refused() {
    let named = |d: usize| {
        let text = format!(
            "input error: dataset {d}: it has no points, and a fit needs at least one in every dataset; check \
             how the data were read or cut, or leave this dataset out"
        );
        Some(("empty_data", text))
    };
    for solver in SOLVERS {
        for (sizes, empty) in [
            (&[0][..], 0),
            (&[0, 31], 0),
            (&[31, 0], 1),
            (&[31, 0, 0], 1),
        ] {
            assert_eq!(
                refusal(&graph(None), sizes, solver),
                named(empty),
                "{solver}"
            );
        }
        assert_eq!(refusal(&graph(None), &[31, 31], solver), None, "{solver}");
    }
    let constant: FitGraphSpec = serde_json::from_value(json!({"schema_version": "0.1", "nodes": [
        {"id": "c", "model_type": "constant", "parameters": {
            "c": {"value": 0.5, "min": null, "max": null, "vary": true}}}], "expr_edges": []}))
    .expect("graph");
    fit(&constant, vec![data(1)], &options("lm")).expect("one point is enough");
}

#[test]
fn no_dataset_at_all_is_refused() {
    for solver in SOLVERS {
        let (kind, message) = refusal(&graph(None), &[], solver).expect("refused");
        assert_eq!(kind, "shape_mismatch");
        assert_eq!(message, "input error: a fit needs at least one dataset");
    }
}

#[test]
fn a_node_of_a_dataset_that_does_not_exist_is_refused() {
    for solver in SOLVERS {
        for (n_datasets, index) in (1..4).flat_map(|n| (0..5).map(move |i| (n, i))) {
            let found = refusal(&graph(Some(index)), &vec![31; n_datasets], solver);
            let expected = (index >= n_datasets).then_some("dataset_index_out_of_range");
            assert_eq!(found.map(|(kind, _)| kind), expected, "{solver} {index}");
        }
    }
}

/// The error of an item names the item, not the only dataset of its fit.
#[test]
fn an_item_of_a_batch_is_named_by_its_number() {
    let items = vec![data(31), data(0), data(31), data(0)];
    let rows = fit_batch(&graph(None), items, &options("lm"));
    assert!(rows[0].is_ok() && rows[2].is_ok());
    for index in [1, 3] {
        let error = rows[index].as_ref().expect_err("no points");
        assert_eq!(error.kind(), "empty_data");
        let start = format!("input error: dataset {index}: it has no points");
        assert!(error.to_string().starts_with(&start), "{error}");
    }
}
