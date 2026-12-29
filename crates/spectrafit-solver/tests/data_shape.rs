//! Every fit entry point refuses data that do not fit together or do not fit
//! the graph before any solver runs, with one error for all solvers: `x` and
//! `y` of different lengths, and points with another number of coordinates than
//! the models read.

use serde_json::json;
use spectrafit_solver::{check_request, fit, fit_batch, fit_multistart};
use spectrafit_types::{CoreError, FitGraphSpec, FitOptionsSpec, MeasurementSpec};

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
    "irls:bisquare",
    "irls:cauchy",
    "varpro",
];

/// Models of one, two and three coordinates, as `(id, model type, parameters)`.
const LINE: Node = ("g", "gaussian", &["amplitude", "center", "sigma"]);
const MAP: Node = (
    "h",
    "gaussian2d",
    &["amplitude", "center_x", "center_y", "sigma_x", "sigma_y"],
);
const VOLUME: Node = (
    "n",
    "gaussian_nd",
    &[
        "amplitude",
        "center_0",
        "center_1",
        "center_2",
        "sigma_0",
        "sigma_1",
        "sigma_2",
    ],
);

type Node = (&'static str, &'static str, &'static [&'static str]);

/// A graph of `nodes`, every parameter free and started at 1.
fn graph(nodes: &[Node]) -> FitGraphSpec {
    let free = json!({"value": 1.0, "min": null, "max": null, "vary": true});
    let nodes: Vec<_> = nodes
        .iter()
        .map(|(id, model, names)| {
            let parameters: serde_json::Map<_, _> = names
                .iter()
                .map(|name| (name.to_string(), free.clone()))
                .collect();
            json!({"id": id, "model_type": model, "parameters": parameters})
        })
        .collect();
    serde_json::from_value(json!({"schema_version": "0.1", "nodes": nodes, "expr_edges": []}))
        .expect("graph")
}

/// `points` points with `dims` coordinates each, and `entries` values of `y`.
fn data(dims: usize, points: usize, entries: usize) -> MeasurementSpec {
    let axis: Vec<f64> = (0..points).map(|i| -3.0 + 0.1 * i as f64).collect();
    let y: Vec<f64> = (0..entries)
        .map(|i| 2.0 * (-0.5 * (-3.0 + 0.1 * i as f64).powi(2)).exp() + 0.01 * (i % 3) as f64)
        .collect();
    serde_json::from_value(json!({"x": vec![axis; dims], "y": y})).expect("data")
}

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.into(),
        ..FitOptionsSpec::default()
    }
}

fn assert_error(error: &CoreError, kind: &str, node: Option<&str>, message: &str) {
    assert_eq!((error.kind(), error.to_string().as_str()), (kind, message));
    let CoreError::Spec { node: named, .. } = error else {
        panic!("not a specification error: {error}");
    };
    assert_eq!(named.as_deref(), node);
}

/// The coordinates of the data are one below, at and one above those of the
/// model: only the equal number passes, whatever the solver.
#[test]
fn every_solver_refuses_data_of_another_dimension() {
    for (node, model_dims) in [(LINE, 1), (MAP, 2), (VOLUME, 3)] {
        let g = graph(&[node]);
        for data_dims in 1..=4 {
            let datasets = vec![data(data_dims, 60, 60)];
            if data_dims == model_dims {
                check_request(&g, &datasets, &options("lm")).expect("matching dimensions");
                continue;
            }
            let message = format!(
                "evaluation error: dimensionality mismatch: dataset 0 has {data_dims} \
                 coordinate(s) per point but node '{}' has n_dims={model_dims}",
                node.0
            );
            for solver in SOLVERS {
                let error = fit(&g, datasets.clone(), &options(solver))
                    .expect_err(&format!("{solver} fitted {data_dims}-D data"));
                assert_error(&error, "dimensionality_mismatch", Some(node.0), &message);
            }
        }
    }
}

/// Models of different dimensions in one graph are refused by every solver with
/// the error the evaluation gives, `global` and `varpro` included.
#[test]
fn every_solver_refuses_a_graph_of_mixed_dimensions() {
    let g = graph(&[LINE, MAP]);
    for dims in [1, 2] {
        for solver in SOLVERS {
            let error = fit(&g, vec![data(dims, 60, 60)], &options(solver)).expect_err(solver);
            assert_error(
                &error,
                "dimensionality_mismatch",
                Some("h"),
                "evaluation error: dimensionality mismatch: node 'g' has n_dims=1 \
                 but node 'h' has n_dims=2",
            );
        }
    }
}

/// The dataset at fault is named, also when the others fit.
#[test]
fn the_dataset_of_another_dimension_is_named() {
    let datasets = vec![data(1, 60, 60), data(2, 60, 60)];
    let error = fit(&graph(&[LINE]), datasets, &options("lm")).expect_err("a 2-D dataset");
    assert_error(
        &error,
        "dimensionality_mismatch",
        Some("g"),
        "evaluation error: dimensionality mismatch: dataset 1 has 2 coordinate(s) per point \
         but node 'g' has n_dims=1",
    );
}

/// `y` one shorter, one longer and empty, and `x` empty: each is refused by every
/// solver with both lengths. `varpro` used to ignore the surplus `y` and succeed.
#[test]
fn every_solver_refuses_unequal_lengths() {
    let g = graph(&[LINE]);
    for (points, entries) in [(60, 59), (60, 61), (60, 0), (0, 60), (1, 60)] {
        let message =
            format!("input error: dataset 1: x has {points} points but y has {entries} entries");
        for solver in SOLVERS {
            let datasets = vec![data(1, 60, 60), data(1, points, entries)];
            let error = fit(&g, datasets, &options(solver)).expect_err(solver);
            assert_error(&error, "shape_mismatch", None, &message);
        }
    }
}

/// Without any coordinate list `x` has no points.
#[test]
fn values_without_coordinates_are_refused() {
    let error = fit(&graph(&[LINE]), vec![data(0, 0, 3)], &options("lm")).expect_err("no x");
    assert_error(
        &error,
        "shape_mismatch",
        None,
        "input error: dataset 0: x has 0 points but y has 3 entries",
    );
}

/// Every coordinate list needs one entry per point, not only the first.
#[test]
fn a_short_second_coordinate_is_refused() {
    let mut d = data(2, 60, 60);
    d.x[1].pop();
    let error = fit(&graph(&[MAP]), vec![d], &options("lm")).expect_err("a short row");
    assert_error(
        &error,
        "shape_mismatch",
        None,
        "input error: dataset 0: x has 59 points but y has 60 entries",
    );
}

/// The lengths of `x` and `y` come before those of `sigma`, which is compared
/// with `y`.
#[test]
fn a_short_y_is_not_reported_as_a_long_sigma() {
    let mut d = data(1, 60, 59);
    d.sigma = Some(vec![1.0; 60]);
    let error = fit(&graph(&[LINE]), vec![d], &options("lm")).expect_err("a short y");
    assert_eq!(error.kind(), "shape_mismatch");
}

/// A batch refuses the item at fault and fits the others; a multi-start, whose
/// starts share the data, refuses the call.
#[test]
fn batch_refuses_the_item_and_multistart_the_call() {
    let g = graph(&[LINE]);
    let cases = [
        (data(2, 60, 60), "dimensionality_mismatch"),
        (data(1, 60, 59), "shape_mismatch"),
    ];
    for (bad, kind) in cases {
        let rows = fit_batch(&g, vec![data(1, 60, 60), bad.clone()], &options("trf"));
        assert!(rows[0].as_ref().expect("a fit").success);
        assert_eq!(rows[1].as_ref().expect_err("a bad item").kind(), kind);
        let error = fit_multistart(&g, &[vec![1.0; 3]], vec![bad], &options("trf"))
            .expect_err("a multistart");
        assert_eq!(error.kind(), kind);
    }
}

/// A dataset without points is refused beside others, whatever number of coordinate lists its empty
/// `x` has: there is nothing to compare, so no other error comes first.
#[test]
fn a_dataset_without_points_has_no_shape_to_refuse() {
    let g = graph(&[LINE]);
    for solver in SOLVERS {
        for dims in [0, 1, 2] {
            let both = vec![data(1, 60, 60), data(dims, 0, 0)];
            check_request(&g, &both, &options(solver)).expect("the shapes agree");
            let error = fit(&g, both, &options(solver)).expect_err("no points");
            assert_eq!(error.kind(), "empty_data", "{solver}");
        }
    }
}
