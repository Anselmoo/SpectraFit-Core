//! The start of a shift by the residual sum of the curve, and the batch that uses it.

use std::collections::BTreeMap;

use spectrafit_solver::{fit, fit_batch, fit_batch_aligned};
use spectrafit_types::{
    BudgetSpec, CoreError, ExprEdge, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec,
    ModelNodeSpec, ModelTypeStr, ParameterSpec, TableSpec,
};

const STEP: f64 = 0.1;

fn parameter(value: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    }
}

fn signal(x: f64) -> f64 {
    (-0.5 * (x - 4.0).powi(2)).exp() + 0.4 * (-0.5 * ((x - 9.0) / 0.6).powi(2)).exp()
}

/// The signal on a table from -2 to 17.
fn graph() -> FitGraphSpec {
    let x: Vec<f64> = (-20..=170).map(|i| f64::from(i) * STEP).collect();
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        schema_version: "0.2".into(),
        nodes: vec![ModelNodeSpec {
            id: "r".into(),
            model_type: ModelTypeStr::Reference,
            parameters: BTreeMap::from([
                ("amplitude".to_owned(), parameter(1.0)),
                ("shift".to_owned(), parameter(0.0)),
            ]),
            dataset_index: None,
            shared: BTreeMap::new(),
            table: Some(TableSpec {
                y: x.iter().map(|x| signal(*x)).collect(),
                x,
                extrapolate: false,
            }),
        }],
        expr_edges: Vec::new(),
        derived: Default::default(),
        parameters: BTreeMap::new(),
    }
}

/// 151 points from 0 to 15.
fn scan(shift: f64, height: f64) -> MeasurementSpec {
    let x: Vec<f64> = (0..=150).map(|i| f64::from(i) * STEP).collect();
    MeasurementSpec {
        y: x.iter().map(|x| height * signal(x - shift)).collect(),
        x: vec![x],
        schema_version: None,
        sigma: None,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

/// One evaluation: the fit ends where it starts.
fn start_only() -> FitOptionsSpec {
    FitOptionsSpec {
        budget: Some(BudgetSpec {
            max_nfev: Some(1),
            max_iter: None,
        }),
        ..Default::default()
    }
}

fn start(graph: &FitGraphSpec, scan: MeasurementSpec) -> [f64; 2] {
    let mut items = fit_batch_aligned(graph, "r", vec![scan], &start_only()).unwrap();
    values(&items.remove(0).unwrap())
}

fn values(result: &FitResultSpec) -> [f64; 2] {
    ["r.shift", "r.amplitude"].map(|key| result.parameters[key].value)
}

#[test]
fn the_start_is_the_top_of_the_correlation() {
    for shift in [-1.73, -0.04, 0.0, 0.05, 1.31] {
        let [found, height] = start(&graph(), scan(shift, 7.0));
        assert!(
            (found - shift).abs() <= 0.1 * STEP,
            "{shift}: starts at {found}"
        );
        assert!((height - 7.0).abs() <= 0.1, "{shift}: height {height}");
    }
}

/// A shift outside the bounds is not looked at, and a fixed or tied height is not touched.
#[test]
fn the_request_limits_the_start() {
    let mut limited = graph();
    let parameters = &mut limited.nodes[0].parameters;
    parameters.get_mut("shift").unwrap().max = 0.5;
    parameters.get_mut("amplitude").unwrap().vary = false;
    assert_eq!(start(&limited, scan(1.31, 7.0)), [0.5, 1.0]);
}

/// A shared shift and a shared height get the same start as those of the node itself.
#[test]
fn a_shared_parameter_starts_like_an_own_one() {
    let mut shared = graph();
    for (name, id) in [("shift", "offset"), ("amplitude", "height")] {
        let own = shared.nodes[0].parameters.remove(name).expect(name);
        shared.parameters.insert(id.into(), own);
        shared.nodes[0].shared.insert(name.into(), id.into());
    }
    let result = |options: &FitOptionsSpec| {
        let mut items =
            fit_batch_aligned(&shared, "r", vec![scan(1.31, 7.0)], options).expect("a batch");
        let result = items.remove(0).expect("a result");
        ["offset", "height"].map(|key| result.parameters[key].value)
    };
    assert_eq!(result(&start_only()), start(&graph(), scan(1.31, 7.0)));
    let [shift, height] = result(&FitOptionsSpec::default());
    assert!((shift - 1.31).abs() < 1e-3 && (height - 7.0).abs() < 0.01);

    shared.parameters.get_mut("offset").expect("offset").vary = false;
    assert!(fit_batch_aligned(&shared, "r", vec![], &start_only()).is_err());
}

/// A masked spike does not count, and one that is used does.
#[test]
fn masked_points_do_not_count() {
    let mut spoiled = scan(1.31, 1.0);
    spoiled.y[5] = 1e3;
    assert!((start(&graph(), spoiled.clone())[0] - 1.31).abs() > STEP);
    spoiled.mask = Some((0..spoiled.y.len()).map(|i| i == 5).collect());
    assert!((start(&graph(), spoiled)[0] - 1.31).abs() <= 0.1 * STEP);
}

/// Nothing to match: the values of the request stay.
#[test]
fn a_constant_scan_starts_at_the_stated_values() {
    let mut flat = scan(0.0, 1.0);
    flat.y.fill(3.0);
    assert_eq!(start(&graph(), flat), [0.0, 1.0]);
}

/// Every item is the single fit from its start, at any pool size.
#[test]
fn a_batch_gives_the_same_bits_in_any_pool() {
    let scans: Vec<_> = (0..12)
        .map(|i| scan(0.13 * f64::from(i) - 0.7, 2.0))
        .collect();
    let bits = |results: Vec<Result<FitResultSpec, CoreError>>| -> Vec<[u64; 2]> {
        let results = results.into_iter().map(|r| values(&r.unwrap()));
        results.map(|v| v.map(f64::to_bits)).collect()
    };
    let options = FitOptionsSpec::default();
    let single: Vec<_> = scans
        .iter()
        .flat_map(|s| bits(fit_batch_aligned(&graph(), "r", vec![s.clone()], &options).unwrap()))
        .collect();
    for threads in [1, 2, 8] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
        let pool = pool.unwrap();
        let batch = pool.install(|| fit_batch_aligned(&graph(), "r", scans.clone(), &options));
        assert_eq!(bits(batch.unwrap()), single, "{threads} threads");
    }
    // Without a node to move it is the plain batch, whose items start at the graph.
    let plain = fit_batch(&graph(), scans[..1].to_vec(), &options).remove(0);
    let alone = fit(&graph(), scans[..1].to_vec(), &options).unwrap();
    assert_eq!(values(&plain.unwrap()), values(&alone));
}

#[test]
fn only_a_reference_with_a_free_shift_can_be_moved() {
    let refused = |graph: &FitGraphSpec, node: &str| {
        let error = fit_batch_aligned(graph, node, vec![scan(0.0, 1.0)], &start_only());
        assert_eq!(error.expect_err("a refusal").kind(), "invalid_option");
    };
    refused(&graph(), "other");
    let mut fixed = graph();
    fixed.nodes[0].parameters.get_mut("shift").unwrap().vary = false;
    refused(&fixed, "r");
    let mut tied = graph();
    tied.expr_edges = vec![ExprEdge {
        target_node: "r".into(),
        target_param: "shift".into(),
        expression: "0.1 * r.amplitude".into(),
    }];
    refused(&tied, "r");
}
