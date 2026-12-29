//! `jacobian_mode = "chunked"`: the same fit as with the whole Jacobian, or a typed refusal.

#[path = "common/requests.rs"]
mod requests;

use requests::{dataset, free, gaussian, graph, grid, held, in_pool, node, options, peak, Normal};
use spectrafit_solver::fit;
use spectrafit_types::{
    CoreError, ExprEdge, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec,
    ModelTypeStr, SpecErrorKind,
};

const PEAKS: [[f64; 3]; 5] = [
    [3.0, -4.0, 0.5],
    [1.5, -1.8, 0.7],
    [4.0, 0.3, 0.4],
    [2.0, 2.4, 0.9],
    [2.5, 5.0, 0.6],
];

/// Five Gaussians from starts 5 % off, and data of `n` points in `parts` datasets.
fn five_peaks(n: usize, parts: usize, sigma: bool) -> (FitGraphSpec, Vec<MeasurementSpec>) {
    let start = |[a, c, s]: [f64; 3]| [1.05 * a, c + 0.05, 1.05 * s];
    let nodes = PEAKS.iter().enumerate();
    let nodes = nodes.map(|(k, &p)| gaussian(&format!("g{k}"), None, start(p)));
    let mut noise = Normal(11);
    let level = |x: f64| if sigma { 0.05 + 0.01 * x.abs() } else { 0.05 };
    let one = |x: &[f64], noise: &mut Normal| {
        let curve = |x: f64| PEAKS.iter().map(|&p| peak(x, p)).sum::<f64>();
        let y = x
            .iter()
            .map(|&x| curve(x) + level(x) * noise.draw())
            .collect();
        let levels = sigma.then(|| x.iter().map(|&x| level(x)).collect());
        dataset(x.to_vec(), y, levels)
    };
    let x = grid(n, -8.0, 8.0);
    let data = x
        .chunks(n.div_ceil(parts))
        .map(|x| one(x, &mut noise))
        .collect();
    (graph(nodes.collect()), data)
}

fn close(a: f64, b: f64, rtol: f64) -> bool {
    (a - b).abs() <= rtol * a.abs().max(b.abs())
}

/// Values, standard errors and the statistics to `rtol`, verdicts exactly.
fn assert_same_fit(got: &FitResultSpec, want: &FitResultSpec, rtol: f64) {
    assert_eq!(
        got.success, want.success,
        "{} | {}",
        got.message, want.message
    );
    assert_eq!(got.dof, want.dof);
    assert_eq!(got.numerical_rank, want.numerical_rank);
    assert_eq!(got.warnings.len(), want.warnings.len());
    assert!(close(got.chi2, want.chi2, rtol));
    let kappa = |r: &FitResultSpec| r.condition_number.expect("a condition number");
    assert!(close(kappa(got), kappa(want), rtol));
    for (key, want) in &want.parameters {
        let got = &got.parameters[key];
        assert!(
            close(got.value, want.value, rtol),
            "{key}: {} {}",
            got.value,
            want.value
        );
        assert_eq!(got.stderr.is_some(), want.stderr.is_some(), "{key}");
        if let (Some(got), Some(want)) = (got.stderr, want.stderr) {
            assert!(close(got, want, rtol), "stderr of {key}: {got} {want}");
        }
    }
}

#[test]
fn five_peaks_in_100000_points_are_the_dense_fit() {
    let (graph, data) = five_peaks(100_000, 1, false);
    let run = |mode| fit(&graph, data.clone(), &options("lm", mode)).expect("a fit");
    let (dense, chunked) = (run("dense"), run("chunked"));
    assert!(dense.success, "{}", dense.message);
    assert_same_fit(&chunked, &dense, 1e-9);
}

#[test]
fn sigma_scales_bounds_ties_and_datasets_are_the_dense_fit() {
    let (mut graph, data) = five_peaks(30_000, 3, true);
    graph.expr_edges.push(ExprEdge {
        target_node: "g1".into(),
        target_param: "sigma".into(),
        expression: "1.4 * g0.sigma".into(),
    });
    let height = graph.nodes[2]
        .parameters
        .get_mut("amplitude")
        .expect("a height");
    (height.min, height.max, height.scale) = (0.0, 10.0, Some(4.0));
    // The bound the best value lies beyond.
    let width = graph.nodes[4].parameters.get_mut("sigma").expect("a width");
    (width.min, width.max) = (0.62, 2.0);
    for solver in ["lm", "trf"] {
        let run = |mode| fit(&graph, data.clone(), &options(solver, mode)).expect("a fit");
        let (dense, chunked) = (run("dense"), run("chunked"));
        assert!(dense.success, "{solver}: {}", dense.message);
        assert_eq!(chunked.covariance_param_order, dense.covariance_param_order);
        assert_same_fit(&chunked, &dense, 1e-8);
    }
}

#[test]
fn any_number_of_threads_gives_the_same_bits() {
    let (graph, data) = five_peaks(50_000, 1, true);
    let run = |threads| {
        let result = in_pool(threads, || {
            fit(&graph, data.clone(), &options("lm", "chunked"))
        });
        let result = result.expect("a fit");
        let parameters = result.parameters.values();
        let numbers = parameters.flat_map(|p| [p.value, p.stderr.expect("a standard error")]);
        let numbers = numbers.chain([result.chi2, result.condition_number.expect("a number")]);
        numbers.map(f64::to_bits).collect::<Vec<_>>()
    };
    let one = run(1);
    assert_eq!(run(2), one);
    assert_eq!(run(8), one);
}

/// A parameter without effect keeps its verdict: a peak outside the data beside one that is fitted, and alone.
#[test]
fn a_peak_outside_the_data_gets_the_verdict_of_the_dense_fit() {
    let (_, data) = five_peaks(9_000, 1, false);
    for nodes in [
        vec![
            gaussian("seen", None, PEAKS[2]),
            gaussian("lost", None, [1.0, 1e4, 0.5]),
        ],
        vec![gaussian("lost", None, [1.0, 1e4, 0.5])],
    ] {
        let graph = graph(nodes);
        let run = |mode| fit(&graph, data.clone(), &options("lm", mode)).expect("a fit");
        let (dense, chunked) = (run("dense"), run("chunked"));
        assert_eq!(
            chunked.success, dense.success,
            "{} | {}",
            chunked.message, dense.message
        );
        assert_eq!(chunked.termination, dense.termination);
        assert_eq!(chunked.numerical_rank, dense.numerical_rank);
        let kinds = |r: &FitResultSpec| r.warnings.iter().map(|w| w.kind).collect::<Vec<_>>();
        assert_eq!(kinds(&chunked), kinds(&dense));
        for (key, p) in &dense.parameters {
            assert_eq!(
                chunked.parameters[key].stderr.is_some(),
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
fn a_node_of_one_dataset_is_refused() {
    let (mut graph, data) = five_peaks(400, 2, false);
    graph.nodes[1].dataset_index = Some(1);
    let (kind, message) = refusal(&graph, data, &options("lm", "chunked"));
    assert_eq!(kind, SpecErrorKind::ChunkedUnsupportedScoped);
    assert!(message.contains("'g1'"), "{message}");
}

#[test]
fn a_step_from_singular_values_is_refused() {
    let (_, data) = five_peaks(400, 1, false);
    let line = |free_ones: usize| {
        let peaks = (0..14).map(|k| gaussian(&format!("g{k}"), None, [1.0, f64::from(k), 0.5]));
        let mut graph = graph(peaks.collect());
        for spec in graph
            .nodes
            .iter_mut()
            .flat_map(|n| n.parameters.values_mut())
            .skip(free_ones)
        {
            *spec = held(spec.value);
        }
        graph
    };
    let (kind, message) = refusal(&line(41), data.clone(), &options("lm", "chunked"));
    assert_eq!(kind, SpecErrorKind::ChunkedUnsupportedSvd);
    assert!(message.contains("41 free parameters"), "{message}");
    assert!(fit(&line(40), data, &options("lm", "chunked")).is_ok());
}

#[test]
fn what_needs_all_rows_is_refused() {
    let (graph, data) = five_peaks(400, 2, false);
    let base = options("lm", "chunked");
    let with = |change: &dyn Fn(&mut serde_json::Value)| {
        let mut json = serde_json::to_value(&base).expect("options are JSON");
        change(&mut json);
        serde_json::from_value::<FitOptionsSpec>(json).expect("options")
    };
    for (name, value) in [
        ("jacobian", serde_json::json!("finite_difference")),
        ("objective", serde_json::json!("poisson")),
        ("return_leverage", serde_json::json!(true)),
        ("return_jacobian", serde_json::json!(true)),
        ("ridge", serde_json::json!(0.1)),
        ("noise_scale", serde_json::json!("per_dataset")),
        ("solver", serde_json::json!("varpro")),
        ("solver", serde_json::json!("irls:huber")),
        ("solver", serde_json::json!("geodesic")),
        ("solver", serde_json::json!("lm-legacy")),
        ("solver", serde_json::json!("dogleg")),
        ("solver", serde_json::json!("newton-cg")),
        ("solver", serde_json::json!("global")),
        ("solver", serde_json::json!("nnls")),
    ] {
        let options = with(&|json| json[name] = value.clone());
        let (kind, message) = refusal(&graph, data.clone(), &options);
        assert_eq!(
            kind,
            SpecErrorKind::UnsupportedBySolver,
            "{name}={value}: {message}"
        );
        assert!(
            message.contains("jacobian_mode='chunked'"),
            "{name}={value}: {message}"
        );
    }
    let both_modes = |graph: &FitGraphSpec, data: &[MeasurementSpec], what: &str| {
        for mode in ["chunked", "block_arrow"] {
            let (kind, message) = refusal(graph, data.to_vec(), &options("lm", mode));
            assert_eq!(kind, SpecErrorKind::UnsupportedBySolver, "{message}");
            assert!(message.contains(what), "{mode}, {what}: {message}");
        }
    };
    let with_field = |name: &str, value: serde_json::Value| {
        let mut json = serde_json::to_value(&graph).expect("a graph is JSON");
        json[name] = value;
        serde_json::from_value::<FitGraphSpec>(json).expect("a graph")
    };
    let order = serde_json::json!([{"kind": "gap", "parameter": "g1.center", "reference": "g0.center",
        "min": 0.0, "max": null}]);
    both_modes(&with_field("relations", order), &data, "relations");
    let blur = serde_json::json!([{"id": "res", "kind": "broaden", "inputs": ["g0"], "kernel": "gaussian",
        "parameters": {"sigma": {"value": 0.2, "min": null, "max": null, "vary": true}}}]);
    both_modes(&with_field("operators", blur), &data, "operators");
    let mut correlated = data.clone();
    for ds in &mut correlated {
        let n = ds.y.len();
        let noise = serde_json::json!({"kind": "banded", "bandwidth": 1,
            "diagonals": [vec![0.0025; n], vec![0.001; n - 1]]});
        ds.noise = Some(serde_json::from_value(noise).expect("a covariance"));
    }
    both_modes(&graph, &correlated, "correlated noise");
    // One dataset with sigma and one without: the scale of the second is estimated.
    let mut mixed = data.clone();
    mixed[0].sigma = Some(vec![0.05; mixed[0].y.len()]);
    let (kind, _) = refusal(&graph, mixed, &base);
    assert_eq!(kind, SpecErrorKind::UnsupportedBySolver);
}

#[test]
fn auto_takes_a_solver_that_has_the_mode() {
    let (mut graph, data) = five_peaks(5_000, 1, false);
    let base = [("c", free(0.0))];
    graph
        .nodes
        .push(node("base", ModelTypeStr::Constant, None, &base));
    let run = |solver| fit(&graph, data.clone(), &options(solver, "chunked")).expect("a fit");
    let value = |r: &FitResultSpec| serde_json::to_string(&r.parameters).expect("JSON");
    assert_eq!(value(&run("auto")), value(&run("trf")));
}

/// A line far from the origin: the columns of slope and offset differ by a part in 1e6, and the condition number is that
/// of a matrix whose smallest singular value is 1e-12 of the largest. For 100000 points that is rounding, for
/// the two rows a factorisation leaves of them it would not be.
#[test]
fn the_limit_of_the_condition_number_counts_the_points() {
    let x = grid(100_000, 1e6 - 1.0, 1e6 + 1.0);
    let mut noise = Normal(3);
    let y = x
        .iter()
        .map(|x| 0.5 * (x - 1e6) + 2.0 + 0.05 * noise.draw());
    let data = dataset(x.clone(), y.collect(), None);
    let line = [("slope", free(0.4)), ("intercept", free(2.0 - 0.4e6))];
    let graph = graph(vec![node("line", ModelTypeStr::Linear, None, &line)]);
    for mode in ["dense", "chunked"] {
        let result = fit(&graph, vec![data.clone()], &options("lm", mode)).expect("a fit");
        assert_eq!(result.condition_number, None, "{mode}");
    }
}
