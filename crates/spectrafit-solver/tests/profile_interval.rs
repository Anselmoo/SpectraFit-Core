//! Intervals from the profile of χ²: equal to `value ± t · stderr` for a linear model, and on the
//! limit of χ² for any other.

use serde_json::{json, Value};
use spectrafit_solver::{
    chi2_ppf, fit, profile_interval, t_ppf, ProfileEnd, ProfileInterval, SolverError,
};
use spectrafit_types::{
    CoreError, FitGraphSpec, FitOptionsSpec, MeasurementSpec, NoiseScaleMode, ObjectiveKind,
    SpecErrorKind,
};

const N: usize = 61;

fn parameter(value: f64, vary: bool, min: Option<f64>, max: Option<f64>) -> Value {
    json!({"value": value, "min": min, "max": max, "vary": vary})
}

fn free(value: f64) -> Value {
    parameter(value, true, None, None)
}

fn graph(nodes: Value) -> FitGraphSpec {
    let spec = json!({"schema_version": "0.1", "nodes": nodes, "expr_edges": []});
    serde_json::from_value(spec).expect("a graph")
}

/// A peak of fixed shape on a line: linear in all three free parameters.
fn linear_graph() -> FitGraphSpec {
    graph(json!([
        {"id": "g", "model_type": "gaussian", "parameters": {
            "amplitude": free(1.0),
            "center": parameter(3.0, false, None, None),
            "sigma": parameter(0.6, false, None, None)}},
        {"id": "bg", "model_type": "linear", "parameters": {
            "slope": free(0.0), "intercept": free(0.0)}},
    ]))
}

/// A peak whose height and width are free.
fn peak_graph(amplitude: Value, sigma: Value) -> FitGraphSpec {
    graph(json!([{"id": "g", "model_type": "gaussian", "parameters": {
        "amplitude": amplitude, "center": parameter(3.0, false, None, None), "sigma": sigma}}]))
}

fn data(curve: impl Fn(f64) -> f64, noise: f64, with_sigma: bool) -> MeasurementSpec {
    let x: Vec<f64> = (0..N).map(|i| 0.1 * i as f64).collect();
    let y = x.iter().enumerate();
    let y = y.map(|(i, &x)| curve(x) + noise * (i as f64 * 2.399).sin());
    MeasurementSpec {
        schema_version: None,
        y: y.collect(),
        sigma: with_sigma.then(|| {
            (0..N)
                .map(|i| noise * (0.6 + 0.2 * (i % 3) as f64))
                .collect()
        }),
        x: vec![x],
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

fn gauss(x: f64, sigma: f64) -> f64 {
    (-0.5 * ((x - 3.0) / sigma).powi(2)).exp()
}

fn options() -> FitOptionsSpec {
    FitOptionsSpec {
        solver: "trf".into(),
        ..Default::default()
    }
}

/// Counts of 3, 5, 4 and 8 around a constant `c`: the deviance rises from its minimum at 5 by
/// `8 (c − 5 + 5 ln(5/c))`. Solved in 40 digits for the rise at 0.6827.
#[test]
fn the_interval_of_a_mean_count() {
    let constant = graph(json!([{"id": "b", "model_type": "constant",
        "parameters": {"c": free(1.0)}}]));
    let mut counts = data(|_| 0.0, 0.0, false);
    counts.x[0].truncate(4);
    counts.y = vec![3.0, 5.0, 4.0, 8.0];
    let options = FitOptionsSpec {
        objective: ObjectiveKind::Poisson,
        ..options()
    };
    let got = profile_interval(&constant, &[counts], &options, "b.c", 0.6827).expect("one");
    let (low, high) = ends(&got);
    assert!((low - 3.963_678_854_212_912).abs() < 1e-6, "{low}");
    assert!((high - 6.202_902_523_473_263).abs() < 1e-6, "{high}");
}

fn ends(interval: &ProfileInterval) -> (f64, f64) {
    match (interval.lower, interval.upper) {
        (ProfileEnd::At(low), ProfileEnd::At(high)) => (low, high),
        other => panic!("open or at a bound: {other:?}"),
    }
}

#[test]
fn profile_interval_equals_wald_on_linear_model() {
    let curve = |x: f64| 2.0 * gauss(x, 0.6) + 0.3 * x + 1.0;
    for with_sigma in [true, false] {
        let data = data(curve, 0.05, with_sigma);
        for level in [0.6827, 0.95, 0.999] {
            let result = fit(&linear_graph(), vec![data.clone()], &options()).expect("fits");
            // The same variance and distribution: known sigma, or the residual variance and t.
            let quantile = if with_sigma {
                chi2_ppf(level, 1.0).sqrt()
            } else {
                t_ppf(0.5 * (1.0 + level), (N - 3) as f64)
            };
            for key in ["g.amplitude", "bg.slope", "bg.intercept"] {
                let got = profile_interval(
                    &linear_graph(),
                    std::slice::from_ref(&data),
                    &options(),
                    key,
                    level,
                );
                let (low, high) = ends(&got.expect("an interval"));
                let fitted = &result.parameters[key];
                let half = quantile * fitted.stderr.expect("a standard error");
                assert!((low - (fitted.value - half)).abs() <= 1e-6, "{key} {level}");
                assert!(
                    (high - (fitted.value + half)).abs() <= 1e-6,
                    "{key} {level}"
                );
                assert!(half > 1e-3, "the comparison says something");
            }
        }
    }
}

/// The straight line has a closed form that needs neither the covariance nor a fit.
#[test]
fn the_interval_of_a_slope_has_the_closed_form() {
    let line = graph(json!([{"id": "l", "model_type": "linear", "parameters": {
        "slope": free(0.0), "intercept": free(0.0)}}]));
    let data = data(|x| 0.3 * x + 1.0, 0.05, false);
    let (x, y) = (&data.x[0], &data.y);
    let n = N as f64;
    let mean = |v: &[f64]| v.iter().sum::<f64>() / n;
    let (mx, my) = (mean(x), mean(y));
    let sxx: f64 = x.iter().map(|x| (x - mx).powi(2)).sum();
    let sxy: f64 = x.iter().zip(y).map(|(x, y)| (x - mx) * (y - my)).sum();
    let slope = sxy / sxx;
    let rss: f64 = x
        .iter()
        .zip(y)
        .map(|(x, y)| (y - my - slope * (x - mx)).powi(2))
        .sum();
    // The 0.975 quantile of t with 59 degrees of freedom, from SciPy.
    let half = 2.0009953780882688 * (rss / (n - 2.0) / sxx).sqrt();
    let got = profile_interval(
        &line,
        std::slice::from_ref(&data),
        &options(),
        "l.slope",
        0.95,
    );
    let (low, high) = ends(&got.expect("an interval"));
    assert!((low - (slope - half)).abs() < 1e-9, "{low}");
    assert!((high - (slope + half)).abs() < 1e-9, "{high}");
}

/// For a given width the best height is a ratio of two sums, so the profile over the width is known.
#[test]
fn the_ends_of_a_width_lie_on_the_limit_of_chi2() {
    let data = data(|x| 2.0 * gauss(x, 0.6), 0.6, true);
    let sigma = data.sigma.clone().expect("given");
    let chi2 = |width: f64| {
        let sum = |f: &dyn Fn(f64, f64) -> f64| -> f64 {
            let points = data.x[0].iter().zip(&data.y).zip(&sigma);
            points.map(|((&x, &y), s)| f(x, y) / (s * s)).sum()
        };
        let height = sum(&|x, y| y * gauss(x, width)) / sum(&|x, _| gauss(x, width).powi(2));
        sum(&|x, y| (y - height * gauss(x, width)).powi(2))
    };
    let graph = peak_graph(free(1.5), parameter(0.7, true, Some(0.01), None));
    for solver in ["trf", "lm", "auto"] {
        let options = FitOptionsSpec {
            solver: solver.into(),
            ..Default::default()
        };
        let got = profile_interval(
            &graph,
            std::slice::from_ref(&data),
            &options,
            "g.sigma",
            0.95,
        );
        let got = got.expect("an interval");
        let (low, high) = ends(&got);
        let limit = chi2(got.value) + 3.841_458_820_694_124;
        assert!((got.chi2_rise - 3.841_458_820_694_124).abs() < 1e-11);
        for end in [low, high] {
            assert!((chi2(end) - limit).abs() < 1e-5, "{solver}: {end}");
        }
        assert!(low < got.value && got.value < high);
        // A width has more room above.
        assert!(high - got.value > 1.05 * (got.value - low), "{got:?}");
    }
}

#[test]
fn an_end_can_be_a_bound_or_missing() {
    let data = data(|x| 2.0 * gauss(x, 0.6), 0.6, true);
    let bounded = peak_graph(free(1.5), parameter(0.6, true, Some(0.55), Some(5.0)));
    let one = |graph: &FitGraphSpec, key: &str, level: f64| {
        profile_interval(graph, std::slice::from_ref(&data), &options(), key, level)
            .expect("an interval")
    };
    let got = one(&bounded, "g.sigma", 0.99);
    assert_eq!(got.lower, ProfileEnd::Bound(0.55));
    assert!(matches!(got.upper, ProfileEnd::At(_)));

    // The data show little of the curvature of a wide peak: a flat line, which is a peak of any large
    // width, is not worse by the limit.
    let hardly_bent = self::data(|x| 2.0 * gauss(x, 8.0), 0.3, true);
    let wide = peak_graph(free(1.9), parameter(6.0, true, Some(0.5), None));
    let got = profile_interval(&wide, &[hardly_bent], &options(), "g.sigma", 0.95);
    let got = got.expect("an interval");
    assert!(matches!(got.lower, ProfileEnd::At(_)), "{got:?}");
    assert_eq!(got.upper, ProfileEnd::Open, "{got:?}");
}

#[test]
fn a_shared_parameter_and_one_of_an_operator_have_an_interval() {
    let shared: FitGraphSpec = serde_json::from_value(json!({
        "schema_version": "0.2",
        "nodes": [
            {"id": "a", "model_type": "gaussian", "shared": {"sigma": "width"}, "parameters": {
                "amplitude": free(1.8), "center": free(1.9)}},
            {"id": "b", "model_type": "gaussian", "shared": {"sigma": "width"}, "parameters": {
                "amplitude": free(1.2), "center": free(4.1)}},
        ],
        "expr_edges": [],
        "parameters": {"width": free(0.5)},
    }))
    .expect("a graph");
    let broadened: FitGraphSpec = serde_json::from_value(json!({
        "schema_version": "0.2",
        "nodes": [{"id": "g", "model_type": "gaussian", "parameters": {
            "amplitude": free(1.8), "center": free(3.1), "sigma": parameter(0.4, false, None, None)}}],
        "expr_edges": [],
        "operators": [{"id": "r", "kind": "broaden", "inputs": ["g"], "kernel": "gaussian",
            "parameters": {"sigma": parameter(0.4, true, Some(0.05), Some(2.0))}}],
    }))
    .expect("a graph");
    let two = |x: f64| 2.0 * gauss(x + 1.0, 0.4) + 1.0 * gauss(x - 1.0, 0.4);
    let one = |x: f64| 2.0 * gauss(x, 0.6);
    for (graph, key, data) in [
        (shared, "width", data(two, 0.02, true)),
        (broadened, "r.sigma", data(one, 0.02, true)),
    ] {
        let result = fit(&graph, vec![data.clone()], &options()).expect("fits");
        let stderr = result.parameters[key].stderr.expect("a standard error");
        let got = profile_interval(&graph, &[data], &options(), key, 0.6827).expect("an interval");
        let (low, high) = ends(&got);
        // Little noise: nearly one standard error to each side.
        assert!(((got.value - low) / stderr - 1.0).abs() < 0.03, "{key}");
        assert!(((high - got.value) / stderr - 1.0).abs() < 0.03, "{key}");
    }
}

#[test]
fn unusable_requests_are_refused_by_kind() {
    let kind = |graph: &FitGraphSpec, key: &str, options: &FitOptionsSpec, level: f64, sigma| {
        let data = data(|x| 2.0 * gauss(x, 0.6), 0.05, sigma);
        match profile_interval(graph, &[data], options, key, level) {
            Err(CoreError::Spec { kind, .. }) => kind,
            other => panic!("not refused as a request: {other:?}"),
        }
    };
    let graph = linear_graph();
    let with = |solver: &str| FitOptionsSpec {
        solver: solver.into(),
        ..Default::default()
    };
    for level in [0.0, 1.0, -0.5, f64::NAN] {
        let got = kind(&graph, "bg.slope", &options(), level, true);
        assert_eq!(got, SpecErrorKind::InvalidOption);
    }
    for key in ["g.center", "g.nothing", "slope", ""] {
        let got = kind(&graph, key, &options(), 0.95, true);
        assert_eq!(got, SpecErrorKind::UnknownParameter, "{key}");
    }
    for solver in ["irls", "irls:cauchy", "global"] {
        let got = kind(&graph, "bg.slope", &with(solver), 0.95, true);
        assert_eq!(got, SpecErrorKind::UnsupportedBySolver);
    }
    let per_dataset = FitOptionsSpec {
        noise_scale: NoiseScaleMode::PerDataset,
        ..options()
    };
    // A noise level per dataset, estimated for all or for the one without sigma.
    let pair = |second: bool| [false, second].map(|sigma| data(|x| x, 0.05, sigma));
    for (data, options) in [(pair(false), &per_dataset), (pair(true), &options())] {
        match profile_interval(&graph, &data, options, "bg.slope", 0.95) {
            Err(CoreError::Spec { kind, .. }) => assert_eq!(kind, SpecErrorKind::InvalidOption),
            other => panic!("not refused as a request: {other:?}"),
        }
    }
    let message = CoreError::from(SolverError::NotFree("g.center".into())).to_string();
    assert!(message.contains("'g.center' is not a free parameter"));
}

/// `nnls` is exact for a linear model, so it gives the same ends, and a bound at 0 is one of them.
#[test]
fn profile_interval_with_the_solver_for_linear_models() {
    let data = data(|x| 0.02 * gauss(x, 0.6) + 0.3 * x + 1.0, 0.05, true);
    let nnls = FitOptionsSpec {
        solver: "nnls".into(),
        ..Default::default()
    };
    let mut graph = linear_graph();
    let interval = |graph: &FitGraphSpec, options: &FitOptionsSpec| {
        profile_interval(
            graph,
            std::slice::from_ref(&data),
            options,
            "g.amplitude",
            0.95,
        )
        .expect("an interval")
    };
    let (exact, iterated) = (interval(&graph, &nnls), interval(&graph, &options()));
    let ((low, high), (l, h)) = (ends(&exact), ends(&iterated));
    assert!((low - l).abs() < 1e-6 && (high - h).abs() < 1e-6);
    assert!(low < 0.0 && exact.value > 0.0);
    let height = graph.nodes[0].parameters.get_mut("amplitude");
    height.expect("a height").min = 0.0;
    assert_eq!(interval(&graph, &nnls).lower, ProfileEnd::Bound(0.0));
}

/// The rise of a penalised χ² has no known distribution.
#[test]
fn a_ridge_is_refused() {
    let data = data(|x| 2.0 * gauss(x, 0.6), 0.6, true);
    let options = FitOptionsSpec {
        solver: "varpro".into(),
        ridge: Some(1.0),
        ..Default::default()
    };
    let refused = profile_interval(&linear_graph(), &[data], &options, "l.slope", 0.95);
    let error = refused.expect_err("a ridge");
    assert_eq!(error.kind(), "invalid_option");
    assert!(error.to_string().contains("without ridge"), "{error}");
}
