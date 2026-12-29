//! Standard errors of tied parameters: the delta
//! method through the exact gradient of the tie, `stderr² = gᵀ C g`, with
//! `stderr_method = delta_method_analytic`. An identity tie reports its
//! source's standard error bit for bit. A tied parameter without a standard
//! error states why in `stderr_reason`, and one with a standard error has no
//! reason.

use spectrafit_solver::fit;
use spectrafit_types::{
    ExprEdge, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec,
    ModelTypeStr, ParameterSpec, ParameterStderrReason, StderrMethod,
};

fn free(value: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    }
}

fn bounded(value: f64, min: f64, max: f64) -> ParameterSpec {
    ParameterSpec {
        min,
        max,
        ..free(value)
    }
}

fn fixed(value: f64) -> ParameterSpec {
    ParameterSpec {
        vary: false,
        ..free(value)
    }
}

fn gaussian(
    id: &str,
    amplitude: ParameterSpec,
    center: ParameterSpec,
    sigma: ParameterSpec,
) -> ModelNodeSpec {
    ModelNodeSpec {
        shared: Default::default(),
        id: id.into(),
        model_type: ModelTypeStr::Gaussian,
        parameters: [
            ("amplitude", amplitude),
            ("center", center),
            ("sigma", sigma),
        ]
        .into_iter()
        .map(|(k, p)| (k.to_string(), p))
        .collect(),
        dataset_index: None,
        table: None,
    }
}

fn edge(target: &str, expression: &str) -> ExprEdge {
    let (node, param) = target.split_once('.').expect("node.param");
    ExprEdge {
        target_node: node.into(),
        target_param: param.into(),
        expression: expression.into(),
    }
}

/// Peaks `(amplitude, center, sigma)` on a 240-point grid plus seeded noise.
fn data(peaks: &[(f64, f64, f64)]) -> MeasurementSpec {
    let mut state: u64 = 0x2026_1211;
    let x: Vec<f64> = (0..240)
        .map(|i| -6.0 + 12.0 * f64::from(i) / 239.0)
        .collect();
    let y = x
        .iter()
        .map(|&xi| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let noise = ((state >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.02;
            peaks
                .iter()
                .map(|&(a, c, s)| a * (-0.5 * ((xi - c) / s).powi(2)).exp())
                .sum::<f64>()
                + noise
        })
        .collect();
    MeasurementSpec {
        schema_version: None,
        x: vec![x],
        y,
        sigma: None,
        label: None,
        mask: None,
        nonfinite: Default::default(),
        noise: None,
    }
}

fn run(
    nodes: Vec<ModelNodeSpec>,
    edges: Vec<ExprEdge>,
    peaks: &[(f64, f64, f64)],
) -> FitResultSpec {
    let result = fit_any(nodes, edges, data(peaks));
    assert!(result.success, "{:?}", result.message);
    result
}

/// The `lm` fit of `nodes` and `edges` to `measurement`, successful or not.
fn fit_any(
    nodes: Vec<ModelNodeSpec>,
    edges: Vec<ExprEdge>,
    measurement: MeasurementSpec,
) -> FitResultSpec {
    let graph = FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes,
        expr_edges: edges,
    };
    let options = FitOptionsSpec {
        solver: "lm".into(),
        max_iterations: 400,
        tolerance: 1e-12,
        ..Default::default()
    };
    fit(&graph, vec![measurement], &options).expect("fit")
}

fn stderr(r: &FitResultSpec, key: &str) -> f64 {
    r.parameters[key]
        .stderr
        .unwrap_or_else(|| panic!("{key} has no stderr"))
}

fn cov(r: &FitResultSpec, a: &str, b: &str) -> f64 {
    let order = &r.covariance_param_order;
    let i = order.iter().position(|k| k == a).expect(a);
    let j = order.iter().position(|k| k == b).expect(b);
    r.covariance.as_ref().expect("covariance")[i][j]
}

fn assert_delta(r: &FitResultSpec, key: &str) {
    assert_eq!(
        r.parameters[key].stderr_method,
        Some(StderrMethod::DeltaMethodAnalytic),
        "{key}"
    );
    assert_eq!(r.parameters[key].stderr_reason, None, "{key}");
}

/// `key` has no standard error, no `stderr_method`, and `reason`.
fn assert_reason(r: &FitResultSpec, key: &str, reason: ParameterStderrReason) {
    let p = &r.parameters[key];
    assert_eq!(p.stderr, None, "{key}");
    assert_eq!(p.stderr_method, None, "{key}");
    assert_eq!(p.stderr_reason, Some(reason), "{key}");
}

#[test]
fn identity_tie_reports_its_source_stderr_bit_for_bit() {
    let r = run(
        vec![
            gaussian("a", free(3.0), free(-1.8), free(0.6)),
            gaussian("b", free(2.0), free(1.8), free(0.6)),
        ],
        vec![edge("b.sigma", "a.sigma")],
        &[(3.0, -1.8, 0.7), (2.0, 1.8, 0.7)],
    );
    assert_eq!(
        stderr(&r, "b.sigma").to_bits(),
        stderr(&r, "a.sigma").to_bits()
    );
    assert_delta(&r, "b.sigma");
    assert_eq!(r.parameters["a.sigma"].stderr_method, None);
}

/// A constant scale and a chain: `b.amplitude = 0.6 * a.amplitude` reports
/// `0.6 · stderr(a.amplitude)`, and `c.sigma = 2 * b.sigma` with `b.sigma =
/// a.sigma` is chained through the gradient of `b.sigma`, so it reports
/// `2 · stderr(a.sigma)`, both bit for bit.
#[test]
fn scaled_and_chained_ties_scale_the_source_stderr() {
    let r = run(
        vec![
            gaussian("a", free(3.0), free(-3.0), free(0.5)),
            gaussian("b", fixed(0.0), free(0.0), free(0.5)),
            gaussian("c", free(1.0), free(3.0), free(1.0)),
        ],
        vec![
            edge("b.amplitude", "0.6 * a.amplitude"),
            edge("b.sigma", "a.sigma"),
            edge("c.sigma", "2 * b.sigma"),
        ],
        &[(3.0, -3.0, 0.5), (1.8, 0.0, 0.5), (1.0, 3.0, 1.0)],
    );
    assert_eq!(
        stderr(&r, "b.amplitude").to_bits(),
        (0.6 * stderr(&r, "a.amplitude")).to_bits()
    );
    assert_eq!(
        stderr(&r, "c.sigma").to_bits(),
        (2.0 * stderr(&r, "a.sigma")).to_bits()
    );
    for key in ["b.amplitude", "b.sigma", "c.sigma"] {
        assert_delta(&r, key);
    }
}

/// Two sources: `c.amplitude = a.amplitude + b.amplitude` over two strongly
/// overlapping peaks, whose amplitudes are anti-correlated. The reported
/// stderr is `sqrt(C_aa + C_bb + 2 C_ab)`; leaving out the cross term would
/// differ by far more than the tolerance.
#[test]
fn two_source_tie_uses_the_cross_term() {
    let r = run(
        vec![
            gaussian("a", free(2.0), free(-0.4), free(0.8)),
            gaussian("b", free(2.0), free(0.4), free(0.8)),
            gaussian("c", free(0.0), free(4.0), free(0.5)),
        ],
        vec![edge("c.amplitude", "a.amplitude + b.amplitude")],
        &[(2.0, -0.4, 0.8), (2.0, 0.4, 0.8), (4.0, 4.0, 0.5)],
    );
    let (aa, bb, ab) = (
        cov(&r, "a.amplitude", "a.amplitude"),
        cov(&r, "b.amplitude", "b.amplitude"),
        cov(&r, "a.amplitude", "b.amplitude"),
    );
    assert!(
        (2.0 * ab).abs() > 0.2 * (aa + bb),
        "cross term too small to test: {ab} vs {aa}, {bb}"
    );
    let want = (aa + bb + 2.0 * ab).sqrt();
    let got = stderr(&r, "c.amplitude");
    assert!(((got - want) / want).abs() < 1e-12, "{got} vs {want}");
    let without_cross = (aa + bb).sqrt();
    assert!(((got - without_cross) / without_cross).abs() > 0.05);
    assert_delta(&r, "c.amplitude");
}

/// A tie on fixed parameters only is a constant: no standard error, and the
/// reason `tied_no_free_dependency` (as for a derived quantity).
#[test]
fn tie_on_fixed_parameters_only_has_no_stderr() {
    let r = run(
        vec![
            gaussian("a", free(3.0), free(-1.5), fixed(0.7)),
            gaussian("b", free(2.0), free(1.5), free(0.6)),
        ],
        vec![edge("b.sigma", "a.sigma")],
        &[(3.0, -1.5, 0.7), (2.0, 1.5, 0.7)],
    );
    assert_reason(&r, "b.sigma", ParameterStderrReason::TiedNoFreeDependency);
}

/// A source that ends on a bound has no standard error of its own, so the
/// tie on it reports `tied_source_without_stderr`; the source itself keeps
/// `at_bound`.
#[test]
fn tie_on_a_source_at_a_bound_names_the_source() {
    let r = run(
        vec![
            gaussian("a", free(3.0), free(-1.8), bounded(0.4, 0.3, 0.5)),
            gaussian("b", free(2.0), free(1.8), free(0.6)),
        ],
        vec![edge("b.sigma", "a.sigma")],
        &[(3.0, -1.8, 0.8), (2.0, 1.8, 0.8)],
    );
    assert!(r.parameters["a.sigma"].at_bound.is_some());
    assert_eq!(
        r.parameters["a.sigma"].stderr_reason,
        Some(ParameterStderrReason::AtBound)
    );
    assert_reason(
        &r,
        "b.sigma",
        ParameterStderrReason::TiedSourceWithoutStderr,
    );
    let json = serde_json::to_string(&r.parameters["b.sigma"]).expect("json");
    assert!(
        json.contains(r#""stderr_reason":"tied_source_without_stderr""#),
        "{json}"
    );
}

/// Without a covariance (an all-zero signal under a zero-amplitude peak) no
/// source has a standard error: `tied_source_without_stderr`. A tie on fixed
/// parameters in the same fit still reports `tied_no_free_dependency`.
#[test]
fn tie_without_a_covariance_names_the_source() {
    let x: Vec<f64> = (0..41).map(|i| -5.0 + 0.25 * f64::from(i)).collect();
    let measurement = MeasurementSpec {
        y: vec![0.0; x.len()],
        x: vec![x],
        ..data(&[])
    };
    let r = fit_any(
        vec![
            gaussian("z", fixed(0.0), free(0.0), free(1.0)),
            gaussian("t", fixed(0.0), fixed(0.0), fixed(1.0)),
        ],
        vec![
            edge("t.center", "z.center"),
            edge("t.sigma", "1 + z.amplitude"),
        ],
        measurement,
    );
    assert!(r.covariance.is_none());
    assert_reason(
        &r,
        "t.center",
        ParameterStderrReason::TiedSourceWithoutStderr,
    );
    assert_reason(&r, "t.sigma", ParameterStderrReason::TiedNoFreeDependency);
}
