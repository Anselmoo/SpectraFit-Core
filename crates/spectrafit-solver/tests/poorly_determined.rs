//! The `parameter_poorly_determined` warning on every solver path: a peak whose
//! tail barely reaches the data is named by its height, a parameter whose true value
//! is 0 is not, and the warning changes nothing else.

use spectrafit_solver::{fit, fit_batch, fit_multistart};
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec, ResultWarningKind,
};

const SOLVERS: [&str; 10] = [
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "irls",
    "global",
    "varpro",
    "auto",
];

fn parameter(value: f64, vary: bool) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary,
        expr: None,
        scale: None,
    }
}

/// A Gaussian; `free_shape` frees its centre and width.
fn peak(id: &str, [height, center, sigma]: [f64; 3], free_shape: bool) -> ModelNodeSpec {
    ModelNodeSpec {
        shared: Default::default(),
        id: id.into(),
        model_type: ModelTypeStr::Gaussian,
        parameters: [
            ("amplitude".to_string(), parameter(height, true)),
            ("center".to_string(), parameter(center, free_shape)),
            ("sigma".to_string(), parameter(sigma, free_shape)),
        ]
        .into(),
        dataset_index: None,
        table: None,
    }
}

/// The background line.
fn line() -> ModelNodeSpec {
    ModelNodeSpec {
        shared: Default::default(),
        id: "b".into(),
        model_type: ModelTypeStr::Linear,
        parameters: [
            ("slope".to_string(), parameter(0.05, true)),
            ("intercept".to_string(), parameter(0.1, true)),
        ]
        .into(),
        dataset_index: None,
        table: None,
    }
}

fn graph(nodes: Vec<ModelNodeSpec>) -> FitGraphSpec {
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes,
        expr_edges: Vec::new(),
    }
}

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.into(),
        seed: Some(1),
        ..Default::default()
    }
}

/// A peak of height 2 and width 0.8 at 0 over −5 ≤ x ≤ 5, with a ripple of 0.02 as noise.
fn one_peak() -> MeasurementSpec {
    let x: Vec<f64> = (0..121).map(|i| -5.0 + f64::from(i) / 12.0).collect();
    let y = x
        .iter()
        .enumerate()
        .map(|(i, x)| {
            2.0 * (-0.5 * (x / 0.8).powi(2)).exp() + 0.02 * (2.399 * (i * i) as f64).sin()
        })
        .collect();
    MeasurementSpec {
        schema_version: None,
        x: vec![x],
        y,
        sigma: Some(vec![0.014; 121]),
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

/// The peak of the data and a second one at 9.5 with width 1, whose tail is at most
/// 4e-5 of its height on the data.
fn with_far_peak() -> FitGraphSpec {
    graph(vec![
        peak("p", [1.8, 0.1, 0.9], true),
        peak("q", [1.0, 9.5, 1.0], false),
    ])
}

/// The parameters the warnings of `kind` list.
fn named(result: &FitResultSpec, kind: ResultWarningKind) -> Vec<&str> {
    let of_kind = result.warnings.iter().filter(|w| w.kind == kind);
    of_kind
        .flat_map(|w| w.parameters.iter().map(String::as_str))
        .collect()
}

fn poorly(result: &FitResultSpec) -> Vec<&str> {
    named(result, ResultWarningKind::ParameterPoorlyDetermined)
}

#[test]
fn the_height_of_a_far_peak_is_named_on_every_solver() {
    for solver in SOLVERS {
        let r = fit(&with_far_peak(), vec![one_peak()], &options(solver)).expect(solver);
        assert_eq!(poorly(&r), ["q.amplitude"], "{solver}: {:?}", r.warnings);
        assert!(r.parameters["q.amplitude"].stderr.is_some(), "{solver}");
        assert!(r.success, "{solver}: {}", r.message);
    }
}

#[test]
fn a_batch_and_a_multistart_fit_carry_the_warning() {
    let g = with_far_peak();
    for r in fit_batch(&g, vec![one_peak(), one_peak()], &options("lm")) {
        assert_eq!(poorly(&r.expect("batch item")), ["q.amplitude"]);
    }
    let starts = vec![vec![1.8, 0.1, 0.9, 1.0], vec![1.5, -0.1, 0.7, 0.0]];
    let outcome = fit_multistart(&g, &starts, vec![one_peak()], &options("trf")).expect("starts");
    assert_eq!(outcome.rows.len(), 2);
    for r in outcome.rows {
        assert_eq!(poorly(&r.expect("start")), ["q.amplitude"]);
    }
}

/// A background and a second height whose true value is 0. Their standard errors exceed
/// their values in many fits, but not the range of the data.
#[test]
fn parameters_that_are_zero_are_not_named() {
    let main = || peak("p", [1.8, 0.1, 0.9], true);
    for extra in [line(), peak("q", [0.2, 2.5, 0.8], false)] {
        let g = graph(vec![main(), extra]);
        for solver in SOLVERS {
            let r = fit(&g, vec![one_peak()], &options(solver)).expect(solver);
            assert!(r.warnings.is_empty(), "{solver}: {:?}", r.warnings);
        }
    }
}

/// A masked spike of 1e9 would make every height small against the range of `y`.
#[test]
fn a_masked_point_does_not_count_for_the_range() {
    let mut data = one_peak();
    data.y[0] = 1e9;
    let mut mask = vec![false; data.y.len()];
    mask[0] = true;
    data.mask = Some(mask);
    for solver in SOLVERS {
        let r = fit(&with_far_peak(), vec![data.clone()], &options(solver)).expect(solver);
        assert_eq!(poorly(&r), ["q.amplitude"], "{solver}");
    }
}

/// At 400 the second peak is exactly 0 on the data, so `parameter_unidentified` names it, and
/// names it alone.
#[test]
fn an_unidentified_parameter_is_not_named_twice() {
    let g = graph(vec![
        peak("p", [1.8, 0.1, 0.9], true),
        peak("q", [1.0, 400.0, 1.0], true),
    ]);
    for solver in ["lm", "trf", "varpro", "auto", "irls"] {
        let r = fit(&g, vec![one_peak()], &options(solver)).expect(solver);
        let unidentified = named(&r, ResultWarningKind::ParameterUnidentified);
        assert_eq!(
            unidentified,
            ["q.amplitude", "q.center", "q.sigma"],
            "{solver}"
        );
        assert!(poorly(&r).is_empty(), "{solver}: {:?}", r.warnings);
    }
}
