//! `solver = "auto"` on graphs with a finite bound on a free parameter.
//!
//! The variable-projection path of `auto` is taken only when no free
//! parameter has a finite bound, so a bounded amplitude or a bounded
//! background coefficient sends `auto` to `trf`. Each case asserts that the
//! serialised `auto` result equals the `trf` result byte for byte, that every
//! free parameter lies inside its box, and that the binding bound is met
//! exactly (the LM family projects trial points onto the box).

use std::collections::BTreeMap;

use spectrafit_solver::fit;
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec,
};

fn param(value: f64, min: f64, max: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min,
        max,
        vary: true,
        expr: None,
        scale: None,
    }
}

fn node(id: &str, model_type: ModelTypeStr, params: &[(&str, ParameterSpec)]) -> ModelNodeSpec {
    let parameters: BTreeMap<String, ParameterSpec> = params
        .iter()
        .map(|(name, p)| ((*name).to_string(), p.clone()))
        .collect();
    ModelNodeSpec {
        shared: Default::default(),
        id: id.into(),
        model_type,
        parameters: parameters.into_iter().collect(),
        dataset_index: None,
        table: None,
    }
}

/// Gaussian (amplitude 2, centre 0.5, sigma 1) plus `0.3·x + 1` on 321
/// points in [−8, 8], with deterministic uniform noise of half-width 0.02.
fn data() -> MeasurementSpec {
    let n = 321;
    let x: Vec<f64> = (0..n)
        .map(|i| -8.0 + 16.0 * i as f64 / (n - 1) as f64)
        .collect();
    let mut seed = 5341_u64;
    let y = x
        .iter()
        .map(|&xi| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (seed >> 11) as f64 / (1_u64 << 53) as f64;
            2.0 * (-(xi - 0.5).powi(2) / 2.0).exp() + 0.3 * xi + 1.0 + 0.04 * (u - 0.5)
        })
        .collect();
    MeasurementSpec {
        schema_version: None,
        x: vec![x],
        y,
        sigma: None,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

fn graph(amplitude: ParameterSpec, slope: ParameterSpec, intercept: ParameterSpec) -> FitGraphSpec {
    let free = f64::INFINITY;
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![
            node(
                "p",
                ModelTypeStr::Gaussian,
                &[
                    ("amplitude", amplitude),
                    ("center", param(0.2, -free, free)),
                    ("sigma", param(1.3, -free, free)),
                ],
            ),
            node(
                "b",
                ModelTypeStr::Linear,
                &[("slope", slope), ("intercept", intercept)],
            ),
        ],
        expr_edges: vec![],
    }
}

fn run(graph: &FitGraphSpec, solver: &str) -> FitResultSpec {
    let options = FitOptionsSpec {
        solver: solver.into(),
        ..FitOptionsSpec::default()
    };
    fit(graph, vec![data()], &options).expect("fit")
}

/// Every free parameter lies in `[min, max]`.
fn assert_feasible(r: &FitResultSpec) {
    for (key, p) in &r.parameters {
        let lo = p.min.unwrap_or(f64::NEG_INFINITY);
        let hi = p.max.unwrap_or(f64::INFINITY);
        assert!(
            lo <= p.value && p.value <= hi,
            "{key} = {} outside [{lo}, {hi}]",
            p.value
        );
    }
}

fn assert_auto_is_trf(graph: &FitGraphSpec) -> FitResultSpec {
    let auto = run(graph, "auto");
    let trf = run(graph, "trf");
    assert_eq!(
        serde_json::to_string(&auto).expect("json"),
        serde_json::to_string(&trf).expect("json"),
        "auto must report trf's result on a bounded graph"
    );
    assert_feasible(&auto);
    auto
}

/// The amplitude bound excludes the truth (2.0 > 1.5): auto ends exactly on
/// it, inside the box, as trf does.
#[test]
fn bounded_amplitude_routes_auto_to_trf() {
    let inf = f64::INFINITY;
    let g = graph(
        param(1.4, -inf, 1.5),
        param(0.0, -inf, inf),
        param(0.0, -inf, inf),
    );
    let r = assert_auto_is_trf(&g);
    assert_eq!(r.parameters["p.amplitude"].value, 1.5);
    assert!(r.success, "trf meets the bound at a stationary point");
    assert!(r.stationarity.expect("record").stationary);
}

/// A bounded background coefficient (slope ≤ 0.2 against a truth of 0.3)
/// routes auto to trf as well, and so does a lower bound that is not active.
#[test]
fn bounded_background_routes_auto_to_trf() {
    let inf = f64::INFINITY;
    let g = graph(
        param(1.4, -inf, inf),
        param(0.0, -inf, 0.2),
        param(0.0, -inf, inf),
    );
    let r = assert_auto_is_trf(&g);
    assert_eq!(r.parameters["b.slope"].value, 0.2);

    let g = graph(
        param(1.4, 0.0, inf),
        param(0.0, -inf, inf),
        param(0.0, -inf, inf),
    );
    let r = assert_auto_is_trf(&g);
    assert!(r.parameters["p.amplitude"].value > 1.9);
}
