//! The graphs and data of `parity.rs`, shared with the bit comparison of
//! `interpreter_parity.rs` so that both run the same scenarios.

use spectrafit_types::{
    ExprEdge, FitGraphSpec, FitOptionsSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec,
};

/// One graph with its data and the solvers that fit it.
pub(crate) struct Scenario {
    pub(crate) name: &'static str,
    pub(crate) graph: FitGraphSpec,
    pub(crate) data: MeasurementSpec,
    pub(crate) solvers: &'static [&'static str],
}

pub(crate) fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.to_string(),
        max_iterations: 200,
        tolerance: 1e-8,
        ..Default::default()
    }
}

pub(crate) fn param(value: f64, vary: bool) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary,
        expr: None,
        scale: None,
    }
}

fn bounded(value: f64, min: f64, max: f64) -> ParameterSpec {
    ParameterSpec {
        min,
        max,
        ..param(value, true)
    }
}

pub(crate) fn gaussian(x: f64, a: f64, c: f64, s: f64) -> f64 {
    a * (-(x - c).powi(2) / (2.0 * s * s)).exp()
}

pub(crate) fn grid(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n)
        .map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64)
        .collect()
}

pub(crate) fn peak(
    id: &str,
    amplitude: ParameterSpec,
    center: ParameterSpec,
    sigma: ParameterSpec,
) -> ModelNodeSpec {
    let parameters = [
        ("amplitude", amplitude),
        ("center", center),
        ("sigma", sigma),
    ];
    ModelNodeSpec {
        shared: Default::default(),
        id: id.into(),
        model_type: ModelTypeStr::Gaussian,
        dataset_index: None,
        parameters: parameters.map(|(k, p)| (k.to_string(), p)).into(),
        table: None,
    }
}

/// A Gaussian with free parameters without bounds.
pub(crate) fn free_peak(id: &str, amplitude: f64, center: f64, sigma: f64) -> ModelNodeSpec {
    let [a, c, s] = [amplitude, center, sigma].map(|v| param(v, true));
    peak(id, a, c, s)
}

pub(crate) fn graph(nodes: Vec<ModelNodeSpec>) -> FitGraphSpec {
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes,
        expr_edges: vec![],
    }
}

pub(crate) fn data(x: Vec<f64>, y: Vec<f64>) -> MeasurementSpec {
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

fn curve(x: Vec<f64>, f: impl Fn(f64) -> f64) -> MeasurementSpec {
    let y = x.iter().map(|&xi| f(xi)).collect();
    data(x, y)
}

const BOTH_LM: &[&str] = &["lm-legacy", "lm"];

pub(crate) fn single_gaussian() -> Scenario {
    Scenario {
        name: "single_gaussian",
        graph: graph(vec![free_peak("g", 4.0, 1.8, 0.6)]),
        data: curve(grid(80, -1.0, 5.0), |x| gaussian(x, 5.0, 2.0, 0.5)),
        solvers: BOTH_LM,
    }
}

pub(crate) fn two_gaussians() -> Scenario {
    let nodes = vec![
        free_peak("a", 4.0, -0.8, 0.7),
        free_peak("b", 2.5, 1.0, 0.6),
    ];
    Scenario {
        name: "two_gaussians",
        graph: graph(nodes),
        data: curve(grid(120, -4.0, 4.0), |x| {
            gaussian(x, 5.0, -1.0, 0.6) + gaussian(x, 3.0, 1.2, 0.5)
        }),
        solvers: BOTH_LM,
    }
}

pub(crate) fn gaussian_plus_constant() -> Scenario {
    let background = ModelNodeSpec {
        shared: Default::default(),
        id: "bg".into(),
        model_type: ModelTypeStr::Constant,
        dataset_index: None,
        parameters: [("c".to_string(), param(0.5, true))].into(),
        table: None,
    };
    Scenario {
        name: "gaussian_plus_constant",
        graph: graph(vec![free_peak("peak", 3.0, 0.3, 1.0), background]),
        data: curve(grid(100, -3.0, 3.0), |x| gaussian(x, 4.0, 0.0, 0.8) + 1.5),
        solvers: BOTH_LM,
    }
}

pub(crate) fn sigma_weighted() -> Scenario {
    let mut data = curve(grid(100, -2.0, 4.0), |x| gaussian(x, 6.0, 1.0, 0.7));
    data.sigma = Some((0..100).map(|i| 0.5 + 0.02 * i as f64).collect());
    Scenario {
        name: "sigma_weighted",
        graph: graph(vec![free_peak("g", 5.0, 0.7, 0.9)]),
        data,
        solvers: BOTH_LM,
    }
}

/// `amplitude` in [0, 10] and `sigma` in [0.1, 3]: `lm-legacy` reflects at a bound,
/// `lm` projects onto it.
pub(crate) fn bounded_gaussian() -> Scenario {
    let node = peak(
        "g",
        bounded(4.0, 0.0, 10.0),
        param(1.8, true),
        bounded(0.6, 0.1, 3.0),
    );
    Scenario {
        name: "bounded",
        graph: graph(vec![node]),
        data: curve(grid(80, -1.0, 5.0), |x| gaussian(x, 5.0, 2.0, 0.5)),
        solvers: BOTH_LM,
    }
}

/// `b.sigma` follows `a.sigma`; the data are 0.
pub(crate) fn tied_pair() -> Scenario {
    let fixed_width = peak("b", param(1.0, true), param(1.0, true), param(0.5, false));
    let mut graph = graph(vec![free_peak("a", 2.0, -1.0, 0.5), fixed_width]);
    graph.expr_edges = vec![ExprEdge {
        target_node: "b".into(),
        target_param: "sigma".into(),
        expression: "a.sigma".into(),
    }];
    Scenario {
        name: "tied_pair",
        graph,
        data: data(grid(40, -3.0, 3.0), vec![0.0; 40]),
        solvers: &["lm"],
    }
}

/// The true parameters are inside the box.
pub(crate) fn inside_bounds() -> Scenario {
    let node = peak(
        "g",
        bounded(3.0, 0.0, 10.0),
        bounded(1.5, -1.0, 5.0),
        bounded(0.8, 0.1, 3.0),
    );
    Scenario {
        name: "inside_bounds",
        graph: graph(vec![node]),
        data: curve(grid(80, -1.0, 5.0), |x| gaussian(x, 5.0, 2.0, 0.5)),
        solvers: &["trf"],
    }
}

/// 15 peaks, 45 free parameters: more than 40 select the SVD of the step. Each
/// starts close to its own place, so that every solver ends in the same minimum.
pub(crate) fn many_peaks() -> Scenario {
    const SIGMA: f64 = 0.45;
    let peaks: Vec<(f64, f64)> = (0..15)
        .map(|k| (1.5 + 0.1 * k as f64, -8.4 + 1.2 * k as f64))
        .collect();
    let nodes = peaks
        .iter()
        .enumerate()
        .map(|(k, (a, c))| free_peak(&format!("p{k}"), a * 0.97, c + 0.04, SIGMA * 1.04))
        .collect();
    Scenario {
        name: "many_peaks_svd",
        graph: graph(nodes),
        data: curve(grid(500, -10.0, 10.0), |x| {
            peaks.iter().map(|&(a, c)| gaussian(x, a, c, SIGMA)).sum()
        }),
        solvers: BOTH_LM,
    }
}

/// [`single_gaussian`] with the solvers of the other trust-region steps.
pub(crate) fn single_gaussian_other_steps() -> Scenario {
    Scenario {
        name: "single_gaussian_other_steps",
        solvers: &["dogleg", "newton-cg"],
        ..single_gaussian()
    }
}
