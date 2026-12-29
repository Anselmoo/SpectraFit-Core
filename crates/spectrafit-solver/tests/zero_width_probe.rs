//! The probe of the zero-width trap: 180 fits of one Gaussian, on every
//! solver, sorted by how honestly each end point is reported.
//!
//! # The probe
//!
//! The data are a Gaussian (amplitude 1, centre 0.03, σ 0.4) with normal noise
//! of 0.01 on five grids over [-5, 5] ([`GRIDS`]): uniform, with near-duplicate
//! points, dense in the middle, log-spaced on both sides of 0, and three merged
//! scans. Each grid is fitted from six start widths ([`START_WIDTHS`]), three
//! start centres ([`START_CENTERS`]) and with the width bounded below by 0 or
//! not at all: 5·6·3·2 = 180 fits per solver at default options. The noise is a
//! recorded draw (`fixtures/zero_width_probe_noise.json`), so the data are the
//! same on every machine.
//!
//! # The reference
//!
//! The resolved fit of a grid is the `lm` fit from the true width and centre.
//! [`the_reference_is_the_resolved_fit`] checks that it is one. An end point
//! whose residual sum of squares is above [`TRAPPED_RATIO`] times that of the
//! reference is trapped.
//!
//! # What must not happen
//!
//! A trapped end point reported as a success without a warning that names a
//! parameter of the line is a silent false success. [`SILENT_FALSE_SUCCESSES`]
//! lists those of all solvers. The list only gets shorter: a case that is not on
//! it fails the test, and so does an entry that is no longer one.

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{Matrix3, Vector3};
use serde_json::Value;
use spectrafit_solver::fit;
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec,
};

const SOLVERS: [&str; 10] = [
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "irls",
    "varpro",
    "auto",
    "global",
];

const GRIDS: [&str; 5] = [
    "uniform",
    "near_duplicate",
    "dense_core",
    "log_spaced",
    "merged3",
];

const START_WIDTHS: [f64; 6] = [0.4, 0.1, 0.03, 0.01, 0.003, 0.001];

const START_CENTERS: [f64; 3] = [0.03, 0.55, 2.0];

/// Lower bounds of the width, by the name they have in a case name.
const WIDTH_BOUNDS: [(&str, f64); 2] = [("min0", 0.0), ("open", f64::NEG_INFINITY)];

/// Amplitude, centre and σ of the line in the data.
const TRUTH: [f64; 3] = [1.0, 0.03, 0.4];

/// Standard deviation of the recorded noise.
const NOISE: f64 = 0.01;

/// Residual sum of squares, in units of the reference, above which an end point
/// is trapped. The value decides nothing: no reported success lies between
/// 1.01 and 100 times the reference, which the probe checks.
const TRAPPED_RATIO: f64 = 10.0;

/// The silent false successes of the probe, as `solver/grid/s0=…/c0=…/bound`.
/// Entries are only ever removed.
const SILENT_FALSE_SUCCESSES: &[&str] = &[];

/// How a fit of the probe ended and what its result says about it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Outcome {
    /// Success at the resolved fit.
    Right,
    /// `success = false` or an error, wherever the fit ended.
    FailureReported,
    /// Success at a trapped end point, with a warning that names a parameter.
    SuccessWithWarning,
    /// Success at a trapped end point, with no such warning.
    SilentFalseSuccess,
}

/// The class of a fit whose residual sum of squares is `ratio` times that of
/// the reference. A NaN ratio is not a resolved fit.
fn classify(success: bool, ratio: f64, warned: bool) -> Outcome {
    match (success, ratio <= TRAPPED_RATIO, warned) {
        (false, _, _) => Outcome::FailureReported,
        (true, true, _) => Outcome::Right,
        (true, false, true) => Outcome::SuccessWithWarning,
        (true, false, false) => Outcome::SilentFalseSuccess,
    }
}

/// Whether some warning of `result` names a parameter. A warning about the whole
/// fit does not tell the caller that the line is not to be trusted.
fn names_a_parameter(result: &FitResultSpec) -> bool {
    result.warnings.iter().any(|w| !w.parameters.is_empty())
}

/// The differences between the `measured` silent false successes and the
/// `listed` ones: cases missing from the list, and entries that are stale.
fn list_differences(measured: &BTreeSet<String>, listed: &[&str]) -> Vec<String> {
    let listed: BTreeSet<String> = listed.iter().map(ToString::to_string).collect();
    let new = measured
        .difference(&listed)
        .map(|case| format!("new silent false success: {case}"));
    let stale = listed
        .difference(measured)
        .map(|case| format!("no longer a silent false success, remove it: {case}"));
    new.chain(stale).collect()
}

/// `n` equidistant points from `low` to `high`, both included.
fn linspace(n: usize, low: f64, high: f64) -> Vec<f64> {
    let step = (high - low) / (n - 1) as f64;
    let mut x: Vec<f64> = (0..n).map(|i| i as f64 * step + low).collect();
    x[n - 1] = high;
    x
}

/// The abscissae of the grid called `name`, in ascending order.
///
/// - `uniform`: 101 points, spacing 0.1;
/// - `near_duplicate`: the same, every third point repeated 1e-9 further on;
/// - `dense_core`: spacing 0.025 within ±1 and 0.5 outside;
/// - `log_spaced`: 40 points from 0.01 to 10^0.7 on each side of 0;
/// - `merged3`: the uniform grid and its copies shifted by 0.0137 and -0.021.
fn grid(name: &str) -> Vec<f64> {
    let uniform = linspace(101, -5.0, 5.0);
    let mut x: Vec<f64> = match name {
        "uniform" => uniform,
        "near_duplicate" => {
            let repeated = uniform.iter().step_by(3).map(|v| v + 1e-9);
            uniform.iter().copied().chain(repeated).collect()
        }
        "dense_core" => {
            let core = linspace(81, -1.0, 1.0);
            [
                &linspace(9, -5.0, -1.0),
                &core[1..80],
                &linspace(9, 1.0, 5.0),
            ]
            .concat()
        }
        "log_spaced" => linspace(40, -2.0, 0.7)
            .iter()
            .map(|e| 10_f64.powf(*e))
            .flat_map(|v| [-v, v])
            .collect(),
        "merged3" => uniform
            .iter()
            .flat_map(|v| [*v, v + 0.0137, v - 0.021])
            .collect(),
        other => panic!("no grid {other}"),
    };
    x.sort_by(f64::total_cmp);
    x
}

/// The value of the line in the data at `x`.
fn line(x: f64) -> f64 {
    let [amplitude, center, sigma] = TRUTH;
    amplitude * (-(x - center).powi(2) / (2.0 * sigma.powi(2))).exp()
}

/// The recorded noise of the grid called `name`.
fn recorded_noise(name: &str) -> Vec<f64> {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/zero_width_probe_noise.json")).expect("JSON");
    let grids = fixture["noise"].as_array().expect("a list of grids");
    let entry = grids
        .iter()
        .find(|g| g["grid"] == name)
        .unwrap_or_else(|| panic!("no noise for {name}"));
    serde_json::from_value(entry["values"].clone()).expect("numbers")
}

/// The data of the grid called `name`: the line plus the recorded noise.
fn data(name: &str) -> MeasurementSpec {
    let x = grid(name);
    let noise = recorded_noise(name);
    assert_eq!(x.len(), noise.len(), "{name}: one noise value per point");
    MeasurementSpec {
        schema_version: None,
        sigma: None,
        y: x.iter().zip(&noise).map(|(x, e)| line(*x) + e).collect(),
        x: vec![x],
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

/// A free parameter with a lower bound (`-∞` for none).
fn free(value: f64, min: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    }
}

/// Fits one Gaussian to `data` from amplitude 0.8 and the given centre and width.
/// The seed only matters to `global`.
fn run(
    data: &MeasurementSpec,
    solver: &str,
    center: f64,
    sigma: f64,
    sigma_min: f64,
) -> Result<FitResultSpec, String> {
    let parameters = [
        ("amplitude", free(0.8, f64::NEG_INFINITY)),
        ("center", free(center, f64::NEG_INFINITY)),
        ("sigma", free(sigma, sigma_min)),
    ];
    let graph = FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![ModelNodeSpec {
            shared: Default::default(),
            id: "g".into(),
            model_type: ModelTypeStr::Gaussian,
            parameters: parameters.map(|(k, p)| (k.to_string(), p)).into(),
            dataset_index: None,
            table: None,
        }],
        expr_edges: Vec::new(),
    };
    let options = FitOptionsSpec {
        solver: solver.to_string(),
        seed: Some(116),
        ..Default::default()
    };
    fit(&graph, vec![data.clone()], &options).map_err(|e| e.to_string())
}

/// The resolved fit of `data`: `lm` from the true centre and width.
fn reference(data: &MeasurementSpec) -> FitResultSpec {
    run(data, "lm", TRUTH[1], TRUTH[2], 0.0).expect("reference fit")
}

/// Cramér–Rao bound on the standard error of σ at the truth, amplitude and
/// centre free too: the smallest one any unbiased estimate from the points `x`
/// can have. Infinite when the points do not determine the three parameters.
fn width_error_bound(x: &[f64]) -> f64 {
    let [amplitude, center, sigma] = TRUTH;
    let information: Matrix3<f64> = x
        .iter()
        .map(|&x| {
            let (value, t) = (line(x), (x - center) / sigma);
            let slope = Vector3::new(value / amplitude, value * t / sigma, value * t * t / sigma);
            slope * slope.transpose() / NOISE.powi(2)
        })
        .sum();
    information
        .try_inverse()
        .map_or(f64::INFINITY, |covariance| covariance[(2, 2)].sqrt())
}

/// Runs the 180 fits on every solver, prints the counts per solver and class
/// (`--nocapture`), and compares the silent false successes with
/// [`SILENT_FALSE_SUCCESSES`].
#[test]
fn silent_false_successes_are_exactly_the_listed_ones() {
    let mut counts: BTreeMap<(&str, Outcome), usize> = BTreeMap::new();
    let mut silent = BTreeSet::new();
    for grid in GRIDS {
        let data = data(grid);
        let resolved = reference(&data).rss;
        for solver in SOLVERS {
            for s0 in START_WIDTHS {
                for c0 in START_CENTERS {
                    for (bound, min) in WIDTH_BOUNDS {
                        let case = format!("{solver}/{grid}/s0={s0}/c0={c0}/{bound}");
                        let outcome = match run(&data, solver, c0, s0, min) {
                            Ok(r) => {
                                let ratio = r.rss / resolved;
                                assert!(
                                    !r.success || !(1.01..=100.0).contains(&ratio),
                                    "{case}: neither resolved nor trapped, ratio {ratio}"
                                );
                                classify(r.success, ratio, names_a_parameter(&r))
                            }
                            Err(_) => Outcome::FailureReported,
                        };
                        *counts.entry((solver, outcome)).or_default() += 1;
                        if outcome == Outcome::SilentFalseSuccess {
                            silent.insert(case);
                        }
                    }
                }
            }
        }
    }
    for solver in SOLVERS {
        let of_solver = counts.iter().filter(|((s, _), _)| *s == solver);
        let row: Vec<String> = of_solver
            .clone()
            .map(|((_, outcome), n)| format!("{outcome:?} {n}"))
            .collect();
        println!("{solver}: {}", row.join(", "));
        assert_eq!(of_solver.map(|(_, n)| n).sum::<usize>(), 180, "{solver}");
    }
    let differences = list_differences(&silent, SILENT_FALSE_SUCCESSES);
    assert!(differences.is_empty(), "{}", differences.join("\n"));
}

/// The reference succeeds without a warning, fits at least as well as the true
/// line, and has its width within five Cramér–Rao errors of the true one.
#[test]
fn the_reference_is_the_resolved_fit() {
    for name in GRIDS {
        let data = data(name);
        let r = reference(&data);
        let truth: f64 = recorded_noise(name).iter().map(|e| e * e).sum();
        let sigma = r.parameters["g.sigma"].value;
        assert!(r.success && r.warnings.is_empty(), "{name}: {}", r.message);
        assert!(r.rss <= truth, "{name}: {} against {truth}", r.rss);
        assert!(
            (sigma - TRUTH[2]).abs() < 5.0 * width_error_bound(&data.x[0]),
            "{name}: sigma {sigma}"
        );
    }
}

/// Every grid determines the width to better than 1 %, so no trapped end point
/// of the probe can be put down to missing samples. The bound is finite from three
/// points inside the line and infinite without any.
#[test]
fn every_grid_determines_the_width() {
    for name in GRIDS {
        let relative = width_error_bound(&grid(name)) / TRUTH[2];
        println!("{name}: relative error of the width at least {relative:.2e}");
        assert!(relative < 0.01, "{name}: {relative}");
    }
    assert!(width_error_bound(&[-0.4, 0.0, 0.5]).is_finite());
    assert_eq!(width_error_bound(&[]), f64::INFINITY);
}

/// Every combination of success, distance from the reference and warning, with
/// the ratio at the threshold and directly on either side of it.
#[test]
fn classes_follow_success_then_distance_then_warning() {
    use Outcome::{FailureReported, Right, SilentFalseSuccess, SuccessWithWarning};
    let near = [1.0, TRAPPED_RATIO.next_down(), TRAPPED_RATIO];
    let far = [TRAPPED_RATIO.next_up(), f64::INFINITY, f64::NAN];
    for (success, ratios, warned, expected) in [
        (true, near, false, Right),
        (true, near, true, Right),
        (true, far, true, SuccessWithWarning),
        (true, far, false, SilentFalseSuccess),
        (false, near, false, FailureReported),
        (false, near, true, FailureReported),
        (false, far, false, FailureReported),
        (false, far, true, FailureReported),
    ] {
        for ratio in ratios {
            let got = classify(success, ratio, warned);
            assert_eq!(got, expected, "{success}, {ratio}, {warned}");
        }
    }
}

/// The comparison with the list reports a new case and a stale entry, and
/// nothing when both sides agree.
#[test]
fn the_list_fails_on_new_and_on_stale_cases() {
    let measured = |cases: &[&str]| cases.iter().map(ToString::to_string).collect();
    assert!(list_differences(&measured(&["a", "b"]), &["b", "a"]).is_empty());
    assert!(list_differences(&measured(&[]), &[]).is_empty());
    let new = list_differences(&measured(&["a", "b"]), &["a"]);
    assert_eq!(new, ["new silent false success: b"]);
    let stale = list_differences(&measured(&["a"]), &["a", "b"]);
    assert_eq!(stale, ["no longer a silent false success, remove it: b"]);
}
