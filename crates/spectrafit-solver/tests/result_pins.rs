//! Result pins: every field of `FitResultSpec` for a fixed set of requests,
//! recorded once and compared on every run.
//!
//! Each case runs one public `fit` call and flattens the serialised result into
//! `path -> typed value` entries: floats as their `f64::to_bits` pattern,
//! integers, strings and booleans exactly, and empty arrays/objects as explicit
//! markers. The top-level key set and `schema_version` are pinned as well.
//!
//! The cases cover every production construction site of `FitResultSpec`:
//! the shared LM-family post-fit assembly (every LM-family solver string and
//! `auto` when it does not route to VarPro), VarPro (explicit and through
//! `auto`), and the `irls` and `global` paths, single and multi-dataset, with
//! and without `sigma`, with a tied, a fixed and an unbounded parameter.
//!
//! Requests here use no input field added after the pins were recorded, so a
//! change that only adds result fields must leave every pinned entry intact.
//! [`ADDED_TOP_LEVEL_KEYS`] is the only list a later change may extend, by
//! name, with the result fields it adds.
//!
//! Host binding: faer selects CPU-specific SIMD kernels at runtime, so the
//! float bit patterns are compared only on a host whose CPU fingerprint equals
//! the recorded one. On every other host the structure (paths, value kinds,
//! integers, strings, booleans, key set, `schema_version`) is still compared,
//! and the end point to the limits of [`end_point_differences`].
//!
//! Recording: `cargo test -p spectrafit-solver --test result_pins -- --ignored
//! record_result_pins`. A missing fixture fails the comparison test.

#[path = "../../spectrafit-levenberg-marquardt/tests/common/recorded.rs"]
mod recorded;

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::PathBuf;

use recorded::{comparison, host_fingerprint, Compared};

use nalgebra::{DMatrix, DVector};
use serde_json::Value;
use spectrafit_solver::fit;
use spectrafit_types::{
    ExprEdge, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec,
    ModelTypeStr, ParameterSpec, ResultWarningKind,
};

/// Top-level result keys that were added after the pins were recorded. A
/// change that adds a result field appends its name here.
const ADDED_TOP_LEVEL_KEYS: &[&str] = &[
    "global_algorithm",
    "noise_model",
    "numerical_rank",
    "residual_variance",
    "rss",
    // One record per accepted step.
    "iterations",
];

/// Cases that refuse trial steps where rounding decides, so that a refusal can
/// move from one step to another without a change of the counters. Equal
/// counters then do not show that a run took the recorded path.
const PATH_NOT_SHOWN_BY_COUNTERS: &[&str] = &["four_kernels_lm"];

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/result_pins.json")
}

// ---------------------------------------------------------------------------
// Request builders
// ---------------------------------------------------------------------------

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
        value,
        min,
        max,
        vary: true,
        expr: None,
        scale: None,
    }
}

fn fixed(value: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary: false,
        expr: None,
        scale: None,
    }
}

fn node(id: &str, model_type: ModelTypeStr, params: Vec<(&str, ParameterSpec)>) -> ModelNodeSpec {
    ModelNodeSpec {
        shared: Default::default(),
        id: id.to_string(),
        model_type,
        // `collect` keeps this builder independent of the map type.
        parameters: params
            .into_iter()
            .map(|(k, p)| (k.to_string(), p))
            .collect(),
        dataset_index: None,
        table: None,
    }
}

fn graph(nodes: Vec<ModelNodeSpec>, expr_edges: Vec<ExprEdge>) -> FitGraphSpec {
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes,
        expr_edges,
    }
}

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        schema_version: None,
        solver: solver.to_string(),
        max_iterations: 200,
        tolerance: 1e-10,
        ..Default::default()
    }
}

/// Deterministic pseudo-noise in [-0.5, 0.5) (fixed-seed LCG, no RNG crate).
fn noise(seed: u64, n: usize) -> Vec<f64> {
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    (0..n)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect()
}

fn grid(n: usize, lo: f64, hi: f64) -> Vec<f64> {
    (0..n)
        .map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64)
        .collect()
}

fn gauss(x: f64, a: f64, c: f64, s: f64) -> f64 {
    a * (-(x - c).powi(2) / (2.0 * s * s)).exp()
}

fn lorentz(x: f64, a: f64, c: f64, s: f64) -> f64 {
    let d = (x - c) / s;
    a / (1.0 + d * d)
}

fn measurement(x: Vec<f64>, y: Vec<f64>, sigma: Option<Vec<f64>>) -> MeasurementSpec {
    MeasurementSpec {
        schema_version: None,
        x: vec![x],
        y,
        sigma,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

/// Synthetic spectrum: two Gaussians plus one Lorentzian, with noise.
fn peaks_dataset(seed: u64, n: usize, with_sigma: bool) -> MeasurementSpec {
    let x = grid(n, -6.0, 6.0);
    let eps = noise(seed, n);
    let y: Vec<f64> = x
        .iter()
        .zip(&eps)
        .map(|(&xi, e)| {
            gauss(xi, 5.0, -2.5, 0.6)
                + gauss(xi, 3.0, 0.3, 0.7)
                + lorentz(xi, 2.0, 3.0, 0.5)
                + 0.03 * e
        })
        .collect();
    let sigma = with_sigma.then(|| x.iter().map(|xi| 0.02 + 0.002 * xi.abs()).collect());
    measurement(x, y, sigma)
}

/// The four peak kernels side by side, plus a fixed constant background.
fn four_kernel_graph() -> FitGraphSpec {
    graph(
        vec![
            node(
                "g",
                ModelTypeStr::Gaussian,
                vec![
                    ("amplitude", free(4.5)),
                    ("center", free(-2.4)),
                    ("sigma", free(0.55)),
                ],
            ),
            node(
                "pv",
                ModelTypeStr::PseudoVoigt,
                vec![
                    ("amplitude", free(2.8)),
                    ("center", free(0.25)),
                    ("sigma", free(0.65)),
                    ("fraction", bounded(0.3, 0.0, 1.0)),
                ],
            ),
            node(
                "tv",
                ModelTypeStr::TrueVoigt,
                vec![
                    ("amplitude", free(1.8)),
                    ("center", free(2.9)),
                    ("sigma", free(0.2)),
                    ("gamma", free(0.4)),
                ],
            ),
            node("bg", ModelTypeStr::Constant, vec![("c", fixed(0.0))]),
        ],
        vec![],
    )
}

/// Three unbounded Gaussians (VarPro-separable).
fn three_gaussian_graph() -> FitGraphSpec {
    graph(
        vec![
            node(
                "a",
                ModelTypeStr::Gaussian,
                vec![
                    ("amplitude", free(4.5)),
                    ("center", free(-2.4)),
                    ("sigma", free(0.55)),
                ],
            ),
            node(
                "b",
                ModelTypeStr::Gaussian,
                vec![
                    ("amplitude", free(2.8)),
                    ("center", free(0.25)),
                    ("sigma", free(0.65)),
                ],
            ),
            node(
                "l",
                ModelTypeStr::Lorentzian,
                vec![
                    ("amplitude", free(1.8)),
                    ("center", free(2.9)),
                    ("sigma", free(0.45)),
                ],
            ),
        ],
        vec![],
    )
}

/// Two Gaussians with `b.amplitude = 0.6 * a.amplitude` (an expression edge)
/// and a fixed `b.sigma`.
fn tied_graph() -> FitGraphSpec {
    graph(
        vec![
            node(
                "a",
                ModelTypeStr::Gaussian,
                vec![
                    ("amplitude", free(4.5)),
                    ("center", free(-2.4)),
                    ("sigma", free(0.55)),
                ],
            ),
            node(
                "b",
                ModelTypeStr::Gaussian,
                vec![
                    ("amplitude", fixed(0.0)),
                    ("center", free(0.25)),
                    ("sigma", fixed(0.7)),
                ],
            ),
        ],
        vec![ExprEdge {
            target_node: "b".into(),
            target_param: "amplitude".into(),
            expression: "0.6 * a.amplitude".into(),
        }],
    )
}

/// Two datasets: a shared Gaussian centre/width and one local amplitude
/// node per dataset.
fn multi_dataset_case(with_sigma: bool) -> (FitGraphSpec, Vec<MeasurementSpec>) {
    let shared = node(
        "shared",
        ModelTypeStr::Gaussian,
        vec![
            ("amplitude", free(1.0)),
            ("center", free(0.1)),
            ("sigma", free(0.9)),
        ],
    );
    let mut local0 = node(
        "local0",
        ModelTypeStr::Lorentzian,
        vec![
            ("amplitude", free(2.0)),
            ("center", free(2.0)),
            ("sigma", free(0.5)),
        ],
    );
    local0.dataset_index = Some(0);
    let mut local1 = node(
        "local1",
        ModelTypeStr::Lorentzian,
        vec![
            ("amplitude", free(1.0)),
            ("center", free(-2.0)),
            ("sigma", free(0.5)),
        ],
    );
    local1.dataset_index = Some(1);
    let g = graph(vec![shared, local0, local1], vec![]);

    let make = |seed: u64, n: usize, lc: f64, la: f64| {
        let x = grid(n, -5.0, 5.0);
        let eps = noise(seed, n);
        let y: Vec<f64> = x
            .iter()
            .zip(&eps)
            .map(|(&xi, e)| gauss(xi, 1.2, 0.0, 1.0) + lorentz(xi, la, lc, 0.4) + 0.02 * e)
            .collect();
        let sigma = with_sigma.then(|| vec![0.02; n]);
        let mut m = measurement(x, y, sigma);
        m.label = Some(format!("ds{seed}"));
        m
    };
    (g, vec![make(11, 53, 2.2, 2.5), make(12, 47, -1.8, 1.4)])
}

/// One Gaussian of a positive peak fitted to a flat, negative-mean spectrum:
/// the amplitude collapses, r² < 0 and the post-fit guard rewrites `message`.
fn degenerate_case() -> (FitGraphSpec, Vec<MeasurementSpec>) {
    let g = graph(
        vec![node(
            "p",
            ModelTypeStr::Gaussian,
            vec![
                ("amplitude", free(1.0)),
                ("center", free(0.0)),
                ("sigma", free(1.0)),
            ],
        )],
        vec![],
    );
    let x = grid(41, -5.0, 5.0);
    let y: Vec<f64> = noise(5, 41).iter().map(|e| -1.0 + 0.1 * e).collect();
    (g, vec![measurement(x, y, None)])
}

/// A Gaussian with zero amplitude start and no signal: the sigma and centre
/// columns of J vanish, so the covariance is not estimable.
fn no_covariance_case() -> (FitGraphSpec, Vec<MeasurementSpec>) {
    let g = graph(
        vec![node(
            "z",
            ModelTypeStr::Gaussian,
            vec![
                ("amplitude", fixed(0.0)),
                ("center", free(0.0)),
                ("sigma", free(1.0)),
            ],
        )],
        vec![],
    );
    let x = grid(41, -5.0, 5.0);
    let y = vec![0.0; 41];
    (g, vec![measurement(x, y, None)])
}

/// One free Gaussian with noise, whose fit ends at its minimum with every solver: the pins
/// of a covariance and its standard errors for the solvers that lose them on
/// [`four_kernel_graph`]. The tolerance is 1e-8, where no run stops at the rounding of the
/// cost, so the counters do not depend on the host.
fn one_gaussian_case(solver: &str) -> Case {
    let start = vec![
        ("amplitude", free(3.5)),
        ("center", free(-0.5)),
        ("sigma", free(0.9)),
    ];
    Case {
        name: Box::leak(format!("one_gaussian_{solver}").into_boxed_str()),
        graph: graph(vec![node("g", ModelTypeStr::Gaussian, start)], vec![]),
        datasets: global_case().1,
        options: FitOptionsSpec {
            tolerance: 1e-8,
            ..options(solver)
        },
        path: Path::LmFamily,
    }
}

/// Bounded single Gaussian for the differential-evolution path.
fn global_case() -> (FitGraphSpec, Vec<MeasurementSpec>) {
    let g = graph(
        vec![node(
            "p",
            ModelTypeStr::Gaussian,
            vec![
                ("amplitude", bounded(2.0, 0.1, 10.0)),
                ("center", bounded(0.5, -3.0, 3.0)),
                ("sigma", bounded(1.0, 0.1, 3.0)),
            ],
        )],
        vec![],
    );
    let x = grid(61, -5.0, 5.0);
    let eps = noise(21, 61);
    let y: Vec<f64> = x
        .iter()
        .zip(&eps)
        .map(|(&xi, e)| gauss(xi, 4.0, -0.7, 0.8) + 0.02 * e)
        .collect();
    (g, vec![measurement(x, y, None)])
}

/// Which construction path a case is meant to reach; asserted per case so a
/// routing change cannot silently empty a pin.
#[derive(Clone, Copy, Debug)]
enum Path {
    LmFamily,
    Varpro,
    Irls,
    Global,
}

struct Case {
    name: &'static str,
    graph: FitGraphSpec,
    datasets: Vec<MeasurementSpec>,
    options: FitOptionsSpec,
    path: Path,
}

fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for solver in [
        "lm",
        "lm-legacy",
        "trf",
        "geodesic",
        "dogleg",
        "newton-cg",
        "auto",
    ] {
        out.push(Case {
            name: Box::leak(format!("four_kernels_{solver}").into_boxed_str()),
            graph: four_kernel_graph(),
            datasets: vec![peaks_dataset(1, 81, false)],
            options: options(solver),
            path: Path::LmFamily,
        });
    }
    out.extend(["trf", "geodesic", "dogleg", "newton-cg", "lm-legacy"].map(one_gaussian_case));
    out.push(Case {
        name: "four_kernels_lm_sigma",
        graph: four_kernel_graph(),
        datasets: vec![peaks_dataset(2, 81, true)],
        options: options("lm"),
        path: Path::LmFamily,
    });
    out.push(Case {
        name: "three_peaks_varpro",
        graph: three_gaussian_graph(),
        datasets: vec![peaks_dataset(3, 81, false)],
        options: options("varpro"),
        path: Path::Varpro,
    });
    out.push(Case {
        name: "three_peaks_varpro_sigma",
        graph: three_gaussian_graph(),
        datasets: vec![peaks_dataset(4, 81, true)],
        options: options("varpro"),
        path: Path::Varpro,
    });
    out.push(Case {
        name: "three_peaks_auto_to_varpro",
        graph: three_gaussian_graph(),
        datasets: vec![peaks_dataset(3, 81, false)],
        options: options("auto"),
        path: Path::Varpro,
    });
    out.push(Case {
        name: "tied_fixed_lm",
        graph: tied_graph(),
        datasets: vec![peaks_dataset(6, 81, false)],
        options: options("lm"),
        path: Path::LmFamily,
    });
    let (g, d) = multi_dataset_case(false);
    out.push(Case {
        name: "multi_dataset_lm",
        graph: g,
        datasets: d,
        options: options("lm"),
        path: Path::LmFamily,
    });
    let (g, d) = multi_dataset_case(true);
    out.push(Case {
        name: "multi_dataset_lm_sigma",
        graph: g,
        datasets: d,
        options: options("lm"),
        path: Path::LmFamily,
    });
    for solver in ["irls", "irls:cauchy"] {
        out.push(Case {
            name: Box::leak(format!("three_peaks_{}", solver.replace(':', "_")).into_boxed_str()),
            graph: three_gaussian_graph(),
            datasets: vec![peaks_dataset(7, 81, false)],
            options: options(solver),
            path: Path::Irls,
        });
    }
    let (g, d) = global_case();
    out.push(Case {
        name: "bounded_gaussian_global",
        graph: g,
        datasets: d,
        // Explicit: an unseeded global fit draws its seed and is not a pin.
        options: FitOptionsSpec {
            seed: Some(42),
            ..options("global")
        },
        path: Path::Global,
    });
    let (g, d) = degenerate_case();
    out.push(Case {
        name: "degenerate_lm",
        graph: g,
        datasets: d,
        options: options("lm"),
        path: Path::LmFamily,
    });
    let (g, d) = no_covariance_case();
    out.push(Case {
        name: "no_covariance_lm",
        graph: g,
        datasets: d,
        options: options("lm"),
        path: Path::LmFamily,
    });
    out
}

/// Path-specific facts of each case, so a routing change fails loudly.
fn assert_path(case: &Case, r: &FitResultSpec) {
    match case.path {
        Path::Global => assert!(r.n_de_generations.is_some(), "{}: not global", case.name),
        Path::Varpro => {
            assert!(r.n_de_generations.is_none(), "{}", case.name);
            assert_eq!(r.n_iter, 0, "{}: varpro reports n_iter 0", case.name);
            assert!(r.cost_history.is_empty(), "{}: not varpro", case.name);
        }
        Path::Irls | Path::LmFamily => {
            assert!(r.n_de_generations.is_none(), "{}", case.name);
        }
    }
}

// ---------------------------------------------------------------------------
// Flattening
// ---------------------------------------------------------------------------

fn flatten(v: &Value, path: &str, out: &mut BTreeMap<String, String>) {
    match v {
        Value::Null => {
            out.insert(path.to_string(), "null".into());
        }
        Value::Bool(b) => {
            out.insert(path.to_string(), format!("bool:{b}"));
        }
        Value::Number(n) => {
            let enc = if let Some(u) = n.as_u64() {
                format!("u64:{u}")
            } else if let Some(i) = n.as_i64() {
                format!("i64:{i}")
            } else {
                let f = n.as_f64().expect("number is f64");
                format!("f64:{:016x}", f.to_bits())
            };
            out.insert(path.to_string(), enc);
        }
        Value::String(s) => {
            out.insert(path.to_string(), format!("str:{s}"));
        }
        Value::Array(items) => {
            if items.is_empty() {
                out.insert(path.to_string(), "array:empty".into());
            }
            for (i, item) in items.iter().enumerate() {
                flatten(item, &format!("{path}[{i}]"), out);
            }
        }
        Value::Object(map) => {
            if map.is_empty() {
                out.insert(path.to_string(), "object:empty".into());
            }
            for (k, item) in map {
                flatten(item, &format!("{path}/{k}"), out);
            }
        }
    }
}

/// `text` without what stands in parentheses: the figures a warning gives
/// per parameter, which are floats of the fit.
fn without_parentheses(text: &str) -> String {
    let mut depth = 0;
    text.chars()
        .filter(|&c| {
            depth += i32::from(c == '(');
            let keep = depth == 0;
            depth -= i32::from(c == ')');
            keep
        })
        .collect()
}

/// Replace every float bit pattern by its kind only (for foreign hosts).
fn structure_only(entries: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    entries
        .iter()
        .map(|(k, v)| {
            let v = if v.starts_with("f64:") {
                "f64".to_string()
            } else if k.starts_with("/warnings") {
                without_parentheses(v)
            } else {
                v.clone()
            };
            (k.clone(), v)
        })
        .collect()
}

/// The float at `path`, `None` when the entry is missing or not a float.
fn float(entries: &BTreeMap<String, String>, path: &str) -> Option<f64> {
    let bits = entries.get(path)?.strip_prefix("f64:")?;
    Some(f64::from_bits(u64::from_str_radix(bits, 16).ok()?))
}

/// Length of the last accepted step `δ` of the recorded run in the metric of
/// its covariance, `√(δᵀ·C⁻¹·δ)`. No parameter moved by more than this many
/// standard errors. 0 when the run reports no trajectory.
fn last_recorded_step(want: &BTreeMap<String, String>) -> f64 {
    let row = |path: &str| -> Vec<f64> {
        (0..)
            .map_while(|j| float(want, &format!("{path}[{j}]")))
            .collect()
    };
    let table = |path: &str| -> Vec<Vec<f64>> {
        (0..)
            .map(|i| row(&format!("{path}[{i}]")))
            .take_while(|r| !r.is_empty())
            .collect()
    };
    let (history, covariance) = (table("/params_history"), table("/covariance"));
    let Some([before, last]) = history.last_chunk::<2>() else {
        return 0.0;
    };
    let se: Vec<f64> = (0..last.len()).map(|i| covariance[i][i].sqrt()).collect();
    let correlation = DMatrix::from_fn(se.len(), se.len(), |i, j| {
        covariance[i][j] / (se[i] * se[j])
    });
    let step = DVector::from_fn(se.len(), |i, _| (last[i] - before[i]) / se[i]);
    let solved = correlation
        .cholesky()
        .expect("a positive definite covariance")
        .solve(&step);
    step.dot(&solved).sqrt()
}

/// Differences between the end points of the recorded and the new run that
/// the rounding errors of another platform do not explain.
///
/// Let `ρ = ε·‖y‖/‖r‖` be the rounding of the model values relative to the
/// residuals, both weighted by `1/σ`, and `se` a standard error.
///
/// * **Same counters.** The run took the same path. To first order an error
///   `e` of the residuals moves a parameter by at most `‖e‖·se/s` with
///   `s = ‖r‖/√dof`, that is by `ρ·√dof·se`. The geodesic step magnifies `e`
///   by `2/h² = 200`, and a factor of 10 is left for the steps before.
/// * **Other counters**, or a case of [`PATH_NOT_SHOWN_BY_COUNTERS`]. Whether a trial step is accepted can hang on the last
///   bit of the cost, and a refused one is tried again with more damping. A
///   damped step `δ_λ` differs from the undamped one by at most the length of
///   the undamped one in the metric of the covariance, whatever `λ` is. So the
///   length of the last recorded step ([`last_recorded_step`]) times `se` is
///   added.
/// * **`varpro`** reports neither counters nor a path. It stops where rounding
///   hides a lower cost, `η = 2ρ` relative to the cost. Two such points differ
///   by at most `2·√(η·dof)·se`.
/// * **Cost.** At a minimum it moves by `η`; a factor of 10 is left. The RSS
///   that `irls` reports is not what it minimises, so on another path it moves
///   to first order, by `4·√η`; the weighted cost is compared as well.
///
/// A parameter without a standard error was not fitted and has to agree
/// exactly.
fn end_point_differences(
    case: &Case,
    want: &BTreeMap<String, String>,
    got: &BTreeMap<String, String>,
) -> Vec<String> {
    let chi2 = float(want, "/chi2").expect("chi2");
    let y2: f64 = case
        .datasets
        .iter()
        .flat_map(|d| {
            d.y.iter().enumerate().map(|(i, y)| {
                let sigma = d.sigma.as_ref().map_or(1.0, |s| s[i]);
                (y / sigma).powi(2)
            })
        })
        .sum();
    let rho = if chi2 > 0.0 {
        f64::EPSILON * (y2 / chi2).sqrt()
    } else {
        0.0
    };
    let eta = 2.0 * rho;
    let dof: f64 = want["/dof"]
        .split(':')
        .nth(1)
        .and_then(|n| n.parse().ok())
        .expect("dof");
    let same_path = ["/n_iter", "/n_func_evals", "/n_jac_evals"]
        .iter()
        .all(|k| want.get(*k) == got.get(*k))
        && !PATH_NOT_SHOWN_BY_COUNTERS.contains(&case.name);

    let last_step = if same_path {
        0.0
    } else {
        last_recorded_step(want)
    };

    let mut limits: Vec<(String, f64)> = Vec::new();
    for path in want.keys() {
        let Some(name) = path
            .strip_prefix("/parameters/")
            .and_then(|p| p.strip_suffix("/value"))
        else {
            continue;
        };
        let se = float(want, &format!("/parameters/{name}/stderr")).unwrap_or(0.0);
        let rounding = 2000.0 * rho * dof.sqrt() * se;
        let limit = match case.path {
            Path::Varpro => 2.0 * (eta * dof).sqrt() * se,
            _ => rounding + last_step * se,
        };
        limits.push((path.clone(), limit));
    }
    let chi2_rtol = match case.path {
        Path::Irls if !same_path => 4.0 * eta.sqrt(),
        _ => 10.0 * eta,
    };
    limits.push(("/chi2".into(), chi2_rtol * chi2));
    let last_cost = want
        .keys()
        .filter(|k| k.starts_with("/cost_history["))
        .max();
    if let (Path::Irls, Some(path)) = (case.path, last_cost) {
        let cost = float(want, path).expect("cost");
        limits.push((path.clone(), 10.0 * eta * cost));
    }

    limits
        .into_iter()
        .filter_map(|(path, limit)| {
            let (w, g) = (float(want, &path)?, float(got, &path));
            let agrees = g.is_some_and(|g| (g - w).abs() <= limit);
            (!agrees).then(|| format!("{path}: want {w:e}, got {g:?}, allowed ±{limit:.1e}"))
        })
        .collect()
}

/// Where a run is compared with the recorded one.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Host {
    /// The recording CPU.
    Recorded,
    /// Another CPU under Linux on x86-64.
    OtherCpu,
    /// Another operating system or architecture.
    OtherPlatform,
}

/// The evaluations a case may report on another platform, where they are not
/// the recorded ones.
///
/// `irls` reports the counters of its last pass. That of `three_peaks_irls`
/// takes two steps. The second lowers the cost by 2 units in the last place, so
/// rounding alone decides whether a trial is refused: 1 evaluation at the start,
/// 2 accepted and `k` refused trials. After `k` refusals the damping is
/// `1e-3/3·2^(k(k+1)/2)`, at most 11 for `k ≤ 5`. At `k = 6` it is 700 and the
/// predicted decrease is a thirtieth of a unit in the last place, so such a
/// run stalls instead of converging.
///
/// `four_kernels_lm` ends with the width of its Voigt profile near 0. Twelve evaluations
/// do not hang on rounding: 1 at the start, 8 accepted and 3 refused in the third step, which
/// raise the cost a thousandfold or cross a width of 0. Its last step predicts a decrease of
/// `2e-11` of the cost at most, and rounding decides how many trials it takes. After 6 refusals the
/// predicted decrease is below a unit in the last place of the cost, so that only a rounding error can
/// still end the step; 10 are allowed. With the exponential, sine and cosine off by up to one unit
/// in the last place, 396 of 400 runs stay in this range, 314 of them with 14 evaluations.
fn allowed_evaluations(case: &Case) -> Option<std::ops::RangeInclusive<u64>> {
    match case.name {
        "three_peaks_irls" => Some(3..=8),
        "four_kernels_lm" => Some(12..=22),
        _ => None,
    }
}

/// The entries a run has to report for the recorded ones. The fixture is older than the
/// rule that an end point that is not stationary has no errors: there the covariance and the standard
/// errors are `null`, the distances to a fold are left out, and a free parameter without
/// another reason says `not_stationary`. The recorded errors stay
/// in the fixture as the scale of [`end_point_differences`].
fn expected(recorded: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    let mut entries = recorded.clone();
    if entries.get("/stationarity/stationary").map(String::as_str) != Some("bool:false") {
        return entries;
    }
    entries.retain(|k, _| {
        !k.starts_with("/covariance[") && !k.ends_with("/fold") && !k.ends_with("/fold_distance_se")
    });
    for (k, v) in &mut entries {
        if k.ends_with("/stderr") {
            *v = "null".into();
        }
    }
    entries.insert("/covariance".into(), "null".into());
    let free = recorded
        .iter()
        .filter(|(k, _)| k.starts_with("/covariance_param_order["))
        .filter_map(|(_, key)| key.strip_prefix("str:"));
    for key in free {
        entries
            .entry(format!("/parameters/{key}/stderr_reason"))
            .or_insert_with(|| "str:not_stationary".into());
    }
    entries
}

/// Leave out of both sides what a VarPro result reports since it has a covariance:
/// the matrix, and the standard error, its reason and the distance to a fold of
/// every derived quantity whose recorded reason is `no_covariance`. The fixture is
/// older. It applies to a recorded result with standard errors and no covariance,
/// which only VarPro gave; every other entry stays pinned.
/// `covariance_svd.rs` compares the matrix with that of `lm`.
fn without_varpro_covariance(
    want: &mut BTreeMap<String, String>,
    got: &mut BTreeMap<String, String>,
) {
    let has_errors = want.iter().any(|(k, v)| {
        k.starts_with("/parameters/") && k.ends_with("/stderr") && v.starts_with("f64:")
    });
    if !has_errors || want.get("/covariance").map(String::as_str) != Some("null") {
        return;
    }
    let gained: BTreeSet<String> = want
        .iter()
        .filter(|(_, reason)| *reason == "str:no_covariance")
        .filter_map(|(k, _)| k.strip_suffix("/stderr_reason"))
        .flat_map(|q| {
            ["stderr", "stderr_reason", "fold", "fold_distance_se"].map(|f| format!("{q}/{f}"))
        })
        .collect();
    let new = |k: &str| k == "/covariance" || k.starts_with("/covariance[") || gained.contains(k);
    want.retain(|k, _| !new(k));
    got.retain(|k, _| !new(k));
}

/// Every entry of `got` that differs from the [`expected`] one: bit for bit on the
/// recording host, otherwise in the structure and the end point. On another
/// platform [`allowed_evaluations`] applies.
fn pin_differences(
    case: &Case,
    want: &BTreeMap<String, String>,
    got: &BTreeMap<String, String>,
    host: Host,
) -> Vec<String> {
    let (mut want_cmp, mut got_cmp) = (expected(want), got.clone());
    without_varpro_covariance(&mut want_cmp, &mut got_cmp);
    if host != Host::Recorded {
        (want_cmp, got_cmp) = (structure_only(&want_cmp), structure_only(&got_cmp));
    }
    if let (Host::OtherPlatform, Some(allowed)) = (host, allowed_evaluations(case)) {
        let key = "/n_func_evals";
        let evaluations = got[key].strip_prefix("u64:").and_then(|n| n.parse().ok());
        if evaluations.is_some_and(|n| allowed.contains(&n)) {
            got_cmp.insert(key.into(), want[key].clone());
        }
    }
    let mut diffs: Vec<String> = want_cmp
        .iter()
        .filter(|(k, v)| got_cmp.get(*k) != Some(*v))
        .map(|(k, v)| format!("{k}: want {v}, got {:?}", got_cmp.get(k)))
        .chain(
            got_cmp
                .keys()
                .filter(|k| !want_cmp.contains_key(*k))
                .map(|k| format!("{k}: not pinned")),
        )
        .collect();
    if host != Host::Recorded {
        diffs.extend(end_point_differences(case, want, got));
    }
    diffs
}

/// The recorded cases of the fixture and the host they were recorded on.
fn fixture() -> (serde_json::Map<String, Value>, String) {
    let text = std::fs::read_to_string(fixture_path())
        .expect("tests/fixtures/result_pins.json is missing: it is never recorded implicitly");
    let fixture: Value = serde_json::from_str(&text).expect("fixture json");
    (
        fixture["cases"].as_object().expect("cases").clone(),
        fixture["host"].as_str().expect("host").to_string(),
    )
}

/// The recorded entries of one case.
fn recorded_entries(recorded: &Value) -> BTreeMap<String, String> {
    recorded["entries"]
        .as_object()
        .expect("entries")
        .iter()
        .map(|(k, v)| (k.clone(), v.as_str().expect("entry").to_string()))
        .collect()
}

/// `entries` without those under a top-level key of [`ADDED_TOP_LEVEL_KEYS`],
/// which are not pinned.
fn without_added_keys(entries: BTreeMap<String, String>) -> BTreeMap<String, String> {
    entries
        .into_iter()
        .filter(|(k, _)| {
            let top = k.trim_start_matches('/').split(['/', '[']).next();
            !top.is_some_and(|t| ADDED_TOP_LEVEL_KEYS.contains(&t))
        })
        .collect()
}

struct Pinned {
    schema_version: String,
    top_level_keys: Vec<String>,
    entries: BTreeMap<String, String>,
}

fn run_case(case: &Case) -> Pinned {
    let r = fit(&case.graph, case.datasets.clone(), &case.options)
        .unwrap_or_else(|e| panic!("{}: fit failed: {e}", case.name));
    assert_path(case, &r);
    let v = serde_json::to_value(&r).expect("serialise result");
    let top_level_keys: Vec<String> = v
        .as_object()
        .expect("result is an object")
        .keys()
        .cloned()
        .collect();
    let mut entries = BTreeMap::new();
    flatten(&v, "", &mut entries);
    Pinned {
        schema_version: r.schema_version.clone(),
        top_level_keys,
        entries,
    }
}

fn to_fixture(pins: &[(&str, Pinned)]) -> Value {
    let mut cases = serde_json::Map::new();
    for (name, p) in pins {
        let entries: serde_json::Map<String, Value> = p
            .entries
            .iter()
            .map(|(k, v)| (k.clone(), Value::String(v.clone())))
            .collect();
        cases.insert(
            (*name).to_string(),
            serde_json::json!({
                "schema_version": p.schema_version,
                "top_level_keys": p.top_level_keys,
                "entries": entries,
            }),
        );
    }
    serde_json::json!({
        "host": host_fingerprint(),
        "cases": cases,
    })
}

/// Every pinned request reports both point counts (no case masks a point,
/// so they are equal), each dataset slice reports its own, and `dof` is
/// `max(n_points_used − n_free, 1)` over the free parameters the covariance
/// is indexed by, with a `dof_clamped` warning exactly when clamped.
#[test]
fn every_case_reports_point_counts_and_dof_from_them() {
    for case in cases() {
        let r = fit(&case.graph, case.datasets.clone(), &case.options)
            .unwrap_or_else(|e| panic!("{}: fit failed: {e}", case.name));
        let total: usize = case.datasets.iter().map(|d| d.y.len()).sum();
        assert_eq!(r.n_points, Some(total), "{}", case.name);
        assert_eq!(r.n_points_used, Some(total), "{}", case.name);
        assert_eq!(r.best_fit.len(), total, "{}", case.name);
        assert_eq!(r.mask, None, "{}", case.name);
        if let Some(slices) = &r.dataset_slices {
            assert_eq!(slices.len(), case.datasets.len(), "{}", case.name);
            for (s, d) in slices.iter().zip(&case.datasets) {
                assert_eq!(s.n_points, d.y.len(), "{}", case.name);
                assert_eq!(s.n_points_used, Some(d.y.len()), "{}", case.name);
            }
        }
        let raw = total as i64 - r.covariance_param_order.len() as i64;
        assert_eq!(r.dof, raw.max(1), "{}: dof", case.name);
        assert_eq!(
            r.warnings
                .iter()
                .any(|w| w.kind == ResultWarningKind::DofClamped),
            raw < 1,
            "{}: dof_clamped",
            case.name
        );
    }
}

#[test]
#[ignore = "records the fixture; run only on purpose"]
fn record_result_pins() {
    let all = cases();
    let pins: Vec<(&str, Pinned)> = all.iter().map(|c| (c.name, run_case(c))).collect();
    let text = serde_json::to_string_pretty(&to_fixture(&pins)).expect("fixture json");
    let path = fixture_path();
    std::fs::create_dir_all(path.parent().expect("parent")).expect("fixture dir");
    std::fs::write(&path, text + "\n").expect("write fixture");
}

#[test]
fn result_pins_hold_for_requests_without_new_inputs() {
    let (recorded, host) = fixture();
    let test = "result_pins_hold_for_requests_without_new_inputs";
    let host = match comparison(test, Some(&host)) {
        Compared::Bits => Host::Recorded,
        Compared::OtherProcessor => Host::OtherCpu,
        Compared::OtherPlatform => Host::OtherPlatform,
    };

    let all = cases();
    let names: BTreeSet<&str> = all.iter().map(|c| c.name).collect();
    let recorded_names: BTreeSet<&str> = recorded.keys().map(String::as_str).collect();
    assert_eq!(names, recorded_names, "case list differs from the fixture");

    let added: BTreeSet<&str> = ADDED_TOP_LEVEL_KEYS.iter().copied().collect();
    for case in &all {
        let want = &recorded[case.name];
        let got = run_case(case);

        assert_eq!(
            Some(got.schema_version.as_str()),
            want["schema_version"].as_str(),
            "{}: schema_version",
            case.name
        );

        let want_keys: BTreeSet<&str> = want["top_level_keys"]
            .as_array()
            .expect("keys")
            .iter()
            .map(|k| k.as_str().expect("key"))
            .collect();
        let got_keys: BTreeSet<&str> = got.top_level_keys.iter().map(String::as_str).collect();
        let extra: BTreeSet<&str> = got_keys.difference(&want_keys).copied().collect();
        let missing: BTreeSet<&str> = want_keys.difference(&got_keys).copied().collect();
        assert!(
            missing.is_empty(),
            "{}: keys removed {missing:?}",
            case.name
        );
        assert!(
            extra.is_subset(&added),
            "{}: keys added without being listed {:?}",
            case.name,
            extra.difference(&added).collect::<Vec<_>>()
        );

        let got_entries = without_added_keys(got.entries);
        let diffs = pin_differences(case, &recorded_entries(want), &got_entries, host);
        assert!(
            diffs.is_empty(),
            "{}: {} pinned entries differ ({host:?}):\n{}",
            case.name,
            diffs.len(),
            diffs[..diffs.len().min(20)].join("\n")
        );
    }
}

/// The end points of all cases stay within the limits used on other hosts when
/// every data point is off by up to one unit in the last place, the error of
/// another exponential function. A run that such an error leads to another
/// number of accepted steps has no recorded end point to compare with; at most
/// a quarter of the runs may be of that kind.
#[test]
fn the_end_point_limits_accept_other_rounding() {
    let (recorded, _) = fixture();
    for case in cases() {
        let want = recorded_entries(&recorded[case.name]);
        let mut compared = 0;
        for seed in 0..20 {
            let mut nudged = Case {
                datasets: case.datasets.clone(),
                graph: case.graph.clone(),
                options: case.options.clone(),
                ..case
            };
            for d in &mut nudged.datasets {
                let error = noise(1000 + seed, d.y.len());
                for (y, e) in d.y.iter_mut().zip(error) {
                    *y *= 1.0 + 2.0 * e * f64::EPSILON;
                }
            }
            let got = run_case(&nudged).entries;
            if got.get("/n_iter") != want.get("/n_iter") {
                continue;
            }
            compared += 1;
            assert_eq!(
                end_point_differences(&case, &want, &got),
                Vec::<String>::new(),
                "{}, seed {seed}",
                case.name
            );
        }
        assert!(compared >= 15, "{}: {compared} of 20 compared", case.name);
    }
}

/// The run of every case on this host also passes the comparisons used on other
/// hosts, whatever entries it reports beyond the recorded ones.
#[test]
fn a_run_on_this_host_passes_the_comparison_on_other_hosts() {
    let (recorded, host) = fixture();
    let test = "a_run_on_this_host_passes_the_comparison_on_other_hosts";
    if host != host_fingerprint() {
        let _ = writeln!(
            std::io::stderr(),
            "{test}: does nothing, recorded on: {host}"
        );
        return;
    }
    for case in cases() {
        let want = recorded_entries(&recorded[case.name]);
        let got = without_added_keys(run_case(&case).entries);
        for host in [Host::OtherCpu, Host::OtherPlatform] {
            let diffs = pin_differences(&case, &want, &got, host);
            assert!(diffs.is_empty(), "{} on {host:?}: {diffs:?}", case.name);
        }
    }
}

/// The comparison used on other hosts accepts the recorded entries and refuses
/// an error of 1e-9 in any fitted parameter or in the cost, another termination
/// and another count. The error of a parameter is relative to its value, or to
/// its standard error where that is larger. `varpro` and the cases of
/// [`PATH_NOT_SHOWN_BY_COUNTERS`] have wider limits and are tested with 1e-4.
#[test]
fn the_comparison_on_other_hosts_refuses_wrong_values() {
    let (recorded, _) = fixture();
    for case in cases() {
        let want = recorded_entries(&recorded[case.name]);
        let refused = |what: &str, changes: &[(&str, String)]| {
            let mut got = expected(&want);
            for (path, value) in changes {
                got.insert((*path).to_string(), value.clone());
            }
            for host in [Host::OtherCpu, Host::OtherPlatform] {
                assert!(
                    !pin_differences(&case, &want, &got, host).is_empty(),
                    "{}: {what} passed on {host:?}",
                    case.name
                );
            }
        };
        assert!(pin_differences(&case, &want, &expected(&want), Host::OtherPlatform).is_empty());
        refused("termination", &[("/termination", "str:other".into())]);
        for path in ["/n_func_evals", "/n_iter", "/dof"] {
            refused(path, &[(path, "u64:999".into())]);
        }
        let bits = |v: f64| format!("f64:{:016x}", v.to_bits());
        let wide =
            matches!(case.path, Path::Varpro) || PATH_NOT_SHOWN_BY_COUNTERS.contains(&case.name);
        let rtol = if wide { 1e-4 } else { 1e-9 };
        let chi2 = float(&want, "/chi2").expect("chi2");
        if chi2 > 0.0 {
            refused("/chi2", &[("/chi2", bits(chi2 * (1.0 + 1e-9)))]);
        }
        for path in want.keys().filter(|k| k.starts_with("/parameters/")) {
            let Some(se) = path
                .strip_suffix("/value")
                .and_then(|p| float(&want, &format!("{p}/stderr")))
            else {
                continue;
            };
            let value = float(&want, path).expect("value");
            let wrong = value + rtol * value.abs().max(se);
            refused(path, &[(path, bits(wrong))]);
        }
    }
}

/// Only the evaluations of `three_peaks_irls` (3 to 8) and of `four_kernels_lm` (12 to 22) may
/// differ from the record, and only on another platform.
#[test]
fn only_the_evaluations_of_two_cases_have_a_range_and_only_on_another_platform() {
    let (recorded, _) = fixture();
    for case in cases() {
        let want = recorded_entries(&recorded[case.name]);
        if want["/n_func_evals"] == "null" {
            continue;
        }
        for n in 1..=24 {
            let mut got = expected(&want);
            got.insert("/n_func_evals".into(), format!("u64:{n}"));
            let is_recorded = got == expected(&want);
            let in_range = match case.name {
                "three_peaks_irls" => (3..=8).contains(&n),
                "four_kernels_lm" => (12..=22).contains(&n),
                _ => false,
            };
            for (host, accepted) in [
                (Host::Recorded, is_recorded),
                (Host::OtherCpu, is_recorded),
                (Host::OtherPlatform, is_recorded || in_range),
            ] {
                assert_eq!(
                    pin_differences(&case, &want, &got, host).is_empty(),
                    accepted,
                    "{}, {n} evaluations, {host:?}",
                    case.name
                );
            }
        }
    }
}

/// `auto` is the solver it picks, bit for bit and on every host, since both
/// runs happen here.
#[test]
fn auto_gives_the_bits_of_the_solver_it_picks() {
    let all = cases();
    let run = |name: &str| {
        let case = all.iter().find(|c| c.name == name).expect("a case");
        run_case(case).entries
    };
    for (auto, picked) in [
        ("four_kernels_auto", "four_kernels_trf"),
        ("three_peaks_auto_to_varpro", "three_peaks_varpro"),
    ] {
        assert!(run(auto) == run(picked), "{auto} differs from {picked}");
    }
}

/// The warnings of every pinned case: `no_covariance_lm` is the one case
/// whose free parameters the data do not determine (its centre and sigma
/// columns of J vanish), so it alone carries `parameter_unidentified`, naming
/// exactly those two parameters. No pin carries `covariance_ill_conditioned`:
/// every pinned covariance is computed to working precision, and the
/// near-singularity scan of a covariance that exists fires on none of them.
#[test]
fn only_the_no_covariance_pin_warns_of_unidentified_parameters() {
    use spectrafit_types::ResultWarningKind;
    for case in cases() {
        let r = fit(&case.graph, case.datasets.clone(), &case.options)
            .unwrap_or_else(|e| panic!("{}: fit failed: {e}", case.name));
        assert!(
            r.warnings
                .iter()
                .all(|w| w.kind != ResultWarningKind::CovarianceIllConditioned),
            "{}: {:?}",
            case.name,
            r.warnings
        );
        let unidentified: Vec<&str> = r
            .warnings
            .iter()
            .filter(|w| w.kind == ResultWarningKind::ParameterUnidentified)
            .map(|w| w.message.as_str())
            .collect();
        if case.name == "no_covariance_lm" {
            assert_eq!(unidentified.len(), 1, "{}: {unidentified:?}", case.name);
            assert!(
                unidentified[0].contains(": z.center, z.sigma;"),
                "{}: {}",
                case.name,
                unidentified[0]
            );
            assert!(r.covariance.is_none());
        } else {
            assert!(unidentified.is_empty(), "{}: {unidentified:?}", case.name);
        }
    }
}
