//! The runs of the iterative solvers, compared bit for bit with a recording.
//!
//! Every case records the end point, the cost, the counters and the histories of a run. The
//! recording was made on the commit named in the fixture, one that still has the control loops
//! from before the drivers were rewritten as a state with steps. It holds the scenarios of `parity.rs`, the
//! problems of the Levenberg-Marquardt crate, one problem for every stop reason, and random
//! graphs with bounds, ties, masks, scales and small budgets. The bits hold on the recording processor;
//! on another one the scenarios have to agree to 1e-5.
//!
//! Recording: `cargo test -p spectrafit-solver --test state_machine_parity -- --ignored`, with
//! the commit in the environment variable `RECORDED_AT`.

#[path = "../../spectrafit-graph/tests/common/bits.rs"]
mod bits;
#[path = "../../spectrafit-levenberg-marquardt/tests/common/problems.rs"]
mod problems;
#[path = "../../spectrafit-levenberg-marquardt/tests/common/recorded.rs"]
mod recorded;
// The list of solvers of a scenario is not read here: every one runs under all of them.
#[allow(dead_code)]
#[path = "common/parity_scenarios.rs"]
mod scenarios;

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use bits::digest;
use faer::MatMut;
use scenarios::{options, Scenario};
use serde::{Deserialize, Serialize};
use serde_json::json;
use spectrafit_dogleg::TrustRegionConfig;
use spectrafit_levenberg_marquardt::{
    minimize, Report, StepKind, StrategyConfig, Termination, TrustRegionProblem,
};
use spectrafit_solver::fit;
use spectrafit_types::{CoreError, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec};

/// The solvers whose control loop is recorded, the four of the Levenberg-Marquardt loop first.
const SOLVERS: [&str; 6] = ["lm", "trf", "geodesic", "auto", "dogleg", "newton-cg"];
/// Random graphs.
const RANDOM: u64 = 48;

/// What a run is compared by. `chi2` is the cost of a run without a graph.
#[derive(Debug, PartialEq, Serialize, Deserialize)]
struct Run {
    end: String,
    parameters: String,
    chi2: String,
    n_iter: u64,
    n_func_evals: Option<u64>,
    n_jac_evals: Option<u64>,
    histories: String,
}

#[derive(Serialize, Deserialize)]
struct Recording {
    commit: String,
    host: String,
    /// The parameters of the scenarios, for the comparison on another processor.
    values: BTreeMap<String, Vec<f64>>,
    runs: BTreeMap<String, Run>,
}

fn of_fit(r: &FitResultSpec) -> Run {
    let histories = r.cost_history.iter().chain(&r.gradient_norm_history);
    let histories = histories.chain(r.params_history.iter().flatten());
    Run {
        end: r.message.clone(),
        parameters: digest(r.parameters.values().map(|p| p.value)),
        chi2: digest([r.chi2]),
        n_iter: r.n_iter,
        n_func_evals: r.n_func_evals,
        n_jac_evals: r.n_jac_evals,
        histories: digest(histories.copied()),
    }
}

fn scenarios() -> [Scenario; 9] {
    [
        scenarios::single_gaussian(),
        scenarios::two_gaussians(),
        scenarios::gaussian_plus_constant(),
        scenarios::sigma_weighted(),
        scenarios::bounded_gaussian(),
        scenarios::tied_pair(),
        scenarios::inside_bounds(),
        scenarios::many_peaks(),
        scenarios::single_gaussian_other_steps(),
    ]
}

/// The scenarios under every solver, by `scenario/solver`.
fn scenario_fits() -> BTreeMap<String, FitResultSpec> {
    let runs = scenarios().into_iter().flat_map(|s| {
        SOLVERS.map(|solver| {
            let r = fit(&s.graph, vec![s.data.clone()], &options(solver)).expect("a fit");
            (format!("{}/{solver}", s.name), r)
        })
    });
    runs.collect()
}

/// A number in `[0, 1)` from the seed `i` (SplitMix64).
fn uniform(i: u64) -> f64 {
    let mut z = i.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
}

/// Graph, data and options number `case`: one to three peaks with bounds, some of them
/// active, ties, scales, masks, weights and budgets that end a run early.
fn random_fit(case: u64) -> (FitGraphSpec, MeasurementSpec, FitOptionsSpec) {
    let mut at = 1000 * case;
    let mut next = || {
        at += 1;
        uniform(at)
    };
    let n_peaks = 1 + case % 3;
    let mut nodes = Vec::new();
    let mut truth = Vec::new();
    for k in 0..n_peaks {
        let (a, c, s) = (
            1.0 + 4.0 * next(),
            -3.0 + 3.0 * k as f64 + next(),
            0.3 + 0.6 * next(),
        );
        truth.push((a, c, s));
        let mut parameter = |value: f64, spread: f64, low: f64| {
            let start = (value + spread * (next() - 0.5)).max(low + 0.05);
            let mut spec = json!({ "value": start, "min": null, "max": null, "vary": true });
            match (4.0 * next()) as u32 {
                // The minimum outside the box: the parameter ends on its bound.
                0 => spec["max"] = json!(start.max(value - 0.2)),
                1 => {
                    spec["min"] = json!(low);
                    spec["max"] = json!(start + 5.0);
                }
                2 => spec["min"] = json!(low),
                _ => {}
            }
            if next() < 0.2 {
                spec["scale"] = json!(3.0);
            }
            spec
        };
        let model = ["gaussian", "lorentzian"][next_kind(case, k) as usize];
        nodes.push(
            json!({ "id": format!("p{k}"), "model_type": model, "parameters": {
                "amplitude": parameter(a, 6.0, 0.0),
                "center": parameter(c, 1.5, -20.0),
                "sigma": parameter(s, 0.8, 0.02),
            }}),
        );
    }
    let tied = n_peaks > 1 && case.is_multiple_of(2);
    let ties = if tied {
        json!([{ "target_node": "p1", "target_param": "sigma", "expression": "1.1 * p0.sigma" }])
    } else {
        json!([])
    };
    let graph = json!({ "schema_version": "0.1", "nodes": nodes, "expr_edges": ties });
    let x = scenarios::grid(90, -5.0, 6.0);
    let peaks = |x: f64| -> f64 {
        let heights = truth
            .iter()
            .map(|&(a, c, s)| scenarios::gaussian(x, a, c, s));
        heights.sum()
    };
    let y: Vec<f64> = x.iter().map(|&x| peaks(x) + 0.1 * (next() - 0.5)).collect();
    let mut data = scenarios::data(x, y);
    if case.is_multiple_of(5) {
        data.mask = Some((0..90).map(|i| i % 7 != 3).collect());
    }
    if case % 4 == 1 {
        data.sigma = Some((0..90).map(|i| 0.05 + 0.001 * f64::from(i)).collect());
    }
    let tolerance = [1e-8, 1e-12, 1e-4][(case % 3) as usize];
    let options = json!({
        "solver": "lm",
        "max_iterations": if case % 6 == 5 { 4 } else { 200 },
        "tolerance": tolerance,
        "jacobian": if case % 8 == 7 { "finite_difference" } else { "analytic" },
    });
    (
        serde_json::from_value(graph).expect("graph"),
        data,
        serde_json::from_value(options).expect("options"),
    )
}

/// Which model the peak `k` of the graph number `case` has.
fn next_kind(case: u64, k: u64) -> u64 {
    (case / 3 + k) % 2
}

/// The random graphs under every solver, and under those that call a driver more than once.
fn random_fits() -> BTreeMap<String, Run> {
    let mut runs = BTreeMap::new();
    for case in 0..RANDOM {
        let (graph, data, options) = random_fit(case);
        for solver in SOLVERS.into_iter().chain(["irls:huber"]) {
            let options = FitOptionsSpec {
                solver: solver.into(),
                ..options.clone()
            };
            let run = match fit(&graph, vec![data.clone()], &options) {
                Ok(r) => of_fit(&r),
                Err(e) => failed(&e.to_string()),
            };
            runs.insert(format!("random{case:02}/{solver}"), run);
        }
    }
    runs
}

fn failed(end: &str) -> Run {
    Run {
        end: end.into(),
        parameters: String::new(),
        chi2: String::new(),
        n_iter: 0,
        n_func_evals: None,
        n_jac_evals: None,
        histories: String::new(),
    }
}

/// Residuals and Jacobian (row by row) as functions of two parameters, each without a value where it
/// cannot be evaluated.
struct Plane {
    x: [f64; 2],
    bounds: Option<[(f64, f64); 2]>,
    residuals: fn([f64; 2]) -> Option<[f64; 4]>,
    jacobian: fn([f64; 2]) -> Option<[[f64; 2]; 4]>,
}

fn refused() -> CoreError {
    CoreError::Solver("no value here".into())
}

impl TrustRegionProblem for Plane {
    fn n_residuals(&self) -> usize {
        4
    }
    fn n_params(&self) -> usize {
        2
    }
    fn params(&self) -> Vec<f64> {
        self.x.to_vec()
    }
    fn set_params(&mut self, p: &[f64]) {
        self.x = [p[0], p[1]];
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        let values = (self.residuals)(self.x).ok_or_else(refused)?;
        for (i, v) in values.into_iter().enumerate() {
            r[(i, 0)] = v;
        }
        Ok(())
    }
    fn jacobian_into(&mut self, mut j: MatMut<'_, f64>) -> Result<(), CoreError> {
        let rows = (self.jacobian)(self.x).ok_or_else(refused)?;
        for (i, row) in rows.into_iter().enumerate() {
            for (c, v) in row.into_iter().enumerate() {
                j[(i, c)] = v;
            }
        }
        Ok(())
    }
    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        self.bounds.map(|b| b.to_vec())
    }
}

/// Any of the problems, as a value that a driver takes.
struct Any(Box<dyn TrustRegionProblem>);

impl TrustRegionProblem for Any {
    fn n_residuals(&self) -> usize {
        self.0.n_residuals()
    }
    fn n_params(&self) -> usize {
        self.0.n_params()
    }
    fn params(&self) -> Vec<f64> {
        self.0.params()
    }
    fn set_params(&mut self, p: &[f64]) {
        self.0.set_params(p);
    }
    fn residuals_into(&mut self, r: MatMut<'_, f64>) -> Result<(), CoreError> {
        self.0.residuals_into(r)
    }
    fn jacobian_into(&mut self, j: MatMut<'_, f64>) -> Result<(), CoreError> {
        self.0.jacobian_into(j)
    }
    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        self.0.bounds()
    }
}

/// The least-squares line through four points, `r = a + b t - y`.
fn line([a, b]: [f64; 2]) -> Option<[f64; 4]> {
    Some([a - 1.0, a + b - 1.5, a + 2.0 * b - 3.2, a + 3.0 * b - 3.9])
}
fn line_slopes(_: [f64; 2]) -> Option<[[f64; 2]; 4]> {
    Some([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0], [1.0, 3.0]])
}

/// The two-parameter form of Powell's singular function: the Jacobian loses its rank at the
/// minimum 0, and every step gains a constant factor only.
fn singular([a, b]: [f64; 2]) -> Option<[f64; 4]> {
    let (u, v) = (a - 2.0 * b, a + b);
    Some([u * u, 3.0 * v * v, u * v, 0.0])
}
fn singular_slopes([a, b]: [f64; 2]) -> Option<[[f64; 2]; 4]> {
    let (u, v) = (a - 2.0 * b, a + b);
    let rows = [
        [2.0 * u, -4.0 * u],
        [6.0 * v, 6.0 * v],
        [u + v, u - 2.0 * v],
        [0.0, 0.0],
    ];
    Some(rows)
}

/// The problems of the drivers beside the graphs, by name.
fn problem(name: &str) -> Any {
    let plane = |x, residuals, jacobian| Plane {
        x,
        bounds: None,
        residuals,
        jacobian,
    };
    let inf = f64::INFINITY;
    let made = match name {
        "line" => plane([5.0, -3.0], line, line_slopes),
        "line_at_minimum" => plane([0.88, 1.013_333_333_333_333_4], line, line_slopes),
        // The minimum lies outside the box, the start inside it or on its edge.
        "line_in_a_box" => Plane {
            bounds: Some([(1.2, inf), (-4.0, 6.0)]),
            ..plane([5.0, -3.0], line, line_slopes)
        },
        "line_from_an_edge" => Plane {
            bounds: Some([(1.2, 5.0), (0.0, 0.5)]),
            ..plane([1.2, 0.5], line, line_slopes)
        },
        // Every parameter is held at the start.
        "line_in_a_corner" => Plane {
            bounds: Some([(3.0, inf), (2.0, inf)]),
            ..plane([3.0, 2.0], line, line_slopes)
        },
        "singular" => plane([3.0, -1.0], singular, singular_slopes),
        "solved" => plane([0.0, 0.0], singular, singular_slopes),
        "downhill_called_uphill" => plane([5.0, -3.0], line, |x| {
            line_slopes(x).map(|rows| rows.map(|row| row.map(|v| -v)))
        }),
        "no_residuals" => plane([1.0, 1.0], |_| None, line_slopes),
        "infinite_residuals" => plane([1.0, 1.0], |_| Some([f64::INFINITY; 4]), line_slopes),
        "no_jacobian" => plane([5.0, -3.0], line, |_| None),
        "nan_jacobian" => plane([5.0, -3.0], line, |_| Some([[f64::NAN; 2]; 4])),
        "no_residuals_away" => plane(
            [5.0, -3.0],
            |x| line(x).filter(|_| x[1] <= -3.0),
            line_slopes,
        ),
        "nan_away" => plane(
            [5.0, -3.0],
            |x| {
                if x[1] > -1.0 {
                    Some([f64::NAN; 4])
                } else {
                    line(x)
                }
            },
            line_slopes,
        ),
        // The gate evaluates the point on the edge, which has no value.
        "no_residuals_on_the_edge" => Plane {
            bounds: Some([(0.0, inf), (0.0, inf)]),
            ..plane(
                [0.2, 3.0],
                |x| line([x[0] + 4.0, x[1]]).filter(|_| x[0] > 0.0),
                line_slopes,
            )
        },
        "cost_rises_on_the_edge" => Plane {
            bounds: Some([(0.0, inf), (0.0, inf)]),
            ..plane(
                [0.2, 3.0],
                |x| {
                    line([x[0] + 4.0, x[1]])
                        .map(|r| r.map(|v| if x[0] > 0.0 { v } else { 9.0 * v }))
                },
                line_slopes,
            )
        },
        other => return Any(problems::golden_problem(other).0),
    };
    Any(Box::new(made))
}

const PROBLEMS: [&str; 19] = [
    "linear",
    "rosenbrock",
    "twoexp",
    "line",
    "line_at_minimum",
    "line_in_a_box",
    "line_from_an_edge",
    "line_in_a_corner",
    "singular",
    "solved",
    "downhill_called_uphill",
    "no_residuals",
    "infinite_residuals",
    "no_jacobian",
    "nan_jacobian",
    "no_residuals_away",
    "nan_away",
    "no_residuals_on_the_edge",
    "cost_rises_on_the_edge",
];

/// The Levenberg-Marquardt configurations by name.
fn configurations() -> Vec<(&'static str, StrategyConfig)> {
    let base = StrategyConfig::default();
    let exact = StrategyConfig {
        ftol: 0.0,
        xtol: 0.0,
        gtol: 0.0,
        ..base
    };
    let svd = StrategyConfig {
        kind: StepKind::SvdSecular,
        ..base
    };
    let geodesic = StrategyConfig {
        geodesic: true,
        ..base
    };
    vec![
        ("lm", base),
        ("svd", svd),
        ("geodesic", geodesic),
        ("exact", exact),
        (
            "exact_unjudged",
            StrategyConfig {
                judge_stall: false,
                ..exact
            },
        ),
        (
            "geodesic_exact",
            StrategyConfig {
                geodesic: true,
                ..exact
            },
        ),
        (
            "ftol",
            StrategyConfig {
                ftol: 1e-3,
                ..exact
            },
        ),
        (
            "gtol",
            StrategyConfig {
                gtol: 1e-6,
                ..exact
            },
        ),
        (
            "xtol",
            StrategyConfig {
                xtol: 1e-3,
                ..exact
            },
        ),
        (
            "evaluations_1",
            StrategyConfig {
                max_nfev: 1,
                ..exact
            },
        ),
        (
            "evaluations_4",
            StrategyConfig {
                max_nfev: 4,
                ..exact
            },
        ),
        (
            "evaluations_5_geodesic",
            StrategyConfig {
                max_nfev: 5,
                ..geodesic
            },
        ),
        (
            "steps_2",
            StrategyConfig {
                max_iter: 2,
                ..exact
            },
        ),
        (
            "large_lambda",
            StrategyConfig {
                initial_lambda: 1e6,
                ..base
            },
        ),
        (
            "no_rule_at_bounds",
            StrategyConfig {
                boundary_fraction: 0.0,
                ..base
            },
        ),
    ]
}

/// The runs of the drivers on the problems, with the stop reason of each.
fn driver_runs() -> BTreeMap<String, (Run, Termination)> {
    faer::set_global_parallelism(faer::Par::Seq);
    let mut runs = BTreeMap::new();
    let mut add = |name: String, end: Vec<f64>, r: Report| {
        let histories = r.cost_history.iter().chain(&r.gradient_norm_history);
        let histories = histories.chain(r.params_history.iter().flatten());
        let run = Run {
            end: format!("{:?}", r.termination),
            parameters: digest(end),
            chi2: digest([r.cost, r.gradient_norm]),
            n_iter: r.n_iter as u64,
            n_func_evals: Some(r.n_residual_evals as u64),
            n_jac_evals: Some(r.n_jacobian_evals as u64),
            histories: digest(histories.copied()),
        };
        runs.insert(name, (run, r.termination));
    };
    for name in PROBLEMS {
        for (label, config) in configurations() {
            let mut p = problem(name);
            let report = minimize(&mut p, &config);
            add(format!("{name}/{label}"), p.params(), report);
            let radius = TrustRegionConfig {
                ftol: config.ftol,
                xtol: config.xtol,
                gtol: config.gtol,
                max_nfev: config.max_nfev,
                max_iter: config.max_iter,
                ..Default::default()
            };
            let mut p = problem(name);
            let report = spectrafit_dogleg::minimize(&mut p, &radius);
            add(format!("{name}/{label}/dogleg"), p.params(), report);
            let mut p = problem(name);
            let report = spectrafit_newton_cg::minimize(&mut p, &radius);
            add(format!("{name}/{label}/newton-cg"), p.params(), report);
        }
    }
    runs
}

fn fixture() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/state_machine_parity.json")
}

fn recording(commit: String) -> Recording {
    let fits = scenario_fits();
    let mut runs: BTreeMap<_, _> = fits.iter().map(|(k, r)| (k.clone(), of_fit(r))).collect();
    runs.extend(random_fits());
    runs.extend(driver_runs().into_iter().map(|(k, (run, _))| (k, run)));
    let values = fits.iter().map(|(k, r)| {
        let values = r.parameters.values().map(|p| p.value);
        (k.clone(), values.collect())
    });
    Recording {
        commit,
        host: recorded::host_fingerprint(),
        values: values.collect(),
        runs,
    }
}

#[test]
fn every_run_repeats_the_recorded_bits() {
    let text = std::fs::read_to_string(fixture()).expect("a recording");
    let want: Recording = serde_json::from_str(&text).expect("a recording");
    let got = recording(want.commit.clone());
    let names = |r: &Recording| r.runs.keys().cloned().collect::<BTreeSet<_>>();
    assert_eq!(names(&want), names(&got));
    let compared = recorded::comparison("every_run_repeats_the_recorded_bits", Some(&want.host));
    if compared == recorded::Compared::Bits {
        for (name, run) in &want.runs {
            assert_eq!(*run, got.runs[name], "{name}");
        }
    }
    for (name, values) in &want.values {
        // The data of the tied pair are 0, so only its curve is determined.
        if name.starts_with("tied_pair") {
            continue;
        }
        for (w, g) in values.iter().zip(&got.values[name]) {
            let close = (w.abs() - g.abs()).abs() <= 1e-5 * w.abs().max(1.0);
            assert!(close, "{name}: {w} vs {g}");
        }
    }
}

/// The problems end in every way the drivers know, and trials are rejected on the way.
#[test]
fn the_problems_cover_every_stop_reason() {
    let runs = driver_runs();
    for solver in ["dogleg", "newton-cg", "lm"] {
        let ends: BTreeSet<String> = runs
            .iter()
            .filter(|(name, _)| match solver {
                "lm" => name.matches('/').count() == 1,
                radius => name.ends_with(radius),
            })
            .map(|(_, (run, _))| run.end.clone())
            .collect();
        let mut all = BTreeSet::from(
            [
                Termination::Gtol,
                Termination::Ftol,
                Termination::Xtol,
                Termination::ResidualsZero,
                Termination::MaxEval,
                Termination::NoImprovement,
                Termination::NumericalError,
            ]
            .map(|t| format!("{t:?}")),
        );
        if solver == "lm" {
            all.insert(format!("{:?}", Termination::ConvergedAtFloor));
        }
        assert_eq!(ends, all, "{solver}");
    }
    let rejected = |run: &Run| run.n_func_evals > Some(run.n_iter + 1);
    assert!(runs.values().filter(|(run, _)| rejected(run)).count() > 50);
}

#[test]
#[ignore = "writes the recording"]
fn record() {
    let recording = recording(std::env::var("RECORDED_AT").expect("RECORDED_AT"));
    let text = serde_json::to_string_pretty(&recording).expect("json");
    std::fs::write(fixture(), text + "\n").expect("written");
}
