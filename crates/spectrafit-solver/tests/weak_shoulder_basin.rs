//! A weak shoulder next to a strong peak must stay in its basin.
//!
//! The problem: a constant of 10, a Gaussian of height 100 at 50 with width 4,
//! and a Gaussian shoulder of height 3 at 58 with width 3, under Gaussian
//! noise of SD 0.5 on 401 points over `[0, 100]`. Heights are bounded below by
//! 0, widths by 0.1 (one-sided bounds only). Starts are 5 % off in heights,
//! widths and the constant and `0.1 · width` off in the centres. The replicates
//! (noise and starts) are recorded in `fixtures/weak_shoulder_replicates.json`
//! from a numpy PCG64 generator, so the named replicates below are the same
//! draws on every host.
//!
//! With the per-column Moré damping of the LM driver the columns of the
//! shoulder parameters are small next to the main peak's, so the shoulder
//! subspace is almost undamped: the first accepted step can move the shoulder
//! centre by 6 to 9 and drive its height below 0. The plain projected step
//! clamped that height to exactly 0, a trap the fit did not leave (`χ²` excess
//! of +180 to +285 on replicates 140, 230, 267, 290 and 977). The driver's
//! fraction-to-boundary rule (a step covers at most a fraction of the distance
//! to a finite bound) keeps the height off the bound on that step, and the
//! fit stays in the basin.
//!
//! The reference is the recorded fixture, not another solver: an exit is
//! `χ²(end) − χ²(truth) > 1`, both weighted with SD 0.5, against the
//! `chi2_truth` recorded per replicate; and an end point in the basin keeps a
//! positive shoulder height and a shoulder centre within two true widths of
//! the true centre (the in-basin end points lie within 4.4 of it, the exits
//! 6.1 to 9.5 away). Replicate 514 is exempt from the centre check: two minima
//! compete there, and the lower one has the shoulder at 51. `lm`, `trf` and
//! `auto` share the driver and take the same steps on one-sided bounds, so
//! all three are run and must agree bit for bit; `geodesic` takes its own
//! steps and is checked against the basin on its own.
use std::collections::HashMap;
use std::path::PathBuf;

use serde_json::Value;
use spectrafit_solver::fit;
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec,
};

/// Replicates whose fit left the basin under the plain projected step.
const KNOWN_EXITS: [u64; 5] = [140, 230, 267, 290, 977];

/// Replicate with two competing minima, exempt from the shoulder-centre check.
const COMPETING_MINIMUM: u64 = 514;

/// Largest `χ²` excess over the truth that still counts as in the basin.
const EXIT_EXCESS: f64 = 1.0;

/// Largest shoulder-centre distance from the truth in the basin, in true
/// shoulder widths.
const CENTRE_WIDTHS: f64 = 2.0;

/// Index of the shoulder height in the fixture's parameter order.
const SHOULDER_AMPLITUDE: usize = 4;

/// Index of the shoulder centre in the fixture's parameter order.
const SHOULDER_CENTER: usize = 5;

/// Index of the shoulder width in the fixture's parameter order.
const SHOULDER_SIGMA: usize = 6;

/// One recorded replicate: start in [`Fixture::order`], data and `χ²` at the truth.
struct Replicate {
    id: u64,
    start: Vec<f64>,
    y: Vec<f64>,
    chi2_truth: f64,
}

/// The recorded problem: parameter order, noise SD, axis and replicates.
struct Fixture {
    order: Vec<String>,
    sigma: f64,
    x: Vec<f64>,
    replicates: Vec<Replicate>,
    truth: Vec<f64>,
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|e| e.as_f64().expect("number"))
        .collect()
}

/// Read `fixtures/weak_shoulder_replicates.json`.
///
/// # Panics
///
/// If the fixture is missing or malformed.
fn load() -> Fixture {
    load_named("weak_shoulder_replicates.json")
}

/// The fixture `name` under `tests/fixtures/`.
fn load_named(name: &str) -> Fixture {
    load_path(
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name),
    )
}

/// The fresh replicates: `fixtures/weak_shoulder_fresh.json`, or the file
/// named by the environment variable `WEAK_SHOULDER_FRESH` (for another seed
/// written by `scripts/generate_weak_shoulder_fresh.py --seed … --out …`).
fn load_fresh() -> Fixture {
    match std::env::var_os("WEAK_SHOULDER_FRESH") {
        Some(path) => load_path(PathBuf::from(path)),
        None => load_named("weak_shoulder_fresh.json"),
    }
}

/// The fixture at `path`.
fn load_path(path: PathBuf) -> Fixture {
    let doc: Value = serde_json::from_str(&std::fs::read_to_string(path).expect("fixture"))
        .expect("fixture json");
    let order = doc["parameter_order"]
        .as_array()
        .expect("order")
        .iter()
        .map(|k| k.as_str().expect("key").to_string())
        .collect();
    let n = doc["x"]["n"].as_u64().expect("n") as usize;
    let (x0, dx) = (
        doc["x"]["start"].as_f64().expect("start"),
        doc["x"]["step"].as_f64().expect("step"),
    );
    let replicates = doc["replicates"]
        .as_array()
        .expect("replicates")
        .iter()
        .map(|r| Replicate {
            id: r["replicate"].as_u64().expect("id"),
            start: floats(&r["start"]),
            y: floats(&r["y"]),
            chi2_truth: r["chi2_truth"].as_f64().expect("chi2_truth"),
        })
        .collect();
    Fixture {
        order,
        sigma: doc["sigma"].as_f64().expect("sigma"),
        x: (0..n).map(|i| x0 + dx * i as f64).collect(),
        replicates,
        truth: floats(&doc["truth"]),
    }
}

fn param(value: f64, min: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    }
}

/// Constant + main Gaussian + shoulder Gaussian at `start` (fixture order).
fn graph(start: &[f64]) -> FitGraphSpec {
    let free = f64::NEG_INFINITY;
    let gaussian = |id: &str, p: &[f64]| ModelNodeSpec {
        shared: Default::default(),
        id: id.to_string(),
        model_type: ModelTypeStr::Gaussian,
        dataset_index: None,
        parameters: HashMap::from([
            ("amplitude".to_string(), param(p[0], 0.0)),
            ("center".to_string(), param(p[1], free)),
            ("sigma".to_string(), param(p[2], 0.1)),
        ])
        .into_iter()
        .collect(),
        table: None,
    };
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![
            ModelNodeSpec {
                shared: Default::default(),
                id: "bg".to_string(),
                model_type: ModelTypeStr::Constant,
                dataset_index: None,
                parameters: HashMap::from([("c".to_string(), param(start[0], free))])
                    .into_iter()
                    .collect(),
                table: None,
            },
            gaussian("main", &start[1..4]),
            gaussian("shoulder", &start[4..7]),
        ],
        expr_edges: vec![],
    }
}

/// `solver` on one replicate with the options of the recorded run
/// (200 iterations, tolerance 1e-8, the true SD as σ).
fn run(fx: &Fixture, rep: &Replicate, solver: &str) -> FitResultSpec {
    let data = MeasurementSpec {
        schema_version: None,
        x: vec![fx.x.clone()],
        y: rep.y.clone(),
        sigma: Some(vec![fx.sigma; rep.y.len()]),
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    };
    let options = FitOptionsSpec {
        solver: solver.to_string(),
        max_iterations: 200,
        tolerance: 1e-8,
        ..FitOptionsSpec::default()
    };
    fit(&graph(&rep.start), vec![data], &options)
        .unwrap_or_else(|e| panic!("replicate {} / {solver}: {e}", rep.id))
}

/// End point in fixture order.
fn endpoint(fx: &Fixture, r: &FitResultSpec) -> Vec<f64> {
    fx.order.iter().map(|k| r.parameters[k].value).collect()
}

/// `χ²(p) − χ²(truth)`, weighted with the true SD.
fn excess(fx: &Fixture, rep: &Replicate, p: &[f64]) -> f64 {
    let g = |x: f64, a: f64, c: f64, w: f64| a * (-0.5 * ((x - c) / w).powi(2)).exp();
    let chi2: f64 =
        fx.x.iter()
            .zip(&rep.y)
            .map(|(&x, &y)| {
                let f = p[0] + g(x, p[1], p[2], p[3]) + g(x, p[4], p[5], p[6]);
                ((f - y) / fx.sigma).powi(2)
            })
            .sum();
    chi2 - rep.chi2_truth
}

/// The fixture holds the known exits, the competing minimum and controls.
#[test]
fn fixture_holds_the_named_replicates() {
    let fx = load();
    let ids: Vec<u64> = fx.replicates.iter().map(|r| r.id).collect();
    for id in KNOWN_EXITS.iter().chain([&COMPETING_MINIMUM]) {
        assert!(ids.contains(id), "replicate {id} missing from the fixture");
    }
    assert!(ids.len() >= 20, "control set too small: {}", ids.len());
}

/// Why the end point `p` of `rep` is out of the basin of the recorded truth,
/// or `None` when it is in it.
fn left_basin(fx: &Fixture, rep: &Replicate, p: &[f64]) -> Option<String> {
    let ex = excess(fx, rep, p);
    let centre_off = (p[SHOULDER_CENTER] - fx.truth[SHOULDER_CENTER]).abs();
    if ex > EXIT_EXCESS {
        Some(format!("excess {ex:.2}"))
    } else if p[SHOULDER_AMPLITUDE] <= 0.0 {
        Some(format!("shoulder height {}", p[SHOULDER_AMPLITUDE]))
    } else if rep.id != COMPETING_MINIMUM && centre_off > CENTRE_WIDTHS * fx.truth[SHOULDER_SIGMA] {
        Some(format!("shoulder centre {:.3}", p[SHOULDER_CENTER]))
    } else {
        None
    }
}

/// `lm`, `trf`, `auto` and `geodesic` never leave the basin of the recorded
/// truth; `lm`, `trf` and `auto` (which takes `trf` here) end on the same
/// point bit for bit.
#[test]
fn fit_keeps_the_weak_shoulder_in_its_basin() {
    let fx = load();
    let mut exits = Vec::new();
    for rep in &fx.replicates {
        let p_trf = endpoint(&fx, &run(&fx, rep, "trf"));
        for solver in ["auto", "lm"] {
            assert_eq!(
                endpoint(&fx, &run(&fx, rep, solver)),
                p_trf,
                "replicate {}: {solver} must take the steps of trf",
                rep.id
            );
        }
        if let Some(why) = left_basin(&fx, rep, &p_trf) {
            exits.push(format!("replicate {}: {why}", rep.id));
        }
        let p_geodesic = endpoint(&fx, &run(&fx, rep, "geodesic"));
        if let Some(why) = left_basin(&fx, rep, &p_geodesic) {
            exits.push(format!("replicate {} / geodesic: {why}", rep.id));
        }
    }
    assert!(exits.is_empty(), "left the basin: {exits:?}");
}

/// Acceptance on data the rule was not tuned on: 200 fresh replicates
/// (`fixtures/weak_shoulder_fresh.json`, new PCG64 seeds, written by
/// `scripts/generate_weak_shoulder_fresh.py`), each from its
/// recorded start and from that start with the shoulder height ×10, under
/// `lm`, `trf`, `auto` and `geodesic`. No fit may leave the basin: an exit is
/// a `χ²` excess over the truth above 1 or a shoulder height on 0. Slow in a
/// debug build (1600 fits), so it is ignored by default; run it with
/// `cargo test -p spectrafit-solver --test weak_shoulder_basin -- --ignored`.
/// The third replicate set quoted in the changelog (seed 20261212, no exit)
/// is checked the same way:
/// `uv run --no-sync python scripts/generate_weak_shoulder_fresh.py --seed 20261212 --out third.json`,
/// then `WEAK_SHOULDER_FRESH=third.json cargo test -p spectrafit-solver --test
/// weak_shoulder_basin -- --ignored fresh_replicates_stay_in_the_basin`.
#[test]
#[ignore = "1600 fits; run with --ignored"]
fn fresh_replicates_stay_in_the_basin() {
    let fx = load_fresh();
    assert_eq!(fx.replicates.len(), 200);
    let mut exits = Vec::new();
    for rep in &fx.replicates {
        for height in [1.0, 10.0] {
            let mut start = rep.start.clone();
            start[SHOULDER_AMPLITUDE] *= height;
            let shifted = Replicate {
                id: rep.id,
                start,
                y: rep.y.clone(),
                chi2_truth: rep.chi2_truth,
            };
            for solver in ["lm", "trf", "auto", "geodesic"] {
                let p = endpoint(&fx, &run(&fx, &shifted, solver));
                let ex = excess(&fx, rep, &p);
                if ex > EXIT_EXCESS || p[SHOULDER_AMPLITUDE] <= 0.0 {
                    exits.push(format!(
                        "replicate {} ×{height} / {solver}: excess {ex:.2}, height {}",
                        rep.id, p[SHOULDER_AMPLITUDE]
                    ));
                }
            }
        }
    }
    assert!(exits.is_empty(), "left the basin: {exits:?}");
}

/// The known limitation, pinned so a change shows up: with the shoulder
/// height started at 0.1 and 0.01 times its recorded start, beside its bound
/// at 0, the 200 fresh replicates still leave the basin (`left_basin`: a `χ²`
/// excess above 1, a height on 0, or a shoulder centre more than two true
/// widths from the truth). Recorded exits per solver, and how many of them
/// end with the height on 0:
///
/// | start height | `lm`, `trf`, `auto` | `geodesic` |
/// |---|---|---|
/// | ×0.1 | 58 (7 on 0) | 82 (7 on 0) |
/// | ×0.01 | 159 (22 on 0) | 160 (19 on 0) |
///
/// Ignored by default (1600 fits); run with `--ignored`.
#[test]
#[ignore = "1600 fits; run with --ignored"]
fn low_start_heights_leave_the_basin_as_recorded() {
    let fx = load_named("weak_shoulder_fresh.json");
    let recorded = [
        (0.1, [(58, 7), (58, 7), (58, 7), (82, 7)]),
        (0.01, [(159, 22), (159, 22), (159, 22), (160, 19)]),
    ];
    let mut mismatches = Vec::new();
    for (height, expected) in recorded {
        for (solver, want) in ["lm", "trf", "auto", "geodesic"].into_iter().zip(expected) {
            let (mut exits, mut on_zero) = (0, 0);
            for rep in &fx.replicates {
                let mut start = rep.start.clone();
                start[SHOULDER_AMPLITUDE] *= height;
                let shifted = Replicate {
                    id: rep.id,
                    start,
                    y: rep.y.clone(),
                    chi2_truth: rep.chi2_truth,
                };
                let p = endpoint(&fx, &run(&fx, &shifted, solver));
                if left_basin(&fx, rep, &p).is_some() {
                    exits += 1;
                    on_zero += usize::from(p[SHOULDER_AMPLITUDE] == 0.0);
                }
            }
            if (exits, on_zero) != want {
                mismatches.push(format!(
                    "×{height} / {solver}: {exits} exits ({on_zero} on 0), recorded {want:?}"
                ));
            }
        }
    }
    assert!(mismatches.is_empty(), "{mismatches:?}");
}
