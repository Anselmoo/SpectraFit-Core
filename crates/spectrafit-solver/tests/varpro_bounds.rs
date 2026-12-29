//! `solver = "varpro"` with finite bounds on linear and nonlinear parameters,
//! against a scipy oracle.
//!
//! The fixture `tests/fixtures/varpro_bounds_scipy.json` holds, per case, the
//! request, the data and the joint constrained least-squares optimum found by
//! `scipy.optimize.least_squares(method="trf", bounds)` from eight starts,
//! polished on its active set (the parameters within 1e-7 of a bound are held
//! on it and the rest re-solved with `method="lm"`; the held set satisfies
//! the KKT sign rule). The program that made the fixture is not part of this repository.
//!
//! Every fit runs at `tolerance = 1e-12` and `max_iterations = 300`: at the
//! default 1e-8 the drivers stop up to 2e-5 short on the parameters of a
//! fit whose bound binds hard (relative χ² decrease per step below 1e-8 in a
//! flat valley), which the 1e-6 parameter tolerance would not absorb.
//!
//! Each case asserts:
//!
//! * every parameter within 1e-6 relative (absolute floor 1e-9) of the oracle,
//! * the minimised objective `Σ((ŷ − y)/σ)²` within 1e-10 relative,
//! * every parameter inside its box, and each parameter the oracle holds on a
//!   bound equal to that bound bit for bit,
//! * a stationarity record that is stationary, and `success`,
//! * the same result, byte for byte, in a one-thread and a four-thread pool.

use serde_json::Value;
use spectrafit_solver::fit;
use spectrafit_types::{FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec};

const PARAM_REL: f64 = 1e-6;
const PARAM_ABS: f64 = 1e-9;
const OBJECTIVE_REL: f64 = 1e-10;

fn fixture() -> Value {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/varpro_bounds_scipy.json"
    );
    serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json")
}

fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

struct Case {
    name: String,
    graph: FitGraphSpec,
    data: MeasurementSpec,
    oracle: Value,
}

fn cases() -> Vec<Case> {
    fixture()["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|c| Case {
            name: c["name"].as_str().expect("name").to_string(),
            graph: serde_json::from_value(c["graph"].clone()).expect("graph"),
            data: MeasurementSpec {
                schema_version: None,
                x: vec![floats(&c["x"])],
                y: floats(&c["y"]),
                sigma: (!c["sigma"].is_null()).then(|| floats(&c["sigma"])),
                label: None,
                mask: None,
                nonfinite: None,
                noise: None,
            },
            oracle: c.clone(),
        })
        .collect()
}

fn run(case: &Case, solver: &str) -> FitResultSpec {
    let options = FitOptionsSpec {
        solver: solver.into(),
        max_iterations: 300,
        tolerance: 1e-12,
        ..FitOptionsSpec::default()
    };
    fit(&case.graph, vec![case.data.clone()], &options).expect("fit")
}

fn objective(r: &FitResultSpec, data: &MeasurementSpec) -> f64 {
    r.best_fit
        .iter()
        .zip(&data.y)
        .enumerate()
        .map(|(i, (f, y))| {
            let s = data.sigma.as_ref().map_or(1.0, |s| s[i]);
            ((f - y) / s).powi(2)
        })
        .sum()
}

fn check_against_oracle(case: &Case, r: &FitResultSpec) {
    let name = &case.name;
    for (key, want) in case.oracle["oracle_params"].as_object().expect("params") {
        let want = want.as_f64().expect("value");
        let got = r.parameters[key].value;
        assert!(
            (got - want).abs() <= PARAM_REL * want.abs() + PARAM_ABS,
            "{name}: {key} = {got}, oracle {want}"
        );
    }
    let want = case.oracle["oracle_rss_w"].as_f64().expect("rss");
    let got = objective(r, &case.data);
    assert!(
        (got - want).abs() <= OBJECTIVE_REL * want,
        "{name}: objective {got:e}, oracle {want:e}"
    );
    for (key, p) in &r.parameters {
        let lo = p.min.unwrap_or(f64::NEG_INFINITY);
        let hi = p.max.unwrap_or(f64::INFINITY);
        assert!(
            lo <= p.value && p.value <= hi,
            "{name}: {key} outside its box"
        );
    }
    for key in case.oracle["oracle_at_bound"].as_array().expect("held") {
        let key = key.as_str().expect("key");
        let p = &r.parameters[key];
        let on = Some(p.value) == p.min || Some(p.value) == p.max;
        assert!(on, "{name}: {key} = {} not exactly on its bound", p.value);
    }
    let st = r.stationarity.as_ref().expect("stationarity record");
    assert!(st.stationary, "{name}: not stationary: {st:?}");
    assert!(r.success, "{name}: {}", r.message);
}

#[test]
fn bounded_varpro_matches_the_scipy_oracle() {
    for case in cases() {
        let r = run(&case, "varpro");
        check_against_oracle(&case, &r);
    }
}

/// The joint solvers reach the same constrained optimum, so the oracle and
/// the tolerances are the same for them.
#[test]
fn joint_solvers_match_the_same_oracle() {
    for case in cases() {
        for solver in ["lm", "trf", "auto"] {
            let r = run(&case, solver);
            check_against_oracle(&case, &r);
        }
    }
}

#[test]
fn bounded_varpro_is_bit_identical_across_thread_counts() {
    for case in cases() {
        let mut out: Vec<String> = Vec::new();
        for n in [1usize, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .expect("pool");
            let r = pool.install(|| run(&case, "varpro"));
            out.push(serde_json::to_string(&r).expect("json"));
        }
        assert_eq!(
            out[0], out[1],
            "{}: thread count changed the result",
            case.name
        );
    }
}
