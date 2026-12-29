//! χ², reduced χ², AIC and BIC of a fit with known measurement errors.
//!
//! With `sigma` on every dataset they are the weighted statistics:
//! `χ² = Σ((ŷ − y)/σ)²`, `AIC = χ² + 2k`, `BIC = χ² + k·ln n`. Without `sigma`
//! they are those of `fixtures/unweighted_statistics_snapshot.json`, recorded
//! before the engine had weighted statistics. `rss = Σ(ŷ − y)²` is reported in both cases.

#[path = "../../spectrafit-levenberg-marquardt/tests/common/recorded.rs"]
mod recorded;

use std::path::PathBuf;

use recorded::{comparison, host_fingerprint, Compared};
use serde_json::Value;
use spectrafit_solver::fit;
use spectrafit_types::{
    FitGraphSpec, FitOptionsSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
};

/// NIST's certified residual sum of squares of Misra1a.
const MISRA1A_RSS: f64 = 1.2455138894e-01;

fn fixture(name: &str) -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("fixture json")
}

fn floats(v: &Value) -> Vec<f64> {
    let items = v.as_array().expect("array");
    items.iter().map(|x| x.as_f64().expect("number")).collect()
}

fn dataset(x: Vec<f64>, y: Vec<f64>, sigma: Option<Vec<f64>>) -> MeasurementSpec {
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

/// The serialised result of a fit that must succeed.
fn run(graph: &FitGraphSpec, data: Vec<MeasurementSpec>, options: &FitOptionsSpec) -> Value {
    let r = fit(graph, data, options).expect("fit");
    assert!(r.success, "{}", r.message);
    serde_json::to_value(&r).expect("json")
}

fn number(result: &Value, key: &str) -> f64 {
    result[key]
        .as_f64()
        .unwrap_or_else(|| panic!("{key} is {}", result[key]))
}

fn rel(got: f64, want: f64) -> f64 {
    (got - want).abs() / want.abs()
}

/// `Σ((y − ŷ)/σ)²` from the reported residuals.
fn weighted_sum(result: &Value, sigma: &[f64]) -> f64 {
    let residuals = floats(&result["residuals"]);
    assert_eq!(residuals.len(), sigma.len());
    residuals
        .iter()
        .zip(sigma)
        .map(|(r, s)| (r / s) * (r / s))
        .sum()
}

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.into(),
        max_iterations: 2000,
        tolerance: 1e-12,
        seed: (solver == "global").then_some(3),
        ..Default::default()
    }
}

/// One Gaussian with a bound on every parameter and its start beside the truth.
fn gaussian() -> FitGraphSpec {
    let bounded = |value: f64, min: f64, max: f64| ParameterSpec {
        value,
        min,
        max,
        vary: true,
        expr: None,
        scale: None,
    };
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![ModelNodeSpec {
            shared: Default::default(),
            id: "g".into(),
            model_type: ModelTypeStr::Gaussian,
            parameters: [
                ("amplitude", bounded(1.7, 0.1, 10.0)),
                ("center", bounded(0.2, -2.0, 2.0)),
                ("sigma", bounded(0.9, 0.1, 4.0)),
            ]
            .into_iter()
            .map(|(k, p)| (k.to_string(), p))
            .collect(),
            dataset_index: None,
            table: None,
        }],
        expr_edges: vec![],
    }
}

/// `n` points of a Gaussian with a fixed ripple as noise and σ between 0.02
/// and 0.06.
fn peak(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..n)
        .map(|i| -4.0 + 8.0 * i as f64 / (n - 1) as f64)
        .collect();
    let y = x
        .iter()
        .enumerate()
        .map(|(i, v)| 2.0 * (-0.5 * v * v).exp() + 0.04 * ((7 * i % 11) as f64 / 5.0 - 1.0))
        .collect();
    let sigma = (0..n).map(|i| 0.02 + 0.01 * (i % 5) as f64).collect();
    (x, y, sigma)
}

#[test]
fn misra1a_with_a_constant_sigma_has_the_weighted_statistics() {
    let nist = fixture("nist_strd_regression.json");
    let case = nist["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .find(|c| c["name"] == "Misra1a" && c["start"] == "START2")
        .expect("Misra1a");
    let graph: FitGraphSpec = serde_json::from_value(case["graph"].clone()).expect("graph");
    for c in [1.0, 0.1, 7.5] {
        let data = dataset(floats(&case["x"]), floats(&case["y"]), Some(vec![c; 14]));
        let r = run(&graph, vec![data], &options("lm"));
        let chi2 = number(&r, "chi2");
        assert!(rel(chi2, MISRA1A_RSS / (c * c)) <= 1e-8, "c={c}: {chi2:e}");
        assert_eq!(r["dof"], 12);
        assert_eq!(number(&r, "reduced_chi2"), chi2 / 12.0);
        assert_eq!(number(&r, "aic"), chi2 + 4.0);
        assert!(rel(number(&r, "bic"), chi2 + 2.0 * 14f64.ln()) <= 1e-14);
        assert_eq!(r["noise_model"], "known_sigma");
        assert!(rel(number(&r, "rss"), MISRA1A_RSS) <= 1e-8, "c={c}");
    }
}

/// On the CPU the snapshot names every statistic repeats bit for bit; on
/// another one the solver may end a rounding error beside it, and the
/// statistics agree to 1e-9. On every CPU they follow from the reported best
/// fit by the formulas without σ, bit for bit.
#[test]
fn without_sigma_the_statistics_are_those_of_the_snapshot() {
    let snapshot = fixture("unweighted_statistics_snapshot.json");
    let options: FitOptionsSpec =
        serde_json::from_value(snapshot["options"].clone()).expect("options");
    // The snapshot holds the name of its CPU without the architecture and the instructions.
    let (here, recorded_on) = (host_fingerprint(), snapshot["host"].as_str().expect("host"));
    let same_name = here.split(" | ").nth(1) == Some(recorded_on);
    let test = "without_sigma_the_statistics_are_those_of_the_snapshot";
    let recorded_on = if same_name { &here } else { recorded_on };
    let same_host = comparison(test, Some(recorded_on)) == Compared::Bits;
    let cases = snapshot["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 6);
    for case in cases {
        let name = &case["name"];
        let graph: FitGraphSpec = serde_json::from_value(case["graph"].clone()).expect("graph");
        let data: Vec<MeasurementSpec> = case["datasets"]
            .as_array()
            .expect("datasets")
            .iter()
            .map(|d| dataset(floats(&d["x"]), floats(&d["y"]), None))
            .collect();
        let y: Vec<f64> = data.iter().flat_map(|d| d.y.clone()).collect();
        let r = run(&graph, data, &options);

        for (key, bits) in case["bits"].as_object().expect("bits") {
            let want = f64::from_bits(
                u64::from_str_radix(bits.as_str().expect("hex"), 16).expect("f64 bits"),
            );
            let got = number(&r, key);
            if same_host {
                assert_eq!(got.to_bits(), want.to_bits(), "{name} {key}: {got} {want}");
            } else {
                assert!(rel(got, want) <= 1e-9, "{name} {key}: {got} {want}");
            }
        }

        let n = y.len() as f64;
        let free_keys = r["covariance_param_order"].as_array().expect("keys");
        let k = free_keys.len() as f64;
        let rss: f64 = floats(&r["best_fit"])
            .iter()
            .zip(&y)
            .map(|(f, y)| (f - y).powi(2))
            .sum();
        let deviance = n * (rss / n).ln();
        assert_eq!(number(&r, "chi2").to_bits(), rss.to_bits(), "{name}");
        assert_eq!(
            number(&r, "aic").to_bits(),
            (deviance + 2.0 * k).to_bits(),
            "{name}"
        );
        assert_eq!(
            number(&r, "bic").to_bits(),
            (deviance + k * n.ln()).to_bits(),
            "{name}"
        );
        assert_eq!(number(&r, "rss").to_bits(), rss.to_bits(), "{name}");
        assert_eq!(r["noise_model"], "scale_from_residuals", "{name}");
    }
}

/// `rss` and `r_squared` do not read σ: they follow from the residuals alone.
#[test]
fn rss_is_the_unweighted_sum_with_and_without_sigma() {
    let (x, y, sigma) = peak(41);
    let mean = y.iter().sum::<f64>() / 41.0;
    let total: f64 = y.iter().map(|v| (v - mean).powi(2)).sum();
    for s in [None, Some(sigma)] {
        let r = run(
            &gaussian(),
            vec![dataset(x.clone(), y.clone(), s)],
            &options("lm"),
        );
        let rss = weighted_sum(&r, &[1.0; 41]);
        assert!(rel(number(&r, "rss"), rss) <= 1e-12);
        assert!(rel(number(&r, "r_squared"), 1.0 - rss / total) <= 1e-12);
    }
}

#[test]
fn every_solver_reports_the_same_statistics_for_the_same_sigma() {
    let (x, y, sigma) = peak(41);
    let data = || vec![dataset(x.clone(), y.clone(), Some(sigma.clone()))];
    let reference = run(&gaussian(), data(), &options("lm"));
    for solver in [
        "lm-legacy",
        "trf",
        "geodesic",
        "dogleg",
        "newton-cg",
        "auto",
        "varpro",
        "global",
    ] {
        let r = run(&gaussian(), data(), &options(solver));
        assert_eq!(r["noise_model"], "known_sigma", "{solver}");
        for key in ["chi2", "reduced_chi2", "aic", "bic"] {
            let (got, want) = (number(&r, key), number(&reference, key));
            assert!(rel(got, want) <= 1e-8, "{solver} {key}: {got} vs {want}");
        }
    }
}

/// Without σ too every solver reports the same four statistics, `varpro` with
/// its linear parameters counted, on one dataset and on two. `irls` fits another
/// objective, so its statistics follow from its own `rss` by the same formulas.
#[test]
fn every_solver_reports_the_same_statistics_without_sigma() {
    let (x, y, _) = peak(41);
    for copies in [1, 2] {
        let data = || vec![dataset(x.clone(), y.clone(), None); copies];
        let n = (41 * copies) as f64;
        let reference = run(&gaussian(), data(), &options("lm"));
        for solver in ["lm", "trf", "auto", "varpro", "global", "irls"] {
            let r = run(&gaussian(), data(), &options(solver));
            let deviance = n * (number(&r, "rss") / n).ln();
            assert!(
                rel(number(&r, "aic"), deviance + 6.0) <= 1e-12,
                "{solver}: {}",
                r["aic"]
            );
            assert!(
                rel(number(&r, "bic"), deviance + 3.0 * n.ln()) <= 1e-12,
                "{solver}: {}",
                r["bic"]
            );
            if solver != "irls" {
                for key in ["chi2", "reduced_chi2", "aic", "bic"] {
                    let (got, want) = (number(&r, key), number(&reference, key));
                    assert!(rel(got, want) <= 1e-8, "{solver} {key}: {got} vs {want}");
                }
            }
        }
    }
}

/// The slices follow the rule of the total, so they add up to it; a masked
/// point counts in neither.
#[test]
fn the_slices_add_up_to_the_weighted_total() {
    let (x, y, sigma) = peak(41);
    for solver in ["lm", "varpro", "irls"] {
        let mut first = dataset(x.clone(), y.clone(), Some(sigma.clone()));
        first.y[3] = 900.0;
        first.mask = Some((0..41).map(|i| i == 3).collect());
        let second = dataset(x.clone(), y.clone(), Some(vec![0.05; 41]));
        let r = run(&gaussian(), vec![first, second], &options(solver));
        let slices = r["dataset_slices"].as_array().expect("slices");
        let mut without_masked = sigma.clone();
        without_masked[3] = f64::INFINITY;
        let parts = [
            weighted_sum(&slices[0], &without_masked),
            weighted_sum(&slices[1], &[0.05; 41]),
        ];
        for (slice, want) in slices.iter().zip(parts) {
            assert!(rel(number(slice, "chi2"), want) <= 1e-12, "{solver}");
        }
        assert!(
            rel(number(&r, "chi2"), parts[0] + parts[1]) <= 1e-12,
            "{solver}"
        );
    }
}

/// With σ on one dataset χ² and the deviance of `irls` follow from its own residuals as for the
/// other solvers, without the robust weights.
#[test]
fn irls_with_sigma_on_one_dataset_only_reports_the_statistics_of_the_other_solvers() {
    let (x, y, sigma) = peak(41);
    for solver in ["irls", "irls:cauchy"] {
        let data = vec![
            dataset(x.clone(), y.clone(), Some(sigma.clone())),
            dataset(x.clone(), y.clone(), None),
        ];
        let r = run(&gaussian(), data, &options(solver));
        assert_eq!(r["noise_model"], "partial_sigma_scaled", "{solver}");
        let slices = r["dataset_slices"].as_array().expect("slices");
        let chi2 = weighted_sum(&slices[0], &sigma);
        let rss = weighted_sum(&slices[1], &[1.0; 41]);
        assert!(rel(number(&r, "chi2"), chi2) <= 1e-12, "{solver}");
        assert!(rel(number(&slices[0], "chi2"), chi2) <= 1e-12, "{solver}");
        let scale = number(&slices[1], "noise_scale");
        assert!(rel(number(&slices[1], "chi2"), rss / (scale * scale)) <= 1e-12);
        let deviance = chi2 + 41.0 * (rss / 41.0).ln();
        assert!(rel(number(&r, "aic"), deviance + 6.0) <= 1e-12, "{solver}");
    }
}
