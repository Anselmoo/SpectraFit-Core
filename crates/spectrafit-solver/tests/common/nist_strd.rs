//! Fitting the NIST StRD cases of `fixtures/nist_strd_regression.json` and
//! measuring their certified significant figures, shared by the regression
//! test and the recorder of develop's figures.
//!
//! A cell is one case (dataset and NIST start) under one solver, fitted with
//! `max_iterations = 10000` and default tolerances, as the Python oracle
//! does. Its value figures are the minimum over NIST's `b1 … bk` of the log
//! relative error of the projected fitted value against the certified one
//! ([`sig_figs`]); its standard-error figures are the same minimum for the
//! standard errors, projected onto `b1 … bk` by the delta method
//! ([`project_stderr`]) and compared with NIST's certified standard errors.

use std::path::PathBuf;

use serde_json::Value;
use spectrafit_solver::fit;
use spectrafit_types::{FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec};

/// Cap on the significant figures of an exact agreement.
pub const SIGFIG_CAP: f64 = 15.0;

/// The solvers every case runs under.
pub const SOLVERS: [&str; 5] = ["lm", "trf", "auto", "geodesic", "lm-legacy"];

/// The fixture document.
pub fn fixture() -> Value {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/nist_strd_regression.json");
    serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("fixture json")
}

/// The platform key of a column of recorded figures: `<os>-<arch>`, with
/// `aarch64` written `arm64` (`macos-arm64`, `linux-x86_64`).
pub fn platform() -> String {
    let arch = match std::env::consts::ARCH {
        "aarch64" => "arm64",
        other => other,
    };
    format!("{}-{arch}", std::env::consts::OS)
}

/// The value and standard-error figures of one cell; `stderr` is `None` when
/// a standard error of some `b_k` cannot be formed (no standard error or
/// covariance entry for a parameter it needs).
#[derive(Debug, Clone, Copy)]
pub struct Figures {
    /// Value figures: the minimum over `b1 … bk`.
    pub value: f64,
    /// Standard-error figures: the minimum over `b1 … bk`.
    pub stderr: Option<f64>,
}

/// The numbers of a JSON array.
fn floats(v: &Value) -> Vec<f64> {
    v.as_array()
        .expect("array")
        .iter()
        .map(|x| x.as_f64().expect("number"))
        .collect()
}

/// Significant figures of `fitted` against `certified`:
/// `−log10` of the relative error (the absolute one for a certified 0),
/// capped at [`SIGFIG_CAP`]. A non-finite `fitted` has none (`−∞`).
pub fn sig_figs(fitted: f64, certified: f64) -> f64 {
    let rel = if certified == 0.0 {
        (fitted - certified).abs()
    } else {
        (fitted - certified).abs() / certified.abs()
    };
    if rel.is_nan() {
        f64::NEG_INFINITY
    } else if rel <= 0.0 {
        SIGFIG_CAP
    } else {
        SIGFIG_CAP.min(-rel.log10())
    }
}

/// NIST parameter `spec` (fixture key `project`) from the fitted graph
/// parameters: `scale · param`, `a · b`, or `scale / param`.
pub fn project(spec: &Value, value: impl Fn(&str) -> f64) -> f64 {
    let name = |k: &str| spec[k].as_str().expect("parameter name");
    if spec.get("param").is_some() {
        spec["scale"].as_f64().expect("scale") * value(name("param"))
    } else if let Some(ab) = spec.get("product") {
        value(ab[0].as_str().expect("a")) * value(ab[1].as_str().expect("b"))
    } else {
        spec["scale"].as_f64().expect("scale") / value(name("reciprocal"))
    }
}

/// The covariance of graph parameters `a` and `b` in `r`, if reported and
/// finite.
fn covariance(r: &FitResultSpec, a: &str, b: &str) -> Option<f64> {
    let order = &r.covariance_param_order;
    let i = order.iter().position(|k| k == a)?;
    let j = order.iter().position(|k| k == b)?;
    let c = *r.covariance.as_ref()?.get(i)?.get(j)?;
    c.is_finite().then_some(c)
}

/// The standard error of NIST parameter `spec` from the fit `r`, by the
/// delta method: `|scale| · se(param)`; for `a · b`,
/// `√(b² se(a)² + a² se(b)² + 2ab cov(a, b))`; for `scale / param`,
/// `|scale| · se(param) / param²`. `None` when a standard error or the
/// covariance it needs is not reported.
pub fn project_stderr(spec: &Value, r: &FitResultSpec) -> Option<f64> {
    let p = |k: &str| &r.parameters[k];
    let name = |k: &str| spec[k].as_str().expect("parameter name");
    if spec.get("param").is_some() {
        let k = spec["scale"].as_f64().expect("scale");
        Some(k.abs() * p(name("param")).stderr?)
    } else if let Some(ab) = spec.get("product") {
        let (ka, kb) = (ab[0].as_str().expect("a"), ab[1].as_str().expect("b"));
        let (a, b) = (p(ka).value, p(kb).value);
        let (sa, sb) = (p(ka).stderr?, p(kb).stderr?);
        let var = b * b * sa * sa + a * a * sb * sb + 2.0 * a * b * covariance(r, ka, kb)?;
        (var >= 0.0).then(|| var.sqrt())
    } else {
        let k = spec["scale"].as_f64().expect("scale");
        let q = p(name("reciprocal"));
        Some(k.abs() * q.stderr? / (q.value * q.value))
    }
}

/// Fit `case` with `solver`.
///
/// # Errors
/// The text of the fit's error.
pub fn fit_case(case: &Value, solver: &str) -> Result<FitResultSpec, String> {
    let graph: FitGraphSpec = serde_json::from_value(case["graph"].clone()).expect("graph");
    let data = MeasurementSpec {
        schema_version: None,
        x: vec![floats(&case["x"])],
        y: floats(&case["y"]),
        sigma: None,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    };
    let opts = FitOptionsSpec {
        solver: solver.to_string(),
        max_iterations: 10000,
        ..FitOptionsSpec::default()
    };
    fit(&graph, vec![data], &opts).map_err(|e| e.to_string())
}

/// The value and standard-error figures of `case` fitted with `solver`.
///
/// # Errors
/// The text of the fit's error.
pub fn figures(case: &Value, solver: &str) -> Result<Figures, String> {
    let r = fit_case(case, solver)?;
    let value_of = |k: &str| r.parameters[k].value;
    let certified = case["certified"].as_object().expect("certified");
    let value = certified
        .iter()
        .map(|(b, c)| {
            sig_figs(
                project(&case["project"][b], value_of),
                c.as_f64().expect("c"),
            )
        })
        .fold(SIGFIG_CAP, f64::min);
    let certified_se = case["certified_stderr"]
        .as_object()
        .expect("certified_stderr");
    let stderr = certified_se
        .iter()
        .map(|(b, c)| {
            project_stderr(&case["project"][b], &r).map(|se| sig_figs(se, c.as_f64().expect("c")))
        })
        .try_fold(SIGFIG_CAP, |acc, f| f.map(|f| acc.min(f)));
    Ok(Figures { value, stderr })
}
