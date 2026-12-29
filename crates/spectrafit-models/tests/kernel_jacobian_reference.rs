//! `kernel_jacobian` against the committed mpmath table.
//!
//! `data/kernel_jacobian_reference.csv` (see `data/gen_kernel_jacobian_reference.py`)
//! holds 50-digit mpmath derivatives of an independent transcription of each value
//! formula. The bound per `(kind, parameter set, column)` is
//! `|J - R| <= 1e-12 * |R| + 1e-12 * max |R|` over that set's points.

use std::collections::BTreeMap;

use spectrafit_models::jacobian_api::{kernel_jacobian, KINDS_LEFT_OUT};
use spectrafit_models::{all_model_types, model_from_str, Tangent};

const CSV: &str = include_str!("data/kernel_jacobian_reference.csv");
const TOL: f64 = 1e-12;

struct Row {
    kind: String,
    set: usize,
    x: f64,
    params: Vec<f64>,
    jac: Vec<f64>,
}

fn rows() -> Vec<Row> {
    CSV.lines()
        .skip(1)
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            let kind = f[0].to_string();
            let n = model_from_str(&kind).unwrap().param_names().len();
            let num = |i: usize| f[i].parse::<f64>().unwrap();
            Row {
                set: f[1].parse().unwrap(),
                x: num(2),
                params: (0..n).map(|j| num(3 + j)).collect(),
                jac: (0..n).map(|j| num(10 + j)).collect(),
                kind,
            }
        })
        .collect()
}

fn named(kind: &str, params: &[f64]) -> BTreeMap<String, f64> {
    let names = model_from_str(kind).unwrap().param_names();
    names
        .iter()
        .map(|n| n.to_string())
        .zip(params.iter().copied())
        .collect()
}

/// Group rows by `(kind, set)` in file order.
fn groups(rows: Vec<Row>) -> Vec<Vec<Row>> {
    let mut out: Vec<Vec<Row>> = Vec::new();
    for r in rows {
        match out.last_mut() {
            Some(g) if g[0].kind == r.kind && g[0].set == r.set => g.push(r),
            _ => out.push(vec![r]),
        }
    }
    out
}

#[test]
fn kernel_jacobian_matches_mpmath() {
    let groups = groups(rows());
    let mut seen = std::collections::BTreeSet::new();
    for g in &groups {
        let kind = g[0].kind.as_str();
        seen.insert(kind.to_string());
        let xs: Vec<f64> = g.iter().map(|r| r.x).collect();
        let out = kernel_jacobian(kind, &named(kind, &g[0].params), &xs).unwrap();
        let p = g[0].params.len();
        assert_eq!(out.values.len(), xs.len() * p);
        for j in 0..p {
            let scale = g.iter().map(|r| r.jac[j].abs()).fold(0.0, f64::max);
            for (i, r) in g.iter().enumerate() {
                let got = out.values[i * p + j];
                let want = r.jac[j];
                let bound = TOL * want.abs() + TOL * scale;
                assert!(
                    (got - want).abs() <= bound,
                    "{kind} set {} col {j} x={:e}: got {got:e} want {want:e} (bound {bound:e})",
                    r.set,
                    r.x
                );
            }
        }
    }
    let accepted = all_model_types()
        .iter()
        .filter(|k| KINDS_LEFT_OUT.iter().all(|(out, _)| out.as_str() != **k))
        .map(|k| k.to_string())
        .collect();
    assert_eq!(seen, accepted, "the table holds every accepted kind");
}

fn ulps(a: f64, b: f64) -> u64 {
    if a == b {
        return 0;
    }
    let (ia, ib) = (a.to_bits() as i64, b.to_bits() as i64);
    let (ia, ib) = (
        if ia < 0 { i64::MIN - ia } else { ia },
        if ib < 0 { i64::MIN - ib } else { ib },
    );
    ia.abs_diff(ib)
}

/// Largest slice-vs-pointwise gap (in ulps) per kind over the table.
fn slice_vs_pointwise_ulps() -> BTreeMap<String, u64> {
    let mut worst: BTreeMap<String, u64> = BTreeMap::new();
    for g in groups(rows()) {
        let kind = g[0].kind.clone();
        let model = model_from_str(&kind).unwrap();
        let p = g[0].params.len();
        let xs: Vec<f64> = g.iter().map(|r| r.x).collect();
        let mut slice = vec![0.0; xs.len() * p];
        model.jac_slice_into(&xs, &g[0].params, &vec![Tangent::Unit; p], &mut slice);
        for (i, xi) in xs.iter().enumerate() {
            let point = model.jacobian(std::slice::from_ref(xi), &g[0].params);
            for j in 0..p {
                let u = ulps(slice[i * p + j], point[j]);
                let e = worst.entry(kind.clone()).or_insert(0);
                *e = (*e).max(u);
            }
        }
    }
    worst
}

#[test]
fn kernel_jacobian_slice_equals_pointwise() {
    // Measured 30 ulps on Linux (scalar `exp`): gaussian's slice path hoists
    // `1/sigma^2` and `1/sigma^3` instead of dividing per point. 32 leaves two ulps
    // of headroom.
    const GAUSSIAN_MAX_ULPS: u64 = 32;
    // The slice path of these two calls the platform's batch `exp`. That is the scalar
    // one everywhere but on macOS, where Accelerate's rounds differently in the last bit.
    const BATCH_EXP: [&str; 2] = ["double_exponential", "saturating_exponential"];
    const BATCH_EXP_MAX_ULPS: u64 = if cfg!(target_os = "macos") { 4 } else { 0 };
    let too_far: Vec<String> = slice_vs_pointwise_ulps()
        .into_iter()
        .filter_map(|(kind, u)| {
            let allowed = match kind.as_str() {
                "gaussian" => GAUSSIAN_MAX_ULPS,
                k if BATCH_EXP.contains(&k) => BATCH_EXP_MAX_ULPS,
                _ => 0,
            };
            (u > allowed).then(|| format!("{kind}: {u} ulps, allowed {allowed}"))
        })
        .collect();
    assert!(too_far.is_empty(), "slice against pointwise: {too_far:?}");
}

fn err(kind: &str, params: &[(&str, f64)], x: &[f64]) -> String {
    let p: BTreeMap<String, f64> = params.iter().map(|(k, v)| (k.to_string(), *v)).collect();
    kernel_jacobian(kind, &p, x).unwrap_err().to_string()
}

const GAUSS: [(&str, f64); 3] = [("amplitude", 1.0), ("center", 0.0), ("sigma", 0.5)];

#[test]
fn error_unknown_kind() {
    assert_eq!(
        err("nope", &GAUSS, &[0.0]),
        "evaluation error: unknown model type: 'nope'"
    );
}

#[test]
fn error_kinds_left_out() {
    for (kind, reason) in KINDS_LEFT_OUT {
        let kind = kind.as_str();
        assert_eq!(
            err(kind, &GAUSS, &[0.0]),
            format!("evaluation error: kernel_jacobian does not support '{kind}': {reason}")
        );
    }
}

#[test]
fn error_missing_and_extra_names() {
    let m = err("gaussian", &[("amplitude", 1.0), ("center", 0.0)], &[0.0]);
    assert_eq!(
        m,
        "evaluation error: kernel 'gaussian' takes [amplitude, center, sigma]; missing [sigma], unexpected []"
    );
    let m = err(
        "gaussian",
        &[
            ("amplitude", 1.0),
            ("center", 0.0),
            ("sigma", 1.0),
            ("foo", 2.0),
        ],
        &[0.0],
    );
    assert_eq!(
        m,
        "evaluation error: kernel 'gaussian' takes [amplitude, center, sigma]; missing [], unexpected [foo]"
    );
    // Same count, wrong name: a permutation guard, not just a length check.
    let m = err(
        "gaussian",
        &[("amplitude", 1.0), ("center", 0.0), ("width", 1.0)],
        &[0.0],
    );
    assert!(m.contains("missing [sigma], unexpected [width]"), "{m}");
}

#[test]
fn error_non_finite_parameter_and_x() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let m = err(
            "gaussian",
            &[("amplitude", 1.0), ("center", bad), ("sigma", 1.0)],
            &[0.0],
        );
        assert_eq!(m, "evaluation error: parameter 'center' is not finite");
        let m = err("gaussian", &GAUSS, &[0.0, 1.0, bad]);
        assert_eq!(m, "evaluation error: x[2] is not finite");
    }
}

#[test]
fn empty_x_gives_zero_rows() {
    let p = named("true_voigt", &[1.0, 0.0, 0.5, 0.3]);
    let out = kernel_jacobian("true_voigt", &p, &[]).unwrap();
    assert_eq!(
        (out.n_points, out.param_names.len(), out.values.len()),
        (0, 4, 0)
    );
    assert_eq!(out.method, "analytic");
}

#[test]
fn pseudo_voigt_fraction_outside_unit_interval_has_zero_column() {
    let p = named("pseudo_voigt", &[1.0, 0.0, 0.5, 1.5]);
    let out = kernel_jacobian("pseudo_voigt", &p, &[-1.0, 0.0, 0.3, 2.0]).unwrap();
    for i in 0..4 {
        assert_eq!(out.values[i * 4 + 3], 0.0);
    }
}

#[test]
fn zero_sigma_returns_non_finite_without_error() {
    let p = named("gaussian", &[1.0, 0.0, 0.0]);
    let out = kernel_jacobian("gaussian", &p, &[0.5]).unwrap();
    assert!(
        out.values.iter().any(|v| !v.is_finite()),
        "{:?}",
        out.values
    );
}
