//! The stationarity record of a fit result against closed-form values.
//!
//! The record's `gn_decrease_rel` is the Gauss-Newton predicted decrease
//! relative to the RSS, `||P r||² / ||r||²`, where `r = (ŷ − y)/σ` is the
//! weighted residual at the returned parameters and `P` projects onto the
//! columns of the weighted Jacobian that are not held at an active bound
//! (Dennis and Schnabel 1996, ch. 10; Bertsekas 1982,
//! doi:10.1137/0320018). For the straight line `ŷ = s·x + b` the Jacobian
//! columns are `x/σ` and `1/σ` at every point, so the projection follows from
//! the 2 × 2 normal equations. The tests here compare the record of a
//! `linear` fit with that value:
//!
//! * at a point short of the minimum the record equals the closed form,
//! * at the exact least-squares minimum of noisy data it is zero,
//! * a parameter on its bound with the gradient pointing out of the box is
//!   left out of the projection, so the record is zero although the
//!   projection onto both columns is not.

use std::collections::BTreeMap;

use spectrafit_solver::fit;
use spectrafit_types::{
    BoundSide, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelNodeSpec,
    ModelTypeStr, ParameterSpec,
};

/// A free parameter at `value` in `[min, max]`.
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

/// A `linear` node `line` with the given slope and intercept specs.
fn line_graph(slope: ParameterSpec, intercept: ParameterSpec) -> FitGraphSpec {
    let parameters: BTreeMap<String, ParameterSpec> = [
        ("slope".to_string(), slope),
        ("intercept".to_string(), intercept),
    ]
    .into_iter()
    .collect();
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![ModelNodeSpec {
            shared: Default::default(),
            id: "line".into(),
            model_type: ModelTypeStr::Linear,
            parameters: parameters.into_iter().collect(),
            dataset_index: None,
            table: None,
        }],
        expr_edges: vec![],
    }
}

/// Deterministic pseudo-noise in `[-scale, scale)`.
fn noise(i: usize, scale: f64) -> f64 {
    scale * (2.0 * ((i as f64 * 12.9898).sin() * 43758.5453).fract().abs() - 1.0)
}

/// `n` points on `[lo, hi]` of `slope·x + intercept` plus pseudo-noise of
/// half-width 0.05, with a per-point sigma in `[0.5, 1.5)` when `weighted`.
fn line_data(
    n: usize,
    lo: f64,
    hi: f64,
    slope: f64,
    intercept: f64,
    weighted: bool,
) -> MeasurementSpec {
    let x: Vec<f64> = (0..n)
        .map(|i| lo + (hi - lo) * i as f64 / (n - 1) as f64)
        .collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, &xi)| slope * xi + intercept + noise(i, 0.05))
        .collect();
    let sigma = weighted.then(|| (0..n).map(|i| 0.5 + (i % 11) as f64 / 11.0).collect());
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

fn options(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        solver: solver.to_string(),
        ..Default::default()
    }
}

/// Closed-form Gauss-Newton decrease of the line at the result's parameters:
/// `(||P r||² / ||r||², ||r||²)` over the columns selected by `use_slope`
/// and `use_intercept`.
fn closed_form(
    r: &FitResultSpec,
    data: &MeasurementSpec,
    use_slope: bool,
    use_intercept: bool,
) -> (f64, f64) {
    let s = r.parameters["line.slope"].value;
    let b = r.parameters["line.intercept"].value;
    let x = &data.x[0];
    let w = |i: usize| data.sigma.as_ref().map_or(1.0, |sig| 1.0 / sig[i]);
    // Weighted residual and Jacobian columns at the returned point.
    let res: Vec<f64> = (0..x.len())
        .map(|i| (s * x[i] + b - data.y[i]) * w(i))
        .collect();
    let col_s: Vec<f64> = (0..x.len()).map(|i| x[i] * w(i)).collect();
    let col_b: Vec<f64> = (0..x.len()).map(w).collect();
    let dot = |u: &[f64], v: &[f64]| u.iter().zip(v).map(|(a, c)| a * c).sum::<f64>();
    let rss = dot(&res, &res);
    let projected = match (use_slope, use_intercept) {
        (true, true) => {
            // ||P r||² = gᵀ (JᵀJ)⁻¹ g with g = Jᵀ r, for the 2 × 2 Gram matrix.
            let (ss, sb, bb) = (
                dot(&col_s, &col_s),
                dot(&col_s, &col_b),
                dot(&col_b, &col_b),
            );
            let (gs, gb) = (dot(&col_s, &res), dot(&col_b, &res));
            let det = ss * bb - sb * sb;
            (bb * gs * gs - 2.0 * sb * gs * gb + ss * gb * gb) / det
        }
        (true, false) => dot(&col_s, &res).powi(2) / dot(&col_s, &col_s),
        (false, true) => dot(&col_b, &res).powi(2) / dot(&col_b, &col_b),
        (false, false) => 0.0,
    };
    (projected / rss, rss)
}

fn record_value(r: &FitResultSpec, label: &str) -> f64 {
    let st = r
        .stationarity
        .as_ref()
        .unwrap_or_else(|| panic!("{label}: no stationarity record"));
    st.gn_decrease_rel
        .unwrap_or_else(|| panic!("{label}: measure not computed: {st:?}"))
}

/// Short of the minimum the record equals the closed-form projection.
///
/// `dogleg` with a small initial trust radius and a budget of one iteration
/// stops within a few radius lengths of the start. The start is off the
/// minimum by about as much as the noise, so the expected value lies well
/// inside (0, 1): neither a stationary point nor a residual entirely in the
/// range of the Jacobian.
#[test]
fn record_equals_the_closed_form_projection_short_of_the_minimum() {
    for weighted in [false, true] {
        let label = format!("weighted = {weighted}");
        let data = line_data(41, -2.0, 6.0, 0.5, 2.0, weighted);
        let g = line_graph(
            param(0.5, f64::NEG_INFINITY, f64::INFINITY),
            param(2.03, f64::NEG_INFINITY, f64::INFINITY),
        );
        let opts = FitOptionsSpec {
            max_iterations: 1,
            delta0: Some(1e-3),
            ..options("dogleg")
        };
        let r = fit(&g, vec![data.clone()], &opts)
            .unwrap_or_else(|e| panic!("{label}: fit failed: {e}"));
        let (want, _) = closed_form(&r, &data, true, true);
        assert!(
            (0.1..0.9).contains(&want),
            "{label}: the end point must be off the minimum, closed form {want}"
        );
        let got = record_value(&r, &label);
        assert!(
            (got - want).abs() <= 1e-10 * want,
            "{label}: record {got:e} vs closed form {want:e}"
        );
        let st = r.stationarity.as_ref().expect("record");
        assert!(!st.stationary, "{label}: {st:?}");
        assert!(!st.zero_residual, "{label}: {st:?}");
        assert!(!r.success, "{label}: a budget stop short of the minimum");
    }
}

/// At the exact least-squares minimum of noisy data the record is zero.
///
/// `varpro` solves the line (no nonlinear parameter) as one linear least
/// squares problem; `lm` reaches the same minimum iteratively.
#[test]
fn record_is_zero_at_the_exact_minimum() {
    for weighted in [false, true] {
        let data = line_data(41, -2.0, 6.0, 0.5, 2.0, weighted);
        let g = line_graph(
            param(0.1, f64::NEG_INFINITY, f64::INFINITY),
            param(0.1, f64::NEG_INFINITY, f64::INFINITY),
        );
        for solver in ["varpro", "lm"] {
            let label = format!("{solver}, weighted = {weighted}");
            let r = fit(&g, vec![data.clone()], &options(solver))
                .unwrap_or_else(|e| panic!("{label}: fit failed: {e}"));
            assert!(r.success, "{label}: {}", r.message);
            let (closed, rss) = closed_form(&r, &data, true, true);
            // Noisy data: the residual is far from round-off level, so the
            // zero-residual clause does not apply and the ratio is meaningful.
            assert!(rss > 1e-3, "{label}: rss {rss:e}");
            let got = record_value(&r, &label);
            assert!(got <= 1e-14, "{label}: record {got:e}");
            assert!(closed <= 1e-14, "{label}: closed form {closed:e}");
            let st = r.stationarity.as_ref().expect("record");
            assert!(st.stationary && !st.zero_residual, "{label}: {st:?}");
        }
    }
}

/// A parameter held on its bound does not count.
///
/// The data follow `0.5·x − 1`, but the intercept is bounded below by 0. The
/// constrained minimum has the intercept on 0 with the RSS gradient
/// `2·Σ r_i/σ_i > 0` pointing out of the box, so that column is held. The
/// projection onto both columns is large there, the projection onto the slope
/// column alone is zero, and the record is the latter.
#[test]
fn a_component_held_at_its_bound_is_left_out() {
    for weighted in [false, true] {
        let data = line_data(41, -2.0, 6.0, 0.5, -1.0, weighted);
        let g = line_graph(
            param(0.1, f64::NEG_INFINITY, f64::INFINITY),
            param(0.5, 0.0, f64::INFINITY),
        );
        for solver in ["lm", "trf"] {
            let label = format!("{solver}, weighted = {weighted}");
            let r = fit(&g, vec![data.clone()], &options(solver))
                .unwrap_or_else(|e| panic!("{label}: fit failed: {e}"));
            assert!(r.success, "{label}: {}", r.message);
            assert_eq!(
                r.parameters["line.intercept"].at_bound,
                Some(BoundSide::Lower),
                "{label}: intercept {}",
                r.parameters["line.intercept"].value
            );
            let (both, _) = closed_form(&r, &data, true, true);
            let (slope_only, _) = closed_form(&r, &data, true, false);
            assert!(
                both > 0.05,
                "{label}: the held column must matter, projection onto both columns {both:e}"
            );
            assert!(slope_only <= 1e-12, "{label}: slope column {slope_only:e}");
            let got = record_value(&r, &label);
            assert!(
                (got - slope_only).abs() <= 1e-12,
                "{label}: record {got:e} vs slope-only closed form {slope_only:e}"
            );
            let st = r.stationarity.as_ref().expect("record");
            assert!(st.stationary && !st.zero_residual, "{label}: {st:?}");
        }
    }
}
