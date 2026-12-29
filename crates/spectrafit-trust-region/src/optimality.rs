//! The first-order optimality measure of the `gtol` stop, shared by the
//! Levenberg–Marquardt driver (`spectrafit-levenberg-marquardt`) and the
//! Δ-radius driver of this crate.
//!
//! The measure is the MINPACK `lmder` test (Moré, Garbow and Hillstrom,
//! *User Guide for MINPACK-1*, ANL-80-74, 1980, doi:10.2172/6997568; Moré,
//! *The Levenberg–Marquardt
//! algorithm: implementation and theory*, LNM 630, 1978,
//! doi:10.1007/BFb0067700): the largest cosine of the angle between the
//! residual vector `r` and a column `J_i` of the Jacobian,
//!
//! ```text
//!   max_i |v_i (Jᵀr)_i| / (‖J_i‖₂ · ‖r‖₂)  ≤  gtol
//! ```
//!
//! with the bound scaling `v` of [`TrustRegionProblem::trust_scaling`]
//! (`v_i = 1` when the problem reports none). Each cosine is a ratio of two
//! quantities with the same units, so the test is invariant under a scaling
//! of the data (`r → S·r`, `J → S·J`) and under a change of the units of any
//! single parameter (`J_i → c·J_i`). The absolute `‖v∘Jᵀr‖∞ ≤ gtol` it
//! replaces scaled as `S²`, so a fit of data in small units stopped at the
//! start point, and a fit of data in large units never stopped on `gtol`.
//!
//! [`TrustRegionProblem::trust_scaling`]: crate::TrustRegionProblem::trust_scaling

/// The scaled cosine optimality measure `max_i |v_i g_i| / (‖J_i‖₂ ‖r‖₂)`.
///
/// `gradient` is `g = Jᵀr`, `scaling` the bound scaling `v` (`None` means
/// `v_i = 1`), `column_norms` the Euclidean norms `‖J_i‖₂` of the columns of
/// the current Jacobian and `residual_norm` is `‖r‖₂`. All slices have one
/// entry per free parameter.
///
/// Edge cases, in this order:
/// - A non-finite gradient component, column norm, scaled component or
///   residual norm gives `+∞`, so the `gtol` stop cannot fire. `f64::max`
///   drops a NaN operand, so without this a NaN gradient (a kernel evaluated
///   at a singular point) would read as a zero gradient and stop as converged.
/// - `‖r‖ = 0` gives `0`: the residuals vanish, the point is optimal (the
///   drivers stop on `ResidualsZero` before they reach this test).
/// - A zero column is skipped: its parameter does not change the residuals,
///   so it has no angle to `r` (and its gradient component is zero).
pub fn scaled_cosine_optimality(
    gradient: &[f64],
    scaling: Option<&[f64]>,
    column_norms: &[f64],
    residual_norm: f64,
) -> f64 {
    if !residual_norm.is_finite() || gradient.iter().any(|g| !g.is_finite()) {
        return f64::INFINITY;
    }
    if residual_norm == 0.0 {
        return 0.0;
    }
    let mut measure = 0.0_f64;
    for (i, (&g, &norm)) in gradient.iter().zip(column_norms).enumerate() {
        if !norm.is_finite() {
            return f64::INFINITY;
        }
        if norm == 0.0 {
            continue;
        }
        let v = scaling.map_or(1.0, |s| s[i]);
        let cosine = (g * v).abs() / (norm * residual_norm);
        if cosine.is_nan() {
            return f64::INFINITY;
        }
        measure = measure.max(cosine);
    }
    measure
}
