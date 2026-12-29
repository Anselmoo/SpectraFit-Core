//! Analytic Jacobian of the lineshape kernels behind one name-keyed entry point.
//!
//! [`kernel_jacobian`] evaluates `J[i, j] = d f(x_i) / d p_j` through
//! [`Model::jac_slice_into`], the batched path fits use, for every kernel but those
//! in [`KINDS_LEFT_OUT`]. Each kernel it accepts (`true_voigt`: inside its range of validity) meets a bound of 1e-12 per column
//! against a table of 50-digit derivatives (`tests/kernel_jacobian_reference.rs`). The
//! function writes no derivative code of its own.
//!
//! Parameters are keyed by name so that a permuted parameter vector cannot give a
//! valid but wrong Jacobian. All arity and finiteness checks run before any
//! kernel call, because kernels index their parameter slice by position and panic
//! on a short one. Finite inputs that make a kernel overflow (for example
//! `sigma = 0`) are not an error: the IEEE `inf`/`nan` entries are returned as
//! computed.

use std::collections::BTreeMap;

use spectrafit_types::{CoreError, ModelTypeStr};

use crate::{kernel, KernelArgs, Tangent};

/// The kinds [`kernel_jacobian`] refuses, each with the reason its error gives.
///
/// `exp_gaussian` has an exact derivative, but its argument `c + gamma·sigma² − x` loses
/// digits far from 0: at position 7100 with width 0.01 the sigma column is off by
/// 2.4e-11 of its maximum, above the bound of 1e-12.
pub const KINDS_LEFT_OUT: [(ModelTypeStr, &str); 10] = [
    (ModelTypeStr::Gaussian2D, "its points have two coordinates"),
    (ModelTypeStr::Poly2D, "its points have two coordinates"),
    (
        ModelTypeStr::KineticSpecies,
        "its species and their steps are stated by a node of a graph",
    ),
    (
        ModelTypeStr::KineticOde,
        "its species and their reactions are stated by a node of a graph",
    ),
    (
        ModelTypeStr::Reference,
        "its curve is a table, which a node of a graph states",
    ),
    (
        ModelTypeStr::Gaussian2DCorr,
        "its points have two coordinates",
    ),
    (
        ModelTypeStr::GaussianNd,
        "its points have several coordinates",
    ),
    (
        ModelTypeStr::Chebyshev,
        "how many terms it has is stated by a node of a graph",
    ),
    (
        ModelTypeStr::BSpline,
        "how many knots it has is stated by a node of a graph",
    ),
    (
        ModelTypeStr::ExpGaussian,
        "its derivative misses 1e-12 for a narrow peak far from 0",
    ),
];

/// Lowest `|gamma| / |sigma|` of the measured `true_voigt` validity domain.
///
/// `0` is inside: at `gamma = 0` the gamma column is the right derivative (the
/// kernel takes `sign(0) = +1`) and meets the bound against a one-sided mpmath
/// derivative (worst 8.3e-4 of the bound on the scan, 9.7e-4 at `1e-6`).
pub const TRUE_VOIGT_RATIO_MIN: f64 = 0.0;
/// Highest `|gamma| / |sigma|` of the measured `true_voigt` validity domain.
///
/// On the scan (`data/kernel_jacobian_voigt_scan.csv`, ratios `0` to `1e4`) the
/// sigma and gamma columns stay within 0.25 of the 1e-12 bound for every ratio up
/// to 4.22, with 0.06 at exactly 4; they exceed the bound between about 6.5 and 9
/// (12.5 at 7.5), so 4 is the conservative edge. Windows that hold again above 9
/// (up to about 30) are not claimed.
pub const TRUE_VOIGT_RATIO_MAX: f64 = 4.0;
/// Smallest `max |x - c| / |sigma|` for which the column maxima anchor the atol.
///
/// Sets that stay within 0.01 sigma of the centre exceed the bound in the gamma
/// column (2.0 to 379 times it at ratios 1e-3 to 4) and in the sigma column at
/// ratios 1 and 4. Sets reaching 1 sigma hold with at most 0.17 of the bound.
pub const TRUE_VOIGT_REACH_MIN: f64 = 1.0;
/// Largest `max |x - c| / |sigma|` the reference table reaches (2000).
///
/// Beyond it the far wing is unmeasured and not claimed. Sets reaching 2000 sigma
/// from 9 or 15 sigma on, and with the centre, hold with at most 6e-3 of the bound
/// for both signs of `sigma`.
pub const TRUE_VOIGT_REACH_MAX: f64 = 2000.0;

/// Where the `true_voigt` Jacobian is tested to meet 1e-12, for one call.
///
/// `inside` is true when `gamma_over_sigma` lies in
/// [`TRUE_VOIGT_RATIO_MIN`]..=[`TRUE_VOIGT_RATIO_MAX`] and `reach_over_sigma` in
/// [`TRUE_VOIGT_REACH_MIN`]..=[`TRUE_VOIGT_REACH_MAX`]. The columns hold the
/// bound per column against that column's maximum over the call, so a set that
/// stays near the center has no large entry to anchor the tolerance and is
/// outside. Both signs of `sigma` are inside: the kernel uses `|gamma| / sigma`
/// as written and the table covers `sigma = -0.5`. A call with `sigma = 0` has a
/// NaN or infinite ratio and is outside.
#[derive(Debug, Clone, PartialEq)]
pub struct Validity {
    /// `|gamma| / |sigma|` of this call (`inf` or `NaN` for `sigma = 0`).
    pub gamma_over_sigma: f64,
    /// `max |x_i - c| / |sigma|` over the points (0 for empty `x`).
    pub reach_over_sigma: f64,
    /// Whether this call is inside the tested domain.
    pub inside: bool,
}

fn true_voigt_validity(p: &[f64], x: &[f64]) -> Validity {
    let sigma = p[2].abs();
    let ratio = p[3].abs() / sigma;
    let reach = x.iter().map(|v| (v - p[1]).abs()).fold(0.0, f64::max) / sigma;
    Validity {
        gamma_over_sigma: ratio,
        reach_over_sigma: reach,
        inside: (TRUE_VOIGT_RATIO_MIN..=TRUE_VOIGT_RATIO_MAX).contains(&ratio)
            && (TRUE_VOIGT_REACH_MIN..=TRUE_VOIGT_REACH_MAX).contains(&reach),
    }
}

/// Result of [`kernel_jacobian`].
#[derive(Debug, Clone, PartialEq)]
pub struct KernelJacobian {
    /// Parameter names, in the column order of `values`.
    pub param_names: Vec<String>,
    /// How the derivative was obtained ([`DerivativeRule::as_str`](crate::DerivativeRule::as_str));
    /// `"analytic"` for every accepted kind.
    pub method: &'static str,
    /// Number of evaluation points (rows).
    pub n_points: usize,
    /// Row-major `(n_points, param_names.len())`: `values[i * p + j] = d f(x_i) / d p_j`.
    pub values: Vec<f64>,
    /// Tested validity domain; `Some` for `true_voigt` only.
    pub validity: Option<Validity>,
}

fn eval_err(msg: String) -> CoreError {
    CoreError::Eval(msg)
}

pub(crate) fn check_arity(
    kind: &str,
    names: &[String],
    params: &BTreeMap<String, f64>,
) -> Result<(), CoreError> {
    let missing: Vec<&str> = names
        .iter()
        .filter(|n| !params.contains_key(n.as_str()))
        .map(String::as_str)
        .collect();
    let unexpected: Vec<&str> = params
        .keys()
        .filter(|k| !names.contains(k))
        .map(String::as_str)
        .collect();
    if missing.is_empty() && unexpected.is_empty() {
        return Ok(());
    }
    Err(eval_err(format!(
        "kernel '{kind}' takes [{}]; missing [{}], unexpected [{}]",
        names.join(", "),
        missing.join(", "),
        unexpected.join(", ")
    )))
}

/// Analytic Jacobian of `kind` at `x` for the named parameters `params`.
///
/// # Errors
///
/// [`CoreError::Eval`] with a message starting `unknown model type: '<kind>'`
/// for a name no kernel has; `kernel_jacobian does not support '<kind>': <reason>` for
/// a kind in [`KINDS_LEFT_OUT`];
/// `kernel '<kind>' takes [..]; missing [..], unexpected [..]` when the keys of
/// `params` are not exactly the kernel's parameter names;
/// `parameter '<name>' is not finite` and `x[<i>] is not finite` for NaN or
/// infinite inputs. Checks run in that order, all before any kernel call.
pub fn kernel_jacobian(
    kind: &str,
    params: &BTreeMap<String, f64>,
    x: &[f64],
) -> Result<KernelJacobian, CoreError> {
    let model_type = ModelTypeStr::from_wire(kind)
        .ok_or_else(|| eval_err(format!("unknown model type: '{kind}'")))?;
    if let Some((_, reason)) = KINDS_LEFT_OUT.iter().find(|(k, _)| *k == model_type) {
        return Err(eval_err(format!(
            "kernel_jacobian does not support '{kind}': {reason}"
        )));
    }
    let model = kernel(&model_type, &KernelArgs::default())?;
    let names: Vec<String> = model.param_names().iter().map(|n| n.to_string()).collect();
    check_arity(kind, &names, params)?;
    let ordered: Vec<f64> = names.iter().map(|n| params[n]).collect();
    if let Some((n, _)) = names.iter().zip(&ordered).find(|(_, v)| !v.is_finite()) {
        return Err(eval_err(format!("parameter '{n}' is not finite")));
    }
    if let Some(i) = x.iter().position(|v| !v.is_finite()) {
        return Err(eval_err(format!("x[{i}] is not finite")));
    }
    let mut values = vec![0.0_f64; x.len() * names.len()];
    let every = vec![Tangent::Unit; names.len()];
    model.jac_slice_into(x, &ordered, &every, &mut values);
    let validity =
        (model_type == ModelTypeStr::TrueVoigt).then(|| true_voigt_validity(&ordered, x));
    Ok(KernelJacobian {
        validity,
        param_names: names,
        method: model.derivative_rule().as_str(),
        n_points: x.len(),
        values,
    })
}
