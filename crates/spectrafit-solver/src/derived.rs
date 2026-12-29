//! Post-fit derived quantities: height, area and FWHM of every peak node
//! of a kernel that has them, with a delta-method standard error.
//!
//! Computed once per public `fit` call, from the final result alone: the
//! fitted parameter values and the returned `covariance` with its
//! `covariance_param_order`. The covariance is used exactly as returned (with
//! `sigma`: `(J_wᵀ J_w)⁻¹`; without: `(Jᵀ J)⁻¹` times the residual variance), full matrix with
//! cross terms, over the free parameters only:
//! `stderr² = Σᵢⱼ ∂q/∂pᵢ · C[i][j] · ∂q/∂pⱼ`.
//!
//! `stderr` is `None`, with `stderr_reason` saying why, in these cases (the
//! first that applies is reported):
//! - `fit_failed`: the fit reported `success = false`; every value is kept.
//!   One kind of failure is exempt: a fit (not `irls`, and not with estimated noise scales) that spent its evaluation
//!   budget at a stationary end point that no guard and no resolution check
//!   refuses ([`is_sound_budget_stop`](crate::postfit::is_sound_budget_stop));
//! - `no_covariance`: the result has no covariance;
//! - `tied_dependency`: a parameter the quantity depends on is tied by an
//!   expression (the tie's chain rule is not applied here);
//! - `at_bound`: a free parameter the quantity depends on ends on a finite
//!   bound (its `at_bound` flag is set). That parameter has no standard error
//!   of its own and is held in the covariance, so a quantity that depends on
//!   it is withheld by the same rule. So is one whose error an active relation of the
//!   graph cancels, such as the difference of two centres that ended at their smallest distance;
//! - `near_fold`: a free parameter `p` the quantity depends on lies at or
//!   beyond a fold point of the kernel, or within `k` = [`FOLD_MARGIN_SE`]
//!   = 2.5 of its own standard errors of one, `|p − p_fold| < k·sqrt(C_pp)`
//!   (`σ` at 0, the pseudo-Voigt fraction at 0 or 1, the true-Voigt `γ` at
//!   0); the quantity is not differentiable at the fold, and near it the
//!   linearisation behind the delta method does not hold. A fixed parameter
//!   at such a point is a constant and does not count;
//! - `no_free_dependency`: no parameter the quantity depends on is free (the
//!   same rule as a fixed parameter's own `stderr`);
//! - `non_finite_variance`: a needed covariance entry is not finite, a needed
//!   variance is negative, or the quadratic form is negative.
//!
//! Every quantity with a free fold parameter also reports, whatever its
//! reason, the nearest fold point (`fold`) and the signed distance to it in
//! that parameter's own standard errors (`fold_distance_se`); a fold
//! parameter on a bound has no standard error and is not considered. The result
//! records `k` in `derived_fold_margin_se`, so a stored result says which
//! test level withheld its standard errors.
//!
//! # Quantities of the request
//!
//! The expressions of [`FitGraphSpec::derived`] are evaluated at the same final values and
//! get the same delta method, with their exact gradients over the free parameters, through
//! ties and through other derived quantities. Two reasons do not occur for them:
//! `tied_dependency`, since the chain rule through the ties is applied, and `near_fold`,
//! since an expression in the parameters has no fold. `at_bound` applies when a free
//! parameter with a non-zero derivative ends on a bound. A quantity that depends on one
//! free parameter `p` with derivative `c` reports `|c|·stderr(p)`.
//!
//! A quantity whose value is not finite has no entry at all, so the
//! serialised map never carries a NaN or an infinity.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use spectrafit_graph::{derived_key, derived_plan};
use spectrafit_models::derived::{derived, Derived, PeakKernel, Quantity};
use spectrafit_types::{
    DerivedQuantitySpec, FitGraphSpec, FitResultSpec, FoldPoint, ModelTypeStr, ParameterResultSpec,
    StderrReason,
};

use crate::relations::is_fixed;
use crate::tied_stderr::quadratic_form_stderr;

#[cfg(test)]
thread_local! {
    /// Number of `attach_derived` calls on this thread (test observability).
    pub(crate) static CALLS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The derived-quantity kernel of `model`, if it has one. Only the four
/// kernels below have derived quantities; `voigt` does not clamp its fraction
/// and is not the `pseudo_voigt` kernel, so it has none.
fn kernel_of(model: &ModelTypeStr) -> Option<PeakKernel> {
    match model {
        ModelTypeStr::Gaussian => Some(PeakKernel::Gaussian),
        ModelTypeStr::Lorentzian => Some(PeakKernel::Lorentzian),
        ModelTypeStr::PseudoVoigt => Some(PeakKernel::PseudoVoigt),
        ModelTypeStr::TrueVoigt => Some(PeakKernel::TrueVoigt),
        _ => None,
    }
}

/// Whether `quantity` depends on kernel parameter `index` (kernel order:
/// amplitude, center, width, shape). The centre never enters.
fn depends_on(quantity: Quantity, index: usize) -> bool {
    match quantity {
        Quantity::Height => index == 0,
        Quantity::Area => index != 1,
        Quantity::Fwhm => index >= 2,
    }
}

/// Fully qualified keys of every parameter tied by an expression.
fn tied_keys(graph: &FitGraphSpec) -> BTreeSet<String> {
    let mut tied: BTreeSet<String> = graph
        .expr_edges
        .iter()
        .map(|e| format!("{}.{}", e.target_node, e.target_param))
        .collect();
    for (id, parameters) in graph.parameter_sets() {
        for (name, spec) in parameters {
            if spec.expr.is_some() {
                tied.insert(format!("{id}.{name}"));
            }
        }
    }
    tied
}

/// How many of its own standard errors a free parameter must lie from a fold
/// point for a derived quantity to keep its delta-method standard error.
///
/// A declared test level, fixed in advance, not a value tuned to data: the
/// rule tests "the parameter is at its fold" on the fitted value. If the
/// parameter is at its fold and its estimate is normal with this standard
/// error, a fit keeps its standard error with probability `P(Z ≥ 2.5)` ≈
/// 0.6 % at the clamped pseudo-Voigt fraction (one-sided: beyond the end is
/// always withheld) and `P(|Z| ≥ 2.5)` ≈ 1.2 % at `σ` and `γ` (two-sided,
/// through `|σ|` and `|γ|`). It is the same for every fit and no option
/// changes it. A boundary-valid interval (profile likelihood or bootstrap)
/// for a withheld quantity is not provided.
const FOLD_MARGIN_SE: f64 = 2.5;

/// Whether a free parameter at signed fold `distance` with variance `c_pp`
/// is near the fold: at or beyond it, or `distance < k·sqrt(c_pp)` with `k`
/// = [`FOLD_MARGIN_SE`]. Written as the negation of "clear of the fold" so
/// that a NaN counts as near.
fn near_fold(distance: f64, c_pp: f64) -> bool {
    !(distance > 0.0 && distance >= FOLD_MARGIN_SE * c_pp.sqrt())
}

/// Delta-method standard error of one quantity, or the reason it has none
/// (see the module documentation for every case and their order).
// Allowed: the quantity, its derivatives, the kernel keys, the tied and
// at-bound key sets, and the covariance with its order are each read once;
// a struct would only rename this list.
#[allow(clippy::too_many_arguments)]
fn delta_stderr(
    quantity: Quantity,
    d: &Derived,
    keys: &[String],
    tied: &BTreeSet<String>,
    at_bound: &BTreeSet<String>,
    covariance: Option<&Vec<Vec<f64>>>,
    order: &[String],
) -> Result<f64, StderrReason> {
    let cov = covariance.ok_or(StderrReason::NoCovariance)?;
    let deps: Vec<usize> = (0..keys.len())
        .filter(|&i| depends_on(quantity, i))
        .collect();
    if deps.iter().any(|&i| tied.contains(&keys[i])) {
        return Err(StderrReason::TiedDependency);
    }
    if deps.iter().any(|&i| at_bound.contains(&keys[i])) {
        return Err(StderrReason::AtBound);
    }
    // (kernel index, covariance position) of every free dependency.
    let free: Vec<(usize, usize)> = deps
        .iter()
        .filter_map(|&i| order.iter().position(|k| *k == keys[i]).map(|pos| (i, pos)))
        .collect();
    let entry = |i: usize, j: usize| cov.get(i).and_then(|row| row.get(j)).copied();
    let mut bad_variance = false;
    for fold in &d.folds {
        let Some(&(_, pos)) = free.iter().find(|&&(i, _)| i == fold.index) else {
            continue;
        };
        match entry(pos, pos) {
            Some(c) if c.is_finite() && c >= 0.0 => {
                if near_fold(fold.distance, c) {
                    return Err(StderrReason::NearFold);
                }
            }
            // An exact or beyond-fold point needs no variance to be withheld.
            _ if fold.distance <= 0.0 => return Err(StderrReason::NearFold),
            _ => bad_variance = true,
        }
    }
    if free.is_empty() {
        return Err(StderrReason::NoFreeDependency);
    }
    if bad_variance {
        return Err(StderrReason::NonFiniteVariance);
    }
    let mut var = 0.0;
    for &(i, pi) in &free {
        for &(j, pj) in &free {
            let c = entry(pi, pj).ok_or(StderrReason::NonFiniteVariance)?;
            if !c.is_finite() {
                return Err(StderrReason::NonFiniteVariance);
            }
            var += d.gradient[i] * c * d.gradient[j];
        }
    }
    if var >= 0.0 && var.is_finite() {
        Ok(var.sqrt())
    } else {
        Err(StderrReason::NonFiniteVariance)
    }
}

/// The free fold parameter of `d` nearest to its fold in its own standard
/// errors: the fold point and `distance / sqrt(C_pp)`, the smallest over the
/// free fold parameters (the first on a tie). `None` without a covariance,
/// without a free fold parameter, or when a free fold parameter's variance
/// is not a finite positive number or a distance is not finite in standard
/// errors. Independent of the stderr reason; informational only (the
/// withholding is decided by [`near_fold`]).
fn nearest_fold(
    d: &Derived,
    keys: &[String],
    at_bound: &BTreeSet<String>,
    covariance: Option<&Vec<Vec<f64>>>,
    order: &[String],
) -> Option<(FoldPoint, f64)> {
    let cov = covariance?;
    let mut nearest: Option<(FoldPoint, f64)> = None;
    for fold in &d.folds {
        // A fold parameter on a bound is held: it has no standard error.
        if at_bound.contains(&keys[fold.index]) {
            continue;
        }
        let Some(pos) = order.iter().position(|k| *k == keys[fold.index]) else {
            continue;
        };
        let c = cov.get(pos).and_then(|row| row.get(pos)).copied()?;
        // A zero, negative or NaN variance gives a non-finite ratio.
        let in_se = fold.distance / c.sqrt();
        if !(c.is_finite() && in_se.is_finite()) {
            return None;
        }
        if nearest.is_none_or(|(_, best)| in_se < best) {
            nearest = Some((fold.point, in_se));
        }
    }
    nearest
}

/// [`derived_with`] as for a fit that did not stop on its budget.
#[cfg(test)]
fn derived_quantities(
    graph: &FitGraphSpec,
    result: &FitResultSpec,
) -> BTreeMap<String, DerivedQuantitySpec> {
    derived_with(graph, result, result.success)
}

/// Height, area and FWHM for every peak node of `graph`, keyed
/// `"<node_id>.<quantity>"`, with standard errors only when `sound`.
fn derived_with(
    graph: &FitGraphSpec,
    result: &FitResultSpec,
    sound: bool,
) -> BTreeMap<String, DerivedQuantitySpec> {
    let tied = tied_keys(graph);
    let at_bound: BTreeSet<String> = result
        .parameters
        .iter()
        .filter(|(_, p)| p.is_held())
        .map(|(k, _)| k.clone())
        .collect();
    let mut out = BTreeMap::new();
    for node in &graph.nodes {
        let Some(kernel) = kernel_of(&node.model_type) else {
            continue;
        };
        let keys: Vec<String> = kernel
            .parameter_names()
            .iter()
            .map(|p| format!("{}.{p}", node.id))
            .collect();
        let Some(values) = keys
            .iter()
            .map(|k| result.parameters.get(k).map(|p| p.value))
            .collect::<Option<Vec<f64>>>()
        else {
            continue;
        };
        for quantity in Quantity::ALL {
            let Some(d) = derived(kernel, quantity, &values) else {
                continue;
            };
            let stderr = if sound {
                delta_stderr(
                    quantity,
                    &d,
                    &keys,
                    &tied,
                    &at_bound,
                    result.covariance.as_ref(),
                    &result.covariance_param_order,
                )
            } else {
                Err(StderrReason::FitFailed)
            };
            let fold = nearest_fold(
                &d,
                &keys,
                &at_bound,
                result.covariance.as_ref(),
                &result.covariance_param_order,
            );
            out.insert(
                format!("{}.{}", node.id, quantity.as_str()),
                DerivedQuantitySpec {
                    value: d.value,
                    stderr: stderr.ok(),
                    stderr_reason: stderr.err(),
                    fold: fold.map(|(point, _)| point),
                    fold_distance_se: fold.map(|(_, in_se)| in_se),
                },
            );
        }
    }
    out
}

/// The standard error of a quantity with the sparse gradient `g` over the free
/// parameters, or the reason it has none, in the order of [`StderrReason`].
fn expression_stderr(
    g: &BTreeMap<String, f64>,
    result: &FitResultSpec,
) -> Result<f64, StderrReason> {
    let covariance = result
        .covariance
        .as_ref()
        .ok_or(StderrReason::NoCovariance)?;
    let parameters = || g.keys().filter_map(|k| result.parameters.get(k));
    if parameters().any(ParameterResultSpec::is_held) {
        return Err(StderrReason::AtBound);
    }
    if g.is_empty() {
        return Err(StderrReason::NoFreeDependency);
    }
    let stderr = if let [(source, c)] = g.iter().collect::<Vec<_>>()[..] {
        result.parameters[source].stderr.map(|s| c.abs() * s)
    } else {
        quadratic_form_stderr(g, covariance, &result.covariance_param_order)
    };
    if stderr.is_some_and(|s| is_fixed(g, s, result)) {
        return Err(StderrReason::AtBound);
    }
    stderr
        .filter(|s| s.is_finite())
        .ok_or(StderrReason::NonFiniteVariance)
}

/// The quantities of [`FitGraphSpec::derived`] by name, with standard errors only when
/// `sound`. One that has no finite value is left out.
fn requested(
    graph: &FitGraphSpec,
    result: &FitResultSpec,
    sound: bool,
) -> BTreeMap<String, DerivedQuantitySpec> {
    if graph.derived.is_empty() {
        return BTreeMap::new();
    }
    // A graph that was fitted has a plan.
    let Ok(plan) = derived_plan(graph) else {
        return BTreeMap::new();
    };
    let mut values: HashMap<String, f64> = result
        .parameters
        .iter()
        .map(|(k, p)| (k.clone(), p.value))
        .collect();
    // Quantities without a value are NaN afterwards.
    let _ = plan.apply_reporting(&mut values);
    let gradients = plan.gradients(&values, &result.covariance_param_order);
    let entry = |name: &String| {
        let key = derived_key(name);
        let value = values.get(&key).copied().filter(|v| v.is_finite())?;
        let stderr = if sound {
            let none = BTreeMap::new();
            expression_stderr(gradients.get(&key).unwrap_or(&none), result)
        } else {
            Err(StderrReason::FitFailed)
        };
        let quantity = DerivedQuantitySpec {
            value,
            stderr: stderr.ok(),
            stderr_reason: stderr.err(),
            fold: None,
            fold_distance_se: None,
        };
        Some((name.clone(), quantity))
    };
    graph.derived.keys().filter_map(entry).collect()
}

/// Fill `result.derived` from the final result. Called exactly once per
/// public `fit` call, after every solver path has finished. `sound_budget_stop`
/// releases the standard errors of a failed fit
/// ([`is_sound_budget_stop`](crate::postfit::is_sound_budget_stop)).
pub(crate) fn attach_derived(
    graph: &FitGraphSpec,
    sound_budget_stop: bool,
    result: &mut FitResultSpec,
) {
    #[cfg(test)]
    CALLS.with(|c| c.set(c.get() + 1));
    let sound = result.success || sound_budget_stop;
    let mut derived = derived_with(graph, result, sound);
    derived.extend(requested(graph, result, sound));
    result.derived = derived;
    result.derived_fold_margin_se = (!result.derived.is_empty()).then_some(FOLD_MARGIN_SE);
}

#[cfg(test)]
mod tests {
    use super::{derived_quantities, near_fold, CALLS, FOLD_MARGIN_SE};
    use crate::fit;
    use spectrafit_types::{
        DerivedQuantitySpec, ExprEdge, FitGraphSpec, FitOptionsSpec, FitResultSpec, FoldPoint,
        MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterResultSpec, ParameterSpec,
        StderrReason,
    };
    use std::collections::BTreeMap;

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

    fn fixed(value: f64) -> ParameterSpec {
        ParameterSpec {
            vary: false,
            ..free(value)
        }
    }

    fn node(id: &str, model_type: ModelTypeStr, params: &[(&str, ParameterSpec)]) -> ModelNodeSpec {
        ModelNodeSpec {
            shared: Default::default(),
            id: id.to_string(),
            model_type,
            parameters: params
                .iter()
                .map(|(k, p)| ((*k).to_string(), p.clone()))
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

    fn opts(solver: &str) -> FitOptionsSpec {
        FitOptionsSpec {
            schema_version: None,
            solver: solver.to_string(),
            max_iterations: 300,
            tolerance: 1e-10,
            ..Default::default()
        }
    }

    fn gauss(x: f64, a: f64, c: f64, s: f64) -> f64 {
        a * (-(x - c).powi(2) / (2.0 * s * s)).exp()
    }

    /// Deterministic noise in [-0.5, 0.5).
    fn noise(n: usize) -> Vec<f64> {
        let mut state: u64 = 0x9e37_79b9_7f4a_7c15;
        (0..n)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .collect()
    }

    fn data(f: impl Fn(f64) -> f64) -> MeasurementSpec {
        let x: Vec<f64> = (0..161).map(|i| -8.0 + 16.0 * i as f64 / 160.0).collect();
        let e = noise(x.len());
        let y = x
            .iter()
            .zip(&e)
            .map(|(&xi, ei)| f(xi) + 0.01 * ei)
            .collect();
        MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        }
    }

    fn two_gaussians() -> MeasurementSpec {
        data(|x| gauss(x, 4.0, -1.5, 0.7) + gauss(x, 2.0, 2.0, 0.9))
    }

    fn calls() -> u64 {
        CALLS.with(std::cell::Cell::get)
    }

    #[test]
    fn derived_is_computed_exactly_once_per_fit() {
        let g = graph(
            vec![
                node(
                    "a",
                    ModelTypeStr::Gaussian,
                    &[
                        ("amplitude", free(3.0)),
                        ("center", free(-1.0)),
                        ("sigma", free(1.2)),
                    ],
                ),
                node(
                    "b",
                    ModelTypeStr::Gaussian,
                    &[
                        ("amplitude", free(1.0)),
                        ("center", free(2.5)),
                        ("sigma", free(1.5)),
                    ],
                ),
            ],
            vec![],
        );
        for solver in ["lm", "irls", "varpro"] {
            let before = calls();
            let r = fit(&g, vec![two_gaussians()], &opts(solver)).expect(solver);
            assert_eq!(calls() - before, 1, "{solver}");
            assert_eq!(r.derived.len(), 6, "{solver}");
        }
        // The global path runs DE and an inner LM refinement: still once.
        let mut bounded = g.clone();
        for n in &mut bounded.nodes {
            for (name, p) in &mut n.parameters {
                (p.min, p.max) = match name.as_str() {
                    "amplitude" => (0.1, 10.0),
                    "center" => (-4.0, 4.0),
                    _ => (0.2, 3.0),
                };
            }
        }
        let before = calls();
        let r = fit(&bounded, vec![two_gaussians()], &opts("global")).expect("global");
        assert_eq!(calls() - before, 1, "global");
        assert!(r.n_de_generations.is_some());
        // An LM fit with many iterations: once, not per iteration.
        let mut far = g.clone();
        far.nodes[0].parameters.get_mut("center").expect("c").value = -5.0;
        let before = calls();
        let r = fit(&far, vec![two_gaussians()], &opts("lm")).expect("lm far");
        assert_eq!(calls() - before, 1);
        assert!(r.success && r.n_iter >= 30, "n_iter {}", r.n_iter);
    }

    #[test]
    fn stderr_uses_the_full_covariance() {
        let g = graph(
            vec![node(
                "a",
                ModelTypeStr::Gaussian,
                &[
                    ("amplitude", free(3.5)),
                    ("center", free(-1.2)),
                    ("sigma", free(0.6)),
                ],
            )],
            vec![],
        );
        let r = fit(&g, vec![data(|x| gauss(x, 4.0, -1.5, 0.7))], &opts("lm")).expect("fit");
        let cov = r.covariance.as_ref().expect("covariance");
        let ia = r
            .covariance_param_order
            .iter()
            .position(|k| k == "a.amplitude")
            .expect("a");
        let is = r
            .covariance_param_order
            .iter()
            .position(|k| k == "a.sigma")
            .expect("s");
        let a = r.parameters["a.amplitude"].value;
        let s = r.parameters["a.sigma"].value;
        let k = (2.0 * std::f64::consts::PI).sqrt();
        let (ga, gs) = (s.abs() * k, a * s.signum() * k);
        let want =
            (ga * ga * cov[ia][ia] + 2.0 * ga * gs * cov[ia][is] + gs * gs * cov[is][is]).sqrt();
        let got = r.derived["a.area"].stderr.expect("area stderr");
        assert!((got - want).abs() <= 1e-12 * want, "{got} vs {want}");
        let diag = (ga * ga * cov[ia][ia] + gs * gs * cov[is][is]).sqrt();
        assert!(
            (diag - want).abs() > 1e-3 * want,
            "cross term must matter here"
        );
        let h = &r.derived["a.height"];
        assert_eq!(h.value.to_bits(), a.to_bits());
        let amp_se = r.parameters["a.amplitude"].stderr.expect("amp se");
        assert!((h.stderr.expect("h se") - amp_se).abs() <= 1e-14 * amp_se);
    }

    #[test]
    fn tied_width_gives_none_not_zero() {
        // b.sigma = a.sigma (an expression edge); b.amplitude free.
        let g = graph(
            vec![
                node(
                    "a",
                    ModelTypeStr::Gaussian,
                    &[
                        ("amplitude", free(3.0)),
                        ("center", free(-1.0)),
                        ("sigma", free(0.8)),
                    ],
                ),
                node(
                    "b",
                    ModelTypeStr::Gaussian,
                    &[
                        ("amplitude", free(1.5)),
                        ("center", free(2.2)),
                        ("sigma", fixed(0.8)),
                    ],
                ),
            ],
            vec![ExprEdge {
                target_node: "b".into(),
                target_param: "sigma".into(),
                expression: "a.sigma".into(),
            }],
        );
        let r = fit(
            &g,
            vec![data(|x| gauss(x, 4.0, -1.5, 0.8) + gauss(x, 2.0, 2.0, 0.8))],
            &opts("lm"),
        )
        .expect("fit");
        assert!(r.covariance.is_some());
        assert!(r.derived["b.fwhm"].stderr.is_none());
        assert!(r.derived["b.area"].stderr.is_none());
        assert!(r.derived["b.height"].stderr.is_some());
        assert_eq!(
            reason(&r.derived, "b.fwhm"),
            Some(StderrReason::TiedDependency)
        );
        assert!(r.derived["a.fwhm"].stderr.is_some_and(|v| v > 0.0));
        // The value is still reported.
        assert!(r.derived["b.fwhm"].value > 0.0);

        // The same tie through `ParameterSpec::expr`.
        let mut g2 = g.clone();
        g2.expr_edges.clear();
        let bs = g2.nodes[1].parameters.get_mut("sigma").expect("sigma");
        bs.expr = Some("a.sigma".into());
        let r2 = fit(
            &g2,
            vec![data(|x| gauss(x, 4.0, -1.5, 0.8) + gauss(x, 2.0, 2.0, 0.8))],
            &opts("lm"),
        )
        .expect("fit");
        assert!(r2.derived["b.fwhm"].stderr.is_none());
    }

    #[test]
    fn tied_height_gives_none_not_zero() {
        // b.amplitude = 0.5 * a.amplitude; b.sigma free.
        let g = graph(
            vec![
                node(
                    "a",
                    ModelTypeStr::Gaussian,
                    &[
                        ("amplitude", free(3.0)),
                        ("center", free(-1.0)),
                        ("sigma", free(0.8)),
                    ],
                ),
                node(
                    "b",
                    ModelTypeStr::Gaussian,
                    &[
                        ("amplitude", fixed(1.5)),
                        ("center", free(2.2)),
                        ("sigma", free(0.8)),
                    ],
                ),
            ],
            vec![ExprEdge {
                target_node: "b".into(),
                target_param: "amplitude".into(),
                expression: "0.5 * a.amplitude".into(),
            }],
        );
        let r = fit(
            &g,
            vec![data(|x| gauss(x, 4.0, -1.5, 0.7) + gauss(x, 2.0, 2.0, 0.9))],
            &opts("lm"),
        )
        .expect("fit");
        assert!(r.covariance.is_some());
        assert!(r.derived["b.height"].stderr.is_none());
        assert!(r.derived["b.area"].stderr.is_none());
        assert!(r.derived["b.fwhm"].stderr.is_some_and(|v| v > 0.0));
        assert!(r.derived["a.height"].stderr.is_some_and(|v| v > 0.0));
        assert!(r.derived["b.height"].value > 0.0);
    }

    /// Timing of the derived evaluator: 20 pseudo-Voigt nodes x 3 quantities
    /// at 80 free parameters, median of 5 calls, under 100 ms. Manual:
    /// `cargo test --release -p spectrafit-solver derived_timing -- --ignored`.
    #[test]
    #[ignore = "timing; run manually in release"]
    fn derived_timing() {
        let mut nodes = Vec::new();
        let mut result_params = std::collections::BTreeMap::new();
        let mut order = Vec::new();
        for i in 0..20 {
            let id = format!("p{i:02}");
            let values = [
                ("amplitude", 1.0 + i as f64),
                ("center", i as f64),
                ("sigma", 0.5),
                ("fraction", 0.4),
            ];
            nodes.push(node(
                &id,
                ModelTypeStr::PseudoVoigt,
                &values.map(|(k, v)| (k, free(v))),
            ));
            for (k, v) in values {
                let key = format!("{id}.{k}");
                order.push(key.clone());
                result_params.insert(
                    key.clone(),
                    ParameterResultSpec {
                        name: key,
                        value: v,
                        min: None,
                        max: None,
                        vary: true,
                        expr: None,
                        scale: None,
                        stderr: None,
                        at_bound: None,
                        stderr_reason: None,
                        stderr_method: None,
                    },
                );
            }
        }
        let g = graph(nodes, vec![]);
        // Any finished result serves as the frame; parameters and covariance
        // are replaced by the 80-variable set above.
        let small = graph(
            vec![node(
                "a",
                ModelTypeStr::Gaussian,
                &[
                    ("amplitude", free(3.0)),
                    ("center", free(-1.0)),
                    ("sigma", free(0.8)),
                ],
            )],
            vec![],
        );
        let mut r = fit(&small, vec![two_gaussians()], &opts("lm")).expect("fit");
        let n = order.len();
        assert_eq!(n, 80);
        r.parameters = result_params;
        r.covariance_param_order = order;
        r.covariance = Some(
            (0..n)
                .map(|i| (0..n).map(|j| if i == j { 1e-4 } else { 1e-6 }).collect())
                .collect(),
        );
        let mut times: Vec<f64> = (0..5)
            .map(|_| {
                let t0 = std::time::Instant::now();
                let d = derived_quantities(&g, &r);
                let dt = t0.elapsed().as_secs_f64() * 1e3;
                assert_eq!(d.len(), 60);
                dt
            })
            .collect();
        times.sort_by(f64::total_cmp);
        let median = times[2];
        eprintln!("derived_timing median {median:.3} ms over 5 calls");
        assert!(median < 100.0, "median {median} ms");
    }

    #[test]
    fn fold_points_give_none_and_fixed_folds_do_not() {
        // A pseudo-Voigt whose fraction sits at the upper bound 1.
        let pv = |fraction: ParameterSpec| {
            graph(
                vec![node(
                    "p",
                    ModelTypeStr::PseudoVoigt,
                    &[
                        ("amplitude", free(3.0)),
                        ("center", free(0.1)),
                        ("sigma", free(0.9)),
                        ("fraction", fraction),
                    ],
                )],
                vec![],
            )
        };
        let lorentz = |x: f64| 3.0 / (1.0 + (x / 0.8).powi(2));
        let at_bound = ParameterSpec {
            min: 0.0,
            max: 1.0,
            ..free(1.0)
        };
        let r = fit(&pv(at_bound.clone()), vec![data(lorentz)], &opts("lm")).expect("fit");
        let eta = r.parameters["p.fraction"].value;
        if eta >= 1.0 {
            assert!(r.derived["p.fwhm"].stderr.is_none(), "eta {eta}");
            assert!(r.derived["p.area"].stderr.is_none(), "eta {eta}");
        }
        // Fixed at 1: a constant of the model, the width stays differentiable.
        let r = fit(&pv(fixed(1.0)), vec![data(lorentz)], &opts("lm")).expect("fit");
        assert!(r.derived["p.fwhm"].stderr.is_some_and(|v| v > 0.0));
        assert!(r.derived["p.area"].stderr.is_some_and(|v| v > 0.0));
        // The same point with the fraction free (in the covariance): no stderr.
        let free_eta = with_extra_free(&r, "p.fraction");
        for eta in [0.0, 1.0] {
            let mut at = free_eta.clone();
            at.parameters.get_mut("p.fraction").expect("fraction").value = eta;
            let d = derived_quantities(&pv(at_bound.clone()), &at);
            assert!(d["p.fwhm"].stderr.is_none(), "eta {eta}");
            assert!(d["p.area"].stderr.is_none(), "eta {eta}");
            assert!(d["p.height"].stderr.is_some(), "eta {eta}");
        }

        // A true Voigt with gamma fixed at 0 is a Gaussian: smooth in the free
        // parameters. With gamma free and fitted exactly at 0 the width is not.
        let tv = |gamma: ParameterSpec| {
            graph(
                vec![node(
                    "t",
                    ModelTypeStr::TrueVoigt,
                    &[
                        ("amplitude", free(3.0)),
                        ("center", free(0.1)),
                        ("sigma", free(0.9)),
                        ("gamma", gamma),
                    ],
                )],
                vec![],
            )
        };
        let r = fit(
            &tv(fixed(0.0)),
            vec![data(|x| gauss(x, 3.0, 0.0, 0.8))],
            &opts("lm"),
        )
        .expect("fit");
        assert!(r.derived["t.fwhm"].stderr.is_some_and(|v| v > 0.0));
        let synthetic = with_extra_free(&r, "t.gamma");
        let d = derived_quantities(&tv(free(0.0)), &synthetic);
        assert!(d["t.fwhm"].stderr.is_none());
        assert!(d["t.area"].stderr.is_none());
        assert!(d["t.height"].stderr.is_some());
        // Away from the fold the same free gamma gives a stderr.
        let mut away = synthetic.clone();
        away.parameters.get_mut("t.gamma").expect("gamma").value = 0.05;
        let d = derived_quantities(&tv(free(0.05)), &away);
        assert!(d["t.fwhm"].stderr.is_some_and(|v| v > 0.0));
    }

    /// `r` with `key` appended to the free parameters: one more covariance
    /// row and column, uncorrelated, variance 1e-4.
    fn with_extra_free(r: &FitResultSpec, key: &str) -> FitResultSpec {
        let mut out = r.clone();
        out.covariance_param_order.push(key.to_string());
        let n = out.covariance_param_order.len();
        let cov = out.covariance.as_mut().expect("cov");
        for row in cov.iter_mut() {
            row.push(0.0);
        }
        let mut last = vec![0.0; n];
        last[n - 1] = 1e-4;
        cov.push(last);
        out
    }

    #[test]
    fn negative_gaussian_sigma_gives_a_positive_width() {
        let g = graph(
            vec![node(
                "a",
                ModelTypeStr::Gaussian,
                &[
                    ("amplitude", free(3.5)),
                    ("center", free(-1.2)),
                    ("sigma", free(-0.6)),
                ],
            )],
            vec![],
        );
        let r = fit(&g, vec![data(|x| gauss(x, 4.0, -1.5, 0.7))], &opts("lm")).expect("fit");
        let s = r.parameters["a.sigma"].value;
        assert!(s < 0.0, "fit kept the sign of sigma: {s}");
        let w = &r.derived["a.fwhm"];
        assert!(w.value > 0.0);
        assert!((w.value - 2.0 * (2.0 * 2f64.ln()).sqrt() * s.abs()).abs() <= 1e-15 * w.value);
        assert!(r.derived["a.area"].value > 0.0);
        let se = r.parameters["a.sigma"].stderr.expect("se");
        let wse = w.stderr.expect("width se");
        assert!((wse - 2.0 * (2.0 * 2f64.ln()).sqrt() * se).abs() <= 1e-12 * wse);
    }

    #[test]
    fn true_voigt_sigma_zero_serialises_without_nan() {
        let tv = graph(
            vec![node(
                "t",
                ModelTypeStr::TrueVoigt,
                &[
                    ("amplitude", free(3.0)),
                    ("center", free(0.1)),
                    ("sigma", free(0.5)),
                    ("gamma", free(0.4)),
                ],
            )],
            vec![],
        );
        let r = fit(
            &tv,
            vec![data(|x| 3.0 / (1.0 + (x / 0.5).powi(2)))],
            &opts("lm"),
        )
        .expect("fit");
        let mut at_zero: FitResultSpec = r.clone();
        at_zero.parameters.get_mut("t.sigma").expect("sigma").value = 0.0;
        let d = derived_quantities(&tv, &at_zero);
        for q in ["t.area", "t.fwhm", "t.height"] {
            assert!(d[q].value.is_finite(), "{q}");
        }
        assert!(d["t.fwhm"].stderr.is_none());
        assert!(d["t.area"].stderr.is_none());
        at_zero.derived = d;
        // serde_json writes a non-finite f64 as `null`: every value must be a
        // number, and a missing stderr is the only `null`.
        let json = serde_json::to_value(&at_zero.derived).expect("json");
        for (k, v) in json.as_object().expect("map") {
            assert!(v["value"].is_f64(), "{k}: {v}");
            assert!(v["stderr"].is_null() || v["stderr"].is_f64(), "{k}: {v}");
        }
        assert!(json["t.fwhm"]["stderr"].is_null());
        // A negative sigma is not a Voigt line: no width and no area entry.
        at_zero.parameters.get_mut("t.sigma").expect("sigma").value = -0.5;
        let d = derived_quantities(&tv, &at_zero);
        assert!(!d.contains_key("t.fwhm") && !d.contains_key("t.area"));
        assert!(d.contains_key("t.height"));
    }

    #[test]
    fn no_covariance_gives_values_without_stderr() {
        let g = graph(
            vec![node(
                "a",
                ModelTypeStr::Gaussian,
                &[
                    ("amplitude", free(3.0)),
                    ("center", free(-1.0)),
                    ("sigma", free(0.8)),
                ],
            )],
            vec![],
        );
        let run = |solver| {
            let datasets = vec![data(|x| gauss(x, 4.0, -1.5, 0.7))];
            fit(&g, datasets, &opts(solver)).expect(solver)
        };
        // VarPro has a covariance, so its derived quantities have the errors of `lm`.
        let (mut r, lm) = (run("varpro"), run("lm"));
        for q in ["a.area", "a.fwhm", "a.height"] {
            let (got, want) = (r.derived[q].stderr, lm.derived[q].stderr);
            let (got, want) = (got.expect("varpro"), want.expect("lm"));
            assert!((got - want).abs() <= 1e-6 * want, "{q}: {got} {want}");
        }
        r.covariance = None;
        r.derived = derived_quantities(&g, &r);
        for q in ["a.area", "a.fwhm", "a.height"] {
            assert!(r.derived[q].value.is_finite());
            assert!(r.derived[q].stderr.is_none(), "{q}");
            assert_eq!(
                r.derived[q].stderr_reason,
                Some(StderrReason::NoCovariance),
                "{q}"
            );
        }
    }

    #[test]
    fn other_kernels_have_no_entries_and_fixed_only_quantities_have_no_stderr() {
        let g = graph(
            vec![
                node(
                    "v",
                    ModelTypeStr::Voigt,
                    &[
                        ("amplitude", free(3.0)),
                        ("center", free(-1.0)),
                        ("sigma", free(0.8)),
                        ("fraction", fixed(0.3)),
                    ],
                ),
                node(
                    "a",
                    ModelTypeStr::Gaussian,
                    &[
                        ("amplitude", free(1.0)),
                        ("center", free(2.0)),
                        ("sigma", fixed(0.9)),
                    ],
                ),
                node("bg", ModelTypeStr::Constant, &[("c", free(0.0))]),
                node(
                    "l",
                    ModelTypeStr::Lorentzian,
                    &[
                        ("amplitude", free(0.5)),
                        ("center", free(4.0)),
                        ("sigma", free(0.6)),
                    ],
                ),
            ],
            vec![],
        );
        let r = fit(&g, vec![two_gaussians()], &opts("lm")).expect("fit");
        let keys: Vec<&str> = r.derived.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            ["a.area", "a.fwhm", "a.height", "l.area", "l.fwhm", "l.height"]
        );
        let ls = r.parameters["l.sigma"].value;
        assert_eq!(r.derived["l.fwhm"].value, 2.0 * ls.abs());
        // a.sigma fixed: the width depends on no free parameter.
        assert!(r.derived["a.fwhm"].stderr.is_none());
        assert_eq!(
            reason(&r.derived, "a.fwhm"),
            Some(StderrReason::NoFreeDependency)
        );
        assert!(r.derived["a.area"].stderr.is_some());
    }

    #[test]
    fn non_finite_or_negative_variance_gives_none() {
        let g = graph(
            vec![node(
                "a",
                ModelTypeStr::Gaussian,
                &[
                    ("amplitude", free(3.0)),
                    ("center", free(-1.0)),
                    ("sigma", free(0.8)),
                ],
            )],
            vec![],
        );
        let r = fit(&g, vec![data(|x| gauss(x, 4.0, -1.5, 0.7))], &opts("lm")).expect("fit");
        let is = r
            .covariance_param_order
            .iter()
            .position(|k| k == "a.sigma")
            .expect("s");
        let mut bad = r.clone();
        bad.covariance.as_mut().expect("cov")[is][is] = f64::NAN;
        let d = derived_quantities(&g, &bad);
        assert!(d["a.fwhm"].stderr.is_none());
        assert_eq!(reason(&d, "a.fwhm"), Some(StderrReason::NonFiniteVariance));
        assert!(d["a.height"].stderr.is_some());
        let mut neg = r.clone();
        neg.covariance.as_mut().expect("cov")[is][is] = -1.0;
        let d = derived_quantities(&g, &neg);
        assert!(d["a.fwhm"].stderr.is_none());
        // A parameter missing from the result: the node has no entries.
        let mut missing = r.clone();
        missing.parameters.remove("a.sigma");
        assert!(derived_quantities(&g, &missing).is_empty());
    }

    // -----------------------------------------------------------------------
    // Reasons and the near-fold rule, on synthetic results
    // -----------------------------------------------------------------------

    /// Every entry has a stderr or a reason, never both and never neither.
    fn assert_reason_iff_none(d: &BTreeMap<String, DerivedQuantitySpec>) {
        for (k, e) in d {
            assert_eq!(
                e.stderr.is_none(),
                e.stderr_reason.is_some(),
                "{k}: stderr {:?} reason {:?}",
                e.stderr,
                e.stderr_reason
            );
        }
    }

    fn reason(d: &BTreeMap<String, DerivedQuantitySpec>, key: &str) -> Option<StderrReason> {
        assert_reason_iff_none(d);
        d[key].stderr_reason
    }

    /// A finished result whose parameters are `params` (`(key, value,
    /// variance)`; a `None` variance is a fixed parameter) with a diagonal
    /// covariance over the free ones.
    fn synthetic(params: &[(&str, f64, Option<f64>)]) -> FitResultSpec {
        let frame = graph(
            vec![node(
                "a",
                ModelTypeStr::Gaussian,
                &[
                    ("amplitude", free(3.0)),
                    ("center", free(-1.0)),
                    ("sigma", free(0.8)),
                ],
            )],
            vec![],
        );
        let mut r = fit(
            &frame,
            vec![data(|x| gauss(x, 4.0, -1.5, 0.7))],
            &opts("lm"),
        )
        .expect("fit");
        assert!(r.success);
        r.parameters = params
            .iter()
            .map(|&(k, value, var)| {
                let p = ParameterResultSpec {
                    name: k.to_string(),
                    value,
                    min: None,
                    max: None,
                    vary: var.is_some(),
                    expr: None,
                    scale: None,
                    stderr: var.map(f64::sqrt),
                    at_bound: None,
                    stderr_reason: None,
                    stderr_method: None,
                };
                (k.to_string(), p)
            })
            .collect();
        let free_params: Vec<(&str, f64)> = params
            .iter()
            .filter_map(|&(k, _, var)| var.map(|v| (k, v)))
            .collect();
        r.covariance_param_order = free_params.iter().map(|(k, _)| (*k).to_string()).collect();
        let n = free_params.len();
        r.covariance = Some(
            (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| if i == j { free_params[i].1 } else { 0.0 })
                        .collect()
                })
                .collect(),
        );
        r
    }

    fn one_node(id: &str, model_type: ModelTypeStr) -> FitGraphSpec {
        let names: &[&str] = match model_type {
            ModelTypeStr::PseudoVoigt => &["amplitude", "center", "sigma", "fraction"],
            ModelTypeStr::TrueVoigt => &["amplitude", "center", "sigma", "gamma"],
            _ => &["amplitude", "center", "sigma"],
        };
        let params: Vec<(&str, ParameterSpec)> = names.iter().map(|n| (*n, free(1.0))).collect();
        graph(vec![node(id, model_type, &params)], vec![])
    }

    /// The largest f64 below `v` (positive `v`).
    fn below(v: f64) -> f64 {
        f64::from_bits(v.to_bits() - 1)
    }

    /// The smallest f64 above `v` (positive `v`).
    fn above(v: f64) -> f64 {
        f64::from_bits(v.to_bits() + 1)
    }

    #[test]
    fn the_margin_is_the_declared_test_level() {
        assert_eq!(FOLD_MARGIN_SE.to_bits(), 2.5_f64.to_bits());
    }

    #[test]
    fn near_fold_rule_boundary_is_two_and_a_half_standard_errors() {
        // se = 0.25, 2.5 se = 0.625, all exact in binary.
        assert!(!near_fold(0.625, 0.0625), "at 2.5 se: kept");
        assert!(near_fold(below(0.625), 0.0625), "just inside 2.5 se");
        assert!(!near_fold(above(0.625), 0.0625), "just outside 2.5 se");
        assert!(near_fold(0.5, 0.0625), "at 2 se: withheld");
        assert!(near_fold(0.0, 0.0625), "exact fold");
        assert!(near_fold(0.0, 0.0), "exact fold with zero variance");
        assert!(near_fold(-0.2, 1e-30), "beyond the fold");
        assert!(!near_fold(1e-300, 0.0), "zero variance off the fold");
        assert!(near_fold(1.0, f64::NAN), "NaN variance counts as near");
    }

    #[test]
    fn gaussian_sigma_near_zero_is_withheld_inside_the_margin() {
        let g = one_node("a", ModelTypeStr::Gaussian);
        for (sigma, want) in [
            (0.625, None),
            (-0.625, None),
            (above(0.625), None),
            (below(0.625), Some(StderrReason::NearFold)),
            (-below(0.625), Some(StderrReason::NearFold)),
            (0.5, Some(StderrReason::NearFold)),
            (0.1, Some(StderrReason::NearFold)),
            (0.0, Some(StderrReason::NearFold)),
        ] {
            let r = synthetic(&[
                ("a.amplitude", 2.0, Some(0.01)),
                ("a.center", 0.0, Some(0.01)),
                ("a.sigma", sigma, Some(0.0625)),
            ]);
            let d = derived_quantities(&g, &r);
            assert_eq!(reason(&d, "a.fwhm"), want, "fwhm sigma {sigma}");
            assert_eq!(reason(&d, "a.area"), want, "area sigma {sigma}");
            assert_eq!(reason(&d, "a.height"), None, "height sigma {sigma}");
            // The value is always reported.
            assert!(d["a.fwhm"].value.is_finite());
        }
        // The same for the Lorentzian width.
        let l = one_node("l", ModelTypeStr::Lorentzian);
        for (sigma, want) in [(0.625, None), (below(0.625), Some(StderrReason::NearFold))] {
            let r = synthetic(&[
                ("l.amplitude", 2.0, Some(0.01)),
                ("l.center", 0.0, Some(0.01)),
                ("l.sigma", sigma, Some(0.0625)),
            ]);
            let d = derived_quantities(&l, &r);
            assert_eq!(reason(&d, "l.fwhm"), want, "lorentzian sigma {sigma}");
            assert_eq!(reason(&d, "l.area"), want, "lorentzian sigma {sigma}");
        }
    }

    #[test]
    fn pseudo_voigt_fraction_near_either_end_is_withheld() {
        // se = 0.125, 2.5 se = 0.3125.
        let g = one_node("p", ModelTypeStr::PseudoVoigt);
        let near = Some(StderrReason::NearFold);
        for (eta, want) in [
            (0.5, None),
            (0.3125, None),
            (0.6875, None),
            (below(0.3125), near),
            (above(0.6875), near),
            (0.25, near),
            (0.75, near),
            (0.0, near),
            (1.0, near),
            (-0.2, near),
            (1.3, near),
        ] {
            let r = synthetic(&[
                ("p.amplitude", 2.0, Some(0.01)),
                ("p.center", 0.0, Some(0.01)),
                ("p.sigma", 0.8, Some(0.0001)),
                ("p.fraction", eta, Some(0.015625)),
            ]);
            let d = derived_quantities(&g, &r);
            assert_eq!(reason(&d, "p.fwhm"), want, "fwhm eta {eta}");
            assert_eq!(reason(&d, "p.area"), want, "area eta {eta}");
            assert_eq!(reason(&d, "p.height"), None, "height eta {eta}");
        }
        // Beyond an end with a tiny variance: still withheld (no gradient).
        let r = synthetic(&[
            ("p.amplitude", 2.0, Some(0.01)),
            ("p.center", 0.0, Some(0.01)),
            ("p.sigma", 0.8, Some(0.0001)),
            ("p.fraction", -0.2, Some(1e-12)),
        ]);
        let d = derived_quantities(&g, &r);
        assert_eq!(reason(&d, "p.fwhm"), near);
        // Fixed at a fold: a constant of the model, not withheld.
        let r = synthetic(&[
            ("p.amplitude", 2.0, Some(0.01)),
            ("p.center", 0.0, Some(0.01)),
            ("p.sigma", 0.8, Some(0.0001)),
            ("p.fraction", 1.0, None),
        ]);
        let d = derived_quantities(&g, &r);
        assert_eq!(reason(&d, "p.fwhm"), None);
        assert_eq!(reason(&d, "p.area"), None);
    }

    #[test]
    fn true_voigt_gamma_and_sigma_near_zero_are_withheld() {
        let g = one_node("t", ModelTypeStr::TrueVoigt);
        let near = Some(StderrReason::NearFold);
        // se(gamma) = 0.25, 2.5 se = 0.625; sigma far from its fold.
        for (gamma, want) in [
            (0.625, None),
            (-0.625, None),
            (below(0.625), near),
            (0.5, near),
            (5e-4, near),
            (0.0, near),
        ] {
            let r = synthetic(&[
                ("t.amplitude", 2.0, Some(0.01)),
                ("t.center", 0.0, Some(0.01)),
                ("t.sigma", 0.6, Some(0.0001)),
                ("t.gamma", gamma, Some(0.0625)),
            ]);
            let d = derived_quantities(&g, &r);
            assert_eq!(reason(&d, "t.fwhm"), want, "fwhm gamma {gamma}");
            assert_eq!(reason(&d, "t.area"), want, "area gamma {gamma}");
            assert_eq!(reason(&d, "t.height"), None);
        }
        // se(sigma) = 0.25: sigma inside 2.5 se of 0 is withheld, at 2.5 se
        // kept.
        for (sigma, want) in [(0.625, None), (below(0.625), near), (0.0, near)] {
            let r = synthetic(&[
                ("t.amplitude", 2.0, Some(0.01)),
                ("t.center", 0.0, Some(0.01)),
                ("t.sigma", sigma, Some(0.0625)),
                ("t.gamma", 0.4, Some(0.0001)),
            ]);
            let d = derived_quantities(&g, &r);
            assert_eq!(reason(&d, "t.fwhm"), want, "fwhm sigma {sigma}");
            assert_eq!(reason(&d, "t.area"), want, "area sigma {sigma}");
        }
        // gamma fixed at 0 (a Gaussian): not withheld.
        let r = synthetic(&[
            ("t.amplitude", 2.0, Some(0.01)),
            ("t.center", 0.0, Some(0.01)),
            ("t.sigma", 0.6, Some(0.0001)),
            ("t.gamma", 0.0, None),
        ]);
        let d = derived_quantities(&g, &r);
        assert_eq!(reason(&d, "t.fwhm"), None);
    }

    #[test]
    fn zero_and_invalid_fold_variances() {
        let g = one_node("a", ModelTypeStr::Gaussian);
        let case = |sigma: f64, var: f64| {
            let r = synthetic(&[
                ("a.amplitude", 2.0, Some(0.01)),
                ("a.center", 0.0, Some(0.01)),
                ("a.sigma", sigma, Some(var)),
            ]);
            derived_quantities(&g, &r)
        };
        // Exact fold: withheld whatever the variance.
        for var in [0.0, f64::NAN, -1.0, f64::INFINITY] {
            let d = case(0.0, var);
            assert_eq!(reason(&d, "a.fwhm"), Some(StderrReason::NearFold), "{var}");
        }
        // Off the fold with zero variance: reported (zero for the width).
        let d = case(0.5, 0.0);
        assert_eq!(reason(&d, "a.fwhm"), None);
        assert_eq!(d["a.fwhm"].stderr, Some(0.0));
        // Off the fold with an invalid variance.
        for var in [f64::NAN, -1.0, f64::INFINITY] {
            let d = case(0.5, var);
            assert_eq!(
                reason(&d, "a.fwhm"),
                Some(StderrReason::NonFiniteVariance),
                "{var}"
            );
            assert_eq!(reason(&d, "a.height"), None, "{var}");
        }
        // A negative variance on a parameter without a fold reaches the
        // quadratic form: a negative finite variance there is withheld too.
        let r = synthetic(&[
            ("a.amplitude", 2.0, Some(-1.0)),
            ("a.center", 0.0, Some(0.01)),
            ("a.sigma", 0.8, Some(0.0001)),
        ]);
        let d = derived_quantities(&g, &r);
        for q in ["a.height", "a.area"] {
            assert_eq!(reason(&d, q), Some(StderrReason::NonFiniteVariance), "{q}");
        }
        assert_eq!(reason(&d, "a.fwhm"), None);
    }

    #[test]
    fn a_failed_fit_keeps_values_and_withholds_every_stderr() {
        let g = one_node("a", ModelTypeStr::Gaussian);
        let ok = synthetic(&[
            ("a.amplitude", 2.0, Some(0.01)),
            ("a.center", 0.0, Some(0.01)),
            ("a.sigma", 0.8, Some(0.0001)),
        ]);
        let mut failed = ok.clone();
        failed.success = false;
        let (d_ok, d_failed) = (derived_quantities(&g, &ok), derived_quantities(&g, &failed));
        assert_eq!(d_ok.len(), 3);
        assert_eq!(
            d_ok.keys().collect::<Vec<_>>(),
            d_failed.keys().collect::<Vec<_>>()
        );
        for (k, e) in &d_failed {
            assert_eq!(e.value.to_bits(), d_ok[k].value.to_bits(), "{k}");
            assert!(d_ok[k].stderr.is_some(), "{k}");
            assert_eq!(reason(&d_failed, k), Some(StderrReason::FitFailed), "{k}");
        }
        // It wins over every other reason, e.g. no covariance.
        failed.covariance = None;
        let d = derived_quantities(&g, &failed);
        assert_eq!(reason(&d, "a.area"), Some(StderrReason::FitFailed));
        let mut ok_no_cov = ok.clone();
        ok_no_cov.covariance = None;
        let d = derived_quantities(&g, &ok_no_cov);
        assert_eq!(reason(&d, "a.area"), Some(StderrReason::NoCovariance));
    }

    #[test]
    fn reasons_follow_their_documented_order() {
        // tied over near-fold: b.amplitude tied, b.sigma free at the fold.
        let mut g = one_node("b", ModelTypeStr::Gaussian);
        g.expr_edges = vec![ExprEdge {
            target_node: "b".into(),
            target_param: "amplitude".into(),
            expression: "2.0".into(),
        }];
        let r = synthetic(&[
            ("b.amplitude", 2.0, None),
            ("b.center", 0.0, Some(0.01)),
            ("b.sigma", 0.0, Some(0.0625)),
        ]);
        let d = derived_quantities(&g, &r);
        assert_eq!(reason(&d, "b.area"), Some(StderrReason::TiedDependency));
        assert_eq!(reason(&d, "b.fwhm"), Some(StderrReason::NearFold));
        // near-fold over an invalid variance of another dependency, in
        // either parameter order.
        let ga = one_node("a", ModelTypeStr::Gaussian);
        let r = synthetic(&[
            ("a.amplitude", 2.0, Some(f64::NAN)),
            ("a.center", 0.0, Some(0.01)),
            ("a.sigma", 0.1, Some(0.0625)),
        ]);
        let d = derived_quantities(&ga, &r);
        assert_eq!(reason(&d, "a.area"), Some(StderrReason::NearFold));
        assert_eq!(
            reason(&d, "a.height"),
            Some(StderrReason::NonFiniteVariance)
        );
        let pv = one_node("p", ModelTypeStr::PseudoVoigt);
        let r = synthetic(&[
            ("p.amplitude", 2.0, Some(0.01)),
            ("p.center", 0.0, Some(0.01)),
            ("p.sigma", 0.8, Some(f64::NAN)),
            ("p.fraction", 0.01, Some(0.015625)),
        ]);
        let d = derived_quantities(&pv, &r);
        assert_eq!(reason(&d, "p.fwhm"), Some(StderrReason::NearFold));
        let r = synthetic(&[
            ("p.amplitude", 2.0, Some(0.01)),
            ("p.center", 0.0, Some(0.01)),
            ("p.sigma", 0.01, Some(0.0625)),
            ("p.fraction", 0.5, Some(f64::NAN)),
        ]);
        let d = derived_quantities(&pv, &r);
        assert_eq!(reason(&d, "p.fwhm"), Some(StderrReason::NearFold));
        // no-free-dependency over an invalid variance of an unrelated one.
        let r = synthetic(&[
            ("a.amplitude", 2.0, Some(f64::NAN)),
            ("a.center", 0.0, Some(0.01)),
            ("a.sigma", 0.8, None),
        ]);
        let d = derived_quantities(&ga, &r);
        assert_eq!(reason(&d, "a.fwhm"), Some(StderrReason::NoFreeDependency));
    }

    #[test]
    fn reason_serialises_snake_case_and_is_omitted_with_a_stderr() {
        let all = [
            (StderrReason::FitFailed, "fit_failed"),
            (StderrReason::NoCovariance, "no_covariance"),
            (StderrReason::TiedDependency, "tied_dependency"),
            (StderrReason::NearFold, "near_fold"),
            (StderrReason::NoFreeDependency, "no_free_dependency"),
            (StderrReason::NonFiniteVariance, "non_finite_variance"),
        ];
        for (r, wire) in all {
            let e = DerivedQuantitySpec {
                value: 1.0,
                stderr: None,
                stderr_reason: Some(r),
                fold: None,
                fold_distance_se: None,
            };
            let v = serde_json::to_value(&e).expect("json");
            assert_eq!(v["stderr_reason"], wire);
            let back: DerivedQuantitySpec = serde_json::from_value(v).expect("back");
            assert_eq!(back, e);
        }
        let e = DerivedQuantitySpec {
            value: 1.0,
            stderr: Some(0.5),
            stderr_reason: None,
            fold: None,
            fold_distance_se: None,
        };
        let v = serde_json::to_value(&e).expect("json");
        assert!(v.get("stderr_reason").is_none(), "{v}");
        assert!(v.get("fold").is_none(), "{v}");
        assert!(v.get("fold_distance_se").is_none(), "{v}");
        // Old JSON without the key reads as no reason.
        let old: DerivedQuantitySpec =
            serde_json::from_str(r#"{"value":1.0,"stderr":0.5}"#).expect("old");
        assert_eq!(old, e);
    }
    #[test]
    fn fold_points_serialise_snake_case() {
        for (point, wire) in [
            (FoldPoint::SigmaZero, "sigma_zero"),
            (FoldPoint::FractionZero, "fraction_zero"),
            (FoldPoint::FractionOne, "fraction_one"),
            (FoldPoint::GammaZero, "gamma_zero"),
        ] {
            let e = DerivedQuantitySpec {
                value: 1.0,
                stderr: Some(0.5),
                stderr_reason: None,
                fold: Some(point),
                fold_distance_se: Some(-1.5),
            };
            let v = serde_json::to_value(&e).expect("json");
            assert_eq!(v["fold"], wire);
            assert_eq!(v["fold_distance_se"], -1.5);
            let back: DerivedQuantitySpec = serde_json::from_value(v).expect("back");
            assert_eq!(back, e);
        }
    }

    /// `(fold, fold_distance_se)` of one entry.
    fn fold_of(d: &BTreeMap<String, DerivedQuantitySpec>, key: &str) -> Option<(FoldPoint, f64)> {
        let e = &d[key];
        assert_eq!(e.fold.is_some(), e.fold_distance_se.is_some(), "{key}");
        e.fold.zip(e.fold_distance_se)
    }

    #[test]
    fn fold_distance_is_reported_for_kept_and_withheld_stderrs() {
        let g = one_node("a", ModelTypeStr::Gaussian);
        let near = Some(StderrReason::NearFold);
        // se(sigma) = 0.25: (sigma, reason, distance in se).
        for (sigma, want, in_se) in [
            (0.625, None, 2.5),
            (-0.625, None, 2.5),
            (0.75, None, 3.0),
            (0.5, near, 2.0),
            (-0.5, near, 2.0),
            (0.0, near, 0.0),
        ] {
            let r = synthetic(&[
                ("a.amplitude", 2.0, Some(0.01)),
                ("a.center", 0.0, Some(0.01)),
                ("a.sigma", sigma, Some(0.0625)),
            ]);
            let d = derived_quantities(&g, &r);
            for q in ["a.area", "a.fwhm"] {
                assert_eq!(reason(&d, q), want, "{q} sigma {sigma}");
                assert_eq!(
                    fold_of(&d, q),
                    Some((FoldPoint::SigmaZero, in_se)),
                    "{q} sigma {sigma}"
                );
            }
            // Height has no fold.
            assert_eq!(fold_of(&d, "a.height"), None);
        }
        // Two folds: the nearer in standard errors is named, whichever
        // parameter and end it is; beyond an end the distance is negative.
        let pv = one_node("p", ModelTypeStr::PseudoVoigt);
        for (sigma, var_s, eta, want) in [
            (0.8, 0.0001, 0.875, (FoldPoint::FractionOne, 1.0)),
            (0.8, 0.0001, 0.25, (FoldPoint::FractionZero, 2.0)),
            (0.8, 0.0001, -0.25, (FoldPoint::FractionZero, -2.0)),
            (0.8, 0.0001, 1.25, (FoldPoint::FractionOne, -2.0)),
            (0.375, 0.0625, 0.5, (FoldPoint::SigmaZero, 1.5)),
            // A tie names the first fold (sigma).
            (0.5, 0.0625, 0.25, (FoldPoint::SigmaZero, 2.0)),
            // Kept: both folds beyond the margin.
            (0.8, 0.0625, 0.5, (FoldPoint::SigmaZero, 3.2)),
        ] {
            let r = synthetic(&[
                ("p.amplitude", 2.0, Some(0.01)),
                ("p.center", 0.0, Some(0.01)),
                ("p.sigma", sigma, Some(var_s)),
                ("p.fraction", eta, Some(0.015625)),
            ]);
            let d = derived_quantities(&pv, &r);
            for q in ["p.area", "p.fwhm"] {
                assert_eq!(fold_of(&d, q), Some(want), "{q} {sigma} {eta}");
                let kept = want.1 >= 2.5;
                assert_eq!(reason(&d, q).is_none(), kept, "{q} {sigma} {eta}");
            }
        }
        let tv = one_node("t", ModelTypeStr::TrueVoigt);
        for (sigma, gamma, want) in [
            (0.6, 0.5, (FoldPoint::GammaZero, 2.0)),
            (0.25, 0.5, (FoldPoint::SigmaZero, 1.0)),
            (1.0, -0.75, (FoldPoint::GammaZero, 3.0)),
        ] {
            let r = synthetic(&[
                ("t.amplitude", 2.0, Some(0.01)),
                ("t.center", 0.0, Some(0.01)),
                ("t.sigma", sigma, Some(0.0625)),
                ("t.gamma", gamma, Some(0.0625)),
            ]);
            let d = derived_quantities(&tv, &r);
            for q in ["t.area", "t.fwhm"] {
                assert_eq!(fold_of(&d, q), Some(want), "{q} {sigma} {gamma}");
            }
        }
        // A fixed fold parameter is a constant: only the free one is named.
        let r = synthetic(&[
            ("p.amplitude", 2.0, Some(0.01)),
            ("p.center", 0.0, Some(0.01)),
            ("p.sigma", 0.8, Some(0.0625)),
            ("p.fraction", 1.0, None),
        ]);
        let d = derived_quantities(&pv, &r);
        assert_eq!(fold_of(&d, "p.fwhm"), Some((FoldPoint::SigmaZero, 3.2)));
        assert_eq!(reason(&d, "p.fwhm"), None);
    }

    #[test]
    fn fold_distance_does_not_depend_on_the_reason() {
        let g = one_node("a", ModelTypeStr::Gaussian);
        let ok = synthetic(&[
            ("a.amplitude", 2.0, Some(0.01)),
            ("a.center", 0.0, Some(0.01)),
            ("a.sigma", 0.75, Some(0.0625)),
        ]);
        let mut failed = ok.clone();
        failed.success = false;
        let (d_ok, d_failed) = (derived_quantities(&g, &ok), derived_quantities(&g, &failed));
        for q in ["a.area", "a.fwhm"] {
            assert_eq!(reason(&d_failed, q), Some(StderrReason::FitFailed));
            assert_eq!(fold_of(&d_failed, q), Some((FoldPoint::SigmaZero, 3.0)));
            assert_eq!(fold_of(&d_ok, q), fold_of(&d_failed, q));
        }
        // A tied dependency withholds the area; its fold is still named.
        let mut tied = g.clone();
        tied.expr_edges = vec![ExprEdge {
            target_node: "a".into(),
            target_param: "amplitude".into(),
            expression: "2.0".into(),
        }];
        let r = synthetic(&[
            ("a.amplitude", 2.0, None),
            ("a.center", 0.0, Some(0.01)),
            ("a.sigma", 0.5, Some(0.0625)),
        ]);
        let d = derived_quantities(&tied, &r);
        assert_eq!(reason(&d, "a.area"), Some(StderrReason::TiedDependency));
        assert_eq!(fold_of(&d, "a.area"), Some((FoldPoint::SigmaZero, 2.0)));
    }

    #[test]
    fn fold_distance_is_omitted_when_it_is_not_a_finite_number() {
        let g = one_node("a", ModelTypeStr::Gaussian);
        let case = |sigma: f64, var: f64| {
            let r = synthetic(&[
                ("a.amplitude", 2.0, Some(0.01)),
                ("a.center", 0.0, Some(0.01)),
                ("a.sigma", sigma, Some(var)),
            ]);
            derived_quantities(&g, &r)
        };
        for (sigma, var) in [
            (0.5, 0.0),
            (0.0, 0.0),
            (-0.5, 0.0),
            (0.5, f64::NAN),
            (0.5, -1.0),
            (0.5, f64::INFINITY),
            // Finite variance, distance not finite in standard errors.
            (1e200, f64::from_bits(1)),
        ] {
            let d = case(sigma, var);
            for q in ["a.area", "a.fwhm", "a.height"] {
                assert_eq!(fold_of(&d, q), None, "{q} {sigma} {var}");
            }
            // The serialised result never carries a non-finite distance.
            let json = serde_json::to_string(&d).expect("json");
            assert!(
                !json.contains("\"fold\"") && !json.contains("fold_distance_se"),
                "{json}"
            );
        }
        // The overflow case keeps its stderr: the decision is on the distance.
        assert_eq!(reason(&case(1e200, f64::from_bits(1)), "a.fwhm"), None);
        // No covariance.
        let mut r = synthetic(&[
            ("a.amplitude", 2.0, Some(0.01)),
            ("a.center", 0.0, Some(0.01)),
            ("a.sigma", 0.5, Some(0.0625)),
        ]);
        r.covariance = None;
        let d = derived_quantities(&g, &r);
        assert_eq!(fold_of(&d, "a.fwhm"), None);
        // One free fold parameter with an invalid variance: nothing is named,
        // not the other fold.
        let pv = one_node("p", ModelTypeStr::PseudoVoigt);
        for (var_s, var_f) in [(f64::NAN, 0.015625), (0.0625, f64::NAN)] {
            let r = synthetic(&[
                ("p.amplitude", 2.0, Some(0.01)),
                ("p.center", 0.0, Some(0.01)),
                ("p.sigma", 0.8, Some(var_s)),
                ("p.fraction", 0.5, Some(var_f)),
            ]);
            let d = derived_quantities(&pv, &r);
            assert_eq!(fold_of(&d, "p.fwhm"), None, "{var_s} {var_f}");
        }
    }

    #[test]
    fn a_result_records_the_margin_it_was_withheld_with() {
        let g = one_node("a", ModelTypeStr::Gaussian);
        let r = fit(&g, vec![data(|x| gauss(x, 1.2, 0.3, 0.9))], &opts("lm")).expect("fit");
        assert!(!r.derived.is_empty());
        assert_eq!(
            r.derived_fold_margin_se.map(f64::to_bits),
            Some(2.5_f64.to_bits())
        );
        let v = serde_json::to_value(&r).expect("json");
        assert_eq!(v["derived_fold_margin_se"], 2.5);
        // A graph without a peak node has no derived quantities and no margin.
        let bg = graph(
            vec![node("bg", ModelTypeStr::Constant, &[("c", free(0.5))])],
            vec![],
        );
        let r = fit(&bg, vec![data(|_| 0.7)], &opts("lm")).expect("fit");
        assert!(r.derived.is_empty());
        assert_eq!(r.derived_fold_margin_se, None);
        let v = serde_json::to_value(&r).expect("json");
        assert!(v.get("derived_fold_margin_se").is_none(), "{v}");
    }
}
