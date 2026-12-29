//! Standard errors of tied parameters.
//!
//! A tied parameter `t = f(p)` is not a column of the Jacobian, so the
//! covariance has no entry for it. Its standard error is the delta method
//! through the tie: with `g = ∂t/∂p` over the free parameters (in
//! `covariance_param_order`) and `C` the returned covariance,
//! `stderr² = gᵀ C g`, cross terms included. `g` is exact: the tie grammar is
//! numbers, `node.param` references, `+ - * /`, negation, `sqrt` and powers with a
//! constant exponent, so
//! [`TiedPlan::gradients`] differentiates it symbolically, through chains of
//! ties. The solver's Jacobian uses the same gradients.
//!
//! When `g` has exactly one non-zero entry `c` (for example `b.sigma =
//! a.sigma` or `b.amplitude = 0.6 * a.amplitude`), the standard error is
//! `|c| · stderr(source)`, so an identity tie reports its source's standard
//! error bit for bit.
//!
//! `stderr` is `None` only with a reason in `stderr_reason` (and then
//! `stderr_method` is `None` too), the first that applies in this order:
//!
//! - `tied_non_finite_variance`: the tie cannot be evaluated at the fitted
//!   values (also when it chains through a tie that cannot);
//! - `tied_no_free_dependency`: the tie depends on no free parameter, or its
//!   gradient over every free one is exactly zero (the rule of a fixed
//!   parameter: a constant has no uncertainty);
//! - `tied_source_without_stderr`: the result has no covariance, or a free
//!   parameter it depends on is on a bound (no standard error of its own) or
//!   has no standard error;
//! - `tied_non_finite_variance`: a needed covariance entry, the variance or
//!   its root is not finite, or the variance is negative.
//!
//! A tied parameter with a standard error has no `stderr_reason`. Computed
//! once per public `fit`, from the final result alone, like the derived
//! quantities.

use std::collections::{BTreeMap, HashMap};

use spectrafit_graph::TiedPlan;
use spectrafit_types::{FitGraphSpec, FitResultSpec, ParameterStderrReason, StderrMethod};

/// The `(target, expression)` pairs of both tie surfaces: `expr_edges` and
/// `ParameterSpec::expr`.
fn tie_sources(graph: &FitGraphSpec) -> Vec<(String, String)> {
    let edges = graph.expr_edges.iter().map(|e| {
        (
            format!("{}.{}", e.target_node, e.target_param),
            e.expression.clone(),
        )
    });
    let params = graph.parameter_sets().flat_map(|(id, parameters)| {
        parameters.iter().filter_map(move |(pname, spec)| {
            spec.expr
                .as_ref()
                .map(|src| (format!("{id}.{pname}"), src.clone()))
        })
    });
    edges.chain(params).collect()
}

/// `sqrt(gᵀ C g)` over the sparse gradient, or `None` when an entry, the
/// variance or the root is not finite or the variance is negative.
pub(crate) fn quadratic_form_stderr(
    g: &BTreeMap<String, f64>,
    covariance: &[Vec<f64>],
    order: &[String],
) -> Option<f64> {
    let idx: Vec<(usize, f64)> = g
        .iter()
        .map(|(k, &x)| order.iter().position(|o| o == k).map(|i| (i, x)))
        .collect::<Option<_>>()?;
    quadratic_form(&idx, covariance)
        .map(f64::sqrt)
        .filter(|s| s.is_finite())
}

/// `gᵀ C g` for the entries `(position, value)` of `g`, or `None` when an entry of `C` or the sum is not finite or the sum is
/// negative.
pub(crate) fn quadratic_form(g: &[(usize, f64)], covariance: &[Vec<f64>]) -> Option<f64> {
    let mut var = 0.0;
    for &(i, gi) in g {
        for &(j, gj) in g {
            let c = *covariance.get(i)?.get(j)?;
            if !c.is_finite() {
                return None;
            }
            var += gi * c * gj;
        }
    }
    (var.is_finite() && var >= 0.0).then_some(var)
}

/// The standard error of one tied target from its sparse gradient `g`, or
/// the reason it has none, in the order of the module documentation.
fn classify(
    g: Option<&BTreeMap<String, f64>>,
    result: &FitResultSpec,
) -> Result<f64, ParameterStderrReason> {
    let g = g.ok_or(ParameterStderrReason::TiedNonFiniteVariance)?;
    if g.is_empty() {
        return Err(ParameterStderrReason::TiedNoFreeDependency);
    }
    let covariance = result
        .covariance
        .as_deref()
        .ok_or(ParameterStderrReason::TiedSourceWithoutStderr)?;
    let usable = g.keys().all(|k| {
        result
            .parameters
            .get(k)
            .is_some_and(|p| p.at_bound.is_none() && p.stderr.is_some())
    });
    if !usable {
        return Err(ParameterStderrReason::TiedSourceWithoutStderr);
    }
    let stderr = if let [(source, c)] = g.iter().collect::<Vec<_>>()[..] {
        result.parameters[source].stderr.map(|s| c.abs() * s)
    } else {
        quadratic_form_stderr(g, covariance, &result.covariance_param_order)
    };
    if stderr.is_some_and(|s| crate::relations::is_fixed(g, s, result)) {
        return Err(ParameterStderrReason::RelationActive);
    }
    stderr
        .filter(|s| s.is_finite())
        .ok_or(ParameterStderrReason::TiedNonFiniteVariance)
}

/// The standard error or the reason for none of every tie target, keyed by
/// target. Every target of `sources` is present; a plan that cannot be built
/// leaves every tie unevaluable.
fn tied_outcomes(
    sources: &[(String, String)],
    result: &FitResultSpec,
) -> BTreeMap<String, Result<f64, ParameterStderrReason>> {
    let targets: Vec<&str> = sources.iter().map(|(t, _)| t.as_str()).collect();
    let grads = TiedPlan::build(sources.iter().map(|(t, e)| (t.as_str(), e.as_str())))
        .map(|plan| {
            let values: HashMap<String, f64> = result
                .parameters
                .iter()
                .map(|(k, p)| (k.clone(), p.value))
                .collect();
            plan.gradients(&values, &result.covariance_param_order)
        })
        .unwrap_or_default();
    targets
        .iter()
        .map(|&t| (t.to_owned(), classify(grads.get(t), result)))
        .collect()
}

/// Set `stderr`, `stderr_method` and `stderr_reason` of every tied parameter
/// of `result`: a standard error with `delta_method_analytic` and no reason,
/// or no standard error and the reason (see the module documentation).
pub(crate) fn attach_tied_stderr(graph: &FitGraphSpec, result: &mut FitResultSpec) {
    let sources = tie_sources(graph);
    if sources.is_empty() {
        return;
    }
    for (target, outcome) in tied_outcomes(&sources, result) {
        if let Some(p) = result.parameters.get_mut(&target) {
            p.stderr = outcome.ok();
            p.stderr_method = outcome.ok().map(|_| StderrMethod::DeltaMethodAnalytic);
            p.stderr_reason = outcome.err();
        }
    }
}

#[cfg(test)]
mod tests {
    //! The `tied_non_finite_variance` branches, which a successful `fit` does
    //! not reach: the final result of a real fit is altered, then the tied
    //! standard errors are attached again.

    use super::*;
    use spectrafit_types::{
        ExprEdge, FitOptionsSpec, MeasurementSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
    };

    fn gaussian(id: &str, values: [f64; 3]) -> ModelNodeSpec {
        let free = |value| ParameterSpec {
            value,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary: true,
            expr: None,
            scale: None,
        };
        ModelNodeSpec {
            shared: Default::default(),
            id: id.into(),
            model_type: ModelTypeStr::Gaussian,
            parameters: ["amplitude", "center", "sigma"]
                .into_iter()
                .zip(values)
                .map(|(k, v)| (k.to_string(), free(v)))
                .collect(),
            dataset_index: None,
            table: None,
        }
    }

    fn edge(node: &str, param: &str, expression: &str) -> ExprEdge {
        ExprEdge {
            target_node: node.into(),
            target_param: param.into(),
            expression: expression.into(),
        }
    }

    /// Two overlapping peaks `a`, `b` and a third `c` with the ties `edges`,
    /// fitted with `lm` to data with a small deterministic ripple.
    fn fitted(edges: Vec<ExprEdge>) -> (FitGraphSpec, FitResultSpec) {
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![
                gaussian("a", [2.0, -0.5, 0.8]),
                gaussian("b", [2.0, 0.5, 0.8]),
                gaussian("c", [1.0, 4.0, 0.5]),
            ],
            expr_edges: edges,
        };
        let x: Vec<f64> = (0..200).map(|i| -6.0 + 0.06 * f64::from(i)).collect();
        let g = |x: f64, a: f64, c: f64, s: f64| a * (-0.5 * ((x - c) / s).powi(2)).exp();
        let y = x
            .iter()
            .map(|&x| {
                g(x, 2.0, -0.4, 0.8)
                    + g(x, 2.0, 0.4, 0.8)
                    + g(x, 4.0, 4.0, 0.5)
                    + 0.01 * (7.3 * x).sin()
            })
            .collect();
        let data = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma: None,
            label: None,
            mask: None,
            nonfinite: Default::default(),
            noise: None,
        };
        let options = FitOptionsSpec {
            solver: "lm".into(),
            ..Default::default()
        };
        let result = crate::fit(&graph, vec![data], &options).expect("fit");
        assert!(result.success, "{:?}", result.message);
        (graph, result)
    }

    fn assert_non_finite(r: &FitResultSpec, key: &str) {
        let p = &r.parameters[key];
        assert_eq!(p.stderr, None, "{key}");
        assert_eq!(p.stderr_method, None, "{key}");
        assert_eq!(
            p.stderr_reason,
            Some(ParameterStderrReason::TiedNonFiniteVariance),
            "{key}"
        );
    }

    /// A tie that divides by a source that is zero at the fit cannot be
    /// evaluated, and neither can a tie chained through it.
    #[test]
    fn unevaluable_tie_reports_non_finite_variance() {
        let (graph, mut r) = fitted(vec![
            edge("c", "amplitude", "-1.6 / a.center"),
            edge("c", "sigma", "0.125 * c.amplitude"),
        ]);
        assert!(r.parameters["c.sigma"].stderr.is_some());
        r.parameters.get_mut("a.center").expect("a.center").value = 0.0;
        attach_tied_stderr(&graph, &mut r);
        assert_non_finite(&r, "c.amplitude");
        assert_non_finite(&r, "c.sigma");
    }

    /// A non-finite cross entry of the covariance makes the quadratic form of
    /// a two-source tie non-finite; with it restored the tie has a stderr.
    #[test]
    fn non_finite_covariance_entry_reports_non_finite_variance() {
        let (graph, mut r) = fitted(vec![edge("c", "amplitude", "a.amplitude + b.amplitude")]);
        assert!(r.parameters["c.amplitude"].stderr.is_some());
        assert_eq!(r.parameters["c.amplitude"].stderr_reason, None);
        let order = &r.covariance_param_order;
        let i = order.iter().position(|k| k == "a.amplitude").expect("a");
        let j = order.iter().position(|k| k == "b.amplitude").expect("b");
        let cov = r.covariance.as_mut().expect("covariance");
        cov[i][j] = f64::NAN;
        cov[j][i] = f64::NAN;
        attach_tied_stderr(&graph, &mut r);
        assert_non_finite(&r, "c.amplitude");
    }

    /// Ties that cannot be ordered (a cycle) leave every target unevaluable.
    #[test]
    fn unbuildable_plan_reports_non_finite_variance_for_every_target() {
        let (_, mut r) = fitted(vec![]);
        let sources = [
            ("a.sigma".to_string(), "b.sigma".to_string()),
            ("b.sigma".to_string(), "a.sigma".to_string()),
        ];
        let outcomes = tied_outcomes(&sources, &r);
        assert_eq!(outcomes.len(), 2);
        for outcome in outcomes.values() {
            assert_eq!(*outcome, Err(ParameterStderrReason::TiedNonFiniteVariance));
        }
        r.covariance = None;
        assert!(tied_outcomes(&sources, &r)
            .values()
            .all(|o| *o == Err(ParameterStderrReason::TiedNonFiniteVariance)));
    }
}
