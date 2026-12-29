//! The verdict on an end point at which the model does not react to any free parameter.
//!
//! Where every column of the Jacobian is zero the gradient is zero too, so every solver
//! stops there on its first-order test, or because no step lowers the cost: a peak that starts far outside the data, or an
//! exponential that has decayed before the first point. Nothing was fitted, and the
//! stationarity measure of the success gate cannot see it, since there is no direction in
//! which the cost could fall. [`refuse`] turns such a stop into `not_converged`.
//!
//! A column counts as zero when it cannot be seen beside the residuals: changing the
//! parameter by its own size, the larger of its start and end value, moves the residual
//! vector by no more than its rounding error `ε·‖r‖`. Far out in the tail of a peak the
//! columns are of order 1e-60 and not exactly zero, and the fit is as blind there. For a
//! parameter off its bounds the rule compares two residual norms, so the units of the data
//! and of the parameter do not matter.
//!
//! The value of a parameter held at a bound was chosen by the request and can be
//! tiny (a background with `min = 1e-15`), so it says nothing about how far the parameter would
//! have to go to be seen. Its size is therefore at least [`data_scale`], the largest number
//! in the data. A constant or a height, whose column is of order one, is then
//! never blind, whatever its bound, while a column of the far tail still is. This scale is
//! generous on purpose: where it is off, the solver's own verdict stands.
//!
//! All free parameters have to be blind, those on a bound included:
//! - at a true minimum with a misfit at least one column carries the model, whatever the
//!   start was, also when an amplitude ends at 0 (its own column does not vanish);
//! - with zero residual nothing is left to fit, and the point stays a success;
//! - a second peak without effect beside one that was fitted stays a success with a
//!   `parameter_unidentified` warning.
//!
//! The rule does not see a start just inside its limit: where the columns are a little larger than the
//! rounding error, a solver can still stop at the start values and call it a success, with
//! a negative r². A wider limit would refuse real fits of an amplitude close to 0.

use std::collections::HashMap;

use spectrafit_types::{
    poisson_level, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, NoiseModelKind,
    NoiseSpec, ParameterResultSpec, ResultWarningKind, TerminationKind,
};

use crate::dispatch::concatenated_x;
use crate::free_parameters::free_parameters;
use crate::lm_problem::compile_scoped;
use crate::postfit::withhold_errors;

/// Report `result` as not converged when its solver stopped by itself in a
/// region where the model reacts to no free parameter (module docs).
///
/// The termination becomes `not_converged`, a success is taken back and its message starts
/// with `flat_region`; the message of a fit that another check already refused stays. The
/// standard errors and the covariance are withheld: there is no minimum they could describe.
///
/// `graph` and `datasets` are the request, masks included. Called once, on the final result.
pub(crate) fn refuse(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    options: &FitOptionsSpec,
    result: &mut FitResultSpec,
) {
    let flat = || is_flat(graph, datasets, options, result).unwrap_or(false);
    if !may_be_flat(result) || !flat() {
        return;
    }
    result.termination = Some(TerminationKind::NotConverged);
    if result.success {
        result.success = false;
        result.message = format!(
            "flat_region (the model does not react to any free parameter here, so the solver \
             had no direction to go; start closer to the data); {}",
            result.message
        );
    }
    withhold_errors(result);
}

/// Whether the Jacobian has to be looked at. A blind parameter off its bounds has no usable
/// standard error, which the result already warns about, so a healthy fit pays nothing.
fn may_be_flat(result: &FitResultSpec) -> bool {
    let stopped = matches!(
        result.termination,
        Some(
            TerminationKind::ConvergedGtol
                | TerminationKind::ConvergedFtol
                | TerminationKind::ConvergedXtol
                | TerminationKind::ConvergedAtFloor
                | TerminationKind::NoImprovement
        )
    );
    let exact = result
        .stationarity
        .as_ref()
        .is_some_and(|s| s.zero_residual);
    let warned = result.warnings.iter().any(|w| {
        matches!(
            w.kind,
            ResultWarningKind::ParameterUnidentified | ResultWarningKind::CovarianceIllConditioned
        )
    });
    let all_held = result.covariance_param_order.iter().all(|k| {
        result
            .parameters
            .get(k)
            .is_some_and(ParameterResultSpec::is_held)
    });
    stopped && !exact && (warned || all_held)
}

/// Whether no free parameter moves the residuals of the points used, `None` without a free
/// parameter or when the Jacobian cannot be evaluated.
fn is_flat(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    options: &FitOptionsSpec,
    result: &FitResultSpec,
) -> Option<bool> {
    let cg = compile_scoped(graph, datasets).ok()?;
    if cg.free_keys.is_empty() {
        return None;
    }
    let values: HashMap<String, f64> = result
        .parameters
        .iter()
        .map(|(k, p)| (k.clone(), p.value))
        .collect();
    let x = concatenated_x(datasets);
    let weights = row_weights(datasets, result);
    if result.residuals.len() != weights.len() {
        return None;
    }
    let norm = |entry: &dyn Fn(usize) -> f64| {
        faer::Col::from_fn(weights.len(), |i| {
            if weights[i] > 0.0 {
                entry(i) * weights[i]
            } else {
                0.0
            }
        })
        .norm_l2()
    };
    let columns: Vec<f64> = match crate::jacobian_storage::plan(options, &cg).ok()? {
        None => {
            let jacobian = spectrafit_graph::jacobian_compiled(&cg, &values, &x).ok()?;
            if jacobian.nrows() != weights.len() {
                return None;
            }
            let columns = 0..cg.free_keys.len();
            columns.map(|c| norm(&|i| jacobian[(i, c)])).collect()
        }
        Some(plan) => {
            let nodes = (0..cg.nodes.len()).map(|i| cg.node_params(i, &values));
            let nodes: Vec<Vec<f64>> = nodes.collect::<Result<_, _>>().ok()?;
            plan.column_norms(&cg, &nodes, &x, &weights).ok()?
        }
    };
    let rounding = f64::EPSILON * norm(&|i| result.residuals[i]);
    let held_scale = data_scale(datasets, result, &weights);
    let mut flat = rounding > 0.0;
    for (c, parameter) in free_parameters(&cg, graph).ok()?.iter().enumerate() {
        let (key, start) = (parameter.key, parameter.spec.value);
        let held = result.parameters.get(key)?.is_held();
        let least = if held { held_scale } else { 0.0 };
        let size = values.get(key)?.abs().max(start.abs()).max(least);
        let column = columns[c];
        // A parameter that starts and ends at 0 has no size of its own.
        flat &= column == 0.0 || (size > 0.0 && column * size <= rounding);
    }
    Some(flat)
}

/// The size a parameter held at a bound has at least: the largest `|y|`, `|x|` and unweighted
/// residual of the points used (a height or an offset, a position), or `1/|x|` of the largest
/// `|x|` (a rate) if that is more.
///
/// The residual makes the promise of the module docs hold for data that are zero too: with
/// `w` the weights and `r` the unweighted residuals, a column of ones has the norm
/// `‖w‖`, and `‖w‖ · max|r| ≥ ‖w r‖`, far above the rounding error of `‖w r‖`.
fn data_scale(datasets: &[MeasurementSpec], result: &FitResultSpec, weights: &[f64]) -> f64 {
    let points = datasets.iter().flat_map(|ds| {
        (0..ds.y.len()).map(move |i| {
            let x = ds.x.iter().filter_map(|axis| axis.get(i));
            (ds.y[i], x.fold(0.0_f64, |m, v| m.max(v.abs())))
        })
    });
    let (mut y_max, mut x_max) = (0.0_f64, 0.0_f64);
    for (((y, x), residual), &w) in points.zip(&result.residuals).zip(weights) {
        if w > 0.0 {
            y_max = y_max.max(y.abs()).max((residual / w).abs());
            x_max = x_max.max(x);
        }
    }
    let rate = if x_max > 0.0 { 1.0 / x_max } else { 0.0 };
    y_max.max(x_max).max(rate)
}

/// What the row of each point is multiplied with: `1/σ`, with the root of the curve for σ in a Poisson fit and that
/// of the variance in one with correlated noise, the estimated scale of its dataset if the fit has one, and 1 without
/// either; 0 for a masked point.
pub(crate) fn row_weights(datasets: &[MeasurementSpec], result: &FitResultSpec) -> Vec<f64> {
    row_weights_at(datasets, result, &result.best_fit)
}

/// [`row_weights`] with the fitted curve at the points of `datasets`, for datasets without the masked points.
pub(crate) fn row_weights_at(
    datasets: &[MeasurementSpec],
    result: &FitResultSpec,
    curve: &[f64],
) -> Vec<f64> {
    let slices = result.dataset_slices.as_deref().unwrap_or_default();
    let poisson = result.noise_model == Some(NoiseModelKind::Poisson);
    let mut weights = Vec::new();
    for (d, ds) in datasets.iter().enumerate() {
        let scale = slices.get(d).and_then(|s| s.noise_scale).unwrap_or(1.0);
        let before = weights.len();
        weights.extend((0..ds.y.len()).map(|i| {
            let scale = match curve.get(before + i) {
                Some(&count) if poisson => poisson_level(count),
                _ => scale,
            };
            let masked = ds.mask.as_ref().is_some_and(|m| m.get(i) == Some(&true));
            let sigma = ds.sigma.as_ref().and_then(|s| s.get(i)).copied();
            let sigma = sigma.or_else(|| {
                let NoiseSpec::Banded { diagonals, .. } = ds.noise.as_ref()?;
                diagonals.first()?.get(i).map(|variance| variance.sqrt())
            });
            if masked {
                0.0
            } else {
                1.0 / sigma.filter(|s| *s > 0.0).unwrap_or(scale)
            }
        }));
    }
    weights
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A point with correlated noise counts by its own variance, and a masked one not at all.
    #[test]
    fn a_covariance_weights_by_its_variances() {
        let data = MeasurementSpec {
            schema_version: None,
            x: vec![vec![0.0, 1.0, 2.0]],
            y: vec![0.0; 3],
            sigma: None,
            label: None,
            mask: Some(vec![false, true, false]),
            nonfinite: None,
            noise: Some(NoiseSpec::Banded {
                bandwidth: 1,
                diagonals: vec![vec![4.0, 1.0, 0.25], vec![0.1, 0.1]],
            }),
        };
        let graph: FitGraphSpec = serde_json::from_value(serde_json::json!({
            "schema_version": "0.1",
            "nodes": [{"id": "c", "model_type": "constant", "parameters": {
                "c": {"value": 1.0, "min": null, "max": null, "vary": true}
            }}],
            "expr_edges": []
        }))
        .expect("a graph");
        let options = spectrafit_types::FitOptionsSpec::default();
        let result = crate::fit(&graph, vec![data.clone()], &options).expect("fits");
        assert_eq!(row_weights(&[data], &result), [0.5, 0.0, 2.0]);
    }
}
