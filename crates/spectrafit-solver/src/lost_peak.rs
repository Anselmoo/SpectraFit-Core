//! The verdict on a fit that explains nothing and holds a peak that is flat at every sample.
//!
//! A peak can be lost with a height that looks right: its width runs to zero between two samples, or
//! its position leaves the data. Its curve is then zero wherever there are data, and the Jacobian
//! columns of its position and width are zero with it. The end point is stationary for all of them
//! and says nothing about a peak elsewhere, just as for a height that fell to 0, which
//! [`apply_postfit_guards`](crate::postfit::apply_postfit_guards) refuses.
//!
//! The rule reads the curve of the node, after the operators, at the samples used. It asks for
//! an R² of at most [`GN_STATIONARY_TOL`]: with other nodes that explain a part of the data the
//! fit stays a success with a `parameter_unidentified` warning. Where the model is linear in
//! everything that moves, a stationary point is the best fit, and the rule does not apply.
//!
//! [`refuse`] runs on the final result. The resolution check has had its restart by then,
//! which can still find the peak, and `irls` has passed on its end points as before.

use spectrafit_types::{FitGraphSpec, FitResultSpec, MeasurementSpec};

use crate::flat_region::row_weights;
use crate::free_parameters::free_parameters;
use crate::lm_problem::compile_scoped;
use crate::postfit::{guard_r_squared, COLLAPSED_REL, GN_STATIONARY_TOL};

/// Take the success back from a `result` that explains nothing and lost a peak (module docs). The
/// message becomes `degenerate_fit (…)`.
///
/// `graph` and `datasets` are the request, masks included.
pub(crate) fn refuse(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    result: &mut FitResultSpec,
) {
    if result.success && is_lost(graph, datasets, result) {
        let r_squared = result.r_squared;
        let sign = if r_squared < 0.0 { " < 0" } else { "" };
        result.success = false;
        result.message =
            format!("degenerate_fit (r2={r_squared:.3e}{sign}, peak adds nothing at the samples)");
    }
}

/// Whether `result` explains nothing and one of its peaks with a free parameter adds less than
/// [`COLLAPSED_REL`] of the largest `|y|` at every sample used, while its height, free or not, is
/// above that. A node with a small height is not judged here: the guard on heights does that for a
/// free one, and a held one may only be there for others to be tied to.
pub(crate) fn is_lost(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    result: &FitResultSpec,
) -> bool {
    // The common case first: a fit that explains something costs nothing here.
    if result.r_squared > GN_STATIONARY_TOL {
        return false;
    }
    let weights = row_weights(datasets, result);
    let used = |values: &[f64]| -> Vec<f64> {
        let kept = values.iter().zip(&weights).filter(|(_, &w)| w > 0.0);
        kept.map(|(&v, _)| v).collect()
    };
    let y_all = crate::dispatch::concatenated_y(datasets);
    let y = used(&y_all);
    if guard_r_squared(result.rss, result.r_squared, &y) > GN_STATIONARY_TOL {
        return false;
    }
    let Ok(cg) = compile_scoped(graph, datasets) else {
        return false;
    };
    let Ok(free) = free_parameters(&cg, graph) else {
        return false;
    };
    let estimated = result
        .noise_model
        .is_some_and(|kind| kind.has_estimated_scales());
    let y_max = y.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    let small = |v: f64| v.abs() < COLLAPSED_REL * y_max;
    let height = |node: &str| {
        let value = |name| result.parameters.get(&format!("{node}.{name}"));
        value("amplitude")
            .or_else(|| value("height"))
            .map(|p| p.value)
    };
    let mut moving = free.iter().filter(|p| !p.convex || estimated);
    moving.any(|p| {
        graph.nodes.get(p.node).is_some_and(|node| {
            height(&node.id).is_some_and(|h| h.is_finite() && !small(h))
                && result
                    .components
                    .get(&node.id)
                    .is_some_and(|curve| used(curve).iter().all(|&v| small(v)))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use spectrafit_types::{ModelNodeSpec, ModelTypeStr, ParameterSpec};

    fn peak(free: &[&str]) -> FitGraphSpec {
        let spec = |(name, value): (&str, f64)| {
            let parameter = ParameterSpec {
                value,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: free.contains(&name),
                expr: None,
                scale: None,
            };
            (name.to_string(), parameter)
        };
        let node = ModelNodeSpec {
            shared: Default::default(),
            id: "g".into(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: [("amplitude", 3.0), ("center", 1.0), ("sigma", 0.5)]
                .map(spec)
                .into(),
            table: None,
        };
        FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![node],
            expr_edges: vec![],
        }
    }

    /// The verdict on a real result whose height, R² and curve are set by hand. The largest `|y|`
    /// used is 5; the masked last point is far above it, in the data and in the curve.
    fn lost(free: &[&str], height: f64, curve: f64, r_squared: f64) -> bool {
        let graph = peak(free);
        let data = MeasurementSpec {
            x: vec![vec![-1.0, 0.0, 1.0, 2.0, 3.0, 4.0]],
            y: vec![1.0, 2.0, 5.0, 2.0, 1.0, 900.0],
            sigma: None,
            mask: Some(vec![false, false, false, false, false, true]),
            nonfinite: Default::default(),
            noise: None,
            label: None,
            schema_version: None,
        };
        let datasets = [data];
        let mut result = crate::fit(&graph, datasets.to_vec(), &Default::default()).unwrap();
        result.parameters.get_mut("g.amplitude").unwrap().value = height;
        let curve = vec![0.0, 0.0, -curve, 0.0, 0.0, 900.0];
        result.components.insert("g".into(), curve);
        result.r_squared = r_squared;
        result.success = true;
        refuse(&graph, &datasets, &mut result);
        assert_eq!(result.success, !result.message.contains("adds nothing"));
        !result.success
    }

    #[test]
    fn a_flat_curve_that_explains_nothing_is_a_lost_peak() {
        let all = ["amplitude", "center", "sigma"];
        let shape = ["center", "sigma"];
        for free in [&all[..], &shape] {
            for r_squared in [-0.5, -2.3e-16, 0.0, GN_STATIONARY_TOL] {
                assert!(lost(free, 3.0, 0.049, r_squared), "{r_squared:e}");
                assert!(!lost(free, 3.0, 0.051, r_squared), "{r_squared:e}");
            }
            assert!(!lost(free, 3.0, 0.0, 1.1 * GN_STATIONARY_TOL));
            assert!(
                !lost(free, 0.049, 0.0, 0.0),
                "a small height is no matter of this rule"
            );
        }
        assert!(!lost(&["amplitude"], 3.0, 0.0, -0.5), "convex");
    }
}
