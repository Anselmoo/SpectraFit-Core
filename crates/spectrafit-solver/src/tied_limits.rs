//! The `min` and `max` of a tied parameter: one rule for every solver.
//!
//! The box a solver searches is that of the free parameters. A tied parameter follows them and may
//! leave its own limits, and then the answer is not one the request allows. [`refuse`] looks at the final
//! result only:
//!
//! - At the start a violation says nothing. The start is where the search begins, and a fit that begins outside
//!   can end inside.
//! - On the way it says nothing either. The solver does not see the limits, so a fit that passes through values
//!   outside them is the same fit, bit for bit, as one without them.
//! - At the end it decides. An end point inside the limits is a minimum of the request too, since the limits can
//!   only take points away. One outside is not an answer, and where the minimum within the limits lies is
//!   not known.
//!
//! A tie to held parameters has its value from the start on, and the same check finds it.
//!
//! A successful fit outside a limit becomes an error. A fit that failed for another reason has not
//! arrived anywhere, so its result stays, and its message names the limit.

use std::collections::{HashMap, HashSet};

use spectrafit_graph::CompiledGraph;
use spectrafit_types::{FitGraphSpec, FitResultSpec};

use crate::error::SolverError;

/// The part of the size of its terms by which a tied value may lie beyond a limit: its rounding. A term is a
/// parameter the tie refers to, free or held, times the derivative of the tie with respect to it.
const ROUNDING: f64 = 1e-13;

/// A tied parameter beyond one of its limits.
struct Outside {
    node: String,
    param: String,
    value: f64,
    /// `"min of 1e0"` or `"max of 1e0"`.
    limit: String,
}

/// Refuse a successful `result` with a tied parameter outside its `min` or `max`, and add
/// `; tied_outside_limits (…)` to the message of one that failed already.
///
/// `graph` is the request without shared parameters. A graph without ties costs nothing.
///
/// # Errors
/// [`SolverError::TiedOutsideLimits`] for the first such parameter in the order in which the ties are evaluated.
pub(crate) fn refuse(graph: &FitGraphSpec, result: &mut FitResultSpec) -> Result<(), SolverError> {
    if graph.expr_edges.is_empty() && !graph.has_parameter_expr() {
        return Ok(());
    }
    let Some(found) = first_outside(graph, result) else {
        return Ok(());
    };
    let Outside {
        node,
        param,
        value,
        limit,
    } = found;
    if result.success {
        return Err(SolverError::TiedOutsideLimits {
            node,
            param,
            value,
            limit,
        });
    }
    let note = format!("; tied_outside_limits ({node}.{param}={value:e} is outside its {limit})");
    result.message.push_str(&note);
    Ok(())
}

/// The first tied parameter of `result` beyond a limit `graph` states for it by more than its rounding.
fn first_outside(graph: &FitGraphSpec, result: &FitResultSpec) -> Option<Outside> {
    let cg = CompiledGraph::compile(graph).ok()?;
    let values: HashMap<String, f64> = result
        .parameters
        .iter()
        .map(|(key, p)| (key.clone(), p.value))
        .collect();
    let tied: HashSet<&String> = cg.tied_plan.order.iter().map(|tie| &tie.target).collect();
    let sources = values.keys().filter(|key| !tied.contains(key));
    let gradients = cg
        .tied_plan
        .gradients(&values, &sources.cloned().collect::<Vec<_>>());
    // The slots stand in the order of the plan.
    let ties = cg.tied_plan.order.iter().zip(&cg.tied_slots);
    let mut outside = ties.filter_map(|(tie, &(node, param))| {
        let value = *values.get(&tie.target)?;
        let name = &cg.nodes[node].param_names[param];
        let spec = graph.parameter_set(node)?.1.get(name)?;
        let gradient = gradients.get(&tie.target).into_iter().flatten();
        let terms = gradient.map(|(source, d)| (d * values[source]).abs());
        let size = terms.filter(|t| t.is_finite()).sum::<f64>() + value.abs();
        let slack = ROUNDING * size;
        let limit = if value < spec.min - slack {
            format!("min of {:e}", spec.min)
        } else if value > spec.max + slack {
            format!("max of {:e}", spec.max)
        } else {
            return None;
        };
        Some(Outside {
            node: cg.nodes[node].id.clone(),
            param: name.clone(),
            value,
            limit,
        })
    });
    outside.next()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// The result of some fit, whose parameters and warnings the tests replace.
    fn any_result() -> FitResultSpec {
        let graph = serde_json::from_value(json!({
            "schema_version": "0.1",
            "nodes": [{"id": "k", "model_type": "constant", "parameters": {
                "c": {"value": 1.0, "vary": true, "min": null, "max": null}}}],
            "expr_edges": []
        }))
        .expect("graph");
        let data = serde_json::from_value(json!({"x": [[0.0, 1.0, 2.0]], "y": [1.0, 2.0, 1.0]}));
        let options = spectrafit_types::FitOptionsSpec::default();
        crate::fit(&graph, vec![data.expect("data")], &options).expect("fits")
    }

    /// `1000 · 2.0008 - 2000` is 0.8 with the rounding of terms of the size 2000, so the slack is
    /// `1e-13 · (2000.8 + 0.8)`, a little above 2e-10. Tested right below and above it, at both limits, for a source
    /// that is free and one that is held.
    #[test]
    fn the_slack_is_a_part_of_the_size_of_the_terms() {
        let outside = |vary: bool, min: f64, max: f64| {
            let graph = serde_json::from_value(json!({
                "schema_version": "0.1",
                "nodes": [
                    {"id": "a", "model_type": "constant", "parameters": {
                        "c": {"value": 2.0008, "vary": vary, "min": null, "max": null}}},
                    {"id": "b", "model_type": "constant", "parameters": {
                        "c": {"value": 0.8, "vary": false, "min": min, "max": max,
                              "expr": "1000 * a.c - 2000"}}}
                ],
                "expr_edges": []
            }))
            .expect("graph");
            let mut result = any_result();
            for (key, value) in [("a.c", 2.0008), ("b.c", 0.8)] {
                let parameter = json!({"name": key, "value": value, "vary": true});
                let parameter = serde_json::from_value(parameter).expect("a parameter");
                result.parameters.insert(key.into(), parameter);
            }
            first_outside(&graph, &result).map(|found| found.limit)
        };
        for vary in [true, false] {
            let breaks = |min, max, limit| {
                let found = outside(vary, min, max);
                found.is_some_and(|found| found.starts_with(limit))
            };
            assert_eq!(outside(vary, 0.0, 0.8 - 1.95e-10), None);
            assert!(breaks(0.0, 0.8 - 2.05e-10, "max of"));
            assert_eq!(outside(vary, 0.8 + 1.95e-10, 1.0), None);
            assert!(breaks(0.8 + 2.05e-10, 1.0, "min of"));
        }
    }
}
