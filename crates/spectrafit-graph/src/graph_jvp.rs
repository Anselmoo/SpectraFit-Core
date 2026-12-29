//! Test kit: a Jacobian-vector-product check of a whole graph.
//!
//! [`check_graph_jvp`] compares the Jacobian the solvers use, with the chain rule through
//! every tie, against finite differences of the curve. The method, the pass rule and the
//! report are those of [`spectrafit_models::testing::check_jvp`], which checks one kernel.

use std::collections::HashMap;

use spectrafit_models::testing::{check_curve, Curve, JvpCheck, JvpReport};
use spectrafit_types::{CoreError, FitGraphSpec};

use crate::{
    compiled_at, evaluate_compiled, jacobian_tied_into, tie_columns, with_ties_applied,
    CompiledGraph, TieColumn,
};

/// A compiled graph over its free parameters at the coordinates `x`.
struct GraphCurve<'a> {
    cg: &'a CompiledGraph,
    /// The values of all parameters; those of the free ones are replaced.
    fixed: &'a HashMap<String, f64>,
    x: &'a [f64],
    stride: usize,
    /// The declared Jacobian, one row per point.
    jacobian: Vec<f64>,
    lengths: Vec<f64>,
}

impl Curve for GraphCurve<'_> {
    fn n_points(&self) -> usize {
        self.x.len() / self.stride
    }

    /// NaN where a tie cannot be evaluated, so the check fails there.
    fn value(&self, point: usize, params: &[f64]) -> f64 {
        let mut flat = self.fixed.clone();
        flat.extend(
            self.cg
                .free_keys
                .iter()
                .cloned()
                .zip(params.iter().copied()),
        );
        let coord = &self.x[point * self.stride..][..self.stride];
        with_ties_applied(self.cg, &flat)
            .and_then(|flat| evaluate_compiled(self.cg, &flat, coord))
            .map_or(f64::NAN, |values| values[0])
    }

    fn jacobian_into(&self, point: usize, params: &[f64], out: &mut [f64]) {
        out.copy_from_slice(&self.jacobian[point * params.len()..][..params.len()]);
    }

    fn lengths(&self, _params: &[f64]) -> Vec<f64> {
        self.lengths.clone()
    }
}

/// One length per free parameter: its own in its node, or a shorter one where the
/// parameter moves a tied one through its length sooner.
fn free_lengths(cg: &CompiledGraph, node_params: &[Vec<f64>], ties: &[TieColumn]) -> Vec<f64> {
    let nodes = cg.nodes.iter().zip(node_params);
    let scales: Vec<Vec<f64>> = nodes.map(|(n, p)| n.primitive.feature_scales(p)).collect();
    let mut lengths = vec![f64::INFINITY; cg.free_keys.len()];
    for (node, columns) in cg.node_free_cols.iter().enumerate() {
        for &(param, column) in columns {
            lengths[column] = scales[node][param];
        }
    }
    for tie in ties {
        for &(column, d) in &tie.gradient {
            lengths[column] = lengths[column].min(scales[tie.node][tie.param] / d.abs());
        }
    }
    lengths
}

/// Check the Jacobian of `graph` over its free parameters along random directions.
///
/// `params_flat` holds every parameter by `"node.param"`; ties are applied to it as in
/// [`evaluate`](crate::evaluate). `x` is point-major, as there. Every node counts at every
/// point: a `dataset_index` has no effect without datasets. The report numbers the
/// parameters in the order of [`CompiledGraph::free_keys`].
///
/// A tied value is rounded after the step of the free ones, which a kernel's own parameter is
/// not. Where a tie places a peak at a position more than about 100 of its widths from 0,
/// this rounding exceeds the default `atol`: give one of about
/// `1e-10 · |f| · |position / width|` then.
///
/// # Errors
/// As [`evaluate`](crate::evaluate), and [`CoreError::Eval`] when a tie has no derivative at
/// `params_flat` or `cfg.rtol` is not positive.
pub fn check_graph_jvp(
    graph: &FitGraphSpec,
    params_flat: &HashMap<String, f64>,
    x: &[f64],
    cfg: &JvpCheck,
) -> Result<JvpReport, CoreError> {
    if cfg.rtol.is_nan() || cfg.rtol <= 0.0 {
        return Err(CoreError::Eval("rtol must be positive".into()));
    }
    let (cg, values) = compiled_at(graph, params_flat, &[x])?;
    let node_params: Vec<Vec<f64>> = (0..cg.nodes.len())
        .map(|i| cg.node_params(i, &values))
        .collect::<Result<_, _>>()?;
    let ties = tie_columns(&cg, &values)?;
    let mut jacobian = Vec::new();
    jacobian_tied_into(&cg, &node_params, x, None, &ties, &mut jacobian)?;
    check_jacobian(&cg, &values, &node_params, x, &ties, jacobian, cfg)
}

/// Check the given row-major `jacobian` of `cg` at the evaluated `values`.
///
/// # Errors
/// As [`check_graph_jvp`].
fn check_jacobian(
    cg: &CompiledGraph,
    values: &HashMap<String, f64>,
    node_params: &[Vec<f64>],
    x: &[f64],
    ties: &[TieColumn],
    jacobian: Vec<f64>,
    cfg: &JvpCheck,
) -> Result<JvpReport, CoreError> {
    let curve = GraphCurve {
        cg,
        fixed: values,
        x,
        stride: cg.n_dims()?,
        jacobian,
        lengths: free_lengths(cg, node_params, ties),
    };
    let free: Vec<f64> = cg.free_keys.iter().map(|k| values[k]).collect();
    Ok(check_curve(&curve, &free, cfg))
}

#[cfg(test)]
#[path = "../tests/common/operator_graphs.rs"]
mod operator_graphs;

#[cfg(test)]
mod tests {
    use super::operator_graphs::{at, graphs_with_operators, points};
    use super::*;
    use spectrafit_types::{ExprEdge, ModelNodeSpec, ModelTypeStr, ParameterSpec};

    type Values = HashMap<String, f64>;

    fn node(id: &str, kind: ModelTypeStr, parameters: &[(&str, f64)]) -> ModelNodeSpec {
        let spec = |value: f64| ParameterSpec {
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
            model_type: kind,
            dataset_index: None,
            parameters: parameters
                .iter()
                .map(|&(name, value)| (name.to_string(), spec(value)))
                .collect(),
            table: None,
        }
    }

    /// The graph of `nodes` with `ties`, and its values.
    fn graph(nodes: Vec<ModelNodeSpec>, ties: &[(&str, &str, &str)]) -> (FitGraphSpec, Values) {
        let values = nodes
            .iter()
            .flat_map(|n| {
                let entries = n.parameters.iter();
                entries.map(|(p, s)| (format!("{}.{p}", n.id), s.value))
            })
            .collect();
        let edge = |&(node, param, expression): &(&str, &str, &str)| ExprEdge {
            target_node: node.into(),
            target_param: param.into(),
            expression: expression.into(),
        };
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes,
            expr_edges: ties.iter().map(edge).collect(),
        };
        (graph, values)
    }

    fn two_peaks(ties: &[(&str, &str, &str)]) -> (FitGraphSpec, Values) {
        let a = [("amplitude", 2.0), ("center", -0.7), ("sigma", 0.6)];
        let b = [("amplitude", 1.2), ("center", 1.1), ("sigma", 0.4)];
        let nodes = vec![
            node("a", ModelTypeStr::Gaussian, &a),
            node("b", ModelTypeStr::Lorentzian, &b),
        ];
        graph(nodes, ties)
    }

    fn line() -> Vec<f64> {
        (0..41).map(|i| -2.0 + 0.1 * f64::from(i)).collect()
    }

    fn message(result: Result<JvpReport, CoreError>) -> String {
        result.expect_err("an error").to_string()
    }

    /// Untied, and with a product, a quotient, a square root of a power and a chain of ties.
    #[test]
    fn a_graph_passes_with_and_without_ties() {
        let ties: [&[(&str, &str, &str)]; 5] = [
            &[],
            &[("b", "sigma", "a.sigma * a.amplitude / 3")],
            &[("b", "amplitude", "1 / a.sigma - b.center")],
            &[("b", "sigma", "sqrt(a.sigma^2 + 0.25)")],
            &[
                ("b", "sigma", "a.sigma"),
                ("b", "amplitude", "2 * b.sigma + a.center"),
            ],
        ];
        for ties in ties {
            let (graph, values) = two_peaks(ties);
            let report =
                check_graph_jvp(&graph, &values, &line(), &JvpCheck::default()).expect("valid");
            assert!(report.passed(), "{ties:?}: {:?}", report.failures.first());
            assert_eq!(report.n_checked, 41 * 10);
            assert_eq!(report.feature_scales.len(), 6 - ties.len());
        }
    }

    /// Every kernel of a convolution, both backgrounds, nested, tied and shared.
    #[test]
    fn operator_derivatives_pass_the_random_directions() {
        let x = points(0.0, 0.05, 161);
        for (name, graph) in graphs_with_operators() {
            let report = check_graph_jvp(&graph, &at(&graph), &x, &JvpCheck::default())
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(report.passed(), "{name}: {report:?}");
        }
    }

    /// A Jacobian without the chain rule, or with one wrong sign, fails.
    #[test]
    fn a_wrong_graph_jacobian_fails() {
        let (graph, values) = two_peaks(&[("b", "sigma", "0.5 * a.sigma")]);
        let cg = CompiledGraph::compile(&graph).expect("compile");
        let values = with_ties_applied(&cg, &values).expect("ties");
        let params: Vec<Vec<f64>> = (0..2)
            .map(|i| cg.node_params(i, &values).expect("node"))
            .collect();
        let ties = tie_columns(&cg, &values).expect("gradients");
        let check = |jacobian: Vec<f64>| {
            let cfg = JvpCheck::default();
            check_jacobian(&cg, &values, &params, &line(), &ties, jacobian, &cfg).expect("valid")
        };
        let (mut exact, mut untied) = (Vec::new(), Vec::new());
        jacobian_tied_into(&cg, &params, &line(), None, &ties, &mut exact).expect("jacobian");
        jacobian_tied_into(&cg, &params, &line(), None, &[], &mut untied).expect("jacobian");
        assert!(check(exact.clone()).passed());
        assert!(!check(untied).passed());
        for row in exact.chunks_exact_mut(cg.free_keys.len()) {
            row[1] = -row[1];
        }
        assert!(!check(exact).passed());
    }

    /// The step follows the shortest length a parameter moves: here the width of a peak
    /// 600 times narrower than the one that is free.
    #[test]
    fn a_free_parameter_has_the_length_of_what_it_moves() {
        let (graph, values) = two_peaks(&[("b", "center", "5 * a.sigma - 2")]);
        let mut values = values;
        values.insert("b.sigma".into(), 1e-3);
        let near: Vec<f64> = (-10..=10).map(|i| 1.0 + 2e-4 * f64::from(i)).collect();
        // The rounding of b.center, 1e-16 at a width of 1e-3, over a step of 6e-6 widths.
        let cfg = JvpCheck {
            atol: Some(1e-6),
            ..JvpCheck::default()
        };
        let report = check_graph_jvp(&graph, &values, &near, &cfg).expect("valid");
        // a.amplitude, a.center, a.sigma, b.amplitude, b.sigma
        let lengths = [2.0, 0.6, 1e-3 / 5.0, 1.2, 1e-3];
        assert_eq!(report.feature_scales, lengths);
        assert!(report.passed(), "{:?}", report.failures.first());
    }

    #[test]
    fn a_surface_takes_two_coordinates_per_point() {
        let peak = [
            ("amplitude", 2.0),
            ("center_x", 0.2),
            ("center_y", -0.1),
            ("sigma_x", 0.9),
            ("sigma_y", 0.7),
        ];
        let nodes = vec![node("s", ModelTypeStr::Gaussian2D, &peak)];
        let (graph, values) = graph(nodes, &[("s", "sigma_y", "s.sigma_x / 2")]);
        let x: Vec<f64> = (0..24).map(|i| f64::from(i * 5 % 13) / 6.0 - 1.0).collect();
        let report = check_graph_jvp(&graph, &values, &x, &JvpCheck::default()).expect("valid");
        assert!(report.passed(), "{:?}", report.failures.first());
        assert_eq!(report.n_checked, 12 * 10);
    }

    #[test]
    fn invalid_requests_are_errors() {
        let (graph, mut values) = two_peaks(&[("b", "sigma", "a.sigma / a.center")]);
        for rtol in [0.0, -1e-6, f64::NAN] {
            let cfg = JvpCheck {
                rtol,
                ..JvpCheck::default()
            };
            let message = message(check_graph_jvp(&graph, &values, &line(), &cfg));
            assert!(message.contains("rtol must be positive"), "{message}");
        }
        let cfg = JvpCheck::default();
        values.insert("a.center".into(), 0.0);
        let text = message(check_graph_jvp(&graph, &values, &line(), &cfg));
        assert!(text.contains("'b.sigma'"), "{text}");
        // The value is finite, the derivative a.sigma / a.center² is not.
        values.insert("a.sigma".into(), 1e-190);
        values.insert("a.center".into(), 1e-250);
        let text = message(check_graph_jvp(&graph, &values, &line(), &cfg));
        assert!(text.contains("'b.sigma' has no derivative"), "{text}");
        values.remove("a.amplitude");
        assert!(check_graph_jvp(&graph, &values, &line(), &cfg).is_err());
    }
}
