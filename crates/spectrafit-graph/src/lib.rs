//! spectrafit-graph — DAG compilation and evaluation engine.
//!
//! Exposes three top-level functions consumed by the solver and pyo3 bindings:
//!   - [`evaluate`]            — sum of all node contributions at given x-points
//!   - [`evaluate_components`] — per-node contributions
//!   - [`jacobian`]            — full analytical Jacobian matrix \[n_points × n_free_params\]
#![warn(missing_docs)]

// Modules are private: the crate's entire public surface is the curated
// `pub use` list below (house rule 26). Previously these were `pub mod`, so a
// consumer could reach any item in `compiler`/`executor`/`expr` directly,
// bypassing this list.
mod arena;
mod cache;
mod canonical;
mod compiler;
mod derived;
mod error;
mod executor;
/// The test kit is part of the crate with the feature `testing`:
/// ```
/// use spectrafit_graph::testing::check_graph_jvp;
/// use spectrafit_models::testing::JvpCheck;
/// use spectrafit_types::FitGraphSpec;
/// let graph: FitGraphSpec = serde_json::from_str(
///     r#"{"schema_version": "0.1", "expr_edges": [], "nodes": [{"id": "bg",
///         "model_type": "constant", "parameters": {"c": {"value": 2.0, "min": -9.0, "max": 9.0,
///         "vary": true}}}]}"#,
/// ).unwrap();
/// let values = [("bg.c".to_string(), 2.0)].into();
/// let report = check_graph_jvp(&graph, &values, &[0.0, 1.0], &JvpCheck::default()).unwrap();
/// assert!(report.passed());
/// ```
#[cfg(all(doctest, feature = "testing"))]
mod check_jvp_exported {}
/// The test kit is no part of the crate without the feature `testing`:
/// ```compile_fail,E0432
/// use spectrafit_graph::testing::check_graph_jvp;
/// ```
#[cfg(all(doctest, not(feature = "testing")))]
mod check_jvp_exported {}
mod expr;
#[cfg(any(test, feature = "testing"))]
mod graph_jvp;
mod operators;
mod per_process;
/// The test kit: only with the feature `testing`.
#[cfg(feature = "testing")]
pub mod testing {
    pub use crate::graph_jvp::check_graph_jvp;
}
mod relation;
mod tie_gradient;
mod topology;
mod validate;

pub use arena::{lower, Arena};
pub use cache::CompiledGraphCache;
pub use canonical::to_canonical_json;
pub use compiler::{CompiledGraph, DatasetGraph};
pub use derived::{derived_key, derived_plan};
pub use error::GraphError;
pub use per_process::PerProcess;
pub use topology::TopologyKey;
pub use validate::{
    check_bounds, check_dataset_indices, check_dimensions, check_fit_graph, check_graph,
    check_identifiers, node_kernel, validate, MAX_IDENTIFIER,
};

use std::collections::{BTreeMap, HashMap};

use nalgebra::DMatrix;
use spectrafit_types::{CoreError, FitGraphSpec};

pub use executor::{
    check_points, evaluate_compiled, evaluate_compiled_indexed, evaluate_components_compiled,
    jacobian_compiled, jacobian_compiled_indexed, jacobian_compiled_indexed_into,
    jacobian_compiled_indexed_weighted_into, jacobian_tied_into, jacobian_tied_with,
    residuals_compiled_indexed_into, residuals_compiled_indexed_with, sequential_active,
    with_sequential, JacobianScratch, TieColumn,
};
pub use expr::{parse as parse_expr, BinOp, Expr, Function, TieFailure, TiedParam, TiedPlan};
// The first name of `testing::check_graph_jvp`, kept for tests written with it.
#[cfg(feature = "testing")]
pub use graph_jvp::check_graph_jvp;
use operators::resolve_for_values;
pub use operators::{coordinates_read, operator_runs, resolve_operators, values_kept};
pub use relation::{
    limited_quantity, lower_relations, relation_value, KeptRelation, LoweredRelations,
};
pub use tie_gradient::{TieGradient, TieGradients, TieWorkspace};

/// Evaluate the model sum across all nodes at the given x-points.
///
/// `params_flat` keys follow the `"node_id.param_name"` convention; a shared parameter has its own
/// name as its key. Ties
/// (`expr_edges` and `Parameter.expr`) are applied as a fit applies them: a
/// tied parameter takes the value of its expression at `params_flat`, in
/// dependency order, whatever value `params_flat` holds for it.
///
/// # Errors
/// Returns [`CoreError::Eval`] if: the graph fails to compile (unknown model
/// type, missing parameter, duplicate node id, or a bad `expr_edges` cycle —
/// see [`CompiledGraph::compile`]); `params_flat` is missing a
/// `"node_id.param_name"` entry a node needs; `x.len()` is not an exact
/// multiple of the graph's coordinate dimensionality; or a node's
/// `dataset_index` is out of range for the compiled `dataset_offsets`.
/// Returns [`CoreError::Spec`] with kind
/// [`SpecErrorKind::TieEvaluationFailed`](spectrafit_types::SpecErrorKind::TieEvaluationFailed),
/// naming the target, if a tie cannot be evaluated at `params_flat`: it
/// divides by zero, or its value is infinite or not a number.
pub fn evaluate(
    graph: &FitGraphSpec,
    params_flat: &HashMap<String, f64>,
    x: &[f64],
) -> Result<Vec<f64>, CoreError> {
    let (cg, values) = compiled_at(graph, params_flat, &[x])?;
    executor::evaluate_compiled(&cg, &values, x)
}

/// [`evaluate`] at points of dataset `dataset` of a joint fit: a node with the `dataset_index` of another
/// dataset adds nothing, one without an index always does. `None` is for a graph in which no node has an index.
///
/// How many datasets there are is not known here, so a `dataset` that no node belongs to is accepted: its
/// curve is that of the nodes of all datasets.
///
/// # Errors
/// As [`evaluate`], and [`CoreError::Spec`] with kind `InvalidOption` that names the first node with an index when
/// `dataset` is `None`.
pub fn evaluate_dataset(
    graph: &FitGraphSpec,
    params_flat: &HashMap<String, f64>,
    x: &[f64],
    dataset: Option<usize>,
) -> Result<Vec<f64>, CoreError> {
    let Some(scoped) = nodes_of_dataset(graph, dataset)? else {
        return evaluate(graph, params_flat, x);
    };
    let (cg, values) = compiled_in_dataset(&scoped, params_flat, x, 0, 2)?;
    executor::evaluate_compiled(&cg, &values, x)
}

/// [`evaluate_components`] at points of dataset `dataset` of a joint fit, see [`evaluate_dataset`]. The curve of
/// a node of another dataset is 0.
///
/// # Errors
/// As [`evaluate_dataset`].
pub fn evaluate_components_dataset(
    graph: &FitGraphSpec,
    params_flat: &HashMap<String, f64>,
    x: &[f64],
    dataset: Option<usize>,
) -> Result<BTreeMap<String, Vec<f64>>, CoreError> {
    let Some(scoped) = nodes_of_dataset(graph, dataset)? else {
        return evaluate_components(graph, params_flat, x);
    };
    let (cg, values) = compiled_in_dataset(&scoped, params_flat, x, 0, 2)?;
    executor::evaluate_components_compiled(&cg, &values, x)
}

/// `graph` for an evaluation in `dataset`, renumbered by [`as_first_of_two`]; `None` if no node has a
/// `dataset_index`, so that every node counts.
///
/// # Errors
/// [`GraphError::DatasetNotNamed`] for a node with an index when `dataset` is `None`.
fn nodes_of_dataset(
    graph: &FitGraphSpec,
    dataset: Option<usize>,
) -> Result<Option<FitGraphSpec>, CoreError> {
    let Some(first) = graph.nodes.iter().find(|n| n.dataset_index.is_some()) else {
        return Ok(None);
    };
    let dataset = dataset.ok_or_else(|| GraphError::DatasetNotNamed(first.id.clone()))?;
    Ok(Some(as_first_of_two(graph, dataset)))
}

/// `graph` with dataset `d` as number 0 and all others as number 1, so that no list is as long as the
/// largest index.
fn as_first_of_two(graph: &FitGraphSpec, d: usize) -> FitGraphSpec {
    let mut graph = graph.clone();
    for node in &mut graph.nodes {
        node.dataset_index = node.dataset_index.map(|own| usize::from(own != d));
    }
    graph
}

/// `graph` compiled for the points `x` of dataset `d` out of `n`, the others being without points, and the
/// values of [`compiled_at`].
///
/// # Errors
/// As [`compiled_at`].
fn compiled_in_dataset(
    graph: &FitGraphSpec,
    params_flat: &HashMap<String, f64>,
    x: &[f64],
    d: usize,
    n: usize,
) -> Result<(CompiledGraph, HashMap<String, f64>), CoreError> {
    let datasets: Vec<&[f64]> = (0..n).map(|i| if i == d { x } else { &[] }).collect();
    let (mut cg, values) = compiled_at(graph, params_flat, &datasets)?;
    let n_points = x.len() / cg.n_dims()?;
    cg.dataset_offsets = (0..=n).map(|i| if i > d { n_points } else { 0 }).collect();
    Ok((cg, values))
}

/// `graph` compiled for an evaluation at the points of `datasets`, and the value of every parameter of its nodes: `params_flat` with each
/// shared parameter at its places and the ties applied.
///
/// # Errors
/// As [`CompiledGraph::compile`] and [`with_ties_applied`], and [`CoreError::Eval`] naming a
/// shared parameter that `params_flat` has no value for.
fn compiled_at(
    graph: &FitGraphSpec,
    params_flat: &HashMap<String, f64>,
    datasets: &[&[f64]],
) -> Result<(CompiledGraph, HashMap<String, f64>), CoreError> {
    let graph = resolve_for_values(graph, params_flat, datasets)?;
    let cg = CompiledGraph::compile(&graph)?;
    let arena = lower(&graph);
    if let Some(id) = arena.without_value(params_flat) {
        return Err(GraphError::MissingParamKey(id.to_string()).into());
    }
    let values = with_ties_applied(&cg, &arena.at_places(params_flat))?;
    Ok((cg, values))
}

/// The ties of `cg` as columns of the Jacobian at `values`.
///
/// # Errors
/// [`CoreError::Eval`] when a tie has no derivative there.
fn tie_columns(
    cg: &CompiledGraph,
    values: &HashMap<String, f64>,
) -> Result<Vec<TieColumn>, CoreError> {
    let gradients = cg.tie_gradients.evaluate(values);
    let ties = cg.tied_plan.order.iter().zip(&cg.tied_slots).zip(gradients);
    ties.map(|((tie, &(node, param)), gradient)| {
        let finite = |g: &Vec<(usize, f64)>| g.iter().all(|(_, d)| d.is_finite());
        gradient
            .filter(finite)
            .map(|gradient| TieColumn {
                node,
                param,
                gradient,
            })
            .ok_or_else(|| {
                CoreError::Eval(format!("the tie of '{}' has no derivative", tie.target))
            })
    })
    .collect()
}

/// `params_flat` with every tie of `cg` evaluated in dependency order.
///
/// # Errors
/// [`CoreError::Spec`] with kind `TieEvaluationFailed` naming the first tie
/// that cannot be evaluated.
fn with_ties_applied(
    cg: &compiler::CompiledGraph,
    params_flat: &HashMap<String, f64>,
) -> Result<HashMap<String, f64>, CoreError> {
    let mut values = params_flat.clone();
    match cg.tied_plan.apply_reporting(&mut values) {
        None => Ok(values),
        Some(failure) => Err(failure.into_spec_error("the given values")),
    }
}

/// Evaluate each node independently.
///
/// Returns a map `{ "node_id" => Vec<f64> }`.
///
/// # Errors
/// Returns [`CoreError::Eval`] if: the graph fails to compile (see
/// [`CompiledGraph::compile`]); `params_flat` is missing a required
/// `"node_id.param_name"` entry; `x.len()` is not an exact multiple of the
/// graph's coordinate dimensionality; or a node's `dataset_index` is out of
/// range for the compiled `dataset_offsets`. Ties are applied as in
/// [`evaluate`], with the same [`CoreError::Spec`] when one cannot be
/// evaluated.
pub fn evaluate_components(
    graph: &FitGraphSpec,
    params_flat: &HashMap<String, f64>,
    x: &[f64],
) -> Result<BTreeMap<String, Vec<f64>>, CoreError> {
    let (cg, values) = compiled_at(graph, params_flat, &[x])?;
    executor::evaluate_components_compiled(&cg, &values, x)
}

/// Compute the full analytical Jacobian matrix for use by the solver.
///
/// Returns a matrix of shape `[n_points × n_free_params]`.
///
/// Free parameters are ordered by (node_id alphabetically, then param order
/// as declared by the model's `param_names()`), a shared one at its first place. The columns
/// hold the whole derivative, through ties and over all places of a shared parameter.
///
/// # Errors
/// Returns [`CoreError::Eval`] if: the graph fails to compile (see
/// [`CompiledGraph::compile`]); `params_flat` is missing a required
/// `"node_id.param_name"` entry; `x.len()` is not an exact multiple of the
/// graph's coordinate dimensionality; or a node's `dataset_index` is out of
/// range for the compiled `dataset_offsets`; or a tie has a value but no finite
/// derivative at `params_flat`, as `sqrt` at zero. A tie that cannot be evaluated
/// gives the same [`CoreError::Spec`] as in [`evaluate`].
pub fn jacobian(
    graph: &FitGraphSpec,
    params_flat: &HashMap<String, f64>,
    x: &[f64],
) -> Result<DMatrix<f64>, CoreError> {
    let (cg, values) = compiled_at(graph, params_flat, &[x])?;
    jacobian_with_ties(&cg, &values, x)
}

/// A curve with its derivatives, see [`linearise`].
#[derive(Debug, Clone)]
pub struct Linearised {
    /// The curve at each point.
    pub curve: Vec<f64>,
    /// Its derivatives as [`jacobian`] gives them.
    pub jacobian: DMatrix<f64>,
    /// The free parameter of each column, a shared one by its name.
    pub free: Vec<String>,
}

/// The curve of [`evaluate`] and the derivatives of [`jacobian`] at the points `x`.
///
/// With `dataset` as `Some((d, n))` the points are those of dataset `d` out of `n`: a node of another
/// dataset adds nothing. With `None` every node adds to every point.
///
/// # Errors
/// As [`jacobian`].
pub fn linearise(
    graph: &FitGraphSpec,
    params_flat: &HashMap<String, f64>,
    x: &[f64],
    dataset: Option<(usize, usize)>,
) -> Result<Linearised, CoreError> {
    let (mut d, mut n) = dataset.unwrap_or((0, 1));
    let mut graph = std::borrow::Cow::Borrowed(graph);
    let inside =
        |node: &spectrafit_types::ModelNodeSpec| node.dataset_index.is_none_or(|own| own < n);
    if n > 2 && d < n && graph.nodes.iter().all(inside) {
        graph = std::borrow::Cow::Owned(as_first_of_two(&graph, d));
        (d, n) = (0, 2);
    }
    let graph = graph.as_ref();
    let (cg, values) = compiled_in_dataset(graph, params_flat, x, d, n)?;
    let arena = lower(graph);
    let names = arena.names();
    let name = |key: &String| (*names.get(key.as_str()).unwrap_or(&key.as_str())).to_owned();
    Ok(Linearised {
        curve: executor::evaluate_compiled(&cg, &values, x)?,
        jacobian: jacobian_with_ties(&cg, &values, x)?,
        free: cg.free_keys.iter().map(name).collect(),
    })
}

/// The whole derivative of a compiled graph over its free parameters, as [`jacobian`] gives it, at `values`, which
/// hold every parameter of the nodes with the ties applied. [`jacobian_compiled`] leaves the ties out.
///
/// # Errors
/// As [`jacobian_compiled`], and [`CoreError::Eval`] when a tie has no finite derivative at `values`.
pub fn jacobian_with_ties(
    cg: &CompiledGraph,
    values: &HashMap<String, f64>,
    x: &[f64],
) -> Result<DMatrix<f64>, CoreError> {
    if cg.tied_plan.is_empty() {
        return executor::jacobian_compiled(cg, values, x);
    }
    let node_params: Vec<Vec<f64>> = (0..cg.nodes.len())
        .map(|i| cg.node_params(i, values))
        .collect::<Result<_, _>>()?;
    let ties = tie_columns(cg, values)?;
    let mut rows = Vec::new();
    jacobian_tied_into(cg, &node_params, x, None, &ties, &mut rows)?;
    let n_points = x.len() / cg.n_dims()?;
    Ok(DMatrix::from_row_slice(n_points, cg.free_keys.len(), &rows))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;
    use spectrafit_types::{FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec};

    /// Build a minimal `ParameterSpec` with `vary = true`.
    fn make_param(value: f64, vary: bool) -> ParameterSpec {
        ParameterSpec {
            value,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary,
            expr: None,
            scale: None,
        }
    }

    /// Convenience: build `params_flat` from a list of `("node.param", value)` pairs.
    fn flat(pairs: &[(&str, f64)]) -> HashMap<String, f64> {
        pairs.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    /// Build a single-Gaussian `FitGraphSpec`.
    fn single_gaussian_graph() -> (FitGraphSpec, HashMap<String, f64>) {
        let mut params = HashMap::new();
        params.insert("amplitude".to_string(), make_param(3.0, true));
        params.insert("center".to_string(), make_param(0.0, true));
        params.insert("sigma".to_string(), make_param(1.0, true));

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g1".to_string(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let pf = flat(&[("g1.amplitude", 3.0), ("g1.center", 0.0), ("g1.sigma", 1.0)]);
        (graph, pf)
    }

    // -----------------------------------------------------------------------
    // Test 1: single Gaussian — evaluate at center returns amplitude
    // -----------------------------------------------------------------------
    #[test]
    fn test_single_gaussian_at_center() {
        let (graph, pf) = single_gaussian_graph();
        let result = evaluate(&graph, &pf, &[0.0]).unwrap();
        assert_eq!(result.len(), 1);
        // At x=center the Gaussian equals amplitude (exp(0)=1).
        assert_relative_eq!(result[0], 3.0, epsilon = 1e-12);
    }

    // -----------------------------------------------------------------------
    // Test 2: two-node sum — Gaussian + Constant
    // -----------------------------------------------------------------------
    #[test]
    fn test_two_node_sum_gaussian_constant() {
        let mut g_params = HashMap::new();
        g_params.insert("amplitude".to_string(), make_param(2.0, true));
        g_params.insert("center".to_string(), make_param(0.0, true));
        g_params.insert("sigma".to_string(), make_param(1.0, true));

        let mut c_params = HashMap::new();
        c_params.insert("c".to_string(), make_param(5.0, true));

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "g1".to_string(),
                    model_type: ModelTypeStr::Gaussian,
                    dataset_index: None,
                    parameters: g_params.into_iter().collect(),
                    table: None,
                },
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "bg".to_string(),
                    model_type: ModelTypeStr::Constant,
                    dataset_index: None,
                    parameters: c_params.into_iter().collect(),
                    table: None,
                },
            ],
            expr_edges: vec![],
        };
        let pf = flat(&[
            ("g1.amplitude", 2.0),
            ("g1.center", 0.0),
            ("g1.sigma", 1.0),
            ("bg.c", 5.0),
        ]);

        // At x=0: Gaussian(0) = 2.0; Constant = 5.0  → sum = 7.0
        let result = evaluate(&graph, &pf, &[0.0]).unwrap();
        assert_relative_eq!(result[0], 7.0, epsilon = 1e-12);

        // At x=1 (one sigma from center): Gaussian(1) = 2*exp(-0.5); sum += 5.0
        let result2 = evaluate(&graph, &pf, &[1.0]).unwrap();
        let expected = 2.0 * (-0.5f64).exp() + 5.0;
        assert_relative_eq!(result2[0], expected, epsilon = 1e-12);
    }

    // -----------------------------------------------------------------------
    // Test 3: evaluate_components returns correct node keys
    // -----------------------------------------------------------------------
    #[test]
    fn test_evaluate_components_keys() {
        let mut g_params = HashMap::new();
        g_params.insert("amplitude".to_string(), make_param(1.0, true));
        g_params.insert("center".to_string(), make_param(0.0, true));
        g_params.insert("sigma".to_string(), make_param(1.0, true));

        let mut c_params = HashMap::new();
        c_params.insert("c".to_string(), make_param(2.0, false));

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "peak".to_string(),
                    model_type: ModelTypeStr::Gaussian,
                    dataset_index: None,
                    parameters: g_params.into_iter().collect(),
                    table: None,
                },
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "baseline".to_string(),
                    model_type: ModelTypeStr::Constant,
                    dataset_index: None,
                    parameters: c_params.into_iter().collect(),
                    table: None,
                },
            ],
            expr_edges: vec![],
        };
        let pf = flat(&[
            ("peak.amplitude", 1.0),
            ("peak.center", 0.0),
            ("peak.sigma", 1.0),
            ("baseline.c", 2.0),
        ]);

        let comps = evaluate_components(&graph, &pf, &[0.0, 1.0]).unwrap();
        assert!(comps.contains_key("peak"), "must have 'peak' component");
        assert!(
            comps.contains_key("baseline"),
            "must have 'baseline' component"
        );
        assert_eq!(comps.len(), 2);

        // peak at x=0 → 1.0; baseline → 2.0
        assert_relative_eq!(comps["peak"][0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(comps["baseline"][0], 2.0, epsilon = 1e-12);
    }

    // -----------------------------------------------------------------------
    // Test 4: jacobian shape is [n_points × n_free_params]
    // -----------------------------------------------------------------------
    #[test]
    fn test_jacobian_shape() {
        let (graph, pf) = single_gaussian_graph();
        // 5 x-points, 3 free params (amplitude, center, sigma)
        let x: Vec<f64> = vec![0.0, 0.5, 1.0, 1.5, 2.0];
        let jac = jacobian(&graph, &pf, &x).unwrap();
        assert_eq!(jac.nrows(), 5, "rows = n_points");
        assert_eq!(jac.ncols(), 3, "cols = n_free_params");
    }

    // -----------------------------------------------------------------------
    // Test 5: jacobian values match finite-difference for Gaussian
    // -----------------------------------------------------------------------
    #[test]
    fn test_jacobian_vs_finite_diff_gaussian() {
        let (graph, pf) = single_gaussian_graph();
        let x = vec![0.5f64];
        let h = 1e-6;

        let jac = jacobian(&graph, &pf, &x).unwrap();

        // free_keys are sorted by node_id ("g1") then model param order:
        //   col 0 = g1.amplitude, col 1 = g1.center, col 2 = g1.sigma
        let param_keys = ["g1.amplitude", "g1.center", "g1.sigma"];
        for (col, key) in param_keys.iter().enumerate() {
            let mut pf_plus = pf.clone();
            *pf_plus.get_mut(*key).unwrap() += h;
            let f_plus = evaluate(&graph, &pf_plus, &x).unwrap()[0];
            let f_base = evaluate(&graph, &pf, &x).unwrap()[0];
            let fd = (f_plus - f_base) / h;
            assert!(
                (jac[(0, col)] - fd).abs() < 1e-5,
                "Jacobian col {} ({}) mismatch: got {}, expected {}",
                col,
                key,
                jac[(0, col)],
                fd
            );
        }
    }

    // -----------------------------------------------------------------------
    // Test 6: compile() rejects a graph that would have cyclic param targets
    // -----------------------------------------------------------------------
    #[test]
    fn test_compile_rejects_duplicate_expr_target() {
        use spectrafit_types::ExprEdge;

        let mut g_params = HashMap::new();
        g_params.insert("amplitude".to_string(), make_param(1.0, false));
        g_params.insert("center".to_string(), make_param(0.0, false));
        g_params.insert("sigma".to_string(), make_param(1.0, false));

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g1".to_string(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: g_params.into_iter().collect(),
                table: None,
            }],
            // Two edges pointing to the same target param → cycle/conflict
            expr_edges: vec![
                ExprEdge {
                    target_node: "g1".to_string(),
                    target_param: "amplitude".to_string(),
                    expression: "2.0".to_string(),
                },
                ExprEdge {
                    target_node: "g1".to_string(),
                    target_param: "amplitude".to_string(),
                    expression: "3.0".to_string(),
                },
            ],
        };

        let result = compiler::CompiledGraph::compile(&graph);
        assert!(
            result.is_err(),
            "compile should reject duplicate expr targets"
        );
    }
}
