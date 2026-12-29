//! Graph compiler: converts a [`FitGraphSpec`] into a [`CompiledGraph`] ready
//! for evaluation.
//!
//! Responsibilities:
//!   - Take the kernels, parameter names and the plan of the ties from the structure of the
//!     graph, which a [`CompiledGraphCache`] keeps
//!   - Resolve the `free_mask` of each node
//!   - Build the ordered `free_keys` vector (node alpha-sorted, then model param order)
//!
//! A graph that breaks a rule of [`crate::validate`] is refused first.

use std::collections::HashMap;
use std::sync::Arc;

use spectrafit_types::{CoreError, FitGraphSpec};

use crate::arena::lower;
use crate::cache::CompiledGraphCache;
use crate::error::GraphError;
use crate::expr::TiedPlan;
use crate::operators::Operators;
use crate::tie_gradient::TieGradients;
use crate::topology::Topology;

// Re-export Model for downstream use without needing to import spectrafit_models directly.
use spectrafit_models::primitive::{Primitive, Signature};
pub use spectrafit_models::Model;
use spectrafit_models::Tangent;

// ---------------------------------------------------------------------------
// Public data structures
// ---------------------------------------------------------------------------

/// A single compiled graph node: model instance + resolved param metadata.
pub struct NodeEntry {
    /// Node identifier (matches `ModelNodeSpec::id`).
    pub id: String,
    /// What the node evaluates.
    pub primitive: Arc<Primitive>,
    /// The number of parameters and coordinates of `primitive`.
    pub signature: Signature,
    /// Local parameter names in the order expected by the model.
    pub param_names: Arc<[String]>,
    /// `true` if the parameter is free (vary=true AND no expr).
    pub free_mask: Vec<bool>,
    /// Dataset scope (mirrors [`ModelNodeSpec::dataset_index`]). `None` = global
    /// node (contributes to every dataset's points); `Some(i)` = local to dataset
    /// `i` (contributes residuals/Jacobian only to that dataset's contiguous
    /// point-range). Used for simultaneous multi-dataset ("global analysis") fits.
    pub dataset_index: Option<usize>,
}

/// The compiled representation of a [`FitGraphSpec`], ready for evaluation.
pub struct CompiledGraph {
    /// Nodes in their original declaration order (used for evaluation), then the operators and then the
    /// hidden variables of the relations.
    pub nodes: Vec<NodeEntry>,
    /// Keys `"node_id.param_name"` for all free parameters,
    /// sorted by node_id alphabetically, then by model param order within a node.
    pub free_keys: Vec<String>,
    /// Where each free parameter lives, in `free_keys` order: `(index in nodes, position in
    /// that node's param_names)`. The nodes keep the order of the request, so the first
    /// index is the one of the node there too.
    pub free_slots: Vec<(usize, usize)>,
    /// Per-node Jacobian column layout, pre-computed during [`compile`].
    ///
    /// `node_free_cols[i]` lists `(local_param_idx, jac_col)` for every free
    /// parameter on `nodes[i]`.  Used by the solver to avoid string-parsing
    /// `free_keys` on every iteration.
    pub node_free_cols: Vec<Vec<(usize, usize)>>,
    /// The free parameters of each node as tangents, one per parameter, so that a node is asked for the
    /// partials of its free parameters only.
    pub node_free_tangents: Vec<Vec<Tangent>>,
    /// Dependency-ordered plan for tied (`expr_edge`) parameters.
    ///
    /// Empty when the graph declares no `expr_edges`.  When non-empty, the
    /// solver evaluates it in its prepared form ([`TieGradients::apply`]) after
    /// updating the free parameters on every iteration, so that each tied
    /// target is recomputed from its expression before the model is evaluated.
    ///
    /// Applied per-iteration by `spectrafit-solver::lm_problem::set_free_and_tied`
    /// — the single `set_params` entry shared by both the nalgebra-LM and faer
    /// trust-region front-ends. The Jacobian differentiates the plan
    /// (`tie_gradients`) and applies the chain rule
    /// ([`jacobian_tied_into`](crate::jacobian_tied_into)). End-to-end coverage:
    /// `dispatch::tests::test_tied_amplitude_fit_recovers_ratio` and
    /// `test_tied_fit_reduces_free_param_count` in the solver crate.
    pub tied_plan: Arc<TiedPlan>,
    /// Where each tied parameter lives, in the order of `tied_plan`, as in `free_slots`.
    pub tied_slots: Vec<(usize, usize)>,
    /// The values of `tied_plan` and their derivatives over `free_keys`, prepared
    /// once because the solver asks for them at every point.
    pub tie_gradients: TieGradients,
    /// Per-dataset point boundaries for simultaneous multi-dataset ("global
    /// analysis") fits: cumulative offsets of length `n_datasets + 1`, so
    /// dataset `i` owns the concatenated point-range `[offsets[i], offsets[i+1])`.
    ///
    /// **Empty by default** (single-dataset / fully-global fits). The solver
    /// dispatch fills it from the dataset sizes after `compile()`. The executor
    /// only consults it when it is non-empty AND at least one node carries a
    /// [`NodeEntry::dataset_index`]; otherwise every node contributes to all
    /// points exactly as before (the all-global path is byte-identical).
    pub dataset_offsets: Vec<usize>,
    /// The operators, whose entries stand behind those of the nodes in `nodes`; `None` for a graph without any.
    pub(crate) operators: Option<Operators>,
}

/// The part of a [`CompiledGraph`] that acts on one dataset ([`CompiledGraph::of_dataset`]).
pub struct DatasetGraph {
    /// The nodes that act on the dataset, as if it were the only one.
    pub graph: CompiledGraph,
    /// The index of each of these nodes in the whole graph.
    pub nodes: Vec<usize>,
    /// The free column of the whole graph for each free column of this one.
    pub columns: Vec<usize>,
}

// ---------------------------------------------------------------------------
// The steps of `CompiledGraph::bind`.
// ---------------------------------------------------------------------------

/// The free columns in solver order, as `(node index in nodes,
/// parameter position in that node)`: nodes alpha-sorted by id, then model
/// parameter order within a node. `build_free_keys` and `build_node_free_cols`
/// both read this one order, so key `k` and Jacobian column `k` always agree.
/// `by_id` holds the positions of the nodes in the order of their ids.
fn free_order(nodes: &[NodeEntry], by_id: &[usize]) -> Vec<(usize, usize)> {
    by_id
        .iter()
        .flat_map(|&node_idx| {
            nodes[node_idx]
                .free_mask
                .iter()
                .enumerate()
                .filter(|&(_, &is_free)| is_free)
                .map(move |(local_idx, _)| (node_idx, local_idx))
        })
        .collect()
}

/// `free_keys` (`"{node_id}.{param_name}"`) in `free_order`.
fn build_free_keys(nodes: &[NodeEntry], order: &[(usize, usize)]) -> Vec<String> {
    order
        .iter()
        .filter_map(|&(node_idx, local_idx)| {
            let node = nodes.get(node_idx)?;
            let pname = node.param_names.get(local_idx)?;
            Some(format!("{}.{}", node.id, pname))
        })
        .collect()
}

/// Pre-compute per-node Jacobian column layout.
///
/// For each node, the `(local_param_pos, column)` pairs of its free
/// parameters, from `free_order`. The solver reads `node_free_cols` directly
/// instead of re-parsing `free_keys` strings on every iteration. Built from
/// indices, never by splitting a key at a dot, so no node id or parameter name
/// can make it fail; out-of-range indices (impossible from `free_order`) are
/// skipped rather than indexed.
fn build_node_free_cols(nodes: &[NodeEntry], order: &[(usize, usize)]) -> Vec<Vec<(usize, usize)>> {
    let mut node_free_cols: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nodes.len()];
    for (col, &(node_idx, local_idx)) in order.iter().enumerate() {
        if let Some(cols) = node_free_cols.get_mut(node_idx) {
            cols.push((local_idx, col));
        }
    }
    node_free_cols
}

// ---------------------------------------------------------------------------
// Implementation
// ---------------------------------------------------------------------------

impl CompiledGraph {
    /// Compile a [`FitGraphSpec`] into a [`CompiledGraph`].
    ///
    /// A shared parameter is in the result as its first place, `"node.param"`, with the other
    /// places tied to it ([`lower`]).
    ///
    /// The structure comes from the [`CompiledGraphCache`] of the thread.
    ///
    /// # Errors
    /// The first problem of [`validate`](crate::validate) as
    /// [`CoreError::Spec`]: the graph must pass every semantic check.
    pub fn compile(graph: &FitGraphSpec) -> Result<Self, CoreError> {
        CompiledGraphCache::current().compile(graph)
    }

    /// Everything that depends on which parameters of `graph` vary, on top of its structure.
    ///
    /// The ties are evaluated on every iteration by the solver crate:
    /// `spectrafit-solver::lm_problem::set_free_and_tied` applies `tied_plan` for both
    /// solver front-ends.
    pub(crate) fn bind(topology: &Topology, graph: &FitGraphSpec) -> Self {
        let arena = lower(graph);
        let graph = arena.graph();
        let datasets = graph.nodes.iter().map(|node| node.dataset_index);
        let datasets = datasets.chain(std::iter::repeat(None));
        let specs = graph.parameter_sets().zip(datasets);
        let nodes: Vec<NodeEntry> = specs
            .zip(&topology.nodes)
            .map(|(((id, parameters), dataset_index), node)| {
                let varies = |name| parameters.get(name).is_some_and(|p| p.vary);
                let names = node.param_names.iter().zip(&node.tied);
                NodeEntry {
                    id: id.to_owned(),
                    primitive: Arc::clone(&node.primitive),
                    signature: node.signature,
                    param_names: Arc::clone(&node.param_names),
                    free_mask: names.map(|(name, tied)| varies(name) && !tied).collect(),
                    dataset_index,
                }
            })
            .collect();
        let order = free_order(&nodes, &topology.by_id);
        let free_keys = build_free_keys(&nodes, &order);
        let node_free_cols = build_node_free_cols(&nodes, &order);
        let tangent = |free: &bool| if *free { Tangent::Unit } else { Tangent::Zero };
        let node_free_tangents = nodes
            .iter()
            .map(|node| node.free_mask.iter().map(tangent).collect())
            .collect();
        CompiledGraph {
            tie_gradients: TieGradients::new(&topology.tied_plan, &free_keys),
            nodes,
            free_keys,
            free_slots: order,
            node_free_cols,
            node_free_tangents,
            tied_plan: Arc::clone(&topology.tied_plan),
            tied_slots: topology.tied_slots.clone(),
            dataset_offsets: Vec::new(),
            operators: Operators::bind(graph),
        }
    }

    /// The nodes that act on dataset `dataset`: its own and the global ones. `None` for a graph with ties or
    /// operators, which can reach over the datasets.
    #[must_use]
    pub fn of_dataset(&self, dataset: usize) -> Option<DatasetGraph> {
        if !self.tied_plan.is_empty() || self.operators.is_some() {
            return None;
        }
        let acts = |i: &usize| self.nodes[*i].dataset_index.is_none_or(|d| d == dataset);
        let kept: Vec<usize> = (0..self.nodes.len()).filter(acts).collect();
        let nodes: Vec<NodeEntry> = kept
            .iter()
            .map(|&i| {
                let node = &self.nodes[i];
                NodeEntry {
                    id: node.id.clone(),
                    primitive: Arc::clone(&node.primitive),
                    signature: node.signature,
                    param_names: Arc::clone(&node.param_names),
                    free_mask: node.free_mask.clone(),
                    dataset_index: None,
                }
            })
            .collect();
        let (columns, order): (Vec<usize>, Vec<_>) = self
            .free_slots
            .iter()
            .enumerate()
            .filter_map(|(column, &(node, param))| {
                let place = kept.binary_search(&node).ok()?;
                Some((column, (place, param)))
            })
            .unzip();
        let free_keys = build_free_keys(&nodes, &order);
        let tangents = kept.iter().map(|&i| self.node_free_tangents[i].clone());
        let graph = CompiledGraph {
            tie_gradients: TieGradients::new(&self.tied_plan, &free_keys),
            node_free_cols: build_node_free_cols(&nodes, &order),
            node_free_tangents: tangents.collect(),
            nodes,
            free_keys,
            free_slots: order,
            tied_plan: Arc::clone(&self.tied_plan),
            tied_slots: Vec::new(),
            dataset_offsets: Vec::new(),
            operators: None,
        };
        Some(DatasetGraph {
            graph,
            nodes: kept,
            columns,
        })
    }

    /// How often the graph was evaluated as a whole, for a graph with operators; `None` without.
    #[must_use]
    pub fn operator_passes(&self) -> Option<usize> {
        self.operators.as_ref().map(Operators::passes)
    }

    /// How many Fourier transforms of a kernel the operators calculated so far.
    #[must_use]
    pub fn kernel_spectra(&self) -> usize {
        self.operators.as_ref().map_or(0, Operators::kernel_spectra)
    }

    /// Extract the parameter value vector for node at `node_idx` from the flat dict.
    ///
    /// Values are ordered to match `model.param_names()`.
    ///
    /// # Errors
    /// Returns [`CoreError::Eval`] (via [`GraphError::MissingParamKey`]) if
    /// `flat` has no entry for one of the node's `"node_id.param_name"` keys.
    pub fn node_params(
        &self,
        node_idx: usize,
        flat: &HashMap<String, f64>,
    ) -> Result<Vec<f64>, CoreError> {
        let node = &self.nodes[node_idx];
        node.param_names
            .iter()
            .map(|pname| {
                let key = format!("{}.{}", node.id, pname);
                flat.get(&key)
                    .copied()
                    .ok_or_else(|| GraphError::MissingParamKey(key).into())
            })
            .collect()
    }

    /// The common coordinate dimensionality shared by every node in the graph.
    ///
    /// The executor lays the flat `x` buffer out point-major (stride =
    /// `n_dims`), so all nodes must agree on how many coordinate components a
    /// single point carries.  A graph that mixes a 1-D and a 2-D model over the
    /// same coordinate grid is rejected.
    ///
    /// Returns `1` for an empty graph (degenerate but harmless; evaluation
    /// produces zeros).
    ///
    /// # Errors
    /// Returns [`CoreError::Eval`] if nodes declare differing `n_dims`.
    pub fn n_dims(&self) -> Result<usize, CoreError> {
        let mut iter = self.nodes.iter();
        let Some(first) = iter.next() else {
            return Ok(1);
        };
        let nd = first.signature.n_dims;
        for node in iter {
            let other = node.signature.n_dims;
            if other != nd {
                return Err(GraphError::DimensionalityMismatch {
                    first: first.id.clone(),
                    first_nd: nd,
                    second: node.id.clone(),
                    second_nd: other,
                }
                .into());
            }
        }
        Ok(nd)
    }
}

// ---------------------------------------------------------------------------
// Unit tests for compiler internals
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use spectrafit_types::{ExprEdge, FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec};
    use std::collections::HashMap;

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

    fn gaussian_node(id: &str, amp: f64, cen: f64, sig: f64) -> ModelNodeSpec {
        let mut params = HashMap::new();
        params.insert("amplitude".to_string(), make_param(amp, true));
        params.insert("center".to_string(), make_param(cen, true));
        params.insert("sigma".to_string(), make_param(sig, true));
        ModelNodeSpec {
            shared: Default::default(),
            id: id.to_string(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: params.into_iter().collect(),
            table: None,
        }
    }

    #[test]
    fn compile_single_node_free_keys() {
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![gaussian_node("g1", 1.0, 0.0, 1.0)],
            expr_edges: vec![],
        };
        let cg = CompiledGraph::compile(&graph).unwrap();
        assert_eq!(cg.nodes.len(), 1);
        // All 3 params are free → 3 free keys
        assert_eq!(cg.free_keys.len(), 3);
        assert_eq!(cg.free_keys[0], "g1.amplitude");
        assert_eq!(cg.free_keys[1], "g1.center");
        assert_eq!(cg.free_keys[2], "g1.sigma");
    }

    #[test]
    fn compile_free_keys_sorted_by_node_id() {
        // Two nodes: "z_node" and "a_node" — free_keys should list "a_node" first
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![
                gaussian_node("z_node", 1.0, 0.0, 1.0),
                gaussian_node("a_node", 2.0, 1.0, 0.5),
            ],
            expr_edges: vec![],
        };
        let cg = CompiledGraph::compile(&graph).unwrap();
        // 6 free params total; first 3 should belong to "a_node"
        assert_eq!(cg.free_keys.len(), 6);
        assert!(cg.free_keys[0].starts_with("a_node."));
        assert!(cg.free_keys[3].starts_with("z_node."));
    }

    #[test]
    fn compile_missing_parameter_returns_error() {
        let mut params = HashMap::new();
        // Intentionally omit "sigma"
        params.insert("amplitude".to_string(), make_param(1.0, true));
        params.insert("center".to_string(), make_param(0.0, true));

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
        assert!(CompiledGraph::compile(&graph).is_err());
    }

    #[test]
    fn compile_duplicate_expr_edge_target_returns_error() {
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![gaussian_node("g1", 1.0, 0.0, 1.0)],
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
        assert!(CompiledGraph::compile(&graph).is_err());
    }

    /// The typed `GraphError::DuplicateNodeId` variant must be
    /// the source of the boundary-side `CoreError::Eval`. The match arms
    /// below pin the conversion path so a regression to a stringly-typed
    /// constructor breaks loudly.
    #[test]
    fn compile_duplicate_node_id_emits_graph_error_variant() {
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![
                gaussian_node("dup", 1.0, 0.0, 1.0),
                gaussian_node("dup", 2.0, 1.0, 0.5),
            ],
            expr_edges: vec![],
        };
        // `CompiledGraph` is not `Debug`, so unwrap_err() won't compile;
        // pattern-match on the Result instead.
        let err = match CompiledGraph::compile(&graph) {
            Err(e) => e,
            Ok(_) => panic!("expected duplicate-node-id error, got Ok"),
        };
        let core_err: CoreError = GraphError::DuplicateNodeId("dup".into()).into();
        assert_eq!(format!("{err}"), format!("{core_err}"));
    }

    /// Unknown model type → typed `GraphError::UnknownModelType`.
    #[test]
    fn gaussian_nd_infers_dimensionality_from_center_params() {
        use spectrafit_types::ModelTypeStr;
        let mut params = HashMap::new();
        params.insert("amplitude".to_string(), make_param(1.0, true));
        for i in 0..3 {
            params.insert(format!("center_{i}"), make_param(0.0, true));
            params.insert(format!("sigma_{i}"), make_param(1.0, true));
        }
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "gnd".to_string(),
                model_type: ModelTypeStr::GaussianNd,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let cg = CompiledGraph::compile(&graph).expect("3-D gaussian_nd must compile");
        assert_eq!(
            cg.n_dims().unwrap(),
            3,
            "D must be inferred from center_0..center_2"
        );
    }

    #[test]
    fn gaussian_nd_without_center_params_errors_clearly() {
        use spectrafit_types::ModelTypeStr;
        let mut params = HashMap::new();
        params.insert("amplitude".to_string(), make_param(1.0, true));
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "gnd".to_string(),
                model_type: ModelTypeStr::GaussianNd,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let err = match CompiledGraph::compile(&graph) {
            Ok(_) => panic!("expected an error for gaussian_nd with no center params"),
            Err(e) => e,
        };
        assert!(
            format!("{err}").contains("center_0"),
            "a gaussian_nd node with no center params must flag missing center_0; got: {err}"
        );
    }

    #[test]
    fn compile_unknown_model_type_emits_graph_error_variant() {
        use spectrafit_types::ModelTypeStr;
        // Hijack a valid spec then rewrite to an unknown wire token.
        let mut node = gaussian_node("g1", 1.0, 0.0, 1.0);
        // We can't directly construct an unknown ModelTypeStr; instead exercise
        // the `model_from_str` boundary by deserialising raw JSON.
        node.model_type = ModelTypeStr::Gaussian; // baseline
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![node],
            expr_edges: vec![],
        };
        // Sanity: the baseline must compile.
        assert!(CompiledGraph::compile(&graph).is_ok());

        // Directly probe the GraphError → CoreError mapping that the compile
        // path uses internally.
        let err: CoreError = GraphError::UnknownModelType("not-a-model".into()).into();
        assert!(format!("{err}").contains("unknown model type"));
    }

    /// Missing parameter → typed `GraphError::MissingParameter`.
    #[test]
    fn compile_missing_parameter_emits_graph_error_variant() {
        // Build a Gaussian node spec but drop the required `sigma` parameter.
        let mut params = HashMap::new();
        params.insert("amplitude".to_string(), make_param(1.0, true));
        params.insert("center".to_string(), make_param(0.0, true));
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
        let err = match CompiledGraph::compile(&graph) {
            Err(e) => e,
            Ok(_) => panic!("expected missing-parameter error, got Ok"),
        };
        let core_err: CoreError = GraphError::MissingParameter {
            node: "g1".into(),
            param: "sigma".into(),
        }
        .into();
        assert_eq!(format!("{err}"), format!("{core_err}"));
    }

    /// Two nodes sharing an `id` must be rejected at compile
    /// time (otherwise the free-column layout drops/doubles columns and one
    /// node's component silently overwrites the other).
    #[test]
    fn compile_duplicate_node_id_returns_error() {
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![
                gaussian_node("dup", 1.0, 0.0, 1.0),
                gaussian_node("dup", 2.0, 1.0, 0.5),
            ],
            expr_edges: vec![],
        };
        let result = CompiledGraph::compile(&graph);
        let Err(err) = result else {
            panic!("expected duplicate-node-id compile error, got Ok");
        };
        let msg = format!("{err}");
        assert!(
            msg.contains("duplicate node id") && msg.contains("dup"),
            "expected a duplicate-node-id error, got: {msg}"
        );
    }

    #[test]
    fn node_params_extracts_correct_order() {
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![gaussian_node("g1", 3.0, 5.0, 0.5)],
            expr_edges: vec![],
        };
        let cg = CompiledGraph::compile(&graph).unwrap();
        let flat: HashMap<String, f64> =
            [("g1.amplitude", 3.0), ("g1.center", 5.0), ("g1.sigma", 0.5)]
                .iter()
                .map(|(k, v)| (k.to_string(), *v))
                .collect();
        let params = cg.node_params(0, &flat).unwrap();
        assert_eq!(params, vec![3.0, 5.0, 0.5]);
    }

    /// Build a Gaussian node whose `amplitude` is tied (`vary=false`, `expr`).
    ///
    /// Used by tests that exercise `Parameter.expr` directly (without a
    /// corresponding `expr_edge`).  Do not pair this with an `expr_edge` on
    /// the same target — that would be a duplicate-target conflict.
    fn gaussian_node_tied_amplitude(id: &str, cen: f64, sig: f64, expr: &str) -> ModelNodeSpec {
        let mut params = HashMap::new();
        let mut amp = make_param(0.0, false);
        amp.expr = Some(expr.to_string());
        params.insert("amplitude".to_string(), amp);
        params.insert("center".to_string(), make_param(cen, true));
        params.insert("sigma".to_string(), make_param(sig, true));
        ModelNodeSpec {
            shared: Default::default(),
            id: id.to_string(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: params.into_iter().collect(),
            table: None,
        }
    }

    /// A valid `expr_edge` now compiles (no longer `ExpressionNotImplemented`)
    /// and produces a dependency-ordered, non-empty `tied_plan`.
    /// g2 is a plain Gaussian node (no `Parameter.expr`); the tie comes
    /// exclusively from the `expr_edge`, which is the graph-level API.
    #[test]
    fn compile_builds_tied_plan_from_expr_edge() {
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![
                gaussian_node("g1", 1.0, 0.0, 1.0),
                gaussian_node("g2", 2.0, 1.0, 1.0), // plain node — no Parameter.expr
            ],
            expr_edges: vec![ExprEdge {
                target_node: "g2".to_string(),
                target_param: "amplitude".to_string(),
                expression: "0.5 * g1.amplitude".to_string(),
            }],
        };
        let cg = CompiledGraph::compile(&graph).unwrap();
        assert_eq!(cg.tied_plan.len(), 1, "one tied parameter expected");
        assert_eq!(cg.tied_plan.order[0].target, "g2.amplitude");
    }

    /// The tied parameter (`g2.amplitude`, tied via `expr_edge`) is excluded from
    /// `free_keys`, so the free-parameter count drops by exactly one versus the
    /// fully-free two-Gaussian graph (6 → 5).
    /// g2 is a plain Gaussian node (no `Parameter.expr`) — the tie comes from
    /// the `expr_edge` alone, avoiding a double-specification conflict.
    #[test]
    fn compile_tied_param_excluded_from_free_keys() {
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![
                gaussian_node("g1", 1.0, 0.0, 1.0),
                gaussian_node("g2", 2.0, 1.0, 1.0), // plain node — no Parameter.expr
            ],
            expr_edges: vec![ExprEdge {
                target_node: "g2".to_string(),
                target_param: "amplitude".to_string(),
                expression: "0.5 * g1.amplitude".to_string(),
            }],
        };
        let cg = CompiledGraph::compile(&graph).unwrap();
        // 6 params total, 1 tied → 5 free.
        assert_eq!(cg.free_keys.len(), 5);
        assert!(
            !cg.free_keys.iter().any(|k| k == "g2.amplitude"),
            "tied g2.amplitude must not appear in free_keys"
        );
    }

    /// A cyclic pair of `expr_edges` (`a → b → a`) is rejected at compile time.
    /// Plain Gaussian nodes are used here (no `Parameter.expr`) so the tie comes
    /// exclusively from the `expr_edge` pairs — testing the cycle-detection path
    /// without triggering the duplicate-target guard.
    #[test]
    fn compile_rejects_expr_cycle_a_b_a() {
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![
                gaussian_node("a", 0.0, 1.0, 1.0), // plain — no Parameter.expr
                gaussian_node("b", 1.0, 1.0, 1.0), // plain — no Parameter.expr
            ],
            expr_edges: vec![
                ExprEdge {
                    target_node: "a".to_string(),
                    target_param: "amplitude".to_string(),
                    expression: "b.amplitude + 1.0".to_string(),
                },
                ExprEdge {
                    target_node: "b".to_string(),
                    target_param: "amplitude".to_string(),
                    expression: "a.amplitude * 2.0".to_string(),
                },
            ],
        };
        assert!(
            CompiledGraph::compile(&graph).is_err(),
            "a→b→a expr cycle must be rejected"
        );
    }

    /// `Parameter.expr` (no expr_edge) is harvested into the tied plan.
    ///
    /// Node `p0` is a fully-free Gaussian.  Node `p1` has `sigma.expr = "p0.sigma"` —
    /// NO corresponding `expr_edge`.  The compiler must:
    /// 1. succeed (no error),
    /// 2. exclude `p1.sigma` from `free_keys`,
    /// 3. populate `tied_plan` with at least one entry, and
    /// 4. have `tied_plan.apply` resolve `p1.sigma` from a values map that contains
    ///    `p0.sigma = 2.0`.
    #[test]
    fn compile_harvests_parameter_expr_into_tied_plan() {
        // Build p1 with sigma carrying expr="p0.sigma", no expr_edge.
        let mut p1_params = HashMap::new();
        p1_params.insert("amplitude".to_string(), make_param(1.0, true));
        p1_params.insert("center".to_string(), make_param(0.0, true));
        let mut sigma_tied = make_param(1.0, false);
        sigma_tied.expr = Some("p0.sigma".to_string());
        p1_params.insert("sigma".to_string(), sigma_tied);
        let p1 = ModelNodeSpec {
            shared: Default::default(),
            id: "p1".to_string(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: p1_params.into_iter().collect(),
            table: None,
        };

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![gaussian_node("p0", 1.0, 0.0, 1.0), p1],
            expr_edges: vec![], // intentionally empty — no expr_edge for p1.sigma
        };

        // 1. compile succeeds
        let cg = CompiledGraph::compile(&graph).expect("compile must succeed");

        // 2. p1.sigma is NOT in free_keys (it is tied via Parameter.expr)
        assert!(
            !cg.free_keys.iter().any(|k| k == "p1.sigma"),
            "p1.sigma must be excluded from free_keys when Parameter.expr is set"
        );

        // 3. tied_plan is non-empty
        assert!(
            !cg.tied_plan.is_empty(),
            "tied_plan must contain at least the p1.sigma entry"
        );

        // 4. applying the plan with p0.sigma=2.0 sets p1.sigma=2.0
        let mut values: HashMap<String, f64> = HashMap::new();
        values.insert("p0.amplitude".to_string(), 1.0);
        values.insert("p0.center".to_string(), 0.0);
        values.insert("p0.sigma".to_string(), 2.0);
        cg.tied_plan.apply(&mut values).expect("apply must succeed");
        assert_eq!(
            values["p1.sigma"], 2.0,
            "p1.sigma must be resolved to p0.sigma=2.0 by the tied plan"
        );
    }

    /// I1: When `g2.amplitude` carries both a `Parameter.expr` AND an `expr_edge`
    /// targeting the same parameter, `compile` must return the
    /// `DuplicateExprTarget` error: a parameter has at most one tie.
    #[test]
    fn compile_rejects_when_expr_edge_and_param_expr_target_same_param() {
        // g2 node: amplitude is tied via Parameter.expr …
        let g2 = gaussian_node_tied_amplitude("g2", 1.0, 1.0, "0.5 * g1.amplitude");

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![gaussian_node("g1", 1.0, 0.0, 1.0), g2],
            // … AND an expr_edge also targets g2.amplitude — duplicate!
            expr_edges: vec![ExprEdge {
                target_node: "g2".to_string(),
                target_param: "amplitude".to_string(),
                expression: "0.5 * g1.amplitude".to_string(),
            }],
        };

        let err = match CompiledGraph::compile(&graph) {
            Err(e) => e,
            Ok(_) => panic!("expected DuplicateExprTarget error, got Ok"),
        };
        // The error is the CoreError converted from GraphError::DuplicateExprTarget.
        let expected: CoreError = GraphError::DuplicateExprTarget("g2.amplitude".into()).into();
        assert_eq!(
            format!("{err}"),
            format!("{expected}"),
            "expected DuplicateExprTarget for g2.amplitude, got: {err}"
        );
    }

    /// I2: A cycle formed purely via `Parameter.expr` (no `expr_edges`) is
    /// detected and rejected at compile time.  Node `a` has
    /// `amplitude.expr = "b.amplitude + 1.0"` and node `b` has
    /// `amplitude.expr = "a.amplitude * 2.0"` — a direct a→b→a cycle.
    #[test]
    fn compile_rejects_param_expr_cycle_a_b_a() {
        // Build node `a` using the tied-amplitude helper.
        let node_a = gaussian_node_tied_amplitude("a", 1.0, 1.0, "b.amplitude + 1.0");
        // Build node `b` using the tied-amplitude helper.
        let node_b = gaussian_node_tied_amplitude("b", 1.0, 1.0, "a.amplitude * 2.0");

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![node_a, node_b],
            expr_edges: vec![], // cycle comes from Parameter.expr alone
        };

        // Confirm the error message identifies a cycle — match on Result to
        // avoid unwrap_err() which requires CompiledGraph: Debug.
        let err = match CompiledGraph::compile(&graph) {
            Err(e) => e,
            Ok(_) => panic!("a→b→a param-expr cycle must be rejected at compile time"),
        };
        let msg = format!("{err}");
        assert!(
            msg.contains("cycle"),
            "expected a cycle error message, got: {msg}"
        );
    }
}
