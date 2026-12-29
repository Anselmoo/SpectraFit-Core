//! The structure of a graph: what stays the same when only numbers change.
//!
//! [`TopologyKey`] names it and [`Topology`] is what [`CompiledGraph`](crate::CompiledGraph) builds
//! from it: kernels, parameter names and the plan of the ties. Neither depends on a value, a
//! bound, a scale or on which parameters vary, so nothing that follows from them, such as the order of
//! the free parameters, may be kept here.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use spectrafit_models::primitive::{Primitive, Signature};
use spectrafit_types::{
    BroadenKernel, CoreError, EnergyAxis, FitGraphSpec, OperatorKind, OperatorSpec, ParameterSpec,
    TableSpec,
};

use crate::arena::lower;
use crate::error::GraphError;
use crate::expr::TiedPlan;
use crate::operators::{operator_parameters, operator_signature};
use crate::validate::{check_graph, graph_ties, node_kernel, node_primitive};

/// A parameter name with its expression, if it has one.
type Named = (String, Option<String>);

/// The structure of one node.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct NodeKey {
    id: String,
    model_type: &'static str,
    dataset_index: Option<usize>,
    parameters: Vec<Named>,
    shared: Vec<(String, String)>,
    table: Option<TableKey>,
}

/// The table of a `reference` node, by the bits of its numbers: the kernel holds the curve.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TableKey {
    x: Vec<u64>,
    y: Vec<u64>,
    extrapolate: bool,
}

impl TableKey {
    fn of(table: &TableSpec) -> Self {
        let bits = |values: &[f64]| values.iter().map(|v| v.to_bits()).collect();
        Self {
            x: bits(&table.x),
            y: bits(&table.y),
            extrapolate: table.extrapolate,
        }
    }

    fn bytes(&self) -> usize {
        (self.x.len() + self.y.len()) * size_of::<u64>()
    }
}

/// The structure of one operator. Its numbers other than parameters count too: they are checked
/// when the structure is built.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct OperatorKey {
    id: String,
    kind: OperatorKind,
    kernel: Option<BroadenKernel>,
    energy_axis: Option<EnergyAxis>,
    inputs: Vec<String>,
    table: Option<Vec<u64>>,
    table_step: Option<u64>,
    window: Option<u64>,
    parameters: Vec<Named>,
    shared: Vec<(String, String)>,
}

/// What two graphs must have in common to share a compiled structure.
///
/// Equal for graphs that differ in values, bounds, scales and `vary` only; the table of a
/// `reference` node counts, since its curve is part of the kernel. The nodes and ties are
/// in the order of the graph, because an evaluation follows it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TopologyKey {
    nodes: Vec<NodeKey>,
    /// Target node, target parameter and expression of each `expr_edge`.
    edges: Vec<[String; 3]>,
    derived: Vec<(String, String)>,
    shared: Vec<Named>,
    operators: Vec<OperatorKey>,
    /// The two parameters of each relation. Everything else about them is checked each time.
    relations: Vec<(String, String)>,
    /// The hidden variables by their id.
    hidden: Vec<(String, Vec<Named>)>,
}

fn named<'a>(parameters: impl IntoIterator<Item = (&'a String, &'a ParameterSpec)>) -> Vec<Named> {
    let names = parameters.into_iter();
    names.map(|(n, p)| (n.clone(), p.expr.clone())).collect()
}

fn pairs<'a>(map: impl IntoIterator<Item = (&'a String, &'a String)>) -> Vec<(String, String)> {
    let map = map.into_iter();
    map.map(|(k, v)| (k.clone(), v.clone())).collect()
}

impl TopologyKey {
    /// The structure of `graph`, which need not be valid.
    #[must_use]
    pub fn of(graph: &FitGraphSpec) -> Self {
        let node = |node: &spectrafit_types::ModelNodeSpec| NodeKey {
            id: node.id.clone(),
            model_type: node.model_type.as_str(),
            dataset_index: node.dataset_index,
            parameters: named(&node.parameters),
            shared: pairs(&node.shared),
            table: node.table.as_ref().map(TableKey::of),
        };
        let operator = |o: &OperatorSpec| OperatorKey {
            id: o.id.clone(),
            kind: o.kind,
            kernel: o.kernel,
            energy_axis: o.energy_axis,
            inputs: o.inputs.clone(),
            table: o
                .table
                .as_ref()
                .map(|t| t.iter().map(|v| v.to_bits()).collect()),
            table_step: o.table_step.map(f64::to_bits),
            window: o.window.map(f64::to_bits),
            parameters: named(&o.parameters),
            shared: pairs(&o.shared),
        };
        let edges = graph.expr_edges.iter().map(|e| {
            let texts = [&e.target_node, &e.target_param, &e.expression];
            texts.map(String::clone)
        });
        Self {
            nodes: graph.nodes.iter().map(node).collect(),
            edges: edges.collect(),
            derived: pairs(&graph.derived),
            shared: named(&graph.parameters),
            operators: graph.operators.iter().map(operator).collect(),
            relations: pairs(graph.relations.iter().map(|r| (&r.parameter, &r.reference))),
            hidden: graph
                .hidden_variables()
                .map(|h| (h.id.clone(), named(&h.parameters)))
                .collect(),
        }
    }

    /// The bytes of text and tables in the key, a measure of the memory of the structure.
    pub(crate) fn bytes(&self) -> usize {
        let named = |all: &[Named]| -> usize {
            let bytes = |(n, e): &Named| n.len() + e.as_ref().map_or(0, String::len);
            all.iter().map(bytes).sum()
        };
        let pairs = |all: &[(String, String)]| -> usize {
            all.iter().map(|(a, b)| a.len() + b.len()).sum()
        };
        let operators = self.operators.iter().map(|o| {
            let table = o.table.as_ref().map_or(0, |t| t.len() * size_of::<u64>());
            let inputs = o.inputs.iter().map(String::len).sum::<usize>();
            o.id.len() + inputs + table + named(&o.parameters) + pairs(&o.shared)
        });
        let nodes = self.nodes.iter();
        let edges = self.edges.iter().flatten().map(String::len);
        nodes
            .map(|n| {
                let table = n.table.as_ref().map_or(0, TableKey::bytes);
                n.id.len() + named(&n.parameters) + pairs(&n.shared) + table
            })
            .sum::<usize>()
            + operators.sum::<usize>()
            + edges.sum::<usize>()
            + pairs(&self.derived)
            + pairs(&self.relations)
            + named(&self.shared)
    }
}

/// The part of a [`NodeEntry`](crate::compiler::NodeEntry) that no number changes.
pub(crate) struct NodeStructure {
    pub(crate) primitive: Arc<Primitive>,
    pub(crate) signature: Signature,
    pub(crate) param_names: Arc<[String]>,
    /// Whether a tie sets the parameter, one entry per name.
    pub(crate) tied: Vec<bool>,
}

/// The compiled structure of the graphs with one [`TopologyKey`].
pub(crate) struct Topology {
    /// One entry per node, then one per operator and then one per hidden variable, in the order of
    /// the graph.
    pub(crate) nodes: Vec<NodeStructure>,
    /// The positions of the nodes in the order of their ids.
    pub(crate) by_id: Vec<usize>,
    pub(crate) tied_plan: Arc<TiedPlan>,
    /// `(index in nodes, position in param_names)` of each target of `tied_plan`.
    pub(crate) tied_slots: Vec<(usize, usize)>,
}

impl Topology {
    /// Check `graph` in full and build its structure.
    ///
    /// # Errors
    /// The first problem of [`check_graph`].
    pub(crate) fn build(graph: &FitGraphSpec) -> Result<Self, CoreError> {
        check_graph(graph)?;
        let arena = lower(graph);
        let graph = arena.graph();
        let ties = graph_ties(graph);
        let tied_plan = TiedPlan::build(ties.iter().map(|(t, e)| (t.as_str(), *e)))?;
        let targets: HashSet<&str> = ties.iter().map(|(target, _)| target.as_str()).collect();
        let structure = |id: &str, param_names: Arc<[String]>, primitive: Primitive| {
            let tied = |name: &String| targets.contains(format!("{id}.{name}").as_str());
            NodeStructure {
                signature: primitive.abstract_eval(),
                primitive: Arc::new(primitive),
                tied: param_names.iter().map(tied).collect(),
                param_names,
            }
        };
        let kernels = graph.nodes.iter().map(|node| {
            let names = node_kernel(node)?.param_names();
            let names = names.iter().map(|s| s.to_string()).collect();
            Ok(structure(&node.id, names, node_primitive(node)?))
        });
        let operators = graph.operators.iter().map(|spec| {
            let names = operator_parameters(spec).iter();
            let names = names.map(|&s| s.to_owned()).collect();
            let primitive = Primitive::Operator(operator_signature(spec));
            Ok(structure(&spec.id, names, primitive))
        });
        let mut nodes = kernels
            .chain(operators)
            .collect::<Result<Vec<_>, CoreError>>()?;
        // A hidden variable adds nothing at any point, whatever their number of coordinates.
        let n_dims = nodes.first().map_or(1, |node| node.signature.n_dims);
        nodes.extend(graph.hidden_variables().map(|hidden| {
            let names: Arc<[String]> = hidden.parameters.keys().cloned().collect();
            let n_params = names.len();
            let primitive = Primitive::Hidden(Signature { n_params, n_dims });
            structure(&hidden.id, names, primitive)
        }));
        let ids: Vec<&str> = graph.parameter_sets().map(|(id, _)| id).collect();
        let mut by_id: Vec<usize> = (0..nodes.len()).collect();
        by_id.sort_unstable_by_key(|&i| ids[i]);
        let tied_slots = tied_slots(graph, &nodes, &tied_plan)?;
        Ok(Self {
            nodes,
            by_id,
            tied_plan: Arc::new(tied_plan),
            tied_slots,
        })
    }
}

/// The slot of every tied parameter, in the order of `plan`.
///
/// # Errors
/// [`GraphError::MissingParamKey`] for a target that no node has, which [`check_graph`] refuses
/// before.
fn tied_slots(
    graph: &FitGraphSpec,
    nodes: &[NodeStructure],
    plan: &TiedPlan,
) -> Result<Vec<(usize, usize)>, CoreError> {
    if plan.order.is_empty() {
        return Ok(Vec::new());
    }
    let slots: HashMap<String, (usize, usize)> = graph
        .parameter_sets()
        .zip(nodes)
        .enumerate()
        .flat_map(|(n, ((id, _), structure))| {
            let names = structure.param_names.iter().enumerate();
            names.map(move |(p, name)| (format!("{id}.{name}"), (n, p)))
        })
        .collect();
    let targets = plan.order.iter().map(|tie| {
        let slot = slots.get(&tie.target).copied();
        slot.ok_or_else(|| GraphError::MissingParamKey(tie.target.clone()).into())
    });
    targets.collect()
}
