//! The free parameters of a compiled graph as the request states them, found by the indices the
//! compiler kept and never by taking a `"node.param"` key apart.

use spectrafit_graph::CompiledGraph;
use spectrafit_types::{FitGraphSpec, ParameterSpec};

use crate::error::SolverError;

/// One free parameter: its key, its name in its node, and what the request says about it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FreeParameter<'a> {
    /// `"node.param"`.
    pub key: &'a str,
    /// The name inside the node.
    pub name: &'a str,
    /// The position of its node or operator in
    /// [`parameter_sets`](FitGraphSpec::parameter_sets) of the request.
    pub node: usize,
    /// Value, bounds and scale in the request.
    pub spec: &'a ParameterSpec,
    /// Whether a stationary point of the whole fit is the best fit: the model [`is_linear`].
    /// The same for every parameter of a fit. A caller that estimates a noise level per dataset
    /// clears it, since that likelihood can have two maxima for a linear model too.
    pub convex: bool,
}

/// Whether the curve is linear in the free parameters: every free parameter, and every one tied to a
/// free one, is one its kernel names as linear
/// ([`varpro_columns`](spectrafit_models::Model::varpro_columns)), and every tie is affine. A kernel
/// that names none counts as nonlinear.
///
/// The sum of squares under given weights is convex then, so a stationary point is the best fit.
fn is_linear(cg: &CompiledGraph) -> bool {
    first_nonlinear(cg).is_none()
}

/// Whether the kernel of node `node` names its parameter at `param` as linear.
pub(crate) fn is_linear_at(cg: &CompiledGraph, (node, param): (usize, usize)) -> bool {
    let linear = cg.nodes[node].primitive.varpro_columns();
    linear.is_some_and(|columns| columns.contains(&param))
}

/// The first free or tied parameter, as `(node, parameter)`, that makes [`is_linear`] false. For
/// a tie that is not affine that is the first tied parameter. A parameter that is tied to held ones
/// only is held itself.
pub(crate) fn first_nonlinear(cg: &CompiledGraph) -> Option<(String, String)> {
    let tied = cg.tied_slots.iter().enumerate();
    let tied = tied.filter(|&(tie, _)| cg.tie_gradients.moves(tie));
    let mut moving = cg.free_slots.iter().chain(tied.map(|(_, slot)| slot));
    let bent = moving.find(|&&slot| !is_linear_at(cg, slot));
    let tie = || {
        cg.tied_slots
            .first()
            .filter(|_| !cg.tie_gradients.is_affine())
    };
    let &(node, param) = bent.or_else(tie)?;
    let entry = &cg.nodes[node];
    Some((entry.id.clone(), entry.param_names[param].clone()))
}

/// The free parameters of `cg` as `graph` states them, in `free_keys` order.
///
/// `graph` is the graph `cg` was compiled from, or one that differs from it in values and bounds only.
///
/// # Errors
/// [`SolverError::Dispatch`] naming the first free parameter `graph` does not have.
pub(crate) fn free_parameters<'a>(
    cg: &'a CompiledGraph,
    graph: &'a FitGraphSpec,
) -> Result<Vec<FreeParameter<'a>>, SolverError> {
    let slots = cg.free_keys.iter().zip(&cg.free_slots);
    let convex = is_linear(cg);
    slots
        .map(|(key, &(node, param))| {
            let entry = &cg.nodes[node];
            let name = entry.param_names[param].as_str();
            let stated = graph.parameter_set(node).filter(|(id, _)| *id == entry.id);
            stated
                .and_then(|(_, parameters)| parameters.get(name))
                .map(|spec| FreeParameter {
                    key,
                    name,
                    node,
                    spec,
                    convex,
                })
                .ok_or_else(|| {
                    SolverError::Dispatch(format!(
                        "param '{name}' not found in node '{}'",
                        entry.id
                    ))
                })
        })
        .collect()
}

/// The parameters of `graph` with these keys, for tests that need no compiled graph.
#[cfg(test)]
pub(crate) fn named<'a>(graph: &'a FitGraphSpec, keys: &'a [String]) -> Vec<FreeParameter<'a>> {
    let find = |key: &'a String| {
        let mut all = graph
            .parameter_sets()
            .enumerate()
            .flat_map(|(i, (id, all))| all.iter().map(move |(name, spec)| (i, id, name, spec)));
        all.find(|(_, id, name, _)| *key == format!("{id}.{name}"))
            .map(|(node, _, name, spec)| FreeParameter {
                key,
                name,
                node,
                spec,
                // Enough for these tests: heights are linear, the other parameters are not.
                convex: keys.iter().all(|k| k.ends_with(".amplitude")),
            })
    };
    keys.iter().filter_map(find).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use spectrafit_types::{ModelNodeSpec, ModelTypeStr};

    fn node(id: &str, value: f64) -> ModelNodeSpec {
        let spec = |value: f64, vary: bool| ParameterSpec {
            value,
            min: -1.0,
            max: 9.0,
            vary,
            expr: None,
            scale: None,
        };
        ModelNodeSpec {
            shared: Default::default(),
            id: id.into(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: [
                ("amplitude".to_string(), spec(value, true)),
                ("center".to_string(), spec(value, false)),
                ("sigma".to_string(), spec(value, true)),
            ]
            .into_iter()
            .collect(),
            table: None,
        }
    }

    fn graph(nodes: Vec<ModelNodeSpec>) -> FitGraphSpec {
        FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes,
            expr_edges: vec![],
        }
    }

    /// The nodes are declared in another order than their free parameters are numbered, and
    /// the values come from the graph asked, not from the compiled one.
    #[test]
    fn free_parameters_follow_the_keys_and_read_the_given_graph() {
        let cg = CompiledGraph::compile(&graph(vec![node("b", 2.0), node("a", 1.0)])).unwrap();
        let moved = graph(vec![node("b", 5.0), node("a", 4.0)]);
        let free = free_parameters(&cg, &moved).expect("every parameter is there");
        let got: Vec<_> = free.iter().map(|p| (p.key, p.name, p.spec.value)).collect();
        assert_eq!(
            got,
            [
                ("a.amplitude", "amplitude", 4.0),
                ("a.sigma", "sigma", 4.0),
                ("b.amplitude", "amplitude", 5.0),
                ("b.sigma", "sigma", 5.0),
            ]
        );
    }

    /// One parameter that enters nonlinearly, free or tied, in any node makes the model
    /// nonlinear, and so does a tie that is not affine.
    #[test]
    fn a_model_is_linear_only_if_everything_that_moves_is() {
        let linear = |g: &FitGraphSpec| {
            let cg = CompiledGraph::compile(g).unwrap();
            let free = free_parameters(&cg, g).unwrap();
            let first = free[0].convex;
            assert!(free.iter().all(|p| p.convex == first));
            first
        };
        let heights = || {
            let mut g = graph(vec![node("a", 1.0), node("b", 1.0)]);
            for n in &mut g.nodes {
                n.parameters.get_mut("sigma").unwrap().vary = false;
            }
            g
        };
        let tie = |name: &str, expr: &str| {
            let mut g = heights();
            g.nodes[1].parameters.get_mut(name).unwrap().expr = Some(expr.into());
            g
        };
        assert!(linear(&heights()));
        assert!(linear(&tie("amplitude", "a.amplitude * 0.5")));
        assert!(!linear(&tie("amplitude", "a.amplitude * a.amplitude")));
        assert!(!linear(&tie("center", "a.amplitude * 2")));
        // Tied to a held parameter, directly and through another tie.
        assert!(linear(&tie("center", "a.sigma * 2")));
        let mut chain = tie("center", "a.sigma * a.sigma");
        chain.nodes[1].parameters.get_mut("sigma").unwrap().expr = Some("b.center + 1".into());
        assert!(linear(&chain));
        chain.nodes[1].parameters.get_mut("center").unwrap().expr = Some("a.amplitude * 2".into());
        assert!(!linear(&chain));
        let mut moved = heights();
        moved.nodes[1].parameters.get_mut("center").unwrap().vary = true;
        assert!(!linear(&moved));
    }

    #[test]
    fn a_graph_without_the_parameter_is_an_error_that_names_it() {
        let cg = CompiledGraph::compile(&graph(vec![node("a", 1.0)])).unwrap();
        let mut other = graph(vec![node("a", 1.0)]);
        other.nodes[0].parameters.remove("sigma");
        let message = |g: &FitGraphSpec| free_parameters(&cg, g).unwrap_err().to_string();
        let text = message(&other);
        assert!(text.contains("sigma") && text.contains("'a'"), "{text}");
        assert!(message(&graph(vec![node("b", 1.0)])).contains("'a'"));
        assert!(message(&graph(vec![])).contains("'a'"));
    }
}
