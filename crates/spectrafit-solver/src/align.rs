//! Batch fit with a start for the shift of a `reference` node, found per spectrum.
//!
//! The least-squares sum over the shift of a structured curve has many minima, and a local solver
//! ends in the one next to its start. [`fit_batch_aligned`] therefore replaces the stated start of
//! one shift in every item by the shift with the smallest weighted residual sum of the curve and a constant,
//! and runs the ordinary [`crate::fit`] from there. The fit alone decides the shift, its error
//! and the verdict; the search only says where it begins.
//!
//! The search takes the model as the graph has it ([`Moving::linear`]): the height of the curve within its bounds or
//! fixed, the constant likewise, and the weights `1/σ²` of the spectrum. [`search`] has the
//! criterion and the steps.

use spectrafit_graph::CompiledGraphCache;
use spectrafit_models::reference::Table;
use spectrafit_types::{
    CoreError, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, ModelTypeStr,
    ParameterSpec, SpecErrorKind,
};

use crate::batch::{fit_item, run_within_memory, values_of_each};
use crate::global::shift_room;

mod search;

use search::{Linear, Points, Search, Unsearched, LONGEST_GRID};

/// Bounds of a number that can be anything.
const OPEN: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);

/// [`crate::fit_batch`] in which every item starts at its own shift of `node`.
///
/// `node` is a `reference` with a free `shift`, its own or a shared one. Its `amplitude`, if free, starts at the
/// factor that belongs to the shift. The factor is looked for in its bounds and above 0, so a spectrum
/// turned upside down is not matched, unless the bounds leave no factor above 0.
///
/// A spectrum on which the curve fits at no shift, such as a constant one, starts at the stated values, and so does
/// one with a value that is not finite; what is wrong with it is then the error of its fit.
///
/// # Errors
/// [`CoreError::Spec`] with kind `InvalidOption` when `node` is not such a node, and kind
/// `InvalidTable` for its table. Errors of a single fit are in its item, as in [`crate::fit_batch`].
/// An item also has the kind `InvalidOption` when its shifts cannot all be searched because the
/// range is too long for the finest structure of the curve.
pub fn fit_batch_aligned(
    graph: &FitGraphSpec,
    node: &str,
    datasets: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
) -> Result<Vec<Result<FitResultSpec, CoreError>>, CoreError> {
    let reference = Moving::of(graph, node)?;
    let cache = CompiledGraphCache::current();
    let fit_one = |(index, dataset): (usize, MeasurementSpec)| {
        let start = reference.start(graph, &dataset)?;
        let graph = start.as_ref().unwrap_or(graph);
        cache.scope(|| fit_item(graph, options, index, dataset))
    };
    Ok(if spectrafit_graph::sequential_active() {
        datasets.into_iter().enumerate().map(fit_one).collect()
    } else {
        let values = values_of_each(graph, &datasets);
        run_within_memory(datasets, &values, fit_one)
    })
}

/// The node whose shift is looked for.
struct Moving {
    /// Its position in the graph.
    node: usize,
    search: Search,
    /// Whether its table goes on outside.
    goes_on: bool,
    /// The bounds of its shift.
    bounds: (f64, f64),
    linear: Linear,
}

impl Moving {
    fn of(graph: &FitGraphSpec, id: &str) -> Result<Self, CoreError> {
        let node = graph.nodes.iter().position(|n| n.id == id);
        let found = node.and_then(|i| {
            let spec = &graph.nodes[i];
            let shift = stated(graph, i, "shift")?;
            let free = shift.vary && shift.expr.is_none() && !is_target(graph, id, "shift");
            let table = spec.table.as_ref().filter(|_| free)?;
            Some((i, table, (shift.min, shift.max)))
        });
        let Some((node, table, bounds)) = found else {
            return Err(CoreError::spec(
                SpecErrorKind::InvalidOption,
                format!("align names '{id}', which is no reference node with a free shift"),
            ));
        };
        Ok(Self {
            node,
            search: Search::new(Table::new(table)?, &table.x, &table.y),
            goes_on: table.extrapolate,
            bounds,
            linear: Linear {
                slope: slope_bounds(graph, node),
                constant: constant_bounds(graph, node),
            },
        })
    }

    /// `graph` with the start values for `data`, `None` when the search gives none.
    ///
    /// # Errors
    /// Kind `InvalidOption` for a range of shifts that cannot be searched whole.
    fn start(
        &self,
        graph: &FitGraphSpec,
        data: &MeasurementSpec,
    ) -> Result<Option<FitGraphSpec>, CoreError> {
        let Some(points) = used_points(data) else {
            return Ok(None);
        };
        let Some(room) = self.operator_room(graph, data) else {
            return Ok(None);
        };
        let ranges = [self.search.room(&points), room, self.bounds];
        let range = ranges
            .into_iter()
            .fold(OPEN, |(low, high), (l, h)| (low.max(l), high.min(h)));
        let found = self.search.find(&points, range, &self.linear);
        let found = found.map_err(|why| self.refusal(graph, why))?;
        Ok(found.and_then(|found| {
            let mut graph = graph.clone();
            let tied = is_target(&graph, &graph.nodes[self.node].id, "amplitude");
            stated_mut(&mut graph, self.node, "shift")?.value = found.shift;
            let amplitude = stated_mut(&mut graph, self.node, "amplitude")?;
            if amplitude.vary && amplitude.expr.is_none() && !tied {
                amplitude.value = found.slope.max(amplitude.min).min(amplitude.max);
            }
            Some(graph)
        }))
    }

    fn refusal(&self, graph: &FitGraphSpec, why: Unsearched) -> CoreError {
        let reason = match why {
            Unsearched::TooLong { step, length } => format!(
                "the curve needs steps of {step:.3e} over a length of {length:.3e}, and at most \
                 {:.3e} is possible; closer bounds on its shift (max_shift), or a table whose closest points \
                 lie further apart, make the search short enough",
                step * LONGEST_GRID
            ),
            Unsearched::TooMany(open) => format!(
                "a few points have nearly all the weight, and the others leave {open} places open; a \
                 mask on points that should not count, in place of a large sigma, or closer bounds on its shift \
                 (max_shift) make the search short enough"
            ),
        };
        let id = &graph.nodes[self.node].id;
        CoreError::spec(
            SpecErrorKind::InvalidOption,
            format!("align cannot search every shift of '{id}': {reason}"),
        )
    }

    /// The shifts at which the table reaches as far as the operators of `graph` read it for `data`; any
    /// without operators or with a table that goes on. `None` when there is none.
    fn operator_room(&self, graph: &FitGraphSpec, data: &MeasurementSpec) -> Option<(f64, f64)> {
        if graph.operators.is_empty() || self.goes_on {
            return Some(OPEN);
        }
        let graph = spectrafit_graph::resolve_operators(graph, &[data.x.first()?]).ok()?;
        shift_room(&graph, self.node, std::slice::from_ref(data))
    }
}

/// The used points of `data` with their σ, 1 without one. `None` for lengths that differ, and
/// where [`Points::of`] has none.
fn used_points(data: &MeasurementSpec) -> Option<Points> {
    let x = data.x.first().filter(|x| x.len() == data.y.len())?;
    let sigma = data.sigma.as_ref();
    if sigma.is_some_and(|s| s.len() != x.len()) {
        return None;
    }
    let used = |i: &usize| data.mask.as_ref().is_none_or(|m| m.get(*i) != Some(&true));
    let point = |i: usize| (x[i], data.y[i], sigma.map_or(1.0, |s| s[i]));
    Points::of((0..x.len()).filter(used).map(point).collect())
}

/// Whether a fit moves the parameter `p`, `name` of the node `id`, by itself; `None` when an expression sets it.
fn moves(graph: &FitGraphSpec, id: &str, name: &str, p: &ParameterSpec) -> Option<bool> {
    (p.expr.is_none() && !is_target(graph, id, name)).then_some(p.vary)
}

/// The bounds of the factor on the curve of `node`.
///
/// A fixed factor is its value. A free one lies in its bounds and above 0, or in its bounds alone where these
/// leave none above 0. One set by an expression can be any above 0, and so can every one under an
/// operator, which changes the height of the curve and is not applied in the search.
fn slope_bounds(graph: &FitGraphSpec, node: usize) -> (f64, f64) {
    let id = &graph.nodes[node].id;
    let above = (0.0, f64::INFINITY);
    let Some(p) = stated(graph, node, "amplitude").filter(|_| graph.operators.is_empty()) else {
        return above;
    };
    match moves(graph, id, "amplitude", p) {
        None => above,
        Some(false) => (p.value, p.value),
        Some(true) if p.max > 0.0 => (p.min.max(0.0), p.max),
        Some(true) => (p.min, p.max),
    }
}

/// The bounds of the constant beside the curve of `node`: the sum over the `constant` nodes, 0 without one.
/// It can be anything as soon as the graph has an operator, a node of another type, or a constant set
/// by an expression, because the search knows nothing else of these.
fn constant_bounds(graph: &FitGraphSpec, node: usize) -> (f64, f64) {
    if !graph.operators.is_empty() {
        return OPEN;
    }
    let others = (0..graph.nodes.len()).filter(|i| *i != node);
    let bounds = others.map(|i| {
        let spec = &graph.nodes[i];
        let p = stated(graph, i, "c").filter(|_| spec.model_type == ModelTypeStr::Constant)?;
        moves(graph, &spec.id, "c", p).map(|free| {
            if free {
                (p.min, p.max)
            } else {
                (p.value, p.value)
            }
        })
    });
    bounds.fold((0.0, 0.0), |(low, high), bounds| {
        let (l, h) = bounds.unwrap_or(OPEN);
        (low + l, high + h)
    })
}

/// The parameter `name` of the node at `node`: its own, or the shared one it uses.
fn stated<'a>(graph: &'a FitGraphSpec, node: usize, name: &str) -> Option<&'a ParameterSpec> {
    let spec = &graph.nodes[node];
    match spec.shared.get(name) {
        Some(shared) => graph.parameters.get(shared),
        None => spec.parameters.get(name),
    }
}

/// [`stated`] to write to.
fn stated_mut<'a>(
    graph: &'a mut FitGraphSpec,
    node: usize,
    name: &str,
) -> Option<&'a mut ParameterSpec> {
    let spec = &mut graph.nodes[node];
    match spec.shared.get(name) {
        Some(shared) => graph.parameters.get_mut(shared),
        None => spec.parameters.get_mut(name),
    }
}

/// Whether an `expr_edge` of `graph` sets the parameter `param` of `node`.
pub(crate) fn is_target(graph: &FitGraphSpec, node: &str, param: &str) -> bool {
    let mut edges = graph.expr_edges.iter();
    edges.any(|e| e.target_node == node && e.target_param == param)
}

#[cfg(test)]
mod tests {
    //! What the search may vary, by the parameter and by the rest of the graph.
    use super::*;
    use serde_json::{json, Value};

    /// The bounds of factor and constant for a curve `r` with this amplitude, beside other nodes.
    fn bounds(amplitude: &Value, others: Vec<Value>, more: &Value) -> [(f64, f64); 2] {
        let mut nodes = others;
        nodes.push(json!({
            "id": "r", "model_type": "reference",
            "parameters": {"amplitude": amplitude, "shift": free(None, None)},
            "table": {"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 0.0]},
        }));
        let mut graph = json!({"schema_version": "0.2", "nodes": nodes, "expr_edges": []});
        for (key, value) in more.as_object().expect("an object") {
            graph[key] = value.clone();
        }
        let graph: FitGraphSpec = serde_json::from_value(graph).expect("a graph");
        let linear = Moving::of(&graph, "r").expect("a curve").linear;
        [linear.slope, linear.constant]
    }

    fn free(min: Option<f64>, max: Option<f64>) -> Value {
        json!({"value": 1.0, "min": min, "max": max, "vary": true})
    }

    fn fixed(value: f64) -> Value {
        json!({"value": value, "min": null, "max": null, "vary": false})
    }

    fn constant(id: &str, c: &Value) -> Value {
        json!({"id": id, "model_type": "constant", "parameters": {"c": c}})
    }

    const ABOVE: (f64, f64) = (0.0, f64::INFINITY);

    #[test]
    fn the_factor_is_that_of_the_amplitude() {
        let none = json!({});
        for (amplitude, expected) in [
            (free(None, None), ABOVE),
            (free(Some(-2.0), Some(3.0)), (0.0, 3.0)),
            (free(Some(0.5), None), (0.5, f64::INFINITY)),
            (free(Some(-2.0), Some(0.0)), (-2.0, 0.0)),
            (free(Some(-2.0), Some(-1.0)), (-2.0, -1.0)),
            (fixed(2.0), (2.0, 2.0)),
            (fixed(-2.0), (-2.0, -2.0)),
        ] {
            assert_eq!(
                bounds(&amplitude, vec![], &none),
                [expected, (0.0, 0.0)],
                "{amplitude}"
            );
        }
        let edge =
            json!({"target_node": "r", "target_param": "amplitude", "expression": "2 * a.c"});
        let tied = json!({"expr_edges": [edge]});
        let others = || vec![constant("a", &fixed(1.0))];
        assert_eq!(bounds(&fixed(2.0), others(), &tied), [ABOVE, (1.0, 1.0)]);
    }

    #[test]
    fn the_constant_is_the_sum_of_the_constant_nodes() {
        let none = json!({});
        let one = fixed(1.0);
        let of = |others: Vec<Value>| bounds(&one, others, &none)[1];
        let [low, high] = [fixed(1.5), free(Some(-1.0), Some(2.0))];
        assert_eq!(
            of(vec![constant("a", &low), constant("b", &high)]),
            (0.5, 3.5)
        );
        assert_eq!(
            of(vec![constant("a", &low), constant("b", &free(None, None))]),
            OPEN
        );
        let line = json!({"id": "g", "model_type": "gaussian", "parameters":
            {"amplitude": fixed(1.0), "center": fixed(1.0), "sigma": fixed(1.0)}});
        assert_eq!(of(vec![constant("a", &low), line]), OPEN);
        let edge = json!({"target_node": "a", "target_param": "c", "expression": "2 * r.shift"});
        let tied = json!({"expr_edges": [edge]});
        assert_eq!(
            bounds(&one, vec![constant("a", &low)], &tied),
            [(1.0, 1.0), OPEN]
        );
    }

    /// An operator changes the height of the curve, so a fixed one says nothing.
    #[test]
    fn an_operator_opens_both() {
        let shirley = json!({"id": "s", "kind": "shirley", "inputs": ["r"], "energy_axis": "kinetic",
            "parameters": {"k": fixed(0.1)}});
        let more = json!({"operators": [shirley]});
        assert_eq!(bounds(&fixed(1.0), vec![], &more), [ABOVE, OPEN]);
    }
}
