//! Shared parameters: one parameter of the graph that several nodes use.
//!
//! [`FitGraphSpec::parameters`] holds each of them once, and a node names the ones it uses in
//! `shared`. The engine below knows parameters of nodes and ties only, so [`lower`] rewrites
//! the graph for it: the first place of a shared parameter, in the order of the nodes, holds it, and
//! every other place is tied to the first. The parameter then has one free key and one column
//! of the Jacobian, the exact sum over its places, and the scope of a node on one dataset
//! applies to each place. The names of the shared parameters have no part in the
//! evaluation, so a renaming moves no digit.
//!
//! A constant of a model may not be tied. A place that is one gets a copy instead, which
//! is the same as long as the parameter is held; one that varies is refused there as
//! any varying constant.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};

use spectrafit_types::{CoreError, ExprEdge, FitGraphSpec, ParameterSpec, SpecErrorKind};

use crate::validate::number_problems;

/// A graph as the engine reads it, with the places of the shared parameters.
#[derive(Debug, Clone)]
pub struct Arena<'a> {
    graph: Cow<'a, FitGraphSpec>,
    places: BTreeMap<String, Places>,
}

/// Where a shared parameter stands.
#[derive(Debug, Clone, Default)]
struct Places {
    /// The place that holds it, once there is one that is no constant of its model.
    holder: Option<String>,
    /// All places as `"node.param"`, in the order of the nodes.
    all: Vec<String>,
}

impl Places {
    fn holder(&self) -> Option<&str> {
        self.holder
            .as_deref()
            .or(self.all.first().map(String::as_str))
    }
}

impl Arena<'_> {
    /// The graph without shared parameters: the one that was given when it has none.
    #[must_use]
    pub fn graph(&self) -> &FitGraphSpec {
        &self.graph
    }

    /// Whether the graph that was given has shared parameters.
    #[must_use]
    pub fn is_shared(&self) -> bool {
        !self.places.is_empty()
    }

    /// Each shared parameter with the key that holds it in [`graph`](Self::graph) and all its
    /// places, in the order of the names.
    pub fn shared(&self) -> impl Iterator<Item = (&str, &str, &[String])> {
        self.places
            .iter()
            .filter_map(|(id, p)| Some((id.as_str(), p.holder()?, p.all.as_slice())))
    }

    /// The names of the shared parameters by each of their places.
    #[must_use]
    pub fn names(&self) -> HashMap<&str, &str> {
        let places = self.places.iter();
        places
            .flat_map(|(id, p)| p.all.iter().map(move |key| (key.as_str(), id.as_str())))
            .collect()
    }

    /// `values` with the value of each shared parameter at all its places. It is read under
    /// its own name, or else under that of the place that holds it.
    #[must_use]
    pub fn at_places<'v>(&self, values: &'v HashMap<String, f64>) -> Cow<'v, HashMap<String, f64>> {
        if !self.is_shared() {
            return Cow::Borrowed(values);
        }
        let mut all = values.clone();
        for (id, holder, places) in self.shared() {
            if let Some(&value) = values.get(id).or_else(|| values.get(holder)) {
                all.extend(places.iter().map(|key| (key.clone(), value)));
            }
        }
        Cow::Owned(all)
    }

    /// The first shared parameter that [`at_places`](Self::at_places) finds no value for in
    /// `values`. One with an `expr` needs none: its tie sets it.
    pub(crate) fn without_value(&self, values: &HashMap<String, f64>) -> Option<&str> {
        self.shared()
            .find(|(id, holder, _)| {
                !values.contains_key(*id) && !values.contains_key(*holder) && !self.has_expr(holder)
            })
            .map(|(id, _, _)| id)
    }

    /// Whether the parameter at `key`, a `"node.param"`, has an `expr`.
    fn has_expr(&self, key: &str) -> bool {
        let Some((id, name)) = key.split_once('.') else {
            return false;
        };
        let mut sets = self.graph.parameter_sets().filter(|(node, _)| *node == id);
        sets.any(|(_, all)| all.get(name).is_some_and(|p| p.expr.is_some()))
    }
}

/// The id of every node and then of every operator with its shared parameters.
pub(crate) fn shared_names(
    graph: &FitGraphSpec,
) -> impl Iterator<Item = (&str, &BTreeMap<String, String>)> {
    let nodes = graph.nodes.iter().map(|n| (n.id.as_str(), &n.shared));
    let operators = graph.operators.iter();
    nodes.chain(operators.map(|o| (o.id.as_str(), &o.shared)))
}

/// Whether `graph` has a shared parameter or refers to one.
pub(crate) fn uses_shared(graph: &FitGraphSpec) -> bool {
    !graph.parameters.is_empty() || shared_names(graph).any(|(_, shared)| !shared.is_empty())
}

/// Rewrite `graph` without shared parameters, as described for this module.
///
/// The result keeps the order of the nodes and of the ties, the new ties last. A graph that
/// [`check_graph`](crate::check_graph) refuses is rewritten as far as it makes sense, so that the rest
/// of its problems can be listed.
#[must_use]
pub fn lower(graph: &FitGraphSpec) -> Arena<'_> {
    if !uses_shared(graph) {
        return Arena {
            graph: Cow::Borrowed(graph),
            places: BTreeMap::new(),
        };
    }
    let mut lowered = graph.clone();
    let parameters = std::mem::take(&mut lowered.parameters);
    let mut places: BTreeMap<String, Places> = BTreeMap::new();
    let mut ties = Vec::new();
    let mut shared_places = HashSet::new();
    let nodes = lowered
        .nodes
        .iter_mut()
        .map(|n| (&n.id, Some(&n.model_type), &mut n.shared, &mut n.parameters));
    let operators = lowered.operators.iter_mut();
    let operators = operators.map(|o| (&o.id, None, &mut o.shared, &mut o.parameters));
    for (node, model, shared, own_parameters) in nodes.chain(operators) {
        for (name, id) in std::mem::take(shared) {
            let key = format!("{node}.{name}");
            shared_places.insert((node.clone(), name.clone()));
            let spec = parameters.get(&id);
            let spec = spec.filter(|p| number_problems(None, &id, p).is_empty());
            let constant = model.is_some_and(|m| m.is_constant(&name));
            let place = places.entry(id).or_default();
            place.all.push(key.clone());
            let own = match (&place.holder, spec) {
                (Some(first), _) if !constant => {
                    ties.push(ExprEdge {
                        target_node: node.clone(),
                        target_param: name.clone(),
                        expression: first.clone(),
                    });
                    held(spec.map_or(1.0, |p| p.value))
                }
                (_, spec) => {
                    if !constant {
                        place.holder = Some(key);
                    }
                    spec.map_or_else(|| held(1.0), ParameterSpec::clone)
                }
            };
            own_parameters.entry(name).or_insert(own);
        }
    }
    // A tie on a shared place is refused by name, not once more as a second tie.
    let given = |e: &ExprEdge| (e.target_node.clone(), e.target_param.clone());
    lowered
        .expr_edges
        .retain(|e| !shared_places.contains(&given(e)));
    lowered.expr_edges.append(&mut ties);
    let holders: HashMap<&str, &str> = places
        .iter()
        .filter_map(|(id, p)| Some((id, p.holder()?, &p.all)))
        .flat_map(|(id, holder, all)| {
            let names = all.iter().chain([id]);
            names.map(move |name| (name.as_str(), holder))
        })
        .collect();
    for relation in &mut lowered.relations {
        for key in [&mut relation.parameter, &mut relation.reference] {
            if let Some(&holder) = holders.get(key.as_str()) {
                holder.clone_into(key);
            }
        }
    }
    Arena {
        graph: Cow::Owned(lowered),
        places,
    }
}

/// A parameter that is `value` and does not vary.
fn held(value: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary: false,
        expr: None,
        scale: None,
    }
}

/// What is wrong with the shared parameters of `graph` themselves: their numbers, one that no node
/// uses, a name that does not exist, and a place that has a value or a tie of its own too.
pub(crate) fn arena_problems(graph: &FitGraphSpec) -> Vec<CoreError> {
    let used: HashSet<&String> = shared_names(graph).flat_map(|(_, s)| s.values()).collect();
    let mut problems = Vec::new();
    for (id, spec) in &graph.parameters {
        problems.extend(number_problems(None, id, spec));
        if !used.contains(id) {
            problems.push(CoreError::Spec {
                kind: SpecErrorKind::InvalidSharedParameter,
                node: None,
                param: Some(id.clone()),
                message: format!("no node uses the shared parameter '{id}'"),
            });
        }
    }
    let tied: HashSet<(&str, &str)> = graph
        .expr_edges
        .iter()
        .map(|e| (e.target_node.as_str(), e.target_param.as_str()))
        .collect();
    for ((node, own), (_, shared)) in graph.parameter_sets().zip(shared_names(graph)) {
        for (name, id) in shared {
            let place = format!("{node}.{name}");
            let mut problem = |kind, message| {
                problems.push(CoreError::Spec {
                    kind,
                    node: Some(node.to_owned()),
                    param: Some(name.clone()),
                    message,
                });
            };
            if !graph.parameters.contains_key(id) {
                problem(
                    SpecErrorKind::UnknownSharedParameter,
                    format!("'{place}' refers to the shared parameter '{id}', which the graph does not have"),
                );
            }
            if own.contains_key(name) {
                problem(
                    SpecErrorKind::InvalidSharedParameter,
                    format!(
                        "'{place}' is the shared parameter '{id}' and has a value of its own too"
                    ),
                );
            }
            if tied.contains(&(node, name.as_str())) {
                problem(
                    SpecErrorKind::InvalidSharedParameter,
                    format!(
                        "a tie sets '{place}', which is the shared parameter '{id}': \
                         tie it with the expr of '{id}'"
                    ),
                );
            }
        }
    }
    problems
}
