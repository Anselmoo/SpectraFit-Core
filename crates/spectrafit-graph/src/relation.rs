//! Relations: bounds on the difference or on the ratio of two parameters.
//!
//! A solver knows bounds of single parameters and ties, so [`lower_relations`] rewrites the graph for
//! it. One of the two parameters becomes a tie on the other one and on a hidden variable, and the
//! limits of the relation are the bounds of that variable:
//!
//! - `b = a + gap` with `gap` in `[min, max]`, or `a = b - gap`;
//! - `b = ratio * a` with `ratio` in `[min, max]`, or `a = b / ratio`.
//!
//! Every step of a fit then lies inside the limits, and the Jacobian follows from the chain rule of the
//! ties. Several relations are fine as long as they form no loop: a chain of parameters keeps one of
//! them, and every other one hangs on its neighbour.
//!
//! The parameter that is replaced has no column of its own any more, so its bounds have to follow from
//! those of the other one. Where the relation sets one end of its range and its own bound the other, the
//! hidden variable is the share of that range,
//! `b = low + share * (max_b - low)` with `share` in `[0, 1]` and `low = a + min`. This is the case of two
//! centres in one window. The bounds of the parameter that stays are narrowed to the values that leave
//! room for the others. A graph for which no choice of the parameter that stays keeps
//! all bounds is refused.
//!
//! A relation to a parameter that does not vary is a bound of the other one.

use std::collections::{BTreeMap, HashMap, HashSet};

use spectrafit_types::{
    BoundSide, CoreError, ExprEdge, FitGraphSpec, HiddenVariable, ParameterSpec, RelationKind,
    RelationSpec,
};

use crate::error::GraphError;
use crate::expr::TiedPlan;
use crate::validate::{graph_ties, number_problems};

/// A graph as a solver reads it, with what became of each relation.
#[derive(Debug, Clone)]
pub struct LoweredRelations {
    /// The graph without a relation that is still to be kept: each one left has its hidden variable.
    pub graph: FitGraphSpec,
    /// One entry per relation of the graph that was given, in its order.
    pub kept: Vec<KeptRelation>,
}

/// How a solver keeps a relation.
#[derive(Debug, Clone, PartialEq)]
pub enum KeptRelation {
    /// By the bounds of the two parameters.
    ByBounds,
    /// By a hidden variable that replaces a parameter.
    ByVariable {
        /// The parameter that is a tie now, `"node.param"`.
        replaced: String,
        /// The key of the hidden variable, `"id.name"`.
        variable: String,
        /// The limit of the relation that the lower bound of the variable is, if it is one.
        lower: Option<BoundSide>,
        /// The same for the upper bound.
        upper: Option<BoundSide>,
    },
}

/// The largest and the smallest value something may have.
type Range = (f64, f64);

const EVERYTHING: Range = (f64::NEG_INFINITY, f64::INFINITY);

fn intersect(a: Range, b: Range) -> Range {
    (a.0.max(b.0), a.1.min(b.1))
}

/// A relation seen from the parameter `parent`, which stays, to the parameter `child`.
#[derive(Debug, Clone, Copy)]
struct Link {
    /// The position of the relation.
    relation: usize,
    kind: RelationKind,
    /// Whether the child is `parameter` and the parent `reference`.
    forward: bool,
    min: f64,
    max: f64,
}

/// One end of the range of a child, as a function of its parent.
#[derive(Debug, Clone, Copy, PartialEq)]
enum End {
    /// The relation sets it.
    Relation,
    /// The own bound of the child sets it.
    Bound,
    /// There is none.
    Open,
}

impl Link {
    /// The limit of the relation that gives the lower end of the child.
    fn low_side(&self) -> BoundSide {
        if self.forward {
            BoundSide::Lower
        } else {
            BoundSide::Upper
        }
    }

    fn high_side(&self) -> BoundSide {
        match self.low_side() {
            BoundSide::Lower => BoundSide::Upper,
            BoundSide::Upper => BoundSide::Lower,
        }
    }

    fn limit(&self, side: BoundSide) -> f64 {
        match side {
            BoundSide::Lower => self.min,
            BoundSide::Upper => self.max,
        }
    }

    /// Whether the relation gives the child this limit at all.
    fn has(&self, side: BoundSide) -> bool {
        match self.kind {
            RelationKind::Gap => self.limit(side).is_finite(),
            // The smallest ratio is 0, and a division by it says nothing.
            RelationKind::Ratio if self.forward => self.limit(side).is_finite(),
            RelationKind::Ratio => side == BoundSide::Upper || self.min > 0.0,
        }
    }

    /// The child at `parent` with the difference or ratio at `limit`.
    fn child(&self, parent: f64, limit: f64) -> f64 {
        match (self.kind, self.forward) {
            (RelationKind::Gap, true) => parent + limit,
            (RelationKind::Gap, false) => parent - limit,
            (RelationKind::Ratio, true) if limit == 0.0 => 0.0,
            (RelationKind::Ratio, true) => limit * parent,
            (RelationKind::Ratio, false) if limit.is_infinite() => 0.0,
            (RelationKind::Ratio, false) => parent / limit,
        }
    }

    /// The parent whose [`child`](Self::child) at `limit` is `child`.
    fn parent(&self, child: f64, limit: f64) -> f64 {
        match (self.kind, self.forward) {
            (RelationKind::Gap, true) => child - limit,
            (RelationKind::Gap, false) => child + limit,
            (RelationKind::Ratio, true) => child / limit,
            (RelationKind::Ratio, false) => child * limit,
        }
    }

    /// The parents that leave the child a value in `child`.
    fn parents_of(&self, child: Range) -> Range {
        let of = |bound: f64, side: BoundSide, none: f64| {
            let limit = self.limit(side);
            let by_zero = self.kind == RelationKind::Ratio && limit == 0.0;
            if self.has(side) && limit.is_finite() && !by_zero && bound.is_finite() {
                self.parent(bound, limit)
            } else {
                none
            }
        };
        (
            of(child.0, self.high_side(), f64::NEG_INFINITY),
            of(child.1, self.low_side(), f64::INFINITY),
        )
    }

    /// The difference or ratio of the two values.
    fn measure(&self, parent: f64, child: f64) -> f64 {
        let (parameter, reference) = if self.forward {
            (child, parent)
        } else {
            (parent, child)
        };
        relation_value(self.kind, parameter, reference)
    }

    /// Which of the relation and the bound `bound` sets the end `side` of the child for every parent in
    /// `parents`, or `None` when it depends on the parent.
    fn end(&self, parents: Range, bound: f64, lower: bool) -> Option<End> {
        let side = if lower {
            self.low_side()
        } else {
            self.high_side()
        };
        if !self.has(side) {
            return Some(if bound.is_finite() {
                End::Bound
            } else {
                End::Open
            });
        }
        if bound.is_infinite() {
            return Some(End::Relation);
        }
        let limit = self.limit(side);
        let at = [parents.0, parents.1].map(|parent| self.child(parent, limit));
        // Seen from inside the range: whether the relation is the tighter one at the worst parent.
        let (relation_always, bound_always) = if lower {
            (at[0] >= bound, at[1] <= bound)
        } else {
            (at[1] <= bound, at[0] >= bound)
        };
        match (relation_always, bound_always) {
            (true, _) => Some(End::Relation),
            (false, true) => Some(End::Bound),
            (false, false) => None,
        }
    }
}

/// The difference or the ratio.
#[must_use]
pub fn relation_value(kind: RelationKind, parameter: f64, reference: f64) -> f64 {
    match kind {
        RelationKind::Gap => parameter - reference,
        RelationKind::Ratio => parameter / reference,
    }
}

/// What the limited parameter of `relation` is in its model, for example `"center"`.
#[must_use]
pub fn limited_quantity(relation: &RelationSpec) -> &str {
    let split = relation.parameter.split_once('.');
    split.map_or(&relation.parameter, |(_, name)| name)
}

/// What a solver does with an endpoint.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Freedom {
    Free,
    Held(f64),
    Tied,
}

/// The endpoints of the relations as the graph states them.
struct Endpoints<'g> {
    specs: HashMap<String, &'g ParameterSpec>,
    tied: HashSet<String>,
}

impl<'g> Endpoints<'g> {
    fn of(graph: &'g FitGraphSpec) -> Self {
        let named: HashSet<&str> = graph
            .relations
            .iter()
            .flat_map(|r| [r.parameter.as_str(), r.reference.as_str()])
            .collect();
        let all = graph.parameter_sets().flat_map(|(id, own)| {
            let key = move |(name, spec)| (format!("{id}.{name}"), spec);
            own.iter().map(key)
        });
        let ties = graph_ties(graph).into_iter().map(|(target, _)| target);
        Self {
            specs: all.filter(|(k, _)| named.contains(k.as_str())).collect(),
            tied: ties.filter(|k| named.contains(k.as_str())).collect(),
        }
    }

    fn freedom(&self, key: &str) -> Freedom {
        match self.specs.get(key) {
            _ if self.tied.contains(key) => Freedom::Tied,
            Some(spec) if spec.vary => Freedom::Free,
            Some(spec) => Freedom::Held(spec.value),
            None => Freedom::Tied,
        }
    }

    fn range(&self, key: &str) -> Range {
        let spec = self.specs.get(key);
        spec.map_or(EVERYTHING, |spec| (spec.min, spec.max))
    }
}

/// How a relation reads in a message.
fn text(r: &RelationSpec) -> String {
    let (what, sign) = match r.kind {
        RelationKind::Gap => ("gap", '-'),
        RelationKind::Ratio => ("ratio", '/'),
    };
    format!("the {what} '{} {sign} {}'", r.parameter, r.reference)
}

fn invalid(r: &RelationSpec, why: impl std::fmt::Display) -> CoreError {
    GraphError::InvalidRelation {
        parameter: r.parameter.clone(),
        cause: format!("{} {why}", text(r)),
    }
    .into()
}

/// The limits of `r` that cannot be used.
fn limit_problem(r: &RelationSpec) -> Option<CoreError> {
    let (min, max) = (r.min, r.max);
    let why = if r.parameter == r.reference {
        "compares a parameter with itself".to_owned()
    } else if min.is_nan() || max.is_nan() {
        "needs numbers as min and max".to_owned()
    } else if min == max {
        format!("has min and max at {min:?}; a fixed gap or ratio is a tie")
    } else if min > max {
        format!("has a min ({min:?}) above its max ({max:?})")
    } else if r.kind == RelationKind::Ratio && min < 0.0 {
        "needs a min of at least 0".to_owned()
    } else if min == f64::INFINITY || max == f64::NEG_INFINITY {
        "has no finite value between min and max".to_owned()
    } else if r.kind == RelationKind::Gap && min.is_infinite() && max.is_infinite() {
        "needs a finite min or max".to_owned()
    } else if r.kind == RelationKind::Ratio && min == 0.0 && max.is_infinite() {
        "needs a min above 0 or a finite max".to_owned()
    } else {
        return None;
    };
    Some(invalid(r, why))
}

/// The first circle of parameters in which each has to lie above the one before, closed: its first
/// entry stands at the end again.
fn order_cycle(relations: &[RelationSpec]) -> Option<Vec<String>> {
    let mut above: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for r in relations.iter().filter(|r| r.kind == RelationKind::Gap) {
        let (parameter, reference) = (r.parameter.as_str(), r.reference.as_str());
        if r.min >= 0.0 {
            above.entry(reference).or_default().push(parameter);
        } else if r.max <= 0.0 {
            above.entry(parameter).or_default().push(reference);
        }
    }
    let mut done: HashSet<&str> = HashSet::new();
    for &start in above.keys() {
        // The way from `start`, with the position of the next neighbour to look at.
        let mut way: Vec<(&str, usize)> = vec![(start, 0)];
        while let Some((at, next)) = way.last_mut() {
            let neighbour = above.get(at).and_then(|all| all.get(*next)).copied();
            *next += 1;
            match neighbour {
                None => {
                    done.insert(*at);
                    way.pop();
                }
                Some(n) if done.contains(n) => {}
                Some(n) => {
                    let first = way.iter().position(|(key, _)| *key == n);
                    way.push((n, 0));
                    if let Some(first) = first {
                        return Some(way[first..].iter().map(|(k, _)| (*k).to_owned()).collect());
                    }
                }
            }
        }
    }
    None
}

/// The relations between parameters that vary, as a graph of neighbours.
struct Neighbours<'r> {
    /// The parameters in the order in which the relations name them.
    keys: Vec<&'r str>,
    links: HashMap<&'r str, Vec<(&'r str, Link)>>,
}

impl<'r> Neighbours<'r> {
    /// # Errors
    /// The first relation that closes a loop.
    fn of(relations: impl Iterator<Item = (usize, &'r RelationSpec)>) -> Result<Self, CoreError> {
        let mut found = Self {
            keys: Vec::new(),
            links: HashMap::new(),
        };
        // The parameters that are connected so far, each set under the number its members have.
        let mut set_of: HashMap<&str, usize> = HashMap::new();
        let mut sets: Vec<Vec<&str>> = Vec::new();
        for (relation, r) in relations {
            let (parameter, reference) = (r.parameter.as_str(), r.reference.as_str());
            let [one, other] = [parameter, reference].map(|key| {
                *set_of.entry(key).or_insert_with(|| {
                    sets.push(vec![key]);
                    sets.len() - 1
                })
            });
            if one == other {
                return Err(invalid(
                    r,
                    "is between parameters that other relations already connect; leave out one of them",
                ));
            }
            let (small, large) = match sets[one].len() < sets[other].len() {
                true => (one, other),
                false => (other, one),
            };
            let moved = std::mem::take(&mut sets[small]);
            set_of.extend(moved.iter().map(|key| (*key, large)));
            sets[large].extend(moved);
            let link = |forward| Link {
                relation,
                kind: r.kind,
                forward,
                min: r.min,
                max: r.max,
            };
            for (from, to, forward) in [(reference, parameter, true), (parameter, reference, false)]
            {
                if !found.links.contains_key(from) {
                    found.keys.push(from);
                }
                found
                    .links
                    .entry(from)
                    .or_default()
                    .push((to, link(forward)));
            }
        }
        Ok(found)
    }

    /// Every parameter connected with `key`, itself included.
    fn tree(&self, key: &'r str) -> Vec<&'r str> {
        let mut found = vec![key];
        let mut seen = HashSet::from([key]);
        let mut next = 0;
        while let Some(at) = found.get(next).copied() {
            next += 1;
            for (neighbour, _) in self.links.get(at).into_iter().flatten() {
                if seen.insert(*neighbour) {
                    found.push(neighbour);
                }
            }
        }
        found
    }

    /// The links of the tree of `root` away from it, each parent before its children.
    fn downwards(&self, root: &'r str) -> Vec<(&'r str, &'r str, Link)> {
        let mut links = Vec::new();
        let mut known: HashSet<usize> = HashSet::new();
        for parent in self.tree(root) {
            let of_parent = self.links.get(parent).into_iter().flatten();
            let new = of_parent.filter(|(_, link)| known.insert(link.relation));
            links.extend(new.map(|&(child, link)| (parent, child, link)));
        }
        links
    }
}

/// How a child follows from its parent.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Form {
    /// By the difference or ratio.
    Measure,
    /// By its share of the way from the limit of the relation to its own bound.
    Share { from: BoundSide, to: f64 },
    /// Not at all: its bounds keep the relation.
    Independent,
}

/// What a solver fits in place of the parameters of one tree.
struct Plan<'r> {
    root: &'r str,
    /// The range of each parameter that keeps a column.
    ranges: Vec<(&'r str, Range)>,
    children: Vec<(&'r str, &'r str, Link, Form)>,
}

/// A bound that a choice of the root cannot keep.
struct Conflict {
    relation: usize,
    why: String,
}

fn plan<'r>(
    root: &'r str,
    neighbours: &Neighbours<'r>,
    own: &HashMap<&'r str, Range>,
    tied: Option<&str>,
) -> Result<Plan<'r>, Conflict> {
    let links = neighbours.downwards(root);
    let conflict = |link: &Link, why: String| Conflict {
        relation: link.relation,
        why,
    };
    // From the leaves to the root: the values that leave room for everything below.
    let mut room = own.clone();
    for (parent, child, link) in links.iter().rev() {
        let below = room[child];
        let mut above = intersect(room[parent], link.parents_of(below));
        if link.kind == RelationKind::Ratio {
            if room[parent].0 >= 0.0 || below.0 >= 0.0 {
                above.0 = above.0.max(0.0);
                if below.1 < 0.0 {
                    let why = format!("leaves '{child}' no value below its max");
                    return Err(conflict(link, why));
                }
            } else {
                // Without the sign of the parent a limit on the ratio is no limit on the child.
                above = room[parent];
                if below != EVERYTHING {
                    let why = format!("needs a min of at least 0 for '{child}' or '{parent}'");
                    return Err(conflict(link, why));
                }
            }
        }
        if above.0 > above.1 {
            let why = format!("leaves no value between the bounds of '{parent}' and '{child}'");
            return Err(conflict(link, why));
        }
        room.insert(parent, above);
    }
    if tied == Some(root) && room[root] != EVERYTHING {
        let link = &links[0].2;
        let why = format!(
            "cannot be kept: '{root}' is tied, and a bound of the other parameter limits it"
        );
        return Err(conflict(link, why));
    }
    // From the root to the leaves: which limit sets each end.
    let mut ranges = vec![(root, room[root])];
    let mut reached: HashMap<&str, Range> = HashMap::from([(root, room[root])]);
    let mut children = Vec::new();
    for (parent, child, link) in links {
        let parents = reached[parent];
        let bounds = room[child];
        let unsigned = link.kind == RelationKind::Ratio && parents.0 < 0.0;
        let ends = if unsigned {
            // Checked above: such a child has no bounds.
            (Some(End::Relation), Some(End::Relation))
        } else {
            (
                link.end(parents, bounds.0, true),
                link.end(parents, bounds.1, false),
            )
        };
        let mixed = |side: &str| {
            let why = format!(
                "cannot be kept together with the {side} of both '{child}' and '{parent}'; leave out \
                 one of the two"
            );
            conflict(&link, why)
        };
        let form = match ends {
            (None, _) => return Err(mixed("min")),
            (_, None) => return Err(mixed("max")),
            (Some(End::Relation | End::Open), Some(End::Relation | End::Open)) => Form::Measure,
            (Some(End::Relation), Some(End::Bound)) => Form::Share {
                from: link.low_side(),
                to: bounds.1,
            },
            (Some(End::Bound), Some(End::Relation)) => Form::Share {
                from: link.high_side(),
                to: bounds.0,
            },
            (Some(End::Bound), _) | (_, Some(End::Bound)) => Form::Independent,
        };
        if form == Form::Measure
            && (link.kind, link.forward) == (RelationKind::Ratio, false)
            && link.min == 0.0
        {
            let why = format!("needs a min above 0 to give '{child}'");
            return Err(conflict(&link, why));
        }
        let within = |side: BoundSide, parent: f64, none: f64| match link.has(side) {
            true => link.child(parent, link.limit(side)),
            false => none,
        };
        let by_relation = if unsigned {
            EVERYTHING
        } else {
            (
                within(link.low_side(), parents.0, f64::NEG_INFINITY),
                within(link.high_side(), parents.1, f64::INFINITY),
            )
        };
        if form == Form::Independent {
            ranges.push((child, bounds));
        }
        reached.insert(child, intersect(bounds, by_relation));
        children.push((parent, child, link, form));
    }
    Ok(Plan {
        root,
        ranges,
        children,
    })
}

/// The parameters of a tree that is one order from the lowest to the highest, in that order.
fn as_order<'r>(root: &'r str, neighbours: &Neighbours<'r>) -> Option<Vec<&'r str>> {
    let mut above: HashMap<&str, &str> = HashMap::new();
    let mut below: HashSet<&str> = HashSet::new();
    let tree = neighbours.tree(root);
    for (parent, child, link) in neighbours.downwards(root) {
        let (parameter, reference) = if link.forward {
            (child, parent)
        } else {
            (parent, child)
        };
        let (low, high) = match link.kind {
            RelationKind::Gap if link.min >= 0.0 => (reference, parameter),
            RelationKind::Gap if link.max <= 0.0 => (parameter, reference),
            _ => return None,
        };
        if above.insert(low, high).is_some() || !below.insert(high) {
            return None;
        }
    }
    let mut order = vec![*tree.iter().find(|key| !below.contains(*key))?];
    while let Some(next) = above.get(order[order.len() - 1]) {
        order.push(next);
    }
    Some(order)
}

fn number(value: f64) -> String {
    format!("({value:?})")
}

/// The tie of a child, and the bounds and the name of its variable.
fn tie_of(parent: &str, link: &Link, form: Form, variable: &str) -> String {
    let at = |limit: f64| match (link.kind, link.forward) {
        (RelationKind::Gap, _) if limit == 0.0 => parent.to_owned(),
        (RelationKind::Gap, true) => format!("({parent} + {})", number(limit)),
        (RelationKind::Gap, false) => format!("({parent} - {})", number(limit)),
        (RelationKind::Ratio, true) if limit == 0.0 => number(0.0),
        (RelationKind::Ratio, false) if limit.is_infinite() => number(0.0),
        (RelationKind::Ratio, true) => format!("({} * {parent})", number(limit)),
        (RelationKind::Ratio, false) => format!("({parent} / {})", number(limit)),
    };
    match form {
        Form::Share { from, to } => {
            let start = at(link.limit(from));
            format!("{start} + {variable} * ({} - {start})", number(to))
        }
        Form::Measure | Form::Independent => match (link.kind, link.forward) {
            (RelationKind::Gap, true) => format!("{parent} + {variable}"),
            (RelationKind::Gap, false) => format!("{parent} - {variable}"),
            (RelationKind::Ratio, true) => format!("{variable} * {parent}"),
            (RelationKind::Ratio, false) => format!("{parent} / {variable}"),
        },
    }
}

fn clamp(value: f64, range: Range) -> f64 {
    value.max(range.0).min(range.1)
}

/// The range a relation leaves the parameter that varies beside a held one. `None` when the value of
/// the held one allows none.
fn beside_held(r: &RelationSpec, held: f64, held_is_reference: bool) -> Option<Range> {
    let (low, high) = match (r.kind, held_is_reference) {
        (RelationKind::Gap, true) => (held + r.min, held + r.max),
        (RelationKind::Gap, false) => (held - r.max, held - r.min),
        (RelationKind::Ratio, _) if held == 0.0 => return None,
        (RelationKind::Ratio, true) => (held * r.min, held * r.max),
        (RelationKind::Ratio, false) => (held / r.max, held / r.min),
    };
    Some((low.min(high), low.max(high)))
}

/// The own ranges of the parameters that vary, narrowed by the relations to held ones, and the
/// relations that are left.
type Narrowed<'r> = (HashMap<&'r str, Range>, Vec<(usize, &'r RelationSpec)>);

fn narrow<'r>(
    relations: &'r [RelationSpec],
    endpoints: &Endpoints<'_>,
) -> Result<Narrowed<'r>, CoreError> {
    let mut own: HashMap<&str, Range> = HashMap::new();
    let mut left = Vec::new();
    for (i, r) in relations.iter().enumerate() {
        let (parameter, reference) = (r.parameter.as_str(), r.reference.as_str());
        for key in [parameter, reference] {
            let range = match endpoints.freedom(key) {
                Freedom::Tied => EVERYTHING,
                Freedom::Free | Freedom::Held(_) => endpoints.range(key),
            };
            own.entry(key).or_insert(range);
        }
        let freedoms = (endpoints.freedom(parameter), endpoints.freedom(reference));
        let (free, held, held_is_reference) = match freedoms {
            (Freedom::Free | Freedom::Tied, Freedom::Free | Freedom::Tied) => {
                left.push((i, r));
                continue;
            }
            (Freedom::Held(p), Freedom::Held(q)) => {
                let value = relation_value(r.kind, p, q);
                if !(value >= r.min && value <= r.max) {
                    let why = format!("is {value:?} between two parameters that do not vary");
                    return Err(invalid(r, why));
                }
                continue;
            }
            (Freedom::Tied, _) | (_, Freedom::Tied) => {
                return Err(invalid(
                    r,
                    "is between a tied parameter and one that does not vary",
                ))
            }
            (Freedom::Held(p), _) => (reference, p, false),
            (_, Freedom::Held(q)) => (parameter, q, true),
        };
        let Some(range) = beside_held(r, held, held_is_reference) else {
            return Err(invalid(r, "has no meaning with a parameter held at 0"));
        };
        let range = intersect(own[free], range);
        if range.0 > range.1 {
            let why = format!("leaves no value between the bounds of '{free}'");
            return Err(invalid(r, why));
        }
        own.insert(free, range);
    }
    Ok((own, left))
}

/// An id that no set of parameters of `graph` has.
fn free_id(graph: &FitGraphSpec, relation: usize) -> String {
    let mut id = format!("relation{relation}");
    while graph.parameter_sets().any(|(other, _)| other == id) {
        id.push('_');
    }
    id
}

fn spec_mut<'g>(graph: &'g mut FitGraphSpec, key: &str) -> Option<&'g mut ParameterSpec> {
    let (id, name) = key.split_once('.')?;
    let mut sets = graph.parameter_sets_mut().filter(|(set, _)| *set == id);
    sets.find_map(|(_, own)| own.get_mut(name))
}

/// Rewrite `graph`, which has no shared parameters ([`lower`](crate::lower)), without relations that
/// a solver would have to know. `None` for a graph that has none.
///
/// A start that breaks an order is sorted: of the parameters of a chain the lowest value goes to the
/// one that has to be the lowest. Any other start outside the limits is moved to the nearest one.
///
/// # Errors
/// [`CoreError::Spec`] with one of the kinds `UnknownRelationParameter`, `RelationCycle` and
/// `InvalidRelation`.
pub fn lower_relations(graph: &FitGraphSpec) -> Result<Option<LoweredRelations>, CoreError> {
    if graph.relations.is_empty() {
        return Ok(None);
    }
    let relations = &graph.relations;
    let endpoints = Endpoints::of(graph);
    if let Some(problem) = relations.iter().find_map(limit_problem) {
        return Err(problem);
    }
    if let Some(circle) = order_cycle(relations) {
        return Err(GraphError::RelationCycle(circle).into());
    }
    let (own, left) = narrow(relations, &endpoints)?;
    let neighbours = Neighbours::of(left.into_iter())?;

    let mut lowered = graph.clone();
    for (key, range) in &own {
        if endpoints.freedom(key) == Freedom::Free {
            if let Some(spec) = spec_mut(&mut lowered, key) {
                (spec.min, spec.max) = *range;
            }
        }
    }
    let mut kept = vec![KeptRelation::ByBounds; relations.len()];
    let mut seen: HashSet<&str> = HashSet::new();
    for &first in &neighbours.keys {
        if seen.contains(first) {
            continue;
        }
        let tree = neighbours.tree(first);
        seen.extend(&tree);
        let is_tied = |key: &&&str| endpoints.freedom(key) == Freedom::Tied;
        let mut tied = tree.iter().filter(is_tied);
        let tied = match (tied.next(), tied.next()) {
            (Some(_), Some(second)) => {
                let links = neighbours.links[second].first();
                let relation = links.map_or(0, |(_, link)| link.relation);
                let why = "connects two tied parameters; at most one of a chain can be tied";
                return Err(invalid(&relations[relation], why));
            }
            (one, _) => one.copied(),
        };
        let roots = match tied {
            Some(root) => vec![root],
            None => tree.clone(),
        };
        // The first root without a share, else the first that keeps every limit. A graph is made only for a
        // root that is better than the one before.
        let mut best: Option<Applied> = None;
        let mut refused = None;
        for root in roots {
            let plan = match plan(root, &neighbours, &own, tied) {
                Ok(plan) => plan,
                Err(conflict) => {
                    refused.get_or_insert(conflict);
                    continue;
                }
            };
            let mut forms = plan.children.iter().map(|(.., form)| form);
            let simple = forms.all(|form| !matches!(form, Form::Share { .. }));
            if best.is_some() && !simple {
                continue;
            }
            let next = apply(&lowered, &neighbours, &plan, &endpoints);
            let ties = graph_ties(&next.graph);
            let (_, problems) = TiedPlan::analyse(ties.iter().map(|(t, e)| (t.as_str(), *e)));
            if !problems.is_empty() {
                refused.get_or_insert(Conflict {
                    relation: plan.children[0].2.relation,
                    why: "is between parameters that a tie connects already".to_owned(),
                });
                continue;
            }
            best = Some(next);
            if simple {
                break;
            }
        }
        let Some(next) = best else {
            let Some(Conflict { relation, why }) = refused else {
                continue;
            };
            return Err(invalid(&relations[relation], why));
        };
        lowered = next.graph;
        for (relation, by) in next.kept {
            kept[relation] = by;
        }
    }
    lowered.relations.retain(|r| r.hidden.is_some());
    Ok(Some(LoweredRelations {
        graph: lowered,
        kept,
    }))
}

/// A graph with the relations of one more tree kept.
struct Applied {
    graph: FitGraphSpec,
    kept: Vec<(usize, KeptRelation)>,
}

/// The starts of the parameters of a tree inside their own ranges, sorted when they break an order.
fn starts<'r>(
    root: &'r str,
    neighbours: &Neighbours<'r>,
    endpoints: &Endpoints<'_>,
) -> HashMap<&'r str, f64> {
    let start = |key: &'r str| {
        let value = endpoints.specs.get(key).map_or(0.0, |spec| spec.value);
        match endpoints.freedom(key) {
            Freedom::Tied => (key, value),
            _ => (key, clamp(value, endpoints.range(key))),
        }
    };
    let tree = neighbours.tree(root);
    let free = tree.iter().all(|k| endpoints.freedom(k) == Freedom::Free);
    let mut values: HashMap<&str, f64> = tree.into_iter().map(start).collect();
    if let Some(order) = free.then(|| as_order(root, neighbours)).flatten() {
        if order
            .windows(2)
            .any(|pair| values[pair[0]] > values[pair[1]])
        {
            let mut sorted: Vec<f64> = order.iter().map(|key| values[key]).collect();
            sorted.sort_by(f64::total_cmp);
            values = order.into_iter().zip(sorted).collect();
        }
    }
    values
}

fn apply(
    graph: &FitGraphSpec,
    neighbours: &Neighbours<'_>,
    plan: &Plan<'_>,
    endpoints: &Endpoints<'_>,
) -> Applied {
    let mut next = graph.clone();
    let mut kept = Vec::new();
    let mut at = starts(plan.root, neighbours, endpoints);
    let stated = |key: &str| endpoints.specs.get(key).map(|spec| spec.value);
    let mut moved: HashSet<&str> = HashSet::new();
    for (key, range) in &plan.ranges {
        if endpoints.freedom(key) == Freedom::Tied {
            continue;
        }
        let start = clamp(at[key], *range);
        at.insert(key, start);
        if let Some(spec) = spec_mut(&mut next, key) {
            (spec.min, spec.max) = *range;
            // A start outside the bounds stays as it is stated; the solver projects it.
            if clamp(spec.value, *range) != start {
                spec.value = start;
                moved.insert(key);
            }
        }
    }
    for &(parent, child, link, form) in &plan.children {
        if form == Form::Independent {
            continue;
        }
        let (from, value) = (at[parent], at[child]);
        let measured = link.measure(from, value);
        let (name, bounds, start, lower, upper) = match form {
            Form::Share { from: side, to } => {
                let start = link.child(from, link.limit(side));
                let share = (value - start) / (to - start);
                let share = if share.is_finite() { share } else { 0.0 };
                ("share", (0.0, 1.0), share, Some(side), None)
            }
            Form::Measure | Form::Independent => {
                let name = match link.kind {
                    RelationKind::Gap => "gap",
                    RelationKind::Ratio => "ratio",
                };
                let limits = (link.min, link.max);
                let start = if measured.is_finite() { measured } else { 1.0 };
                let sides = (Some(BoundSide::Lower), Some(BoundSide::Upper));
                (name, limits, start, sides.0, sides.1)
            }
        };
        let projected = clamp(start, bounds);
        let id = free_id(graph, link.relation);
        let variable = format!("{id}.{name}");
        let value = match form {
            Form::Share { from: side, to } => {
                let start = link.child(from, link.limit(side));
                start + projected * (to - start)
            }
            Form::Measure | Form::Independent => link.child(from, projected),
        };
        let scale = endpoints.specs.get(child).and_then(|spec| spec.scale);
        let scale = scale.filter(|_| name == "gap");
        let intended = at.insert(child, value).unwrap_or(value);
        // A start that keeps the relation stays as it is stated, to the last digit.
        let own = stated(child).map(|value| clamp(value, endpoints.range(child)));
        if projected != start || moved.contains(parent) || own != Some(intended) {
            moved.insert(child);
            if let Some(spec) = spec_mut(&mut next, child) {
                spec.value = value;
            }
        }
        let hidden = ParameterSpec {
            value: projected,
            min: bounds.0,
            max: bounds.1,
            vary: true,
            expr: None,
            scale,
        };
        let expression = tie_of(parent, &link, form, &variable);
        if let Some((target_node, target_param)) = child.split_once('.') {
            next.expr_edges.push(ExprEdge {
                target_node: target_node.to_owned(),
                target_param: target_param.to_owned(),
                expression,
            });
        }
        next.relations[link.relation].hidden = Some(HiddenVariable {
            id,
            parameters: BTreeMap::from([(name.to_owned(), hidden)]),
        });
        kept.push((
            link.relation,
            KeptRelation::ByVariable {
                replaced: child.to_owned(),
                variable,
                lower,
                upper,
            },
        ));
    }
    Applied { graph: next, kept }
}

/// What is wrong with the relations of `graph`, which has no shared parameters. `names` are the
/// parameters it knows. A relation whose parameters have a problem of their own is left to that one.
pub(crate) fn relation_problems(
    graph: &FitGraphSpec,
    known: impl Fn(&str) -> bool,
) -> Vec<CoreError> {
    let mut problems: Vec<CoreError> = Vec::new();
    for r in &graph.relations {
        for key in [&r.parameter, &r.reference] {
            if !known(key) {
                let (parameter, relation) = (key.clone(), text(r));
                problems.push(
                    GraphError::UnknownRelationParameter {
                        parameter,
                        relation,
                    }
                    .into(),
                );
            }
        }
    }
    if problems.is_empty() && are_usable(graph) {
        problems.extend(lower_relations(graph).err());
    }
    problems
}

/// Whether the parameters of the relations are there, with numbers that can be used, and the ties
/// have an order. Whatever is wrong with them is named by the rules before.
fn are_usable(graph: &FitGraphSpec) -> bool {
    let endpoints = Endpoints::of(graph);
    let mut keys = graph
        .relations
        .iter()
        .flat_map(|r| [&r.parameter, &r.reference]);
    let numbers = keys.all(|key| {
        let spec = endpoints.specs.get(key);
        spec.is_some_and(|spec| number_problems(None, key, spec).is_empty())
    });
    let ties = graph_ties(graph);
    numbers && {
        let (_, problems) = TiedPlan::analyse(ties.iter().map(|(t, e)| (t.as_str(), *e)));
        problems.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::executor::{evaluate_components_compiled, EVALUATIONS};
    use crate::CompiledGraph;
    use spectrafit_types::{ModelNodeSpec, ModelTypeStr, SpecErrorKind};

    fn graph(relations: &[(&str, &str)]) -> FitGraphSpec {
        let own = |id: &str| ModelNodeSpec {
            id: id.to_owned(),
            model_type: ModelTypeStr::Gaussian,
            parameters: ["amplitude", "center", "sigma"]
                .map(|name| {
                    let spec = ParameterSpec {
                        value: 1.0,
                        min: f64::NEG_INFINITY,
                        max: f64::INFINITY,
                        vary: true,
                        expr: None,
                        scale: None,
                    };
                    (name.to_owned(), spec)
                })
                .into(),
            dataset_index: None,
            shared: Default::default(),
            table: None,
        };
        let above = |&(parameter, reference): &(&str, &str)| RelationSpec {
            kind: RelationKind::Gap,
            parameter: parameter.to_owned(),
            reference: reference.to_owned(),
            min: 0.0,
            max: f64::INFINITY,
            hidden: None,
        };
        FitGraphSpec {
            schema_version: "0.2".to_owned(),
            nodes: ["a", "b", "c"].map(own).into(),
            expr_edges: Vec::new(),
            derived: Default::default(),
            parameters: Default::default(),
            operators: Default::default(),
            relations: relations.iter().map(above).collect(),
        }
    }

    /// The counter counts, and it stays at 0 for relations that are refused.
    #[test]
    fn broken_relations_are_refused_without_an_evaluation() {
        let (a, b, c) = ("a.center", "b.center", "c.center");
        for (relations, kind) in [
            (vec![(b, a), (a, b)], SpecErrorKind::RelationCycle),
            (vec![(b, a), (c, b), (a, c)], SpecErrorKind::RelationCycle),
            (
                vec![(b, "d.center")],
                SpecErrorKind::UnknownRelationParameter,
            ),
            (
                vec![(b, "a.place")],
                SpecErrorKind::UnknownRelationParameter,
            ),
            (vec![(b, a), (b, a)], SpecErrorKind::InvalidRelation),
        ] {
            EVALUATIONS.with(|n| n.set(0));
            let refused = CompiledGraph::compile(&graph(&relations));
            let Err(CoreError::Spec { kind: got, .. }) = refused else {
                panic!("{relations:?} was not refused");
            };
            assert_eq!(got, kind);
            assert_eq!(EVALUATIONS.with(std::cell::Cell::get), 0);
        }
        let fine = CompiledGraph::compile(&graph(&[(b, a)])).expect("a graph");
        let sets = fine.free_keys.iter().map(|key| (key.clone(), 1.0));
        evaluate_components_compiled(&fine, &sets.collect(), &[0.0]).expect("curves");
        assert!(EVALUATIONS.with(std::cell::Cell::get) > 0);
    }
}
