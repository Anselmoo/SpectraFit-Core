//! What a solver gets for a graph with relations.

use std::collections::HashMap;

use spectrafit_graph::{lower_relations, relation_value, validate, CompiledGraph, KeptRelation};
use spectrafit_types::{
    BoundSide, CoreError, ExprEdge, FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec,
    RelationKind, RelationSpec, SpecErrorKind,
};

const INF: f64 = f64::INFINITY;

fn parameter(value: f64, min: f64, max: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min,
        max,
        vary: true,
        expr: None,
        scale: None,
    }
}

/// One peak per entry, whose centre is `(value, min, max)`.
fn peaks(centres: &[(f64, f64, f64)], relations: Vec<RelationSpec>) -> FitGraphSpec {
    let node = |(i, &(value, min, max)): (usize, &(f64, f64, f64))| ModelNodeSpec {
        id: format!("p{i}"),
        model_type: ModelTypeStr::Gaussian,
        parameters: [
            ("amplitude".to_owned(), parameter(1.0, -INF, INF)),
            ("center".to_owned(), parameter(value, min, max)),
            ("sigma".to_owned(), parameter(1.0, 0.1, INF)),
        ]
        .into(),
        dataset_index: None,
        shared: Default::default(),
        table: None,
    };
    FitGraphSpec {
        schema_version: "0.2".into(),
        nodes: centres.iter().enumerate().map(node).collect(),
        expr_edges: vec![],
        derived: Default::default(),
        parameters: Default::default(),
        operators: Default::default(),
        relations,
    }
}

fn relation(kind: RelationKind, of: usize, to: usize, min: f64, max: f64) -> RelationSpec {
    RelationSpec {
        kind,
        parameter: format!("p{of}.center"),
        reference: format!("p{to}.center"),
        min,
        max,
        hidden: None,
    }
}

fn above(of: usize, to: usize) -> RelationSpec {
    relation(RelationKind::Gap, of, to, 0.0, INF)
}

fn refused(graph: &FitGraphSpec) -> (SpecErrorKind, String) {
    match lower_relations(graph) {
        Err(CoreError::Spec { kind, message, .. }) => (kind, message),
        other => panic!("not refused: {other:?}"),
    }
}

/// The name, value and bounds of the first hidden variable.
fn variable(graph: &FitGraphSpec) -> (String, f64, f64, f64) {
    let hidden = graph.hidden_variables().next().expect("a variable");
    let (name, p) = hidden.parameters.iter().next().expect("a parameter");
    (name.clone(), p.value, p.min, p.max)
}

/// The variables of the solver with their bounds, and the parameters that follow from them.
struct Solver {
    compiled: CompiledGraph,
    bounds: Vec<(String, f64, f64)>,
    starts: HashMap<String, f64>,
}

fn solver(graph: &FitGraphSpec) -> Solver {
    let compiled = CompiledGraph::compile(graph).expect("a graph a solver can take");
    let sets = graph.parameter_sets();
    let all: HashMap<String, ParameterSpec> = sets
        .flat_map(|(id, own)| {
            own.iter()
                .map(move |(n, p)| (format!("{id}.{n}"), p.clone()))
        })
        .collect();
    let bounds = compiled.free_keys.iter();
    let bounds = bounds.map(|key| (key.clone(), all[key].min, all[key].max));
    Solver {
        bounds: bounds.collect(),
        starts: all.iter().map(|(key, p)| (key.clone(), p.value)).collect(),
        compiled,
    }
}

/// A sequence of numbers in `[0, 1)` (xorshift64*).
struct Random(u64);

impl Random {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn between(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.unit()
    }

    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    /// A value in the bounds, on one of them in one case out of five.
    fn inside(&mut self, min: f64, max: f64) -> f64 {
        let on_bound = self.chance(0.2);
        match (min.is_finite(), max.is_finite()) {
            (true, true) if on_bound => [min, max][usize::from(self.chance(0.5))],
            (true, true) => self.between(min, max),
            (true, false) if on_bound => min,
            (true, false) => min + self.between(0.0, 8.0),
            (false, true) => max - self.between(0.0, 8.0),
            (false, false) => self.between(-8.0, 8.0),
        }
    }
}

/// Two to five centres with bounds, joined by a tree of gaps or of ratios.
fn any_graph(random: &mut Random) -> FitGraphSpec {
    let n = 2 + (random.unit() * 4.0) as usize;
    let ratios = random.chance(0.4);
    let centre = |random: &mut Random| {
        // Without a lower bound a ratio can be one of two negative values.
        let bounded = random.chance(0.7);
        let low = if ratios { 0.0 } else { -4.0 };
        let (a, b) = (random.between(low, 4.0), random.between(low, 4.0));
        let min = if bounded { a.min(b) } else { -INF };
        let max = if (bounded || !ratios) && random.chance(0.6) {
            a.max(b)
        } else {
            INF
        };
        (random.inside(min, max), min, max)
    };
    let centres: Vec<_> = (0..n).map(|_| centre(random)).collect();
    let mut relations = Vec::new();
    for i in 1..n {
        let j = (random.unit() * i as f64) as usize;
        let (of, to) = if random.chance(0.5) { (i, j) } else { (j, i) };
        relations.push(if ratios {
            let min = [0.0, random.between(0.1, 1.0)][usize::from(random.chance(0.8))];
            let max = if min > 0.0 && random.chance(0.3) {
                INF
            } else {
                min + random.between(0.1, 2.0)
            };
            relation(RelationKind::Ratio, of, to, min, max)
        } else {
            let min = [0.0, random.between(-2.0, 2.0)][usize::from(random.chance(0.5))];
            let max = [INF, min + random.between(0.1, 3.0)][usize::from(random.chance(0.3))];
            relation(RelationKind::Gap, of, to, min, max)
        });
    }
    peaks(&centres, relations)
}

fn holds(r: &RelationSpec, at: &HashMap<String, f64>) -> bool {
    let (p, q) = (at[&r.parameter], at[&r.reference]);
    let slack = 1e-13 * p.abs().max(q.abs()).max(1.0);
    match r.kind {
        RelationKind::Gap => p - q >= r.min - slack && p - q <= r.max + slack,
        RelationKind::Ratio => {
            let (p, q) = (p * q.signum(), q.abs());
            p >= r.min * q - slack && (r.max == INF || p <= r.max * q + slack)
        }
    }
}

/// Whatever a solver tries inside its bounds keeps every bound and every relation of the graph, and
/// whatever keeps them lies inside the bounds of the solver.
#[test]
fn a_solver_can_reach_all_that_the_graph_allows_and_nothing_else() {
    let mut random = Random(20_261_224);
    let (mut kept, mut refusals, mut shares, mut feasible) = (0, 0, 0, 0);
    for case in 0..4000 {
        let graph = any_graph(&mut random);
        let lowered = match lower_relations(&graph) {
            Ok(lowered) => lowered.expect("a graph with relations"),
            Err(CoreError::Spec { kind, .. }) => {
                let known = [SpecErrorKind::InvalidRelation, SpecErrorKind::RelationCycle];
                assert!(known.contains(&kind), "case {case}: {kind:?}");
                refusals += 1;
                continue;
            }
            Err(other) => panic!("case {case}: {other}"),
        };
        kept += 1;
        let problems = validate(&lowered.graph);
        assert!(problems.is_empty(), "case {case}: {problems:?}");
        let solver = solver(&lowered.graph);
        shares += solver
            .bounds
            .iter()
            .filter(|b| b.0.ends_with(".share"))
            .count();

        for draw in 0..40 {
            let mut at = solver.starts.clone();
            for (key, min, max) in &solver.bounds {
                let value = match draw {
                    0 => at[key].max(*min).min(*max),
                    _ => random.inside(*min, *max),
                };
                at.insert(key.clone(), value);
            }
            solver.compiled.tied_plan.apply_reporting(&mut at);
            for r in &graph.relations {
                assert!(holds(r, &at), "case {case}: {r:?} at {at:?}");
            }
            for node in &graph.nodes {
                let (p, value) = (
                    &node.parameters["center"],
                    at[&format!("{}.center", node.id)],
                );
                let slack = 1e-13 * value.abs().max(1.0);
                assert!(
                    value >= p.min - slack && value <= p.max + slack,
                    "case {case}: {} = {value} outside [{}, {}]",
                    node.id,
                    p.min,
                    p.max
                );
            }
        }

        for _ in 0..200 {
            let mut at = HashMap::new();
            for node in &graph.nodes {
                let p = &node.parameters["center"];
                at.insert(format!("{}.center", node.id), random.inside(p.min, p.max));
            }
            if !graph.relations.iter().all(|r| holds(r, &at)) {
                continue;
            }
            feasible += 1;
            for (key, min, max) in &solver.bounds {
                if let Some(value) = at.get(key) {
                    let slack = 1e-12 * value.abs().max(1.0);
                    assert!(
                        *value >= min - slack && *value <= max + slack,
                        "case {case}: {key} = {value} is cut off by [{min}, {max}]"
                    );
                }
            }
        }
    }
    // The sample has something of everything.
    assert!(kept > 1000 && refusals > 500, "{kept} kept, {refusals} not");
    assert!(shares > 200 && feasible > 2000, "{shares}, {feasible}");
}

#[test]
fn an_order_is_a_gap_from_zero() {
    let free = (0.0, -INF, INF);
    let graph = peaks(
        &[(1.0, free.1, free.2), (3.0, free.1, free.2)],
        vec![above(1, 0)],
    );
    let lowered = lower_relations(&graph).expect("fine").expect("a relation");
    let [edge] = &lowered.graph.expr_edges[..] else {
        panic!("one tie: {:?}", lowered.graph.expr_edges);
    };
    let target = (edge.target_node.as_str(), edge.target_param.as_str());
    assert_eq!(target, ("p1", "center"));
    assert_eq!(edge.expression, "p0.center + relation0.gap");
    assert_eq!(variable(&lowered.graph), ("gap".to_owned(), 2.0, 0.0, INF));
    let by = KeptRelation::ByVariable {
        replaced: "p1.center".into(),
        variable: "relation0.gap".into(),
        lower: Some(BoundSide::Lower),
        upper: Some(BoundSide::Upper),
    };
    assert_eq!(lowered.kept, [by]);
}

/// Two centres in one window: the lower one keeps its column, and the other is a share of the rest.
#[test]
fn an_order_in_one_window_is_a_share_of_the_rest() {
    let graph = peaks(&[(1.0, 0.0, 4.0), (2.0, 0.0, 4.0)], vec![above(1, 0)]);
    let lowered = lower_relations(&graph).expect("fine").expect("a relation");
    // (2 - 1) / (4 - 1)
    let share = ("share".to_owned(), 1.0 / 3.0, 0.0, 1.0);
    assert_eq!(variable(&lowered.graph), share);
}

/// The bound of the lowest parameter counts for those above it, so no share is needed.
#[test]
fn a_bound_is_passed_on_along_a_chain() {
    let centres = [(1.0, 1.0, INF), (2.0, -INF, INF), (3.0, 0.5, INF)];
    let graph = peaks(&centres, vec![above(1, 0), above(2, 1)]);
    let lowered = lower_relations(&graph).expect("fine").expect("relations");
    let hidden = lowered.graph.hidden_variables();
    let names: Vec<_> = hidden.flat_map(|h| h.parameters.keys().cloned()).collect();
    assert_eq!(names, ["gap", "gap"]);
}

#[test]
fn a_start_in_the_wrong_order_is_sorted() {
    let free = |value| (value, -INF, INF);
    let graph = peaks(
        &[free(5.0), free(1.0), free(3.0)],
        vec![above(1, 0), above(2, 1)],
    );
    let lowered = lower_relations(&graph).expect("fine").expect("relations");
    let solver = solver(&lowered.graph);
    let mut at = solver.starts;
    solver.compiled.tied_plan.apply_reporting(&mut at);
    let centres = ["p0", "p1", "p2"].map(|id| at[&format!("{id}.center")]);
    assert_eq!(centres, [1.0, 3.0, 5.0]);
}

#[test]
fn a_name_that_is_taken_is_not_used_for_a_variable() {
    let mut graph = peaks(&[(1.0, -INF, INF), (3.0, -INF, INF)], vec![above(1, 0)]);
    graph.nodes[0].id = "relation0".into();
    graph.relations[0].reference = "relation0.center".into();
    let lowered = lower_relations(&graph).expect("fine").expect("a relation");
    assert_eq!(
        lowered.graph.hidden_variables().next().expect("one").id,
        "relation0_"
    );
}

#[test]
fn held_and_tied_parameters() {
    let free = |value| (value, -INF, INF);
    // Both held: the relation is checked, and there is nothing to keep.
    let mut graph = peaks(&[free(1.0), free(3.0)], vec![above(1, 0)]);
    for node in &mut graph.nodes {
        node.parameters.get_mut("center").expect("a centre").vary = false;
    }
    let lowered = lower_relations(&graph).expect("fine").expect("a relation");
    assert_eq!(lowered.kept, [KeptRelation::ByBounds]);
    graph.nodes[0]
        .parameters
        .get_mut("center")
        .expect("a centre")
        .value = 4.0;
    let (kind, message) = refused(&graph);
    assert_eq!(kind, SpecErrorKind::InvalidRelation);
    assert!(message.contains("do not vary"), "{message}");

    // A tied parameter keeps its tie, and the other one follows from it.
    let mut graph = peaks(&[free(1.0), free(3.0), free(0.5)], vec![above(1, 0)]);
    let tie = |target: &str, expression: &str| ExprEdge {
        target_node: target.into(),
        target_param: "center".into(),
        expression: expression.into(),
    };
    graph.expr_edges = vec![tie("p1", "2 * p2.center")];
    let lowered = lower_relations(&graph).expect("fine").expect("a relation");
    assert_eq!(lowered.graph.expr_edges[1].target_node, "p0");
    // Two tied ones leave nothing that could give way, and so does a tie on the parameter itself.
    graph.expr_edges.push(tie("p0", "3 * p2.center"));
    assert_eq!(refused(&graph).0, SpecErrorKind::InvalidRelation);
    graph.expr_edges = vec![tie("p1", "2 * p0.center")];
    let (kind, message) = refused(&graph);
    assert_eq!(kind, SpecErrorKind::InvalidRelation);
    assert!(message.contains("a tie connects"), "{message}");
}

#[test]
fn a_circle_names_its_way() {
    let free = (0.0, -INF, INF);
    let mut graph = peaks(&[free; 3], vec![above(1, 0), above(2, 1), above(0, 2)]);
    let (kind, message) = refused(&graph);
    assert_eq!(kind, SpecErrorKind::RelationCycle);
    assert!(
        message.contains("p0.center < p1.center < p2.center < p0.center"),
        "{message}"
    );
    // An upper limit of 0 is the order the other way round.
    graph.relations = vec![above(1, 0), relation(RelationKind::Gap, 1, 0, -INF, 0.0)];
    assert_eq!(refused(&graph).0, SpecErrorKind::RelationCycle);
    // Two limits that do not contradict each other belong into one relation.
    graph.relations = vec![above(1, 0), relation(RelationKind::Gap, 1, 0, -INF, 2.0)];
    let (kind, message) = refused(&graph);
    assert_eq!(kind, SpecErrorKind::InvalidRelation);
    assert!(message.contains("leave out one"), "{message}");
}

#[test]
fn limits_that_cannot_be_used() {
    let free = (1.0, -INF, INF);
    for (kind, min, max) in [
        (RelationKind::Gap, 1.0, 1.0),
        (RelationKind::Gap, 2.0, 1.0),
        (RelationKind::Gap, f64::NAN, 1.0),
        (RelationKind::Gap, -INF, INF),
        (RelationKind::Gap, INF, INF),
        (RelationKind::Ratio, -1.0, 1.0),
        (RelationKind::Ratio, 0.0, INF),
    ] {
        let graph = peaks(&[free, free], vec![relation(kind, 1, 0, min, max)]);
        let problems = validate(&graph);
        assert_eq!(problems.len(), 1, "{kind:?} [{min}, {max}]: {problems:?}");
        assert_eq!(refused(&graph).0, SpecErrorKind::InvalidRelation);
    }
}

#[test]
fn the_value_of_a_relation() {
    assert_eq!(relation_value(RelationKind::Gap, 3.0, 5.0), -2.0);
    assert_eq!(relation_value(RelationKind::Ratio, 3.0, 4.0), 0.75);
}
