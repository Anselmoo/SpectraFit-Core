//! The key of a graph's structure: numbers take no part in it, everything else does.

use std::collections::BTreeMap;

use spectrafit_graph::{evaluate_compiled, CompiledGraph, CompiledGraphCache, TopologyKey};
use spectrafit_types::{
    CoreError, ExprEdge, FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec, SpecErrorKind,
    TableSpec,
};

/// A deterministic stream of numbers in `[0, 1)` (Lehmer, 48271 modulo 2^31 - 1).
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> f64 {
        self.0 = self.0 * 48271 % 2_147_483_647;
        self.0 as f64 / 2_147_483_647.0
    }

    /// Value, bounds, scale and `vary`, all by chance and all usable.
    fn parameter(&mut self) -> ParameterSpec {
        let value = 0.1 + self.next();
        ParameterSpec {
            value,
            min: value - self.next(),
            max: value + self.next(),
            vary: self.next() < 0.5,
            expr: None,
            scale: (self.next() < 0.5).then_some(0.5 + self.next()),
        }
    }
}

fn node(id: &str, model_type: ModelTypeStr, names: &[&str], n: &mut Numbers) -> ModelNodeSpec {
    let parameters = names.iter().map(|name| ((*name).into(), n.parameter()));
    ModelNodeSpec {
        id: id.into(),
        model_type,
        parameters: parameters.collect(),
        dataset_index: None,
        shared: BTreeMap::new(),
        table: None,
    }
}

/// Two gaussians with one width, a tied lorentzian and a line; every number by chance.
fn four_nodes(n: &mut Numbers) -> FitGraphSpec {
    let peak = ["amplitude", "center"];
    let mut nodes = vec![
        node("b", ModelTypeStr::Gaussian, &peak, n),
        node("a", ModelTypeStr::Gaussian, &peak, n),
        node(
            "c",
            ModelTypeStr::Lorentzian,
            &["amplitude", "center", "sigma"],
            n,
        ),
        node("line", ModelTypeStr::Linear, &["slope", "intercept"], n),
    ];
    for peak in &mut nodes[..2] {
        peak.shared.insert("sigma".into(), "width".into());
    }
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        schema_version: "0.2".into(),
        nodes,
        expr_edges: vec![ExprEdge {
            target_node: "c".into(),
            target_param: "center".into(),
            expression: "a.center + 1".into(),
        }],
        derived: [("ratio".into(), "a.amplitude / b.amplitude".into())].into(),
        parameters: [("width".into(), n.parameter())].into(),
    }
}

mod topology {
    use super::*;

    #[test]
    fn key_ignores_data() {
        let mut numbers = Numbers(1);
        let first = four_nodes(&mut numbers);
        let key = TopologyKey::of(&first);
        for _ in 0..20 {
            let other = four_nodes(&mut numbers);
            assert_ne!(
                other.nodes[0].parameters["center"].value,
                first.nodes[0].parameters["center"].value
            );
            assert_eq!(TopologyKey::of(&other), key);
        }

        type Change = fn(&mut FitGraphSpec);
        let changes: [(&str, Change); 10] = [
            ("model", |g| {
                g.nodes[0].model_type = ModelTypeStr::Lorentzian
            }),
            ("tie", |g| {
                g.expr_edges[0].expression = "a.center + 2".into()
            }),
            ("no tie", |g| g.expr_edges.clear()),
            ("fewer nodes", |g| drop(g.nodes.pop())),
            ("order of the nodes", |g| g.nodes.swap(0, 1)),
            ("node id", |g| g.nodes[3].id = "slope".into()),
            ("dataset", |g| g.nodes[3].dataset_index = Some(0)),
            ("derived", |g| g.derived.clear()),
            ("expression", |g| {
                let slope = g.nodes[3].parameters.get_mut("slope").expect("slope");
                slope.expr = Some("a.amplitude".into());
            }),
            ("name of a shared parameter", |g| {
                let width = g.parameters.remove("width").expect("width");
                g.parameters.insert("w".into(), width);
                for node in &mut g.nodes[..2] {
                    node.shared.insert("sigma".into(), "w".into());
                }
            }),
        ];
        for (what, change) in changes {
            let mut changed = first.clone();
            change(&mut changed);
            assert_ne!(TopologyKey::of(&changed), key, "{what}");
        }
    }
}

/// The structure of an earlier graph changes nothing about which parameters are free.
#[test]
fn a_kept_structure_gives_the_free_parameters_of_each_graph() {
    let mut numbers = Numbers(7);
    let cache = CompiledGraphCache::new();
    let mut seen = std::collections::HashSet::new();
    for _ in 0..20 {
        let graph = four_nodes(&mut numbers);
        let kept = cache.compile(&graph).expect("compiles");
        let alone = CompiledGraphCache::new().compile(&graph).expect("compiles");
        assert_eq!(kept.free_keys, alone.free_keys);
        assert_eq!(kept.free_slots, alone.free_slots);
        assert_eq!(kept.node_free_cols, alone.node_free_cols);
        assert_eq!(kept.tied_slots, alone.tied_slots);
        let width_is_free = graph.parameters["width"].vary;
        assert_eq!(kept.free_keys.contains(&"b.sigma".into()), width_is_free);
        seen.insert(kept.free_keys);
    }
    assert!(seen.len() > 10);
    assert_eq!(cache.compile_count(), 1);
}

/// Two graphs with other curves in their tables are two structures, and each gets its own curve.
#[test]
fn a_table_is_part_of_the_structure() {
    let with = |y: [f64; 3], extrapolate| {
        let names = ["amplitude", "shift"];
        let mut node = node("r", ModelTypeStr::Reference, &names, &mut Numbers(2));
        for (name, value) in [("amplitude", 1.0), ("shift", 0.0)] {
            let parameter = node.parameters.get_mut(name).expect(name);
            (parameter.value, parameter.scale) = (value, None);
            (parameter.min, parameter.max) = (f64::NEG_INFINITY, f64::INFINITY);
        }
        node.table = Some(TableSpec {
            x: vec![0.0, 1.0, 2.0],
            y: y.into(),
            extrapolate,
        });
        FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            schema_version: "0.2".into(),
            nodes: vec![node],
            expr_edges: Vec::new(),
            derived: BTreeMap::new(),
            parameters: BTreeMap::new(),
        }
    };
    let cache = CompiledGraphCache::new();
    let middle = |graph: &FitGraphSpec| {
        let compiled = cache.compile(graph).expect("compiles");
        let values = [("r.amplitude", 1.0), ("r.shift", 0.0)].map(|(k, v)| (k.to_string(), v));
        evaluate_compiled(&compiled, &values.into(), &[1.0]).expect("a value")[0]
    };
    let first = with([0.0, 3.0, 1.0], false);
    assert_eq!(middle(&first), 3.0);
    assert_eq!(middle(&with([0.0, 5.0, 1.0], false)), 5.0);
    assert_eq!(middle(&first), 3.0);
    assert_eq!(cache.compile_count(), 2);
    let key = TopologyKey::of(&first);
    assert_ne!(TopologyKey::of(&with([0.0, 3.0, 1.0], true)), key);
    let mut wider = first.clone();
    wider.nodes[0].table.as_mut().expect("a table").x[2] = 3.0;
    assert_ne!(TopologyKey::of(&wider), key);
}

/// A wrong number is refused by name also when the structure is known.
#[test]
fn a_kept_structure_does_not_hide_a_wrong_number() {
    use SpecErrorKind::{InvalidBounds, InvalidScale, NonFiniteValue};
    let mut graph = four_nodes(&mut Numbers(3));
    let cache = CompiledGraphCache::new();
    cache.compile(&graph).expect("compiles");
    let good = graph.nodes[1].parameters["center"].clone();
    let wrong = [
        (
            ParameterSpec {
                value: f64::NAN,
                ..good.clone()
            },
            NonFiniteValue,
        ),
        (
            ParameterSpec {
                min: 9.0,
                max: 8.0,
                ..good.clone()
            },
            InvalidBounds,
        ),
        (
            ParameterSpec {
                scale: Some(-1.0),
                ..good
            },
            InvalidScale,
        ),
    ];
    for (p, want) in wrong {
        graph.nodes[1].parameters.insert("center".into(), p.clone());
        let Err(CoreError::Spec {
            kind, node, param, ..
        }) = cache.compile(&graph).map(|_| ())
        else {
            panic!("{want:?} is accepted");
        };
        assert_eq!(
            (kind, node.as_deref(), param.as_deref()),
            (want, Some("a"), Some("center"))
        );
        let mut shared = four_nodes(&mut Numbers(3));
        shared.parameters.insert("width".into(), p);
        assert!(cache.compile(&shared).is_err());
    }
    assert_eq!(cache.compile_count(), 1);
}

#[test]
fn a_cache_is_bounded_and_a_scope_ends_with_its_closure() {
    let outer = CompiledGraphCache::new();
    let inner = CompiledGraphCache::new();
    let mut graph = four_nodes(&mut Numbers(5));
    outer.scope(|| {
        inner
            .scope(|| CompiledGraph::compile(&graph).map(|_| ()))
            .expect("compiles");
        assert_eq!((outer.compile_count(), inner.compile_count()), (0, 1));
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            inner.scope(|| panic!("inside"))
        }));
        assert!(unwound.is_err());
        for i in 0..40 {
            graph.nodes[3].id = format!("line{i}");
            CompiledGraph::compile(&graph).expect("compiles");
        }
        assert_eq!((outer.compile_count(), inner.compile_count()), (40, 1));
        // The last ones are kept, the first ones are not.
        CompiledGraph::compile(&graph).expect("compiles");
        assert_eq!(outer.compile_count(), 40);
        graph.nodes[3].id = "line0".into();
        CompiledGraph::compile(&graph).expect("compiles");
        assert_eq!(outer.compile_count(), 41);
    });
    // A very large graph is compiled, not kept.
    let more = (0..10_000).map(|i| ModelNodeSpec {
        id: format!("node{i}"),
        ..graph.nodes[3].clone()
    });
    let more: Vec<_> = more.collect();
    graph.nodes.extend(more);
    for n in 1..=2 {
        inner.compile(&graph).expect("compiles");
        assert_eq!(inner.compile_count(), 1 + n);
    }
}
