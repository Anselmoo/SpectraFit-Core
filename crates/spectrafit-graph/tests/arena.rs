//! Shared parameters: written once, one free key, one column that is the sum over the places.

use std::collections::{BTreeMap, HashMap};

use spectrafit_graph::{
    evaluate, evaluate_components, jacobian, lower, to_canonical_json, validate, CompiledGraph,
};
use spectrafit_types::{
    CoreError, ExprEdge, FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec, SpecErrorKind,
    TableSpec,
};

const X: [f64; 7] = [-2.0, -0.7, 0.1, 0.4, 1.3, 2.2, 3.5];

fn free(value: f64) -> ParameterSpec {
    ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    }
}

fn peak(id: &str, amplitude: f64, center: f64) -> ModelNodeSpec {
    ModelNodeSpec {
        id: id.into(),
        model_type: ModelTypeStr::Gaussian,
        parameters: [
            ("amplitude".into(), free(amplitude)),
            ("center".into(), free(center)),
        ]
        .into(),
        dataset_index: None,
        shared: [("sigma".into(), "width".into())].into(),
        table: None,
    }
}

/// `n` gaussians with one width.
fn peaks(n: usize) -> FitGraphSpec {
    let nodes = (0..n).map(|i| peak(&format!("p{i}"), 1.0 + i as f64, 0.6 * i as f64 - 1.0));
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        schema_version: "0.2".into(),
        nodes: nodes.collect(),
        expr_edges: vec![],
        derived: BTreeMap::new(),
        parameters: [("width".into(), free(0.8))].into(),
    }
}

/// The values of `graph` by the names a caller uses.
fn values(graph: &FitGraphSpec) -> HashMap<String, f64> {
    let own = graph.nodes.iter().flat_map(|n| {
        let id = &n.id;
        let own = n.parameters.iter();
        own.map(move |(name, p)| (format!("{id}.{name}"), p.value))
    });
    let shared = graph.parameters.iter().map(|(id, p)| (id.clone(), p.value));
    own.chain(shared).collect()
}

/// The derivative of `a exp(-(x - c)^2 / 2 s^2)` over `s`.
fn by_width(x: f64, a: f64, c: f64, s: f64) -> f64 {
    let u = (x - c) / s;
    a * (-0.5 * u * u).exp() * u * u / s
}

#[test]
fn shared_param_one_column() {
    let graph = peaks(5);
    let text = serde_json::to_string(&graph).expect("JSON");
    assert_eq!(text.matches(r#""value":0.8"#).count(), 1);
    assert_eq!(text.matches(r#""sigma":"width""#).count(), 5);

    let compiled = CompiledGraph::compile(&graph).expect("compiles");
    let of_width = |key: &&String| key.ends_with(".sigma");
    assert_eq!(compiled.free_keys.iter().filter(of_width).count(), 1);
    assert_eq!(compiled.free_keys.len(), 11);

    // With the peaks held, the width is the only free parameter.
    let mut held = graph.clone();
    for node in &mut held.nodes {
        node.parameters.values_mut().for_each(|p| p.vary = false);
    }
    let compiled = CompiledGraph::compile(&held).expect("compiles");
    assert_eq!(compiled.free_keys.len(), 1);
    let at = values(&held);
    let exact = jacobian(&held, &at, &X).expect("a Jacobian");
    assert_eq!((exact.nrows(), exact.ncols()), (X.len(), 1));
    let moved = |step: f64| {
        let mut at = at.clone();
        at.insert("width".into(), 0.8 + step);
        evaluate(&held, &at, &X).expect("a curve")
    };
    let h = 1e-5;
    let (up, down) = (moved(h), moved(-h));
    for (i, &x) in X.iter().enumerate() {
        let difference = (up[i] - down[i]) / (2.0 * h);
        let closed: f64 = (0..5)
            .map(|k| by_width(x, 1.0 + k as f64, 0.6 * k as f64 - 1.0, 0.8))
            .sum();
        let got = exact[(i, 0)];
        assert!(
            (got - difference).abs() <= 1e-6 * got.abs(),
            "{got} {difference}"
        );
        assert!(
            (got - closed).abs() <= 1e-13 * closed.abs(),
            "{got} {closed}"
        );
    }
}

#[test]
fn the_shared_column_is_the_sum_over_its_nodes_bit_for_bit() {
    let graph = peaks(3);
    let shared = jacobian(&graph, &values(&graph), &X).expect("a Jacobian");
    let compiled = CompiledGraph::compile(&graph).expect("compiles");
    let column = |keys: &[String], key: &str| {
        keys.iter()
            .position(|k| k == key)
            .expect("a free parameter")
    };
    let mut alone = graph.clone();
    let width = alone.parameters.remove("width").expect("width");
    for node in &mut alone.nodes {
        node.shared.clear();
        node.parameters.insert("sigma".into(), width.clone());
    }
    let own = jacobian(&alone, &values(&alone), &X).expect("a Jacobian");
    let own_keys = CompiledGraph::compile(&alone).expect("compiles").free_keys;
    let col = column(&compiled.free_keys, "p0.sigma");
    for row in 0..X.len() {
        let parts = ["p0.sigma", "p1.sigma", "p2.sigma"].map(|k| own[(row, column(&own_keys, k))]);
        let sum = parts[0] + parts[1] + parts[2];
        assert_ne!(sum, parts[0]);
        assert_eq!(shared[(row, col)].to_bits(), sum.to_bits(), "row {row}");
    }
}

#[test]
fn an_evaluation_reads_the_shared_name_and_every_node_gets_the_value() {
    let graph = peaks(2);
    let mut at = values(&graph);
    at.insert("width".into(), 1.7);
    let parts = evaluate_components(&graph, &at, &X).expect("components");
    for (id, a, c) in [("p0", 1.0, -1.0), ("p1", 2.0, -0.4)] {
        for (&x, &got) in X.iter().zip(&parts[id]) {
            let want = a * (-0.5 * ((x - c) / 1.7_f64).powi(2)).exp();
            assert!((got - want).abs() <= 1e-15 * a, "{id} {x}");
        }
    }
}

/// A tie that is written out carries its derivative into the column of its source, too.
#[test]
fn the_jacobian_holds_the_derivative_through_a_tie() {
    let (a0, c0, a1, c1, s) = (1.0, -1.0, 2.0, -0.4, 0.8);
    let mut graph = peaks(2);
    graph.parameters.clear();
    for node in &mut graph.nodes {
        node.shared.clear();
        node.parameters.insert("sigma".into(), free(s));
    }
    graph.expr_edges.push(ExprEdge {
        target_node: "p1".into(),
        target_param: "sigma".into(),
        expression: "2 * p0.sigma".into(),
    });
    let found = jacobian(&graph, &values(&graph), &X).expect("a Jacobian");
    let compiled = CompiledGraph::compile(&graph).expect("compiles");
    let column = compiled.free_keys.iter().position(|k| k == "p0.sigma");
    let column = column.expect("a free width");
    for (i, &x) in X.iter().enumerate() {
        let want = by_width(x, a0, c0, s) + 2.0 * by_width(x, a1, c1, 2.0 * s);
        let got = found[(i, column)];
        assert!(
            (got - want).abs() <= 1e-13 * want.abs(),
            "{x}: {got} {want}"
        );
    }
}

#[test]
fn the_jacobian_refuses_a_tie_without_a_value_or_without_a_derivative() {
    let at_tie = |expression: &str| {
        let mut graph = peaks(2);
        graph.nodes[1].parameters.insert("center".into(), free(0.0));
        graph.expr_edges.push(ExprEdge {
            target_node: "p1".into(),
            target_param: "center".into(),
            expression: expression.into(),
        });
        let at = values(&graph);
        (
            evaluate(&graph, &at, &X),
            jacobian(&graph, &at, &X).expect_err("no Jacobian"),
        )
    };
    // The center of p0 is -1, so both expressions are at their singular point.
    let (curve, error) = at_tie("1 / (p0.center + 1)");
    assert!(curve.is_err());
    let CoreError::Spec { kind, .. } = &error else {
        panic!("{error:?}")
    };
    assert_eq!(*kind, SpecErrorKind::TieEvaluationFailed);

    let (curve, error) = at_tie("sqrt(p0.center + 1)");
    assert!(curve.is_ok());
    assert!(matches!(error, CoreError::Eval(_)), "{error:?}");
    let text = error.to_string();
    assert!(text.contains("'p1.center' has no derivative"), "{text}");
}

/// The caller knows the shared parameter by its name, not by the place that holds it.
#[test]
fn a_missing_shared_value_is_reported_by_its_name() {
    let graph = peaks(2);
    let mut at = values(&graph);
    at.remove("width");
    let errors = [
        evaluate(&graph, &at, &X).map(drop),
        evaluate_components(&graph, &at, &X).map(drop),
        jacobian(&graph, &at, &X).map(drop),
    ];
    for error in errors {
        let text = error.expect_err("a value is missing").to_string();
        assert!(text.contains("missing parameter key 'width'"), "{text}");
        assert!(!text.contains("sigma"), "{text}");
    }
    // The value of a tied one comes from its expression, so none is asked for.
    let mut tied = graph.clone();
    tied.parameters.get_mut("width").expect("width").expr = Some("p0.amplitude / 2".into());
    assert!(evaluate(&tied, &at, &X).is_ok());
    at.insert("p0.sigma".into(), 0.8);
    assert!(evaluate(&graph, &at, &X).is_ok(), "the first place will do");
}

/// Names take no part in the evaluation: the keys keep the order of the places.
#[test]
fn the_name_of_a_shared_parameter_moves_nothing() {
    let graph = peaks(4);
    let mut renamed = graph.clone();
    let width = renamed.parameters.remove("width").expect("width");
    renamed.parameters.insert("AAA".into(), width);
    for node in &mut renamed.nodes {
        node.shared.insert("sigma".into(), "AAA".into());
    }
    let keys = |g| CompiledGraph::compile(g).expect("compiles").free_keys;
    assert_eq!(keys(&graph), keys(&renamed));
    let of = |g: &FitGraphSpec| jacobian(g, &values(g), &X).expect("a Jacobian");
    assert_eq!(of(&graph), of(&renamed));
}

/// A held constant of a model can be shared; one that varies is refused.
#[test]
fn a_shared_constant_is_copied() {
    let background = |id: &str| {
        let own = ["c0", "c1", "c2"].map(|n| (n.to_string(), free(1.0)));
        ModelNodeSpec {
            id: id.into(),
            model_type: ModelTypeStr::Polynomial2,
            parameters: own.into(),
            dataset_index: None,
            shared: [("x0".into(), "origin".into())].into(),
            table: None,
        }
    };
    let mut graph = FitGraphSpec {
        operators: Default::default(),
        relations: Default::default(),
        schema_version: "0.2".into(),
        nodes: vec![background("a"), background("b")],
        expr_edges: vec![],
        derived: BTreeMap::new(),
        parameters: [(
            "origin".into(),
            ParameterSpec {
                vary: false,
                ..free(2.0)
            },
        )]
        .into(),
    };
    assert!(validate(&graph).is_empty());
    assert!(lower(&graph).graph().expr_edges.is_empty());
    // 1 + (3 - 2) + (3 - 2)^2, twice.
    assert_eq!(
        evaluate(&graph, &values(&graph), &[3.0]).expect("a curve"),
        [6.0]
    );
    graph.parameters.get_mut("origin").expect("origin").vary = true;
    let kinds: Vec<_> = validate(&graph).iter().map(kind).collect();
    assert_eq!(kinds, [SpecErrorKind::InvalidOption; 2]);
}

fn kind(problem: &CoreError) -> SpecErrorKind {
    match problem {
        CoreError::Spec { kind, .. } => *kind,
        other => panic!("{other:?}"),
    }
}

/// Every misuse is one problem, by its kind and place.
#[test]
fn each_misuse_of_a_shared_parameter_is_one_problem() {
    use SpecErrorKind::{
        Cycle, InvalidBounds, InvalidIdentifier, InvalidScale, InvalidSharedParameter,
        NonFiniteValue, UnknownParameter, UnknownSharedParameter,
    };
    type Change = fn(&mut FitGraphSpec);
    let cases: [(Change, SpecErrorKind, Option<&str>, &str); 11] = [
        (
            |g| drop(g.nodes[1].shared.insert("sigma".into(), "wdth".into())),
            UnknownSharedParameter,
            Some("p1"),
            "sigma",
        ),
        (
            |g| drop(g.parameters.insert("spare".into(), free(1.0))),
            InvalidSharedParameter,
            None,
            "spare",
        ),
        (
            |g| drop(g.nodes[0].parameters.insert("sigma".into(), free(1.0))),
            InvalidSharedParameter,
            Some("p0"),
            "sigma",
        ),
        (
            |g| {
                g.expr_edges.push(ExprEdge {
                    target_node: "p0".into(),
                    target_param: "sigma".into(),
                    expression: "2 * p1.amplitude".into(),
                });
            },
            InvalidSharedParameter,
            Some("p0"),
            "sigma",
        ),
        (
            |g| drop(g.nodes[1].shared.insert("sgma".into(), "width".into())),
            UnknownParameter,
            Some("p1"),
            "sgma",
        ),
        (
            |g| g.parameters.get_mut("width").expect("width").min = 2.0,
            // The largest value is below the smallest.
            InvalidBounds,
            None,
            "width",
        ),
        (
            |g| g.parameters.get_mut("width").expect("width").value = f64::NAN,
            NonFiniteValue,
            None,
            "width",
        ),
        (
            |g| g.parameters.get_mut("width").expect("width").scale = Some(0.0),
            InvalidScale,
            None,
            "width",
        ),
        (
            |g| g.parameters.get_mut("width").expect("width").expr = Some("p1.sigma".into()),
            Cycle,
            Some("p1"),
            "sigma",
        ),
        (
            |g| {
                let width = g.parameters.remove("width").expect("width");
                g.parameters.insert("p0.sigma".into(), width);
                for n in &mut g.nodes {
                    n.shared.insert("sigma".into(), "p0_sigma".into());
                }
                g.parameters.insert("p0_sigma".into(), free(0.8));
            },
            InvalidIdentifier,
            None,
            "p0.sigma",
        ),
        (
            |g| {
                g.parameters.clear();
                g.nodes[1].shared.clear();
                g.nodes[1].parameters.insert("sigma".into(), free(1.0));
            },
            UnknownSharedParameter,
            Some("p0"),
            "sigma",
        ),
    ];
    for (i, (change, want, node, param)) in cases.into_iter().enumerate() {
        let mut graph = peaks(2);
        graph.parameters.get_mut("width").expect("width").max = 1.9;
        change(&mut graph);
        let mut problems = validate(&graph);
        // The name with a dot is also one that no node uses.
        problems.retain(|p| i != 9 || kind(p) != InvalidSharedParameter);
        let [CoreError::Spec {
            kind,
            node: n,
            param: p,
            ..
        }] = &problems[..]
        else {
            panic!("case {i}: {problems:?}");
        };
        assert_eq!(
            (*kind, n.as_deref(), p.as_deref()),
            (want, node, Some(param)),
            "case {i}"
        );
        assert!(CompiledGraph::compile(&graph).is_err(), "case {i}");
    }
}

/// The derivative of a shared parameter reaches the rows of the datasets of its nodes only.
#[test]
fn a_shared_parameter_keeps_the_datasets_of_its_nodes() {
    let mut graph = peaks(2);
    graph.nodes[0].dataset_index = Some(0);
    graph.nodes[1].dataset_index = Some(1);
    let mut compiled = CompiledGraph::compile(&graph).expect("compiles");
    compiled.dataset_offsets = vec![0, 3, 7];
    let at = lower(&graph).at_places(&values(&graph)).into_owned();
    let params: Vec<Vec<f64>> = (0..2)
        .map(|n| compiled.node_params(n, &at).expect("values"))
        .collect();
    let gradients = compiled.tie_gradients.evaluate(&at);
    let ties: Vec<_> = compiled
        .tied_slots
        .iter()
        .zip(gradients)
        .map(|(&(node, param), g)| spectrafit_graph::TieColumn {
            node,
            param,
            gradient: g.expect("a gradient"),
        })
        .collect();
    let mut rows = Vec::new();
    spectrafit_graph::jacobian_tied_into(&compiled, &params, &X, None, &ties, &mut rows)
        .expect("a Jacobian");
    let col = compiled
        .free_keys
        .iter()
        .position(|k| k == "p0.sigma")
        .expect("the width");
    for (i, &x) in X.iter().enumerate() {
        let (a, c) = if i < 3 { (1.0, -1.0) } else { (2.0, -0.4) };
        let want = by_width(x, a, c, 0.8);
        let got = rows[i * compiled.free_keys.len() + col];
        assert!(
            (got - want).abs() <= 1e-14 * want.abs().max(1e-3),
            "row {i}: {got} {want}"
        );
    }
}

#[test]
fn the_canonical_text_does_not_depend_on_the_order() {
    let mut graph = peaks(3);
    for (target, source) in [("p2", "p0"), ("p1", "p0")] {
        graph.expr_edges.push(ExprEdge {
            target_node: target.into(),
            target_param: "center".into(),
            expression: format!("{source}.center + 1"),
        });
    }
    let text = to_canonical_json(&graph).expect("a text");
    let mut other = graph.clone();
    other.nodes.reverse();
    other.expr_edges.reverse();
    assert_eq!(to_canonical_json(&other).expect("a text"), text);
    let read: FitGraphSpec = serde_json::from_str(&text).expect("a graph");
    assert_eq!(to_canonical_json(&read).expect("a text"), text);
    assert!(text.starts_with(r#"{"expr_edges":[{"expression":"p0.center + 1","target_node":"p1""#));

    let mut changed = graph.clone();
    changed.parameters.get_mut("width").expect("width").value = 0.8 + f64::EPSILON;
    assert_ne!(to_canonical_json(&changed).expect("a text"), text);

    graph.nodes[1].id = "p0".into();
    assert!(to_canonical_json(&graph).is_err());
}

/// The canonical text of a graph with a table has the version that knows tables.
#[test]
fn the_canonical_text_of_a_table_can_be_read() {
    let mut node = peak("r", 1.0, 0.0);
    node.model_type = ModelTypeStr::Reference;
    node.parameters = ["amplitude", "shift"].map(|n| (n.into(), free(1.0))).into();
    node.shared.clear();
    node.table = Some(TableSpec {
        x: vec![0.0, 1.0],
        y: vec![2.0, 3.0],
        extrapolate: false,
    });
    let graph = FitGraphSpec {
        schema_version: "0.1".into(),
        nodes: vec![node],
        parameters: Default::default(),
        ..peaks(1)
    };
    let text = to_canonical_json(&graph).expect("a text");
    assert!(text.contains(r#""schema_version":"0.2""#), "{text}");
    assert!(
        text.contains(r#""table":{"x":[0.0,1.0],"y":[2.0,3.0]}"#),
        "{text}"
    );
    let read: FitGraphSpec = serde_json::from_str(&text).expect("a graph");
    assert_eq!(to_canonical_json(&read).expect("a text"), text);
}
