//! `validate` returns every semantic problem of a graph, in a fixed order, and
//! `CompiledGraph::compile` reports the first of them.

use serde_json::{json, Value};
use spectrafit_graph::{
    check_dataset_indices, check_dimensions, check_fit_graph, check_graph, evaluate,
    evaluate_components_dataset, evaluate_dataset, validate, CompiledGraph,
};
use spectrafit_types::{CoreError, FitGraphSpec, ModelTypeStr, ParameterSpec, TableSpec};

/// `(kind, node, param)` of a specification error.
type Problem = (&'static str, Option<String>, Option<String>);

fn problem(kind: &'static str, node: &str, param: &str) -> Problem {
    (kind, Some(node.into()), Some(param.into()))
}

fn located(error: &CoreError) -> Problem {
    match error {
        CoreError::Spec { node, param, .. } => (error.kind(), node.clone(), param.clone()),
        other => panic!("not a specification error: {other}"),
    }
}

fn gaussian(id: &str) -> Value {
    let free = |value: f64| json!({"value": value, "min": null, "max": null, "vary": true});
    json!({"id": id, "model_type": "gaussian", "parameters": {
        "amplitude": free(2.0), "center": free(0.5), "sigma": free(1.0)}})
}

/// Gaussians named `ids` with the ties `(target, expression)`.
fn graph(ids: &[&str], ties: &[(&str, &str)]) -> FitGraphSpec {
    let nodes: Vec<Value> = ids.iter().map(|id| gaussian(id)).collect();
    let edges: Vec<Value> = ties
        .iter()
        .map(|(target, expression)| {
            let (node, param) = target.split_once('.').expect("node.param");
            json!({"target_node": node, "target_param": param, "expression": expression})
        })
        .collect();
    serde_json::from_value(json!({
        "schema_version": "0.1", "nodes": nodes, "expr_edges": edges
    }))
    .expect("graph")
}

fn parameter<'a>(g: &'a mut FitGraphSpec, node: usize, name: &str) -> &'a mut ParameterSpec {
    g.nodes[node].parameters.get_mut(name).expect("parameter")
}

/// Give node `node` a copy of its `amplitude` under `name`.
fn add_parameter(g: &mut FitGraphSpec, node: usize, name: &str) {
    let copy = g.nodes[node].parameters["amplitude"].clone();
    g.nodes[node].parameters.insert(name.into(), copy);
}

/// `validate` finds exactly `expected`, and `compile` and `evaluate` report
/// the first of them with the same text.
fn assert_problems(g: &FitGraphSpec, expected: &[Problem]) {
    let found = validate(g);
    assert_eq!(found.iter().map(located).collect::<Vec<_>>(), expected);
    let first = found.first().expect("a problem").to_string();
    let compiled = CompiledGraph::compile(g).err().expect("compiled");
    assert_eq!(compiled.to_string(), first);
    assert_eq!(check_graph(g).unwrap_err().to_string(), first);
    let evaluated = evaluate(g, &std::collections::HashMap::new(), &[0.0]);
    assert_eq!(evaluated.unwrap_err().to_string(), first);
}

fn assert_accepted(g: &FitGraphSpec) {
    assert_eq!(validate(g).iter().map(located).collect::<Vec<_>>(), []);
    check_graph(g).expect("no problem");
    assert!(CompiledGraph::compile(g).is_ok());
}

#[test]
fn a_parameter_the_model_does_not_have_is_refused() {
    let mut g = graph(&["g"], &[]);
    add_parameter(&mut g, 0, "bogus");
    assert_problems(&g, &[problem("unknown_parameter", "g", "bogus")]);
}

#[test]
fn the_indexed_parameters_of_gaussian_nd_are_known_and_others_are_not() {
    let mut g = graph(&["g"], &[]);
    let template = g.nodes[0].parameters["sigma"].clone();
    g.nodes[0].model_type = serde_json::from_value(json!("gaussian_nd")).expect("model");
    g.nodes[0].parameters = ["amplitude", "center_0", "center_1", "sigma_0", "sigma_1"]
        .map(|name| (name.to_string(), template.clone()))
        .into();
    assert_accepted(&g);
    add_parameter(&mut g, 0, "sigma_2");
    assert_problems(&g, &[problem("unknown_parameter", "g", "sigma_2")]);
}

#[test]
fn a_gaussian_nd_without_a_center_lacks_center_0() {
    let mut g = graph(&["g"], &[]);
    g.nodes[0].model_type = serde_json::from_value(json!("gaussian_nd")).expect("model");
    let amplitude = g.nodes[0].parameters["amplitude"].clone();
    g.nodes[0].parameters = [("sigma_0".to_string(), amplitude)].into();
    assert_problems(
        &g,
        &[
            problem("missing_parameter", "g", "center_0"),
            problem("missing_parameter", "g", "amplitude"),
        ],
    );
}

/// Unknown references, on both surfaces of a tie. Each missing name is reported once.
#[test]
fn a_tie_referring_to_nothing_is_refused_naming_the_reference() {
    for (reference, node, param) in [("a.width", "a", "width"), ("ghost.sigma", "ghost", "sigma")] {
        let expression = format!("{reference} + 2 * {reference} + a.sigma");
        let expected = [problem("unknown_tie_reference", node, param)];
        let by_edge = graph(&["a", "b"], &[("b.sigma", &expression)]);
        assert_problems(&by_edge, &expected);
        let message = validate(&by_edge)[0].to_string();
        assert!(message.contains("'b.sigma'"), "{message}");
        assert!(message.contains(&format!("'{reference}'")), "{message}");

        let mut by_expr = graph(&["a", "b"], &[]);
        parameter(&mut by_expr, 1, "sigma").expr = Some(expression);
        assert_problems(&by_expr, &expected);
    }
}

#[test]
fn a_tie_setting_nothing_is_refused_naming_the_target() {
    let g = graph(&["a"], &[("ghost.sigma", "a.sigma")]);
    assert_problems(&g, &[problem("unknown_tie_target", "ghost", "sigma")]);
    let g = graph(&["a", "b"], &[("b.width", "a.sigma")]);
    assert_problems(&g, &[problem("unknown_tie_target", "b", "width")]);
}

/// The keys of the cycle in a message ending `...: k0 -> k1 -> ... -> k0`.
fn cycle_of(error: &CoreError) -> Vec<String> {
    let message = error.to_string();
    let (_, path) = message.rsplit_once(": ").expect("a path");
    path.split(" -> ").map(str::to_owned).collect()
}

#[test]
fn a_cycle_is_refused_with_its_keys() {
    let ties = [
        ("a.sigma", "b.sigma"),
        ("b.sigma", "c.sigma"),
        ("c.sigma", "a.sigma"),
    ];
    let g = graph(&["a", "b", "c"], &ties);
    assert_problems(&g, &[problem("cycle", "a", "sigma")]);
    assert_eq!(
        cycle_of(&validate(&g)[0]),
        ["a.sigma", "b.sigma", "c.sigma", "a.sigma"]
    );
}

/// The keys leading into a cycle are not part of it.
#[test]
fn a_cycle_behind_another_tie_lists_only_the_cycle() {
    let ties = [
        ("a.sigma", "b.sigma"),
        ("b.sigma", "c.sigma"),
        ("c.sigma", "b.sigma"),
    ];
    let g = graph(&["a", "b", "c"], &ties);
    assert_problems(&g, &[problem("cycle", "b", "sigma")]);
    assert_eq!(
        cycle_of(&validate(&g)[0]),
        ["b.sigma", "c.sigma", "b.sigma"]
    );
}

#[test]
fn a_self_reference_is_a_cycle_of_two_keys() {
    let g = graph(&["a"], &[("a.sigma", "a.sigma + a.sigma")]);
    assert_problems(&g, &[problem("cycle", "a", "sigma")]);
    assert_eq!(cycle_of(&validate(&g)[0]), ["a.sigma", "a.sigma"]);
}

#[test]
fn separate_cycles_are_reported_separately() {
    let ties = [("a.sigma", "a.sigma"), ("b.center", "b.center")];
    let expected = [
        problem("cycle", "a", "sigma"),
        problem("cycle", "b", "center"),
    ];
    assert_problems(&graph(&["a", "b"], &ties), &expected);
}

#[test]
fn nodes_referring_to_each_other_through_different_parameters_are_accepted() {
    let ties = [("a.sigma", "b.sigma"), ("b.amplitude", "0.5 * a.amplitude")];
    assert_accepted(&graph(&["a", "b"], &ties));
}

/// Crossed bounds, with equal bounds as the accepted neighbour.
#[test]
fn crossed_bounds_are_refused() {
    let mut g = graph(&["g"], &[]);
    let center = parameter(&mut g, 0, "center");
    (center.min, center.max) = (0.5, 0.5);
    assert_accepted(&g);
    parameter(&mut g, 0, "center").min = 0.5_f64.next_up();
    assert_problems(&g, &[problem("invalid_bounds", "g", "center")]);
}

/// Any positive finite scale is accepted, down to the smallest subnormal.
#[test]
fn a_scale_must_be_positive_and_finite() {
    let smallest = f64::from_bits(1);
    for scale in [
        -1.0,
        -smallest,
        -0.0,
        0.0,
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
    ] {
        let mut g = graph(&["g"], &[]);
        parameter(&mut g, 0, "sigma").scale = Some(scale);
        assert_problems(&g, &[problem("invalid_scale", "g", "sigma")]);
    }
    for scale in [smallest, 1.0, f64::MAX] {
        let mut g = graph(&["g"], &[]);
        parameter(&mut g, 0, "sigma").scale = Some(scale);
        assert_accepted(&g);
    }
}

/// Fixed and tied parameters are checked too.
#[test]
fn a_value_must_be_finite() {
    for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for (vary, expr) in [(true, None), (false, None), (true, Some("g.amplitude"))] {
            let mut g = graph(&["g"], &[]);
            let sigma = parameter(&mut g, 0, "sigma");
            (sigma.value, sigma.vary) = (value, vary);
            sigma.expr = expr.map(str::to_owned);
            assert_problems(&g, &[problem("non_finite_value", "g", "sigma")]);
        }
    }
    for value in [f64::MAX, f64::MIN, 0.0] {
        let mut g = graph(&["g"], &[]);
        parameter(&mut g, 0, "sigma").value = value;
        assert_accepted(&g);
    }
}

/// The solver projects such a start onto the box.
#[test]
fn a_start_outside_its_bounds_is_accepted() {
    for start in [50.0, 10.0_f64.next_up(), -1.0] {
        let mut g = graph(&["g"], &[]);
        let center = parameter(&mut g, 0, "center");
        (center.value, center.min, center.max) = (start, 0.0, 10.0);
        assert_accepted(&g);
    }
}

#[test]
fn an_expression_that_does_not_parse_is_refused_naming_its_target() {
    for expression in ["", "a.sigma +", "sin(a.sigma)", "a.sigma $ 2", "1e"] {
        let g = graph(&["a", "b"], &[("b.sigma", expression)]);
        assert_problems(&g, &[problem("invalid_expression", "b", "sigma")]);
    }
}

/// An unknown parameter, crossed bounds and a negative scale together are exactly three problems: the bounds,
/// then the rest in node order.
#[test]
fn several_problems_are_all_reported_in_a_fixed_order() {
    let mut g = graph(&["z", "a"], &[]);
    add_parameter(&mut g, 0, "bogus");
    let center = parameter(&mut g, 0, "center");
    (center.min, center.max) = (2.0, 1.0);
    parameter(&mut g, 1, "amplitude").scale = Some(-1.0);
    let expected = [
        problem("invalid_bounds", "z", "center"),
        problem("unknown_parameter", "z", "bogus"),
        problem("invalid_scale", "a", "amplitude"),
    ];
    assert_problems(&g, &expected);
    assert_problems(&g, &expected);
}

/// The table of a straight line through the positions `x`.
fn line(x: &[f64]) -> TableSpec {
    TableSpec {
        x: x.to_vec(),
        y: x.to_vec(),
        extrapolate: false,
    }
}

/// A `reference` needs a table that can be used, another model takes none.
#[test]
fn a_table_belongs_to_a_reference() {
    let mut g = graph(&["r"], &[]);
    let refusal = |g: &FitGraphSpec, part: &str| {
        let problems = validate(g);
        assert_eq!(
            located(&problems[0]),
            ("invalid_table", Some("r".into()), None)
        );
        let message = problems[0].to_string();
        assert!(message.contains(part), "{message}");
        assert!(CompiledGraph::compile(g).is_err());
    };
    g.nodes[0].table = Some(line(&[0.0, 1.0]));
    refusal(&g, "the model 'gaussian' takes no table");
    g.nodes[0].model_type = ModelTypeStr::Reference;
    let one = g.nodes[0].parameters["center"].clone();
    g.nodes[0].parameters = ["amplitude", "shift"]
        .map(|name| (name.to_string(), one.clone()))
        .into();
    assert_accepted(&g);
    g.nodes[0].table = Some(line(&[1.0, 0.0]));
    refusal(&g, "must increase");
    g.nodes[0].table = None;
    refusal(&g, "needs a table");
}

/// One problem of every rule, in the order of the module documentation.
#[test]
fn the_rules_are_reported_in_a_fixed_order() {
    let ties = [
        ("g.sigma", "g.sigma"),
        ("g.sigma", "ghost.sigma"),
        ("g.width", "1"),
    ];
    let mut g = graph(&["g", "g", "bg", "a-b", "r"], &ties);
    g.nodes[4].table = Some(line(&[0.0, 1.0]));
    let center = parameter(&mut g, 0, "center");
    (center.min, center.max) = (2.0, 1.0);
    let free = g.nodes[0].parameters["amplitude"].clone();
    add_parameter(&mut g, 0, "bogus");
    parameter(&mut g, 1, "center").value = f64::NAN;
    parameter(&mut g, 1, "sigma").scale = Some(0.0);
    g.nodes[2].model_type = serde_json::from_value(json!("polynomial2")).expect("model");
    g.nodes[2].parameters = ["c0", "c2", "x0"]
        .map(|name| (name.to_string(), free.clone()))
        .into();
    assert_problems(
        &g,
        &[
            ("invalid_identifier", Some("a-b".into()), None),
            problem("invalid_bounds", "g", "center"),
            problem("invalid_option", "bg", "x0"),
            ("duplicate_node_id", Some("g".into()), None),
            problem("duplicate_expr_target", "g", "sigma"),
            problem("cycle", "g", "sigma"),
            ("invalid_table", Some("r".into()), None),
            problem("missing_parameter", "bg", "c1"),
            problem("unknown_parameter", "g", "bogus"),
            problem("non_finite_value", "g", "center"),
            problem("invalid_scale", "g", "sigma"),
            problem("unknown_tie_reference", "ghost", "sigma"),
            problem("unknown_tie_target", "g", "width"),
        ],
    );
}

/// One mistake is one problem: a tie on a parameter the node carries though
/// its model has none, or lacks though its model needs it, adds nothing.
#[test]
fn a_tie_does_not_repeat_the_problem_of_its_parameter() {
    let ties = [("b.sigma", "a.bogus"), ("b.center", "a.sigma")];
    let mut g = graph(&["a", "b"], &ties);
    add_parameter(&mut g, 0, "bogus");
    g.nodes[0].parameters.remove("sigma");
    assert_problems(
        &g,
        &[
            problem("missing_parameter", "a", "sigma"),
            problem("unknown_parameter", "a", "bogus"),
        ],
    );
}

/// Nothing varies in an evaluation, so a free model constant is a problem for a
/// fit only.
#[test]
fn a_free_model_constant_is_refused_by_fits_only() {
    let mut g = graph(&["bg"], &[]);
    let free = g.nodes[0].parameters["amplitude"].clone();
    g.nodes[0].model_type = serde_json::from_value(json!("polynomial2")).expect("model");
    g.nodes[0].parameters = ["c0", "c1", "c2", "x0"]
        .map(|name| (name.to_string(), free.clone()))
        .into();
    let expected = problem("invalid_option", "bg", "x0");
    assert_eq!(located(&check_fit_graph(&g).unwrap_err()), expected);
    assert_eq!(
        validate(&g).iter().map(located).collect::<Vec<_>>(),
        [expected]
    );
    check_graph(&g).expect("compiles");
    let values = ["c0", "c1", "c2", "x0"].map(|name| (format!("bg.{name}"), 2.0));
    // 2 + 2·1 + 2·1² at one above x0.
    assert_eq!(evaluate(&g, &values.into(), &[3.0]).expect("values"), [6.0]);
}

/// The number of terms of a series and of knots of a spline is that of the parameters with their
/// names. Ends and knots out of order are a problem of the node.
#[test]
fn the_terms_and_constants_of_a_background_are_checked() {
    let mut g = graph(&["bg"], &[]);
    let one = g.nodes[0].parameters["amplitude"].clone();
    let mut check = |model: &str, values: &[(&str, f64)], expected: &[(&str, Option<&str>)]| {
        g.nodes[0].model_type = serde_json::from_value(json!(model)).expect("model");
        let parameter = |&(name, value): &(&str, f64)| {
            let vary = name.starts_with('c');
            let spec = ParameterSpec {
                value,
                vary,
                ..one.clone()
            };
            (name.to_string(), spec)
        };
        g.nodes[0].parameters = values.iter().map(parameter).collect();
        let expected = expected
            .iter()
            .map(|(kind, name)| (*kind, Some("bg".into()), name.map(String::from)));
        assert_eq!(
            validate(&g).iter().map(located).collect::<Vec<_>>(),
            expected.collect::<Vec<_>>(),
            "{values:?}"
        );
    };
    let (low, high) = (("x_min", 0.0), ("x_max", 2.0));
    check("chebyshev", &[("c0", 1.0), ("c1", 1.0), low, high], &[]);
    let hole = [
        ("missing_parameter", Some("c1")),
        ("unknown_parameter", Some("c2")),
    ];
    check("chebyshev", &[("c0", 1.0), ("c2", 1.0), low, high], &hole);
    let empty = [("missing_parameter", Some("c0"))];
    check("chebyshev", &[low, high], &empty);
    let order = [("invalid_option", None)];
    check("chebyshev", &[("c0", 1.0), low, ("x_max", 0.0)], &order);
    let c = ["c0", "c1", "c2", "c3"].map(|name| (name, 1.0));
    let knots = |low, high| [&c[..], &[("t0", low), ("t1", high)]].concat();
    check("bspline", &knots(0.0, 1.0), &[]);
    check("bspline", &knots(1.0, 1.0), &order);
    check("bspline", &knots(1.0, 0.0), &order);
}

/// An expression that would exhaust the stack is refused, and one just within
/// the limits works on a worker thread's 2 MiB.
#[test]
fn an_expression_too_long_or_too_deep_is_refused() {
    let sum = |terms: usize| vec!["a.sigma"; terms].join("+");
    let nested = |depth: usize| format!("{}a.sigma{}", "(".repeat(depth), ")".repeat(depth));
    let signs = |count: usize| format!("{}a.sigma", "-".repeat(count));
    for expression in [
        sum(501),
        sum(100_000),
        nested(101),
        nested(100_000),
        signs(101),
        signs(100_000),
        "1e999".into(),
    ] {
        let g = graph(&["a", "b"], &[("b.sigma", &expression)]);
        assert_problems(&g, &[problem("invalid_expression", "b", "sigma")]);
    }
    for (expression, sigma) in [(sum(500), 500.0), (nested(100), 1.0), (signs(100), 1.0)] {
        let worker = std::thread::Builder::new()
            .stack_size(2 << 20)
            .spawn(move || {
                let g = graph(&["a", "b"], &[("b.sigma", &expression)]);
                assert_accepted(&g);
                let values = ["a", "b"].iter().flat_map(|node| {
                    [("amplitude", 2.0), ("center", 0.5), ("sigma", 1.0)]
                        .map(|(name, value)| (format!("{node}.{name}"), value))
                });
                evaluate(&g, &values.collect(), &[0.5 + sigma]).expect("values")[0]
            });
        let got = worker.expect("a thread").join().expect("no overflow");
        let peak = |z: f64| 2.0 * (-0.5 * z * z).exp();
        assert!((got - peak(sigma) - peak(1.0)).abs() < 1e-12, "{got}");
    }
}

#[test]
fn bounds_without_a_finite_value_between_them_are_refused() {
    for bound in [f64::INFINITY, f64::NEG_INFINITY] {
        let mut g = graph(&["g"], &[]);
        let center = parameter(&mut g, 0, "center");
        (center.min, center.max) = (bound, bound);
        assert_problems(&g, &[problem("invalid_bounds", "g", "center")]);
    }
}

/// A name over the limit ends the list after the identifier rule: the later rules would
/// repeat it in the key of every tie. At the limit every rule runs.
#[test]
fn a_name_over_the_limit_ends_the_list() {
    for (length, stops) in [
        (spectrafit_graph::MAX_IDENTIFIER, false),
        (spectrafit_graph::MAX_IDENTIFIER + 1, true),
    ] {
        // As a node id, as a parameter name, as a tie target and as a name that is no
        // identifier either.
        let long = "n".repeat(length);
        let spaced = format!("{} ", "n".repeat(length - 1));
        for (id, name, target) in [
            (long.as_str(), "c", "k"),
            ("k", long.as_str(), "k"),
            ("k", "c", long.as_str()),
            (spaced.as_str(), "c", "k"),
        ] {
            let graph: FitGraphSpec = serde_json::from_value(serde_json::json!({
                "schema_version": "0.1",
                "nodes": [{"id": id, "model_type": "constant", "parameters": {
                    name: {"value": 1.0, "min": 2.0, "max": 1.0, "vary": false, "expr": "1 +"},
                }}],
                "expr_edges": [{"target_node": target, "target_param": "c", "expression": "1 +"}],
            }))
            .expect("graph");
            let kinds: Vec<&str> = validate(&graph).iter().map(|e| e.kind()).collect();
            let later = kinds.iter().filter(|k| **k != "invalid_identifier").count();
            assert_eq!(later == 0, stops, "{length}: {kinds:?}");
            let refused = kinds.len() > later;
            assert_eq!(refused, stops || id == spaced, "{length}: {kinds:?}");
        }
    }
}

/// The data must have the number of coordinates every node reads. The nodes are
/// compared first, then the datasets in the order given, under the index given.
#[test]
fn the_dimensions_of_nodes_and_data_must_agree() {
    let line = graph(&["a", "b"], &[]);
    let refusal = |g: &FitGraphSpec, data: &[(usize, usize)]| {
        let error = check_dimensions(g, data.iter().copied()).err()?;
        assert_eq!(located(&error).0, "dimensionality_mismatch");
        Some((located(&error).1.expect("a node"), error.to_string()))
    };
    let mismatch = |text: &str| format!("evaluation error: dimensionality mismatch: {text}");
    assert_eq!(refusal(&line, &[]), None);
    assert_eq!(refusal(&line, &[(0, 1), (1, 1)]), None);
    for (data, dataset, dims) in [
        (&[(0, 0)][..], 0, 0),
        (&[(0, 2)][..], 0, 2),
        (&[(0, 1), (4, 3), (5, 2)][..], 4, 3),
    ] {
        let text = format!(
            "dataset {dataset} has {dims} coordinate(s) per point but node 'a' has n_dims=1"
        );
        assert_eq!(refusal(&line, data), Some(("a".into(), mismatch(&text))));
    }
    let mut mixed = line.clone();
    mixed.nodes[1].model_type = serde_json::from_value(json!("gaussian2d")).expect("model");
    let text = mismatch("node 'a' has n_dims=1 but node 'b' has n_dims=2");
    for data in [&[][..], &[(0, 1)][..], &[(0, 2)][..]] {
        assert_eq!(refusal(&mixed, data), Some(("b".into(), text.clone())));
    }
    assert_eq!(refusal(&graph(&[], &[]), &[(0, 7)]), None);
}

/// Whether this build can solve rate equations is the last question about a graph, so that any build
/// checks all of it.
#[test]
fn a_model_whose_solver_is_left_out_is_the_last_problem() {
    let held = |value: f64| json!({"value": value, "min": null, "max": null, "vary": false});
    let ode = json!({"id": "s", "model_type": "kinetic_ode", "parameters": {
        "amplitude_0": held(1.0), "k_0_0_to": held(0.5), "population_0": held(1.0),
        "center": held(0.0), "rtol": held(1e-9), "atol": held(1e-12)}});
    let mut g: FitGraphSpec = serde_json::from_value(json!({
        "schema_version": "0.1", "nodes": [ode, gaussian("a")], "expr_edges": []
    }))
    .expect("graph");
    let missing = ("feature_not_built", Some("s".to_owned()), None);
    let built = spectrafit_models::kinetic_ode::BUILT;
    if built {
        assert_accepted(&g);
    } else {
        assert_problems(&g, std::slice::from_ref(&missing));
        let message = check_fit_graph(&g).unwrap_err().to_string();
        assert!(
            message.contains("--features pyo3/extension-module,ode"),
            "{message}"
        );
    }
    parameter(&mut g, 0, "rtol").value = 2.0;
    parameter(&mut g, 1, "sigma").scale = Some(-1.0);
    let mut expected = vec![
        problem("invalid_scale", "a", "sigma"),
        problem("invalid_option", "s", "rtol"),
    ];
    expected.extend((!built).then_some(missing));
    assert_problems(&g, &expected);
}

/// There is nothing to fit in a graph without nodes, but its curve is 0 everywhere. Every other
/// problem comes first.
#[test]
fn a_graph_without_nodes_is_a_problem_of_a_fit_only() {
    let mut g = graph(&[], &[]);
    let none = std::collections::HashMap::new();
    let kinds = |g: &FitGraphSpec| validate(g).iter().map(located).collect::<Vec<_>>();
    assert_eq!(kinds(&g), [("empty_graph", None, None)]);
    assert_eq!(check_fit_graph(&g).unwrap_err().kind(), "empty_graph");
    check_graph(&g).expect("it can be evaluated");
    assert_eq!(evaluate(&g, &none, &[1.0, 2.0]).expect("curve"), [0.0; 2]);
    g.expr_edges = graph(&["a"], &[("a.sigma", "1")]).expr_edges;
    assert_eq!(
        check_fit_graph(&g).unwrap_err().kind(),
        "unknown_tie_target"
    );
    assert_eq!(kinds(&g).last(), Some(&("empty_graph", None, None)));
}

/// The index is counted from 0: the number of datasets itself is the first one refused.
#[test]
fn an_index_is_checked_against_the_number_of_datasets() {
    let mut g = graph(&["all", "own"], &[]);
    check_dataset_indices(&g, 0).expect("no node has an index");
    for (index, n_datasets) in (0..4).flat_map(|i| (0..4).map(move |n| (i, n))) {
        g.nodes[1].dataset_index = Some(index);
        let found = check_dataset_indices(&g, n_datasets);
        if index < n_datasets {
            found.expect("a dataset of the fit");
        } else {
            let expected = ("dataset_index_out_of_range", Some("own".into()), None);
            assert_eq!(located(&found.unwrap_err()), expected);
        }
    }
    g.nodes[1].dataset_index = Some(1);
    assert_eq!(
        check_dataset_indices(&g, 1).unwrap_err().to_string(),
        "evaluation error: node 'own' has dataset_index 1, but there is only 1 dataset: they are counted from \
         0, so the largest index is 0; change the index or add the missing data"
    );
}

/// The curve of a dataset is that of its own nodes and of the nodes of all datasets, to the last bit.
#[test]
fn the_curve_of_a_dataset_leaves_out_the_nodes_of_the_others() {
    let mut g = graph(
        &["all", "first", "far"],
        &[("far.sigma", "2 * first.sigma")],
    );
    let values = std::collections::HashMap::from([
        ("all.amplitude".to_owned(), 0.3),
        ("all.center".to_owned(), 0.2),
        ("all.sigma".to_owned(), 5.0),
        ("first.amplitude".to_owned(), 1.5),
        ("first.center".to_owned(), 0.0),
        ("first.sigma".to_owned(), 0.7),
        ("far.amplitude".to_owned(), 4.0),
        ("far.center".to_owned(), 2.0),
    ]);
    let x = [-1.0, 0.0, 0.25, 3.0];
    let plain = evaluate(&g, &values, &x).expect("curve");
    for dataset in [None, Some(0), Some(usize::MAX)] {
        let same = evaluate_dataset(&g, &values, &x, dataset).expect("curve");
        assert_eq!(same, plain, "no node has an index");
    }
    let parts = evaluate_components_dataset(&g, &values, &x, None).expect("curves");
    (g.nodes[1].dataset_index, g.nodes[2].dataset_index) = (Some(0), Some(usize::MAX));
    for (dataset, own) in [(0, Some("first")), (1, None), (usize::MAX, Some("far"))] {
        let curves = evaluate_components_dataset(&g, &values, &x, Some(dataset)).expect("curves");
        for (id, curve) in &curves {
            let counts = id == "all" || Some(id.as_str()) == own;
            let expected = if counts { &parts[id][..] } else { &[0.0; 4] };
            assert_eq!(curve, expected, "{id} in {dataset}");
        }
        let total = evaluate_dataset(&g, &values, &x, Some(dataset)).expect("curve");
        for (i, value) in total.iter().enumerate() {
            let sum: f64 = curves.values().map(|curve| curve[i]).sum();
            assert!((value - sum).abs() <= 1e-15 * sum.abs(), "{value} {sum}");
        }
        let none = evaluate_dataset(&g, &values, &[], Some(dataset)).expect("no points");
        assert!(none.is_empty());
    }
    let unnamed = ("invalid_option", Some("first".to_owned()), None);
    let refused = evaluate_dataset(&g, &values, &x, None).unwrap_err();
    assert_eq!(located(&refused), unnamed);
    let refused = evaluate_components_dataset(&g, &values, &x, None).unwrap_err();
    assert_eq!(located(&refused), unnamed);
}
