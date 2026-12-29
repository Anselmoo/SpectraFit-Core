//! The limits of a tied parameter: a fit that ends outside them is refused, and one that ends inside
//! is the fit without them.

#[path = "common/requests.rs"]
mod requests;

use requests::{dataset, free, gaussian, graph, grid, held, node, options, peak, Normal};
use spectrafit_solver::{fit, fit_batch, fit_multistart};
use spectrafit_types::{
    BudgetSpec, CoreError, ExprEdge, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec,
    ModelTypeStr, SpecErrorKind,
};

/// Every solver that takes a graph with a tie and two peaks.
const SOLVERS: [&str; 10] = [
    "lm",
    "lm-legacy",
    "trf",
    "auto",
    "geodesic",
    "dogleg",
    "newton-cg",
    "irls",
    "irls:bisquare",
    "global",
];

/// The width of both peaks in the data of [`data`].
const WIDTH: f64 = 0.8;

/// Two peaks of one width, the second tied to the first by `expr` and limited to `[min, max]`.
fn tied(expr: &str, [min, max]: [f64; 2]) -> FitGraphSpec {
    let mut second = gaussian("b", None, [2.0, 2.3, 0.7]);
    let sigma = second.parameters.get_mut("sigma").expect("a width");
    (sigma.expr, sigma.min, sigma.max) = (Some(expr.to_owned()), min, max);
    let level = node("k", ModelTypeStr::Constant, None, &[("c", free(0.0))]);
    graph(vec![gaussian("a", None, [4.0, -2.2, 1.0]), second, level])
}

fn data(seed: u64) -> MeasurementSpec {
    let mut noise = Normal(seed);
    let x = grid(200, -8.0, 8.0);
    let curve = |&x: &f64| peak(x, [5.0, -2.0, WIDTH]) + peak(x, [3.0, 2.0, WIDTH]) + 0.5;
    let y = x.iter().map(|x| curve(x) + 0.05 * noise.draw()).collect();
    dataset(x, y, None)
}

fn chosen(solver: &str) -> FitOptionsSpec {
    FitOptionsSpec {
        seed: (solver == "global").then_some(3),
        ..options(solver, "dense")
    }
}

const OPEN: [f64; 2] = [f64::NEG_INFINITY, f64::INFINITY];

fn assert_refused(outcome: Result<FitResultSpec, CoreError>, limit: &str, context: &str) {
    match outcome {
        Err(CoreError::Spec {
            kind,
            node,
            param,
            message,
        }) => {
            assert_eq!(kind, SpecErrorKind::UnsupportedBySolver, "{context}");
            assert_eq!(node.as_deref(), Some("b"), "{context}");
            assert_eq!(param.as_deref(), Some("sigma"), "{context}");
            assert!(
                message.contains("'b.sigma' is tied"),
                "{context}: {message}"
            );
            assert!(message.contains(limit), "{context}: {message}");
        }
        Err(other) => panic!("{context}: another error: {other}"),
        Ok(r) => panic!(
            "{context}: success={}, b.sigma={}",
            r.success, r.parameters["b.sigma"].value
        ),
    }
}

/// The JSON of `result` without what states the limits of `b.sigma` or measures time.
fn without_limits(mut result: FitResultSpec) -> serde_json::Value {
    let sigma = result.parameters.get_mut("b.sigma").expect("the width");
    (sigma.min, sigma.max) = (None, None);
    serde_json::to_value(result).expect("a result is JSON")
}

#[test]
fn every_solver_refuses_an_end_outside_the_limits_of_a_tied_parameter() {
    for solver in SOLVERS {
        let above = fit(&tied("a.sigma", [0.0, 0.6]), vec![data(1)], &chosen(solver));
        assert_refused(above, "max of 6e-1", solver);
        let below = fit(&tied("a.sigma", [0.9, 5.0]), vec![data(1)], &chosen(solver));
        assert_refused(below, "min of 9e-1", solver);
    }
}

/// An edge of the graph and the `expr` of a parameter are the same tie.
#[test]
fn a_tie_given_as_an_edge_has_the_same_limits() {
    let mut request = tied("a.sigma", [0.0, 0.6]);
    let sigma = request.nodes[1].parameters.get_mut("sigma").expect("one");
    let expression = sigma.expr.take().expect("a tie");
    request.expr_edges.push(ExprEdge {
        target_node: "b".into(),
        target_param: "sigma".into(),
        expression,
    });
    assert_refused(
        fit(&request, vec![data(1)], &chosen("lm")),
        "max of 6e-1",
        "edge",
    );
}

/// The start of a tie is where the search begins and not an answer: `a.sigma` starts at 1.0, far above the
/// limit of 0.85, passes it and ends at 0.8.
#[test]
fn a_tie_inside_its_limits_gives_the_same_bits_whatever_its_start_was() {
    for solver in SOLVERS {
        let run = |limits| fit(&tied("a.sigma", limits), vec![data(1)], &chosen(solver));
        let open = run(OPEN).expect("a fit without limits");
        assert!(open.success, "{solver}: {}", open.message);
        let limited = run([0.75, 0.85]).expect("the end is inside");
        assert_eq!(without_limits(limited), without_limits(open), "{solver}");
    }
}

/// The limit itself is inside. The next number beyond it is still the rounding of the tie, and one part in a million
/// is not.
#[test]
fn the_limit_is_inside_and_a_little_more_is_not() {
    let run = |max| fit(&tied("a.sigma", [0.0, max]), vec![data(1)], &chosen("lm"));
    let end = run(f64::INFINITY).expect("fits").parameters["b.sigma"].value;
    assert!(run(end).is_ok());
    assert!(run(end.next_up()).is_ok());
    assert!(run(end.next_down()).is_ok());
    assert_refused(run(end * (1.0 - 1e-6)), "max of", "a part in a million");
}

/// A tie rounds as its terms do: `a.center + 2.8` lies near 0.8 and is known to the rounding of 2 only.
#[test]
fn the_rounding_of_the_terms_breaks_no_limit() {
    let run = |max| {
        let expr = "a.center + 2.8";
        fit(&tied(expr, [0.0, max]), vec![data(1)], &chosen("lm"))
    };
    let end = run(f64::INFINITY).expect("fits").parameters["b.sigma"].value;
    assert!(end > 0.7 && end < 0.9, "{end}");
    assert!(run(end - 1e-13).is_ok());
    assert_refused(run(end - 1e-11), "max of", "a real distance");
}

/// A fit that ended for another reason stays a failed result with its values, and its message names the limit.
#[test]
fn a_fit_that_did_not_converge_says_so_in_its_message() {
    let mut options = chosen("lm");
    options.budget = Some(BudgetSpec {
        max_nfev: Some(3),
        ..Default::default()
    });
    let run = |limits| fit(&tied("a.sigma", limits), vec![data(1)], &options).expect("a result");
    let (open, limited) = (run(OPEN), run([0.0, 0.6]));
    assert!(!open.success && !limited.success);
    let (key, note) = limited.message.split_once("; ").expect("a note");
    assert_eq!(key, open.message);
    assert!(note.starts_with("tied_outside_limits (b.sigma="), "{note}");
}

/// The limit of a tie that no free parameter moves is broken from the start.
#[test]
fn a_tie_to_held_parameters_has_limits_too() {
    let mut request = tied("a.sigma", [0.0, 0.6]);
    request.nodes[0]
        .parameters
        .get_mut("sigma")
        .expect("one")
        .vary = false;
    assert_refused(
        fit(&request, vec![data(1)], &chosen("lm")),
        "max of 6e-1",
        "held",
    );
}

/// `1 - 0.3 - 0.6 - 0.1` is -2.8e-17 in `f64`: the rounding of terms of the size 1, whether the terms are held or
/// free, and also where the tie refers to them through another one. A held sum that is really below 0 is refused.
#[test]
fn the_rounding_of_held_terms_breaks_no_limit() {
    let run = |last: f64, through: bool, solver: &str| {
        let part = |id: &str, value| node(id, ModelTypeStr::Constant, None, &[("c", held(value))]);
        let mut request = tied("a.sigma", OPEN);
        let sum = "1 - h.c - i.c - j.c";
        let mut rest = held(0.0);
        rest.expr = Some(if through { "s.c" } else { sum }.to_owned());
        rest.min = 0.0;
        let mut inner = held(0.0);
        inner.expr = Some(sum.to_owned());
        request.nodes.extend([
            part("h", 0.3),
            part("i", 0.6),
            part("j", last),
            node("s", ModelTypeStr::Constant, None, &[("c", inner)]),
            node("rest", ModelTypeStr::Constant, None, &[("c", rest)]),
        ]);
        fit(&request, vec![data(1)], &chosen(solver))
    };
    for through in [false, true] {
        for solver in SOLVERS {
            let result = run(0.1, through, solver).expect("rounding is inside");
            assert!(result.success, "{solver}: {}", result.message);
            let value = result.parameters["rest.c"].value;
            assert!(value < 0.0 && value > -1e-16, "{solver}: {value:e}");
        }
        let refused = run(0.1 + 1e-11, through, "lm").expect_err("a real distance");
        assert!(
            refused.to_string().contains("'rest.c' is tied"),
            "{refused}"
        );
    }
}

/// In a joint fit the source and the target of a tie can act on two datasets.
#[test]
fn a_joint_fit_keeps_the_limits() {
    let joint = |max| {
        let mut request = tied("a.sigma", [0.0, max]);
        request.nodes[0].dataset_index = Some(0);
        request.nodes[1].dataset_index = Some(1);
        fit(&request, vec![data(1), data(2)], &chosen("lm"))
    };
    let open = joint(f64::INFINITY).expect("fits");
    let end = open.parameters["b.sigma"].value;
    assert_refused(joint(0.9 * end), "max of", "joint");
    assert_eq!(
        without_limits(joint(1.1 * end).expect("inside")),
        without_limits(open)
    );
}

/// An item of a batch and a row of a multi-start fit are refused alone.
#[test]
fn only_the_item_that_breaks_a_limit_is_refused() {
    let wide = |seed| {
        let mut noise = Normal(seed);
        let x = grid(200, -8.0, 8.0);
        let curve = |&x: &f64| peak(x, [5.0, -2.0, 1.4]) + peak(x, [3.0, 2.0, 1.4]) + 0.5;
        let y = x.iter().map(|x| curve(x) + 0.05 * noise.draw()).collect();
        dataset(x, y, None)
    };
    let request = tied("a.sigma", [0.0, 1.0]);
    let mut items = fit_batch(&request, vec![data(1), wide(2), data(3)], &chosen("lm")).into_iter();
    assert!(items.next().expect("one").expect("inside").success);
    assert_refused(items.next().expect("two"), "max of 1e0", "batch");
    assert!(items.next().expect("three").expect("inside").success);

    let starts = [vec![4.0, -2.2, 1.0, 2.0, 2.3, 0.0]];
    let outcome = fit_multistart(&request, &starts, vec![wide(2)], &chosen("lm"));
    for row in outcome.expect("the call is right").rows {
        assert_refused(row, "max of 1e0", "multi-start");
    }
}

/// Over limits on both sides of the end point and close to it: the fit is refused exactly when its value lies
/// outside, and is the same fit otherwise.
#[test]
fn a_fit_is_refused_exactly_when_its_value_is_outside() {
    let run = |limits| {
        fit(
            &tied("0.5 * a.sigma + 0.4", limits),
            vec![data(5)],
            &chosen("trf"),
        )
    };
    let open = run(OPEN).expect("fits");
    let end = open.parameters["b.sigma"].value;
    let open = without_limits(open);
    let distances = (1..=11).flat_map(|k| [-(0.1_f64.powi(k)), 0.1_f64.powi(k)]);
    for limit in distances.map(|d| end * (1.0 + d)) {
        for (limits, inside) in [
            ([limit, f64::INFINITY], limit < end),
            ([f64::NEG_INFINITY, limit], limit > end),
        ] {
            match run(limits) {
                Ok(result) => {
                    assert!(inside, "{limits:?} holds {end}");
                    assert_eq!(without_limits(result), open, "{limits:?}");
                }
                refused => {
                    assert!(!inside, "{limits:?} refuses {end}");
                    let limit = if limits[0].is_finite() { "min" } else { "max" };
                    assert_refused(refused, limit, "sweep");
                }
            }
        }
    }
}
