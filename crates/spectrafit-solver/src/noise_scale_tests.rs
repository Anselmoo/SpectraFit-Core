//! The loop of [`settle`] with passes made by hand, and the rules around it.

use std::cell::RefCell;

use serde_json::json;
use spectrafit_types::{FitOptionsSpec, ParameterResultSpec, SpecErrorKind};

use super::*;

/// Dataset 0 with σ and 1 without, 30 points each. Peak `a` acts on dataset 0 and peak `b` on
/// dataset 1 with its width tied to that of `a`; `c` acts on both and `d` is fixed.
fn request() -> (FitGraphSpec, Vec<MeasurementSpec>) {
    let free = |v: f64| json!({"value": v, "min": null, "max": null, "vary": true});
    let held = |v: f64| json!({"value": v, "min": null, "max": null, "vary": false});
    let peak = |id: &str, d: usize, sigma| {
        json!({"id": id, "model_type": "gaussian", "dataset_index": d,
               "parameters": {"amplitude": free(5.0), "center": free(0.1), "sigma": sigma}})
    };
    let level = |id: &str, c| json!({"id": id, "model_type": "constant", "parameters": {"c": c}});
    let graph = serde_json::from_value(json!({
        "schema_version": "0.1",
        "nodes": [peak("a", 0, free(1.1)), peak("b", 1, held(1.0)),
                  level("c", free(0.9)), level("d", held(0.0))],
        "expr_edges": [{"target_node": "b", "target_param": "sigma", "expression": "a.sigma"}],
    }))
    .expect("graph");
    let x: Vec<f64> = (0..30).map(|i| -3.0 + 0.2 * f64::from(i)).collect();
    let y = |shift: f64| -> Vec<f64> {
        let ripple = |i: usize| 0.05 * ((7 * i % 11) as f64 - 5.0);
        let points = x.iter().enumerate();
        points
            .map(|(i, v)| 1.0 + 5.0 * (-0.5 * (v - shift).powi(2)).exp() + ripple(i))
            .collect()
    };
    let data = |y: Vec<f64>, sigma: Option<f64>| -> MeasurementSpec {
        serde_json::from_value(json!({
            "x": [x], "y": y, "sigma": sigma.map(|s| vec![s; 30]),
        }))
        .expect("data")
    };
    (graph, vec![data(y(0.0), Some(0.16)), data(y(0.3), None)])
}

/// A result of [`request`], to be changed by a hand-made pass.
fn frame() -> FitResultSpec {
    let (graph, datasets) = request();
    let result = crate::fit(&graph, datasets, &FitOptionsSpec::default()).expect("fit");
    assert!(result.success, "{}", result.message);
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
    result
}

/// `frame` as a pass at `noise` that gives dataset 1 the scale `next` with `spare` points.
fn passed(frame: &FitResultSpec, noise: &NoiseModel, next: f64, spare: f64) -> FitResultSpec {
    let mut result = frame.clone();
    let slice = &mut result.dataset_slices.as_mut().expect("slices")[1];
    slice.noise_scale = noise.scale(1);
    slice.redundancy = Some(spare);
    slice.rss = Some(next * next * spare);
    result
}

/// [`settle`] with passes whose cost is not the subject: each takes one evaluation.
fn settled_by(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    mut pass: impl FnMut(&FitGraphSpec, &NoiseModel) -> Result<FitResultSpec, CoreError>,
) -> Result<FitResultSpec, CoreError> {
    let cheap = |start: &FitGraphSpec, noise: &NoiseModel, _| {
        let effort = Some(Effort {
            evaluations: 1,
            limit: usize::MAX,
        });
        let result = pass(start, noise).map(|mut r| {
            (r.n_func_evals, r.n_jac_evals) = (None, None);
            Fitted::from(r)
        });
        Pass { result, effort }
    };
    settle(graph, datasets, Passes::new(200, 6, cheap)).map(Fitted::named)
}

/// Counts one more pass and gives its number. Panics beyond [`MAX_PASSES`], so that a loop
/// without an end fails its test instead of hanging it.
fn count(passes: &RefCell<usize>) -> usize {
    let n = *passes.borrow() + 1;
    assert!(
        n <= MAX_PASSES,
        "the loop goes on after {MAX_PASSES} passes"
    );
    passes.replace(n);
    n
}

#[test]
fn the_first_scale_is_the_spread_of_the_data() {
    assert_eq!(starting_scale(&[1.0, 3.0]), 1.0);
    assert_eq!(starting_scale(&[1000.0, 3000.0]), 1000.0);
    assert_eq!(starting_scale(&[-4.0, -4.0]), 4.0);
    assert_eq!(
        starting_scale(&[0.1; 3]),
        0.1,
        "no rounding error of the mean"
    );
    assert_eq!(starting_scale(&[0.0, 0.0]), 1.0);
    assert_eq!(starting_scale(&[]), 1.0);
    assert_eq!(
        starting_scale(&[f64::MAX, -f64::MAX]),
        1.0,
        "an infinite spread"
    );
}

/// A fit is exact when its scale is at most 1e-12 of the range of the data, or a few
/// rounding errors of their largest value when they sit on an offset.
#[test]
fn an_exact_fit_is_judged_by_range_and_rounding() {
    assert_eq!(Extent::of(&[-1.0, 3.0]).exact_fit_scale(), 4e-12);
    let offset = Extent::of(&[-1e9, 1.0 - 1e9]).exact_fit_scale();
    assert_eq!(offset, 16.0 * f64::EPSILON * 1e9);
    assert_eq!(Extent::of(&[0.0, 0.0]).exact_fit_scale(), 0.0);
}

/// The refusals of one step, at the limits and on either side of them.
#[test]
fn a_step_refuses_an_exact_fit_and_a_dataset_without_spare_points() {
    let (_, datasets) = request();
    let frame = frame();
    let noise = NoiseModel::with_scales(&datasets, &[1.0, 1.0]);
    let step = |next: f64, spare: f64| {
        next_scales(&datasets, &passed(&frame, &noise, next, spare), &[9.0, 1.0])
    };
    let exact = Extent::of(&datasets[1].y).exact_fit_scale();
    assert_eq!(
        step(0.5 * exact, 4.0),
        Err(InputError::ExactFit { dataset: 1 })
    );
    assert_eq!(step(0.0, 4.0), Err(InputError::ExactFit { dataset: 1 }));
    assert_eq!(step(0.0, 2.0), Err(InputError::ExactFit { dataset: 1 }));
    let few = |spare: &str| InputError::TooFewSparePoints {
        dataset: 1,
        spare: spare.into(),
    };
    assert_eq!(
        step(0.0, 1.5),
        Err(few("1.50")),
        "exact because so few are left"
    );
    assert_eq!(step(0.0, 0.0), Err(few("0.00")));
    let next = step(2.0 * exact, 4.0).expect("not exact").expect("a scale");
    assert_eq!(next[0], 9.0, "a dataset with σ has no scale");
    assert!((next[1] / (2.0 * exact) - 1.0).abs() < 1e-12);

    let mut none_left = passed(&frame, &noise, 1.0, 1.0);
    for (spare, refused) in [(0.0, true), (6e-12, true), (7e-12, false)] {
        none_left.dataset_slices.as_mut().expect("slices")[1].redundancy = Some(spare);
        let got = next_scales(&datasets, &none_left, &[9.0, 1.0]);
        assert_eq!(got.is_err(), refused, "{spare}: {got:?}");
    }
    for (rss, spare) in [
        (Some(f64::NAN), Some(3.0)),
        (None, Some(3.0)),
        (Some(1.0), None),
    ] {
        let slice = &mut none_left.dataset_slices.as_mut().expect("slices")[1];
        (slice.rss, slice.redundancy) = (rss, spare);
        assert_eq!(next_scales(&datasets, &none_left, &[9.0, 1.0]), Ok(None));
    }
}

/// Scales that halve their distance to 2 on the log axis settle there. The pass that
/// confirms them is the last but one; the last, at the same scales, checks the
/// solution from the caller's start.
#[test]
fn the_loop_ends_when_the_scales_settle() {
    let (graph, datasets) = request();
    let frame = frame();
    let seen = RefCell::new(Vec::new());
    let result = settled_by(&graph, &datasets, |_, noise| {
        let s = noise.scale(1).expect("a scale");
        assert_eq!(noise.scale(0), None);
        seen.borrow_mut().push(s);
        Ok(passed(&frame, noise, (2.0 * s).sqrt(), 20.0))
    })
    .expect("settles");
    let seen = seen.into_inner();
    assert_eq!(seen[0], starting_scale(&datasets[1].y));
    let last = seen[seen.len() - 1];
    assert!((last / 2.0).ln().abs() <= 2.0 * SETTLED, "{seen:?}");
    assert_eq!(seen[seen.len() - 2], last, "the check: {seen:?}");
    let before = seen[seen.len() - 3];
    assert!(
        (last / before).ln().abs() > SETTLED,
        "one pass too many: {seen:?}"
    );
    assert!(result.success && result.covariance.is_some());
    assert_eq!(result.message, frame.message);
    assert!(result.warnings.is_empty(), "{:?}", result.warnings);
}

/// The largest change that counts as settled, and the next one that does not.
#[test]
fn settled_means_a_relative_change_of_one_in_a_million() {
    let (graph, datasets) = request();
    let frame = frame();
    // The first pass starts from the caller's start and needs no check; a second one does.
    for (change, passes) in [(0.99 * SETTLED, 1), (1.01 * SETTLED, 3)] {
        let n = RefCell::new(0);
        settled_by(&graph, &datasets, |_, noise| {
            *n.borrow_mut() += 1;
            let s = noise.scale(1).expect("a scale");
            let next = if *n.borrow() == 1 {
                s * change.exp()
            } else {
                s
            };
            Ok(passed(&frame, noise, next, 20.0))
        })
        .expect("settles");
        assert_eq!(n.into_inner(), passes, "{change:e}");
    }
}

/// When the loop gives up: after 60 passes without a smaller change, and after 500 in any
/// case. Scales that settle slowly do settle.
///
/// | change of the scale in pass `n` | ends after | settled |
/// |---|---|---|
/// | always the same | 61 | no |
/// | always the same from pass 10 on | 70 | no |
/// | smaller every 60th pass only | 500 | no |
/// | `1/n` | 500 | no |
/// | `0.95ⁿ` | 271, one to confirm, one to check | yes |
#[test]
fn the_loop_gives_up_when_the_changes_stop_shrinking() {
    type Change = fn(i32) -> f64;
    let cases: [(Change, usize, bool); 5] = [
        (|_| 0.5, 61, false),
        (|n| 0.5_f64.powi(n.min(10)), 70, false),
        (|n| 0.5 / f64::from(1 + n / 60), 500, false),
        (|n| 1.0 / f64::from(n), 500, false),
        (|n| 0.95_f64.powi(n), 271, true),
    ];
    let (graph, datasets) = request();
    let frame = frame();
    for (change, passes, settles) in cases {
        let n = RefCell::new(0);
        let result = settled_by(&graph, &datasets, |_, noise| {
            let n = count(&n) as i32;
            // Up and down by turns, so that the scale stays in range.
            let step = if n % 2 == 0 { change(n) } else { -change(n) };
            let s = noise.scale(1).expect("a scale");
            Ok(passed(&frame, noise, s * step.exp(), 20.0))
        })
        .expect("a result");
        assert_eq!(result.success, settles, "{}", result.message);
        assert_eq!(n.into_inner(), passes, "{}", result.message);
        if !settles {
            let told = format!("still moved after {passes} passes)");
            assert!(result.message.contains(&told), "{}", result.message);
        }
    }
}

/// A pass whose cost is what its result reports.
fn counted(result: Result<FitResultSpec, CoreError>) -> Pass {
    Pass {
        result: result.map(Fitted::from),
        effort: None,
    }
}

/// Evaluations of all passes of one loop and the `max_iterations` each got, for passes that report `used`
/// `(model, Jacobian)` evaluations, and the result. The scale never settles.
fn spend(
    max_iterations: u64,
    n_free: usize,
    used: (usize, usize),
    success: bool,
) -> (usize, Vec<u64>, Fitted) {
    let (graph, datasets) = request();
    let frame = frame();
    let given = RefCell::new(Vec::new());
    let n = RefCell::new(0);
    let pass = |_: &FitGraphSpec, noise: &NoiseModel, share: Share| {
        given.borrow_mut().push(share.max_iterations);
        // The changes shrink so slowly that no other limit ends the loop first.
        let step = 1.0 / count(&n) as f64;
        let mut r = passed(
            &frame,
            noise,
            noise.scale(1).expect("a scale") * step.exp(),
            20.0,
        );
        (r.n_func_evals, r.n_jac_evals) = (Some(used.0 as _), Some(used.1 as _));
        r.success = success;
        counted(Ok(r))
    };
    let passes = Passes::new(max_iterations, n_free, pass);
    let result = settle(&graph, &datasets, passes).expect("a result");
    let given = given.into_inner();
    (given.len() * (used.0 + used.1), given, result)
}

/// The passes of one loop take the evaluations of 20 fits together, however many each takes, and the
/// last one gets what is left.
///
/// | `max_iterations` | evaluations per pass | budget `20 · max(max_iterations, 200) · 7` | passes |
/// |---|---|---|---|
/// | 200 | 1400 + 1400 | 28 000 | 10 |
/// | 2000 | 14 000 + 14 000 | 280 000 | 10 |
/// | 200 | 700 + 300 | 28 000 | 28 |
/// | 20 | 140 + 140 | 28 000 | 100 |
/// | 0 | 100 + 100 | 28 000 | 140 |
#[test]
fn all_passes_share_one_budget() {
    for (max_iterations, used, budget, passes) in [
        (200, (1400, 1400), 28_000, 10),
        (2000, (14_000, 14_000), 280_000, 10),
        (200, (700, 300), 28_000, 28),
        (20, (140, 140), 28_000, 100),
        (0, (100, 100), 28_000, 140),
    ] {
        // Successful passes run once each, failing ones too as there is no solution to go on from.
        for success in [true, false] {
            let (spent, given, result) = spend(max_iterations, 6, used, success);
            assert_eq!((spent, given.len()), (budget, passes), "{max_iterations}");
            let left = |pass: usize| (budget - pass * (used.0 + used.1)) as u64 / 7;
            for (i, &iterations) in given.iter().enumerate() {
                assert_eq!(iterations, max_iterations.max(1).min(left(i)), "pass {i}");
            }
            assert!(!result.success && result.covariance.is_none());
            let told = format!("noise_scale_not_settled ({passes} passes used up the evaluations");
            assert!(result.message.starts_with(&told), "{}", result.message);
        }
    }
}

/// What a pass is charged, with a single fit's budget of 200 x 7 = 1400.
///
/// | result reports `(model, Jacobian)` | run of the unbounded variable projection | charge |
/// |---|---|---|
/// | 10, 5 | – | 15 |
/// | 10, none | – | 10 |
/// | 0, 0 | – | 1, the least |
/// | 10, 5 | 300 of 300 | 15, the result says it |
/// | none | 300 of 300 | 1400 |
/// | none | 150 of 300 | 700 |
/// | none | 1 of 300 | 5, rounded up |
/// | none | – | 1400 |
/// | an error | 30 of 300 | 140 |
/// | an error | – | 1400 |
/// | no start, for a tie or a scale | – | 1 |
#[test]
fn no_pass_is_free() {
    let frame = frame();
    let reports = |model: Option<u64>, jacobian: Option<u64>| {
        let mut r = frame.clone();
        (r.n_func_evals, r.n_jac_evals) = (model, jacobian);
        Ok(r)
    };
    let error = || Err(CoreError::Eval("no".into()));
    let run = |evaluations| {
        Some(Effort {
            evaluations,
            limit: 300,
        })
    };
    let unused = |_: &FitGraphSpec, _: &NoiseModel, _| -> Pass { unreachable!() };
    let cost = |max_iterations, result, effort| {
        let pass = Pass {
            effort,
            ..counted(result)
        };
        Passes::new(max_iterations, 6, unused).cost(&pass)
    };
    for (result, effort, charge) in [
        (reports(Some(10), Some(5)), None, 15),
        (reports(Some(10), None), None, 10),
        (reports(Some(0), Some(0)), None, 1),
        (reports(Some(10), Some(5)), run(300), 15),
        (reports(None, None), run(300), 1400),
        (reports(None, None), run(150), 700),
        (reports(None, None), run(1), 5),
        (reports(None, None), None, 1400),
        (error(), run(30), 140),
        (error(), None, 1400),
        (Err(no_start()), None, 1),
        (Err(no_scaled_start()), None, 1),
    ] {
        assert_eq!(cost(200, result, effort), charge, "{effort:?}");
    }
    assert_eq!(cost(2000, error(), None), 14_000);
    assert_eq!(cost(1, reports(None, None), run(300)), 1400);
}

/// A loop whose continued passes end with errors and whose repeated ones succeed pays for the
/// errors, a single fit each: the 20th uses up the budget beside the successes, and the last result stands.
#[test]
fn passes_that_end_with_errors_use_up_the_budget() {
    let (graph, datasets) = request();
    let frame = frame();
    let n = RefCell::new(0);
    let errors = RefCell::new(0);
    let pass = |_: &FitGraphSpec, noise: &NoiseModel, _| {
        let n = count(&n);
        // Pass 1 succeeds; after it every even pass is the continued one.
        if n.is_multiple_of(2) {
            *errors.borrow_mut() += 1;
            return counted(Err(CoreError::Eval("no".into())));
        }
        let scale = noise.scale(1).expect("a scale") * (1.0 / n as f64).exp();
        let mut r = passed(&frame, noise, scale, 20.0);
        (r.n_func_evals, r.n_jac_evals) = (Some(10), Some(5));
        counted(Ok(r))
    };
    let result = settle(&graph, &datasets, Passes::new(200, 6, pass)).expect("a result");
    assert!(result.message.contains("used up"), "{}", result.message);
    assert_eq!(errors.into_inner(), 20);
    assert!(!result.success && result.covariance.is_none());
}

/// The error of a pass whose tie cannot be evaluated at its start.
fn no_start() -> CoreError {
    CoreError::Spec {
        kind: SpecErrorKind::TieEvaluationFailed,
        node: Some("b".into()),
        param: Some("sigma".into()),
        message: "the tie of 'b.sigma' cannot be evaluated: no at the initial values".into(),
    }
}

/// The error of a pass whose start is infinite in the units of its scale.
fn no_scaled_start() -> CoreError {
    CoreError::Spec {
        kind: SpecErrorKind::InvalidScale,
        node: Some("a".into()),
        param: Some("sigma".into()),
        message: "'a.sigma' is infinite at the initial values".into(),
    }
}

/// A continued pass that cannot start is repeated from the caller's start. With nothing left for
/// that the last result stands, not settled and without standard errors, and its message names
/// the tie; one that fails for another reason is not named.
#[test]
fn a_pass_that_cannot_start_leaves_the_last_result_and_names_the_tie() {
    let (graph, datasets) = request();
    let frame = frame();
    type Failure = fn() -> CoreError;
    let other: Failure = || CoreError::Eval("no".into());
    for (first_cost, failure, ends_after, named) in [
        (27_999, no_start as Failure, 2, true),
        (27_999, other, 2, false),
        (10, no_start, 4, false),
    ] {
        let n = RefCell::new(0);
        let pass = |_: &FitGraphSpec, noise: &NoiseModel, _| {
            let n = count(&n);
            if n == 2 {
                return counted(Err(failure()));
            }
            let mut r = passed(&frame, noise, 3.0, 20.0);
            r.n_iter = n as u64;
            (r.n_func_evals, r.n_jac_evals) = (Some(if n == 1 { first_cost } else { 1 }), None);
            counted(Ok(r))
        };
        let result = settle(&graph, &datasets, Passes::new(200, 6, pass)).expect("a result");
        let message = &result.message;
        assert!(result.parameters.values().all(|p| p.value.is_finite()));
        assert_eq!(message.contains("'b.sigma'"), named, "{message}");
        if ends_after == 2 {
            assert_eq!((result.n_iter, n.into_inner()), (1, 2));
            assert!(
                message.starts_with("noise_scale_not_settled (2 passes used up"),
                "{message}"
            );
            assert!(!result.success && result.covariance.is_none());
            assert!(result.parameters.values().all(|p| p.stderr.is_none()));
        } else {
            assert!(result.success, "{message}");
            assert!(result.n_iter >= 3);
        }
    }
}

/// The repeated pass is an error as well: after a pass that could not start because of a tie
/// the last result stands, not settled, and names the tie. After another error it is the error.
#[test]
fn a_repeat_that_fails_after_a_pass_that_cannot_start_keeps_the_last_result() {
    let (graph, datasets) = request();
    let frame = frame();
    let run = |first: fn() -> CoreError| {
        let n = RefCell::new(0);
        let result = settled_by(&graph, &datasets, |_, noise| match count(&n) {
            1 => Ok(passed(&frame, noise, 3.0, 20.0)),
            2 => Err(first()),
            _ => Err(CoreError::Eval("no".into())),
        });
        assert_eq!(n.into_inner(), 3);
        result
    };
    let center = |r: &FitResultSpec| r.parameters["a.center"].value;
    for (error, named) in [
        (no_start as fn() -> CoreError, "'b.sigma'"),
        (no_scaled_start, "'a.sigma'"),
    ] {
        let kept = run(error).expect("the first pass stands");
        assert!(!kept.success && kept.covariance.is_none());
        let message = &kept.message;
        assert!(message.starts_with("noise_scale_not_settled"), "{message}");
        assert!(message.contains(named), "{message}");
        assert!(
            message.contains("at the values of the pass before it)"),
            "{message}"
        );
        assert!(!message.contains("initial"), "{message}");
        assert_eq!(center(&kept), center(&frame));
    }
    assert!(matches!(
        run(|| CoreError::Eval("other".into())),
        Err(CoreError::Eval(text)) if text == "no"
    ));
}

/// A pass that takes exactly what is left spends the budget; one evaluation less leaves another pass,
/// with one iteration.
#[test]
fn the_budget_ends_at_its_last_evaluation() {
    let (_, given, _) = spend(200, 6, (28_000, 0), true);
    assert_eq!(given, [200]);
    let (_, given, _) = spend(200, 6, (27_999, 0), true);
    assert_eq!(given, [200, 1]);
}

/// Scales that stand still when the budget ends do not count as settled: the last pass may have been
/// cut short. This holds for the pass that checks the solution from the caller's start too.
#[test]
fn a_spent_budget_is_never_settled() {
    let (graph, datasets) = request();
    let frame = frame();
    for spending_pass in 1..=3 {
        let n = RefCell::new(0);
        let pass = |_: &FitGraphSpec, noise: &NoiseModel, _| {
            let n = count(&n);
            // Settled from the second pass on; the third is the check.
            let mut r = passed(&frame, noise, 3.0, 20.0);
            r.n_func_evals = Some(if n == spending_pass { 28_000 } else { 1 });
            r.n_jac_evals = None;
            counted(Ok(r))
        };
        let result = settle(&graph, &datasets, Passes::new(200, 6, pass)).expect("a result");
        assert!(!result.success, "{spending_pass}");
        let told = format!("({spending_pass} passes used up");
        assert!(result.message.contains(&told), "{}", result.message);
        assert_eq!(n.into_inner(), spending_pass);
    }
}

/// The limit on the spare points holds at the end of the budget as at every other end: the last pass
/// decides between the refusal and a result without success.
#[test]
fn few_spare_points_are_refused_on_a_spent_budget_too() {
    let (graph, datasets) = request();
    let frame = frame();
    for (spare, refused) in [(1.5, true), (2.0 - 1e-11, true), (2.0, false), (2.5, false)] {
        let pass = |_: &FitGraphSpec, noise: &NoiseModel, _| {
            let scale = noise.scale(1).expect("a scale");
            let mut r = passed(&frame, noise, 1.5 * scale, spare);
            (r.n_func_evals, r.n_jac_evals) = (Some(28_000), None);
            counted(Ok(r))
        };
        match settle(&graph, &datasets, Passes::new(200, 6, pass)) {
            Err(e) => assert!(
                refused && e.kind() == "too_few_spare_points",
                "{spare}: {e}"
            ),
            Ok(r) => assert!(!refused && r.message.contains("used up"), "{}", r.message),
        }
    }
}

/// A continued pass that fails on the last evaluations is not repeated from the caller's start.
#[test]
fn no_pass_is_repeated_on_a_spent_budget() {
    let (graph, datasets) = request();
    let frame = frame();
    let n = RefCell::new(0);
    let pass = |_: &FitGraphSpec, noise: &NoiseModel, _| {
        let n = count(&n);
        let mut r = passed(&frame, noise, 3.0 * noise.scale(1).expect("a scale"), 20.0);
        r.success = n == 1;
        r.n_func_evals = Some(if n == 2 { 28_000 } else { 1 });
        r.n_jac_evals = None;
        counted(Ok(r))
    };
    let result = settle(&graph, &datasets, Passes::new(200, 6, pass)).expect("a result");
    assert!(!result.success);
    assert_eq!(n.into_inner(), 2);
}

/// Scales that never settle: no success, no standard error and no covariance, and one
/// warning that names every free parameter.
#[test]
fn a_loop_that_does_not_settle_withholds_what_depends_on_it() {
    let (graph, datasets) = request();
    let frame = frame();
    let n = RefCell::new(0);
    let result = settled_by(&graph, &datasets, |_, noise| {
        count(&n);
        Ok(passed(
            &frame,
            noise,
            1.5 * noise.scale(1).expect("a scale"),
            20.0,
        ))
    })
    .expect("a result");
    assert!(n.into_inner() > STALLED_PASSES);
    assert!(!result.success && result.covariance.is_none());
    assert!(
        result.message.starts_with("noise_scale_not_settled ("),
        "{}",
        result.message
    );
    assert!(result.message.ends_with(&frame.message));
    assert!(result.parameters.values().all(|p| p.stderr.is_none()));
    let [warning] = &result.warnings[..] else {
        panic!("{:?}", result.warnings)
    };
    assert_eq!(warning.kind, ResultWarningKind::CovarianceIllConditioned);
    assert_eq!(warning.parameters, result.covariance_param_order);
}

/// A pass whose residuals are not finite ends the loop: there is no next scale.
#[test]
fn a_non_finite_pass_ends_the_loop() {
    let (graph, datasets) = request();
    let frame = frame();
    let n = RefCell::new(0);
    let result = settled_by(&graph, &datasets, |_, noise| {
        *n.borrow_mut() += 1;
        Ok(passed(&frame, noise, f64::NAN, 20.0))
    })
    .expect("a result");
    assert_eq!(n.into_inner(), 1);
    assert!(!result.success && result.covariance.is_none());
    assert!(result.parameters.values().all(|p| p.stderr.is_none()));
    assert!(result.message.starts_with("noise_scale_not_computable ("));
    assert!(
        result.message.ends_with(&frame.message),
        "{}",
        result.message
    );
}

/// Residuals whose squares underflow give no scale either, never a scale of zero.
#[test]
fn a_scale_that_underflows_ends_the_loop() {
    let (_, mut datasets) = request();
    let n = datasets[1].y.len();
    datasets[1].y = vec![0.0; n];
    datasets[1].y[n - 1] = 2.3e-162;
    let mut result = frame();
    let slices = result.dataset_slices.as_mut().expect("slices");
    slices[1].rss = Some(5e-324);
    slices[1].redundancy = Some(4.0);
    let next = next_scales(&datasets, &result, &[1.0; 2]).expect("no refusal");
    assert_eq!(next, None);
}

/// Where each pass starts, and which of two passes at the same scales counts:
///
/// | from the last solution | from the caller's start | counts |
/// |---|---|---|
/// | succeeds | no better | the first |
/// | fails or is an error | succeeds | the second |
/// | fails | fails or is an error | the first |
/// | is an error | fails | the second |
/// | is an error | is an error | the error of the second |
#[test]
fn a_continued_pass_that_fails_is_repeated_from_the_start() {
    type Outcome = fn(FitResultSpec) -> Result<FitResultSpec, CoreError>;
    let ok: Outcome = Ok;
    let fails: Outcome = |mut r| {
        r.success = false;
        Ok(r)
    };
    let error: Outcome = |_| Err(CoreError::Eval("no".into()));
    let (graph, datasets) = request();
    let frame = frame();
    let solved = frame.parameters["a.center"].value;
    let started = graph.nodes[0].parameters["center"].value;
    assert!(solved != started);
    // (continued, repeated, the one that counts: 1 or 2, 0 for the error)
    for (continued, repeated, counts) in [
        (ok, ok, 1),
        (fails, ok, 2),
        (error, ok, 2),
        (fails, fails, 1),
        (fails, error, 1),
        (error, fails, 2),
        (error, error, 0),
    ] {
        let starts = RefCell::new(Vec::new());
        let result = settled_by(&graph, &datasets, |start, noise| {
            starts
                .borrow_mut()
                .push(start.nodes[0].parameters["center"].value);
            let n = starts.borrow().len();
            let s = noise.scale(1).expect("a scale");
            let mut r = passed(&frame, noise, if n == 1 { 2.0 * s } else { s }, 20.0);
            r.n_iter = n as u64;
            r.init_fit = vec![n as f64];
            match n {
                1 => Ok(r),
                2 => continued(r),
                3 => repeated(r),
                _ => panic!("no fourth pass"),
            }
        });
        assert_eq!(starts.into_inner(), [started, solved, started]);
        match (counts, result) {
            (0, result) => assert!(matches!(result, Err(CoreError::Eval(_)))),
            (n, result) => {
                let result = result.expect("a result");
                assert_eq!(result.n_iter, n + 1);
                assert_eq!(result.init_fit, [1.0], "that of the caller's start");
            }
        }
    }
}

/// A pass that fails leaves the last solution as the next start.
#[test]
fn only_a_pass_that_succeeds_is_continued() {
    let (graph, datasets) = request();
    let frame = frame();
    let n = RefCell::new(0);
    let starts = RefCell::new(Vec::new());
    settled_by(&graph, &datasets, |start, noise| {
        *n.borrow_mut() += 1;
        starts
            .borrow_mut()
            .push(start.nodes[0].parameters["center"].value);
        let s = noise.scale(1).expect("a scale");
        let mut r = passed(
            &frame,
            noise,
            if *n.borrow() < 3 { 2.0 * s } else { s },
            20.0,
        );
        r.success = *n.borrow() > 1;
        Ok(r)
    })
    .expect("settles");
    let started = graph.nodes[0].parameters["center"].value;
    let solved = frame.parameters["a.center"].value;
    assert_eq!(starts.into_inner(), [started, started, solved, started]);
}

/// The settled solution gives way to one from the caller's start with a lower deviance,
/// and the loop goes on from there. One that is as good, or does not succeed, changes nothing.
#[test]
fn a_better_solution_from_the_start_is_taken_up() {
    let (graph, datasets) = request();
    let frame = frame();
    let margin = SAME_SOLUTION * 60.0;
    for (gain, success, taken) in [
        (0.9 * margin, true, false),
        (1.1 * margin, true, true),
        (50.0, true, true),
        (50.0, false, false),
        (-50.0, true, false),
    ] {
        let passes = RefCell::new(Vec::new());
        let result = settled_by(&graph, &datasets, |start, noise| {
            let from_start = start.nodes[0].parameters["center"].value == 0.1;
            let s = noise.scale(1).expect("a scale");
            passes.borrow_mut().push(from_start);
            let n = passes.borrow().len();
            // Scale 3 in the first basin, 1 in the one found by the third pass.
            let mut r = passed(&frame, noise, if n < 3 { 3.0 } else { 1.0 }, 20.0);
            if n >= 3 {
                r.aic -= gain;
                r.success = success;
            }
            r.n_iter = n as u64;
            assert!(n < 9, "{s}");
            Ok(r)
        })
        .expect("settles");
        let passes = passes.into_inner();
        assert_eq!(passes[..3], [true, false, true], "{gain}");
        assert!(result.success);
        let scale = result.dataset_slices.as_ref().expect("slices")[1].noise_scale;
        if taken {
            // Pass 4 refits at the new scale and settles, pass 5 checks again.
            assert_eq!(passes[3..], [false, true], "{gain}");
            assert_eq!((scale, result.n_iter), (Some(1.0), 4));
        } else {
            assert_eq!(passes.len(), 3, "{gain}");
            assert_eq!((scale, result.n_iter), (Some(3.0), 2));
        }
    }
}

/// The limits on the spare points: refused below 2, a warning below 10. The settled
/// result decides, and one that did not settle is refused as well.
#[test]
fn few_spare_points_are_refused_or_warned_about() {
    let (graph, datasets) = request();
    let frame = frame();
    let run = |spare: f64, growth: f64| {
        let n = RefCell::new(0);
        settled_by(&graph, &datasets, |_, noise| {
            count(&n);
            Ok(passed(
                &frame,
                noise,
                growth * noise.scale(1).expect("a scale"),
                spare,
            ))
        })
    };
    for growth in [1.0, 1.5] {
        for spare in [0.5, 1.9, 2.0 - 1e-11] {
            let e = run(spare, growth).expect_err("refused");
            assert_eq!(e.kind(), "too_few_spare_points", "{spare}");
        }
    }
    let e = run(2.0 - 1e-11, 1.0).expect_err("refused");
    assert!(
        e.to_string().contains("dataset 1") && e.to_string().contains("1.99 spare"),
        "{e}"
    );
    for (spare, warns) in [
        (2.0, true),
        (2.0 - 5e-12, true),
        (10.0 - 1e-11, true),
        (10.0 - 5e-12, false),
        (10.0, false),
        (25.0, false),
    ] {
        let result = run(spare, 1.0).expect("a result");
        assert!(result.success);
        assert_eq!(result.warnings.len(), usize::from(warns), "{spare}");
        for w in &result.warnings {
            assert_eq!(w.kind, ResultWarningKind::NoiseScaleUncertain);
            assert!(w.message.contains("dataset 1 ("), "{}", w.message);
            // `b` and what its width is tied to, and `c`, which acts on both.
            let named = ["a.sigma", "b.amplitude", "b.center", "c.c"];
            assert_eq!(w.parameters, named);
        }
    }
}

/// The limit on χ² of the datasets with σ, and both warnings together.
#[test]
fn sigma_too_small_for_the_misfit_is_warned_about() {
    let (graph, _) = request();
    let mut result = frame();
    for (reduced, warns) in [(4.0, false), (4.0_f64.next_up(), true), (f64::NAN, false)] {
        result.reduced_chi2 = reduced;
        let warnings = uncertain(&graph, &result, &Misfit::of(&result));
        assert_eq!(warnings.len(), usize::from(warns), "{reduced}");
        for w in &warnings {
            assert!(w.message.contains("over dataset 0;"), "{}", w.message);
            assert_eq!(w.parameters, ["a.amplitude", "a.center", "a.sigma", "c.c"]);
        }
    }
    result.reduced_chi2 = 25.0;
    result.dataset_slices.as_mut().expect("slices")[1].redundancy = Some(3.0);
    assert_eq!(uncertain(&graph, &result, &Misfit::of(&result)).len(), 2);
    result.noise_model = Some(NoiseModelKind::ScalePerDataset);
    let warnings = uncertain(&graph, &result, &Misfit::of(&result));
    assert_eq!(
        warnings.len(),
        1,
        "without σ there is none that is too small"
    );
}

/// A parameter on a bound has no standard error the scale could spoil.
#[test]
fn a_parameter_on_a_bound_is_not_named() {
    let (graph, _) = request();
    let mut result = frame();
    let on_bound = |p: &mut ParameterResultSpec| {
        p.at_bound = Some(spectrafit_types::BoundSide::Lower);
    };
    on_bound(result.parameters.get_mut("c.c").expect("c.c"));
    assert_eq!(
        free_parameters_of(&graph, &result, &[1]),
        ["a.sigma", "b.amplitude", "b.center"]
    );
    assert_eq!(free_parameters_of(&graph, &result, &[0, 1]).len(), 5);
}

/// Numbers in messages are rounded down, so that they stay below the limit they miss, but a
/// whole number up to rounding is shown as itself.
#[test]
fn spare_points_are_shown_below_the_limit_they_miss() {
    let spare = |points: f64| Spare {
        dataset: 0,
        points,
        rounding: 30.0 * SPARE_ROUNDING,
    };
    for (points, two, one) in [
        (9.96, "9.96", "9.9"),
        (2.0 - 4e-16, "2.00", "2.0"),
        (1.999, "1.99", "1.9"),
        (3.0 - 5e-12, "3.00", "3.0"),
        (0.0, "0.00", "0.0"),
    ] {
        assert_eq!(
            (spare(points).shown(2), spare(points).shown(1)),
            (two.into(), one.into())
        );
    }
    assert!(!spare(2.0 - 6e-12).is_below(2.0) && spare(2.0 - 8e-12).is_below(2.0));
}
