//! The derivatives of ties cost one walk there and one back, agree with the
//! forward rules and with a numerical derivative on random expressions, and
//! stay in range where the result does.

use super::*;
use crate::expr::parse;

fn map(entries: &[(&str, f64)]) -> HashMap<String, f64> {
    entries.iter().map(|&(k, v)| (k.to_string(), v)).collect()
}

fn keys(names: &[&str]) -> Vec<String> {
    names.iter().map(|k| (*k).to_string()).collect()
}

fn plan(ties: &[(&str, &str)]) -> TiedPlan {
    TiedPlan::build(ties.iter().copied()).expect("plan")
}

/// The operations visited while `f` runs.
fn visits(f: impl FnOnce()) -> usize {
    VISITS.with(|v| v.set(0));
    f();
    VISITS.with(std::cell::Cell::get)
}

fn partials(src: &str, values: &HashMap<String, f64>) -> BTreeMap<String, f64> {
    parse(src).unwrap().eval_with_partials(values).unwrap().1
}

/// A sum of `r` references has `2r - 1` operations, each visited once on the
/// way there and once on the way back.
#[test]
fn a_sum_visits_every_operation_twice() {
    for r in [1, 2, 250, 500] {
        let names: Vec<String> = (0..r).map(|i| format!("n{i}.c")).collect();
        let values: HashMap<String, f64> = names.iter().map(|k| (k.clone(), 1.0)).collect();
        let expr = parse(&names.join("+")).unwrap();
        let count = visits(|| {
            let (v, d) = expr.eval_with_partials(&values).unwrap();
            assert_eq!(v, r as f64);
            assert!(d.len() == r && d.values().all(|&x| x == 1.0));
        });
        assert_eq!(count, 2 * (2 * r - 1));
    }
}

/// References that lead to no free parameter are evaluated only, whether fixed
/// or tied to something fixed; a tie of only such references is not walked back.
#[test]
fn fixed_references_are_not_differentiated() {
    let plan = plan(&[
        ("t.a", "c.x * c.y / c.x"),
        ("t.b", "a.x * (c.x + c.y * c.x - t.a)"),
    ]);
    let free = keys(&["a.x"]);
    let mut v = map(&[("a.x", 2.0), ("c.x", 3.0), ("c.y", 5.0)]);
    plan.apply(&mut v).unwrap();
    let prepared = TieGradients::new(&plan, &free);
    let count = visits(|| {
        assert_eq!(prepared.evaluate(&v), [Some(vec![]), Some(vec![(0, 13.0)])]);
    });
    // 5 + 9 operations for the values; the product and `a.x` on the way back.
    assert_eq!(count, 14 + 2);
}

/// The plan looks every key up once and keeps its answers about the graph.
#[test]
fn a_prepared_plan_names_each_key_once() {
    let plan = plan(&[("t.a", "a.x + c.x / a.y"), ("t.b", "t.a + c.x + a.x * a.x")]);
    let free = keys(&["a.x", "a.y"]);
    let prepared = TieGradients::new(&plan, &free);
    assert_eq!(prepared.keys.names, ["a.x", "c.x", "a.y", "t.a"]);
    assert_eq!(prepared.domain_sources(), [1]);
    assert_eq!(prepared.domain_sources(), plan.domain_sources(&free));
    assert!(TieGradients::default().domain_sources().is_empty());
}

/// `(value, derivative, sum of the magnitudes of its terms)` with respect to
/// `key` by the forward rules; the third bounds the rounding of any order.
fn forward(expr: &Expr, key: &str, values: &HashMap<String, f64>) -> (f64, f64, f64) {
    match expr {
        Expr::Num(n) => (*n, 0.0, 0.0),
        Expr::Ref { node, param } => {
            let name = format!("{node}.{param}");
            let d = f64::from(u8::from(name == key));
            (values[&name], d, d)
        }
        Expr::Neg(inner) => {
            let (v, d, m) = forward(inner, key, values);
            (-v, -d, m)
        }
        Expr::Apply { function, operand } => {
            let (v, d, m) = forward(operand, key, values);
            let (y, slope) = match *function {
                Function::Sqrt => (v.sqrt(), 0.5 / v.sqrt()),
                Function::Power(p) => (v.powf(p), p * v.powf(p - 1.0)),
            };
            (y, slope * d, slope.abs() * m)
        }
        Expr::Binary { op, lhs, rhs } => {
            let (l, dl, ml) = forward(lhs, key, values);
            let (r, dr, mr) = forward(rhs, key, values);
            let (v, a, b) = match op {
                BinOp::Add => (l + r, 1.0, 1.0),
                BinOp::Sub => (l - r, 1.0, -1.0),
                BinOp::Mul => (l * r, r, l),
                BinOp::Div => (l / r, 1.0 / r, -(l / r) / r),
            };
            (v, a * dl + b * dr, a.abs() * ml + b.abs() * mr)
        }
    }
}

/// A small generator of random expressions over `names`.
struct Random(u64);

impl Random {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % n
    }

    /// An expression nested up to `depth` levels. A divisor and the operand of a
    /// function with a domain are `x * x + 1.5`, so that they stay away from zero.
    fn expression(&mut self, depth: u64, names: &[&str]) -> String {
        if depth == 0 || self.below(5) == 0 {
            return match self.below(4) {
                0 => format!("{}.{}", self.below(4), 1 + self.below(9)),
                _ => names[self.below(names.len() as u64) as usize].to_string(),
            };
        }
        let mut out = self.expression(depth - 1, names);
        for _ in 0..1 + self.below(4) {
            let operand = self.expression(depth - 1, names);
            out = match self.below(8) {
                0 => format!("{out} + {operand}"),
                1 => format!("{out} - ({operand})"),
                2 => format!("({out}) * {operand}"),
                3 => format!("({out}) / (({operand}) * ({operand}) + 1.5)"),
                4 => format!("sqrt(({out}) ^ 2 + 1.5) - {operand}"),
                5 => format!("(({out}) ** 2 + 1.5) ** -0.75 * {operand}"),
                6 => format!("({out} / 8) ^ 3 + {operand}"),
                _ => format!("-({out}) + {operand}"),
            };
        }
        out
    }
}

/// On random expressions the derivatives agree with the forward rules to
/// rounding and with a central difference to its own error.
#[test]
fn random_expressions_agree_with_forward_rules_and_differences() {
    let names = ["a.x", "a.y", "b.x"];
    let values = map(&[("a.x", 0.7), ("a.y", -1.1), ("b.x", 0.4)]);
    let mut random = Random(7);
    let mut compared = 0;
    for _ in 0..600 {
        let src = random.expression(3, &names);
        let Ok(expr) = parse(&src) else { continue };
        let (v, partials) = expr.eval_with_partials(&values).unwrap();
        assert_eq!(v.to_bits(), expr.eval(&values).unwrap().to_bits(), "{src}");
        for name in expr.references() {
            let (_, want, magnitude) = forward(&expr, &name, &values);
            let got = partials[&name];
            let error = (got - want).abs();
            assert!(error <= 1e-13 * magnitude, "{src} d/d{name}: {got} {want}");
            let at = |h: f64| {
                let mut moved = values.clone();
                *moved.get_mut(&name).unwrap() += h;
                expr.eval(&moved).unwrap()
            };
            let central = |h: f64| (at(h) - at(-h)) / (2.0 * h);
            let h = 1e-4;
            let difference = (4.0 * central(h) - central(2.0 * h)) / 3.0;
            let error = (got - difference).abs();
            let allowed = 1e-7 * (magnitude + v.abs() + 1.0);
            assert!(error <= allowed, "{src} d/d{name}: {got} {difference}");
            compared += 1;
        }
    }
    assert!(compared > 1000, "{compared}");
}

/// On random chains of ties the gradient is that of the expression with every
/// tie written out.
#[test]
fn random_chains_agree_with_the_ties_written_out() {
    let free = keys(&["a.x", "a.y"]);
    let mut random = Random(11);
    for _ in 0..200 {
        let first = random.expression(2, &["a.x", "a.y", "c.k"]);
        let second = random.expression(2, &["a.x", "t.a", "c.k"]);
        let third = random.expression(2, &["a.y", "t.a", "t.b"]);
        let ties = [("t.c", &*third), ("t.b", &*second), ("t.a", &*first)];
        let plan = plan(&ties);
        let mut v = map(&[("a.x", 0.7), ("a.y", -1.1), ("c.k", 0.4)]);
        plan.apply(&mut v).unwrap();
        let written_out = |t: &str| {
            let second = second.replace("t.a", &format!("({first})"));
            match t {
                "t.a" => first.clone(),
                "t.b" => second,
                _ => third
                    .replace("t.b", &format!("({second})"))
                    .replace("t.a", &format!("({first})")),
            }
        };
        let gradients = TieGradients::new(&plan, &free).evaluate(&v);
        for (tie, gradient) in plan.order.iter().zip(gradients) {
            let src = written_out(&tie.target);
            let Ok(expr) = parse(&src) else { continue };
            let gradient: HashMap<usize, f64> = gradient.unwrap().into_iter().collect();
            for (column, key) in free.iter().enumerate() {
                let (_, want, magnitude) = forward(&expr, key, &v);
                let got = gradient.get(&column).copied().unwrap_or(0.0);
                let error = (got - want).abs();
                assert!(error <= 1e-12 * magnitude, "{src} d/d{key}: {got} {want}");
            }
        }
    }
}

/// The derivative of a linear tie has the bits of the forward rules: its
/// contributions are added from left to right.
#[test]
fn a_linear_tie_adds_its_contributions_from_left_to_right() {
    let d = partials("0.1 * a.x + 0.2 * a.x + 0.3 * a.x", &map(&[("a.x", 1.0)]));
    assert_eq!(d["a.x"].to_bits(), (0.1_f64 + 0.2 + 0.3).to_bits());
    assert_ne!((0.1_f64 + 0.2 + 0.3), 0.1 + (0.2 + 0.3), "the order shows");
}

/// The error is bounded by the rounding of the largest contribution, also where
/// parentheses would cancel large ones first.
#[test]
fn cancelling_contributions_leave_the_rounding_of_the_largest() {
    let v = map(&[("a.x", 1.0)]);
    let d = partials("a.x + (1e10 * a.x - 1e10 * a.x)", &v)["a.x"];
    assert!((d - 1.0).abs() <= 1e10 * f64::EPSILON, "{d}");
}

/// A chain of operators ten times as long as the parser allows is prepared and
/// differentiated on a small stack: an operator does not recurse.
#[test]
fn a_long_chain_does_not_recurse() {
    let long = (0..5000).fold(parse("a.x / a.y").unwrap(), |sum, _| Expr::Binary {
        op: BinOp::Add,
        lhs: Box::new(sum),
        rhs: Box::new(parse("a.x").unwrap()),
    });
    let mut plan = plan(&[("t.a", "0")]);
    plan.order[0].expr = long;
    let gradients = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .stack_size(128 * 1024)
            .spawn_scoped(scope, || {
                let prepared = TieGradients::new(&plan, &keys(&["a.x", "a.y"]));
                assert_eq!(prepared.domain_sources(), [1]);
                prepared.evaluate(&map(&[("a.x", 1.0), ("a.y", 2.0)]))
            })
            .unwrap()
            .join()
            .unwrap()
    });
    assert_eq!(gradients, [Some(vec![(0, 5000.5), (1, -0.25)])]);
}

/// A product of only the last factors can leave the range of `f64` in either
/// direction; the derivative does not when it is an ordinary number.
#[test]
fn extreme_factors_leave_an_ordinary_derivative() {
    let (h, t) = (1e200, 1e-200);
    let v = map(&[("a.x", 3.0), ("h.c", h), ("t.c", t)]);
    for src in [
        "a.x * t.c * h.c",
        "a.x * h.c * t.c",
        "a.x * t.c * h.c * h.c * t.c",
        "a.x * h.c * t.c * t.c * h.c",
        "a.x / h.c / t.c / t.c / h.c",
        "a.x / h.c * h.c * h.c / h.c",
        "a.x * h.c / h.c * t.c / t.c",
        "(a.x * t.c - 1) * 0 * h.c * h.c + a.x",
    ] {
        let d = partials(src, &v)["a.x"];
        assert!((d - 1.0).abs() < 1e-14, "{src}: {d}");
    }
}

/// Contributions that are each out of range cancel as they do in the value.
#[test]
fn extreme_contributions_cancel() {
    let v = map(&[("a.x", 1.0), ("h.c", 1e200)]);
    let d = partials("(a.x * h.c - a.x * h.c) * h.c + 2 * a.x", &v);
    assert_eq!(d["a.x"], 2.0);
}

/// The quotient rule neither squares the divisor nor forms `l / r / r` in
/// `f64` before the outer factor is applied.
#[test]
fn the_quotient_rule_stays_in_range() {
    let v = map(&[("a.x", 1e100), ("a.y", 1e-120), ("t.c", 1e-200)]);
    // d/dy = -x / y² · 1e-200 = -1e140, although x / y² = 1e340.
    let d = partials("a.x / a.y * t.c", &v);
    assert!((d["a.y"] / -1e140 - 1.0).abs() < 1e-14, "{}", d["a.y"]);
    assert!((d["a.x"] / 1e-80 - 1.0).abs() < 1e-14, "{}", d["a.x"]);
}

/// A derivative that is itself out of range is infinite or zero.
#[test]
fn a_derivative_out_of_range_overflows_or_vanishes() {
    let v = map(&[("a.x", 1e-300), ("h.c", 1e200), ("t.c", 1e-200)]);
    assert_eq!(partials("-a.x * h.c * h.c", &v)["a.x"], f64::NEG_INFINITY);
    assert_eq!(partials("a.x * t.c * t.c", &v)["a.x"], 0.0);
    let zero = map(&[("a.x", 0.0), ("a.y", 0.0)]);
    let d = partials("a.x * a.y", &zero);
    assert_eq!((d["a.x"], d["a.y"]), (0.0, 0.0));
    let nan = map(&[("a.x", f64::NAN), ("a.y", 2.0)]);
    let d = partials("a.x * a.y", &nan);
    assert!(d["a.x"] == 2.0 && d["a.y"].is_nan());
}

/// The errors are those of the evaluation, the first from left to right.
#[test]
fn errors_are_those_of_the_evaluation() {
    let v = map(&[("a.x", 1.0), ("a.z", 0.0)]);
    for src in [
        "a.x / a.z",
        "q.x + a.x / a.z",
        "a.x / a.z + q.x",
        "q.x / a.z",
    ] {
        let expr = parse(src).unwrap();
        let want = expr.eval(&v).unwrap_err().to_string();
        assert_eq!(expr.eval_with_partials(&v).unwrap_err().to_string(), want);
    }
}

/// A tie that cannot be evaluated takes every tie that refers to it along,
/// also where it depends on no free parameter.
#[test]
fn a_failed_tie_without_free_parameters_still_counts() {
    let plan = plan(&[
        ("t.a", "c.x / c.z"),
        ("t.b", "a.x + 0 * t.a"),
        ("t.c", "t.b"),
        ("t.d", "a.x"),
    ]);
    let mut v = map(&[("a.x", 1.0), ("c.x", 1.0), ("c.z", 0.0)]);
    plan.apply_reporting(&mut v);
    let gradients = plan.gradients(&v, &keys(&["a.x"]));
    assert_eq!(gradients.keys().collect::<Vec<_>>(), ["t.d"]);
}

/// A plan put together out of order has no derivative for the tie that comes
/// too early.
#[test]
fn a_tie_before_its_source_has_no_gradient() {
    let mut plan = plan(&[("t.a", "a.x"), ("t.b", "2 * t.a")]);
    plan.order.reverse();
    let v = map(&[("a.x", 1.0), ("t.a", 1.0)]);
    let gradients = TieGradients::new(&plan, &keys(&["a.x"])).evaluate(&v);
    assert_eq!(gradients, [None, Some(vec![(0, 1.0)])]);
}

/// The columns come in ascending order without exact zeros, and nothing of one
/// tie stays for the next.
#[test]
fn gradients_are_sorted_and_hold_no_zeros() {
    let plan = plan(&[
        ("t.a", "3 * a.z + 2 * a.x + a.y - a.y"),
        ("t.b", "a.y"),
        ("t.c", "t.a - 2 * a.x + t.b"),
    ]);
    let mut v = map(&[("a.x", 1.0), ("a.y", 1.0), ("a.z", 1.0)]);
    plan.apply(&mut v).unwrap();
    let gradients = TieGradients::new(&plan, &keys(&["a.x", "a.y", "a.z"])).evaluate(&v);
    assert_eq!(
        gradients,
        [
            Some(vec![(0, 2.0), (2, 3.0)]),
            Some(vec![(1, 1.0)]),
            Some(vec![(1, 1.0), (2, 3.0)]),
        ]
    );
}

/// The mantissa is rescaled just outside its limits and not at them.
#[test]
fn scaled_numbers_change_their_exponent_at_the_limits() {
    let low = 1.0 / LIMIT;
    for (v, exponent) in [
        (LIMIT, 0),
        (LIMIT.next_up(), 1),
        (low, 0),
        (low.next_down(), -1),
        (f64::MAX, 2),
        (f64::from_bits(1), -2),
        (0.0, 0),
        (f64::INFINITY, 0),
    ] {
        for v in [v, -v] {
            let scaled = Scaled::from(v);
            assert_eq!(scaled.exponent, exponent, "{v:e}");
            assert_eq!(scaled.value().to_bits(), v.to_bits(), "{v:e}");
        }
    }
}

/// Sums and products of scaled numbers have the bits of `f64` where that stays
/// in range, on either side of a change of exponent and far apart.
#[test]
fn scaled_arithmetic_has_the_bits_of_f64() {
    let numbers = [
        1.1, -0.3, 1e77, 1.3e77, -1.7e78, 3e-77, 1e-78, 1e100, -1e100, 1e-100, 1e150, 1e-150, 0.0,
    ];
    for a in numbers {
        for b in numbers {
            let (x, y) = (Scaled::from(a), Scaled::from(b));
            assert_eq!(x.plus(y).value(), a + b, "{a:e} + {b:e}");
            assert_eq!(x.times(y).value(), a * b, "{a:e} * {b:e}");
            if b != 0.0 {
                assert_eq!(x.over(y).value(), a / b, "{a:e} / {b:e}");
            }
        }
    }
    let huge = Scaled::from(1e300).times(1e300.into());
    assert_eq!(huge.value(), f64::INFINITY);
    assert_eq!(huge.plus(1.0.into()), huge);
    assert_eq!(Scaled::from(1.0).plus(huge), huge);
    assert_eq!(huge.plus(huge.negated()).value(), 0.0);
    let infinite = Scaled::from(f64::INFINITY);
    assert_eq!(infinite.plus((-2.0).into()).value(), f64::INFINITY);
    assert_eq!(Scaled::from(-2.0).plus(infinite).value(), f64::INFINITY);
    assert_eq!(
        huge.plus(f64::NEG_INFINITY.into()).value(),
        f64::NEG_INFINITY
    );
}

/// A generator of values in `[-2, 2)`, enough for a test (SplitMix64).
fn values_from(mut state: u64) -> impl FnMut() -> f64 {
    move || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 51) as f64 - 2.0
    }
}

/// The prepared values and gradients are those of the map, bit for bit, at 200 points
/// per shape and at the points where a tie fails: affine, product, quotient, power,
/// square root, two sources, a chain of three, a fixed divisor, a constant, and a missing key. One workspace
/// serves all points, so nothing of an earlier point may stay in it.
#[test]
fn prepared_ties_equal_the_plan_bit_for_bit() {
    let shapes: [&[(&str, &str)]; 13] = [
        &[("t.a", "2.5 * a.x - 0.3")],
        &[("t.a", "a.x * a.y")],
        &[("t.a", "a.x / a.y")],
        &[("t.a", "a.x * a.x * a.x")],
        &[("t.a", "a.x ^ 3")],
        &[("t.a", "a.x ^ 2.5 + a.y ^ -1")],
        &[("t.a", "sqrt(a.x ^ 2 + 0.25)")],
        &[("t.b", "2 * t.a"), ("t.a", "sqrt(a.x)")],
        &[("t.a", "a.x + 0.1 * a.y")],
        &[("t.c", "t.b - 1"), ("t.b", "1 / t.a"), ("t.a", "a.x * 3")],
        &[("t.a", "-(a.x + a.y) / f.w")],
        &[("t.a", "2 * 3"), ("t.b", "t.a * f.w")],
        &[("t.a", "a.x + no.key"), ("t.b", "t.a + 1"), ("t.c", "a.y")],
    ];
    let free = keys(&["a.x", "a.y"]);
    // Free and tied entries of the fixed map are placeholders that must not be read.
    let fixed = map(&[("f.w", 0.7), ("a.x", 9e9), ("t.a", 8e8)]);
    let special = [[0.0, 0.0], [1e308, 1e-308], [1e308, 1e308], [f64::NAN, 1.0]];
    for ties in shapes {
        let plan = plan(ties);
        let prepared = TieGradients::new(&plan, &free);
        let mut work = TieWorkspace::default();
        let mut next = values_from(7);
        for i in 0..204 {
            let point = special
                .get(i / 51)
                .filter(|_| i % 51 == 25)
                .copied()
                .unwrap_or_else(|| [next(), next()]);
            let mut want = fixed.clone();
            want.insert("a.x".into(), point[0]);
            want.insert("a.y".into(), point[1]);
            let failure = plan.apply_reporting(&mut want);
            let got = prepared.apply(&plan, |k| point[k], &fixed, &mut work);
            assert_eq!(got, failure, "{ties:?} at {point:?}");
            for (tie, value) in plan.order.iter().zip(work.values()) {
                assert_eq!(
                    value.to_bits(),
                    want[&tie.target].to_bits(),
                    "{ties:?} at {point:?}"
                );
            }
            let tied: Vec<f64> = work.values().to_vec();
            prepared.differentiate_at(|k| point[k], |t| tied[t], &fixed, &mut work);
            for (t, gradient) in prepared.evaluate(&want).iter().enumerate() {
                assert_eq!(
                    work.gradient(t),
                    gradient.as_deref(),
                    "{ties:?} at {point:?}"
                );
            }
        }
    }
}

/// The gradients of affine ties are calculated once, those of any other tie at every
/// point. A divisor or a factor that is fixed keeps a tie affine, also through a chain;
/// a point where a tie has no value does not count as the one calculation.
#[test]
fn affine_ties_are_differentiated_once() {
    let free = keys(&["a.x", "a.y"]);
    let fixed = map(&[("f.w", 0.7)]);
    let builds = |ties: &[(&str, &str)], points: &[f64]| {
        let plan = plan(ties);
        let prepared = TieGradients::new(&plan, &free);
        let mut work = TieWorkspace::default();
        for &x in points {
            prepared.apply(&plan, |_| x, &fixed, &mut work);
            let tied = work.values().to_vec();
            prepared.differentiate_at(|_| x, |t| tied[t], &fixed, &mut work);
        }
        work.gradient_builds()
    };
    let points = [1.0, 2.0, 3.0, 4.0];
    for ties in [
        &[("t.a", "2 * a.x + 1")][..],
        &[("t.a", "-a.x / f.w - (a.y - 3) * f.w")],
        &[("t.a", "2 * a.x"), ("t.b", "t.a / 4 + a.y")],
        &[("t.a", "f.w * f.w")],
        &[("t.a", "a.x * sqrt(f.w) + f.w ^ 2")],
    ] {
        assert_eq!(builds(ties, &points), 1, "{ties:?}");
        assert_eq!(
            builds(ties, &[f64::INFINITY, 1.0, 2.0]),
            if ties[0].1 == "f.w * f.w" { 1 } else { 2 }
        );
    }
    for ties in [
        &[("t.a", "a.x * a.y")][..],
        &[("t.a", "f.w / a.x")],
        &[("t.a", "2 * a.x"), ("t.b", "t.a * a.y")],
        &[("t.a", "2 * a.x"), ("t.b", "1 / t.a")],
        &[("t.a", "sqrt(a.x)")],
        &[("t.a", "2 * a.x"), ("t.b", "t.a ^ 2")],
    ] {
        assert_eq!(builds(ties, &points), 4, "{ties:?}");
    }
}

/// The square root and the power against their closed forms, also where a factor of the
/// derivative is out of range and the derivative is not.
#[test]
fn roots_and_powers_have_their_closed_form_derivatives() {
    let close = |src: &str, x: f64, want: f64| {
        let v = map(&[("a.x", x), ("t.c", 1e-200)]);
        let got = partials(src, &v)["a.x"];
        assert!((got / want - 1.0).abs() < 1e-14, "{src} at {x}: {got}");
    };
    close("sqrt(a.x)", 2.0, 0.353_553_390_593_273_8);
    close("sqrt(a.x)", 1e-320_f64, 0.5 / 1e-320_f64.sqrt());
    close("sqrt(a.x^2 + 0.25)", 0.9, 0.9 / 1.06_f64.sqrt());
    close("a.x^2", -3.0, -6.0);
    close("a.x^-3", -2.0, -3.0 / 16.0);
    close("a.x**1.5", 4.0, 3.0);
    close("a.x^2", 1e-200, 2e-200);
    // -1 / x^2 alone is -1e400.
    close("a.x^-1 * t.c", 1e-200, -1e200);
    let flat = map(&[("a.x", 0.0)]);
    assert_eq!(partials("a.x^0", &flat)["a.x"], 0.0);
    assert_eq!(partials("a.x^1", &flat)["a.x"], 1.0);
    assert_eq!(partials("a.x^2", &flat)["a.x"], 0.0);
}

/// Where the value ends and the derivative is infinite, the value stays and the
/// derivative is not finite: the solver refuses the point. A fixed operand has none.
#[test]
fn a_root_of_zero_has_a_value_and_no_finite_derivative() {
    let v = map(&[("a.x", 0.0), ("a.y", 1.0)]);
    for src in ["sqrt(a.x)", "a.x^0.5", "sqrt(a.x^2)", "0 * sqrt(a.x) + a.y"] {
        let expr = parse(src).unwrap();
        let (value, partials) = expr.eval_with_partials(&v).unwrap();
        assert!(value.is_finite() && !partials["a.x"].is_finite(), "{src}");
    }
    let plan = plan(&[("t.a", "a.y * sqrt(a.x)")]);
    let gradients = TieGradients::new(&plan, &keys(&["a.y"])).evaluate(&v);
    assert_eq!(gradients, [Some(vec![])]);
}
