//! `Expr::eval_with_partials`: the value equals `Expr::eval` bit for bit and
//! the partials match central differences for every operator.

use std::collections::HashMap;

use spectrafit_graph::{parse_expr, TiedPlan};

fn values() -> HashMap<String, f64> {
    HashMap::from([
        ("a.x".to_string(), 1.7),
        ("b.y".to_string(), -0.4),
        ("c.z".to_string(), 2.3),
    ])
}

#[test]
fn partials_match_central_differences() {
    let cases = [
        "a.x",
        "-a.x",
        "2 * a.x + 0.5",
        "a.x - b.y",
        "a.x * b.y",
        "a.x / b.y",
        "(a.x + b.y) / (c.z - a.x)",
        "a.x * a.x - 3 * a.x / c.z",
        "-(a.x * b.y) / (1 + c.z * c.z)",
        "sqrt(a.x)",
        "sqrt(a.x^2 + b.y^2) * c.z",
        "b.y^3 - a.x ** -2.5",
        "2 * (a.x - b.y)^(1 / 3)",
    ];
    let base = values();
    for src in cases {
        let expr = parse_expr(src).expect(src);
        let (v, partials) = expr.eval_with_partials(&base).expect(src);
        assert_eq!(v.to_bits(), expr.eval(&base).unwrap().to_bits(), "{src}");
        for key in ["a.x", "b.y", "c.z"] {
            let h = 1e-6 * base[key].abs().max(1.0);
            let at = |delta: f64| {
                let mut m = base.clone();
                *m.get_mut(key).unwrap() += delta;
                expr.eval(&m).unwrap()
            };
            let fd = (at(h) - at(-h)) / (2.0 * h);
            let d = partials.get(key).copied().unwrap_or(0.0);
            assert!(
                (d - fd).abs() <= 1e-7 * fd.abs().max(1.0),
                "{src} d/d{key}: {d} vs {fd}"
            );
        }
    }
}

#[test]
fn partials_report_division_by_zero_and_missing_keys() {
    let base = values();
    assert!(parse_expr("a.x / (b.y - b.y)")
        .unwrap()
        .eval_with_partials(&base)
        .is_err());
    assert!(parse_expr("q.w + 1")
        .unwrap()
        .eval_with_partials(&base)
        .is_err());
    let (_, p) = parse_expr("3").unwrap().eval_with_partials(&base).unwrap();
    assert!(p.is_empty());
}

/// The gradient over the free parameters runs through chains of ties, adds the
/// paths of a source that arrives twice, and leaves fixed parameters out.
#[test]
fn plan_gradients_chain_through_ties_to_the_free_parameters() {
    let plan = TiedPlan::build([
        ("d.w", "c.w * a.x + a.x"),
        ("c.w", "3 * a.x / b.y + f.k"),
        ("e.w", "f.k + 1"),
        ("g.w", "a.x - a.x"),
    ])
    .expect("plan");
    let (x, y, k) = (1.7, -0.4, 2.0);
    let mut v = HashMap::from([
        ("a.x".to_string(), x),
        ("b.y".to_string(), y),
        ("f.k".to_string(), k),
    ]);
    plan.apply(&mut v).expect("ties evaluate");
    let free = ["a.x".to_string(), "b.y".to_string()];
    let g = plan.gradients(&v, &free);
    let close = |got: f64, want: f64| {
        assert!((got - want).abs() <= 1e-14 * want.abs(), "{got} vs {want}");
    };
    assert_eq!(g["c.w"].len(), 2);
    close(g["c.w"]["a.x"], 3.0 / y);
    close(g["c.w"]["b.y"], -3.0 * x / (y * y));
    // d = 3x²/y + kx + x
    close(g["d.w"]["a.x"], 6.0 * x / y + k + 1.0);
    close(g["d.w"]["b.y"], -3.0 * x * x / (y * y));
    assert!(g["e.w"].is_empty() && g["g.w"].is_empty());
}

/// A tie that cannot be evaluated has no gradient, nor has one chained
/// through it; the others keep theirs.
#[test]
fn plan_gradients_leave_out_a_tie_that_cannot_be_evaluated() {
    let plan = TiedPlan::build([("c.w", "a.x / b.y"), ("d.w", "2 * c.w"), ("e.w", "2 * a.x")])
        .expect("plan");
    let mut v = HashMap::from([("a.x".to_string(), 1.0), ("b.y".to_string(), 0.0)]);
    assert_eq!(plan.apply_reporting(&mut v).expect("fails").target, "c.w");
    let g = plan.gradients(&v, &["a.x".to_string(), "b.y".to_string()]);
    assert_eq!(g.keys().collect::<Vec<_>>(), ["e.w"]);
}

/// A tie whose value is infinite or not a number has no gradient either, nor
/// has one chained through it, although its formal derivative is finite.
#[test]
fn plan_gradients_leave_out_a_tie_without_a_finite_value() {
    for src in ["a.x + 1e308 * 1e308", "a.x + 1e308 * 1e308 * 0"] {
        let plan =
            TiedPlan::build([("c.w", src), ("d.w", "2 * c.w"), ("e.w", "2 * a.x")]).expect("plan");
        let mut v = HashMap::from([("a.x".to_string(), 1.0)]);
        assert_eq!(plan.apply_reporting(&mut v).expect("fails").target, "c.w");
        let g = plan.gradients(&v, &["a.x".to_string()]);
        assert_eq!(g.keys().collect::<Vec<_>>(), ["e.w"], "{src}");
    }
}

/// The quotient rule holds where the square of the divisor leaves the range
/// of `f64`.
#[test]
fn quotient_partials_survive_a_tiny_or_huge_divisor() {
    for r in [1e-170, 1e170] {
        let v = HashMap::from([("a.x".to_string(), 2.0 * r), ("b.y".to_string(), r)]);
        let (value, d) = parse_expr("a.x / b.y")
            .unwrap()
            .eval_with_partials(&v)
            .unwrap();
        assert_eq!(value, 2.0);
        assert!((d["b.y"] * r + 2.0).abs() < 1e-14, "{}", d["b.y"]);
    }
}

/// Only the parameters a divisor or the operand of a function with a domain
/// reaches, through ties too, can make a tie fail other than by an overflow.
#[test]
fn domain_sources_follow_the_ties() {
    let free = ["a.x", "a.y", "b.x", "b.y", "c.x"].map(String::from);
    let sources = |ties: &[(&str, &str)]| {
        let plan = TiedPlan::build(ties.iter().copied()).expect("plan");
        plan.domain_sources(&free)
    };
    assert!(sources(&[("t.a", "a.x * b.x + 1"), ("t.b", "a.y / 2")]).is_empty());
    assert_eq!(sources(&[("t.a", "a.x / (b.x - a.y)")]), [1, 2]);
    assert_eq!(sources(&[("t.a", "-(a.x / b.y) * c.x")]), [3]);
    assert_eq!(sources(&[("t.a", "a.x / (b.x / c.x)")]), [2, 4]);
    assert_eq!(sources(&[("t.a", "a.x + sqrt(b.x * a.y)")]), [1, 2]);
    assert_eq!(sources(&[("t.a", "a.x^-1 + a.y^0.5 + b.x^3")]), [0, 1]);
    assert_eq!(sources(&[("t.a", "(a.x / b.y)^2")]), [3]);
    let chained = [("t.a", "1 / t.b"), ("t.b", "a.x * t.c"), ("t.c", "b.y")];
    assert_eq!(sources(&chained), [0, 3]);
}
