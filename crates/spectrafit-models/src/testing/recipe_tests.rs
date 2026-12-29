//! `check_jvp` on every kernel at the two points of its recipe.

use super::recipes::{kinds, recipe, sweep, Case};
use super::{check_jvp, JvpCheck, JvpReport};
use crate::model_from_str_with_dims;

/// Kernels with a known wrong derivative: the wire name and the address of the issue
/// about it. The list is there to shrink: a kernel that passes again fails
/// [`every_listed_kernel_still_fails`]. It is empty, so every kernel passes.
const XFAIL: &[(&str, &str)] = &[];

/// Cases a kernel cannot pass because its curve has no derivative there, which is no
/// error of the kernel: the kernel, its parameters, the grid point, and why. A case that starts to
/// pass fails [`cases_without_a_derivative_still_fail`].
const NO_DERIVATIVE: &[(&str, &[f64], usize, &str)] = &[
    (
        "tauc",
        &[1.0, 1.0, 0.5],
        5,
        "the square-root edge has an infinite slope at its threshold",
    ),
    (
        "exp_conv_exp",
        &[1.0, 1.0, 1.5, 0.6],
        5,
        "the slope jumps at the onset",
    ),
];

fn check(kind: &str, case: &Case) -> JvpReport {
    let dims = case.points[0].len();
    let model = model_from_str_with_dims(kind, Some(dims)).expect("a known kernel");
    let cfg = JvpCheck {
        seed: 0xC0_FFEE,
        rtol: 1e-6,
        ..JvpCheck::default()
    };
    check_jvp(model.as_ref(), &case.points, &case.params, &cfg)
}

/// The reports of the kernel at its typical and at its degenerate point.
fn reports(kind: &str) -> [(&'static str, JvpReport); 2] {
    let recipe = recipe(kind).unwrap_or_else(|| panic!("{kind} has no recipe"));
    [
        ("typical", check(kind, &recipe.typical)),
        ("degenerate", check(kind, &recipe.degenerate)),
    ]
}

#[test]
fn check_jvp_all() {
    let listed = |kind: &str| XFAIL.iter().any(|(k, _)| *k == kind);
    let mut failed = Vec::new();
    for kind in kinds().filter(|k| !listed(k)) {
        for (point, report) in reports(kind) {
            assert!(report.n_checked >= 100, "{kind}: {point}");
            if let Some(first) = report.failures.first() {
                let worst = report.worst_rel_err;
                failed.push(format!("{kind} ({point}): {worst:.2e}, {first:?}"));
            }
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

#[test]
fn every_listed_kernel_still_fails() {
    for &(kind, issue) in XFAIL {
        assert!(issue.starts_with("https://"), "{kind}: name its issue");
        assert!(
            reports(kind).iter().any(|(_, report)| !report.passed()),
            "{kind} passes now: take it off the list ({issue})"
        );
    }
}

#[test]
fn cases_without_a_derivative_still_fail() {
    for &(kind, params, point, reason) in NO_DERIVATIVE {
        let case = Case {
            params: params.to_vec(),
            points: sweep(0.5, 0.1, 19),
        };
        let report = check(kind, &case);
        let failed: Vec<usize> = report.failures.iter().map(|f| f.point).collect();
        assert!(!failed.is_empty(), "{kind} passes now ({reason})");
        assert!(failed.iter().all(|&p| p == point), "{kind}: {failed:?}");
    }
}
