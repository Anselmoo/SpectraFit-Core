//! The dogleg step against closed forms.
//!
//! The model is `m(δ) = gᵀδ + ½‖Jδ‖²` within `‖δ‖ ≤ Δ`. Its path runs from 0
//! to the minimum along `−g`, the Cauchy point `C = −(‖g‖²/‖Jg‖²) g`, and on
//! to the Gauss-Newton point `N = −(JᵀJ)⁻¹g`. The fractions below are exact
//! and follow from these two formulas.

use faer::Mat;
use spectrafit_dogleg::DoglegStep;
use spectrafit_trust_region::{StepResult, Subproblem, SubproblemStep};

/// A problem with both points of its path.
struct Path {
    j: Vec<Vec<f64>>,
    g: [f64; 2],
    cauchy: [f64; 2],
    newton: [f64; 2],
}

fn paths() -> [Path; 2] {
    [
        Path {
            j: vec![vec![1.0, 0.0], vec![0.0, 2.0]],
            g: [2.0, 2.0],
            cauchy: [-0.8, -0.8],
            newton: [-2.0, -0.5],
        },
        Path {
            j: vec![vec![1.0, 1.0], vec![0.0, 2.0], vec![1.0, 0.0]],
            g: [2.0, -3.0],
            cauchy: [-26.0 / 41.0, 39.0 / 41.0],
            newton: [-13.0 / 9.0, 8.0 / 9.0],
        },
    ]
}

fn norm(v: [f64; 2]) -> f64 {
    v[0].hypot(v[1])
}

fn solve(j: &[Vec<f64>], g: [f64; 2], radius: f64) -> StepResult {
    let jac = Mat::from_fn(j.len(), 2, |i, c| j[i][c]);
    let grad = Mat::from_fn(2, 1, |i, _| g[i]);
    DoglegStep.solve(&Subproblem::new(jac.as_ref(), grad.as_ref(), 1.0), radius)
}

/// Step, reported reduction `−m(δ)` and boundary flag.
fn assert_step(j: &[Vec<f64>], g: [f64; 2], radius: f64, want: [f64; 2], boundary: bool) {
    let got = solve(j, g, radius);
    let what = format!("g = {g:?}, radius {radius}");
    for (i, w) in want.iter().enumerate() {
        let v = got.step[(i, 0)];
        assert!((v - w).abs() <= 1e-14, "{what}, {i}: {v} instead of {w}");
    }
    assert_eq!(got.hit_boundary, boundary, "{what}");
    let moved: f64 = j
        .iter()
        .map(|row| (row[0] * want[0] + row[1] * want[1]).powi(2))
        .sum();
    let reduction = -(g[0] * want[0] + g[1] * want[1]) - 0.5 * moved;
    let pred = got.predicted_reduction;
    assert!((pred - reduction).abs() <= 1e-13, "{what}: {pred}");
}

/// Up to the Cauchy point the step is `−Δ g/‖g‖`, on the boundary.
#[test]
fn a_short_radius_ends_on_the_boundary_along_the_gradient() {
    for Path { j, g, cauchy, .. } in paths() {
        for part in [1e-3, 0.5, 0.999] {
            let radius = part * norm(cauchy);
            let want = [cauchy[0] * part, cauchy[1] * part];
            assert_step(&j, g, radius, want, true);
        }
    }
}

/// Between both points the step is `C + τ(N − C)` with the `τ` that puts it on
/// the boundary. The radius is taken from `τ`, so no equation is solved here.
#[test]
fn a_middle_radius_ends_on_the_second_leg() {
    for Path {
        j,
        g,
        cauchy: c,
        newton: n,
    } in paths()
    {
        for tau in [0.01, 0.25, 0.5, 0.9] {
            let want = [c[0] + tau * (n[0] - c[0]), c[1] + tau * (n[1] - c[1])];
            assert_step(&j, g, norm(want), want, true);
        }
    }
}

/// A radius beyond the Gauss-Newton point leaves that step as it is.
#[test]
fn a_long_radius_takes_the_gauss_newton_step() {
    for Path { j, g, newton, .. } in paths() {
        assert_step(&j, g, 1.001 * norm(newton), newton, false);
    }
}

/// `J = (1 1)` has no Gauss-Newton point: the path ends at the Cauchy point.
#[test]
fn dependent_columns_end_the_path_at_the_cauchy_point() {
    let j = [vec![1.0, 1.0]];
    assert_step(&j, [1.0, 1.0], 2.0, [-0.5, -0.5], false);
    let edge = -0.5 * std::f64::consts::FRAC_1_SQRT_2;
    assert_step(&j, [1.0, 1.0], 0.5, [edge, edge], true);
}
