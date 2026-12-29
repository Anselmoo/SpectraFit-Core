//! The truncated conjugate-gradient step against closed forms.
//!
//! The model is `m(δ) = gᵀδ + ½‖Jδ‖²` within `‖δ‖ ≤ Δ`. For
//! `J = diag(1, 2, 3)` and `g = (1, 1, 1)` conjugate gradients pass the points
//! [`POINTS`], exact fractions from rational arithmetic, on straight lines; the last
//! one is the minimum `−(JᵀJ)⁻¹g`. A step that leaves the region ends where
//! its line crosses the boundary.

use faer::Mat;
use spectrafit_newton_cg::SteihaugStep;
use spectrafit_trust_region::{StepResult, Subproblem, SubproblemStep};

type Point = [f64; 3];

const POINTS: [Point; 4] = [
    [0.0, 0.0, 0.0],
    [-3.0 / 14.0, -3.0 / 14.0, -3.0 / 14.0],
    [-38.0 / 63.0, -103.0 / 252.0, -16.0 / 189.0],
    [-1.0, -1.0 / 4.0, -1.0 / 9.0],
];

/// A residual norm far above `‖g‖` asks for the full solution of the model.
const TIGHT: f64 = 1e20;

fn solve(diag: Point, g: Point, residual_norm: f64, radius: f64) -> StepResult {
    let jac = Mat::from_fn(3, 3, |i, c| if i == c { diag[i] } else { 0.0 });
    let grad = Mat::from_fn(3, 1, |i, _| g[i]);
    let sub = Subproblem::new(jac.as_ref(), grad.as_ref(), residual_norm);
    SteihaugStep.solve(&sub, radius)
}

/// Step, reported reduction `−m(δ)` and boundary flag.
fn assert_step(got: &StepResult, diag: Point, g: Point, want: Point, boundary: bool) {
    let mut reduction = 0.0;
    for i in 0..3 {
        let (v, w) = (got.step[(i, 0)], want[i]);
        assert!((v - w).abs() <= 1e-14, "{i}: {v} instead of {w}");
        reduction -= g[i] * w + 0.5 * (diag[i] * w).powi(2);
    }
    assert_eq!(got.hit_boundary, boundary, "{want:?}");
    let pred = got.predicted_reduction;
    assert!((pred - reduction).abs() <= 1e-13, "{want:?}: {pred}");
}

fn norm(v: Point) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

const DIAG: Point = [1.0, 2.0, 3.0];
const G: Point = [1.0, 1.0, 1.0];

/// On each of the three lines the step is the point at the part `τ` of the
/// line, for the radius that this point has; no equation is solved here.
#[test]
fn a_step_that_leaves_the_region_ends_on_the_boundary() {
    for (line, ends) in POINTS.windows(2).enumerate() {
        for tau in [0.01, 0.25, 0.5, 0.9] {
            let want: Point = std::array::from_fn(|i| ends[0][i] + tau * (ends[1][i] - ends[0][i]));
            println!("line {line}, part {tau}");
            assert_step(&solve(DIAG, G, TIGHT, norm(want)), DIAG, G, want, true);
        }
    }
}

/// Inside the region the step is the minimum with a tight inner tolerance and,
/// with the loosest one (0.5), the second point: the gradient of the model has
/// fallen to 0.707 of `‖g‖` at the first and to 0.454 at the second.
#[test]
fn a_step_inside_the_region_ends_at_its_tolerance() {
    let radius = 1.001 * norm(POINTS[3]);
    assert_step(&solve(DIAG, G, TIGHT, radius), DIAG, G, POINTS[3], false);
    assert_step(&solve(DIAG, G, 1.0, radius), DIAG, G, POINTS[2], false);
}

/// Along a direction with `Jd = 0` the model has no minimum, and the step
/// follows it to the boundary: at once for `g = (0, 1, 0)`, and from the first
/// point `(−2, −2, 0)` along the second axis for `g = (1, 1, 0)`.
#[test]
fn a_direction_without_curvature_is_followed_to_the_boundary() {
    let diag = [1.0, 0.0, 0.0];
    let g = [0.0, 1.0, 0.0];
    assert_step(&solve(diag, g, TIGHT, 0.7), diag, g, [0.0, -0.7, 0.0], true);
    let g = [1.0, 1.0, 0.0];
    let want = [-2.0, -(3.0_f64 * 3.0 - 4.0).sqrt(), 0.0];
    assert_step(&solve(diag, g, TIGHT, 3.0), diag, g, want, true);
}
