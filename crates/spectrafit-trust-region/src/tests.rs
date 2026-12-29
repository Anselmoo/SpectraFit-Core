//! Framework-level tests: the problem contract (matrix-free operators) and the
//! shared Δ-radius driver loop on synthetic problems — no graph, no models.
//! Method-specific convergence tests live in the method crates (e.g.
//! `spectrafit-levenberg-marquardt`); here the subproblem solvers are minimal
//! reference implementations (Cauchy point, exact Gauss–Newton) chosen so the
//! driver's termination and radius-update behaviour is what's under test.

use std::cell::RefCell;

use approx::assert_relative_eq;
use faer::{Mat, MatMut};
use spectrafit_types::CoreError;

use crate::{
    minimize_tr, scaled_cosine_optimality, StepResult, Subproblem, SubproblemStep, Termination,
    TrustRegionConfig, TrustRegionProblem,
};

/// Linear residual `r(x) = A·x − b`, constant Jacobian `J = A`.
struct LinearProblem {
    a: Vec<Vec<f64>>, // m × p, row-major
    b: Vec<f64>,      // m
    x: Vec<f64>,      // current params, p
    /// Parameter vector at every `jacobian_into` call, in call order. Lets a
    /// test name the point the driver's reported `gradient_norm` is supposed
    /// to refer to (the most recent Jacobian evaluation) without guessing.
    jac_points: Vec<Vec<f64>>,
}

impl TrustRegionProblem for LinearProblem {
    fn n_residuals(&self) -> usize {
        self.a.len()
    }
    fn n_params(&self) -> usize {
        self.x.len()
    }
    fn params(&self) -> Vec<f64> {
        self.x.clone()
    }
    fn set_params(&mut self, p: &[f64]) {
        self.x.copy_from_slice(p);
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        for (i, row) in self.a.iter().enumerate() {
            let dot: f64 = row.iter().zip(&self.x).map(|(a, x)| a * x).sum();
            r[(i, 0)] = dot - self.b[i];
        }
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        self.jac_points.push(self.x.clone());
        for (i, row) in self.a.iter().enumerate() {
            for (jx, &v) in row.iter().enumerate() {
                jac[(i, jx)] = v;
            }
        }
        Ok(())
    }
}

#[test]
fn matrix_free_operators_match_dense_jacobian() {
    // Constant Jacobian J = A (LinearProblem): the default apply_jacobian /
    // apply_jacobian_transpose must agree with explicit J·v and Jᵀ·u. This locks
    // the matrix-free contract that Krylov subproblem solvers (Steihaug) rely on.
    let a = vec![
        vec![1.0, 2.0, -1.0],
        vec![3.0, 1.0, 0.5],
        vec![-1.0, 1.0, 2.0],
        vec![2.0, -2.0, 1.0],
    ];
    let m = a.len();
    let p = a[0].len();
    let mut prob = LinearProblem {
        a: a.clone(),
        b: vec![0.0; m],
        x: vec![0.0; p],
        jac_points: Vec::new(),
    };

    // out = J·v
    let v = [0.7, -1.3, 0.25];
    let mut jv = vec![0.0; m];
    prob.apply_jacobian(&v, &mut jv).unwrap();
    for (i, row) in a.iter().enumerate() {
        let expected: f64 = row.iter().zip(&v).map(|(aij, vj)| aij * vj).sum();
        assert_relative_eq!(jv[i], expected, epsilon = 1e-12);
    }

    // out = Jᵀ·u
    let u = [0.4, -0.6, 1.1, 0.9];
    let mut jtu = vec![0.0; p];
    prob.apply_jacobian_transpose(&u, &mut jtu).unwrap();
    for (c, jtu_c) in jtu.iter().enumerate() {
        let expected: f64 = (0..m).map(|i| a[i][c] * u[i]).sum();
        assert_relative_eq!(*jtu_c, expected, epsilon = 1e-12);
    }
}

// ---------------------------------------------------------------------------
// Driver tests — minimize_tr termination paths and the NW Alg 4.1 Δ update.
// ---------------------------------------------------------------------------

/// Cauchy-point step: steepest descent to the model minimiser along `−g̃`,
/// clipped at the trust-region boundary. The weakest legitimate subproblem
/// solver — exercises the driver over many iterations.
struct CauchyStep;

impl SubproblemStep for CauchyStep {
    fn solve(&self, sub: &Subproblem<'_>, radius: f64) -> StepResult {
        let p = sub.n_params();
        let g = sub.gradient();
        let gnorm2 = g.squared_norm_l2();
        if gnorm2 == 0.0 {
            return StepResult {
                step: Mat::zeros(p, 1),
                predicted_reduction: 0.0,
                hit_boundary: false,
            };
        }
        let hg = sub.hvec(g);
        let ghg: f64 = (0..p).map(|i| g[(i, 0)] * hg[(i, 0)]).sum();
        let gnorm = gnorm2.sqrt();
        let tau_boundary = radius / gnorm;
        let tau_unconstrained = if ghg > 0.0 {
            gnorm2 / ghg
        } else {
            f64::INFINITY
        };
        let tau = tau_boundary.min(tau_unconstrained);
        let step = Mat::from_fn(p, 1, |i, _| -tau * g[(i, 0)]);
        let predicted_reduction = sub.predicted_reduction(step.as_ref());
        StepResult {
            step,
            predicted_reduction,
            hit_boundary: tau_boundary <= tau_unconstrained,
        }
    }
}

/// Exact Gauss–Newton step: solves `J̃ᵀJ̃·δ̃ = −g̃` by Gaussian elimination
/// (tests use p ≤ 3), clipped to the boundary. On a linear problem this jumps
/// to the least-squares optimum in a single accepted step.
struct GaussNewtonStep;

impl SubproblemStep for GaussNewtonStep {
    fn solve(&self, sub: &Subproblem<'_>, radius: f64) -> StepResult {
        let p = sub.n_params();
        let jac = sub.jacobian();
        let g = sub.gradient();
        // Dense normal-equations assembly is fine at test sizes.
        let mut h = vec![vec![0.0_f64; p + 1]; p]; // augmented [H | −g]
        for (r, row) in h.iter_mut().enumerate() {
            for c in 0..p {
                row[c] = (0..jac.nrows()).map(|i| jac[(i, r)] * jac[(i, c)]).sum();
            }
            row[p] = -g[(r, 0)];
        }
        // Gaussian elimination with partial pivoting.
        for col in 0..p {
            let pivot = (col..p)
                .max_by(|&x, &y| h[x][col].abs().total_cmp(&h[y][col].abs()))
                .unwrap_or(col);
            h.swap(col, pivot);
            let d = h[col][col];
            if d == 0.0 {
                return StepResult {
                    step: Mat::zeros(p, 1),
                    predicted_reduction: 0.0,
                    hit_boundary: false,
                };
            }
            let pivot_row = h[col].clone();
            for (r, row) in h.iter_mut().enumerate() {
                if r != col {
                    let f = row[col] / d;
                    for (cell, pv) in row.iter_mut().zip(&pivot_row).skip(col) {
                        *cell -= f * pv;
                    }
                }
            }
        }
        let mut step = Mat::from_fn(p, 1, |i, _| h[i][p] / h[i][i]);
        let norm = step.as_ref().squared_norm_l2().sqrt();
        let hit_boundary = norm > radius;
        if hit_boundary {
            let scale = radius / norm;
            step = Mat::from_fn(p, 1, |i, _| step[(i, 0)] * scale);
        }
        let predicted_reduction = sub.predicted_reduction(step.as_ref());
        StepResult {
            step,
            predicted_reduction,
            hit_boundary,
        }
    }
}

/// Degenerate solver: zero step, zero predicted reduction. The driver must
/// shrink Δ to the floor and stop with `NoImprovement` — never loop forever.
struct NullStep;

impl SubproblemStep for NullStep {
    fn solve(&self, sub: &Subproblem<'_>, _radius: f64) -> StepResult {
        StepResult {
            step: Mat::zeros(sub.n_params(), 1),
            predicted_reduction: 0.0,
            hit_boundary: false,
        }
    }
}

/// Wraps an inner solver, recording the radius the driver passes to each
/// `solve` call — the observable seam for the NW Alg 4.1 update rule.
struct RecordingStep<S: SubproblemStep> {
    inner: S,
    radii: RefCell<Vec<f64>>,
}

impl<S: SubproblemStep> SubproblemStep for RecordingStep<S> {
    fn solve(&self, sub: &Subproblem<'_>, radius: f64) -> StepResult {
        self.radii.borrow_mut().push(radius);
        self.inner.solve(sub, radius)
    }
}

/// Solver that wildly overestimates its predicted reduction: every step gets
/// ρ ≈ 0 and is rejected, so the driver must shrink Δ by 0.25 each retry.
struct OverconfidentStep;

impl SubproblemStep for OverconfidentStep {
    fn solve(&self, sub: &Subproblem<'_>, radius: f64) -> StepResult {
        let inner = CauchyStep.solve(sub, radius);
        StepResult {
            step: inner.step,
            predicted_reduction: 1e12,
            hit_boundary: inner.hit_boundary,
        }
    }
}

fn linear_problem(a: Vec<Vec<f64>>, b: Vec<f64>, x0: Vec<f64>) -> LinearProblem {
    LinearProblem {
        a,
        b,
        x: x0,
        jac_points: Vec::new(),
    }
}

/// `‖Aᵀ(A·x − b)‖∞` — the gradient infinity-norm of `½‖A·x − b‖²` at `x`,
/// computed independently of the driver so a test can pin which *point* the
/// driver's reported `gradient_norm` was taken at.
fn grad_inf_norm(a: &[Vec<f64>], b: &[f64], x: &[f64]) -> f64 {
    let r: Vec<f64> = a
        .iter()
        .zip(b)
        .map(|(row, bi)| row.iter().zip(x).map(|(aij, xj)| aij * xj).sum::<f64>() - bi)
        .collect();
    (0..x.len())
        .map(|c| {
            a.iter()
                .zip(&r)
                .map(|(row, ri)| row[c] * ri)
                .sum::<f64>()
                .abs()
        })
        .fold(0.0_f64, f64::max)
}

fn tr_config() -> TrustRegionConfig {
    TrustRegionConfig::default()
}

/// Pin faer's global parallelism to sequential dispatch. `minimize_tr`'s
/// "deterministic" guarantee (see its doc comment) holds only under a fixed
/// parallelism policy — `spectrafit-solver::fit` sets this for the whole
/// fit, but these framework-level tests call the driver directly, so a test
/// that compares iterates (a history vector or a final parameter/radius
/// value) exactly must set it itself rather than depend on faer's default.
fn seq() {
    faer::set_global_parallelism(faer::Par::Seq);
}

/// A · x0 == b exactly ⇒ zero cost before any iteration.
#[test]
fn residuals_zero_at_start_short_circuits() {
    let a = vec![vec![1.0, 2.0], vec![3.0, 1.0]];
    let x0 = vec![1.0, -1.0];
    let b = vec![-1.0, 2.0]; // A·x0
    let mut prob = linear_problem(a, b, x0.clone());
    let report = minimize_tr(&mut prob, &CauchyStep, &tr_config());
    assert_eq!(report.termination, Termination::ResidualsZero);
    assert!(report.termination.was_successful());
    assert_eq!(report.n_iter, 0);
    assert_eq!(report.n_residual_evals, 1);
    assert_eq!(report.cost, 0.0);
    assert_eq!(prob.params(), x0, "params must be untouched");
}

/// x0 at the normal-equations optimum of an inconsistent system ⇒ g = Jᵀr = 0
/// with nonzero cost ⇒ first-order optimality (Gtol) before any step.
#[test]
fn gtol_at_start_when_gradient_vanishes() {
    // Aᵀb = 0 for b = (1, 1, −1), so x0 = 0 is the least-squares optimum.
    let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let b = vec![1.0, 1.0, -1.0];
    let mut prob = linear_problem(a, b, vec![0.0, 0.0]);
    let report = minimize_tr(&mut prob, &CauchyStep, &tr_config());
    assert_eq!(report.termination, Termination::Gtol);
    assert!(report.termination.was_successful());
    assert_eq!(report.n_iter, 0);
    assert_relative_eq!(report.cost, 1.5, epsilon = 1e-12);
}

/// Consistent system, exact GN step, generous radius ⇒ one accepted step lands
/// on the optimum up to rounding and the driver reports zero residuals. That
/// step leaves a cost of ~1e-30, not exactly zero; the cosine `gtol` test does
/// not fire on a rounding-level residual (r is then not orthogonal to the
/// columns of J), so a second step takes the residuals to exact zero.
#[test]
fn gauss_newton_converges_in_one_step_on_consistent_system() {
    seq();
    let a = vec![vec![1.0, 2.0], vec![3.0, 1.0], vec![-1.0, 1.5]];
    let x_true = [2.0, -0.5];
    let b: Vec<f64> = a
        .iter()
        .map(|row| row[0] * x_true[0] + row[1] * x_true[1])
        .collect();
    let mut prob = linear_problem(a, b, vec![0.0, 0.0]);
    let cfg = TrustRegionConfig {
        delta0: 1e6,
        max_delta: 1e6,
        ..tr_config()
    };
    let report = minimize_tr(&mut prob, &GaussNewtonStep, &cfg);
    // The second Jacobian evaluation is at the first accepted step.
    let first = &prob.jac_points[1];
    assert_relative_eq!(first[0], x_true[0], epsilon = 1e-9);
    assert_relative_eq!(first[1], x_true[1], epsilon = 1e-9);
    assert_eq!(report.termination, Termination::ResidualsZero);
    assert_eq!(report.n_iter, 2);
    assert!(
        report.cost < 1e-18,
        "cost not driven to zero: {}",
        report.cost
    );
    let p = prob.params();
    assert_relative_eq!(p[0], x_true[0], epsilon = 1e-9);
    assert_relative_eq!(p[1], x_true[1], epsilon = 1e-9);
}

/// Inconsistent system ⇒ GN jumps to the normal-equations solution, then the
/// next outer iteration sees a vanishing gradient (Gtol). Pins both the final
/// parameters and the analytically-known optimal cost.
#[test]
fn gauss_newton_converges_to_normal_equations_solution() {
    seq();
    let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let b = vec![2.0, 1.0, 1.0];
    // AᵀA = [[2,1],[1,2]], Aᵀb = (3, 2) ⇒ x* = (4/3, 1/3), cost* = 2/3.
    let mut prob = linear_problem(a, b, vec![-3.0, 5.0]);
    let cfg = TrustRegionConfig {
        delta0: 1e6,
        max_delta: 1e6,
        ..tr_config()
    };
    let report = minimize_tr(&mut prob, &GaussNewtonStep, &cfg);
    assert!(
        report.termination.was_successful(),
        "unexpected termination: {:?}",
        report.termination
    );
    let p = prob.params();
    assert_relative_eq!(p[0], 4.0 / 3.0, epsilon = 1e-9);
    assert_relative_eq!(p[1], 1.0 / 3.0, epsilon = 1e-9);
    assert_relative_eq!(report.cost, 2.0 / 3.0, epsilon = 1e-9);
}

/// Problem whose residual evaluation fails ⇒ immediate NumericalError with an
/// infinite cost, no residual evals counted beyond the failed one.
#[test]
fn numerical_error_on_failing_residual_evaluation() {
    struct FailingProblem;
    impl TrustRegionProblem for FailingProblem {
        fn n_residuals(&self) -> usize {
            2
        }
        fn n_params(&self) -> usize {
            1
        }
        fn params(&self) -> Vec<f64> {
            vec![0.0]
        }
        fn set_params(&mut self, _p: &[f64]) {}
        fn residuals_into(&mut self, _r: MatMut<'_, f64>) -> Result<(), CoreError> {
            Err(CoreError::Eval("synthetic failure".into()))
        }
        fn jacobian_into(&mut self, _jac: MatMut<'_, f64>) -> Result<(), CoreError> {
            Ok(())
        }
    }
    let report = minimize_tr(&mut FailingProblem, &CauchyStep, &tr_config());
    assert_eq!(report.termination, Termination::NumericalError);
    assert!(!report.termination.was_successful());
    assert!(report.cost.is_infinite());
    assert_eq!(report.n_iter, 0);
    // The non-finite cost is not a point of the trajectory.
    assert!(report.cost_history.is_empty());
    assert!(report.gradient_norm_history.is_empty());
}

/// NaN residuals ⇒ non-finite cost ⇒ NumericalError before iterating.
#[test]
fn numerical_error_on_nan_residuals() {
    struct NanProblem;
    impl TrustRegionProblem for NanProblem {
        fn n_residuals(&self) -> usize {
            2
        }
        fn n_params(&self) -> usize {
            1
        }
        fn params(&self) -> Vec<f64> {
            vec![0.0]
        }
        fn set_params(&mut self, _p: &[f64]) {}
        fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
            r[(0, 0)] = f64::NAN;
            r[(1, 0)] = 1.0;
            Ok(())
        }
        fn jacobian_into(&mut self, _jac: MatMut<'_, f64>) -> Result<(), CoreError> {
            Ok(())
        }
    }
    let report = minimize_tr(&mut NanProblem, &CauchyStep, &tr_config());
    assert_eq!(report.termination, Termination::NumericalError);
    assert_eq!(report.n_iter, 0);
    assert!(report.cost.is_nan());
    assert!(report.cost_history.is_empty());
    assert!(report.gradient_norm_history.is_empty());
}

/// Impossible tolerances + inconsistent system ⇒ the only exit is the
/// residual-evaluation budget. The driver must respect max_nfev.
#[test]
fn max_eval_budget_is_respected() {
    let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let b = vec![2.0, 1.0, 1.0];
    let mut prob = linear_problem(a, b, vec![-3.0, 5.0]);
    let cfg = TrustRegionConfig {
        ftol: 0.0,
        xtol: 0.0,
        gtol: 0.0,
        max_nfev: 5,
        ..tr_config()
    };
    let report = minimize_tr(&mut prob, &CauchyStep, &cfg);
    assert_eq!(report.termination, Termination::MaxEval);
    assert!(!report.termination.was_successful());
    assert!(report.n_residual_evals >= 5);
    // One overshoot at most: the check sits after the trial evaluation.
    assert!(report.n_residual_evals <= 6);
}

/// A degenerate subproblem (zero step, zero predicted reduction) must shrink Δ
/// to the floor and stop with NoImprovement — never spin forever.
#[test]
fn no_improvement_on_degenerate_subproblem() {
    let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let b = vec![2.0, 1.0, 1.0];
    let mut prob = linear_problem(a, b, vec![-3.0, 5.0]);
    let report = minimize_tr(&mut prob, &NullStep, &tr_config());
    assert_eq!(report.termination, Termination::NoImprovement);
    assert!(!report.termination.was_successful());
    assert_eq!(report.n_iter, 0);
}

/// Rejected steps (ρ ≈ 0) must shrink Δ by exactly 0.25 per retry — the
/// contraction half of Nocedal–Wright Algorithm 4.1, observed through the
/// radius the driver hands to each solve call.
#[test]
fn radius_shrinks_by_quarter_on_rejected_steps() {
    seq();
    let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let b = vec![2.0, 1.0, 1.0];
    let mut prob = linear_problem(a, b, vec![-3.0, 5.0]);
    let step = RecordingStep {
        inner: OverconfidentStep,
        radii: RefCell::new(Vec::new()),
    };
    let cfg = TrustRegionConfig {
        max_nfev: 4,
        ..tr_config()
    };
    let report = minimize_tr(&mut prob, &step, &cfg);
    assert_eq!(report.termination, Termination::MaxEval);
    let radii = step.radii.borrow();
    assert!(
        radii.len() >= 3,
        "expected several solve calls, got {radii:?}"
    );
    for w in radii.windows(2) {
        assert_relative_eq!(w[1], w[0] * 0.25, epsilon = 1e-15);
    }
}

/// Very good boundary steps (ρ ≈ 1 on a linear problem, where the quadratic
/// model is exact) must double Δ — the expansion half of NW Algorithm 4.1.
#[test]
fn radius_doubles_on_good_boundary_steps() {
    seq();
    let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let b = vec![2.0, 1.0, 1.0];
    let mut prob = linear_problem(a, b, vec![-3.0, 5.0]);
    let step = RecordingStep {
        inner: CauchyStep,
        radii: RefCell::new(Vec::new()),
    };
    // Tiny initial radius: the first Cauchy steps are boundary-clipped with
    // ρ = 1 (linear ⇒ model exact), so Δ must double call over call.
    let cfg = TrustRegionConfig {
        delta0: 1e-3,
        ..tr_config()
    };
    let report = minimize_tr(&mut prob, &step, &cfg);
    assert!(
        report.termination.was_successful(),
        "unexpected termination: {:?}",
        report.termination
    );
    let radii = step.radii.borrow();
    assert!(
        radii.len() >= 3,
        "expected several solve calls, got {radii:?}"
    );
    assert_relative_eq!(radii[0], 1e-3, epsilon = 1e-15);
    assert_relative_eq!(radii[1], 2e-3, epsilon = 1e-15);
    assert_relative_eq!(radii[2], 4e-3, epsilon = 1e-15);
}

/// Report bookkeeping: histories are parallel arrays ending at the terminal
/// cost, index 0 is the initial point, and params_history stays empty (this
/// driver documents that it does not record the θ trajectory).
#[test]
fn report_history_invariants_hold() {
    seq();
    let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let b = vec![2.0, 1.0, 1.0];
    let x0 = vec![-3.0, 5.0];
    // Initial cost ½‖A·x0 − b‖².
    let initial_cost: f64 = 0.5
        * a.iter()
            .zip(&b)
            .map(|(row, bi)| {
                let r = row[0] * x0[0] + row[1] * x0[1] - bi;
                r * r
            })
            .sum::<f64>();
    let mut prob = linear_problem(a, b, x0);
    let cfg = TrustRegionConfig {
        delta0: 1e6,
        max_delta: 1e6,
        ..tr_config()
    };
    let report = minimize_tr(&mut prob, &GaussNewtonStep, &cfg);
    assert_eq!(
        report.cost_history.len(),
        report.gradient_norm_history.len()
    );
    assert!(!report.cost_history.is_empty());
    assert_relative_eq!(report.cost_history[0], initial_cost, epsilon = 1e-9);
    assert_relative_eq!(
        *report.cost_history.last().unwrap(),
        report.cost,
        epsilon = 1e-12
    );
    assert!(report.params_history.is_empty());
    // Cost history is non-increasing: the driver only records accepted points.
    for w in report.cost_history.windows(2) {
        assert!(
            w[1] <= w[0] + 1e-12,
            "cost increased: {:?}",
            report.cost_history
        );
    }
}

/// A stall against an active bound with ~zero projected gradient is a
/// constrained optimum and must terminate as SUCCESS (Gtol via the
/// Coleman–Li-scaled measure), not a NoImprovement failure. Mirrors the LM
/// driver's test; the Δ-radius driver shares both fixes (scaled optimality
/// at the gtol gate, applied-step gain ratio on clipped proposals).
#[test]
fn bound_pinned_optimum_terminates_as_success() {
    seq();
    struct BoundedProblem {
        x: f64,
    }
    impl TrustRegionProblem for BoundedProblem {
        fn n_residuals(&self) -> usize {
            1
        }
        fn n_params(&self) -> usize {
            1
        }
        fn params(&self) -> Vec<f64> {
            vec![self.x]
        }
        fn set_params(&mut self, p: &[f64]) {
            self.x = p[0].clamp(0.0, 1.0);
        }
        fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
            r[(0, 0)] = self.x - 2.0;
            Ok(())
        }
        fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
            jac[(0, 0)] = 1.0;
            Ok(())
        }
        fn trust_scaling(&self, grad: &[f64]) -> Option<Vec<f64>> {
            let g = grad[0];
            let dist = if g < 0.0 {
                1.0 - self.x
            } else if g > 0.0 {
                self.x
            } else {
                (1.0 - self.x).min(self.x)
            };
            Some(vec![dist.clamp(1e-9, 1.0)])
        }
    }
    let mut prob = BoundedProblem { x: 0.5 };
    let report = minimize_tr(&mut prob, &CauchyStep, &tr_config());
    assert!(
        report.termination.was_successful(),
        "bound-pinned optimum misclassified: {:?} (gnorm {})",
        report.termination,
        report.gradient_norm
    );
    assert_relative_eq!(prob.x, 1.0, epsilon = 1e-9);
}

/// `Report.gradient_norm` means `‖Jᵀr‖∞` at the most recent point where the
/// Jacobian was evaluated (the start of the final outer iteration) — NOT a
/// mixed product of the stale Jacobian with the post-step residual. The
/// `MaxEval` exit that fires straight after an accepted step used to
/// recompute `(Jᵀ r_new).norm_max()` with the OLD `J`, which is neither the
/// gradient at the old point nor at the new one.
#[test]
fn max_eval_gradient_norm_is_taken_at_the_last_jacobian_point() {
    seq();
    let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let b = vec![2.0, 1.0, 1.0];
    let mut prob = linear_problem(a.clone(), b.clone(), vec![-3.0, 5.0]);
    let cfg = TrustRegionConfig {
        ftol: 0.0,
        xtol: 0.0,
        gtol: 0.0,
        max_nfev: 3,
        ..tr_config()
    };
    let report = minimize_tr(&mut prob, &CauchyStep, &cfg);
    assert_eq!(report.termination, Termination::MaxEval);

    let x_jac = prob
        .jac_points
        .last()
        .expect("a Jacobian was evaluated")
        .clone();
    let x_final = prob.params();
    assert_ne!(
        x_jac, x_final,
        "this test only bites when the budget runs out AFTER an accepted step"
    );

    assert_relative_eq!(
        report.gradient_norm,
        grad_inf_norm(&a, &b, &x_jac),
        epsilon = 1e-12
    );
    assert_relative_eq!(
        report.gradient_norm,
        *report.gradient_norm_history.last().unwrap(),
        epsilon = 1e-12
    );
}

/// `eta` is the acceptance threshold `ρ > eta`, and the Δ update shrinks the
/// radius only when `ρ < 0.25`. An `eta ≥ 0.25` therefore opens a band
/// (`ρ ∈ (0.25, eta]`) where a step is rejected but Δ is left unchanged — the
/// subloop then re-solves the identical subproblem at the identical radius and
/// spins until the eval budget runs out. A debug build must catch that
/// misconfiguration at entry rather than burn the budget.
#[test]
#[should_panic(expected = "eta must be < 0.25")]
fn eta_at_or_above_quarter_is_rejected_in_debug() {
    let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let b = vec![2.0, 1.0, 1.0];
    let mut prob = linear_problem(a, b, vec![-3.0, 5.0]);
    let cfg = TrustRegionConfig {
        eta: 0.5,
        ..tr_config()
    };
    let _ = minimize_tr(&mut prob, &CauchyStep, &cfg);
}

/// Residuals `(x₁, x₁ − 2)` with a NaN first Jacobian column, as a kernel
/// evaluated at a singular point gives; `x₁ = 1` zeroes the finite gradient
/// component. `scaled` makes the problem report a trust scaling.
struct NanColumnProblem {
    x: [f64; 2],
    scaled: bool,
}

impl TrustRegionProblem for NanColumnProblem {
    fn n_residuals(&self) -> usize {
        2
    }
    fn n_params(&self) -> usize {
        2
    }
    fn params(&self) -> Vec<f64> {
        self.x.to_vec()
    }
    fn set_params(&mut self, p: &[f64]) {
        self.x = [p[0], p[1]];
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        r[(0, 0)] = self.x[1];
        r[(1, 0)] = self.x[1] - 2.0;
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        jac[(0, 0)] = f64::NAN;
        jac[(1, 0)] = f64::NAN;
        jac[(0, 1)] = 1.0;
        jac[(1, 1)] = 1.0;
        Ok(())
    }
    fn trust_scaling(&self, grad: &[f64]) -> Option<Vec<f64>> {
        self.scaled.then(|| vec![1.0; grad.len()])
    }
}

/// A NaN gradient component is never read as zero: no `gtol` stop at a point
/// whose only finite gradient component vanishes.
#[test]
fn a_nan_gradient_never_passes_gtol() {
    seq();
    for scaled in [true, false] {
        let mut prob = NanColumnProblem {
            x: [0.0, 1.0],
            scaled,
        };
        let report = minimize_tr(&mut prob, &CauchyStep, &tr_config());
        assert_ne!(
            report.termination,
            Termination::Gtol,
            "scaled = {scaled}: {report:?}"
        );
        assert!(!report.termination.was_successful(), "scaled = {scaled}");
    }
}

/// `max_i |v_i g_i| / (‖J_i‖ ‖r‖)` on a hand-computed case: cosines 3/20 and
/// 4/50, the larger one wins.
#[test]
fn the_cosine_measure_is_the_largest_column_cosine() {
    let m = scaled_cosine_optimality(&[3.0, -4.0], None, &[2.0, 5.0], 10.0);
    assert_eq!(m, 0.15);
}

/// The bound scaling multiplies each gradient component before the cosine.
#[test]
fn the_cosine_measure_applies_the_bound_scaling() {
    let m = scaled_cosine_optimality(&[3.0, -4.0], Some(&[0.1, 1.0]), &[2.0, 5.0], 10.0);
    assert_eq!(m, 4.0 / 50.0);
    let m = scaled_cosine_optimality(&[3.0, -4.0], Some(&[1.0, 0.5]), &[2.0, 5.0], 10.0);
    assert_eq!(m, 0.15);
}

/// A zero column is skipped (its parameter does not move the residuals); a
/// vanishing residual vector gives 0.
#[test]
fn zero_columns_and_zero_residuals_give_no_cosine() {
    assert_eq!(
        scaled_cosine_optimality(&[0.0, -4.0], None, &[0.0, 5.0], 10.0),
        4.0 / 50.0
    );
    assert_eq!(scaled_cosine_optimality(&[0.0], None, &[0.0], 10.0), 0.0);
    assert_eq!(
        scaled_cosine_optimality(&[0.0, 0.0], None, &[2.0, 5.0], 0.0),
        0.0
    );
}

/// The subproblem hands the residual norm it was built with to the step.
#[test]
fn the_subproblem_carries_the_residual_norm() {
    let j = Mat::<f64>::identity(2, 2);
    let g = Mat::<f64>::zeros(2, 1);
    assert_eq!(
        Subproblem::new(j.as_ref(), g.as_ref(), 2.5).residual_norm(),
        2.5
    );
}

/// One input of the measure: gradient, bound scaling, column norms, `‖r‖`.
type MeasureInput<'a> = (&'a [f64], Option<&'a [f64]>, &'a [f64], f64);

/// Every non-finite input makes the measure `+∞`, so `gtol` cannot fire;
/// `f64::max` alone would drop a NaN and read it as a zero gradient.
#[test]
fn a_non_finite_input_never_reads_as_stationary() {
    let cases: [MeasureInput<'_>; 7] = [
        (&[f64::NAN, 0.0], None, &[1.0, 1.0], 1.0),
        (&[0.0, f64::INFINITY], None, &[1.0, 1.0], 1.0),
        (&[0.0, 0.0], None, &[f64::NAN, 1.0], 1.0),
        (&[0.0, 0.0], None, &[1.0, f64::INFINITY], 1.0),
        (&[0.0, 0.0], None, &[1.0, 1.0], f64::NAN),
        (&[0.0, 0.0], None, &[1.0, 1.0], f64::INFINITY),
        (&[1.0, 0.0], Some(&[f64::NAN, 1.0]), &[1.0, 1.0], 1.0),
    ];
    for (g, v, c, r) in cases {
        assert_eq!(
            scaled_cosine_optimality(g, v, c, r),
            f64::INFINITY,
            "g={g:?} v={v:?} c={c:?} r={r}"
        );
    }
    // A NaN gradient is caught before the zero-residual shortcut.
    assert_eq!(
        scaled_cosine_optimality(&[f64::NAN], None, &[1.0], 0.0),
        f64::INFINITY
    );
}

/// Scaling the data (`r → S r`, `J → S J`, so `g → S² g`) leaves the measure
/// unchanged, and so does a change of one parameter's units (`J_i → c J_i`,
/// `g_i → c g_i`). Powers of two make both exact.
#[test]
fn the_cosine_measure_is_free_of_data_and_parameter_units() {
    let g = [0.3, -1.7, 2.9];
    let c = [1.1, 4.0, 0.7];
    let r = 3.3;
    let base = scaled_cosine_optimality(&g, None, &c, r);
    for s in [2f64.powi(-40), 2f64.powi(-20), 2f64.powi(27)] {
        let gs: Vec<f64> = g.iter().map(|x| x * s * s).collect();
        let cs: Vec<f64> = c.iter().map(|x| x * s).collect();
        assert_eq!(
            scaled_cosine_optimality(&gs, None, &cs, r * s),
            base,
            "S={s:e}"
        );
    }
    let unit = 2f64.powi(13);
    let gu = [g[0], g[1] * unit, g[2]];
    let cu = [c[0], c[1] * unit, c[2]];
    assert_eq!(scaled_cosine_optimality(&gu, None, &cu, r), base);
}

/// `y ≈ a·exp(−b t) + c` on 30 points with a fixed ripple, residuals and
/// Jacobian multiplied by the data scale `s`: the same fit in other units.
struct ScaledDecay {
    s: f64,
    x: [f64; 3],
}

impl ScaledDecay {
    fn t(i: usize) -> f64 {
        0.2 * i as f64
    }
    fn y(i: usize) -> f64 {
        let t = Self::t(i);
        2.0 * (-0.7 * t).exp() + 0.3 + 0.01 * ((7 * i % 11) as f64 / 11.0 - 0.5)
    }
}

impl TrustRegionProblem for ScaledDecay {
    fn n_residuals(&self) -> usize {
        30
    }
    fn n_params(&self) -> usize {
        3
    }
    fn params(&self) -> Vec<f64> {
        self.x.to_vec()
    }
    fn set_params(&mut self, p: &[f64]) {
        self.x = [p[0], p[1], p[2]];
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        let [a, b, c] = self.x;
        for i in 0..30 {
            r[(i, 0)] = self.s * (a * (-b * Self::t(i)).exp() + c - Self::y(i));
        }
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        let [a, b, _] = self.x;
        for i in 0..30 {
            let e = (-b * Self::t(i)).exp();
            jac[(i, 0)] = self.s * e;
            jac[(i, 1)] = -self.s * a * Self::t(i) * e;
            jac[(i, 2)] = self.s;
        }
        Ok(())
    }
}

/// At the drivers' default tolerance (1e-12 from the options), a fit of the
/// same problem in data units scaled by `S` ends with the same termination,
/// the same iterations within one and the same parameters to 1e-9. The
/// absolute `‖Jᵀr‖∞ ≤ gtol` stopped the `S = 1e-12` fit at its start point.
/// `max_delta` is lifted: it is an absolute radius in scaled units, which
/// carry the data scale, so at `S ≥ 1e4` it caps the steps (29 iterations
/// against 7 at `S = 1`); that limit is not part of the
/// stopping rules.
#[test]
fn the_driver_is_invariant_under_the_data_scale() {
    seq();
    let cfg = TrustRegionConfig {
        ftol: 1e-12,
        xtol: 1e-12,
        gtol: 1e-12,
        max_delta: f64::INFINITY,
        ..tr_config()
    };
    let solve = |s: f64| {
        let mut prob = ScaledDecay {
            s,
            x: [1.0, 1.0, 0.0],
        };
        let report = minimize_tr(&mut prob, &GaussNewtonStep, &cfg);
        (report, prob.x)
    };
    let (reference, x_ref) = solve(1.0);
    assert!(reference.termination.was_successful(), "{reference:?}");
    for s in [1e-12, 1e-8, 1e-4, 1e4, 1e8] {
        let (report, x) = solve(s);
        assert_eq!(report.termination, reference.termination, "S={s:e}");
        assert!(
            report.n_iter.abs_diff(reference.n_iter) <= 1,
            "S={s:e}: {} vs {}",
            report.n_iter,
            reference.n_iter
        );
        for (got, want) in x.iter().zip(&x_ref) {
            assert_relative_eq!(*got, *want, max_relative = 1e-9);
        }
    }
}

/// Solver whose predicted reduction is `pred` at every radius.
struct FixedPrediction {
    pred: f64,
}

impl SubproblemStep for FixedPrediction {
    fn solve(&self, sub: &Subproblem<'_>, _radius: f64) -> StepResult {
        StepResult {
            step: Mat::zeros(sub.n_params(), 1),
            predicted_reduction: self.pred,
            hit_boundary: true,
        }
    }
}

/// The end of a run from the radius `delta0` whose subproblem solver is `inner`, with every radius
/// it was asked for. Panics after 5000 rounds, so that an endless loop fails instead of hanging.
fn rounds_of<S: SubproblemStep>(inner: S, delta0: f64, max_nfev: usize) -> (Termination, Vec<f64>) {
    struct Counted<S: SubproblemStep>(RecordingStep<S>);
    impl<S: SubproblemStep> SubproblemStep for Counted<S> {
        fn solve(&self, sub: &Subproblem<'_>, radius: f64) -> StepResult {
            let rounds = self.0.radii.borrow().len();
            assert!(rounds < 5000, "an endless loop at radius {radius:e}");
            self.0.solve(sub, radius)
        }
    }
    seq();
    let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let mut prob = linear_problem(a, vec![2.0, 1.0, 1.0], vec![-3.0, 5.0]);
    let step = Counted(RecordingStep {
        inner,
        radii: RefCell::new(Vec::new()),
    });
    let cfg = TrustRegionConfig {
        delta0,
        max_nfev,
        ..tr_config()
    };
    let report = minimize_tr(&mut prob, &step, &cfg);
    assert_eq!(report.n_iter, 0);
    (report.termination, step.0.radii.into_inner())
}

/// An infinite radius stays infinite however often it is shrunk, so a model without a usable
/// prediction there ends the run in the first round, as a numerical failure.
#[test]
fn an_infinite_radius_without_a_usable_prediction_is_a_numerical_error() {
    for pred in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
        let (end, radii) = rounds_of(FixedPrediction { pred }, f64::INFINITY, 10_000);
        assert_eq!(end, Termination::NumericalError, "{pred}");
        assert_eq!(radii, [f64::INFINITY], "{pred}");
    }
}

/// The largest finite radius reaches the stop threshold before the limit on the rounds, so the limit
/// changes no run with a finite radius.
#[test]
fn every_finite_radius_reaches_the_threshold_before_the_limit() {
    for (delta0, rounds) in [(f64::MAX, 1022), (1.0, 510), (f64::MIN_POSITIVE * 4.0, 1)] {
        let (end, radii) = rounds_of(NullStep, delta0, 10_000);
        assert_eq!(end, Termination::NoImprovement, "{delta0:e}");
        assert_eq!(radii.len(), rounds, "{delta0:e}");
        assert!(radii.len() < crate::driver::MAX_ROUNDS, "{delta0:e}");
    }
}

/// Trials rejected at an infinite radius use up the evaluation budget, also one above the limit
/// on rounds without an evaluation, and report it as such.
#[test]
fn rejected_trials_at_an_infinite_radius_end_with_the_budget() {
    for budget in [10, crate::driver::MAX_ROUNDS, 2 * crate::driver::MAX_ROUNDS] {
        let rejected = FixedPrediction { pred: 1e12 };
        let (end, radii) = rounds_of(rejected, f64::INFINITY, budget);
        // One evaluation is the starting point.
        assert_eq!((end, radii.len()), (Termination::MaxEval, budget - 1));
    }
}

/// Two steps and a cancelled run: the report has the point and the counts of the two steps and no
/// success. The steepest descent of this problem needs many more.
#[test]
fn cancel_after_two_steps() {
    use crate::{init, postprocess, step, terminate, StepOutcome};
    seq();
    let start = || {
        linear_problem(
            vec![vec![1.0, 0.0], vec![0.0, 3.0], vec![1.0, 1.0]],
            vec![2.0, -1.0, 5.0],
            vec![7.0, 4.0],
        )
    };
    let config = tr_config();
    let mut whole = start();
    let end = minimize_tr(&mut whole, &CauchyStep, &config);
    assert!(
        end.termination.was_successful() && end.n_iter > 2,
        "{end:?}"
    );

    let mut problem = start();
    let mut run = init(&mut problem, &CauchyStep, &config);
    assert_eq!(step(&mut run), StepOutcome::Accepted);
    assert_eq!(step(&mut run), StepOutcome::Accepted);
    assert_eq!(terminate(&run), None);
    run.cancel();
    assert_eq!(terminate(&run), Some(Termination::Cancelled));
    assert_eq!(
        step(&mut run),
        StepOutcome::Finished(Termination::Cancelled)
    );
    let report = postprocess(run);
    assert_eq!(report.termination, Termination::Cancelled);
    assert!(!report.termination.was_successful());
    assert_eq!(report.n_iter, 2);
    assert_eq!(report.cost_history[..], end.cost_history[..3]);

    // A run that has ended keeps its reason, and one that is given up is a cancelled one.
    let mut problem = start();
    let mut run = init(&mut problem, &CauchyStep, &config);
    while terminate(&run).is_none() {
        step(&mut run);
    }
    run.cancel();
    assert_eq!(postprocess(run).termination, end.termination);
    let mut problem = start();
    let run = init(&mut problem, &CauchyStep, &config);
    assert_eq!(postprocess(run).termination, Termination::Cancelled);
}

/// Without an implementation of their own the normal equations come from the Jacobian, and the compressed
/// rows are the Jacobian beside the residuals.
#[test]
fn the_normal_equations_default_to_the_jacobian() {
    let mut problem = LinearProblem {
        a: vec![vec![3.0, 0.0], vec![4.0, 0.0], vec![1.0, 2.0]],
        b: vec![0.0; 3],
        x: vec![0.0; 2],
        jac_points: Vec::new(),
    };
    let r = Mat::from_fn(3, 1, |i, _| [1.0, -1.0, 2.0][i]);
    let normal = problem.normal_equations(&r).expect("a Jacobian");
    let want = Mat::from_fn(2, 2, |i, c| [[26.0, 2.0], [2.0, 4.0]][i][c]);
    assert_eq!(normal.matrix.to_dense(), want);
    assert_eq!(normal.gradient, Mat::from_fn(2, 1, |i, _| [1.0, 4.0][i]));
    assert_relative_eq!(normal.column_norms[0], 26.0_f64.sqrt());
    assert_eq!(normal.column_norms[1], 2.0);
    let rows = problem.compressed_rows(&r).expect("a Jacobian");
    let want = [[3.0, 0.0, 1.0], [4.0, 0.0, -1.0], [1.0, 2.0, 2.0]];
    assert_eq!(rows, Mat::from_fn(3, 3, |i, c| want[i][c]));
}
