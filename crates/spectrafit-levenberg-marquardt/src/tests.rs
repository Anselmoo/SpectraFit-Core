//! Self-contained convergence tests on synthetic problems — no graph, no models.

use approx::assert_relative_eq;
use faer::{Mat, MatMut};
use spectrafit_types::CoreError;

use crate::{
    init, minimize, postprocess, resume, select_regime, step, terminate, ArrowBlock, ArrowMatrix,
    LmState, NormalEquations, Report, ResumeError, StepFactor, StepKind, StepOutcome,
    StrategyConfig, Termination, TrustRegionProblem,
};

#[path = "../tests/common/problems.rs"]
mod problems;
#[path = "../tests/common/recorded.rs"]
mod recorded;
#[path = "../tests/common/trajectory.rs"]
mod trajectory;

use problems::{golden_problem, LinearProblem, RosenbrockProblem, TwoExpProblem};
use trajectory::{fnv1a_vecs, recorded_points, Trajectory};

const KINDS: [StepKind; 3] = [
    StepKind::NormalEqLlt,
    StepKind::SvdSecular,
    StepKind::NormalBlocks,
];

fn cfg(kind: StepKind) -> StrategyConfig {
    StrategyConfig {
        kind,
        ..Default::default()
    }
}

/// Pin faer's global parallelism to sequential dispatch. `minimize`'s
/// "deterministic" guarantee (see its doc comment) holds only under a fixed
/// parallelism policy — `spectrafit-solver::fit` sets this for the whole
/// fit, but these framework-level tests call the driver directly, so a test
/// that compares iterates (a history vector or a final parameter value)
/// exactly must set it itself rather than depend on faer's default.
fn seq() {
    faer::set_global_parallelism(faer::Par::Seq);
}

#[test]
fn linear_problem_recovers_least_squares_solution_normal_eq() {
    seq();
    // Overdetermined: 3 eqs, 2 unknowns. True x = [2, -1]; exactly consistent.
    let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let true_x = [2.0, -1.0];
    let b: Vec<f64> = a
        .iter()
        .map(|row| row[0] * true_x[0] + row[1] * true_x[1])
        .collect();
    let mut prob = LinearProblem {
        a,
        b,
        x: vec![0.0, 0.0],
        jac_points: Vec::new(),
    };
    let report = minimize(&mut prob, &cfg(StepKind::NormalEqLlt));
    assert!(report.termination.was_successful(), "{:?}", report);
    assert_relative_eq!(prob.x[0], 2.0, epsilon = 1e-8);
    assert_relative_eq!(prob.x[1], -1.0, epsilon = 1e-8);
    assert!(report.cost < 1e-16, "cost = {}", report.cost);
}

#[test]
fn linear_problem_recovers_least_squares_solution_svd() {
    seq();
    let a = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![1.0, 1.0]];
    let true_x = [2.0, -1.0];
    let b: Vec<f64> = a
        .iter()
        .map(|row| row[0] * true_x[0] + row[1] * true_x[1])
        .collect();
    let mut prob = LinearProblem {
        a,
        b,
        x: vec![0.0, 0.0],
        jac_points: Vec::new(),
    };
    let report = minimize(&mut prob, &cfg(StepKind::SvdSecular));
    assert!(report.termination.was_successful(), "{:?}", report);
    assert_relative_eq!(prob.x[0], 2.0, epsilon = 1e-8);
    assert_relative_eq!(prob.x[1], -1.0, epsilon = 1e-8);
}

#[test]
fn both_step_kinds_agree_on_linear_solution() {
    seq();
    let a = vec![
        vec![1.0, 2.0],
        vec![3.0, 1.0],
        vec![-1.0, 1.0],
        vec![2.0, -2.0],
    ];
    let b = vec![1.0, 2.0, 0.5, -0.3];
    let solve = |kind| {
        let mut prob = LinearProblem {
            a: a.clone(),
            b: b.clone(),
            x: vec![0.0, 0.0],
            jac_points: Vec::new(),
        };
        let _ = minimize(&mut prob, &cfg(kind));
        prob.x
    };
    let ne = solve(StepKind::NormalEqLlt);
    let svd = solve(StepKind::SvdSecular);
    assert_relative_eq!(ne[0], svd[0], epsilon = 1e-7);
    assert_relative_eq!(ne[1], svd[1], epsilon = 1e-7);
}

#[test]
fn rosenbrock_converges_to_minimum() {
    seq();
    let mut prob = RosenbrockProblem { x: [-1.2, 1.0] };
    let report = minimize(&mut prob, &cfg(StepKind::NormalEqLlt));
    assert!(report.termination.was_successful(), "{:?}", report);
    assert_relative_eq!(prob.x[0], 1.0, epsilon = 1e-6);
    assert_relative_eq!(prob.x[1], 1.0, epsilon = 1e-6);
    assert!(report.cost < 1e-12, "cost = {}", report.cost);
}

#[test]
fn rosenbrock_converges_via_svd() {
    seq();
    let mut prob = RosenbrockProblem { x: [-1.2, 1.0] };
    let report = minimize(&mut prob, &cfg(StepKind::SvdSecular));
    assert!(report.termination.was_successful(), "{:?}", report);
    assert_relative_eq!(prob.x[0], 1.0, epsilon = 1e-6);
    assert_relative_eq!(prob.x[1], 1.0, epsilon = 1e-6);
}

#[test]
fn geodesic_speeds_up_sloppy_two_exponential() {
    seq();
    let k_true = [0.9_f64, 1.4_f64]; // nearby rates ⇒ sloppy
    let k_init = [0.4_f64, 2.4_f64];

    // Plain LM baseline.
    let mut p_lm = TwoExpProblem::new(k_true, k_init);
    let rep_lm = minimize(&mut p_lm, &cfg(StepKind::NormalEqLlt));

    // Geodesic-accelerated.
    let mut p_geo = TwoExpProblem::new(k_true, k_init);
    let cfg_geo = StrategyConfig {
        geodesic: true,
        ..cfg(StepKind::NormalEqLlt)
    };
    let rep_geo = minimize(&mut p_geo, &cfg_geo);

    // Both converge to the same (rate-symmetric) optimum.
    assert!(rep_lm.termination.was_successful(), "lm: {:?}", rep_lm);
    assert!(rep_geo.termination.was_successful(), "geo: {:?}", rep_geo);
    assert!(rep_geo.cost < 1e-12, "geodesic cost {}", rep_geo.cost);
    // Recovered rates (allow the k₁↔k₂ symmetry).
    let mut got = p_geo.k;
    got.sort_by(|a, b| a.partial_cmp(b).unwrap());
    assert_relative_eq!(got[0], 0.9, max_relative = 1e-4);
    assert_relative_eq!(got[1], 1.4, max_relative = 1e-4);
    // On this sloppy surface geodesic should not need more accepted iterations
    // than plain LM (typically fewer).
    assert!(
        rep_geo.n_iter <= rep_lm.n_iter,
        "geodesic n_iter={} should be ≤ LM n_iter={}",
        rep_geo.n_iter,
        rep_lm.n_iter
    );
}

#[test]
fn regime_selector_picks_paths() {
    assert_eq!(select_regime(100_000, 3), StepKind::NormalEqLlt); // n ≫ p
    assert_eq!(select_regime(2_000, 150), StepKind::SvdSecular); // large p
    assert_eq!(select_regime(10, 8), StepKind::NormalEqLlt); // borderline → NE
}

#[test]
fn params_history_records_theta_trajectory_converging_to_truth() {
    seq();
    // Invariant V (V3) raw material: the LM driver records the free-parameter
    // vector θ at every accepted point, lock-step with cost_history, and the
    // trajectory approaches the known truth (1, 1). This is what the
    // convergence-to-truth metric dₖ = ‖(θₖ − θ_true)/s‖₂ is computed from.
    let theta_true = [1.0_f64, 1.0];
    let mut prob = RosenbrockProblem { x: [-1.2, 1.0] };
    let report = minimize(&mut prob, &cfg(StepKind::NormalEqLlt));
    assert!(report.termination.was_successful(), "{:?}", report);

    // Lock-step length invariant with the cost trajectory.
    assert_eq!(
        report.params_history.len(),
        report.cost_history.len(),
        "params_history must be recorded once per cost_history entry"
    );
    // A multi-step descent on Rosenbrock records more than the initial point.
    assert!(
        report.params_history.len() >= 2,
        "expected a multi-point θ trajectory, got {}",
        report.params_history.len()
    );
    // Every recorded θ has the free-parameter dimension (n_params == 2).
    assert!(report.params_history.iter().all(|t| t.len() == 2));

    // Index 0 is the initial guess; the last is the recovered solution.
    let first = &report.params_history[0];
    assert_relative_eq!(first[0], -1.2, epsilon = 1e-12);
    assert_relative_eq!(first[1], 1.0, epsilon = 1e-12);
    let last = report.params_history.last().unwrap();
    assert_relative_eq!(last[0], 1.0, epsilon = 1e-6);
    assert_relative_eq!(last[1], 1.0, epsilon = 1e-6);

    // Scale-normalized distance to truth dₖ = ‖(θₖ − θ_true)/s‖₂, s = |θ_true|.max(1).
    let dist = |theta: &[f64]| -> f64 {
        theta
            .iter()
            .zip(theta_true.iter())
            .map(|(&tk, &tt)| ((tk - tt) / tt.abs().max(1.0)).powi(2))
            .sum::<f64>()
            .sqrt()
    };
    let d_first = dist(first);
    let d_last = dist(last);
    // Ends essentially at the truth, and far closer than it started (the
    // criterion of recovery: dₖ → ≤ recovery tol).
    assert!(d_last < 1e-6, "final θ-distance to truth = {}", d_last);
    assert!(
        d_last < d_first,
        "trajectory did not approach truth: {} -> {}",
        d_first,
        d_last
    );
}

// ---------------------------------------------------------------------------
// Bound-aware termination (scipy-TRF scaled first-order measure)
// ---------------------------------------------------------------------------

/// 1-D bounded problem: `r(x) = x − 2` with box `[0, 1]`.
///
/// The unconstrained optimum (x = 2) lies outside the box; the constrained
/// optimum is x = 1 with the bound active. `set_params` clamps into the box
/// (projection lives in the problem, as with `LmProblem`); `trust_scaling`
/// mirrors the Coleman–Li fraction-of-box-remaining semantics of
/// `spectrafit-solver::lm_problem::LmProblem::trust_scaling`.
struct BoundedProblem {
    x: f64,
    lo: f64,
    hi: f64,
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
        self.x = p[0].clamp(self.lo, self.hi);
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
            self.hi - self.x
        } else if g > 0.0 {
            self.x - self.lo
        } else {
            (self.hi - self.x).min(self.x - self.lo)
        };
        let range = self.hi - self.lo;
        Some(vec![(dist / range).clamp(1e-9, 1.0)])
    }
}

/// A stall against an active bound with ~zero projected gradient is a
/// legitimate constrained optimum and must terminate as a SUCCESS (Gtol via
/// the Coleman–Li-scaled measure ‖v·g‖_∞, as scipy TRF does) — not as a
/// `NoImprovement` failure. This is the repro shape for TI-003 (nested
/// order-1: `fraction` pinned at 1.0).
#[test]
fn bound_pinned_optimum_terminates_as_success() {
    seq();
    let mut prob = BoundedProblem {
        x: 0.5,
        lo: 0.0,
        hi: 1.0,
    };
    let cfg = StrategyConfig::default();
    let report = minimize(&mut prob, &cfg);
    assert!(
        report.termination.was_successful(),
        "bound-pinned optimum misclassified: {:?} (gnorm {})",
        report.termination,
        report.gradient_norm
    );
    assert_relative_eq!(prob.x, 1.0, epsilon = 1e-9);
}

/// Control: the same problem WITHOUT bounds must still converge to the
/// unconstrained optimum x = 2 — the scaled measure must not perturb the
/// unbounded path (trust_scaling = None ⇒ raw ‖g‖_∞, existing behavior).
#[test]
fn unbounded_control_still_reaches_unconstrained_optimum() {
    seq();
    struct FreeProblem {
        x: f64,
    }
    impl TrustRegionProblem for FreeProblem {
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
            self.x = p[0];
        }
        fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
            r[(0, 0)] = self.x - 2.0;
            Ok(())
        }
        fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
            jac[(0, 0)] = 1.0;
            Ok(())
        }
    }
    let mut prob = FreeProblem { x: 0.5 };
    let report = minimize(&mut prob, &StrategyConfig::default());
    assert!(report.termination.was_successful());
    assert_relative_eq!(prob.x, 2.0, epsilon = 1e-6);
}

/// A bound-pinned point where the FREE direction still has a large gradient
/// must NOT be upgraded: 2-D problem, x₀ pinned at its bound but x₁ far from
/// its optimum at the moment x₀ pins. The solver must keep iterating on x₁
/// (not exit early via the scaled measure) and finish at the true constrained
/// optimum (1, 3).
#[test]
fn scaled_measure_does_not_mask_free_direction_gradient() {
    seq();
    struct MixedProblem {
        x: [f64; 2],
    }
    impl TrustRegionProblem for MixedProblem {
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
            // x0 boxed in [0, 1]; x1 free.
            self.x = [p[0].clamp(0.0, 1.0), p[1]];
        }
        fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
            r[(0, 0)] = self.x[0] - 2.0;
            r[(1, 0)] = self.x[1] - 3.0;
            Ok(())
        }
        fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
            jac[(0, 0)] = 1.0;
            jac[(0, 1)] = 0.0;
            jac[(1, 0)] = 0.0;
            jac[(1, 1)] = 1.0;
            Ok(())
        }
        fn trust_scaling(&self, grad: &[f64]) -> Option<Vec<f64>> {
            let g0 = grad[0];
            let dist = if g0 < 0.0 {
                1.0 - self.x[0]
            } else if g0 > 0.0 {
                self.x[0]
            } else {
                (1.0 - self.x[0]).min(self.x[0])
            };
            // x1 unbounded ⇒ v = 1 (mirrors LmProblem: infinite range ⇒ 1.0).
            Some(vec![dist.clamp(1e-9, 1.0), 1.0])
        }
    }
    let mut prob = MixedProblem { x: [0.5, -50.0] };
    let report = minimize(&mut prob, &StrategyConfig::default());
    assert!(
        report.termination.was_successful(),
        "constrained optimum misclassified: {:?}",
        report.termination
    );
    assert_relative_eq!(prob.x[0], 1.0, epsilon = 1e-9);
    assert_relative_eq!(prob.x[1], 3.0, epsilon = 1e-6);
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
    let mut prob = LinearProblem {
        a: a.clone(),
        b: b.clone(),
        x: vec![-3.0, 5.0],
        jac_points: Vec::new(),
    };
    let config = StrategyConfig {
        ftol: 0.0,
        xtol: 0.0,
        gtol: 0.0,
        max_nfev: 2,
        ..cfg(StepKind::NormalEqLlt)
    };
    let report = minimize(&mut prob, &config);
    assert_eq!(report.termination, Termination::MaxEval, "{report:?}");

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

/// Wraps a problem, records every vector passed to `set_params` (every trial
/// point the driver proposes, plus restores), and optionally exposes a box
/// through `bounds()` with `LmProblem`'s Coleman–Li `trust_scaling` semantics.
///
/// With `box_hidden` the box still scales the steps of TRF, but `bounds()`
/// reports none, so the driver runs without its code for bounds.
struct Recorder {
    inner: Box<dyn TrustRegionProblem>,
    set_log: Vec<Vec<f64>>,
    bounds: Option<Vec<(f64, f64)>>,
    box_hidden: bool,
}

impl Recorder {
    fn new(inner: Box<dyn TrustRegionProblem>, bounds: Option<Vec<(f64, f64)>>) -> Self {
        Self {
            inner,
            set_log: Vec::new(),
            bounds,
            box_hidden: false,
        }
    }
}

/// Coleman–Li `v_i`, copied from `spectrafit-solver::lm_problem::LmProblem::
/// trust_scaling` (fraction of the box left in the descent direction; 1 for a
/// one-sided bound).
fn lm_style_trust_scaling(x: &[f64], bounds: &[(f64, f64)], grad: &[f64]) -> Vec<f64> {
    (0..x.len())
        .map(|i| {
            let (lo, hi) = bounds[i];
            let g = grad.get(i).copied().unwrap_or(0.0);
            let up = if hi.is_finite() {
                hi - x[i]
            } else {
                f64::INFINITY
            };
            let down = if lo.is_finite() {
                x[i] - lo
            } else {
                f64::INFINITY
            };
            let dist = if g < 0.0 {
                up
            } else if g > 0.0 {
                down
            } else {
                up.min(down)
            };
            let range = if lo.is_finite() && hi.is_finite() {
                hi - lo
            } else {
                f64::INFINITY
            };
            if range.is_finite() && range > 0.0 {
                (dist / range).clamp(1e-9, 1.0)
            } else {
                1.0
            }
        })
        .collect()
}

impl TrustRegionProblem for Recorder {
    fn n_residuals(&self) -> usize {
        self.inner.n_residuals()
    }
    fn n_params(&self) -> usize {
        self.inner.n_params()
    }
    fn params(&self) -> Vec<f64> {
        self.inner.params()
    }
    fn set_params(&mut self, p: &[f64]) {
        self.set_log.push(p.to_vec());
        self.inner.set_params(p);
    }
    fn residuals_into(&mut self, r: MatMut<'_, f64>) -> Result<(), CoreError> {
        self.inner.residuals_into(r)
    }
    fn jacobian_into(&mut self, jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        self.inner.jacobian_into(jac)
    }
    fn trust_scaling(&self, grad: &[f64]) -> Option<Vec<f64>> {
        match &self.bounds {
            Some(b) => Some(lm_style_trust_scaling(&self.inner.params(), b, grad)),
            None => self.inner.trust_scaling(grad),
        }
    }
    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        self.bounds.clone().filter(|_| !self.box_hidden)
    }
}

fn golden_config(name: &str) -> (StrategyConfig, bool) {
    let base = StrategyConfig::default();
    match name {
        "ne" => (cfg(StepKind::NormalEqLlt), false),
        "svd" => (cfg(StepKind::SvdSecular), false),
        "ne_geo" => (
            StrategyConfig {
                geodesic: true,
                ..base
            },
            false,
        ),
        "svd_geo" => (
            StrategyConfig {
                kind: StepKind::SvdSecular,
                geodesic: true,
                ..base
            },
            false,
        ),
        "ne_box" => (base, true),
        "ne_trf_box" => (
            StrategyConfig {
                bound_scaling: true,
                ..base
            },
            true,
        ),
        "svd_trf_box" => (
            StrategyConfig {
                kind: StepKind::SvdSecular,
                bound_scaling: true,
                ..base
            },
            true,
        ),
        "ne_geo_box" => (
            StrategyConfig {
                geodesic: true,
                ..base
            },
            true,
        ),
        other => panic!("unknown golden config {other}"),
    }
}

/// `(problem, config, set_params-log hash, n set_params calls, params_history
/// hash, final params bits, cost bits, termination, n_iter, n_residual_evals,
/// n_jacobian_evals)`, recorded from the driver before the active-set
/// projected step existed. Every case is an interior problem: no bounds, or a
/// box that no proposed or accepted iterate comes near, where that step must
/// be inert.
/// The `rosenbrock` and `twoexp` rows were re-recorded for the scale-free
/// `gtol` test: both are zero-residual problems, where r is not orthogonal to
/// the columns of J at a rounding-level residual, so the cosine does not fire
/// and each case ends one iteration later on `xtol`, closer to the optimum.
type Golden = (
    &'static str,
    &'static str,
    u64,
    usize,
    u64,
    [u64; 2],
    u64,
    Termination,
    usize,
    usize,
    usize,
);

#[rustfmt::skip]
const GOLDEN: &[Golden] = &[
    ("linear", "ne", 0xa46437ff59b23b70, 3, 0xa58d125e4551e13a, [0x3ff52d2d2d2b1abb, 0x3fe70f0f0f1fe5d9], 0x3fdb2d2d2d2d2d2f, Termination::Ftol, 3, 4, 3),
    ("linear", "svd", 0x914badf8108dc8dd, 3, 0xa66164c3f865b2ff, [0x3ff52d2d2d2b1aba, 0x3fe70f0f0f1fe5d9], 0x3fdb2d2d2d2d2d2c, Termination::Ftol, 3, 4, 3),
    ("linear", "ne_geo", 0x6b6d04f2a635fa6f, 9, 0xacf3150d748a06ef, [0x3ff52d2d2d2b1a95, 0x3fe70f0f0f1fe5b1], 0x3fdb2d2d2d2d2d2e, Termination::Ftol, 3, 7, 3),
    ("linear", "svd_geo", 0x060f2f927264f2f5, 9, 0x178e15d718bacede, [0x3ff52d2d2d2b1ae2, 0x3fe70f0f0f1fe617], 0x3fdb2d2d2d2d2d2e, Termination::Ftol, 3, 7, 3),
    ("linear", "ne_box", 0xa46437ff59b23b70, 3, 0xa58d125e4551e13a, [0x3ff52d2d2d2b1abb, 0x3fe70f0f0f1fe5d9], 0x3fdb2d2d2d2d2d2f, Termination::Ftol, 3, 4, 3),
    ("linear", "ne_trf_box", 0x82106055b2c3c429, 3, 0xa1a52d41f6d618b7, [0x3ff52d2d2cdeac66, 0x3fe70f0f0ef8ac8e], 0x3fdb2d2d2d2d2d2a, Termination::Ftol, 3, 4, 3),
    ("linear", "svd_trf_box", 0xd8a1e115f97f0920, 3, 0x5de2f70dec93c5ee, [0x3ff52d2d2cdeac67, 0x3fe70f0f0ef8ac8e], 0x3fdb2d2d2d2d2d2d, Termination::Ftol, 3, 4, 3),
    ("linear", "ne_geo_box", 0x6b6d04f2a635fa6f, 9, 0xacf3150d748a06ef, [0x3ff52d2d2d2b1a95, 0x3fe70f0f0f1fe5b1], 0x3fdb2d2d2d2d2d2e, Termination::Ftol, 3, 7, 3),
    ("rosenbrock", "ne", 0x3e87a977bd598b17, 23, 0xf875b2e04847217f, [0x3fefffffffffd6a1, 0x3fefffffffffad2d], 0x3aeac0f614000000, Termination::Xtol, 17, 21, 17),
    ("rosenbrock", "svd", 0x1a1f438fe5863fb9, 23, 0x54d3137556dbc557, [0x3fefffffffffd6a1, 0x3fefffffffffad2d], 0x3aeac0f614000000, Termination::Xtol, 17, 21, 17),
    ("rosenbrock", "ne_geo", 0x34540c287ca17422, 78, 0xba43d956536532e9, [0x3fefffffffffe395, 0x3fefffffffffc6c1], 0x3ad9c33ae8000000, Termination::Xtol, 18, 49, 18),
    ("rosenbrock", "svd_geo", 0xd26be0a4a0d97411, 78, 0x469328eb789f6aee, [0x3fefffffffffe38b, 0x3fefffffffffc6b7], 0x3ad9bc96e8000000, Termination::Xtol, 18, 49, 18),
    ("rosenbrock", "ne_box", 0x3e87a977bd598b17, 23, 0xf875b2e04847217f, [0x3fefffffffffd6a1, 0x3fefffffffffad2d], 0x3aeac0f614000000, Termination::Xtol, 17, 21, 17),
    ("rosenbrock", "ne_trf_box", 0x9ab8955baae45647, 16, 0x4e6e6c8a94a398c2, [0x3feffffffffea648, 0x3feffffffffd4c20], 0x3b4d2f4984000000, Termination::Xtol, 14, 16, 14),
    ("rosenbrock", "svd_trf_box", 0xf5809a6fbe234562, 16, 0xa4bee8b5561ad0b0, [0x3feffffffffea648, 0x3feffffffffd4c20], 0x3b4d2f4984000000, Termination::Xtol, 14, 16, 14),
    ("rosenbrock", "ne_geo_box", 0x34540c287ca17422, 78, 0xba43d956536532e9, [0x3fefffffffffe395, 0x3fefffffffffc6c1], 0x3ad9c33ae8000000, Termination::Xtol, 18, 49, 18),
    ("twoexp", "ne", 0xa8bcb4c8a289bf36, 7, 0x52a377e532ca2b74, [0x3feccccccccccb84, 0x3ff666666666678d], 0x3a2ac46a00000000, Termination::Xtol, 7, 8, 7),
    ("twoexp", "svd", 0xd659f0663029d301, 7, 0xf784397e31ddfed3, [0x3feccccccccccb84, 0x3ff666666666678d], 0x3a2ac46a00000000, Termination::Xtol, 7, 8, 7),
    ("twoexp", "ne_geo", 0x84e2e018e5d395d6, 18, 0xe9310e6b7bc1256f, [0x3feccccccccccb65, 0x3ff6666666666774], 0x3a33592d00000000, Termination::Xtol, 6, 13, 6),
    ("twoexp", "svd_geo", 0xfb1a4d1528335671, 18, 0xc0aa90e7fa7efcef, [0x3feccccccccccaab, 0x3ff6666666666832], 0x3a42e018c0000000, Termination::Xtol, 6, 13, 6),
    ("twoexp", "ne_box", 0xa8bcb4c8a289bf36, 7, 0x52a377e532ca2b74, [0x3feccccccccccb84, 0x3ff666666666678d], 0x3a2ac46a00000000, Termination::Xtol, 7, 8, 7),
    ("twoexp", "ne_trf_box", 0xac5f3cbe4e435c26, 7, 0xcca8d5946882b9b4, [0x3fecccccccccbf2b, 0x3ff666666666729b], 0x3a9784ae36000000, Termination::Xtol, 7, 8, 7),
    ("twoexp", "svd_trf_box", 0xd6045f92d77fa7ac, 7, 0xb0d38c716112bbb6, [0x3fecccccccccbf2b, 0x3ff666666666729b], 0x3a9784ae36000000, Termination::Xtol, 7, 8, 7),
    ("twoexp", "ne_geo_box", 0x84e2e018e5d395d6, 18, 0xe9310e6b7bc1256f, [0x3feccccccccccb65, 0x3ff6666666666774], 0x3a33592d00000000, Termination::Xtol, 6, 13, 6),
];

/// The points behind the two hashes of every [`GOLDEN`] row, as bit patterns.
const GOLDEN_POINTS: &str = include_str!("fixtures/interior_trajectories.txt");

const GOLDEN_PROBLEMS: [&str; 3] = ["linear", "rosenbrock", "twoexp"];

const GOLDEN_CONFIGS: [&str; 8] = [
    "ne",
    "svd",
    "ne_geo",
    "svd_geo",
    "ne_box",
    "ne_trf_box",
    "svd_trf_box",
    "ne_geo_box",
];

/// Runs the driver on `rec` and returns the run with the Frobenius norm of
/// the Jacobian at its end point.
fn record(mut rec: Recorder, config: &StrategyConfig) -> (Trajectory, f64) {
    let report = minimize(&mut rec, config);
    let mut j = faer::Mat::<f64>::zeros(rec.n_residuals(), rec.n_params());
    rec.jacobian_into(j.as_mut()).expect("jacobian");
    let run = Trajectory {
        end: rec.params(),
        proposed: rec.set_log,
        accepted: report.params_history,
        cost: report.cost,
        termination: format!("{:?}", report.termination),
        counters: [
            report.n_iter,
            report.n_residual_evals,
            report.n_jacobian_evals,
        ],
    };
    (run, j.norm_l2())
}

/// The run of one [`GOLDEN`] row on this platform.
fn golden_run(prob_name: &str, cfg_name: &str) -> (Trajectory, f64) {
    let (inner, box_) = golden_problem(prob_name);
    let (config, with_box) = golden_config(cfg_name);
    let (run, jac_norm) = record(
        Recorder::new(inner, with_box.then(|| box_.clone())),
        &config,
    );
    if with_box {
        assert_interior(&run, &box_, &format!("{prob_name}/{cfg_name}"));
    }
    (run, jac_norm)
}

/// Asserts that no proposed or accepted point comes near a finite bound.
fn assert_interior(run: &Trajectory, box_: &[(f64, f64)], tag: &str) {
    for x in run.proposed.iter().chain(&run.accepted) {
        for (&xi, &(lo, hi)) in x.iter().zip(box_) {
            for b in [lo, hi] {
                assert!(
                    b.is_infinite() || (xi - b).abs() > 1e-3 * b.abs().max(1.0),
                    "{tag}: {xi} comes near bound {b}"
                );
            }
        }
    }
}

/// The recorded run of a [`GOLDEN`] row: its numbers and the points behind
/// its hashes. The points have to give the recorded hashes, so they are the
/// recorded ones on every platform.
fn golden_recording(g: &Golden) -> Trajectory {
    let name = format!("{}/{}", g.0, g.1);
    let (proposed, accepted) = recorded_points(GOLDEN_POINTS, &name);
    assert_eq!(
        (fnv1a_vecs(&proposed), proposed.len(), fnv1a_vecs(&accepted)),
        (g.2, g.3, g.4),
        "{name}: the fixture does not hold the recorded points"
    );
    Trajectory {
        proposed,
        accepted,
        end: g.5.iter().map(|&b| f64::from_bits(b)).collect(),
        cost: f64::from_bits(g.6),
        termination: format!("{:?}", g.7),
        counters: [g.8, g.9, g.10],
    }
}

/// Interior problems run as they did before the active-set step, including
/// problems that expose a box which never becomes active: bit for bit on every
/// Linux on x86-64, where the numbers were recorded, and to rounding elsewhere
/// ([`Trajectory::rounding_differences`]).
#[test]
fn interior_trajectories_are_bit_identical_to_the_recorded_driver() {
    seq();
    let test = "interior_trajectories_are_bit_identical_to_the_recorded_driver";
    let bit_for_bit = recorded::comparison(test, None) == recorded::Compared::Bits;
    let mut mismatches = Vec::new();
    assert_eq!(GOLDEN.len(), GOLDEN_PROBLEMS.len() * GOLDEN_CONFIGS.len());
    for prob_name in GOLDEN_PROBLEMS {
        for cfg_name in GOLDEN_CONFIGS {
            let golden = GOLDEN
                .iter()
                .find(|g| g.0 == prob_name && g.1 == cfg_name)
                .expect("a recorded row");
            let want = golden_recording(golden);
            let (got, jac_norm) = golden_run(prob_name, cfg_name);
            let differences = if bit_for_bit {
                want.bit_differences(&got)
            } else {
                want.rounding_differences(&got, jac_norm)
            };
            if !differences.is_empty() {
                mismatches.push(format!(
                    "{prob_name}/{cfg_name}: {}\n  want {want:?}\n  got  {got:?}",
                    differences.join("; ")
                ));
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "{} runs differ (bit for bit: {bit_for_bit}):\n{}",
        mismatches.len(),
        mismatches.join("\n")
    );
}

/// Writes the points behind the hashes of [`GOLDEN`].
#[test]
#[ignore = "records the fixture; run only on purpose"]
fn record_interior_trajectories() {
    seq();
    let mut text = String::new();
    for prob_name in GOLDEN_PROBLEMS {
        for cfg_name in GOLDEN_CONFIGS {
            let (run, _) = golden_run(prob_name, cfg_name);
            text += &run.fixture_lines(&format!("{prob_name}/{cfg_name}"));
        }
    }
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/src/fixtures/interior_trajectories.txt"
    );
    std::fs::write(path, text).expect("write fixture");
}

/// A problem as another platform would evaluate it: every residual is off by
/// up to `ε` times the size of the model values, every entry of the Jacobian
/// by up to one part in `1/ε`. A fixed-seed LCG draws the errors.
struct OtherRounding {
    inner: Box<dyn TrustRegionProblem>,
    model_size: f64,
    state: u64,
}

impl OtherRounding {
    /// The next error, in `[-ε, ε)`.
    fn error(&mut self) -> f64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.state >> 11) as f64 / (1u64 << 52) as f64 - 1.0) * f64::EPSILON
    }
}

impl TrustRegionProblem for OtherRounding {
    fn n_residuals(&self) -> usize {
        self.inner.n_residuals()
    }
    fn n_params(&self) -> usize {
        self.inner.n_params()
    }
    fn params(&self) -> Vec<f64> {
        self.inner.params()
    }
    fn set_params(&mut self, p: &[f64]) {
        self.inner.set_params(p);
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        self.inner.residuals_into(r.as_mut())?;
        for i in 0..r.nrows() {
            r[(i, 0)] += self.model_size * self.error();
        }
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        self.inner.jacobian_into(jac.as_mut())?;
        for i in 0..jac.nrows() {
            for c in 0..jac.ncols() {
                jac[(i, c)] *= 1.0 + self.error();
            }
        }
        Ok(())
    }
}

/// The comparison used on other platforms, run on this one: it accepts every
/// recorded run when the residuals and the Jacobian carry the rounding errors
/// of another exponential function, and it refuses a wrong value.
#[test]
fn the_comparison_to_rounding_accepts_other_rounding_and_refuses_wrong_values() {
    seq();
    for golden in GOLDEN {
        let name = format!("{}/{}", golden.0, golden.1);
        let want = golden_recording(golden);
        for seed in 0..50 {
            let (inner, box_) = golden_problem(golden.0);
            let (config, with_box) = golden_config(golden.1);
            let inner = Box::new(OtherRounding {
                inner,
                model_size: if golden.0 == "twoexp" { 2.0 } else { 3.0 },
                state: seed,
            });
            let (got, jac_norm) = record(Recorder::new(inner, with_box.then_some(box_)), &config);
            assert_eq!(
                want.rounding_differences(&got, jac_norm),
                Vec::<String>::new(),
                "{name}, seed {seed}"
            );
            if seed == 0 {
                assert!(!want.bit_differences(&got).is_empty(), "{name}: no error");
                want.assert_wrong_values_are_refused(jac_norm, &name);
            }
        }
    }
}

/// A box that never becomes active changes nothing, bit for bit and on every
/// platform, since both runs happen here. The run with the box is compared
/// with one whose box scales the steps but is not shown to the driver, and,
/// where the box does not scale the steps, with one that has no box at all.
#[test]
fn a_box_that_is_never_active_changes_no_bit() {
    seq();
    for prob_name in GOLDEN_PROBLEMS {
        for cfg_name in [
            "ne",
            "svd",
            "ne_geo",
            "svd_geo",
            "ne_trf_box",
            "svd_trf_box",
        ] {
            let tag = format!("{prob_name}/{cfg_name}");
            let (config, _) = golden_config(cfg_name);
            let run = |with_box: bool, box_hidden: bool| {
                let (inner, box_) = golden_problem(prob_name);
                let mut rec = Recorder::new(inner, with_box.then_some(box_));
                rec.box_hidden = box_hidden;
                record(rec, &config).0
            };
            let boxed = run(true, false);
            assert_interior(&boxed, &golden_problem(prob_name).1, &tag);
            assert!(boxed.counters[0] > 1, "{tag}: too short to compare");
            let same = Vec::<String>::new();
            assert_eq!(run(true, true).bit_differences(&boxed), same, "{tag}");
            if !config.bound_scaling {
                assert_eq!(run(false, false).bit_differences(&boxed), same, "{tag}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Active-set projected step at bounds
// ---------------------------------------------------------------------------

/// Copy of `spectrafit-solver::lm_problem::reflect_into_bounds`: reflect an
/// overshoot back into `[lo, hi]`, park at the violated bound on a double
/// bounce. A one-sided box never parks.
fn reflect_like_lm_problem(p: f64, lo: f64, hi: f64) -> f64 {
    if p < lo {
        let reflected = 2.0 * lo - p;
        if hi.is_finite() && reflected > hi {
            lo
        } else {
            reflected.min(if hi.is_finite() { hi } else { f64::MAX })
        }
    } else if p > hi {
        let reflected = 2.0 * hi - p;
        if lo.is_finite() && reflected < lo {
            hi
        } else {
            reflected.max(if lo.is_finite() { lo } else { f64::MIN })
        }
    } else {
        p
    }
}

/// Linear residual `A·x − b` on a box, with `LmProblem`'s bound semantics:
/// reflection in `set_params`, Coleman–Li `trust_scaling` (1.0 for a one-sided
/// bound) and the box exposed through `bounds()`. Counts residual evaluations
/// so a test can see rejected trials.
struct ReflectingBoxProblem {
    a: Vec<Vec<f64>>,
    b: Vec<f64>,
    x: Vec<f64>,
    bounds: Vec<(f64, f64)>,
}

impl ReflectingBoxProblem {
    /// `Aᵀ(A·x − b)` at the current point.
    fn gradient(&self) -> Vec<f64> {
        let r: Vec<f64> = self
            .a
            .iter()
            .zip(&self.b)
            .map(|(row, bi)| row.iter().zip(&self.x).map(|(a, x)| a * x).sum::<f64>() - bi)
            .collect();
        (0..self.x.len())
            .map(|c| self.a.iter().zip(&r).map(|(row, ri)| row[c] * ri).sum())
            .collect()
    }
}

impl TrustRegionProblem for ReflectingBoxProblem {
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
        for (i, &pi) in p.iter().enumerate() {
            let (lo, hi) = self.bounds[i];
            self.x[i] = reflect_like_lm_problem(pi, lo, hi);
        }
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        for (i, row) in self.a.iter().enumerate() {
            let dot: f64 = row.iter().zip(&self.x).map(|(a, x)| a * x).sum();
            r[(i, 0)] = dot - self.b[i];
        }
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        for (i, row) in self.a.iter().enumerate() {
            for (jx, &v) in row.iter().enumerate() {
                jac[(i, jx)] = v;
            }
        }
        Ok(())
    }
    fn trust_scaling(&self, grad: &[f64]) -> Option<Vec<f64>> {
        Some(lm_style_trust_scaling(&self.x, &self.bounds, grad))
    }
    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        Some(self.bounds.clone())
    }
}

/// Coupled 2-D problem whose constrained optimum is `x = (0, 2)` with
/// `x₀ ≥ 0` active and its gradient pointing out of the box (`g₀ = 3.5 > 0`).
fn coupled_lower_bound_problem(x0: [f64; 2]) -> ReflectingBoxProblem {
    ReflectingBoxProblem {
        a: vec![vec![1.0, 0.0], vec![0.5, 1.0], vec![1.0, -1.0]],
        b: vec![-5.0, 3.0, -1.0],
        x: x0.to_vec(),
        bounds: vec![(0.0, f64::INFINITY), (f64::NEG_INFINITY, f64::INFINITY)],
    }
}

/// AS test (a): the optimum lies on a bound with an outward gradient. The
/// component at the bound is held, the free component converges, and the run
/// ends as a success at a stationary point: the held component sits exactly
/// on its bound and the free gradient vanishes.
#[test]
fn as_optimum_on_bound_with_outward_gradient_is_held_and_stationary() {
    seq();
    for kind in KINDS {
        for (geodesic, bound_scaling) in [(false, false), (false, true), (true, false)] {
            let mut prob = coupled_lower_bound_problem([0.0, -4.0]);
            let config = StrategyConfig {
                kind,
                geodesic,
                bound_scaling,
                ..Default::default()
            };
            let report = minimize(&mut prob, &config);
            let tag = format!("{kind:?} geodesic={geodesic} trf={bound_scaling}");
            assert!(
                report.termination.was_successful(),
                "{tag}: {:?}",
                report.termination
            );
            assert_eq!(prob.x[0], 0.0, "{tag}: held component left its bound");
            let g = prob.gradient();
            assert!(
                g[0] > 0.0,
                "{tag}: gradient at the bound must point outward"
            );
            assert!(
                g[1].abs() <= 1e-6,
                "{tag}: free gradient {} not stationary",
                g[1]
            );
            assert_relative_eq!(prob.x[1], 2.0, epsilon = 1e-6);
        }
    }
}

/// AS test (b): every component is at a bound with an outward gradient, so
/// the projected step is fully clamped. That is a stationary point, not a
/// failed trial: the run stops at once as a success, without a rejected trial
/// and so without any growth of λ. Before the active-set step the clamped
/// trial was rejected, λ was raised 200 times and the run ended as
/// `NoImprovement`.
#[test]
fn as_fully_clamped_step_is_not_a_rejection() {
    seq();
    for kind in KINDS {
        // x₀ ∈ [0, ∞) wants −5; x₁ ∈ (−∞, 4] wants 10.
        let mut prob = ReflectingBoxProblem {
            a: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            b: vec![-5.0, 10.0],
            x: vec![0.0, 4.0],
            bounds: vec![(0.0, f64::INFINITY), (f64::NEG_INFINITY, 4.0)],
        };
        let report = minimize(&mut prob, &cfg(kind));
        assert_eq!(report.termination, Termination::Gtol, "{kind:?}");
        assert_eq!(
            report.n_residual_evals, 1,
            "{kind:?}: a trial was evaluated"
        );
        assert_eq!(report.n_jacobian_evals, 1, "{kind:?}");
        assert_eq!(report.n_iter, 0, "{kind:?}");
        assert_eq!(prob.x, vec![0.0, 4.0]);
    }
}

/// AS test (b), second shape: one component is held and the free component
/// already sits at its conditional optimum, so the free-subspace step is zero.
/// Also stationary; also no rejected trial.
#[test]
fn as_zero_free_step_with_held_component_is_not_a_rejection() {
    seq();
    // x₀ ∈ [0, ∞) wants −5 (held); x₁ free, already at its optimum 3.
    let mut prob = ReflectingBoxProblem {
        a: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        b: vec![-5.0, 3.0],
        x: vec![0.0, 3.0],
        bounds: vec![(0.0, f64::INFINITY), (f64::NEG_INFINITY, f64::INFINITY)],
    };
    let report = minimize(&mut prob, &StrategyConfig::default());
    assert_eq!(report.termination, Termination::Gtol);
    assert_eq!(report.n_residual_evals, 1);
    assert_eq!(prob.x, vec![0.0, 3.0]);
}

/// The step is projected onto the box (not reflected) once a component is
/// held. Both settings are pinned: rule off (`boundary_fraction: 0.0`) is
/// the legacy projected step and pins the projection itself; rule on is what
/// every solver runs. With the rule off, the free component
/// overshoots its upper bound, lands exactly on it, is held in the next
/// iteration, and the run ends stationary at the corner. With the rule on it
/// is truncated `K` times, then released onto the bound: the same corner in
/// `K + 1` steps.
#[test]
fn as_projection_lands_free_component_on_its_bound() {
    use crate::BOUNDARY_RELEASE;
    seq();
    let run = |config: StrategyConfig| {
        // x₀ ∈ [0, ∞) wants −5 (held from the start); x₁ ∈ (−∞, 1] wants 2.
        let mut prob = ReflectingBoxProblem {
            a: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            b: vec![-5.0, 2.0],
            x: vec![0.0, -3.0],
            bounds: vec![(0.0, f64::INFINITY), (f64::NEG_INFINITY, 1.0)],
        };
        let report = minimize(&mut prob, &config);
        assert!(
            report.termination.was_successful(),
            "{:?}",
            report.termination
        );
        assert_eq!(prob.x, vec![0.0, 1.0]);
        report.n_iter
    };
    let off = run(StrategyConfig {
        boundary_fraction: 0.0,
        ..Default::default()
    });
    assert_eq!(off, 1, "one projected step reaches the corner");
    assert_eq!(run(StrategyConfig::default()), BOUNDARY_RELEASE + 1);
}

/// A non-zero free step that rounds away against `p` (λ grown by repeated
/// rejections) is a stall, not a fully clamped step: it must not end as a
/// success. The Jacobian reports the wrong sign for the free component, so
/// every trial raises the cost and is rejected. Checked at the default
/// tolerance and at the loose user tolerances 0.1 and 0.5, which the solver
/// passes as `ftol = xtol = gtol`: the stall sits at a cosine of 0.81, above
/// the floor stop's capped gate at each of them.
#[test]
fn as_step_rounded_away_by_lambda_growth_is_not_a_success() {
    seq();
    struct WrongJacobian(ReflectingBoxProblem);
    impl TrustRegionProblem for WrongJacobian {
        fn n_residuals(&self) -> usize {
            self.0.n_residuals()
        }
        fn n_params(&self) -> usize {
            self.0.n_params()
        }
        fn params(&self) -> Vec<f64> {
            self.0.params()
        }
        fn set_params(&mut self, p: &[f64]) {
            self.0.set_params(p);
        }
        fn residuals_into(&mut self, r: MatMut<'_, f64>) -> Result<(), CoreError> {
            self.0.residuals_into(r)
        }
        fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
            self.0.jacobian_into(jac.as_mut())?;
            jac[(1, 1)] = -jac[(1, 1)];
            Ok(())
        }
        fn trust_scaling(&self, grad: &[f64]) -> Option<Vec<f64>> {
            self.0.trust_scaling(grad)
        }
        fn bounds(&self) -> Option<Vec<(f64, f64)>> {
            self.0.bounds()
        }
    }
    // x₀ ∈ [0, ∞) wants −5 (held); x₁ free wants 3 but J says the opposite.
    for tol in [1e-8, 0.1, 0.5] {
        let mut prob = WrongJacobian(ReflectingBoxProblem {
            a: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            b: vec![-5.0, 3.0],
            x: vec![0.0, -4.0],
            bounds: vec![(0.0, f64::INFINITY), (f64::NEG_INFINITY, f64::INFINITY)],
        });
        let config = StrategyConfig {
            ftol: tol,
            xtol: tol,
            gtol: tol,
            ..StrategyConfig::default()
        };
        let report = minimize(&mut prob, &config);
        assert!(
            !report.termination.was_successful(),
            "tol {tol}: stall reported as {:?} after {} evaluations",
            report.termination,
            report.n_residual_evals
        );
        assert_eq!(report.termination, Termination::NoImprovement, "tol {tol}");
    }
}

/// Projected step: a trial point that crosses a bound is projected onto the
/// box (Kanzow, Yamashita, Fukushima 2004, projected LM step), not reflected.
/// Nothing is held at the start (interior start), so this is the unbounded
/// step path: the first accepted point must lie exactly on the crossed bound,
/// where the 1e-12 entry rule of the active-set step then holds it. With
/// reflection the first point was `2·b − t`, off the bound, and a one-sided
/// bound was never reached exactly. Both settings are pinned: the
/// first-step landing is the legacy projection alone, so it is checked with
/// the fraction-to-boundary rule off (`boundary_fraction: 0.0`); with the
/// rule on, as every solver runs, the run must still end exactly on the
/// bound.
#[test]
fn clamp_trial_crossing_a_bound_lands_exactly_on_it() {
    seq();
    // (label, box of x₀, b₀ = unconstrained optimum of x₀, start, crossed bound)
    type Case = (&'static str, (f64, f64), f64, [f64; 2], f64);
    let cases: [Case; 3] = [
        (
            "upper one-sided",
            (f64::NEG_INFINITY, 1.0),
            2.0,
            [-3.0, 0.0],
            1.0,
        ),
        (
            "lower one-sided",
            (-1.0, f64::INFINITY),
            -4.0,
            [3.0, 0.0],
            -1.0,
        ),
        ("two-sided", (-10.0, 1.0), 2.0, [-3.0, 0.0], 1.0),
    ];
    let configs: [(&str, StrategyConfig); 3] = [
        ("lm", StrategyConfig::default()),
        (
            "trf",
            StrategyConfig {
                bound_scaling: true,
                ..Default::default()
            },
        ),
        (
            "geodesic",
            StrategyConfig {
                geodesic: true,
                ..Default::default()
            },
        ),
    ];
    for (label, bx, b0, x0, bound) in cases {
        for (cname, on) in &configs {
            let tag = format!("{label} / {cname}");
            // x₁ is free and wants 3.
            let problem = || ReflectingBoxProblem {
                a: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
                b: vec![b0, 3.0],
                x: x0.to_vec(),
                bounds: vec![bx, (f64::NEG_INFINITY, f64::INFINITY)],
            };
            let mut prob_on = problem();
            let report_on = minimize(&mut prob_on, on);
            assert!(
                report_on.termination.was_successful(),
                "{tag} (rule on): {:?}",
                report_on.termination
            );
            assert_eq!(
                prob_on.x[0], bound,
                "{tag} (rule on): endpoint off the bound"
            );
            assert_relative_eq!(prob_on.x[1], 3.0, epsilon = 1e-6);

            let config = StrategyConfig {
                boundary_fraction: 0.0,
                ..*on
            };
            let mut prob = problem();
            let report = minimize(&mut prob, &config);
            assert!(
                report.termination.was_successful(),
                "{tag}: {:?}",
                report.termination
            );
            assert!(report.params_history.len() >= 2, "{tag}: no step taken");
            assert_eq!(
                report.params_history[1][0], bound,
                "{tag}: first accepted point {:?} not on the crossed bound",
                report.params_history[1]
            );
            assert_eq!(prob.x[0], bound, "{tag}: endpoint left the bound");
            assert_relative_eq!(prob.x[1], 3.0, epsilon = 1e-6);
        }
    }
}

/// Projected step: the geodesic probe point `p + h·δ` is projected onto the
/// box like every trial point. Started just below the upper bound, the probe
/// (h = 0.1) and the trial both cross it; every vector the driver hands to
/// `set_params` must lie in the box, so the problem's own reflection is never
/// what keeps a point feasible.
#[test]
fn clamp_geodesic_probe_and_trials_are_passed_inside_the_box() {
    seq();
    struct Logging {
        inner: ReflectingBoxProblem,
        log: Vec<Vec<f64>>,
    }
    impl TrustRegionProblem for Logging {
        fn n_residuals(&self) -> usize {
            self.inner.n_residuals()
        }
        fn n_params(&self) -> usize {
            self.inner.n_params()
        }
        fn params(&self) -> Vec<f64> {
            self.inner.params()
        }
        fn set_params(&mut self, p: &[f64]) {
            self.log.push(p.to_vec());
            self.inner.set_params(p);
        }
        fn residuals_into(&mut self, r: MatMut<'_, f64>) -> Result<(), CoreError> {
            self.inner.residuals_into(r)
        }
        fn jacobian_into(&mut self, jac: MatMut<'_, f64>) -> Result<(), CoreError> {
            self.inner.jacobian_into(jac)
        }
        fn trust_scaling(&self, grad: &[f64]) -> Option<Vec<f64>> {
            self.inner.trust_scaling(grad)
        }
        fn bounds(&self) -> Option<Vec<(f64, f64)>> {
            self.inner.bounds()
        }
    }
    let bx = (f64::NEG_INFINITY, 1.0);
    // x₀ ≤ 1 wants 2, starts at 0.9: δ₀ ≈ 1.1, so the probe at 0.9 + 0.1·δ₀
    // already crosses the bound. x₁ is free and wants 3.
    let mut prob = Logging {
        inner: ReflectingBoxProblem {
            a: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
            b: vec![2.0, 3.0],
            x: vec![0.9, 0.0],
            bounds: vec![bx, (f64::NEG_INFINITY, f64::INFINITY)],
        },
        log: Vec::new(),
    };
    let config = StrategyConfig {
        geodesic: true,
        ..Default::default()
    };
    let report = minimize(&mut prob, &config);
    assert!(
        report.termination.was_successful(),
        "{:?}",
        report.termination
    );
    assert!(!prob.log.is_empty());
    for p in &prob.log {
        assert!(p[0] <= bx.1, "set_params got {p:?}, outside the box");
    }
    assert_eq!(prob.inner.x[0], 1.0);
}

/// NaN in the starting residual ⇒ `NumericalError` before iterating, and the
/// non-finite cost is not recorded: every history stays empty (lock-step).
#[test]
fn numerical_error_at_the_start_records_no_history() {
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
    let report = minimize(&mut NanProblem, &cfg(StepKind::NormalEqLlt));
    assert_eq!(report.termination, Termination::NumericalError);
    assert_eq!(report.n_iter, 0);
    assert!(report.cost.is_nan());
    assert!(report.cost_history.is_empty());
    assert!(report.gradient_norm_history.is_empty());
    assert!(report.params_history.is_empty());
}

/// Residuals `(x₁, x₁ − 2)` with a Jacobian whose first column is NaN, as a
/// kernel evaluated at a singular point gives; `x₁ = 1` zeroes the finite
/// gradient component. With `scaled`, the problem reports a trust scaling
/// (as a bounded problem does), so the optimality measure is the scaled one.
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

/// A NaN gradient component is never read as zero: the `gtol` stop does not
/// fire at a point whose only finite gradient component vanishes, with or
/// without a trust scaling.
#[test]
fn a_nan_gradient_never_passes_gtol() {
    seq();
    for scaled in [true, false] {
        let mut prob = NanColumnProblem {
            x: [0.0, 1.0],
            scaled,
        };
        let report = minimize(&mut prob, &cfg(StepKind::NormalEqLlt));
        assert_ne!(
            report.termination,
            Termination::Gtol,
            "scaled = {scaled}: {report:?}"
        );
        assert!(!report.termination.was_successful(), "scaled = {scaled}");
    }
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

/// At tolerance 1e-12 (the options' default), the same problem in data units
/// scaled by `S` ends as a success with the same iterations within one and the
/// same parameters to 1e-9, on every step kind with and without geodesic
/// acceleration. The absolute `‖Jᵀr‖∞ ≤ gtol` stopped the `S = 1e-12` fit at
/// its start point.
///
/// A power of two scales every residual, product and sum exactly, so a driver
/// without an absolute threshold must repeat the run bit for bit, stop reason
/// and evaluations included. Any other `S` rounds the data, and the last step
/// gains about one unit of the rounding of the cost: whether it counts as a
/// decrease, and so which success ends the run, is then up to the host.
#[test]
fn the_driver_is_invariant_under_the_data_scale() {
    seq();
    for kind in KINDS {
        for geodesic in [false, true] {
            let config = StrategyConfig {
                kind,
                ftol: 1e-12,
                xtol: 1e-12,
                gtol: 1e-12,
                geodesic,
                ..Default::default()
            };
            let solve = |s: f64| {
                let mut prob = ScaledDecay {
                    s,
                    x: [1.0, 1.0, 0.0],
                };
                let report = minimize(&mut prob, &config);
                (report, prob.x)
            };
            let (reference, x_ref) = solve(1.0);
            assert!(reference.termination.was_successful(), "{reference:?}");
            for s in [1e-12, 1e-8, 1e-4, 1e4, 1e8] {
                let tag = format!("{kind:?} geodesic={geodesic} S={s:e}");
                let (report, x) = solve(s);
                assert!(report.termination.was_successful(), "{tag}: {report:?}");
                assert!(
                    report.n_iter.abs_diff(reference.n_iter) <= 1,
                    "{tag}: {} vs {}",
                    report.n_iter,
                    reference.n_iter
                );
                for (got, want) in x.iter().zip(&x_ref) {
                    assert!(
                        ((got - want) / want).abs() <= 1e-9,
                        "{tag}: {got} vs {want}"
                    );
                }
            }
            for k in [-40, -13, 13, 27] {
                let tag = format!("{kind:?} geodesic={geodesic} S=2^{k}");
                let (report, x) = solve(2f64.powi(k));
                assert_eq!(x.map(f64::to_bits), x_ref.map(f64::to_bits), "{tag}");
                assert_eq!(report.termination, reference.termination, "{tag}");
                assert_eq!(report.params_history, reference.params_history, "{tag}");
                assert_eq!(report.n_residual_evals, reference.n_residual_evals, "{tag}");
            }
        }
    }
}

/// The damping variant reaches the driver: on Rosenbrock (column norms 20 and
/// 10 at the start) the isotropic damping takes a different path than Moré,
/// `Hybrid` with `c = 0` takes Moré's bit for bit, and every variant still
/// reaches the minimum.
#[test]
fn damping_variant_selects_the_step_scaling() {
    use crate::{Damping, RmsFraction};
    let run = |damping: Damping| {
        seq();
        let mut prob = RosenbrockProblem { x: [-1.2, 1.0] };
        let config = StrategyConfig {
            damping,
            ..Default::default()
        };
        let report = minimize(&mut prob, &config);
        (report, prob.x)
    };
    let (more, x_more) = run(Damping::More);
    let (iso, x_iso) = run(Damping::IsotropicRms);
    let (hyb0, _) = run(Damping::Hybrid {
        rms_fraction: RmsFraction::new(0.0).expect("0 is a valid floor fraction"),
    });
    assert_eq!(hyb0.params_history, more.params_history);
    assert_ne!(iso.params_history, more.params_history);
    for (name, report, x) in [("more", &more, x_more), ("iso", &iso, x_iso)] {
        assert!(report.termination.was_successful(), "{name}: {report:?}");
        assert_relative_eq!(x[0], 1.0, epsilon = 1e-6);
        assert_relative_eq!(x[1], 1.0, epsilon = 1e-6);
    }
}

/// `r(x) = x + 1` under `x ≥ 0`: the unconstrained optimum `−1` lies outside
/// the box, so the constrained optimum is the bound `0` itself.
struct ShiftToBound {
    x: f64,
}

impl TrustRegionProblem for ShiftToBound {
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
        self.x = p[0];
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        r[(0, 0)] = self.x + 1.0;
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        jac[(0, 0)] = 1.0;
        Ok(())
    }
    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        Some(vec![(0.0, f64::INFINITY)])
    }
}

/// The fraction-to-boundary rule truncates a move toward a bound to `τ` of
/// the distance, so `x` shrinks by `(1 − τ)` per accepted step; after `K`
/// truncations the release step lands it exactly on the bound, where it is
/// held and the run stops stationary after `K + 1` steps. The plain projected
/// step (rule off) gets there in one. Without the release the component
/// approaches the bound geometrically, by `1 − τ` per step (a cut step is not
/// counted by the `xtol` stop), and is put on it only once the cut step ends
/// inside the active-set entry zone, dozens of steps later.
#[test]
fn release_lands_a_truncated_component_exactly_on_its_bound() {
    use crate::{BOUNDARY_FRACTION, BOUNDARY_RELEASE};
    seq();
    let run = |config: StrategyConfig| {
        let mut prob = ShiftToBound { x: 1.0 };
        let report = minimize(&mut prob, &config);
        (report, prob.x)
    };
    let (off, x_off) = run(StrategyConfig {
        boundary_fraction: 0.0,
        ..Default::default()
    });
    assert_eq!(off.termination, Termination::Gtol);
    assert_eq!(x_off, 0.0);
    assert_eq!(off.n_iter, 1);

    let (on, x_on) = run(StrategyConfig::default());
    assert_eq!(on.termination, Termination::Gtol, "{on:?}");
    assert_eq!(x_on, 0.0);
    assert_eq!(on.n_iter, BOUNDARY_RELEASE + 1);
    for k in 0..BOUNDARY_RELEASE {
        let (a, b) = (on.params_history[k][0], on.params_history[k + 1][0]);
        assert_relative_eq!(b, (1.0 - BOUNDARY_FRACTION) * a, max_relative = 1e-15);
    }

    let (held_back, x_held_back) = run(StrategyConfig {
        boundary_release: usize::MAX,
        ..Default::default()
    });
    assert!(held_back.termination.was_successful(), "{held_back:?}");
    assert_eq!(x_held_back, 0.0, "landed once inside the entry zone");
    assert!(
        held_back.n_iter > 10 * BOUNDARY_RELEASE,
        "{}",
        held_back.n_iter
    );
}

/// Deterministic noise in `[−½, ½)` (a SplitMix-style hash of `i`).
fn hash_noise(i: u64) -> f64 {
    let h = i.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    let h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (h >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// Two Gaussians `a·exp(−(x − c)²/(2w²))` plus a constant, parameters
/// `(a₁, c₁, w₁, a₂, c₂, w₂, b)`, on 201 points over `[−5, 5]`.
struct TwoGaussians {
    x: Vec<f64>,
    y: Vec<f64>,
    p: Vec<f64>,
}

impl TwoGaussians {
    /// Data with the second width `w2_true`, noise of amplitude 0.02 and a
    /// spike of 0.3 on every 23rd point, started at `start`.
    fn new(w2_true: f64, start: [f64; 7]) -> Self {
        let x: Vec<f64> = (0..201)
            .map(|i| -5.0 + 10.0 * f64::from(i) / 200.0)
            .collect();
        let truth = [1.0, 0.3, 0.8, 0.5, 2.0, w2_true, 0.1];
        let y = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| {
                let spike = if i % 23 == 5 { 0.3 } else { 0.0 };
                Self::model(&truth, xi) + 0.02 * hash_noise(i as u64) + spike
            })
            .collect();
        Self {
            x,
            y,
            p: start.to_vec(),
        }
    }

    fn model(p: &[f64], x: f64) -> f64 {
        let g = |a: f64, c: f64, w: f64| a * (-(x - c) * (x - c) / (2.0 * w * w)).exp();
        g(p[0], p[1], p[2]) + g(p[3], p[4], p[5]) + p[6]
    }
}

impl TrustRegionProblem for TwoGaussians {
    fn n_residuals(&self) -> usize {
        self.x.len()
    }
    fn n_params(&self) -> usize {
        7
    }
    fn params(&self) -> Vec<f64> {
        self.p.clone()
    }
    fn set_params(&mut self, p: &[f64]) {
        self.p.copy_from_slice(p);
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        for (i, (&xi, &yi)) in self.x.iter().zip(&self.y).enumerate() {
            r[(i, 0)] = Self::model(&self.p, xi) - yi;
        }
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        for (i, &xi) in self.x.iter().enumerate() {
            for o in [0, 3] {
                let (a, c, w) = (self.p[o], self.p[o + 1], self.p[o + 2]);
                let u = (xi - c) / w;
                let e = (-0.5 * u * u).exp();
                jac[(i, o)] = e;
                jac[(i, o + 1)] = a * e * u / w;
                jac[(i, o + 2)] = a * e * u * u / w;
            }
            jac[(i, 6)] = 1.0;
        }
        Ok(())
    }
}

/// A width whose optimum lies below its box `[0.3, 5]` (the data's second
/// peak has width 0.03) must end exactly on the lower bound under the
/// fraction-to-boundary rule, at no more than the cost the plain projected
/// step reaches (to a relative `1e-8`),
/// for `lm`, `trf` (whose Coleman–Li scaling is live on the two-sided box)
/// and `geodesic`.
#[test]
fn width_optimum_on_its_bound_is_reached_under_the_rule() {
    seq();
    let lo = 0.3;
    let bounds = vec![
        (f64::NEG_INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, f64::INFINITY),
        (lo, 5.0),
        (f64::NEG_INFINITY, f64::INFINITY),
        (f64::NEG_INFINITY, f64::INFINITY),
        (lo, 5.0),
        (f64::NEG_INFINITY, f64::INFINITY),
    ];
    let run = |config: &StrategyConfig| {
        let problem = TwoGaussians::new(0.03, [0.9, 0.2, 0.7, 0.4, 2.1, 0.6, 0.08]);
        let mut rec = Recorder::new(Box::new(problem), Some(bounds.clone()));
        let report = minimize(&mut rec, config);
        (report, rec.params())
    };
    let strategies: [(&str, StrategyConfig); 3] = [
        ("lm", StrategyConfig::default()),
        (
            "trf",
            StrategyConfig {
                bound_scaling: true,
                ..Default::default()
            },
        ),
        (
            "geodesic",
            StrategyConfig {
                geodesic: true,
                ..Default::default()
            },
        ),
    ];
    for (name, on) in strategies {
        let off = StrategyConfig {
            boundary_fraction: 0.0,
            ..on
        };
        let (r_off, p_off) = run(&off);
        let (r_on, p_on) = run(&on);
        assert!(r_on.termination.was_successful(), "{name}: {r_on:?}");
        assert_eq!(p_off[5], lo, "{name}: projected step off the bound");
        assert_eq!(p_on[5], lo, "{name}: rule ended at {p_on:?}");
        assert!(
            r_on.cost <= r_off.cost * (1.0 + 1e-8),
            "{name}: cost {} vs {} without the rule",
            r_on.cost,
            r_off.cost
        );
    }
}

/// A constructor of a fresh test problem.
type MakeProblem = fn() -> Box<dyn TrustRegionProblem>;

/// The rule only acts on a finite bound: with no box, or with a box whose
/// every bound is infinite, every trial point, the trajectory, the cost and
/// the counters are bit-identical with the rule on and off, for every step
/// kind and variant.
#[test]
fn no_finite_bound_leaves_the_rule_inert_bit_for_bit() {
    seq();
    let problems: [(&str, MakeProblem); 3] = [
        ("rosenbrock", || {
            Box::new(RosenbrockProblem { x: [-1.2, 1.0] })
        }),
        ("twoexp", || {
            Box::new(TwoExpProblem::new([0.9, 1.4], [0.4, 2.4]))
        }),
        ("gaussians", || {
            Box::new(TwoGaussians::new(0.5, [0.9, 0.2, 0.7, 0.4, 2.1, 0.6, 0.08]))
        }),
    ];
    let base = StrategyConfig::default();
    let variants: [(&str, StrategyConfig); 4] = [
        ("ne", cfg(StepKind::NormalEqLlt)),
        ("svd", cfg(StepKind::SvdSecular)),
        (
            "geodesic",
            StrategyConfig {
                geodesic: true,
                ..base
            },
        ),
        (
            "trf",
            StrategyConfig {
                bound_scaling: true,
                ..base
            },
        ),
    ];
    let bits = |vs: &[Vec<f64>]| -> Vec<Vec<u64>> {
        vs.iter()
            .map(|v| v.iter().map(|x| x.to_bits()).collect())
            .collect()
    };
    for (pname, make) in problems {
        let n = make().n_params();
        for boxed in [None, Some(vec![(f64::NEG_INFINITY, f64::INFINITY); n])] {
            for (vname, on) in &variants {
                let tag = format!("{pname} / {vname} / box {}", boxed.is_some());
                let off = StrategyConfig {
                    boundary_fraction: 0.0,
                    ..*on
                };
                let mut rec_on = Recorder::new(make(), boxed.clone());
                let r_on = minimize(&mut rec_on, on);
                let mut rec_off = Recorder::new(make(), boxed.clone());
                let r_off = minimize(&mut rec_off, &off);
                assert!(r_on.n_iter > 1, "{tag}: too short to compare");
                assert_eq!(bits(&rec_on.set_log), bits(&rec_off.set_log), "{tag}");
                assert_eq!(
                    bits(&r_on.params_history),
                    bits(&r_off.params_history),
                    "{tag}"
                );
                assert_eq!(r_on.cost.to_bits(), r_off.cost.to_bits(), "{tag}");
                assert_eq!(r_on.termination, r_off.termination, "{tag}");
                assert_eq!(
                    (r_on.n_iter, r_on.n_residual_evals, r_on.n_jacobian_evals),
                    (r_off.n_iter, r_off.n_residual_evals, r_off.n_jacobian_evals),
                    "{tag}"
                );
            }
        }
    }
}

/// The first-order measure of the `gtol` stop at the problem's current point
/// (no trust scaling, no box), as the driver computes it.
fn plain_cosine(problem: &mut dyn TrustRegionProblem) -> f64 {
    let (m, n) = (problem.n_residuals(), problem.n_params());
    let mut r = faer::Mat::<f64>::zeros(m, 1);
    let mut j = faer::Mat::<f64>::zeros(m, n);
    problem.residuals_into(r.as_mut()).expect("residuals");
    problem.jacobian_into(j.as_mut()).expect("jacobian");
    let g = j.transpose() * r.as_ref();
    let g: Vec<f64> = (0..n).map(|i| g[(i, 0)]).collect();
    let cols: Vec<f64> = (0..n).map(|c| j.col(c).norm_l2()).collect();
    spectrafit_trust_region::scaled_cosine_optimality(&g, None, &cols, r.as_ref().norm_l2())
}

/// A fit without bounds that runs until no trial lowers the cost (all three
/// tolerances 0) ends as converged at the minimum: what its cost could still
/// fall by there is below its rounding.
#[test]
fn an_unbounded_stall_at_the_minimum_is_converged() {
    seq();
    let mut prob = TwoGaussians::new(0.5, [0.9, 0.2, 0.7, 0.4, 2.1, 0.6, 0.08]);
    let exact = StrategyConfig {
        ftol: 0.0,
        xtol: 0.0,
        gtol: 0.0,
        ..Default::default()
    };
    let r = minimize(&mut prob, &exact);
    assert_eq!(r.termination, Termination::ConvergedAtFloor, "{r:?}");
    assert!(plain_cosine(&mut prob) <= 1e-7);
}

/// Residuals `r` that do not depend on the parameters `x`, beside a Jacobian
/// with the rows `j`: every trial is rejected and the run ends at its start
/// `x`, where the cost could fall by `½‖P_J r‖²` if the Jacobian were right.
/// Away from the start the residuals are multiplied by `elsewhere(x)`.
struct Stalled<const M: usize, const N: usize> {
    j: [[f64; N]; M],
    r: [f64; M],
    x: [f64; N],
    start: [f64; N],
    lower: f64,
    elsewhere: fn(&[f64; N]) -> f64,
}

impl<const M: usize, const N: usize> TrustRegionProblem for Stalled<M, N> {
    fn n_residuals(&self) -> usize {
        M
    }
    fn n_params(&self) -> usize {
        N
    }
    fn params(&self) -> Vec<f64> {
        self.x.to_vec()
    }
    fn set_params(&mut self, p: &[f64]) {
        self.x.copy_from_slice(p);
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        let f = if self.x == self.start {
            1.0
        } else {
            (self.elsewhere)(&self.x)
        };
        for (i, v) in self.r.iter().enumerate() {
            r[(i, 0)] = f * v;
        }
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        for (i, row) in self.j.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                jac[(i, c)] = v;
            }
        }
        Ok(())
    }
    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        Some(vec![(self.lower, f64::INFINITY); N])
    }
}

/// The end of a [`Stalled`] run at tolerance 1e-12 on every step kind, which
/// must agree; the run must end where it started.
fn stalled_end<const M: usize, const N: usize>(
    j: [[f64; N]; M],
    r: [f64; M],
    x: [f64; N],
    lower: f64,
    elsewhere: fn(&[f64; N]) -> f64,
) -> Termination {
    seq();
    let [a, b, c] = KINDS.map(|kind| {
        let mut prob = Stalled {
            j,
            r,
            x,
            start: x,
            lower,
            elsewhere,
        };
        let config = StrategyConfig {
            ftol: 1e-12,
            xtol: 1e-12,
            gtol: 1e-12,
            ..cfg(kind)
        };
        let report = minimize(&mut prob, &config);
        assert_eq!(prob.x, x, "{kind:?}");
        assert_eq!(report.n_iter, 0, "{kind:?}");
        report.termination
    });
    assert_eq!((a, b), (b, c));
    a
}

/// `2⁻²⁴`: beside a residual of 1 outside the range of the Jacobian, a
/// residual of this size inside it can lower the cost by `16 ε · cost`.
const AT_LIMIT: f64 = 1.0 / 16_777_216.0;

/// The limit on either side: a possible decrease of `16 ε · cost` is
/// converged, one above it by a part in 10⁶ is not, and a stall far from a
/// minimum is not.
#[test]
fn a_stall_is_converged_up_to_16_roundings_of_the_cost() {
    let end = |v: f64| stalled_end([[1.0], [0.0]], [v, 1.0], [1.0], f64::NEG_INFINITY, |_| 1.0);
    assert_eq!(end(0.5 * AT_LIMIT), Termination::ConvergedAtFloor);
    assert_eq!(end(AT_LIMIT), Termination::ConvergedAtFloor);
    assert_eq!(end(AT_LIMIT * (1.0 + 1e-6)), Termination::NoImprovement);
    assert_eq!(end(1e-3), Termination::NoImprovement);
    assert_eq!(end(1.0), Termination::NoImprovement);
}

/// Only directions the box leaves open count. With `x₀` on its bound and
/// its descent direction out of the box, the decrease is that of `x₁` alone;
/// the same gradient pointing into the box is a real descent direction.
#[test]
fn a_stall_on_a_bound_counts_the_open_directions_only() {
    let end = |r0: f64, r1: f64| {
        stalled_end(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
            [r0, r1, 1.0],
            [0.0, 1.0],
            0.0,
            |_| 1.0,
        )
    };
    assert_eq!(end(0.5, AT_LIMIT), Termination::ConvergedAtFloor);
    assert_eq!(end(0.5, 1e-3), Termination::NoImprovement);
    assert_eq!(end(-0.5, AT_LIMIT), Termination::NoImprovement);
}

/// With `judge_stall` off the same stall at the minimum keeps the old stop
/// reason, after the same evaluations at the same point.
#[test]
fn judging_a_stall_changes_the_stop_reason_only() {
    seq();
    let run = |judge_stall: bool| {
        let mut prob = TwoGaussians::new(0.5, [0.9, 0.2, 0.7, 0.4, 2.1, 0.6, 0.08]);
        let config = StrategyConfig {
            ftol: 0.0,
            xtol: 0.0,
            gtol: 0.0,
            judge_stall,
            ..Default::default()
        };
        (minimize(&mut prob, &config), prob.p)
    };
    let ((on, x_on), (off, x_off)) = (run(true), run(false));
    assert_eq!(on.termination, Termination::ConvergedAtFloor);
    assert_eq!(off.termination, Termination::NoImprovement);
    assert_eq!(x_on, x_off);
    assert_eq!(on.params_history, off.params_history);
    assert_eq!(on.n_residual_evals, off.n_residual_evals);
}

/// Two almost parallel columns hide a descent direction from the gradient:
/// its cosine is 1e-11, and `JᵀJ` is singular in working precision. The cost
/// could still fall by 1e-6 of itself along their difference, so the stall is
/// not converged.
#[test]
fn a_descent_direction_between_parallel_columns_is_not_converged() {
    let j = [[1.0, 1.0], [0.0, 1e-8], [0.0, 0.0]];
    let end = |v: f64| stalled_end(j, [0.0, v, 1.0], [1.0, 1.0], f64::NEG_INFINITY, |_| 1.0);
    assert_eq!(end(1e-3), Termination::NoImprovement);
}

/// A model that breaks away from the accepted point says nothing about a
/// minimum there: with a NaN or infinite cost at the trials the stall is not
/// converged, however small the possible decrease. The same holds with a
/// parameter held on its bound.
#[test]
fn a_stall_on_failed_trials_is_not_converged() {
    let end = |elsewhere: fn(&[f64; 1]) -> f64| {
        stalled_end(
            [[1.0], [0.0]],
            [0.5 * AT_LIMIT, 1.0],
            [1.0],
            f64::NEG_INFINITY,
            elsewhere,
        )
    };
    assert_eq!(end(|_| 1.0), Termination::ConvergedAtFloor);
    assert_eq!(end(|_| f64::NAN), Termination::NoImprovement);
    assert_eq!(end(|_| f64::INFINITY), Termination::NoImprovement);
    let held = |elsewhere: fn(&[f64; 2]) -> f64| {
        stalled_end(
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
            [0.5, 0.5 * AT_LIMIT, 1.0],
            [0.0, 1.0],
            0.0,
            elsewhere,
        )
    };
    assert_eq!(held(|_| 1.0), Termination::ConvergedAtFloor);
    assert_eq!(held(|_| f64::NAN), Termination::NoImprovement);
    // Only the plain projected trial, on the bound at 0, meets the NaN.
    let near = |elsewhere: fn(&[f64; 1]) -> f64| {
        stalled_end(
            [[1.0], [0.0]],
            [0.5 * AT_LIMIT, 1.0],
            [1e-9],
            0.0,
            elsewhere,
        )
    };
    let nan_on_the_bound = |x: &[f64; 1]| if x[0] == 0.0 { f64::NAN } else { 1.0 };
    assert_eq!(near(|_| 1.0), Termination::ConvergedAtFloor);
    assert_eq!(near(nan_on_the_bound), Termination::NoImprovement);
}

/// A trial that lowered the cost shows that more than rounding is left to
/// gain: the plain projected trial on the bound at 0 halves the residuals, the
/// shortened trial taken in its place gains nothing, and the stall at the start
/// is not converged.
#[test]
fn a_stall_after_a_lower_plain_trial_is_not_converged() {
    let lower_on_the_bound = |x: &[f64; 1]| if x[0] == 0.0 { 0.5 } else { 1.0 };
    let end = stalled_end(
        [[1.0], [0.0]],
        [0.5 * AT_LIMIT, 1.0],
        [1e-9],
        0.0,
        lower_on_the_bound,
    );
    assert_eq!(end, Termination::NoImprovement);
}

/// The limit holds at any size of the residuals: with squares that underflow,
/// a possible decrease above it is not converged and one below it is.
#[test]
fn the_limit_holds_where_the_squares_underflow() {
    let end = |v: f64| {
        let r = [v * 1.4e-155, 1.4e-155];
        stalled_end([[1.0], [0.0]], r, [1.0], f64::NEG_INFINITY, |_| 1.0)
    };
    assert_eq!(end(1.2 * AT_LIMIT), Termination::NoImprovement);
    assert_eq!(end(0.8 * AT_LIMIT), Termination::ConvergedAtFloor);
}

/// Exact fits: what is left of the residuals is rounding, all of it inside the
/// range of the Jacobian, so the cost could fall to 0 and the limit, relative
/// to the cost, is not met at any size. Such a stall keeps its end.
#[test]
fn a_stall_at_an_exact_fit_is_not_called_converged() {
    for v in [1e-17, 1e-150, 1e-160] {
        let end = stalled_end([[1.0], [0.0]], [v, 0.0], [1.0], f64::NEG_INFINITY, |_| 1.0);
        assert_eq!(end, Termination::NoImprovement, "{v:e}");
    }
}

/// A Jacobian with the wrong sign and no bounds: every trial raises the cost,
/// and the run ends at its start, far from the minimum, without success.
#[test]
fn a_wrong_jacobian_without_bounds_is_not_converged() {
    seq();
    for kind in KINDS {
        let mut prob = ScaledJacobian {
            inner: ReflectingBoxProblem {
                a: vec![vec![1.0], vec![0.5]],
                b: vec![3.0, 0.0],
                x: vec![1.0],
                bounds: vec![(f64::NEG_INFINITY, f64::INFINITY)],
            },
            col: 0,
            row: None,
            f: -1.0,
        };
        let report = minimize(&mut prob, &cfg(kind));
        assert_eq!(report.termination, Termination::NoImprovement, "{kind:?}");
        assert_eq!(prob.params(), vec![1.0], "{kind:?}");
    }
}

/// An optimum exactly on a bound, reached from a start far from it, ends on
/// the bound with a converged kind for `lm`, `trf` and `geodesic` (`auto`
/// takes the `trf` steps on one-sided bounds). The first case is
/// `r = (x₀ + 1e-3, x₁ − 1e6)` from `(1e-3, 1e6)`: before the stop tests knew
/// a step had been cut, the first cut step (3.5e-4) passed the `xtol` test
/// against `‖x‖ = 1e6` and the fit ended at `x₀ = 6.5e-4`.
#[test]
fn an_optimum_on_the_bound_is_reached_from_far_away() {
    seq();
    let configs: [(&str, StrategyConfig); 3] = [
        ("lm", StrategyConfig::default()),
        (
            "trf",
            StrategyConfig {
                bound_scaling: true,
                ..Default::default()
            },
        ),
        (
            "geodesic",
            StrategyConfig {
                geodesic: true,
                ..Default::default()
            },
        ),
    ];
    let cases: [([f64; 2], [f64; 2]); 3] = [
        ([-1e-3, 1e6], [1e-3, 1e6]),
        ([-1e-3, 1e6], [10.0, 0.0]),
        ([-5.0, 3.0], [400.0, -4.0]),
    ];
    for (name, cfg) in configs {
        for (b, x) in cases {
            let mut prob = ReflectingBoxProblem {
                a: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
                b: b.to_vec(),
                x: x.to_vec(),
                bounds: vec![(0.0, f64::INFINITY), (f64::NEG_INFINITY, f64::INFINITY)],
            };
            let r = minimize(&mut prob, &cfg);
            let tag = format!("{name} from {x:?}");
            assert!(r.termination.was_successful(), "{tag}: {r:?}");
            assert_eq!(
                prob.x[0], 0.0,
                "{tag}: {:?} after {} steps",
                prob.x, r.n_iter
            );
            assert_relative_eq!(prob.x[1], b[1], max_relative = 1e-12);
        }
    }
}

/// A two-parameter problem whose first parameter is the rescaled `s · u` of
/// `u ≥ 0`: `r = (u + 1, x₁ − 2 + u/2, 0.3 x₁)` with `u = x₀ / s`, so the
/// optimum has `x₀` on its bound at 0.
struct ScaledAtZero {
    s: f64,
    x: [f64; 2],
}

impl TrustRegionProblem for ScaledAtZero {
    fn n_residuals(&self) -> usize {
        3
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
        let u = self.x[0] / self.s;
        r[(0, 0)] = u + 1.0 + 0.1 * u * u;
        r[(1, 0)] = self.x[1] - 2.0 + 0.5 * u;
        r[(2, 0)] = 0.3 * self.x[1];
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        let u = self.x[0] / self.s;
        jac[(0, 0)] = (1.0 + 0.2 * u) / self.s;
        jac[(0, 1)] = 0.0;
        jac[(1, 0)] = 0.5 / self.s;
        jac[(1, 1)] = 1.0;
        jac[(2, 0)] = 0.0;
        jac[(2, 1)] = 0.3;
        Ok(())
    }
    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        Some(vec![
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, f64::INFINITY),
        ])
    }
}

/// A parameter bounded below by 0 takes the same iterates, up to its scale,
/// at a scale of 1e-6, 1 and 1e6: the fraction-to-boundary rule and its
/// landing on the bound depend on the parameter's own length scale, not on
/// the magnitude of the bound.
#[test]
fn a_zero_bound_behaves_alike_at_every_scale() {
    seq();
    let run = |s: f64| {
        let mut prob = ScaledAtZero {
            s,
            x: [3.0 * s, 0.0],
        };
        let r = minimize(&mut prob, &StrategyConfig::default());
        (r, prob.x)
    };
    let (base, x_base) = run(1.0);
    assert!(base.termination.was_successful(), "{base:?}");
    assert_eq!(x_base[0], 0.0);
    for s in [1e-6, 1e6] {
        let (r, x) = run(s);
        assert_eq!(r.termination, base.termination, "scale {s}");
        assert_eq!(r.n_iter, base.n_iter, "scale {s}");
        assert_eq!(x[0], 0.0, "scale {s}");
        for (a, b) in r.params_history.iter().zip(&base.params_history) {
            assert_relative_eq!(a[0] / s, b[0], max_relative = 1e-12, epsilon = 1e-300);
            assert_relative_eq!(a[1], b[1], max_relative = 1e-12);
        }
    }
}

/// `coupled_lower_bound_problem` with its Jacobian scaled by `f` in column
/// `col`, either in every row (`row: None`) or in one row only.
struct ScaledJacobian {
    inner: ReflectingBoxProblem,
    col: usize,
    row: Option<usize>,
    f: f64,
}

impl TrustRegionProblem for ScaledJacobian {
    fn n_residuals(&self) -> usize {
        self.inner.n_residuals()
    }
    fn n_params(&self) -> usize {
        self.inner.n_params()
    }
    fn params(&self) -> Vec<f64> {
        self.inner.params()
    }
    fn set_params(&mut self, p: &[f64]) {
        self.inner.set_params(p);
    }
    fn residuals_into(&mut self, r: MatMut<'_, f64>) -> Result<(), CoreError> {
        self.inner.residuals_into(r)
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        self.inner.jacobian_into(jac.as_mut())?;
        for i in 0..self.inner.n_residuals() {
            if self.row.is_none_or(|r| r == i) {
                jac[(i, self.col)] *= self.f;
            }
        }
        Ok(())
    }
    fn trust_scaling(&self, grad: &[f64]) -> Option<Vec<f64>> {
        self.inner.trust_scaling(grad)
    }
    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        self.inner.bounds()
    }
}

/// A Jacobian off by 1 % does not end a bounded fit as converged at the
/// rounding floor. With `x₀` held on its bound and `ftol = xtol = 0`, so
/// only the `gtol` test, the floor stop or a stall can end the run:
/// - one entry of the free column scaled by 1.01 points the step the wrong
///   way at the optimum; the run stalls at a cosine of 5.5e-4 (55 000 ·
///   `gtol`) and must end in `NoImprovement`;
/// - the whole free column scaled by 1.01 leaves the fixed point where it is
///   (`Jᵀr = 0` there either way), so that run converges to the optimum.
#[test]
fn a_wrong_jacobian_stall_is_not_converged_at_the_floor() {
    seq();
    let exact = StrategyConfig {
        ftol: 0.0,
        xtol: 0.0,
        ..Default::default()
    };
    let run = |row: Option<usize>| {
        let mut prob = ScaledJacobian {
            inner: coupled_lower_bound_problem([2.0, 0.0]),
            col: 1,
            row,
            f: 1.01,
        };
        let r = minimize(&mut prob, &exact);
        (r, prob.params())
    };
    let (stalled, x) = run(Some(1));
    assert_eq!(
        stalled.termination,
        Termination::NoImprovement,
        "{stalled:?}"
    );
    assert_eq!(x[0], 0.0);
    let (scaled, x) = run(None);
    assert!(scaled.termination.was_successful(), "{scaled:?}");
    assert_relative_eq!(x[1], 2.0, max_relative = 1e-8);
}

/// How [`GridProblem`] places its free parameter.
#[derive(Clone, Copy)]
enum Grid {
    /// The grid point at or below the requested value.
    Floor,
    /// The grid point nearest to the requested value.
    Nearest,
}

/// `r = (x₀ + 1, x₁ − 2)` with `x₀ ≥ 0`, held on its bound from the start,
/// and `x₁` placed by `set_params` on the grid `2.0004 + k · 1e-3`. The best
/// grid point is the start `2.0004`, where the projected-gradient cosine is
/// 4e-4, so every trial step of `x₁` is either undone by the grid (`Nearest`:
/// the applied step is 0) or carried past the optimum to `1.9994` (`Floor`:
/// the applied step is uphill and its model reduction negative).
struct GridProblem {
    x: [f64; 2],
    grid: Grid,
}

impl TrustRegionProblem for GridProblem {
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
        let k = (p[1] - 2.0004) / 1e-3;
        let k = match self.grid {
            Grid::Floor => k.floor(),
            Grid::Nearest => k.round(),
        };
        self.x = [p[0], 2.0004 + k * 1e-3];
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        r[(0, 0)] = self.x[0] + 1.0;
        r[(1, 0)] = self.x[1] - 2.0;
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        jac[(0, 0)] = 1.0;
        jac[(0, 1)] = 0.0;
        jac[(1, 0)] = 0.0;
        jac[(1, 1)] = 1.0;
        Ok(())
    }
    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        Some(vec![
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, f64::INFINITY),
        ])
    }
}

/// A trial the problem carries uphill (`Grid::Floor`: the applied step's
/// model reduction is negative) is not a floor stop, although the cosine
/// (4e-4) lies inside the gate of `gtol = 1e-4`: such a trial says nothing
/// about the rounding floor, so the run keeps bumping `λ`. Once `λ` is large
/// enough the step rounds away against `x`, which is not a floor stop either,
/// so the run ends in `NoImprovement` at the best grid point.
#[test]
fn an_uphill_applied_trial_is_not_a_floor_stop() {
    seq();
    let mut prob = GridProblem {
        x: [0.0, 2.0004],
        grid: Grid::Floor,
    };
    let config = StrategyConfig {
        gtol: 1e-4,
        ..Default::default()
    };
    let r = minimize(&mut prob, &config);
    assert_eq!(r.termination, Termination::NoImprovement, "{r:?}");
    assert_eq!(prob.x, [0.0, 2.0004]);
}

/// The floor stop's gate holds from above: a bounded stall at the rounding
/// floor (`Grid::Nearest`: every trial is undone, model reduction 0) at a
/// cosine of 4e-4, 148 · `gtol` for `gtol = 2.7e-6`, between the gate
/// (10 · `gtol`) and its cap 1e-2, ends in `NoImprovement`. The nearest stall
/// the stop must not take in the test suites sat at 149 · `gtol`.
#[test]
fn a_floor_stall_above_the_gate_ends_in_no_improvement() {
    seq();
    let mut prob = GridProblem {
        x: [0.0, 2.0004],
        grid: Grid::Nearest,
    };
    let config = StrategyConfig {
        gtol: 2.7e-6,
        ..Default::default()
    };
    let r = minimize(&mut prob, &config);
    assert_eq!(r.termination, Termination::NoImprovement, "{r:?}");
}

/// The cut-aware stop tests on the active-set path: with `x₂ ≥ 0` held on
/// its bound from the start, `r = (x₀ + 1e-3, x₁ − 1e6, x₂ + 5)` from
/// `(1e-3, 1e6, 0)` must still bring `x₀` exactly onto its bound. A cut step
/// of 3.5e-4 passes the `xtol` test against `‖x‖ = 1e6`, so counting it would
/// end the fit at `x₀ = 6.5e-4`.
#[test]
fn a_cut_step_does_not_stop_the_active_set_path() {
    seq();
    for config in [
        StrategyConfig::default(),
        StrategyConfig {
            bound_scaling: true,
            ..Default::default()
        },
    ] {
        let mut prob = ReflectingBoxProblem {
            a: vec![
                vec![1.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0],
                vec![0.0, 0.0, 1.0],
            ],
            b: vec![-1e-3, 1e6, -5.0],
            x: vec![1e-3, 1e6, 0.0],
            bounds: vec![
                (0.0, f64::INFINITY),
                (f64::NEG_INFINITY, f64::INFINITY),
                (0.0, f64::INFINITY),
            ],
        };
        let r = minimize(&mut prob, &config);
        assert!(r.termination.was_successful(), "{r:?}");
        assert_eq!(prob.x[0], 0.0, "{:?} after {} steps", prob.x, r.n_iter);
        assert_eq!(prob.x[2], 0.0);
    }
}

/// `r₀(x) = x₀ − ½` on `x₀ ≥ 0` with a Jacobian of `0.4` instead of 1, so
/// the damped step from `x₀ = 1` overshoots the bound:
/// `δ₀ = −1.25 / (1 + λ)`. With a second parameter (`held`), also
/// `r₁ = x₁ + 1` on `x₁ ≥ 0` from `x₁ = 0`: its gradient points out of the
/// box, so it is held and the driver takes the active-set path for `x₀`,
/// with the same step. Records `x₀` at every residual evaluation.
struct ShortJacobianProblem {
    x: Vec<f64>,
    evaluated: Vec<f64>,
}

impl ShortJacobianProblem {
    /// The problem from `x₀ = 1`, with the held second parameter if `held`.
    fn new(held: bool) -> Self {
        Self {
            x: if held { vec![1.0, 0.0] } else { vec![1.0] },
            evaluated: Vec::new(),
        }
    }
}

impl TrustRegionProblem for ShortJacobianProblem {
    fn n_residuals(&self) -> usize {
        self.x.len()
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
        self.evaluated.push(self.x[0]);
        r[(0, 0)] = self.x[0] - 0.5;
        if self.x.len() > 1 {
            r[(1, 0)] = self.x[1] + 1.0;
        }
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        jac[(0, 0)] = 0.4;
        if self.x.len() > 1 {
            jac[(0, 1)] = 0.0;
            jac[(1, 0)] = 0.0;
            jac[(1, 1)] = 1.0;
        }
        Ok(())
    }
    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        Some(vec![(0.0, f64::INFINITY); self.x.len()])
    }
}

/// The cut never rescues a step the projection rejects. From `x₀ = 1` the
/// first four trials (`λ` = 1e-3, 2e-3, 8e-3, 6.4e-2) cross 0; projected
/// they end on 0, where the cost equals the start's (`ρ = 0`), so each is
/// rejected after evaluating only the plain projected trial, and `λ` rises
/// as it does without the rule. Cut to `τ = 0.35` of the distance, the first
/// would have ended at 0.65 with `ρ ≈ 1.9` and been accepted. The fifth
/// trial (`λ = 1.024`) stays inside the box and is accepted uncut. The same
/// holds on the active-set path, with a second parameter held on its bound.
#[test]
fn the_cut_does_not_rescue_a_rejected_projected_step() {
    seq();
    for held in [false, true] {
        let mut prob = ShortJacobianProblem::new(held);
        let r = minimize(&mut prob, &StrategyConfig::default());
        let tag = format!("held {held}: {r:?} {:?}", prob.evaluated);
        assert_ne!(r.termination, Termination::MaxEval, "{tag}");
        assert_eq!(&prob.evaluated[..5], &[1.0, 0.0, 0.0, 0.0, 0.0], "{tag}");
        let first = 1.0 - 0.2 / (0.16 * (1.0 + 1.024));
        assert_relative_eq!(prob.evaluated[5], first, max_relative = 1e-12);
        assert_relative_eq!(r.params_history[1][0], first, max_relative = 1e-12);
        assert!(!prob.evaluated.contains(&0.65), "{tag}");
    }
}

/// Counts the residual evaluations a driver asks `inner` for, the geodesic
/// probes (`probe_residuals_into`) apart from the start and the trials
/// (`residuals_into`). Attempts are counted, failed ones included, so the
/// counts do not depend on the driver's own bookkeeping.
struct EvalCounter {
    inner: Box<dyn TrustRegionProblem>,
    trials: usize,
    probes: usize,
}

impl EvalCounter {
    fn new(inner: Box<dyn TrustRegionProblem>) -> Self {
        Self {
            inner,
            trials: 0,
            probes: 0,
        }
    }
}

impl TrustRegionProblem for EvalCounter {
    fn n_residuals(&self) -> usize {
        self.inner.n_residuals()
    }
    fn n_params(&self) -> usize {
        self.inner.n_params()
    }
    fn params(&self) -> Vec<f64> {
        self.inner.params()
    }
    fn set_params(&mut self, p: &[f64]) {
        self.inner.set_params(p);
    }
    fn residuals_into(&mut self, r: MatMut<'_, f64>) -> Result<(), CoreError> {
        self.trials += 1;
        self.inner.residuals_into(r)
    }
    fn probe_residuals_into(&mut self, r: MatMut<'_, f64>) -> Result<(), CoreError> {
        self.probes += 1;
        self.inner.probe_residuals_into(r)
    }
    fn jacobian_into(&mut self, jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        self.inner.jacobian_into(jac)
    }
    fn trust_scaling(&self, grad: &[f64]) -> Option<Vec<f64>> {
        self.inner.trust_scaling(grad)
    }
    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        self.inner.bounds()
    }
}

/// No evaluation starts once `max_nfev` is spent: not a trial, not the gate's
/// evaluation of the plain projected trial, not the geodesic probe. Every
/// budget from 1 to 20 evaluations ends with at most that many, by the
/// problem's own count and by the report, under `lm`, `trf` and `geodesic`
/// on three problems, one per way to a trial:
///
/// * `cut`: the first five trials are cut (`x₀` from `1e-3` toward its bound
///   at 0, optimum at `−1e-3`), so each needs the gate's evaluation;
/// * `unbounded`: Rosenbrock, which no strategy solves in 20 evaluations;
/// * `held`: `x₁` starts and stays on its bound, so the trials are those of
///   the active-set step. It converges in a few steps, so fewer budgets stop
///   it.
///
/// The budgets that stop a fit mid-way end in `MaxEval`, and on the first two
/// problems at least five of them do.
#[test]
fn the_gate_stays_inside_the_evaluation_budget() {
    seq();
    let configs = [
        ("lm", StrategyConfig::default()),
        (
            "trf",
            StrategyConfig {
                bound_scaling: true,
                ..Default::default()
            },
        ),
        (
            "geodesic",
            StrategyConfig {
                geodesic: true,
                ..Default::default()
            },
        ),
    ];
    let boxed = |b: [f64; 2], x: [f64; 2], bounds: [(f64, f64); 2]| ReflectingBoxProblem {
        a: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
        b: b.to_vec(),
        x: x.to_vec(),
        bounds: bounds.to_vec(),
    };
    let free = (f64::NEG_INFINITY, f64::INFINITY);
    let positive = (0.0, f64::INFINITY);
    let problem = |name: &str| -> Box<dyn TrustRegionProblem> {
        match name {
            "cut" => Box::new(boxed([-1e-3, 1e6], [1e-3, 1e6], [positive, free])),
            "unbounded" => Box::new(RosenbrockProblem { x: [-1.2, 1.0] }),
            "held" => Box::new(boxed([1.0, -1.0], [2.0, 0.0], [free, positive])),
            other => panic!("unknown problem {other}"),
        }
    };
    let mut over = Vec::new();
    for (solver, cfg) in configs {
        for (name, least_stopped) in [("cut", 5), ("unbounded", 5), ("held", 1)] {
            let mut stopped = 0;
            for max_nfev in 1..=20 {
                let mut prob = EvalCounter::new(problem(name));
                let r = minimize(&mut prob, &StrategyConfig { max_nfev, ..cfg });
                let asked = prob.trials + prob.probes;
                assert_eq!(asked, r.n_residual_evals, "{solver} {name} {max_nfev}");
                if asked > max_nfev {
                    over.push(format!("{solver} {name}: budget {max_nfev}, {asked} used"));
                }
                stopped += usize::from(r.termination == Termination::MaxEval);
            }
            assert!(
                stopped >= least_stopped,
                "{solver} {name}: {stopped} budgets ended in MaxEval"
            );
        }
    }
    assert!(over.is_empty(), "over budget:\n{}", over.join("\n"));
}

/// The geodesic probe is spent only when the budget also covers the trial
/// after it; with one evaluation left the driver takes the plain velocity
/// step. On the two-exponential fit, which converges in 6 accepted steps of
/// two evaluations each (13 with the start), budget by budget:
///
/// * 1: the start only, `MaxEval`;
/// * 2 (one left): no probe, the step of `lm`, bit for bit;
/// * 3 (two left): a probe, the step of the unlimited geodesic fit;
/// * 4 to 12: the accepted points of the unlimited fit, then for an even
///   budget one plain step; the whole budget is used. The fit stops on it up
///   to 11; at 12 the plain last step already meets the `xtol` stop;
/// * 13: the unlimited fit, with its own stop.
#[test]
fn the_geodesic_probe_is_skipped_when_only_the_trial_fits_the_budget() {
    seq();
    let run = |geodesic: bool, max_nfev: usize| {
        let mut prob = EvalCounter::new(Box::new(TwoExpProblem::new([0.9, 1.4], [0.4, 2.4])));
        let cfg = StrategyConfig {
            geodesic,
            max_nfev,
            ..Default::default()
        };
        let r = minimize(&mut prob, &cfg);
        (r, prob.trials, prob.probes)
    };
    let (full, _, _) = run(true, usize::MAX);
    assert_eq!(
        (full.termination, full.n_residual_evals),
        (Termination::Xtol, 13)
    );

    let (lm, _, _) = run(false, 2);
    let (one_left, _, probes) = run(true, 2);
    assert_eq!(probes, 0, "{one_left:?}");
    assert_eq!(one_left.params_history, lm.params_history);
    assert_eq!(one_left.cost.to_bits(), lm.cost.to_bits());

    for max_nfev in 1..=12 {
        let (r, trials, probes) = run(true, max_nfev);
        let tag = format!("budget {max_nfev}: {r:?}");
        let stop = if max_nfev == 12 {
            Termination::Xtol
        } else {
            Termination::MaxEval
        };
        assert_eq!(r.termination, stop, "{tag}");
        assert_eq!(probes, (max_nfev - 1) / 2, "{tag}");
        assert_eq!(trials + probes, max_nfev, "{tag}");
        let accelerated = probes + 1;
        assert_eq!(
            r.params_history[..accelerated],
            full.params_history[..accelerated],
            "{tag}"
        );
    }

    let (exact, _, _) = run(true, 13);
    assert_eq!(exact.termination, full.termination);
    assert_eq!(exact.params_history, full.params_history);
    assert_eq!(exact.cost_history, full.cost_history);
    assert_eq!(exact.n_residual_evals, full.n_residual_evals);
}

/// A budget spent by the start evaluation stops the trial, not the stops that
/// need none: a start that is already the optimum still ends in `Gtol` with a
/// budget of 1, and a budget of 0, which the start overruns by its one
/// unavoidable evaluation, ends like a budget of 1.
#[test]
fn a_budget_spent_at_the_start_still_reports_a_stationary_start() {
    seq();
    for geodesic in [false, true] {
        for max_nfev in [0, 1] {
            let cfg = StrategyConfig {
                geodesic,
                max_nfev,
                ..Default::default()
            };
            for (x, stop) in [(1.0, Termination::Gtol), (2.0, Termination::MaxEval)] {
                let mut prob = LinearProblem {
                    a: vec![vec![1.0], vec![1.0]],
                    b: vec![0.0, 2.0],
                    x: vec![x],
                    jac_points: Vec::new(),
                };
                let r = minimize(&mut prob, &cfg);
                assert_eq!(r.termination, stop, "{cfg:?} from {x}: {r:?}");
                assert_eq!(r.n_residual_evals, 1, "{cfg:?} from {x}: {r:?}");
                assert_eq!(r.params_history, vec![vec![x]], "{cfg:?} from {x}");
            }
        }
    }
}

/// `r(x) = x − ½` on `x ≥ 0` from `x = 1`, with a Jacobian of 0.4 so the
/// first step crosses the bound and is cut; the residuals can be evaluated
/// at the start only. Elsewhere they fail (`fails`) or are NaN. Counts
/// every evaluation attempt, failed ones included.
struct BrokenModel {
    x: f64,
    fails: bool,
    attempts: usize,
}

impl TrustRegionProblem for BrokenModel {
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
        self.x = p[0];
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        self.attempts += 1;
        if self.x == 1.0 {
            r[(0, 0)] = self.x - 0.5;
        } else if self.fails {
            return Err(CoreError::Eval("model cannot be evaluated".into()));
        } else {
            r[(0, 0)] = f64::NAN;
        }
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        jac[(0, 0)] = 0.4;
        Ok(())
    }
    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        Some(vec![(0.0, f64::INFINITY)])
    }
}

/// A model broken everywhere but at the start ends as it does without the
/// rule. One that cannot be evaluated ends in `NumericalError` at the first
/// trial, whose plain projected point is the gate's: two attempts, the
/// start and that point, of which only the start counts as an evaluation.
/// One that evaluates to NaN rejects every trial
/// and ends in `NoImprovement` after 46 evaluations, the count of the driver
/// without the rule.
#[test]
fn a_broken_model_ends_as_without_the_rule() {
    seq();
    let mut failing = BrokenModel {
        x: 1.0,
        fails: true,
        attempts: 0,
    };
    let r = minimize(&mut failing, &StrategyConfig::default());
    assert_eq!(r.termination, Termination::NumericalError, "{r:?}");
    assert_eq!(r.n_residual_evals, 1);
    assert_eq!(failing.attempts, 2);
    assert_eq!(failing.x, 1.0);
    let mut nan = BrokenModel {
        x: 1.0,
        fails: false,
        attempts: 0,
    };
    let r = minimize(&mut nan, &StrategyConfig::default());
    assert_eq!(r.termination, Termination::NoImprovement, "{r:?}");
    assert_eq!(r.n_residual_evals, 46);
    assert_eq!(nan.x, 1.0);
}

/// A stall at the rounding floor with a parameter on its bound that is not
/// held. `J = s·[[1, 1], [0, 1], [0, 0]]` and residuals `(0, r₁, R)` that do
/// not depend on `x`, from `x = (0, 0)` with `x₀ ≥ 0`: `g₀ = 0` exactly, so
/// `x₀` is not held, while the coupling makes every step's `δ₀ = r₁ / s`
/// (scaled by the damping) negative, out of the box from distance 0. No
/// trial can lower the cost; `r₁ / R` puts the scaled cosine a few times
/// above `gtol` and the first trial's model reduction at the rounding floor.
struct FloorOnBound {
    x: Vec<f64>,
}

/// `s`, `r₁` and `R` of [`FloorOnBound`].
const FLOOR_S: f64 = 1.0;
const FLOOR_R1: f64 = -4e-8;
const FLOOR_BIG: f64 = 1.0;

impl TrustRegionProblem for FloorOnBound {
    fn n_residuals(&self) -> usize {
        3
    }
    fn n_params(&self) -> usize {
        2
    }
    fn params(&self) -> Vec<f64> {
        self.x.clone()
    }
    fn set_params(&mut self, p: &[f64]) {
        self.x.copy_from_slice(p);
    }
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        r[(0, 0)] = 0.0;
        r[(1, 0)] = FLOOR_R1;
        r[(2, 0)] = FLOOR_BIG;
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        for (i, row) in [[1.0, 1.0], [0.0, 1.0], [0.0, 0.0]].iter().enumerate() {
            for (c, v) in row.iter().enumerate() {
                jac[(i, c)] = FLOOR_S * v;
            }
        }
        Ok(())
    }
    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        Some(vec![
            (0.0, f64::INFINITY),
            (f64::NEG_INFINITY, f64::INFINITY),
        ])
    }
}

/// The floor stop is reached with the rule as without it: on
/// [`FloorOnBound`], where every trial step leaves the box from a parameter
/// sitting on its bound, the fit ends as `ConvergedAtFloor` after the start
/// and one trial, with the default rule as with the rule off
/// (`boundary_fraction: 0.0`). The component on its bound is not cut (its
/// cut would be the zero step), so the trial is the plain projected one
/// and the floor stop judges it as without the rule.
#[test]
fn a_floor_stall_on_an_unheld_bound_still_converges_at_the_floor() {
    seq();
    for boundary_fraction in [0.0, StrategyConfig::default().boundary_fraction] {
        let mut prob = FloorOnBound { x: vec![0.0, 0.0] };
        let cfg = StrategyConfig {
            boundary_fraction,
            ..Default::default()
        };
        let r = minimize(&mut prob, &cfg);
        assert_eq!(
            r.termination,
            Termination::ConvergedAtFloor,
            "τ {boundary_fraction}: {r:?}"
        );
        assert_eq!(r.n_residual_evals, 2, "τ {boundary_fraction}: {r:?}");
        assert_eq!(prob.x, vec![0.0, 0.0]);
    }
}

/// The evaluation counts of the bound-reaching cases pinned exactly, so a
/// later change that moves them fails. `r = (x₀ − b₀, x₁ − b₁)`
/// with `x₀ ≥ 0` and `b₀ < 0`, so the optimum has `x₀` on its bound.
/// Without the fraction-to-boundary rule each fit landed on the bound with a
/// single projected step; with it, the crossing component takes `K` cut steps and
/// the release (`K + 1 = 6` steps), and `geodesic` pays an extra evaluation
/// per step for its second-derivative probe. Each of the `K` cut steps also
/// evaluates the plain projected trial first (the gate of the rule), 5 more
/// evaluations per fit. Recorded counts (no rule → rule without the gate →
/// rule with the gate):
/// - `[−1e-3, 1e6]` from `[1e-3, 1e6]`: `lm` 2 → 7 → 12, `trf` 2 → 7 → 12,
///   `geodesic` 3 → 13 → 18;
/// - `[−1e-3, 1e6]` from `[10, 0]`: `lm` 5 → 8 → 13, `trf` 5 → 8 → 13,
///   `geodesic` 7 → 15 → 20. Here the old fit stopped short
///   (`x₁ = 999999.9999999986`, cost 5.0000000000098e-7); the new one reaches
///   `x₁ = 1e6` (cost 5e-7);
/// - `[−5, 3]` from `[400, −4]`: `lm` 4 → 7 → 12, `trf` 4 → 7 → 12,
///   `geodesic` 5 → 13 → 18.
///   Here too the old fit stopped short (`x₁ = 2.9999999997411146`); the new
///   one reaches `x₁ = 3`.
///
/// Every fit ends with `x₀` exactly on its bound and `x₁` exactly at `b₁`.
#[test]
fn the_bound_reaching_costs_stay_pinned() {
    seq();
    let configs: [(&str, StrategyConfig); 3] = [
        ("lm", StrategyConfig::default()),
        (
            "trf",
            StrategyConfig {
                bound_scaling: true,
                ..Default::default()
            },
        ),
        (
            "geodesic",
            StrategyConfig {
                geodesic: true,
                ..Default::default()
            },
        ),
    ];
    let cases: [([f64; 2], [f64; 2], [usize; 3]); 3] = [
        ([-1e-3, 1e6], [1e-3, 1e6], [12, 12, 18]),
        ([-1e-3, 1e6], [10.0, 0.0], [13, 13, 20]),
        ([-5.0, 3.0], [400.0, -4.0], [12, 12, 18]),
    ];
    for (b, x, nfevs) in cases {
        for ((name, cfg), nfev) in configs.iter().zip(nfevs) {
            let mut prob = ReflectingBoxProblem {
                a: vec![vec![1.0, 0.0], vec![0.0, 1.0]],
                b: b.to_vec(),
                x: x.to_vec(),
                bounds: vec![(0.0, f64::INFINITY), (f64::NEG_INFINITY, f64::INFINITY)],
            };
            let r = minimize(&mut prob, cfg);
            let tag = format!("{name} from {x:?} to {b:?}");
            assert!(r.termination.was_successful(), "{tag}: {r:?}");
            assert_eq!(r.n_residual_evals, nfev, "{tag}: evaluations");
            assert_eq!(prob.x, vec![0.0, b[1]], "{tag}");
        }
    }
}

/// Every valid floor fraction keeps the Rosenbrock fit converging from
/// `(−1.2, 1)` on both step paths: `c ≤ 1` bounds the floor by the largest
/// Moré entry, so the heavy damping that stops a fit beside its start
/// (`c = 10⁶` reports `Ftol` after a step shorter than `10⁻⁹`) is out of reach.
#[test]
fn every_valid_floor_fraction_reaches_the_rosenbrock_minimum() {
    use crate::{Damping, RmsFraction};
    for kind in KINDS {
        for c in [0.0, 0.5, 1.0] {
            seq();
            let mut prob = RosenbrockProblem { x: [-1.2, 1.0] };
            let config = StrategyConfig {
                kind,
                damping: Damping::Hybrid {
                    rms_fraction: RmsFraction::new(c).expect("valid floor fraction"),
                },
                ..Default::default()
            };
            let report = minimize(&mut prob, &config);
            assert!(
                report.termination.was_successful(),
                "{kind:?}, c = {c}: {report:?}"
            );
            assert_relative_eq!(prob.x[0], 1.0, epsilon = 1e-6);
            assert_relative_eq!(prob.x[1], 1.0, epsilon = 1e-6);
        }
    }
}

// ---------------------------------------------------------------------------
// Saving a run and going on with it
// ---------------------------------------------------------------------------

/// Two functions whose Jacobian loses its rank at their common zero 0, so that every step gains a
/// constant factor only and a run is long. The bounds stay away from the way there, and the
/// upper bound of the second parameter is infinite.
struct SlowProblem {
    x: [f64; 2],
    boxed: bool,
}

impl TrustRegionProblem for SlowProblem {
    fn n_residuals(&self) -> usize {
        3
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
        let (u, v) = (self.x[0] - 2.0 * self.x[1], self.x[0] + self.x[1]);
        for (i, value) in [u * u, 3.0 * v * v, u * v].into_iter().enumerate() {
            r[(i, 0)] = value;
        }
        Ok(())
    }
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        let (u, v) = (self.x[0] - 2.0 * self.x[1], self.x[0] + self.x[1]);
        let rows = [
            [2.0 * u, -4.0 * u],
            [6.0 * v, 6.0 * v],
            [u + v, u - 2.0 * v],
        ];
        for (i, row) in rows.into_iter().enumerate() {
            for (c, value) in row.into_iter().enumerate() {
                jac[(i, c)] = value;
            }
        }
        Ok(())
    }
    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        self.boxed
            .then(|| vec![(-50.0, 60.0), (-40.0, f64::INFINITY)])
    }
}

/// What a report says, with every float as its bits.
fn bits(r: &Report) -> (String, Vec<u64>) {
    let points = r.params_history.iter().flatten();
    let floats = r.cost_history.iter().chain(&r.gradient_norm_history);
    let floats = floats.chain(points).chain([&r.cost, &r.gradient_norm]);
    let counters = (
        r.termination,
        r.n_iter,
        r.n_residual_evals,
        r.n_jacobian_evals,
    );
    (
        format!("{counters:?}"),
        floats.map(|v| v.to_bits()).collect(),
    )
}

/// A run that is written as JSON after 3 accepted steps and goes on with a new problem ends after
/// 40 steps with the bits of the run without a break.
#[test]
fn resume_after_three_steps_repeats_the_run() {
    seq();
    for boxed in [false, true] {
        for geodesic in [false, true] {
            let config = StrategyConfig {
                ftol: 0.0,
                xtol: 0.0,
                gtol: 0.0,
                max_iter: 40,
                geodesic,
                bound_scaling: boxed,
                ..Default::default()
            };
            let start = || SlowProblem {
                x: [3.0, -1.0],
                boxed,
            };
            let mut whole = start();
            let mut run = init(&mut whole, &config);
            while terminate(&run).is_none() {
                step(&mut run);
            }
            let end = run.state();
            let want = postprocess(run);
            assert_eq!((want.n_iter, want.termination), (40, Termination::MaxEval));

            let mut first = start();
            let mut run = init(&mut first, &config);
            for _ in 0..3 {
                assert_eq!(step(&mut run), StepOutcome::Accepted);
            }
            let saved = serde_json::to_string(&run.state()).expect("json");
            let state: LmState = serde_json::from_str(&saved).expect("a state");
            assert_eq!(state, run.state());
            // The stop reason of a run that goes on, and no float.
            assert_eq!(saved.matches("null").count(), 1, "{saved}");
            assert_eq!(saved.contains("\"inf\""), boxed, "{saved}");

            let mut second = SlowProblem {
                x: [f64::NAN; 2],
                boxed,
            };
            let mut run = resume(&mut second, &config, state).expect("the same problem");
            while terminate(&run).is_none() {
                step(&mut run);
            }
            assert_eq!(run.state(), end);
            let got = postprocess(run);
            assert_eq!(bits(&got), bits(&want));
            assert_eq!(second.x.map(f64::to_bits), whole.x.map(f64::to_bits));
        }
    }
}

/// The boundary rule cuts a parameter five accepted steps in a row and then releases it: a run
/// saved in between has to count on. Every step of the run is saved once.
#[test]
fn a_resumed_run_counts_the_cut_steps_on() {
    seq();
    let config = StrategyConfig::default();
    let mut problem = ShiftToBound { x: 1.0 };
    let want = minimize(&mut problem, &config);
    let mut streaks = Vec::new();
    for steps in 0..want.n_iter {
        let mut problem = ShiftToBound { x: 1.0 };
        let mut run = init(&mut problem, &config);
        for _ in 0..steps {
            step(&mut run);
        }
        let state = run.state();
        streaks.push(state.boundary_streak[0]);
        let mut problem = ShiftToBound { x: 0.0 };
        let mut run = resume(&mut problem, &config, state).expect("the same problem");
        while terminate(&run).is_none() {
            step(&mut run);
        }
        assert_eq!(bits(&postprocess(run)), bits(&want), "{steps}");
    }
    assert_eq!(streaks, [0, 1, 2, 3, 4, 5]);
}

/// A run that has ended stays ended, before and after it was saved.
#[test]
fn an_ended_run_takes_no_step() {
    seq();
    let mut problem = RosenbrockProblem { x: [-1.2, 1.0] };
    let config = StrategyConfig::default();
    let mut run = init(&mut problem, &config);
    while terminate(&run).is_none() {
        step(&mut run);
    }
    let end = run.state();
    assert_eq!(step(&mut run), StepOutcome::Finished(Termination::Xtol));
    assert_eq!(run.state(), end);
    let mut run = resume(&mut problem, &config, end.clone()).expect("the same problem");
    assert_eq!(step(&mut run), StepOutcome::Finished(Termination::Xtol));
    assert_eq!(run.state(), end);
}

/// A state is refused by a problem with another number of parameters and by a run with other bounds.
#[test]
fn a_state_of_another_problem_is_refused() {
    let config = StrategyConfig::default();
    let mut slow = SlowProblem {
        x: [3.0, -1.0],
        boxed: false,
    };
    let state = init(&mut slow, &config).state();
    slow.boxed = true;
    let refused = resume(&mut slow, &config, state.clone()).err();
    assert!(matches!(refused, Some(ResumeError::OtherProblem)));
    let mut one = LinearProblem {
        a: vec![vec![1.0]],
        b: vec![2.0],
        x: vec![0.0],
        jac_points: Vec::new(),
    };
    let refused = resume(&mut one, &config, state).err();
    assert!(matches!(refused, Some(ResumeError::OtherProblem)));
}

/// The record of a step holds the state before it, and the damping of the next record follows from
/// it by the rule of Nielsen: `λ' = λ · max(1/3, 1 − (2ρ−1)³) · 2^{k(k+1)/2}` after `k` rejected trials.
#[test]
fn a_record_is_the_state_before_its_step() {
    seq();
    for x0 in [[-1.2, 1.0], [6.4, -3.1], [-20.0, 7.0]] {
        let mut problem = RosenbrockProblem { x: x0 };
        let r = minimize(&mut problem, &StrategyConfig::default());
        assert!(r.n_iter >= 5, "{x0:?}");
        assert_eq!(r.iterations.len(), r.n_iter);
        for (i, step) in r.iterations.iter().enumerate() {
            assert_eq!(step.cost.to_bits(), r.cost_history[i].to_bits());
            let gradient = r.gradient_norm_history[i];
            assert_eq!(step.gradient_norm.to_bits(), gradient.to_bits());
            let (a, b) = (&r.params_history[i], &r.params_history[i + 1]);
            let length = f64::hypot(b[0] - a[0], b[1] - a[1]);
            assert_relative_eq!(step.step_norm, length, max_relative = 1e-14);
        }
        for pair in r.iterations.windows(2) {
            let fall = f64::max(1.0 / 3.0, 1.0 - (2.0 * pair[0].rho - 1.0).powi(3));
            let k = pair[1].rejected_trials;
            let want = pair[0].lambda * fall * 2f64.powi((k * (k + 1) / 2) as i32);
            assert_relative_eq!(pair[1].lambda, want, max_relative = 1e-12);
        }
        let trials: u64 = r.iterations.iter().map(|s| 1 + s.rejected_trials).sum();
        assert!(r.n_residual_evals as u64 > trials, "{x0:?}");
    }
}

/// A cancelled run reports the point of its last step, with one record for each step.
#[test]
fn a_cancelled_run_keeps_its_two_steps() {
    seq();
    let config = StrategyConfig::default();
    let mut whole = RosenbrockProblem { x: [-1.2, 1.0] };
    let end = minimize(&mut whole, &config);
    let mut problem = RosenbrockProblem { x: [-1.2, 1.0] };
    let mut run = init(&mut problem, &config);
    step(&mut run);
    step(&mut run);
    run.cancel();
    let report = postprocess(run);
    assert_eq!(report.termination, Termination::Cancelled);
    assert!(!report.termination.was_successful());
    assert_eq!((report.n_iter, report.iterations.len()), (2, 2));
    assert_eq!(report.params_history[..], end.params_history[..3]);
    assert_eq!(problem.x.to_vec(), end.params_history[2]);
}

// ---------------------------------------------------------------------------
// The normal equations in blocks
// ---------------------------------------------------------------------------

/// Two groups of rows with one and two parameters of their own (columns 3, and 0 and 4) and two shared
/// ones (columns 2 and 1), in small integers, and one row that sees the shared ones only.
fn arrow_jacobian() -> Mat<f64> {
    let rows = [
        [0.0, 1.0, 2.0, 3.0, 0.0],
        [0.0, -2.0, 1.0, 1.0, 0.0],
        [2.0, 1.0, -1.0, 0.0, 1.0],
        [1.0, 0.0, 3.0, 0.0, -2.0],
        [-1.0, 2.0, 1.0, 0.0, 1.0],
        [3.0, 1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 1.0, 0.0, 0.0],
    ];
    Mat::from_fn(7, 5, |i, c| rows[i][c])
}

fn in_blocks(j: &Mat<f64>) -> ArrowMatrix {
    let gram = |rows: &[usize], columns: &[usize]| {
        Mat::from_fn(rows.len(), columns.len(), |i, c| {
            (0..j.nrows())
                .map(|r| j[(r, rows[i])] * j[(r, columns[c])])
                .sum::<f64>()
        })
    };
    let shared = vec![2, 1];
    let block = |columns: Vec<usize>| ArrowBlock {
        own: gram(&columns, &columns),
        coupling: gram(&columns, &shared),
        columns,
    };
    ArrowMatrix {
        blocks: vec![block(vec![3]), block(vec![4, 0])],
        corner: gram(&shared, &shared),
        shared,
    }
}

/// Integers this small multiply and add without rounding, so the blocks hold `JᵀJ` exactly, any
/// choice of its columns included.
#[test]
fn an_arrow_matrix_is_the_dense_one() {
    let j = arrow_jacobian();
    let arrow = in_blocks(&j);
    let dense = j.transpose() * &j;
    assert_eq!(arrow.to_dense(), dense);
    let v = Mat::from_fn(5, 1, |i, _| [1.0, -2.0, 3.0, 0.5, 2.0][i]);
    let form = (v.transpose() * &dense * &v)[(0, 0)];
    assert_eq!(arrow.quadratic_form(v.as_ref()), form);
    for kept in [vec![0, 1, 2, 4], vec![1, 2], vec![0, 3], vec![4], vec![]] {
        let part = Mat::from_fn(kept.len(), kept.len(), |i, c| dense[(kept[i], kept[c])]);
        let selected = arrow.select(&kept);
        assert_eq!(selected.size(), kept.len());
        assert_eq!(selected.to_dense(), part, "{kept:?}");
    }
}

/// `x = (1, -2, 3, 2, -1)` solves the system whose right-hand side is `(H + λD²) x` in integers.
#[test]
fn the_blocks_solve_their_system() {
    seq();
    let factor = StepFactor::Blocks {
        h: in_blocks(&arrow_jacobian()),
    };
    let x = [1.0, -2.0, 3.0, 2.0, -1.0];
    let diag = [1.0, 2.0, 3.0, 1.0, 2.0];
    let j = arrow_jacobian();
    let h = j.transpose() * &j;
    for lambda in [0.0, 1.0, 64.0] {
        let rhs = Mat::from_fn(5, 1, |i, _| {
            let damping = lambda * diag[i] * diag[i] * x[i];
            (0..5).map(|c| h[(i, c)] * x[c]).sum::<f64>() + damping
        });
        let solved = factor
            .solve_rhs(&diag, lambda, rhs.as_ref())
            .expect("positive definite");
        for (i, &want) in x.iter().enumerate() {
            assert_relative_eq!(solved[(i, 0)], want, max_relative = 1e-13);
        }
        let gradient = Mat::from_fn(5, 1, |i, _| -rhs[(i, 0)]);
        let step = factor
            .solve(gradient.as_ref(), Mat::zeros(7, 1).as_ref(), &diag, lambda)
            .expect("positive definite");
        // −gᵀδ − ½δᵀHδ with (H + λD²)δ = −g is ½δᵀHδ + λ‖Dδ‖².
        let half: f64 = (0..5)
            .map(|i| (0..5).map(|c| 0.5 * x[i] * h[(i, c)] * x[c]).sum::<f64>())
            .sum();
        let damping: f64 = (0..5).map(|i| lambda * (diag[i] * x[i]).powi(2)).sum();
        assert_relative_eq!(
            step.predicted_reduction,
            half + damping,
            max_relative = 1e-13
        );
    }
}

/// A block or a corner without a positive pivot has no step, as for the dense matrix.
#[test]
fn a_singular_block_or_corner_is_refused() {
    let one = |own: f64, corner: f64| ArrowMatrix {
        blocks: vec![ArrowBlock {
            columns: vec![0],
            own: Mat::from_fn(1, 1, |_, _| own),
            coupling: Mat::from_fn(1, 1, |_, _| 1.0),
        }],
        shared: vec![1],
        corner: Mat::from_fn(1, 1, |_, _| corner),
    };
    let rhs = Mat::from_fn(2, 1, |_, _| 1.0);
    let solve = |own, corner| {
        let factor = StepFactor::Blocks {
            h: one(own, corner),
        };
        factor.solve_rhs(&[1.0, 1.0], 0.0, rhs.as_ref()).is_ok()
    };
    assert!(solve(1.0, 2.0));
    assert!(!solve(0.0, 2.0));
    assert!(!solve(1.0, 1.0));
}

/// The driver never asks a problem for its Jacobian when it takes the normal equations.
#[test]
fn normal_blocks_never_form_the_jacobian() {
    struct WithoutRows(RosenbrockProblem);
    impl TrustRegionProblem for WithoutRows {
        fn n_residuals(&self) -> usize {
            self.0.n_residuals()
        }
        fn n_params(&self) -> usize {
            self.0.n_params()
        }
        fn params(&self) -> Vec<f64> {
            self.0.params()
        }
        fn set_params(&mut self, p: &[f64]) {
            self.0.set_params(p);
        }
        fn residuals_into(&mut self, r: MatMut<'_, f64>) -> Result<(), CoreError> {
            self.0.residuals_into(r)
        }
        fn jacobian_into(&mut self, _: MatMut<'_, f64>) -> Result<(), CoreError> {
            unreachable!("the Jacobian was asked for")
        }
        fn normal_equations(&mut self, r: &Mat<f64>) -> Result<NormalEquations, CoreError> {
            self.0.normal_equations(r)
        }
    }
    seq();
    let mut problem = WithoutRows(RosenbrockProblem { x: [-1.2, 1.0] });
    let config = StrategyConfig {
        geodesic: true,
        ..cfg(StepKind::NormalBlocks)
    };
    let report = minimize(&mut problem, &config);
    assert!(report.termination.was_successful(), "{report:?}");
    assert_relative_eq!(problem.0.x[0], 1.0, epsilon = 1e-6);
    assert_relative_eq!(problem.0.x[1], 1.0, epsilon = 1e-6);
}
