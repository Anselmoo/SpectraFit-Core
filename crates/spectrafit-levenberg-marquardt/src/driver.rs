//! The Levenberg–Marquardt outer control loop (LM / TRF / geodesic).
//!
//! One loop drives every LM-family strategy; only the [`StepKind`] and the `λ`
//! update differ. The loop is classic Levenberg–Marquardt with a Nielsen `λ/ν`
//! schedule and a gain-ratio accept/reject test, with stopping criteria matched
//! to `scipy.optimize.least_squares` / `lmfit` defaults (`ftol`, `xtol`,
//! `gtol`); the `gtol` test is the MINPACK `lmder` cosine of
//! `least_squares(method='lm')` (see [`scaled_cosine_optimality`]). When the problem exposes a box ([`TrustRegionProblem::bounds`]) the
//! driver projects every trial point onto it (see "Projection onto the box"
//! below); any further parameterisation (tied parameters, bounds handling of
//! problems without `bounds()`) lives in the problem's
//! [`set_params`](TrustRegionProblem::set_params), and the driver reads back
//! the applied parameters.
//!
//! # Known divergence from scipy: the `ftol` stop
//!
//! The `ftol` test here is `actual ≤ ftol · cost` evaluated on an **accepted**
//! step, and it deliberately omits the `ratio > 0.25` guard that
//! `scipy.optimize._lsq.common.check_termination` applies alongside the same
//! inequality. Consequence: an accepted but low-gain step — `ρ ∈ (1e-4, 0.25]`,
//! i.e. accepted because it did reduce the cost, but by much less than the
//! model predicted — with a tiny reduction stops this driver where scipy would
//! take at least one more step. It is a stop-one-step-early difference, not a
//! wrong answer: the reported point is still an accepted, cost-reducing
//! iterate. Documented rather than changed so the existing accuracy gates keep
//! measuring the solver as shipped.
//!
//! # Active-set projected step at bounds
//!
//! When the problem exposes a box ([`TrustRegionProblem::bounds`]) and a
//! component sits on a bound with its descent direction `−g_i` pointing out of
//! the box, that component is *held*: the damped step is solved on the free
//! subspace only, the trial point is projected (clamped) onto the box, and a
//! step that the projection reduces to zero is a stationary point, not a
//! rejected trial. Held set: D. P. Bertsekas, "Projected Newton methods for
//! optimization problems with simple constraints", SIAM J. Control Optim.
//! 20(2):221–246, 1982, doi:10.1137/0320018. Projected LM step onto the box:
//! C. Kanzow, N. Yamashita, M. Fukushima, "Levenberg–Marquardt methods with
//! strong local convergence properties for solving nonlinear equations with
//! convex constraints", J. Comput. Appl. Math. 172:375–397, 2004 (erratum
//! 2005). With nothing held the iteration runs the unchanged unbounded code
//! path, bit for bit (see `held_components`).
//!
//! # Projection onto the box
//!
//! A trial point `p + δ` that crosses a bound is projected (componentwise
//! clamped) onto the box, not reflected back into it: the projected LM step of
//! C. Kanzow, N. Yamashita, M. Fukushima, J. Comput. Appl. Math. 172:375–397,
//! 2004 (erratum 2005), whose iterate is `P_X(x + d)`. An iterate can then land
//! exactly on a bound, where the active-set entry rule (`AT_BOUND_REL`) holds
//! it; a reflected iterate (`2b − t`) only landed on a bound on a two-sided
//! double bounce and otherwise parked a small distance off a one-sided bound,
//! so the active set never engaged from interior starts. The geodesic
//! probe point is projected the same way. A point inside the box is passed on
//! unchanged. The gain ratio is still judged on the step the problem applied:
//! when the projection or the problem's own `set_params` clipped the proposed
//! step, its model reduction is recomputed for the applied step, since the
//! phantom reduction of the clipped direction would collapse `ρ` and reject
//! good refinements of the free directions until `λ` overflowed.
//!
//! # Fraction to the boundary
//!
//! Before the projection, a step component that would carry its parameter
//! past a finite bound is truncated to a fraction `τ` of the distance to it:
//! `δ_j ← −τ(x_j − lo_j)` for a lower bound, mirrored for an upper one (the
//! componentwise fraction-to-boundary rule of interior-point methods;
//! J. Nocedal, S. J. Wright, *Numerical Optimization*, 2nd ed., Springer 2006,
//! §19.2). A step that ends inside the box is not truncated. The model
//! reduction `pred` of the gain ratio is recomputed for the truncated step.
//! The rule is affine-equivariant per component, so it keeps the driver's
//! invariance under a rescaling or a shift of one parameter, and of the data.
//!
//! Why: with the per-column Moré damping a parameter whose Jacobian column is
//! small next to the others is barely damped. On a weak peak beside a strong
//! one the first step could drive the weak height below 0, the projection put
//! it exactly on 0, and the fit stayed in that false minimum. Truncated, the
//! height stays off the bound and recovers.
//!
//! The cut may only shorten a step the plain projection would accept, never
//! rescue one it rejects. Before a truncated trial is evaluated, the plain
//! projected trial (the step as solved, projected onto the box) is evaluated
//! and judged with the usual gain ratio on the step the problem applied
//! (`plain_trial_verdict`). If that ratio is at most `1e-4` the trial is
//! rejected and `λ` raised, exactly as for the projected step without the
//! rule; only otherwise is the truncated step tried in its place. A truncated
//! trial therefore costs one more residual evaluation, counted against
//! `max_nfev` like any other: neither evaluation starts once the budget is
//! spent. The plain projected point is the trial the driver takes without
//! the rule, so it fails as that trial does: residuals the problem cannot
//! evaluate there end the solve with `NumericalError`, and a non-finite
//! cost there is a rejection. A rejection by the gate tests the
//! rounding-floor stop (`stalled_at_floor`) on the plain trial's own model
//! reduction, the trial the driver judges without the rule. A component
//! already on the bound its step leaves the box through is not cut: its cut
//! would be the zero step, which is the projected step itself, so the trial
//! is the plain one, no gate is spent on it, and the `ftol` and `xtol` stops
//! stay in force. The same holds for a cut step that the landing below puts
//! exactly on the bound: it ends where the projection would. The gate is
//! `LmRun::plain_trial_passes`. Without it the
//! cut accepted steps the projection rejects: on NIST MGH17 from START1 the
//! first step crosses `lam1 ≥ 0` while it sends `lam2` from 2 to 5·10⁴.
//! Projected, `lam1 = 0` makes the cost rise (`ρ = −4.7`); cut, `lam1` stays
//! at 0.65, the cost falls (`ρ ≈ 1`), the step is accepted, and `lam2` sits
//! where its Jacobian column is exactly 0 for the rest of the fit, which ends
//! at 449 times the certified residual sum of squares.
//!
//! An optimum that does lie on the bound is still reached. A step heading for
//! a bound that would end inside the box close to it ends exactly on it
//! (`onto_bound_if_held`), so the active-set step holds the component on the
//! bound itself rather than a rounding distance short of it. Once a component
//! has been truncated on [`StrategyConfig::boundary_release`] consecutive
//! accepted steps, it takes one unrestricted, projected step, which lands it
//! exactly on the bound. An accepted step that truncated a component does not
//! count for the `ftol` and `xtol` stops: it is short because the rule cut it,
//! not because the iteration has converged.
//!
//! # Stop at the rounding floor
//!
//! On a bounded problem, a trial rejected with a predicted reduction below the
//! rounding of the cost, at a point where some parameter sits on a finite
//! bound and whose projected-gradient cosine is within a small multiple of
//! `gtol`, ends the solve as [`Termination::ConvergedAtFloor`] (reported as
//! `converged_at_floor`; the test is the function `stalled_at_floor`): no
//! smaller step can show a decrease, and the point is stationary.
//!
//! Every other search in which no trial is accepted runs until `λ`
//! overflows. Its end is then judged at the accepted point
//! ([`StrategyConfig::judge_stall`]): if the linear
//! model without damping could lower the cost by no more than its rounding
//! (`decrease_is_rounding`) and the cost was finite and not lower at every trial
//! (`gains_nothing`), the run ends as `ConvergedAtFloor`, otherwise as `NoImprovement`. The search itself is
//! not cut short, since a later trial may still be accepted, so this verdict
//! changes no iterate, no end point and no evaluation count.
//!
//! Only finite bounds set a limit: with no box, or a box of infinite bounds,
//! the rule is inert and every iterate is bit-identical to the plain
//! projected step. With a finite bound only a step that would cross it, or
//! end inside the box close to it, changes the iterates. The rule does not help an unbounded weak component, which can
//! still leave its basin. It acts on the plain and on the geodesic step (after
//! the acceleration), and composes with the Coleman–Li fold of `trf`, which
//! scales the damping before the step is solved.
//!
//! # Evaluation budget
//!
//! No residual evaluation starts once [`StrategyConfig::max_nfev`] are spent;
//! the solve then ends in [`Termination::MaxEval`] at the last accepted point.
//! The start is the one exception: it is always evaluated, so `max_nfev = 0`
//! acts as 1. Stops that need no evaluation come first, so a start that is
//! already stationary is still reported as such.
//!
//! A geodesic step costs two evaluations, the probe and the trial. With only
//! one left the probe would spend it and no step could follow, so the
//! acceleration is skipped and the trial is the plain velocity step
//! (`probe_fits_budget`). A trial the boundary rule truncates needs one more
//! for its gate; that is known only after the probe, so with two left the
//! probe and the gate can spend both, and the solve ends on the budget without
//! the truncated trial, as a plain step does with one left. A solve that never
//! has fewer than two evaluations left before a step is not affected by any of
//! this.
//!
//! # Steps
//!
//! A run is an [`LmRun`]: [`init`] evaluates the start, each [`step`] takes one accepted step or
//! ends the run, [`terminate`] says why it ended, and [`postprocess`] makes the [`Report`].
//! [`minimize`] is these four in a loop. [`LmRun::state`] is the run as data, from which
//! [`resume`](crate::resume) goes on.
//!
//! # Global state
//!
//! This driver does not touch faer's global parallelism. Callers are expected
//! to set it (`spectrafit-solver::fit` sets `Par::Seq` for the whole fit); the
//! driver itself does not touch global state.

use faer::{Mat, MatRef};

use crate::error::DampingError;
use crate::linear_model::{columns, LinearModel};
use crate::state::LmState;
use crate::step::{factorize, StepFactor, StepKind, StepOutput};
use spectrafit_trust_region::{
    distance, scaled_cosine_optimality, Progress, Report, StepOutcome, Termination,
    TrustRegionProblem,
};
use spectrafit_types::IterationRecord;

/// Tuning for a single Levenberg–Marquardt solve (covers LM, TRF and geodesic).
#[derive(Debug, Clone, Copy)]
pub struct StrategyConfig {
    /// Linear-algebra path for the step (pick via [`crate::select_regime`]).
    pub kind: StepKind,
    /// Relative cost-decrease tolerance.
    pub ftol: f64,
    /// Relative step-size tolerance.
    pub xtol: f64,
    /// First-order optimality tolerance: stop when the largest scaled cosine
    /// between the residual vector and a Jacobian column,
    /// `max_i |v_i (Jᵀr)_i| / (‖J_i‖₂ ‖r‖₂)`, is at most `gtol` (the MINPACK
    /// test; see [`scaled_cosine_optimality`]). Free of units, so the same
    /// `gtol` means the same thing at any scale of the data.
    pub gtol: f64,
    /// Maximum residual evaluations, the start, the geodesic probes and the
    /// gate of the boundary rule included (module doc, "Evaluation budget").
    pub max_nfev: usize,
    /// Maximum accepted steps ([`Report::n_iter`]). A run that has taken them without
    /// converging ends in [`Termination::MaxEval`], like one out of evaluations.
    pub max_iter: usize,
    /// Initial Marquardt damping `λ`.
    pub initial_lambda: f64,
    /// Enable geodesic acceleration (Transtrum): augment the LM velocity step
    /// with a second-directional-derivative acceleration term. Faster on
    /// sloppy/degenerate surfaces (multi-peak) at ~1 extra residual eval/iter.
    /// The last evaluation of the budget goes to a plain velocity step.
    /// It needs the Jacobian, so [`StepKind::NormalBlocks`] takes the plain step.
    pub geodesic: bool,
    /// Finite-difference step for the geodesic second directional derivative.
    pub geodesic_h: f64,
    /// Acceptance threshold for the acceleration: accept `δ + ½a` only when
    /// `‖Da‖ / ‖Dδ‖ ≤ α` (mild curvature).
    pub geodesic_alpha: f64,
    /// Enable Coleman–Li bound-distance scaling (`solver="trf"`): fold the
    /// problem's [`trust_scaling`](TrustRegionProblem::trust_scaling) into the
    /// per-iteration damping so steps shrink as parameters approach a bound for
    /// which the problem reports `v_i < 1` (in `spectrafit-solver`, parameters
    /// with two finite bounds). Trial points are projected onto the box either way.
    pub bound_scaling: bool,
    /// How the damping term `λ‖Dδ‖²` is scaled per parameter: the per-column
    /// Moré scaling (the default) or an isotropic scalar. See [`Damping`].
    pub damping: Damping,
    /// The fraction `τ` of the fraction-to-boundary rule (module doc,
    /// "Fraction to the boundary"): a step may cover at most `τ` of a component's
    /// distance to a finite bound it moves toward. An internal constant
    /// (default [`BOUNDARY_FRACTION`]), not a user option; a value outside
    /// `(0, 1)` switches the rule off and leaves the plain projected step.
    pub boundary_fraction: f64,
    /// The release count `K` of the fraction-to-boundary rule: after `K`
    /// consecutive accepted steps that truncated a component, that component
    /// takes one unrestricted (projected) step. An internal constant (default
    /// [`BOUNDARY_RELEASE`]), not a user option.
    pub boundary_release: usize,
    /// Whether a run whose last search found no lower cost ends as
    /// [`Termination::ConvergedAtFloor`] where the cost can only fall by its
    /// rounding (module doc, "Stop at the rounding floor"). Off, every such run
    /// ends as [`Termination::NoImprovement`]. Changes the stop reason only.
    pub judge_stall: bool,
}

/// Default fraction `τ` of [`StrategyConfig::boundary_fraction`]. Measured on
/// a weak shoulder beside a strong peak: every `τ` in `[0.2, 0.45]` kept all
/// fits in the basin.
pub const BOUNDARY_FRACTION: f64 = 0.35;

/// Default release count `K` of [`StrategyConfig::boundary_release`]. Every
/// `K` from 3 to 8 kept the same weak-shoulder fits in the basin.
pub const BOUNDARY_RELEASE: usize = 5;

/// The damping matrix `D` of the step `(JᵀJ + λDᵀD)δ = −Jᵀr`.
///
/// Every variant is monotone over the outer iterations (it never shrinks, as
/// in MINPACK), seeded from the first Jacobian, and counts an all-zero column
/// as norm 1. Let `‖J_j‖` be the column norms at iteration `k` and
/// `rms_k = √(Σ_j ‖J_j‖² / p)` their root mean square.
///
/// * [`More`](Damping::More): `D_j = max_k ‖J_j‖`, per column (Moré 1978,
///   MINPACK `lmder` with `mode = 1`). Invariant under a rescaling of any one
///   parameter, but a parameter whose column is small next to the others is
///   barely damped: on a weak peak next to a strong one the first step can
///   throw the weak peak out of its basin (its height lands below 0 and is
///   clamped to exactly 0, a trap the fit does not leave).
/// * [`IsotropicRms`](Damping::IsotropicRms): `D_j = max_k rms_k` for every
///   `j`, one scalar. Damps every direction alike, so the weak component keeps
///   its basin; not invariant under a rescaling of one parameter or of the
///   data (a parameter whose column is many decades smaller than the others
///   is over-damped, and the `xtol` stop can fire after one step).
/// * [`Hybrid`](Damping::Hybrid): `D_j = max(max_k ‖J_j‖, c · max_k rms_k)`,
///   the Moré scaling with an isotropic floor of fraction `c`. `c = 0` is
///   Moré; `c = 1` damps every column at least as much as `IsotropicRms`.
///   `c` is an [`RmsFraction`], so `0 ≤ c ≤ 1` by construction.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Damping {
    /// Per-column Moré scaling `D_j = max_k ‖J_j‖`.
    #[default]
    More,
    /// One scalar for every column, `D = max_k rms_k`.
    IsotropicRms,
    /// Per-column Moré scaling floored at `rms_fraction · max_k rms_k`.
    Hybrid {
        /// The fraction `c` of the isotropic scalar used as the floor.
        rms_fraction: RmsFraction,
    },
}

/// The floor fraction `c` of [`Damping::Hybrid`]: `0 ≤ c ≤ 1`.
///
/// The field is private, so the only way to build one is [`RmsFraction::new`],
/// which rejects every value outside `[0, 1]`:
///
/// * a negative `c` (including `−∞`) gives a negative floor, which the
///   `max` with the Moré scaling ignores, so the variant would silently act
///   as [`Damping::More`];
/// * `NaN` is dropped by `f64::max` the same way, again silently Moré;
/// * `c > 1` only multiplies the damping beyond the isotropic scalar. Where
///   the floor exceeds every Moré entry that is the same as starting with
///   `λ` larger by `c²`, which `StrategyConfig::initial_lambda` already
///   expresses, and on Rosenbrock from `(−1.2, 1)` it stops early with a
///   success-looking status: for `c = 10⁶` and `10⁸` the first step
///   is shorter than `10⁻⁹`, the `ftol` stop fires, and the fit reports
///   `Ftol` beside the start. From `c = 10¹²` up the fit ends in
///   `NoImprovement` without an accepted step.
///
/// With `c ≤ 1` the floor never exceeds the largest Moré entry (the root mean
/// square of the column norms is at most their maximum, up to rounding), so no
/// `c` reaches a `D` or `λD²` that the Moré scaling of the same Jacobian
/// would not reach. `−0.0` compares equal to `0.0`, is accepted and acts as
/// Moré, as `0.0` does.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RmsFraction(f64);

impl RmsFraction {
    /// The floor fraction `c`.
    ///
    /// # Errors
    ///
    /// [`DampingError::InvalidRmsFraction`] when `c` is `NaN` or outside
    /// `[0, 1]`.
    pub fn new(c: f64) -> Result<Self, DampingError> {
        if (0.0..=1.0).contains(&c) {
            Ok(Self(c))
        } else {
            Err(DampingError::InvalidRmsFraction(c))
        }
    }

    /// The value of `c`, in `[0, 1]`.
    #[must_use]
    pub fn get(self) -> f64 {
        self.0
    }
}

impl Default for StrategyConfig {
    fn default() -> Self {
        Self {
            kind: StepKind::NormalEqLlt,
            ftol: 1e-8,
            xtol: 1e-8,
            gtol: 1e-8,
            max_nfev: 10_000,
            max_iter: usize::MAX,
            initial_lambda: 1e-3,
            geodesic: false,
            geodesic_h: 0.1,
            geodesic_alpha: 0.75,
            bound_scaling: false,
            damping: Damping::More,
            boundary_fraction: BOUNDARY_FRACTION,
            boundary_release: BOUNDARY_RELEASE,
            judge_stall: true,
        }
    }
}

#[inline]
fn col_dot(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> f64 {
    let n = a.nrows();
    let mut s = 0.0;
    for i in 0..n {
        s += a[(i, 0)] * b[(i, 0)];
    }
    s
}

/// `‖Dv‖` where `D = diag(diag)`.
#[inline]
fn scaled_norm(v: &Mat<f64>, diag: &[f64]) -> f64 {
    let mut s = 0.0;
    for (i, &d) in diag.iter().enumerate() {
        let x = d * v[(i, 0)];
        s += x * x;
    }
    s.sqrt()
}

/// Whether the geodesic probe may be spent: `max_nfev` must leave one
/// evaluation for the probe and one for the trial after it.
fn probe_fits_budget(n_residual_evals: usize, max_nfev: usize) -> bool {
    max_nfev.saturating_sub(n_residual_evals) >= 2
}

/// Geodesic acceleration (Transtrum/Sethna): given the LM velocity `δ`, compute
/// the acceleration `a` from the second directional derivative of the residual
/// along `δ` and return the augmented step `δ + ½a` (or `δ` if the curvature is
/// too large), plus its predicted reduction `−gᵀs − ½‖Js‖²`.
///
/// Probes the residual at `p + h·δ` (one extra eval), then restores the problem
/// to `p_cur`. Falls back to the plain velocity on any numerical failure. The
/// caller has checked that the budget covers the probe ([`probe_fits_budget`]).
// Allowed: this is the per-outer-iteration hot path — the mutable problem,
// its cached factorization/Jacobian/residual/gradient, the current point and
// LM velocity, the damping/probe-step/mixing scalars (diag/lambda/h/alpha),
// and the shared eval counter are each consumed directly below; wrapping
// them in a struct here would just rename this same parameter list without
// reducing the coupling.
#[allow(clippy::too_many_arguments)]
fn geodesic_augment<P: TrustRegionProblem>(
    problem: &mut P,
    factor: &StepFactor,
    j: MatRef<'_, f64>,
    r: MatRef<'_, f64>,
    g: MatRef<'_, f64>,
    p_cur: &[f64],
    bounds: Option<&[(f64, f64)]>,
    velocity: Mat<f64>,
    diag: &[f64],
    lambda: f64,
    h: f64,
    alpha: f64,
    n_residual_evals: &mut usize,
) -> (Mat<f64>, f64) {
    let p = velocity.nrows();
    let m = j.nrows();

    let pred_of = |step: &Mat<f64>| {
        let js = j * step.as_ref();
        -col_dot(g, step.as_ref()) - 0.5 * js.as_ref().squared_norm_l2()
    };

    let jv = j * velocity.as_ref(); // m×1

    // Probe r(p + h·δ), projected onto the box like every trial point (module
    // doc, "Projection onto the box"); restore to p_cur afterwards.
    let p_probe: Vec<f64> = (0..p).map(|i| p_cur[i] + h * velocity[(i, 0)]).collect();
    let p_probe_proj = project_point(&p_probe, bounds);
    problem.set_params(p_probe_proj.as_deref().unwrap_or(&p_probe));
    let mut r_plus = Mat::<f64>::zeros(m, 1);
    let probe_ok = problem.probe_residuals_into(r_plus.as_mut()).is_ok();
    problem.set_params(p_cur);
    // The probe is a real residual evaluation whether it succeeded or not — count
    // it before any early return so the work budget is accounted accurately.
    *n_residual_evals += 1;
    if !probe_ok {
        let pr = pred_of(&velocity);
        return (velocity, pr);
    }

    // Second directional derivative: r_vv ≈ (2/h)·[ (r(p+hδ) − r)/h − Jδ ].
    let rvv = Mat::from_fn(m, 1, |i, _| {
        (2.0 / h) * (((r_plus[(i, 0)] - r[(i, 0)]) / h) - jv[(i, 0)])
    });
    let jt_rvv = j.transpose() * rvv.as_ref(); // p×1
    let rhs2 = Mat::from_fn(p, 1, |i, _| -jt_rvv[(i, 0)]);

    let accel = match factor.solve_rhs(diag, lambda, rhs2.as_ref()) {
        Ok(a) => a,
        Err(_) => {
            let pr = pred_of(&velocity);
            return (velocity, pr);
        }
    };

    // Accept the acceleration only under mild curvature: ‖Da‖/‖Dδ‖ ≤ α.
    let dv = scaled_norm(&velocity, diag);
    let da = scaled_norm(&accel, diag);
    let step = if dv > 0.0 && da / dv <= alpha {
        Mat::from_fn(p, 1, |i, _| velocity[(i, 0)] + 0.5 * accel[(i, 0)])
    } else {
        velocity
    };
    let pr = pred_of(&step);
    (step, pr)
}

/// A column norm as a divisor: 1 for an all-zero column.
fn or_one(norm: f64) -> f64 {
    if norm > 0.0 {
        norm
    } else {
        1.0
    }
}

/// The root mean square of the column `norms` (all-zero columns as 1),
/// computed relative to the largest norm so that it stays finite whenever the
/// norms are, even where their squares overflow (a norm above about `1e154`).
///
/// Used only when the plain sum of squares has overflowed, so ordinary
/// Jacobians keep the plain formula bit for bit.
fn scaled_rms(norms: &[f64]) -> f64 {
    let max = norms.iter().map(|&n| or_one(n)).fold(0.0, f64::max);
    let sum: f64 = norms.iter().map(|&n| (or_one(n) / max).powi(2)).sum();
    max * (sum / norms.len() as f64).sqrt()
}

/// The monotone column statistics behind every [`Damping`] variant: the
/// running maximum of each column norm (Moré) and of their root mean square.
///
/// Both are seeded (not maxed) from the first Jacobian and never shrink, so the
/// trust region stays measured in the same units however many outer iterations
/// have run. An all-zero column counts as norm 1, in the per-column maxima and
/// in the root mean square alike.
struct DampingScale {
    /// `max_k ‖J_:,j‖` per column.
    more: Vec<f64>,
    /// `max_k rms_k`, the root mean square of the column norms.
    rms: f64,
    /// Whether a Jacobian has been seen.
    initialized: bool,
}

impl DampingScale {
    /// Statistics for `p` columns, before the first Jacobian.
    fn new(p: usize) -> Self {
        Self {
            more: vec![1.0; p],
            rms: 1.0,
            initialized: false,
        }
    }

    /// Fold the column norms of a Jacobian into the running maxima.
    fn update(&mut self, norms: &[f64]) {
        let mut sum_sq = 0.0;
        for (d, &norm) in self.more.iter_mut().zip(norms) {
            let cn = or_one(norm);
            sum_sq += cn * cn;
            *d = if self.initialized { (*d).max(cn) } else { cn };
        }
        let rms = if self.more.is_empty() {
            1.0
        } else if sum_sq.is_finite() {
            (sum_sq / self.more.len() as f64).sqrt()
        } else {
            scaled_rms(norms)
        };
        self.rms = if self.initialized {
            self.rms.max(rms)
        } else {
            rms
        };
        self.initialized = true;
    }

    /// Write the diagonal of `D` for `damping` into `diag`.
    fn write_diag(&self, damping: Damping, diag: &mut [f64]) {
        match damping {
            Damping::More => diag.copy_from_slice(&self.more),
            Damping::IsotropicRms => diag.fill(self.rms),
            Damping::Hybrid { rms_fraction } => {
                let floor = rms_fraction.get() * self.rms;
                for (d, &m) in diag.iter_mut().zip(&self.more) {
                    *d = m.max(floor);
                }
            }
        }
    }
}

/// Gradient `g = Jᵀr`, its raw infinity norm, and the first-order optimality
/// measure used for the `gtol` stop.
///
/// The measure is the MINPACK cosine `max_i |v_i g_i| / (‖J_i‖₂ ‖r‖₂)` of
/// [`scaled_cosine_optimality`], over the true column norms of the current
/// `J` (not the monotone Moré `diag`). It is free of the data's units: the
/// absolute `‖v∘g‖_∞` it replaces scaled as the square of the data, so data in
/// small units stopped at the start point and data in large units never
/// stopped on `gtol`. A non-finite gradient gives `+∞`, so a NaN gradient never
/// passes the test.
///
/// For a bounded problem `v` is the Coleman–Li factor of `trust_scaling`:
/// the raw gradient component pointing into the wall can stay large at a
/// legitimate constrained optimum, so without `v` the test never fires and
/// the loop stalls to a `NoImprovement` "failure" (repro: TI-003, `fraction`
/// pinned at 1.0); `v_i → 0` as parameter `i` approaches the bound its descent
/// direction points into. Unbounded problems (`trust_scaling` = `None`) use
/// `v_i = 1`. The raw `gnorm` (not `opt_norm`) is what callers should record
/// for observability.
///
/// The cosine is taken over the projected gradient ([`projected_gradient`]):
/// a component held at a bound with its descent direction pointing out of the
/// box is an active constraint and drops out, as in the KKT stationarity
/// condition, while a component on a bound whose gradient points into the box
/// still counts. On a one-sided bound `v_i = 1`, so without the projection the
/// held component's outward gradient kept the cosine near 1 at a constrained
/// optimum, and once the step that reached it was too large for `ftol` every
/// later trial was rejected until `NoImprovement`.
///
/// NOTE: `trust_scaling` returns `v` normalized by box width (`v_i =
/// dist_i/range_i`, in `spectrafit-solver::lm_problem`), NOT scipy TRF's
/// unnormalized distance. So this gate is laxer than scipy's by ~1/range for
/// a wide-box parameter sitting mid-box facing a wall; the accuracy gate
/// (max |Δr²| vs the oracle) bounds the practical impact. Making the
/// optimality gate use the unnormalized distance is a known follow-up, not
/// yet done.
///
/// Returns `(g, gnorm, opt_norm, trust_v)` — `trust_v` is handed back (rather
/// than recomputed) so the caller can reuse it for the Coleman–Li step-diag
/// fold in [`compute_step_diag`] without a second `trust_scaling` call.
fn compute_gradient_and_optimality<P: TrustRegionProblem>(
    problem: &P,
    model: &LinearModel,
    column_norms: &[f64],
    r: MatRef<'_, f64>,
    bounds: Option<&[(f64, f64)]>,
) -> (Mat<f64>, f64, f64, Option<Vec<f64>>) {
    let g = model.gradient(r);
    let gnorm = g.as_ref().norm_max();
    let p = g.nrows();
    let g_vec: Vec<f64> = (0..p).map(|i| g[(i, 0)]).collect();
    let trust_v = problem.trust_scaling(&g_vec);
    let projected = bounds.and_then(|bx| projected_gradient(&g_vec, &problem.params(), bx));
    let opt_norm = scaled_cosine_optimality(
        projected.as_deref().unwrap_or(&g_vec),
        trust_v.as_deref(),
        column_norms,
        r.norm_l2(),
    );
    (g, gnorm, opt_norm, trust_v)
}

/// The gradient `g` at `x` with every component held at a bound set to 0
/// (the projected gradient of the box-constrained problem), or `None` when no
/// component is held, so the caller keeps `g` itself, bit for bit.
///
/// Held means what it means for the active-set step ([`held_components`]):
/// at the lower bound with `g_i > 0`, or at the upper bound with `g_i < 0`
/// (within [`AT_BOUND_REL`]).
fn projected_gradient(g: &[f64], x: &[f64], bounds: &[(f64, f64)]) -> Option<Vec<f64>> {
    let held = |i: usize| {
        let (lo, hi) = bounds[i];
        (g[i] > 0.0 && at_bound(x[i], lo)) || (g[i] < 0.0 && at_bound(x[i], hi))
    };
    (0..g.len()).any(held).then(|| {
        (0..g.len())
            .map(|i| if held(i) { 0.0 } else { g[i] })
            .collect()
    })
}

/// Per-iteration step scaling: the monotone damping `diag` (see [`Damping`]), optionally folded
/// with Coleman–Li bound-distance scaling (`solver="trf"`) `D_i ← D_i / √v_i`
/// so steps shrink near the bound a parameter moves toward when `v_i < 1`.
/// `diag` itself is never modified — this returns a derived copy for the
/// current factorization only.
fn compute_step_diag(diag: &[f64], bound_scaling: bool, trust_v: Option<Vec<f64>>) -> Vec<f64> {
    if bound_scaling {
        match trust_v {
            Some(v) => diag
                .iter()
                .zip(v.iter())
                .map(|(&d, &vi)| d / vi.clamp(1e-12, 1.0).sqrt())
                .collect(),
            None => diag.to_vec(),
        }
    } else {
        diag.to_vec()
    }
}

/// Relative tolerance that defines "at a bound" for the active-set step:
/// component `i` is at bound `b` when `|x_i − b| ≤ AT_BOUND_REL · max(|b|, 1)`.
/// The same 1e-12-relative convention as the stationarity check of a finished fit; the
/// codebase had no bound tolerance to reuse. Measured in the driver's working
/// units (after `Parameter.scale`), i.e. on [`TrustRegionProblem::params`] and
/// [`TrustRegionProblem::bounds`].
pub const AT_BOUND_REL: f64 = 1e-12;

/// Whether `x` is at the finite bound `b` within [`AT_BOUND_REL`].
#[inline]
pub fn at_bound(x: f64, b: f64) -> bool {
    b.is_finite() && (x - b).abs() <= AT_BOUND_REL * b.abs().max(1.0)
}

/// Projection of `t` onto `[lo, hi]` (one component of `P_X`, Kanzow,
/// Yamashita, Fukushima 2004). A value inside the box is returned unchanged,
/// bit for bit; a NaN passes through (it is not mapped onto a bound).
#[inline]
fn project_onto_box(t: f64, lo: f64, hi: f64) -> f64 {
    if t < lo {
        lo
    } else if t > hi {
        hi
    } else {
        t
    }
}

/// `p` projected componentwise onto `bounds`, or `None` when there is no box.
fn project_point(p: &[f64], bounds: Option<&[(f64, f64)]>) -> Option<Vec<f64>> {
    bounds.map(|bx| {
        p.iter()
            .zip(bx)
            .map(|(&t, &(lo, hi))| project_onto_box(t, lo, hi))
            .collect()
    })
}

/// The step component `d` at `x` truncated by the fraction-to-boundary rule
/// (module doc, "Fraction to the boundary"), or `None` when it is not.
///
/// A move toward the finite lower bound `lo` longer than `tau · (x − lo)` is
/// cut to exactly that length, mirrored for the upper bound `hi`. An infinite
/// bound, or one that `x` already violates, sets no limit, and a NaN `d`
/// passes through (no comparison with it holds).
#[inline]
fn fraction_to_boundary(x: f64, d: f64, lo: f64, hi: f64, tau: f64) -> Option<f64> {
    if lo.is_finite() && x >= lo {
        let limit = -tau * (x - lo);
        if d < limit {
            return Some(limit);
        }
    }
    if hi.is_finite() && x <= hi {
        let limit = tau * (hi - x);
        if d > limit {
            return Some(limit);
        }
    }
    None
}

/// The finite bound a step `d` moves toward: `−1` the lower bound `lo`, `+1`
/// the upper bound `hi`, `0` neither (no move, a NaN step, or an infinite
/// bound on that side).
#[inline]
fn heading(d: f64, lo: f64, hi: f64) -> i8 {
    if d < 0.0 && lo.is_finite() {
        -1
    } else if d > 0.0 && hi.is_finite() {
        1
    } else {
        0
    }
}

/// Whether the step component `d` at `x` would end past the finite bound
/// it moves toward (`|d|` larger than the distance to it). A step that moves
/// toward no finite bound, and a NaN step, cross nothing.
#[inline]
fn crosses_bound(x: f64, d: f64, lo: f64, hi: f64) -> bool {
    match heading(d, lo, hi) {
        -1 => d.abs() > x - lo,
        1 => d.abs() > hi - x,
        _ => false,
    }
}

/// The step `d` at `x`, lengthened to end exactly on the finite bound `b` it
/// moves toward when it would end inside the box but close to `b`; any other
/// step unchanged.
///
/// Close means within `AT_BOUND_REL · far` of `b`, where `far` is the
/// farthest the component has been from `b` in this solve (the component's
/// own length scale, so a bound at 0 behaves like any other and the rule is
/// invariant under a rescaling of the parameter), or within the active-set
/// entry tolerance [`at_bound`] itself. The second clause matters only when
/// the component lives below `AT_BOUND_REL` in absolute terms near a bound at
/// 0: the active-set step would hold such a point where it stands, short of
/// the bound, so it is put on the bound instead. Without the landing the
/// component stayed frozen up to `AT_BOUND_REL` short of an optimum on the
/// bound, and the cost stalled above the optimum's.
///
/// When `x` lies within a factor 2 of `b` (or `b` is 0) the returned step
/// `b − x` is exact and `x + (b − x) = b`; from farther away it can miss `b`
/// by rounding.
#[inline]
fn onto_bound_if_held(x: f64, d: f64, lo: f64, hi: f64, far: (f64, f64)) -> f64 {
    let t = x + d;
    let (b, inside, scale) = match heading(d, lo, hi) {
        -1 => (lo, t > lo, far.0),
        1 => (hi, t < hi, far.1),
        _ => return d,
    };
    let near = (t - b).abs() <= AT_BOUND_REL * scale || at_bound(t, b);
    if inside && near {
        b - x
    } else {
        d
    }
}

/// The state of the fraction-to-boundary rule over a solve (module doc,
/// "Fraction to the boundary"): the box, `τ`, the release count `K`, and per
/// component the number of consecutive accepted steps that truncated it and
/// the farthest it has been from each bound.
///
/// The streak of a component grows by one on every accepted step that
/// truncated it and resets to 0 on every accepted step that did not, the
/// release step included. A rejected trial leaves the streaks alone, so a
/// component due for release stays released until a step is accepted. The
/// farthest distances only grow; they are taken at every point a trial step
/// starts from, which is the start and every accepted point.
struct BoundaryGuard {
    /// The box, one entry per parameter.
    bounds: Vec<(f64, f64)>,
    /// The fraction `τ ∈ (0, 1)` of the distance a step may cover.
    tau: f64,
    /// Streak length `K` at which a component takes one unrestricted step.
    release: usize,
    /// Consecutive accepted steps that truncated each component.
    streak: Vec<usize>,
    /// Which components the current trial step truncated.
    truncated: Vec<bool>,
    /// The farthest each component has been from its lower and its upper
    /// bound (unused, and infinite, for an infinite bound).
    far: Vec<(f64, f64)>,
}

impl BoundaryGuard {
    /// The rule for `cfg` on `bounds`, or `None` when it is off: `τ` outside
    /// `(0, 1)`, no box, or no finite bound in it.
    fn new(cfg: &StrategyConfig, bounds: Option<&[(f64, f64)]>) -> Option<Self> {
        let tau = cfg.boundary_fraction;
        let bx = bounds?;
        let any_finite = bx.iter().any(|&(lo, hi)| lo.is_finite() || hi.is_finite());
        (tau > 0.0 && tau < 1.0 && any_finite).then(|| Self {
            bounds: bx.to_vec(),
            tau,
            release: cfg.boundary_release,
            streak: vec![0; bx.len()],
            truncated: vec![false; bx.len()],
            far: vec![(0.0, 0.0); bx.len()],
        })
    }

    /// Start a new trial step: no component truncated yet.
    fn begin_trial(&mut self) {
        self.truncated.fill(false);
    }

    /// Component `i` of a trial step `d` at `x`, limited by the rule;
    /// records whether it was truncated.
    ///
    /// A step that crosses the bound it moves toward ([`crosses_bound`]) is
    /// truncated at `τ`, unless the component is due for release. A component
    /// already on that bound has no room to cut: its truncated step would be
    /// zero, which is the projected step itself, so it is left to the
    /// projection and not counted as truncated. Any step toward a bound,
    /// truncated or not, is then put exactly on the bound if it would end
    /// inside the box close to it ([`onto_bound_if_held`]); a truncated step
    /// that ends on the bound that way ends where the projection would have
    /// put it, so it is not counted as truncated either.
    fn limit(&mut self, i: usize, x: f64, d: f64) -> f64 {
        let (lo, hi) = self.bounds[i];
        let far = &mut self.far[i];
        far.0 = far.0.max(x - lo);
        far.1 = far.1.max(hi - x);
        let far = *far;
        let cut = if self.streak[i] >= self.release || !crosses_bound(x, d, lo, hi) {
            None
        } else {
            fraction_to_boundary(x, d, lo, hi, self.tau).filter(|&c| c != 0.0)
        };
        let step = onto_bound_if_held(x, cut.unwrap_or(d), lo, hi, far);
        let on_bound = |t: f64| t == lo || t == hi;
        self.truncated[i] = cut.is_some() && !on_bound(x + step);
        step
    }

    /// The whole trial step `delta` at `x`, limited componentwise
    /// ([`Self::limit`]); `None` when no component changed (the step is then
    /// used as it is, bit for bit).
    fn limit_step(&mut self, x: &[f64], delta: &Mat<f64>) -> Option<Mat<f64>> {
        self.begin_trial();
        let limited = Mat::from_fn(x.len(), 1, |i, _| self.limit(i, x[i], delta[(i, 0)]));
        (0..x.len())
            .any(|i| limited[(i, 0)].to_bits() != delta[(i, 0)].to_bits())
            .then_some(limited)
    }

    /// Whether the current trial step truncated any component.
    fn any_truncated(&self) -> bool {
        self.truncated.contains(&true)
    }

    /// Whether the current trial step truncated component `i`.
    fn was_truncated(&self, i: usize) -> bool {
        self.truncated[i]
    }

    /// Fold an accepted trial into the streaks.
    fn accept(&mut self) {
        for (s, &t) in self.streak.iter_mut().zip(&self.truncated) {
            *s = if t { s.saturating_add(1) } else { 0 };
        }
    }
}

/// The model reduction `−gᵀs − ½‖Js‖²` of the step `s`.
fn model_reduction(model: &LinearModel, g: MatRef<'_, f64>, s: &Mat<f64>) -> f64 {
    -col_dot(g, s.as_ref()) - 0.5 * model.squared_change(s.as_ref())
}

/// The cost at `p_plain` and the point the problem applied for it, or
/// `None` when the problem cannot evaluate its residuals there: the
/// evaluation of the plain projected trial for the gate of the
/// fraction-to-boundary rule ([`plain_trial_verdict`]).
///
/// The plain projected point is the trial the driver takes without the rule,
/// so its evaluation is counted, and fails, exactly as that trial's would:
/// a successful evaluation counts in `n_residual_evals`, a failed one does
/// not (the caller then ends the solve with `NumericalError`, as the trial
/// itself would). Residuals that evaluate to a non-finite cost are returned
/// as they are and rejected by the gain ratio, again as without the rule.
/// The residuals are left in `r_trial`, which the caller overwrites with
/// the next trial. On return the problem holds `p_cur` again.
fn evaluate_plain_trial<P: TrustRegionProblem>(
    problem: &mut P,
    p_cur: &[f64],
    p_plain: &[f64],
    r_trial: &mut Mat<f64>,
    n_residual_evals: &mut usize,
) -> Option<(f64, Vec<f64>)> {
    problem.set_params(p_plain);
    if problem.residuals_into(r_trial.as_mut()).is_err() {
        problem.set_params(p_cur);
        return None;
    }
    *n_residual_evals += 1;
    let p_applied = problem.params();
    problem.set_params(p_cur);
    Some((0.5 * r_trial.as_ref().squared_norm_l2(), p_applied))
}

/// Whether the plain projected trial would be accepted, and the model
/// reduction it was judged against: the gate of the fraction-to-boundary
/// rule (module doc, "Fraction to the boundary").
///
/// `plain` is [`evaluate_plain_trial`]'s result: the trial's cost and the
/// point the problem applied. The gain ratio is judged on the applied step
/// from `p_cur` (cost `cost`, linear `model`, gradient `g`), as the driver
/// judges any trial: accepted when `ρ > 1e-4`. A non-finite cost, or an
/// applied step whose model reduction is not positive and finite, rejects.
/// The model reduction is returned for the rounding-floor stop of a
/// rejected trial ([`stalled_at_floor`]).
fn plain_trial_verdict(
    model: &LinearModel,
    g: MatRef<'_, f64>,
    cost: f64,
    p_cur: &[f64],
    plain: (f64, Vec<f64>),
) -> (bool, f64) {
    let (cost_plain, p_applied) = plain;
    let delta_a = Mat::from_fn(p_cur.len(), 1, |i, _| p_applied[i] - p_cur[i]);
    let pred = model_reduction(model, g, &delta_a);
    let accepted = pred.is_finite() && pred > 0.0 && (cost - cost_plain) / pred > 1e-4;
    (accepted, pred)
}

/// How far above `gtol` the projected-gradient cosine may lie for a trial
/// rejected at the rounding floor to end the solve as converged
/// ([`stalled_at_floor`]).
///
/// Measured over the LM, solver and trust-region test suites, the 28
/// recorded and 240 fresh weak-shoulder replicates (the 200 of
/// `weak_shoulder_fresh.json` and 40 more from the same seed,
/// `k = 200..239`) under `lm`,
/// `trf`, `auto` and `geodesic`, and the result pins: the stop fired only on the bounded
/// Gaussian of `clamp_lands_interior_start…`, at a cosine of 1.13 · `gtol`
/// (all three strategies). The largest cosine at any other floor-level stall
/// with a parameter on a bound was 149 · `gtol`, and a wrong Jacobian stalls
/// at 0.81 against a `gtol` of 1e-8 (8e7 · `gtol`). 10 leaves a margin of about 9 above the one and 15 below the
/// other. The gate is capped at [`FLOOR_STALL_CAP`].
pub(crate) const FLOOR_STALL_GTOL: f64 = 10.0;

/// The largest cosine the floor stop accepts, unless the user's own `gtol`
/// is larger: the gate is `max(gtol, min(FLOOR_STALL_GTOL · gtol,
/// FLOOR_STALL_CAP))` ([`floor_gate`]). With a loose user tolerance (a `gtol`
/// of 0.1, say) ten times `gtol` would accept a cosine of 1, so a stall at a
/// wrong model (cosine 0.81 for a sign-flipped Jacobian entry) would count as
/// converged; capped, the stop never accepts more than the ordinary `gtol`
/// test already would at such a tolerance.
pub(crate) const FLOOR_STALL_CAP: f64 = 1e-2;

/// The cosine below which the floor stop may fire for the user's `gtol`:
/// `max(gtol, min(FLOOR_STALL_GTOL · gtol, FLOOR_STALL_CAP))`.
#[inline]
fn floor_gate(gtol: f64) -> f64 {
    gtol.max((FLOOR_STALL_GTOL * gtol).min(FLOOR_STALL_CAP))
}

/// How many units of rounding (`ε · cost`) a trial's predicted reduction may
/// reach and still count as below the rounding floor ([`stalled_at_floor`]),
/// and the undamped decrease at the end of a failed search
/// ([`decrease_is_rounding`]).
const FLOOR_STALL_EPS: f64 = 16.0;

/// Whether the cost `½‖r‖²` can fall by no more than its rounding from here:
/// the undamped Gauss-Newton decrease `½‖P r‖²`, with `P` the projection onto
/// the range of `j`, is at most `FLOOR_STALL_EPS · ε · cost`.
///
/// `j` holds the columns of the free components only, so a direction the box
/// blocks does not count. The projection comes from the SVD of `j` with its
/// columns scaled to norm 1, not from `JᵀJ`, which would lose a descent
/// direction between two almost parallel columns. No singular value is cut
/// off: a direction the data do not determine counts with whatever residual
/// lies along it. The test can therefore only err towards `false`, as it does
/// for dependent columns and at an exact fit, where the residuals are
/// rounding themselves. A NaN, a column norm that overflows (its direction
/// would be divided to 0) or an SVD that fails is `false` too. Norms are
/// compared, not their squares, which can underflow on both sides.
///
/// An orthogonal factorisation of `[j r]` gives the same answer as `j` and `r` themselves
/// ([`TrustRegionProblem::compressed_rows`]).
///
/// All this is as good as `j`: with a finite-difference Jacobian the true decrease can
/// be larger than the limit.
fn decrease_is_rounding(j: MatRef<'_, f64>, r: MatRef<'_, f64>) -> bool {
    let norms: Vec<f64> = j.col_iter().map(|c| or_one(c.norm_l2())).collect();
    if norms.contains(&f64::INFINITY) {
        return false;
    }
    match factorize(StepKind::SvdSecular, j, &norms) {
        Ok(StepFactor::Svd { u, .. }) => {
            let along = u.transpose() * r;
            along.norm_l2() <= (FLOOR_STALL_EPS * f64::EPSILON).sqrt() * r.norm_l2()
        }
        _ => false,
    }
}

/// Whether a trial leaves it open that `cost` is a minimum: its own cost is
/// finite and not lower. A search with any other trial is not judged converged.
fn gains_nothing(cost: f64, cost_trial: f64) -> bool {
    (cost..f64::INFINITY).contains(&cost_trial)
}

/// Whether a rejected trial ends the solve as converged at the rounding floor
/// ([`Termination::ConvergedAtFloor`]): some parameter sits on a finite bound,
/// the point is stationary, and no step is left that the cost could resolve.
///
/// All three must hold. `on_bound` scopes the stop, which ends the search after
/// one rejected trial, to bounded fits with an active bound; without one the
/// search goes on, iterate for iterate, and is judged at its end
/// ([`decrease_is_rounding`]). The model reduction `pred` of the rejected trial is
/// finite and in `[0, FLOOR_STALL_EPS · ε · cost]`, so neither this trial nor any smaller one
/// can show a decrease above the rounding of the cost. A negative or NaN
/// `pred` (an applied step the model itself calls uphill, e.g. one the
/// problem's `set_params` moved) says nothing about the floor: that trial
/// keeps the `λ` bump. A step that merely rounded away against the parameters
/// after `λ` grew is not tested at all: it proves nothing about why the
/// earlier trials were rejected. And the
/// projected-gradient cosine `opt_norm` (the `gtol` measure) is at most
/// [`floor_gate`]`(gtol)`, ten times `gtol` but never above 1e-2 unless `gtol`
/// itself is: the point is first-order stationary up to the
/// rounding the floor itself puts on the gradient. On a bounded problem the
/// step that lands a component on its bound can solve the remaining free
/// subproblem to the rounding floor, leaving a cosine a little above `gtol`
/// that no later trial can lower.
///
/// A trial rejected because the model is wrong (a Jacobian that points
/// uphill) is not stationary: its cosine stays of order 1, far above the
/// gate, and the run still ends in `NoImprovement`.
fn stalled_at_floor(pred: f64, cost: f64, opt_norm: f64, gtol: f64, on_bound: bool) -> bool {
    let at_floor = pred >= 0.0 && pred <= FLOOR_STALL_EPS * f64::EPSILON * cost;
    on_bound && opt_norm <= floor_gate(gtol) && at_floor
}

/// Indices of the free (not held) components for the active-set step, or
/// `None` when no component is held.
///
/// A component is held when it is at a bound and the descent direction `−g_i`
/// leaves the box: at the lower bound with `g_i > 0`, at the upper bound with
/// `g_i < 0` (Bertsekas 1982, the set `I⁺`). `None` — nothing held — sends the
/// iteration down the unchanged unbounded code path, so a problem whose bounds
/// are never active iterates bit-identically to the driver without this step
/// (the fraction-to-boundary rule, module doc, acts on both paths).
fn held_components(x: &[f64], g: MatRef<'_, f64>, bounds: &[(f64, f64)]) -> Option<Vec<usize>> {
    let held = |i: usize| {
        let (lo, hi) = bounds[i];
        let gi = g[(i, 0)];
        (gi > 0.0 && at_bound(x[i], lo)) || (gi < 0.0 && at_bound(x[i], hi))
    };
    if (0..x.len()).any(held) {
        Some((0..x.len()).filter(|&i| !held(i)).collect())
    } else {
        None
    }
}

/// Minimise `½‖r(p)‖²` over the free parameters of `problem` with Levenberg–Marquardt.
///
/// On return the problem holds the best parameters found. Deterministic: no
/// RNG, no clock — identical inputs give identical iterates — given a fixed
/// faer parallelism policy; `spectrafit-solver::fit` sets `Par::Seq` for the
/// whole fit, and a caller that leaves faer on its default (potentially
/// multi-threaded) policy can see floating-point summation-order differences
/// across runs.
pub fn minimize<P: TrustRegionProblem>(problem: &mut P, cfg: &StrategyConfig) -> Report {
    let mut run = init(problem, cfg);
    while terminate(&run).is_none() {
        step(&mut run);
    }
    postprocess(run)
}

/// A Levenberg–Marquardt run between two steps. The problem holds the last accepted point.
pub struct LmRun<'p, P> {
    problem: &'p mut P,
    cfg: StrategyConfig,
    progress: Progress,
    /// The damping `λ` of the next trial.
    lambda: f64,
    damping: DampingScale,
    /// The box; `None` unless it has one entry per free parameter.
    bounds: Option<Vec<(f64, f64)>>,
    guard: Option<BoundaryGuard>,
    residuals: Mat<f64>,
    trial: Mat<f64>,
    /// The model at the last accepted point a step started from.
    model: Option<LinearModel>,
}

impl<P> LmRun<'_, P> {
    /// The counters and the histories so far.
    pub fn progress(&self) -> &Progress {
        &self.progress
    }

    /// End the run where it is, between two steps: [`postprocess`] then reports
    /// [`Termination::Cancelled`] with the last accepted point. A run that has ended keeps its
    /// reason.
    pub fn cancel(&mut self) {
        self.progress.cancel();
    }
}

/// Evaluate the start. A start without finite residuals, or with residuals that are all 0, ends
/// the run.
pub fn init<'p, P: TrustRegionProblem>(problem: &'p mut P, cfg: &StrategyConfig) -> LmRun<'p, P> {
    let mut residuals = Mat::zeros(problem.n_residuals(), 1);
    let progress = Progress::at_start(problem, &mut residuals);
    init_at(problem, cfg, progress, residuals)
}

/// A run at the installed point, where the problem has these `residuals`.
pub(crate) fn init_at<'p, P: TrustRegionProblem>(
    problem: &'p mut P,
    cfg: &StrategyConfig,
    progress: Progress,
    residuals: Mat<f64>,
) -> LmRun<'p, P> {
    let (m, p) = (problem.n_residuals(), problem.n_params());
    let bounds = problem.bounds().filter(|b| b.len() == p);
    LmRun {
        problem,
        cfg: *cfg,
        progress,
        lambda: cfg.initial_lambda,
        damping: DampingScale::new(p),
        guard: BoundaryGuard::new(cfg, bounds.as_deref()),
        bounds,
        residuals,
        trial: Mat::zeros(m, 1),
        model: None,
    }
}

/// Take the Jacobian at the current point and raise `λ` until a step is accepted or the run ends.
/// An ended run stays as it is.
pub fn step<P: TrustRegionProblem>(run: &mut LmRun<'_, P>) -> StepOutcome {
    if let Some(end) = run.progress.termination {
        return StepOutcome::Finished(end);
    }
    let taken = run.advance();
    run.progress.close_step(taken)
}

/// Why the run ended, or `None` while it can go on.
pub fn terminate<P>(run: &LmRun<'_, P>) -> Option<Termination> {
    run.progress.termination
}

/// The report of a run. One that has not ended reports [`Termination::Cancelled`].
pub fn postprocess<P: TrustRegionProblem>(run: LmRun<'_, P>) -> Report {
    let end = run.problem.params();
    run.progress.into_report(Some(end))
}

/// What stays the same while one step is searched for.
struct Search {
    /// The accepted point the trials start from.
    from: Vec<f64>,
    /// `g = Jᵀr`.
    g: Mat<f64>,
    /// The first-order optimality there ([`compute_gradient_and_optimality`]).
    opt_norm: f64,
    /// The scaling of the damping ([`compute_step_diag`]).
    diag: Vec<f64>,
    /// Some parameter is on a finite bound: the scope of [`stalled_at_floor`].
    on_bound: bool,
    /// The factor `ν` the next rejection multiplies `λ` with; it doubles each time.
    nu: f64,
    /// Rejections so far.
    bumps: usize,
    /// No trial had a lower cost, and each had a finite one ([`gains_nothing`]).
    no_trial_gained: bool,
}

/// A trial of the active-set step.
struct FreeTrial {
    point: Vec<f64>,
    /// A component that is not 0 left its parameter as it is, without a bound in the way.
    rounded_away: bool,
}

impl<P: TrustRegionProblem> LmRun<'_, P> {
    /// The state of the run, for [`resume`](crate::resume).
    pub fn state(&self) -> LmState {
        let guard = self.guard.as_ref();
        LmState {
            progress: self.progress.clone(),
            point: self.problem.checkpoint(),
            lambda: self.lambda,
            column_norms: self.damping.more.clone(),
            column_rms: self.damping.rms,
            boundary_streak: guard.map_or_else(Vec::new, |g| g.streak.clone()),
            boundary_distance: guard.map_or_else(Vec::new, |g| g.far.clone()),
        }
    }

    /// Take over the damping and the boundary rule of a saved state; `false` when it has the
    /// rule for other parameters than this run.
    pub(crate) fn load(&mut self, state: &LmState) -> bool {
        self.lambda = state.lambda;
        self.damping = DampingScale {
            more: state.column_norms.clone(),
            rms: state.column_rms,
            initialized: state.progress.n_jacobian_evals > 0,
        };
        let limited = self.guard.as_ref().map_or(0, |g| g.streak.len());
        if state.boundary_streak.len() != limited || state.boundary_distance.len() != limited {
            return false;
        }
        if let Some(guard) = self.guard.as_mut() {
            guard.streak.clone_from(&state.boundary_streak);
            guard.far.clone_from(&state.boundary_distance);
        }
        true
    }

    /// One accepted step, or the reason why the run ends.
    fn advance(&mut self) -> Result<(), Termination> {
        let model = LinearModel::at(
            self.cfg.kind,
            self.model.take(),
            &mut self.progress,
            self.problem,
            &self.residuals,
        )?;
        let taken = self.advance_with(&model);
        self.model = Some(model);
        taken
    }

    /// [`advance`](Self::advance) with the linear model of the accepted point.
    fn advance_with(&mut self, model: &LinearModel) -> Result<(), Termination> {
        let mut search = self.search_from_here(model)?;
        let bounds = self.bounds.as_deref();
        match bounds.and_then(|bx| held_components(&search.from, search.g.as_ref(), bx)) {
            Some(free) => self.search_free(model, &mut search, &free)?,
            None => self.search_all(model, &mut search)?,
        }
        self.progress
            .within_budget(self.cfg.max_nfev, self.cfg.max_iter)
    }

    /// The gradient, the damping and the bounds at the accepted point.
    ///
    /// # Errors
    /// [`Termination::Gtol`] at a stationary point.
    fn search_from_here(&mut self, model: &LinearModel) -> Result<Search, Termination> {
        let norms = model.column_norms();
        self.damping.update(&norms);
        let (g, gnorm, opt_norm, trust_v) = compute_gradient_and_optimality(
            self.problem,
            model,
            &norms,
            self.residuals.as_ref(),
            self.bounds.as_deref(),
        );
        let from = self.problem.params();
        self.progress.record(gnorm, Some(from.clone()));
        if opt_norm <= self.cfg.gtol {
            return Err(Termination::Gtol);
        }
        let mut diag = vec![1.0; from.len()];
        self.damping.write_diag(self.cfg.damping, &mut diag);
        let on_bound = self.bounds.iter().flatten().zip(&from);
        let on_bound = on_bound
            .into_iter()
            .any(|(&(lo, hi), &x)| at_bound(x, lo) || at_bound(x, hi));
        Ok(Search {
            diag: compute_step_diag(&diag, self.cfg.bound_scaling, trust_v),
            on_bound,
            from,
            g,
            opt_norm,
            nu: 2.0,
            bumps: 0,
            no_trial_gained: true,
        })
    }

    /// Raise `λ` until a step of all parameters is accepted.
    fn search_all(&mut self, model: &LinearModel, search: &mut Search) -> Result<(), Termination> {
        // The O(m·p²) work, once per step: only λ changes between the trials.
        let factor = model
            .factor(self.cfg.kind, &search.diag, None)
            .map_err(|_| Termination::NumericalError)?;
        loop {
            let solved = factor.solve(
                search.g.as_ref(),
                self.residuals.as_ref(),
                &search.diag,
                self.lambda,
            );
            let step = solved
                .ok()
                .filter(|s| descends(s.predicted_reduction))
                .map(|s| self.accelerate(model, search, &factor, s));
            let Some((delta, pred)) = step else {
                self.raise_lambda(model, search)?;
                continue;
            };
            let limited = self
                .guard
                .as_mut()
                .and_then(|guard| guard.limit_step(&search.from, &delta));
            let (delta, pred, uncut) = match limited {
                Some(limited) => {
                    let pred = model_reduction(model, search.g.as_ref(), &limited);
                    (limited, pred, Some(delta))
                }
                None => (delta, pred, None),
            };
            if !descends(pred) {
                self.raise_lambda(model, search)?;
                continue;
            }
            let end = |d: &Mat<f64>| -> Vec<f64> {
                let ends = search.from.iter().enumerate();
                ends.map(|(i, x)| x + d[(i, 0)]).collect()
            };
            let bounds = self.bounds.as_deref();
            let projected = |t: Vec<f64>| project_point(&t, bounds).unwrap_or(t);
            let trial = end(&delta);
            let installed = projected(trial.clone());
            let plain = uncut.filter(|_| self.is_cut()).map(|d| projected(end(&d)));
            if let Some(plain) = plain {
                if !self.plain_trial_passes(model, search, &plain)? {
                    continue;
                }
            }
            if self.try_point(model, search, &installed, &trial, pred)? {
                return Ok(());
            }
        }
    }

    /// Raise `λ` until a step of the `free` components is accepted; the others are held on their
    /// bounds (module doc, "Active-set projected step at bounds").
    fn search_free(
        &mut self,
        model: &LinearModel,
        search: &mut Search,
        free: &[usize],
    ) -> Result<(), Termination> {
        // Everything is held: the projected gradient is 0, a first-order stop.
        if free.is_empty() {
            return Err(Termination::Gtol);
        }
        let g = Mat::from_fn(free.len(), 1, |c, _| search.g[(free[c], 0)]);
        let diag: Vec<f64> = free.iter().map(|&i| search.diag[i]).collect();
        let factor = model
            .factor(self.cfg.kind, &diag, Some(free))
            .map_err(|_| Termination::NumericalError)?;
        loop {
            let solved = factor.solve(g.as_ref(), self.residuals.as_ref(), &diag, self.lambda);
            let finite = solved.ok().filter(|s| s.predicted_reduction.is_finite());
            let Some(step) = finite else {
                self.raise_lambda(model, search)?;
                continue;
            };
            // No geodesic acceleration here: it is defined for the unconstrained step.
            let trial = self.free_trial(&search.from, free, &step.delta);
            if trial.point == search.from {
                // The projection left nothing of the step. With a positive definite damped
                // matrix the free gradient has to vanish for that (each blocked component has
                // g_i·δ_i ≥ 0, while gᵀδ < 0 otherwise), so the point is stationary. A step that
                // only rounded away, after λ grew, proves nothing and counts as a rejection.
                if !trial.rounded_away {
                    return Err(Termination::Gtol);
                }
                self.raise_lambda(model, search)?;
                continue;
            }
            let pred = reduction_to(model, search, &trial.point);
            if !descends(pred) {
                self.raise_lambda(model, search)?;
                continue;
            }
            if self.is_cut() {
                let mut plain = search.from.clone();
                let bounds = self.bounds.as_deref().unwrap_or_default();
                for (c, &i) in free.iter().enumerate() {
                    let (lo, hi) = bounds[i];
                    plain[i] = (search.from[i] + step.delta[(c, 0)]).max(lo).min(hi);
                }
                if !self.plain_trial_passes(model, search, &plain)? {
                    continue;
                }
            }
            if self.try_point(model, search, &trial.point, &trial.point, pred)? {
                return Ok(());
            }
        }
    }

    /// The trial point of a step `delta` of the `free` components, limited by the boundary rule and
    /// clamped to the box.
    fn free_trial(&mut self, from: &[f64], free: &[usize], delta: &Mat<f64>) -> FreeTrial {
        let bounds = self.bounds.as_deref().unwrap_or_default();
        let mut trial = FreeTrial {
            point: from.to_vec(),
            rounded_away: false,
        };
        if let Some(guard) = self.guard.as_mut() {
            guard.begin_trial();
        }
        for (c, &i) in free.iter().enumerate() {
            let (lo, hi) = bounds[i];
            let (d, cut) = match self.guard.as_mut() {
                Some(guard) => (
                    guard.limit(i, from[i], delta[(c, 0)]),
                    guard.was_truncated(i),
                ),
                None => (delta[(c, 0)], false),
            };
            let t = from[i] + d;
            trial.rounded_away |= !cut && d != 0.0 && t == from[i] && t > lo && t < hi;
            trial.point[i] = t.max(lo).min(hi);
        }
        trial
    }

    /// The step with the geodesic term, when it is asked for and the budget covers its probe, and
    /// the reduction the linear model predicts for it.
    fn accelerate(
        &mut self,
        model: &LinearModel,
        search: &Search,
        factor: &StepFactor,
        step: StepOutput,
    ) -> (Mat<f64>, f64) {
        let evals = &mut self.progress.n_residual_evals;
        let j = match model {
            LinearModel::Rows(j)
                if self.cfg.geodesic && probe_fits_budget(*evals, self.cfg.max_nfev) =>
            {
                j
            }
            _ => return (step.delta, step.predicted_reduction),
        };
        geodesic_augment(
            self.problem,
            factor,
            j.as_ref(),
            self.residuals.as_ref(),
            search.g.as_ref(),
            &search.from,
            self.bounds.as_deref(),
            step.delta,
            &search.diag,
            self.lambda,
            self.cfg.geodesic_h,
            self.cfg.geodesic_alpha,
            evals,
        )
    }

    /// Whether the boundary rule cut the current trial.
    fn is_cut(&self) -> bool {
        self.guard
            .as_ref()
            .is_some_and(BoundaryGuard::any_truncated)
    }

    /// Reject a trial: raise `λ`.
    ///
    /// # Errors
    /// The end of the run after 200 rejections in one search, or once `λ` overflows (module doc,
    /// "Stop at the rounding floor").
    fn raise_lambda(
        &mut self,
        model: &LinearModel,
        search: &mut Search,
    ) -> Result<(), Termination> {
        self.lambda *= search.nu;
        search.nu *= 2.0;
        search.bumps += 1;
        if self.lambda.is_finite() && search.bumps <= 200 {
            return Ok(());
        }
        let at_minimum = self.cfg.judge_stall && search.no_trial_gained && {
            let bounds = self.bounds.as_deref();
            let free = bounds
                .and_then(|bx| held_components(&search.from, search.g.as_ref(), bx))
                .unwrap_or_else(|| (0..search.from.len()).collect());
            match model {
                LinearModel::Rows(j) => {
                    decrease_is_rounding(columns(j, &free).as_ref(), self.residuals.as_ref())
                }
                LinearModel::Normal(_) => {
                    self.problem
                        .compressed_rows(&self.residuals)
                        .is_ok_and(|rows| {
                            let r = rows.as_ref().subcols(search.from.len(), 1);
                            decrease_is_rounding(columns(&rows, &free).as_ref(), r)
                        })
                }
            }
        };
        Err(if at_minimum {
            Termination::ConvergedAtFloor
        } else {
            Termination::NoImprovement
        })
    }

    /// Reject a trial whose applied step had the model reduction `pred`: end the run at the
    /// rounding floor, else raise `λ`, else end it when the budget is spent.
    fn reject(
        &mut self,
        model: &LinearModel,
        search: &mut Search,
        pred: f64,
    ) -> Result<(), Termination> {
        let (cost, gtol) = (self.progress.cost, self.cfg.gtol);
        if stalled_at_floor(pred, cost, search.opt_norm, gtol, search.on_bound) {
            return Err(Termination::ConvergedAtFloor);
        }
        self.raise_lambda(model, search)?;
        self.progress.within_evaluations(self.cfg.max_nfev)
    }

    /// The gate of the boundary rule (module doc, "Fraction to the boundary"): whether the trial
    /// without the cut would be accepted. If not, it is rejected here.
    fn plain_trial_passes(
        &mut self,
        model: &LinearModel,
        search: &mut Search,
        plain: &[f64],
    ) -> Result<bool, Termination> {
        self.progress.within_evaluations(self.cfg.max_nfev)?;
        let judged = evaluate_plain_trial(
            self.problem,
            &search.from,
            plain,
            &mut self.trial,
            &mut self.progress.n_residual_evals,
        );
        let judged = judged.ok_or(Termination::NumericalError)?;
        let cost = self.progress.cost;
        search.no_trial_gained &= gains_nothing(cost, judged.0);
        let (passes, pred) =
            plain_trial_verdict(model, search.g.as_ref(), cost, &search.from, judged);
        if !passes {
            self.reject(model, search, pred)?;
        }
        Ok(passes)
    }

    /// Evaluate the trial at `point` and accept or reject it by its gain ratio. `proposed` is the
    /// point before the projection and `pred` the reduction the linear model predicts for it.
    ///
    /// # Errors
    /// The end of the run, with the trial accepted when it has converged.
    fn try_point(
        &mut self,
        model: &LinearModel,
        search: &mut Search,
        point: &[f64],
        proposed: &[f64],
        pred: f64,
    ) -> Result<bool, Termination> {
        self.progress.within_evaluations(self.cfg.max_nfev)?;
        self.problem.set_params(point);
        let evaluated = self.progress.evaluate(self.problem, &mut self.trial);
        let cost_trial = evaluated.inspect_err(|_| self.problem.set_params(&search.from))?;
        search.no_trial_gained &= gains_nothing(self.progress.cost, cost_trial);
        let actual = self.progress.cost - cost_trial;

        // Judge ρ on the step the problem applied (module doc, "Projection onto the box").
        let applied = self.problem.params();
        let moved = applied.iter().zip(proposed).any(|(a, t)| a != t);
        let pred = if moved {
            reduction_to(model, search, &applied)
        } else {
            pred
        };
        // A step the box left nothing of has no reduction to judge against: a rejection.
        let rho = if descends(pred) { actual / pred } else { 0.0 };
        if rho.is_nan() || rho <= 1e-4 {
            self.problem.set_params(&search.from);
            self.reject(model, search, pred)?;
            return Ok(false);
        }

        self.progress.iterations.push(IterationRecord {
            cost: self.progress.cost,
            gradient_norm: self.progress.gradient_norm,
            step_norm: distance(&search.from, &applied),
            lambda: self.lambda,
            rho,
            rejected_trials: search.bumps as u64,
        });
        std::mem::swap(&mut self.residuals, &mut self.trial);
        self.progress.accept(cost_trial);
        // Nielsen λ decrease on a successful step.
        self.lambda *= f64::max(1.0 / 3.0, 1.0 - (2.0 * rho - 1.0).powi(3));
        if let Some(guard) = self.guard.as_mut() {
            guard.accept();
        }
        // A step the rule cut is short by construction, not by convergence.
        let (ftol, xtol) = (self.cfg.ftol, self.cfg.xtol);
        let end = self
            .progress
            .converged(actual, &search.from, &applied, ftol, xtol);
        match end {
            Err(Termination::Ftol | Termination::Xtol) if self.is_cut() => Ok(true),
            end => end.map(|()| true),
        }
    }
}

/// The reduction the linear model predicts for the step from `search.from` to `point`.
fn reduction_to(model: &LinearModel, search: &Search, point: &[f64]) -> f64 {
    let step = Mat::from_fn(point.len(), 1, |i, _| point[i] - search.from[i]);
    model_reduction(model, search.g.as_ref(), &step)
}

/// Whether the linear model predicts a reduction to judge a step against.
fn descends(pred: f64) -> bool {
    pred.is_finite() && pred > 0.0
}

#[cfg(test)]
mod damping_tests {
    //! The [`Damping`] variants on the column statistics they are built from.

    use super::{Damping, DampingScale, RmsFraction};
    use crate::DampingError;

    /// The column norms `(3, 4, 0)` of a Jacobian.
    fn norms(scale: f64) -> [f64; 3] {
        [3.0 * scale, 4.0 * scale, 0.0]
    }

    /// `Damping::Hybrid` with floor fraction `c`, which must be valid.
    fn hybrid(c: f64) -> Damping {
        Damping::Hybrid {
            rms_fraction: RmsFraction::new(c).expect("valid floor fraction"),
        }
    }

    fn diag(scale: &DampingScale, damping: Damping) -> Vec<f64> {
        let mut d = vec![f64::NAN; 3];
        scale.write_diag(damping, &mut d);
        d
    }

    /// Seeded from the first Jacobian, a zero column counted as 1, the root
    /// mean square over all columns: `√((9 + 16 + 1) / 3)`.
    #[test]
    fn first_jacobian_seeds_the_column_statistics() {
        let mut s = DampingScale::new(3);
        s.update(&norms(1.0));
        let rms = (26.0_f64 / 3.0).sqrt();
        assert_eq!(diag(&s, Damping::More), vec![3.0, 4.0, 1.0]);
        assert_eq!(diag(&s, Damping::IsotropicRms), vec![rms; 3]);
        assert_eq!(diag(&s, hybrid(1.0)), vec![3.0, 4.0, rms]);
        assert_eq!(diag(&s, hybrid(0.0)), diag(&s, Damping::More));
    }

    /// Both statistics are running maxima: a smaller Jacobian leaves them, a
    /// larger one raises them.
    #[test]
    fn column_statistics_never_shrink() {
        let mut s = DampingScale::new(3);
        s.update(&norms(2.0));
        let high = (diag(&s, Damping::More), diag(&s, Damping::IsotropicRms));
        s.update(&norms(0.5));
        assert_eq!(diag(&s, Damping::More), high.0);
        assert_eq!(diag(&s, Damping::IsotropicRms), high.1);
        s.update(&norms(3.0));
        assert_eq!(diag(&s, Damping::More), vec![9.0, 12.0, 1.0]);
        let rms = ((81.0 + 144.0 + 1.0) / 3.0_f64).sqrt();
        assert_eq!(diag(&s, Damping::IsotropicRms), vec![rms; 3]);
    }

    /// `c = 0`, `−0.0`, `c = 1` and the values between are floor fractions.
    #[test]
    fn rms_fraction_accepts_values_in_the_unit_interval() {
        for c in [0.0, -0.0, 1e-300, 0.5, 1.0] {
            assert_eq!(RmsFraction::new(c).map(RmsFraction::get), Ok(c), "{c}");
        }
    }

    /// A negative, `NaN` or above-one `c` is rejected with the value it got,
    /// instead of silently damping like Moré (negative, `NaN`) or over-damping
    /// into an early stop or a non-finite `D` (above 1, up to `+∞`).
    #[test]
    fn rms_fraction_rejects_values_outside_the_unit_interval() {
        let above_one = f64::from_bits(1.0_f64.to_bits() + 1);
        for c in [
            -1e-300,
            -1.0,
            f64::NEG_INFINITY,
            above_one,
            1e6,
            1e8,
            1e160,
            f64::MAX,
            f64::INFINITY,
        ] {
            assert_eq!(
                RmsFraction::new(c),
                Err(DampingError::InvalidRmsFraction(c)),
                "{c}"
            );
        }
        let nan = RmsFraction::new(f64::NAN);
        assert!(
            matches!(nan, Err(DampingError::InvalidRmsFraction(v)) if v.is_nan()),
            "{nan:?}"
        );
    }

    /// The smallest valid floor leaves Moré unchanged; a floor below the
    /// smallest column norm lifts only that column.
    #[test]
    fn hybrid_floor_lifts_only_columns_below_it() {
        let mut s = DampingScale::new(3);
        s.update(&norms(1.0));
        let rms = (26.0_f64 / 3.0).sqrt();
        assert_eq!(diag(&s, hybrid(-0.0)), diag(&s, Damping::More));
        assert_eq!(diag(&s, hybrid(0.5)), vec![3.0, 4.0, 0.5 * rms]);
    }

    /// The floor at `c = 1` never exceeds the largest Moré entry, so no valid
    /// `c` damps any column beyond what Moré gives the largest one.
    #[test]
    fn unit_floor_stays_within_the_largest_more_entry() {
        let largest = |d: Vec<f64>| d.into_iter().fold(0.0, f64::max);
        for scale in [1e-200, 1.0, 1e100, 1e200] {
            let mut s = DampingScale::new(3);
            s.update(&norms(scale));
            assert_eq!(
                largest(diag(&s, hybrid(1.0))),
                largest(diag(&s, Damping::More)),
                "{scale:e}"
            );
        }
    }

    /// Column norms whose squares overflow still give a finite root mean
    /// square: `4e200 · √((9/16 + 1) / 3)` for norms `(3e200, 4e200, 1)`
    /// (the last term underflows), where the plain sum of squares is `+∞`.
    #[test]
    fn rms_stays_finite_when_the_squared_norms_overflow() {
        let mut s = DampingScale::new(3);
        s.update(&norms(1e200));
        let d = diag(&s, Damping::IsotropicRms);
        let expected = 4e200 * (25.0 / 48.0_f64).sqrt();
        assert!(d.iter().all(|v| v.is_finite()), "{d:?}");
        assert!(
            (d[0] / expected - 1.0).abs() < 1e-14,
            "{d:?} vs {expected:e}"
        );
    }

    /// The default damping is Moré, so `lm` and every caller that does not set
    /// the field keep their step.
    #[test]
    fn default_damping_is_more() {
        assert_eq!(Damping::default(), Damping::More);
        assert_eq!(super::StrategyConfig::default().damping, Damping::More);
    }
}

#[cfg(test)]
mod boundary_tests {
    //! The fraction-to-boundary limit on single step components, the landing
    //! on the bound, and the guard that carries their state over a solve.

    use faer::Mat;

    use super::{
        crosses_bound, fraction_to_boundary, heading, onto_bound_if_held, BoundaryGuard,
        StrategyConfig,
    };

    const INF: f64 = f64::INFINITY;

    /// A move toward a finite bound is cut to `τ` of the distance, on either
    /// side; a move away from it, or within the fraction, is left alone.
    #[test]
    fn a_move_toward_a_bound_is_cut_to_the_fraction() {
        assert_eq!(fraction_to_boundary(1.0, -2.0, 0.0, INF, 0.25), Some(-0.25));
        assert_eq!(fraction_to_boundary(1.0, 2.0, -INF, 3.0, 0.25), Some(0.5));
        assert_eq!(fraction_to_boundary(1.0, -0.25, 0.0, INF, 0.25), None);
        assert_eq!(fraction_to_boundary(1.0, 0.5, -INF, 3.0, 0.25), None);
        assert_eq!(fraction_to_boundary(1.0, 9.0, 0.0, INF, 0.25), None);
        assert_eq!(fraction_to_boundary(1.0, -9.0, -INF, 3.0, 0.25), None);
    }

    /// No finite bound, a bound the point already violates, or a NaN step
    /// sets no limit.
    #[test]
    fn infinite_violated_or_nan_sets_no_limit() {
        assert_eq!(fraction_to_boundary(1.0, -1e300, -INF, INF, 0.25), None);
        assert_eq!(fraction_to_boundary(-1.0, -5.0, 0.0, INF, 0.25), None);
        assert_eq!(fraction_to_boundary(4.0, 5.0, -INF, 3.0, 0.25), None);
        assert_eq!(fraction_to_boundary(1.0, f64::NAN, 0.0, 2.0, 0.25), None);
    }

    /// On the bound itself nothing moves toward it.
    #[test]
    fn on_the_bound_a_move_into_it_is_cut_to_zero() {
        assert_eq!(fraction_to_boundary(0.0, -1.0, 0.0, INF, 0.35), Some(-0.0));
        assert_eq!(fraction_to_boundary(0.0, 1.0, 0.0, INF, 0.35), None);
    }

    /// A step heads for the finite bound on its side; no move, a NaN step or
    /// an infinite bound on that side heads nowhere.
    #[test]
    fn heading_names_the_finite_bound_a_step_moves_toward() {
        assert_eq!(heading(-1.0, 0.0, INF), -1);
        assert_eq!(heading(1.0, -INF, 3.0), 1);
        assert_eq!(heading(-1.0, -INF, 3.0), 0);
        assert_eq!(heading(1.0, 0.0, INF), 0);
        assert_eq!(heading(0.0, 0.0, 3.0), 0);
        assert_eq!(heading(f64::NAN, 0.0, 3.0), 0);
    }

    /// Only a step that ends past the bound it moves toward crosses it; one
    /// that ends exactly on it, inside the box, away from it, or is NaN does
    /// not.
    #[test]
    fn only_a_step_past_the_bound_crosses_it() {
        assert!(crosses_bound(0.1, -0.1 - 1e-9, 0.0, 5.0));
        assert!(crosses_bound(4.0, 1.0 + 1e-9, 0.0, 5.0));
        assert!(!crosses_bound(0.1, -0.1, 0.0, 5.0));
        assert!(!crosses_bound(0.1, -0.05, 0.0, 5.0));
        assert!(!crosses_bound(0.1, 0.05, 0.0, INF));
        assert!(!crosses_bound(0.1, -9.0, -INF, INF));
        assert!(!crosses_bound(0.1, f64::NAN, 0.0, 5.0));
    }

    /// A step that would end inside the box within `AT_BOUND_REL · far` of
    /// the bound ends exactly on it, on either side; a step that crosses the
    /// bound, or ends farther inside, is left alone.
    #[test]
    fn a_step_ending_close_to_the_bound_lands_on_it() {
        let far = (1.0, 1.0);
        let d = onto_bound_if_held(1.0, -1.0 + 5e-13, 0.0, INF, far);
        assert_eq!(1.0 + d, 0.0);
        let d = onto_bound_if_held(4.9, 0.1 - 2e-13, -INF, 5.0, far);
        assert_eq!(4.9 + d, 5.0);
        assert_eq!(onto_bound_if_held(1.0, -1.5, 0.0, INF, far), -1.5);
        assert_eq!(
            onto_bound_if_held(1.0, -1.0 + 1e-9, 0.0, INF, far),
            -1.0 + 1e-9
        );
        assert_eq!(onto_bound_if_held(1.0, 0.5, 0.0, INF, far), 0.5);
        let free = onto_bound_if_held(1.0, -1.0 + 5e-13, -INF, INF, far);
        assert_eq!(free, -1.0 + 5e-13);
    }

    /// The landing distance scales with the component's own `far`, so a
    /// bound at 0 behaves the same at any scale: a step ending `1e-13 · far`
    /// short of 0 lands at `far = 1e-6` and `far = 1e6` alike, one ending
    /// `1e-6 · far` short lands at neither.
    #[test]
    fn the_landing_distance_follows_the_parameter_scale() {
        for s in [1e-6, 1.0, 1e6] {
            let far = (s, INF);
            let lands = onto_bound_if_held(s, -s * (1.0 - 1e-13), 0.0, INF, far);
            assert_eq!(s + lands, 0.0, "scale {s}");
            let stays = -s * (1.0 - 1e-6);
            assert_eq!(
                onto_bound_if_held(s, stays, 0.0, INF, far),
                stays,
                "scale {s}"
            );
        }
    }

    /// A τ-cut crossing step that would end inside the active-set entry zone
    /// of a bound at 0 (`x = 1.2e-12`, `d = −5e-12` ends at `7.8e-13`) is put
    /// on the bound instead of being held there, short of it. It then ends
    /// where the projection of the crossing step would have put it, so it is
    /// not counted as truncated: the trial is the plain projected one.
    #[test]
    fn a_cut_step_ending_in_the_entry_zone_lands_on_the_bound() {
        let cfg = StrategyConfig::default();
        let mut g = BoundaryGuard::new(&cfg, Some(&[(0.0, INF)])).expect("finite bound");
        g.begin_trial();
        let step = g.limit(0, 1.2e-12, -5e-12);
        assert!(!g.was_truncated(0));
        assert_eq!(1.2e-12 + step, 0.0);
    }

    /// A component already on its bound whose step leaves the box through it
    /// is not cut: the truncated step would be zero, the projected step
    /// itself. The step is left as it is for the projection, and the
    /// component is not counted as truncated; neither is a lower bound below
    /// 0 or an upper bound.
    #[test]
    fn a_step_from_the_bound_out_of_the_box_is_not_cut() {
        let cfg = StrategyConfig::default();
        let mut g =
            BoundaryGuard::new(&cfg, Some(&[(0.0, INF), (-2.0, INF), (-INF, 3.0)])).expect("box");
        g.begin_trial();
        assert_eq!(g.limit(0, 0.0, -0.5), -0.5);
        assert_eq!(g.limit(1, -2.0, -1e-9), -1e-9);
        assert_eq!(g.limit(2, 3.0, 4.0), 4.0);
        assert!(!g.any_truncated());
    }

    /// The rule's state over a solve: a crossing step is cut at `τ`, a step
    /// inside the box is not cut, and after `K` accepted truncated steps the
    /// component is released.
    #[test]
    fn the_guard_cuts_crossing_steps_and_releases_after_k() {
        let cfg = StrategyConfig::default();
        let tau = cfg.boundary_fraction;
        let mut g = BoundaryGuard::new(&cfg, Some(&[(0.0, INF)])).expect("finite bound");
        g.begin_trial();
        assert_eq!(g.limit(0, 1.0, -1.5), -tau);
        assert!(g.was_truncated(0) && g.any_truncated());
        g.accept();
        g.begin_trial();
        assert_eq!(g.limit(0, 1.0, -0.9), -0.9, "an inside step is not cut");
        assert!(!g.any_truncated());
        for _ in 1..cfg.boundary_release {
            g.begin_trial();
            g.limit(0, 0.1, -0.2);
            assert!(g.was_truncated(0));
            g.accept();
        }
        g.begin_trial();
        assert_eq!(g.limit(0, 0.1, -0.2), -0.2, "released after K truncations");
        assert!(!g.was_truncated(0));
    }

    /// With a lower bound away from 0 the distances are `x − lo`: from
    /// `x = 2` above `lo = 1` a step of −1.5 crosses and is cut to `−τ`, one
    /// of −0.9 does not, and a step ending `2e-12` above the bound is farther
    /// than `AT_BOUND_REL · far` (`far = 1`) and the entry zone, so it is
    /// left alone.
    #[test]
    fn a_lower_bound_away_from_zero_measures_from_the_bound() {
        assert!(crosses_bound(2.0, -1.5, 1.0, INF));
        assert!(!crosses_bound(2.0, -0.9, 1.0, INF));
        assert_eq!(fraction_to_boundary(2.0, -1.5, 1.0, INF, 0.35), Some(-0.35));
        let cfg = StrategyConfig::default();
        let mut g = BoundaryGuard::new(&cfg, Some(&[(1.0, INF)])).expect("finite bound");
        g.begin_trial();
        assert_eq!(g.limit(0, 2.0, -1.5), -0.35);
        g.begin_trial();
        let near = -(1.0 - 2e-12);
        assert_eq!(g.limit(0, 2.0, near), near);
        assert!(!g.any_truncated());
    }

    /// Mirrored for an upper bound away from 0, measured as `hi − x`: from
    /// `x = −2` below `hi = −1` a step of 0.9 does not cross, one of 1.5 does
    /// and is cut to `τ`; from `x = −11` (so `far = 10`) a step ending 5e-12
    /// short of `hi` is within `AT_BOUND_REL · far` but outside the entry
    /// zone, and lands exactly on `hi`.
    #[test]
    fn an_upper_bound_away_from_zero_measures_from_the_bound() {
        assert!(!crosses_bound(-2.0, 0.9, -INF, -1.0));
        assert!(crosses_bound(-2.0, 1.5, -INF, -1.0));
        let cfg = StrategyConfig::default();
        let mut g = BoundaryGuard::new(&cfg, Some(&[(-INF, -1.0)])).expect("finite bound");
        g.begin_trial();
        assert_eq!(g.limit(0, -2.0, 1.5), 0.35);
        g.begin_trial();
        assert_eq!(g.limit(0, -2.0, 0.9), 0.9);
        assert!(!g.any_truncated());
        let mut g = BoundaryGuard::new(&cfg, Some(&[(-INF, -1.0)])).expect("finite bound");
        g.begin_trial();
        let step = g.limit(0, -11.0, 10.0 - 5e-12);
        assert_eq!(-11.0 + step, -1.0);
    }

    /// A new trial starts with no component truncated, even one the trial
    /// does not touch (the active-set step limits only the free components).
    #[test]
    fn a_new_trial_forgets_the_last_truncation() {
        let cfg = StrategyConfig::default();
        let mut g = BoundaryGuard::new(&cfg, Some(&[(0.0, INF), (0.0, INF)])).expect("finite");
        g.begin_trial();
        g.limit(0, 1.0, -1.5);
        assert!(g.any_truncated());
        g.begin_trial();
        g.limit(1, 1.0, 0.5);
        assert!(!g.any_truncated());
    }

    /// `limit_step` returns `None` when it changes nothing, so the caller
    /// keeps its step bit for bit, and `Some` when only the landing changed it.
    #[test]
    fn limit_step_reports_every_change() {
        let cfg = StrategyConfig::default();
        let mut g = BoundaryGuard::new(&cfg, Some(&[(0.0, INF), (-INF, INF)])).expect("finite");
        let inside = Mat::from_fn(2, 1, |i, _| [-0.9, -3.0][i]);
        assert!(g.limit_step(&[1.0, 0.0], &inside).is_none());
        let crossing = Mat::from_fn(2, 1, |i, _| [-1.5, -3.0][i]);
        let limited = g.limit_step(&[1.0, 0.0], &crossing).expect("truncated");
        assert_eq!((limited[(0, 0)], limited[(1, 0)]), (-0.35, -3.0));
        let close = Mat::from_fn(2, 1, |i, _| [-(1.0 - 5e-13), -3.0][i]);
        let landed = g.limit_step(&[1.0, 0.0], &close).expect("landed");
        assert!(!g.any_truncated());
        assert_eq!(1.0 + landed[(0, 0)], 0.0);
    }
}

#[cfg(test)]
mod projected_gradient_tests {
    //! The projected gradient behind the `gtol` stop.

    use super::projected_gradient;

    const INF: f64 = f64::INFINITY;

    /// An outward gradient at a bound drops out, an inward one at a bound and
    /// any interior one stay.
    #[test]
    fn only_outward_gradients_at_a_bound_drop_out() {
        let bounds = [(0.0, INF), (-INF, 1.0), (0.0, 2.0), (0.0, INF)];
        let x = [0.0, 1.0, 0.0, 0.5];
        let g = [3.0, -4.0, -5.0, 6.0];
        assert_eq!(
            projected_gradient(&g, &x, &bounds),
            Some(vec![0.0, 0.0, -5.0, 6.0])
        );
    }

    /// Nothing held: `None`, so the caller keeps the raw gradient.
    #[test]
    fn nothing_held_gives_none() {
        let bounds = [(0.0, INF), (-INF, 1.0)];
        assert_eq!(projected_gradient(&[-3.0, 4.0], &[0.0, 1.0], &bounds), None);
        assert_eq!(projected_gradient(&[3.0, -4.0], &[0.5, 0.5], &bounds), None);
        assert_eq!(projected_gradient(&[3.0], &[0.0], &[(-INF, INF)]), None);
    }
}

#[cfg(test)]
mod floor_stall_tests {
    //! The converged stop for a trial rejected at the rounding floor.

    use super::{floor_gate, stalled_at_floor, FLOOR_STALL_CAP, FLOOR_STALL_EPS, FLOOR_STALL_GTOL};

    /// On a bound, stationary and below the rounding floor: converged.
    #[test]
    fn a_stationary_point_at_the_floor_stops() {
        assert!(stalled_at_floor(0.0, 1.0, 1e-8, 1e-8, true));
        assert!(stalled_at_floor(
            f64::EPSILON,
            2.0,
            FLOOR_STALL_GTOL * 1e-8,
            1e-8,
            true
        ));
        assert!(stalled_at_floor(-0.0, 2.0, 0.0, 1e-8, true));
    }

    /// Each gate alone keeps the run going: no parameter on a bound, a cosine
    /// above the gate (a wrong model), a reduction the cost can still
    /// resolve, or a negative or NaN model reduction (an uphill applied step).
    #[test]
    fn each_gate_alone_does_not_stop() {
        let floor = FLOOR_STALL_EPS * f64::EPSILON;
        assert!(!stalled_at_floor(0.0, 1.0, 0.0, 1e-8, false));
        assert!(!stalled_at_floor(-1e-300, 1.0, 0.0, 1e-8, true));
        assert!(!stalled_at_floor(-1.0, 2.0, 0.0, 1e-8, true));
        assert!(!stalled_at_floor(f64::NAN, 2.0, 0.0, 1e-8, true));
        assert!(!stalled_at_floor(
            0.0,
            1.0,
            1.01 * FLOOR_STALL_GTOL * 1e-8,
            1e-8,
            true
        ));
        assert!(!stalled_at_floor(0.0, 1.0, 0.81, 1e-8, true));
        assert!(!stalled_at_floor(2.0 * floor, 1.0, 0.0, 1e-8, true));
        assert!(stalled_at_floor(floor, 1.0, 0.0, 1e-8, true));
    }

    /// The gate is ten times `gtol`, capped at 1e-2 unless `gtol` is larger.
    #[test]
    fn the_gate_is_capped_for_a_loose_tolerance() {
        assert_eq!(floor_gate(1e-8), FLOOR_STALL_GTOL * 1e-8);
        assert_eq!(floor_gate(1e-3), FLOOR_STALL_CAP);
        assert_eq!(floor_gate(0.1), 0.1);
        assert_eq!(floor_gate(0.5), 0.5);
        assert!(!stalled_at_floor(0.0, 1.0, 0.81, 0.1, true));
        assert!(!stalled_at_floor(0.0, 1.0, 0.81, 0.5, true));
        assert!(stalled_at_floor(0.0, 1.0, 0.09, 0.1, true));
    }

    /// With `gtol = 0` only an exactly stationary point stops.
    #[test]
    fn gtol_zero_needs_exact_stationarity() {
        assert!(!stalled_at_floor(0.0, 1.0, 1e-300, 0.0, true));
        assert!(stalled_at_floor(0.0, 1.0, 0.0, 0.0, true));
    }
}

#[cfg(test)]
mod decrease_tests {
    //! The undamped decrease against the rounding of the cost.

    use faer::Mat;

    use super::decrease_is_rounding;

    /// The verdict for the column `(0, 0, a, b)` and the residuals
    /// `(0, 0, ½, ½)`. The leading zeros matter: the first unit vector, the
    /// direction a column divided to 0 leaves, then misses the residuals.
    fn verdict(a: f64, b: f64) -> bool {
        let j = Mat::from_fn(4, 1, |i, _| [0.0, 0.0, a, b][i]);
        let r = Mat::from_fn(4, 1, |i, _| [0.0, 0.0, 0.5, 0.5][i]);
        decrease_is_rounding(j.as_ref(), r.as_ref())
    }

    /// A column whose norm overflows keeps its direction: along it the cost
    /// can fall to 0. The same column in smaller units agrees, and one at a
    /// right angle to the residuals with a finite norm is at the minimum.
    #[test]
    fn a_column_norm_that_overflows_is_not_rounding() {
        assert!(!verdict(1.4e308, 1.4e308));
        assert!(!verdict(1.0, 1.0));
        assert!(verdict(1.0, -1.0));
    }
}

#[cfg(test)]
mod plain_trial_gate_tests {
    //! The gate of the fraction-to-boundary rule: the gain ratio of the plain
    //! projected trial.

    use faer::Mat;

    use super::{plain_trial_verdict, LinearModel};

    /// `J = 1`, `g = 1` at `p = 1`: the step to 0 has model reduction
    /// `1 − ½ = ½`. The cost at the start is `cost`, at the trial 0.
    fn gate(cost: f64, plain: (f64, Vec<f64>)) -> bool {
        let j = Mat::from_fn(1, 1, |_, _| 1.0);
        let g = Mat::from_fn(1, 1, |_, _| 1.0);
        plain_trial_verdict(&LinearModel::Rows(j), g.as_ref(), cost, &[1.0], plain).0
    }

    /// Accepted strictly above `ρ = 1e-4`, rejected at it and below.
    #[test]
    fn the_threshold_is_strict() {
        assert!(gate(0.5, (0.0, vec![0.0])));
        assert!(gate(2e-4 * 0.5, (0.0, vec![0.0])));
        assert!(!gate(1e-4 * 0.5, (0.0, vec![0.0])));
        assert!(!gate(0.5, (0.5, vec![0.0])));
        assert!(!gate(0.5, (0.6, vec![0.0])));
    }

    /// A non-finite trial cost, an applied step of zero length, an applied step
    /// whose model reduction is exactly `+0` (`s = −2`: `2 − 2`), an uphill
    /// model and a NaN model all reject, whatever the trial cost.
    #[test]
    fn a_trial_without_a_positive_model_reduction_rejects() {
        assert!(!gate(0.5, (f64::NAN, vec![0.0])), "non-finite trial cost");
        assert!(
            !gate(0.5, (f64::INFINITY, vec![0.0])),
            "infinite trial cost"
        );
        assert!(!gate(0.5, (0.0, vec![1.0])));
        assert!(!gate(0.5, (0.0, vec![-1.0])), "model reduction exactly +0");
        let j = Mat::from_fn(1, 1, |_, _| 1.0);
        let uphill = Mat::from_fn(1, 1, |_, _| -1.0);
        assert!(
            !plain_trial_verdict(
                &LinearModel::Rows(j),
                uphill.as_ref(),
                0.5,
                &[1.0],
                (0.0, vec![0.0])
            )
            .0
        );
        let nan = Mat::from_fn(1, 1, |_, _| f64::NAN);
        assert!(
            !plain_trial_verdict(
                &LinearModel::Rows(nan),
                uphill.as_ref(),
                0.5,
                &[1.0],
                (0.0, vec![0.0])
            )
            .0
        );
    }

    /// The ratio is taken on the applied step: the same trial cost judged
    /// against a shorter applied step (`p = 0.5`, reduction `½ − ⅛`) gives
    /// a larger ratio.
    #[test]
    fn the_ratio_uses_the_applied_step() {
        let cost = 1e-4 * 0.5;
        assert!(!gate(cost, (0.0, vec![0.0])));
        assert!(gate(cost, (0.0, vec![0.5])));
    }
}
