//! IRLS — Iteratively Reweighted Least Squares for robust fitting.
//!
//! Wraps the existing LM solver in an outer loop that reweights residuals
//! using a robust loss function (Huber, Bisquare, or Cauchy) to down-weight
//! outlier points.  Each outer iteration:
//!   1. Run LM on the current weighted problem, warm-started from the most
//!      recent **successful** outer pass's fitted parameter values (pass 1, and
//!      every pass until one succeeds, starts from the graph's initial values).
//!      Only free parameter *values* carry over — bounds, fixed parameters and
//!      expression-tied parameters are untouched.
//!   2. Compute standardised residuals `u_i`: the residual over its noise level, which
//!      is its σ times a robust scale of `r/σ` over all datasets with σ, or a
//!      robust scale of the raw residuals `obs − pred` without σ. The scales are MAD
//!      (median absolute deviation) scales; [`crate::robust_noise`] has the table.
//!   3. Update per-point weights `w_i = ψ(u_i) / u_i` (IRLS weight formula).
//!   4. Repeat until weights converge or `max_outer_iter` is reached.
//!
//! The end point is a success only if it is stationary at the weights of its
//! own residuals, not merely at the weights the last pass was solved with (see
//! "Success" on [`solve_irls`]).
//!
//! Reference: Holland & Welsch (1977), Fox & Weisberg (2002).

use spectrafit_types::{
    CoreError, FitGraphSpec, FitOptionsSpec, FitResultSpec, MeasurementSpec, NoiseModel,
    StationaritySpec, TerminationKind,
};

use crate::dispatch::{fit_irls_pass, start_failure};
use crate::error::SolverError;
use crate::noise_scale::{spare_points, uncertain, withhold, Misfit, MAX_PASSES, MIN_SPARE_POINTS};
use crate::postfit::EndPoint;
use crate::rejecting_tie::Fitted;
use crate::robust_noise::{self, given_scale_floor, ScaleLoop};

/// Default IRLS outer-iteration cap used by the `solver="irls"` dispatch path.
///
/// Named per this crate's own convention for comparable tunables (see
/// `postfit::apply_postfit_guards`'s `OFF_DOMAIN_R2_FLOOR`)
/// instead of a bare literal at the call site.
///
/// Why 100: on 504 fits of a measured spectrum from random starts, 324 were
/// stationary successes with 20 passes and 493 with 100; 200 added two in a
/// replay of the loop. The loop stops as soon as the weights settle, so fits
/// that settled within 20 passes cost and return the same.
pub(crate) const DEFAULT_MAX_OUTER_ITER: usize = 100;

/// Default IRLS weight-convergence tolerance used by the `solver="irls"`
/// dispatch path: the outer loop stops once `max_i |w_i − w_i^prev| <` this.
///
/// This is a tolerance on the *weights*, not on the cost, so it is deliberately
/// independent of `FitOptionsSpec::tolerance` (the LM `ftol`/`xtol`/`gtol`,
/// 1e-12 by default). IRLS weights are `O(1)` quantities bounded by 1, and the
/// Holland & Welsch (1977) formulation treats the reweighting as converged once
/// they stop moving at the 1e-4 level; demanding 1e-8 on them just burns extra
/// outer passes chasing digits the robust weights do not carry. Dispatch used
/// to pass `options.tolerance` here, which coupled the two.
pub(crate) const DEFAULT_TOL_WEIGHTS: f64 = 1e-4;

/// Smallest robust scale of a fit without σ, relative to the spread of the
/// data, `max y − min y` (see [`scale_floor`]). It is both the numerical
/// floor of the scale that standardises the residuals for the weights
/// ([`RobustLoss::scale`]) and the first of the two exact-fit tests: a MAD
/// scale at or below it means the robust scale has vanished against the
/// data ([`RobustTerms::collapsed`]). Relative to the spread, not to
/// `max |y|`, so that neither a constant offset nor a common factor of the
/// data changes the weights, the fit, its standard errors or the decision to
/// withhold them.
pub(crate) const RELATIVE_SCALE_FLOOR: f64 = 1e-12;

/// The second exact-fit test of a fit without σ: the robust scale has
/// vanished against the residuals when the MAD scale of the final residuals
/// is at most this fraction of their root mean square,
/// `RMS = sqrt(mean r_i²)` over the points of the fit
/// ([`RobustTerms::collapsed`]).
///
/// The first test, the MAD scale against the floor [`RELATIVE_SCALE_FLOOR`],
/// has no margin: the weights standardise the residuals by the MAD scale
/// clamped at that floor, so once the scale reaches it the weights stop
/// changing and the reweighting stops there, with the MAD scale at one to a
/// few times the floor. Low-count spectra fitted with a free background do
/// this: with more than half of the channels at 0 the robust fit pulls the
/// background to 0, more than half of the residuals become negligible, and
/// the MAD scale follows the background down to the floor and lands on
/// either side of it. On those fits the scale is no property of the data
/// either, and Huber's covariance, proportional to it, came out about 1e-10
/// of the true spread of the estimates.
///
/// The ratio of the MAD scale to the RMS separates them: it is a ratio of two
/// scales of the same residuals, so it is free of the scale and of any offset
/// of the data. Why 1e-6 (the ratio measured on fits whose values this test
/// does not change):
///
/// - Exact fits: low-count Poisson spectra with more than half of the
///   channels at 0 (a Gaussian of 3, 10 or 50 counts at the peak on a
///   background of 0 to 0.2 counts per channel, the background free or
///   bounded at 0, Huber, bisquare and Cauchy; 27 000 fits). At backgrounds
///   up to 0.05 counts per channel the ratio was at most 2.6e-7, and on a first
///   sample of them (10 counts, background 0 or 0.05) at most 3.2e-8.
/// - Fits that are not exact but heavily contaminated: at least 2.9e-4 with
///   45 % gross outliers at ±1e4 noise SD, at least 2.3e-2 with 30 %
///   one-sided outliers. Counts with fewer than half of the channels at 0:
///   at least 0.39. Gaussian noise alone: about 1.
///
/// 1e-6 is close to the logarithmic middle of the gap between 3.2e-8 and
/// 2.9e-4, four times above the largest exact fit at backgrounds up to 0.05
/// and 290 times below the smallest contaminated fit.
///
/// Known limit: Huber (`irls`) at about 0.2 background counts per channel.
/// There the background halves with each reweighting pass, and some fits stop
/// before it has vanished. With the cap of 100 passes, 10 of those 1 800 fits
/// (none of the other 25 200) stayed above 1e-6, at up to 1e-4, and are
/// released with standard errors far below the true spread; 6 of the 10 report
/// success. With a cap of 20 passes it was 111 of the 27 000.
///
/// Residuals that are all exactly 0 have RMS 0 and MAD scale 0, and `0 ≤ 0`
/// counts as collapsed: an exactly fitted data set is withheld by this test
/// too, not only by the floor.
pub(crate) const EXACT_FIT_SCALE_RATIO: f64 = 1e-6;

/// Smallest weight folded into σ: a bisquare weight of 0 would otherwise need
/// an infinite `σ/√w`.
const WEIGHT_FLOOR: f64 = 1e-12;

// ---------------------------------------------------------------------------
// Public types
// ---------------------------------------------------------------------------

/// Robust weight function used by the IRLS outer loop.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WeightFn {
    /// Huber loss with tuning constant `k` (default: 1.345).
    ///
    /// `w(r) = 1` when `|r| ≤ k`, else `w(r) = k / |r|`.
    Huber(f64),
    /// Tukey bisquare (biweight) with tuning constant `c` (default: 4.685).
    ///
    /// `w(r) = (1 − (r/c)²)²` when `|r| ≤ c`, else `w(r) = 0`.
    Bisquare(f64),
    /// Cauchy loss with scale parameter `γ` (default: 2.385).
    ///
    /// `w(r) = 1 / (1 + (r/γ)²)`.
    Cauchy(f64),
}

impl Default for WeightFn {
    fn default() -> Self {
        WeightFn::Huber(1.345)
    }
}

impl WeightFn {
    /// `ψ(u) = w(u)·u`, the derivative of the robust loss at the standardised
    /// residual `u`: `u` clamped to `±k` (Huber), `u·(1 − (u/c)²)²` inside
    /// `±c` and 0 outside (bisquare), `u/(1 + (u/γ)²)` (Cauchy). All three
    /// are bounded; an infinite `u` gives the limit (`±k`, 0, 0).
    pub fn psi(&self, u: f64) -> f64 {
        match *self {
            WeightFn::Huber(k) => u.clamp(-k, k),
            WeightFn::Bisquare(c) => {
                if u.abs() >= c {
                    0.0
                } else {
                    let t = 1.0 - (u / c) * (u / c);
                    u * t * t
                }
            }
            WeightFn::Cauchy(_) => {
                if u.is_infinite() {
                    0.0
                } else {
                    u * self.weight(u)
                }
            }
        }
    }

    /// `ψ'(u)`, the derivative of [`psi`](Self::psi): 1 inside `±k` and 0
    /// outside (Huber), `(1 − t)(1 − 5t)` with `t = (u/c)²` inside `±c` and 0
    /// outside (bisquare), `(1 − t)/(1 + t)²` with `t = (u/γ)²` (Cauchy, 0
    /// in the limit of infinite `t`). The bisquare and Cauchy `ψ'` are
    /// negative in the tails, where `ψ` descends.
    pub fn psi_prime(&self, u: f64) -> f64 {
        match *self {
            WeightFn::Huber(k) => {
                if u.abs() <= k {
                    1.0
                } else {
                    0.0
                }
            }
            WeightFn::Bisquare(c) => {
                if u.abs() >= c {
                    0.0
                } else {
                    let t = (u / c) * (u / c);
                    (1.0 - t) * (1.0 - 5.0 * t)
                }
            }
            WeightFn::Cauchy(gamma) => {
                let t = (u / gamma) * (u / gamma);
                if t.is_infinite() {
                    0.0
                } else {
                    (1.0 - t) / ((1.0 + t) * (1.0 + t))
                }
            }
        }
    }

    /// Compute the IRLS weight for a single standardised residual `r`.
    #[inline]
    pub fn weight(&self, r: f64) -> f64 {
        match *self {
            WeightFn::Huber(k) => {
                let ar = r.abs();
                if ar <= k {
                    1.0
                } else {
                    k / ar
                }
            }
            WeightFn::Bisquare(c) => {
                let rc = r / c;
                if rc.abs() >= 1.0 {
                    0.0
                } else {
                    let t = 1.0 - rc * rc;
                    t * t
                }
            }
            WeightFn::Cauchy(gamma) => {
                let rg = r / gamma;
                1.0 / (1.0 + rg * rg)
            }
        }
    }
}

impl std::str::FromStr for WeightFn {
    type Err = SolverError;

    /// Parse a weight function from the string name stored in `FitOptionsSpec`.
    ///
    /// Recognised names: `"huber"`, `"bisquare"` (or `"biweight"`), `"cauchy"`.
    /// Any other name is rejected. Previously an unrecognised name silently
    /// fell back to Huber, masking typos (e.g. `"irls:buisquare"` silently
    /// ran Huber instead of Bisquare).
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "huber" => Ok(WeightFn::Huber(1.345)),
            "bisquare" | "biweight" => Ok(WeightFn::Bisquare(4.685)),
            "cauchy" => Ok(WeightFn::Cauchy(2.385)),
            other => Err(SolverError::UnrecognisedWeightFn(other.to_string())),
        }
    }
}

/// The robust loss of an `irls` fit without σ and the floor of its scale:
/// what the covariance of the final pass needs to form Huber's factor
/// (`NoiseScale::Robust` in the covariance module).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RobustLoss {
    /// The weight function, which fixes `ψ` and `ψ'`.
    pub(crate) weight_fn: WeightFn,
    /// Smallest scale used, in data units (see [`scale_floor`]); without σ
    /// also the threshold of the first exact-fit test of
    /// [`RobustTerms::collapsed`].
    pub(crate) scale_floor: f64,
}

impl RobustLoss {
    /// The robust scale of `residuals`: their MAD scale ([`mad_scale`]), at
    /// least [`scale_floor`](Self::scale_floor).
    pub(crate) fn scale(&self, residuals: &[f64]) -> f64 {
        mad_scale(residuals).max(self.scale_floor)
    }

    /// The weight of each residual at its robust scale ([`scale`](Self::scale)).
    pub(crate) fn weights(&self, residuals: &[f64]) -> Vec<f64> {
        let scale = self.scale(residuals);
        residuals
            .iter()
            .map(|r| self.weight_fn.weight(r / scale))
            .collect()
    }

    /// The robust scale, `ψ` and `ψ'` of `residuals` at `u_i = r_i/s`
    /// ([`RobustTerms`]). The sign convention of `residuals` (`y − ŷ` or
    /// `ŷ − y`) does not matter: `ψ` is odd, `ψ'` even, and the covariance
    /// uses `ψ²` and `ψ'` only.
    pub(crate) fn standardised(&self, residuals: &[f64]) -> RobustTerms {
        let mad = mad_scale(residuals);
        let scale = mad.max(self.scale_floor);
        let psi = residuals
            .iter()
            .map(|r| self.weight_fn.psi(r / scale))
            .collect();
        let psi_prime = residuals
            .iter()
            .map(|r| self.weight_fn.psi_prime(r / scale))
            .collect();
        RobustTerms {
            scale,
            psi,
            psi_prime,
            collapsed: mad <= self.scale_floor || mad <= EXACT_FIT_SCALE_RATIO * rms(residuals),
        }
    }
}

/// Root mean square `sqrt(mean r_i²)` of `residuals`, 0 when there are none
/// or all are 0. The residuals are divided by the largest `|r_i|` before
/// squaring, so neither huge nor tiny residuals overflow or underflow; any
/// non-finite residual makes it NaN, and a NaN never counts as collapsed.
pub(crate) fn rms(residuals: &[f64]) -> f64 {
    let big = residuals.iter().fold(0.0_f64, |m, r| m.max(r.abs()));
    if big == 0.0 {
        return 0.0;
    }
    let mean_sq = residuals.iter().map(|r| (r / big).powi(2)).sum::<f64>() / residuals.len() as f64;
    big * mean_sq.sqrt()
}

/// What Huber's covariance needs from the residuals of an `irls` fit
/// without σ, from [`RobustLoss::standardised`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RobustTerms {
    /// The robust scale `s` ([`RobustLoss::scale`]), in data units.
    pub(crate) scale: f64,
    /// `ψ(r_i/s)`, one per point.
    pub(crate) psi: Vec<f64>,
    /// `ψ'(r_i/s)`, one per point.
    pub(crate) psi_prime: Vec<f64>,
    /// Whether the robust scale collapsed. This is the exact-fit property of
    /// robust regression (Rousseeuw and Leroy, *Robust Regression and Outlier
    /// Detection*, Wiley 1987): when more than half of the points lie on the
    /// fitted model, the robust scale is zero and the fit is exact. Without σ
    /// it is detected by either of two tests on the MAD scale of the final
    /// residuals:
    ///
    /// - it is at or below the floor, `1e-12·(max y − min y)`: the scale
    ///   vanishes against the spread of `y`. This covers residuals that are
    ///   zero in double precision, at rounding level, or negligible against
    ///   the data (the tails of background-free counts);
    /// - it is at most `1e-6` times the RMS of the same residuals
    ///   ([`EXACT_FIT_SCALE_RATIO`]): the scale vanishes against the residuals
    ///   themselves. This covers fits whose scale stopped just above the floor,
    ///   such as low-count spectra with a free background, and is free of the
    ///   scale and offset of the data. All-zero residuals (RMS 0) collapse.
    ///
    /// The scale is then the floor or near it, not a property of the data,
    /// and every residual that carries information is an outlier of it;
    /// Huber's covariance, which is proportional to the scale, would be too
    /// small by as much as the scale is below the true scatter, so no
    /// standard error may be reported.
    pub(crate) collapsed: bool,
}

/// [`RELATIVE_SCALE_FLOOR`] times the spread `max y − min y` of the finite
/// `y` of `datasets`, at least the smallest normal number.
///
/// Constant data (`max y = min y`, or no finite `y`) have spread 0, so the
/// floor is the smallest normal number: it only keeps `r/s` from being
/// `0/0`, and the scale collapses only when the MAD scale is itself below
/// it, which in practice means that more than half of the residuals are
/// exactly zero (a constant model reproducing constant data).
fn scale_floor(datasets: &[MeasurementSpec]) -> f64 {
    let (lo, hi) = datasets
        .iter()
        .flat_map(|ds| ds.y.iter())
        .filter(|y| y.is_finite())
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &y| {
            (lo.min(y), hi.max(y))
        });
    // Half the spread cannot overflow, and halving and doubling are exact
    // (above the subnormal range, where the result is the smallest normal
    // number anyway), so this is `1e-12·(hi − lo)` to the same bits. With no
    // finite `y` the fold leaves `lo = +∞` and `hi = −∞`: the half spread is
    // `−∞`, and the `max` gives the smallest normal number.
    let half_spread = 0.5 * hi - 0.5 * lo;
    (2.0 * RELATIVE_SCALE_FLOOR * half_spread).max(f64::MIN_POSITIVE)
}

/// The loss of `weight_fn` for `datasets`, with the smallest scale of their residuals: of `r` without σ on any of
/// them, else of `r/σ`.
pub(crate) fn loss_of(weight_fn: WeightFn, datasets: &[MeasurementSpec]) -> RobustLoss {
    let without_sigma = datasets.iter().all(|ds| ds.sigma.is_none());
    RobustLoss {
        weight_fn,
        scale_floor: if without_sigma {
            scale_floor(datasets)
        } else {
            given_scale_floor(datasets)
        },
    }
}

// ---------------------------------------------------------------------------
// Solver entry point
// ---------------------------------------------------------------------------

/// Run IRLS on `graph` against `datasets`.
///
/// The solver wraps the standard LM solver in an outer reweighting loop.
/// Per-point weights are folded into each dataset's `sigma` field as
/// `σ_eff_i = σ_i / sqrt(w_i)`, so the existing weighted LM path handles
/// the rest without modification. Each outer pass after the first is
/// **warm-started**: the LM solve begins at the fitted free parameter values of
/// the most recent pass that *succeeded* (bounds, fixed parameters and
/// expression-tied parameters are left exactly as the caller wrote them). The
/// robust scale used to standardise residuals before computing weights is the
/// MAD of `(obs − pred)/σ` with σ and of `obs − pred` without, floored at 1e-12 of
/// the range of `y`, with σ in units of the median σ of the dataset. Neither the fit nor
/// its errors depend on the units of a dataset that has σ or a scale of its own. Datasets
/// without σ on one common scale need the same units.
///
/// # A noise level for each dataset without σ
/// With σ on some datasets only, or with `noise_scale="per_dataset"` and no σ, each dataset without σ
/// gets a robust scale of its own, updated with the weights in every pass
/// ([`crate::robust_noise`]). `max_outer_iter` does not limit these passes: the loop ends when
/// weights and scales have both settled, or at the limits of [`crate::noise_scale`], and then without
/// success and without errors.
///
/// # Covariance
/// With σ on every dataset the covariance is that of the final weighted pass,
/// `(J_wᵀ J_w)⁻¹` with `J_w[i,:] = J[i,:]·√w_i/σ_i`: the σ are the noise. With a scale per dataset
/// it is that of an M-estimator with several sources of noise ([`crate::robust_noise`]).
///
/// With one scale for all datasets the covariance of an M-estimator is Huber's,
/// `K²·s²·[Σψ(u_i)²/(n − h − r)] / [Σψ'(u_i)/n]²·(JᵀJ)⁻¹` with the
/// unweighted Jacobian `J`, the robust scale `s` and `u_i = (y_i − ŷ_i)/s` at
/// the solution (Huber, *Robust Statistics*, Wiley 1981, §7.6; Street,
/// Carroll and Ruppert, Am. Stat. 42, 152–154, 1988; see
/// `NoiseScale::Robust` in the covariance module). It is in data units and
/// scales with the data; when every residual lies where `ψ(u) = u` it is the
/// covariance of `lm` without σ. When the fit is exact in the sense of
/// Rousseeuw and Leroy (1987), detected as the MAD scale at or below
/// `1e-12·(max y − min y)` (more than half of the residuals negligible
/// against the spread of the data, as for background-free counts or
/// noise-free data) or at most `1e-6` times the RMS of the final residuals
/// (the scale vanishing against the residuals, as for low-count spectra with
/// a free background; see [`EXACT_FIT_SCALE_RATIO`]), no covariance and no
/// standard error is reported and the result warns
/// `covariance_ill_conditioned` with an exact-fit message. The
/// weighted-least-squares covariance of the final pass would instead take
/// `1/√w_i` as the noise in absolute units, which is the noise only for data
/// whose scatter happens to be 1.
///
/// # Warm-start gating
/// Only a pass whose LM result reports `success == true` may become the next
/// pass's starting point. A pass that stopped on `max_iterations`, hit a
/// `numerical_error`, or was downgraded by a post-fit guard leaves
/// `parameters` at wherever the solve stalled; seeding from that point would
/// propagate the stall into every later pass and can leave the loop worse off
/// than a cold start. On a failed pass the previous warm-start point is kept
/// unchanged, and if no pass has succeeded yet the next pass restarts from the
/// caller's original `graph`.
///
/// # Success
/// A pass ends stationary for the weights it was solved with. The robust
/// problem is solved only where that also holds for the weights the end point's
/// own residuals give, the weights the next pass would use. The returned
/// `success` therefore needs the last pass's success and, at those recomputed
/// weights, the stationarity test every other solver passes (tolerance 1e-6,
/// the same rules at a bound, outside the box and at zero residual). The
/// result's `stationarity` is that measurement. `termination` and `message`
/// stay those of the last pass, so a refused fit reads `success == false` and
/// `stationarity.stationary == false` next to, for example, `converged_ftol`.
///
/// When `max_outer_iter` ends the loop before the weights settle, the end point
/// of the pass before the last must pass the same test, so a loop that
/// alternates between two end points gets the same verdict whichever of them it
/// stops on. A converging loop can fail this only because the earlier point was
/// not there yet. If it is the only one that refuses, one more pass starts from
/// the last end point, and the fit is a success when that pass succeeds and ends
/// stationary too; a two-cycle with one refused end point returns to it there
/// and stays refused. That pass only decides the verdict: the parameters,
/// covariance and counters are those of the last pass inside the cap.
///
/// Two stationary end points in a row do not prove convergence. The measure is
/// relative to the weighted RSS, so points the parameters cannot affect can
/// hide a cycle, and a slow drift can stay below the tolerance for many passes.
///
/// If either end point refuses the fit, `stationarity` reports the larger
/// measure of those that refuse (see [`robust_verdict`]). Only the measure of
/// the earlier point counts: whether its pass met a convergence test does not.
///
/// The last pass can also refuse the fit by itself: it ran out of budget, a
/// post-fit guard fired, or its end point was not stationary at the weights it
/// was solved with. `stationarity` still reports the recomputed weights then,
/// so `stationary == true` can stand next to `success == false`, also with a
/// converged `termination`. That happens when the two measures fall on
/// different sides of the tolerance.
///
/// A bisquare weight of 0 counts as 1e-12 here, as in the passes. A component
/// that lies on rejected points alone is held in place by that floor, so such a
/// fit can be stationary here although its tail would still move it at weights
/// of exactly 0.
///
/// A later pass that cannot start, because a tie cannot be evaluated at the
/// warm start as the solver installs it, ends the loop: the result of the pass
/// before it is returned with `success == false`, `termination` a numerical
/// error, and a `tie_evaluation_failed` message that names the tie. The same
/// holds, with `invalid_scale`, for a warm start that is infinite in the units
/// of its scale. A first pass that cannot start is an error.
///
/// # Returned counters
/// The returned [`FitResultSpec`] is the **final** outer pass's LM result, so
/// `n_iter`, `n_func_evals` and `n_jac_evals` are that last pass's counts, not
/// totals summed over the outer loop. The same is true of `cost_history`,
/// `gradient_norm_history` and `params_history`: each is the final pass's
/// trajectory only, and — per the warm-start gating above — index 0 of each
/// is the **warm-start point** (the previous successful pass's solution),
/// not the caller's original initial guess. `init_fit` is the one exception:
/// it is restored from pass 1 so it keeps describing the caller's original
/// starting point rather than the point the final pass warm-started from.
///
/// # Arguments
/// * `graph`    — model DAG.
/// * `datasets` — one or more measurement datasets.
/// * `options`  — fit options; `solver` field should be `"irls"`.
/// * `weight_fn` — robust weight function.
/// * `max_outer_iter` — maximum IRLS outer iterations (default [`DEFAULT_MAX_OUTER_ITER`]), without
///   effect on a fit that estimates a scale per dataset.
/// * `tol_weights` — convergence threshold on max weight change; as dispatched
///   from `solver::dispatch`'s `dispatch_solver`, this is
///   [`DEFAULT_TOL_WEIGHTS`] (1e-4), independent of the LM cost tolerance
///   `options.tolerance`.
///
/// # Budget
/// The passes share `options.budget`: each gets what the ones before it left. When nothing is
/// left before the weights settled, the fit ends as `budget_exhausted` without success.
///
/// # Errors
/// Returns [`CoreError`] when the inner LM fit ([`fit_irls_pass`]) fails on any
/// outer pass, except for a later one that cannot start (see "Success"), when a dataset without σ
/// gives no scale (`too_few_spare_points`, `exact_fit`), or (defensively; `max_outer_iter.max(1)` means the loop always
/// runs at least once) `SolverError::IrlsFailure` if the loop somehow
/// completes zero iterations.
pub fn solve_irls(
    graph: &FitGraphSpec,
    datasets: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
    weight_fn: WeightFn,
    max_outer_iter: usize,
    tol_weights: f64,
) -> Result<Fitted, CoreError> {
    solve_irls_traced(
        graph,
        datasets,
        options,
        weight_fn,
        max_outer_iter,
        tol_weights,
    )
    .map(|run| run.result)
}

/// One completed IRLS run: the fit result plus the outer-pass count.
///
/// The pass count is not part of [`FitResultSpec`] (it is IRLS-specific and
/// nothing downstream consumes it), but it is the only observable that
/// distinguishes a warm-started outer loop from a cold-started one, so it is
/// surfaced here for [`solve_irls_traced`]'s in-crate callers and tests.
pub(crate) struct IrlsRun {
    /// The final outer pass's LM result.
    pub(crate) result: Fitted,
    /// Number of outer reweighting passes executed (≥ 1), without the pass that
    /// may confirm an end point at the cap.
    ///
    /// Read only by this crate's tests today — production callers go through
    /// [`solve_irls`], which drops it. Annotated rather than made a
    /// `#[cfg(test)]` field so the struct has one shape in both builds.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) n_outer_passes: usize,
    /// Starting point handed to each outer pass's LM solve, one entry per
    /// executed pass, as produced by [`start_point_snapshot`].
    ///
    /// This is the only observable that distinguishes "pass `k` warm-started
    /// from pass `k−1`" from "pass `k` restarted from the caller's graph",
    /// which is what the warm-start gating rule documented on [`solve_irls`]
    /// turns on. Same read-only-in-tests status (and same one-shape-in-both-
    /// builds reasoning) as [`n_outer_passes`](Self::n_outer_passes); the
    /// recording cost is one sorted `Vec<f64>` of the graph's parameter values
    /// per outer pass, bounded by `max_outer_iter`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) pass_start_values: Vec<Vec<f64>>,
}

/// [`solve_irls`] with the outer-pass count surfaced — see [`IrlsRun`].
///
/// # Errors
/// Same as [`solve_irls`].
pub(crate) fn solve_irls_traced(
    graph: &FitGraphSpec,
    datasets: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
    weight_fn: WeightFn,
    max_outer_iter: usize,
    tol_weights: f64,
) -> Result<IrlsRun, CoreError> {
    solve_irls_with(
        graph,
        datasets,
        options,
        weight_fn,
        max_outer_iter,
        tol_weights,
        fit_irls_pass,
    )
}

/// [`solve_irls_traced`] with the passes of its loop solved by `pass`, which
/// has the arguments of [`fit_irls_pass`].
///
/// # Errors
/// Same as [`solve_irls`].
fn solve_irls_with(
    graph: &FitGraphSpec,
    datasets: Vec<MeasurementSpec>,
    options: &FitOptionsSpec,
    weight_fn: WeightFn,
    max_outer_iter: usize,
    tol_weights: f64,
    pass: impl Fn(
        &FitGraphSpec,
        &[MeasurementSpec],
        &[MeasurementSpec],
        &NoiseModel,
        &FitOptionsSpec,
        Option<RobustLoss>,
    ) -> Result<(Fitted, EndPoint), CoreError>,
) -> Result<IrlsRun, CoreError> {
    let n_total: usize = datasets.iter().map(|ds| ds.y.len()).sum();
    let without_sigma = datasets.iter().all(|ds| ds.sigma.is_none());
    let loss = loss_of(weight_fn, &datasets);

    let mut scaling = ScaleLoop::start(&datasets, options);
    let common = NoiseModel::of(&datasets);
    let mut noise = scaling.as_ref().map_or(common, |s| s.noise.clone());

    // Initialise IRLS weights to 1 (unweighted first pass).
    let mut irls_weights: Vec<f64> = vec![1.0; n_total];

    let mut last: Option<(Fitted, ReweightedEnd)> = None;
    // The end point of the pass before `last`, kept only while the weights
    // have not settled (see "Success" on `solve_irls`).
    let mut earlier: Option<ReweightedEnd> = None;
    let mut prev_weights = irls_weights.clone();
    let mut n_outer_passes = 0usize;
    let mut pass_start_values: Vec<Vec<f64>> = Vec::new();
    // Pass 1 starts from the caller's graph; every later pass starts from the
    // most recent SUCCESSFUL pass's fitted values (warm start). Stays `None`
    // until some pass succeeds, so a run whose passes all fail is a cold start
    // every time rather than a chain of stalled points.
    let mut warm_graph: Option<FitGraphSpec> = None;
    // `init_fit` must describe the ORIGINAL starting point (the user's initial
    // parameter values), not the point the final pass warm-started from — so
    // capture pass 1's and stamp it onto the returned result below. It is the
    // only initial-point-derived field on `FitResultSpec`.
    let mut original_init_fit: Option<Vec<f64>> = None;
    // All passes share the budget of the request: each gets what the ones before it left.
    let mut options = options.clone();
    let mut over_budget = false;
    let mut unsettled = false;

    let huber = (without_sigma || scaling.is_some()).then_some(loss);
    let cap = if scaling.is_some() {
        MAX_PASSES
    } else {
        max_outer_iter.max(1)
    };
    // Why the scales have not settled, while they have not.
    let mut moving = scaling.is_some().then_some("still moved after");
    for _outer in 0..cap {
        n_outer_passes += 1;
        // Build sigma-adjusted datasets from current IRLS weights.
        let weighted_datasets = apply_irls_weights(&datasets, &noise, &irls_weights);

        // Run LM on the weighted problem, from the warm-started point if we
        // have one.
        let pass_graph = warm_graph.as_ref().unwrap_or(graph);
        pass_start_values.push(start_point_snapshot(pass_graph));
        let solved = pass(
            pass_graph,
            &weighted_datasets,
            &datasets,
            &noise,
            &options,
            huber,
        );
        let (mut fit, end_point) = match (solved, last.as_mut()) {
            (Ok(solved), _) => solved,
            (Err(e), Some((kept, _))) => {
                let Some(reason) = start_failure(&e) else {
                    return Err(e);
                };
                end_without_next_pass(kept, e.kind(), reason);
                break;
            }
            (Err(e), None) => return Err(e),
        };
        if original_init_fit.is_none() {
            original_init_fit = Some(fit.init_fit.clone());
        }
        // Warm-start gate: only a successful pass may seed the next one. See
        // the "Warm-start gating" section on `solve_irls` — a failed pass's
        // `parameters` describe where the solve stalled, not a better starting
        // point, so on failure the previous seed (or the caller's graph) is
        // retried instead.
        if fit.success {
            warm_graph = Some(warm_started_graph(graph, &fit));
        }

        if let Some(budget) = options.budget {
            match budget.after(fit.n_func_evals.unwrap_or(u64::MAX), fit.n_iter) {
                Some(left) => options.budget = Some(left),
                None => over_budget = true,
            }
        }

        let mut scale_change = 0.0;
        let before = noise.clone();
        if let Some(scaling) = scaling.as_mut() {
            let Some(change) = scaling.advance(&datasets, &fit)? else {
                fit.init_fit = original_init_fit.unwrap_or_default();
                withhold(&mut fit, NOT_COMPUTABLE);
                return Ok(IrlsRun {
                    result: fit,
                    n_outer_passes,
                    pass_start_values,
                });
            };
            scale_change = change;
            noise = scaling.noise.clone();
        }
        // Update IRLS weights from current residuals.
        irls_weights = robust_noise::weights(&loss, &datasets, &noise, &fit.residuals);

        let max_delta = max_weight_change(&irls_weights, &prev_weights);
        // NaN weights: identical inputs would repeat this pass exactly, so it
        // is the result, as a failure.
        fit.success &= !max_delta.is_nan();
        let end = ReweightedEnd {
            end_point,
            row_factor: scaled_row_factors(
                row_factors(&irls_weights, &prev_weights),
                &datasets,
                &before,
                &noise,
            ),
        };
        let previous = last.replace((fit, end));
        if max_delta.is_nan() || (max_delta < tol_weights && scale_change <= 1.0) {
            moving = None;
            earlier = None;
            break;
        }
        earlier = previous.map(|(_, end)| end);
        prev_weights.clone_from(&irls_weights);
        if over_budget {
            unsettled = true;
            moving = moving.and(Some("used up the evaluations before"));
            break;
        }
        if let Some(scaling) = scaling.as_mut() {
            if scaling.is_spent() {
                moving = Some("used up the evaluations before");
                break;
            }
            if scaling.stalled(scale_change.max(max_delta / tol_weights)) {
                break;
            }
        }
    }

    let (mut result, end) =
        last.ok_or_else(|| SolverError::IrlsFailure("no iterations completed".into()))?;
    if unsettled {
        end_over_budget(&mut result);
    }
    if scaling.is_some() {
        end_with_scales(
            graph,
            &datasets,
            &loss,
            &noise,
            moving,
            n_outer_passes,
            &mut result,
        )?;
    }
    let last_record = end.stationarity();
    let mut earlier_record = earlier.and_then(ReweightedEnd::stationarity);
    // Only the earlier end point refuses the fit: one more pass from the last
    // one decides (see "Success" on `solve_irls`). Its values are not returned.
    let refuses = |r: &Option<StationaritySpec>| r.as_ref().is_some_and(|r| !r.stationary);
    if result.success
        && !refuses(&last_record)
        && refuses(&earlier_record)
        && confirmed_by_next_pass(
            warm_graph.as_ref().unwrap_or(graph),
            &datasets,
            &noise,
            &options,
            loss,
            huber,
            &irls_weights,
        )
    {
        earlier_record = None;
    }
    (result.success, result.stationarity) =
        robust_verdict(result.success, last_record, earlier_record);
    if let Some(init_fit) = original_init_fit {
        result.init_fit = init_fit;
    }
    Ok(IrlsRun {
        result,
        n_outer_passes,
        pass_start_values,
    })
}

// ---------------------------------------------------------------------------
// Private helpers
// ---------------------------------------------------------------------------

/// Mark `result` as the last one of a loop whose next pass could not start:
/// no success, since the weights had not settled, and a message that puts the
/// `kind` of the failure and its `reason` in front of its own.
fn end_without_next_pass(result: &mut FitResultSpec, kind: &str, reason: &str) {
    result.success = false;
    result.termination = Some(TerminationKind::NumericalError);
    result.message = format!("{kind}: {reason} of the next pass; {}", result.message);
}

/// Mark `result` as the last one of a loop whose budget ran out before the weights settled.
fn end_over_budget(result: &mut FitResultSpec) {
    result.success = false;
    result.termination = Some(TerminationKind::BudgetExhausted);
    result.message = format!(
        "the budget is used up before the robust weights settled; {}",
        result.message
    );
}

/// The end point of one pass together with what turns its weighting into that
/// of the weights its own residuals give. Kept unevaluated: only the last one or
/// two end points of a fit are measured.
struct ReweightedEnd {
    /// The end point at the weights the pass was solved with.
    end_point: EndPoint,
    /// Per point, [`row_factors`] from those weights to the recomputed ones.
    row_factor: Vec<f64>,
}

impl ReweightedEnd {
    /// The stationarity record at the recomputed weights, `None` without a
    /// free parameter.
    fn stationarity(self) -> Option<StationaritySpec> {
        self.end_point.reweighted(&self.row_factor).stationarity()
    }
}

/// Whether one more pass, from `graph` at `weights`, succeeds and ends
/// stationary at the weights its own residuals give. A pass that cannot be
/// solved confirms nothing.
fn confirmed_by_next_pass(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    noise: &NoiseModel,
    options: &FitOptionsSpec,
    loss: RobustLoss,
    robust: Option<RobustLoss>,
    weights: &[f64],
) -> bool {
    let weighted = apply_irls_weights(datasets, noise, weights);
    let Ok((fit, end_point)) = fit_irls_pass(graph, &weighted, datasets, noise, options, robust)
    else {
        return false;
    };
    let end = ReweightedEnd {
        end_point,
        row_factor: row_factors(
            &robust_noise::weights(&loss, datasets, noise, &fit.residuals),
            weights,
        ),
    };
    fit.success && end.stationarity().is_some_and(|r| r.stationary)
}

/// `√(w_new/w_old)` per point, both weights floored as in
/// [`apply_irls_weights`]: the ratio of the `1/σ_eff` a next pass would use to
/// the one this pass used. The caller's σ cancels.
fn row_factors(new: &[f64], old: &[f64]) -> Vec<f64> {
    new.iter()
        .zip(old)
        .map(|(&new, &old)| (new.max(WEIGHT_FLOOR) / old.max(WEIGHT_FLOOR)).sqrt())
        .collect()
}

/// `factors` for a fit with estimated scales: times the level of each point in the pass over the one its
/// residuals give, `before` over `after`. Unchanged for any other noise model.
fn scaled_row_factors(
    factors: Vec<f64>,
    datasets: &[MeasurementSpec],
    before: &NoiseModel,
    after: &NoiseModel,
) -> Vec<f64> {
    if !after.kind().has_estimated_scales() {
        return factors;
    }
    let levels = before
        .levels(datasets)
        .into_iter()
        .zip(after.levels(datasets));
    factors
        .iter()
        .zip(levels)
        .map(|(f, (before, after))| f * before / after)
        .collect()
}

/// The reason of a result from which no scale could be computed.
const NOT_COMPUTABLE: &str =
    "noise_scale_not_computable (the residuals or the Jacobian of a dataset \
     without sigma are too large or too small to compute with, or not finite)";

/// End a fit with estimated scales as [`crate::noise_scale::settle`] does: a dataset with fewer than
/// [`MIN_SPARE_POINTS`] spare points is refused, scales or weights that did not settle leave no
/// success and no standard error, and uncertain scales are named in a warning. `moving` says why
/// they did not settle after `passes` passes, `None` when they did.
///
/// Outliers raise χ² although the given σ are right, so the σ are judged by the square of the
/// robust scale of `r/σ`.
///
/// # Errors
/// [`InputError::TooFewSparePoints`](spectrafit_types::InputError::TooFewSparePoints).
fn end_with_scales(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
    loss: &RobustLoss,
    noise: &NoiseModel,
    moving: Option<&str>,
    passes: usize,
    result: &mut FitResultSpec,
) -> Result<(), CoreError> {
    if let Some(spare) = spare_points(result).find(|s| s.is_below(MIN_SPARE_POINTS)) {
        return Err(spare.too_few().into());
    }
    if let Some(moving) = moving {
        let reason = if moving.ends_with("before") {
            format!("noise_scale_not_settled ({passes} passes {moving} the noise scales and the robust weights settled)")
        } else {
            format!("noise_scale_not_settled (the noise scales or the robust weights {moving} {passes} passes)")
        };
        withhold(result, &reason);
    }
    let given = robust_noise::standardised(loss, datasets, noise, &result.residuals).given_scale;
    let misfit = Misfit {
        name: "the robust estimate of chi2",
        per_dof: given * given,
    };
    let warnings = uncertain(graph, result, &misfit);
    result.warnings.extend(warnings);
    Ok(())
}

/// The verdict of an `irls` fit and the stationarity record it reports.
///
/// `last` and `earlier` are the records of the last pass's end point and of the
/// one before it, each at the weights recomputed from its own residuals;
/// `earlier` is `None` when the weights settled, only one pass ran or one more
/// pass confirmed the last end point ([`confirmed_by_next_pass`]), and both
/// are `None` without a free parameter. The fit succeeds when the last pass did
/// and no given record refuses it:
///
/// | pass | last | earlier | success | record reported |
/// |---|---|---|---|---|
/// | ok | stationary | stationary or none | true | last |
/// | failed | stationary | stationary or none | false | last |
/// | any | not | stationary or none | false | last |
/// | any | stationary | not | false | earlier |
/// | any | not | not | false | the one with the larger measure |
///
/// A measure that could not be computed counts as the largest. The records are
/// returned whole, so `stationary` always agrees with the other fields, and the
/// rule is symmetric in the two records whenever one of them refuses.
fn robust_verdict(
    pass_success: bool,
    last: Option<StationaritySpec>,
    earlier: Option<StationaritySpec>,
) -> (bool, Option<StationaritySpec>) {
    let measure = |r: &StationaritySpec| r.gn_decrease_rel.unwrap_or(f64::INFINITY);
    let refusing = [&last, &earlier]
        .into_iter()
        .flatten()
        .filter(|record| !record.stationary)
        .max_by(|a, b| measure(a).total_cmp(&measure(b)))
        .cloned();
    match refusing {
        Some(record) => (false, Some(record)),
        None => (pass_success, last),
    }
}

/// The largest change `|w − w_prev|` between two weight vectors, NaN when
/// any weight is NaN.
///
/// A pass whose residuals are not finite (a model or a tie that cannot be
/// evaluated) gives NaN weights. `fold(0.0, f64::max)` skips NaN operands, so
/// such a pass read as a change of 0 and stopped the loop as converged. With
/// NaN here the loop stops on the unusable weights instead, and reports the
/// pass as failed: the weights of the next pass are undefined, and its inputs
/// would otherwise be those of the pass that just failed.
fn max_weight_change(weights: &[f64], previous: &[f64]) -> f64 {
    weights
        .iter()
        .zip(previous)
        .map(|(&w, &pw)| (w - pw).abs())
        .fold(0.0_f64, |m, d| {
            if d.is_nan() || m.is_nan() {
                f64::NAN
            } else {
                m.max(d)
            }
        })
}

/// Every parameter `value` in `graph`, ordered by `"node_id.param_name"` — the
/// starting point a single IRLS outer pass hands to LM, in a form two passes
/// can be compared in.
///
/// The sort is load-bearing: `ModelNodeSpec::parameters` is a `HashMap`, so
/// without it the same graph could snapshot to two differently-ordered vectors
/// and "did this pass start where the last one did?" would be unanswerable.
/// Fixed parameters are included; they never move, so they cost nothing and
/// keep the snapshot a straight description of the graph.
fn start_point_snapshot(graph: &FitGraphSpec) -> Vec<f64> {
    let mut keyed: Vec<(String, f64)> = graph
        .parameter_sets()
        .flat_map(|(id, parameters)| {
            parameters
                .iter()
                .map(move |(pname, pspec)| (format!("{id}.{pname}"), pspec.value))
        })
        .collect();
    keyed.sort_by(|a, b| a.0.cmp(&b.0));
    keyed.into_iter().map(|(_, value)| value).collect()
}

/// Clone `graph` and seed each **free** parameter's `value` with the value the
/// previous IRLS outer pass fitted for it, so the next pass's LM solve starts
/// where the last one finished instead of at the user's initial guess.
///
/// Only ever called for a pass whose fit reported `success == true` — the
/// caller ([`solve_irls_traced`]) gates it, because a failed pass's
/// `fit.parameters` record where the solve stalled rather than a better guess.
///
/// Deliberately narrower than `global::seed_refined_graph`, which also tightens
/// infinite bounds to the DE search box: bounds are the user's contract and an
/// IRLS reweighting is not a reason to narrow them. Fixed (`vary == false`) and
/// expression-constrained parameters are skipped — their values are not the
/// solver's to choose — as are non-finite fitted values, which would poison the
/// next pass's starting point.
fn warm_started_graph(graph: &FitGraphSpec, fit: &FitResultSpec) -> FitGraphSpec {
    let tied: std::collections::HashSet<(&str, &str)> = graph
        .expr_edges
        .iter()
        .map(|e| (e.target_node.as_str(), e.target_param.as_str()))
        .collect();
    let mut next = graph.clone();
    for (id, parameters) in next.parameter_sets_mut() {
        for (pname, pspec) in parameters {
            if !pspec.vary || pspec.expr.is_some() || tied.contains(&(id, pname.as_str())) {
                continue;
            }
            let key = format!("{id}.{pname}");
            if let Some(fitted) = fit.parameters.get(&key) {
                if fitted.value.is_finite() {
                    pspec.value = fitted.value;
                }
            }
        }
    }
    next
}

/// Fold IRLS weights into each dataset's `sigma` field.
///
/// `σ_eff_i = σ_i / sqrt(w_i)` so the LM solver minimises the re-weighted
/// sum-of-squares `Σ w_i · r_i²` via the standard weighted path. `σ_i` is the level of `noise`: the given
/// σ, else the scale of the dataset, else 1.
fn apply_irls_weights(
    datasets: &[MeasurementSpec],
    noise: &NoiseModel,
    weights: &[f64],
) -> Vec<MeasurementSpec> {
    let levels = noise.levels(datasets);
    let mut out = Vec::with_capacity(datasets.len());
    let mut offset = 0usize;
    for ds in datasets {
        let n = ds.y.len();
        let sigma_slice: Vec<f64> = (0..n)
            .map(|i| {
                let w = weights[offset + i].max(WEIGHT_FLOOR);
                levels[offset + i] / w.sqrt()
            })
            .collect();
        out.push(MeasurementSpec {
            sigma: Some(sigma_slice),
            ..ds.clone()
        });
        offset += n;
    }
    out
}

/// Median absolute deviation scale estimate: `MAD / 0.6745`.
///
/// This is a robust estimate of the residual standard deviation.
/// The factor `0.6745` makes it consistent with σ under normality.
///
/// A NaN residual (a model that is not defined at its point) sorts above every
/// number. Its weight is NaN at any scale, and a NaN weight ends the loop as a
/// failure (see [`max_weight_change`]).
pub(crate) fn mad_scale(residuals: &[f64]) -> f64 {
    if residuals.is_empty() {
        return 1.0;
    }
    let mut abs_res: Vec<f64> = residuals.iter().map(|r| r.abs()).collect();
    abs_res.sort_by(f64::total_cmp);
    let median = if abs_res.len().is_multiple_of(2) {
        (abs_res[abs_res.len() / 2 - 1] + abs_res[abs_res.len() / 2]) / 2.0
    } else {
        abs_res[abs_res.len() / 2]
    };
    median / 0.6745
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use spectrafit_types::{FitGraphSpec, FitOptionsSpec, MeasurementSpec};
    use std::collections::HashMap;
    use std::str::FromStr;

    #[test]
    fn huber_weight_at_boundary() {
        let w = WeightFn::Huber(1.345);
        // At r = k, weight should be exactly 1.0
        assert!((w.weight(1.345) - 1.0).abs() < 1e-12);
        // At r = 2k, weight should be 0.5
        assert!((w.weight(2.69) - 0.5).abs() < 1e-4);
    }

    #[test]
    fn bisquare_weight_beyond_c() {
        let w = WeightFn::Bisquare(4.685);
        // Beyond tuning constant → zero weight (outlier rejected)
        assert_eq!(w.weight(5.0), 0.0);
        // At center → full weight
        assert!((w.weight(0.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn cauchy_weight_decreases_monotonically() {
        let w = WeightFn::Cauchy(2.385);
        let w0 = w.weight(0.0);
        let w1 = w.weight(1.0);
        let w5 = w.weight(5.0);
        assert!(w0 > w1 && w1 > w5);
        assert!((w0 - 1.0).abs() < 1e-12);
    }

    /// The three weight functions with their default tuning constants.
    const ALL: [WeightFn; 3] = [
        WeightFn::Huber(1.345),
        WeightFn::Bisquare(4.685),
        WeightFn::Cauchy(2.385),
    ];

    #[test]
    fn psi_is_weight_times_residual() {
        for f in ALL {
            for u in [-7.0, -4.0, -1.5, -1.0, -0.3, 0.0, 0.3, 1.0, 1.5, 4.0, 7.0] {
                let want = f.weight(u) * u;
                assert!((f.psi(u) - want).abs() <= 1e-15, "{f:?} u={u}");
            }
        }
    }

    /// Central differences away from the kinks of Huber (±k) and bisquare
    /// (±c).
    #[test]
    fn psi_prime_is_the_derivative_of_psi() {
        let h = 1e-6;
        for f in ALL {
            for u in [-6.0, -3.0, -1.2, -0.5, 0.0, 0.4, 1.0, 2.0, 3.5, 6.0] {
                let fd = (f.psi(u + h) - f.psi(u - h)) / (2.0 * h);
                assert!((f.psi_prime(u) - fd).abs() <= 1e-8, "{f:?} u={u}");
            }
        }
    }

    #[test]
    fn psi_and_psi_prime_at_known_points() {
        let huber = WeightFn::Huber(1.345);
        assert_eq!(huber.psi(3.0), 1.345);
        assert_eq!(huber.psi(-3.0), -1.345);
        assert_eq!(huber.psi_prime(1.345), 1.0);
        assert_eq!(huber.psi_prime(1.4), 0.0);
        let bisquare = WeightFn::Bisquare(2.0);
        // Exact: t = 1/4, ψ = (3/4)², ψ' = (3/4)(−1/4), every step a dyadic rational.
        assert_eq!(bisquare.psi(1.0), 0.5625);
        assert_eq!(bisquare.psi_prime(1.0), -0.1875);
        assert_eq!(bisquare.psi_prime(2.0), 0.0);
        assert_eq!(bisquare.psi(2.0), 0.0);
        let cauchy = WeightFn::Cauchy(2.0);
        // t = 1: ψ = 2/2, ψ' = 0 exactly. t = 1/4: ψ' = 0.75/1.5625 = 0.48,
        // which is not a binary fraction; one rounded division plus the
        // rounding of the literal stay within 1 ulp, allowed as 2 ulp so a
        // rearranged formula still passes.
        assert_eq!(cauchy.psi(2.0), 1.0);
        assert_eq!(cauchy.psi_prime(2.0), 0.0);
        assert!((cauchy.psi_prime(1.0) - 0.48).abs() <= 2.0 * f64::EPSILON * 0.48);
    }

    #[test]
    fn psi_and_psi_prime_have_their_limits_at_infinity() {
        let huber = WeightFn::Huber(1.345);
        assert_eq!(huber.psi(f64::INFINITY), 1.345);
        assert_eq!(huber.psi(f64::NEG_INFINITY), -1.345);
        for f in ALL {
            assert_eq!(f.psi_prime(f64::INFINITY), 0.0, "{f:?}");
            assert_eq!(f.psi_prime(-1e300), 0.0, "{f:?}");
        }
        for f in [WeightFn::Bisquare(4.685), WeightFn::Cauchy(2.385)] {
            assert_eq!(f.psi(f64::INFINITY), 0.0, "{f:?}");
            assert_eq!(f.psi(1e300), 0.0, "{f:?}");
        }
    }

    fn measurement(y: Vec<f64>) -> MeasurementSpec {
        MeasurementSpec {
            schema_version: None,
            x: vec![(0..y.len()).map(|i| i as f64).collect()],
            y,
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        }
    }

    #[test]
    fn scale_floor_is_relative_to_the_spread_of_the_finite_y() {
        let ds = measurement;
        // Exact: 1e-12 times a spread of 1.0, across datasets, with the
        // non-finite values ignored.
        let f = scale_floor(&[ds(vec![1.0, 0.25]), ds(vec![f64::NAN, 0.0, f64::INFINITY])]);
        assert_eq!(f, 1e-12);
        // An offset does not move it: 1e6 + 1 is exact, so the spread is 1.
        assert_eq!(scale_floor(&[ds(vec![1e6, 1e6 + 1.0, 1e6 + 0.5])]), 1e-12);
        // Nor does a sign: the spread of [-1, 0] is 1.
        assert_eq!(scale_floor(&[ds(vec![-1.0, 0.0])]), 1e-12);
        // Not exact: 1e-12, 3e-20 and their product are each rounded, and the
        // literal 3e-32 too; four half-ulp roundings bound the gap by 2 ulp.
        let tiny = scale_floor(&[ds(vec![-3e-20, 0.0])]);
        assert!((tiny - 3e-32).abs() <= 2.0 * f64::EPSILON * 3e-32, "{tiny}");
        // The largest finite spread does not overflow.
        let wide = scale_floor(&[ds(vec![-f64::MAX, f64::MAX])]);
        assert!(wide.is_finite() && wide > 1e-12 * f64::MAX, "{wide}");
        // Constant data, all-zero data and no finite y: the smallest normal
        // number, which only keeps r/s from being 0/0.
        assert_eq!(scale_floor(&[ds(vec![5.0, 5.0, 5.0])]), f64::MIN_POSITIVE);
        assert_eq!(scale_floor(&[ds(vec![0.0, 0.0])]), f64::MIN_POSITIVE);
        assert_eq!(scale_floor(&[ds(vec![f64::NAN])]), f64::MIN_POSITIVE);
    }

    /// The exact-fit threshold from the data: a MAD scale at
    /// `1e-12·(max y − min y)` collapses, one ulp above it does not. The data
    /// carry an offset of 1e6, which must not move the threshold.
    #[test]
    fn the_scale_collapses_at_the_threshold_and_not_one_ulp_above() {
        let floor = scale_floor(&[measurement(vec![1e6, 1e6 + 1.0])]);
        let loss = RobustLoss {
            weight_fn: WeightFn::Huber(1.345),
            scale_floor: floor,
        };
        // The largest median |r| whose MAD scale is still at the floor.
        let up = |m: f64| f64::from_bits(m.to_bits() + 1);
        let mut m = floor * 0.6745;
        while mad_scale(&[m]) > floor {
            m = f64::from_bits(m.to_bits() - 1);
        }
        while mad_scale(&[up(m)]) <= floor {
            m = up(m);
        }
        let at = [0.5 * m, -m, 3.0 * m];
        let above = [0.5 * m, -up(m), 3.0 * m];
        assert!(mad_scale(&at) <= floor && mad_scale(&above) > floor);
        assert!(loss.standardised(&at).collapsed);
        assert_eq!(loss.standardised(&at).scale, floor);
        let t = loss.standardised(&above);
        assert!(!t.collapsed);
        assert_eq!(t.scale, mad_scale(&above));
        // About 1e-12, not 1e-6 as a floor relative to max|y| would give.
        assert!((floor - 1e-12).abs() <= f64::EPSILON * 1e-12, "{floor}");
    }

    #[test]
    fn robust_loss_scale_is_the_mad_scale_above_the_floor() {
        let loss = RobustLoss {
            weight_fn: WeightFn::Huber(1.345),
            scale_floor: 1e-3,
        };
        let r = [0.6745, -0.6745, 0.6745, 10.0, -0.6745];
        assert!((loss.scale(&r) - 1.0).abs() < 1e-15);
        assert_eq!(loss.scale(&[1e-9, -1e-9, 0.0]), 1e-3);
    }

    #[test]
    fn the_scale_collapses_when_the_mad_reaches_the_floor() {
        let loss = RobustLoss {
            weight_fn: WeightFn::Bisquare(4.685),
            scale_floor: 1e-12,
        };
        let collapsed = |loss: &RobustLoss, r: &[f64]| loss.standardised(r).collapsed;
        assert!(collapsed(&loss, &[0.0, 0.0, 0.0, 0.3, -0.2]));
        assert!(collapsed(&loss, &[0.0, 1e-13, -1e-13, 0.3, -0.2]));
        assert!(!collapsed(&loss, &[0.1, -0.1, 0.2, 0.0, 0.0]));
        assert!(!collapsed(&loss, &[0.1, -0.1, 0.5]));
        // At the floor counts as collapsed: the floor set to the MAD scale
        // itself, so no rounding decides the comparison.
        let r = [0.3e-12, -0.2e-12, 0.4e-12];
        let at_floor = RobustLoss {
            scale_floor: mad_scale(&r),
            ..loss
        };
        assert!(collapsed(&at_floor, &r));
        let t = at_floor.standardised(&r);
        assert_eq!(t.scale, mad_scale(&r));
    }

    #[test]
    fn rms_is_the_root_mean_square_without_overflow_or_underflow() {
        assert_eq!(rms(&[]), 0.0);
        assert_eq!(rms(&[0.0, -0.0, 0.0]), 0.0);
        // sqrt((9 + 16 + 0 + 0) / 4) = 2.5, every step exact.
        assert_eq!(rms(&[3.0, -4.0, 0.0, 0.0]), 2.5);
        // The same at 1e300 and 1e-300, where the squares would overflow and
        // underflow: within an ulp of 2.5e300 and 2.5e-300.
        for s in [1e300, 1e-300] {
            let got = rms(&[3.0 * s, -4.0 * s, 0.0, 0.0]);
            assert!(
                (got - 2.5 * s).abs() <= 2.0 * f64::EPSILON * 2.5 * s,
                "{s}: {got}"
            );
        }
        // Not finite: NaN, which never compares as collapsed.
        assert!(rms(&[1.0, f64::NAN]).is_nan());
        assert!(rms(&[1.0, f64::INFINITY]).is_nan());
    }

    /// The second exact-fit test: a MAD scale at exactly `1e-6` times the
    /// RMS of the residuals collapses, one ulp above it does not, with a
    /// floor far below both so that only this test decides. The decision
    /// does not depend on the scale of the residuals.
    #[test]
    fn the_scale_collapses_at_the_rms_ratio_and_not_one_ulp_above() {
        let loss = RobustLoss {
            weight_fn: WeightFn::Cauchy(2.385),
            scale_floor: f64::MIN_POSITIVE,
        };
        // Three small residuals (their size `m` is the median) and two large
        // ones (size `big`, which sets the RMS).
        let with = |m: f64, big: f64| [m, -m, m, big, -big];
        let threshold = |m: f64, big: f64| EXACT_FIT_SCALE_RATIO * rms(&with(m, big));
        // Look, ulp by ulp, for the `big` at which the MAD scale equals the
        // threshold to the last bit.
        let m = 3e-7;
        let step = |b: f64, k: i64| f64::from_bits((b.to_bits() as i64 + k) as u64);
        let guess = mad_scale(&with(m, 1.0)) / (EXACT_FIT_SCALE_RATIO * 0.4_f64.sqrt());
        let big = (-4000..=4000)
            .map(|k| step(guess, k))
            .find(|&b| mad_scale(&with(m, b)) == threshold(m, b))
            .expect("an exact tie within 4000 ulp");
        let up = |v: f64| step(v, 1);
        assert!(loss.standardised(&with(m, big)).collapsed);
        let above = loss.standardised(&with(up(m), big));
        assert!(mad_scale(&with(up(m), big)) > threshold(up(m), big));
        assert!(!above.collapsed);
        assert_eq!(above.scale, mad_scale(&with(up(m), big)));
        let with = |m: f64| with(m, big);
        // Free of the scale: the same residuals times 1e250 or 1e-250, whose
        // squares would overflow or underflow without the rescaling in
        // `rms`, decide the same at half and at twice the threshold.
        let no_floor = RobustLoss {
            scale_floor: 0.0,
            ..loss
        };
        for s in [1e250, 1e-250] {
            let scaled = |m: f64| with(m).map(|r| r * s);
            assert!(no_floor.standardised(&scaled(0.5 * m)).collapsed, "{s}");
            assert!(!no_floor.standardised(&scaled(2.0 * m)).collapsed, "{s}");
        }
        // Ordinary scatter is far from it: ratio about 1.
        assert!(!loss.standardised(&[0.3, -0.2, 0.1, -0.4, 0.25]).collapsed);
    }

    /// All-zero residuals (an exactly fitted data set) have RMS 0 and MAD
    /// scale 0. Both tests then hold, `0 ≤ floor` and `0 ≤ 1e-6·0`, and the
    /// scale collapses.
    #[test]
    fn all_zero_residuals_collapse_by_both_tests() {
        let loss = RobustLoss {
            weight_fn: WeightFn::Huber(1.345),
            scale_floor: f64::MIN_POSITIVE,
        };
        let zeros = [0.0, 0.0, -0.0];
        assert!(loss.standardised(&zeros).collapsed);
        assert!(mad_scale(&zeros) <= loss.scale_floor);
        assert!(mad_scale(&zeros) <= EXACT_FIT_SCALE_RATIO * rms(&zeros));
        // An infinite residual makes the RMS NaN, which does not collapse.
        assert!(!loss.standardised(&[0.1, 0.2, f64::INFINITY]).collapsed);
    }

    #[test]
    fn standardised_residuals_give_psi_and_psi_prime_at_r_over_s() {
        let loss = RobustLoss {
            weight_fn: WeightFn::Huber(1.345),
            scale_floor: 0.0,
        };
        let r = [0.6745, -0.6745, 0.6745, 10.0, -0.6745];
        let t = loss.standardised(&r);
        assert!((t.scale - 1.0).abs() < 1e-15);
        assert_eq!(t.psi.len(), 5);
        assert!((t.psi[0] - 0.6745).abs() < 1e-15 && (t.psi[1] + 0.6745).abs() < 1e-15);
        assert_eq!(t.psi[3], 1.345);
        assert_eq!(t.psi_prime, vec![1.0, 1.0, 1.0, 0.0, 1.0]);
        assert!(!t.collapsed);
    }

    #[test]
    fn weight_fn_default_is_huber() {
        // `WeightFn::default()` is never exercised by any other test — pin it
        // directly so a change to the default tuning constant is caught.
        assert_eq!(WeightFn::default(), WeightFn::Huber(1.345));
    }

    #[test]
    fn mad_scale_empty_residuals_returns_one() {
        // Empty residuals hit the early-return guard before any median logic
        // runs (and before the `sort_by`/indexing that would panic on an
        // empty slice).
        assert_eq!(mad_scale(&[]), 1.0);
    }

    #[test]
    fn mad_scale_odd_length_uses_middle_element() {
        // `mad_scale_constant_residuals` below only exercises the even-length
        // "average the two middle elements" branch; this pins the odd-length
        // "exact middle element" branch instead.
        let residuals = vec![3.0, -1.0, 2.0];
        let s = mad_scale(&residuals);
        // abs sorted: [1, 2, 3] -> middle element (index 1) = 2.
        let expected = 2.0 / 0.6745;
        assert!((s - expected).abs() < 1e-9, "got {s}, expected {expected}");
    }

    #[test]
    fn mad_scale_puts_nan_above_every_number() {
        // From 21 values on the sort of the standard library panics when the
        // comparison is no total order; NaN of either sign at any place.
        for n in [5_usize, 24, 60, 201] {
            for step in 2..=n {
                let r: Vec<f64> = (0..n)
                    .map(|i| match i % step {
                        1 if i % 2 == 0 => f64::NAN,
                        1 => -f64::NAN,
                        _ => ((i * 7919) % 101) as f64 - 50.0,
                    })
                    .collect();
                let mut above: Vec<f64> = r
                    .iter()
                    .map(|v| if v.is_nan() { 1e3 } else { v.abs() })
                    .collect();
                above.sort_by(f64::total_cmp);
                let mid = above[n / 2 - usize::from(n % 2 == 0)..=n / 2].to_vec();
                let scale = mad_scale(&r);
                if mid.contains(&1e3) {
                    assert!(scale.is_nan(), "n {n}, step {step}: {scale}");
                } else {
                    let median = mid.iter().sum::<f64>() / mid.len() as f64;
                    assert_eq!(scale, median / 0.6745, "n {n}, step {step}");
                }
            }
        }
    }

    #[test]
    fn mad_scale_constant_residuals() {
        let residuals = vec![1.0; 20];
        let s = mad_scale(&residuals);
        // All residuals = 1, MAD = 0 → scale = 0/0.6745 ≈ 0, clamped to 1
        // Wait: abs(1-1)=0 for deviations from median 1, so MAD=0 → safe clamp applies
        // Here we test that it doesn't panic and returns a finite value
        assert!(s.is_finite());
    }

    #[test]
    fn weight_fn_from_str() {
        assert!(matches!(
            WeightFn::from_str("bisquare"),
            Ok(WeightFn::Bisquare(_))
        ));
        assert!(matches!(
            WeightFn::from_str("biweight"),
            Ok(WeightFn::Bisquare(_))
        ));
        assert!(matches!(
            WeightFn::from_str("cauchy"),
            Ok(WeightFn::Cauchy(_))
        ));
        assert!(matches!(
            WeightFn::from_str("huber"),
            Ok(WeightFn::Huber(_))
        ));
    }

    #[test]
    fn weight_fn_from_str_rejects_unrecognised_name() {
        // Previously "unknown" silently fell back to Huber — masking typos
        // like "irls:buisquare". It must now be rejected.
        match WeightFn::from_str("unknown") {
            Err(SolverError::UnrecognisedWeightFn(name)) => assert_eq!(name, "unknown"),
            other => panic!("expected UnrecognisedWeightFn, got {other:?}"),
        }
    }

    #[test]
    fn a_nan_weight_is_not_a_change_of_zero() {
        let weights = [1.0, f64::NAN, 0.5];
        let previous = [1.0, 1.0, 0.5];
        let skipping: f64 = weights
            .iter()
            .zip(&previous)
            .map(|(w, p): (&f64, &f64)| (w - p).abs())
            .fold(0.0, f64::max);
        assert_eq!(
            skipping, 0.0,
            "the plain fold reads a NaN weight as no change"
        );
        assert!(max_weight_change(&weights, &previous).is_nan());
        assert_eq!(max_weight_change(&[1.0, 0.25], &[1.0, 1.0]), 0.75);
    }

    fn g2_parameter<'a>(
        graph: &'a mut FitGraphSpec,
        name: &str,
    ) -> &'a mut spectrafit_types::ParameterSpec {
        graph.nodes[1].parameters.get_mut(name).expect("parameter")
    }

    /// The loop on the outlier fixture with pass `failing` ending in `error`.
    fn run_failing_at(
        failing: usize,
        max_outer_iter: usize,
        error: fn() -> CoreError,
    ) -> Result<IrlsRun, CoreError> {
        let (graph, dataset, options) = outlier_gaussian_fixture();
        let passes = std::cell::Cell::new(0);
        solve_irls_with(
            &graph,
            vec![dataset],
            &options,
            WeightFn::Huber(1.345),
            max_outer_iter,
            DEFAULT_TOL_WEIGHTS,
            |start, weighted, datasets, noise, options, robust| {
                passes.set(passes.get() + 1);
                if passes.get() == failing {
                    return Err(error());
                }
                fit_irls_pass(start, weighted, datasets, noise, options, robust)
            },
        )
    }

    /// A later pass that cannot start leaves the values of the pass before it,
    /// without success and with the kind and the reason named; a first one, and
    /// any other error, is an error.
    #[test]
    fn a_pass_that_cannot_start_keeps_the_pass_before_it() {
        use spectrafit_types::SpecErrorKind::{InvalidScale, TieEvaluationFailed};
        fn refused(kind: spectrafit_types::SpecErrorKind) -> CoreError {
            CoreError::Spec {
                kind,
                node: None,
                param: None,
                message: "'b.c' fails at the initial values".into(),
            }
        }
        let no_start = || refused(TieEvaluationFailed);
        let no_scaled_start = || refused(InvalidScale);
        let other = || CoreError::Eval("no".into());
        let two = run_failing_at(0, 2, other).expect("two passes").result;
        for (error, kind) in [
            (no_start as fn() -> CoreError, "tie_evaluation_failed"),
            (no_scaled_start, "invalid_scale"),
        ] {
            let kept = run_failing_at(3, DEFAULT_MAX_OUTER_ITER, error);
            let kept = kept.expect("kept").result;
            assert!(!kept.success);
            assert_eq!(kept.termination, Some(TerminationKind::NumericalError));
            let want = format!(
                "{kind}: 'b.c' fails at the initial values of the next pass; {}",
                two.message
            );
            assert_eq!(kept.message, want);
            for (key, p) in &two.parameters {
                assert_eq!(kept.parameters[key].value, p.value, "{key}");
            }
            assert_eq!(kept.init_fit, two.init_fit);
        }
        for (failing, error) in [(1, no_start as fn() -> CoreError), (1, other), (3, other)] {
            let e = run_failing_at(failing, DEFAULT_MAX_OUTER_ITER, error);
            assert_eq!(e.err().map(|e| e.to_string()), Some(error().to_string()));
        }
    }

    /// A pass whose model is not a number at a point gives NaN residuals and
    /// weights: IRLS stops after it, reports it failed, and does not read it as
    /// converged.
    #[test]
    fn irls_stops_on_non_finite_weights_without_claiming_convergence() {
        let (mut graph, dataset, options) = outlier_gaussian_fixture();
        let mut g2 = graph.nodes[0].clone();
        g2.id = "g2".into();
        graph.nodes.push(g2);
        for (name, value) in [("amplitude", 1.0), ("center", -4.0), ("sigma", 0.0)] {
            let p = g2_parameter(&mut graph, name);
            (p.value, p.min, p.vary) = (value, f64::NEG_INFINITY, false);
        }
        let run = solve_irls_traced(
            &graph,
            vec![dataset],
            &options,
            WeightFn::Huber(1.345),
            DEFAULT_MAX_OUTER_ITER,
            DEFAULT_TOL_WEIGHTS,
        )
        .expect("IRLS returns a result");
        assert_eq!(run.n_outer_passes, 1);
        assert!(!run.result.success);
        let record = run.result.stationarity.as_ref().expect("free parameters");
        assert!(!record.stationary && record.gn_decrease_rel.is_none());
    }

    fn record(gn: Option<f64>, zero_residual: bool) -> StationaritySpec {
        StationaritySpec {
            gn_decrease_rel: gn,
            tolerance: 1e-6,
            zero_residual,
            stationary: zero_residual || gn.is_some_and(|g| g <= 1e-6),
        }
    }

    /// The decision table of `robust_verdict`, one row per combination. Rows
    /// with an earlier record but no last one cannot occur: both exist or
    /// neither does, since the free parameters are those of the request.
    #[test]
    fn robust_verdict_follows_its_table() {
        let ok = record(Some(1e-9), false);
        let better = record(Some(1e-12), false);
        let exact = record(Some(1.0), true);
        let bad = record(Some(2e-6), false);
        let worse = record(Some(3e-3), false);
        let unknown = record(None, false);
        // (pass ok, last, earlier) -> (success, reported)
        let rows = [
            (true, Some(&ok), None, true, Some(&ok)),
            (true, Some(&better), Some(&ok), true, Some(&better)),
            (true, Some(&ok), Some(&better), true, Some(&ok)),
            (true, Some(&exact), None, true, Some(&exact)),
            (false, Some(&ok), None, false, Some(&ok)),
            (false, Some(&ok), Some(&better), false, Some(&ok)),
            (true, Some(&bad), None, false, Some(&bad)),
            (true, Some(&bad), Some(&ok), false, Some(&bad)),
            (true, Some(&ok), Some(&bad), false, Some(&bad)),
            (false, Some(&ok), Some(&bad), false, Some(&bad)),
            (true, Some(&bad), Some(&worse), false, Some(&worse)),
            (true, Some(&worse), Some(&bad), false, Some(&worse)),
            // The larger number belongs to a stationary point: not reported.
            (true, Some(&exact), Some(&bad), false, Some(&bad)),
            (true, Some(&bad), Some(&exact), false, Some(&bad)),
            // Not computable counts as the largest.
            (true, Some(&unknown), Some(&worse), false, Some(&unknown)),
            (true, Some(&worse), Some(&unknown), false, Some(&unknown)),
            // No free parameter.
            (true, None, None, true, None),
            (false, None, None, false, None),
        ];
        for (i, (pass, last, earlier, success, reported)) in rows.into_iter().enumerate() {
            let got = robust_verdict(pass, last.cloned(), earlier.cloned());
            assert_eq!(got, (success, reported.cloned()), "row {i}");
        }
    }

    #[test]
    fn row_factors_floor_both_weights() {
        assert_eq!(
            row_factors(&[1.0, 0.25, 0.0, 0.0], &[1.0, 1.0, 0.0, 1.0]),
            vec![1.0, 0.5, 1.0, 1e-6]
        );
        assert_eq!(row_factors(&[1.0], &[0.0]), vec![1e6]);
    }

    /// A level that grew from 1 to 4 divides the rows of its dataset by 4. σ and a common scale leave
    /// the factors alone.
    #[test]
    fn row_factors_follow_the_estimated_scales() {
        let mut given = measurement(vec![0.0, 1.0]);
        given.sigma = Some(vec![3.0; 2]);
        let bare = measurement(vec![0.0, 1.0]);
        let mixed = [given.clone(), bare.clone()];
        let at = |scale: f64| NoiseModel::with_scales(&mixed, &[1.0, scale]);
        let factors = vec![1.0, 0.5, 1.0, 0.5];
        let got = scaled_row_factors(factors.clone(), &mixed, &at(1.0), &at(4.0));
        assert_eq!(got, [1.0, 0.5, 0.25, 0.125]);
        for datasets in [[given.clone(), given], [bare.clone(), bare]] {
            let noise = NoiseModel::of(&datasets);
            let got = scaled_row_factors(factors.clone(), &datasets, &noise, &noise);
            assert_eq!(got, factors);
        }
    }

    /// Five values whose bisquare location estimate ends in an exact two-cycle
    /// between 0.2966 and 0.2105, because the MAD scale moves with the estimate.
    const CYCLE_Y: [f64; 5] = [-0.12, -3.13, -0.09, 2.99, 0.73];
    /// Residual of one of two further points the free parameter does not touch
    /// (the other is 0). Many copies of the two leave the median where it is but
    /// raise the weighted RSS and so lower the relative measure, by a factor that
    /// differs between the two ends of the cycle because this point has weight 0
    /// at one of them.
    const CYCLE_FAR: f64 = 3.0;

    /// The two-cycle fixture: a free constant on [`CYCLE_Y`] and, in a second
    /// dataset, a constant fixed at 0 on `copies` of the points 0 and
    /// [`CYCLE_FAR`], all with σ 1.
    fn two_cycle_fixture(copies: usize) -> (FitGraphSpec, Vec<MeasurementSpec>) {
        let node = |id: &str, dataset: usize, vary: bool| spectrafit_types::ModelNodeSpec {
            shared: Default::default(),
            id: id.into(),
            model_type: spectrafit_types::ModelTypeStr::Constant,
            dataset_index: Some(dataset),
            parameters: std::iter::once((
                "c".to_string(),
                spectrafit_types::ParameterSpec {
                    value: 0.0,
                    min: f64::NEG_INFINITY,
                    max: f64::INFINITY,
                    vary,
                    expr: None,
                    scale: None,
                },
            ))
            .collect(),
            table: None,
        };
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![node("k", 0, true), node("z", 1, false)],
            expr_edges: vec![],
        };
        let mut near = measurement(CYCLE_Y.to_vec());
        near.sigma = Some(vec![1.0; 5]);
        let mut far = measurement([0.0, CYCLE_FAR].repeat(copies));
        far.sigma = Some(vec![1.0; 2 * copies]);
        (graph, vec![near, far])
    }

    /// The fixture's Gauss-Newton measure at `c`, at the bisquare weights of
    /// the residuals at `c`, from the closed form of a weighted mean:
    /// `(Σ w r)² / (Σ w · Σ w r²)`.
    fn two_cycle_measure(c: f64, copies: usize) -> f64 {
        let r: Vec<f64> = CYCLE_Y.iter().map(|y| y - c).collect();
        let all: Vec<f64> = r.iter().copied().chain([0.0, CYCLE_FAR]).collect();
        let scale = mad_scale(&all);
        let w = |r: f64| WeightFn::Bisquare(4.685).weight(r / scale).max(1e-12);
        let sum = |f: &dyn Fn(f64) -> f64| r.iter().map(|&r| f(r)).sum::<f64>();
        let far = copies as f64 * w(CYCLE_FAR) * CYCLE_FAR.powi(2);
        sum(&|r| w(r) * r).powi(2) / (sum(&w) * (sum(&|r| w(r) * r * r) + far))
    }

    /// A loop that alternates between two end points forever gets one verdict,
    /// whichever of them the cap stops it on. One end point of this cycle
    /// measures 6.7e-7, the other 1.3e-3, so the last end point alone would
    /// make the fit a success at cap 20 and a failure at cap 21.
    #[test]
    fn a_two_cycle_gets_the_same_verdict_at_cap_and_cap_plus_one() {
        const COPIES: usize = 40_000;
        let (graph, datasets) = two_cycle_fixture(COPIES);
        let run = |cap: usize| {
            solve_irls_traced(
                &graph,
                datasets.clone(),
                &FitOptionsSpec::default(),
                WeightFn::Bisquare(4.685),
                cap,
                DEFAULT_TOL_WEIGHTS,
            )
            .expect("IRLS returns a result")
        };
        let (at, next, after) = (run(20), run(21), run(22));
        let c = |run: &IrlsRun| run.result.parameters["k.c"].value;
        assert_eq!(
            [at.n_outer_passes, next.n_outer_passes, after.n_outer_passes],
            [20, 21, 22],
            "the weights never settle"
        );
        assert!((c(&at) - c(&next)).abs() > 0.05, "two end points");
        let drift = (c(&at) - c(&after)).abs();
        // 2.6e-8 measured: the inner fit stops on its own step tolerance.
        assert!(drift < 1e-6, "a cycle of length two: {drift:e}");
        // One end point is inside the tolerance, the other is not.
        assert!(two_cycle_measure(c(&at), COPIES) < 0.8e-6);
        assert!(two_cycle_measure(c(&next), COPIES) > 1e-4);

        for run in [&at, &next] {
            assert!(!run.result.success);
            // The end of the step, or the rounding of the long sum at one of the two.
            assert!(run.result.message.starts_with("converged_"));
            let record = run.result.stationarity.as_ref().expect("a free parameter");
            assert!(!record.stationary);
            let gn = record.gn_decrease_rel.expect("finite");
            let want = two_cycle_measure(c(&next), COPIES);
            assert!((gn / want - 1.0).abs() < 1e-4, "{gn} vs {want}");
        }
    }

    /// A loop the cap stops while it converges is a success once one more pass
    /// confirms its end point. The last end point of this fit is stationary and
    /// the one before it is not (7.5e-6); the next one is (4.2e-8). The
    /// returned values stay those of the last pass inside the cap.
    #[test]
    fn a_converging_loop_is_confirmed_by_one_more_pass() {
        const CAP: usize = 7;
        let (mut graph, _) = two_cycle_fixture(1);
        graph.nodes.truncate(1);
        let datasets = vec![measurement(vec![-0.4, -4.0, -0.5, -1.7, 6.6])];
        let run = |cap: usize| {
            solve_irls_traced(
                &graph,
                datasets.clone(),
                &FitOptionsSpec::default(),
                WeightFn::Bisquare(4.685),
                cap,
                DEFAULT_TOL_WEIGHTS,
            )
            .expect("IRLS returns a result")
        };
        let (before, at) = (run(CAP - 1), run(CAP));
        let gn = |run: &IrlsRun| {
            let record = run.result.stationarity.as_ref().expect("a free parameter");
            record.gn_decrease_rel.expect("finite")
        };
        assert!(!before.result.success);
        assert!(gn(&before) > 5e-6, "{}", gn(&before));

        assert!(at.result.success, "{:?}", at.result.stationarity);
        // The record is that of the returned end point, not of the extra pass.
        assert!((gn(&at) - 5.68e-7).abs() < 2e-8, "{}", gn(&at));
        assert_eq!(at.n_outer_passes, CAP, "the confirming pass is not counted");
        assert_eq!(at.pass_start_values.len(), CAP);
        let c = at.result.parameters["k.c"].value;
        let next = run(CAP + 1).result.parameters["k.c"].value;
        assert!(
            (c - next).abs() > 1e-5,
            "the values of pass {CAP}: {c} vs {next}"
        );
    }

    /// With a cap of one pass there is no earlier end point. The unweighted
    /// pass ends at the mean, stationary for weights of 1 but not for the
    /// weights of its own residuals, and the record is the closed form there.
    #[test]
    fn a_single_pass_is_measured_at_the_weights_of_its_residuals() {
        let (graph, datasets) = two_cycle_fixture(1);
        let run = solve_irls_traced(
            &graph,
            datasets,
            &FitOptionsSpec::default(),
            WeightFn::Bisquare(4.685),
            1,
            DEFAULT_TOL_WEIGHTS,
        )
        .expect("IRLS returns a result");
        let want = two_cycle_measure(run.result.parameters["k.c"].value, 1);
        let record = run.result.stationarity.as_ref().expect("a free parameter");
        let gn = record.gn_decrease_rel.expect("finite");
        assert!((gn / want - 1.0).abs() < 1e-6, "{gn} vs {want}");
        assert!(want > 1e-4);
        assert!(!run.result.success);
    }

    /// The weights settle only when their change is below the tolerance, not at
    /// it: with a tolerance of 0 a fit whose weights never move still runs to
    /// the cap, where both end points are stationary and the fit a success.
    #[test]
    fn a_weight_change_at_the_tolerance_has_not_settled() {
        let (graph, _) = two_cycle_fixture(1);
        let datasets = vec![
            measurement(vec![0.0, 1.0, 0.0, 1.0]),
            measurement(vec![0.0]),
        ];
        let passes = |tol_weights: f64| {
            let run = solve_irls_traced(
                &graph,
                datasets.clone(),
                &FitOptionsSpec::default(),
                WeightFn::Huber(1.345),
                3,
                tol_weights,
            )
            .expect("IRLS returns a result");
            assert!(run.result.success);
            run.n_outer_passes
        };
        assert_eq!(passes(0.0), 3);
        assert_eq!(passes(f64::MIN_POSITIVE), 1);
    }

    /// A last pass that ran out of budget stays a failure although its end
    /// point is stationary at the recomputed weights, which the record says.
    #[test]
    fn a_budget_stop_at_a_stationary_point_is_not_a_success() {
        let (mut graph, _) = two_cycle_fixture(1);
        // Beside the mean 0.5, close enough to be stationary there.
        for value in graph.nodes[0].parameters.values_mut() {
            value.value = 0.5001;
        }
        let datasets = vec![
            measurement(vec![0.0, 1.0, 0.0, 1.0]),
            measurement(vec![0.0]),
        ];
        let options = FitOptionsSpec {
            max_iterations: 1,
            tolerance: 1e-30,
            ..FitOptionsSpec::default()
        };
        let run = solve_irls_traced(
            &graph,
            datasets,
            &options,
            WeightFn::Huber(1.345),
            DEFAULT_MAX_OUTER_ITER,
            DEFAULT_TOL_WEIGHTS,
        )
        .expect("IRLS returns a result");
        assert_eq!(
            run.result.termination,
            Some(spectrafit_types::TerminationKind::BudgetExhausted)
        );
        assert!(
            run.result
                .stationarity
                .as_ref()
                .expect("a free parameter")
                .stationary
        );
        assert!(!run.result.success);
    }

    /// A loop whose weights settle is judged by its last end point alone, and
    /// a settled fit of the outlier data is a success for every loss.
    #[test]
    fn a_settled_fit_is_a_success_at_its_recomputed_weights() {
        let (graph, dataset, options) = outlier_gaussian_fixture();
        for weight_fn in ALL {
            let run = solve_irls_traced(
                &graph,
                vec![dataset.clone()],
                &options,
                weight_fn,
                200,
                DEFAULT_TOL_WEIGHTS,
            )
            .expect("IRLS returns a result");
            assert!(run.n_outer_passes < 200, "{weight_fn:?}");
            assert!(run.result.success, "{weight_fn:?}");
            assert!(run.result.stationarity.as_ref().expect("record").stationary);
        }
    }

    /// True `(amplitude, center, sigma)` of the outlier fixture below.
    const OUTLIER_TRUTH: (f64, f64, f64) = (5.0, 0.0, 1.0);

    /// A Gaussian sampled on 80 points with three large injected outliers,
    /// plus a deliberately-off initial guess. Shared by every IRLS test that
    /// needs a robust-fitting problem so the warm-start pass count and the
    /// parameter recovery are measured on the SAME problem.
    fn outlier_gaussian_fixture() -> (FitGraphSpec, MeasurementSpec, FitOptionsSpec) {
        use spectrafit_types::{ModelNodeSpec, ModelTypeStr, ParameterSpec};

        let (true_a, true_c, true_s) = OUTLIER_TRUTH;
        let n = 80usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -4.0 + 8.0 * i as f64 / (n - 1) as f64)
            .collect();
        let mut y: Vec<f64> = x
            .iter()
            .map(|&xi| true_a * (-(xi - true_c).powi(2) / (2.0 * true_s * true_s)).exp())
            .collect();
        // Inject 3 large outliers
        y[10] += 50.0;
        y[40] -= 30.0;
        y[70] += 40.0;

        let mut params = HashMap::new();
        params.insert(
            "amplitude".into(),
            ParameterSpec {
                value: 4.0,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: true,
                expr: None,
                scale: None,
            },
        );
        params.insert(
            "center".into(),
            ParameterSpec {
                value: 0.3,
                min: f64::NEG_INFINITY,
                max: f64::INFINITY,
                vary: true,
                expr: None,
                scale: None,
            },
        );
        params.insert(
            "sigma".into(),
            ParameterSpec {
                value: 1.2,
                min: 1e-6,
                max: f64::INFINITY,
                vary: true,
                expr: None,
                scale: None,
            },
        );

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g1".into(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let dataset = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        let options = FitOptionsSpec {
            schema_version: None,
            solver: "irls".into(),
            max_iterations: 200,
            tolerance: 1e-8,
            delta0: None,
            max_delta: None,
            eta: None,
            ..Default::default()
        };
        (graph, dataset, options)
    }

    /// Accuracy floor for the outlier fixture, shared by every test that
    /// asserts parameter recovery on it.
    ///
    /// Bisquare gives all three injected outliers weight exactly 0, and the 77
    /// surviving points are a noiseless Gaussian, so IRLS recovers the truth to
    /// machine precision. Measured on this tree: amplitude relative error
    /// 8.2e-12, centre absolute error 1.2e-13, sigma relative error 6.5e-12 —
    /// against the 15 % / 0.3 / 20 % this used to allow, which a regression of
    /// nine orders of magnitude would still have satisfied.
    ///
    /// The bound is set at 1e-6 rather than the ~2× of the achieved error a
    /// straight tightening would give, because `FitOptionsSpec::tolerance` on
    /// this fixture is 1e-8: below that the assertion stops measuring accuracy
    /// and starts measuring whether LM took one iteration more or fewer, which
    /// BLAS-ordering differences between platforms can flip. 1e-6 sits two
    /// decades above that floor and still five decades below the achieved
    /// error, so any real accuracy regression trips it.
    const RECOVERY_TOL: f64 = 1e-6;

    /// The robust weights stay out of the statistics: with σ on the data they
    /// are those of the caller's σ, without σ the unweighted ones.
    #[test]
    fn statistics_never_use_the_robust_weights() {
        use spectrafit_types::NoiseModelKind;

        let (graph, mut dataset, options) = outlier_gaussian_fixture();
        let sigma: Vec<f64> = (0..80).map(|i| 0.5 + 0.1 * f64::from(i % 4)).collect();
        for sigma in [Some(sigma), None] {
            dataset.sigma = sigma;
            let r = solve_irls(
                &graph,
                vec![dataset.clone()],
                &options,
                WeightFn::Bisquare(4.685),
                DEFAULT_MAX_OUTER_ITER,
                DEFAULT_TOL_WEIGHTS,
            )
            .expect("irls");
            let sum = |sigma: Option<&Vec<f64>>| -> f64 {
                let term = |(i, r): (usize, &f64)| (r / sigma.map_or(1.0, |s| s[i])).powi(2);
                r.residuals.iter().enumerate().map(term).sum()
            };
            let (rss, chi2) = (sum(None), sum(dataset.sigma.as_ref()));
            let (kind, deviance) = match dataset.sigma {
                Some(_) => (NoiseModelKind::KnownSigma, chi2),
                None => (NoiseModelKind::ScaleFromResiduals, 80.0 * (rss / 80.0).ln()),
            };
            let close = |got: f64, want: f64| (got - want).abs() <= 1e-12 * want.abs();
            assert_eq!(r.noise_model, Some(kind));
            assert!(close(r.rss, rss), "rss {} {rss}", r.rss);
            assert!(close(r.chi2, chi2), "chi2 {} {chi2}", r.chi2);
            assert!(close(r.reduced_chi2, chi2 / 77.0), "{}", r.reduced_chi2);
            assert!(close(r.aic, deviance + 6.0), "aic {} {deviance}", r.aic);
            // The three outliers keep their full size in the sum.
            assert!(rss > 4000.0, "rss {rss}");
        }
    }

    #[test]
    fn irls_recovers_gaussian_with_outlier() {
        let (true_a, true_c, true_s) = OUTLIER_TRUTH;
        let (graph, dataset, options) = outlier_gaussian_fixture();

        let result = solve_irls(
            &graph,
            vec![dataset],
            &options,
            WeightFn::Bisquare(4.685),
            15,
            DEFAULT_TOL_WEIGHTS,
        )
        .expect("IRLS should not error");

        // IRLS with bisquare should recover parameters better than plain LM on outlier data
        let a = result.parameters["g1.amplitude"].value;
        let c = result.parameters["g1.center"].value;
        let s = result.parameters["g1.sigma"].value;

        // Bisquare zeroes the outliers outright, so this is a noiseless fit —
        // see `RECOVERY_TOL` for the measured errors behind the bound.
        assert!(
            (a - true_a).abs() / true_a < RECOVERY_TOL,
            "amplitude error too large: {a}"
        );
        assert!(
            (c - true_c).abs() < RECOVERY_TOL,
            "center error too large: {c}"
        );
        assert!(
            (s - true_s).abs() / true_s < RECOVERY_TOL,
            "sigma error too large: {s}"
        );
    }

    /// Warm start: each outer pass begins from the previous pass's fitted
    /// values instead of re-running LM from the user's initial guess every
    /// time. Measured on this fixture, the cold-started loop never converged
    /// at all — it ran all 15 permitted outer passes and stopped on the cap,
    /// because every pass threw away the previous pass's solution and the
    /// weights kept moving by more than `DEFAULT_TOL_WEIGHTS`. Warm-starting
    /// must reach the weight-convergence break strictly inside the cap, with
    /// the same parameter recovery the cold loop produced. (Measured at the
    /// time of writing: 3 passes warm vs 15 cold. The assertion is left as
    /// "fewer than the cap" rather than "== 3" so it stays a statement about
    /// warm-vs-cold rather than a golden number that any LM tweak would
    /// re-baseline.)
    #[test]
    fn irls_warm_start_converges_in_fewer_outer_passes() {
        const MAX_OUTER: usize = 15;
        const COLD_START_PASSES: usize = MAX_OUTER; // measured: hit the cap

        let (true_a, true_c, true_s) = OUTLIER_TRUTH;
        let (graph, dataset, options) = outlier_gaussian_fixture();
        let run = solve_irls_traced(
            &graph,
            vec![dataset],
            &options,
            WeightFn::Bisquare(4.685),
            MAX_OUTER,
            DEFAULT_TOL_WEIGHTS,
        )
        .expect("IRLS should not error");

        assert!(
            run.n_outer_passes < COLD_START_PASSES,
            "warm-started IRLS should converge in fewer than the {COLD_START_PASSES} \
             outer passes the cold-started loop needed, got {}",
            run.n_outer_passes
        );
        // `< COLD_START_PASSES` alone is satisfied by anything short of the cap,
        // including a 14-pass crawl that would be no evidence of warm-starting.
        // Pin an absolute ceiling near the measured 3 so a regression that
        // merely converges *eventually* still fails.
        assert!(
            run.n_outer_passes <= 6,
            "warm-started IRLS converged in {} outer passes; measured 3 on this \
             fixture, so anything above 6 is a warm-start regression rather than \
             normal variation",
            run.n_outer_passes
        );

        let a = run.result.parameters["g1.amplitude"].value;
        let c = run.result.parameters["g1.center"].value;
        let s = run.result.parameters["g1.sigma"].value;
        // Same measured errors and same reasoning as the cold entry point —
        // see `RECOVERY_TOL`.
        assert!(
            (a - true_a).abs() / true_a < RECOVERY_TOL,
            "amplitude error too large: {a}"
        );
        assert!(
            (c - true_c).abs() < RECOVERY_TOL,
            "center error too large: {c}"
        );
        assert!(
            (s - true_s).abs() / true_s < RECOVERY_TOL,
            "sigma error too large: {s}"
        );
    }

    /// Warm-start gating: a pass that did NOT succeed must never become the
    /// next pass's starting point.
    ///
    /// Driven by `max_iterations: 1` on the inner LM options, which makes every
    /// outer pass stop with `success == false`, so no pass is ever eligible to
    /// seed and every pass must start from the caller's original graph. Before
    /// the gate this test was red on pass 2: the loop called
    /// `warm_started_graph` unconditionally, so pass 2 started from pass 1's
    /// stalled point and its snapshot diverged from the original.
    #[test]
    fn irls_does_not_warm_start_from_a_failed_pass() {
        const MAX_OUTER: usize = 4;

        let (graph, dataset, mut options) = outlier_gaussian_fixture();
        options.max_iterations = 1;

        let run = solve_irls_traced(
            &graph,
            vec![dataset],
            &options,
            WeightFn::Bisquare(4.685),
            MAX_OUTER,
            DEFAULT_TOL_WEIGHTS,
        )
        .expect("IRLS should not error");

        assert!(
            !run.result.success,
            "fixture precondition: `max_iterations: 1` must make the pass fail, \
             got success with message {:?}",
            run.result.message
        );
        assert!(
            run.pass_start_values.len() >= 2,
            "fixture precondition: need at least two outer passes to observe a \
             warm start, got {}",
            run.pass_start_values.len()
        );

        let original = start_point_snapshot(&graph);
        for (i, start) in run.pass_start_values.iter().enumerate() {
            assert_eq!(
                start,
                &original,
                "pass {} started from {start:?}, but no pass succeeded so every \
                 pass must restart from the caller's graph {original:?}",
                i + 1
            );
        }
    }

    /// The other half of the gating rule: a pass that DID succeed must seed the
    /// next one. Pass 1 starts from the caller's graph and pass 2 must not —
    /// otherwise the gate added by
    /// [`irls_does_not_warm_start_from_a_failed_pass`] would be satisfiable by
    /// never warm-starting at all.
    #[test]
    fn irls_warm_starts_from_a_successful_pass() {
        let (graph, dataset, options) = outlier_gaussian_fixture();
        let run = solve_irls_traced(
            &graph,
            vec![dataset],
            &options,
            WeightFn::Bisquare(4.685),
            15,
            DEFAULT_TOL_WEIGHTS,
        )
        .expect("IRLS should not error");

        assert!(
            run.pass_start_values.len() >= 2,
            "need at least two outer passes to observe a warm start, got {}",
            run.pass_start_values.len()
        );
        let original = start_point_snapshot(&graph);
        assert_eq!(
            run.pass_start_values[0], original,
            "pass 1 must start from the caller's graph"
        );
        assert_ne!(
            run.pass_start_values[1], original,
            "pass 2 must start from pass 1's fitted values, not the caller's graph"
        );
    }

    /// Result integrity under warm start: `init_fit` must keep describing the
    /// USER's starting point, not whatever the last outer pass warm-started
    /// from. Pinned against a plain `lm` fit of the same graph, which by
    /// construction evaluates the model at the original initial parameters.
    #[test]
    fn irls_init_fit_describes_the_original_starting_point() {
        let (graph, dataset, options) = outlier_gaussian_fixture();

        let lm_options = FitOptionsSpec {
            solver: "lm".into(),
            ..options.clone()
        };
        let lm_result = crate::dispatch::fit(&graph, vec![dataset.clone()], &lm_options)
            .expect("plain LM reference fit should not error");

        let irls_result = solve_irls(
            &graph,
            vec![dataset],
            &options,
            WeightFn::Bisquare(4.685),
            15,
            DEFAULT_TOL_WEIGHTS,
        )
        .expect("IRLS should not error");

        assert_eq!(irls_result.init_fit.len(), lm_result.init_fit.len());
        for (i, (got, want)) in irls_result
            .init_fit
            .iter()
            .zip(lm_result.init_fit.iter())
            .enumerate()
        {
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "init_fit[{i}] = {got}, expected the original starting point {want}"
            );
        }
    }

    /// `warm_started_graph` must skip a fixed (`vary == false`) parameter and
    /// an expression-tied parameter even though `fit.parameters` carries a
    /// fitted value for both — see the "skipped" list in the function's own
    /// doc comment. Exercised by calling the private helper directly (this
    /// file's existing convention for `start_point_snapshot`), because driving
    /// this through a full `solve_irls` run would require the fixed/tied
    /// parameters to also survive an actual LM solve, which is unrelated to
    /// what this branch does.
    #[test]
    fn warm_started_graph_skips_fixed_and_expr_tied_parameters() {
        let (mut graph, dataset, options) = outlier_gaussian_fixture();
        let lm_options = FitOptionsSpec {
            solver: "lm".into(),
            ..options.clone()
        };
        let fit = crate::dispatch::fit(&graph, vec![dataset], &lm_options)
            .expect("plain LM reference fit should not error");
        assert!(
            fit.success,
            "fixture precondition: reference fit must succeed"
        );

        // Mark `center` fixed and `sigma` expression-tied on the graph
        // AFTER the fit ran, so `fit.parameters` still carries a fitted value
        // for each — `warm_started_graph` must skip both anyway.
        {
            let node = &mut graph.nodes[0];
            node.parameters.get_mut("center").unwrap().vary = false;
            node.parameters.get_mut("sigma").unwrap().expr = Some("2 * amplitude".into());
        }
        let original_center = graph.nodes[0].parameters["center"].value;
        let original_sigma = graph.nodes[0].parameters["sigma"].value;

        let next = warm_started_graph(&graph, &fit);

        assert_eq!(
            next.nodes[0].parameters["center"].value, original_center,
            "a fixed (vary=false) parameter must not be overwritten by the fitted value"
        );
        assert_eq!(
            next.nodes[0].parameters["sigma"].value, original_sigma,
            "an expression-tied parameter must not be overwritten by the fitted value"
        );
        // The untouched free parameter still gets the fitted value, so the
        // skip above is specific to the fixed/tied parameters, not global.
        let fitted_amplitude = fit.parameters["g1.amplitude"].value;
        assert_eq!(
            next.nodes[0].parameters["amplitude"].value,
            fitted_amplitude
        );
    }

    /// The poison guard documented on `warm_started_graph`: a non-finite
    /// fitted value must be left alone rather than overwriting the next
    /// pass's starting point. Called directly for the same reason as
    /// `warm_started_graph_skips_fixed_and_expr_tied_parameters` — a real LM
    /// solve essentially never reports a non-finite free-parameter value on
    /// success, so this simulates it at the unit level instead.
    #[test]
    fn warm_started_graph_ignores_non_finite_fitted_value() {
        let (graph, dataset, options) = outlier_gaussian_fixture();
        let lm_options = FitOptionsSpec {
            solver: "lm".into(),
            ..options.clone()
        };
        let mut fit = crate::dispatch::fit(&graph, vec![dataset], &lm_options)
            .expect("plain LM reference fit should not error");
        fit.parameters.get_mut("g1.center").unwrap().value = f64::NAN;

        let original_center = graph.nodes[0].parameters["center"].value;
        let next = warm_started_graph(&graph, &fit);

        assert_eq!(
            next.nodes[0].parameters["center"].value, original_center,
            "a non-finite fitted value must not poison the next pass's starting point"
        );
    }

    /// A free parameter with no matching entry in `fit.parameters` (the
    /// `if let Some(fitted) = ...` lookup failing) must also leave the
    /// parameter's value untouched, rather than panicking or clearing it.
    #[test]
    fn warm_started_graph_leaves_value_when_fit_has_no_entry() {
        let (graph, dataset, options) = outlier_gaussian_fixture();
        let lm_options = FitOptionsSpec {
            solver: "lm".into(),
            ..options.clone()
        };
        let mut fit = crate::dispatch::fit(&graph, vec![dataset], &lm_options)
            .expect("plain LM reference fit should not error");
        fit.parameters.remove("g1.sigma");

        let original_sigma = graph.nodes[0].parameters["sigma"].value;
        let next = warm_started_graph(&graph, &fit);

        assert_eq!(
            next.nodes[0].parameters["sigma"].value, original_sigma,
            "a free parameter missing from `fit.parameters` must keep its prior value"
        );
    }
}
