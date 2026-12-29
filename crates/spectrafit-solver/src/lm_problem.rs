//! `LmProblem` — wraps the DAG graph + datasets into the
//! `levenberg_marquardt::LeastSquaresProblem` trait so the solver can drive it.
//!
//! ## Performance design
//!
//! Three classes of per-iteration overhead have been eliminated:
//!
//! 1. **Graph recompilation** — `CompiledGraph` is compiled once in `fit()` and
//!    stored as a reference; `residuals()` and `jacobian()` never call
//!    `CompiledGraph::compile()`.
//!
//! 2. **Concatenation allocations** — `x_concat` and `y_concat` are built at
//!    construction time.  `residuals()` and `jacobian()` use the cached slices
//!    directly.
//!
//! 3. **HashMap lookups in the hot path** — `node_param_bufs[i]` holds the
//!    current parameter values for `compiled.nodes[i]` as a plain `Vec<f64>`.
//!    `set_params` updates only the free-param slots using the pre-computed
//!    `free_to_node_param` index pairs — no `HashMap` operations per iteration.
//!    `evaluate_compiled_indexed` and `jacobian_compiled_indexed` consume
//!    `node_param_bufs` directly.

use std::cell::RefCell;
use std::collections::HashMap;
use std::time::Instant;

use faer::{Mat, MatMut};
use levenberg_marquardt::LeastSquaresProblem;
use nalgebra::{storage::Owned, DMatrix, DVector, Dyn};
use spectrafit_graph::{
    evaluate_compiled, jacobian_tied_with, residuals_compiled_indexed_with, CompiledGraph,
    JacobianScratch, TieColumn, TieFailure, TieWorkspace,
};
use spectrafit_levenberg_marquardt::{NormalEquations, TrustRegionProblem};
use spectrafit_models::{forward_step, DerivativeRule};
use spectrafit_types::noise::Whitening;
use spectrafit_types::{CoreError, FitGraphSpec, JacobianMode, MeasurementSpec, NoiseModel};

use crate::dispatch::point_major_x;
use crate::finite_difference::{Installed, Probe, Worker};
use crate::free_parameters::free_parameters;
use crate::row_blocks::{RowPlan, RowsAt};

// ---------------------------------------------------------------------------
// LmProblem
// ---------------------------------------------------------------------------

/// All state needed by the LM solver.
///
/// The `'a` lifetime covers the `CompiledGraph` reference and dataset slice.
pub struct LmProblem<'a> {
    /// Pre-compiled graph (immutable during solve).
    pub compiled: &'a CompiledGraph,
    // NOTE: a `datasets: &'a [MeasurementSpec]` field was removed when the
    // crate's modules became private. It was assigned at construction and never
    // read — `x_concat` / `y_concat` below supersede it — but was invisible as
    // dead code while `pub mod lm_problem;` made the field publicly reachable.
    /// `"node_id.param_name"` for every *free* parameter, canonical order.
    pub free_keys: Vec<String>,
    /// `(min, max)` bounds per free parameter.
    pub bounds: Vec<(f64, f64)>,
    /// All parameters (free + fixed), keyed by `"node_id.param_name"`.
    /// Used only in [`to_flat`] (post-solve), not touched in the hot path.
    pub all_params: HashMap<String, f64>,
    /// Per-node parameter buffers (one `Vec<f64>` per compiled node).
    ///
    /// Fixed params are filled at construction and never touched again.
    /// Free params are updated in-place by [`set_params`] via
    /// [`free_to_node_param`] — no `HashMap` involved.
    pub node_param_bufs: Vec<Vec<f64>>,
    /// Maps free-param index → `(node_idx_in_compiled, param_pos_in_node)`.
    ///
    /// Built once at construction from `compiled.node_free_cols` data.
    pub free_to_node_param: Vec<(usize, usize)>,
    /// Maps tied-target index (aligned with `compiled.tied_plan.order`) →
    /// `(node_idx, param_pos)` in `node_param_bufs`. Empty when the graph has no
    /// `expr_edges`. Used by [`apply_tied`](LmProblem::apply_tied) to write each
    /// recomputed tied value back into the node buffers each iteration.
    pub tied_to_node_param: Vec<(usize, usize)>,
    /// Cached concatenation of `x[0]` across all datasets (first dimension).
    pub x_concat: Vec<f64>,
    /// Cached concatenation of `y` across all datasets.
    pub y_concat: Vec<f64>,
    /// Current free-parameter vector **in the optimiser's working (scaled)
    /// units**, `θ'_i = θ_i / scales[i]` (updated by the LM solver each step).
    /// `node_param_bufs` always carries the *physical* values `θ_i`.
    pub params: DVector<f64>,
    /// Per-free-parameter `Parameter.scale` factors (`s_i`, defaulting to 1.0).
    ///
    /// The solver optimises the rescaled variable `θ'_i = θ_i / s_i`, so its view
    /// of every column of the Jacobian is `∂r/∂θ'_i = s_i · ∂r/∂θ_i` (chain rule).
    /// Equalising the column norms this way reshapes `JᵀJ` and hence improves the
    /// effective conditioning `κ(JᵀJ)`. With all `s_i = 1.0` every operation below
    /// is an exact arithmetic no-op (multiply/divide by 1.0), so a fit without any
    /// `scale` set is byte-for-byte identical to the un-scaled path (parity oracle).
    pub scales: Vec<f64>,
    /// Per-point σ weights: `r[i] = (ŷ[i] − y[i]) / σ[i]`.
    pub sigma: Vec<f64>,
    /// What removes the correlation of the noise from rows that have been divided by `sigma`, `None` for
    /// independent points. With it the residuals and the rows of the Jacobian are those of `L⁻¹(ŷ − y)`, for the
    /// Cholesky factor `L` of the covariance of the noise.
    pub whitening: Option<Whitening>,
    /// `FitOptionsSpec.jacobian`: whether the caller forced the graph-level
    /// finite-difference Jacobian. Read only by [`fd_jacobian_forced`]
    /// (the one place the option is consulted).
    ///
    /// [`fd_jacobian_forced`]: LmProblem::fd_jacobian_forced
    pub jacobian_mode: JacobianMode,
    /// Reusable row buffer for weighted residual construction.
    pub residual_buf: RefCell<Vec<f64>>,
    /// Reusable row-major scratch buffer for analytical Jacobian construction.
    pub jacobian_buf: RefCell<Vec<f64>>,
    /// How the rows of the Jacobian are worked off when it is not held as a whole; then the drivers get
    /// [`normal_equations`](TrustRegionProblem::normal_equations) and never a Jacobian.
    pub(crate) plan: Option<RowPlan>,
    /// Counts calls to `residuals()` (incremented each call).
    pub residual_count: RefCell<u64>,
    /// Counts calls to `jacobian()` (incremented each call).
    pub jacobian_count: RefCell<u64>,
    /// Cumulative nanoseconds spent inside `residuals()` (profiling only).
    pub residual_time_ns: RefCell<u128>,
    /// Cumulative nanoseconds spent inside `jacobian()` (profiling only).
    pub jacobian_time_ns: RefCell<u128>,
    /// The tie that cannot be evaluated at the installed parameters, `None`
    /// when every tie evaluates there. Set by every parameter update.
    pub current_tie_failure: Option<TieFailure>,
    /// The tie failure behind the most recent residual or Jacobian request of
    /// a solver driver, `None` when that request evaluated. A driver that
    /// stops without converging while this is set had no evaluable step left
    /// (see [`take_stop_tie_failure`](LmProblem::take_stop_tie_failure)).
    pub stop_tie_failure: RefCell<Option<TieFailure>>,
    /// The last tie that failed at a trial since the last accepted step, `None` when none did. Unlike
    /// [`stop_tie_failure`](LmProblem::stop_tie_failure) it outlives a later trial at which every tie evaluates,
    /// such as the one a step too short to move a parameter makes at the accepted point. A Jacobian
    /// for a new step clears it, since a driver asks for one at each point it accepts; the rows a driver
    /// reads again at the same point ([`compressed_rows`](TrustRegionProblem::compressed_rows)) do not. Read
    /// once, at the end of the run ([`crate::rejecting_tie`]).
    pub rejecting_tie: RefCell<Option<TieFailure>>,
    /// Number of trial points answered with `+∞` because a tie failed there,
    /// i.e. trial points the driver had to reject (the geodesic curvature
    /// probe is not a trial and is not counted).
    pub tie_rejections: RefCell<u64>,
    /// The error behind the most recent residual or Jacobian request of a solver driver when a model had no
    /// value there ([`CoreError::is_about_values`]), `None` when every point had one. As for a tie, such
    /// a trial costs `+∞`.
    pub outside_table: RefCell<Option<CoreError>>,
    /// The point of the last Jacobian, where every tie evaluated: the last
    /// accepted one (see [`set_free_and_tied`](LmProblem::set_free_and_tied) and
    /// [`leave_rejected_point`](LmProblem::leave_rejected_point)).
    pub accepted: RefCell<Option<InstalledPoint>>,
    /// The buffers of the ties and their Jacobian, reused at every point.
    pub tie_scratch: RefCell<TieScratch>,
    /// The curve of one node, a buffer of the residual evaluation.
    pub node_curve: RefCell<Vec<f64>>,
}

/// The buffers behind the ties of an [`LmProblem`] and its Jacobian. They hold no state
/// of the problem except the fixed parameter values inside [`TieWorkspace`].
#[derive(Debug, Default)]
pub struct TieScratch {
    pub(crate) ties: TieWorkspace,
    /// The node slot and gradient of every tie at the last Jacobian.
    columns: Vec<TieColumn>,
    probe: Probe,
    /// The step of each parameter asked about in [`LmProblem::isolated_tie`]; empty before the first.
    isolation_steps: Vec<f64>,
    jacobian: JacobianScratch,
    /// One for each thread that evaluates columns of the finite-difference Jacobian.
    pub(crate) workers: Vec<Worker>,
}

#[cfg(test)]
impl TieScratch {
    /// [`TieWorkspace::gradient_builds`].
    pub(crate) fn gradient_builds(&self) -> usize {
        self.ties.gradient_builds()
    }
}

/// An installed point: the scaled free values as [`LmProblem::params`] holds
/// them and the physical values of every parameter, ties included.
#[derive(Debug, Clone)]
pub struct InstalledPoint {
    params: DVector<f64>,
    node_param_bufs: Vec<Vec<f64>>,
}

impl<'a> LmProblem<'a> {
    /// The installed point without the buffers of the problem.
    pub(crate) fn installed(&self) -> Installed<'_> {
        Installed {
            compiled: self.compiled,
            free_to_node_param: &self.free_to_node_param,
            tied_to_node_param: &self.tied_to_node_param,
            all_params: &self.all_params,
            params: self.params.as_slice(),
            node_param_bufs: &self.node_param_bufs,
            scales: &self.scales,
            bounds: &self.bounds,
            x: &self.x_concat,
            y: &self.y_concat,
            sigma: &self.sigma,
            whitening: self.whitening.as_ref(),
        }
    }

    // -----------------------------------------------------------------------
    // Post-solve helper
    // -----------------------------------------------------------------------

    /// Build a complete `{ "node_id.param_name" → value }` map from the
    /// current `node_param_bufs` (with bounds clamping already applied via
    /// `set_params`).
    ///
    /// Called **once** after the solve completes — not on the hot path.
    pub fn to_flat(&self) -> HashMap<String, f64> {
        let mut flat = self.all_params.clone();
        for (i, &(node_idx, param_pos)) in self.free_to_node_param.iter().enumerate() {
            let key = &self.free_keys[i];
            flat.insert(key.clone(), self.node_param_bufs[node_idx][param_pos]);
        }
        // Tied targets were recomputed into `node_param_bufs` by `apply_tied`;
        // surface their converged values (not the initial placeholders).
        for (ti, tp) in self.compiled.tied_plan.order.iter().enumerate() {
            let (node_idx, param_pos) = self.tied_to_node_param[ti];
            flat.insert(tp.target.clone(), self.node_param_bufs[node_idx][param_pos]);
        }
        flat
    }

    /// Install a proposed free-parameter vector with reflective bounds
    /// projection, writing directly into `node_param_bufs` and `self.params`.
    ///
    /// The incoming `params` are the optimiser's **scaled** working variables
    /// `θ'_i`; the physical value is `θ_i = θ'_i · s_i`. Bounds are expressed in
    /// physical units, so reflection is applied to `θ_i` and `node_param_bufs`
    /// receives the physical value. `self.params` stores the scaled value so the
    /// optimiser sees a consistent rescaled coordinate system. With `s_i = 1.0`
    /// this reduces exactly to the prior physical-space update.
    ///
    /// Shared by both solver front-ends ([`LeastSquaresProblem::set_params`] for
    /// the legacy `levenberg-marquardt` crate and
    /// [`TrustRegionProblem::set_params`] for the faer-native core) so the
    /// bounds/parameterisation semantics are identical on both paths.
    ///
    /// The faer LM family (`lm` / `trf` / `geodesic` / `auto`) projects every
    /// trial point onto the box from [`bounds`](TrustRegionProblem::bounds)
    /// before calling `set_params` (projected LM step, Kanzow, Yamashita,
    /// Fukushima 2004), so on that path the point arrives inside the box
    /// and the reflection here is the identity (up to an ulp of the
    /// `θ'_i · s_i` round trip for `s_i ≠ 1`). Reflection stays in effect for
    /// `lm-legacy`, `dogleg` and `newton-cg`.
    fn apply_free_params(&mut self, params: &[f64]) {
        Self::project_free_params(
            &self.free_to_node_param,
            &self.scales,
            &self.bounds,
            params,
            self.params.as_mut_slice(),
            &mut self.node_param_bufs,
        );
    }

    /// Reflect the optimiser's scaled working values `params` into the box,
    /// writing the scaled result into `scaled` and the physical value into
    /// `bufs`. The arithmetic of one parameter is [`project`], which the
    /// finite-difference Jacobian uses as well.
    ///
    /// [`apply_free_params`]: LmProblem::apply_free_params
    fn project_free_params(
        free_to_node_param: &[(usize, usize)],
        scales: &[f64],
        bounds: &[(f64, f64)],
        params: &[f64],
        scaled: &mut [f64],
        bufs: &mut [Vec<f64>],
    ) {
        for (i, &(node_idx, param_pos)) in free_to_node_param.iter().enumerate() {
            // `bufs` is physical; `scaled` is the scaled working variable.
            (scaled[i], bufs[node_idx][param_pos]) = project(params[i], scales[i], bounds[i]);
        }
    }

    /// Recompute expression-tied parameters from the current free values and
    /// write them back into `node_param_bufs`. No-op when the graph has no
    /// ties. Called after every free-parameter update so the model sees the
    /// tied targets at their evaluated values; a tie that cannot be evaluated
    /// becomes [`current_tie_failure`](LmProblem::current_tie_failure).
    fn apply_tied(&mut self) {
        if self.compiled.tied_plan.is_empty() {
            return;
        }
        let mut bufs = std::mem::take(&mut self.node_param_bufs);
        let ties = &mut self.tie_scratch.borrow_mut().ties;
        let scaled = self.params.as_slice();
        self.current_tie_failure = self.installed().write_tied_into(scaled, &mut bufs, ties);
        self.node_param_bufs = bufs;
    }

    /// The tie failure behind the most recent driver request, clearing it.
    pub fn take_stop_tie_failure(&self) -> Option<TieFailure> {
        self.stop_tie_failure.borrow_mut().take()
    }

    /// Answer a residual request at the installed point when a tie fails
    /// there: fill `out` with `+∞`, so the cost is `+∞` and every driver
    /// rejects the trial and shrinks its step, as for any infeasible trial.
    /// Records the failure as the one behind this request and returns `true`;
    /// returns `false` (and clears that record) when every tie evaluates.
    ///
    /// A point with a free value that is not finite is rejected too, without
    /// such a record: a step in the units of a large `Parameter.scale` can
    /// overflow, and a curve that saturates is finite there.
    fn reject_unevaluable_point(&self, out: &mut [f64]) -> bool {
        *self.outside_table.borrow_mut() = None;
        *self.stop_tie_failure.borrow_mut() = self.current_tie_failure.clone();
        self.record_rejecting_tie();
        if self.current_tie_failure.is_some() {
            *self.tie_rejections.borrow_mut() += 1;
        } else if self.free_values_are_finite() {
            return false;
        }
        out.fill(f64::INFINITY);
        true
    }

    /// Keep the tie that fails at the installed trial point, if one does, as the last to reject a trial.
    fn record_rejecting_tie(&self) {
        if let Some(failure) = &self.current_tie_failure {
            *self.rejecting_tie.borrow_mut() = Some(failure.clone());
        }
    }

    /// Whether every free parameter is finite at the installed point, in
    /// physical units.
    fn free_values_are_finite(&self) -> bool {
        self.free_to_node_param
            .iter()
            .all(|&(node, param)| self.node_param_bufs[node][param].is_finite())
    }

    /// The driver-facing finite-difference Jacobian: as
    /// [`fd_weighted_jacobian_rowmajor`](LmProblem::fd_weighted_jacobian_rowmajor),
    /// but a column for which neither side of the point evaluates its ties
    /// is an error, recorded as the failure behind this request, so the
    /// driver stops there: no step can be formed from the accepted point.
    ///
    /// # Errors
    /// [`CoreError::Eval`] naming the tie when a column has no evaluable
    /// side, [`CoreError::OutOfTable`] when a column has none because both leave a table, and
    /// the errors of the residual evaluation.
    fn driver_fd_jacobian(&self, out: &mut Vec<f64>) -> Result<(), CoreError> {
        *self.outside_table.borrow_mut() = None;
        if let Some(f) = self.fd_jacobian_with_fallback(out)? {
            return Err(self.stop_at_tie(f));
        }
        match &*self.outside_table.borrow() {
            Some(outside) => Err(CoreError::Eval(outside.to_string())),
            None => Ok(()),
        }
    }

    /// Record `failure` as the one behind this request and return its error,
    /// which stops the driver at the accepted point.
    fn stop_at_tie(&self, failure: TieFailure) -> CoreError {
        let err = CoreError::Eval(failure.to_string());
        *self.stop_tie_failure.borrow_mut() = Some(failure);
        err
    }

    /// Record `error` as the one behind this request when a model has no derivative at the accepted
    /// point, which stops the driver there.
    fn stop_without_value(&self, error: CoreError) -> CoreError {
        if !error.is_about_values() {
            return error;
        }
        let stopped = CoreError::Eval(error.to_string());
        *self.outside_table.borrow_mut() = Some(error);
        stopped
    }

    /// The node slot and the exact gradient of every tied parameter at the
    /// installed point, through chains of ties ([`TieGradients`], the
    /// gradients behind the standard errors of tied parameters). Empty for a
    /// graph without ties.
    ///
    /// The derivative is taken at the point itself, so a tie that fails on one
    /// side of it still has one.
    ///
    /// # Errors
    /// The tie that has no derivative at the installed point: it cannot be
    /// evaluated there, or on neither side of it
    /// ([`isolated_tie`](LmProblem::isolated_tie)), or its derivative overflows.
    ///
    /// [`TieGradients`]: spectrafit_graph::TieGradients
    pub(crate) fn tie_columns(&self) -> Result<Vec<TieColumn>, TieFailure> {
        let scratch = &mut *self.tie_scratch.borrow_mut();
        self.refresh_tie_columns(scratch)?;
        Ok(scratch.columns.clone())
    }

    /// [`tie_columns`](LmProblem::tie_columns) into the buffers of `scratch`.
    ///
    /// # Errors
    /// As [`tie_columns`](LmProblem::tie_columns).
    fn refresh_tie_columns(&self, scratch: &mut TieScratch) -> Result<(), TieFailure> {
        let TieScratch {
            ties,
            columns,
            probe,
            isolation_steps,
            ..
        } = scratch;
        let plan = &self.compiled.tied_plan;
        if plan.is_empty() {
            return Ok(());
        }
        if let Some(failure) = &self.current_tie_failure {
            return Err(failure.clone());
        }
        if let Some(failure) = self.isolated_tie(probe, isolation_steps, ties) {
            return Err(failure);
        }
        let at = |(node, param): (usize, usize)| self.node_param_bufs[node][param];
        self.compiled.tie_gradients.differentiate_at(
            |k| at(self.free_to_node_param[k]),
            |t| at(self.tied_to_node_param[t]),
            &self.all_params,
            ties,
        );
        columns.resize_with(plan.len(), || TieColumn {
            node: 0,
            param: 0,
            gradient: Vec::new(),
        });
        for (t, (tie, column)) in plan.order.iter().zip(columns).enumerate() {
            let gradient = ties
                .gradient(t)
                .filter(|g| g.iter().all(|(_, d)| d.is_finite()))
                .ok_or_else(|| TieFailure {
                    target: tie.target.clone(),
                    cause: "its derivative is not finite".into(),
                })?;
            (column.node, column.param) = self.tied_to_node_param[t];
            column.gradient.clear();
            column.gradient.extend_from_slice(gradient);
        }
        Ok(())
    }

    /// The weighted Jacobian a solver driver asks for, row-major
    /// `out[i*n_free + k] = ∂r_i/∂θ'_k` over the scaled working variables:
    /// the kernels' derivatives with the chain rule through every tie
    /// ([`jacobian_tied_into`]), or the forward difference when forced. Both
    /// front ends go through it.
    ///
    /// # Errors
    /// [`CoreError::Eval`] naming the tie when a tie has no derivative at the
    /// installed point, recorded as the failure behind this request: no step
    /// can be formed there, so the driver stops. Otherwise the errors of the
    /// residual or executor evaluation.
    fn driver_jacobian(&self, out: &mut Vec<f64>) -> Result<(), CoreError> {
        if self.current_tie_failure.is_none() {
            self.rejecting_tie.take();
            self.accept_installed_point();
        }
        if self.fd_jacobian_forced() {
            // Already over the scaled variables.
            return self.driver_fd_jacobian(out);
        }
        let scratch = &mut *self.tie_scratch.borrow_mut();
        self.refresh_tie_columns(scratch)
            .map_err(|f| self.stop_at_tie(f))?;
        jacobian_tied_with(
            self.compiled,
            &self.node_param_bufs,
            &self.x_concat,
            Some(&self.sigma),
            &scratch.columns,
            out,
            &mut scratch.jacobian,
        )
        .map_err(|e| self.stop_without_value(e))?;
        if let Some(whitening) = &self.whitening {
            whitening.decorrelate_rows(out, self.free_keys.len());
        }
        // ∂r/∂θ'_j = s_j · ∂r/∂θ_j, a no-op when every s_j = 1.
        scale_columns_rowmajor(out, self.y_concat.len(), self.free_keys.len(), &self.scales);
        Ok(())
    }

    /// What `reduce` makes of the rows a solver driver asks for in parts: those of
    /// [`driver_jacobian`](LmProblem::driver_jacobian), with its record of the point and of a failure.
    ///
    /// # Errors
    /// As [`driver_jacobian`](LmProblem::driver_jacobian).
    fn driver_rows<T>(
        &self,
        reduce: impl FnOnce(&RowPlan, RowsAt<'_>) -> Result<T, CoreError>,
    ) -> Result<T, CoreError> {
        let Some(plan) = &self.plan else {
            return Err(CoreError::Solver("the fit holds its Jacobian".into()));
        };
        if self.current_tie_failure.is_none() {
            self.accept_installed_point();
        }
        let scratch = &mut *self.tie_scratch.borrow_mut();
        self.refresh_tie_columns(scratch)
            .map_err(|f| self.stop_at_tie(f))?;
        let rows = RowsAt {
            graph: self.compiled,
            values: &self.node_param_bufs,
            ties: &scratch.columns,
            x: &self.x_concat,
            sigma: Some(&self.sigma),
            scales: &self.scales,
        };
        reduce(plan, rows).map_err(|e| {
            // The error of a chunk counts the points of the chunk.
            let first = self.installed().outside_table(&self.node_param_bufs);
            self.stop_without_value(first.filter(|_| e.is_about_values()).unwrap_or(e))
        })
    }

    /// Keep a copy of the installed point as the accepted one, in the memory of the
    /// copy before it.
    fn accept_installed_point(&self) {
        let mut accepted = self.accepted.borrow_mut();
        if let Some(point) = accepted.as_mut() {
            point.params.copy_from(&self.params);
            point.node_param_bufs.clone_from(&self.node_param_bufs);
        } else {
            *accepted = Some(InstalledPoint {
                params: self.params.clone(),
                node_param_bufs: self.node_param_bufs.clone(),
            });
        }
    }

    /// Install free params (with reflection) and then recompute tied targets.
    /// The single entry point both solver front-ends use to update parameters.
    ///
    /// A driver goes back to its accepted point by installing the scaled values
    /// it read there, which is computed like any other point. With a
    /// `Parameter.scale` and a bound the result can differ in the last digit: a
    /// value parked on the bound comes back as `bound / s · s`, beyond the
    /// bound, and is reflected to the other side of it. A tie that evaluated at
    /// the accepted point can fail there, and next to the largest float the
    /// value itself can overflow. The accepted point, which the last Jacobian
    /// was taken at, is then put back as it was, so the problem never ends at a
    /// point with a failing tie or an infinite free value.
    pub fn set_free_and_tied(&mut self, params: &[f64]) {
        self.apply_free_params(params);
        self.apply_tied();
        if self.current_tie_failure.is_some() || !self.free_values_are_finite() {
            self.put_back_accepted(|point| point.params.as_slice() == params);
        }
    }

    /// Put the accepted point back as it was, if there is one and it is
    /// `wanted`.
    fn put_back_accepted(&mut self, wanted: impl Fn(&InstalledPoint) -> bool) {
        if let Some(point) = self.accepted.get_mut().as_ref().filter(|p| wanted(p)) {
            self.params.clone_from(&point.params);
            self.node_param_bufs.clone_from(&point.node_param_bufs);
            self.current_tie_failure = None;
        }
    }

    /// Go back to the accepted point when the solver stopped at a trial that
    /// can only be rejected: a tie fails there, a free value is not finite, or a model has no value,
    /// be it that a point lies outside a table or that its equations were not solved.
    /// The `levenberg-marquardt` crate does not go back itself when the
    /// subproblem after a rejected trial has no finite solution.
    pub fn leave_rejected_point(&mut self) {
        if self.current_tie_failure.is_some()
            || !self.free_values_are_finite()
            || self
                .installed()
                .outside_table(&self.node_param_bufs)
                .is_some()
            || self.outside_table.borrow().is_some()
        {
            self.put_back_accepted(|_| true);
        }
    }

    /// Whether the graph has expression-tied parameters.
    #[inline]
    pub fn has_tied(&self) -> bool {
        !self.compiled.tied_plan.is_empty()
    }

    /// Whether the caller forced the finite-difference Jacobian
    /// (`FitOptionsSpec.jacobian = "finite_difference"`).
    ///
    /// This is the one place the option is read. Every Jacobian consumer of
    /// the LM family goes through it: both front ends (the faer drivers behind
    /// `lm`/`trf`/`geodesic`/`dogleg`/`newton-cg`, and `lm-legacy`) and the
    /// post-fit covariance.
    #[inline]
    pub fn fd_jacobian_forced(&self) -> bool {
        match self.jacobian_mode {
            JacobianMode::Analytic => false,
            JacobianMode::FiniteDifference => true,
        }
    }

    /// How many of the free parameters get their column of the Jacobian from finite differences: all when
    /// the caller forced them, else those of a kernel without derivatives of its own.
    pub fn fd_columns(&self) -> usize {
        if self.fd_jacobian_forced() {
            return self.free_keys.len();
        }
        let by_difference = |&&(node, _): &&(usize, usize)| {
            let rule = self.compiled.nodes[node].primitive.derivative_rule();
            rule == DerivativeRule::Difference
        };
        self.free_to_node_param.iter().filter(by_difference).count()
    }

    /// The weighted residuals at the installed point into `out`, without a count. When a model has no value
    /// there ([`CoreError::is_about_values`]) the reason is returned, with `+∞` in `out`.
    fn installed_residuals(&self, out: &mut [f64]) -> Result<Option<CoreError>, CoreError> {
        let curve = &mut self.node_curve.borrow_mut();
        self.installed()
            .residuals(&self.node_param_bufs, out, curve)
    }

    /// The curve at the installed point, `+∞` everywhere when a tie cannot be evaluated or a model has no
    /// value there. Counts as one evaluation of the model, and a failing tie as one that rejects a trial.
    pub(crate) fn curve(&self) -> Result<Vec<f64>, CoreError> {
        *self.residual_count.borrow_mut() += 1;
        self.record_rejecting_tie();
        let n = self.y_concat.len();
        let mut curve = vec![f64::INFINITY; n];
        if self.current_tie_failure.is_some() || !self.free_values_are_finite() {
            return Ok(curve);
        }
        let evaluated = residuals_compiled_indexed_with(
            self.compiled,
            &self.node_param_bufs,
            &self.x_concat,
            &vec![0.0; n],
            &vec![1.0; n],
            &mut curve,
            &mut self.node_curve.borrow_mut(),
        );
        match evaluated {
            Err(e) if e.is_about_values() => curve.fill(f64::INFINITY),
            other => other?,
        }
        Ok(curve)
    }

    /// The curve at the installed point as the result reports it (`best_fit`). It can differ from
    /// [`curve`](Self::curve) in the last bits, and is not counted.
    pub(crate) fn reported_curve(&self) -> Result<Vec<f64>, CoreError> {
        evaluate_compiled(self.compiled, &self.to_flat(), &self.x_concat)
    }

    /// The residuals a driver asks for at the installed point. When a model has no value
    /// there they are `+∞`, so the trial is rejected, and the reason is recorded.
    fn request_residuals(&self, out: &mut [f64]) -> Result<(), CoreError> {
        if let Some(reason) = self.installed_residuals(out)? {
            // The check of all points names the first one, which the evaluation need not have met first.
            let first = self.installed().outside_table(&self.node_param_bufs);
            *self.outside_table.borrow_mut() = Some(first.unwrap_or(reason));
        }
        Ok(())
    }

    /// Forward finite-difference weighted Jacobian into a row-major buffer
    /// `out[i*n_free + k] = ∂r_i/∂θ'_k` with respect to the optimiser's scaled
    /// working variable `θ'_k`. The step comes from the lengths the kernels state
    /// ([`Installed::steps`]).
    ///
    /// Used only when forced by `FitOptionsSpec.jacobian`: it replaces every
    /// kernel's Jacobian with one full residual evaluation per free parameter.
    /// The tied plan is re-applied at each perturbed point, so the chain-rule
    /// terms of a tied graph are included.
    ///
    /// Method: the forward-difference formula, Nocedal & Wright, *Numerical
    /// Optimization*, 2nd ed., §8.1, eq. (8.1). MINPACK `fdjac2` (Moré, Garbow &
    /// Hillstrom, ANL-80-74, 1980), behind `lmdif` and lmfit's `leastsq`, uses
    /// the same forward difference with a different step, `sqrt(epsfcn)·|x|`.
    ///
    /// A perturbation at which a tie cannot be evaluated is retried on the
    /// other side of the point; a column with neither side evaluable is NaN
    /// (see [`fd_jacobian_with_fallback`](LmProblem::fd_jacobian_with_fallback)),
    /// not an error, so the post-fit covariance still returns a result.
    ///
    /// The perturbations are applied to scratch copies of the parameter
    /// buffers, so the problem's own state is never moved (the previous
    /// mutate-and-restore version could shift a working parameter by one ulp
    /// on the `θ' · s / s` round trip when `Parameter.scale ≠ 1`).
    ///
    /// # Errors
    /// Returns [`CoreError`] when weighted-residual evaluation
    /// (`residuals_compiled_indexed_into`, called once per perturbation) fails
    /// — e.g. a coordinate-layout/output-buffer shape mismatch, or an
    /// out-of-bounds dataset scope on a graph with `dataset_index`-scoped nodes.
    pub fn fd_weighted_jacobian_rowmajor(&self, out: &mut Vec<f64>) -> Result<(), CoreError> {
        self.fd_jacobian_with_fallback(out).map(|_| ())
    }

    /// The tie that has no value one step away on either side of the installed
    /// point along some free parameter. The point then counts as isolated: a
    /// tie defined only there has no derivative, although its expression can be
    /// differentiated formally.
    ///
    /// Only the ties are evaluated, not the model, and only along the free
    /// parameters a divisor or a square root depends on. In any other parameter a tie is a
    /// polynomial, which can only fail by overflowing: its derivative at the
    /// installed point is the true one, and the trial points where it
    /// overflows are rejected.
    ///
    /// The steps are `√ε` of the parameters' own lengths at the first point asked about, kept in
    /// `steps` for the others: only their order of magnitude matters.
    fn isolated_tie(
        &self,
        probe: &mut Probe,
        steps: &mut Vec<f64>,
        ties: &mut TieWorkspace,
    ) -> Option<TieFailure> {
        let sources = self.compiled.tie_gradients.domain_sources();
        if sources.is_empty() {
            return None;
        }
        if steps.is_empty() {
            steps.extend(sources.iter().map(|&k| {
                let (node, param) = self.free_to_node_param[k];
                let values = &self.node_param_bufs[node];
                let length = self.compiled.nodes[node].primitive.feature_scales(values)[param];
                forward_step(length, values[param], 0.0) / self.scales[k]
            }));
        }
        let point = self.installed();
        probe.reset(point.params, point.node_param_bufs);
        sources.iter().zip(steps).find_map(|(&k, &mut h)| {
            let failure = point.perturb_one(k, h, probe, ties);
            point.undo(k, probe);
            failure
        })
    }
}

/// The scaled working value `value` as `(scaled, physical)`, reflected into the
/// physical `bounds`.
pub(crate) fn project(value: f64, scale: f64, (lo, hi): (f64, f64)) -> (f64, f64) {
    // Optimiser variable θ' → physical θ = θ' · s.
    let physical = value * scale;
    let bounded = if lo.is_finite() || hi.is_finite() {
        reflect_into_bounds(physical, lo, hi)
    } else {
        physical
    };
    (bounded / scale, bounded)
}

// ---------------------------------------------------------------------------
// LeastSquaresProblem implementation
// ---------------------------------------------------------------------------

impl LeastSquaresProblem<f64, Dyn, Dyn> for LmProblem<'_> {
    type ResidualStorage = Owned<f64, Dyn>;
    type JacobianStorage = Owned<f64, Dyn, Dyn>;
    type ParameterStorage = Owned<f64, Dyn>;

    /// Update free-parameter values with reflective bounds projection, writing
    /// directly into `node_param_bufs`.  O(n_free) Vec writes — no HashMap.
    ///
    /// When a proposed step overshoots a bound the value is reflected back into
    /// `[lo, hi]`.  For extreme overshoots (double-bounce) we fall back to
    /// parking at the violated bound. This path serves `lm-legacy` only; the
    /// faer LM family projects trial points onto the box in its driver instead
    /// (see [`apply_free_params`](LmProblem::apply_free_params)).
    fn set_params(&mut self, params: &DVector<f64>) {
        self.set_free_and_tied(params.as_slice());
    }

    fn params(&self) -> DVector<f64> {
        self.params.clone()
    }

    /// Weighted residual: `r[i] = (ŷ[i] − y[i]) / σ[i]`.
    fn residuals(&self) -> Option<DVector<f64>> {
        *self.residual_count.borrow_mut() += 1;
        let mut rejected = vec![0.0; self.y_concat.len()];
        if self.reject_unevaluable_point(&mut rejected) {
            return Some(DVector::from_vec(rejected));
        }
        let _t0 = Instant::now();
        let mut residual_buf = self.residual_buf.borrow_mut();
        if residual_buf.len() != self.y_concat.len() {
            residual_buf.resize(self.y_concat.len(), 0.0);
        }
        self.request_residuals(&mut residual_buf[..]).ok()?;

        let capacity = residual_buf.capacity().max(residual_buf.len());
        let residuals = std::mem::replace(&mut *residual_buf, Vec::with_capacity(capacity));
        *self.residual_time_ns.borrow_mut() += _t0.elapsed().as_nanos();
        Some(DVector::from_vec(residuals))
    }

    /// Weighted Jacobian: `J[i, j] = (∂ŷ[i]/∂θ[j]) / σ[i]`.
    ///
    /// The same matrix as the faer front end's
    /// ([`driver_jacobian`](LmProblem::driver_jacobian)).
    fn jacobian(&self) -> Option<DMatrix<f64>> {
        *self.jacobian_count.borrow_mut() += 1;
        let _t0 = Instant::now();
        let mut jacobian_buf = self.jacobian_buf.borrow_mut();
        self.driver_jacobian(&mut jacobian_buf).ok()?;

        // Point count = residual count (one y per point), NOT the strided coord
        // length: x_concat is n_points * n_dims for an n-D fit.
        let n_points = self.y_concat.len();
        let n_free = self.compiled.free_keys.len();
        if n_free == 0 {
            *self.jacobian_time_ns.borrow_mut() += _t0.elapsed().as_nanos();
            return Some(DMatrix::zeros(n_points, 0));
        }

        let jac = DMatrix::from_row_slice(n_points, n_free, &jacobian_buf);
        *self.jacobian_time_ns.borrow_mut() += _t0.elapsed().as_nanos();
        Some(jac)
    }
}

/// An [`LmProblem`] that gives `lm-legacy` no more than a number of residual
/// evaluations. The next one is refused, on which that solver stops where it is.
pub(crate) struct Limited<'a> {
    problem: LmProblem<'a>,
    limit: u64,
    refused: std::cell::Cell<bool>,
}

impl<'a> Limited<'a> {
    pub(crate) fn new(problem: LmProblem<'a>, limit: usize) -> Self {
        Self {
            problem,
            limit: limit as u64,
            refused: std::cell::Cell::new(false),
        }
    }

    /// The problem at its last accepted point if an evaluation was refused, else where the
    /// solver left it, and whether one was.
    pub(crate) fn into_inner(mut self) -> (LmProblem<'a>, bool) {
        let refused = self.refused.get();
        if refused {
            self.problem.put_back_accepted(|_| true);
        }
        (self.problem, refused)
    }
}

impl LeastSquaresProblem<f64, Dyn, Dyn> for Limited<'_> {
    type ResidualStorage = Owned<f64, Dyn>;
    type JacobianStorage = Owned<f64, Dyn, Dyn>;
    type ParameterStorage = Owned<f64, Dyn>;

    fn set_params(&mut self, params: &DVector<f64>) {
        LeastSquaresProblem::set_params(&mut self.problem, params);
    }

    fn params(&self) -> DVector<f64> {
        LeastSquaresProblem::params(&self.problem)
    }

    fn residuals(&self) -> Option<DVector<f64>> {
        if *self.problem.residual_count.borrow() >= self.limit {
            self.refused.set(true);
            return None;
        }
        self.problem.residuals()
    }

    fn jacobian(&self) -> Option<DMatrix<f64>> {
        self.problem.jacobian()
    }
}

// ---------------------------------------------------------------------------
// TrustRegionProblem implementation (faer-native core)
// ---------------------------------------------------------------------------

impl TrustRegionProblem for LmProblem<'_> {
    fn n_residuals(&self) -> usize {
        self.y_concat.len()
    }

    fn n_params(&self) -> usize {
        self.free_keys.len()
    }

    fn params(&self) -> Vec<f64> {
        self.params.iter().copied().collect()
    }

    fn set_params(&mut self, p: &[f64]) {
        self.set_free_and_tied(p);
    }

    /// The scaled free values, and the physical values of every node: with a `Parameter.scale`
    /// the second cannot be computed from the first to the last bit.
    fn checkpoint(&self) -> Vec<f64> {
        let physical = self.node_param_bufs.iter().flatten();
        self.params.iter().chain(physical).copied().collect()
    }

    fn restore(&mut self, point: &[f64]) -> Result<(), CoreError> {
        let physical = self.node_param_bufs.iter().map(Vec::len).sum::<usize>();
        if point.len() != self.params.len() + physical {
            return Err(CoreError::Solver(
                "the saved point has another length".into(),
            ));
        }
        let own = self.node_param_bufs.iter_mut().flatten();
        for (value, &saved) in self.params.iter_mut().chain(own).zip(point) {
            *value = saved;
        }
        self.current_tie_failure = None;
        Ok(())
    }

    /// Weighted residual `r[i] = (ŷ[i] − y[i]) / σ[i]` written into `r`; at
    /// a point where a tie fails, `+∞` (see
    /// [`reject_unevaluable_point`](LmProblem::reject_unevaluable_point)).
    fn residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        *self.residual_count.borrow_mut() += 1;
        let t0 = Instant::now();
        let mut buf = self.residual_buf.borrow_mut();
        if buf.len() != self.y_concat.len() {
            buf.resize(self.y_concat.len(), 0.0);
        }
        if !self.reject_unevaluable_point(&mut buf[..]) {
            self.request_residuals(&mut buf[..])?;
        }
        for (i, &v) in buf.iter().enumerate() {
            r[(i, 0)] = v;
        }
        *self.residual_time_ns.borrow_mut() += t0.elapsed().as_nanos();
        Ok(())
    }

    /// The geodesic curvature probe: an error where a tie fails or a model has no value, so the driver
    /// skips the acceleration, and no change to the record of trial points.
    fn probe_residuals_into(&mut self, mut r: MatMut<'_, f64>) -> Result<(), CoreError> {
        *self.residual_count.borrow_mut() += 1;
        if let Some(f) = &self.current_tie_failure {
            return Err(CoreError::Eval(f.to_string()));
        }
        let mut buf = vec![0.0; self.y_concat.len()];
        if let Some(e) = self.installed_residuals(&mut buf)? {
            return Err(CoreError::Eval(e.to_string()));
        }
        for (i, &v) in buf.iter().enumerate() {
            r[(i, 0)] = v;
        }
        Ok(())
    }

    /// Weighted Jacobian `J[i, j] = (∂ŷ[i]/∂θ[j]) / σ[i]` written into `jac`.
    ///
    /// Built by [`driver_jacobian`](LmProblem::driver_jacobian).
    fn jacobian_into(&mut self, mut jac: MatMut<'_, f64>) -> Result<(), CoreError> {
        *self.jacobian_count.borrow_mut() += 1;
        let t0 = Instant::now();
        // Point count = residual count (one y per point), NOT the strided coord
        // length: x_concat is n_points * n_dims for an n-D fit.
        let n_points = self.y_concat.len();
        let n_free = self.free_keys.len();

        let mut buf = self.jacobian_buf.borrow_mut();
        self.driver_jacobian(&mut buf)?;
        // Row-major `buf[i*n_free + j]` → faer column-major `jac[(i, j)]`.
        for i in 0..n_points {
            let base = i * n_free;
            for j in 0..n_free {
                jac[(i, j)] = buf[base + j];
            }
        }
        *self.jacobian_time_ns.borrow_mut() += t0.elapsed().as_nanos();
        Ok(())
    }

    fn normal_equations(&mut self, residuals: &Mat<f64>) -> Result<NormalEquations, CoreError> {
        *self.jacobian_count.borrow_mut() += 1;
        let t0 = Instant::now();
        self.rejecting_tie.take();
        let r = residuals.col_as_slice(0);
        let equations = self.driver_rows(|plan, rows| plan.normal_equations(rows, r));
        *self.jacobian_time_ns.borrow_mut() += t0.elapsed().as_nanos();
        equations
    }

    /// Not counted as a Jacobian: it is that of the last [`normal_equations`](Self::normal_equations) again.
    fn compressed_rows(&mut self, residuals: &Mat<f64>) -> Result<Mat<f64>, CoreError> {
        let r = residuals.col_as_slice(0);
        self.driver_rows(|plan, rows| plan.compressed_rows(rows, r))
    }

    /// Coleman–Li scaling `v_i ∈ (0,1]` = fraction of the box still available in
    /// the descent direction `−g_i`. `None` when no parameter is bounded.
    fn trust_scaling(&self, grad: &[f64]) -> Option<Vec<f64>> {
        let any_finite = self
            .bounds
            .iter()
            .any(|&(lo, hi)| lo.is_finite() || hi.is_finite());
        if !any_finite {
            return None;
        }
        let v = (0..self.free_keys.len())
            .map(|i| {
                let (lo, hi) = self.bounds[i];
                // The value in the units of the bounds; the ratio below has no unit.
                let x = self.params[i] * self.scales[i];
                let g = grad.get(i).copied().unwrap_or(0.0);
                // Distance to the bound the descent direction (−g) points toward.
                let dist = if g < 0.0 {
                    if hi.is_finite() {
                        hi - x
                    } else {
                        f64::INFINITY
                    }
                } else if g > 0.0 {
                    if lo.is_finite() {
                        x - lo
                    } else {
                        f64::INFINITY
                    }
                } else {
                    let du = if hi.is_finite() {
                        hi - x
                    } else {
                        f64::INFINITY
                    };
                    let dl = if lo.is_finite() {
                        x - lo
                    } else {
                        f64::INFINITY
                    };
                    du.min(dl)
                };
                // Scale-free: fraction of the box remaining in that direction.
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
            .collect();
        Some(v)
    }

    /// Box bounds in the optimiser's working units: the physical bounds
    /// divided by the per-parameter scale, `(lo / s_i, hi / s_i)` (`s_i > 0` is
    /// a rule of `spectrafit_graph::validate`). `None` when no free
    /// parameter has a finite bound, matching [`trust_scaling`](Self::trust_scaling).
    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        let any_finite = self
            .bounds
            .iter()
            .any(|&(lo, hi)| lo.is_finite() || hi.is_finite());
        if !any_finite {
            return None;
        }
        Some(
            self.bounds
                .iter()
                .zip(self.scales.iter())
                .map(|(&(lo, hi), &s)| (lo / s, hi / s))
                .collect(),
        )
    }
}

// ---------------------------------------------------------------------------
// Reflective bounds helper
// ---------------------------------------------------------------------------

/// Project `p` back into `[lo, hi]` using reflection.
///
/// If `p` overshoots `hi` by `δ`, return `hi − δ` (mirror from the upper wall).
/// If `p` undershoots `lo` by `δ`, return `lo + δ` (mirror from the lower wall).
/// For extreme overshoots (reflected value still outside bounds), fall back to
/// parking at the violated bound.  Infinite bounds are treated as unconstrained.
///
/// Near the largest float the mirror image of a finite `p` overflows although
/// the bound is finite: the value is parked on the bound then.
#[inline]
fn reflect_into_bounds(p: f64, lo: f64, hi: f64) -> f64 {
    let bound = if p < lo {
        lo
    } else if p > hi {
        hi
    } else {
        return p;
    };
    let reflected = 2.0 * bound - p;
    let has_image = reflected.is_finite() || (p.is_infinite() && !reflected.is_nan());
    if has_image && lo <= reflected && reflected <= hi {
        reflected.clamp(f64::MIN, f64::MAX)
    } else {
        bound
    }
}

/// Multiply each column `j` of a row-major `m × n` matrix in-place by `scales[j]`.
///
/// Used to apply the `Parameter.scale` chain-rule factor to a freshly built
/// Jacobian: the solver optimises `θ'_j = θ_j / s_j`, so its column is
/// `∂r/∂θ'_j = s_j · ∂r/∂θ_j`. Columns whose scale is exactly `1.0` are skipped,
/// so the all-default (unscaled) case leaves `buf` byte-for-byte unchanged.
#[inline]
fn scale_columns_rowmajor(buf: &mut [f64], n_rows: usize, n_cols: usize, scales: &[f64]) {
    debug_assert_eq!(scales.len(), n_cols, "one scale factor per column");
    // Fast path: nothing to do when no column is rescaled (preserves parity).
    if scales.iter().all(|&s| s == 1.0) {
        return;
    }
    for row in 0..n_rows {
        let base = row * n_cols;
        for (col, &s) in scales.iter().enumerate() {
            if s != 1.0 {
                buf[base + col] *= s;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The LM objective as a stand-alone cost (global search)
// ---------------------------------------------------------------------------

/// Compile `graph` with the per-dataset point boundaries of `datasets`, so a
/// node with `dataset_index = Some(i)` contributes to dataset `i`'s points
/// only. The same boundaries the LM-family pre-solve sets: cumulative point
/// counts, length `n_datasets + 1`.
///
/// # Errors
/// Returns [`CoreError`] when `CompiledGraph::compile(graph)` fails.
pub(crate) fn compile_scoped(
    graph: &FitGraphSpec,
    datasets: &[MeasurementSpec],
) -> Result<CompiledGraph, CoreError> {
    let mut cg = CompiledGraph::compile(graph)?;
    let mut offsets = Vec::with_capacity(datasets.len() + 1);
    let mut acc = 0usize;
    offsets.push(0);
    for ds in datasets {
        acc += ds.y.len();
        offsets.push(acc);
    }
    cg.dataset_offsets = offsets;
    Ok(cg)
}

/// The objective an LM-family fit minimises, `½ Σ ((ŷ − y)/σ)²`, as a
/// function of the free parameters in physical units.
///
/// Built on an [`LmProblem`] with the request's data, σ, bounds, tied
/// parameters and dataset scoping, and evaluated through the problem's own
/// [`set_free_and_tied`](LmProblem::set_free_and_tied) and
/// [`residuals_into`](TrustRegionProblem::residuals_into) into a faer column,
/// whose `½ ||r||²` is formed as the faer LM driver forms its cost. Every
/// `Parameter.scale` is taken as 1: the scale is a conditioning device of the
/// solver's working variables, not part of the objective, and with unit
/// scales the physical values pass through unchanged. Without a
/// `Parameter.scale` a point inside the box therefore costs exactly what the
/// LM driver records for it as a start (`cost_history[0]`). With one, the
/// driver starts from `value / scale · scale`, which can differ from `value`
/// in the last bit, so the two costs agree to rounding (a few ε relative)
/// rather than bit for bit.
pub(crate) struct WeightedObjective<'a> {
    problem: LmProblem<'a>,
    residual: Mat<f64>,
    /// Per dataset: its number of points and whether it carries σ.
    datasets: Vec<(usize, bool)>,
}

impl<'a> WeightedObjective<'a> {
    /// The objective of `graph` on `datasets`, with `cg` compiled by
    /// [`compile_scoped`] from the same graph and datasets. The datasets must
    /// carry no mask (a masked request is compacted before any solver runs).
    ///
    /// # Errors
    /// Returns [`CoreError`] when a free key does not resolve to a parameter
    /// of `graph`, or a tied target to a node parameter of `cg`.
    pub(crate) fn new(
        cg: &'a CompiledGraph,
        graph: &FitGraphSpec,
        datasets: &[MeasurementSpec],
    ) -> Result<Self, CoreError> {
        let mut all_params: HashMap<String, f64> = HashMap::new();
        for (id, parameters) in graph.parameter_sets() {
            for (pname, pspec) in parameters {
                all_params.insert(format!("{id}.{pname}"), pspec.value);
            }
        }
        let free_keys = cg.free_keys.clone();
        let free = free_parameters(cg, graph)?;
        let bounds: Vec<(f64, f64)> = free.iter().map(|p| (p.spec.min, p.spec.max)).collect();
        let start: Vec<f64> = free
            .iter()
            .map(|p| p.spec.value.clamp(p.spec.min, p.spec.max))
            .collect();

        let mut node_param_bufs: Vec<Vec<f64>> = (0..cg.nodes.len())
            .map(|i| {
                cg.node_params(i, &all_params)
                    .unwrap_or_else(|_| vec![0.0; cg.nodes[i].param_names.len()])
            })
            .collect();
        let free_to_node_param = cg.free_slots.clone();
        for (i, &(node_idx, param_pos)) in free_to_node_param.iter().enumerate() {
            node_param_bufs[node_idx][param_pos] = start[i];
        }
        let tied_to_node_param = cg.tied_slots.clone();

        let noise = NoiseModel::of(datasets);
        let sigma = noise.levels(datasets);
        let x_concat: Vec<f64> = datasets.iter().flat_map(point_major_x).collect();
        let y_concat: Vec<f64> = datasets
            .iter()
            .flat_map(|ds| ds.y.iter().copied())
            .collect();
        let m = y_concat.len();
        let n_free = free_keys.len();
        let problem = LmProblem {
            compiled: cg,
            free_keys,
            bounds,
            all_params,
            node_param_bufs,
            free_to_node_param,
            tied_to_node_param,
            x_concat,
            y_concat,
            params: DVector::from_vec(start),
            scales: vec![1.0; n_free],
            sigma,
            whitening: noise.whitening().cloned(),
            jacobian_mode: JacobianMode::Analytic,
            residual_buf: RefCell::new(vec![0.0; m]),
            jacobian_buf: RefCell::new(Vec::new()),
            plan: None,
            residual_count: RefCell::new(0),
            jacobian_count: RefCell::new(0),
            residual_time_ns: RefCell::new(0),
            jacobian_time_ns: RefCell::new(0),
            current_tie_failure: None,
            stop_tie_failure: RefCell::new(None),
            rejecting_tie: RefCell::new(None),
            tie_rejections: RefCell::new(0),
            outside_table: RefCell::new(None),
            accepted: RefCell::new(None),
            tie_scratch: RefCell::default(),
            node_curve: RefCell::default(),
        };
        Ok(WeightedObjective {
            problem,
            residual: Mat::zeros(m, 1),
            datasets: datasets
                .iter()
                .map(|ds| (ds.y.len(), ds.sigma.is_some()))
                .collect(),
        })
    }

    /// `½ Σ ((ŷ − y)/σ)²` at the free values `free` (physical units, in
    /// `free_keys` order), with the tied parameters recomputed from them.
    /// A point outside the box is reflected into it first, as the LM
    /// problem does. A residual that cannot be evaluated, a tie that cannot
    /// be evaluated included, costs `f64::INFINITY`; a non-finite model value
    /// gives a non-finite cost.
    pub(crate) fn cost(&mut self, free: &[f64]) -> f64 {
        if self.evaluate(free) {
            0.5 * self.residual.as_ref().squared_norm_l2()
        } else {
            f64::INFINITY
        }
    }

    /// Half the deviance at the free values `free`, every dataset without σ with the
    /// noise level that fits its residuals best:
    /// `½ [Σ_σ ((ŷ − y)/σ)² + Σ_u n_u ln(RSS_u/n_u)]`. The same point rules as
    /// [`cost`](Self::cost). A value that is not finite costs `f64::INFINITY`: a
    /// candidate that reproduces a dataset exactly, whose deviance is `−∞`, has no
    /// noise scale to be refined with and must not win the search.
    pub(crate) fn profiled_cost(&mut self, free: &[f64]) -> f64 {
        if !self.evaluate(free) {
            return f64::INFINITY;
        }
        let mut start = 0;
        let mut deviance = 0.0;
        for &(n, given) in &self.datasets {
            let part: f64 = (start..start + n)
                .map(|i| self.residual[(i, 0)].powi(2))
                .sum();
            deviance += if given {
                part
            } else {
                n as f64 * (part / n as f64).ln()
            };
            start += n;
        }
        if deviance.is_finite() {
            0.5 * deviance
        } else {
            f64::INFINITY
        }
    }

    /// Fill the weighted residuals at `free`; `false` when they cannot be evaluated.
    fn evaluate(&mut self, free: &[f64]) -> bool {
        self.problem.set_free_and_tied(free);
        let done =
            TrustRegionProblem::residuals_into(&mut self.problem, self.residual.as_mut()).is_ok();
        self.problem.take_stop_tie_failure();
        done
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trajectory::{fnv1a_vecs, recorded_points, Trajectory};
    use spectrafit_levenberg_marquardt::{
        init, minimize, postprocess, resume, step, terminate, LmState, StrategyConfig,
    };
    use spectrafit_types::{FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec};

    // ── helpers ──────────────────────────────────────────────────────────────
    //
    // Mirror `dispatch::tests`' helper style (`make_param`/`gaussian`) plus a
    // `build_test_problem` that replicates the index-buffer construction
    // `dispatch::prepare_lm_pre_solve` / `build_node_param_buffers` perform for
    // a real fit, so `LmProblem` methods can be unit-tested directly without
    // going through the public `fit()` entry point.

    fn make_param(value: f64, vary: bool) -> ParameterSpec {
        ParameterSpec {
            value,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary,
            expr: None,
            scale: None,
        }
    }

    /// Analytical Gaussian: A · exp(−(x−c)² / (2σ²))
    fn gaussian(x: f64, amplitude: f64, center: f64, sigma: f64) -> f64 {
        amplitude * (-(x - center).powi(2) / (2.0 * sigma * sigma)).exp()
    }

    /// Build a fully-wired `LmProblem` from a compiled graph and a flat
    /// `"node.param" -> value` map. `bounds`/`scales` are given in `free_keys`
    /// order (`cg.free_keys`); `x_concat`/`y_concat` are the caller's
    /// pre-concatenated point data.
    fn build_test_problem<'a>(
        cg: &'a CompiledGraph,
        all_params: &HashMap<String, f64>,
        bounds: Vec<(f64, f64)>,
        scales: Vec<f64>,
        x_concat: Vec<f64>,
        y_concat: Vec<f64>,
    ) -> LmProblem<'a> {
        let free_keys = cg.free_keys.clone();

        let node_param_bufs: Vec<Vec<f64>> = (0..cg.nodes.len())
            .map(|i| cg.node_params(i, all_params).unwrap())
            .collect();

        let free_to_node_param = cg.free_slots.clone();

        let tied_to_node_param = cg.tied_slots.clone();

        let init_params: Vec<f64> = free_keys
            .iter()
            .zip(scales.iter())
            .map(|(k, &s)| all_params[k] / s)
            .collect();

        let n_free = free_keys.len();
        let y_len = y_concat.len();

        LmProblem {
            compiled: cg,
            free_keys,
            bounds,
            all_params: all_params.clone(),
            node_param_bufs,
            free_to_node_param,
            tied_to_node_param,
            x_concat,
            y_concat,
            params: DVector::from_vec(init_params),
            scales,
            sigma: vec![1.0; y_len],
            whitening: None,
            jacobian_mode: JacobianMode::Analytic,
            residual_buf: RefCell::new(vec![0.0; y_len]),
            jacobian_buf: RefCell::new(vec![0.0; y_len * n_free]),
            plan: None,
            residual_count: RefCell::new(0),
            jacobian_count: RefCell::new(0),
            residual_time_ns: RefCell::new(0),
            jacobian_time_ns: RefCell::new(0),
            current_tie_failure: None,
            stop_tie_failure: RefCell::new(None),
            rejecting_tie: RefCell::new(None),
            tie_rejections: RefCell::new(0),
            outside_table: RefCell::new(None),
            accepted: RefCell::new(None),
            tie_scratch: RefCell::default(),
            node_curve: RefCell::default(),
        }
    }

    /// Single-Gaussian-node graph with `amplitude`/`center` free and `sigma`
    /// fixed, and no `expr_edges` (untied) — the base graph shared by several
    /// tests below.
    fn single_gaussian_graph(amplitude_vary: bool, center_vary: bool) -> FitGraphSpec {
        let mut params: HashMap<String, ParameterSpec> = HashMap::new();
        params.insert("amplitude".into(), make_param(5.0, amplitude_vary));
        params.insert("center".into(), make_param(0.0, center_vary));
        params.insert("sigma".into(), make_param(1.0, false));

        FitGraphSpec {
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
        }
    }

    fn single_gaussian_all_params() -> HashMap<String, f64> {
        let mut all_params: HashMap<String, f64> = HashMap::new();
        all_params.insert("g1.amplitude".into(), 5.0);
        all_params.insert("g1.center".into(), 0.0);
        all_params.insert("g1.sigma".into(), 1.0);
        all_params
    }

    /// Peaks `a`, `b` and a constant `k` whose `c` (in `[0, 1]`, start 0.5)
    /// divides in `b.sigma = a.sigma * k.c / k.c` (equal to `a.sigma` for
    /// every `c` but 0), and data on a baseline of -1000 that pull `c` far
    /// below its minimum, so the first trial points land on `c = 0` exactly.
    fn division_by_zero_fit() -> (FitGraphSpec, MeasurementSpec) {
        let free = |value: f64, min: f64, max: f64| ParameterSpec {
            value,
            min,
            max,
            vary: true,
            expr: None,
            scale: None,
        };
        let peak = |id: &str, center: f64| ModelNodeSpec {
            shared: Default::default(),
            id: id.into(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: None,
            parameters: [
                (
                    "amplitude".to_string(),
                    free(2.0, f64::NEG_INFINITY, f64::INFINITY),
                ),
                (
                    "center".to_string(),
                    free(center, f64::NEG_INFINITY, f64::INFINITY),
                ),
                ("sigma".to_string(), free(0.8, 0.05, f64::INFINITY)),
            ]
            .into_iter()
            .collect(),
            table: None,
        };
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![
                peak("a", -1.5),
                peak("b", 1.5),
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "k".into(),
                    model_type: ModelTypeStr::Constant,
                    dataset_index: None,
                    parameters: [("c".to_string(), free(0.5, 0.0, 1.0))]
                        .into_iter()
                        .collect(),
                    table: None,
                },
            ],
            expr_edges: vec![spectrafit_types::ExprEdge {
                target_node: "b".into(),
                target_param: "sigma".into(),
                expression: "a.sigma * k.c / k.c".into(),
            }],
        };
        let x: Vec<f64> = (0..81).map(|i| -6.0 + 12.0 * f64::from(i) / 80.0).collect();
        let y = x
            .iter()
            .map(|&t| gaussian(t, 2.0, -1.5, 0.8) + gaussian(t, 2.0, 1.5, 0.8) - 1000.0)
            .collect();
        let data = MeasurementSpec {
            schema_version: None,
            x: vec![x],
            y,
            sigma: None,
            label: None,
            mask: None,
            nonfinite: None,
            noise: None,
        };
        (graph, data)
    }

    /// The `LmProblem` of `graph` with every parameter at its `value`, no
    /// bounds and unit scales, on two placeholder points.
    fn unbounded_problem_of<'g>(cg: &'g CompiledGraph, graph: &FitGraphSpec) -> LmProblem<'g> {
        let all_params: HashMap<String, f64> = graph
            .nodes
            .iter()
            .flat_map(|n| {
                n.parameters
                    .iter()
                    .map(move |(p, s)| (format!("{}.{p}", n.id), s.value))
            })
            .collect();
        let n_free = cg.free_keys.len();
        build_test_problem(
            cg,
            &all_params,
            vec![(f64::NEG_INFINITY, f64::INFINITY); n_free],
            vec![1.0; n_free],
            vec![0.0, 1.0],
            vec![0.0, 0.0],
        )
    }

    /// `k.c` in `[0, hi]` with a scale for which `hi / s · s` lies beyond `hi`.
    /// A step far beyond the bound parks it on `hi`; going back there installs
    /// `hi / s · s`, which is reflected below `hi`, where the tie has its pole.
    /// The accepted point is then put back exactly as it was. A trial with a
    /// failing tie stays one, and where no tie fails the point is computed
    /// again as before.
    #[test]
    fn going_back_to_an_accepted_point_never_fails_a_tie() {
        let (hi, scale) = (0.1_f64, 11.0);
        let beyond = hi / scale * scale;
        assert!(beyond > hi, "the scale must move the bound outwards");
        let below = (2.0 * hi - beyond) / scale * scale;
        assert!(below < beyond, "{below} {beyond}");
        for (pole, put_back) in [(below, true), (7.0, false)] {
            let (mut graph, _) = division_by_zero_fit();
            graph.expr_edges[0].expression =
                format!("a.sigma * (k.c - {pole:?}) / (k.c - {pole:?})");
            let cg = CompiledGraph::compile(&graph).expect("graph should compile");
            let mut problem = unbounded_problem_of(&cg, &graph);
            let c = cg.free_keys.iter().position(|k| k == "k.c").expect("k.c");
            problem.bounds[c] = (0.0, hi);
            problem.scales[c] = scale;
            let with_c = |problem: &LmProblem<'_>, v: f64| {
                let mut p = problem.params.clone();
                p[c] = v / scale;
                p
            };
            let far = with_c(&problem, 50.0);
            problem.set_free_and_tied(far.as_slice());
            let (accepted, values) = (problem.params.clone(), problem.to_flat());
            assert_eq!(values["k.c"], hi);
            assert!(LeastSquaresProblem::jacobian(&problem).is_some());

            let trial = with_c(&problem, 0.05);
            problem.set_free_and_tied(trial.as_slice());
            assert_ne!(problem.to_flat(), values);
            let at_pole = with_c(&problem, below);
            problem.set_free_and_tied(at_pole.as_slice());
            assert_eq!(problem.current_tie_failure.is_some(), put_back);
            if put_back {
                // A point with a failing tie is never one to put back.
                let failing = problem.params.clone();
                assert!(LeastSquaresProblem::jacobian(&problem).is_none());
                problem.set_free_and_tied(failing.as_slice());
                assert!(problem.current_tie_failure.is_some());
            }

            problem.set_free_and_tied(accepted.as_slice());
            assert!(
                problem.current_tie_failure.is_none(),
                "{:?}",
                problem.current_tie_failure
            );
            assert!(problem.to_flat().values().all(|v| v.is_finite()));
            assert_eq!(problem.to_flat() == values, put_back);
            assert_eq!(problem.params == accepted, put_back);
        }
    }

    /// A step mirrored at a bound can land on the largest float, whose scaled
    /// value overflows on the way back, with ties or without: the accepted
    /// point is put back then too. A trial that overflows stays what it is,
    /// and is rejected.
    #[test]
    fn going_back_to_an_accepted_point_never_makes_a_free_value_infinite() {
        let scale = 3.0;
        let (tied, _) = division_by_zero_fit();
        let mut untied = tied.clone();
        untied.expr_edges.clear();
        for graph in [&tied, &untied] {
            let cg = CompiledGraph::compile(graph).expect("graph should compile");
            let mut problem = unbounded_problem_of(&cg, graph);
            let a = cg.free_keys.iter().position(|k| k == "a.amplitude");
            let a = a.expect("a.amplitude");
            problem.scales[a] = scale;
            // Mirrored: 2 · 1e292 above the largest float but one.
            problem.bounds[a] = (1e292, f64::INFINITY);
            let mut near = problem.params.clone();
            near[a] = -(f64::MAX / scale).next_down();
            problem.set_free_and_tied(near.as_slice());
            let (accepted, values) = (problem.params.clone(), problem.to_flat());
            assert!(
                (accepted[a] * scale).is_infinite(),
                "the way back overflows"
            );
            assert_eq!(values["a.amplitude"], f64::MAX);
            assert!(LeastSquaresProblem::jacobian(&problem).is_some());

            let mut beyond = near.clone();
            beyond[a] = accepted[a].next_up();
            problem.set_free_and_tied(beyond.as_slice());
            let trial = LeastSquaresProblem::residuals(&problem).expect("answered");
            assert!(trial.iter().all(|r| *r == f64::INFINITY), "{trial:?}");

            problem.set_free_and_tied(accepted.as_slice());
            assert_eq!(problem.to_flat(), values);
            assert_eq!(problem.params, accepted);
        }
    }

    /// A solver that stops at a trial with a failing tie or an infinite free
    /// value goes back to the point of the last Jacobian, with ties or without;
    /// any other point is left alone, and so is one before the first Jacobian.
    #[test]
    fn a_solver_never_leaves_the_problem_at_a_trial_that_has_no_values() {
        let (tied, _) = division_by_zero_fit();
        let mut untied = tied.clone();
        untied.expr_edges.clear();
        for (graph, bad, goes_back) in [
            (&tied, 0.0, true),
            (&tied, f64::INFINITY, true),
            (&untied, f64::INFINITY, true),
            (&tied, 0.25, false),
            (&untied, 0.0, false),
        ] {
            let cg = CompiledGraph::compile(graph).expect("graph should compile");
            let mut problem = unbounded_problem_of(&cg, graph);
            let c = cg.free_keys.iter().position(|k| k == "k.c").expect("k.c");
            let start = problem.params.clone();
            let mut trial = start.clone();
            trial[c] = bad;
            problem.set_free_and_tied(trial.as_slice());
            problem.leave_rejected_point();
            assert_eq!(problem.params, trial, "no point to go back to");

            problem.set_free_and_tied(start.as_slice());
            let accepted = problem.to_flat();
            assert!(LeastSquaresProblem::jacobian(&problem).is_some());
            problem.set_free_and_tied(trial.as_slice());
            problem.leave_rejected_point();
            assert_eq!(problem.to_flat() == accepted, goes_back, "{bad}");
            assert_eq!(problem.params == start, goes_back, "{bad}");
            assert!(problem.current_tie_failure.is_none());
        }
    }

    /// At `k.c = 0` no tied slot keeps a value of an earlier point, the
    /// failure names `b.sigma`, and the point is answered with an infinite
    /// residual (a rejected trial). A fit whose tie divides by zero at every
    /// point near the accepted one (`k.c` off the integers, start 1) ends
    /// with `success == false`, the target in the message and
    /// `numerical_error`, at the accepted point.
    #[test]
    fn apply_tied_reports_division_by_zero() {
        let (graph, data) = division_by_zero_fit();
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        let mut problem = unbounded_problem_of(&cg, &graph);
        let c_col = cg
            .free_keys
            .iter()
            .position(|k| k == "k.c")
            .expect("k.c is free");
        let mut at_zero: Vec<f64> = problem.params.iter().copied().collect();
        at_zero[c_col] = 0.0;
        problem.set_free_and_tied(&at_zero);
        let stale = problem
            .tied_to_node_param
            .iter()
            .filter(|&&(ni, pp)| !problem.node_param_bufs[ni][pp].is_nan())
            .count();
        assert_eq!(stale, 0, "a tied slot kept a value from an earlier point");
        let failure = problem
            .current_tie_failure
            .clone()
            .expect("failure recorded");
        assert_eq!(failure.target, "b.sigma");
        assert!(failure.cause.contains("division by zero"), "{failure:?}");
        let mut r = Mat::<f64>::zeros(2, 1);
        TrustRegionProblem::residuals_into(&mut problem, r.as_mut())
            .expect("an unevaluable point is rejected, not an error");
        assert!(r[(0, 0)] == f64::INFINITY && r[(1, 0)] == f64::INFINITY);
        assert_eq!(problem.take_stop_tie_failure(), Some(failure));

        let mut no_escape = graph.clone();
        no_escape.nodes[2].parameters.get_mut("c").expect("c").value = 1.0;
        no_escape.expr_edges[0].expression = "a.sigma / (1 / ((k.c - ((k.c + 4503599627370496) \
             - 4503599627370496)) * 1e308 * 1e308 + 1))"
            .into();
        for solver in ["lm", "trf"] {
            let options = spectrafit_types::FitOptionsSpec {
                solver: solver.into(),
                ..spectrafit_types::FitOptionsSpec::default()
            };
            let result =
                crate::fit(&no_escape, vec![data.clone()], &options).expect("the fit returns");
            assert!(!result.success, "{solver}: success with an unevaluable tie");
            assert!(
                result.message.contains("b.sigma"),
                "{solver}: {}",
                result.message
            );
            assert_eq!(
                result.termination,
                Some(spectrafit_types::TerminationKind::NumericalError),
                "{solver}"
            );
            assert!(
                result.message.contains("division by zero"),
                "{}",
                result.message
            );
            let p = &result.parameters;
            assert_eq!(p["k.c"].value, 1.0, "{solver}: not the accepted point");
            assert_eq!(p["b.sigma"].value, p["a.sigma"].value, "{solver}: stale");
        }
    }

    /// `k.c` with the tie `b.sigma = a.sigma * k.c / (denominator)`, every
    /// parameter but `k.c` fixed, `k.c` starting at `c0`.
    fn fd_tie_problem_graph(denominator: &str, c0: f64) -> FitGraphSpec {
        let fixed = |v: f64| make_param(v, false);
        let mut graph = single_gaussian_graph(false, false);
        graph.nodes[0].id = "a".into();
        let mut b = graph.nodes[0].clone();
        b.id = "b".into();
        graph.nodes.push(b);
        graph.nodes.push(ModelNodeSpec {
            shared: Default::default(),
            id: "k".into(),
            model_type: ModelTypeStr::Constant,
            dataset_index: None,
            parameters: [("c".to_string(), make_param(c0, true))]
                .into_iter()
                .collect(),
            table: None,
        });
        graph.nodes[0].parameters.insert("sigma".into(), fixed(1.0));
        graph.expr_edges.push(spectrafit_types::ExprEdge {
            target_node: "b".into(),
            target_param: "sigma".into(),
            expression: format!("a.sigma * k.c / ({denominator})"),
        });
        graph
    }

    /// A denominator that is 1 up to `k.c = c0` and not a number at any step above.
    fn not_above(c0: f64) -> String {
        format!("1 + 0 * (1.7976931348623157e308 + (k.c - {c0:?}) * 1e308)")
    }

    /// A forward perturbation at which the tie fails is replaced by a
    /// backward one: the column is finite and no stop is recorded.
    #[test]
    fn fd_jacobian_steps_back_when_the_forward_point_fails_a_tie() {
        let graph = fd_tie_problem_graph(&not_above(1.0), 1.0);
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        let problem = unbounded_problem_of(&cg, &graph);
        assert!(problem.current_tie_failure.is_none() && problem.has_tied());
        let mut out = Vec::new();
        problem
            .driver_fd_jacobian(&mut out)
            .expect("one side evaluates");
        assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
        assert_eq!(problem.take_stop_tie_failure(), None);
    }

    /// The geodesic curvature probe at a point where a tie fails is an error
    /// (the driver skips the acceleration), not a rejected trial: no record,
    /// no count.
    #[test]
    fn a_failing_probe_is_not_a_rejected_trial() {
        let (graph, _) = division_by_zero_fit();
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        let mut problem = unbounded_problem_of(&cg, &graph);
        let c_col = cg.free_keys.iter().position(|k| k == "k.c").expect("k.c");
        let mut at_zero: Vec<f64> = problem.params.iter().copied().collect();
        at_zero[c_col] = 0.0;
        problem.set_free_and_tied(&at_zero);
        let mut r = Mat::<f64>::zeros(2, 1);
        assert!(TrustRegionProblem::probe_residuals_into(&mut problem, r.as_mut()).is_err());
        assert_eq!(*problem.tie_rejections.borrow(), 0);
        assert_eq!(problem.take_stop_tie_failure(), None);
    }

    /// The record of the tie that rejects trials outlives a trial at which every tie evaluates and the rows read
    /// again at the accepted point; the Jacobian for the next step ends it, held as a whole or in parts. The
    /// curve a Poisson fit asks for counts as a trial, the geodesic probe does not.
    #[test]
    fn the_rejecting_tie_is_kept_until_the_next_step_is_prepared() {
        let (graph, _) = division_by_zero_fit();
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        let c = cg.free_keys.iter().position(|k| k == "k.c").expect("k.c");
        let mut in_parts = unbounded_problem_of(&cg, &graph);
        in_parts.plan = Some(RowPlan::chunked(2, cg.free_keys.len()));
        for mut problem in [unbounded_problem_of(&cg, &graph), in_parts] {
            let accepted = TrustRegionProblem::params(&problem);
            let mut failing = accepted.clone();
            failing[c] = 0.0;
            let mut r = Mat::<f64>::zeros(2, 1);
            let target =
                |p: &LmProblem<'_>| p.rejecting_tie.borrow().as_ref().map(|f| f.target.clone());
            let kept = Some("b.sigma".to_string());

            problem.set_free_and_tied(&failing);
            assert!(TrustRegionProblem::probe_residuals_into(&mut problem, r.as_mut()).is_err());
            assert_eq!(target(&problem), None, "a probe is no trial");
            problem.curve().expect("an infinite curve");
            assert_eq!(target(&problem), kept, "a trial of a Poisson fit");
            problem.rejecting_tie.take();
            problem.residuals_into(r.as_mut()).expect("rejected");
            assert_eq!(target(&problem), kept, "a trial");

            problem.set_free_and_tied(&accepted);
            problem.residuals_into(r.as_mut()).expect("evaluates");
            assert!(problem.stop_tie_failure.borrow().is_none());
            assert_eq!(target(&problem), kept, "after a trial that evaluates");
            if problem.plan.is_some() {
                problem.compressed_rows(&r).expect("rows");
                assert_eq!(target(&problem), kept, "after the rows of the same point");
                problem.normal_equations(&r).expect("equations");
            } else {
                let mut j = Mat::<f64>::zeros(2, cg.free_keys.len());
                problem.jacobian_into(j.as_mut()).expect("a Jacobian");
            }
            assert_eq!(target(&problem), None, "the step was accepted");
        }
    }

    /// Below an upper bound the forward step flips to a backward one; when
    /// the tie fails there and the forward fallback is folded back onto the
    /// point by the bound (`hi = base + h/2`), the column has no step: a
    /// recorded failure, not a silent zero column.
    #[test]
    fn fd_fallback_folded_onto_the_point_is_a_failure() {
        let not_below = "1 + 0 * (1.7976931348623157e308 - (k.c - 1) * 1e308)";
        let graph = fd_tie_problem_graph(not_below, 1.0);
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        let mut problem = unbounded_problem_of(&cg, &graph);
        let h = problem.installed().steps(&mut TieWorkspace::default())[0];
        assert_eq!(h, f64::EPSILON.sqrt());
        problem.bounds = vec![(f64::NEG_INFINITY, 1.0 + h / 2.0)];
        assert!(
            problem.current_tie_failure.is_none(),
            "the point itself evaluates"
        );
        let mut out = Vec::new();
        let err = problem
            .driver_fd_jacobian(&mut out)
            .expect_err("no step on either side");
        assert!(err.to_string().contains("'b.sigma'"), "{err}");
    }

    /// With the tie failing on both sides of the point, the driver's
    /// Jacobian is an error naming the target (no step can be formed), while
    /// the post-fit Jacobian returns a NaN column.
    #[test]
    fn fd_jacobian_without_an_evaluable_side_stops_the_driver() {
        // Infinity minus infinity on both sides.
        let far = "(k.c - 1) * 1e300 * 1e300";
        let graph = fd_tie_problem_graph(&format!("1 + {far} - {far}"), 1.0);
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        let problem = unbounded_problem_of(&cg, &graph);
        assert!(
            problem.current_tie_failure.is_none(),
            "the point itself evaluates"
        );
        let mut out = Vec::new();
        problem
            .fd_weighted_jacobian_rowmajor(&mut out)
            .expect("post-fit form");
        assert!(out.iter().all(|v| v.is_nan()), "{out:?}");
        let err = problem
            .driver_fd_jacobian(&mut out)
            .expect_err("no side evaluates");
        assert!(err.to_string().contains("'b.sigma'"), "{err}");
        assert_eq!(
            problem.take_stop_tie_failure().map(|f| f.target),
            Some("b.sigma".to_string())
        );
    }

    // ── fd_weighted_jacobian_rowmajor: upper-bound step-flip (line ~250) ─────

    #[test]
    fn fd_jacobian_flips_step_direction_at_upper_bound() {
        // `amplitude` sits exactly at its upper bound; the default forward FD
        // step would push it past the bound, so `fd_weighted_jacobian_rowmajor`
        // must flip to a backward step instead of reflecting garbage.
        let graph = single_gaussian_graph(true, false);
        let all_params = single_gaussian_all_params();

        let x = vec![-1.0, 0.0, 1.0];
        let y: Vec<f64> = x.iter().map(|&xi| gaussian(xi, 5.0, 0.0, 1.0)).collect();

        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        let problem = build_test_problem(
            &cg,
            &all_params,
            vec![(0.0, 5.0)], // amplitude pinned exactly at its upper bound
            vec![1.0],
            x,
            y,
        );

        let mut out = Vec::new();
        problem
            .fd_weighted_jacobian_rowmajor(&mut out)
            .expect("finite-difference Jacobian should succeed at a boundary point");

        assert_eq!(out.len(), problem.y_concat.len());
        assert!(out.iter().all(|v| v.is_finite()));
        // The backward difference must reproduce the analytic amplitude column
        // ∂r/∂A = exp(−x²/2) (σ_w = 1), not a reflected/folded one.
        let reference: Vec<f64> = problem
            .x_concat
            .iter()
            .map(|&xi| gaussian(xi, 1.0, 0.0, 1.0))
            .collect();
        let err = column_rel_err(&out, 1, 0, &reference);
        assert!(
            err <= TIED_FD_RTOL,
            "upper-bound column rel err = {err:.3e}"
        );
        // The base point must be restored exactly after the perturb/backward-diff.
        assert_eq!(problem.params[0], 5.0);
    }

    // ── fd_weighted_jacobian_rowmajor: step at θ = 0 ─────────────────────────
    //
    // The tied path differentiates the weighted residual by forward differences.
    // With the old step `1e-7 · max(|θ|, 1e-7)` a free parameter at (or within
    // 1e-7 of) zero got `h = 1e-14`, and the column was dominated by rounding in
    // the residuals: an error of order 1e-2 relative. The cases below are the
    // ones the EELS fits hit — a centre at 0 and an amplitude held on its lower
    // bound of 0 — checked against the analytic chain-rule column.

    /// Column error threshold, `‖fd − ref‖∞ / ‖ref‖∞`, for the tied-path
    /// forward-difference Jacobian against the analytic chain-rule column.
    /// A forward difference with a non-collapsing step is accurate to about
    /// `√ε ≈ 1.5e-8` relative on this problem; `h = 1e-14` gives about 1e-2.
    const TIED_FD_RTOL: f64 = 1e-6;

    /// `‖fd − ref‖∞ / ‖ref‖∞` over one Jacobian column (row-major `fd`, `nf`
    /// columns). `reference` must not be identically zero.
    fn column_rel_err(fd: &[f64], nf: usize, k: usize, reference: &[f64]) -> f64 {
        let mut diff = 0.0_f64;
        let mut norm = 0.0_f64;
        for (i, &r) in reference.iter().enumerate() {
            // `f64::max` drops a NaN operand, so carry it explicitly.
            let e = (fd[i * nf + k] - r).abs();
            diff = if e.is_nan() || diff.is_nan() {
                f64::NAN
            } else {
                diff.max(e)
            };
            norm = norm.max(r.abs());
        }
        assert!(norm > 0.0, "reference column {k} is identically zero");
        diff / norm
    }

    /// Two unit-width Gaussians with `g2.center = g1.center + 1` (an
    /// expression tie, which the forced FD Jacobian re-applies). Free: `g1.amplitude`,
    /// `g1.center`, `g2.amplitude`; both sigmas fixed at 1.
    fn tied_two_gaussian_graph(a1: f64, c1: f64, a2: f64) -> FitGraphSpec {
        let mut p1: HashMap<String, ParameterSpec> = HashMap::new();
        p1.insert("amplitude".into(), make_param(a1, true));
        p1.insert("center".into(), make_param(c1, true));
        p1.insert("sigma".into(), make_param(1.0, false));
        let mut p2: HashMap<String, ParameterSpec> = HashMap::new();
        p2.insert("amplitude".into(), make_param(a2, true));
        p2.insert("center".into(), make_param(c1 + 1.0, false));
        p2.insert("sigma".into(), make_param(1.0, false));
        FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".into(),
            nodes: vec![
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "g1".into(),
                    model_type: ModelTypeStr::Gaussian,
                    dataset_index: None,
                    parameters: p1.into_iter().collect(),
                    table: None,
                },
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "g2".into(),
                    model_type: ModelTypeStr::Gaussian,
                    dataset_index: None,
                    parameters: p2.into_iter().collect(),
                    table: None,
                },
            ],
            expr_edges: vec![spectrafit_types::ExprEdge {
                target_node: "g2".into(),
                target_param: "center".into(),
                expression: "g1.center + 1".into(),
            }],
        }
    }

    /// Worst column error of the tied FD Jacobian at `(a1, c1, a2)` with
    /// `g2.amplitude` in the physical interval `g2_amplitude_bounds` and the
    /// given per-free-key scales (`scale_of(key)`), one entry per free key:
    /// `(key, error)`.
    fn tied_fd_column_errors(
        a1: f64,
        c1: f64,
        a2: f64,
        g2_amplitude_bounds: (f64, f64),
        scale_of: impl Fn(&str) -> f64,
    ) -> Vec<(String, f64)> {
        let graph = tied_two_gaussian_graph(a1, c1, a2);
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        assert!(!cg.tied_plan.is_empty(), "g2.center must be a tied target");

        let mut all_params: HashMap<String, f64> = HashMap::new();
        all_params.insert("g1.amplitude".into(), a1);
        all_params.insert("g1.center".into(), c1);
        all_params.insert("g1.sigma".into(), 1.0);
        all_params.insert("g2.amplitude".into(), a2);
        all_params.insert("g2.center".into(), c1 + 1.0);
        all_params.insert("g2.sigma".into(), 1.0);

        // Non-zero residuals: the data come from a different parameter set, so
        // rounding in r is of the size of the data, as in a real fit.
        let x: Vec<f64> = (0..91).map(|i| -4.0 + 0.1 * f64::from(i)).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|&xi| gaussian(xi, 5.0, 0.3, 1.0) + gaussian(xi, 2.0, 1.3, 1.0))
            .collect();

        let bounds: Vec<(f64, f64)> = cg
            .free_keys
            .iter()
            .map(|k| match k.as_str() {
                "g2.amplitude" => g2_amplitude_bounds,
                _ => (f64::NEG_INFINITY, f64::INFINITY),
            })
            .collect();
        let scales: Vec<f64> = cg.free_keys.iter().map(|k| scale_of(k)).collect();
        let mut problem =
            build_test_problem(&cg, &all_params, bounds, scales.clone(), x.clone(), y);
        let base: Vec<f64> = problem.params.iter().copied().collect();
        problem.set_free_and_tied(&base);

        let nf = cg.free_keys.len();
        let mut fd = Vec::new();
        problem
            .fd_weighted_jacobian_rowmajor(&mut fd)
            .expect("finite-difference Jacobian should succeed");

        // Analytic chain-rule columns of r = ŷ − y (σ = 1), in the optimiser's
        // scaled variable θ' = θ / s, i.e. multiplied by s.
        let c2 = c1 + 1.0;
        let g1 = |xi: f64| (-(xi - c1).powi(2) / 2.0).exp();
        let g2 = |xi: f64| (-(xi - c2).powi(2) / 2.0).exp();
        cg.free_keys
            .iter()
            .enumerate()
            .map(|(k, key)| {
                let s = scales[k];
                let reference: Vec<f64> = x
                    .iter()
                    .map(|&xi| {
                        s * match key.as_str() {
                            "g1.amplitude" => g1(xi),
                            "g1.center" => a1 * (xi - c1) * g1(xi) + a2 * (xi - c2) * g2(xi),
                            "g2.amplitude" => g2(xi),
                            other => panic!("unexpected free key {other}"),
                        }
                    })
                    .collect();
                (key.clone(), column_rel_err(&fd, nf, k, &reference))
            })
            .collect()
    }

    #[test]
    fn fd_tied_jacobian_column_accurate_at_zero_parameters() {
        // `g1.center` at exactly 0 (and within 1e-12 of it), g2.amplitude
        // held exactly on its lower bound 0.
        let mut failures = Vec::new();
        for c1 in [0.0, 1e-12, -1e-12] {
            for (key, err) in tied_fd_column_errors(5.0, c1, 0.0, (0.0, f64::INFINITY), |_| 1.0) {
                eprintln!("tied FD c1 = {c1:e}: {key} column rel err = {err:.3e}");
                if err.is_nan() || err > TIED_FD_RTOL {
                    failures.push(format!("c1 = {c1:e}, {key}: {err:.3e}"));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "tied FD Jacobian column error above {TIED_FD_RTOL:e}: {failures:?}"
        );
    }

    #[test]
    fn fd_tied_jacobian_floor_follows_parameter_scale() {
        // The step floor is applied in the optimiser's scaled units, so a
        // `Parameter.scale` of 10 on g2.amplitude sets its typical magnitude:
        // the physical step at 0 is 10 · √ε. The column (in scaled units, 10× the
        // physical one) must still match the analytic reference.
        let scale_of = |k: &str| if k == "g2.amplitude" { 10.0 } else { 1.0 };
        let errs = tied_fd_column_errors(5.0, 0.0, 0.0, (0.0, f64::INFINITY), scale_of);
        for (key, err) in &errs {
            eprintln!("tied FD, scale 10 on g2.amplitude: {key} column rel err = {err:.3e}");
        }
        assert!(
            errs.iter().all(|(_, e)| *e <= TIED_FD_RTOL),
            "tied FD Jacobian column error above {TIED_FD_RTOL:e}: {errs:?}"
        );
    }

    #[test]
    fn fd_tied_jacobian_bound_interval_narrower_than_step() {
        // With a non-collapsing step a bound interval can be narrower than the
        // step itself: g2.amplitude at 0 in [0, 1e-7] with scale 10 has a
        // physical forward step of 10 · √ε ≈ 1.5e-7. The forward step overshoots
        // the upper bound, and the flipped backward step overshoots the lower
        // one; `reflect_into_bounds` then parks the value back at 0, so neither
        // direction perturbs the parameter. The step must stay inside the
        // interval, and the column must still match the analytic reference.
        let scale_of = |k: &str| if k == "g2.amplitude" { 10.0 } else { 1.0 };
        let errs = tied_fd_column_errors(5.0, 0.0, 0.0, (0.0, 1e-7), scale_of);
        for (key, err) in &errs {
            eprintln!("tied FD, g2.amplitude in [0, 1e-7]: {key} column rel err = {err:.3e}");
        }
        assert!(
            errs.iter().all(|(_, e)| *e <= TIED_FD_RTOL),
            "tied FD Jacobian column error above {TIED_FD_RTOL:e}: {errs:?}"
        );
    }

    #[test]
    fn fd_jacobian_zero_column_when_bounds_pin_a_free_parameter() {
        // A free parameter with `lo == hi` cannot move in either direction: the
        // step is 0, and the column must be 0 rather than 0/0 = NaN.
        let graph = single_gaussian_graph(true, false);
        let all_params = single_gaussian_all_params();
        let x = vec![-1.0, 0.0, 1.0];
        let y: Vec<f64> = x.iter().map(|&xi| gaussian(xi, 4.0, 0.0, 1.0)).collect();
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        let problem = build_test_problem(&cg, &all_params, vec![(5.0, 5.0)], vec![1.0], x, y);

        let mut out = Vec::new();
        problem
            .fd_weighted_jacobian_rowmajor(&mut out)
            .expect("finite-difference Jacobian should succeed");
        assert_eq!(out, vec![0.0; 3]);
        assert_eq!(problem.params[0], 5.0);
    }

    // ── LeastSquaresProblem::jacobian: n_free == 0 branch (lines ~338-339) ───

    #[test]
    fn jacobian_returns_zero_width_matrix_when_all_params_fixed() {
        let graph = single_gaussian_graph(false, false);
        let all_params = single_gaussian_all_params();

        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        assert!(cg.free_keys.is_empty(), "every param is fixed");

        let x = vec![0.0, 1.0, 2.0];
        let y = vec![0.0, 0.0, 0.0];
        let problem = build_test_problem(&cg, &all_params, vec![], vec![], x, y);

        let jac = problem
            .jacobian()
            .expect("jacobian() should succeed even with zero free params");
        assert_eq!(jac.nrows(), 3);
        assert_eq!(jac.ncols(), 0);
    }

    // ── TrustRegionProblem::residuals_into / jacobian_into (lines ~379, 388,
    //    430) — a real `fit()` call never exercises the resize branch because
    //    it always pre-sizes `residual_buf` to `y_concat.len()` up front, and
    //    never calls these `MatMut`-based trait methods at all (the faer LM
    //    driver is the only caller, and this graph has no tied params so it
    //    also covers the analytic, non-FD `jacobian_into` branch). ─────────

    #[test]
    fn trust_region_residuals_into_resizes_buf_and_jacobian_into_is_analytic() {
        let graph = single_gaussian_graph(true, true);
        let all_params = single_gaussian_all_params();

        let x = vec![-1.0, 0.0, 1.0, 2.0];
        let y: Vec<f64> = x.iter().map(|&xi| gaussian(xi, 5.0, 0.0, 1.0)).collect();

        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        let mut problem = build_test_problem(
            &cg,
            &all_params,
            vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
            vec![1.0; 2],
            x,
            y,
        );
        assert!(!problem.has_tied());

        // Force the scratch buffer to the wrong length so `residuals_into`
        // must resize it before writing.
        *problem.residual_buf.borrow_mut() = Vec::new();

        let m = problem.y_concat.len();
        let mut r = faer::Mat::<f64>::zeros(m, 1);
        problem
            .residuals_into(r.as_mut())
            .expect("residuals_into should succeed after resizing its scratch buffer");
        assert_eq!(problem.residual_buf.borrow().len(), m);

        let nf = problem.free_keys.len();
        let mut jac = faer::Mat::<f64>::zeros(m, nf);
        problem
            .jacobian_into(jac.as_mut())
            .expect("jacobian_into should take the analytic (non-tied) branch");
        for i in 0..m {
            for j in 0..nf {
                assert!(jac[(i, j)].is_finite());
            }
        }
    }

    // ── trust_scaling: zero-gradient branch measuring both bound distances
    //    (lines ~477-487) ──────────────────────────────────────────────────

    #[test]
    fn trust_scaling_handles_zero_gradient_component_with_mixed_bounds() {
        // `amplitude` has only a finite lower bound; `center` has only a
        // finite upper bound. With grad == 0.0 for both, `trust_scaling` takes
        // the "flat gradient" branch that measures distance to BOTH bounds
        // (`du`/`dl`) instead of picking one side by gradient sign — exercising
        // every finite/infinite combination of that branch in one test.
        let graph = single_gaussian_graph(true, true);
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        assert_eq!(
            cg.free_keys,
            vec!["g1.amplitude".to_string(), "g1.center".to_string()]
        );

        let all_params = single_gaussian_all_params();
        let x = vec![0.0, 1.0];
        let y = vec![0.0, 0.0];
        let problem = build_test_problem(
            &cg,
            &all_params,
            vec![(0.0, f64::INFINITY), (f64::NEG_INFINITY, 10.0)],
            vec![1.0, 1.0],
            x,
            y,
        );

        let grad = vec![0.0, 0.0];
        let v = problem
            .trust_scaling(&grad)
            .expect("some bound is finite, so trust_scaling must return Some");
        assert_eq!(v.len(), 2);
        for &vi in &v {
            assert!((1e-9..=1.0).contains(&vi));
        }
    }

    /// The factors of a Gaussian with `amplitude` and `center` at `at`, in
    /// `bounds`, for the gradient `grad` and the parameter scales `scales`.
    fn bound_factors(
        at: [f64; 2],
        bounds: [(f64, f64); 2],
        scales: [f64; 2],
        grad: [f64; 2],
    ) -> Option<Vec<f64>> {
        let graph = single_gaussian_graph(true, true);
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        let mut all_params = single_gaussian_all_params();
        all_params.insert("g1.amplitude".into(), at[0]);
        all_params.insert("g1.center".into(), at[1]);
        let problem = build_test_problem(
            &cg,
            &all_params,
            bounds.to_vec(),
            scales.to_vec(),
            vec![0.0, 1.0],
            vec![0.0, 0.0],
        );
        problem.trust_scaling(&grad)
    }

    /// `v = (x − lo)/(hi − lo)` for `g > 0` and `(hi − x)/(hi − lo)` for
    /// `g < 0`, the nearer bound for `g = 0`, at least `1e-9`, and 1 without
    /// two finite bounds. The amplitude is 2 in `[0, 8]`.
    #[test]
    fn trust_scaling_is_the_part_of_the_box_left_in_descent_direction() {
        const INF: f64 = f64::INFINITY;
        let box_ = (0.0, 8.0);
        let ones = [1.0, 1.0];
        let free = (-INF, INF);
        for (x, bounds, g, want) in [
            (2.0, box_, 3.0, 0.25),
            (2.0, box_, -3.0, 0.75),
            (2.0, box_, 0.0, 0.25),
            (6.0, box_, 0.0, 0.25),
            (0.0, box_, 1.0, 1e-9),
            (0.0, box_, -1.0, 1.0),
            (8.0, box_, -1.0, 1e-9),
            (2.0, (-6.0, 10.0), 1.0, 0.5),
            (2.0, (0.0, INF), 1.0, 1.0),
            (2.0, (0.0, INF), -1.0, 1.0),
            (2.0, (-INF, 8.0), -1.0, 1.0),
        ] {
            let v = bound_factors([x, 0.0], [bounds, free], ones, [g, 1.0]);
            assert_eq!(v, Some(vec![want, 1.0]), "{x} in {bounds:?}, g = {g}");
            // The same parameter in second place.
            let v = bound_factors([1.0, x], [free, bounds], ones, [1.0, g]);
            assert_eq!(v, Some(vec![1.0, want]), "{x} in {bounds:?}, g = {g}");
        }
        assert_eq!(bound_factors([2.0, 0.0], [free, free], ones, ones), None);
    }

    /// Value and bounds are divided by the same `Parameter.scale`, so the
    /// factor is that of an unscaled parameter.
    #[test]
    fn trust_scaling_is_free_of_the_parameter_scale() {
        let free = (f64::NEG_INFINITY, f64::INFINITY);
        for scale in [0.125, 0.5, 1.0, 2.0, 64.0] {
            for (g, want) in [(3.0, 0.25), (-3.0, 0.75), (0.0, 0.25)] {
                let v = bound_factors([2.0, 0.0], [(0.0, 8.0), free], [scale, 1.0], [g, 1.0]);
                assert_eq!(v, Some(vec![want, 1.0]), "scale {scale}, g = {g}");
            }
        }
    }

    #[test]
    fn bounds_are_reported_in_scaled_working_units() {
        let graph = single_gaussian_graph(true, true);
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        let all_params = single_gaussian_all_params();
        let problem = build_test_problem(
            &cg,
            &all_params,
            vec![(0.0, 8.0), (f64::NEG_INFINITY, 10.0)],
            vec![2.0, 0.5],
            vec![0.0, 1.0],
            vec![0.0, 0.0],
        );
        let b = TrustRegionProblem::bounds(&problem).expect("finite bounds present");
        assert_eq!(b, vec![(0.0, 4.0), (f64::NEG_INFINITY, 20.0)]);
    }

    #[test]
    fn bounds_are_none_when_every_bound_is_infinite() {
        let graph = single_gaussian_graph(true, true);
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        let all_params = single_gaussian_all_params();
        let problem = build_test_problem(
            &cg,
            &all_params,
            vec![(f64::NEG_INFINITY, f64::INFINITY); 2],
            vec![1.0, 1.0],
            vec![0.0, 1.0],
            vec![0.0, 0.0],
        );
        assert!(TrustRegionProblem::bounds(&problem).is_none());
    }

    /// `LmProblem` whose box still clamps the points and scales the steps of
    /// TRF, but is not shown to the driver, which then runs without its code
    /// for bounds.
    struct HiddenBox<'a>(LmProblem<'a>);

    impl TrustRegionProblem for HiddenBox<'_> {
        fn n_residuals(&self) -> usize {
            self.0.n_residuals()
        }
        fn n_params(&self) -> usize {
            self.0.n_params()
        }
        fn params(&self) -> Vec<f64> {
            TrustRegionProblem::params(&self.0)
        }
        fn set_params(&mut self, p: &[f64]) {
            TrustRegionProblem::set_params(&mut self.0, p);
        }
        fn residuals_into(&mut self, r: MatMut<'_, f64>) -> Result<(), CoreError> {
            self.0.residuals_into(r)
        }
        fn probe_residuals_into(&mut self, r: MatMut<'_, f64>) -> Result<(), CoreError> {
            self.0.probe_residuals_into(r)
        }
        fn jacobian_into(&mut self, jac: MatMut<'_, f64>) -> Result<(), CoreError> {
            self.0.jacobian_into(jac)
        }
        fn scales(&self) -> Vec<f64> {
            self.0.scales()
        }
        fn trust_scaling(&self, grad: &[f64]) -> Option<Vec<f64>> {
            self.0.trust_scaling(grad)
        }
    }

    /// The box of [`scaled_run`]; no accepted point comes near it.
    const INACTIVE_BOX: [(f64, f64); 2] = [(-50.0, 60.0), (-20.0, f64::INFINITY)];

    /// The three drivers of the LM family.
    fn lm_family_configs() -> [(&'static str, StrategyConfig); 3] {
        let base = StrategyConfig::default();
        [
            ("lm", base),
            (
                "trf",
                StrategyConfig {
                    bound_scaling: true,
                    ..base
                },
            ),
            (
                "geodesic",
                StrategyConfig {
                    geodesic: true,
                    ..base
                },
            ),
        ]
    }

    /// Runs the driver on a Gaussian with `Parameter.scale != 1` in `bounds`
    /// and returns the run with the Frobenius norm of the Jacobian at its end.
    /// `y_error(i)` is added to data point `i`.
    fn scaled_run(
        config: &StrategyConfig,
        bounds: [(f64, f64); 2],
        hide_box: bool,
        y_error: impl Fn(usize) -> f64,
    ) -> (Trajectory, f64) {
        faer::set_global_parallelism(faer::Par::Seq);
        let graph = single_gaussian_graph(true, true);
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        let x: Vec<f64> = (0..41).map(|i| -4.0 + 0.2 * f64::from(i)).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| {
                gaussian(xi, 3.0, 0.4, 1.0) + 0.01 * ((i % 5) as f64 - 2.0) + y_error(i)
            })
            .collect();
        let problem = build_test_problem(
            &cg,
            &single_gaussian_all_params(),
            bounds.to_vec(),
            vec![2.0, 0.5],
            x,
            y,
        );
        if hide_box {
            record(HiddenBox(problem), config)
        } else {
            record(problem, config)
        }
    }

    /// A fit with two scaled parameters goes on from its saved state with the bits of the fit
    /// without a break. The amplitude starts at 1 with the scale 7.3, and `1 / 7.3 · 7.3` is not 1:
    /// the state has to keep the physical value beside the scaled one.
    #[test]
    fn a_scaled_fit_goes_on_from_its_saved_state() {
        faer::set_global_parallelism(faer::Par::Seq);
        let graph = single_gaussian_graph(true, true);
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        let x: Vec<f64> = (0..41).map(|i| -4.0 + 0.2 * f64::from(i)).collect();
        let y: Vec<f64> = x
            .iter()
            .enumerate()
            .map(|(i, &xi)| gaussian(xi, 3.0, 0.4, 1.0) + 0.01 * ((i % 5) as f64 - 2.0))
            .collect();
        let scales = vec![7.3, 0.47];
        let new = || {
            let bounds = INACTIVE_BOX.to_vec();
            let mut values = single_gaussian_all_params();
            values.insert("g1.amplitude".into(), 1.0);
            build_test_problem(&cg, &values, bounds, scales.clone(), x.clone(), y.clone())
        };
        let config = StrategyConfig {
            initial_lambda: 1e6,
            ftol: 0.0,
            xtol: 0.0,
            gtol: 0.0,
            ..Default::default()
        };
        let mut whole = new();
        let want = minimize(&mut whole, &config);
        assert!(want.n_iter > 13, "{}", want.n_iter);
        let mut lost = Vec::new();
        for steps in 0..=10 {
            let mut first = new();
            let mut run = init(&mut first, &config);
            for _ in 0..steps {
                step(&mut run);
            }
            let saved = serde_json::to_string(&run.state()).expect("json");
            let kept = first.node_param_bufs.clone();
            let mut second = new();
            second.set_free_and_tied(first.params.as_slice());
            if second.node_param_bufs != kept {
                lost.push(steps);
            }
            let state: LmState = serde_json::from_str(&saved).expect("a state");
            let mut run = resume(&mut second, &config, state).expect("the same problem");
            while terminate(&run).is_none() {
                step(&mut run);
            }
            let got = postprocess(run);
            assert_eq!(format!("{got:?}"), format!("{want:?}"), "{steps}");
            assert_eq!(second.node_param_bufs, whole.node_param_bufs, "{steps}");
        }
        // The scaled values alone lose the start and no later point of this fit.
        assert_eq!(lost, [0]);
    }

    /// Runs the driver on `problem` for [`scaled_run`].
    fn record<P: TrustRegionProblem>(mut problem: P, config: &StrategyConfig) -> (Trajectory, f64) {
        let report = minimize(&mut problem, config);
        let mut j = faer::Mat::<f64>::zeros(problem.n_residuals(), problem.n_params());
        problem.jacobian_into(j.as_mut()).expect("jacobian");
        let run = Trajectory {
            proposed: Vec::new(),
            accepted: report.params_history,
            end: problem.params(),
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

    /// Asserts that no accepted point comes near [`INACTIVE_BOX`], whose
    /// bounds are in the units of the request: the scales are 2 and 0.5.
    fn assert_interior(run: &Trajectory, name: &str) {
        for theta in &run.accepted {
            for ((t, (lo, hi)), scale) in theta.iter().zip(INACTIVE_BOX).zip([2.0, 0.5]) {
                for b in [lo / scale, hi / scale] {
                    assert!(
                        b.is_infinite() || (t - b).abs() > 1e-3 * b.abs().max(1.0),
                        "{name}: {t} comes near bound {b}"
                    );
                }
            }
        }
    }

    /// `(name, params_history hash, final params bits, cost bits, termination,
    /// n_iter, n_residual_evals, n_jacobian_evals)`, recorded before the
    /// active-set projected step existed; `trf` again when its distance to a bound came to be
    /// measured in the unit of the bound.
    type Golden = (
        &'static str,
        u64,
        [u64; 2],
        u64,
        &'static str,
        usize,
        usize,
        usize,
    );

    #[rustfmt::skip]
    const GOLDEN: [Golden; 3] = [
        ("lm", 0xe231f9408978a064, [0x3ff8000045845942, 0x3fe999a06501d4ee], 0x3f713404e69d15b0, "Ftol", 5, 6, 5),
        ("trf", 0x3116728a07735d43, [0x3ff80000458458e2, 0x3fe999a06501d530], 0x3f713404e69d15b8, "Ftol", 5, 6, 5),
        ("geodesic", 0x78d898d263dfc4bb, [0x3ff8000045845af1, 0x3fe999a06501299e], 0x3f713404e69d15b6, "Ftol", 4, 9, 4),
    ];

    /// The recorded run `name`: its [`GOLDEN`] row and the points behind the
    /// hash. The points have to give the recorded hash, so they are the
    /// recorded ones on every platform.
    fn golden_recording(name: &str) -> Trajectory {
        let g = GOLDEN.iter().find(|g| g.0 == name).expect("a recorded row");
        let text = include_str!("fixtures/scaled_bounds_trajectories.txt");
        let (proposed, accepted) = recorded_points(text, name);
        assert_eq!(
            fnv1a_vecs(&accepted),
            g.1,
            "{name}: not the recorded points"
        );
        Trajectory {
            proposed,
            accepted,
            end: g.2.iter().map(|&b| f64::from_bits(b)).collect(),
            cost: f64::from_bits(g.3),
            termination: g.4.into(),
            counters: [g.5, g.6, g.7],
        }
    }

    /// Golden trajectory of the faer LM driver on a real `LmProblem` with
    /// `Parameter.scale != 1` and finite bounds that never become active. With
    /// no component at a bound the active-set projected step must be inert, so
    /// the accepted trajectory, final parameters, cost and counters stay those
    /// recorded before it existed for LM, TRF and geodesic: bit for bit on
    /// every Linux on x86-64, where they were recorded, and to rounding
    /// elsewhere ([`Trajectory::rounding_differences`]).
    #[test]
    fn lm_family_trajectory_with_inactive_scaled_bounds_is_bit_identical() {
        let test = "lm_family_trajectory_with_inactive_scaled_bounds_is_bit_identical";
        let compared = crate::recorded::comparison(test, None);
        let bit_for_bit = compared == crate::recorded::Compared::Bits;
        let mut mismatches = Vec::new();
        for (name, config) in lm_family_configs() {
            let want = golden_recording(name);
            let (got, jac_norm) = scaled_run(&config, INACTIVE_BOX, false, |_| 0.0);
            assert_interior(&got, name);
            let differences = if bit_for_bit {
                want.bit_differences(&got)
            } else {
                want.rounding_differences(&got, jac_norm)
            };
            if !differences.is_empty() {
                mismatches.push(format!(
                    "{name}: {}\n  want {want:?}\n  got  {got:?}",
                    differences.join("; ")
                ));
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
    fn record_scaled_bounds_trajectories() {
        let text: String = lm_family_configs()
            .iter()
            .map(|(name, config)| {
                let (run, _) = scaled_run(config, INACTIVE_BOX, false, |_| 0.0);
                run.fixture_lines(name)
            })
            .collect();
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/src/fixtures/scaled_bounds_trajectories.txt"
        );
        std::fs::write(path, text).expect("write fixture");
    }

    /// The comparison used on other platforms, run on this one: it accepts the
    /// recorded runs when the residuals are off by a rounding error of the
    /// peak height, and it refuses a wrong value.
    #[test]
    fn the_comparison_to_rounding_accepts_other_rounding_and_refuses_wrong_values() {
        for (name, config) in lm_family_configs() {
            let want = golden_recording(name);
            for seed in 0..50_usize {
                let error = |i: usize| {
                    let step = (i * 7 + seed * 13 + i * seed) % 11;
                    3.0 * f64::EPSILON * (step as f64 / 5.0 - 1.0)
                };
                let (got, jac_norm) = scaled_run(&config, INACTIVE_BOX, false, error);
                assert_eq!(
                    want.rounding_differences(&got, jac_norm),
                    Vec::<String>::new(),
                    "{name}, seed {seed}"
                );
                if seed == 0 {
                    assert!(!want.bit_differences(&got).is_empty(), "{name}: no error");
                    want.assert_wrong_values_are_refused(jac_norm, name);
                }
            }
        }
    }

    /// Bounds that never become active change nothing, bit for bit and on
    /// every platform, since both runs happen here. The bounded run is compared
    /// with one whose box the driver does not see, and, where the box does not
    /// scale the steps, with one that has no bounds at all.
    #[test]
    fn bounds_that_are_never_active_change_no_bit() {
        let unbounded = [(f64::NEG_INFINITY, f64::INFINITY); 2];
        for (name, config) in lm_family_configs() {
            let run = |bounds, hide_box| scaled_run(&config, bounds, hide_box, |_| 0.0).0;
            let bounded = run(INACTIVE_BOX, false);
            assert_interior(&bounded, name);
            let same = Vec::<String>::new();
            let hidden = run(INACTIVE_BOX, true);
            assert_eq!(hidden.bit_differences(&bounded), same, "{name}");
            if !config.bound_scaling {
                let free = run(unbounded, false);
                assert_eq!(free.bit_differences(&bounded), same, "{name}");
            }
        }
    }

    /// Projected step: a real `LmProblem` Gaussian started inside the box with
    /// its unconstrained optimum (amplitude 3, center 0.4) outside it. Trial
    /// points that cross the bound are projected onto the box (Kanzow,
    /// Yamashita, Fukushima 2004, projected LM step), so the iterate lands
    /// exactly on the bound, the active-set 1e-12 entry rule holds it, and the
    /// run ends as a success at a stationary point: the bounded component is
    /// on its bound with an outward gradient, and the Gauss-Newton decrease
    /// over the free component is at most 1e-6 · RSS. Under reflection the
    /// one-sided cases parked 5e-9 to 5e-8 off the bound.
    /// The centre case solves the free amplitude to the rounding floor on the
    /// step that lands the centre on its bound, at a cosine of 1.13 · `gtol`,
    /// so it must end on the floor stop (`ConvergedAtFloor`), not in
    /// `NoImprovement`.
    #[test]
    fn clamp_lands_interior_start_gaussian_endpoint_on_the_bound_and_stationary() {
        use faer::Mat;
        faer::set_global_parallelism(faer::Par::Seq);

        let graph = single_gaussian_graph(true, true);
        let cg = CompiledGraph::compile(&graph).expect("graph should compile");
        // Interior start for every box below: amplitude 1 (< 2), center 0 (< 0.1).
        let mut all_params = single_gaussian_all_params();
        all_params.insert("g1.amplitude".into(), 1.0);
        let x: Vec<f64> = (0..41).map(|i| -4.0 + 0.2 * f64::from(i)).collect();
        let y: Vec<f64> = x.iter().map(|&xi| gaussian(xi, 3.0, 0.4, 1.0)).collect();
        let free_box = (f64::NEG_INFINITY, f64::INFINITY);
        // (label, bounds, index of the bounded parameter, its active upper bound)
        type Setting = (&'static str, Vec<(f64, f64)>, usize, f64);
        let settings: [Setting; 3] = [
            (
                "amplitude <= 2",
                vec![(f64::NEG_INFINITY, 2.0), free_box],
                0,
                2.0,
            ),
            ("amplitude in [0, 2]", vec![(0.0, 2.0), free_box], 0, 2.0),
            (
                "center <= 0.1",
                vec![free_box, (f64::NEG_INFINITY, 0.1)],
                1,
                0.1,
            ),
        ];
        let configs: [(&str, StrategyConfig); 3] = [
            ("lm", StrategyConfig::default()),
            (
                "trf",
                StrategyConfig {
                    bound_scaling: true,
                    ..StrategyConfig::default()
                },
            ),
            (
                "geodesic",
                StrategyConfig {
                    geodesic: true,
                    ..StrategyConfig::default()
                },
            ),
        ];
        // Every case is checked before failing, so a red run names all of them.
        let mut failures: Vec<String> = Vec::new();
        for (label, bounds, k, b) in &settings {
            for (cname, config) in &configs {
                let tag = format!("{label} / {cname}");
                let mut problem = build_test_problem(
                    &cg,
                    &all_params,
                    bounds.clone(),
                    vec![1.0, 1.0],
                    x.clone(),
                    y.clone(),
                );
                let start = TrustRegionProblem::params(&problem);
                assert!(start[*k] < *b, "{tag}: start {start:?} not interior");
                let report = minimize(&mut problem, config);
                if !report.termination.was_successful() {
                    failures.push(format!("{tag}: {:?}", report.termination));
                }
                if *label == "center <= 0.1"
                    && report.termination
                        != spectrafit_levenberg_marquardt::Termination::ConvergedAtFloor
                {
                    failures.push(format!(
                        "{tag}: {:?}, not the floor stop",
                        report.termination
                    ));
                }
                let theta = TrustRegionProblem::params(&problem);
                if theta[*k] != *b {
                    failures.push(format!("{tag}: endpoint {theta:?} not on the bound {b}"));
                }

                let m = TrustRegionProblem::n_residuals(&problem);
                let mut r = Mat::<f64>::zeros(m, 1);
                let mut jac = Mat::<f64>::zeros(m, 2);
                problem.residuals_into(r.as_mut()).expect("residuals");
                problem.jacobian_into(jac.as_mut()).expect("jacobian");
                let g = jac.transpose() * r.as_ref();
                // Upper bound active: the descent direction −g must point out.
                if g[(*k, 0)] >= 0.0 {
                    failures.push(format!("{tag}: gradient {} not outward", g[(*k, 0)]));
                }
                let f = 1 - *k;
                let col_sq: f64 = (0..m).map(|i| jac[(i, f)] * jac[(i, f)]).sum();
                let gn_decrease = 0.5 * g[(f, 0)] * g[(f, 0)] / col_sq;
                let rss: f64 = (0..m).map(|i| r[(i, 0)] * r[(i, 0)]).sum();
                if gn_decrease > 1e-6 * rss {
                    failures.push(format!(
                        "{tag}: GN decrease {gn_decrease} over the free component vs RSS {rss}"
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    #[test]
    fn reflect_within_bounds_unchanged() {
        assert_eq!(reflect_into_bounds(0.5, 0.0, 1.0), 0.5);
        // Mirrored exactly onto the other bound, and one step beyond it.
        assert_eq!(reflect_into_bounds(-1.0, 0.0, 1.0), 1.0);
        assert_eq!(reflect_into_bounds((-1.0_f64).next_down(), 0.0, 1.0), 0.0);
        assert_eq!(reflect_into_bounds(2.0, 0.0, 1.0), 0.0);
        assert_eq!(reflect_into_bounds(2.0_f64.next_up(), 0.0, 1.0), 1.0);
        let (hi, beyond) = (1.79e308_f64, 1.79e308_f64.next_up());
        // The mirror image overflows on the open side of a bound too.
        for other in [hi, f64::INFINITY] {
            assert_eq!(reflect_into_bounds(hi.next_down(), hi, other), hi);
            assert_eq!(reflect_into_bounds(-hi.next_down(), -other, -hi), -hi);
        }
        // An infinite value is mirrored as before: to the largest float, or
        // onto its bound where the other one is finite.
        let infinity = f64::INFINITY;
        assert_eq!(reflect_into_bounds(infinity, -infinity, 1.0), f64::MIN);
        assert_eq!(reflect_into_bounds(-infinity, 1.0, infinity), f64::MAX);
        assert_eq!(reflect_into_bounds(infinity, 0.0, 1.0), 1.0);
        assert_eq!(reflect_into_bounds(-infinity, 0.0, 1.0), 0.0);
        assert_eq!(reflect_into_bounds(infinity, -infinity, hi), hi, "no image");
        for other in [0.0, hi, -f64::INFINITY] {
            assert_eq!(reflect_into_bounds(beyond, other, hi), hi);
            assert_eq!(reflect_into_bounds(-beyond, -hi, -other), -hi);
        }
    }

    #[test]
    fn reflect_overshoot_upper() {
        // p=1.2, hi=1.0 → reflected = 2*1.0 - 1.2 = 0.8
        assert!((reflect_into_bounds(1.2, 0.0, 1.0) - 0.8).abs() < 1e-12);
    }

    #[test]
    fn reflect_overshoot_lower() {
        // p=-0.3, lo=0.0 → reflected = 2*0.0 - (-0.3) = 0.3
        assert!((reflect_into_bounds(-0.3, 0.0, 1.0) - 0.3).abs() < 1e-12);
    }

    #[test]
    fn reflect_extreme_overshoot_parks_at_bound() {
        // p=3.0, lo=0.0, hi=1.0 → reflected=2*1.0-3.0=-1.0 < lo → park at hi=1.0
        assert_eq!(reflect_into_bounds(3.0, 0.0, 1.0), 1.0);
    }

    #[test]
    fn reflect_extreme_undershoot_parks_at_lower_bound() {
        // Symmetric counterpart of `reflect_extreme_overshoot_parks_at_bound`:
        // p=-3.0, lo=0.0, hi=1.0 → reflected=2*0.0-(-3.0)=3.0 > hi → park at lo=0.0.
        assert_eq!(reflect_into_bounds(-3.0, 0.0, 1.0), 0.0);
    }

    #[test]
    fn reflect_infinite_bounds_unchanged() {
        let p = -999.0;
        assert_eq!(reflect_into_bounds(p, f64::NEG_INFINITY, f64::INFINITY), p);
    }
}
