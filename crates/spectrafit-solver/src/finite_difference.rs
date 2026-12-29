//! The forward-difference Jacobian of an [`LmProblem`], one column per free parameter.
//!
//! The columns do not depend on each other: each moves one parameter of the installed point by its own
//! step and evaluates the residuals there. So several threads share them out. Every thread has a point,
//! ties and buffers of its own ([`Worker`]) and reads the problem through a view ([`Installed`]); there is no
//! sum over columns, and the Jacobian has the same bits at any number of threads.

use std::collections::HashMap;

use rayon::prelude::*;
use spectrafit_graph::{
    check_points, residuals_compiled_indexed_with, sequential_active, CompiledGraph, TieFailure,
    TieWorkspace,
};
use spectrafit_models::forward_step;
use spectrafit_types::noise::Whitening;
use spectrafit_types::CoreError;

use crate::lm_problem::{project, LmProblem};
use crate::poorly_determined::{is_size, range};

/// The evaluations of one model function at one point from which the columns are shared out. One takes
/// some nanoseconds, so this is more than the 30 to 50 µs a sleeping pool needs to wake up.
const MIN_EVALUATIONS: usize = 1 << 16;

/// The installed point of an [`LmProblem`] and what a point beside it is evaluated from, without the
/// buffers of the problem, so that threads can share it.
#[derive(Clone, Copy)]
pub(crate) struct Installed<'p> {
    pub(crate) compiled: &'p CompiledGraph,
    pub(crate) free_to_node_param: &'p [(usize, usize)],
    pub(crate) tied_to_node_param: &'p [(usize, usize)],
    pub(crate) all_params: &'p HashMap<String, f64>,
    /// The scaled free values.
    pub(crate) params: &'p [f64],
    pub(crate) node_param_bufs: &'p [Vec<f64>],
    pub(crate) scales: &'p [f64],
    pub(crate) bounds: &'p [(f64, f64)],
    pub(crate) x: &'p [f64],
    pub(crate) y: &'p [f64],
    pub(crate) sigma: &'p [f64],
    pub(crate) whitening: Option<&'p Whitening>,
}

/// A point beside the installed one: its scaled free values and its node buffers.
#[derive(Debug, Default)]
pub(crate) struct Probe {
    pub(crate) scaled: Vec<f64>,
    bufs: Vec<Vec<f64>>,
}

impl Probe {
    /// Start from the installed point.
    pub(crate) fn reset(&mut self, base: &[f64], bufs: &[Vec<f64>]) {
        self.scaled.clear();
        self.scaled.extend_from_slice(base);
        self.bufs.resize_with(bufs.len(), Vec::new);
        for (to, from) in self.bufs.iter_mut().zip(bufs) {
            to.clone_from(from);
        }
    }
}

/// The memory of one thread that evaluates columns.
#[derive(Debug, Default)]
pub(crate) struct Worker {
    probe: Probe,
    ties: TieWorkspace,
    /// The curve of one node.
    curve: Vec<f64>,
    /// The residuals beside the point, then the derivative.
    column: Vec<f64>,
}

/// Why a column has no derivative, if it has none.
struct Column {
    /// The tie that failed on both sides of the point.
    tie: Option<TieFailure>,
    /// The error of a model without a value on either side.
    outside: Option<CoreError>,
}

impl Installed<'_> {
    /// Evaluate the tied targets for the scaled free values `scaled` and write
    /// every one of them into `bufs`. Shared by the parameter update and the
    /// finite-difference Jacobian. A tie that cannot be evaluated writes NaN,
    /// so no tied slot keeps a value from an earlier point, and is returned.
    pub(crate) fn write_tied_into(
        &self,
        scaled: &[f64],
        bufs: &mut [Vec<f64>],
        ties: &mut TieWorkspace,
    ) -> Option<TieFailure> {
        let plan = &self.compiled.tied_plan;
        if plan.is_empty() {
            return None;
        }
        // Ties are written in physical values, `scaled` is in the optimiser's units.
        let free = |k: usize| scaled[k] * self.scales[k];
        let prepared = &self.compiled.tie_gradients;
        let failure = prepared.apply(plan, free, self.all_params, ties);
        for (&(node, param), &value) in self.tied_to_node_param.iter().zip(ties.values()) {
            bufs[node][param] = value;
        }
        failure
    }

    /// The error of a model without a value at the node buffers `bufs`, with the node and, for a table, the point.
    pub(crate) fn outside_table(&self, bufs: &[Vec<f64>]) -> Option<CoreError> {
        check_points(self.compiled, bufs, self.x).err()
    }

    /// The weighted residuals `r = (ŷ − y)/σ` at the node buffers `bufs` into `out`. When a model has no
    /// value there ([`CoreError::is_about_values`]) the reason is returned, with `+∞` in `out`. `curve` is a
    /// buffer for the curve of one node.
    pub(crate) fn residuals(
        &self,
        bufs: &[Vec<f64>],
        out: &mut [f64],
        curve: &mut Vec<f64>,
    ) -> Result<Option<CoreError>, CoreError> {
        let evaluated = residuals_compiled_indexed_with(
            self.compiled,
            bufs,
            self.x,
            self.y,
            self.sigma,
            out,
            curve,
        );
        match evaluated {
            Err(e) if e.is_about_values() => {
                out.fill(f64::INFINITY);
                Ok(Some(e))
            }
            other => {
                other?;
                if let Some(whitening) = self.whitening {
                    whitening.decorrelate_rows(out, 1);
                }
                Ok(None)
            }
        }
    }

    /// Column `k` of the Jacobian with the forward step `h`, into `worker.column`. `r0` are the residuals at
    /// the installed point.
    ///
    /// # Errors
    /// Those of the residual evaluation, but for a model without a value.
    fn column(
        &self,
        k: usize,
        h: f64,
        r0: &[f64],
        worker: &mut Worker,
    ) -> Result<Column, CoreError> {
        let Worker {
            probe,
            ties,
            curve,
            column,
        } = worker;
        probe.reset(self.params, self.node_param_bufs);
        column.resize(r0.len(), 0.0);
        let mut tie = self.perturb_one(k, h, probe, ties);
        let mut outside = self.residuals_beside(k, probe, ties, column, curve)?;
        if let Some(longer) = self.resolvable_step(h, r0, column) {
            tie = self.perturb_one(k, longer, probe, ties);
            outside = self.residuals_beside(k, probe, ties, column, curve)?;
        }
        // Divide by the step the parameter really took, in its own units, not by
        // `h`: this is the representable step (Dennis and Schnabel, A5.4.1). The
        // scale then turns the derivative into that of the working variable. A
        // parameter that cannot move (`lo == hi`) gets a zero column instead of 0/0.
        let (node, param) = self.free_to_node_param[k];
        let step = probe.bufs[node][param] - self.node_param_bufs[node][param];
        for (moved, r) in column.iter_mut().zip(r0) {
            *moved = if step == 0.0 {
                0.0
            } else {
                (*moved - r) / step * self.scales[k]
            };
        }
        Ok(Column { tie, outside })
    }

    /// How many threads share the columns: one inside a sequential scope, and where the work does
    /// not pay for waking the others.
    fn threads(&self) -> usize {
        let columns = self.params.len();
        let nodes = self.compiled.nodes.len();
        let evaluations = columns.saturating_mul(self.y.len()).saturating_mul(nodes);
        // The pool is asked last, so that a small problem never starts one.
        if columns < 2 || evaluations < MIN_EVALUATIONS || sequential_active() {
            return 1;
        }
        rayon::current_num_threads().clamp(1, columns)
    }

    /// The residuals at `probe`, where free parameter `k` is moved, into `out`. When a model has no value
    /// there, the same step to the other side is taken; without a value there either, `out` is NaN and
    /// the reason is returned.
    fn residuals_beside(
        &self,
        k: usize,
        probe: &mut Probe,
        ties: &mut TieWorkspace,
        out: &mut [f64],
        curve: &mut Vec<f64>,
    ) -> Result<Option<CoreError>, CoreError> {
        let Some(reason) = self.residuals(&probe.bufs, out, curve)? else {
            return Ok(None);
        };
        let (base, moved) = (self.params[k], probe.scaled[k]);
        let reason = self.outside_table(&probe.bufs).unwrap_or(reason);
        let failure = self.perturb(k, base - (moved - base), probe, ties);
        let inside = failure.is_none() && probe.scaled[k] != base;
        if inside && self.residuals(&probe.bufs, out, curve)?.is_none() {
            return Ok(None);
        }
        // Not the point itself, whose difference would be a derivative of 0.
        self.perturb(k, moved, probe, ties);
        out.fill(f64::NAN);
        Ok(Some(reason))
    }

    /// The forward step of every free parameter in the optimiser's scaled variable.
    ///
    /// A step is `√ε` of the length over which the curve changes with the parameter
    /// ([`forward_step`]). That length is the one its kernel states
    /// ([`Model::feature_scales`]), or a shorter one where the parameter moves a tied one
    /// through its length sooner. The value of the parameter does not enter, so
    /// a narrow peak has the same steps at 0 as far from it, and `Parameter.scale` only changes
    /// the units.
    ///
    /// Where the curve is linear in the parameter ([`Model::linear_reach`]), no step is too long
    /// for the difference, and a height near 0 would get one whose effect is lost in the rounding
    /// of the residuals. Such a parameter is as large as the range of the data over its
    /// reach, unless its own size is larger. This is not used with a tie
    /// that is not affine, through which the parameter need not be linear.
    ///
    /// [`Model::feature_scales`]: spectrafit_models::Model::feature_scales
    /// [`Model::linear_reach`]: spectrafit_models::Model::linear_reach
    pub(crate) fn steps(&self, ties: &mut TieWorkspace) -> Vec<f64> {
        let y_range = range(self.y);
        let stride = (self.x.len() / self.y.len().max(1)).max(1);
        let axis: Vec<f64> = self.x.iter().step_by(stride).copied().collect();
        let use_data = self.compiled.tie_gradients.is_affine();
        let lengths: Vec<Vec<f64>> = self
            .compiled
            .nodes
            .iter()
            .zip(self.node_param_bufs)
            .map(|(node, values)| {
                let mut lengths = node.primitive.feature_scales(values);
                if use_data {
                    let reach = node.primitive.linear_reach(values, &axis);
                    for (length, reach) in lengths.iter_mut().zip(reach) {
                        let from_data = reach.map(|r| y_range / r.abs()).filter(is_size);
                        *length = from_data.map_or(*length, |d| length.max(d));
                    }
                }
                lengths
            })
            .collect();
        // Per free parameter its length, and the largest number of lengths a tied value it
        // drives lies from 0, which is what the rounding of that value is measured in.
        let own = |&(node, param): &(usize, usize)| (lengths[node][param], 0.0_f64);
        let mut reached: Vec<(f64, f64)> = self.free_to_node_param.iter().map(own).collect();
        if !self.compiled.tied_plan.is_empty() {
            let at = |(node, param): (usize, usize)| self.node_param_bufs[node][param];
            self.compiled.tie_gradients.differentiate_at(
                |k| at(self.free_to_node_param[k]),
                |t| at(self.tied_to_node_param[t]),
                self.all_params,
                ties,
            );
            for (t, &(node, param)) in self.tied_to_node_param.iter().enumerate() {
                let length = lengths[node][param];
                for &(k, d) in ties.gradient(t).unwrap_or_default() {
                    let through = length / d.abs();
                    if is_size(&through) {
                        let (shortest, offset) = &mut reached[k];
                        *shortest = if is_size(shortest) {
                            shortest.min(through)
                        } else {
                            through
                        };
                        *offset = offset.max(at((node, param)).abs() / length);
                    }
                }
            }
        }
        let step = |(k, (length, offset)): (usize, (f64, f64))| {
            let value = self.params[k] * self.scales[k];
            forward_step(length, value, offset) / self.scales[k]
        };
        reached.into_iter().enumerate().map(step).collect()
    }

    /// A longer step than `h` when the change from `r0` to `rp` is close to the rounding of the
    /// residuals at every point, `None` when `h` is good.
    ///
    /// A residual `ŷ − y` is rounded to `ε(|r| + |y|)`. When no point changes by more
    /// than `ε^(3/4)` of that sum, `q < ε^(3/4)`, the quotient has fewer than four digits: a small
    /// peak on a large background, or a rate near 0, whose own size is no length of the curve.
    /// With the step `√(√ε/q)` times as long the errors of rounding and of the
    /// difference are equal. It is at most `ε^(−1/4)` times as long, so that it stays a small
    /// part, `1e-4`, of the length.
    fn resolvable_step(&self, h: f64, r0: &[f64], rp: &[f64]) -> Option<f64> {
        let data = self.y.iter().zip(self.sigma);
        let mut largest = 0.0_f64;
        for ((r, moved), (y, sigma)) in r0.iter().zip(rp).zip(data) {
            let change = (moved - r).abs();
            if change.is_nan() {
                return None;
            }
            if change > 0.0 {
                largest = largest.max(change / (r.abs() + (y / sigma).abs()));
            }
        }
        let root = f64::EPSILON.sqrt();
        (largest < root * root.sqrt()).then(|| h * (root / largest).sqrt().min(1.0 / root.sqrt()))
    }

    /// The step `h` of free parameter `k` with the sign that keeps it inside the bounds.
    ///
    /// A forward step that would overshoot the upper bound is reflected back by
    /// the bounds projection, which folds the difference and corrupts the
    /// column, so it flips to a backward step there. Bounds are physical, so
    /// the physical perturbed value `(base + h) · s` is compared. When the
    /// interval is narrower than the step in both directions, the step goes
    /// into the side with more room, by that room.
    fn step_inside_bounds(&self, k: usize, h: f64) -> f64 {
        let (s, base) = (self.scales[k], self.params[k]);
        let (lo, hi) = self.bounds[k];
        if !(hi.is_finite() && (base + h) * s > hi) {
            return h;
        }
        if !(lo.is_finite() && (base - h) * s < lo) {
            return -h;
        }
        let (up, down) = (hi / s - base, base - lo / s);
        if up >= down {
            up
        } else {
            -down
        }
    }

    /// Move free parameter `k` of `probe` off the installed point by `h`, or by the
    /// same step to the other side when a tie fails there. The tie that
    /// failed is returned when the other side fails too or the box folds it
    /// back onto the point.
    pub(crate) fn perturb_one(
        &self,
        k: usize,
        h: f64,
        probe: &mut Probe,
        ties: &mut TieWorkspace,
    ) -> Option<TieFailure> {
        let (h, base) = (self.step_inside_bounds(k, h), self.params[k]);
        let failure = self.perturb(k, base + h, probe, ties)?;
        let back = self.perturb(k, base - h, probe, ties);
        (back.is_some() || probe.scaled[k] == base).then_some(failure)
    }

    /// Set free parameter `k` of `probe` to the scaled value `value` (projected onto the
    /// box) and recompute the ties; the tie that fails there, if any.
    fn perturb(
        &self,
        k: usize,
        value: f64,
        probe: &mut Probe,
        ties: &mut TieWorkspace,
    ) -> Option<TieFailure> {
        let Probe { scaled, bufs } = probe;
        let (node, param) = self.free_to_node_param[k];
        (scaled[k], bufs[node][param]) = project(value, self.scales[k], self.bounds[k]);
        self.write_tied_into(scaled, bufs, ties)
    }

    /// Put free parameter `k` of `probe` back to the installed point. The ties follow with
    /// the next [`perturb`](Self::perturb).
    pub(crate) fn undo(&self, k: usize, probe: &mut Probe) {
        let (node, param) = self.free_to_node_param[k];
        probe.scaled[k] = self.params[k];
        probe.bufs[node][param] = self.node_param_bufs[node][param];
    }
}

impl LmProblem<'_> {
    /// [`fd_weighted_jacobian_rowmajor`](LmProblem::fd_weighted_jacobian_rowmajor)
    /// returning the first tie that failed on both sides of the point.
    ///
    /// A perturbation at which a tie cannot be evaluated is retried on the
    /// other side of the point (a backward instead of a forward difference,
    /// or the reverse): both are first-order accurate, so the column stays a
    /// valid derivative of the accepted point, and one unevaluable
    /// perturbation does not stop the fit. A column with no evaluable side,
    /// or whose other side the box folds back onto the point (a zero step),
    /// has no derivative: it is NaN or zero and its tie is returned.
    ///
    /// # Errors
    /// As [`fd_weighted_jacobian_rowmajor`](LmProblem::fd_weighted_jacobian_rowmajor).
    pub(crate) fn fd_jacobian_with_fallback(
        &self,
        out: &mut Vec<f64>,
    ) -> Result<Option<TieFailure>, CoreError> {
        let point = self.installed();
        self.fd_jacobian_on(point.threads(), out)
    }

    /// [`fd_jacobian_with_fallback`](LmProblem::fd_jacobian_with_fallback) with the columns shared out over
    /// `threads` at most.
    ///
    /// Each round evaluates one column per thread and copies them, so that the memory beside `out`
    /// is one curve per thread. What a column has to report is read in the order of the columns.
    pub(crate) fn fd_jacobian_on(
        &self,
        threads: usize,
        out: &mut Vec<f64>,
    ) -> Result<Option<TieFailure>, CoreError> {
        let point = self.installed();
        let (m, nf) = (point.y.len(), point.params.len());
        out.clear();
        out.resize(m * nf, 0.0);
        let mut r0 = vec![0.0_f64; m];
        point.residuals(
            point.node_param_bufs,
            &mut r0,
            &mut self.node_curve.borrow_mut(),
        )?;
        let scratch = &mut *self.tie_scratch.borrow_mut();
        let steps = point.steps(&mut scratch.ties);
        let workers = &mut scratch.workers;
        workers.resize_with(threads.max(1), Worker::default);

        let mut both_sides_failed: Option<TieFailure> = None;
        for (round, steps) in steps.chunks(workers.len()).enumerate() {
            let first = round * workers.len();
            let column = |(i, (worker, &h)): (usize, (&mut Worker, &f64))| {
                point.column(first + i, h, &r0, worker)
            };
            let found: Vec<Result<Column, CoreError>> = if steps.len() == 1 {
                workers
                    .iter_mut()
                    .zip(steps)
                    .enumerate()
                    .map(column)
                    .collect()
            } else {
                let shared = workers.par_iter_mut().zip(steps).enumerate();
                shared.with_max_len(1).map(column).collect()
            };
            for column in found {
                let Column { tie, outside } = column?;
                if outside.is_some() {
                    *self.outside_table.borrow_mut() = outside;
                }
                if let Some(tie) = tie {
                    both_sides_failed.get_or_insert(tie);
                }
            }
            for (i, row) in out.chunks_exact_mut(nf).enumerate() {
                for (to, worker) in row[first..].iter_mut().zip(workers.iter()) {
                    *to = worker.column[i];
                }
            }
        }
        Ok(both_sides_failed)
    }
}
