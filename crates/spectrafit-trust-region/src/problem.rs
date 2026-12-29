//! The [`TrustRegionProblem`] trait — the only coupling point between this
//! numerics-only crate and a concrete model/graph.
//!
//! An implementor owns the parameter state and is responsible for any
//! parameterisation-level projection (bounds reflection, expression-tied
//! parameters) inside [`set_params`](TrustRegionProblem::set_params). The
//! driver treats the problem as an opaque source of weighted residuals and a
//! weighted Jacobian written into caller-owned `faer` buffers — no allocation
//! on the hot path.

use faer::{Mat, MatMut};
use spectrafit_types::CoreError;

use crate::normal::{ArrowMatrix, NormalEquations};

/// A weighted nonlinear least-squares problem driven by the trust-region core.
///
/// Conventions:
/// * "weighted" means residuals and Jacobian already carry the per-point `1/σ`
///   factor, so the driver minimises `½‖r‖²` directly.
/// * `n_params` is the number of **free** parameters (tied/fixed excluded).
/// * Bounds reflection and tied-parameter application live in
///   [`set_params`](TrustRegionProblem::set_params). A driver that reads
///   [`bounds`](TrustRegionProblem::bounds) (the LM driver) projects its trial
///   points onto that box before calling `set_params`; the Δ-radius drivers
///   only propose raw steps.
pub trait TrustRegionProblem {
    /// Number of residual rows `m` (total points across datasets).
    fn n_residuals(&self) -> usize;

    /// Number of free parameters `p`.
    fn n_params(&self) -> usize;

    /// Current free-parameter vector (length `p`).
    ///
    /// Called after [`set_params`](Self::set_params) so the driver can read back
    /// the value the problem actually applied (e.g. after bounds reflection).
    fn params(&self) -> Vec<f64>;

    /// Install a proposed free-parameter vector `p` (length `n_params`).
    ///
    /// The implementor applies any reflection / tied-plan here, so a subsequent
    /// [`params`](Self::params) may differ from `p`.
    fn set_params(&mut self, p: &[f64]);

    /// The installed point, in numbers from which [`restore`](Self::restore) installs it again bit
    /// for bit. The default is [`params`](Self::params); a problem overrides both when it holds
    /// more than that, such as physical values beside scaled ones.
    fn checkpoint(&self) -> Vec<f64> {
        self.params()
    }

    /// Install a [`checkpoint`](Self::checkpoint) of this problem.
    ///
    /// # Errors
    /// [`CoreError::Solver`] for one of another length.
    fn restore(&mut self, point: &[f64]) -> Result<(), CoreError> {
        if point.len() != self.n_params() {
            return Err(CoreError::Solver(
                "the saved point has another length".into(),
            ));
        }
        self.set_params(point);
        Ok(())
    }

    /// Write the weighted residual vector `r` (shape `m × 1`) for the current
    /// parameters into `r`.
    fn residuals_into(&mut self, r: MatMut<'_, f64>) -> Result<(), CoreError>;

    /// [`residuals_into`](Self::residuals_into) for an auxiliary point that
    /// is not a trial step (the geodesic curvature probe of the LM driver):
    /// the driver neither accepts nor rejects it, and an error only skips
    /// what the probe was for. The default is `residuals_into`; an implementor
    /// that keeps a record of its trial points overrides this to leave that
    /// record untouched.
    ///
    /// # Errors
    /// As [`residuals_into`](Self::residuals_into).
    fn probe_residuals_into(&mut self, r: MatMut<'_, f64>) -> Result<(), CoreError> {
        self.residuals_into(r)
    }

    /// Write the weighted Jacobian `J` (shape `m × p`) for the current
    /// parameters into `jac`.
    fn jacobian_into(&mut self, jac: MatMut<'_, f64>) -> Result<(), CoreError>;

    /// `JᵀJ`, `Jᵀr` and the column norms at the installed point, for a driver that takes its step from them
    /// and never asks for `J`. `residuals` is the `m × 1` residual there.
    ///
    /// The default forms `J`. A problem with too many rows for that overrides it and sums over parts of the
    /// rows.
    ///
    /// # Errors
    /// As [`jacobian_into`](Self::jacobian_into).
    fn normal_equations(&mut self, residuals: &Mat<f64>) -> Result<NormalEquations, CoreError> {
        let mut jac = Mat::zeros(self.n_residuals(), self.n_params());
        self.jacobian_into(jac.as_mut())?;
        Ok(NormalEquations {
            matrix: ArrowMatrix::without_groups(jac.transpose() * &jac),
            gradient: jac.transpose() * residuals,
            column_norms: jac.col_iter().map(|c| c.norm_l2()).collect(),
        })
    }

    /// A matrix `T` of `p + 1` columns with `TᵀT = [J r]ᵀ[J r]` at the installed point: what an orthogonal
    /// factorisation leaves of the rows. It answers every question about the rank of `J` and the part of `r`
    /// in its range, which `JᵀJ` cannot: its condition number is the square of that of `J`.
    ///
    /// The default is `[J r]` itself.
    ///
    /// # Errors
    /// As [`jacobian_into`](Self::jacobian_into).
    fn compressed_rows(&mut self, residuals: &Mat<f64>) -> Result<Mat<f64>, CoreError> {
        let (m, p) = (self.n_residuals(), self.n_params());
        let mut rows = Mat::zeros(m, p + 1);
        self.jacobian_into(rows.as_mut().subcols_mut(0, p))?;
        rows.col_mut(p).copy_from(residuals.col(0));
        Ok(rows)
    }

    /// Apply the weighted Jacobian as a linear operator: write `out = J·v`
    /// (length `m`) for the current parameters, where `v` has length `p`.
    ///
    /// This is the **matrix-free** half of the problem contract, intended for
    /// Krylov subproblem solvers (truncated-CG / Steihaug) that need only
    /// Jacobian–vector products, never the dense `J`. The default materializes
    /// `J` via [`jacobian_into`](Self::jacobian_into) and multiplies — correct
    /// but `O(m·p)` storage per call; a matrix-free implementor overrides both
    /// operators to avoid forming `J`. Implementations must stay consistent with
    /// `jacobian_into`: `apply_jacobian(v) == J·v`.
    ///
    /// **Reserved API — no driver in this workspace calls it today.** The
    /// Newton-CG method works on the dense *scaled* `J` through
    /// `Subproblem::hvec`, not through these operators, so the only exercise
    /// the default implementations get is the framework's own contract test.
    /// It is kept because it is the seam a future matrix-free implementor
    /// needs, not because something behind it is already wired up.
    fn apply_jacobian(&mut self, v: &[f64], out: &mut [f64]) -> Result<(), CoreError> {
        let m = self.n_residuals();
        let p = self.n_params();
        let mut jac = Mat::<f64>::zeros(m, p);
        self.jacobian_into(jac.as_mut())?;
        for (i, o) in out.iter_mut().enumerate().take(m) {
            let mut s = 0.0;
            for (c, &vc) in v.iter().enumerate().take(p) {
                s += jac[(i, c)] * vc;
            }
            *o = s;
        }
        Ok(())
    }

    /// Apply the transposed weighted Jacobian: write `out = Jᵀ·u` (length `p`)
    /// for the current parameters, where `u` has length `m`.
    ///
    /// The transpose-multiply companion to [`apply_jacobian`](Self::apply_jacobian)
    /// (forms the Krylov normal-equation operator `v ↦ Jᵀ(J·v)` without `JᵀJ`).
    /// The default materializes `J` and multiplies; matrix-free implementors
    /// override it. Must satisfy `apply_jacobian_transpose(u) == Jᵀ·u`.
    ///
    /// **Reserved API** on the same terms as
    /// [`apply_jacobian`](Self::apply_jacobian): no driver calls it today and
    /// the default is exercised only by tests.
    fn apply_jacobian_transpose(&mut self, u: &[f64], out: &mut [f64]) -> Result<(), CoreError> {
        let m = self.n_residuals();
        let p = self.n_params();
        let mut jac = Mat::<f64>::zeros(m, p);
        self.jacobian_into(jac.as_mut())?;
        for (c, o) in out.iter_mut().enumerate().take(p) {
            let mut s = 0.0;
            for (i, &ui) in u.iter().enumerate().take(m) {
                s += jac[(i, c)] * ui;
            }
            *o = s;
        }
        Ok(())
    }

    /// Per-parameter scale factors (length `p`) used for column scaling of the
    /// damping diagonal. Defaults to all-ones (Levenberg damping).
    ///
    /// This trait method itself has no callers in the workspace today —
    /// `Parameter.scale` is already wired, but through a different path:
    /// `spectrafit-solver`'s `LmProblem` (`lm_problem.rs`) holds its own
    /// `scales` field and applies it directly when assembling the scaled
    /// working-variable Jacobian, rather than by overriding this method.
    fn scales(&self) -> Vec<f64> {
        vec![1.0; self.n_params()]
    }

    /// Coleman–Li trust-region scaling `v ∈ (0, 1]` per free parameter for the
    /// current point and gradient `grad`, or `None` when the problem is
    /// unbounded. `v_i → 0` as parameter `i` approaches the active bound; the
    /// driver folds `D_i ← D_i / √v_i`, so the trust region shrinks near bounds.
    /// Default: `None`.
    fn trust_scaling(&self, _grad: &[f64]) -> Option<Vec<f64>> {
        None
    }

    /// Box bounds `(lo, hi)` per free parameter (length `p`), in the same
    /// working units as [`params`](Self::params) / [`set_params`](Self::set_params),
    /// or `None` when no free parameter has a finite bound. Infinite entries
    /// mean "unbounded on that side".
    ///
    /// Read by drivers that handle bounds in the step itself (the LM driver's
    /// active-set projected step) instead of relying only on the projection
    /// inside [`set_params`](Self::set_params). Default: `None`, which leaves
    /// such a driver on its unbounded code path.
    fn bounds(&self) -> Option<Vec<(f64, f64)>> {
        None
    }
}
