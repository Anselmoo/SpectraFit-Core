//! The linear model of the residuals at the accepted point, `r + J s`, as the driver asks about it.

use faer::{Mat, MatRef};
use spectrafit_trust_region::{NormalEquations, Progress, Termination, TrustRegionProblem};

use crate::error::StepError;
use crate::step::{factorize, StepFactor, StepKind};

/// `J`, or what [`StepKind::NormalBlocks`] knows of it.
pub(crate) enum LinearModel {
    /// The Jacobian, one row for each residual.
    Rows(Mat<f64>),
    /// Its normal equations; the Jacobian itself is never formed.
    Normal(NormalEquations),
}

impl LinearModel {
    /// The model at the point where `problem` stands with these `residuals`. The memory of the `last` one is
    /// used again.
    ///
    /// # Errors
    /// [`Termination::NumericalError`] when the problem has no Jacobian there.
    pub(crate) fn at<P: TrustRegionProblem>(
        kind: StepKind,
        last: Option<Self>,
        progress: &mut Progress,
        problem: &mut P,
        residuals: &Mat<f64>,
    ) -> Result<Self, Termination> {
        if kind == StepKind::NormalBlocks {
            return progress
                .normal_equations(problem, residuals)
                .map(Self::Normal);
        }
        let mut jacobian = match last {
            Some(Self::Rows(jacobian)) => jacobian,
            _ => Mat::zeros(problem.n_residuals(), problem.n_params()),
        };
        progress.linearize(problem, &mut jacobian)?;
        Ok(Self::Rows(jacobian))
    }

    /// The Euclidean norm of each column of `J`.
    pub(crate) fn column_norms(&self) -> Vec<f64> {
        match self {
            // faer stores columns contiguously: a fast SIMD reduction.
            Self::Rows(j) => j.col_iter().map(|c| c.norm_l2()).collect(),
            Self::Normal(equations) => equations.column_norms.clone(),
        }
    }

    /// `Jᵀr` for the residuals `r` of the same point.
    pub(crate) fn gradient(&self, r: MatRef<'_, f64>) -> Mat<f64> {
        match self {
            Self::Rows(j) => j.transpose() * r,
            Self::Normal(equations) => equations.gradient.clone(),
        }
    }

    /// `‖J s‖²`.
    pub(crate) fn squared_change(&self, s: MatRef<'_, f64>) -> f64 {
        match self {
            Self::Rows(j) => (j * s).as_ref().squared_norm_l2(),
            Self::Normal(equations) => equations.matrix.quadratic_form(s),
        }
    }

    /// The factor of the damped step in the columns `free`, or in all of them; `diag` has one entry for each.
    ///
    /// # Errors
    /// As [`factorize`].
    pub(crate) fn factor(
        &self,
        kind: StepKind,
        diag: &[f64],
        free: Option<&[usize]>,
    ) -> Result<StepFactor, StepError> {
        match (self, free) {
            (Self::Rows(j), None) => factorize(kind, j.as_ref(), diag),
            (Self::Rows(j), Some(free)) => factorize(kind, columns(j, free).as_ref(), diag),
            (Self::Normal(equations), None) => Ok(StepFactor::Blocks {
                h: equations.matrix.clone(),
            }),
            (Self::Normal(equations), Some(free)) => Ok(StepFactor::Blocks {
                h: equations.matrix.select(free),
            }),
        }
    }
}

/// The columns `free` of `j`.
pub(crate) fn columns(j: &Mat<f64>, free: &[usize]) -> Mat<f64> {
    Mat::from_fn(j.nrows(), free.len(), |i, c| j[(i, free[c])])
}
