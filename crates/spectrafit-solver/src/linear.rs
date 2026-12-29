//! `solver = "nnls"`: the exact answer of a fit that is linear in its free parameters.
//!
//! The curve is `f(p) = f(p₀) + J (p − p₀)` with a constant `J`, so the weighted sum of squares
//! has its minimum in the box of the bounds at the solution of one bounded linear least-squares
//! problem, `min ‖J p − (J p₀ − r₀)‖`, which [`bvls`] solves with an active set. With `min = 0`
//! on every parameter that is the non-negative least squares of Lawson and Hanson.
//!
//! `p₀` is the point of the box closest to zero, not the start of the request: the answer does
//! not depend on it, and a start far away would only cost digits.

use levenberg_marquardt::LeastSquaresProblem;
use nalgebra::{DMatrix, DVector};
use spectrafit_graph::CompiledGraph;
use spectrafit_levenberg_marquardt::{Termination, TrustRegionProblem};
use spectrafit_types::{FitGraphSpec, JacobianMode};
use spectrafit_varpro::bvls;

use crate::error::SolverError;
use crate::free_parameters::first_nonlinear;
use crate::lm_problem::LmProblem;

/// The evaluations of the curve a solve takes: at `p₀` and at the solution.
const EVALUATIONS: usize = 2;

/// Refuse a graph or options this solver has no exact answer for.
///
/// A graph that does not compile passes: the fit reports what is wrong with it.
///
/// # Errors
/// [`SolverError::NnlsNonlinear`] naming the first free or tied parameter the curve is not
/// linear in, and [`SolverError::NnlsFiniteDifferenceUnsupported`].
pub(crate) fn check(graph: &FitGraphSpec, jacobian: JacobianMode) -> Result<(), SolverError> {
    if jacobian == JacobianMode::FiniteDifference {
        return Err(SolverError::NnlsFiniteDifferenceUnsupported);
    }
    let Ok(cg) = CompiledGraph::compile(graph) else {
        return Ok(());
    };
    match first_nonlinear(&cg) {
        Some((node, param)) => Err(SolverError::NnlsNonlinear { node, param }),
        None => Ok(()),
    }
}

/// Move `problem` to the minimum in its box. Returns why it ended there.
///
/// [`Termination::Gtol`] is the optimum: the gradient vanishes for every parameter off its
/// bounds and points out of the box for the others.
pub(crate) fn solve(problem: &mut LmProblem<'_>, max_nfev: usize) -> Termination {
    let n = problem.n_params();
    if n == 0 {
        return Termination::NoImprovement;
    }
    if max_nfev < EVALUATIONS {
        // The one evaluation is the start of the request, which stays.
        let finite = LeastSquaresProblem::residuals(problem).is_some_and(|r| all_finite(&r));
        return match finite {
            true => Termination::MaxEval,
            false => Termination::NumericalError,
        };
    }
    let bounds = TrustRegionProblem::bounds(problem)
        .unwrap_or_else(|| vec![(f64::NEG_INFINITY, f64::INFINITY); n]);
    let base = DVector::from_iterator(n, bounds.iter().map(|&(lo, hi)| 0.0_f64.clamp(lo, hi)));
    LeastSquaresProblem::set_params(problem, &base);
    let Some(r) = LeastSquaresProblem::residuals(problem).filter(all_finite) else {
        return Termination::NumericalError;
    };
    // Only after finite residuals: a Jacobian that is evaluated is also counted.
    let Some(j) =
        LeastSquaresProblem::jacobian(problem).filter(|j| j.iter().all(|v| v.is_finite()))
    else {
        return Termination::NumericalError;
    };
    let target = &j * &base - r;
    let Some((solution, converged)) = solve_scaled(j, &target, &bounds) else {
        return Termination::NumericalError;
    };
    LeastSquaresProblem::set_params(problem, &solution);
    let finite = LeastSquaresProblem::residuals(problem).is_some_and(|r| all_finite(&r));
    match (finite, converged) {
        (false, _) => Termination::NumericalError,
        (true, true) => Termination::Gtol,
        (true, false) => Termination::MaxEval,
    }
}

fn all_finite(v: &DVector<f64>) -> bool {
    v.iter().all(|x| x.is_finite())
}

/// [`bvls`] with every column brought to a norm near one by a power of two, which moves no
/// digit of a value or a bound. The cut-off for a dependent column then compares directions and
/// not the units of the parameters.
fn solve_scaled(
    mut a: DMatrix<f64>,
    b: &DVector<f64>,
    bounds: &[(f64, f64)],
) -> Option<(DVector<f64>, bool)> {
    let units: Vec<f64> = a.column_iter().map(|c| power_of_two(c.norm())).collect();
    for (mut column, unit) in a.column_iter_mut().zip(&units) {
        column /= *unit;
    }
    let boxed: Vec<_> = bounds
        .iter()
        .zip(&units)
        .map(|(&(lo, hi), unit)| (lo * unit, hi * unit))
        .collect();
    let rows = a.nrows().max(a.ncols());
    let found = bvls(&a, b, &boxed, None, rows)?;
    let values = found.coefficients.iter().zip(&units).map(|(c, u)| c / u);
    Some((DVector::from_iterator(units.len(), values), found.converged))
}

/// The power of two next to `norm`, 1 for a norm that has none in a safe range.
fn power_of_two(norm: f64) -> f64 {
    let exponent = norm.log2().round();
    if exponent.is_finite() && exponent.abs() <= 500.0 {
        exponent.exp2()
    } else {
        1.0
    }
}
