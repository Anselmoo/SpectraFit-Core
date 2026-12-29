//! Bounded-variable least squares (BVLS).
//!
//! Solves `min ½‖A c − b‖²` subject to `lo ≤ c ≤ hi` componentwise, with
//! infinite entries meaning "unbounded on that side", by the active-set
//! method of P. B. Stark and R. L. Parker, "Bounded-Variable Least-Squares:
//! an Algorithm and Applications", Computational Statistics 10:129-141, 1995.
//! It generalises the non-negative least squares of C. L. Lawson and
//! R. J. Hanson (*Solving Least Squares Problems*, 1974, ch. 23), which is the
//! special case `lo = 0`, `hi = ∞`.
//!
//! Each coefficient is either free or held at one of its bounds. The method
//! alternates two steps until the Karush-Kuhn-Tucker conditions hold:
//!
//! * **Release.** With `w = Aᵀ(b − A c)` (the negative gradient), a held
//!   coefficient whose `w` points into the box (`w > 0` at a lower bound,
//!   `w < 0` at an upper bound) can still lower the objective; the one with
//!   the largest `|w|` is freed.
//! * **Solve and interpolate.** The free coefficients are re-solved by
//!   unconstrained least squares with the held ones fixed. If the solution
//!   `z` leaves the box, the step moves from the current feasible `c` toward
//!   `z` only as far as the first bound it meets, holds every coefficient
//!   that lands on a bound, and re-solves.
//!
//! A coefficient released and immediately driven back out through the bound
//! it came from is put back and skipped for that release step (the
//! degenerate case Stark and Parker treat separately), so the method cannot
//! cycle on it.
//!
//! The start may be a warm active set (the one of a previous, nearby
//! problem); otherwise every coefficient starts free. Before the first
//! release step the start is made feasible by solving on the free set and
//! holding every coefficient whose solution falls outside the box at the
//! bound it crossed, until the free solution is feasible.
//!
//! Least-squares solves on a column subset use the truncated thin SVD of
//! `crate::lstsq`, with singular
//! values at or below `ε · max(rows, cols) · σ_max` treated as zero (the
//! `numpy.linalg.lstsq(rcond=None)` cut-off), so a rank-deficient subset
//! gives the minimum-norm solution. A held coefficient is stored exactly at
//! its bound.

use nalgebra::{DMatrix, DVector};

/// Where a coefficient ends.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundState {
    /// Inside the box (or on a bound without being held there).
    Free,
    /// Held at its finite lower bound.
    AtLower,
    /// Held at its finite upper bound.
    AtUpper,
}

/// Result of [`bvls`].
#[derive(Debug, Clone)]
pub struct BvlsSolution {
    /// The coefficients; a held one equals its bound bit for bit.
    pub coefficients: Vec<f64>,
    /// Per coefficient: free or held at which bound.
    pub state: Vec<BoundState>,
    /// Whether the KKT conditions were met within the iteration cap.
    pub converged: bool,
}

/// Least-squares solve of `a[:, cols] z = rhs` ([`crate::lstsq::min_norm_solve`],
/// `rcond` cut-off on `rows_for_rcond`), or `None` when the sub-matrix is not
/// finite or the SVD fails.
fn subset_solve(
    a: &DMatrix<f64>,
    cols: &[usize],
    rhs: &DVector<f64>,
    rows_for_rcond: usize,
) -> Option<DVector<f64>> {
    let sub = DMatrix::from_fn(a.nrows(), cols.len(), |i, k| a[(i, cols[k])]);
    crate::lstsq::min_norm_solve(&sub, rhs, rows_for_rcond)
}

/// `b − A_held c_held` over the held coefficients.
fn held_rhs(a: &DMatrix<f64>, b: &DVector<f64>, c: &[f64], state: &[BoundState]) -> DVector<f64> {
    let mut rhs = b.clone();
    for (j, s) in state.iter().enumerate() {
        if *s != BoundState::Free && c[j] != 0.0 {
            rhs.axpy(-c[j], &a.column(j), 1.0);
        }
    }
    rhs
}

/// The bound `z` crosses (and the state it would be held in), if any.
fn crossed(z: f64, (lo, hi): (f64, f64)) -> Option<(f64, BoundState)> {
    if z < lo {
        Some((lo, BoundState::AtLower))
    } else if z > hi {
        Some((hi, BoundState::AtUpper))
    } else {
        None
    }
}

/// Initial state from a warm start; a warm hold on an infinite bound (or a
/// warm start of the wrong length) is ignored.
fn initial_state(bounds: &[(f64, f64)], warm: Option<&[BoundState]>) -> Vec<BoundState> {
    match warm {
        Some(w) if w.len() == bounds.len() => w
            .iter()
            .zip(bounds)
            .map(|(s, &(lo, hi))| match s {
                BoundState::AtLower if lo.is_finite() => BoundState::AtLower,
                BoundState::AtUpper if hi.is_finite() => BoundState::AtUpper,
                _ => BoundState::Free,
            })
            .collect(),
        _ => vec![BoundState::Free; bounds.len()],
    }
}

/// Bounded-variable least squares, `min ½‖A c − b‖²` with `lo ≤ c ≤ hi`.
///
/// `b` has a row per row of `a`, and `bounds[j] = (lo_j, hi_j)`, with `lo_j ≤ hi_j`, one entry
/// per column; `warm` is an optional
/// starting active set. `rows_for_rcond` is the row count that sets the SVD
/// cut-off (the row count of the original design matrix when `a` is its
/// triangular factor). Returns `None` when a subset SVD fails.
#[must_use]
pub fn bvls(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    bounds: &[(f64, f64)],
    warm: Option<&[BoundState]>,
    rows_for_rcond: usize,
) -> Option<BvlsSolution> {
    let n = a.ncols();
    let mut state = initial_state(bounds, warm);
    let mut c: Vec<f64> = state
        .iter()
        .zip(bounds)
        .map(|(s, &(lo, hi))| match s {
            BoundState::AtLower => lo,
            BoundState::AtUpper => hi,
            BoundState::Free => 0.0,
        })
        .collect();

    // Feasible start: solve on the free set, hold whatever leaves the box.
    loop {
        let free: Vec<usize> = (0..n).filter(|&j| state[j] == BoundState::Free).collect();
        if free.is_empty() {
            break;
        }
        let z = subset_solve(a, &free, &held_rhs(a, b, &c, &state), rows_for_rcond)?;
        let mut any = false;
        for (k, &j) in free.iter().enumerate() {
            if let Some((bound, s)) = crossed(z[k], bounds[j]) {
                c[j] = bound;
                state[j] = s;
                any = true;
            }
        }
        if !any {
            for (k, &j) in free.iter().enumerate() {
                c[j] = z[k];
            }
            break;
        }
    }

    // Release steps. Each one frees one coefficient and ends at a feasible
    // point with an objective no larger than before; the cap is a safeguard.
    let max_release = 10 * (n + 1);
    let a_norm = a.norm();
    for _ in 0..max_release {
        let cv = DVector::from_column_slice(&c);
        let r = b - a * &cv;
        let w = a.transpose() * &r;
        // Round-off level of w: ε·n·‖A‖·(‖b‖ + ‖A‖‖c‖), scaled by 4.
        let tol = 4.0 * f64::EPSILON * n.max(1) as f64 * a_norm * (b.norm() + a_norm * cv.norm());
        let mut skipped: Vec<usize> = Vec::new();
        let released = loop {
            let pick = (0..n)
                .filter(|j| !skipped.contains(j))
                .filter(|&j| match state[j] {
                    BoundState::AtLower => w[j] > tol,
                    BoundState::AtUpper => w[j] < -tol,
                    BoundState::Free => false,
                })
                .fold(None, |best: Option<usize>, j| match best {
                    Some(k) if w[k].abs() >= w[j].abs() => Some(k),
                    _ => Some(j),
                });
            let Some(t) = pick else {
                break false;
            };
            let from = state[t];
            state[t] = BoundState::Free;
            let free: Vec<usize> = (0..n).filter(|&j| state[j] == BoundState::Free).collect();
            let z = subset_solve(a, &free, &held_rhs(a, b, &c, &state), rows_for_rcond)?;
            let kt = free.iter().position(|&j| j == t).unwrap_or(0);
            let back_out = match from {
                BoundState::AtLower => z[kt] < c[t],
                BoundState::AtUpper => z[kt] > c[t],
                BoundState::Free => false,
            };
            if back_out {
                state[t] = from;
                skipped.push(t);
                continue;
            }
            interpolate(a, b, bounds, &mut c, &mut state, z, &free, rows_for_rcond)?;
            break true;
        };
        if !released {
            return Some(BvlsSolution {
                coefficients: c,
                state,
                converged: true,
            });
        }
    }
    Some(BvlsSolution {
        coefficients: c,
        state,
        converged: false,
    })
}

/// The solve-and-interpolate loop after a release: move from the feasible
/// `c` toward the free solution `z`, holding coefficients at the bounds met,
/// until the free solution is feasible.
// Allowed: the matrix, data, box, the mutable iterate and state, the first
// free solution with its column set, and the rcond row count are each read
// or updated directly; a struct would only rename this list.
#[allow(clippy::too_many_arguments)]
fn interpolate(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    bounds: &[(f64, f64)],
    c: &mut [f64],
    state: &mut [BoundState],
    mut z: DVector<f64>,
    free0: &[usize],
    rows_for_rcond: usize,
) -> Option<()> {
    let mut free = free0.to_vec();
    loop {
        // Largest step fraction that keeps every free coefficient in the box.
        let mut alpha = 1.0_f64;
        let mut hit: Vec<(usize, f64, BoundState)> = Vec::new();
        for (k, &j) in free.iter().enumerate() {
            if let Some((bound, s)) = crossed(z[k], bounds[j]) {
                let frac = (bound - c[j]) / (z[k] - c[j]);
                let frac = if frac.is_finite() {
                    frac.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                if frac < alpha {
                    alpha = frac;
                    hit.clear();
                }
                if frac <= alpha {
                    hit.push((j, bound, s));
                }
            }
        }
        if hit.is_empty() {
            for (k, &j) in free.iter().enumerate() {
                c[j] = z[k];
            }
            return Some(());
        }
        for (k, &j) in free.iter().enumerate() {
            c[j] += alpha * (z[k] - c[j]);
            // Round-off can put an interpolated value a hair outside.
            let (lo, hi) = bounds[j];
            if c[j] < lo {
                c[j] = lo;
            } else if c[j] > hi {
                c[j] = hi;
            }
        }
        for (j, bound, s) in hit {
            c[j] = bound;
            state[j] = s;
        }
        free.retain(|&j| state[j] == BoundState::Free);
        if free.is_empty() {
            return Some(());
        }
        z = subset_solve(a, &free, &held_rhs(a, b, c, state), rows_for_rcond)?;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solve(a: &[&[f64]], b: &[f64], bounds: &[(f64, f64)]) -> BvlsSolution {
        let m = a.len();
        let n = a[0].len();
        let am = DMatrix::from_fn(m, n, |i, j| a[i][j]);
        bvls(&am, &DVector::from_column_slice(b), bounds, None, m).expect("svd")
    }

    const INF: f64 = f64::INFINITY;

    /// BVLS on the near-collinear design matrix whose Gaussian column has
    /// half-ulp differences from the correctly rounded values: with an
    /// inactive box the subset solve gives the LAPACK minimum-norm
    /// coefficients and the mean of `y` as the total.
    #[test]
    fn half_ulp_design_matrix_gives_the_reference_coefficients() {
        use crate::lstsq::tests::{near_collinear, rel, Basis, REFERENCE};
        let (phi, y) = near_collinear(Basis::HalfUlp);
        let s = bvls(&phi, &y, &[(-10.0, 10.0), (-INF, INF)], None, phi.nrows()).expect("svd");
        assert!(s.converged);
        let mean = y.sum() / y.len() as f64;
        let (g, c) = (s.coefficients[0], s.coefficients[1]);
        assert!(rel(g, REFERENCE[0]) <= 1e-9, "g coefficient {g}");
        assert!(rel(c, REFERENCE[1]) <= 1e-9, "constant {c}");
        assert!(rel(g + c, mean) <= 1e-9, "total {} vs mean {mean}", g + c);
    }

    /// No bound active: the unconstrained least-squares solution.
    #[test]
    fn interior_solution_is_plain_least_squares() {
        let s = solve(
            &[&[1.0, 0.0], &[0.0, 1.0], &[1.0, 1.0]],
            &[1.0, 2.0, 3.0],
            &[(-INF, INF), (-10.0, 10.0)],
        );
        assert!(s.converged);
        assert!((s.coefficients[0] - 1.0).abs() < 1e-14);
        assert!((s.coefficients[1] - 2.0).abs() < 1e-14);
        assert_eq!(s.state, vec![BoundState::Free, BoundState::Free]);
    }

    /// An upper bound that excludes the unconstrained optimum is met exactly,
    /// and the other coefficient is the least-squares solution given it.
    #[test]
    fn active_upper_bound_is_met_exactly() {
        let s = solve(
            &[&[1.0, 0.0], &[0.0, 1.0], &[1.0, 1.0]],
            &[1.0, 2.0, 3.0],
            &[(-INF, INF), (-INF, 1.5)],
        );
        assert_eq!(s.coefficients[1], 1.5);
        assert_eq!(s.state[1], BoundState::AtUpper);
        // min (c0 − 1)² + (c0 + 1.5 − 3)² → c0 = 1.25
        assert!((s.coefficients[0] - 1.25).abs() < 1e-14);
    }

    /// Non-negative least squares is the special case lo = 0, hi = ∞.
    #[test]
    fn nnls_special_case() {
        let s = solve(
            &[&[1.0, 1.0], &[1.0, 2.0], &[1.0, 3.0]],
            &[3.0, 2.0, 1.0],
            &[(0.0, INF); 2],
        );
        // Unconstrained: c = (4, −1); with c ≥ 0 the slope is held at 0 and
        // the intercept is the mean, 2.
        assert_eq!(s.coefficients[1], 0.0);
        assert_eq!(s.state[1], BoundState::AtLower);
        assert!((s.coefficients[0] - 2.0).abs() < 1e-14);
    }

    /// Every coefficient fixed by a degenerate box lo = hi.
    #[test]
    fn every_coefficient_fixed() {
        let s = solve(
            &[&[1.0, 2.0], &[3.0, 4.0]],
            &[1.0, 1.0],
            &[(0.5, 0.5), (-1.0, -1.0)],
        );
        assert_eq!(s.coefficients, vec![0.5, -1.0]);
        assert!(s.converged);
    }

    /// No column at all.
    #[test]
    fn empty_problem() {
        let a = DMatrix::<f64>::zeros(3, 0);
        let s = bvls(
            &a,
            &DVector::from_column_slice(&[1.0, 2.0, 3.0]),
            &[],
            None,
            3,
        )
        .expect("svd");
        assert!(s.coefficients.is_empty() && s.converged);
    }

    /// Two identical columns: the minimum-norm split, inside the box.
    #[test]
    fn rank_deficient_columns_give_the_minimum_norm_split() {
        let s = solve(&[&[1.0, 1.0], &[1.0, 1.0]], &[2.0, 2.0], &[(-INF, INF); 2]);
        assert!((s.coefficients[0] - 1.0).abs() < 1e-14);
        assert!((s.coefficients[1] - 1.0).abs() < 1e-14);
    }

    /// A warm start from the solution's own active set gives the same answer,
    /// and so does a wrong warm start.
    #[test]
    fn warm_start_does_not_change_the_solution() {
        let a = DMatrix::from_row_slice(3, 2, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        let b = DVector::from_column_slice(&[1.0, 2.0, 3.0]);
        let bounds = [(-INF, INF), (-INF, 1.5)];
        let cold = bvls(&a, &b, &bounds, None, 3).expect("svd");
        for warm in [
            vec![BoundState::Free, BoundState::AtUpper],
            vec![BoundState::AtLower, BoundState::Free],
            vec![BoundState::Free],
        ] {
            let s = bvls(&a, &b, &bounds, Some(&warm), 3).expect("svd");
            assert_eq!(s.state, cold.state, "warm {warm:?}");
            for (x, y) in s.coefficients.iter().zip(&cold.coefficients) {
                assert!((x - y).abs() < 1e-14, "warm {warm:?}");
            }
        }
    }

    /// The fixed-seed corpus of `tests/fixtures/bvls_scipy.json` (520
    /// problems: 1-4 Gaussian columns with an optional constant and slope
    /// column on 10-16 points, random boxes, 73 of them non-negative least
    /// squares), against `scipy.optimize.lsq_linear(method="bvls")` and, for
    /// the non-negative ones, `scipy.optimize.nnls`: the objective within
    /// 1e-12 relative and the same active set. The corpus keeps only
    /// non-degenerate solutions, so the active set is well defined. The
    /// program that made it is not part of this repository.
    #[test]
    fn matches_scipy_on_the_fixed_seed_corpus() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/bvls_scipy.json"
        );
        let fixture: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(path).expect("fixture")).expect("json");
        let floats = |v: &serde_json::Value| -> Vec<f64> {
            v.as_array()
                .expect("array")
                .iter()
                .map(|x| x.as_f64().expect("number"))
                .collect()
        };
        let bound = |v: &serde_json::Value, inf: f64| v.as_f64().unwrap_or(inf);
        let problems = fixture["problems"].as_array().expect("problems");
        assert!(problems.len() >= 500);
        let (mut with_active, mut nnls) = (0, 0);
        for (i, p) in problems.iter().enumerate() {
            let m = p["m"].as_u64().expect("m") as usize;
            let n = p["n"].as_u64().expect("n") as usize;
            let a = DMatrix::from_row_slice(m, n, &floats(&p["a"]));
            let b = DVector::from_column_slice(&floats(&p["b"]));
            let bounds: Vec<(f64, f64)> = p["lo"]
                .as_array()
                .expect("lo")
                .iter()
                .zip(p["hi"].as_array().expect("hi"))
                .map(|(lo, hi)| (bound(lo, -INF), bound(hi, INF)))
                .collect();
            let s = bvls(&a, &b, &bounds, None, m).expect("svd");
            assert!(s.converged, "problem {i}");
            let c = DVector::from_column_slice(&s.coefficients);
            let cost = 0.5 * (&a * &c - &b).norm_squared();
            let want = p["cost"].as_f64().expect("cost");
            assert!(
                (cost - want).abs() <= 1e-12 * want.max(f64::MIN_POSITIVE),
                "problem {i}: cost {cost:e}, scipy {want:e}"
            );
            let active: Vec<i64> = p["active"]
                .as_array()
                .expect("active")
                .iter()
                .map(|v| v.as_i64().expect("int"))
                .collect();
            let ours: Vec<i64> = s
                .state
                .iter()
                .map(|st| match st {
                    BoundState::AtLower => -1,
                    BoundState::AtUpper => 1,
                    BoundState::Free => 0,
                })
                .collect();
            assert_eq!(ours, active, "problem {i}: active set");
            for (j, st) in s.state.iter().enumerate() {
                let (lo, hi) = bounds[j];
                match st {
                    BoundState::AtLower => assert_eq!(s.coefficients[j], lo),
                    BoundState::AtUpper => assert_eq!(s.coefficients[j], hi),
                    BoundState::Free => assert!(lo <= s.coefficients[j] && s.coefficients[j] <= hi),
                }
            }
            with_active += usize::from(active.iter().any(|&v| v != 0));
            if p["nnls"].as_bool().expect("nnls") {
                nnls += 1;
                let want = p["cost_nnls"].as_f64().expect("cost_nnls");
                assert!(
                    (cost - want).abs() <= 1e-12 * want.max(f64::MIN_POSITIVE),
                    "problem {i}: cost {cost:e}, nnls {want:e}"
                );
            }
        }
        assert!(with_active > 300 && nnls > 50, "{with_active} / {nnls}");
    }
}
