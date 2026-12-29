//! Truncated thin SVD and minimum-norm linear least squares.
//!
//! Every linear least-squares solve of this crate (the projection of a
//! problem without nonlinear parameters, the column-subset solves of BVLS
//! and the projector of the Golub-Pereyra Jacobian) goes through
//! [`truncated_svd`]: a thin SVD of the `rows × cols` matrix `A` with every
//! singular value at or below `ε · max(rows_for_rcond, cols) · σ_max` treated
//! as zero, the `numpy.linalg.lstsq(rcond=None)` cut-off. A rank-deficient
//! `A` then gives the minimum-norm solution.
//!
//! The decomposition must be backward stable: `U_r Σ_r V_rᵀ` has to reproduce
//! `A` to a few ulp of `‖A‖` whatever the input bits. A design matrix whose
//! entries differ by one ulp from the correctly rounded values (as one libm
//! `exp` returns them, about half an ulp from the exact value) is a valid
//! input, and a nearly rank-one Φ of that kind is exactly where an unstable
//! decomposition loses the fitted total.
//! The SVD is therefore faer's thin SVD.

use faer::Mat;
use nalgebra::{DMatrix, DVector};

/// The part of a thin SVD `A = U Σ Vᵀ` above the rank cut-off.
///
/// `u` is `rows × r`, `s` holds the `r` kept singular values and `v` is
/// `cols × r`, with `r` the numerical rank; `A ≈ u · diag(s) · vᵀ`.
#[derive(Debug, Clone)]
pub(crate) struct TruncatedSvd {
    /// Kept left singular vectors, `rows × r`.
    pub u: DMatrix<f64>,
    /// Kept singular values, all above the cut-off.
    pub s: DVector<f64>,
    /// Kept right singular vectors, `cols × r`.
    pub v: DMatrix<f64>,
}

impl TruncatedSvd {
    /// The minimum-norm least-squares solution `V_r Σ_r⁻¹ U_rᵀ b`.
    pub(crate) fn solve(&self, b: &DVector<f64>) -> DVector<f64> {
        let t = (self.u.transpose() * b).component_div(&self.s);
        &self.v * t
    }
}

/// Thin SVD of `a` with singular values at or below
/// `ε · max(rows_for_rcond, cols) · σ_max` dropped.
///
/// `rows_for_rcond` is the row count that sets the cut-off (the row count of
/// the original design matrix when `a` is its triangular factor). A matrix
/// without columns or rows gives an empty factorisation.
///
/// Returns `None` when `a` holds a NaN or ±∞ or the SVD does not converge.
pub(crate) fn truncated_svd(a: &DMatrix<f64>, rows_for_rcond: usize) -> Option<TruncatedSvd> {
    let (m, n) = a.shape();
    if !a.iter().all(|v| v.is_finite()) {
        return None;
    }
    if m == 0 || n == 0 {
        return Some(TruncatedSvd {
            u: DMatrix::zeros(m, 0),
            s: DVector::zeros(0),
            v: DMatrix::zeros(n, 0),
        });
    }
    let (u, s, v) = thin_svd(a)?;
    let s_max = s.iter().copied().fold(0.0_f64, f64::max);
    let cutoff = f64::EPSILON * rows_for_rcond.max(n) as f64 * s_max;
    let keep: Vec<usize> = (0..s.len()).filter(|&k| s[k] > cutoff).collect();
    Some(TruncatedSvd {
        u: DMatrix::from_fn(m, keep.len(), |i, k| u[(i, keep[k])]),
        s: DVector::from_fn(keep.len(), |k, _| s[keep[k]]),
        v: DMatrix::from_fn(n, keep.len(), |i, k| v[(i, keep[k])]),
    })
}

/// Minimum-norm least-squares solution of `a z = b` with the cut-off of
/// [`truncated_svd`]; `None` when that decomposition fails.
pub(crate) fn min_norm_solve(
    a: &DMatrix<f64>,
    b: &DVector<f64>,
    rows_for_rcond: usize,
) -> Option<DVector<f64>> {
    truncated_svd(a, rows_for_rcond).map(|svd| svd.solve(b))
}

/// Full thin SVD `(U, σ, V)` of a finite, non-empty `a` by faer; `None`
/// when it does not converge.
fn thin_svd(a: &DMatrix<f64>) -> Option<(DMatrix<f64>, DVector<f64>, DMatrix<f64>)> {
    let (m, n) = a.shape();
    let svd = Mat::from_fn(m, n, |i, j| a[(i, j)])
        .as_ref()
        .thin_svd()
        .ok()?;
    let (u, v) = (svd.U(), svd.V());
    let s = svd.S().column_vector();
    Some((
        DMatrix::from_fn(u.nrows(), u.ncols(), |i, k| u[(i, k)]),
        DVector::from_fn(s.nrows(), |k, _| s[k]),
        DMatrix::from_fn(v.nrows(), v.ncols(), |i, k| v[(i, k)]),
    ))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// One column of the near-collinear fixture.
    #[derive(Clone, Copy)]
    pub(crate) enum Basis {
        /// The Gaussian column as a libm `exp` returned it: 6 of 201 entries
        /// one ulp from the correctly rounded value, 0.501 to 0.506 ulp from
        /// the exact one.
        HalfUlp,
        /// The same column correctly rounded.
        CorrectlyRounded,
    }

    /// The minimum-norm coefficients `(g, constant)` of the fixture, from
    /// LAPACK (`numpy.linalg.lstsq(rcond=None)`) on the correctly rounded
    /// design matrix; identical bits on the half-ulp one.
    pub(crate) const REFERENCE: [f64; 2] = [0.500_031_703_534_673_2, 0.500_031_703_534_676_6];

    /// `Φ = [g, 1]` (201 × 2) and `y` of the near-collinear fixture: a
    /// Gaussian with centre 0 and `sigma = 5e7` on 201 points over
    /// `[-10, 10]` beside a constant, so `g` differs from 1 by at most
    /// `2·10⁻¹⁴` and the smaller singular value lies just below the cut-off.
    pub(crate) fn near_collinear(basis: Basis) -> (DMatrix<f64>, DVector<f64>) {
        let rows: Vec<[f64; 3]> = include_str!("../tests/fixtures/near_collinear_phi.txt")
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(|l| {
                let mut it = l
                    .split_whitespace()
                    .map(|h| f64::from_bits(u64::from_str_radix(h, 16).expect("hex bits")));
                [0; 3].map(|_| it.next().expect("three columns"))
            })
            .collect();
        let col = match basis {
            Basis::HalfUlp => 0,
            Basis::CorrectlyRounded => 1,
        };
        let phi = DMatrix::from_fn(
            rows.len(),
            2,
            |i, j| if j == 0 { rows[i][col] } else { 1.0 },
        );
        let y = DVector::from_fn(rows.len(), |i, _| rows[i][2]);
        (phi, y)
    }

    /// Relative difference `|a − b| / |b|`.
    pub(crate) fn rel(a: f64, b: f64) -> f64 {
        (a - b).abs() / b.abs()
    }

    /// Largest absolute entry.
    fn max_abs(a: &DMatrix<f64>) -> f64 {
        a.iter().fold(0.0_f64, |m, v| m.max(v.abs()))
    }

    /// The fixture's two design matrices really differ, by one ulp in six
    /// entries of the Gaussian column.
    #[test]
    fn fixture_differs_by_one_ulp_in_six_entries() {
        let (half, _) = near_collinear(Basis::HalfUlp);
        let (cr, _) = near_collinear(Basis::CorrectlyRounded);
        let diffs: Vec<u64> = half
            .iter()
            .zip(cr.iter())
            .filter(|(a, b)| a != b)
            .map(|(a, b)| a.to_bits().abs_diff(b.to_bits()))
            .collect();
        assert_eq!(diffs, vec![1; 6]);
    }

    /// `U_r Σ_r V_rᵀ` reproduces the half-ulp design matrix to `1e-12·‖Φ‖`
    /// (the one dropped singular value is about `6·10⁻¹⁴`), and the rank cut
    /// keeps exactly one singular value.
    #[test]
    fn half_ulp_design_matrix_is_reconstructed() {
        for basis in [Basis::HalfUlp, Basis::CorrectlyRounded] {
            let (phi, _) = near_collinear(basis);
            let svd = truncated_svd(&phi, phi.nrows()).expect("svd");
            assert_eq!(svd.s.len(), 1);
            let recon = &svd.u * DMatrix::from_diagonal(&svd.s) * svd.v.transpose();
            let err = max_abs(&(recon - &phi));
            assert!(err <= 1e-12 * max_abs(&phi), "‖UΣVᵀ − Φ‖max = {err:e}");
        }
    }

    /// The minimum-norm solve on the half-ulp design matrix gives the
    /// LAPACK coefficients and the mean of `y` as the fitted total.
    #[test]
    fn half_ulp_min_norm_solve_matches_the_reference() {
        for basis in [Basis::HalfUlp, Basis::CorrectlyRounded] {
            let (phi, y) = near_collinear(basis);
            let c = min_norm_solve(&phi, &y, phi.nrows()).expect("solve");
            let mean = y.sum() / y.len() as f64;
            assert!(rel(c[0], REFERENCE[0]) <= 1e-9, "g coefficient {}", c[0]);
            assert!(rel(c[1], REFERENCE[1]) <= 1e-9, "constant {}", c[1]);
            assert!(
                rel(c[0] + c[1], mean) <= 1e-9,
                "total {} vs mean {mean}",
                c[0] + c[1]
            );
        }
    }

    /// The orthogonal-complement projection `y − U_r U_rᵀ y` that the
    /// Golub-Pereyra Jacobian applies equals the residual `y − Φ c` of the
    /// reference coefficients on the half-ulp design matrix.
    #[test]
    fn half_ulp_projector_matches_the_reference_residual() {
        let (phi, y) = near_collinear(Basis::HalfUlp);
        let svd = truncated_svd(&phi, phi.nrows()).expect("svd");
        let projected = &y - &svd.u * (svd.u.transpose() * &y);
        let reference = &y - &phi * DVector::from_column_slice(&REFERENCE);
        let err = (projected - &reference).amax();
        assert!(err <= 1e-9 * reference.amax(), "‖P⊥y − r_ref‖max = {err:e}");
    }

    /// A well-conditioned non-square matrix (tall and wide) is reconstructed
    /// to rounding, keeps full rank and its solve is the exact solution; this
    /// pins the orientation of `U` and `V`.
    #[test]
    fn well_conditioned_matrices_reconstruct_and_solve() {
        let tall = DMatrix::from_fn(5, 3, |i, j| {
            1.0 / (1.0 + i as f64 + 2.0 * j as f64) + (i == j) as u8 as f64
        });
        let z = DVector::from_column_slice(&[1.5, -2.0, 0.25]);
        let svd = truncated_svd(&tall, 5).expect("svd");
        assert_eq!(svd.s.len(), 3);
        let recon = &svd.u * DMatrix::from_diagonal(&svd.s) * svd.v.transpose();
        assert!(max_abs(&(recon - &tall)) <= 1e-12);
        let got = svd.solve(&(&tall * &z));
        assert!(max_abs(&DMatrix::from_column_slice(3, 1, (got - &z).as_slice())) <= 1e-12);

        let wide = tall.transpose();
        let svd = truncated_svd(&wide, 3).expect("svd");
        let recon = &svd.u * DMatrix::from_diagonal(&svd.s) * svd.v.transpose();
        assert!(max_abs(&(recon - &wide)) <= 1e-12);
        let b = DVector::from_column_slice(&[1.0, 2.0, 3.0]);
        let x = svd.solve(&b);
        assert!(
            max_abs(&DMatrix::from_column_slice(
                3,
                1,
                (&wide * &x - &b).as_slice()
            )) <= 1e-12
        );
    }

    /// A non-finite entry fails the decomposition; an empty matrix gives an
    /// empty one; a zero matrix has rank zero and the zero solution.
    #[test]
    fn degenerate_inputs() {
        let mut a = DMatrix::from_element(3, 2, 1.0);
        a[(1, 1)] = f64::NAN;
        assert!(truncated_svd(&a, 3).is_none());
        a[(1, 1)] = f64::INFINITY;
        assert!(min_norm_solve(&a, &DVector::zeros(3), 3).is_none());

        let empty = truncated_svd(&DMatrix::zeros(4, 0), 4).expect("empty");
        assert_eq!(
            (empty.u.shape(), empty.s.len(), empty.v.shape()),
            ((4, 0), 0, (0, 0))
        );

        let zero = min_norm_solve(&DMatrix::zeros(3, 2), &DVector::from_element(3, 1.0), 3)
            .expect("zero matrix");
        assert_eq!(zero.as_slice(), &[0.0, 0.0]);
    }
}
