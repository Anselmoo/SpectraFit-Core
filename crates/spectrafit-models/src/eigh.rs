//! Eigen-decomposition of a Hermitian matrix, with derivatives that stay right where
//! eigenvalues coincide.
//!
//! # What has a derivative
//!
//! Where eigenvalues of `H` meet, a single one has none: `diag(p, −p)` has the sorted eigenvalues
//! `∓|p|`, with a kink at `p = 0`, and the eigenvectors of a degenerate level are an arbitrary
//! basis of its space. Two kinds of quantities stay smooth, and only these have
//! derivatives here:
//!
//! - the **sum** of the eigenvalues of a cluster of close levels
//!   ([`Eigh::cluster_sum_derivatives`]), as long as the cluster stays apart from the others;
//! - a **spectrum** `S = Σ_k ⟨u_k|W|u_k⟩·f(λ_k) = tr(W f(H))`, the sum over all levels of a
//!   smooth line `f` times an intensity ([`Eigh::observable`]).
//!
//! No function returns the derivative of one eigenvalue or eigenvector. For an
//! isolated level its cluster is that level alone, so nothing is lost.
//!
//! # Method
//!
//! With `D = Uᴴ dH U` and `V = Uᴴ W U` the derivative of the spectrum along `dH` is
//! `dS = Σ_ij V_ji D_ij f[λ_i, λ_j]` with the divided difference
//! `f[a, b] = (f(a) − f(b))/(a − b)` (Daleckii and Krein, 1965; Higham, *Functions of
//! Matrices*, SIAM 2008, Theorem 3.11). For two levels of one cluster `f′` at their middle takes its
//! place. The quotient of two close levels loses digits like `ε·‖H‖/|a − b|`,
//! and `f′` is off by `(a − b)²f‴/24`, so the bound between the two,
//! [`EighConfig::cluster_tau_rel`], has to lie well below the width of a line and well above
//! rounding.
//!
//! The decomposition is faer's, called with `Par::Seq` throughout: faer's global
//! setting and the number of threads change no bit of a result.

use std::fmt;
use std::ops::Range;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::evd::{self_adjoint_evd, self_adjoint_evd_scratch, ComputeEigenvectors};
use faer::linalg::matmul::matmul;
use faer::{c64, diag::Diag, Accum, Mat, MatRef, Par};

/// A matrix counts as Hermitian when no entry differs from the conjugate of its mirror image by more
/// than this many roundings of the Frobenius norm.
const HERMITIAN_ROUNDINGS: f64 = 100.0;

/// Settings of [`eigh`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EighConfig {
    /// Neighbouring eigenvalues belong to one cluster when they are at most this part of
    /// the Frobenius norm of the matrix apart. 0 turns clustering off, so that
    /// even equal eigenvalues are told apart; derivatives are then wrong
    /// at a degeneracy.
    pub cluster_tau_rel: f64,
}

impl EighConfig {
    /// The default of [`cluster_tau_rel`](EighConfig::cluster_tau_rel).
    pub const DEFAULT_CLUSTER_TAU_REL: f64 = 1e-8;
}

impl Default for EighConfig {
    fn default() -> Self {
        EighConfig {
            cluster_tau_rel: Self::DEFAULT_CLUSTER_TAU_REL,
        }
    }
}

/// Why [`eigh`] or one of its derivatives has no result.
#[derive(Debug, Clone, PartialEq)]
pub enum EighError {
    /// The matrix has no rows, is not square, or has not the size of the decomposed one.
    WrongShape {
        /// Rows of the matrix.
        rows: usize,
        /// Columns of the matrix.
        columns: usize,
        /// The number of both it should have, where there is one.
        expected: Option<usize>,
    },
    /// An entry is NaN or infinite, or the norm overflows.
    NotFinite,
    /// The entry at `row`, `column` is not the conjugate of the one at `column`, `row`.
    NotHermitian {
        /// Row of the entry that is off by most.
        row: usize,
        /// Column of that entry.
        column: usize,
        /// Size of the difference.
        difference: f64,
    },
    /// `cluster_tau_rel` is negative, NaN or infinite.
    InvalidTolerance(f64),
    /// The iteration for the eigenvalues did not converge.
    NoConvergence,
}

impl fmt::Display for EighError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EighError::WrongShape {
                rows,
                columns,
                expected: Some(n),
            } => write!(f, "expected a {n} x {n} matrix, got {rows} x {columns}"),
            EighError::WrongShape { rows, columns, .. } => {
                write!(f, "expected a square matrix, got {rows} x {columns}")
            }
            EighError::NotFinite => {
                write!(f, "the matrix has an entry or a norm that is not finite")
            }
            EighError::NotHermitian {
                row,
                column,
                difference,
            } => write!(
                f,
                "the matrix is not Hermitian: entry ({row}, {column}) differs from the conjugate \
                 of entry ({column}, {row}) by {difference:e}"
            ),
            EighError::InvalidTolerance(tau) => {
                write!(
                    f,
                    "cluster_tau_rel must be finite and not negative, got {tau}"
                )
            }
            EighError::NoConvergence => write!(f, "the eigenvalue iteration did not converge"),
        }
    }
}

impl std::error::Error for EighError {}

/// The eigen-decomposition `H = U Λ Uᴴ` of a Hermitian matrix.
#[derive(Debug, Clone)]
pub struct Eigh {
    values: Vec<f64>,
    vectors: Mat<c64>,
    clusters: Vec<Range<usize>>,
    /// The cluster of each eigenvalue.
    cluster_of: Vec<usize>,
    config: EighConfig,
}

/// The complex matrix with the rows `re + i·im`; without `im` a real one.
///
/// # Errors
/// [`EighError::WrongShape`] when a row is longer or shorter than the first one of `re`, or
/// `re` and `im` have different numbers of rows.
///
/// # Examples
///
/// ```
/// use spectrafit_models::eigh::from_rows;
///
/// let h = from_rows(&[vec![1.0, 2.0], vec![2.0, 1.0]], Some(&[vec![0.0, 3.0], vec![-3.0, 0.0]]));
/// assert_eq!(h.unwrap()[(0, 1)].im, 3.0);
/// ```
pub fn from_rows(re: &[Vec<f64>], im: Option<&[Vec<f64>]>) -> Result<Mat<c64>, EighError> {
    let columns = re.first().map_or(0, Vec::len);
    for (part, rows) in [Some(re), im].into_iter().flatten().map(|p| (p, p.len())) {
        let uneven = part.iter().map(Vec::len).find(|&n| n != columns);
        if uneven.is_some() || rows != re.len() {
            return Err(EighError::WrongShape {
                rows,
                columns: uneven.unwrap_or(columns),
                expected: Some(re.len()),
            });
        }
    }
    Ok(Mat::from_fn(re.len(), columns, |i, j| {
        c64::new(re[i][j], im.map_or(0.0, |im| im[i][j]))
    }))
}

/// `h` when it is square, finite and Hermitian, with rounding errors of the symmetry averaged out.
fn hermitian(h: MatRef<'_, c64>, expected: Option<usize>) -> Result<Mat<c64>, EighError> {
    let (rows, columns) = (h.nrows(), h.ncols());
    if rows != columns || rows == 0 || expected.is_some_and(|n| n != rows) {
        return Err(EighError::WrongShape {
            rows,
            columns,
            expected,
        });
    }
    let norm = frobenius(h);
    if !norm.is_finite() {
        return Err(EighError::NotFinite);
    }
    let (mut row, mut column, mut difference) = (0, 0, 0.0_f64);
    for j in 0..columns {
        for i in j..rows {
            let d = h[(i, j)] - h[(j, i)].conj();
            let d = d.re.hypot(d.im);
            if d > difference {
                (row, column, difference) = (i, j, d);
            }
        }
    }
    if difference > HERMITIAN_ROUNDINGS * f64::EPSILON * norm {
        return Err(EighError::NotHermitian {
            row,
            column,
            difference,
        });
    }
    Ok(Mat::from_fn(rows, columns, |i, j| {
        (h[(i, j)] + h[(j, i)].conj()) * 0.5
    }))
}

/// The Frobenius norm; NaN or infinite when an entry is.
fn frobenius(h: MatRef<'_, c64>) -> f64 {
    let mut norm = 0.0_f64;
    for j in 0..h.ncols() {
        for i in 0..h.nrows() {
            let z = h[(i, j)];
            // `hypot` answers infinity for (infinity, NaN), so a NaN is looked for first.
            if z.re.is_nan() || z.im.is_nan() {
                return f64::NAN;
            }
            norm = norm.hypot(z.re).hypot(z.im);
        }
    }
    norm
}

/// Decompose the Hermitian matrix `h`.
///
/// The eigenvalues come in ascending order. The result is the same to the bit
/// for every number of threads and every global setting of faer.
///
/// # Errors
/// [`EighError`] for a matrix that is empty, not square, not finite or not Hermitian, a
/// `cluster_tau_rel` that is negative or not finite, and an iteration that does not converge.
///
/// # Examples
///
/// ```
/// use faer::{c64, Mat};
/// use spectrafit_models::eigh::{eigh, EighConfig};
///
/// // A twofold level at 1 and one at 3, split by a perturbation diag(1, −1, 0).
/// let diagonal = |d: [f64; 3]| {
///     Mat::from_fn(3, 3, |i, j| c64::new(if i == j { d[i] } else { 0.0 }, 0.0))
/// };
/// let e = eigh(diagonal([1.0, 1.0, 3.0]).as_ref(), &EighConfig::default()).unwrap();
/// assert_eq!(e.clusters(), [0..2, 2..3]);
/// // The two levels have slopes +1 and −1, their sum has the slope 0.
/// let slopes = e.cluster_sum_derivatives(diagonal([1.0, -1.0, 0.0]).as_ref()).unwrap();
/// assert_eq!(slopes, [0.0, 0.0]);
/// ```
pub fn eigh(h: MatRef<'_, c64>, config: &EighConfig) -> Result<Eigh, EighError> {
    let tau = config.cluster_tau_rel;
    if !(tau.is_finite() && tau >= 0.0) {
        return Err(EighError::InvalidTolerance(tau));
    }
    let h = hermitian(h, None)?;
    let n = h.nrows();
    let mut s = Diag::<c64>::zeros(n);
    let mut vectors = Mat::<c64>::zeros(n, n);
    let scratch =
        self_adjoint_evd_scratch::<c64>(n, ComputeEigenvectors::Yes, Par::Seq, Default::default());
    self_adjoint_evd(
        h.as_ref(),
        s.as_mut(),
        Some(vectors.as_mut()),
        Par::Seq,
        MemStack::new(&mut MemBuffer::new(scratch)),
        Default::default(),
    )
    .map_err(|_| EighError::NoConvergence)?;
    let values: Vec<f64> = (0..n).map(|i| s[i].re).collect();
    let bound = tau * frobenius(h.as_ref());
    let mut clusters: Vec<Range<usize>> = Vec::new();
    let mut cluster_of = Vec::with_capacity(n);
    for (i, value) in values.iter().enumerate() {
        match clusters.last_mut() {
            Some(last) if tau > 0.0 && value - values[i - 1] <= bound => last.end = i + 1,
            _ => clusters.push(i..i + 1),
        }
        cluster_of.push(clusters.len() - 1);
    }
    Ok(Eigh {
        values,
        vectors,
        clusters,
        cluster_of,
        config: *config,
    })
}

impl Eigh {
    /// The eigenvalues, ascending. One of a cluster has no derivative of its own.
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.values
    }

    /// The eigenvectors as columns, in the order of the values. Those of a
    /// cluster are one basis of its space among many, and the phase of each is arbitrary.
    #[must_use]
    pub fn vectors(&self) -> MatRef<'_, c64> {
        self.vectors.as_ref()
    }

    /// The clusters of close eigenvalues as ranges of their positions. The
    /// distance of neighbours decides, so a long chain can be wider than the bound.
    #[must_use]
    pub fn clusters(&self) -> &[Range<usize>] {
        &self.clusters
    }

    /// The settings the decomposition was made with.
    #[must_use]
    pub fn config(&self) -> &EighConfig {
        &self.config
    }

    /// The sum of the eigenvalues of each cluster.
    #[must_use]
    pub fn cluster_sums(&self) -> Vec<f64> {
        let sum = |c: &Range<usize>| self.values[c.clone()].iter().sum();
        self.clusters.iter().map(sum).collect()
    }

    /// The derivative of each of the [`cluster_sums`](Eigh::cluster_sums) when the matrix
    /// changes along the Hermitian `dh`: the trace of `dh` over the space of the cluster.
    ///
    /// # Errors
    /// [`EighError`] when `dh` has another size, or is not finite or not Hermitian.
    pub fn cluster_sum_derivatives(&self, dh: MatRef<'_, c64>) -> Result<Vec<f64>, EighError> {
        let d = self.in_eigenbasis(dh)?;
        let sum = |c: &Range<usize>| c.clone().map(|i| d[(i, i)].re).sum();
        Ok(self.clusters.iter().map(sum).collect())
    }

    /// The spectrum of the observable `w` and its derivatives along each of `directions`,
    /// ready to be evaluated for any line shape.
    ///
    /// `w` is Hermitian, `|t⟩⟨t|` for the transition to the state `t`, or a sum
    /// of such terms. The spectrum is linear in `w`, so the derivative
    /// for a change of `w` is the spectrum of that change.
    ///
    /// # Errors
    /// [`EighError`] when `w` or a direction has another size, or is not finite or not Hermitian.
    pub fn observable(
        &self,
        w: MatRef<'_, c64>,
        directions: &[Mat<c64>],
    ) -> Result<Observable<'_>, EighError> {
        let n = self.values.len();
        let v = self.in_eigenbasis(w)?;
        let coupling = |dh: &Mat<c64>| {
            let d = self.in_eigenbasis(dh.as_ref())?;
            // The terms (i, j) and (j, i) are equal; the lower triangle holds both.
            Ok(Mat::from_fn(n, n, |i, j| {
                let pair = (v[(j, i)] * d[(i, j)]).re;
                match i.cmp(&j) {
                    std::cmp::Ordering::Less => 0.0,
                    std::cmp::Ordering::Equal => pair,
                    std::cmp::Ordering::Greater => 2.0 * pair,
                }
            }))
        };
        Ok(Observable {
            eigh: self,
            weights: (0..n).map(|i| v[(i, i)].re).collect(),
            couplings: directions.iter().map(coupling).collect::<Result<_, _>>()?,
        })
    }

    /// `Uᴴ m U` of a Hermitian `m`.
    fn in_eigenbasis(&self, m: MatRef<'_, c64>) -> Result<Mat<c64>, EighError> {
        let n = self.values.len();
        let m = hermitian(m, Some(n))?;
        let one = c64::new(1.0, 0.0);
        let u = self.vectors.as_ref();
        let (mut half, mut full) = (Mat::zeros(n, n), Mat::zeros(n, n));
        matmul(&mut half, Accum::Replace, &m, u, one, Par::Seq);
        matmul(&mut full, Accum::Replace, u.adjoint(), &half, one, Par::Seq);
        Ok(full)
    }
}

/// The spectrum of one observable of an [`Eigh`], from [`Eigh::observable`].
#[derive(Debug, Clone)]
pub struct Observable<'a> {
    eigh: &'a Eigh,
    weights: Vec<f64>,
    /// Per direction the coefficient of `f[λ_i, λ_j]`, in the lower triangle.
    couplings: Vec<Mat<f64>>,
}

impl Observable<'_> {
    /// The intensity `⟨u_k|W|u_k⟩` of each level. As for the eigenvalues, only their sum over
    /// a cluster has a meaning.
    #[must_use]
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The spectrum `Σ_k w_k·f(λ_k)`, and its derivative along each direction, which replace
    /// the content of `derivatives`.
    ///
    /// `line` returns `f` and `f′` at an energy.
    pub fn evaluate(&self, line: impl Fn(f64) -> (f64, f64), derivatives: &mut Vec<f64>) -> f64 {
        let values = &self.eigh.values;
        let at: Vec<(f64, f64)> = values.iter().map(|&v| line(v)).collect();
        let cluster_of = &self.eigh.cluster_of;
        derivatives.clear();
        derivatives.extend(self.couplings.iter().map(|c| {
            let mut sum = 0.0;
            for j in 0..values.len() {
                sum += c[(j, j)] * at[j].1;
                for i in j + 1..values.len() {
                    let slope = if cluster_of[i] == cluster_of[j] {
                        line(0.5 * (values[i] + values[j])).1
                    } else {
                        (at[i].0 - at[j].0) / (values[i] - values[j])
                    };
                    sum += c[(i, j)] * slope;
                }
            }
            sum
        }));
        self.weights.iter().zip(&at).map(|(w, (f, _))| w * f).sum()
    }
}
