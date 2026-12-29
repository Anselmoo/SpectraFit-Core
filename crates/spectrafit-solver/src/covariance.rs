//! Parameter covariance, standard errors and the identifiability scan of a
//! result, all from one thin SVD of the column-equilibrated weighted Jacobian.
//!
//! The covariance of a least-squares fit is `C = f²·(J_wᵀJ_w)⁻¹`, with `J_w`
//! the weighted Jacobian (rows divided by σ) and `f = 1` when σ is given, or
//! `f² = RSS/(n − rank)` (the scale-from-residuals estimate) without σ. A
//! robust M-estimate without σ uses Huber's factor instead (see
//! [`NoiseScale::Robust`]). Forming
//! `J_wᵀJ_w` squares the condition number: its inverse carries about
//! `κ(J_w)²·ε` relative error and fails once `κ(J_w)` reaches about `1e8`,
//! and its entries overflow or underflow for data near the limits of double
//! precision. Here the Gram matrix is never formed (Björck, *Numerical
//! Methods for Least Squares Problems*, SIAM 1996, ch. 1–2; Golub and Van
//! Loan, *Matrix Computations*, 4th ed., §5.3):
//!
//! 1. Each column `c` of `J_w` is scaled to unit 2-norm, `J_w = A·D` with
//!    `D = diag(d_c)`. The scaling is done in two steps (by the largest
//!    absolute entry, then by the norm of the result), so no square of an
//!    entry of `J_w` is ever taken and nothing overflows or underflows,
//!    whatever the units of the parameters or the scale of the data.
//! 2. The thin SVD `A = U·S·Vᵀ` (of the triangular factor of a Householder
//!    QR of `A` when `A` is tall) gives `C = f²·D⁻¹·V·S⁻²·Vᵀ·D⁻¹`. Its
//!    relative error is about `κ(A)·ε`, not `κ(A)²·ε`, and the column
//!    equilibration makes `κ(A)` the smallest condition number over all
//!    parameter units, up to a factor `√p` (van der Sluis, Numer. Math. 14,
//!    14–23, 1969).
//! 3. The same `S` and `V` give the numerical rank: a direction with
//!    `s_i ≤ 2¹⁰·k·ε·s_max` (`k` columns decomposed, [`RANK_CUT`]) is a null
//!    direction of `A` at working precision: its singular value is within
//!    the rounding of the SVD itself. Every direction above the cut is
//!    kept, however small, and its variance enters the covariance. A
//!    finite-difference Jacobian resolves its singular values only to
//!    about `√(kε)·s_max`, and there the cut is `s_i² ≤ k·ε·s_max²`
//!    ([`is_null_direction`]).
//!
//! A standard error is taken from the factor `f·D⁻¹·V·S⁻¹` (the norm of one
//! row), not as the square root of a covariance entry, so a standard error
//! that is representable is reported even when its variance is not.
//!
//! A rank-deficient Jacobian (null directions, or columns that are exactly
//! zero) still has a covariance on its identifiable subspace (without σ the
//! residual variance is `RSS/(n − rank)`): the
//! pseudo-inverse with the null singular directions dropped,
//! `C = f²·D⁻¹·V_r·S_r⁻²·V_rᵀ·D⁻¹`. A parameter whose unit vector lies in
//! the row space of `A` is an estimable function, and that is its variance
//! (Searle, *Linear Models*, Wiley 1971, ch. 5), up to rounding. A parameter
//! with a
//! component in a null direction is not: its variance is unbounded, so its
//! standard error is withheld and its covariance row and column are `NaN`.
//! "A component" means a null-space share `‖V_null[c,:]‖₂` above the
//! accuracy to which the decomposition resolves it: [`NULL_SHARE_ANALYTIC`]
//! for an analytic Jacobian, [`NULL_SHARE_FINITE_DIFFERENCE`] for a
//! finite-difference one. An exactly zero column is always in the null
//! space. A surviving standard error is the variance of an estimable
//! parameter up to that accuracy: a real share below the cut is not
//! distinguishable from rounding, and the variance it would add is dropped.
//!
//! Near the rank cut the share test can err the other way: when a kept and a
//! null singular value lie within a few per cent of `2¹⁰·k·ε·s_max`,
//! rounding mixes them by more than the share cut, and a parameter
//! decoupled from the null space can be withheld. Its standard error has at
//! most three correct digits there.
//!
//! A kept direction can be small: two nearly collinear components (a pair
//! of peaks a hair apart, raw monomials on an offset axis) keep their
//! standard errors, as large as the data make them. A standard error above
//! [`UNDETERMINED_STDERR_RATIO`] times the parameter's magnitude names the
//! parameter as not determined; a smaller one is reported as it is.

use faer::Mat;

/// Where the Jacobian a covariance is computed from comes from, which sets
/// how accurately a null-space share is resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JacobianSource {
    /// The kernels' own derivatives, exact to rounding (`Model::jacobian_into`),
    /// with the exact chain rule through ties.
    Analytic,
    /// The solver's forward differences, when the caller forces them. Relative error about `√ε` for a curve that changes on the scale
    /// `max(|θ|, 1)`, more for a narrow peak far from 0.
    FiniteDifference,
}

/// Rank cut factor for an analytic Jacobian: a direction of the
/// column-equilibrated Jacobian `A` (`k` columns decomposed) is null when
/// its singular value satisfies
/// `s_i ≤ 2¹⁰·k·ε·s_max`, an equilibrated condition number above about
/// `1/(2¹⁰·k·ε)` (2e12 for `k = 2`, 4e11 for `k = 10`).
///
/// The cut is on `s` itself, the quantity the SVD computes. Householder QR
/// and the SVD are backward stable, so each computed singular value is
/// within `c·ε·‖A‖₂ = c·ε·s_max` of the exact one (Weyl's inequality;
/// Golub and Van Loan, *Matrix Computations*, 4th ed., §8.6.1 and §5.4.1),
/// `c` a modest multiple of the dimensions: a singular value at that level
/// cannot be told from zero, one well above it is resolved to a relative
/// accuracy of about `c·ε·s_max/s_i`. `2¹⁰·k` covers `c` with the margin of
/// [`NULL_SHARE_ANALYTIC`]; numpy's `matrix_rank` uses `max(n, k)·ε·s_max`.
/// Above the cut the covariance of the full SVD is reported, with a
/// relative error of about `κ(A)·ε`, at most `2⁻¹⁰/k` at the cut itself.
/// Whether such a parameter is weakly determined is left to the
/// [`UNDETERMINED_STDERR_RATIO`] rule. The squared cut
/// `s_i² ≤ k·ε·s_max²` of the normal equations (where `AᵀA` is formed and
/// its eigenvalues `s_i²` carry the absolute error `ε·s_max²`) would call a
/// direction null from `κ(A) ≈ 1/√(kε)` (2e7) on, where the SVD of an
/// analytic Jacobian still resolves it to eight digits; it remains the cut
/// of a finite-difference Jacobian, whose own error is at that level
/// ([`is_null_direction`]).
pub(crate) const RANK_CUT: f64 = 1024.0;

/// Null-share cut for an analytic Jacobian: a parameter counts as lying in
/// a null direction when its share `‖V_null[c,:]‖₂` (the 2-norm of its row
/// of the right singular vectors over every null direction,
/// column-equilibrated coordinates) exceeds `2¹⁰·ε = 2⁻⁴²` (about 2.3e-13).
///
/// The cut is the rounding level of `V`. Householder QR and the SVD are
/// backward stable: the computed factors are exact for `A + E` with
/// `‖E‖₂ ≤ c·ε·‖A‖₂`, `c` a modest multiple of the dimensions, and
/// `‖A‖₂ ≤ √k` for unit columns. By Wedin's theorem the computed null
/// space is rotated by at most `‖E‖₂/gap`, the gap being the smallest kept
/// singular value, so a decoupled parameter shows a share of at most about
/// `c·ε·√k·κ(A_kept)`. `2¹⁰` covers that for `c·√k·κ(A_kept)` up to about a
/// thousand. Above it the bound allows a decoupled parameter to be
/// withheld (see the module docs); in practice the computed shares are far
/// below the bound (`a_null_space_share_above_rounding_withholds_the_stderr`
/// resolves a share of 7e-13). A real coupling below the cut cannot be told
/// from rounding and is treated as none: the variance it would add is
/// dropped.
pub(crate) const NULL_SHARE_ANALYTIC: f64 = 1024.0 * f64::EPSILON;

/// Null-share cut for a finite-difference Jacobian: `√ε = 2⁻²⁶`. The
/// solver's forward differences carry a relative error of about `√ε` (the
/// step is `√ε` of the length over which the curve changes), more for a tied position far
/// from 0. That rotates `V` by as much, so a
/// parameter decoupled from an exact twin pair shows shares of 1e-13 to 2e-9 (test
/// `a_finite_difference_jacobian_keeps_a_decoupled_peak`), far above the
/// analytic cut. A real coupling below `√ε` cannot be resolved from such a
/// Jacobian.
pub(crate) const NULL_SHARE_FINITE_DIFFERENCE: f64 = 1.490_116_119_384_765_6e-8;

/// Ratio `stderr / magnitude` above which the data do not determine a
/// parameter at working precision although its standard error is finite:
/// `1/√ε = 2²⁶`. The magnitude of a parameter is the largest of `|value|`,
/// `|start|` and its `Parameter.scale` (1 when unset), so a value that ends
/// at or near zero, such as a centre at the origin, is measured against the
/// scale it was started at or its unit scale, never against zero. A parameter whose standard error exceeds
/// its magnitude by that factor has no correct digit, not even its order
/// of magnitude or its sign: a peak whose tail barely reaches the data, or
/// a signal far below the stated noise. The factor is the square root of
/// the inverse precision, the scale at which a forward difference of the
/// model stops resolving the parameter.
pub(crate) const UNDETERMINED_STDERR_RATIO: f64 = 67_108_864.0;

/// Whether a singular value `s_i` of the column-equilibrated Jacobian
/// (`k` columns, largest singular value `s_max`) from `source` is a null
/// direction: `s_i ≤ 2¹⁰·k·ε·s_max` for an analytic Jacobian
/// ([`RANK_CUT`]), `s_i² ≤ k·ε·s_max²` for a finite-difference one.
///
/// A finite-difference Jacobian is accurate to about `√ε` relative per
/// column (see [`NULL_SHARE_FINITE_DIFFERENCE`]), so its singular values
/// carry an absolute error of about `√(kε)·s_max`: below that level a
/// direction cannot be told from zero. An exact twin pair, whose two
/// columns the finite differences make differ by about 1e-9, is a null
/// direction there and not a pair with a large, finite variance made of
/// the differencing error.
fn is_null_direction(s_i: f64, s_max: f64, k: usize, source: JacobianSource) -> bool {
    match source {
        JacobianSource::Analytic => s_i <= RANK_CUT * k as f64 * f64::EPSILON * s_max,
        JacobianSource::FiniteDifference => s_i * s_i <= k as f64 * f64::EPSILON * s_max * s_max,
    }
}

/// Whether a column with this null-space share (`‖V_null[c,:]‖₂`) of a
/// Jacobian from `source` lies in the null space: a share strictly above
/// [`NULL_SHARE_ANALYTIC`] or [`NULL_SHARE_FINITE_DIFFERENCE`].
fn in_null_space(share: f64, source: JacobianSource) -> bool {
    share
        > match source {
            JacobianSource::Analytic => NULL_SHARE_ANALYTIC,
            JacobianSource::FiniteDifference => NULL_SHARE_FINITE_DIFFERENCE,
        }
}

/// How the covariance is scaled.
#[derive(Debug, Clone, Copy)]
pub(crate) enum NoiseScale<'a> {
    /// σ was given: `C = (J_wᵀJ_w)⁻¹`.
    Sigma,
    /// Every dataset without σ has a noise scale of its own, estimated from its
    /// residuals, and the rows of `J_w` are divided by it: `C = (J_wᵀJ_w)⁻¹`, without
    /// a further factor, since the scales already are the noise levels of these data.
    /// The uncertainty of the scales is left out, which matters for few spare
    /// points: with 3 to 8 the 68 % intervals cover 59 to 64 %.
    Estimated,
    /// No σ: `C = (JᵀJ)⁻¹·RSS/(n − h − r)`, from the residuals `y − ŷ` (or
    /// their negation): `n` points (rows of the Jacobian), `h` held columns
    /// (counted like the reported `dof`), `r` the numerical rank of the
    /// other columns; clamped at 1 only at the end. When `RSS` itself is not
    /// finite (it overflows) no standard error is reported.
    Residuals {
        /// The residuals of the fit, one per point.
        residuals: &'a [f64],
    },
    /// Robust M-estimate (`irls`) with estimated scales: `C = A⁻¹BA⁻¹` with `A = JᵀJ` of the rows
    /// given and `B = JᵀS²J`, `S` the diagonal matrix of `spread` (see [`crate::robust_noise`]). No standard error is
    /// reported when an entry of `spread` is not finite.
    Sources {
        /// One factor per point.
        spread: &'a [f64],
    },
    /// No σ, robust M-estimate (`irls`): the unweighted Jacobian with
    /// Huber's factor
    /// `f² = K²·s²·[Σψ(u_i)²/(n − h − r)] / [Σψ'(u_i)/n]²`,
    /// `K = 1 + (r/n)·var(ψ')/mean(ψ')²` (population variance over the `n`
    /// points), from the standardised residuals `u_i = (y_i − ŷ_i)/s` and
    /// the robust scale `s` (Huber, *Robust Statistics*, Wiley 1981, §7.6;
    /// Street, Carroll and Ruppert, Am. Stat. 42, 152–154, 1988). With every
    /// `|u_i|` in the region where `ψ(u) = u` (`ψ' = 1`, `K = 1`) this is
    /// `RSS/(n − h − r)`, the factor of [`NoiseScale::Residuals`]. No
    /// standard error is reported when the factor is not finite. The factor
    /// is also `NaN` when `mean(ψ') ≤ 0`, a defensive guard only: with the
    /// MAD scale at least half of the points have `|u| ≤ 0.6745`, where `ψ'`
    /// is at least 1 (Huber), 0.878 (bisquare) or 0.789 (Cauchy) with the
    /// default tuning constants, while `ψ'` is never below 0, −0.8 or −0.125,
    /// so `mean(ψ') ≥ 0.039`. An exact fit (the exact-fit property,
    /// Rousseeuw and Leroy 1987), whose MAD scale is at or below the floor
    /// `1e-12·(max y − min y)` or at most `1e-6` times the RMS of the
    /// residuals, is handled by the caller: it withholds the covariance
    /// instead of scaling it by a scale that has vanished.
    Robust {
        /// The robust scale `s` of the residuals, in data units.
        scale: f64,
        /// `ψ(u_i)`, one per point.
        psi: &'a [f64],
        /// `ψ'(u_i)`, one per point.
        psi_prime: &'a [f64],
    },
}

/// Huber's factor `f` of [`NoiseScale::Robust`] for numerical rank `rank`
/// and `dof = n − h − r` degrees of freedom: `NaN` when there is no point or
/// the factor is not finite, and (defensively; see [`NoiseScale::Robust`])
/// when `mean(ψ') ≤ 0`.
fn robust_factor(scale: f64, psi: &[f64], psi_prime: &[f64], rank: usize, dof: i64) -> f64 {
    let n = psi_prime.len() as f64;
    let mean = psi_prime.iter().sum::<f64>() / n;
    if mean.is_nan() || mean <= 0.0 {
        return f64::NAN;
    }
    let var = psi_prime
        .iter()
        .map(|d| (d - mean) * (d - mean))
        .sum::<f64>()
        / n;
    let k = 1.0 + rank as f64 / n * var / (mean * mean);
    let f = k * scale * (psi.iter().map(|p| p * p).sum::<f64>() / dof.max(1) as f64).sqrt() / mean;
    if f.is_finite() {
        f
    } else {
        f64::NAN
    }
}

/// What the weighted Jacobian of a result says about its covariance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum JacobianScan {
    /// The Jacobian has a non-finite entry, or its SVD failed: nothing can
    /// be said about the data.
    NotFinite,
    /// The free columns (held ones never) the data do not determine at
    /// working precision, in column order (empty when none): exactly zero
    /// columns, columns with a null-space share above
    /// the cut of [`in_null_space`], and columns whose standard error exceeds
    /// `UNDETERMINED_STDERR_RATIO` times their magnitude.
    Scanned(Vec<usize>),
}

/// Covariance, standard errors and scan from [`jacobian_covariance`].
#[derive(Debug, Clone)]
pub(crate) struct JacobianCovariance {
    /// `p×p` covariance in physical parameter units on the identifiable
    /// subspace, the rows and columns of held parameters zero (the
    /// covariance conditional on them). The rows and columns of a parameter
    /// in the null space, and an entry beyond the range of `f64`, are `NaN`
    /// (`null` on the wire). `None` when no free parameter off its bounds
    /// has a finite variance, or when the Jacobian is not finite.
    pub(crate) covariance: Option<Mat<f64>>,
    /// Standard error per column: `None` for a held column, for a column in
    /// the null space, when the Jacobian is not finite, and when the value
    /// is not finite.
    pub(crate) stderr: Vec<Option<f64>>,
    /// The identifiability scan.
    pub(crate) scan: JacobianScan,
    /// The numerical rank: the held columns plus the directions of the others that are
    /// not null ([`is_null_direction`]). A held column counts whatever it holds, since
    /// its bound determines the parameter, so the rank equals the number of columns
    /// exactly when no free parameter off its bounds has a part in a null direction or
    /// a zero column. `None` when the Jacobian is not finite.
    pub(crate) rank: Option<usize>,
}

/// `max|x|·sqrt(Σ(x/max|x|)²/div)`: the 2-norm of `x` divided by `√div`,
/// without overflow or underflow of the squares. `NaN` for a `NaN` entry,
/// infinite for an infinite one, `0` for an empty or zero `x`.
fn scaled_norm(x: impl Iterator<Item = f64> + Clone, div: f64) -> f64 {
    let m = x.clone().fold(0.0_f64, |m, v| {
        if v.is_nan() || m.is_nan() {
            f64::NAN
        } else {
            m.max(v.abs())
        }
    });
    if !m.is_finite() || m == 0.0 {
        return m;
    }
    m * (x.map(|v| (v / m) * (v / m)).sum::<f64>() / div).sqrt()
}

/// Singular values (padded with zeros to `k`) and the `k×k` right singular
/// vectors of the `rows×k` matrix `a`; `None` when the SVD fails.
fn right_svd(a: &Mat<f64>) -> Option<(Vec<f64>, Mat<f64>)> {
    let k = a.ncols();
    // A tall matrix is reduced to its `k×k` triangular factor first
    // (Householder QR, `A = Q·R`): `R` has the singular values and right
    // singular vectors of `A`, at a fraction of the cost of an SVD of `A`.
    // A wide matrix has a null space the thin SVD does not return.
    let svd = if a.nrows() >= k {
        let r = a.qr().thin_R().to_owned();
        r.thin_svd().ok()?
    } else {
        a.svd().ok()?
    };
    let s = svd.S().column_vector();
    let mut sv = vec![0.0; k];
    for (i, v) in sv.iter_mut().enumerate().take(s.nrows()) {
        *v = s[i];
    }
    let v = svd.V();
    Some((sv, Mat::from_fn(k, k, |r, c| v[(r, c)])))
}

/// The columns `rest` of the `rows`-row matrix `j`, each scaled to unit 2-norm, and
/// the norms. `scale` holds the largest absolute entry of every column of `j`,
/// positive and finite for those of `rest`: dividing by it first keeps the squares in
/// range (the norm of the max-scaled column lies between 1 and `√rows`).
fn equilibrated(
    rows: usize,
    rest: &[usize],
    scale: &[f64],
    j: &impl Fn(usize, usize) -> f64,
) -> (Mat<f64>, Vec<f64>) {
    let mut a = Mat::from_fn(rows, rest.len(), |i, b| j(i, rest[b]) / scale[rest[b]]);
    let mut norm = vec![0.0_f64; rest.len()];
    for (b, nb) in norm.iter_mut().enumerate() {
        *nb = (0..rows).map(|i| a[(i, b)] * a[(i, b)]).sum::<f64>().sqrt();
        for i in 0..rows {
            a[(i, b)] /= *nb;
        }
    }
    (a, norm)
}

/// The redundancy of each block of `points` consecutive rows of the weighted
/// Jacobian `j_w`: the number of its rows less the sum of their leverages, the diagonal
/// of `H = J_w(J_wᵀJ_w)⁺J_wᵀ`. Never negative.
///
/// It is how many of the points of a block the fit has left over after the
/// parameters took theirs, shared between the blocks by how much each of them
/// determines the parameters. Over all blocks they add up to the rows less the rank.
/// `√(RSS/redundancy)` is the noise scale of the block, the estimator of variance
/// components (Förstner 1979), and at its fixed point the restricted maximum-likelihood
/// estimate: exactly for a linear model, to first order for another.
///
/// Every column counts, those of parameters on a bound too, as in the reported
/// `dof`: with one block and full rank the redundancy is `n − p`. Directions that are
/// null in the sense of [`is_null_direction`] take no point.
///
/// `None` when an entry is not finite or the decomposition fails.
pub(crate) fn redundancies(
    j_w: &Mat<f64>,
    points: &[usize],
    source: JacobianSource,
) -> Option<Vec<f64>> {
    debug_assert_eq!(points.iter().sum::<usize>(), j_w.nrows());
    let h = leverages(j_w, source)?;
    let mut start = 0;
    let blocks = points.iter().map(|&n| {
        let taken: f64 = h[start..start + n].iter().sum();
        start += n;
        (n as f64 - taken).max(0.0)
    });
    Some(blocks.collect())
}

/// The leverage of each row of the weighted Jacobian `j_w`, the diagonal of
/// `H = J_w(J_wᵀJ_w)⁺J_wᵀ`.
///
/// They are the squared row norms of an orthonormal basis of the columns of `A·V_r·S_r⁻¹` for the
/// equilibrated Jacobian `A = U·S·Vᵀ`, and do not depend on the column scaling. Those
/// columns are orthonormal only up to a rounding error that grows with the condition
/// number of `A`; one QR step makes them so, and the leverages add up to the rank.
///
/// `None` when an entry is not finite or the decomposition fails.
pub(crate) fn leverages(j_w: &Mat<f64>, source: JacobianSource) -> Option<Vec<f64>> {
    let (rows, cols) = (j_w.nrows(), j_w.ncols());
    let j = |i: usize, c: usize| j_w[(i, c)];
    let scale: Vec<f64> = (0..cols)
        .map(|c| (0..rows).map(|i| j(i, c).abs()).fold(0.0_f64, f64::max))
        .collect();
    if (0..cols).any(|c| (0..rows).any(|i| !j(i, c).is_finite())) {
        return None;
    }
    let rest: Vec<usize> = (0..cols).filter(|&c| scale[c] > 0.0).collect();
    let (a, _) = equilibrated(rows, &rest, &scale, &j);
    let (s, v) = if rest.is_empty() {
        (Vec::new(), Mat::zeros(0, 0))
    } else {
        right_svd(&a)?
    };
    let s_max = s.iter().fold(0.0_f64, |m, &x| m.max(x));
    let kept: Vec<usize> = (0..s.len())
        .filter(|&i| !is_null_direction(s[i], s_max, rest.len(), source))
        .collect();
    let w = Mat::from_fn(rest.len(), kept.len(), |b, d| v[(b, kept[d])] / s[kept[d]]);
    let u = (&a * &w).qr().compute_thin_Q();
    let row = |i| (0..kept.len()).map(|d| u[(i, d)] * u[(i, d)]).sum();
    Some((0..rows).map(row).collect())
}

/// The rows of a matrix, and the points it stands for: as many, or more when it is the triangular factor of
/// the Jacobian of all points.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Rows {
    pub(crate) rows: usize,
    pub(crate) points: usize,
}

impl Rows {
    /// One row for each point.
    pub(crate) const fn of_points(points: usize) -> Self {
        Self {
            rows: points,
            points,
        }
    }
}

/// The factor `F` with `F·Fᵀ = W·(UᵀS²U)·Wᵀ`, for `w = W` with `W·Wᵀ = (JᵀJ)⁺`, the orthonormal columns
/// `u = U` in the same directions and `S = diag(spread)`: `F = W·Rᵀ` with the triangular factor `R` of `S·U`.
fn spread_over(w: Mat<f64>, u: &Mat<f64>, spread: &[f64]) -> Mat<f64> {
    if u.ncols() == 0 {
        return w;
    }
    let scaled = Mat::from_fn(u.nrows(), u.ncols(), |i, d| spread[i] * u[(i, d)]);
    let r = scaled.qr().thin_R().to_owned();
    &w * r.transpose()
}

/// [`jacobian_covariance_of`] of an analytic Jacobian, for the tests.
#[cfg(test)]
pub(crate) fn jacobian_covariance(
    rows: usize,
    cols: usize,
    j: impl Fn(usize, usize) -> f64,
    held: &[bool],
    magnitude: &[f64],
    noise: NoiseScale<'_>,
) -> JacobianCovariance {
    jacobian_covariance_of(
        Rows::of_points(rows),
        cols,
        j,
        held,
        magnitude,
        noise,
        JacobianSource::Analytic,
    )
}

/// Covariance, standard errors and identifiability scan of the `rows×cols`
/// weighted Jacobian `j(i, c)` (physical parameter units), the columns
/// flagged in `held` (parameters on a bound) held: they are left out of
/// the decomposition, so the covariance of the others is conditional on
/// them. `magnitude` holds, in column order, the magnitude each standard
/// error is measured against in the [`UNDETERMINED_STDERR_RATIO`] test
/// (`max(|value|, |start|, scale)`; a missing or `NaN` entry names nothing).
///
/// - A non-finite entry anywhere in `j` (held columns included), or a
///   failed SVD: no covariance, no standard error, [`JacobianScan::NotFinite`].
/// - A free column that is exactly zero, or one with a null-space share
///   above the cut of [`in_null_space`] (see the module docs): no standard error,
///   a `NaN` row and column, and the scan names it.
/// - Every other free column gets the standard error of the pseudo-inverse
///   on the identifiable subspace (`None` when not finite); one whose
///   standard error exceeds `UNDETERMINED_STDERR_RATIO·magnitude_c` is
///   named too.
/// - The covariance is reported when some free column has a finite
///   variance (or every free column is held: the zero matrix).
///
/// `source` says how accurate the Jacobian is and sets the null-share cut
/// ([`in_null_space`]).
///
/// The triangular factor of the Jacobian does as well as the Jacobian: it has the same norms, singular
/// values and right singular vectors. The points of [`Rows`] count for the degrees of freedom.
pub(crate) fn jacobian_covariance_of(
    Rows { rows, points }: Rows,
    cols: usize,
    j: impl Fn(usize, usize) -> f64,
    held: &[bool],
    magnitude: &[f64],
    noise: NoiseScale<'_>,
    source: JacobianSource,
) -> JacobianCovariance {
    let failed = || JacobianCovariance {
        covariance: None,
        stderr: vec![None; cols],
        scan: JacobianScan::NotFinite,
        rank: None,
    };
    let is_held = |c: usize| held.get(c).copied().unwrap_or(false);

    // Column scale 1: the largest absolute entry; a non-finite entry ends
    // the scan.
    let mut scale = vec![0.0_f64; cols];
    for (c, m) in scale.iter_mut().enumerate() {
        for i in 0..rows {
            let v = j(i, c);
            if !v.is_finite() {
                return failed();
            }
            *m = m.max(v.abs());
        }
    }
    let mut named = vec![false; cols];
    let mut rest: Vec<usize> = Vec::new();
    for c in (0..cols).filter(|&c| !is_held(c)) {
        if scale[c] > 0.0 {
            rest.push(c);
        } else {
            named[c] = true;
        }
    }
    let k = rest.len();
    let (a, norm) = equilibrated(rows, &rest, &scale, &j);

    let (s, v) = if k == 0 {
        (Vec::new(), Mat::zeros(0, 0))
    } else {
        match right_svd(&a) {
            Some(sv) => sv,
            None => return failed(),
        }
    };
    let s_max = s.iter().fold(0.0_f64, |m, &x| m.max(x));
    let null_dirs: Vec<usize> = (0..s.len())
        .filter(|&i| is_null_direction(s[i], s_max, k, source))
        .collect();
    // A column in the null space: its share over every null direction,
    // against the rounding level of V (see `NULL_SHARE_ANALYTIC`).
    let mut in_null = vec![false; k];
    for (b, flag) in in_null.iter_mut().enumerate() {
        let share = null_dirs
            .iter()
            .map(|&i| v[(b, i)] * v[(b, i)])
            .sum::<f64>()
            .sqrt();
        if in_null_space(share, source) {
            *flag = true;
            named[rest[b]] = true;
        }
    }
    let scanned = |named: &[bool]| JacobianScan::Scanned((0..cols).filter(|&c| named[c]).collect());

    let held_n = (0..cols).filter(|&c| is_held(c)).count();
    let rank = rest.len() - null_dirs.len();
    let dof = points as i64 - held_n as i64 - rank as i64;
    // The factor W = f·D⁻¹·V_r·S_r⁻¹ over the kept directions, row b for
    // column rest[b]: C = W·Wᵀ. Divided in the order that keeps every
    // intermediate in range.
    let f = match noise {
        NoiseScale::Sigma | NoiseScale::Estimated => 1.0,
        NoiseScale::Sources { spread } if spread.iter().all(|c| c.is_finite()) => 1.0,
        NoiseScale::Sources { .. } => f64::NAN,
        // The scale of the residuals, computed without under- or overflow,
        // unless their sum of squares (the result's χ²) is itself not finite:
        // then the result states no finite scale, and none is used.
        // Without σ the residual variance is RSS/(n − rank): the zero
        // columns and null directions do not use up a degree of freedom.
        // Held columns count, as in the reported dof. Clamped at 1 only
        // here, at the end.
        NoiseScale::Residuals { residuals } => {
            if residuals.iter().map(|r| r * r).sum::<f64>().is_finite() {
                scaled_norm(residuals.iter().copied(), dof.max(1) as f64)
            } else {
                f64::NAN
            }
        }
        NoiseScale::Robust {
            scale,
            psi,
            psi_prime,
        } => robust_factor(scale, psi, psi_prime, rank, dof),
    };
    if !f.is_finite() {
        // The residuals are not finite, or their scale is not: no standard
        // error, and the columns are not blamed for it beyond the null
        // space.
        return JacobianCovariance {
            covariance: None,
            stderr: vec![None; cols],
            scan: scanned(&named),
            rank: Some(held_n + rank),
        };
    }
    let kept: Vec<usize> = (0..s.len()).filter(|i| !null_dirs.contains(i)).collect();
    // An entry beyond the range of f64 is infinite: that standard error is
    // not representable (and the column is named below).
    let w = Mat::from_fn(k, kept.len(), |b, t| {
        let i = kept[t];
        v[(b, i)] / s[i] / norm[b] / scale[rest[b]] * f
    });
    let w = match noise {
        NoiseScale::Sources { spread } => {
            let axes = Mat::from_fn(k, kept.len(), |b, t| v[(b, kept[t])] / s[kept[t]]);
            spread_over(w, &(&a * &axes), spread)
        }
        _ => w,
    };

    let live: Vec<(usize, usize)> = rest
        .iter()
        .enumerate()
        .filter(|&(b, _)| !in_null[b])
        .map(|(b, &c)| (b, c))
        .collect();
    // Zero for held columns, NaN for a free column in the null space (its
    // whole row and column), the pseudo-inverse for the live block.
    let mut cov = Mat::<f64>::zeros(cols, cols);
    for c in (0..cols).filter(|&c| !is_held(c) && !live.iter().any(|&(_, x)| x == c)) {
        for e in 0..cols {
            cov[(c, e)] = f64::NAN;
            cov[(e, c)] = f64::NAN;
        }
    }
    for (n1, &(b1, c1)) in live.iter().enumerate() {
        for &(b2, c2) in live.iter().take(n1 + 1) {
            let e: f64 = (0..kept.len()).map(|t| w[(b1, t)] * w[(b2, t)]).sum();
            let e = if e.is_finite() { e } else { f64::NAN };
            cov[(c1, c2)] = e;
            cov[(c2, c1)] = e;
        }
    }
    let mut stderr = vec![None; cols];
    for &(b, c) in &live {
        let d = cov[(c, c)];
        // The square root of the variance when it is a normal number (so
        // `stderr² = C_cc` to rounding), the row norm of W otherwise.
        let se = if d.is_finite() && d >= f64::MIN_POSITIVE {
            d.sqrt()
        } else {
            scaled_norm((0..kept.len()).map(|t| w[(b, t)]), 1.0)
        };
        let m = magnitude.get(c).copied().unwrap_or(f64::NAN);
        if se > UNDETERMINED_STDERR_RATIO * m.abs() {
            named[c] = true;
        }
        stderr[c] = se.is_finite().then_some(se);
    }
    let any_free = (0..cols).any(|c| !is_held(c));
    let reported = !any_free || stderr.iter().any(Option::is_some);
    JacobianCovariance {
        covariance: reported.then_some(cov),
        stderr,
        scan: scanned(&named),
        rank: Some(held_n + rank),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        jacobian_covariance, redundancies, JacobianCovariance, JacobianScan, JacobianSource, Mat,
        NoiseScale, UNDETERMINED_STDERR_RATIO,
    };

    const U: [f64; 5] = [1.0, 2.0, 0.5, -1.0, 0.25];
    const V: [f64; 5] = [0.3, -0.7, 1.1, 0.4, 2.0];
    const W: [f64; 5] = [-1.2, 0.1, 0.9, 1.5, -0.4];

    /// The estimate for the Jacobian with the given columns, σ given, every
    /// parameter value 1.
    fn est(cols: &[&[f64]], held: &[bool]) -> JacobianCovariance {
        let theta = vec![1.0; cols.len()];
        jacobian_covariance(
            cols[0].len(),
            cols.len(),
            |i, c| cols[c][i],
            held,
            &theta,
            NoiseScale::Sigma,
        )
    }

    fn scan(cols: &[&[f64]], held: &[bool]) -> JacobianScan {
        est(cols, held).scan
    }

    /// `J = U·diag(1, 1/κ)·Vᵀ` with orthonormal `U` and `V` of entries ±1/2 and ±1/√2, and
    /// its covariance `V·diag(1, κ²)·Vᵀ`, for 17 values of `κ` from 4e3 to nine tenths of
    /// the value from which on the smaller direction counts as null.
    #[test]
    fn kappa_closed_form() {
        let limit = 1.0 / (1024.0 * 2.0 * f64::EPSILON);
        let (first, last) = (4e3_f64, 0.9 * limit);
        for step in 0..17 {
            let kappa = first * (last / first).powf(f64::from(step) / 16.0);
            let root = 0.5_f64.sqrt();
            let entry = |i: usize, c: usize| {
                let u = if i < 2 { 0.5 } else { -0.5 };
                let v = if c == 0 { root } else { -root };
                0.5 * root + u / kappa * v
            };
            let columns = [0, 1].map(|c| [0, 1, 2, 3].map(|i| entry(i, c)));
            let e = est(&[&columns[0], &columns[1]], &[]);
            let c = e.covariance.expect("full rank");
            let (own, cross) = (0.5 + 0.5 * kappa * kappa, 0.5 - 0.5 * kappa * kappa);
            for (i, j, want) in [(0, 0, own), (1, 1, own), (0, 1, cross), (1, 0, cross)] {
                let error = (c[(i, j)] / want - 1.0).abs();
                assert!(
                    error <= 10.0 * kappa * f64::EPSILON,
                    "kappa {kappa:.1e}: {error:.1e}"
                );
            }
        }
    }

    /// The rank counts the directions the data determine and the held columns. The two
    /// unit columns `(1, 0)` and `(1, d)/|(1, d)|` have singular values in the ratio
    /// `tan(θ/2) = d/2` for small `d`; the cut is at `2¹⁰·2·ε`.
    #[test]
    fn covariance_rank_deficient_reports_numerical_rank() {
        assert_eq!(est(&[&U, &V, &W], &[]).rank, Some(3));
        assert_eq!(est(&[&U, &V, &U], &[]).rank, Some(2));
        assert_eq!(est(&[&U, &V, &[0.0; 5]], &[]).rank, Some(2));
        assert_eq!(est(&[&U, &U, &U], &[]).rank, Some(1));
        // One of the twins on its bound: the other is determined.
        assert_eq!(est(&[&U, &V, &U], &[true, false, false]).rank, Some(3));
        assert_eq!(est(&[&U, &[0.0; 5]], &[true, true]).rank, Some(2));
        assert_eq!(est(&[&U, &[f64::NAN; 5]], &[]).rank, None);

        let cut = 1024.0 * 2.0 * f64::EPSILON;
        for (times, rank) in [(0.9, 1), (1.1, 2)] {
            let near = [1.0, 2.0 * times * cut];
            assert_eq!(est(&[&[1.0, 0.0], &near], &[]).rank, Some(rank), "{times}");
        }
    }

    /// Redundancies of a two-block Jacobian against `1 − jᵀ(JᵀJ)⁻¹j` in closed form,
    /// alike in any column units; together they are `n − rank`.
    #[test]
    fn redundancies_are_the_points_less_their_leverages() {
        let inverse = inverse_gram_2(&U, &V);
        let spare = |i: usize| {
            let (u, v) = (U[i], V[i]);
            1.0 - (u * u * inverse[0][0] + 2.0 * u * v * inverse[0][1] + v * v * inverse[1][1])
        };
        let want = [spare(0) + spare(1), spare(2) + spare(3) + spare(4)];
        for unit in [1.0, 1e-150, 1e150] {
            let j = Mat::from_fn(5, 2, |i, c| if c == 0 { U[i] } else { V[i] * unit });
            let got = redundancies(&j, &[2, 3], JacobianSource::Analytic).expect("finite");
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-14, "{unit:e}: {got:?} {want:?}");
            }
            assert!((got[0] + got[1] - 3.0).abs() < 1e-14);
        }
    }

    /// A line over a narrow range far from zero: nearly dependent columns take two
    /// points all the same.
    #[test]
    fn redundancies_of_nearly_dependent_columns_are_whole() {
        for step in [2.0_f64.powi(-17), 2.0_f64.powi(-24)] {
            let j = Mat::from_fn(
                4,
                2,
                |i, c| if c == 0 { 1.0 + i as f64 * step } else { 1.0 },
            );
            let got = redundancies(&j, &[4], JacobianSource::Analytic).expect("finite");
            assert!((got[0] - 2.0).abs() < 1e-14, "{step:e}: {got:?}");
        }
    }

    /// Columns that take no point: one that is zero, and the second of two alike. A block that
    /// is fitted exactly has none left, and one without a row neither.
    #[test]
    fn redundancies_count_the_rank() {
        let of = |cols: &[&[f64]], points: &[usize]| {
            let j = Mat::from_fn(cols[0].len(), cols.len(), |i, c| cols[c][i]);
            redundancies(&j, points, JacobianSource::Analytic)
        };
        let sum = |r: Option<Vec<f64>>| r.expect("finite").iter().sum::<f64>();
        assert!((sum(of(&[&U, &[0.0; 5]], &[2, 3])) - 4.0).abs() < 1e-14);
        assert!((sum(of(&[&U, &U], &[2, 3])) - 4.0).abs() < 1e-14);
        assert_eq!(of(&[&[0.0; 5]], &[2, 3]), Some(vec![2.0, 3.0]));
        let own = of(&[&[2.0, 0.0, 0.0], &[0.0, 1.0, 1.0]], &[1, 0, 2]).expect("finite");
        assert!(
            own[0] < 1e-14 && own[1] == 0.0 && (own[2] - 1.0).abs() < 1e-14,
            "{own:?}"
        );
        assert!(
            sum(of(&[&[1.0], &[2.0]], &[1])) < 1e-14,
            "fewer rows than columns"
        );
        assert_eq!(of(&[&[1.0, f64::NAN]], &[2]), None);
        assert_eq!(of(&[&[f64::INFINITY, 1.0]], &[2]), None);
        let none = Mat::<f64>::zeros(3, 0);
        assert_eq!(
            redundancies(&none, &[3], JacobianSource::Analytic),
            Some(vec![3.0])
        );
    }

    /// An estimated scale is in the rows already, like a given σ: no further factor.
    #[test]
    fn estimated_scales_add_no_factor_to_the_covariance() {
        let of = |noise| jacobian_covariance(5, 1, |i, _| U[i], &[false], &[1.0], noise).stderr[0];
        assert_eq!(of(NoiseScale::Estimated), of(NoiseScale::Sigma));
        assert!(of(NoiseScale::Estimated).is_some());
    }

    /// `(JᵀJ)⁻¹` of a 2-column `J` in closed form, from exact sums.
    fn inverse_gram_2(a: &[f64], b: &[f64]) -> [[f64; 2]; 2] {
        let dot = |x: &[f64], y: &[f64]| -> f64 { x.iter().zip(y).map(|(u, v)| u * v).sum() };
        let (aa, ab, bb) = (dot(a, a), dot(a, b), dot(b, b));
        let det = aa * bb - ab * ab;
        [[bb / det, -ab / det], [-ab / det, aa / det]]
    }

    #[test]
    fn closed_form_covariance_to_kappa_times_epsilon() {
        // J = [[1, 1], [1, 1 + d], [0, 0]] with d = 2^-k, exact in f64:
        // C = d^-2·[[(1+d)² + 1, -(2+d)], [-(2+d), 2]], κ(J) ≈ 4/d. The
        // Gram route loses all digits from k ≈ 26 on; the SVD keeps
        // κ(J)·ε. The equilibrated pair has s_min/s_max ≈ d/4, so it is a
        // null direction once d/4 falls below 2¹⁰·2·ε (k ≈ 39.3); k = 36
        // and 42 lie a factor 8 on either side.
        for k in [10_i32, 16, 20, 23, 24, 26, 30, 33, 36] {
            let d = 2f64.powi(-k);
            let a = [1.0, 1.0, 0.0];
            let b = [1.0, 1.0 + d, 0.0];
            let e = jacobian_covariance(3, 2, |i, c| [&a, &b][c][i], &[false; 2], &[], {
                NoiseScale::Sigma
            });
            assert_eq!(e.scan, JacobianScan::Scanned(vec![]), "k={k}");
            let cov = e.covariance.expect("full rank");
            let exact = [
                [
                    ((1.0 + d) * (1.0 + d) + 1.0) / (d * d),
                    -(2.0 + d) / (d * d),
                ],
                [-(2.0 + d) / (d * d), 2.0 / (d * d)],
            ];
            let kappa = 4.0 / d;
            for r in 0..2 {
                for c in 0..2 {
                    let rel = (cov[(r, c)] - exact[r][c]).abs() / exact[r][c].abs();
                    assert!(
                        rel <= 4.0 * kappa * f64::EPSILON,
                        "k={k} ({r},{c}): {rel:e}"
                    );
                }
                let se = e.stderr[r].expect("stderr");
                assert!((se * se - exact[r][r]).abs() <= 4.0 * kappa * f64::EPSILON * exact[r][r]);
            }
        }
        for k in [42_i32, 46, 52] {
            let d = 2f64.powi(-k);
            let e = est(&[&[1.0, 1.0, 0.0], &[1.0, 1.0 + d, 0.0]], &[false; 2]);
            assert_eq!(e.scan, JacobianScan::Scanned(vec![0, 1]), "k={k}");
            assert!(e.covariance.is_none() && e.stderr.iter().all(Option::is_none));
        }
    }

    #[test]
    fn matches_the_normal_equations_when_well_conditioned() {
        let e = est(&[&U, &V], &[false; 2]);
        let want = inverse_gram_2(&U, &V);
        let cov = e.covariance.expect("cov");
        for r in 0..2 {
            for c in 0..2 {
                assert!((cov[(r, c)] - want[r][c]).abs() <= 1e-14 * want[r][r].abs());
            }
            assert_eq!(e.stderr[r], Some(cov[(r, r)].sqrt()));
        }
    }

    /// Without σ a rank-deficient fit divides the residual sum of squares by
    /// n − rank: a zero column (and a null direction) gives the degree of
    /// freedom back, so the other standard errors equal those of the fit
    /// without that parameter.
    #[test]
    fn residual_scale_of_a_rank_deficient_fit_uses_n_minus_rank() {
        let zero = [0.0; 5];
        let r = [0.1, -0.2, 0.05, 0.3, -0.1];
        let rss: f64 = r.iter().map(|v| v * v).sum();
        let noise = NoiseScale::Residuals { residuals: &r };
        let cols = [&U[..], &zero[..], &V[..]];
        // dof = n − p = 5 − 3 = 2 as the result reports it; rank 2, so 3.
        let e = jacobian_covariance(5, 3, |i, c| cols[c][i], &[false; 3], &[1.0; 3], noise);
        let want = inverse_gram_2(&U, &V);
        let se = e.stderr[0].expect("U keeps its stderr");
        assert!((se * se - want[0][0] * rss / 3.0).abs() <= 1e-14 * se * se);
        // The fit without the zero column (dof 3) gives the same bits.
        let two = [&U[..], &V[..]];
        let e2 = jacobian_covariance(5, 2, |i, c| two[c][i], &[false; 2], &[1.0; 2], noise);
        assert_eq!(e.stderr[2], e2.stderr[1]);
        // A null direction counts the same way: U, V, 1e8·U has rank 2.
        let scaled = U.map(|u| 1e8 * u);
        let cols = [&U[..], &V[..], &scaled[..]];
        let e = jacobian_covariance(5, 3, |i, c| cols[c][i], &[false; 3], &[1.0; 3], noise);
        let se = e.stderr[1].expect("V keeps its stderr");
        let want = inverse_gram_2(&U, &V)[1][1] * rss / 3.0;
        assert!(
            (se * se - want).abs() <= 1e-12 * want,
            "{} vs {want}",
            se * se
        );
    }

    /// At n = p, where the reported dof is clamped to 1, the divisor is
    /// still the true n − rank (here 3 − 2 = 1), not the clamped dof plus
    /// the deficiency: the result equals the fit without the zero column.
    #[test]
    fn residual_scale_at_n_equal_p_uses_the_true_n_minus_rank() {
        let a = [1.0, 2.0, 0.5];
        let b = [0.3, -0.7, 1.1];
        let zero = [0.0; 3];
        let r = [0.1, -0.2, 0.05];
        let rss: f64 = r.iter().map(|v| v * v).sum();
        let noise = NoiseScale::Residuals { residuals: &r };
        let cols = [&a[..], &zero[..], &b[..]];
        let e = jacobian_covariance(3, 3, |i, c| cols[c][i], &[false; 3], &[1.0; 3], noise);
        let two = [&a[..], &b[..]];
        let e2 = jacobian_covariance(3, 2, |i, c| two[c][i], &[false; 2], &[1.0; 2], noise);
        assert_eq!(e.stderr[0], e2.stderr[0]);
        assert_eq!(e.stderr[2], e2.stderr[1]);
        let want = inverse_gram_2(&a, &b)[0][0] * rss / 1.0;
        let se = e.stderr[0].expect("a keeps its stderr");
        assert!(
            (se * se - want).abs() <= 1e-13 * want,
            "{} vs {want}",
            se * se
        );
        // More columns than points: n − rank is clamped at 1 only at the end.
        let wide = [&a[..], &b[..], &[0.7, 0.1, -0.4][..], &[0.2, 0.2, 0.9][..]];
        let e = jacobian_covariance(3, 4, |i, c| wide[c][i], &[false; 4], &[1.0; 4], noise);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![0, 1, 2, 3]));
    }

    /// ψ(u) = u, ψ' = 1 (every residual in the Huber corner): K = 1 and
    /// f² = s²·Σu²/dof = RSS/dof, the factor of `Residuals`.
    #[test]
    fn robust_scale_with_psi_the_identity_is_the_residual_scale() {
        let r = [0.3, -1.1, 0.7, 0.2, -0.4];
        let s = 0.5;
        let psi: Vec<f64> = r.iter().map(|x| x / s).collect();
        let ones = [1.0; 5];
        let robust = jacobian_covariance(
            5,
            2,
            |i, c| [&U, &V][c][i],
            &[false; 2],
            &[],
            NoiseScale::Robust {
                scale: s,
                psi: &psi,
                psi_prime: &ones,
            },
        );
        let plain = jacobian_covariance(
            5,
            2,
            |i, c| [&U, &V][c][i],
            &[false; 2],
            &[],
            NoiseScale::Residuals { residuals: &r },
        );
        for c in 0..2 {
            let (a, b) = (robust.stderr[c].unwrap(), plain.stderr[c].unwrap());
            assert!((a - b).abs() <= 1e-15 * b, "{c}: {a} vs {b}");
        }
    }

    /// n = 4, rank 2, dof 2: mean ψ' = 0.5, var ψ' = 0.25,
    /// K = 1 + (2/4)·0.25/0.25 = 1.5, Σψ² = 4,
    /// f = 1.5·2·√(4/2)/0.5 = 6√2.
    #[test]
    fn robust_factor_is_hubers() {
        let f = super::robust_factor(2.0, &[1.0, -1.0, 1.0, -1.0], &[1.0, 0.0, 1.0, 0.0], 2, 2);
        assert!((f - 6.0 * 2f64.sqrt()).abs() <= 1e-14, "{f}");
        // dof clamped at 1.
        let g = super::robust_factor(1.0, &[1.0, 1.0], &[1.0, 1.0], 0, -3);
        assert!((g - 2f64.sqrt()).abs() <= 1e-15, "{g}");
    }

    #[test]
    fn robust_factor_without_a_positive_mean_slope_is_nan() {
        assert!(super::robust_factor(1.0, &[1.0, 1.0], &[0.5, -0.5], 1, 1).is_nan());
        assert!(super::robust_factor(1.0, &[1.0, 1.0], &[-0.5, -0.5], 1, 1).is_nan());
        assert!(super::robust_factor(1.0, &[], &[], 1, 1).is_nan());
        assert!(super::robust_factor(f64::INFINITY, &[1.0], &[1.0], 0, 1).is_nan());
        assert!(super::robust_factor(1.0, &[f64::NAN], &[1.0], 0, 1).is_nan());
    }

    #[test]
    fn robust_scale_without_a_factor_reports_no_stderr() {
        let e = jacobian_covariance(
            5,
            2,
            |i, c| [&U, &V][c][i],
            &[false; 2],
            &[],
            NoiseScale::Robust {
                scale: 1.0,
                psi: &[0.1; 5],
                psi_prime: &[-0.2; 5],
            },
        );
        assert!(e.covariance.is_none() && e.stderr.iter().all(Option::is_none));
        assert_eq!(e.scan, JacobianScan::Scanned(vec![]));
    }

    #[test]
    fn residual_scale_is_rss_over_dof_without_overflow() {
        // Parameter magnitudes scale with the residuals over the Jacobian,
        // as the standard errors do.
        let run = |r: &[f64], scale: f64| {
            let cols = [U.map(|u| u * scale), V.map(|v| v * scale)];
            let m = (1.0 / scale.sqrt()).min(f64::MAX);
            jacobian_covariance(5, 2, |i, c| cols[c][i], &[false; 2], &[m, m], {
                NoiseScale::Residuals { residuals: r }
            })
        };
        let r = [0.1, -0.2, 0.05, 0.3, -0.1];
        let rss: f64 = r.iter().map(|v| v * v).sum();
        let base = run(&r, 1.0);
        let want = inverse_gram_2(&U, &V);
        let cov = base.covariance.as_ref().expect("cov");
        assert!((cov[(0, 0)] - want[0][0] * rss / 3.0).abs() <= 1e-14 * cov[(0, 0)]);
        // A held column uses up a degree of freedom, as in the reported dof:
        // RSS/(5 − 1 − 2).
        let three = [U, V, U];
        let e = jacobian_covariance(
            5,
            3,
            |i, c| three[c][i],
            &[false, false, true],
            &[1.0; 3],
            NoiseScale::Residuals { residuals: &r },
        );
        let se = e.stderr[0].expect("stderr");
        let want_held = want[0][0] * rss / 2.0;
        assert!(
            (se * se - want_held).abs() <= 1e-14 * want_held,
            "{} vs {want_held}",
            se * se
        );
        // Jacobian scaled by 1e±200 (its Gram matrix over- or underflows),
        // residuals by 1e±100: the standard errors scale exactly by 1e∓100.
        for s in [1e200_f64, 1e-200] {
            let rs: Vec<f64> = r.iter().map(|v| v * s.sqrt()).collect();
            let e = run(&rs, s);
            for c in 0..2 {
                let got = e.stderr[c].expect("finite stderr") * s.sqrt();
                let want = base.stderr[c].expect("stderr");
                assert!(
                    (got - want).abs() <= 1e-14 * want,
                    "s={s:e}: {got} vs {want}"
                );
            }
            assert_eq!(e.scan, JacobianScan::Scanned(vec![]));
        }
        // Residuals whose sum of squares overflows: no scale, no standard
        // error, nothing named.
        let rs: Vec<f64> = r.iter().map(|v| v * 1e160).collect();
        let e = run(&rs, 1e160);
        assert_eq!(e.stderr, vec![None, None]);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![]));
        // A perfect fit: zero standard errors, nothing named.
        let e = run(&[0.0; 5], 1.0);
        assert_eq!(e.stderr, vec![Some(0.0), Some(0.0)]);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![]));
        // A non-finite residual: no standard error, nothing named.
        let e = run(&[f64::INFINITY, 0.0, 0.0, 0.0, 0.0], 1.0);
        assert_eq!(e.stderr, vec![None, None]);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![]));
    }

    #[test]
    fn zero_columns_are_named_and_the_others_keep_their_covariance() {
        let zero = [0.0; 5];
        let e = est(&[&U, &zero, &V, &zero], &[false; 4]);
        // Only the zero columns are named and lose their standard error;
        // the others get exactly the covariance of the two-column problem.
        assert_eq!(e.scan, JacobianScan::Scanned(vec![1, 3]));
        assert_eq!((e.stderr[1], e.stderr[3]), (None, None));
        let want = inverse_gram_2(&U, &V);
        let cov = e
            .covariance
            .expect("covariance on the identifiable subspace");
        for (r, &a) in [0_usize, 2].iter().enumerate() {
            for (c, &b) in [0_usize, 2].iter().enumerate() {
                assert!((cov[(a, b)] - want[r][c]).abs() <= 1e-14 * want[r][r].abs());
            }
            let se = e.stderr[a].expect("stderr");
            assert!((se * se - want[r][r]).abs() <= 1e-14 * want[r][r]);
        }
        for z in [1, 3] {
            assert!((0..4).all(|c| cov[(z, c)].is_nan() && cov[(c, z)].is_nan()));
        }
        // A held column is never named.
        let e = est(&[&U, &zero, &V, &zero], &[true, false, false, false]);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![1, 3]));
        assert!(e.stderr[0].is_none() && e.stderr[2].is_some());
        // Every free column zero: no covariance at all.
        let e = est(&[&zero, &zero], &[false; 2]);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![0, 1]));
        assert!(e.covariance.is_none() && e.stderr.iter().all(Option::is_none));
        // A held zero column is not named and withholds nothing.
        let e = est(&[&U, &zero, &V], &[false, true, false]);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![]));
        assert_eq!(e.stderr[1], None);
        assert!(e.stderr[0].is_some() && e.stderr[2].is_some());
        let cov = e.covariance.expect("conditional covariance");
        assert!((0..3).all(|c| cov[(1, c)] == 0.0 && cov[(c, 1)] == 0.0));
    }

    #[test]
    fn null_direction_names_the_collinear_columns_whatever_their_units() {
        // Column 2 is 1e8 · column 0: a null direction (1, 0, -1)/√2.
        let scaled = U.map(|u| 1e8 * u);
        let e = est(&[&U, &V, &scaled], &[false; 3]);
        // The pair in the null direction is named and withheld; V has no
        // component in it, so it keeps the variance of the estimable
        // function θ_V: 1/‖V − proj_U V‖² (the Schur complement).
        assert_eq!(e.scan, JacobianScan::Scanned(vec![0, 2]));
        assert!(e.stderr[0].is_none() && e.stderr[2].is_none());
        let want = inverse_gram_2(&U, &V)[1][1];
        let se = e.stderr[1].expect("V keeps its stderr");
        assert!(
            (se * se - want).abs() <= 1e-12 * want,
            "{} vs {want}",
            se * se
        );
        let cov = e
            .covariance
            .expect("covariance on the identifiable subspace");
        assert!(cov[(0, 1)].is_nan() && cov[(2, 2)].is_nan() && cov[(1, 1)].is_finite());
        // Held, the duplicate leaves a full-rank rest.
        let e = est(&[&U, &V, &scaled], &[false, false, true]);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![]));
        assert!(e.stderr[0].is_some() && e.stderr[1].is_some() && e.stderr[2].is_none());
        // Nearly collinear but identified.
        let near: Vec<f64> = U.iter().zip(&W).map(|(u, w)| u + 1e-3 * w).collect();
        assert_eq!(
            scan(&[&U, &V, &near], &[false; 3]),
            JacobianScan::Scanned(vec![])
        );
        // Collinear to 1e-9 (equilibrated condition number about 3e9, far
        // below the rank cut): the full covariance, within κ·ε of the
        // closed form; at unit magnitude the pair's stderrs (about 1e9)
        // exceed the 2²⁶ size rule and are named, V's is not.
        let near: Vec<f64> = U.iter().zip(&W).map(|(u, w)| u + 1e-9 * w).collect();
        let e = est(&[&U, &V, &near], &[false; 3]);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![0, 2]));
        // D = near − U exactly (Sterbenz), so [U, V, near] = [U, V, D]·T⁻¹
        // with θ = (c_U − c_D, c_V, c_D) for the coefficients c on
        // [U, V, D]: Var θ = T·(BᵀB)⁻¹·Tᵀ, B = [U, V, D] well conditioned.
        let d: Vec<f64> = near.iter().zip(&U).map(|(n, u)| n - u).collect();
        let basis = [&U[..], &V[..], &d[..]];
        let g =
            |a: usize, b: usize| -> f64 { basis[a].iter().zip(basis[b]).map(|(x, y)| x * y).sum() };
        let m: Vec<Vec<f64>> = (0..3).map(|r| (0..3).map(|c| g(r, c)).collect()).collect();
        let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
        let inv = |r: usize, c: usize| -> f64 {
            let (r1, r2) = ((c + 1) % 3, (c + 2) % 3);
            let (c1, c2) = ((r + 1) % 3, (r + 2) % 3);
            (m[r1][c1] * m[r2][c2] - m[r1][c2] * m[r2][c1]) / det
        };
        let t = [[1.0, 0.0, -1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let cov = e.covariance.expect("full covariance");
        for p in 0..3 {
            for q in 0..3 {
                let want: f64 = (0..3)
                    .flat_map(|a| (0..3).map(move |b| (a, b)))
                    .map(|(a, b)| t[p][a] * inv(a, b) * t[q][b])
                    .sum();
                assert!(
                    (cov[(p, q)] / want - 1.0).abs() <= 1e-5,
                    "({p},{q}): {:e} vs {want:e}",
                    cov[(p, q)]
                );
            }
        }
        assert!(e.stderr[0].expect("U") > 1e8 && e.stderr[1].expect("V") < 10.0);
    }

    #[test]
    fn a_null_space_share_above_rounding_withholds_the_stderr() {
        use super::{
            in_null_space, jacobian_covariance_of, JacobianSource, Rows, NULL_SHARE_ANALYTIC,
            NULL_SHARE_FINITE_DIFFERENCE,
        };
        // Columns A, B, B + ηA with A ⟂ B: the exact null vector is
        // (η, 1, −1), so A's share in it is about η/√2 (equilibrated).
        let a = [1.0, 0.0, 0.0, 1.0, 0.0];
        let b = [0.0, 1.0, 1.0, 0.0, 0.5];
        let run = |eta: f64, source: JacobianSource| {
            let c: Vec<f64> = a.iter().zip(&b).map(|(x, y)| y + eta * x).collect();
            let cols = [&a[..], &b[..], &c[..]];
            jacobian_covariance_of(
                Rows::of_points(5),
                3,
                |i, k| cols[k][i],
                &[false; 3],
                &[1.0; 3],
                NoiseScale::Sigma,
                source,
            )
        };
        assert_eq!(NULL_SHARE_ANALYTIC, 2f64.powi(-42));
        assert_eq!(NULL_SHARE_FINITE_DIFFERENCE, f64::EPSILON.sqrt());
        // The boundaries themselves are rounding, not a share.
        for (cut, source) in [
            (NULL_SHARE_ANALYTIC, JacobianSource::Analytic),
            (
                NULL_SHARE_FINITE_DIFFERENCE,
                JacobianSource::FiniteDifference,
            ),
        ] {
            assert!(!in_null_space(cut, source));
            assert!(in_null_space(cut * (1.0 + f64::EPSILON), source));
            assert!(!in_null_space(0.0, source));
        }
        // Analytic (cut 2.3e-13): η = 1e-6 … 1e-12 (shares 7e-7 … 7e-13)
        // are couplings, A is withheld; at η = 1e-15 and 0 it keeps exactly
        // 1/‖A‖.
        for eta in [1e-6, 1e-9, 1e-12] {
            let e = run(eta, JacobianSource::Analytic);
            assert_eq!(e.scan, JacobianScan::Scanned(vec![0, 1, 2]), "{eta:e}");
            assert!(e.stderr.iter().all(Option::is_none) && e.covariance.is_none());
        }
        for eta in [1e-15, 0.0] {
            let e = run(eta, JacobianSource::Analytic);
            assert_eq!(e.scan, JacobianScan::Scanned(vec![1, 2]), "{eta:e}");
            let se = e.stderr[0].expect("A keeps its stderr");
            assert!((se - 0.5_f64.sqrt()).abs() <= 1e-14, "{se}");
        }
        // Finite difference (cut 1.5e-8): a share of 7e-11 is within the
        // Jacobian's own error, A keeps its stderr; 7e-7 is withheld.
        let e = run(1e-10, JacobianSource::FiniteDifference);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![1, 2]));
        let e = run(1e-6, JacobianSource::FiniteDifference);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![0, 1, 2]));
    }

    #[test]
    fn rank_cut_is_on_the_singular_values_themselves() {
        use super::RANK_CUT;
        assert_eq!(RANK_CUT, 1024.0);
        // Columns (1, 0) and (1, φ): unit after equilibration to rounding,
        // s_min/s_max = tan(φ/2) ≈ φ/2 against the cut 2¹⁰·2·ε.
        let pair = |phi: f64, magnitude: &[f64]| {
            let (a, b) = ([1.0, 0.0], [1.0, phi]);
            jacobian_covariance(2, 2, |i, c| [&a, &b][c][i], &[false; 2], magnitude, {
                NoiseScale::Sigma
            })
        };
        // φ/2 = 2¹⁰·ε: half the cut, a null direction.
        let e = pair(2048.0 * f64::EPSILON, &[]);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![0, 1]));
        assert!(e.covariance.is_none());
        // φ/2 = 2¹²·ε: twice the cut, kept, with C = J⁻¹J⁻ᵀ =
        // [[1 + φ⁻², −φ⁻²], [−φ⁻², φ⁻²]] to κ·ε (κ ≈ 2/φ ≈ 1e12).
        for phi in [8192.0 * f64::EPSILON, 1e-9, (2.0 * f64::EPSILON).sqrt()] {
            let e = pair(phi, &[]);
            assert_eq!(e.scan, JacobianScan::Scanned(vec![]), "{phi:e}");
            let tol = 8.0 / phi * f64::EPSILON;
            let se_b = e.stderr[1].expect("kept");
            let se_a = e.stderr[0].expect("kept");
            assert!((se_b * phi - 1.0).abs() <= tol, "{phi:e}: {se_b:e}");
            let want_a = (1.0 + 1.0 / (phi * phi)).sqrt();
            assert!((se_a / want_a - 1.0).abs() <= tol, "{phi:e}: {se_a:e}");
            let cov = e.covariance.expect("full covariance");
            assert!((cov[(0, 1)] * phi * phi + 1.0).abs() <= tol, "{phi:e}");
        }
        // The squared rule of the normal equations, s² ≤ 2ε·s_max², called
        // φ²/4 = ε/2 null; the SVD resolves it to eight digits. At unit
        // magnitude its stderr 1/φ ≈ 4.7e7 is below the 2²⁶ size rule and
        // nothing is named; at φ = 1e-9 the stderr 1e9 is above it: kept and
        // named.
        let e = pair((2.0 * f64::EPSILON).sqrt(), &[1.0, 1.0]);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![]));
        let e = pair(1e-9, &[1.0, 1.0]);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![0, 1]));
        assert!(e.stderr.iter().all(Option::is_some));
        // A wide matrix has a null space of its own.
        let e = est(&[&[1.0], &[2.0]], &[false; 2]);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![0, 1]));
    }

    #[test]
    fn rank_cut_scales_with_k_and_the_largest_singular_value() {
        // k = 8 columns e_0 + g·e_(j+1) (unit to rounding for g ≪ 1): the
        // Gram matrix is 𝟙𝟙ᵀ + g²·I, so s_max = √8 and the seven others are
        // exactly g. The cut 2¹⁰·8·ε·√8 names all eight at g = 2¹⁰·8·ε·2;
        // a cut without k, or without s_max, would not. At
        // g = 2¹⁰·8·ε·4 they are kept.
        let scan_of = |g: f64| {
            let cols: Vec<Vec<f64>> = (0..8)
                .map(|j| {
                    (0..9)
                        .map(|i| match i {
                            0 => 1.0,
                            _ if i == j + 1 => g,
                            _ => 0.0,
                        })
                        .collect()
                })
                .collect();
            jacobian_covariance(9, 8, |i, c| cols[c][i], &[false; 8], &[], {
                NoiseScale::Sigma
            })
            .scan
        };
        let unit = 1024.0 * 8.0 * f64::EPSILON;
        assert_eq!(scan_of(2.0 * unit), JacobianScan::Scanned((0..8).collect()));
        assert_eq!(scan_of(4.0 * unit), JacobianScan::Scanned(vec![]));
    }

    #[test]
    fn rank_cut_of_a_finite_difference_jacobian_is_its_own_accuracy() {
        use super::{is_null_direction, jacobian_covariance_of, JacobianSource, Rows};
        // Columns (1, 0) and (1, φ), s_min/s_max ≈ φ/2. A finite-difference
        // Jacobian resolves that ratio only down to √(kε) ≈ 2.1e-8: at
        // φ = 1e-9 (an exact twin pair whose columns the differences make
        // differ by about that) the pair is null there and kept from an
        // analytic Jacobian; at φ = 1e-6 both keep it.
        let pair = |phi: f64, source: JacobianSource| {
            let (a, b) = ([1.0, 0.0], [1.0, phi]);
            jacobian_covariance_of(
                Rows::of_points(2),
                2,
                |i, c| [&a, &b][c][i],
                &[false; 2],
                &[],
                NoiseScale::Sigma,
                source,
            )
        };
        let fd = pair(1e-9, JacobianSource::FiniteDifference);
        assert_eq!(fd.scan, JacobianScan::Scanned(vec![0, 1]));
        assert!(fd.covariance.is_none());
        let an = pair(1e-9, JacobianSource::Analytic);
        assert_eq!(an.scan, JacobianScan::Scanned(vec![]));
        assert!(an.stderr.iter().all(Option::is_some));
        for source in [JacobianSource::Analytic, JacobianSource::FiniteDifference] {
            let e = pair(1e-6, source);
            assert_eq!(e.scan, JacobianScan::Scanned(vec![]), "{source:?}");
        }
        // The two cuts at their edges (k = 2, s_max = 1).
        let eps = f64::EPSILON;
        let an_cut = 2048.0 * eps;
        assert!(is_null_direction(an_cut, 1.0, 2, JacobianSource::Analytic));
        assert!(!is_null_direction(
            an_cut * (1.0 + eps),
            1.0,
            2,
            JacobianSource::Analytic
        ));
        assert!(!is_null_direction(
            an_cut * 2.0,
            1.0,
            2,
            JacobianSource::Analytic
        ));
        assert!(is_null_direction(
            an_cut * 2.0,
            1.0,
            2,
            JacobianSource::FiniteDifference
        ));
        let fd_cut = (2.0 * eps).sqrt();
        assert!(is_null_direction(
            0.999 * fd_cut,
            1.0,
            2,
            JacobianSource::FiniteDifference
        ));
        assert!(!is_null_direction(
            1.001 * fd_cut,
            1.0,
            2,
            JacobianSource::FiniteDifference
        ));
        // Scaled by s_max and k: (k = 8, s_max = 4).
        assert!(is_null_direction(
            1024.0 * 8.0 * eps * 4.0,
            4.0,
            8,
            JacobianSource::Analytic
        ));
        assert!(!is_null_direction(
            1024.0 * 8.0 * eps * 4.1,
            4.0,
            8,
            JacobianSource::Analytic
        ));
        assert!(is_null_direction(
            0.999 * (8.0 * eps).sqrt() * 4.0,
            4.0,
            8,
            JacobianSource::FiniteDifference
        ));
        assert!(!is_null_direction(
            1.001 * (8.0 * eps).sqrt() * 4.0,
            4.0,
            8,
            JacobianSource::FiniteDifference
        ));
    }

    #[test]
    fn scaled_norm_propagates_nan_and_inf() {
        use super::scaled_norm;
        let norm = |x: &[f64]| scaled_norm(x.iter().copied(), 1.0);
        assert!(norm(&[1.0, f64::NAN, 2.0]).is_nan());
        assert!(norm(&[f64::NAN, 1.0]).is_nan());
        // A lone NaN must not read as a zero vector.
        assert!(norm(&[f64::NAN]).is_nan());
        assert_eq!(norm(&[1.0, f64::INFINITY]), f64::INFINITY);
        assert_eq!(norm(&[0.0, 0.0]), 0.0);
        assert_eq!(norm(&[]), 0.0);
        // Squares that over- or underflow: the norm to rounding.
        assert!((norm(&[3e200, 4e200]) / 5e200 - 1.0).abs() <= 4.0 * f64::EPSILON);
        let small = scaled_norm([3e-200, 4e-200].into_iter(), 4.0);
        assert!((small / 2.5e-200 - 1.0).abs() <= 4.0 * f64::EPSILON);
    }

    #[test]
    fn tiny_and_huge_columns_are_decomposed_like_any_other() {
        // Columns whose squares underflow or overflow.
        let tiny = W.map(|w| 1e-170 * w);
        let huge = W.map(|w| 1e160 * w);
        for c in [&tiny, &huge] {
            let theta = [1.0, (1.0 / c[0]).abs(), 1.0];
            let e = jacobian_covariance(5, 3, |i, k| [&U, c, &V][k][i], &[false; 3], &theta, {
                NoiseScale::Sigma
            });
            assert_eq!(e.scan, JacobianScan::Scanned(vec![]), "{:e}", c[0]);
            assert!(e.stderr.iter().all(Option::is_some));
        }
        // A tiny collinear pair next to healthy columns is a null direction.
        let tiny_u = U.map(|u| 1e-170 * u);
        let tiny_u2 = U.map(|u| -3e-171 * u);
        assert_eq!(
            scan(&[&V, &tiny_u, &W, &tiny_u2], &[false; 4]),
            JacobianScan::Scanned(vec![1, 3])
        );
        // Held, the other one is independent; at a value of its own scale
        // (3e170) it is determined, at a value of 1 it is not.
        let held = [false, true, false, false];
        let cols: [&[f64]; 4] = [&V, &tiny_u, &W, &tiny_u2];
        let at = |theta: [f64; 4]| {
            jacobian_covariance(5, 4, |i, c| cols[c][i], &held, &theta, NoiseScale::Sigma).scan
        };
        assert_eq!(at([1.0, 1.0, 1.0, 3e170]), JacobianScan::Scanned(vec![]));
        assert_eq!(at([1.0; 4]), JacobianScan::Scanned(vec![3]));
    }

    #[test]
    fn a_column_the_data_barely_see_has_a_huge_finite_stderr_and_is_named() {
        // Column 1 is 1e-150 of an independent column: the parameter is
        // determined to 1e150 of its value of 1. Its stderr is finite, the
        // healthy columns keep theirs, the variance overflows (a NaN entry).
        let tiny = W.map(|w| 1e-160 * w);
        let e = est(&[&U, &tiny, &V], &[false; 3]);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![1]));
        let se = e.stderr[1].expect("finite stderr");
        assert!(se > 1e150 && se.is_finite(), "{se:e}");
        assert!(e.stderr[0].expect("a") < 10.0 && e.stderr[2].expect("c") < 10.0);
        let cov = e.covariance.expect("covariance");
        assert!(cov[(1, 1)].is_nan(), "variance 1e320 is not an f64");
        assert!(cov[(0, 0)].is_finite() && cov[(2, 2)].is_finite());
        // Beyond f64: the stderr itself overflows (a subnormal column),
        // still named; the healthy columns keep theirs.
        let tinier = W.map(|w| 1e-310 * w);
        let e = jacobian_covariance(
            5,
            3,
            |i, c| [&U, &tinier, &V][c][i],
            &[false; 3],
            &[1.0; 3],
            NoiseScale::Residuals {
                residuals: &[0.1; 5],
            },
        );
        assert_eq!(e.scan, JacobianScan::Scanned(vec![1]));
        assert_eq!(e.stderr[1], None);
        assert!(e.stderr[0].is_some() && e.stderr[2].is_some());
    }

    #[test]
    fn undetermined_ratio_is_relative_to_the_magnitude() {
        // Unit columns, σ given: stderr of column 0 is about 1/‖U‖ = 0.37.
        let run = |value: f64| {
            jacobian_covariance(5, 2, |i, c| [&U, &V][c][i], &[false; 2], &[value, 1.0], {
                NoiseScale::Sigma
            })
        };
        let se = run(1.0).stderr[0].expect("stderr");
        // The ratio is a power of two, so `edge·ratio` is `se` exactly: at
        // the edge itself the parameter is not named.
        let edge = se / UNDETERMINED_STDERR_RATIO;
        assert_eq!(edge * UNDETERMINED_STDERR_RATIO, se);
        assert_eq!(run(edge).scan, JacobianScan::Scanned(vec![]));
        assert_eq!(run(edge * 1.01).scan, JacobianScan::Scanned(vec![]));
        assert_eq!(run(edge * 0.99).scan, JacobianScan::Scanned(vec![0]));
        assert_eq!(run(-edge * 0.99).scan, JacobianScan::Scanned(vec![0]));
        // A magnitude of exactly zero with any positive stderr is named.
        assert_eq!(run(0.0).scan, JacobianScan::Scanned(vec![0]));
        // An unknown magnitude names nothing.
        assert_eq!(run(f64::NAN).scan, JacobianScan::Scanned(vec![]));
    }

    #[test]
    fn non_finite_jacobian_gives_nothing() {
        let mut nan = U;
        nan[2] = f64::NAN;
        let e = est(&[&nan, &V], &[false; 2]);
        assert_eq!(e.scan, JacobianScan::NotFinite);
        assert!(e.covariance.is_none() && e.stderr == vec![None, None]);
        // Also in a held column.
        let mut inf = V;
        inf[0] = f64::INFINITY;
        assert_eq!(scan(&[&U, &inf], &[false, true]), JacobianScan::NotFinite);
    }

    #[test]
    fn everything_held_is_a_zero_covariance() {
        let e = est(&[&U, &V], &[true; 2]);
        assert_eq!(e.scan, JacobianScan::Scanned(vec![]));
        assert_eq!(e.stderr, vec![None, None]);
        let cov = e.covariance.expect("zero matrix");
        assert!((0..2).all(|r| (0..2).all(|c| cov[(r, c)] == 0.0)));
    }
}
