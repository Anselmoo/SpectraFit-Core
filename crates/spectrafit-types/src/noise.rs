//! Correlated noise with a banded covariance matrix ([`NoiseSpec::Banded`]).

use crate::error::InputError;
use crate::types::{MeasurementSpec, NoiseSpec};

/// Check the `noise` of dataset `dataset`: that it has no `sigma` beside it, that every diagonal has its
/// length, and that every entry is finite. A dataset without `noise` passes.
///
/// Diagonals further from the main one than there are points are empty.
///
/// # Errors
/// The first problem, in that order.
pub fn check_noise(dataset: usize, ds: &MeasurementSpec) -> Result<(), InputError> {
    let Some(NoiseSpec::Banded {
        bandwidth,
        diagonals,
    }) = &ds.noise
    else {
        return Ok(());
    };
    if ds.sigma.is_some() {
        return Err(InputError::NoiseAndSigmaExclusive { dataset });
    }
    let mismatch = |diagonal, expected, got| {
        Err(InputError::NoiseLengthMismatch {
            dataset,
            diagonal,
            expected,
            got,
        })
    };
    let count = bandwidth.saturating_add(1);
    if diagonals.len() != count {
        return mismatch(None, count, diagonals.len());
    }
    for (d, diagonal) in diagonals.iter().enumerate() {
        let expected = ds.y.len().saturating_sub(d);
        if diagonal.len() != expected {
            return mismatch(Some(d), expected, diagonal.len());
        }
    }
    let bad = |diagonal: &Vec<f64>| diagonal.iter().any(|v| !v.is_finite());
    match diagonals.iter().position(bad) {
        Some(index) => Err(InputError::NonFiniteInput {
            dataset,
            index,
            field: "noise.diagonals",
        }),
        None => Ok(()),
    }
}

/// The Cholesky factor `L` of a banded covariance matrix, `Σ = L Lᵀ`, lower triangular and as wide as
/// the band.
///
/// It is computed row by row from inner products over the band, in `O(N b²)` for `N` points and a
/// bandwidth `b`, and stored as the band only.
#[derive(Debug, Clone, PartialEq)]
pub struct BandedFactor {
    /// The bandwidth, at most one less than the points.
    width: usize,
    /// `rows[i (width + 1) + d]` is `L[i][i − d]`, 0 where that lies left of the matrix.
    rows: Vec<f64>,
    multiply_adds: u64,
}

impl BandedFactor {
    /// The factor of the matrix with these [`diagonals`](NoiseSpec::Banded), whose lengths are those that
    /// [`check_noise`] asks for.
    ///
    /// # Errors
    /// The first point up to which the matrix is not positive definite in double precision.
    pub fn new(diagonals: &[Vec<f64>]) -> Result<Self, usize> {
        let n = diagonals.first().map_or(0, Vec::len);
        let width = diagonals.len().min(n).saturating_sub(1);
        let stride = width + 1;
        let mut rows = vec![0.0; n * stride];
        let mut multiply_adds = 0;
        for i in 0..n {
            let (above, row) = rows.split_at_mut(i * stride);
            for d in (0..=width.min(i)).rev() {
                let j = i - d;
                // Σ[i][j] less the products of the entries of rows i and j left of column j.
                let mut rest = diagonals[d][j];
                let shared = (width - d).min(j);
                if d == 0 {
                    for v in &row[1..=shared] {
                        rest -= v * v;
                    }
                } else {
                    let other = &above[j * stride + 1..][..shared];
                    for (a, b) in row[d + 1..][..shared].iter().zip(other) {
                        rest -= a * b;
                    }
                }
                multiply_adds += shared as u64;
                if d > 0 {
                    row[d] = rest / above[j * stride];
                } else if rest > 0.0 && rest.is_finite() {
                    row[0] = rest.sqrt();
                } else {
                    return Err(i);
                }
            }
        }
        Ok(Self {
            width,
            rows,
            multiply_adds,
        })
    }

    /// The number of points.
    #[must_use]
    pub fn n_points(&self) -> usize {
        self.rows.len() / (self.width + 1)
    }

    /// `L[i][j]`.
    #[must_use]
    pub fn entry(&self, i: usize, j: usize) -> f64 {
        match i.checked_sub(j) {
            Some(d) if d <= self.width => self.rows[i * (self.width + 1) + d],
            _ => 0.0,
        }
    }

    /// The diagonal `L[i][i]`: the standard deviation of point `i` once the points before it are known.
    pub fn pivots(&self) -> impl Iterator<Item = f64> + '_ {
        self.rows.iter().step_by(self.width + 1).copied()
    }

    /// The multiplications with a following addition or subtraction the factor took.
    #[must_use]
    pub fn multiply_adds(&self) -> u64 {
        self.multiply_adds
    }

    /// Replace `rows`, a row-major matrix with a row per point and `cols` columns, by `L⁻¹ rows`: values
    /// whose noise has the covariance `Σ` before have independent noise of unit variance after.
    /// Returns the multiply-adds it took, as [`multiply_adds`](Self::multiply_adds) counts them.
    pub fn whiten_rows(&self, rows: &mut [f64], cols: usize) -> u64 {
        for (row, pivot) in rows.chunks_exact_mut(cols.max(1)).zip(self.pivots()) {
            row.iter_mut().for_each(|v| *v /= pivot);
        }
        self.decorrelate_rows(rows, cols)
    }

    /// The part of [`whiten_rows`](Self::whiten_rows) that is left when every row has been divided by its
    /// [pivot](Self::pivots), as a residual is by its σ.
    pub fn decorrelate_rows(&self, rows: &mut [f64], cols: usize) -> u64 {
        if cols == 0 {
            return 0;
        }
        let mut multiply_adds = 0;
        for i in 1..self.n_points() {
            let (above, row) = rows.split_at_mut(i * cols);
            let factor = &self.rows[i * (self.width + 1)..];
            for d in (1..=self.width.min(i)).rev() {
                let share = factor[d] / factor[0];
                let before = &above[(i - d) * cols..][..cols];
                for (v, w) in row.iter_mut().zip(before) {
                    *v -= share * w;
                }
                multiply_adds += cols as u64;
            }
        }
        multiply_adds
    }

    /// Replace `v` by `Σ⁻¹ v`.
    fn solve(&self, v: &mut [f64]) {
        self.whiten_rows(v, 1);
        let stride = self.width + 1;
        for i in (0..v.len()).rev() {
            let factor = &self.rows[i * stride..][..stride];
            v[i] /= factor[0];
            for d in 1..=self.width.min(i) {
                v[i - d] -= factor[d] * v[i];
            }
        }
    }
}

/// What turns the residuals of a request into independent ones of unit variance, once each has been divided
/// by its [level](crate::NoiseModel::levels).
#[derive(Debug, Clone, PartialEq)]
pub struct Whitening {
    blocks: Vec<Block>,
}

/// The factor of one dataset.
#[derive(Debug, Clone, PartialEq)]
struct Block {
    dataset: usize,
    /// Its first point, counted over all datasets.
    first: usize,
    factor: BandedFactor,
}

impl Whitening {
    /// That of `datasets`, `None` when none of them has correlated noise or one has a covariance matrix without
    /// a factor.
    #[must_use]
    pub fn of(datasets: &[MeasurementSpec]) -> Option<Self> {
        let mut blocks = Vec::new();
        let mut first = 0;
        for (dataset, ds) in datasets.iter().enumerate() {
            if let Some(NoiseSpec::Banded { diagonals, .. }) = &ds.noise {
                let factor = BandedFactor::new(diagonals).ok()?;
                blocks.push(Block {
                    dataset,
                    first,
                    factor,
                });
            }
            first += ds.y.len();
        }
        (!blocks.is_empty()).then_some(Self { blocks })
    }

    /// The factor of dataset `dataset`, if it has one.
    pub(crate) fn factor(&self, dataset: usize) -> Option<&BandedFactor> {
        let block = self.blocks.iter().find(|b| b.dataset == dataset);
        block.map(|b| &b.factor)
    }

    /// [`BandedFactor::decorrelate_rows`] for each dataset, on `rows` with a row for each point of all of them.
    ///
    /// The rows of a dataset with a value that is not finite stay as they are: a sum over such values would
    /// make the infinite cost of a point without a model value one that is not a number.
    pub fn decorrelate_rows(&self, rows: &mut [f64], cols: usize) {
        for block in &self.blocks {
            let points = block.first..block.first + block.factor.n_points();
            let own = &mut rows[points.start * cols..points.end * cols];
            if own.iter().all(|v| v.is_finite()) {
                block.factor.decorrelate_rows(own, cols);
            }
        }
    }
}

/// `Σ w²` over the whitened residuals `w` of all `datasets`, added up in the order of the points: `L⁻¹ r` for
/// one with correlated noise, `r/σ` for one with σ. NaN for a covariance matrix without a factor.
pub(crate) fn whitened_sum_of_squares(
    datasets: &[MeasurementSpec],
    mut residuals: impl Iterator<Item = f64>,
) -> f64 {
    let mut total = 0.0;
    for ds in datasets {
        let mut own: Vec<f64> = residuals.by_ref().take(ds.y.len()).collect();
        if let Some(NoiseSpec::Banded { diagonals, .. }) = &ds.noise {
            let Ok(factor) = BandedFactor::new(diagonals) else {
                return f64::NAN;
            };
            factor.whiten_rows(&mut own, 1);
        } else if let Some(sigma) = &ds.sigma {
            own.iter_mut().zip(sigma).for_each(|(r, s)| *r /= s);
        }
        total = own.iter().fold(total, |sum, w| sum + w * w);
    }
    total
}

/// Most steps of either iteration of [`correlation_condition`].
const CONDITION_STEPS: usize = 50;

/// An estimate of the condition number of the correlation matrix `R[i][j] = Σ[i][j] / (σᵢ σⱼ)`, never
/// above the true one but for rounding, with `factor` that of `diagonals`.
///
/// It is the ratio of two Rayleigh quotients of `R`, one after some steps of the power iteration and one
/// after some steps of the inverse iteration, each of which costs `O(N b)`. The matrix is scaled to unit
/// variances because points of different precision are no problem: `Σ` itself has the condition number
/// 10¹⁴ for independent points with σ from 1 to 10⁷, and `R` has 1.
#[must_use]
pub fn correlation_condition(diagonals: &[Vec<f64>], factor: &BandedFactor) -> f64 {
    let Some(variances) = diagonals.first().filter(|v| v.len() > 1) else {
        return 1.0;
    };
    let sigma: Vec<f64> = variances.iter().map(|v| v.sqrt()).collect();
    let times_r = |v: &[f64]| {
        let scaled: Vec<f64> = v.iter().zip(&sigma).map(|(v, s)| v / s).collect();
        let mut out: Vec<f64> = scaled.iter().zip(variances).map(|(v, c)| v * c).collect();
        for (d, diagonal) in diagonals.iter().enumerate().skip(1) {
            for (j, c) in diagonal.iter().enumerate() {
                out[j + d] += c * scaled[j];
                out[j] += c * scaled[j + d];
            }
        }
        out.iter_mut().zip(&sigma).for_each(|(v, s)| *v /= s);
        out
    };
    let over_r = |v: &[f64]| {
        let mut out: Vec<f64> = v.iter().zip(&sigma).map(|(v, s)| v * s).collect();
        factor.solve(&mut out);
        out.iter_mut().zip(&sigma).for_each(|(v, s)| *v *= s);
        out
    };
    // The quotient vᵀAv / vᵀv of A = R or R⁻¹; that of R⁻¹ is at most 1/λ_min.
    let largest = |times: &dyn Fn(&[f64]) -> Vec<f64>| {
        let mut v = start_vector(sigma.len());
        let mut quotient = 0.0;
        for _ in 0..CONDITION_STEPS {
            let next = times(&v);
            let before = std::mem::replace(&mut quotient, dot(&v, &next));
            let norm = dot(&next, &next).sqrt();
            if !(quotient - before > 1e-3 * quotient && norm.is_finite()) {
                break;
            }
            v = next.iter().map(|w| w / norm).collect();
        }
        quotient
    };
    (largest(&times_r) * largest(&over_r)).max(1.0)
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// A unit vector without a pattern, so that it is orthogonal to no eigenvector of a matrix with one; the same
/// on every call (the generator is SplitMix64).
fn start_vector(n: usize) -> Vec<f64> {
    let mut state = 0_u64;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
    };
    let v: Vec<f64> = (0..n).map(|_| next()).collect();
    let norm = dot(&v, &v).sqrt();
    v.iter().map(|x| x / norm).collect()
}
