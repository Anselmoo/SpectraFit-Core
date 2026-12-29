//! Smooth baselines by penalised least squares with weights that depend on the last fit.
//!
//! The curve `z` minimises `Σ wᵢ (yᵢ − zᵢ)² + λ Σ (zᵢ − 2 zᵢ₊₁ + zᵢ₊₂)²`, so
//! `(W + λ DᵀD) z = W y` with the matrix `D` of second differences (Eilers, 2003). The matrix has
//! five diagonals and is factorised as `L Δ Lᵀ` without a pivot, in time proportional to the
//! number of points.
//!
//! Where the weights are far below `λ` the condition number is about `16 λ / min w`, so in double
//! precision no digit is left at `λ = 1e14` and a weight of 0.01. The equations are therefore solved with
//! about 32 digits, and once more for what the first solution leaves over.
//!
//! A `λ` that is too large even for that is refused: the rounding of the penalty has to be small
//! against the weight of the straight lines, which the penalty does not see ([`weight_of_lines`]).
//! A small second solution would not prove that: at a `λ` of 1e78 both can be wrong alike.
//!
//! The code is our own, after the papers. A few conventions that they leave open follow pybaselines
//! (<https://pypi.org/project/pybaselines/1.2.1/>, BSD-3-Clause, Copyright (c) 2021 Donald Erb): the cap of the step number,
//! the stop with fewer than two points below the curve, one degree of freedom less in the spread of [`arpls`], a tiny number in
//! place of a spread of 0, and the change of the weights as the measure of the end.

use super::double_double::Dd;
use super::{
    check_finite, check_points, check_tol, relative_change, Baseline, BaselineError, Repeat,
    Scaled, Stop,
};

/// The factor of the step number in the weights of [`airpls`] goes no higher.
const LARGEST_AIRPLS_STEP: usize = 50;

/// The largest rounding of the penalty that is accepted, relative to the weight of the lines.
const LARGEST_ERROR: f64 = 1e-8;

/// The relative rounding error of the numbers with 32 digits, 2⁻¹⁰⁴.
const ROUNDING: f64 = 4.930_380_657_631_324e-32;

/// The penalty `λ DᵀD` by its main diagonal and the two above it, in units of `λ`.
struct Penalty {
    lam: f64,
    main: Vec<f64>,
    first: Vec<f64>,
}

/// `L Δ Lᵀ`: `pivot[i]` is `Δᵢ`, and `one[i]` and `two[i]` are the entries of `L` one and two rows
/// below it.
struct Factors {
    pivot: Vec<Dd>,
    one: Vec<Dd>,
    two: Vec<Dd>,
}

impl Factors {
    /// The solution for the right-hand side `v`, in its place.
    fn solve(&self, v: &mut [Dd]) {
        let n = v.len();
        for i in 1..n {
            v[i] = v[i] - self.one[i - 1] * v[i - 1];
            if i >= 2 {
                v[i] = v[i] - self.two[i - 2] * v[i - 2];
            }
        }
        for i in (0..n).rev() {
            v[i] = v[i] / self.pivot[i];
            if i + 1 < n {
                v[i] = v[i] - self.one[i] * v[i + 1];
            }
            if i + 2 < n {
                v[i] = v[i] - self.two[i] * v[i + 2];
            }
        }
    }
}

/// The least `Σ wᵢ vᵢ²` of a straight line `v` with `Σ vᵢ² = 1`, nearly.
///
/// It bounds the smallest eigenvalue of the equations from above for every `λ`. It is far below the mean
/// weight if the points that count lie close together.
fn weight_of_lines(w: &[f64]) -> f64 {
    let n = w.len() as f64;
    // Positions from −1 to 1, so the lines 1 and √3 t have a mean square of about 1.
    let at = |i: usize| 2.0 * i as f64 / (n - 1.0) - 1.0;
    let total: f64 = w.iter().sum();
    if total <= 0.0 {
        return 0.0;
    }
    let first: f64 = w.iter().enumerate().map(|(i, w)| w * at(i)).sum();
    let centre = first / total;
    let second = |c: f64| -> f64 {
        let parts = w.iter().enumerate();
        parts.map(|(i, w)| w * (at(i) - c).powi(2)).sum()
    };
    // The smaller eigenvalue of the two by two matrix of the weighted products of the two lines.
    let determinant = 3.0 * (total / n) * (second(centre) / n);
    let trace = total / n + 3.0 * second(0.0) / n;
    2.0 * determinant / (trace + (trace * trace - 4.0 * determinant).max(0.0).sqrt())
}

impl Penalty {
    fn new(n: usize, lam: f64) -> Self {
        let mut p = Penalty {
            lam,
            main: vec![0.0; n],
            first: vec![0.0; n],
        };
        for row in 0..n - 2 {
            p.main[row] += 1.0;
            p.main[row + 1] += 4.0;
            p.main[row + 2] += 1.0;
            p.first[row] -= 2.0;
            p.first[row + 1] -= 2.0;
        }
        p
    }

    fn factorise(&self, w: &[f64]) -> Result<Factors, BaselineError> {
        let n = w.len();
        let mut f = Factors {
            pivot: Vec::with_capacity(n),
            one: Vec::with_capacity(n),
            two: Vec::with_capacity(n),
        };
        for (i, &w) in w.iter().enumerate() {
            let mut d = Dd::product(self.main[i], self.lam) + Dd::from(w);
            let mut below = Dd::product(self.first[i], self.lam);
            if i >= 1 {
                let part = f.one[i - 1] * f.pivot[i - 1];
                d = d - f.one[i - 1] * part;
                below = below - f.two[i - 1] * part;
            }
            if i >= 2 {
                d = d - f.two[i - 2] * f.two[i - 2] * f.pivot[i - 2];
            }
            if !(d.hi.is_finite() && d.hi > 0.0) {
                return Err(BaselineError::NotSolved);
            }
            let last = if i + 2 < n { self.lam } else { 0.0 };
            f.pivot.push(d);
            f.one.push(below / d);
            f.two.push(Dd::from(last) / d);
        }
        Ok(f)
    }

    /// What the curve `z` leaves over: `W (y − z) − λ DᵀD z`.
    fn left_over(&self, w: &[f64], y: &[f64], z: &[Dd]) -> Vec<Dd> {
        let points = w.iter().zip(y).zip(z);
        let mut rest: Vec<Dd> = points.map(|((&w, &y), &z)| (Dd::from(y) - z) * w).collect();
        for i in 0..z.len() - 2 {
            let bend = (z[i] - z[i + 1] - (z[i + 1] - z[i + 2])) * self.lam;
            rest[i] = rest[i] - bend;
            rest[i + 1] = rest[i + 1] + bend + bend;
            rest[i + 2] = rest[i + 2] - bend;
        }
        rest
    }

    /// The curve for the weights `w`: a solution, and a second one for what it leaves over.
    fn smooth(&self, w: &[f64], y: &[f64]) -> Result<Vec<f64>, BaselineError> {
        // No row of the penalty adds up to more than 16 λ.
        let rounding = 16.0 * self.lam * ROUNDING;
        if rounding > LARGEST_ERROR * weight_of_lines(w) {
            return Err(BaselineError::NotSolved);
        }
        let factors = self.factorise(w)?;
        let mut z: Vec<Dd> = w.iter().zip(y).map(|(&w, &y)| Dd::product(w, y)).collect();
        factors.solve(&mut z);
        let mut correction = self.left_over(w, y, &z);
        factors.solve(&mut correction);
        Ok(z.iter().zip(correction).map(|(&z, c)| (z + c).hi).collect())
    }
}

/// What follows from one fit.
enum Next {
    /// The next weights, and the measure of change that is compared with the tolerance.
    Weights(Vec<f64>, f64),
    /// Too few points below the curve for a rule.
    NoPointsBelow,
}

/// Fits with weights of 1, then with those that `rule(y, z, w, step)` gives, until the change is small.
/// The rule sees the values in the unit of [`Scaled`].
fn reweighted(
    y: &[f64],
    lam: f64,
    repeat: Repeat,
    mut rule: impl FnMut(&[f64], &[f64], &[f64], usize) -> Next,
) -> Result<Baseline, BaselineError> {
    if !(lam.is_finite() && lam > 0.0) {
        return Err(BaselineError::InvalidOption(
            "lam must be positive and finite",
        ));
    }
    check_tol(repeat)?;
    check_points(y.len(), 3)?;
    check_finite(y, "value")?;
    let scaled = Scaled::new(y);
    let y = scaled.values.as_slice();
    let penalty = Penalty::new(y.len(), lam);
    let mut w = vec![1.0; y.len()];
    let mut fits = 0;
    loop {
        let z = penalty.smooth(&w, y)?;
        fits += 1;
        match rule(y, &z, &w, fits) {
            Next::NoPointsBelow => return scaled.finished(z, fits, Stop::NoPointsBelow),
            Next::Weights(_, change) if change < repeat.tol => {
                return scaled.finished(z, fits, Stop::Converged)
            }
            Next::Weights(..) if fits > repeat.max_iter => {
                return scaled.finished(z, fits, Stop::MaxIterations)
            }
            Next::Weights(next, _) => w = next,
        }
    }
}

/// Asymmetric least squares: a point above the curve weighs `p`, any other `1 − p`.
///
/// It has converged when the weights change by less than `tol`, relative to their Euclidean length.
/// After P. H. C. Eilers and H. F. M. Boelens, *Baseline Correction with Asymmetric Least
/// Squares Smoothing* (2005).
///
/// # Errors
/// [`BaselineError`] for `lam` or `tol` not positive, `p` not between 0 and 1, fewer than three points, a
/// value that is not finite, or equations that cannot be solved with 32 digits.
pub fn asls(y: &[f64], lam: f64, p: f64, repeat: Repeat) -> Result<Baseline, BaselineError> {
    if !(p > 0.0 && p < 1.0) {
        return Err(BaselineError::InvalidOption("p must lie between 0 and 1"));
    }
    reweighted(y, lam, repeat, |y, z, w, _| {
        let next: Vec<f64> = y
            .iter()
            .zip(z)
            .map(|(y, z)| if y > z { p } else { 1.0 - p })
            .collect();
        let change = relative_change(w, &next);
        Next::Weights(next, change)
    })
}

/// Adaptive iteratively reweighted penalised least squares.
///
/// With the negative residuals `dᵢ = yᵢ − zᵢ < 0` and their sum `|d|` a point below the curve weighs
/// `exp(t |dᵢ| / |d|)` in fit `t + 1`, any other 0. `t` counts up to 50. It has converged when
/// `|d| < tol · Σ |yᵢ|`. After Z.-M. Zhang, S. Chen and Y.-Z. Liang, Analyst 135, 1138 (2010).
///
/// # Errors
/// As [`asls`], but for `p`.
pub fn airpls(y: &[f64], lam: f64, repeat: Repeat) -> Result<Baseline, BaselineError> {
    reweighted(y, lam, repeat, |y, z, _, step| {
        let below: Vec<f64> = y.iter().zip(z).map(|(y, z)| (z - y).max(0.0)).collect();
        if below.iter().filter(|&&d| d > 0.0).count() < 2 {
            return Next::NoPointsBelow;
        }
        let total: f64 = below.iter().sum();
        let size: f64 = y.iter().map(|v| v.abs()).sum();
        let t = step.min(LARGEST_AIRPLS_STEP) as f64;
        let next = below
            .iter()
            .map(|&d| {
                if d > 0.0 {
                    (t * (d / total)).exp()
                } else {
                    0.0
                }
            })
            .collect();
        Next::Weights(next, total / size)
    })
}

/// Asymmetrically reweighted penalised least squares.
///
/// With the mean `m` and the standard deviation `s` of the negative residuals the weight of a point is
/// the logistic function `1/(1 + exp(2(dᵢ − (2s − m))/s))` of its residual `dᵢ`, so noise on both
/// sides of the baseline counts alike and peaks do not. It has converged when the weights change by
/// less than `tol`, relative to their Euclidean length. After S.-J. Baek, A. Park, Y.-J.
/// Ahn and J. Choo, Analyst 140, 250 (2015).
///
/// # Errors
/// As [`asls`], but for `p`.
pub fn arpls(y: &[f64], lam: f64, repeat: Repeat) -> Result<Baseline, BaselineError> {
    reweighted(y, lam, repeat, |y, z, w, _| {
        let residuals: Vec<f64> = y.iter().zip(z).map(|(y, z)| y - z).collect();
        let below = || residuals.iter().filter(|&&d| d < 0.0);
        let count = below().count();
        if count < 2 {
            return Next::NoPointsBelow;
        }
        let mean = below().sum::<f64>() / count as f64;
        let squares: f64 = below().map(|d| (d - mean) * (d - mean)).sum();
        let spread = (squares / (count - 1) as f64).sqrt().max(f64::MIN_POSITIVE);
        let next: Vec<f64> = residuals
            .iter()
            .map(|d| 1.0 / (1.0 + (2.0 * ((d + mean) / spread - 2.0)).exp()))
            .collect();
        let change = relative_change(w, &next);
        Next::Weights(next, change)
    })
}
