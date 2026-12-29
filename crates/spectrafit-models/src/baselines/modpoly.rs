//! A polynomial below the peaks: fit, cut the data down to the fit, fit again.

use super::{
    check_finite, check_points, check_tol, relative_change, Baseline, BaselineError, Repeat,
    Scaled, Stop,
};

/// A direction whose length falls by more than this factor when the lower ones are taken out is
/// rounding: the axis has too few different points.
const DEPENDENT: f64 = 1e-10;

/// The largest degree. The time grows with its square, and a baseline needs far less.
const LARGEST_DEGREE: usize = 100;

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn subtract(v: &mut [f64], factor: f64, u: &[f64]) {
    for (v, u) in v.iter_mut().zip(u) {
        *v -= factor * u;
    }
}

/// Orthonormal polynomials of degree 0 to `degree` on the points `t`, each from `t` times the one
/// before with the lower ones taken out twice.
fn orthonormal(t: &[f64], degree: usize) -> Result<Vec<Vec<f64>>, BaselineError> {
    let scale = 1.0 / (t.len() as f64).sqrt();
    let mut basis = vec![vec![scale; t.len()]];
    for k in 0..degree {
        let mut next: Vec<f64> = basis[k].iter().zip(t).map(|(q, t)| q * t).collect();
        for _ in 0..2 {
            for q in &basis {
                let part = dot(q, &next);
                subtract(&mut next, part, q);
            }
        }
        let length = dot(&next, &next).sqrt();
        // The points lie in [-1, 1], so `t` times a polynomial of length 1 is no longer than 1.
        if length <= DEPENDENT {
            return Err(BaselineError::TooFewDistinctPoints);
        }
        next.iter_mut().for_each(|v| *v /= length);
        basis.push(next);
    }
    Ok(basis)
}

/// The points moved to the range from −1 to 1; their positions if there is no axis.
fn centred(x: Option<&[f64]>, n: usize) -> Result<Vec<f64>, BaselineError> {
    let positions: Vec<f64>;
    let x = match x {
        Some(x) => x,
        None => {
            positions = (0..n).map(|i| i as f64).collect();
            &positions
        }
    };
    let low = x.iter().copied().fold(f64::INFINITY, f64::min);
    let high = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let (middle, half) = (low / 2.0 + high / 2.0, high / 2.0 - low / 2.0);
    if half <= 0.0 {
        // One coordinate for all points: only a constant can be fitted.
        return Ok(vec![0.0; n]);
    }
    Ok(x.iter().map(|x| (x - middle) / half).collect())
}

/// A polynomial of degree `degree` below the peaks.
///
/// Fits the data, replaces every value above the fit by the fit, and fits again, until the fit changes
/// by less than `tol`, relative to its Euclidean length. `x` may have any order and any spacing; without
/// it the points are evenly spaced. After C. A. Lieber and A. Mahadevan-Jansen, Applied
/// Spectroscopy 57, 1363 (2003).
///
/// The fit is the projection on polynomials that are orthonormal on the points, so the size of the
/// coordinates and the degree cost no digits.
///
/// # Errors
/// [`BaselineError`] for a `tol` that is not positive, a `degree` above 100, no more points than `degree`, an axis of
/// another length than the values or with too few different points, and a value or coordinate that
/// is not finite.
pub fn modpoly(
    x: Option<&[f64]>,
    y: &[f64],
    degree: usize,
    repeat: Repeat,
) -> Result<Baseline, BaselineError> {
    check_tol(repeat)?;
    if degree > LARGEST_DEGREE {
        return Err(BaselineError::InvalidOption("degree must be at most 100"));
    }
    if let Some(x) = x {
        if x.len() != y.len() {
            return Err(BaselineError::ShapeMismatch {
                axis: x.len(),
                values: y.len(),
            });
        }
        check_finite(x, "coordinate")?;
    }
    check_points(y.len(), degree.saturating_add(1))?;
    check_finite(y, "value")?;
    let basis = orthonormal(&centred(x, y.len())?, degree)?;
    let fit = |y: &[f64]| {
        let mut z = vec![0.0; y.len()];
        for q in &basis {
            subtract(&mut z, -dot(q, y), q);
        }
        z
    };
    let scaled = Scaled::new(y);
    let mut cut = scaled.values.clone();
    let mut z = fit(&cut);
    for step in 1..=repeat.max_iter {
        for (c, z) in cut.iter_mut().zip(&z) {
            *c = c.min(*z);
        }
        let next = fit(&cut);
        let change = relative_change(&z, &next);
        z = next;
        if change < repeat.tol {
            return scaled.finished(z, step + 1, Stop::Converged);
        }
    }
    scaled.finished(z, repeat.max_iter + 1, Stop::MaxIterations)
}
