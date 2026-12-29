//! Baselines from minima, maxima and means over windows of `2 h + 1` points.
//!
//! The code is our own, after the papers. Two conventions that they leave open follow pybaselines
//! (<https://pypi.org/project/pybaselines/1.2.1/>, BSD-3-Clause, Copyright (c) 2021 Donald Erb): before a mean the ends are
//! continued by straight lines through as many points as the half window, and the window of the mean of
//! [`rolling_ball`] is as wide as its other windows.

use super::{check_finite, check_points, finished, Baseline, BaselineError, Stop};

/// `op` over each run of `width` consecutive values of `v`.
///
/// The values are cut into blocks of `width`. A run is the end of one block and the start of the next,
/// whose results are known from one pass in each direction (van Herk, 1992; Gil and Werman, 1993). So the time
/// does not depend on `width`, and a sum never contains a value that was added and taken away again.
pub(super) fn over_runs(v: &[f64], width: usize, op: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    let mut starts = v.to_vec();
    let mut ends = v.to_vec();
    for block in starts.chunks_mut(width) {
        for i in 1..block.len() {
            block[i] = op(block[i - 1], block[i]);
        }
    }
    for block in ends.chunks_mut(width) {
        for i in (1..block.len()).rev() {
            block[i - 1] = op(block[i - 1], block[i]);
        }
    }
    (0..=v.len() - width)
        .map(|i| {
            if i % width == 0 {
                ends[i]
            } else {
                op(ends[i], starts[i + width - 1])
            }
        })
        .collect()
}

/// `v` with `count` copies of `fill` on both sides.
fn padded(v: &[f64], count: usize, fill: f64) -> Vec<f64> {
    let mut out = vec![fill; v.len() + 2 * count];
    out[count..count + v.len()].copy_from_slice(v);
    out
}

/// The least value within `half` points of each point.
fn erosion(v: &[f64], half: usize) -> Vec<f64> {
    over_runs(&padded(v, half, f64::INFINITY), 2 * half + 1, f64::min)
}

/// The greatest value within `half` points of each point.
fn dilation(v: &[f64], half: usize) -> Vec<f64> {
    over_runs(&padded(v, half, f64::NEG_INFINITY), 2 * half + 1, f64::max)
}

/// The value at `position` of the least-squares line through `v` at the positions `0, 1, …`.
fn line_through(v: &[f64]) -> impl Fn(f64) -> f64 {
    let n = v.len() as f64;
    let middle = (n - 1.0) / 2.0;
    let mean = v.iter().sum::<f64>() / n;
    let (mut products, mut squares) = (0.0, 0.0);
    for (i, y) in v.iter().enumerate() {
        let t = i as f64 - middle;
        products += t * (y - mean);
        squares += t * t;
    }
    let slope = if squares > 0.0 {
        products / squares
    } else {
        0.0
    };
    move |position| mean + slope * (position - middle)
}

/// `v` continued by `count` points on both sides along the lines through its first and its last
/// `count` points.
fn continued(v: &[f64], count: usize) -> Vec<f64> {
    let (left, right) = (
        line_through(&v[..count]),
        line_through(&v[v.len() - count..]),
    );
    let c = count as f64;
    let before = (0..count).map(|i| left(i as f64 - c));
    let after = (0..count).map(|i| right(i as f64 + c));
    before.chain(v.iter().copied()).chain(after).collect()
}

/// Checks the values and that the widest window fits.
fn check(y: &[f64], half: usize) -> Result<(), BaselineError> {
    if half == 0 {
        return Err(BaselineError::InvalidOption(
            "half_window must be at least 1",
        ));
    }
    check_points(y.len(), half.saturating_mul(2).saturating_add(1))?;
    check_finite(y, "value")
}

/// Statistics-sensitive clipping: each value is cut down to the mean of its two neighbours at distance 1,
/// then 2, up to `half_window`.
///
/// Peaks up to about `half_window` points wide are clipped away. The ends are continued by straight lines
/// through as many points. No transformation of the counts is made. After C. G. Ryan et al., Nuclear
/// Instruments and Methods B 34, 396 (1988) and M. Morháč et al., Nuclear Instruments and Methods A 401,
/// 113 (1997).
///
/// # Errors
/// [`BaselineError`] for a half window of 0, fewer than `2 · half_window + 1` points, or a value that
/// is not finite.
pub fn snip(y: &[f64], half_window: usize) -> Result<Baseline, BaselineError> {
    check(y, half_window)?;
    let mut v = continued(y, half_window);
    let mut last = v.clone();
    for m in 1..=half_window {
        for i in m..v.len() - m {
            v[i] = last[i].min((last[i - m] + last[i + m]) / 2.0);
        }
        last.copy_from_slice(&v);
    }
    let values = v[half_window..half_window + y.len()].to_vec();
    finished(values, 0, Stop::Direct)
}

/// The rolling ball: the least value in a window, then the greatest of those, then their mean.
///
/// All three windows have `2 · half_window + 1` points. The first two end with the data; for the mean
/// the ends are continued by straight lines. After M. A. Kneen and H. J.
/// Annegarn, Nuclear Instruments and Methods B 109/110, 209 (1996).
///
/// # Errors
/// As [`snip`].
pub fn rolling_ball(y: &[f64], half_window: usize) -> Result<Baseline, BaselineError> {
    check(y, half_window)?;
    let width = 2 * half_window + 1;
    let opening = dilation(&erosion(y, half_window), half_window);
    let mut values = over_runs(&continued(&opening, half_window), width, |a, b| a + b);
    values.iter_mut().for_each(|v| *v /= width as f64);
    finished(values, 0, Stop::Direct)
}

/// The morphological opening, cut down to the mean of its own dilation and erosion.
///
/// The windows have `2 · half_window + 1` points and end with the data. After R. Perez-Pueyo, M. J. Soneira
/// and S. Ruiz-Moreno, Applied Spectroscopy 64, 595 (2010), with a fixed window.
///
/// # Errors
/// As [`snip`].
pub fn morphological(y: &[f64], half_window: usize) -> Result<Baseline, BaselineError> {
    check(y, half_window)?;
    let opening = dilation(&erosion(y, half_window), half_window);
    let above = dilation(&opening, half_window);
    let below = erosion(&opening, half_window);
    let values = opening
        .iter()
        .zip(above.iter().zip(&below))
        .map(|(o, (a, b))| o.min((a + b) / 2.0))
        .collect();
    finished(values, 0, Stop::Direct)
}
