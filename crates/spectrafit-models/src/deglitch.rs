//! Finds glitches in a spectrum: single points far off the median of their neighbours.
//!
//! This is the filter of Hampel with a window in units of the axis. Point `y_i` is compared
//! with the median `m_i` of its neighbours: the usable points within half a window of it, itself
//! left out. It is flagged when
//!
//! ```text
//! |y_i − m_i| > k · max(s · MAD_i, f)
//! ```
//!
//! with the median absolute deviation `MAD_i` of the neighbours from `m_i` and
//! `s = 1/Φ⁻¹(3/4)`, which turns it into the standard deviation of normal noise. The noise floor
//! `f = s · MAD(Δy) / √2` comes from the differences of consecutive usable points of the
//! whole spectrum. It keeps a window whose values happen to be almost equal from flagging
//! ordinary noise.
//!
//! A point that is excluded or not finite is neither flagged nor a neighbour. The end points of
//! a window belong to it: the half width is widened by 1e-9 of the window and 8 roundings of the largest
//! coordinate, so a window of ten steps holds five points to each side on any even axis.
//!
//! Only sums, products, one square root and comparisons are used, so the result does not depend
//! on the platform. The cost is that of selecting two medians per window.

use std::fmt;

/// `1/Φ⁻¹(3/4)`: the median absolute deviation of normal noise times this is its standard deviation.
const SIGMA_PER_MAD: f64 = 1.482_602_218_505_602;

/// Usable points that a noise floor needs: two differences.
const MIN_USABLE: usize = 3;

/// Part of the window by which its half width is widened.
const WINDOW_SLACK: f64 = 1e-9;

/// Roundings of the largest coordinate by which the half width is widened.
const AXIS_ROUNDINGS: f64 = 8.0;

/// A noise floor of at most this many roundings of the median magnitude counts as zero.
const FLOOR_ROUNDINGS: f64 = 16.0;

/// The window and the threshold of [`deglitch`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Deglitch {
    window_x: f64,
    k_mad: f64,
    min_neighbours: usize,
}

impl Deglitch {
    /// A window of full width `window_x` in units of the axis, a threshold of `k_mad` scaled
    /// deviations, and the fewest usable neighbours of a point that is judged.
    ///
    /// # Errors
    /// The name of the argument that cannot be used, with its rule: `window_x` and `k_mad` have to be
    /// positive and finite, `min_neighbours` at least 2.
    pub fn new(window_x: f64, k_mad: f64, min_neighbours: usize) -> Result<Self, &'static str> {
        let positive = |v: f64| v.is_finite() && v > 0.0;
        if !positive(window_x) {
            Err("window_x must be positive and finite")
        } else if !positive(k_mad) {
            Err("k_mad must be positive and finite")
        } else if min_neighbours < 2 {
            Err("min_neighbours must be at least 2")
        } else {
            Ok(Deglitch {
                window_x,
                k_mad,
                min_neighbours,
            })
        }
    }
}

/// The glitches of one spectrum.
#[derive(Debug, Clone, PartialEq)]
pub struct Glitches {
    /// Positions of the flagged points, ascending.
    pub flagged: Vec<usize>,
    /// The noise floor of the spectrum.
    pub noise_floor: f64,
}

/// Why a spectrum cannot be searched for glitches.
#[derive(Debug, Clone, PartialEq)]
pub enum DeglitchError {
    /// Axis, values and mask have different lengths.
    ShapeMismatch {
        /// Points of the axis.
        axis: usize,
        /// Number of values.
        values: usize,
        /// Entries of the mask, if there is one.
        excluded: Option<usize>,
    },
    /// The axis has a single point or none.
    ShortAxis(usize),
    /// The coordinate at this position is not finite.
    AxisNotFinite(usize),
    /// The axis turns or repeats a value at this position.
    AxisNotMonotonic(usize),
    /// So many usable points, fewer than three.
    TooFewPoints(usize),
    /// The noise floor is zero but for rounding, so every point off its median would be flagged.
    ZeroNoiseFloor,
    /// The differences of the values are too large for a floating-point number.
    NoiseFloorOverflow,
}

impl DeglitchError {
    /// The kind of the error as a fixed name.
    pub fn kind(&self) -> &'static str {
        match self {
            DeglitchError::ShapeMismatch { .. } => "shape_mismatch",
            DeglitchError::ShortAxis(_)
            | DeglitchError::AxisNotFinite(_)
            | DeglitchError::AxisNotMonotonic(_) => "invalid_axis",
            DeglitchError::TooFewPoints(_) => "too_few_points",
            DeglitchError::ZeroNoiseFloor => "zero_noise_floor",
            DeglitchError::NoiseFloorOverflow => "noise_floor_overflow",
        }
    }
}

impl fmt::Display for DeglitchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DeglitchError::ShapeMismatch {
                axis,
                values,
                excluded,
            } => {
                write!(
                    f,
                    "the axis has {axis} points, but there are {values} values"
                )?;
                match excluded {
                    Some(n) => write!(f, " and a mask of {n}"),
                    None => Ok(()),
                }
            }
            DeglitchError::ShortAxis(n) => {
                write!(f, "the axis needs at least two points, it has {n}")
            }
            DeglitchError::AxisNotFinite(i) => write!(f, "the axis is not finite at index {i}"),
            DeglitchError::AxisNotMonotonic(i) => write!(
                f,
                "the axis is not strictly monotonic: it turns or repeats at index {i}"
            ),
            DeglitchError::TooFewPoints(n) => write!(
                f,
                "a noise floor needs at least three usable points, there are {n}"
            ),
            DeglitchError::ZeroNoiseFloor => write!(
                f,
                "the noise floor is zero, so every point off the median of its neighbours would be \
                 flagged"
            ),
            DeglitchError::NoiseFloorOverflow => write!(
                f,
                "the values are too large: the differences of neighbours overflow"
            ),
        }
    }
}

impl std::error::Error for DeglitchError {}

/// The median of `v`, which is reordered; the mean of the middle two for an even count. `v` is not
/// empty.
fn median(v: &mut [f64]) -> f64 {
    let half = v.len() / 2;
    let odd = v.len() % 2 == 1;
    let (below, &mut upper, _) = v.select_nth_unstable_by(half, f64::total_cmp);
    if odd {
        return upper;
    }
    let lower = below.iter().copied().max_by(f64::total_cmp);
    (lower.unwrap_or(upper) + upper) / 2.0
}

/// Replaces every value by its distance from `centre`.
fn distances(v: &mut [f64], centre: f64) {
    for x in v {
        *x = (*x - centre).abs();
    }
}

/// The sign of the steps of a strictly monotonic axis: 1 if it ascends, −1 if it descends.
fn direction(axis: &[f64]) -> Result<f64, DeglitchError> {
    if axis.len() < 2 {
        return Err(DeglitchError::ShortAxis(axis.len()));
    }
    if let Some(i) = axis.iter().position(|x| !x.is_finite()) {
        return Err(DeglitchError::AxisNotFinite(i));
    }
    let sign = if axis[1] > axis[0] { 1.0 } else { -1.0 };
    match axis.windows(2).position(|w| sign * w[1] <= sign * w[0]) {
        Some(i) => Err(DeglitchError::AxisNotMonotonic(i + 1)),
        None => Ok(sign),
    }
}

/// The noise of a spectrum from the differences of its consecutive usable values.
fn noise_floor(kept: &[f64]) -> Result<f64, DeglitchError> {
    let mut steps: Vec<f64> = kept.windows(2).map(|w| w[1] - w[0]).collect();
    let centre = median(&mut steps);
    distances(&mut steps, centre);
    let floor = SIGMA_PER_MAD * median(&mut steps) / 2.0_f64.sqrt();
    if !floor.is_finite() {
        return Err(DeglitchError::NoiseFloorOverflow);
    }
    // The lower of two middle magnitudes, so that a few huge glitches do not set the scale.
    let mut sizes: Vec<f64> = kept.iter().map(|y| y.abs()).collect();
    let middle = (sizes.len() - 1) / 2;
    let (_, &mut size, _) = sizes.select_nth_unstable_by(middle, f64::total_cmp);
    if floor <= FLOOR_ROUNDINGS * f64::EPSILON * size {
        return Err(DeglitchError::ZeroNoiseFloor);
    }
    Ok(floor)
}

/// The glitches of the spectrum `values` over `axis`; `excluded` marks points that do not count.
///
/// The axis ascends or descends, in steps of any size. See the [module](self) for the method.
///
/// # Errors
/// [`DeglitchError`] for arrays of different lengths, an axis that is not strictly monotonic and
/// finite, fewer than three usable points, and a noise floor that is zero or overflows; the
/// first of them in this order.
pub fn deglitch(
    axis: &[f64],
    values: &[f64],
    excluded: Option<&[bool]>,
    spec: &Deglitch,
) -> Result<Glitches, DeglitchError> {
    let n = axis.len();
    if values.len() != n || excluded.is_some_and(|m| m.len() != n) {
        return Err(DeglitchError::ShapeMismatch {
            axis: n,
            values: values.len(),
            excluded: excluded.map(<[bool]>::len),
        });
    }
    let sign = direction(axis)?;
    let usable: Vec<bool> = values
        .iter()
        .enumerate()
        .map(|(i, y)| y.is_finite() && !excluded.is_some_and(|m| m[i]))
        .collect();
    let kept: Vec<f64> = (0..n).filter(|&i| usable[i]).map(|i| values[i]).collect();
    if kept.len() < MIN_USABLE {
        return Err(DeglitchError::TooFewPoints(kept.len()));
    }
    let floor = noise_floor(&kept)?;

    let largest = axis[0].abs().max(axis[n - 1].abs());
    let half = spec.window_x / 2.0
        + WINDOW_SLACK * spec.window_x
        + AXIS_ROUNDINGS * f64::EPSILON * largest;
    // The window of a point is `first..last`; both ends only move on from point to point.
    let (mut first, mut last) = (0, 0);
    let mut near = Vec::new();
    let mut flagged = Vec::new();
    for i in 0..n {
        let x = sign * axis[i];
        while sign * axis[first] < x - half {
            first += 1;
        }
        while last < n && sign * axis[last] <= x + half {
            last += 1;
        }
        if !usable[i] {
            continue;
        }
        near.clear();
        near.extend(
            (first..last)
                .filter(|&j| j != i && usable[j])
                .map(|j| values[j]),
        );
        if near.len() < spec.min_neighbours {
            continue;
        }
        let centre = median(&mut near);
        distances(&mut near, centre);
        let scale = (SIGMA_PER_MAD * median(&mut near)).max(floor);
        if (values[i] - centre).abs() > spec.k_mad * scale {
            flagged.push(i);
        }
    }
    Ok(Glitches {
        flagged,
        noise_floor: floor,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis(n: usize) -> Vec<f64> {
        (0..n).map(|i| i as f64).collect()
    }

    /// Nine points worked out on paper: the differences have median 1 and median deviation 1,
    /// and point 4 has the neighbours 0, 1, 1, 0.
    #[test]
    fn a_spike_worked_out_on_paper() {
        let spec = |k| Deglitch::new(4.0, k, 3).expect("valid");
        let run = |height: f64, k| {
            let y = [0.0, 1.0, 0.0, 1.0, height, 1.0, 0.0, 1.0, 0.0];
            deglitch(&axis(9), &y, None, &spec(k)).expect("a noise floor")
        };
        let found = run(20.0, 6.0);
        assert_eq!(found.flagged, [4]);
        assert!((found.noise_floor - 1.482_602_218_505_602 / 2.0_f64.sqrt()).abs() < 1e-15);
        assert_eq!(run(7.3, 6.0).flagged, [4]);
        assert!(run(7.3, 7.0).flagged.is_empty());
        assert_eq!(run(6.2, 5.0).flagged, [4]);
        assert!(run(6.2, 6.0).flagged.is_empty());
    }

    #[test]
    fn a_descending_axis_gives_the_same_points() {
        let y = [0.0, 1.0, 0.0, 1.0, 20.0, 1.0, 0.0, 1.0, 0.0];
        let down: Vec<f64> = axis(9).iter().map(|x| 5.0 - x).collect();
        let spec = Deglitch::new(4.0, 6.0, 3).expect("valid");
        assert_eq!(
            deglitch(&down, &y, None, &spec),
            deglitch(&axis(9), &y, None, &spec)
        );
    }

    #[test]
    fn an_excluded_point_is_neither_flagged_nor_a_neighbour() {
        let y = [0.0, 1.0, 0.0, 1.0, 20.0, 1.0, 0.0, 1.0, 0.0];
        let mut out = [false; 9];
        out[4] = true;
        let spec = Deglitch::new(4.0, 6.0, 3).expect("valid");
        let found = deglitch(&axis(9), &y, Some(&out), &spec).expect("a noise floor");
        assert!(found.flagged.is_empty());
    }

    #[test]
    fn what_cannot_be_searched_is_an_error_with_a_reason() {
        let spec = Deglitch::new(4.0, 6.0, 3).expect("valid");
        let fail = |x: &[f64], y: &[f64], m: Option<&[bool]>| {
            deglitch(x, y, m, &spec).expect_err("not usable")
        };
        let y = [0.0, 1.0, 0.0, 1.0];
        let cases = [
            (fail(&axis(3), &y, None), "shape_mismatch", "3 points"),
            (
                fail(&axis(4), &y, Some(&[false; 5])),
                "shape_mismatch",
                "mask of 5",
            ),
            (fail(&[1.0], &[1.0], None), "invalid_axis", "two points"),
            (
                fail(&[0.0, 1.0, f64::NAN, 3.0], &y, None),
                "invalid_axis",
                "index 2",
            ),
            (
                fail(&[0.0, 1.0, 1.0, 3.0], &y, None),
                "invalid_axis",
                "index 2",
            ),
            (
                fail(&[3.0, 2.0, 1.0, 2.0], &y, None),
                "invalid_axis",
                "index 3",
            ),
            (
                fail(&axis(4), &y, Some(&[true, true, false, false])),
                "too_few_points",
                "there are 2",
            ),
            (fail(&axis(4), &[2.0; 4], None), "zero_noise_floor", "zero"),
            (
                fail(&axis(4), &[1.7e308, -1.7e308, 1.7e308, -1.7e308], None),
                "noise_floor_overflow",
                "overflow",
            ),
        ];
        for (error, kind, part) in cases {
            assert_eq!(error.kind(), kind);
            assert!(error.to_string().contains(part), "{error}");
        }
    }

    #[test]
    fn a_spec_out_of_range_is_refused_by_name() {
        for (window, k, count, name) in [
            (0.0, 6.0, 3, "window_x"),
            (f64::NAN, 6.0, 3, "window_x"),
            (1.0, f64::INFINITY, 3, "k_mad"),
            (1.0, 6.0, 1, "min_neighbours"),
        ] {
            let message = Deglitch::new(window, k, count).expect_err("out of range");
            assert!(message.starts_with(name), "{message}");
        }
    }
}
