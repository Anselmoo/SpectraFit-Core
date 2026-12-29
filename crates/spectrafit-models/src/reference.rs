//! A curve known at points, and the kernel that scales and moves it.
//!
//! Between its points the curve is the piecewise cubic Hermite interpolant of Fritsch and Butland:
//! the slope at a point is a weighted harmonic mean of the slopes of the two intervals beside it, and
//! 0 where these differ in sign. It has no overshoot between the points, and its
//! first derivative is continuous, so that the curve can be moved by a fitted shift.
//!
//! References:
//! - F. N. Fritsch, J. Butland, "A method for constructing local monotone piecewise cubic
//!   interpolants", SIAM J. Sci. Stat. Comput. 5(2), 300-304, 1984.
//! - The three-point slope at the two ends: C. Moler, *Numerical Computing with MATLAB*, SIAM 2004,
//!   section 3.6, as in `scipy.interpolate.PchipInterpolator`.

use std::sync::{Arc, LazyLock};

use spectrafit_types::{CoreError, SpecErrorKind, TableSpec};

use crate::numdiff::size_or;
use crate::partials::for_rows;
use crate::reach::change;
use crate::{Break, DerivativeRule, Model, Partials, Tangent};

/// How far, in units of the rounding of `x − shift`, a position may lie outside the table: a point
/// on its edge is inside whatever the shift.
const EDGE_ROUNDING: f64 = 4.0 * f64::EPSILON;

/// A curve known at points, ready to be evaluated.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    x: Vec<f64>,
    y: Vec<f64>,
    /// The slope at every point.
    slope: Vec<f64>,
    extrapolate: bool,
}

impl Table {
    /// The interpolant through the points of `spec`.
    ///
    /// # Errors
    /// [`CoreError::Spec`] with kind [`SpecErrorKind::InvalidTable`] for fewer than two points, a
    /// different number of positions and values, a number that is not finite, positions that
    /// do not increase, and values so far apart that a slope overflows.
    pub fn new(spec: &TableSpec) -> Result<Self, CoreError> {
        let invalid = |message: String| Err(CoreError::spec(SpecErrorKind::InvalidTable, message));
        let (x, y) = (&spec.x, &spec.y);
        if x.len() != y.len() {
            return invalid(format!(
                "the table has {} positions and {} values",
                x.len(),
                y.len()
            ));
        }
        if x.len() < 2 {
            return invalid(format!(
                "the table needs two points or more, it has {}",
                x.len()
            ));
        }
        for (name, column) in [("x", x), ("y", y)] {
            if let Some(i) = column.iter().position(|v| !v.is_finite()) {
                return invalid(format!(
                    "the table is not finite: {name}[{i}] = {}",
                    column[i]
                ));
            }
        }
        if let Some(i) = x.windows(2).position(|w| w[0] >= w[1]) {
            return invalid(format!(
                "the positions of the table must increase: x[{}] = {} follows {}",
                i + 1,
                x[i + 1],
                x[i]
            ));
        }
        let slope = slopes(x, y);
        if let Some(i) = slope.iter().position(|d| !d.is_finite()) {
            return invalid(format!(
                "the slope of the table at x[{i}] = {} overflows",
                x[i]
            ));
        }
        Ok(Self {
            x: x.clone(),
            y: y.clone(),
            slope,
            extrapolate: spec.extrapolate,
        })
    }

    /// The first and the last position.
    #[must_use]
    pub fn range(&self) -> (f64, f64) {
        (self.x[0], self.x[self.x.len() - 1])
    }

    /// Whether the curve goes on outside [`range`](Self::range).
    #[must_use]
    pub fn extrapolates(&self) -> bool {
        self.extrapolate
    }

    /// The interval that holds `u`, the first or last one for a `u` outside. `near` is where
    /// the search starts: points in order find theirs in a step or two.
    #[inline]
    fn interval(&self, u: f64, near: usize) -> usize {
        let last = self.x.len() - 2;
        let holds = |k: usize| self.x[k] <= u && u < self.x[k + 1];
        for k in near..=(near + 1).min(last) {
            if holds(k) {
                return k;
            }
        }
        self.x
            .partition_point(|x| *x <= u)
            .saturating_sub(1)
            .min(last)
    }

    /// The value and the slope at `u` in the interval `k`.
    #[inline]
    fn at(&self, u: f64, k: usize) -> (f64, f64) {
        let (y0, y1) = (self.y[k], self.y[k + 1]);
        let (d0, d1) = (self.slope[k], self.slope[k + 1]);
        if u == self.x[k + 1] {
            return (y1, d1);
        }
        let h = self.x[k + 1] - self.x[k];
        let t = u - self.x[k];
        let chord = (y1 - y0) / h;
        let c = (3.0 * chord - 2.0 * d0 - d1) / h;
        let b = (d0 - 2.0 * chord + d1) / h / h;
        (
            y0 + t * (d0 + t * (c + t * b)),
            d0 + t * (2.0 * c + 3.0 * t * b),
        )
    }

    /// The value at `u`; outside the table that of the cubic of the first or last interval.
    #[must_use]
    pub fn value(&self, u: f64) -> f64 {
        self.at(u, self.interval(u, 0)).0
    }

    /// The first of `xs` whose position `x − shift` lies outside a table that does not go on there.
    fn first_outside(&self, xs: &[f64], shift: f64) -> Option<usize> {
        if self.extrapolate {
            return None;
        }
        let (low, high) = self.range();
        let size = low.abs().max(high.abs()).max(shift.abs());
        xs.iter().position(|&x| {
            let (u, slack) = (x - shift, EDGE_ROUNDING * size.max(x.abs()));
            u < low - slack || u > high + slack
        })
    }

    /// The largest distance along `x` over which the curve can change by its whole height.
    fn length(&self) -> f64 {
        let steepest = self.slope.iter().fold(0.0_f64, |m, d| m.max(d.abs()));
        let (low, high) = self.range();
        let length = change(self.y.iter().copied()) / steepest;
        if length.is_finite() && length > 0.0 {
            length.min(high - low)
        } else {
            high - low
        }
    }
}

/// The slope at every point.
fn slopes(x: &[f64], y: &[f64]) -> Vec<f64> {
    let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let chord: Vec<f64> = y
        .windows(2)
        .zip(&h)
        .map(|(w, h)| (w[1] - w[0]) / h)
        .collect();
    if let [only] = chord[..] {
        return vec![only; 2];
    }
    let last = h.len() - 1;
    let mut slope = Vec::with_capacity(x.len());
    slope.push(end_slope(h[0], h[1], chord[0], chord[1]));
    for k in 1..h.len() {
        let (before, after) = (chord[k - 1], chord[k]);
        // Not by the sign of the product, which can underflow.
        slope.push(
            if (before > 0.0 && after > 0.0) || (before < 0.0 && after < 0.0) {
                let (w1, w2) = (2.0 * h[k] + h[k - 1], h[k] + 2.0 * h[k - 1]);
                (w1 + w2) / (w1 / before + w2 / after)
            } else {
                0.0
            },
        );
    }
    slope.push(end_slope(
        h[last],
        h[last - 1],
        chord[last],
        chord[last - 1],
    ));
    slope
}

/// The slope at an end: that of the parabola through the three points there, cut so that the
/// curve keeps the shape of the points. `h0` and `chord0` belong to the interval at the end.
fn end_slope(h0: f64, h1: f64, chord0: f64, chord1: f64) -> f64 {
    let slope = ((2.0 * h0 + h1) * chord0 - h0 * chord1) / (h0 + h1);
    let sign = |v: f64| if v == 0.0 { 0.0 } else { v.signum() };
    if sign(slope) != sign(chord0) {
        0.0
    } else if sign(chord0) != sign(chord1) && slope.abs() > 3.0 * chord0.abs() {
        3.0 * chord0
    } else {
        slope
    }
}

/// The table of a kernel built by its name alone, for tests that go through every kernel: a
/// peak of height 1 at 0, twice as wide to high `x`, and 0 from 12 on, where it goes on as 0. A node of a
/// graph never gets it.
static EXAMPLE: LazyLock<Arc<Table>> = LazyLock::new(|| {
    let x: Vec<f64> = (-28..=28).map(|i| 0.5 * f64::from(i)).collect();
    let peak = |x: &f64| {
        let u = if *x > 0.0 { 0.5 * x } else { *x };
        if x.abs() < 12.0 {
            (-0.5 * u * u).exp()
        } else {
            0.0
        }
    };
    let y: Vec<f64> = x.iter().map(peak).collect();
    let slope = slopes(&x, &y);
    Arc::new(Table {
        x,
        y,
        slope,
        extrapolate: true,
    })
});

/// A measured curve, scaled and moved.
///
/// ```text
/// f(x) = A · R(x − shift)
/// ```
///
/// Parameters (in order): `[amplitude, shift]`
///
/// - `amplitude`: the factor on the curve `R`.
/// - `shift`: how far the curve is moved to high `x`.
///
/// The slope of `R` is continuous and its curvature is not, so a fitted shift converges as for any
/// smooth line. A point whose position `x − shift` lies outside the table is an error,
/// [`CoreError::OutOfTable`], unless the table says that it goes on there.
#[derive(Debug, Clone)]
pub struct Reference {
    table: Arc<Table>,
}

impl Reference {
    /// The kernel of `table`.
    #[must_use]
    pub fn new(table: Arc<Table>) -> Self {
        Self { table }
    }

    /// The kernel of a built-in example curve.
    #[must_use]
    pub fn example() -> Self {
        Self::new(Arc::clone(&EXAMPLE))
    }

    /// The kernel of `table`, that of the example curve without one.
    #[must_use]
    pub fn or_example(table: Option<&Arc<Table>>) -> Self {
        table.map_or_else(Self::example, |table| Self::new(Arc::clone(table)))
    }
}

impl Model for Reference {
    #[inline]
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        params[0] * self.table.value(x[0] - params[1])
    }

    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let u = x[0] - params[1];
        let (value, slope) = self.table.at(u, self.table.interval(u, 0));
        out.set(0, || value);
        out.set(1, || -params[0] * slope);
    }

    fn eval_slice_into(&self, xs: &[f64], params: &[f64], out: &mut [f64]) {
        let mut k = 0;
        for (x, slot) in xs.iter().zip(out) {
            let u = x - params[1];
            k = self.table.interval(u, k);
            *slot = params[0] * self.table.at(u, k).0;
        }
    }

    fn jac_slice_into(&self, xs: &[f64], params: &[f64], tangents: &[Tangent], out: &mut [f64]) {
        let mut k = 0;
        for_rows::<2, _>(xs.iter(), tangents, out, |x, row| {
            let u = x - params[1];
            k = self.table.interval(u, k);
            let (value, slope) = self.table.at(u, k);
            row.set(0, || value);
            row.set(1, || -params[0] * slope);
        });
    }

    fn check(&self, coords: &[f64], params: &[f64]) -> Result<(), CoreError> {
        match self.table.first_outside(coords, params[1]) {
            None => Ok(()),
            Some(index) => {
                let (low, high) = self.table.range();
                Err(CoreError::OutOfTable {
                    index,
                    dataset: None,
                    node: None,
                    x: coords[index],
                    position: coords[index] - params[1],
                    low,
                    high,
                    by_operator: false,
                })
            }
        }
    }

    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        vec![size_or(params[0], 1.0), self.table.length()]
    }

    /// The change of the curve over its table, or its value for a table of one constant.
    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        let height = change(self.table.y.iter().copied());
        let reach = if height > 0.0 {
            height
        } else {
            size_or(self.table.y[0], 1.0)
        };
        vec![Some(reach), None]
    }

    /// The slope is continuous. Its derivative is not: a free `shift` has a kink at every point.
    fn breaks(&self, params: &[f64], moves: &[bool]) -> Vec<Break> {
        let points = self.table.x.iter().filter(|_| moves[1]);
        points.map(|x| Break::plain(x + params[1])).collect()
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn varpro_columns(&self) -> Option<Vec<usize>> {
        Some(vec![0])
    }

    fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
        vec!["amplitude".into(), "shift".into()]
    }
}
