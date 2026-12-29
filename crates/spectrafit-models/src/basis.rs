//! Backgrounds that are linear in every coefficient: Chebyshev polynomials of one and of two
//! coordinates and cubic B-splines.
//!
//! The curve is `Σ cₖ·φₖ(x)`. The functions `φₖ` depend on constants only, the ends of the
//! domain or the knots, which the caller gives and no fit varies. Every coefficient is thus
//! a linear column for variable projection.
//!
//! How many terms a kernel has follows from the parameters its node states ([`KernelArgs::terms`](crate::KernelArgs)).

use std::borrow::Cow;
use std::ops::{Add, Div, Mul, Sub};

use spectrafit_types::{CoreError, SpecErrorKind};

use crate::numdiff::largest_size;
use crate::reach::change;
use crate::{DerivativeRule, Model, Partials};

/// The error of a constant that cannot be used; the caller adds the node.
fn unusable(message: String) -> CoreError {
    CoreError::spec(SpecErrorKind::InvalidOption, message)
}

/// The problem with a domain `low..high`, whose ends are called `names`.
pub(crate) fn check_domain(names: [&str; 2], low: f64, high: f64) -> Result<(), CoreError> {
    let length = high - low;
    if length > 0.0 && length.is_finite() {
        return Ok(());
    }
    let [first, last] = names;
    Err(unusable(format!(
        "{first} = {low} must lie below {last} = {high}"
    )))
}

/// `x` on the domain `low..high`, −1 at its start and 1 at its end.
#[inline]
pub(crate) fn mapped(x: f64, low: f64, high: f64) -> f64 {
    ((x - low) - (high - x)) / (high - low)
}

/// `T₀(u)…T_{n−1}(u)`, the Chebyshev polynomials of the first kind.
#[inline]
pub(crate) fn chebyshev_columns(u: f64) -> impl Iterator<Item = f64> {
    let (mut now, mut next) = (1.0, u);
    std::iter::repeat_with(move || {
        let column = now;
        (now, next) = (next, 2.0 * u * next - now);
        column
    })
}

/// `T₀′(u)…`, which is `k·U_{k−1}(u)`.
#[inline]
pub(crate) fn chebyshev_slopes(u: f64) -> impl Iterator<Item = f64> {
    let (mut now, mut next) = (0.0, 1.0);
    let mut order = 0.0;
    std::iter::repeat_with(move || {
        let slope = order * now;
        order += 1.0;
        (now, next) = (next, 2.0 * u * next - now);
        slope
    })
}

/// Chebyshev series on a fixed domain.
///
/// `f(x) = Σ cₖ·Tₖ(u)`, `u = (2x − x_min − x_max)/(x_max − x_min)`
///
/// Parameters (in order): `[c0 … c{n−1}, x_min, x_max]`. Outside the domain the polynomial goes on.
#[derive(Debug, Clone, Copy)]
pub struct Chebyshev {
    terms: usize,
}

impl Chebyshev {
    /// A series of `terms` coefficients, at least one.
    #[must_use]
    pub fn new(terms: usize) -> Self {
        Self {
            terms: terms.max(1),
        }
    }
}

impl Model for Chebyshev {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (c, domain) = params.split_at(self.terms);
        let u = mapped(x[0], domain[0], domain[1]);
        c.iter().zip(chebyshev_columns(u)).map(|(c, t)| c * t).sum()
    }

    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (c, domain) = params.split_at(self.terms);
        let u = mapped(x[0], domain[0], domain[1]);
        for (k, column) in chebyshev_columns(u).take(self.terms).enumerate() {
            out.set(k, || column);
        }
        let length = domain[1] - domain[0];
        let by_u = || -> f64 { c.iter().zip(chebyshev_slopes(u)).map(|(c, s)| c * s).sum() };
        out.set(self.terms, || by_u() * (u - 1.0) / length);
        out.set(self.terms + 1, || -by_u() * (u + 1.0) / length);
    }

    /// The last polynomial changes over the domain divided by the square of its order.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let (c, domain) = params.split_at(self.terms);
        let order = (self.terms - 1).max(1) as f64;
        let mut scales = vec![largest_size(c); self.terms];
        scales.extend([(domain[1] - domain[0]).abs() / (order * order); 2]);
        scales
    }

    fn linear_reach(&self, params: &[f64], axis: &[f64]) -> Vec<Option<f64>> {
        let u = axis
            .iter()
            .map(|x| mapped(*x, params[self.terms], params[self.terms + 1]));
        reaches(self.terms, 2, u.map(chebyshev_columns))
    }

    fn check(&self, _coords: &[f64], params: &[f64]) -> Result<(), CoreError> {
        check_domain(
            ["x_min", "x_max"],
            params[self.terms],
            params[self.terms + 1],
        )
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn varpro_columns(&self) -> Option<Vec<usize>> {
        Some((0..self.terms).collect())
    }

    fn param_names(&self) -> Vec<Cow<'static, str>> {
        let ends = ["x_min", "x_max"].map(Cow::from);
        numbered("c", self.terms).chain(ends).collect()
    }
}

/// `prefix0…prefix{n−1}`.
fn numbered(prefix: &'static str, n: usize) -> impl Iterator<Item = Cow<'static, str>> {
    (0..n).map(move |i| Cow::from(format!("{prefix}{i}")))
}

/// The reach of `terms` coefficients, followed by `constants` parameters without one: how far each column
/// changes over the points, whose columns are `rows`. A constant column reaches 1.
pub(crate) fn reaches<R: Iterator<Item = f64>>(
    terms: usize,
    constants: usize,
    rows: impl Iterator<Item = R>,
) -> Vec<Option<f64>> {
    let mut columns = vec![Vec::new(); terms];
    for row in rows {
        columns.iter_mut().zip(row).for_each(|(c, v)| c.push(v));
    }
    let reach = columns.iter().enumerate().map(|(k, column)| {
        let whole = if k == 0 && column.iter().all(|v| *v == 1.0) {
            1.0
        } else {
            change(column.iter().copied())
        };
        Some(whole)
    });
    reach.chain(std::iter::repeat_n(None, constants)).collect()
}

/// A value and its derivative along one direction.
#[derive(Clone, Copy)]
struct Dual(f64, f64);

impl Add for Dual {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1)
    }
}
impl Sub for Dual {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0, self.1 - o.1)
    }
}
impl Mul for Dual {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0, self.1 * o.0 + self.0 * o.1)
    }
}
impl Div for Dual {
    type Output = Self;
    fn div(self, o: Self) -> Self {
        let value = self.0 / o.0;
        Self(value, (self.1 - value * o.1) / o.0)
    }
}

/// The four cubic B-splines that are not 0 between the knots `near[2]` and `near[3]`, by the recurrence of
/// Cox and de Boor in the triangular form that adds no more than it has to: their sum is 1 to
/// rounding.
#[inline]
fn four_splines<T>(x: T, near: [T; 6], zero: T, one: T) -> [T; 4]
where
    T: Copy + Add<Output = T> + Sub<Output = T> + Mul<Output = T> + Div<Output = T>,
{
    let mut n = [one, zero, zero, zero];
    for degree in 1..4 {
        let mut saved = zero;
        for r in 0..degree {
            let after = near[3 + r] - x;
            let before = x - near[3 + r - degree];
            let part = n[r] / (after + before);
            n[r] = saved + after * part;
            saved = before * part;
        }
        n[degree] = saved;
    }
    n
}

/// Cubic spline with fixed knots, as a sum of B-splines.
///
/// `f(x) = Σ cᵢ·Bᵢ(x)` with the knots `t0 < t1 < …`, of which the first and the last count four times, so
/// that the curve starts at the first coefficient and ends at the last. `m` knots make `m + 2`
/// coefficients. The `Bᵢ` add up to 1. Outside the knots the cubic of the first or last interval goes
/// on, as in `scipy.interpolate.BSpline`.
///
/// Parameters (in order): `[c0 … c{m+1}, t0 … t{m−1}]`
#[derive(Debug, Clone, Copy)]
pub struct BSpline {
    knots: usize,
}

impl BSpline {
    /// A spline with `knots` knots, at least two.
    #[must_use]
    pub fn new(knots: usize) -> Self {
        Self {
            knots: knots.max(2),
        }
    }

    fn terms(self) -> usize {
        self.knots + 2
    }

    /// The interval of `x`, which is also the first of the four splines that are not 0 there, and
    /// the positions of the six knots around it.
    fn place(self, x: f64, knots: &[f64]) -> (usize, [usize; 6]) {
        let before = knots.partition_point(|t| *t <= x);
        let interval = before.saturating_sub(1).min(self.knots - 2);
        let near = std::array::from_fn(|j| (interval + j).saturating_sub(2).min(self.knots - 1));
        (interval, near)
    }

    fn splines(self, x: f64, knots: &[f64]) -> (usize, [f64; 4]) {
        let (first, near) = self.place(x, knots);
        (first, four_splines(x, near.map(|j| knots[j]), 0.0, 1.0))
    }
}

impl Model for BSpline {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let (c, knots) = params.split_at(self.terms());
        let (first, splines) = self.splines(x[0], knots);
        c[first..].iter().zip(splines).map(|(c, b)| c * b).sum()
    }

    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (c, knots) = params.split_at(self.terms());
        let (first, splines) = self.splines(x[0], knots);
        for i in 0..self.terms() {
            let spline = i.checked_sub(first).and_then(|i| splines.get(i));
            out.set(i, || spline.copied().unwrap_or(0.0));
        }
        let (first, near) = self.place(x[0], knots);
        for t in 0..self.knots {
            out.set(self.terms() + t, || {
                let moving = near.map(|j| Dual(knots[j], if j == t { 1.0 } else { 0.0 }));
                let (zero, one) = (Dual(0.0, 0.0), Dual(1.0, 0.0));
                let splines = four_splines(Dual(x[0], 0.0), moving, zero, one);
                c[first..].iter().zip(splines).map(|(c, b)| c * b.1).sum()
            });
        }
    }

    /// The curve changes over the distance to the next knot.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let (c, knots) = params.split_at(self.terms());
        let step = |i: usize| knots.get(i + 1).map_or(f64::INFINITY, |t| t - knots[i]);
        let near = |i: usize| step(i).min(i.checked_sub(1).map_or(f64::INFINITY, step));
        let mut scales = vec![largest_size(c); c.len()];
        scales.extend((0..self.knots).map(near));
        scales
    }

    fn linear_reach(&self, params: &[f64], axis: &[f64]) -> Vec<Option<f64>> {
        let terms = self.terms();
        let rows = axis.iter().map(|x| {
            let (first, splines) = self.splines(*x, &params[terms..]);
            let after = std::iter::repeat(0.0);
            std::iter::repeat_n(0.0, first).chain(splines).chain(after)
        });
        reaches(terms, self.knots, rows)
    }

    fn check(&self, _coords: &[f64], params: &[f64]) -> Result<(), CoreError> {
        let knots = &params[self.terms()..];
        let step = |i: usize| knots[i + 1] - knots[i];
        let bad = (0..self.knots - 1).find(|&i| !(step(i) > 0.0 && step(i).is_finite()));
        bad.map_or(Ok(()), |i| {
            let (low, high) = (knots[i], knots[i + 1]);
            Err(unusable(format!(
                "the knots must increase: t{i} = {low} and t{} = {high}",
                i + 1
            )))
        })
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn varpro_columns(&self) -> Option<Vec<usize>> {
        Some((0..self.terms()).collect())
    }

    fn param_names(&self) -> Vec<Cow<'static, str>> {
        let coefficients = numbered("c", self.terms());
        coefficients.chain(numbered("t", self.knots)).collect()
    }
}

/// Orders in `x` and `y` of the terms of [`Poly2D`], by their sum and with the power of `y` rising: the order of
/// `1, x, y, x², xy, y², x³, x²y, xy², y³`.
const SURFACE: [(usize, usize); 10] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (2, 0),
    (1, 1),
    (0, 2),
    (3, 0),
    (2, 1),
    (1, 2),
    (0, 3),
];

/// The names of the coefficients of [`Poly2D`] in the order of [`SURFACE`], and of its constants.
const SURFACE_NAMES: [&str; 14] = [
    "c_0_0", "c_1_0", "c_0_1", "c_2_0", "c_1_1", "c_0_2", "c_3_0", "c_2_1", "c_1_2", "c_0_3",
    "x_min", "x_max", "y_min", "y_max",
];

/// Cubic polynomial surface on a fixed rectangle, in Chebyshev polynomials of each coordinate.
///
/// `f(x, y) = Σ_{i+j ≤ 3} c_i_j·Tᵢ(u)·Tⱼ(v)` with `u` and `v` from −1 to 1 along the two sides.
///
/// Every polynomial of total order 3 is of this form. Unlike its powers the terms are
/// almost independent of each other wherever the rectangle lies. Outside it the polynomial goes on.
///
/// Parameters (in order): `[c_0_0, c_1_0, c_0_1, c_2_0, c_1_1, c_0_2, c_3_0, c_2_1, c_1_2, c_0_3,
/// x_min, x_max, y_min, y_max]`
#[derive(Debug, Clone, Copy)]
pub struct Poly2D;

impl Poly2D {
    fn columns(x: &[f64], domain: &[f64]) -> [[f64; 4]; 2] {
        [0, 1].map(|axis| {
            let u = mapped(x[axis], domain[2 * axis], domain[2 * axis + 1]);
            four(chebyshev_columns(u))
        })
    }
}

/// The first four of `values`, 0 where there is none.
fn four(mut values: impl Iterator<Item = f64>) -> [f64; 4] {
    std::array::from_fn(|_| values.next().unwrap_or(0.0))
}

impl Model for Poly2D {
    fn eval(&self, x: &[f64], params: &[f64]) -> f64 {
        let [tx, ty] = Self::columns(x, &params[SURFACE.len()..]);
        let terms = params.iter().zip(SURFACE);
        terms.map(|(c, (i, j))| c * tx[i] * ty[j]).sum()
    }

    fn jacobian_into(&self, x: &[f64], params: &[f64], out: &mut Partials<'_>) {
        let (c, domain) = params.split_at(SURFACE.len());
        let [tx, ty] = Self::columns(x, domain);
        for (k, (i, j)) in SURFACE.into_iter().enumerate() {
            out.set(k, || tx[i] * ty[j]);
        }
        for axis in [0, 1] {
            let (low, high) = (domain[2 * axis], domain[2 * axis + 1]);
            let u = mapped(x[axis], low, high);
            let by_u = || -> f64 {
                let slopes = four(chebyshev_slopes(u));
                let term = |(c, (i, j)): (&f64, (usize, usize))| match axis {
                    0 => c * slopes[i] * ty[j],
                    _ => c * tx[i] * slopes[j],
                };
                c.iter().zip(SURFACE).map(term).sum::<f64>() / (high - low)
            };
            let first = SURFACE.len() + 2 * axis;
            out.set(first, || by_u() * (u - 1.0));
            out.set(first + 1, || -by_u() * (u + 1.0));
        }
    }

    /// The polynomials of order 3 change over the side divided by 9.
    fn feature_scales(&self, params: &[f64]) -> Vec<f64> {
        let (c, domain) = params.split_at(SURFACE.len());
        let mut scales = vec![largest_size(c); c.len()];
        for side in domain.chunks_exact(2) {
            scales.extend([(side[1] - side[0]).abs() / 9.0; 2]);
        }
        scales
    }

    /// The first term is a constant, every other one runs from −1 to 1 on the rectangle.
    fn linear_reach(&self, _params: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
        let mut reach = vec![Some(2.0); SURFACE.len()];
        reach[0] = Some(1.0);
        reach.extend([None; 4]);
        reach
    }

    fn check(&self, _coords: &[f64], params: &[f64]) -> Result<(), CoreError> {
        let domain = &params[SURFACE.len()..];
        check_domain(["x_min", "x_max"], domain[0], domain[1])?;
        check_domain(["y_min", "y_max"], domain[2], domain[3])
    }

    fn derivative_rule(&self) -> DerivativeRule {
        DerivativeRule::Exact
    }

    fn param_names(&self) -> Vec<Cow<'static, str>> {
        SURFACE_NAMES.map(Cow::from).to_vec()
    }

    fn n_dims(&self) -> usize {
        2
    }
}
