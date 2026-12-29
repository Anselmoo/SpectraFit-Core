//! The shift at which a curve fits a spectrum best, over a whole range of shifts.
//!
//! # The criterion
//! For points `(xᵢ, yᵢ)` with the weights `wᵢ = 1/σᵢ²` and the curve `R`, every shift `s` has the residual sum
//!
//! ```text
//! χ²(s) = min over a, b of  Σᵢ wᵢ (yᵢ − a − b·R(xᵢ − s))²
//! ```
//!
//! with `a` and `b` as far as the model leaves them free ([`Linear`]). It is a quadratic form in
//! `a` and `b` whose coefficients are the sums `Σ w r`, `Σ w r²` and `Σ w y r` with
//! `rᵢ = R(xᵢ − s)` ([`Sums`]), so the minimum has a closed form ([`Linear::best`]).
//! Every used point counts at every shift, with the value the model gives it there, also outside a table that goes
//! on. The number of terms is therefore the same at all shifts, and one that takes most of the spectrum off
//! the table gains nothing by it.
//!
//! # The steps
//! `χ²(s)` changes with `s` only as the curve does, so its steps are set by the curve, not by
//! the spectrum ([`Search::resolution`]). The three sums at all shifts are correlations and come from one Fourier transform
//! each: the weights are put on an equally spaced grid, those of a point between two places of the grid
//! on both in proportion. That interpolates the curve, never the spectrum: a gap has no weight.
//!
//! # A few very precise points
//! Points with a σ far below that of the others make the minima of `χ²(s)` as much narrower, down to a
//! small part of a step, and the grid then misses them. Where a few points outweigh all others, the scan
//! therefore caps the weights at that of the [`SHARED_TOP`]th most precise point ([`Points::capped`]). That can
//! only lower the sum at any shift:
//!
//! ```text
//! capped χ²(s) ≤ χ²(s)
//! ```
//!
//! Each low minimum of the scan is followed to its bottom with the true weights and the points as they
//! are ([`bottom`]). After that only a shift whose capped sum is no more than the smallest true one can still be
//! better, and each of these is followed too. Between two places of the grid the scan interpolates the curve, which can
//! raise its sum above the capped one: with dozens of similar lines the right shift was left out in rare cases.

use std::sync::{Mutex, PoisonError};

use realfft::num_complex::Complex;
use realfft::RealFftPlanner;
use spectrafit_models::reference::{Reference, Table};
use spectrafit_models::Model;

/// The share of the points that must lie on a table that goes on outside.
const LEAST_OVERLAP: f64 = 0.5;

/// The part of its height by which the curve may change over one step of the search.
const CHANGE_PER_STEP: f64 = 0.125;

/// The longest grid of a search by Fourier transform. It takes about 100 MB on each thread.
pub(super) const LONGEST_GRID: f64 = (1u32 << 20) as f64;

/// The most values of the curve a search without a grid may take.
const DIRECT_VALUES: f64 = (1u32 << 23) as f64;

/// The most values of the curve that following the shifts left open by capped weights may take.
const OPEN_VALUES: f64 = (1u32 << 25) as f64;

/// The most places that are followed for them. With few points the values alone would allow a hundred
/// thousand and more, each with a cost of its own; from 137 points on [`OPEN_VALUES`] is the lower limit.
const MOST_OPEN: f64 = (1u32 << 13) as f64;

/// The ratio of the largest weight to the typical one from which rounding in a Fourier transform can hide
/// the other points.
const WIDE_WEIGHTS: f64 = 1e8;

/// How many points at least have the largest weight in the scan. So many cannot all be satisfied at a wrong
/// shift by the few parameters besides it, and the minima are as wide as those of points with one σ.
const SHARED_TOP: usize = 16;

/// How many heights of the curve its continuation may lie away from it.
const FAR_OFF: f64 = 1e3;

/// The rounding of a mean square of the curve from a Fourier transform, in squares of its height.
const TRANSFORM_ROUNDING: f64 = 1e-10;

/// The most minima of the scan that are followed whatever the others give.
const MOST_MINIMA: usize = 16;

/// How many times following one minimum evaluates the curve, about.
const VALUES_PER_MINIMUM: f64 = 30.0;

/// How closely the bottom of a minimum is found, in steps.
const CLOSEST: f64 = 1e-8;

/// How much worse than the best a minimum may look on the grid and still be compared, as a part
/// of what the curve explains there.
const CLOSE: f64 = 0.25;

/// What the model leaves free besides the shift.
pub(super) struct Linear {
    /// The bounds of the factor `b`, equal for a fixed one.
    pub(super) slope: (f64, f64),
    /// The bounds of the constant `a`, equal for a fixed one.
    pub(super) constant: (f64, f64),
}

/// The best fit at one shift.
#[derive(Clone, Copy)]
struct Best {
    chi2: f64,
    slope: f64,
}

impl Best {
    /// A shift that is not to be taken.
    const NONE: Self = Self {
        chi2: f64::INFINITY,
        slope: f64::NAN,
    };
}

/// What the fit at one shift needs of the curve `r` over the points; the spectrum counts from its weighted mean.
#[derive(Clone, Copy)]
struct Sums {
    /// `Σ w r / Σ w`
    level: f64,
    /// `Σ w (r − level)²`
    spread: f64,
    /// `Σ w y r`
    across: f64,
    /// The size of `Σ w r²` that rounding alone can give; a curve that has no more is flat.
    rounding: f64,
}

impl Linear {
    /// The smallest residual sum over `a` and `b` in their bounds.
    ///
    /// The form is convex, so `b` is the free minimum clamped to its bounds, and where the `a` that
    /// belongs to it is out of bounds, the minimum has `a` on the bound nearest to it.
    /// A slope of 0, and a free one where the curve is flat over the points, is no fit.
    fn best(&self, sums: Sums, points: &Points) -> Best {
        let (weight, level) = (points.total, sums.level);
        let (lowest, highest) = self.slope;
        // `across`: Σ w r y over what the constant leaves, `along`: Σ w r² over it.
        let slope = |across: f64, along: f64| {
            if lowest == highest {
                lowest
            } else if along > sums.rounding {
                (across / along).max(lowest).min(highest)
            } else {
                f64::NAN
            }
        };
        let mut b = slope(sums.across, sums.spread);
        let free = points.mean - b * level;
        let a = free.max(self.constant.0).min(self.constant.1);
        let mut beside = 0.0;
        if a != free {
            let above = points.mean - a;
            let across = sums.across + weight * above * level;
            b = slope(across, sums.spread + weight * level * level);
            beside = above - b * level;
        }
        let chi2 =
            points.yy - 2.0 * b * sums.across + b * b * sums.spread + weight * beside * beside;
        if b == 0.0 || !chi2.is_finite() {
            return Best::NONE;
        }
        Best { chi2, slope: b }
    }

    /// The residual sum of the constant alone.
    fn without_curve(&self, points: &Points) -> f64 {
        let beside = points.mean - points.mean.max(self.constant.0).min(self.constant.1);
        points.yy + points.total * beside * beside
    }
}

/// The used points of a spectrum in rising order.
pub(super) struct Points {
    x: Vec<f64>,
    /// Counted from the weighted mean.
    y: Vec<f64>,
    /// 1/σ², in units of the largest.
    weight: Vec<f64>,
    /// `Σ w`
    total: f64,
    /// `Σ w y / Σ w`
    mean: f64,
    /// `Σ w y²`, counted from the mean.
    yy: f64,
    /// The median distance of two neighbours.
    spacing: f64,
    /// The largest weight over the median one.
    contrast: f64,
}

/// The median of `values`, which is not empty.
fn median(mut values: Vec<f64>) -> f64 {
    let middle = values.len() / 2;
    *values.select_nth_unstable_by(middle, f64::total_cmp).1
}

impl Points {
    /// The points `(x, y, σ)`. `None` for fewer than three, a value that is not finite, a σ that is
    /// not above 0, positions that are all the same, and a constant spectrum.
    pub(super) fn of(mut points: Vec<(f64, f64, f64)>) -> Option<Self> {
        let sound = |&(x, y, s): &(f64, f64, f64)| {
            x.is_finite() && y.is_finite() && s.is_finite() && s > 0.0
        };
        if points.len() < 3 || !points.iter().all(sound) {
            return None;
        }
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        let smallest = points.iter().fold(f64::INFINITY, |m, p| m.min(p.2));
        let x: Vec<f64> = points.iter().map(|p| p.0).collect();
        let weight: Vec<f64> = points.iter().map(|p| (smallest / p.2).powi(2)).collect();
        let y: Vec<f64> = points.iter().map(|p| p.1).collect();
        Self::weighted(x, y, weight)
    }

    /// The points `x`, `y` in rising order with their weights.
    fn weighted(x: Vec<f64>, mut y: Vec<f64>, weight: Vec<f64>) -> Option<Self> {
        let total: f64 = weight.iter().sum();
        let mean = y.iter().zip(&weight).map(|(y, w)| w * y).sum::<f64>() / total;
        y.iter_mut().for_each(|y| *y -= mean);
        let yy: f64 = y.iter().zip(&weight).map(|(y, w)| w * y * y).sum();
        let rounding = 8.0 * f64::EPSILON * mean.abs();
        let constant = yy <= total * rounding * rounding;
        if constant || !yy.is_finite() || x[0] >= x[x.len() - 1] {
            return None;
        }
        Some(Self {
            spacing: median(x.windows(2).map(|w| w[1] - w[0]).collect()),
            contrast: weight.iter().copied().fold(0.0, f64::max) / median(weight.clone()),
            x,
            y,
            weight,
            total,
            mean,
            yy,
        })
    }

    /// The points with no weight above that of the [`SHARED_TOP`]th heaviest, or of half of them where they are few.
    ///
    /// `None` unless that takes away more than half of all weight, and for a spectrum that is constant without it:
    /// a smaller excess makes a minimum narrower by a factor of about √2 at most, which the scan still sees.
    fn capped(&self) -> Option<Self> {
        let top = SHARED_TOP.min(self.x.len().div_ceil(2));
        let mut weights = self.weight.clone();
        let (_, limit, _) = weights.select_nth_unstable_by(top - 1, |a, b| b.total_cmp(a));
        let limit = *limit;
        let weight: Vec<f64> = self.weight.iter().map(|w| w.min(limit)).collect();
        if limit <= 0.0 || weight.iter().sum::<f64>() >= 0.5 * self.total {
            return None;
        }
        let y = self.y.iter().map(|y| y + self.mean).collect();
        Self::weighted(self.x.clone(), y, weight)
    }

    pub(super) fn first(&self) -> f64 {
        self.x[0]
    }

    pub(super) fn last(&self) -> f64 {
        self.x[self.x.len() - 1]
    }
}

/// Where the curve fits best.
pub(super) struct Located {
    pub(super) shift: f64,
    /// The factor on the curve there.
    pub(super) slope: f64,
}

/// Why not every shift was looked at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Unsearched {
    /// The range is too long for the steps the curve needs.
    TooLong {
        /// That step.
        step: f64,
        /// The length of the spectrum and the range together.
        length: f64,
    },
    /// A few points decide alone, and the others leave this many shifts to be tried with them.
    TooMany(usize),
}

/// How a range of shifts is gone through.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Way {
    /// By Fourier transform, on a grid with this step.
    Grid(f64),
    /// With the points as they are, at shifts this far apart.
    Direct(f64),
}

/// A curve, ready to be looked for in many spectra.
pub(super) struct Search {
    curve: Reference,
    table: std::sync::Arc<Table>,
    /// The largest value of the table less the smallest.
    height: f64,
    /// The value halfway between them.
    middle: f64,
    /// The step over which the curve changes by an eighth of its height at most.
    fine: f64,
    /// The longest step of a search: the fine one, or half the distance of neighbouring points of the table if
    /// that is longer. The table has nothing narrower than its points, but a jump between two of them is crossed in
    /// two such steps. Their distance is the smallest mean over four intervals, so that
    /// two points that nearly coincide do not count as a structure.
    resolution: f64,
    planner: Mutex<RealFftPlanner<f64>>,
}

impl Search {
    /// The curve through the points `x`, `y` of `table`.
    pub(super) fn new(table: Table, x: &[f64], y: &[f64]) -> Self {
        let table = std::sync::Arc::new(table);
        let curve = Reference::new(std::sync::Arc::clone(&table));
        let extreme = |f: fn(f64, f64) -> f64| y.iter().copied().fold(y[0], f);
        let (lowest, highest) = (extreme(f64::min), extreme(f64::max));
        // The distance over which the curve can change by its height. At the two points beside a jump its slope is 0,
        // so the straight lines between neighbours count as well as the slopes at the points.
        let rises = x.windows(2).zip(y.windows(2));
        let steepest = rises.map(|(x, y)| ((y[1] - y[0]) / (x[1] - x[0])).abs());
        let steepest = steepest.fold(0.0, f64::max);
        let length = curve.feature_scales(&[1.0, 0.0])[1].min((highest - lowest) / steepest);
        let intervals = 4.min(x.len() - 1);
        let spans = x.windows(intervals + 1).map(|w| w[intervals] - w[0]);
        let spacing = spans.fold(f64::INFINITY, f64::min) / intervals as f64;
        Self {
            curve,
            table,
            height: highest - lowest,
            middle: 0.5 * (lowest + highest),
            fine: (CHANGE_PER_STEP * length).max(0.5 * CHANGE_PER_STEP * spacing),
            resolution: (CHANGE_PER_STEP * length).max(0.5 * spacing),
            planner: Mutex::new(RealFftPlanner::new()),
        }
    }

    /// The shifts at which `points` lie on the table, or half of their range does where it goes on.
    pub(super) fn room(&self, points: &Points) -> (f64, f64) {
        let (first, last) = self.table.range();
        let slack = if self.table.extrapolates() {
            LEAST_OVERLAP * (points.last() - points.first())
        } else {
            0.0
        };
        (points.last() - last - slack, points.first() - first + slack)
    }

    /// The shift between `low` and `high` with the smallest residual sum of `linear`, `None` when the
    /// curve fits at none of them.
    ///
    /// # Errors
    /// [`Unsearched`] when that cannot be told with the work a search may take.
    pub(super) fn find(
        &self,
        points: &Points,
        (low, high): (f64, f64),
        linear: &Linear,
    ) -> Result<Option<Located>, Unsearched> {
        let width = high - low;
        if !(width >= 0.0 && width.is_finite() && self.height > 0.0) {
            return Ok(None);
        }
        let capped = points.capped();
        let scanned = capped.as_ref().unwrap_or(points);
        let way = self.way(scanned, width)?;
        let (Way::Grid(step) | Way::Direct(step)) = way;
        // A range that is a multiple of the step to rounding keeps its last shift.
        let steps = if step > 0.0 {
            (width / step + 1e-9).floor() as usize
        } else {
            0
        };
        let sums = match way {
            Way::Grid(_) => self.by_transform(scanned, low, step, steps),
            Way::Direct(_) => (0..=steps)
                .map(|k| Some(self.sums(scanned, (low + k as f64 * step).min(high))))
                .collect(),
        };
        let enough = |k: usize| self.overlaps(points, low + k as f64 * step);
        let sums = sums.into_iter().enumerate();
        let sums: Vec<Option<Sums>> = sums.map(|(k, s)| s.filter(|_| enough(k))).collect();
        let best = |sums: &Option<Sums>| sums.map_or(Best::NONE, |sums| linear.best(sums, scanned));
        let fits: Vec<Best> = sums.iter().map(best).collect();
        let at = |place: f64| {
            // The last shift is the end of the range itself, not its rounding.
            let at_end = place * step >= width * (1.0 - 1e-12);
            let shift = if at_end { high } else { low + place * step }.max(low);
            (shift, linear.best(self.sums(points, shift), points))
        };
        let chi2 = |place: f64| at(place).1.chi2;
        let places = minima(&fits, scanned.yy);
        let found = if capped.is_none() && places.len() == 1 {
            // Nothing to compare it with, and the fit goes down from there.
            (places[0], f64::NAN)
        } else {
            let bottoms = places.into_iter().map(|place| bottom(place, 1.0, chi2));
            bottoms.fold((f64::NAN, f64::INFINITY), lower)
        };
        let found = if capped.is_some() {
            // Over as many places as the curve needs for one step.
            let block = (self.fine / step).clamp(1.0, 16.0) as usize;
            // A shift with a factor of 0 under capped weights can have another one under the true weights.
            let flat = linear.without_curve(scanned);
            let least = sums.iter().zip(&fits).map(|(sums, fit)| match sums {
                Some(_) => fit.chi2.min(flat),
                None => f64::INFINITY,
            });
            let open = still_open(&least.collect::<Vec<_>>(), block, found.1);
            let reach = reach(block);
            let affordable = affordable(points.x.len());
            lowest_of_open(&open, affordable, found, |place| bottom(place, reach, chi2))?
        } else {
            found
        };
        let (shift, fit) = at(found.0);
        Ok(fit.slope.is_finite().then_some(Located {
            shift,
            slope: fit.slope,
        }))
    }

    /// The way through a range of the length `width`.
    ///
    /// The step is no longer than the median distance of the points, and that distance is a multiple of
    /// it, so that an equally spaced spectrum lies on the grid. Much denser points
    /// give the step no more than a sixteenth of what the curve needs. That is the fine step where the grid is not too
    /// long for it, then the longest one, at last without regard to the points.
    fn way(&self, points: &Points, width: f64) -> Result<Way, Unsearched> {
        let (needed, spacing) = (self.resolution, points.spacing);
        let step = |needed: f64| {
            let finest = needed / 16.0;
            if spacing > finest {
                spacing / (spacing / needed).ceil()
            } else if spacing > 0.0 {
                spacing * (finest / spacing).floor()
            } else {
                finest
            }
        };
        let (fine, step) = (step(self.fine), step(needed));
        let length = points.last() - points.first() + width;
        let on_grid = |step: f64| length / step + 4.0 <= LONGEST_GRID;
        let directly = |step: f64| points.x.len() as f64 * (width / step + 1.0) <= DIRECT_VALUES;
        if width < 8.0 * fine {
            Ok(Way::Direct(width / 8.0))
        } else if points.contrast > WIDE_WEIGHTS && directly(fine) {
            Ok(Way::Direct(fine))
        } else if points.contrast > WIDE_WEIGHTS && directly(step) {
            Ok(Way::Direct(step))
        } else if on_grid(fine) {
            Ok(Way::Grid(fine))
        } else if on_grid(step) {
            Ok(Way::Grid(step))
        } else if on_grid(needed) {
            Ok(Way::Grid(needed))
        } else if directly(needed) {
            Ok(Way::Direct(needed))
        } else {
            Err(Unsearched::TooLong {
                step: needed,
                length,
            })
        }
    }

    /// Whether enough points lie on the table at `shift`.
    fn overlaps(&self, points: &Points, shift: f64) -> bool {
        if !self.table.extrapolates() {
            return true;
        }
        let (first, last) = self.table.range();
        let before = points.x.partition_point(|x| x - shift < first);
        let inside = points.x[before..].partition_point(|x| x - shift <= last);
        inside as f64 >= LEAST_OVERLAP * points.x.len() as f64
    }

    /// The sums at `shift`, over the points as they are. The spread is summed about the mean, so points with little
    /// weight keep their part beside a few that have nearly all of it.
    fn sums(&self, points: &Points, shift: f64) -> Sums {
        let mut curve = vec![0.0; points.x.len()];
        let parameters = [1.0, shift];
        self.curve
            .eval_slice_into(&points.x, &parameters, &mut curve);
        let weighted = curve.iter().zip(&points.weight).map(|(r, w)| w * r);
        let level = weighted.sum::<f64>() / points.total;
        let (mut spread, mut across) = (0.0, 0.0);
        for ((r, y), w) in curve.iter().zip(&points.y).zip(&points.weight) {
            let r = r - level;
            spread += w * r * r;
            across += w * y * r;
        }
        let rounding = 8.0 * f64::EPSILON * (self.middle.abs() + self.height);
        Sums {
            level,
            spread,
            across,
            rounding: points.total * rounding * rounding,
        }
    }

    /// The sums at the shifts `low + k·step` for `k` from 0 to `steps`, `None` where the curve of a table
    /// that goes on is further than [`FAR_OFF`] heights away at one of the points: nothing can fit
    /// there, and the size would drown the other shifts in rounding.
    fn by_transform(
        &self,
        points: &Points,
        low: f64,
        step: f64,
        steps: usize,
    ) -> Vec<Option<Sums>> {
        let place = |x: f64| (x - points.first()) / step;
        let length = place(points.last()).floor() as usize + 2;
        let mut weight = vec![0.0; length];
        let mut weighted = vec![0.0; length];
        for ((x, y), w) in points.x.iter().zip(&points.y).zip(&points.weight) {
            let at = place(*x);
            let left = (at.floor() as usize).min(length - 2);
            let right_part = at - left as f64;
            for (i, part) in [(left, 1.0 - right_part), (left + 1, right_part)] {
                weight[i] += part * w;
                weighted[i] += part * w * y;
            }
        }
        // The point at the place `i` meets the place `i + steps − k` of the curve at the shift `k`.
        let (first, last) = self.table.range();
        let origin = points.first() - low;
        let places = (0..length + steps).map(|j| {
            let u = origin + (j as f64 - steps as f64) * step;
            if self.table.extrapolates() {
                u
            } else {
                u.clamp(first, last)
            }
        });
        let places: Vec<f64> = places.collect();
        let mut curve = vec![0.0; places.len()];
        self.curve.eval_slice_into(&places, &[1.0, 0.0], &mut curve);
        // False for a value that is not a number.
        let near = |r: &f64| (r - self.middle).abs() <= FAR_OFF * self.height;
        let inside = places.partition_point(|u| *u < first);
        let from = curve[..inside]
            .iter()
            .rposition(|r| !near(r))
            .map_or(0, |i| i + 1);
        let beyond = curve[inside..].iter().position(|r| !near(r));
        let to = beyond.map_or(curve.len(), |i| inside + i);
        for (j, r) in curve.iter_mut().enumerate() {
            *r = if (from..to).contains(&j) {
                *r - self.middle
            } else {
                0.0
            };
        }
        let squares: Vec<f64> = curve.iter().map(|r| r * r).collect();
        let correlated = self.correlations([&weight, &weighted], [&curve, &squares]);
        let Some([r, rr, ry]) = correlated else {
            return vec![None; steps + 1];
        };
        let total = points.total;
        let sums = |k: usize| {
            let offset = steps - k;
            let mean = r[offset] / total;
            (offset >= from && offset + length <= to).then(|| Sums {
                level: mean + self.middle,
                spread: rr[offset] - r[offset] * mean,
                across: ry[offset],
                rounding: TRANSFORM_ROUNDING * total * self.height * self.height,
            })
        };
        (0..=steps).map(sums).collect()
    }

    /// `out[m] = Σᵢ a[i] · b[i + m]` for the weights with the curve, the weights with its squares and the
    /// weighted values with the curve. `None` never happens: the plans refuse only buffers of a wrong length.
    fn correlations(&self, data: [&[f64]; 2], curve: [&[f64]; 2]) -> Option<[Vec<f64>; 3]> {
        // Long enough that what wraps around never reaches a shift that is asked for.
        let length = curve[0].len().next_power_of_two().max(2);
        let (forward, inverse) = {
            let mut planner = self.planner.lock().unwrap_or_else(PoisonError::into_inner);
            let forward = planner.plan_fft_forward(length);
            (forward, planner.plan_fft_inverse(length))
        };
        let transform = |values: &[f64]| {
            let mut padded = values.to_vec();
            padded.resize(length, 0.0);
            let mut spectrum = forward.make_output_vec();
            forward.process(&mut padded, &mut spectrum).ok()?;
            Some(spectrum)
        };
        let product = |a: &[Complex<f64>], b: &[Complex<f64>]| {
            let pairs = a.iter().zip(b);
            let mut spectrum: Vec<_> = pairs.map(|(a, b)| a.conj() * b).collect();
            // Real in exact arithmetic, and the inverse transform insists on it.
            for end in [0, length / 2] {
                spectrum[end].im = 0.0;
            }
            let mut out = inverse.make_output_vec();
            inverse.process(&mut spectrum, &mut out).ok()?;
            out.iter_mut().for_each(|v| *v /= length as f64);
            Some(out)
        };
        let [weight, weighted] = [transform(data[0])?, transform(data[1])?];
        let [curve, squares] = [transform(curve[0])?, transform(curve[1])?];
        Some([
            product(&weight, &curve)?,
            product(&weight, &squares)?,
            product(&weighted, &curve)?,
        ])
    }
}

/// The places of the lowest minima of the residual sums at equal steps, each refined by the parabola through
/// its three points, the lowest first. `null` is the residual sum without the curve.
fn minima(fits: &[Best], null: f64) -> Vec<f64> {
    let chi2 = |k: Option<usize>| {
        k.and_then(|k| fits.get(k))
            .map_or(f64::INFINITY, |f| f.chi2)
    };
    let mut found: Vec<(f64, f64)> = Vec::new();
    for k in 0..fits.len() {
        let [left, here, right] = [k.checked_sub(1), Some(k), Some(k + 1)].map(chi2);
        if !here.is_finite() || left < here || right <= here {
            continue;
        }
        let offset = bottom_of_parabola(left, here, right, 0.5);
        let depth = if offset == 0.0 {
            0.0
        } else {
            0.25 * (left - right) * offset
        };
        found.push((here - depth, k as f64 + offset));
    }
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    let Some(&(lowest, _)) = found.first() else {
        return Vec::new();
    };
    let limit = lowest + CLOSE * (null - lowest).max(0.0);
    let close = found.into_iter().take_while(|(chi2, _)| *chi2 <= limit);
    close.take(MOST_MINIMA).map(|(_, place)| place).collect()
}

/// The blocks of `block` neighbouring places where the residual sum can be as low as `limit`, as that lowest
/// value and the middle of the block, the lowest first.
///
/// Between two places the sum follows the parabola through the nearest one and its neighbours.
fn still_open(sums: &[f64], block: usize, limit: f64) -> Vec<(f64, f64)> {
    let least = |k: usize| {
        let here = sums[k];
        let beside = |k: Option<usize>| {
            let value = k.and_then(|k| sums.get(k)).filter(|v| v.is_finite());
            value.copied().unwrap_or(here)
        };
        let (left, right) = (beside(k.checked_sub(1)), beside(Some(k + 1)));
        let at =
            |x: f64| here + 0.5 * (right - left) * x + 0.5 * (left - 2.0 * here + right) * x * x;
        let inside = bottom_of_parabola(left, here, right, 0.5);
        [-0.5, inside, 0.5].map(at).into_iter().fold(here, f64::min)
    };
    let of_block = |first: usize| {
        let end = (first + block).min(sums.len());
        let lowest = (first..end).map(least).fold(f64::INFINITY, f64::min);
        (lowest, 0.5 * (first + end - 1) as f64)
    };
    let blocks = (0..sums.len()).step_by(block).map(of_block);
    let mut open: Vec<(f64, f64)> = blocks.filter(|b| b.0.is_finite() && b.0 <= limit).collect();
    open.sort_by(|a, b| a.0.total_cmp(&b.0));
    open
}

/// How far from its middle a block has to be followed so that [`bottom`] misses nothing in it, half a step at both ends
/// included.
fn reach(block: usize) -> f64 {
    (0.75 * block as f64).max(1.0)
}

/// How many open places of a spectrum of `n_points` may be followed.
fn affordable(n_points: usize) -> f64 {
    (OPEN_VALUES / (VALUES_PER_MINIMUM * n_points as f64)).min(MOST_OPEN)
}

/// The lower one of two places with their residual sums, `a` where they are equal.
fn lower(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    if b.1 < a.1 {
        b
    } else {
        a
    }
}

/// The lowest of `found` and what `follow` gives for the blocks of `open`, up to the first that cannot be lower.
///
/// # Errors
/// [`Unsearched::TooMany`] when more than `affordable` blocks would have to be followed.
fn lowest_of_open(
    open: &[(f64, f64)],
    affordable: f64,
    mut found: (f64, f64),
    follow: impl Fn(f64) -> (f64, f64),
) -> Result<(f64, f64), Unsearched> {
    for (done, &(least, middle)) in open.iter().enumerate() {
        if least > found.1 {
            break;
        }
        if done as f64 >= affordable {
            return Err(Unsearched::TooMany(open.len()));
        }
        found = lower(found, follow(middle));
    }
    Ok(found)
}

/// The lowest place at most `reach` steps from `place`, and `chi2` there. A minimum much narrower than `reach` is found
/// for certain only within three quarters of it.
///
/// Over so short a way the curve is nearly straight and `chi2` close to a parabola, but one that can be a
/// thousandth of a step wide. Nine places around `place` bracket its bottom, and parabolas through ever closer points,
/// or a golden section where these do not shorten the bracket, go down to it.
fn bottom(place: f64, reach: f64, chi2: impl Fn(f64) -> f64) -> (f64, f64) {
    const GOLDEN: f64 = 0.381_966_011_250_105;
    let look = |x: f64| (x, chi2(x));
    let tried: [(f64, f64); 9] =
        std::array::from_fn(|i| look(place + 0.25 * reach * (i as f64 - 4.0)));
    let mut lowest = tried.into_iter().fold((place, f64::INFINITY), lower);
    for i in 1..8 {
        let [mut left, mut here, mut right] = [tried[i - 1], tried[i], tried[i + 1]];
        if !(here.1 <= left.1 && here.1 < right.1) {
            continue;
        }
        let mut close = 0;
        for _ in 0..60 {
            let (p, q) = (
                (here.0 - left.0) * (here.1 - right.1),
                (here.0 - right.0) * (here.1 - left.1),
            );
            let step = 0.5 * ((here.0 - left.0) * p - (here.0 - right.0) * q) / (p - q);
            let mut next = here.0 - step;
            let (before, after) = (here.0 - left.0, right.0 - here.0);
            let short = 0.05 * before.min(after) >= step.abs();
            if !(next > left.0 && next < right.0) {
                next = here.0
                    + if before > after {
                        -GOLDEN * before
                    } else {
                        GOLDEN * after
                    };
            } else if short {
                // Close to the bottom: a point on its other side takes the long part of the bracket away.
                let reach = (2.0 * step.abs()).max(CLOSEST);
                next = here.0 + if before > after { -reach } else { reach };
            }
            let tried = look(next);
            close = if (next - here.0).abs() <= 2.0 * CLOSEST {
                close + 1
            } else {
                0
            };
            let (inner, outer) = (
                lower(here, tried),
                if tried.1 < here.1 { here } else { tried },
            );
            if outer.0 < inner.0 {
                left = outer;
            } else {
                right = outer;
            }
            here = inner;
            if close > 2 || right.0 - left.0 <= 4.0 * CLOSEST {
                break;
            }
        }
        lowest = lower(lowest, here);
    }
    lowest
}

/// The distance of the bottom of the parabola through three points at −1, 0 and 1 from the middle one,
/// at most `limit`; 0 without a bottom, such as beside a point without a value.
fn bottom_of_parabola(left: f64, here: f64, right: f64, limit: f64) -> f64 {
    let bend = left - 2.0 * here + right;
    let offset = 0.5 * (left - right) / bend;
    if bend > 0.0 && offset.is_finite() {
        offset.clamp(-limit, limit)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    //! The closed form against a scan over `a` and `b`, and the transform against the plain sums.
    use super::*;
    use spectrafit_types::TableSpec;

    fn search(extrapolate: bool) -> Search {
        let x: Vec<f64> = (0..=60).map(|i| 0.1 * f64::from(i)).collect();
        let y: Vec<f64> = x
            .iter()
            .map(|x| 2.0 + (1.7 * x).sin() * (0.2 * x).exp())
            .collect();
        let table = TableSpec {
            x: x.clone(),
            y: y.clone(),
            extrapolate,
        };
        Search::new(Table::new(&table).expect("a table"), &x, &y)
    }

    /// 30 points at uneven steps from 2 to 4 with weights of all sizes.
    fn points() -> Points {
        let point = |i: u32| {
            let i = f64::from(i);
            let x = 2.0 + 2.0 * (i / 29.0).powf(1.3);
            (x, 1.0 + (1.1 * x).cos(), 0.1 + (i * 0.7).sin().abs())
        };
        Points::of((0..30).map(point).collect()).expect("points")
    }

    fn residual_sum(search: &Search, points: &Points, shift: f64, a: f64, b: f64) -> f64 {
        let terms = points.x.iter().zip(&points.y).zip(&points.weight);
        let term = |((x, y), w): ((&f64, &f64), &f64)| {
            w * (y + points.mean - a - b * search.table.value(x - shift)).powi(2)
        };
        terms.map(term).sum()
    }

    /// Every pair of bounds on the factor and the constant: free, fixed, and cutting either off.
    #[test]
    fn the_closed_form_is_the_minimum() {
        let (search, points) = (search(false), points());
        let open = (f64::NEG_INFINITY, f64::INFINITY);
        let ranges = [
            open,
            (0.0, f64::INFINITY),
            (0.3, 0.6),
            (0.5, 0.5),
            (-2.0, -0.1),
        ];
        for slope in ranges {
            for constant in ranges {
                let linear = Linear { slope, constant };
                for shift in [-1.7, -0.4, 0.9, 1.8] {
                    let sums = search.sums(&points, shift);
                    let best = linear.best(sums, &points);
                    // Over a fine grid of `b`; the best `a` for one is the clamped mean.
                    let place = |i: i32| (f64::from(i) * 1e-3).max(slope.0).min(slope.1);
                    let sum = |b: f64| {
                        let terms = points.x.iter().zip(&points.weight);
                        let curve = terms.map(|(x, w)| w * search.table.value(x - shift));
                        let level = curve.sum::<f64>() / points.total;
                        let a = (points.mean - b * level).max(constant.0).min(constant.1);
                        residual_sum(&search, &points, shift, a, b)
                    };
                    let scan = (-5000..=5000).map(|i| sum(place(i)));
                    let lowest = scan.fold(f64::INFINITY, f64::min);
                    let case = format!("{slope:?} {constant:?} {shift}");
                    if !best.slope.is_finite() {
                        // Nothing is better than no curve at all.
                        assert!(slope.0 == 0.0 && lowest == sum(0.0), "{case}");
                        continue;
                    }
                    let own = sum(best.slope);
                    assert!((slope.0..=slope.1).contains(&best.slope), "{case}");
                    assert!((best.chi2 - own).abs() <= 1e-10 * own, "{case}");
                    assert!(best.chi2 <= lowest * (1.0 + 1e-12), "{case}");
                    assert!(best.chi2 >= lowest * (1.0 - 1e-3), "{case}");
                }
            }
        }
    }

    /// On points that lie on the grid both ways through the shifts give the same sums.
    #[test]
    fn the_transform_gives_the_plain_sums() {
        for extrapolate in [false, true] {
            let search = search(extrapolate);
            let point = |i: u32| {
                (
                    2.0 + 0.05 * f64::from(i),
                    f64::from(i % 7),
                    1.0 + f64::from(i % 3),
                )
            };
            let points = (0..41).filter(|i| !(12..19).contains(i));
            let points = Points::of(points.map(point).collect()).expect("points");
            let (low, step, steps) = (-1.99, 0.025, 159);
            let sums = search.by_transform(&points, low, step, steps);
            assert_eq!(sums.len(), steps + 1);
            for (k, sums) in sums.into_iter().enumerate() {
                let sums = sums.expect("sums");
                let plain = search.sums(&points, low + k as f64 * step);
                for (a, b) in [
                    (sums.level, plain.level),
                    (sums.spread, plain.spread),
                    (sums.across, plain.across),
                ] {
                    assert!((a - b).abs() <= 1e-10 * points.total, "{k}: {a} {b}");
                }
            }
        }
    }

    /// A continuation that runs away is left out where a point meets it, and nowhere else.
    #[test]
    fn a_continuation_that_runs_away_is_left_out() {
        let search = search(true);
        let points = Points::of(
            (0..41)
                .map(|i| (f64::from(i), f64::from(i % 7), 1.0))
                .collect(),
        );
        let points = points.expect("points");
        let sums = search.by_transform(&points, -40.0, 0.5, 160);
        for (k, sums) in sums.into_iter().enumerate() {
            let shift = -40.0 + 0.5 * k as f64;
            let ends = [points.first() - shift, points.last() - shift + 0.5];
            let near =
                |u: f64| (search.table.value(u) - search.middle).abs() <= FAR_OFF * search.height;
            assert_eq!(sums.is_some(), ends.into_iter().all(near), "{shift}");
        }
    }

    /// A jump between two points of the table is as steep as their distance allows, and so is a ramp over three.
    #[test]
    fn the_step_follows_the_steepest_part() {
        let steps = |jump: f64, width: usize| {
            let x: Vec<f64> = (0..=200).map(|i| 0.1 * i as f64).collect();
            let value = |i: usize| jump * (i.saturating_sub(100).min(width) as f64) / width as f64;
            let y: Vec<f64> = (0..=200).map(value).collect();
            let table = TableSpec {
                x: x.clone(),
                y: y.clone(),
                extrapolate: false,
            };
            let search = Search::new(Table::new(&table).expect("a table"), &x, &y);
            [search.fine, search.resolution]
        };
        for (jump, width, expected) in [
            (1.0, 1, [0.0125, 0.05]),
            (-3.0, 1, [0.0125, 0.05]),
            (1.0, 2, [0.025, 0.05]),
            (1.0, 40, [0.5, 0.5]),
        ] {
            for (step, expected) in steps(jump, width).into_iter().zip(expected) {
                assert!((step - expected).abs() <= 1e-9, "{jump} {width}: {step}");
            }
        }
    }

    /// The fine step gives way to the longest one where the grid is too long for it.
    #[test]
    fn a_long_range_is_searched_in_longer_steps() {
        let mut search = search(false);
        search.fine = 0.125 * search.resolution;
        let mut points = points();
        points.spacing = 0.75 * search.resolution;
        let way = |width: f64| search.way(&points, width * search.resolution).ok();
        assert_eq!(way(0.9), Some(Way::Direct(0.9 * search.resolution / 8.0)));
        assert_eq!(way(1.1), Some(Way::Grid(search.fine)));
        assert_eq!(way(0.12 * LONGEST_GRID), Some(Way::Grid(search.fine)));
        assert_eq!(way(0.13 * LONGEST_GRID), Some(Way::Grid(points.spacing)));
    }

    #[test]
    fn the_way_follows_the_length_and_the_weights() {
        let search = search(false);
        let needed = search.resolution;
        let mut points = points();
        points.spacing = 0.5 * needed;
        assert_eq!(
            search.way(&points, 3.0 * needed).ok(),
            Some(Way::Direct(0.375 * needed))
        );
        assert_eq!(
            search.way(&points, 9.0 * needed).ok(),
            Some(Way::Grid(0.5 * needed))
        );
        points.contrast = 2.0 * WIDE_WEIGHTS;
        assert_eq!(
            search.way(&points, 9.0 * needed).ok(),
            Some(Way::Direct(0.5 * needed))
        );
        points.contrast = 1.0;
        // Points three times as far apart as the curve needs, and a hundred times as dense.
        points.spacing = 2.5 * needed;
        assert_eq!(
            search.way(&points, 90.0 * needed).ok(),
            Some(Way::Grid(2.5 * needed / 3.0))
        );
        points.spacing = needed / 128.0;
        assert_eq!(
            search.way(&points, 90.0 * needed).ok(),
            Some(Way::Grid(needed / 16.0))
        );
        // Too long for that step, then for a grid at all, then for the plain sums too.
        let grid = LONGEST_GRID * needed;
        let direct = DIRECT_VALUES / points.x.len() as f64 * needed;
        assert_eq!(
            search.way(&points, 0.5 * grid).ok(),
            Some(Way::Grid(needed))
        );
        points.x[0] -= grid;
        assert_eq!(
            search.way(&points, 0.9 * direct).ok(),
            Some(Way::Direct(needed))
        );
        assert!(search.way(&points, 1.1 * direct).is_err());
    }

    #[test]
    fn minima_are_refined_and_ordered() {
        let fits = |values: &[f64]| -> Vec<Best> {
            values
                .iter()
                .map(|&chi2| Best { chi2, slope: 1.0 })
                .collect()
        };
        // (k − 1.3)² + 1 around the first one, a plateau, an end, and one that is far worse.
        let sums = [2.69, 1.09, 1.49, 3.89, 2.0, 2.0, 5.0, 9.0, 8.0, 9.0, 1.2];
        let found = minima(&fits(&sums), 5.0);
        assert_eq!(found.len(), 3);
        for (place, expected) in found.into_iter().zip([1.3, 10.0, 4.5]) {
            assert!((place - expected).abs() <= 1e-9, "{place}");
        }
        assert!((minima(&fits(&sums[..3]), 3.0)[0] - 1.3).abs() <= 1e-9);
        assert!(minima(&fits(&[f64::INFINITY; 4]), 3.0).is_empty());
        assert!(minima(&[], 3.0).is_empty());
        assert_eq!(minima(&fits(&[1.0, 1.0]), 3.0), [1.0]);
    }

    /// Bottoms from the width of a step to a millionth of it, beside a slope that hides them from the outer places.
    #[test]
    fn a_minimum_is_followed_to_its_bottom() {
        for at in [2.0, 2.1, 1.8, 2.26, 1.26, 2.74] {
            for narrow in [1.0, 1e3, 1e6] {
                let calls = std::cell::Cell::new(0);
                let chi2 = |x: f64| {
                    calls.set(calls.get() + 1);
                    let d = x - at;
                    (narrow * d).powi(2) * (1.0 + 0.2 * d)
                };
                let (found, value) = bottom(2.0, 1.0, chi2);
                assert!(value <= 1e-3, "{at} {narrow}: {found} {value}");
                assert!(
                    (found - at).abs() * narrow <= 0.04,
                    "{at} {narrow}: {found}"
                );
                assert!(calls.get() <= 40, "{at} {narrow}: {} calls", calls.get());
            }
        }
        assert_eq!(bottom(2.0, 1.0, |x| x), (1.0, 1.0));
        assert_eq!(bottom(2.0, 3.0, |x| -x), (5.0, -5.0));
        assert!(bottom(2.0, 1.0, |_| f64::INFINITY).1.is_infinite());
    }

    /// Every shift costs at least what it does with capped weights, and only an excess above all other weight is cut.
    #[test]
    fn capped_weights_give_a_lower_bound() {
        let search = search(false);
        let with = |precise: usize, sigma: f64| {
            let point = |i: usize| {
                let x = 2.0 + 0.05 * i as f64;
                let s = if i % 5 == 2 && i / 5 < precise {
                    sigma
                } else {
                    1.0
                };
                (x, 1.0 + (1.1 * x).cos(), s)
            };
            Points::of((0..41).map(point).collect()).expect("points")
        };
        assert!(with(0, 1.0).capped().is_none());
        // Without the curve and with the constant at 0 or below half the mean, what is left is the sum about that.
        let points = with(3, 0.1);
        for limit in [0.0, 0.5 * points.mean] {
            let bounded = Linear {
                slope: (0.0, f64::INFINITY),
                constant: (0.0, limit),
            };
            let expected = residual_sum(&search, &points, 0.0, limit, 0.0);
            assert!(points.mean > 0.0);
            assert!((bounded.without_curve(&points) - expected).abs() <= 1e-12 * expected);
        }
        // The excess of one point is 40 at a weight of 41: just not more than the 41 that are left.
        assert!(with(1, 42f64.powf(-0.5)).capped().is_none());
        assert!(with(1, 42.1f64.powf(-0.5)).capped().is_some());
        let linear = Linear {
            slope: (0.0, f64::INFINITY),
            constant: (f64::NEG_INFINITY, f64::INFINITY),
        };
        for precise in [1, 3, 8] {
            let points = with(precise, 1e-3);
            let capped = points.capped().expect("capped");
            assert!((capped.contrast - 1.0).abs() <= 1e-12);
            assert!((capped.total * 1e6 - 41.0).abs() <= 1e-6);
            for shift in [-1.7, -0.4, 0.9, 1.8] {
                let chi2 = |points: &Points| linear.best(search.sums(points, shift), points).chi2;
                let least = chi2(&capped).min(linear.without_curve(&capped));
                assert!(least <= chi2(&points), "{precise} {shift}");
            }
        }
    }

    #[test]
    fn a_narrow_minimum_anywhere_in_a_block_is_found() {
        for block in [1, 2, 5, 16] {
            let middle = 0.5 * (block - 1) as f64;
            for i in 0..=20 {
                let at = middle + block as f64 * (f64::from(i) / 20.0 - 0.5);
                let (found, _) = bottom(middle, reach(block), |x| (1e4 * (x - at)).powi(2));
                assert!((found - at).abs() <= 1e-5, "{block}: {at} {found}");
            }
        }
    }

    #[test]
    fn open_blocks_are_followed_while_they_can_be_lower() {
        let open = [(1.0, 10.0), (2.0, 20.0), (3.0, 30.0)];
        let followed = |affordable: f64, start: f64, value: f64| {
            let calls = std::cell::Cell::new(0);
            let follow = |place: f64| {
                calls.set(calls.get() + 1);
                (place, value + place)
            };
            let found = lowest_of_open(&open, affordable, (0.0, start), follow);
            (found, calls.get())
        };
        assert_eq!(followed(3.0, 9.0, 0.0), (Ok((0.0, 9.0)), 3));
        assert_eq!(followed(3.0, 2.0, 0.0), (Ok((0.0, 2.0)), 2));
        assert_eq!(followed(3.0, 9.0, -7.5), (Ok((10.0, 2.5)), 2));
        assert_eq!(followed(2.0, 9.0, 0.0), (Err(Unsearched::TooMany(3)), 2));
        assert_eq!(followed(2.0, 2.9, 0.0), (Ok((0.0, 2.9)), 2));
    }

    /// Few points get no more places than many would, and from 137 on the values are the limit.
    #[test]
    fn few_points_leave_a_fixed_number_of_places() {
        assert_eq!([3, 6, 136].map(affordable), [MOST_OPEN; 3]);
        assert_eq!(affordable(137), OPEN_VALUES / (30.0 * 137.0));
        assert!(affordable(137) < MOST_OPEN);
    }

    #[test]
    fn blocks_that_can_be_low_enough_stay_open() {
        let sums = [9.0, 4.0, 5.0, 9.0, 7.0, 7.0, f64::INFINITY];
        let at = |limit: f64, block: usize| -> Vec<f64> {
            let open = still_open(&sums, block, limit);
            open.into_iter().map(|b| b.1).collect()
        };
        // The bottom of the parabola around the second place is at 4 - 4/12.
        assert_eq!(at(3.66, 1), Vec::<f64>::new());
        assert_eq!(at(3.67, 1), [1.0]);
        assert_eq!(at(1e9, 1).len(), 6);
        assert_eq!(at(3.67, 2), [0.5]);
        assert_eq!(at(1e9, 3), [1.0, 4.0]);
    }

    #[test]
    fn spectra_without_a_match_have_no_points() {
        let of = |points: &[(f64, f64, f64)]| Points::of(points.to_vec()).is_some();
        let good = [(0.0, 1.0, 1.0), (1.0, 2.0, 1.0), (2.0, 1.0, 1.0)];
        assert!(of(&good));
        assert!(!of(&good[..2]));
        assert!(!of(&[]));
        assert!(!of(&good.map(|(x, _, s)| (x, 0.1, 3.0 * s + x))));
        assert!(!of(&good.map(|(_, y, s)| (1.0, y, s))));
        for bad in [f64::NAN, f64::INFINITY] {
            assert!(!of(&good.map(|(x, y, s)| (x + bad, y, s))));
            assert!(!of(&good.map(|(x, y, s)| (x, y + bad, s))));
            assert!(!of(&good.map(|(x, y, s)| (x, y, s + bad))));
        }
        for bad in [0.0, -1.0] {
            assert!(!of(&good.map(|(x, y, _)| (x, y, bad))));
        }
    }
}
