//! Points that lie close to an equal grid, such as those stored as `float32`.
//!
//! The value of an operator at a point is a sum over a lattice through that point, so a point beside the
//! grid of the data needs a lattice that is moved by its offset `d`. The value is a smooth
//! function of `d`, whatever the distance of the points is to the width of the lines. Two lattices, moved by the
//! smallest and the largest offset, therefore serve all points: each takes the chord between the
//! two values at its number,
//!
//! `y = (1 − t)·Φ(low) + t·Φ(high)`, `t = (d − low)/(high − low)`.
//!
//! The error is at most `(high − low)²/8·max|Φ''|`. That is a fraction `θ/2·h·max|Φ''|/max|Φ'|` of
//! `max|d|·max|Φ'|`, the change that the offsets of the points themselves make, with the step `h` and
//! `θ = max|d|/h`. For the lines of the models and their derivatives with five points or more per width
//! the last factor is at most 2.2, so that `θ` up to [`LARGEST_OFFSET`] keeps the error below 1 % of
//! that change. The weights depend on the points alone, so the derivatives are those of the curve that
//! is calculated.
//!
//! No chord may cross a jump or a kink of a curve that an operator reads
//! ([`Model::breaks`](spectrafit_models::Model::breaks)). The points are divided by the side on which
//! their lattice passes it, and each group has lattices of its own.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use spectrafit_models::Break;
use spectrafit_types::OperatorGrid;

use super::grid::{nearest_index, ROUNDINGS};
use super::pass::{Lattice, PointsOnRun, Run};
use super::Operators;
use crate::compiler::CompiledGraph;

/// The largest offset of a point from the grid, as a part of the step.
const LARGEST_OFFSET: f64 = 1.0 / 256.0;

/// The most lattices of one evaluation.
const MOST_LATTICES: usize = 8;

/// How far a place with an unbounded slope has to be from every offset, in units of their range. The
/// chord over a root is right to 1 % of its change from there on; that over the slope of a root, a column of the
/// Jacobian, can be off by more, but by less than its change.
const CLEAR_OF_STEEP: f64 = 16.0;

/// Whether every one of the points `x` of a dataset lies within [`LARGEST_OFFSET`] of its `grid`.
///
/// What moved the points does not matter: the rounding of `float32`, also when the axis was shifted afterwards, that of
/// the last decimal, or a small unevenness of the axis itself.
pub(super) fn is_almost_even(grid: &OperatorGrid, x: &[f64]) -> bool {
    let beside = |&x: &f64| (x - (grid.start + nearest_index(grid, x) as f64 * grid.step)).abs();
    let offset = x.iter().map(beside).fold(0.0, f64::max);
    offset <= LARGEST_OFFSET * grid.step
}

/// How many lattices an evaluation may take when its operators read `read` values on one lattice and
/// `allowed` is the limit for two. At least the two that the limit was made for.
pub(super) fn lattices_within(allowed: usize, read: usize) -> usize {
    let within = allowed.saturating_mul(2) / read.max(1);
    within.clamp(2, MOST_LATTICES)
}

/// A point of the dataset: its number, its position in the grid and the lattice through it.
struct Own {
    point: usize,
    index: isize,
    lattice: Lattice,
}

/// The smallest and the largest start of the lattices of `points`.
fn ends<'p>(points: impl IntoIterator<Item = &'p Own>) -> (f64, f64) {
    let origins = points.into_iter().map(|p| p.lattice.origin);
    origins.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), o| {
        (low.min(o), high.max(o))
    })
}

/// The lattices for the points `x` of a dataset beside its grid, `None` when each point needs one of
/// its own.
///
/// Every lattice is that of one of the points, on the run of all of them. The first point of such a run
/// lies outside the data when the lattice does not belong to the first point, which matters to a
/// table that ends with the data: the first and the last point then keep a lattice of their own, and
/// all places read are among those that the points read for themselves.
pub(super) fn shared_lattices(
    cg: &CompiledGraph,
    operators: &Operators,
    params: &[Vec<f64>],
    grid: &OperatorGrid,
    x: &[f64],
) -> Option<Vec<PointsOnRun>> {
    if grid.lattices < 2 {
        return None;
    }
    let own = |(point, &x): (usize, &f64)| Own {
        point,
        index: nearest_index(grid, x),
        lattice: Lattice::through(grid, x),
    };
    let points: Vec<Own> = x.iter().enumerate().map(own).collect();
    let indices = || points.iter().map(|p| p.index);
    let (low, high) = (indices().min()?, indices().max()?);
    let (from, to) = ends(&points);
    if low < 0 || high >= grid.n_points as isize || to - from > 2.0 * LARGEST_OFFSET * grid.step {
        return None;
    }

    let nodes = 0..operators.n_kernels;
    let nodes: Vec<usize> = nodes.filter(|&i| !operators.leaves_alone(i)).collect();
    let ends_somewhere = |&node: &usize| {
        let everywhere = [f64::MIN, f64::MAX];
        let refused = cg.nodes[node].primitive.check(&everywhere, &params[node]);
        refused.is_err()
    };
    let apart = nodes.iter().any(ends_somewhere);
    let is_end = |p: &Own| apart && (p.index == low || p.index == high);
    let (alone, shared): (Vec<Own>, Vec<Own>) = points.into_iter().partition(is_end);

    let run = shared.iter().map(|p| p.index).min()?..shared.iter().map(|p| p.index).max()? + 1;
    let n_shared = shared.len();
    let places = places_between(cg, params, &nodes, grid.step, (from, to))?;
    let groups = groups(shared, &places, grid.lattices)?;
    let shared: Vec<PointsOnRun> = groups.iter().flat_map(|g| on_ends(g, &run)).collect();
    if shared.len() > grid.lattices || shared.len() >= n_shared {
        return None;
    }
    let alone = alone
        .iter()
        .map(|p| PointsOnRun::single(p.point, p.index, p.lattice));
    Some(alone.chain(shared).collect())
}

/// Where a curve that an operator reads is not smooth, as a position of the lattices near it.
struct Place {
    index: isize,
    at: f64,
    /// The onset of the node, on which a lattice snaps.
    onset: Option<f64>,
}

impl Place {
    /// On which side of the place the point of `lattice` near it lies, 0 to 2.
    fn side(&self, lattice: &Lattice) -> usize {
        match lattice.at(self.index, self.onset).total_cmp(&self.at) {
            Ordering::Less => 0,
            Ordering::Equal => 1,
            Ordering::Greater => 2,
        }
    }
}

/// The places which some lattices that start between `from` and `to` pass on one side and some on the other,
/// `None` when the slope of a curve has no bound close to one of them.
fn places_between(
    cg: &CompiledGraph,
    params: &[Vec<f64>],
    nodes: &[usize],
    step: f64,
    (from, to): (f64, f64),
) -> Option<Vec<Place>> {
    let mut places = Vec::new();
    for &node in nodes {
        let primitive = &cg.nodes[node].primitive;
        let onset = primitive.onset(&params[node]);
        for Break { at, steep } in primitive.breaks(&params[node], &moves(cg, node)) {
            let index = ((at - 0.5 * (from + to)) / step).round();
            let start = at - index * step;
            let rounding = ROUNDINGS * f64::EPSILON * at.abs().max(from.abs());
            let clear = match steep {
                true => CLEAR_OF_STEEP * (to - from),
                false => rounding,
            };
            if start < from - clear || start > to + clear {
                continue;
            }
            if steep {
                return None;
            }
            places.push(Place {
                index: index as isize,
                at,
                onset,
            });
        }
    }
    Some(places)
}

/// Which parameters of a node change in a fit, by themselves or through a tie.
fn moves(cg: &CompiledGraph, node: usize) -> Vec<bool> {
    let mut moves = cg.nodes[node].free_mask.clone();
    for &(_, parameter) in cg.tied_slots.iter().filter(|(tied, _)| *tied == node) {
        moves[parameter] = true;
    }
    moves
}

/// `points` by the side on which their lattices pass each of `places`, `None` for more than `most`
/// groups.
///
/// The places are passed in one order as a lattice moves, so the sum over the sides names the group.
fn groups(points: Vec<Own>, places: &[Place], most: usize) -> Option<Vec<Vec<Own>>> {
    let mut groups: BTreeMap<usize, Vec<Own>> = BTreeMap::new();
    for point in points {
        let sides = places.iter().map(|place| place.side(&point.lattice));
        groups.entry(sides.sum()).or_default().push(point);
        if groups.len() > most {
            return None;
        }
    }
    Some(groups.into_values().collect())
}

/// The two lattices at the ends of a group on `run`, with the part that each point takes from them; one
/// lattice if they are the same.
fn on_ends(group: &[Own], run: &Run) -> Vec<PointsOnRun> {
    let (low, high) = ends(group);
    let on = |origin: f64, adds: bool, part: &dyn Fn(&Own) -> f64| PointsOnRun {
        lattice: Lattice {
            origin,
            ..group[0].lattice
        },
        run: run.clone(),
        points: group
            .iter()
            .map(|p| (p.point, (p.index - run.start) as usize, part(p)))
            .collect(),
        adds,
    };
    if low == high {
        return vec![on(low, false, &|_| 1.0)];
    }
    let part = |p: &Own| (p.lattice.origin - low) / (high - low);
    vec![on(low, false, &|p| 1.0 - part(p)), on(high, true, &part)]
}
