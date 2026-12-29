//! Where a graph with operators reads the curve of a node.
//!
//! The value at a point needs the inputs of an operator at other points, also beyond the ends of the
//! data. That matters to a node that has no value everywhere, a `reference` with a table.

use std::ops::Range;

use spectrafit_types::{CoreError, FitGraphSpec, OperatorGrid};

use super::grid::{index_on, nearest_index};
use super::kernel::Rule;
use super::pass::{is_of_dataset, parts, Part, Run};
use super::Operators;
use crate::compiler::CompiledGraph;

/// The number of points that are asked one by one.
const FEW_POINTS: usize = 16;

impl Operators {
    /// The run of its inputs that the operator at `position` reads for the values on `run`.
    pub(super) fn input_run(&self, position: usize, dataset: usize, run: &Run) -> Run {
        let operator = &self.list[position];
        let grid = &operator.grids[dataset];
        let n = grid.n_points as isize;
        match operator.rule {
            Rule::Line(_) | Rule::Table(_) => {
                let half = grid.half_width as isize;
                run.start - half..run.end + half
            }
            Rule::Shirley { binding: true } | Rule::Tougaard { binding: true } => 0..run.end.max(1),
            Rule::Shirley { binding: false } | Rule::Tougaard { binding: false } => {
                run.start.min(n - 1)..n
            }
        }
    }

    /// The smallest run that holds every place where the model on `run` reads the curve of `node`.
    ///
    /// Every operator is asked once, for all places at which its curve is read: what it reads for a run
    /// holds what it reads for a part of it, and no more than two ends of two parts.
    pub(super) fn run_of_node(&self, node: usize, dataset: usize, run: &Run) -> Run {
        let summand = |replaced: &Option<usize>| replaced.is_none().then(|| run.clone());
        let mut read: Vec<Option<Run>> = self.replaced_by.iter().map(summand).collect();
        for &position in self.order.iter().rev() {
            let Some(own) = &read[self.n_kernels + position] else {
                continue;
            };
            let wide = self.input_run(position, dataset, own);
            for &input in &self.list[position].inputs {
                read[input] = Some(match &read[input] {
                    None => wide.clone(),
                    Some(old) => old.start.min(wide.start)..old.end.max(wide.end),
                });
            }
        }
        read.swap_remove(node).unwrap_or_else(|| run.clone())
    }

    /// The lowest and the highest coordinate at which the value at `x` reads the curve of `node`.
    fn read_for(&self, node: usize, dataset: usize, grid: &OperatorGrid, x: f64) -> [f64; 2] {
        // The lattice of the evaluation, so that both agree on a place at the end of a table.
        let (i, origin) = match index_on(grid, x) {
            Some(i) => (i, grid.start),
            None => {
                let i = nearest_index(grid, x);
                (i, x - i as f64 * grid.step)
            }
        };
        let run = self.run_of_node(node, dataset, &(i..i + 1));
        [run.start, run.end - 1].map(|end| origin + end as f64 * grid.step)
    }

    /// [`read_for`](Self::read_for) for all points `x` together, with one walk through the operators. `None`
    /// unless all of them lie on `grid`.
    fn read_on_grid(
        &self,
        node: usize,
        dataset: usize,
        grid: &OperatorGrid,
        x: &[f64],
    ) -> Option<[f64; 2]> {
        let mut run: Option<Run> = None;
        for &x in x {
            let i = index_on(grid, x)?;
            let old = run.unwrap_or(i..i + 1);
            run = Some(old.start.min(i)..old.end.max(i + 1));
        }
        let run = self.run_of_node(node, dataset, &run?);
        Some([run.start, run.end - 1].map(|end| grid.start + end as f64 * grid.step))
    }

    /// Two places with all between them that the values at `x` read of `node`. They are the outermost ones for points on
    /// `grid`; for others they lie up to two steps further out. `None` when a point is no finite number.
    fn read_within(
        &self,
        node: usize,
        dataset: usize,
        grid: &OperatorGrid,
        x: &[f64],
    ) -> Option<[f64; 2]> {
        if let Some(read) = self.read_on_grid(node, dataset, grid, x) {
            return Some(read);
        }
        if !x.iter().all(|x| x.is_finite()) {
            return None;
        }
        // A point lies within half a step of the one of the grid that stands for it.
        let indices = || x.iter().map(|&x| nearest_index(grid, x));
        let run = self.run_of_node(node, dataset, &(indices().min()?..indices().max()? + 1));
        Some([run.start - 1, run.end].map(|end| grid.start + end as f64 * grid.step))
    }

    /// The first of the points `x` whose value reads `node` at a place that `refused` finds outside, where
    /// `refused` gets the two outermost places of one or more points.
    ///
    /// A stretch of points that stays inside is passed over as a whole, so points on `grid` take a number of
    /// walks through the operators that grows with the logarithm of theirs. Points beside it are asked one by one where
    /// a stretch comes within two steps of the outside.
    pub(super) fn first_outside(
        &self,
        node: usize,
        dataset: usize,
        grid: &OperatorGrid,
        x: &[f64],
        refused: &impl Fn(&[f64; 2]) -> bool,
    ) -> Option<usize> {
        if x.len() <= FEW_POINTS {
            let mut each = x.iter();
            return each.position(|&x| refused(&self.read_for(node, dataset, grid, x)));
        }
        let read = self.read_within(node, dataset, grid, x);
        if read.is_some_and(|read| !refused(&read)) {
            return None;
        }
        let (before, after) = x.split_at(x.len() / 2);
        self.first_outside(node, dataset, grid, before, refused)
            .or_else(|| {
                let in_after = self.first_outside(node, dataset, grid, after, refused)?;
                Some(before.len() + in_after)
            })
    }
}

/// The lowest and the highest coordinate at which a fit of `graph` to the points `x` of `dataset` reads the
/// curve of the node at `node`, `None` without a point.
///
/// Without operators those are the ends of `x`. `graph` comes from
/// [`resolve_operators`](super::resolve_operators).
#[must_use]
pub fn coordinates_read(
    graph: &FitGraphSpec,
    node: usize,
    dataset: usize,
    x: &[f64],
) -> Option<(f64, f64)> {
    let operators = Operators::bind(graph);
    let resolved = operators.as_ref().and_then(|operators| {
        let grid = operators.list.first()?.grids.get(dataset)?;
        Some((operators, grid))
    });
    if let Some((operators, grid)) = resolved {
        if let Some([low, high]) = operators.read_on_grid(node, dataset, grid, x) {
            return Some((low, high));
        }
    }
    let read = |&x: &f64| match resolved {
        Some((operators, grid)) => operators.read_for(node, dataset, grid, x),
        None => [x, x],
    };
    let all = x.iter().map(read);
    all.reduce(|[low, high], [l, h]| [low.min(l), high.max(h)])
        .map(|[low, high]| (low, high))
}

/// The first point of all datasets whose value reads a node where the node has none, with the
/// refusal of that node, its id and whether an operator reads that place for the point.
///
/// # Errors
/// [`GraphError::OperatorWithoutGrid`](crate::GraphError::OperatorWithoutGrid).
pub(crate) fn first_refusal(
    cg: &CompiledGraph,
    operators: &Operators,
    params: &[Vec<f64>],
    x: &[f64],
) -> Result<Option<Refusal>, CoreError> {
    let mut first: Option<Refusal> = None;
    let parts = parts(cg, operators, x.len())?;
    for (source, params) in params.iter().enumerate().take(operators.n_kernels) {
        let primitive = &cg.nodes[source].primitive;
        // Most nodes have a value everywhere, and no place is asked for.
        if primitive.check(&[f64::MIN, f64::MAX], params).is_ok() {
            continue;
        }
        for Part {
            dataset,
            points,
            grid,
        } in &parts
        {
            if !is_of_dataset(cg, source, *dataset) {
                continue;
            }
            let before = first
                .as_ref()
                .map_or(points.end, |f| f.point.min(points.end));
            let open: Range<usize> = points.start..before.max(points.start);
            let refused = |read: &[f64; 2]| primitive.check(read, params).is_err();
            let found = operators.first_outside(source, *dataset, grid, &x[open.clone()], &refused);
            let refused = found.and_then(|index| {
                let point = open.start + index;
                let read = operators.read_for(source, *dataset, grid, x[point]);
                let error = primitive.check(&read, params).err()?;
                let own = primitive.check(&x[point..=point], params).err();
                Some(Refusal {
                    point,
                    node: source,
                    by_operator: own.is_none(),
                    error: own.unwrap_or(error),
                })
            });
            first = refused.or(first);
        }
    }
    Ok(first)
}

/// A point without a value, see [`first_refusal`].
pub(crate) struct Refusal {
    /// Its number among the points of all datasets.
    pub(crate) point: usize,
    /// The node that refused.
    pub(crate) node: usize,
    /// Whether the point itself has a place on the node and an operator reads another one.
    pub(crate) by_operator: bool,
    pub(crate) error: CoreError,
}

#[cfg(test)]
mod tests {
    use super::super::pass::tests::random_graph;
    use super::super::resolve_operators;
    use super::super::tests::Random;

    use super::*;

    /// With tables that just cover and just miss the places read, the search by stretches finds the point
    /// that asking one after another finds. Points on a grid and beside it, all and a part of them,
    /// rising and falling.
    #[test]
    fn the_first_point_outside_is_that_of_asking_each() {
        let mut random = Random(11);
        let mut found = 0;
        for round in 0..400 {
            let mut x: Vec<f64> = (0..90).map(|i| 3.0 + 0.25 * f64::from(i)).collect();
            if round % 2 == 0 {
                (x[1..89].iter_mut()).for_each(|x| *x += 1e-5 * (random.next() - 0.5));
            }
            if round % 3 == 0 {
                x.reverse();
            }
            let graph = random_graph(&mut random, 1 + round % 8);
            let graph = resolve_operators(&graph, &[&x]).expect("equal steps");
            let operators = Operators::bind(&graph).expect("operators");
            let grid = operators.list[0].grids[0];
            if round % 5 == 0 {
                x.retain(|_| random.next() < 0.7);
            }
            let each = x.iter().map(|&x| operators.read_for(0, 0, &grid, x));
            let each: Vec<[f64; 2]> = each.collect();
            let low = each.iter().map(|r| r[0]).fold(f64::INFINITY, f64::min);
            let high = each.iter().map(|r| r[1]).fold(f64::NEG_INFINITY, f64::max);
            assert_eq!(coordinates_read(&graph, 0, 0, &x), Some((low, high)));
            let inner = |random: &mut Random| [0.0, 1e-6, 0.3, 9.0 * random.next()];
            for (a, b) in inner(&mut random).into_iter().zip(inner(&mut random)) {
                for (from, to) in [
                    (low, high),
                    (low + a, high),
                    (low, high - b),
                    (low + a, high - b),
                ] {
                    let refused = |r: &[f64; 2]| r[0] < from || r[1] > to;
                    let expected = each.iter().position(&refused);
                    let got = operators.first_outside(0, 0, &grid, &x, &refused);
                    assert_eq!(got, expected, "round {round}");
                    found += usize::from(expected.is_some_and(|point| point > 0));
                }
            }
        }
        assert!(found > 500, "{found}");
    }

    /// On a grid the number of questions grows with the logarithm of the number of points, whether a point is
    /// outside or not; beside it that holds while the table reaches two steps further than needed.
    #[test]
    fn few_places_are_asked_for_many_points() {
        let graph = random_graph(&mut Random(5), 6);
        let on: Vec<f64> = (0..20_000).map(f64::from).collect();
        let mut beside = on.clone();
        beside[7] += 1e-5;
        for (x, spare) in [(on, 0.0), (beside, 2.0)] {
            let graph = resolve_operators(&graph, &[&x]).expect("equal steps");
            let operators = Operators::bind(&graph).expect("operators");
            let grid = operators.list[0].grids[0];
            let (low, high) = coordinates_read(&graph, 0, 0, &x).expect("points");
            for (from, to) in [(low, high), (low, high - 1.0)] {
                let asked = std::cell::Cell::new(0);
                let refused = |r: &[f64; 2]| {
                    asked.set(asked.get() + 1);
                    r[0] < from - spare || r[1] > to + spare
                };
                operators.first_outside(0, 0, &grid, &x, &refused);
                assert!(asked.get() < 50, "{}", asked.get());
            }
        }
    }

    /// A point that is no number is outside of any table.
    #[test]
    fn a_point_that_is_no_number_is_not_passed_over() {
        let graph = random_graph(&mut Random(3), 2);
        let mut x: Vec<f64> = (0..90).map(f64::from).collect();
        let graph = resolve_operators(&graph, &[&x]).expect("equal steps");
        let operators = Operators::bind(&graph).expect("operators");
        x[50] = f64::NAN;
        let refused = |r: &[f64; 2]| !(r[0] >= -1e9 && r[1] <= 1e9);
        let grid = operators.list[0].grids[0];
        let got = operators.first_outside(0, 0, &grid, &x, &refused);
        assert_eq!(got, Some(50));
    }
}
