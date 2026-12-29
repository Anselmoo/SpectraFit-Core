//! How much a graph with operators may ask for.
//!
//! A few operators can ask for any amount of work: the ways to a curve double with every operator
//! that reads all before it, each way can need another part of the curve, and a kernel may reach
//! much further than the data. Three limits hold what an evaluation reads, and with it its memory, to a
//! multiple of what the graph has at the data, and below a fixed number:
//!
//! - [`MAX_CHAIN`] operators in a chain, because an evaluation goes down a chain by recursion;
//! - [`MAX_WAYS`] ways from the model to a curve, so that a graph that grows by doubling is refused
//!   before there are data;
//! - the values that the operators read in one evaluation, [`Operators::values_within`].
//!
//! The first two belong to the graph and [`chain_problem`] finds both. The last one needs the
//! points of the data and the reach of each kernel. These are fixed before a fit starts, so no width
//! that a fit tries can go beyond it.
//!
//! The values read are not the whole cost in time. A node can be slow at each point, such as a numerical
//! solution of rate equations, and points beside an equal grid are evaluated one by one.

use std::collections::BTreeSet;

use spectrafit_types::{FitGraphSpec, OperatorGrid, OperatorKind};

use super::kernel::Rule;
use super::pass::{length, Run};
use super::{Operator, Operators, DIRECT_POINTS};

/// The most operators that may stand in a chain, each an input of the next.
pub(super) const MAX_CHAIN: usize = 32;

/// The most ways from the model through the operators to one curve.
pub(super) const MAX_WAYS: usize = 1024;

/// The most pairs of an operator and a dataset. Each holds a grid, a cache for its kernel and an entry in the
/// result, about 800 bytes, however few points the dataset has.
pub(super) const MAX_PAIRS: usize = 1 << 20;

/// What such a pair counts beside the values that are read.
pub(super) const VALUES_PER_PAIR: usize = 64;

/// The values that operators may read on any data.
const FEW_VALUES: usize = 1 << 18;

/// The values that operators may read, as a multiple of those that the graph has at the data.
const TIMES_THE_DATA: usize = 32;

/// The same for points that lie beside an equal grid. Those close to it are evaluated on two
/// lattices, which together read [`TIMES_THE_DATA`]; more lattices are taken as far as that allows. Otherwise each
/// point is evaluated for itself, so the time also grows with the number of points.
const TIMES_THE_DATA_BESIDE: usize = 16;

/// The values that operators may read on one dataset together with those of all their kernels and of the transforms of
/// these, whatever the data. The curves of a dataset are gone before the next one is evaluated, the kernels
/// stay. This bounds the memory of a Jacobian, though not at a fixed number of bytes: the curves that operators
/// give, the Jacobian itself and the tables of the transforms are not counted. 12 to 100 bytes per value were
/// measured, the most for short kernels on long data, so a graph at the limit can need up to about 40 GB.
const MOST_VALUES: usize = 400_000_000;

/// The values that points evaluated at the same time may keep together, 1 GiB.
const KEPT_VALUES: usize = 1 << 27;

/// The positions of the operators in an order in which each comes after those it reads, where
/// `inputs` holds the positions of the operators that each one reads. An operator in a circle, or behind
/// one, is left out.
pub(super) fn inputs_first(inputs: &[Vec<usize>]) -> Vec<usize> {
    let mut readers = vec![Vec::new(); inputs.len()];
    for (position, read) in inputs.iter().enumerate() {
        for &input in read {
            readers[input].push(position);
        }
    }
    let mut open: Vec<usize> = inputs.iter().map(Vec::len).collect();
    let mut order: Vec<usize> = (0..inputs.len()).filter(|&p| open[p] == 0).collect();
    let mut next = 0;
    while let Some(&settled) = order.get(next) {
        next += 1;
        for &reader in &readers[settled] {
            open[reader] -= 1;
            if open[reader] == 0 {
                order.push(reader);
            }
        }
    }
    order
}

/// The first operator that ends a chain of more than [`MAX_CHAIN`], or else the first through which a
/// curve has more than [`MAX_WAYS`] ways to it, as a position with the cause.
///
/// `sources` holds the inputs of each operator among the nodes and then the operators of `graph`, and
/// `order` all operators, inputs first.
pub(super) fn chain_problem(
    graph: &FitGraphSpec,
    sources: &[Vec<usize>],
    order: &[usize],
) -> Option<(usize, String)> {
    let n_nodes = graph.nodes.len();
    let mut chain = vec![0; n_nodes + sources.len()];
    for &position in order {
        let below = sources[position].iter().map(|&input| chain[input]).max();
        let length = below.unwrap_or(0) + 1;
        if length > MAX_CHAIN {
            let cause = format!("it ends a chain of more than {MAX_CHAIN} operators");
            return Some((position, cause));
        }
        chain[n_nodes + position] = length;
    }
    let mut ways = vec![1; n_nodes + sources.len()];
    for (spec, inputs) in graph.operators.iter().zip(sources) {
        if spec.kind == OperatorKind::Broaden {
            inputs.iter().for_each(|&input| ways[input] = 0);
        }
    }
    for &position in order.iter().rev() {
        for &input in &sources[position] {
            // Both numbers are within the limit.
            ways[input] += ways[n_nodes + position];
            if ways[input] > MAX_WAYS {
                let id = match graph.nodes.get(input) {
                    Some(node) => &node.id,
                    None => &graph.operators[input - n_nodes].id,
                };
                let cause = format!(
                    "through it the model reads its input '{id}' in more than {MAX_WAYS} ways"
                );
                return Some((position, cause));
            }
        }
    }
    None
}

/// What [`Operators::values_within`] counts.
pub(super) struct Values {
    /// The values that all operators read in one evaluation, over all datasets.
    pub(super) read: usize,
    /// The limit for them.
    pub(super) allowed: usize,
    /// The most that are kept at a time: those of the largest dataset and the kernels of all.
    pub(super) kept: usize,
}

impl Operators {
    /// The values that all operators read in one evaluation, and the limit for them. Points on several
    /// lattices count once.
    ///
    /// The limit is [`TIMES_THE_DATA`] (or [`TIMES_THE_DATA_BESIDE`]) times the values that the graph has at
    /// the points of the data, a curve and a derivative over every parameter for each node and operator, or
    /// [`FEW_VALUES`] if that is more. Another is [`MOST_VALUES`] for one dataset, which also counts the
    /// kernels of all; several lattices of so many values are evaluated one after the other. What an evaluation
    /// keeps and what it calculates both grow with the values read. `n_params` holds the number of parameters
    /// of each source, be they free or not, so that holding one makes no graph usable that was not.
    ///
    /// # Errors
    /// The operator with which the values go beyond a limit, and that limit.
    pub(super) fn values_within(&self, n_params: &[usize]) -> Result<Values, (&str, usize)> {
        let grids = || self.list.first().into_iter().flat_map(|o| &o.grids);
        let n_points = grids().map(|grid| grid.n_points).sum::<usize>();
        if n_points == 0 {
            return Ok(Values {
                read: 0,
                allowed: FEW_VALUES,
                kept: 0,
            });
        }
        let own = n_params.iter().map(|n| 1 + n).sum::<usize>();
        let times = match grids().all(|grid| grid.aligned) {
            true => TIMES_THE_DATA,
            false => TIMES_THE_DATA_BESIDE,
        };
        let of_the_data = times.saturating_mul(n_points.saturating_mul(own));
        let allowed = FEW_VALUES.max(of_the_data);
        let largest = grids().map(|grid| grid.n_points).max().unwrap_or(1);
        let at_a_point = [
            (allowed / n_points, allowed),
            (MOST_VALUES / largest, MOST_VALUES),
        ];
        let (most, limit) = at_a_point[0].min(at_a_point[1]);
        let count = || {
            let widths = self
                .input_widths(n_params, most)
                .map_err(|position| (position, limit))?;
            // Every dataset has kernels of its own, and a fit keeps them all.
            let (mut read, mut kernels, mut largest) = (0_usize, 0_usize, 0_usize);
            for (dataset, grid) in grids().enumerate() {
                let mut of_dataset = 0_usize;
                self.each_run(dataset, 0..grid.n_points as isize, |position, wide| {
                    let values = length(wide).saturating_mul(widths[position]);
                    let kernel = self.kernel_values(position, dataset, length(wide), n_params);
                    read = read.saturating_add(values);
                    of_dataset = of_dataset.saturating_add(values);
                    kernels = kernels.saturating_add(kernel);
                    let kept = of_dataset.saturating_add(kernels);
                    match (read > allowed, kept > MOST_VALUES) {
                        (true, _) => Err((position, allowed)),
                        (_, true) => Err((position, MOST_VALUES)),
                        _ => Ok(()),
                    }
                })?;
                largest = largest.max(of_dataset);
            }
            Ok(Values {
                read,
                allowed,
                kept: largest.saturating_add(kernels),
            })
        };
        count().map_err(|(position, limit)| (self.list[position].id.as_str(), limit))
    }

    /// The values of the kernel of an operator that reads its inputs on `n_input` points: the weights and
    /// their transform, and the same for the derivative over each of its parameters.
    fn kernel_values(
        &self,
        position: usize,
        dataset: usize,
        n_input: usize,
        n_params: &[usize],
    ) -> usize {
        let operator = &self.list[position];
        let (n_kernel, transformed) = match operator.rule {
            Rule::Line(_) | Rule::Table(_) => (2 * operator.grids[dataset].half_width + 1, n_input),
            // The input goes on with zeros for as many points.
            Rule::Tougaard { .. } => (n_input, 2 * n_input),
            Rule::Shirley { .. } => return 0,
        };
        let of_each = match n_kernel > DIRECT_POINTS {
            true => n_kernel + transformed,
            false => n_kernel,
        };
        of_each.saturating_mul(1 + n_params[self.n_kernels + position])
    }

    /// How many points of a dataset, each with a lattice of its own, may be evaluated at a time, so
    /// that together they keep about [`KEPT_VALUES`]; at least one.
    pub(super) fn points_at_a_time(
        &self,
        dataset: usize,
        grid: &OperatorGrid,
        n_params: &[usize],
    ) -> usize {
        // Neither step can fail without a limit.
        let widths = self.input_widths(n_params, usize::MAX);
        let widths = widths.unwrap_or_default();
        let mut read = 0_usize;
        let run = 0..grid.n_points as isize;
        let _ = self.each_run(dataset, run, |position, wide| {
            read = read.saturating_add(length(wide).saturating_mul(widths[position]));
            Ok::<_, std::convert::Infallible>(())
        });
        (KEPT_VALUES / read.max(1)).max(1)
    }

    /// For each operator the values that its inputs have at a point: the curve of each and its derivatives
    /// over all parameters it depends on.
    ///
    /// # Errors
    /// The position of the operator with which their sum exceeds `most`. An operator reads its inputs at as many
    /// points as the data have, or more, so the graph then is beyond a limit of `most` per point.
    pub(super) fn input_widths(
        &self,
        n_params: &[usize],
        most: usize,
    ) -> Result<Vec<usize>, usize> {
        let mut below: Vec<Vec<usize>> = vec![Vec::new(); self.list.len()];
        let mut widths = vec![0; self.list.len()];
        let mut sum = 0;
        for &position in &self.order {
            let mut sources = vec![self.n_kernels + position];
            for &input in &self.list[position].inputs {
                let of_input = match input.checked_sub(self.n_kernels) {
                    None => &[input][..],
                    Some(operator) => &below[operator],
                };
                let width = 1 + of_input.iter().map(|&s| n_params[s]).sum::<usize>();
                widths[position] += width;
                sum += width;
                if sum > most {
                    return Err(position);
                }
                sources.extend_from_slice(of_input);
            }
            sources.sort_unstable();
            sources.dedup();
            below[position] = sources;
        }
        Ok(widths)
    }

    /// Go through the runs of points on which an evaluation of `run` calculates the operators, each once,
    /// and give `read` the operator with the run it reads of its inputs. The result holds the runs
    /// of every source. They are those of the evaluation, which keeps a curve per source and run.
    pub(super) fn each_run<E>(
        &self,
        dataset: usize,
        run: Run,
        mut read: impl FnMut(usize, &Run) -> Result<(), E>,
    ) -> Result<Vec<BTreeSet<(isize, isize)>>, E> {
        let mut runs: Vec<BTreeSet<(isize, isize)>> = vec![BTreeSet::new(); self.replaced_by.len()];
        if length(&run) == 0 {
            return Ok(runs);
        }
        for (own, replaced) in runs.iter_mut().zip(&self.replaced_by) {
            if replaced.is_none() {
                own.insert((run.start, run.end));
            }
        }
        for &position in self.order.iter().rev() {
            let own = std::mem::take(&mut runs[self.n_kernels + position]);
            for &(start, end) in &own {
                let wide = self.input_run(position, dataset, &(start..end));
                read(position, &wide)?;
                for &input in &self.list[position].inputs {
                    runs[input].insert((wide.start, wide.end));
                }
            }
            runs[self.n_kernels + position] = own;
        }
        Ok(runs)
    }

    /// What makes the operators read less, for the message of a graph beyond the limit of the values: only what
    /// this graph has.
    pub(super) fn advice(&self) -> String {
        let is_long = |operator: &&Operator| {
            let mut grids = operator.grids.iter();
            grids.any(|grid| grid.n_points > 0 && 2 * grid.half_width >= grid.n_points)
        };
        let long = || self.list.iter().filter(is_long);
        let inputs = || self.list.iter().map(|operator| &operator.inputs);
        let nested = |all: &Vec<usize>| all.iter().any(|&input| input >= self.n_kernels);
        let all = [
            (
                "a shorter window",
                long().any(|o| matches!(o.rule, Rule::Line(_))),
            ),
            (
                "a shorter kernel table",
                long().any(|o| matches!(o.rule, Rule::Table(_))),
            ),
            ("fewer nested operators", inputs().any(nested)),
            (
                "fewer inputs per operator",
                inputs().any(|all| all.len() > 1),
            ),
        ];
        let fitting: Vec<&str> = all
            .iter()
            .filter(|(_, fits)| *fits)
            .map(|(a, _)| *a)
            .collect();
        match fitting.is_empty() {
            true => "fewer operators or fewer points".to_owned(),
            false => fitting.join(" or "),
        }
    }
}
