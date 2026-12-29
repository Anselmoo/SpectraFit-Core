//! The one evaluation of a graph with operators.

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::rc::Rc;

use rayon::prelude::*;
use spectrafit_models::primitive::Points;
use spectrafit_models::Tangent;
use spectrafit_types::{CoreError, OperatorGrid};

use super::almost_even::shared_lattices;
use super::background::integral_to_the_end;
use super::grid::{index_on, nearest_index, ROUNDINGS};
use super::kernel::Rule;
use super::Operators;
use crate::compiler::CompiledGraph;
use crate::error::GraphError;
use crate::executor::should_parallel;

use std::sync::atomic::Ordering;

/// The columns of a row-major Jacobian that are asked for.
#[derive(Clone, Copy)]
pub(crate) struct Columns<'a> {
    /// `(parameter, column)` for every wanted parameter of each node and operator.
    pub(crate) of_node: &'a [Vec<(usize, usize)>],
    /// The same parameters as tangents.
    pub(crate) tangents: &'a [Vec<Tangent>],
    pub(crate) n_cols: usize,
}

/// What an evaluation asks for, and where it goes.
pub(crate) struct Asked<'a> {
    /// The value at every point.
    pub(crate) values: Option<&'a mut [f64]>,
    /// The columns of the Jacobian and their zeros, one row per point.
    pub(crate) columns: Option<(Columns<'a>, &'a mut [f64])>,
}

/// A curve on a run of points, with its derivative for every column it has a part in.
#[derive(Clone, Default)]
struct Curve {
    /// Empty when nobody asks for it.
    value: Vec<f64>,
    columns: BTreeMap<usize, Vec<f64>>,
}

impl Curve {
    fn add(&mut self, other: &Curve) {
        add(&mut self.value, &other.value);
        for (&column, derivative) in &other.columns {
            self.add_column(column, derivative.clone());
        }
    }

    fn add_column(&mut self, column: usize, derivative: Vec<f64>) {
        add(self.columns.entry(column).or_default(), &derivative);
    }
}

/// Add `other` to `sum`, which may be empty for zeros.
fn add(sum: &mut Vec<f64>, other: &[f64]) {
    if sum.is_empty() {
        sum.extend_from_slice(other);
        return;
    }
    for (slot, value) in sum.iter_mut().zip(other) {
        *slot += value;
    }
}

/// Equally spaced points: number `i` lies at `origin + i·step`.
#[derive(Clone, Copy)]
pub(super) struct Lattice {
    pub(super) origin: f64,
    pub(super) step: f64,
}

impl Lattice {
    /// The points of `grid`.
    fn of(grid: &OperatorGrid) -> Self {
        Self {
            origin: grid.start,
            step: grid.step,
        }
    }

    /// The lattice through `x` with the step of `grid`, on which `x` has its position in the grid.
    pub(super) fn through(grid: &OperatorGrid, x: f64) -> Self {
        Self {
            origin: x - nearest_index(grid, x) as f64 * grid.step,
            step: grid.step,
        }
    }

    /// The coordinate of point `i`; `onset` itself where it differs from it by rounding only, so that a curve that
    /// starts on a point starts there and not a step later.
    pub(super) fn at(&self, i: isize, onset: Option<f64>) -> f64 {
        let x = self.origin + i as f64 * self.step;
        let rounding = ROUNDINGS * f64::EPSILON * self.origin.abs().max(x.abs());
        onset.filter(|o| (x - o).abs() <= rounding).unwrap_or(x)
    }
}

pub(super) type Run = Range<isize>;

pub(super) fn length(run: &Run) -> usize {
    usize::try_from(run.end - run.start).unwrap_or(0)
}

/// The curves of the nodes and operators on one lattice of one dataset.
struct Curves<'a> {
    cg: &'a CompiledGraph,
    operators: &'a Operators,
    params: &'a [Vec<f64>],
    columns: Option<Columns<'a>>,
    dataset: usize,
    lattice: Lattice,
    /// Whether a value is needed anywhere, be it for the derivative over a parameter of an operator.
    needs_value: bool,
    made: HashMap<(usize, isize, isize), Rc<Curve>>,
}

impl Curves<'_> {
    /// The curve of a node or an operator.
    fn of(&mut self, source: usize, run: Run) -> Result<Rc<Curve>, CoreError> {
        let key = (source, run.start, run.end);
        if let Some(made) = self.made.get(&key) {
            return Ok(Rc::clone(made));
        }
        let curve = match source.checked_sub(self.operators.n_kernels) {
            None => self.node(source, run)?,
            Some(position) => self.operator(position, run)?,
        };
        let curve = Rc::new(curve);
        self.made.insert(key, Rc::clone(&curve));
        Ok(curve)
    }

    /// The columns of the parameters of a node or operator.
    fn wanted(&self, source: usize) -> &[(usize, usize)] {
        self.columns.map_or(&[], |c| &c.of_node[source])
    }

    fn node(&self, source: usize, run: Run) -> Result<Curve, CoreError> {
        let onset = self.cg.nodes[source].primitive.onset(&self.params[source]);
        let x: Vec<f64> = run.map(|i| self.lattice.at(i, onset)).collect();
        self.node_at(source, &x)
    }

    /// The curve of a node at the coordinates `x`.
    fn node_at(&self, source: usize, x: &[f64]) -> Result<Curve, CoreError> {
        let node = &self.cg.nodes[source];
        let (primitive, params) = (&node.primitive, &self.params[source]);
        let named = |error: CoreError| error.at_node(&node.id);
        let mut curve = Curve::default();
        if self.needs_value {
            curve.value = vec![0.0; x.len()];
            let done = primitive.eval(Points::slice(x), params, &mut curve.value);
            done.map_err(named)?;
        }
        let wanted = self.wanted(source);
        if let Some(columns) = self.columns.filter(|_| !wanted.is_empty()) {
            let tangents = &columns.tangents[source];
            let mut partials = vec![0.0; x.len() * tangents.len()];
            let done = primitive.jvp(Points::slice(x), params, tangents, &mut partials);
            done.map_err(named)?;
            for &(local, column) in wanted {
                let partials = partials.iter().skip(local).step_by(tangents.len());
                curve.columns.insert(column, partials.copied().collect());
            }
        }
        Ok(curve)
    }

    /// The curve of a node at the points `x` of the dataset, each on the lattice through it.
    fn at_points(&self, source: usize, x: &[f64]) -> Result<Curve, CoreError> {
        let grid = &self.operators.list[0].grids[self.dataset];
        let onset = self.cg.nodes[source].primitive.onset(&self.params[source]);
        let own = |&x: &f64| Lattice::through(grid, x).at(nearest_index(grid, x), onset);
        self.node_at(source, &x.iter().map(own).collect::<Vec<f64>>())
    }

    /// The curve of a node or an operator as an operator takes it: on the onset of a node the mean of
    /// both sides, see [`Model::onset`](spectrafit_models::Model::onset).
    fn input(&mut self, source: usize, run: Run) -> Result<Rc<Curve>, CoreError> {
        let mut curve = self.of(source, run.clone())?;
        let primitive = &self.cg.nodes[source].primitive;
        let Some(onset) = primitive.onset(&self.params[source]) else {
            return Ok(curve);
        };
        if let Some(point) = run
            .into_iter()
            .position(|i| self.lattice.at(i, Some(onset)) == onset)
        {
            let curve = Rc::make_mut(&mut curve);
            let columns = curve.columns.values_mut();
            for values in columns.chain([&mut curve.value]) {
                if let Some(value) = values.get_mut(point) {
                    *value *= 0.5;
                }
            }
        }
        Ok(curve)
    }

    /// The sum of the curves of `sources`, for an operator.
    fn sum(&mut self, sources: &[usize], run: Run) -> Result<Rc<Curve>, CoreError> {
        if let [only] = sources {
            return self.input(*only, run);
        }
        let mut sum = Curve::default();
        for &source in sources {
            sum.add(&*self.input(source, run.clone())?);
        }
        Ok(Rc::new(sum))
    }

    fn operator(&mut self, position: usize, run: Run) -> Result<Curve, CoreError> {
        let operators = self.operators;
        let operator = &operators.list[position];
        match operator.rule {
            Rule::Line(_) | Rule::Table(_) => {
                let wide = self.widened(position, &run);
                let input = self.sum(&operator.inputs, wide)?;
                self.broadened(position, &input)
            }
            Rule::Shirley { binding } => {
                let input = self.losses(position, binding, &run)?;
                self.shirley(position, &input, binding, length(&run))
            }
            Rule::Tougaard { binding } => {
                let input = self.losses(position, binding, &run)?;
                self.tougaard(position, &input, binding, length(&run))
            }
        }
    }

    /// The run whose points a broadened `run` needs.
    fn widened(&self, position: usize, run: &Run) -> Run {
        self.operators.input_run(position, self.dataset, run)
    }

    /// The convolution of `input`, which is longer than the result by the kernel less one point.
    fn broadened(&self, position: usize, input: &Curve) -> Result<Curve, CoreError> {
        let n_kernel = 2 * self.operators.list[position].grids[self.dataset].half_width + 1;
        self.convolved(position, n_kernel, input)
    }

    /// `input` through the kernel of an operator, with the derivatives over its parameters.
    fn convolved(
        &self,
        position: usize,
        n_kernel: usize,
        input: &Curve,
    ) -> Result<Curve, CoreError> {
        let operator = &self.operators.list[position];
        let source = self.operators.n_kernels + position;
        let params = &self.params[source];
        let columns = input.columns.values().map(Vec::len);
        let n_input = columns.chain([input.value.len()]).max().unwrap_or(0);
        let weights = || operator.rule.weights(params, self.lattice.step, n_kernel);
        let plans = &self.operators.plans;
        let kernel =
            operator.caches[self.dataset].get(params, n_kernel, n_input, plans, weights)?;
        let mut curve = Curve::default();
        if self.needs_value {
            let wanted = self.wanted(source);
            let own: Vec<usize> = wanted.iter().map(|&(local, _)| local).collect();
            let made = kernel.apply(&input.value, &own)?;
            curve.value = made.value;
            for (&(_, column), derivative) in wanted.iter().zip(made.derivatives) {
                curve.add_column(column, derivative);
            }
        }
        for (&column, derivative) in &input.columns {
            curve.add_column(column, kernel.apply(derivative, &[])?.value);
        }
        Ok(curve)
    }

    /// The sum of the inputs of a background, from each point of `run` over all points it takes
    /// electrons from. It starts at the first point of `run` for kinetic energies, and at its last one
    /// and backwards for binding energies.
    fn losses(&mut self, position: usize, binding: bool, run: &Run) -> Result<Curve, CoreError> {
        let operators = self.operators;
        let needed = operators.input_run(position, self.dataset, run);
        // Points beyond the end of the data have no background and no input.
        let missing = if binding {
            0
        } else {
            length(&(needed.start..run.start))
        };
        let input = self.sum(&operators.list[position].inputs, needed)?;
        let turned = |values: &Vec<f64>| -> Vec<f64> {
            if binding {
                values.iter().rev().copied().collect()
            } else {
                values.iter().skip(missing).copied().collect()
            }
        };
        let columns = input.columns.iter();
        Ok(Curve {
            value: turned(&input.value),
            columns: columns.map(|(&c, d)| (c, turned(d))).collect(),
        })
    }

    /// `k` times the integral of `input` from each of the first `n` points on.
    fn shirley(
        &self,
        position: usize,
        input: &Curve,
        binding: bool,
        n: usize,
    ) -> Result<Curve, CoreError> {
        let source = self.operators.n_kernels + position;
        let k = self.params[source][0];
        let step = self.lattice.step;
        let integral = |f: &[f64], factor: f64| {
            let mut out = vec![0.0; n];
            integral_to_the_end(f, &mut out);
            for value in &mut out {
                *value *= factor;
            }
            if binding {
                out.reverse();
            }
            out
        };
        let mut curve = Curve::default();
        if self.needs_value {
            curve.value = integral(&input.value, k * step);
            for &(_, column) in self.wanted(source) {
                curve.add_column(column, integral(&input.value, step));
            }
        }
        for (&column, derivative) in &input.columns {
            curve.add_column(column, integral(derivative, k * step));
        }
        Ok(curve)
    }

    /// The integral of `input` from each of the first `n` points on, with the loss function.
    fn tougaard(
        &self,
        position: usize,
        input: &Curve,
        binding: bool,
        n: usize,
    ) -> Result<Curve, CoreError> {
        let columns = input.columns.values().map(Vec::len);
        let n_kernel = columns.chain([input.value.len()]).max().unwrap_or(0).max(1);
        // The input is 0 beyond the data. The trapezoidal rule takes half of its last value.
        let padded = |f: &Vec<f64>| -> Vec<f64> {
            let mut f = f.clone();
            if let Some(last) = f.last_mut() {
                *last *= 0.5;
            }
            f.resize(n + n_kernel - 1, 0.0);
            f
        };
        let mut long = Curve::default();
        if self.needs_value {
            long.value = padded(&input.value);
        }
        let columns = input.columns.iter();
        long.columns = columns.map(|(&c, d)| (c, padded(d))).collect();
        let mut curve = self.convolved(position, n_kernel, &long)?;
        if binding {
            curve.value.reverse();
            curve.columns.values_mut().for_each(|c| c.reverse());
        }
        Ok(curve)
    }

    /// What a node or background adds to the model: its curve, broadened where a `broaden` stands
    /// in its place.
    fn component(&mut self, source: usize, run: Run) -> Result<Rc<Curve>, CoreError> {
        let mut chain = Vec::new();
        let mut last = source;
        while let Some(position) = self.operators.replaced_by[last] {
            chain.push(position);
            last = self.operators.n_kernels + position;
        }
        let outside_in = chain.iter().rev();
        let widest = outside_in.fold(run, |run, &position| self.widened(position, &run));
        let mut curve = match chain.is_empty() {
            true => self.of(source, widest)?,
            false => self.input(source, widest)?,
        };
        for &position in &chain {
            curve = Rc::new(self.broadened(position, &curve)?);
        }
        Ok(curve)
    }
}

/// One dataset as a part of all points, with its grid for the operators.
pub(super) struct Part {
    pub(super) dataset: usize,
    pub(super) points: Range<usize>,
    pub(super) grid: OperatorGrid,
}

/// The datasets of `n_points` points.
pub(super) fn parts(
    cg: &CompiledGraph,
    operators: &Operators,
    n_points: usize,
) -> Result<Vec<Part>, CoreError> {
    let offsets = match cg.dataset_offsets.as_slice() {
        [] => &[0, n_points],
        offsets => offsets,
    };
    for operator in &operators.list {
        if operator.grids.len() + 1 != offsets.len() || offsets.last() != Some(&n_points) {
            return Err(GraphError::OperatorWithoutGrid(operator.id.clone()).into());
        }
    }
    let grids = &operators.list[0].grids;
    let parts = offsets.windows(2).zip(grids).enumerate();
    Ok(parts
        .map(|(dataset, (ends, &grid))| Part {
            dataset,
            points: ends[0]..ends[1],
            grid,
        })
        .collect())
}

/// The nodes and operators whose curves add up to the model on a dataset.
fn summands(cg: &CompiledGraph, operators: &Operators, dataset: usize) -> Vec<usize> {
    let of_dataset = |i: usize| is_of_dataset(cg, i, dataset);
    let sources = 0..operators.replaced_by.len();
    let sources = sources.filter(|&i| operators.replaced_by[i].is_none() && of_dataset(i));
    sources.collect()
}

/// Whether node `i` belongs to `dataset`, or to all of them. With one dataset every node does.
pub(super) fn is_of_dataset(cg: &CompiledGraph, i: usize, dataset: usize) -> bool {
    cg.dataset_offsets.len() <= 2 || cg.nodes[i].dataset_index.is_none_or(|d| d == dataset)
}

/// Evaluate a graph with operators at the points `x` of all datasets, as far as `asked`.
///
/// A dataset is one run of points when all of them lie on its grid. Points close to it share a
/// few lattices, see [`almost_even`](super::almost_even). Otherwise each point has a lattice of its own
/// through it.
///
/// # Errors
/// Whatever a node refuses, and [`GraphError::OperatorWithoutGrid`] for a graph that did not go
/// through [`resolve_operators`](super::resolve_operators) with these datasets.
pub(crate) fn pass(
    cg: &CompiledGraph,
    operators: &Operators,
    params: &[Vec<f64>],
    x: &[f64],
    asked: Asked<'_>,
) -> Result<(), CoreError> {
    operators.passes.fetch_add(1, Ordering::Relaxed);
    let columns = asked.columns.as_ref().map(|(columns, _)| *columns);
    let of_operators = |c: Columns<'_>| {
        let of_operators = &c.of_node[operators.n_kernels..][..operators.list.len()];
        of_operators.iter().any(|wanted| !wanted.is_empty())
    };
    let needs_value = asked.values.is_some() || columns.is_some_and(of_operators);
    let mut out = asked;
    for part in parts(cg, operators, x.len())? {
        let first = part.points.start;
        let x = &x[part.points.clone()];
        let curves_on = |lattice: Lattice| Curves {
            cg,
            operators,
            params,
            columns,
            dataset: part.dataset,
            lattice,
            needs_value,
            made: HashMap::new(),
        };
        let runs = runs(cg, operators, params, &part.grid, x);
        let sources = summands(cg, operators, part.dataset).into_iter();
        let (at_points, sources): (Vec<usize>, Vec<usize>) =
            sources.partition(|&source| runs.shared && operators.leaves_alone(source));
        for_runs(cg, operators, &part, runs.each, |run| {
            let mut curves = curves_on(run.lattice);
            let mut sum = Curve::default();
            for &source in &sources {
                sum.add(&*curves.of(source, run.run.clone())?);
            }
            Ok(sum)
        })?
        .into_iter()
        .for_each(|(run, sum)| {
            for &(point, i, part) in &run.points {
                if let Some(values) = &mut out.values {
                    let value = sum.value.get(i).copied().unwrap_or(0.0);
                    run.put(&mut values[first + point], part * value);
                }
                if let Some((columns, data)) = &mut out.columns {
                    let row = &mut data[(first + point) * columns.n_cols..][..columns.n_cols];
                    for (&column, derivative) in &sum.columns {
                        run.put(&mut row[column], part * derivative[i]);
                    }
                }
            }
        });
        for source in at_points {
            let curve = curves_on(Lattice::of(&part.grid)).at_points(source, x)?;
            if let Some(values) = &mut out.values {
                for (slot, value) in values[first..].iter_mut().zip(&curve.value) {
                    *slot += value;
                }
            }
            if let Some((columns, data)) = &mut out.columns {
                let rows = data[first * columns.n_cols..].chunks_exact_mut(columns.n_cols);
                for (point, row) in rows.take(x.len()).enumerate() {
                    for (&column, derivative) in &curve.columns {
                        row[column] += derivative[point];
                    }
                }
            }
        }
    }
    Ok(())
}

/// A run of a lattice and the points of the dataset on it, each as its number in the dataset, its
/// position in the run and the part of the value there that it takes.
pub(super) struct PointsOnRun {
    pub(super) lattice: Lattice,
    pub(super) run: Run,
    pub(super) points: Vec<(usize, usize, f64)>,
    /// Whether the points have taken the other part from an earlier run.
    pub(super) adds: bool,
}

impl PointsOnRun {
    /// Point number `point` alone, at position `i` of `lattice`.
    pub(super) fn single(point: usize, i: isize, lattice: Lattice) -> Self {
        Self {
            lattice,
            run: i..i + 1,
            points: vec![(point, 0, 1.0)],
            adds: false,
        }
    }

    /// Write `value` of a point of this run to `slot`, or add it.
    fn put(&self, slot: &mut f64, value: f64) {
        if self.adds {
            *slot += value;
        } else {
            *slot = value;
        }
    }
}

/// The runs that hold the points of a dataset.
struct Runs {
    each: Vec<PointsOnRun>,
    /// Whether points beside the grid share lattices. A node that no operator reads is then
    /// evaluated at the points themselves.
    shared: bool,
}

/// The runs that hold the points `x` of a dataset with this `grid`.
fn runs(
    cg: &CompiledGraph,
    operators: &Operators,
    params: &[Vec<f64>],
    grid: &OperatorGrid,
    x: &[f64],
) -> Runs {
    let on_grid: Option<Vec<isize>> = x.iter().map(|&x| index_on(grid, x)).collect();
    if let Some(indices) = on_grid {
        let ends = indices.iter().min().zip(indices.iter().max());
        let run = ends.map(|(&low, &high)| PointsOnRun {
            lattice: Lattice::of(grid),
            run: low..high + 1,
            points: indices
                .iter()
                .enumerate()
                .map(|(point, i)| (point, (i - low) as usize, 1.0))
                .collect(),
            adds: false,
        });
        return Runs {
            each: run.into_iter().collect(),
            shared: false,
        };
    }
    if let Some(each) = shared_lattices(cg, operators, params, grid, x) {
        return Runs { each, shared: true };
    }
    let own = |(point, &x): (usize, &f64)| {
        PointsOnRun::single(point, nearest_index(grid, x), Lattice::through(grid, x))
    };
    Runs {
        each: x.iter().enumerate().map(own).collect(),
        shared: false,
    }
}

/// Evaluate `curve` on each of the `runs` of a dataset, in their order. Runs of single points go in parallel, as
/// many at a time as the memory allows.
fn for_runs<T: Send>(
    cg: &CompiledGraph,
    operators: &Operators,
    part: &Part,
    runs: Vec<PointsOnRun>,
    curve: impl Fn(&PointsOnRun) -> Result<T, CoreError> + Sync,
) -> Result<Vec<(PointsOnRun, T)>, CoreError> {
    let grid = &part.grid;
    let evaluate = |run: PointsOnRun| {
        let made = curve(&run)?;
        Ok((run, made))
    };
    if runs.len() > 1 && should_parallel(runs.len(), grid.n_points) {
        let n_params: Vec<usize> = cg.nodes.iter().map(|n| n.signature.n_params).collect();
        let at_a_time = operators.points_at_a_time(part.dataset, grid, &n_params);
        let in_a_row = runs.len().div_ceil(at_a_time);
        let runs = runs.into_par_iter().with_min_len(in_a_row);
        runs.map(evaluate).collect()
    } else {
        runs.into_iter().map(evaluate).collect()
    }
}

/// What each node and each background adds to the model of a graph with operators, by id. The
/// curve of a broadened node is the broadened one; the `broaden` itself has no entry. The entries add up to
/// the model.
///
/// # Errors
/// As [`pass`].
pub(crate) fn components(
    cg: &CompiledGraph,
    operators: &Operators,
    params: &[Vec<f64>],
    x: &[f64],
) -> Result<BTreeMap<String, Vec<f64>>, CoreError> {
    operators.passes.fetch_add(1, Ordering::Relaxed);
    let is_component = |source: &usize| match source.checked_sub(operators.n_kernels) {
        None => true,
        Some(position) => match operators.list[position].rule {
            Rule::Line(_) | Rule::Table(_) => false,
            Rule::Shirley { .. } | Rule::Tougaard { .. } => true,
        },
    };
    let sources: Vec<usize> = (0..operators.n_kernels + operators.list.len())
        .filter(is_component)
        .collect();
    let mut curves = vec![vec![0.0; x.len()]; sources.len()];
    for part in parts(cg, operators, x.len())? {
        let first = part.points.start;
        let x = &x[part.points.clone()];
        let curves_on = |lattice: Lattice| Curves {
            cg,
            operators,
            params,
            columns: None,
            dataset: part.dataset,
            lattice,
            needs_value: true,
            made: HashMap::new(),
        };
        let runs = runs(cg, operators, params, &part.grid, x);
        let shared = runs.shared;
        let is_here = |source: usize| is_of_dataset(cg, source, part.dataset);
        let is_at_points = |source: usize| shared && operators.leaves_alone(source);
        for (out, &source) in curves.iter_mut().zip(&sources) {
            if is_here(source) && is_at_points(source) {
                let curve = curves_on(Lattice::of(&part.grid)).at_points(source, x)?;
                out[first..first + x.len()].copy_from_slice(&curve.value);
            }
        }
        // One set of curves for all sources: a background and what lies behind it share them.
        let made = for_runs(cg, operators, &part, runs.each, |run| {
            let mut curves = curves_on(run.lattice);
            let component = |&source: &usize| {
                if !is_here(source) || is_at_points(source) {
                    return Ok(Vec::new());
                }
                Ok(curves.component(source, run.run.clone())?.value.clone())
            };
            sources
                .iter()
                .map(component)
                .collect::<Result<Vec<_>, CoreError>>()
        })?;
        for (run, components) in made {
            for (out, component) in curves.iter_mut().zip(components) {
                if component.is_empty() {
                    continue;
                }
                for &(point, i, part) in &run.points {
                    run.put(&mut out[first + point], part * component[i]);
                }
            }
        }
    }
    let ids = sources.iter().map(|&i| cg.nodes[i].id.clone());
    Ok(ids.zip(curves).collect())
}

#[cfg(test)]
pub(super) mod tests {
    use std::collections::BTreeSet;

    use serde_json::{json, Value};
    use spectrafit_types::FitGraphSpec;

    use super::super::resolve_operators;
    use super::super::tests::Random;
    use super::*;

    /// A graph of up to 3 lines and `n` operators, each on some of what comes before it.
    pub(in super::super) fn random_graph(random: &mut Random, n: usize) -> FitGraphSpec {
        let mut below = |most: usize| (random.next() * most as f64) as usize;
        let of = |names: &[&str]| -> Value {
            let all = names.iter().map(|&n| {
                (
                    n.to_owned(),
                    json!({"value": 0.7, "min": null, "max": null, "vary": true}),
                )
            });
            all.collect::<serde_json::Map<_, _>>().into()
        };
        let mut free: Vec<String> = Vec::new();
        let mut ids: Vec<String> = Vec::new();
        let mut nodes = Vec::new();
        for i in 0..=below(3) {
            let id = format!("n{i}");
            let parameters = of(&["amplitude", "center", "sigma"]);
            nodes.push(json!({"id": id, "model_type": "gaussian", "parameters": parameters}));
            free.push(id.clone());
            ids.push(id);
        }
        let mut operators = Vec::new();
        for i in 0..n {
            let id = format!("o{i}");
            let broaden = below(2) == 0 && !free.is_empty();
            // A curve is the input of one convolution only.
            let from = if broaden { &mut free } else { &mut ids.clone() };
            let mut inputs = vec![from.swap_remove(below(from.len()))];
            while !from.is_empty() && below(2) == 0 {
                inputs.push(from.swap_remove(below(from.len())));
            }
            operators.push(match (broaden, below(2)) {
                (true, _) => json!({"id": id, "kind": "broaden", "inputs": inputs,
                    "kernel": "gaussian", "window": 1 + below(4), "parameters": of(&["sigma"])}),
                (false, 0) => json!({"id": id, "kind": "shirley", "inputs": inputs,
                    "energy_axis": "binding", "parameters": of(&["k"])}),
                (false, _) => json!({"id": id, "kind": "tougaard", "inputs": inputs,
                    "energy_axis": "kinetic", "parameters": of(&["b", "c"])}),
            });
            free.push(id.clone());
            ids.push(id);
        }
        let spec = json!({"schema_version": "0.2", "nodes": nodes, "expr_edges": [],
            "operators": operators});
        serde_json::from_value(spec).expect("a graph")
    }

    /// The runs of each source by a walk along every way, with the widest part of each.
    fn runs_of_every_way(operators: &Operators, run: &Run) -> Vec<BTreeSet<(isize, isize)>> {
        let mut runs = vec![BTreeSet::new(); operators.replaced_by.len()];
        let summands = (0..runs.len()).filter(|&i| operators.replaced_by[i].is_none());
        let mut open: Vec<(usize, Run)> = summands.map(|i| (i, run.clone())).collect();
        while let Some((source, run)) = open.pop() {
            runs[source].insert((run.start, run.end));
            if let Some(position) = source.checked_sub(operators.n_kernels) {
                let wide = operators.input_run(position, 0, &run);
                let inputs = operators.list[position].inputs.iter();
                open.extend(inputs.map(|&input| (input, wide.clone())));
            }
        }
        runs
    }

    /// What is counted before an evaluation is what the evaluation makes: on 300 graphs every source
    /// is calculated on just the runs that a walk along every way finds, and the widest place of a node
    /// is that of the walk.
    #[test]
    fn the_runs_counted_are_the_runs_evaluated() {
        let mut random = Random(20_261_224);
        let x: Vec<f64> = (0..9).map(f64::from).collect();
        let mut several = 0;
        for round in 0..300 {
            let graph = random_graph(&mut random, 1 + round % 8);
            let graph = resolve_operators(&graph, &[&x]).expect("few points");
            let cg = CompiledGraph::compile(&graph).expect("a graph");
            let operators = cg.operators.as_ref().expect("operators");
            let params: Vec<Vec<f64>> = cg
                .nodes
                .iter()
                .map(|n| vec![0.7; n.signature.n_params])
                .collect();
            for run in [0..9, 0..1, 4..5, 8..9] {
                let expected = runs_of_every_way(operators, &run);
                let mut read = 0;
                let counted = operators.each_run(0, run.clone(), |_, wide| {
                    read += length(wide);
                    Ok::<_, ()>(())
                });
                assert_eq!(counted.as_ref(), Ok(&expected));
                assert!(read >= length(&run));

                let mut curves = Curves {
                    cg: &cg,
                    operators,
                    params: &params,
                    columns: None,
                    dataset: 0,
                    lattice: Lattice {
                        origin: 0.0,
                        step: 1.0,
                    },
                    needs_value: true,
                    made: HashMap::new(),
                };
                for source in summands(&cg, operators, 0) {
                    curves.of(source, run.clone()).expect("a curve");
                }
                let mut made = vec![BTreeSet::new(); expected.len()];
                for &(source, start, end) in curves.made.keys() {
                    made[source].insert((start, end));
                }
                assert_eq!(made, expected);
                several += usize::from(made.iter().any(|runs| runs.len() > 2));

                for (node, runs) in expected.iter().take(operators.n_kernels).enumerate() {
                    let low = runs.iter().map(|r| r.0).min().expect("a run");
                    let high = runs.iter().map(|r| r.1).max().expect("a run");
                    assert_eq!(operators.run_of_node(node, 0, &run), low..high);
                }
            }
        }
        assert!(several > 50, "{several} graphs with several runs");
    }
    /// The sources that a source depends on, itself included.
    fn everything_below(operators: &Operators, source: usize) -> BTreeSet<usize> {
        let mut below = BTreeSet::from([source]);
        if let Some(position) = source.checked_sub(operators.n_kernels) {
            for &input in &operators.list[position].inputs {
                below.extend(everything_below(operators, input));
            }
        }
        below
    }

    /// The inputs of an operator have one value and a derivative per parameter below them, each parameter
    /// once however many ways lead to it. Their sum may be as large as the limit and not larger.
    #[test]
    fn the_width_of_an_input_counts_each_parameter_once() {
        let mut random = Random(7);
        for round in 0..100 {
            let graph = random_graph(&mut random, 1 + round % 8);
            let cg = CompiledGraph::compile(&graph).expect("a graph");
            let operators = cg.operators.as_ref().expect("operators");
            let n_params: Vec<usize> = cg.nodes.iter().map(|n| n.signature.n_params).collect();
            let of_input = |&input: &usize| {
                let below = everything_below(operators, input);
                1 + below.iter().map(|&s| n_params[s]).sum::<usize>()
            };
            let list = operators.list.iter();
            let expected: Vec<usize> = list.map(|o| o.inputs.iter().map(of_input).sum()).collect();
            let sum: usize = expected.iter().sum();
            assert_eq!(operators.input_widths(&n_params, sum), Ok(expected));
            assert!(operators.input_widths(&n_params, sum - 1).is_err());
        }
    }
}
