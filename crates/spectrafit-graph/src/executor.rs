//! Graph executor: evaluation and Jacobian computation against a
//! [`CompiledGraph`].
//!
//! All public functions are generic over a pre-compiled graph so the caller
//! can amortise compilation cost (e.g. in the solver loop).

use std::collections::{BTreeMap, HashMap};

use nalgebra::DMatrix;
use rayon::prelude::*;
use spectrafit_models::primitive::{Points, Primitive};
use spectrafit_models::Tangent;
use spectrafit_types::CoreError;
use std::ops::Range;

use crate::compiler::{CompiledGraph, NodeEntry};
use crate::error::GraphError;
use crate::operators::{components, first_refusal, pass, Asked, Columns, Operators};

// Rayon dispatch thresholds.
//
// Rayon's thread-pool has ~30–50 µs wake-up latency.  Parallel dispatch only
// pays off when:
//  (a) there are enough points that each thread gets a meaningful chunk, and
//  (b) total arithmetic work exceeds the dispatch overhead.
//
// Previous thresholds (192 pts/thread, 120k total work) were too aggressive:
// they triggered parallelism for single-peak 1-D fits with ~300 points where
// the overhead dominated.  The new values require a minimum of 512 points per
// thread and at least 1.5M arithmetic operations before going parallel, which
// reserves Rayon for genuinely large fits (n > ~2k on 4-thread machines).
const POINTS_PER_THREAD_CUTOFF: usize = 512;
const MIN_TOTAL_WORK_CUTOFF: usize = 1_500_000;

/// Number of points a node is asked for at a time: few enough for a buffer on the stack, enough
/// that the choice of the node costs nothing per point. The blocks are what the threads share out;
/// neither they nor the threads change a number.
const BLOCK_POINTS: usize = 256;

/// Decide whether a point-wise kernel should use rayon.
///
/// Returns `true` only when both conditions hold:
/// - `n_points >= 512 * n_threads` — each worker gets a large enough chunk
/// - `n_points * work_per_point >= 1_500_000` — dispatch overhead is amortised
#[inline]
pub(crate) fn should_parallel(n_points: usize, work_per_point: usize) -> bool {
    // Checked before `current_num_threads()`, so a sequential scope never
    // touches (or lazily builds) a Rayon pool.
    if sequential_active() {
        return false;
    }
    let n_threads = rayon::current_num_threads();
    if n_threads <= 1 {
        return false;
    }

    let point_cutoff = POINTS_PER_THREAD_CUTOFF.saturating_mul(n_threads);
    let work_cutoff = MIN_TOTAL_WORK_CUTOFF;
    let total_work = n_points.saturating_mul(work_per_point.max(1));

    n_points >= point_cutoff && total_work >= work_cutoff
}

// Sequential scope.
//
// A batch fit parallelises over spectra; inside one batch item the point-level
// branches above must stay off, or each worker would fan out again into the
// same pool. The flag is thread-local, so it scopes exactly the work of the
// thread that set it. Turning the branches off changes no number: every
// parallel branch in this file is an order-preserving element-wise map with no
// reduction, so serial and parallel passes produce the same bits.
thread_local! {
    static SEQUENTIAL: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
thread_local! {
    /// How often this thread asked for the layout of the points. Every evaluation of models or
    /// derivatives asks before it starts, some more than once.
    pub(crate) static EVALUATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Restores the previous sequential flag on drop, including during unwinding.
struct SequentialGuard(bool);

impl Drop for SequentialGuard {
    fn drop(&mut self) {
        SEQUENTIAL.with(|s| s.set(self.0));
    }
}

/// Run `f` with the executor's point-parallel branches off on this thread.
///
/// Nested scopes are allowed; the previous state is restored when `f`
/// returns or unwinds.
pub fn with_sequential<T>(f: impl FnOnce() -> T) -> T {
    let _guard = SequentialGuard(SEQUENTIAL.with(|s| s.replace(true)));
    f()
}

/// Whether the current thread is inside a [`with_sequential`] scope.
pub fn sequential_active() -> bool {
    SEQUENTIAL.with(std::cell::Cell::get)
}

// ---------------------------------------------------------------------------
// evaluate — sum of all node contributions
// ---------------------------------------------------------------------------

/// The flat coordinate buffer `x` is laid out **point-major**: dimension
/// `stride = cg.n_dims()` components per point, so point `i` occupies
/// `x[i*stride .. (i+1)*stride]`.  For the common 1-D case `stride == 1` and
/// each point is a single `f64`, identical to the historical behavior.
///
/// Validates that `x.len()` is an exact multiple of `stride` and returns the
/// number of points.
#[inline]
fn coord_layout(cg: &CompiledGraph, x_len: usize) -> Result<(usize, usize), CoreError> {
    #[cfg(test)]
    EVALUATIONS.with(|n| n.set(n.get() + 1));
    let stride = cg.n_dims()?;
    debug_assert!(stride >= 1);
    if !x_len.is_multiple_of(stride) {
        return Err(GraphError::XBufferStrideMismatch {
            x_len,
            n_dims: stride,
        }
        .into());
    }
    Ok((stride, x_len / stride))
}

/// Evaluate the model sum at each x-point.
///
/// For each point, sums the values of all nodes in their order, where the coordinate of a point is the `n_dims`-length coordinate slice for that point.  For 1-D
/// models `coord` is a single-element slice (`x[i..i+1]`); for n-D models it is
/// the full strided coordinate `x[i*d..(i+1)*d]`.
///
/// # Errors
/// Returns [`CoreError::Eval`] if: `flat` is missing a required
/// `"node_id.param_name"` entry for some node ([`GraphError::MissingParamKey`]);
/// `x.len()` is not an exact multiple of the graph's coordinate
/// dimensionality ([`GraphError::XBufferStrideMismatch`]); the graph's nodes
/// disagree on `n_dims` ([`GraphError::DimensionalityMismatch`]); or, when
/// multi-dataset scoping is active, a node's `dataset_index` is out of range
/// ([`GraphError::DatasetIndexOutOfRange`]).
pub fn evaluate_compiled(
    cg: &CompiledGraph,
    flat: &HashMap<String, f64>,
    x: &[f64],
) -> Result<Vec<f64>, CoreError> {
    // Pre-extract param vectors for every node once, outside the x-loop.
    let node_params: Vec<Vec<f64>> = (0..cg.nodes.len())
        .map(|i| cg.node_params(i, flat))
        .collect::<Result<_, _>>()?;

    let (_, n_points) = coord_layout(cg, x.len())?;
    // A node with a `dataset_index` contributes to its dataset's points only.
    validate_dataset_scope(cg)?;
    check_points(cg, &node_params, x)?;
    if let Some(operators) = &cg.operators {
        let mut values = vec![0.0; n_points];
        whole_values(cg, operators, &node_params, x, &mut values)?;
        return Ok(values);
    }
    let mut values = vec![0.0; n_points];
    sum_of_nodes(cg, &node_params, x, scoping_active(cg), &mut values)?;
    Ok(values)
}

/// The points out of `points` that `node` contributes to. `points` count from `first_point`.
///
/// All of them, except for a node of one dataset under dataset scoping: its `dataset_index`
/// has passed [`validate_dataset_scope`].
fn own_points(
    cg: &CompiledGraph,
    node: &NodeEntry,
    scoped: bool,
    first_point: usize,
    points: Range<usize>,
) -> Range<usize> {
    let Some(dataset) = node.dataset_index.filter(|_| scoped) else {
        return points;
    };
    let edge = |i: usize| cg.dataset_offsets[i].saturating_sub(first_point);
    let start = edge(dataset).max(points.start);
    start..edge(dataset + 1).min(points.end).max(start)
}

/// Ask every node whether it has a value at its points, before any is evaluated.
///
/// # Errors
/// What a node refuses with. For a point outside a table it is the first such point of the
/// whole request, with its node, and counted inside its dataset when there are several. An operator
/// reads the curves also beside a point; the point is then the first whose value needs such a place.
pub fn check_points(
    cg: &CompiledGraph,
    node_params: &[Vec<f64>],
    x: &[f64],
) -> Result<(), CoreError> {
    let (stride, n_points) = coord_layout(cg, x.len())?;
    if let Some(operators) = &cg.operators {
        return match first_refusal(cg, operators, node_params, x)? {
            None => Ok(()),
            Some(mut refusal) => {
                if let CoreError::OutOfTable { by_operator, .. } = &mut refusal.error {
                    *by_operator = refusal.by_operator;
                }
                let node = &cg.nodes[refusal.node];
                Err(placed(cg, node, refusal.point, refusal.error))
            }
        };
    }
    let mut first: Option<(usize, CoreError)> = None;
    for (node, params) in cg.nodes.iter().zip(node_params) {
        let own = own_points(cg, node, scoping_active(cg), 0, 0..n_points);
        let coords = &x[own.start * stride..own.end * stride];
        let Err(refusal) = node.primitive.check(coords, params) else {
            continue;
        };
        let CoreError::OutOfTable { index, .. } = &refusal else {
            return Err(refusal.at_node(&node.id));
        };
        let point = own.start + *index;
        if first.as_ref().is_some_and(|(earlier, _)| *earlier <= point) {
            continue;
        }
        first = Some((point, placed(cg, node, point, refusal)));
    }
    first.map_or(Ok(()), |(_, refusal)| Err(refusal))
}

/// The `refusal` of `node` with its id and with `point`, a number among all points, counted
/// inside its dataset when there are several.
fn placed(cg: &CompiledGraph, node: &NodeEntry, point: usize, mut refusal: CoreError) -> CoreError {
    if let CoreError::OutOfTable {
        index,
        dataset,
        node: id,
        ..
    } = &mut refusal
    {
        *id = Some(node.id.clone());
        *index = point;
        let offsets = &cg.dataset_offsets;
        if offsets.len() > 2 {
            let held = offsets.partition_point(|start| *start <= point) - 1;
            (*dataset, *index) = (Some(held), point - offsets[held]);
        }
    }
    refusal.at_node(&node.id)
}

/// `made` for every node that needs all of its points at once
/// ([`Primitive::needs_every_point`](spectrafit_models::primitive::Primitive::needs_every_point)), `None` for the others.
/// Empty, without an allocation, when the graph has no such node.
///
/// Made once and before the blocks are shared out, so that neither they nor the threads solve anything
/// again.
fn made_whole<T>(
    cg: &CompiledGraph,
    mut made: impl FnMut(usize, &NodeEntry) -> Result<T, CoreError>,
) -> Result<Vec<Option<T>>, CoreError> {
    if !any_needs_every_point(cg) {
        return Ok(Vec::new());
    }
    let of_node = |(i, node): (usize, &NodeEntry)| {
        let needed = node.primitive.needs_every_point();
        needed.then(|| made(i, node)).transpose()
    };
    cg.nodes.iter().enumerate().map(of_node).collect()
}

fn any_needs_every_point(cg: &CompiledGraph) -> bool {
    cg.nodes.iter().any(|n| n.primitive.needs_every_point())
}

/// Write the sum of the nodes at every point to `out`, each node at its own points when
/// `scoped`.
///
/// The nodes are added in their order, starting at 0, so that neither the blocks nor the
/// threads change a bit.
fn sum_of_nodes(
    cg: &CompiledGraph,
    node_params: &[Vec<f64>],
    x: &[f64],
    scoped: bool,
    out: &mut [f64],
) -> Result<(), CoreError> {
    let (stride, n_points) = coord_layout(cg, x.len())?;
    let whole = made_whole(cg, |i, node| {
        let own = own_points(cg, node, scoped, 0, 0..n_points);
        let mut curve = vec![0.0; own.len()];
        if !own.is_empty() {
            let points = Points::slice(&x[own.clone()]);
            let done = node.primitive.eval(points, &node_params[i], &mut curve);
            done.map_err(|e| e.at_node(&node.id))?;
        }
        Ok((own.start, curve))
    })?;
    let sum_block = |(block, out): (usize, &mut [f64])| -> Result<(), CoreError> {
        let first = block * BLOCK_POINTS;
        let mut curve = [0.0; BLOCK_POINTS];
        out.fill(0.0);
        for (i, (node, params)) in cg.nodes.iter().zip(node_params).enumerate() {
            let own = own_points(cg, node, scoped, 0, first..first + out.len());
            if own.is_empty() {
                continue;
            }
            let curve = &mut curve[..own.len()];
            if let Some(Some((start, whole))) = whole.get(i) {
                curve.copy_from_slice(&whole[own.start - start..own.end - start]);
            } else {
                let points = Points::new(&x[own.start * stride..own.end * stride], stride);
                node.primitive.eval(points, params, curve)?;
            }
            for (slot, value) in out[own.start - first..].iter_mut().zip(curve) {
                *slot += *value;
            }
        }
        Ok(())
    };
    if should_parallel(n_points, cg.nodes.len().saturating_mul(stride)) {
        let blocks = out.par_chunks_mut(BLOCK_POINTS).enumerate();
        blocks.try_for_each(sum_block)
    } else {
        let mut blocks = out.chunks_mut(BLOCK_POINTS).enumerate();
        blocks.try_for_each(sum_block)
    }
}

// ---------------------------------------------------------------------------
// evaluate_components — per-node contributions
// ---------------------------------------------------------------------------

/// Evaluate each node independently.
///
/// Returns `{ node_id => Vec<f64> }` with one entry per node.
///
/// # Errors
/// Returns [`CoreError::Eval`] if: `x.len()` is not an exact multiple of the
/// graph's coordinate dimensionality ([`GraphError::XBufferStrideMismatch`]);
/// the graph's nodes disagree on `n_dims`
/// ([`GraphError::DimensionalityMismatch`]); a node's `dataset_index` is out
/// of range for the recorded `dataset_offsets`
/// ([`GraphError::DatasetIndexOutOfRange`]); or `flat` is missing a required
/// `"node_id.param_name"` entry ([`GraphError::MissingParamKey`]).
pub fn evaluate_components_compiled(
    cg: &CompiledGraph,
    flat: &HashMap<String, f64>,
    x: &[f64],
) -> Result<BTreeMap<String, Vec<f64>>, CoreError> {
    let mut result: BTreeMap<String, Vec<f64>> = BTreeMap::new();

    let (stride, n_points) = coord_layout(cg, x.len())?;
    // Reject out-of-range `dataset_index` once, before the per-node loop indexes
    // `dataset_offsets[di + 1]`, so a mismatched spec/offsets errors cleanly.
    validate_dataset_scope(cg)?;
    let node_params: Vec<Vec<f64>> = (0..cg.nodes.len())
        .map(|i| cg.node_params(i, flat))
        .collect::<Result<_, _>>()?;
    check_points(cg, &node_params, x)?;
    if let Some(operators) = &cg.operators {
        return components(cg, operators, &node_params, x);
    }

    for (node, params) in cg.nodes.iter().zip(&node_params) {
        if matches!(*node.primitive, Primitive::Hidden(_)) {
            continue;
        }
        // Zero outside the dataset of the node, so that the curves of a dataset stay its own.
        let mut values = vec![0.0; n_points];
        let own = own_points(cg, node, scoping_active(cg), 0, 0..n_points);
        let coords = &x[own.start * stride..own.end * stride];
        let eval_block = |(out, x): (&mut [f64], &[f64])| {
            let done = node.primitive.eval(Points::new(x, stride), params, out);
            done.map_err(|e| e.at_node(&node.id))
        };
        let block = match node.primitive.needs_every_point() {
            true => own.len().max(1),
            false => BLOCK_POINTS,
        };
        let out = &mut values[own];
        if should_parallel(n_points, stride) {
            out.par_chunks_mut(block)
                .zip(coords.par_chunks(block * stride))
                .try_for_each(eval_block)?;
        } else {
            out.chunks_mut(block)
                .zip(coords.chunks(block * stride))
                .try_for_each(eval_block)?;
        }

        result.insert(node.id.clone(), values);
    }

    Ok(result)
}

// ---------------------------------------------------------------------------
// evaluate_compiled_indexed — hot path: bypasses HashMap lookup
// ---------------------------------------------------------------------------

/// Evaluate the model sum using pre-computed per-node parameter buffers.
///
/// This is the hot-path version of [`evaluate_compiled`] used by the solver.
/// The caller maintains `node_params[i]` (one `Vec<f64>` per node, in model
/// `param_names()` order) and updates only the free-param slots on each
/// iteration, using a free-param-index → `(node_idx, param_pos)` mapping it
/// builds and owns itself (`spectrafit-solver`'s `LmProblem::free_to_node_param`).
///
/// Eliminates all `HashMap` lookups from the inner loop.
///
/// # Errors
/// Returns [`CoreError::Eval`] if `x.len()` is not an exact multiple of the
/// graph's coordinate dimensionality ([`GraphError::XBufferStrideMismatch`])
/// or the graph's nodes disagree on `n_dims`
/// ([`GraphError::DimensionalityMismatch`]).
pub fn evaluate_compiled_indexed(
    cg: &CompiledGraph,
    node_params: &[Vec<f64>],
    x: &[f64],
) -> Result<Vec<f64>, CoreError> {
    // Size the output by the number of points (x.len() / n_dims), not the raw
    // x length, so the n-D strided path allocates a correctly-shaped buffer.
    let (_stride, n_points) = coord_layout(cg, x.len())?;
    let mut values = vec![0.0_f64; n_points];
    evaluate_compiled_indexed_into(cg, node_params, x, &mut values)?;
    Ok(values)
}

/// Evaluate the model sum using pre-computed per-node parameter buffers into a
/// reusable output slice.
///
/// Callers that already own a scratch buffer can reuse it across iterations and
/// avoid an extra heap allocation for the predicted values.
///
/// # Errors
/// Returns [`CoreError::Eval`] if: `x.len()` is not an exact multiple of the
/// graph's coordinate dimensionality ([`GraphError::XBufferStrideMismatch`]);
/// the graph's nodes disagree on `n_dims`
/// ([`GraphError::DimensionalityMismatch`]); or `out.len()` does not match the
/// computed point count ([`GraphError::OutputBufferLength`]).
pub fn evaluate_compiled_indexed_into(
    cg: &CompiledGraph,
    node_params: &[Vec<f64>],
    x: &[f64],
    out: &mut [f64],
) -> Result<(), CoreError> {
    let (_, n_points) = coord_layout(cg, x.len())?;

    if out.len() != n_points {
        return Err(GraphError::OutputBufferLength {
            actual: out.len(),
            expected: n_points,
        }
        .into());
    }

    if let Some(operators) = &cg.operators {
        return whole_values(cg, operators, node_params, x, out);
    }
    sum_of_nodes(cg, node_params, x, false, out)
}

/// Write the model of a graph with operators to `out`.
fn whole_values(
    cg: &CompiledGraph,
    operators: &Operators,
    node_params: &[Vec<f64>],
    x: &[f64],
    out: &mut [f64],
) -> Result<(), CoreError> {
    validate_dataset_scope(cg)?;
    let asked = Asked {
        values: Some(out),
        columns: None,
    };
    pass(cg, operators, node_params, x, asked)
}

/// Whether simultaneous multi-dataset ("global analysis") scoping is active:
/// ≥2 datasets recorded on the compiled graph AND at least one node carrying a
/// [`crate::compiler::NodeEntry::dataset_index`]. When false, every node
/// contributes to all points — the historical, byte-identical behaviour.
#[inline]
fn scoping_active(cg: &CompiledGraph) -> bool {
    cg.dataset_offsets.len() > 2 && cg.nodes.iter().any(|n| n.dataset_index.is_some())
}

/// Validate that every node's `dataset_index` is in range for the recorded
/// `dataset_offsets`.
///
/// `dataset_offsets` has length `n_datasets + 1`, so dataset `i` is valid iff
/// `i < dataset_offsets.len() - 1` (i.e. `i + 1 < dataset_offsets.len()`).
/// Because the solver fills `dataset_offsets` *after* `compile()`, the node
/// spec and the offsets can disagree with no guard between them; indexing
/// `offsets[di + 1]` blindly would panic. Returns [`CoreError::Eval`] instead
/// so the scoped eval/Jacobian paths fail cleanly rather than aborting.
///
/// A no-op (always `Ok`) when scoping is inactive.
#[inline]
fn validate_dataset_scope(cg: &CompiledGraph) -> Result<(), CoreError> {
    if !scoping_active(cg) {
        return Ok(());
    }
    let n_datasets = cg.dataset_offsets.len() - 1;
    for node in &cg.nodes {
        if let Some(di) = node.dataset_index {
            if di >= n_datasets {
                return Err(GraphError::DatasetIndexOutOfRange {
                    node: node.id.clone(),
                    dataset_index: di,
                    n_datasets,
                }
                .into());
            }
        }
    }
    Ok(())
}

/// Where the kernels' derivatives go in a row-major Jacobian: `node_cols[i]`
/// lists `(local_param_idx, column)` for every wanted parameter of node `i`,
/// each column belonging to exactly one parameter.
#[derive(Clone, Copy)]
struct ColumnLayout<'a> {
    node_cols: &'a [Vec<(usize, usize)>],
    /// The same parameters as the nodes are asked for them: one tangent per parameter,
    /// [`Tangent::Unit`] for a wanted one.
    node_tangents: &'a [Vec<Tangent>],
    n_cols: usize,
    /// The point of the first row: the dataset of a row follows from its point.
    first_point: usize,
}

impl<'a> ColumnLayout<'a> {
    /// One column per free parameter, in `free_keys` order.
    fn free(cg: &'a CompiledGraph) -> Self {
        ColumnLayout {
            node_cols: &cg.node_free_cols,
            node_tangents: &cg.node_free_tangents,
            n_cols: cg.free_keys.len(),
            first_point: 0,
        }
    }
}

/// The first `len` entries of `buffer`, whatever they hold; it only ever grows.
fn sized(buffer: &mut Vec<f64>, len: usize) -> &mut [f64] {
    if buffer.len() < len {
        buffer.resize(len, 0.0);
    }
    &mut buffer[..len]
}

/// Compute weighted residuals `r[i] = (ŷ[i] − y[i]) / σ[i]` into `out` using
/// pre-computed per-node parameter buffers. Honours per-node `dataset_index`
/// scoping for simultaneous multi-dataset fits (a no-op for single-dataset /
/// fully-global graphs).
///
/// # Errors
/// Returns [`CoreError::Eval`] if: `x.len()` is not an exact multiple of the
/// graph's coordinate dimensionality ([`GraphError::XBufferStrideMismatch`]);
/// the graph's nodes disagree on `n_dims` ([`GraphError::DimensionalityMismatch`]);
/// `out`, `y`, or `sigma` does not have exactly one entry per point
/// ([`GraphError::OutputBufferShape`]); or, when multi-dataset scoping is
/// active, a node's `dataset_index` is out of range
/// ([`GraphError::DatasetIndexOutOfRange`]).
pub fn residuals_compiled_indexed_into(
    cg: &CompiledGraph,
    node_params: &[Vec<f64>],
    x: &[f64],
    y: &[f64],
    sigma: &[f64],
    out: &mut [f64],
) -> Result<(), CoreError> {
    residuals_compiled_indexed_with(cg, node_params, x, y, sigma, out, &mut Vec::new())
}

/// [`residuals_compiled_indexed_into`] with the caller's buffer `scratch` for the curve
/// of one node, so that repeated evaluations allocate nothing.
///
/// # Errors
/// As [`residuals_compiled_indexed_into`].
pub fn residuals_compiled_indexed_with(
    cg: &CompiledGraph,
    node_params: &[Vec<f64>],
    x: &[f64],
    y: &[f64],
    sigma: &[f64],
    out: &mut [f64],
    scratch: &mut Vec<f64>,
) -> Result<(), CoreError> {
    let (stride, n_points) = coord_layout(cg, x.len())?;

    if out.len() != n_points || y.len() != n_points || sigma.len() != n_points {
        return Err(GraphError::OutputBufferShape.into());
    }

    if let Some(operators) = &cg.operators {
        whole_values(cg, operators, node_params, x, out)?;
        subtract_and_weigh(out, y, sigma);
        return Ok(());
    }

    // One coordinate and no scoping (any number of nodes): every node evaluates all points at
    // once, which hoists the constants of each kernel out of the loop. The slice formula of a
    // kernel may differ from its point formula in the last bits, so which path takes which is part of the
    // numbers a fit reports.
    let scoped = scoping_active(cg);
    if stride == 1 && !scoped && !cg.nodes.is_empty() {
        // First node overwrites `out`; remaining nodes accumulate via scratch.
        let points = Points::slice(x);
        let first = &cg.nodes[0];
        let done = first.primitive.eval(points, &node_params[0], out);
        done.map_err(|e| e.at_node(&first.id))?;
        if cg.nodes.len() > 1 {
            let scratch = sized(scratch, n_points);
            for (node, params) in cg.nodes.iter().zip(node_params.iter()).skip(1) {
                let done = node.primitive.eval(points, params, scratch);
                done.map_err(|e| e.at_node(&node.id))?;
                for (slot, &c) in out.iter_mut().zip(scratch.iter()) {
                    *slot += c;
                }
            }
        }
    } else {
        validate_dataset_scope(cg)?;
        sum_of_nodes(cg, node_params, x, scoped, out)?;
    }
    subtract_and_weigh(out, y, sigma);
    Ok(())
}

/// Turn the curve in `out` into weighted residuals.
fn subtract_and_weigh(out: &mut [f64], y: &[f64], sigma: &[f64]) {
    for ((slot, &obs), &s) in out.iter_mut().zip(y.iter()).zip(sigma.iter()) {
        *slot = (*slot - obs) / s;
    }
}

// ---------------------------------------------------------------------------
// jacobian — full analytical Jacobian [n_points × n_free_params]
// ---------------------------------------------------------------------------

/// Compute the analytical Jacobian matrix using a pre-built flat param map.
///
/// Layout: row `i` = x-point `i`; column `j` = free parameter `j`
/// (ordered as in `cg.free_keys`).
///
/// Only parameters with `free_mask == true` contribute a column.
/// Fixed and expression-bound parameters are excluded.
///
/// Uses `cg.node_free_cols` (pre-computed at compile time) to avoid
/// string-parsing `free_keys` on every call.
///
/// # Errors
/// Returns [`CoreError::Eval`] if: `flat` is missing a required
/// `"node_id.param_name"` entry for some node ([`GraphError::MissingParamKey`]);
/// `x.len()` is not an exact multiple of the graph's coordinate
/// dimensionality ([`GraphError::XBufferStrideMismatch`]); the graph's nodes
/// disagree on `n_dims` ([`GraphError::DimensionalityMismatch`]); or, when
/// multi-dataset scoping is active, a node's `dataset_index` is out of range
/// ([`GraphError::DatasetIndexOutOfRange`]).
pub fn jacobian_compiled(
    cg: &CompiledGraph,
    flat: &HashMap<String, f64>,
    x: &[f64],
) -> Result<DMatrix<f64>, CoreError> {
    // Pre-extract param vectors once.
    let node_params: Vec<Vec<f64>> = (0..cg.nodes.len())
        .map(|i| cg.node_params(i, flat))
        .collect::<Result<_, _>>()?;

    jacobian_compiled_indexed(cg, &node_params, x)
}

/// Compute the analytical Jacobian using pre-computed per-node param buffers.
///
/// Hot-path companion to [`jacobian_compiled`]: the caller maintains
/// `node_params[i]` and passes it directly, bypassing all `HashMap` lookups.
///
/// # Errors
/// Returns [`CoreError::Eval`] if: `x.len()` is not an exact multiple of the
/// graph's coordinate dimensionality ([`GraphError::XBufferStrideMismatch`]);
/// the graph's nodes disagree on `n_dims`
/// ([`GraphError::DimensionalityMismatch`]); or, when multi-dataset scoping is
/// active, a node's `dataset_index` is out of range
/// ([`GraphError::DatasetIndexOutOfRange`]).
pub fn jacobian_compiled_indexed(
    cg: &CompiledGraph,
    node_params: &[Vec<f64>],
    x: &[f64],
) -> Result<DMatrix<f64>, CoreError> {
    let mut data = Vec::new();
    jacobian_compiled_indexed_into(cg, node_params, x, &mut data)?;
    let (_stride, n_points) = coord_layout(cg, x.len())?;
    let n_free = cg.free_keys.len();
    if n_free == 0 {
        Ok(DMatrix::zeros(n_points, 0))
    } else {
        Ok(DMatrix::from_row_slice(n_points, n_free, &data))
    }
}

// NOTE: `jacobian_compiled_indexed_weighted` (the allocating counterpart of
// `..._weighted_into`) was removed when the crate's modules became private.
// It had no caller anywhere in the workspace — invisible while `pub mod
// executor;` made every item reachable, so rustc could not prove it unused.
// Restore from git history if an allocating variant is ever needed.

/// Compute the analytical Jacobian using a reusable row-major scratch buffer.
///
/// Callers with iterative solve loops can reuse ``data`` across iterations to
/// reduce repeated heap allocation churn.
///
/// # Errors
/// Returns [`CoreError::Eval`] if: `x.len()` is not an exact multiple of the
/// graph's coordinate dimensionality ([`GraphError::XBufferStrideMismatch`]);
/// the graph's nodes disagree on `n_dims`
/// ([`GraphError::DimensionalityMismatch`]); or a node's `dataset_index` is
/// out of range for the recorded `dataset_offsets`
/// ([`GraphError::DatasetIndexOutOfRange`]).
pub fn jacobian_compiled_indexed_into(
    cg: &CompiledGraph,
    node_params: &[Vec<f64>],
    x: &[f64],
    data: &mut Vec<f64>,
) -> Result<(), CoreError> {
    columns_into(
        cg,
        ColumnLayout::free(cg),
        node_params,
        x,
        data,
        &mut Vec::new(),
    )
}

/// The unweighted Jacobian columns `layout` names, behind
/// [`jacobian_compiled_indexed_into`] and [`jacobian_tied_into`]. `scratch` is the
/// caller's buffer for the derivatives of one node.
fn columns_into(
    cg: &CompiledGraph,
    layout: ColumnLayout<'_>,
    node_params: &[Vec<f64>],
    x: &[f64],
    data: &mut Vec<f64>,
    scratch: &mut Vec<f64>,
) -> Result<(), CoreError> {
    let (_, n_points) = coord_layout(cg, x.len())?;
    validate_dataset_scope(cg)?;
    zero_rows(data, n_points, layout.n_cols);
    if let Some(operators) = &cg.operators {
        return whole_columns(cg, operators, layout, node_params, x, data);
    }
    point_columns(cg, layout, node_params, x, None, data, scratch)
}

/// Write the columns `layout` names of a graph with operators into the zeros of `data`.
fn whole_columns(
    cg: &CompiledGraph,
    operators: &Operators,
    layout: ColumnLayout<'_>,
    node_params: &[Vec<f64>],
    x: &[f64],
    data: &mut [f64],
) -> Result<(), CoreError> {
    if layout.n_cols == 0 {
        return Ok(());
    }
    let columns = Columns {
        of_node: layout.node_cols,
        tangents: layout.node_tangents,
        n_cols: layout.n_cols,
    };
    let asked = Asked {
        values: None,
        columns: Some((columns, data)),
    };
    pass(cg, operators, node_params, x, asked)
}

/// `n_points` rows of `n_cols` zeros in `data`.
fn zero_rows(data: &mut Vec<f64>, n_points: usize, n_cols: usize) {
    data.clear();
    data.resize(n_points.saturating_mul(n_cols), 0.0);
}

/// Write the columns `layout` names by the point formula of the kernels into the zeros of
/// `data`, every row divided by its σ when `sigma` is given.
///
/// A node is asked for the wanted partials only, at its own points only.
fn point_columns(
    cg: &CompiledGraph,
    layout: ColumnLayout<'_>,
    node_params: &[Vec<f64>],
    x: &[f64],
    sigma: Option<&[f64]>,
    data: &mut [f64],
    scratch: &mut Vec<f64>,
) -> Result<(), CoreError> {
    let (stride, n_points) = coord_layout(cg, x.len())?;
    let n_cols = layout.n_cols;
    if n_cols == 0 {
        return Ok(());
    }
    let scoped = scoping_active(cg);
    let whole = made_whole(cg, |i, node| {
        let own = own_points(cg, node, scoped, layout.first_point, 0..n_points);
        let tangents = &layout.node_tangents[i];
        let mut partials = vec![0.0; own.len() * tangents.len()];
        if !own.is_empty() && !layout.node_cols[i].is_empty() {
            let points = Points::slice(&x[own.clone()]);
            let done = node
                .primitive
                .jvp(points, &node_params[i], tangents, &mut partials);
            done.map_err(|e| e.at_node(&node.id))?;
        }
        Ok((own.start, partials))
    })?;
    let fill =
        |scratch: &mut Vec<f64>, (block, rows): (usize, &mut [f64])| -> Result<(), CoreError> {
            let first = block * BLOCK_POINTS;
            let points = first..first + rows.len() / n_cols;
            for (node_idx, node) in cg.nodes.iter().enumerate() {
                let cols = &layout.node_cols[node_idx];
                let own = own_points(cg, node, scoped, layout.first_point, points.clone());
                if cols.is_empty() || own.is_empty() {
                    continue;
                }
                let tangents = &layout.node_tangents[node_idx];
                let partials = if let Some(Some((start, whole))) = whole.get(node_idx) {
                    &whole[(own.start - start) * tangents.len()..(own.end - start) * tangents.len()]
                } else {
                    let partials = sized(scratch, own.len() * tangents.len());
                    let coords = Points::new(&x[own.start * stride..own.end * stride], stride);
                    node.primitive
                        .jvp(coords, &node_params[node_idx], tangents, partials)?;
                    &*partials
                };
                let rows = rows[(own.start - first) * n_cols..].chunks_exact_mut(n_cols);
                let partials = partials.chunks_exact(tangents.len());
                for ((row, partials), point) in rows.zip(partials).zip(own) {
                    for &(local, col) in cols {
                        row[col] = match sigma {
                            Some(sigma) => partials[local] / sigma[point],
                            None => partials[local],
                        };
                    }
                }
            }
            Ok(())
        };
    if should_parallel(n_points, cg.nodes.len().saturating_mul(n_cols)) {
        data.par_chunks_mut(BLOCK_POINTS * n_cols)
            .enumerate()
            .try_for_each_init(Vec::new, fill)
    } else {
        data.chunks_mut(BLOCK_POINTS * n_cols)
            .enumerate()
            .try_for_each(|rows| fill(scratch, rows))
    }
}

/// Compute the weighted analytical Jacobian into a reusable row-major buffer.
///
/// Each generated row is divided by the corresponding sigma weight before
/// storing into `data`, avoiding a second pass over the dense matrix.
///
/// # Errors
/// Returns [`CoreError::Eval`] if: `x.len()` is not an exact multiple of the
/// graph's coordinate dimensionality ([`GraphError::XBufferStrideMismatch`]);
/// the graph's nodes disagree on `n_dims`
/// ([`GraphError::DimensionalityMismatch`]); `sigma.len()` does not match the
/// computed point count ([`GraphError::OutputBufferLength`]); or a node's
/// `dataset_index` is out of range for the recorded `dataset_offsets`
/// ([`GraphError::DatasetIndexOutOfRange`]).
pub fn jacobian_compiled_indexed_weighted_into(
    cg: &CompiledGraph,
    node_params: &[Vec<f64>],
    x: &[f64],
    sigma: &[f64],
    data: &mut Vec<f64>,
) -> Result<(), CoreError> {
    let layout = ColumnLayout::free(cg);
    weighted_columns_into(cg, layout, node_params, x, sigma, data, &mut Vec::new())
}

/// The Jacobian columns `layout` names, every row divided by its σ, behind
/// [`jacobian_compiled_indexed_weighted_into`] and [`jacobian_tied_into`]. `scratch` is
/// the caller's buffer for the derivatives of one node.
fn weighted_columns_into(
    cg: &CompiledGraph,
    layout: ColumnLayout<'_>,
    node_params: &[Vec<f64>],
    x: &[f64],
    sigma: &[f64],
    data: &mut Vec<f64>,
    scratch: &mut Vec<f64>,
) -> Result<(), CoreError> {
    let (stride, n_points) = coord_layout(cg, x.len())?;
    let n_free = layout.n_cols;

    if sigma.len() != n_points {
        return Err(GraphError::OutputBufferLength {
            actual: sigma.len(),
            expected: n_points,
        }
        .into());
    }

    validate_dataset_scope(cg)?;
    zero_rows(data, n_points, n_free);
    if n_free == 0 {
        return Ok(());
    }
    if let Some(operators) = &cg.operators {
        whole_columns(cg, operators, layout, node_params, x, data)?;
        for (row, s) in data.chunks_exact_mut(n_free).zip(sigma) {
            row.iter_mut().for_each(|v| *v /= s);
        }
        return Ok(());
    }

    // Single-node, 1-D fast path: uses `jac_slice_into` to hoist model
    // invariants.  Only applicable when free_cols is an identity mapping so
    // we can write directly into `data` without a scatter step.  `jac_slice_into`
    // is a 1-D-only contract, so it is gated on stride == 1.
    if !scoping_active(cg)
        && stride == 1
        && cg.nodes.len() == 1
        && n_free == cg.nodes[0].param_names.len()
        && layout.node_cols[0]
            .iter()
            .enumerate()
            .all(|(i, &(local, col))| local == i && col == i)
    {
        let node = &cg.nodes[0];
        node.primitive.jvp(
            Points::slice(x),
            &node_params[0],
            &layout.node_tangents[0],
            data,
        )?;
        // Apply sigma weighting in a second tight pass.
        for i in 0..n_points {
            let inv_s = 1.0 / sigma[i];
            for v in &mut data[i * n_free..(i + 1) * n_free] {
                *v *= inv_s;
            }
        }
        return Ok(());
    }

    // General 1-D batched path (multi-node, or single node with a non-identity
    // free-column map): batch each node's Jacobian with `jac_slice_into`, then
    // scatter its columns into the free-parameter layout with sigma weighting.
    // More than one coordinate, and dataset scoping, take the point formula below.
    if stride == 1 && !scoping_active(cg) {
        for (node_idx, node) in cg.nodes.iter().enumerate() {
            let free_cols = &layout.node_cols[node_idx];
            if free_cols.is_empty() {
                continue;
            }
            let n_local = node.param_names.len();
            let node_scratch = sized(scratch, n_points * n_local);
            let tangents = &layout.node_tangents[node_idx];
            let points = Points::slice(x);
            let done = node
                .primitive
                .jvp(points, &node_params[node_idx], tangents, node_scratch);
            done.map_err(|e| e.at_node(&node.id))?;
            for i in 0..n_points {
                let inv_s = 1.0 / sigma[i];
                let base = i * n_local;
                let row = &mut data[i * n_free..(i + 1) * n_free];
                for &(local_idx, col) in free_cols {
                    row[col] = node_scratch[base + local_idx] * inv_s;
                }
            }
        }
        return Ok(());
    }

    point_columns(cg, layout, node_params, x, Some(sigma), data, scratch)
}

/// A tied parameter as the Jacobian sees it: the node slot it feeds and its
/// exact derivative over the free parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct TieColumn {
    /// Index of the target's node in `cg.nodes`.
    pub node: usize,
    /// Position of the target in that node's `param_names`.
    pub param: usize,
    /// `(free column, ∂target/∂free)`, the non-zero entries only.
    pub gradient: Vec<(usize, f64)>,
}

/// The buffers of [`jacobian_tied_with`], kept from one Jacobian to the next.
#[derive(Debug, Default)]
pub struct JacobianScratch {
    /// The columns of the free and the tied slots of each node.
    node_cols: Vec<Vec<(usize, usize)>>,
    /// The same slots as tangents.
    node_tangents: Vec<Vec<Tangent>>,
    block: BlockScratch,
}

/// The buffers of one block of rows.
#[derive(Debug, Default)]
struct BlockScratch {
    /// The derivatives of the free and the tied slots.
    wide: Vec<f64>,
    /// The derivatives of one node.
    node: Vec<f64>,
}

/// Most values in the buffer of one block of [`jacobian_tied_into`], 512 kB, so
/// that it stays in the cache between its filling and its summing.
const BLOCK_VALUES: usize = 1 << 16;

/// The number of rows in a block of `n_cols` columns: as many as
/// [`BLOCK_VALUES`] holds, at least 16, and a multiple of 16 so that a
/// vectorised kernel meets its remainder in the last block only.
fn block_rows(n_cols: usize) -> usize {
    (BLOCK_VALUES / n_cols / 16).max(1) * 16
}

/// The exact Jacobian of a graph with ties, over its free parameters.
///
/// A free parameter acts through its own slot and through every tie that
/// depends on it, so its column is
/// `J_free = J_kernel(free) + Σ_t J_kernel(t) · ∂t/∂free`. The kernels'
/// derivatives of the free and of the tied slots are filled in one pass by the
/// code of the untied Jacobian, which applies the dataset scope and the σ of
/// each row to the tied columns too: a tie from a node of one dataset to a
/// node of another reaches the rows of the target's dataset, with their σ.
///
/// The derivatives of the tied slots need a column each, so the rows are
/// worked off in blocks and the memory does not grow with points times ties.
/// The blocks run in parallel under the rule of the untied Jacobian; neither
/// they nor the threads change a number.
///
/// `sigma` divides every row when given. Without `ties` this is
/// [`jacobian_compiled_indexed_weighted_into`] or
/// [`jacobian_compiled_indexed_into`], bit for bit.
///
/// # Errors
/// As those two functions.
pub fn jacobian_tied_into(
    cg: &CompiledGraph,
    node_params: &[Vec<f64>],
    x: &[f64],
    sigma: Option<&[f64]>,
    ties: &[TieColumn],
    data: &mut Vec<f64>,
) -> Result<(), CoreError> {
    let mut scratch = JacobianScratch::default();
    jacobian_tied_with(cg, node_params, x, sigma, ties, data, &mut scratch)
}

/// [`jacobian_tied_into`] with the caller's buffers, so that repeated Jacobians of one
/// graph allocate nothing on one thread.
///
/// # Errors
/// As [`jacobian_tied_into`].
pub fn jacobian_tied_with(
    cg: &CompiledGraph,
    node_params: &[Vec<f64>],
    x: &[f64],
    sigma: Option<&[f64]>,
    ties: &[TieColumn],
    data: &mut Vec<f64>,
    scratch: &mut JacobianScratch,
) -> Result<(), CoreError> {
    let JacobianScratch {
        node_cols,
        node_tangents,
        block,
    } = scratch;
    let fill = |layout: ColumnLayout<'_>,
                x: &[f64],
                sigma: Option<&[f64]>,
                out: &mut Vec<f64>,
                node: &mut Vec<f64>| match sigma {
        Some(sigma) => weighted_columns_into(cg, layout, node_params, x, sigma, out, node),
        None => columns_into(cg, layout, node_params, x, out, node),
    };
    let n_free = cg.free_keys.len();
    if n_free == 0 || ties.is_empty() {
        return fill(ColumnLayout::free(cg), x, sigma, data, &mut block.node);
    }

    let (stride, n_points) = coord_layout(cg, x.len())?;
    if let Some(sigma) = sigma.filter(|s| s.len() != n_points) {
        return Err(GraphError::OutputBufferLength {
            actual: sigma.len(),
            expected: n_points,
        }
        .into());
    }
    validate_dataset_scope(cg)?;
    node_cols.clone_from(&cg.node_free_cols);
    node_tangents.clone_from(&cg.node_free_tangents);
    // A tie without a gradient adds nothing, so its column is not filled.
    let tied = || ties.iter().filter(|tie| !tie.gradient.is_empty());
    let mut n_cols = n_free;
    for tie in tied() {
        node_cols[tie.node].push((tie.param, n_cols));
        node_tangents[tie.node][tie.param] = Tangent::Unit;
        n_cols += 1;
    }
    let (node_cols, node_tangents) = (&*node_cols, &*node_tangents);
    // An operator needs the whole dataset and a solve gives all of it, so there is one block.
    let rows = if cg.operators.is_some() || any_needs_every_point(cg) {
        n_points.max(1)
    } else {
        block_rows(n_cols)
    };
    let fill_block = |scratch: &mut BlockScratch, (block, out): (usize, &mut [f64])| {
        let BlockScratch { wide, node } = scratch;
        let first_point = block * rows;
        let points = first_point..first_point + out.len() / n_free;
        let layout = ColumnLayout {
            node_cols,
            node_tangents,
            n_cols,
            first_point,
        };
        let x = &x[points.start * stride..points.end * stride];
        fill(layout, x, sigma.map(|s| &s[points]), wide, node)?;
        for (wide, row) in wide.chunks_exact(n_cols).zip(out.chunks_exact_mut(n_free)) {
            row.copy_from_slice(&wide[..n_free]);
        }
        // Row by row inside a term, so that no addition waits for the one before it.
        for (t, tie) in tied().enumerate() {
            for &(col, d) in &tie.gradient {
                let targets = wide[n_free + t..].iter().step_by(n_cols);
                for (v, d_target) in out[col..].iter_mut().step_by(n_free).zip(targets) {
                    *v += d_target * d;
                }
            }
        }
        Ok(())
    };
    data.clear();
    data.resize(n_points * n_free, 0.0);
    if should_parallel(n_points, cg.nodes.len().saturating_mul(n_cols)) {
        data.par_chunks_mut(rows * n_free)
            .enumerate()
            .try_for_each_init(BlockScratch::default, |scratch, rows| {
                with_sequential(|| fill_block(scratch, rows))
            })
    } else {
        data.chunks_mut(rows * n_free)
            .enumerate()
            .try_for_each(|rows| fill_block(block, rows))
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use crate::compiler::CompiledGraph;
    use approx::assert_relative_eq;
    use spectrafit_models::primitive::Primitive;
    use spectrafit_types::{FitGraphSpec, ModelNodeSpec, ModelTypeStr, ParameterSpec};

    /// The kernel of a node.
    fn kernel_of(node: &NodeEntry) -> &dyn spectrafit_models::Model {
        match &*node.primitive {
            Primitive::Kernel(model) => model.as_ref(),
            Primitive::Curve(_) | Primitive::Operator(_) | Primitive::Hidden(_) => {
                panic!("no kernel")
            }
        }
    }

    fn make_param(value: f64, vary: bool) -> ParameterSpec {
        ParameterSpec {
            value,
            min: f64::NEG_INFINITY,
            max: f64::INFINITY,
            vary,
            expr: None,
            scale: None,
        }
    }

    fn flat(pairs: &[(&str, f64)]) -> HashMap<String, f64> {
        pairs.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    fn single_gaussian() -> (FitGraphSpec, HashMap<String, f64>) {
        let mut params = HashMap::new();
        params.insert("amplitude".to_string(), make_param(2.0, true));
        params.insert("center".to_string(), make_param(1.0, true));
        params.insert("sigma".to_string(), make_param(0.5, true));
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g".to_string(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let pf = flat(&[("g.amplitude", 2.0), ("g.center", 1.0), ("g.sigma", 0.5)]);
        (graph, pf)
    }

    #[test]
    fn evaluate_single_gaussian_at_center() {
        let (graph, pf) = single_gaussian();
        let cg = CompiledGraph::compile(&graph).unwrap();
        let result = evaluate_compiled(&cg, &pf, &[1.0]).unwrap();
        // At x=center: amplitude * exp(0) = 2.0
        assert_relative_eq!(result[0], 2.0, epsilon = 1e-12);
    }

    #[test]
    fn evaluate_multi_point() {
        let (graph, pf) = single_gaussian();
        let cg = CompiledGraph::compile(&graph).unwrap();
        let x = vec![0.0, 1.0, 2.0];
        let result = evaluate_compiled(&cg, &pf, &x).unwrap();
        assert_eq!(result.len(), 3);
        // Each value should be positive
        for v in &result {
            assert!(*v >= 0.0);
        }
    }

    #[test]
    fn evaluate_components_returns_all_nodes() {
        let mut g_params = HashMap::new();
        g_params.insert("amplitude".to_string(), make_param(1.0, true));
        g_params.insert("center".to_string(), make_param(0.0, true));
        g_params.insert("sigma".to_string(), make_param(1.0, true));
        let mut c_params = HashMap::new();
        c_params.insert("c".to_string(), make_param(3.0, true));

        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "peak".to_string(),
                    model_type: ModelTypeStr::Gaussian,
                    dataset_index: None,
                    parameters: g_params.into_iter().collect(),
                    table: None,
                },
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "bg".to_string(),
                    model_type: ModelTypeStr::Constant,
                    dataset_index: None,
                    parameters: c_params.into_iter().collect(),
                    table: None,
                },
            ],
            expr_edges: vec![],
        };
        let pf = flat(&[
            ("peak.amplitude", 1.0),
            ("peak.center", 0.0),
            ("peak.sigma", 1.0),
            ("bg.c", 3.0),
        ]);
        let cg = CompiledGraph::compile(&graph).unwrap();
        let comps = evaluate_components_compiled(&cg, &pf, &[0.0]).unwrap();
        assert_eq!(comps.len(), 2);
        assert_relative_eq!(comps["peak"][0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(comps["bg"][0], 3.0, epsilon = 1e-12);
    }

    #[test]
    fn jacobian_shape_single_gaussian() {
        let (graph, pf) = single_gaussian();
        let cg = CompiledGraph::compile(&graph).unwrap();
        let x = vec![0.0, 0.5, 1.0, 1.5, 2.0];
        let jac = jacobian_compiled(&cg, &pf, &x).unwrap();
        assert_eq!(jac.nrows(), 5);
        assert_eq!(jac.ncols(), 3); // amplitude, center, sigma
    }

    #[test]
    fn jacobian_matches_finite_difference() {
        let (graph, pf) = single_gaussian();
        let cg = CompiledGraph::compile(&graph).unwrap();
        let x = vec![0.8f64]; // off-center for non-trivial derivatives
        let h = 1e-6;
        let jac = jacobian_compiled(&cg, &pf, &x).unwrap();

        let keys = ["g.amplitude", "g.center", "g.sigma"];
        for (col, key) in keys.iter().enumerate() {
            let mut pf_plus = pf.clone();
            *pf_plus.get_mut(*key).unwrap() += h;
            let f_plus = evaluate_compiled(&cg, &pf_plus, &x).unwrap()[0];
            let f_base = evaluate_compiled(&cg, &pf, &x).unwrap()[0];
            let fd = (f_plus - f_base) / h;
            assert!(
                (jac[(0, col)] - fd).abs() < 1e-5,
                "col {} ({}) analytical vs FD mismatch: got {}, expected {}",
                col,
                key,
                jac[(0, col)],
                fd
            );
        }
    }

    #[test]
    fn jacobian_fixed_param_excluded() {
        // amplitude is fixed (vary=false) — only 2 free params (center, sigma)
        let mut params = HashMap::new();
        params.insert("amplitude".to_string(), make_param(2.0, false)); // fixed
        params.insert("center".to_string(), make_param(0.0, true));
        params.insert("sigma".to_string(), make_param(1.0, true));
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g".to_string(),
                model_type: ModelTypeStr::Gaussian,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let pf = flat(&[("g.amplitude", 2.0), ("g.center", 0.0), ("g.sigma", 1.0)]);
        let cg = CompiledGraph::compile(&graph).unwrap();
        let jac = jacobian_compiled(&cg, &pf, &[0.0]).unwrap();
        assert_eq!(jac.ncols(), 2, "only 2 free params (center, sigma)");
    }

    // ── Multi-node batched path == scalar reference ────────────────────────

    /// Two Gaussians + a constant background, with one fixed parameter, over a
    /// multi-point grid with non-trivial sigma. Exercises the batched 1-D
    /// residual and Jacobian paths (multi-node accumulation + free-col scatter)
    /// and pins them against an independent per-point scalar reference.
    fn two_gauss_plus_const() -> (FitGraphSpec, HashMap<String, f64>) {
        let mut g1 = HashMap::new();
        g1.insert("amplitude".to_string(), make_param(2.0, true));
        g1.insert("center".to_string(), make_param(-1.0, true));
        g1.insert("sigma".to_string(), make_param(0.7, false)); // fixed → scatter gap
        let mut g2 = HashMap::new();
        g2.insert("amplitude".to_string(), make_param(1.3, true));
        g2.insert("center".to_string(), make_param(1.2, true));
        g2.insert("sigma".to_string(), make_param(0.5, true));
        let mut bg = HashMap::new();
        bg.insert("c".to_string(), make_param(0.4, true));
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "a".to_string(),
                    model_type: ModelTypeStr::Gaussian,
                    dataset_index: None,
                    parameters: g1.into_iter().collect(),
                    table: None,
                },
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "b".to_string(),
                    model_type: ModelTypeStr::Gaussian,
                    dataset_index: None,
                    parameters: g2.into_iter().collect(),
                    table: None,
                },
                ModelNodeSpec {
                    shared: Default::default(),
                    id: "k".to_string(),
                    model_type: ModelTypeStr::Constant,
                    dataset_index: None,
                    parameters: bg.into_iter().collect(),
                    table: None,
                },
            ],
            expr_edges: vec![],
        };
        let pf = flat(&[
            ("a.amplitude", 2.0),
            ("a.center", -1.0),
            ("a.sigma", 0.7),
            ("b.amplitude", 1.3),
            ("b.center", 1.2),
            ("b.sigma", 0.5),
            ("k.c", 0.4),
        ]);
        (graph, pf)
    }

    #[test]
    fn multi_node_residuals_and_jacobian_match_scalar_reference() {
        let (graph, pf) = two_gauss_plus_const();
        let cg = CompiledGraph::compile(&graph).unwrap();
        let n = 9usize;
        let x: Vec<f64> = (0..n)
            .map(|i| -2.0 + 4.0 * i as f64 / (n - 1) as f64)
            .collect();
        let y: Vec<f64> = x.iter().map(|xi| 0.3 * xi + 0.1).collect();
        let sigma: Vec<f64> = (0..n).map(|i| 0.5 + 0.1 * i as f64).collect();

        let node_params: Vec<Vec<f64>> = (0..cg.nodes.len())
            .map(|i| cg.node_params(i, &pf).unwrap())
            .collect();
        let n_free = cg.free_keys.len();

        // Batched (production) path.
        let mut res = vec![0.0; n];
        residuals_compiled_indexed_into(&cg, &node_params, &x, &y, &sigma, &mut res).unwrap();
        let mut jac = Vec::new();
        jacobian_compiled_indexed_weighted_into(&cg, &node_params, &x, &sigma, &mut jac).unwrap();

        // Independent scalar reference.
        let mut res_ref = vec![0.0; n];
        let mut jac_ref = vec![0.0; n * n_free];
        for i in 0..n {
            let mut sum = 0.0;
            for (ni, node) in cg.nodes.iter().enumerate() {
                sum += kernel_of(node).eval(&[x[i]], &node_params[ni]);
                let jn = kernel_of(node).jacobian(&[x[i]], &node_params[ni]);
                for &(local, col) in &cg.node_free_cols[ni] {
                    jac_ref[i * n_free + col] = jn[local] / sigma[i];
                }
            }
            res_ref[i] = (sum - y[i]) / sigma[i];
        }

        for i in 0..n {
            assert_relative_eq!(res[i], res_ref[i], epsilon = 1e-12);
        }
        for k in 0..n * n_free {
            assert_relative_eq!(jac[k], jac_ref[k], epsilon = 1e-12);
        }
        // 7 params total minus the fixed a.sigma → 6 free:
        // a.amplitude, a.center, b.amplitude, b.center, b.sigma, k.c
        assert_eq!(n_free, 6);
    }

    // ── 2-D executor striding ──────────────────────────────────────────────

    /// The weighted Jacobian of a surface is the plain one with each row divided by its σ.
    #[test]
    fn a_surface_has_one_weighted_row_per_coordinate_pair() {
        let (graph, _) = single_gaussian2d();
        let cg = CompiledGraph::compile(&graph).unwrap();
        let params = vec![vec![1.5; cg.nodes[0].param_names.len()]];
        let x = [0.5, -1.0, 1.0, 2.0, 2.5, 0.25];
        let sigma = [0.5, 2.0, 4.0];
        let (mut plain, mut weighted) = (Vec::new(), Vec::new());
        jacobian_tied_into(&cg, &params, &x, None, &[], &mut plain).unwrap();
        jacobian_tied_into(&cg, &params, &x, Some(&sigma), &[], &mut weighted).unwrap();
        let rows = plain.chunks(cg.free_keys.len()).zip(sigma);
        let expected: Vec<f64> = rows
            .flat_map(|(r, s)| r.iter().map(move |v| v / s))
            .collect();
        assert!(expected.iter().any(|v| *v != 0.0));
        assert_eq!(weighted, expected);
    }

    /// Build a single-node Gaussian2D graph plus its flat param map.
    fn single_gaussian2d() -> (FitGraphSpec, HashMap<String, f64>) {
        let mut params = HashMap::new();
        params.insert("amplitude".to_string(), make_param(3.0, true));
        params.insert("center_x".to_string(), make_param(0.5, true));
        params.insert("center_y".to_string(), make_param(-1.0, true));
        params.insert("sigma_x".to_string(), make_param(1.0, true));
        params.insert("sigma_y".to_string(), make_param(1.5, true));
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g2".to_string(),
                model_type: ModelTypeStr::Gaussian2D,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let pf = flat(&[
            ("g2.amplitude", 3.0),
            ("g2.center_x", 0.5),
            ("g2.center_y", -1.0),
            ("g2.sigma_x", 1.0),
            ("g2.sigma_y", 1.5),
        ]);
        (graph, pf)
    }

    /// Real (passing) test: the executor must stride a 2-column flat `x` so each
    /// point receives its full `[x, y]` coordinate.  A constant model ignores
    /// coordinates, so this asserts the *layout* contract (n_points = len/stride)
    /// holds for stride > 1 while the 1-D path stays identical.
    #[test]
    fn executor_strides_two_column_x_for_constant_model() {
        // Constant is a 1-D model (n_dims == 1); to exercise stride==2 layout we
        // pair it with a Gaussian2D node that fixes the graph dimensionality to 2.
        // Here we instead use a pure-2D graph and a constant offset is emulated by
        // a Gaussian2D with zero amplitude is overkill — use Gaussian2D directly
        // but assert the *point count*, which is the striding invariant.
        let (graph, pf) = single_gaussian2d();
        let cg = CompiledGraph::compile(&graph).unwrap();
        assert_eq!(cg.n_dims().unwrap(), 2);

        // Three points laid out point-major: [x0,y0, x1,y1, x2,y2].
        let x_flat = vec![0.5, -1.0, 10.0, 10.0, 0.5, -1.0];
        let vals = evaluate_compiled(&cg, &pf, &x_flat).unwrap();
        assert_eq!(vals.len(), 3, "len/stride = 6/2 = 3 points");

        // Point 0 and 2 are at the center → value == amplitude (3.0).
        assert_relative_eq!(vals[0], 3.0, epsilon = 1e-12);
        assert_relative_eq!(vals[2], 3.0, epsilon = 1e-12);
        // Point 1 is far from center → strongly attenuated, strictly < amplitude.
        assert!(
            vals[1] < 1e-6,
            "far-field point should be ~0, got {}",
            vals[1]
        );

        // Sanity: a non-multiple-of-stride buffer is rejected.
        assert!(evaluate_compiled(&cg, &pf, &[0.0, 0.0, 0.0]).is_err());
    }

    /// Real (passing) test: the 1-D path is unchanged — a constant model over a
    /// plain 1-column `x` still yields one value per element.
    #[test]
    fn executor_one_d_constant_path_unchanged() {
        let mut params = HashMap::new();
        params.insert("c".to_string(), make_param(7.0, true));
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "bg".to_string(),
                model_type: ModelTypeStr::Constant,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let pf = flat(&[("bg.c", 7.0)]);
        let cg = CompiledGraph::compile(&graph).unwrap();
        assert_eq!(cg.n_dims().unwrap(), 1);
        let vals = evaluate_compiled(&cg, &pf, &[0.0, 1.0, 2.0, 3.0]).unwrap();
        assert_eq!(vals.len(), 4);
        for v in &vals {
            assert_relative_eq!(*v, 7.0, epsilon = 1e-12);
        }
    }

    #[test]
    fn gaussian2d_grid_evaluation_is_peaked_at_center() {
        // The 2-D *evaluation* half of a round-trip: a Gaussian2D over a strided
        // 5x5 grid yields one value per point, all positive, peaking at the grid
        // node nearest the true center (0.5, -1.0). The full solver-side round
        // trip (perturb start → fit → recover params) lives in the solver crate
        // (`crates/spectrafit-solver/tests/gaussian2d.rs`), which — unlike this
        // graph crate — depends on the solver. 2-D fitting works end-to-end; the
        // strided-x plumbing (`point_major_x`, point-count residual/Jacobian
        // sizing) was already complete.
        let (graph, pf_true) = single_gaussian2d();
        let cg = CompiledGraph::compile(&graph).unwrap();

        // Build a synthetic grid (5x5) flattened point-major: [xᵢ, yᵢ] per point.
        let mut x_flat = Vec::new();
        let mut coords = Vec::new();
        for i in 0..5 {
            for j in 0..5 {
                let xi = -2.0 + i as f64;
                let yj = -3.0 + j as f64;
                x_flat.push(xi);
                x_flat.push(yj);
                coords.push((xi, yj));
            }
        }
        let y = evaluate_compiled(&cg, &pf_true, &x_flat).unwrap();
        assert_eq!(y.len(), 25, "len/stride = 50/2 = 25 points");

        // Every value is positive and bounded by the amplitude (3.0).
        for &v in &y {
            assert!(v > 0.0 && v <= 3.0 + 1e-12, "value out of range: {v}");
        }

        // The peak grid value sits at the node nearest the true center (0.5,-1.0):
        // (cx≈0.0..1.0, cy=-1.0) → grid index (2,2) = coord (0.0, -1.0).
        let (peak_idx, &peak) = y
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();
        assert!(peak > 0.0);
        let (px, py) = coords[peak_idx];
        assert!(
            (px - 0.0).abs() <= 1.0 && (py - (-1.0)).abs() <= 1e-12,
            "peak at ({px},{py}) not nearest true center (0.5,-1.0)"
        );
    }

    #[test]
    fn gaussian2d_jacobian_matches_finite_difference() {
        // Mirror of `jacobian_matches_finite_difference`, but over a strided
        // 2-D coordinate.  Verifies the executor passes the full [x, y] coord to
        // the analytical Jacobian and that it matches a forward difference.
        let (graph, pf) = single_gaussian2d();
        let cg = CompiledGraph::compile(&graph).unwrap();
        // Single off-center point [x, y].
        let x = vec![0.9f64, -0.2f64];
        let h = 1e-6;
        let jac = jacobian_compiled(&cg, &pf, &x).unwrap();
        assert_eq!(jac.nrows(), 1);
        assert_eq!(jac.ncols(), 5);

        let keys = [
            "g2.amplitude",
            "g2.center_x",
            "g2.center_y",
            "g2.sigma_x",
            "g2.sigma_y",
        ];
        for (col, key) in keys.iter().enumerate() {
            let mut pf_plus = pf.clone();
            *pf_plus.get_mut(*key).unwrap() += h;
            let f_plus = evaluate_compiled(&cg, &pf_plus, &x).unwrap()[0];
            let f_base = evaluate_compiled(&cg, &pf, &x).unwrap()[0];
            let fd = (f_plus - f_base) / h;
            assert!(
                (jac[(0, col)] - fd).abs() < 1e-5,
                "col {} ({}) analytical vs FD mismatch: got {}, expected {}",
                col,
                key,
                jac[(0, col)],
                fd
            );
        }
    }

    #[test]
    fn dataset_index_scopes_local_node_to_its_dataset() {
        // Two datasets of 3 points each, x concatenated (offsets [0, 3, 6]).
        // "gg" is global (dataset_index=None) → contributes to all 6 points.
        // "gl" is local to dataset 1 (dataset_index=Some(1)) → only points 3..6.
        let mk_node = |id: &str, ds: Option<usize>, c: f64| ModelNodeSpec {
            shared: Default::default(),
            id: id.to_string(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: ds,
            parameters: {
                let mut p = HashMap::new();
                p.insert("amplitude".to_string(), make_param(1.0, true));
                p.insert("center".to_string(), make_param(c, true));
                p.insert("sigma".to_string(), make_param(0.5, true));
                p.into_iter().collect()
            },
            table: None,
        };
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![mk_node("gg", None, 0.0), mk_node("gl", Some(1), 5.0)],
            expr_edges: vec![],
        };
        let mut cg = CompiledGraph::compile(&graph).unwrap();
        cg.dataset_offsets = vec![0, 3, 6];

        let x = vec![-0.5, 0.0, 0.5, 4.5, 5.0, 5.5];
        let pf = flat(&[
            ("gg.amplitude", 1.0),
            ("gg.center", 0.0),
            ("gg.sigma", 0.5),
            ("gl.amplitude", 1.0),
            ("gl.center", 5.0),
            ("gl.sigma", 0.5),
        ]);

        // Components: the local node is zero on dataset 0, nonzero on dataset 1.
        let comps = evaluate_components_compiled(&cg, &pf, &x).unwrap();
        assert!(
            comps["gl"][0..3].iter().all(|&v| v == 0.0),
            "local node must contribute zero outside its dataset"
        );
        assert!(
            comps["gl"][3..6].iter().any(|&v| v.abs() > 1e-6),
            "local node must contribute inside its dataset"
        );
        assert!(comps["gg"][0..3].iter().any(|&v| v.abs() > 1e-6));

        // best_fit on a dataset-0 point excludes the local node (= gg only).
        let best = evaluate_compiled(&cg, &pf, &x).unwrap();
        assert!(
            (best[1] - comps["gg"][1]).abs() < 1e-12,
            "best_fit on dataset 0 must exclude the local node"
        );

        // Jacobian: the local node's free columns are zero on dataset-0 rows.
        let node_params: Vec<Vec<f64>> = (0..cg.nodes.len())
            .map(|i| cg.node_params(i, &pf).unwrap())
            .collect();
        let mut jdata = Vec::new();
        jacobian_compiled_indexed_into(&cg, &node_params, &x, &mut jdata).unwrap();
        let n_free = cg.free_keys.len();
        let gl_cols: Vec<usize> = cg
            .free_keys
            .iter()
            .enumerate()
            .filter(|(_, k)| k.starts_with("gl."))
            .map(|(i, _)| i)
            .collect();
        assert!(!gl_cols.is_empty());
        for row in 0..3 {
            for &col in &gl_cols {
                assert_eq!(
                    jdata[row * n_free + col],
                    0.0,
                    "local node Jacobian must be zero outside its dataset"
                );
            }
        }
    }

    /// A node whose `dataset_index` points beyond the recorded
    /// `dataset_offsets` must produce a `CoreError`, not an index panic, in the
    /// scoped eval/residual/Jacobian paths.
    #[test]
    fn out_of_range_dataset_index_errors_not_panics() {
        let mk_node = |id: &str, ds: Option<usize>, c: f64| ModelNodeSpec {
            shared: Default::default(),
            id: id.to_string(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index: ds,
            parameters: {
                let mut p = HashMap::new();
                p.insert("amplitude".to_string(), make_param(1.0, true));
                p.insert("center".to_string(), make_param(c, true));
                p.insert("sigma".to_string(), make_param(0.5, true));
                p.into_iter().collect()
            },
            table: None,
        };
        // Two datasets recorded (offsets [0, 3, 6] → valid indices 0 and 1),
        // but "gl" references dataset 2 — beyond the offsets array.
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![mk_node("gg", None, 0.0), mk_node("gl", Some(2), 5.0)],
            expr_edges: vec![],
        };
        let mut cg = CompiledGraph::compile(&graph).unwrap();
        cg.dataset_offsets = vec![0, 3, 6]; // 2 datasets → index 2 is out of range

        let x = vec![-0.5, 0.0, 0.5, 4.5, 5.0, 5.5];
        let y = vec![0.0; 6];
        let sigma = vec![1.0; 6];
        let pf = flat(&[
            ("gg.amplitude", 1.0),
            ("gg.center", 0.0),
            ("gg.sigma", 0.5),
            ("gl.amplitude", 1.0),
            ("gl.center", 5.0),
            ("gl.sigma", 0.5),
        ]);

        // best_fit (scoped sum) must error, not panic.
        let err = evaluate_compiled(&cg, &pf, &x).unwrap_err();
        assert!(
            format!("{err}").contains("dataset_index"),
            "expected a dataset_index range error, got: {err}"
        );

        // Components path must error too.
        assert!(evaluate_components_compiled(&cg, &pf, &x).is_err());

        // Residual path must error.
        let node_params: Vec<Vec<f64>> = (0..cg.nodes.len())
            .map(|i| cg.node_params(i, &pf).unwrap())
            .collect();
        let mut res = vec![0.0; 6];
        assert!(
            residuals_compiled_indexed_into(&cg, &node_params, &x, &y, &sigma, &mut res).is_err()
        );

        // Jacobian (unweighted and weighted) post-pass must error.
        let mut jdata = Vec::new();
        assert!(jacobian_compiled_indexed_into(&cg, &node_params, &x, &mut jdata).is_err());
        let mut jw = Vec::new();
        assert!(
            jacobian_compiled_indexed_weighted_into(&cg, &node_params, &x, &sigma, &mut jw)
                .is_err()
        );
    }

    /// An `x` buffer whose length is not a multiple of `n_dims`
    /// must surface the typed `GraphError::XBufferStrideMismatch` variant via
    /// the CoreError boundary conversion (a stale stringly-typed message would
    /// silently regress the typed-error contract).
    #[test]
    fn x_buffer_stride_mismatch_emits_graph_error_variant() {
        // Single Gaussian2D: n_dims = 2. Hand it an 7-long buffer (odd → not a
        // multiple of 2) so `coord_layout` rejects it.
        let mut params = HashMap::new();
        params.insert("amplitude".to_string(), make_param(1.0, true));
        params.insert("center_x".to_string(), make_param(0.0, true));
        params.insert("center_y".to_string(), make_param(0.0, true));
        params.insert("sigma_x".to_string(), make_param(1.0, true));
        params.insert("sigma_y".to_string(), make_param(1.0, true));
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "g".to_string(),
                model_type: ModelTypeStr::Gaussian2D,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let cg = CompiledGraph::compile(&graph).unwrap();
        let pf = flat(&[
            ("g.amplitude", 1.0),
            ("g.center_x", 0.0),
            ("g.center_y", 0.0),
            ("g.sigma_x", 1.0),
            ("g.sigma_y", 1.0),
        ]);

        let bad_x: Vec<f64> = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // length 7, n_dims = 2
        let err = evaluate_compiled(&cg, &pf, &bad_x).unwrap_err();
        let expected: CoreError = GraphError::XBufferStrideMismatch {
            x_len: 7,
            n_dims: 2,
        }
        .into();
        assert_eq!(format!("{err}"), format!("{expected}"));
    }

    /// Every tie kind the blocks have to get right: two datasets with their own
    /// nodes, a tie across them, a chained row of terms and an empty gradient.
    fn tied_graph(n_points: usize) -> (CompiledGraph, Vec<Vec<f64>>, Vec<TieColumn>) {
        let node = |id: &str, dataset_index| ModelNodeSpec {
            shared: Default::default(),
            id: id.to_string(),
            model_type: ModelTypeStr::Gaussian,
            dataset_index,
            parameters: [("amplitude", 2.0), ("center", 1.0), ("sigma", 0.5)]
                .into_iter()
                .map(|(k, v)| (k.to_string(), make_param(v, id != "t")))
                .collect(),
            table: None,
        };
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![node("a", Some(0)), node("b", Some(1)), node("t", Some(1))],
            expr_edges: vec![],
        };
        let mut cg = CompiledGraph::compile(&graph).unwrap();
        let split = n_points / 3;
        cg.dataset_offsets = vec![0, split, n_points];
        let params = vec![
            vec![2.0, 1.0, 0.5],
            vec![1.5, 1.2, 0.4],
            vec![0.7, 0.8, 0.6],
        ];
        let tie = |param, gradient: &[(usize, f64)]| TieColumn {
            node: 2,
            param,
            gradient: gradient.to_vec(),
        };
        let ties = vec![
            tie(0, &[(0, 0.3), (3, -1.7)]),
            tie(1, &[]),
            tie(2, &[(0, 0.1), (5, 1.0)]),
        ];
        (cg, params, ties)
    }

    /// The Jacobian written out point by point.
    fn tied_reference(
        cg: &CompiledGraph,
        params: &[Vec<f64>],
        x: &[f64],
        sigma: &[f64],
        ties: &[TieColumn],
    ) -> Vec<f64> {
        let n_free = cg.free_keys.len();
        let mut out = Vec::new();
        for (p, (&xi, &s)) in x.iter().zip(sigma).enumerate() {
            let dataset = usize::from(p >= cg.dataset_offsets[1]);
            let slot = |node: usize, param: usize| {
                if cg.nodes[node].dataset_index == Some(dataset) {
                    kernel_of(&cg.nodes[node]).jacobian(&[xi], &params[node])[param] / s
                } else {
                    0.0
                }
            };
            let mut row = vec![0.0; n_free];
            for (node, columns) in cg.node_free_cols.iter().enumerate() {
                for &(param, col) in columns {
                    row[col] = slot(node, param);
                }
            }
            for tie in ties {
                for &(col, d) in &tie.gradient {
                    row[col] += slot(tie.node, tie.param) * d;
                }
            }
            out.extend(row);
        }
        out
    }

    /// The block holds no more than its limit, at least 16 rows and a multiple
    /// of 16, whatever the number of columns.
    #[test]
    fn a_block_is_bounded_in_rows_and_values() {
        assert_eq!(block_rows(1), BLOCK_VALUES);
        assert_eq!(block_rows(8), 8192);
        assert_eq!(block_rows(1001), 64);
        assert_eq!(block_rows(BLOCK_VALUES / 16), 16);
        assert_eq!(block_rows(BLOCK_VALUES), 16);
        assert_eq!(block_rows(10 * BLOCK_VALUES), 16);
    }

    /// The blocks change no number: at, just below and just above the end of a
    /// block, with and without σ, on one thread and on three.
    #[test]
    fn tied_jacobian_has_the_same_rows_in_every_block() {
        let rows = block_rows(8);
        let pool = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
        };
        for n in [1, rows - 1, rows, rows + 1, 10 * rows + 5] {
            let (cg, params, ties) = tied_graph(n);
            let x: Vec<f64> = (0..n).map(|i| 3.0 * i as f64 / n as f64).collect();
            let sigma: Vec<f64> = (0..n).map(|i| 1.0 + (i % 7) as f64).collect();
            for sigma in [None, Some(&sigma[..])] {
                let ones = vec![1.0; n];
                let want = tied_reference(&cg, &params, &x, sigma.unwrap_or(&ones), &ties);
                for threads in [1, 3] {
                    let mut got = vec![7.0; 3];
                    pool(threads)
                        .install(|| jacobian_tied_into(&cg, &params, &x, sigma, &ties, &mut got))
                        .unwrap();
                    assert!(got == want, "{n} points, {threads} threads");
                }
            }
        }
    }

    /// A point of a two-dimensional model takes two coordinates in every block,
    /// and one tie is enough to add a column.
    #[test]
    fn tied_jacobian_of_a_surface_takes_both_coordinates() {
        let (mut graph, pf) = single_gaussian2d();
        graph.nodes[0].parameters.get_mut("sigma_y").unwrap().vary = false;
        let cg = CompiledGraph::compile(&graph).unwrap();
        let params = vec![cg.node_params(0, &pf).unwrap()];
        let tie = TieColumn {
            node: 0,
            param: 4,
            gradient: vec![(3, 0.5)],
        };
        let n = block_rows(5) + 1;
        let x: Vec<f64> = (0..2 * n).map(|i| (i % 23) as f64 / 7.0 - 1.0).collect();
        let mut got = Vec::new();
        jacobian_tied_into(&cg, &params, &x, None, &[tie], &mut got).unwrap();
        assert_eq!(got.len(), 4 * n);
        for (coord, row) in x.chunks_exact(2).zip(got.chunks_exact(4)) {
            let d = kernel_of(&cg.nodes[0]).jacobian(coord, &params[0]);
            assert_eq!(row, [d[0], d[1], d[2], d[3] + d[4] * 0.5]);
        }
    }

    /// Without a free parameter the Jacobian has no columns, with ties too.
    #[test]
    fn tied_jacobian_without_free_parameters_is_empty() {
        let mut params = HashMap::new();
        params.insert("c".to_string(), make_param(1.0, false));
        let graph = FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: vec![ModelNodeSpec {
                shared: Default::default(),
                id: "k".to_string(),
                model_type: ModelTypeStr::Constant,
                dataset_index: None,
                parameters: params.into_iter().collect(),
                table: None,
            }],
            expr_edges: vec![],
        };
        let cg = CompiledGraph::compile(&graph).unwrap();
        let tie = TieColumn {
            node: 0,
            param: 0,
            gradient: vec![],
        };
        let mut got = vec![1.0];
        jacobian_tied_into(&cg, &[vec![1.0]], &[0.0, 1.0], None, &[tie], &mut got).unwrap();
        assert!(got.is_empty());
    }

    /// A wrong σ or dataset is reported before any block, also without points.
    #[test]
    fn tied_jacobian_reports_a_wrong_shape() {
        let (mut cg, params, ties) = tied_graph(6);
        let x = [0.0; 6];
        let mut out = Vec::new();
        let message = |r: Result<(), CoreError>| r.unwrap_err().to_string();
        for n in [5, 7] {
            let sigma = vec![1.0; n];
            let mut run = |ties: &[TieColumn]| {
                message(jacobian_tied_into(
                    &cg,
                    &params,
                    &x,
                    Some(&sigma),
                    ties,
                    &mut out,
                ))
            };
            assert_eq!(run(&ties), run(&[]));
        }
        cg.nodes[0].dataset_index = Some(2);
        for x in [&x[..], &[]] {
            let mut run = |ties: &[TieColumn]| {
                message(jacobian_tied_into(&cg, &params, x, None, ties, &mut out))
            };
            assert_eq!(run(&ties), run(&[]));
        }
    }

    thread_local! {
        /// The partials and the points [`Cubic`] was asked for on this thread.
        static ASKED: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
    }

    /// `f = p0 + p1·x + p2·x² + p3·x³` for `x < 100`, which counts what it is asked for.
    struct Cubic;

    impl spectrafit_models::Model for Cubic {
        fn eval(&self, x: &[f64], p: &[f64]) -> f64 {
            ASKED.with(|n| n.set((n.get().0, n.get().1 + 1)));
            p[0] + x[0] * (p[1] + x[0] * (p[2] + x[0] * p[3]))
        }
        fn jacobian_into(&self, x: &[f64], _p: &[f64], out: &mut spectrafit_models::Partials<'_>) {
            for j in 0..4 {
                out.set(j, || {
                    ASKED.with(|n| n.set((n.get().0 + 1, n.get().1)));
                    x[0].powi(j as i32)
                });
            }
        }
        fn check(&self, coords: &[f64], _p: &[f64]) -> Result<(), CoreError> {
            match coords.iter().find(|x| **x >= 100.0) {
                Some(x) => Err(CoreError::Eval(format!("no value at {x}"))),
                None => Ok(()),
            }
        }
        fn feature_scales(&self, _p: &[f64]) -> Vec<f64> {
            vec![1.0; 4]
        }
        fn linear_reach(&self, _p: &[f64], _axis: &[f64]) -> Vec<Option<f64>> {
            vec![Some(1.0); 4]
        }
        fn derivative_rule(&self) -> spectrafit_models::DerivativeRule {
            spectrafit_models::DerivativeRule::Exact
        }
        fn param_names(&self) -> Vec<std::borrow::Cow<'static, str>> {
            ["amplitude", "center", "sigma", "fraction"]
                .map(Into::into)
                .to_vec()
        }
    }

    /// `n` nodes with a [`Cubic`] each, whose first and last parameter are free.
    fn cubics(n: usize) -> (CompiledGraph, Vec<Vec<f64>>) {
        let node = |i: usize| ModelNodeSpec {
            shared: Default::default(),
            id: format!("n{i}"),
            model_type: ModelTypeStr::Voigt,
            dataset_index: None,
            parameters: [
                ("amplitude", true),
                ("center", false),
                ("sigma", false),
                ("fraction", true),
            ]
            .map(|(name, vary)| (name.to_string(), make_param(0.5, vary)))
            .into_iter()
            .collect(),
            table: None,
        };
        let mut cg = CompiledGraph::compile(&FitGraphSpec {
            relations: Default::default(),
            operators: Default::default(),
            parameters: Default::default(),
            derived: Default::default(),
            schema_version: "0.1".to_string(),
            nodes: (0..n).map(node).collect(),
            expr_edges: vec![],
        })
        .unwrap();
        for node in &mut cg.nodes {
            node.primitive = Primitive::Kernel(Box::new(Cubic)).into();
        }
        (cg, vec![vec![0.5; 4]; n])
    }

    /// Two of four parameters are held, so every Jacobian path asks a node for two partials
    /// per point, and a node of one dataset for its own points only.
    #[test]
    fn a_node_is_asked_for_its_free_partials_at_its_own_points() {
        let x = [0.5, 1.5, 2.5, 3.5, 4.5];
        let sigma = [2.0; 5];
        let asked = |f: &mut dyn FnMut()| {
            ASKED.with(|n| n.set((0, 0)));
            f();
            ASKED.with(std::cell::Cell::get)
        };
        for n in [1, 2] {
            let (mut cg, params) = cubics(n);
            let mut data = Vec::new();
            for sigma in [None, Some(&sigma[..])] {
                let count = asked(&mut || {
                    jacobian_tied_into(&cg, &params, &x, sigma, &[], &mut data).unwrap();
                });
                assert_eq!(count.0, 2 * x.len() * n);
            }
            let tie = TieColumn {
                node: 0,
                param: 2,
                gradient: vec![(0, 3.0)],
            };
            let count = asked(&mut || {
                jacobian_tied_into(
                    &cg,
                    &params,
                    &x,
                    None,
                    std::slice::from_ref(&tie),
                    &mut data,
                )
                .unwrap();
            });
            assert_eq!(count.0, (2 * n + 1) * x.len());
            assert_eq!(data[..2], [1.0 + 3.0 * 0.25, 0.125]);

            cg.dataset_offsets = vec![0, 2, 5];
            cg.nodes[0].dataset_index = Some(1);
            let mut residuals = [0.0; 5];
            let count = asked(&mut || {
                jacobian_tied_into(&cg, &params, &x, Some(&sigma), &[], &mut data).unwrap();
                residuals_compiled_indexed_into(
                    &cg,
                    &params,
                    &x,
                    &[0.0; 5],
                    &sigma,
                    &mut residuals,
                )
                .unwrap();
            });
            let points = 3 + 5 * (n - 1);
            assert_eq!(count, (2 * points, points));
        }
    }

    /// What a node refuses reaches the caller of every pass as the error of the node.
    #[test]
    fn the_refusal_of_a_node_is_the_error_of_the_pass() {
        let x = [0.5, 100.0, 1.5];
        let sigma = [1.0; 3];
        for n in [1, 2] {
            let (cg, params) = cubics(n);
            let (mut out, mut data) = ([0.0; 3], Vec::new());
            let passes = [
                evaluate_compiled_indexed_into(&cg, &params, &x, &mut out),
                residuals_compiled_indexed_into(&cg, &params, &x, &[0.0; 3], &sigma, &mut out),
                jacobian_compiled_indexed_into(&cg, &params, &x, &mut data),
                jacobian_compiled_indexed_weighted_into(&cg, &params, &x, &sigma, &mut data),
            ];
            for (i, pass) in passes.into_iter().enumerate() {
                let message = pass.expect_err("a coordinate out of reach").to_string();
                assert!(message.contains("no value at 100"), "pass {i}: {message}");
            }
        }
    }
}
