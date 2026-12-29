//! The points of a dataset as an operator sees them.

use std::borrow::Cow;
use std::collections::HashMap;

use spectrafit_types::{
    BroadenKernel, CoreError, FitGraphSpec, InputError, OperatorGrid, OperatorKind,
    OperatorRunSpec, OperatorSpec, ParameterSpec,
};

use super::almost_even::{is_almost_even, lattices_within};
use super::limits::{MAX_PAIRS, VALUES_PER_PAIR};
use super::{Operators, DIRECT_POINTS};
use crate::error::GraphError;
use crate::validate::check_graph;

/// How far a step may differ from the mean step, as a part of it.
const STEP_TOLERANCE: f64 = 5e-4;

/// How far a coordinate may lie beside a point of the grid, in units of the rounding of the
/// largest coordinate. More, and the points share a few lattices or have one each.
pub(super) const ROUNDINGS: f64 = 8.0;

/// The width of a Gaussian kernel in units of its largest `sigma`; beyond it lies 1e-15 of its area.
const GAUSSIAN_REACH: f64 = 8.0;

/// The most steps a kernel reaches to each side.
const MAX_HALF_WIDTH: usize = 1 << 20;

/// `graph` with the points of every dataset at its operators.
///
/// `datasets` holds the coordinates of each dataset with its masked points, which count as any
/// other. The step and the length of every kernel are set here, once for all evaluations. A graph without operators
/// comes back as it is, and so does one whose operators have their points already.
///
/// # Errors
/// The first problem of the graph; [`InputError::NonUniformGrid`] for a dataset whose steps
/// differ or that has one point; [`CoreError::Spec`] for a table with another step, a window that is
/// too long or shorter than a step, too many operators on too many datasets, and operators that read too much for
/// the size of the data, see `limits`.
pub fn resolve_operators<'g>(
    graph: &'g FitGraphSpec,
    datasets: &[&[f64]],
) -> Result<Cow<'g, FitGraphSpec>, CoreError> {
    resolve(graph, datasets, |_, p| p.value).map(|(graph, _)| graph)
}

/// About how many values the operators of `graph` keep in memory during a fit to `datasets`, for a caller
/// that runs several fits at a time. 0 without operators and for a graph that [`resolve_operators`] refuses.
#[must_use]
pub fn values_kept(graph: &FitGraphSpec, datasets: &[&[f64]]) -> usize {
    let pairs = graph.operators.len() * datasets.len();
    let kept = resolve(graph, datasets, |_, p| p.value).map(|(_, kept)| kept);
    kept.map_or(0, |kept| kept.saturating_add(VALUES_PER_PAIR * pairs))
}

/// [`resolve_operators`] for an evaluation at `values`: a Gaussian kernel reaches far enough
/// for a larger `sigma` there than the fixed one of the graph.
pub(crate) fn resolve_for_values<'g>(
    graph: &'g FitGraphSpec,
    values: &HashMap<String, f64>,
    datasets: &[&[f64]],
) -> Result<Cow<'g, FitGraphSpec>, CoreError> {
    resolve(graph, datasets, |key, p| {
        let given = values.get(key).copied().unwrap_or(0.0);
        p.value.abs().max(given.abs())
    })
    .map(|(graph, _)| graph)
}

fn resolve<'g>(
    graph: &'g FitGraphSpec,
    datasets: &[&[f64]],
    fixed_value: impl Fn(&str, &ParameterSpec) -> f64,
) -> Result<(Cow<'g, FitGraphSpec>, usize), CoreError> {
    if graph.operators.iter().all(|o| !o.grids.is_empty()) {
        return Ok((Cow::Borrowed(graph), 0));
    }
    check_graph(graph)?;
    check_pairs(graph, datasets.len())?;
    let points = datasets.iter().enumerate();
    let points: Vec<OperatorGrid> = points
        .map(|(dataset, x)| grid(dataset, x))
        .collect::<Result<_, _>>()?;
    let mut resolved = graph.clone();
    for operator in &mut resolved.operators {
        let reach = largest_sigma(graph, operator, &fixed_value).map(|s| GAUSSIAN_REACH * s);
        let grids = points.iter().map(|grid| {
            let half_width = half_width(operator, grid, reach)?;
            Ok::<_, CoreError>(OperatorGrid {
                half_width,
                ..*grid
            })
        });
        operator.grids = grids.collect::<Result<_, _>>()?;
    }
    let (lattices, kept) = lattices_allowed(&resolved)?;
    let grids = resolved.operators.iter_mut().flat_map(|o| &mut o.grids);
    for grid in grids.filter(|grid| grid.lattices > 0) {
        grid.lattices = lattices;
    }
    Ok((Cow::Owned(resolved), kept))
}

/// Refuse more than [`MAX_PAIRS`] pairs of an operator and a dataset, before there is memory for them.
pub(super) fn check_pairs(graph: &FitGraphSpec, n_datasets: usize) -> Result<(), CoreError> {
    let n_operators = graph.operators.len();
    match graph.operators.first() {
        Some(first) if n_operators.saturating_mul(n_datasets) > MAX_PAIRS => {
            Err(CoreError::from(GraphError::InvalidOperator {
                id: first.id.clone(),
                cause: format!(
                    "it is one of {n_operators} operators on {n_datasets} datasets, and a fit takes at most \
                     {MAX_PAIRS} pairs of an operator and a dataset; what helps is fewer datasets per fit"
                ),
            }))
        }
        _ => Ok(()),
    }
}

/// How many lattices an evaluation of points close to a grid may take, and the values that the operators keep.
///
/// # Errors
/// The refusal of a graph whose operators, with their points set, read more values than they may.
fn lattices_allowed(resolved: &FitGraphSpec) -> Result<(usize, usize), CoreError> {
    let nodes = resolved.nodes.iter();
    let nodes = nodes.map(|n| n.parameters.len() + n.shared.len());
    let operators = resolved.operators.iter();
    let operators = operators.map(|o| o.parameters.len() + o.shared.len());
    let n_params: Vec<usize> = nodes.chain(operators).collect();
    let Some(bound) = Operators::bind(resolved) else {
        return Ok((0, 0));
    };
    let (id, allowed) = match bound.values_within(&n_params) {
        Ok(values) => {
            let lattices = lattices_within(values.allowed, values.read);
            return Ok((lattices, values.kept));
        }
        Err(beyond) => beyond,
    };
    let refused = GraphError::InvalidOperator {
        id: id.to_owned(),
        cause: format!(
            "with it the operators read more than {allowed} values in one evaluation, the most for \
             a graph and data of this size; what helps is {}",
            bound.advice()
        ),
    };
    Err(refused.into())
}

/// The grid of the coordinates `x`, rising or falling, of a dataset.
fn grid(dataset: usize, x: &[f64]) -> Result<OperatorGrid, CoreError> {
    let refused = |index| CoreError::from(InputError::NonUniformGrid { dataset, index });
    let (&[first, ..], &[.., last]) = (x, x) else {
        // Nothing is evaluated there, so any step will do.
        return Ok(OperatorGrid {
            start: 0.0,
            step: 1.0,
            n_points: 0,
            half_width: 0,
            aligned: true,
            lattices: 0,
        });
    };
    let intervals = x.len() - 1;
    // Not a number for a single point.
    let mean = (last - first) / intervals as f64;
    if !(mean.is_finite() && mean != 0.0) {
        return Err(refused(intervals.min(1)));
    }
    let uneven = |pair: &[f64]| ((pair[1] - pair[0]) / mean - 1.0).abs() > STEP_TOLERANCE;
    if let Some(i) = x.windows(2).position(uneven) {
        return Err(refused(i + 1));
    }
    let mut grid = OperatorGrid {
        start: first.min(last),
        step: mean.abs(),
        n_points: x.len(),
        half_width: 0,
        aligned: true,
        lattices: 0,
    };
    grid.aligned = x.iter().all(|&x| index_on(&grid, x).is_some());
    if !grid.aligned && is_almost_even(&grid, x) {
        grid.lattices = 2;
    }
    Ok(grid)
}

/// The position of the point of `grid` nearest to `x`.
pub(super) fn nearest_index(grid: &OperatorGrid, x: f64) -> isize {
    ((x - grid.start) / grid.step).round() as isize
}

/// The position of `x` in `grid`, `None` when it lies beside its points.
pub(super) fn index_on(grid: &OperatorGrid, x: f64) -> Option<isize> {
    let i = nearest_index(grid, x);
    let end = grid.start + (grid.n_points as f64) * grid.step;
    let rounding = f64::EPSILON * grid.start.abs().max(end.abs()).max(x.abs());
    let beside = (x - (grid.start + i as f64 * grid.step)).abs();
    (beside <= ROUNDINGS * rounding).then_some(i)
}

/// The largest `sigma` a Gaussian kernel can have in a fit, where the graph says so.
fn largest_sigma(
    graph: &FitGraphSpec,
    operator: &OperatorSpec,
    fixed_value: impl Fn(&str, &ParameterSpec) -> f64,
) -> Option<f64> {
    if operator.kernel != Some(BroadenKernel::Gaussian) {
        return None;
    }
    let (key, p) = match operator.shared.get("sigma") {
        Some(shared) => (shared.clone(), graph.parameters.get(shared)?),
        None => {
            let own = operator.parameters.get("sigma")?;
            (format!("{}.sigma", operator.id), own)
        }
    };
    let mut edges = graph.expr_edges.iter();
    if p.expr.is_some() || edges.any(|e| e.target_node == operator.id && e.target_param == "sigma")
    {
        return None;
    }
    let largest = if p.vary {
        p.min.abs().max(p.max.abs())
    } else {
        fixed_value(&key, p).abs()
    };
    largest.is_finite().then_some(largest)
}

/// How many steps the kernel of `operator` reaches to each side; 0 for a background.
fn half_width(
    operator: &OperatorSpec,
    grid: &OperatorGrid,
    reach: Option<f64>,
) -> Result<usize, CoreError> {
    let refused = |cause: String| {
        CoreError::from(GraphError::InvalidOperator {
            id: operator.id.clone(),
            cause,
        })
    };
    if operator.kind != OperatorKind::Broaden {
        return Ok(0);
    }
    if let (Some(table), Some(step)) = (&operator.table, operator.table_step) {
        if grid.n_points > 0 && (step / grid.step - 1.0).abs() > STEP_TOLERANCE {
            return Err(refused(format!(
                "the step of its table is {step:?}, that of the data {:?}",
                grid.step
            )));
        }
        return Ok(table.len() / 2);
    }
    let span = grid.n_points.saturating_sub(1);
    if let Some(window) = operator.window {
        // A window that is a multiple of the step to rounding keeps its last point.
        let steps = (window / grid.step * (1.0 + 1e-12)).floor();
        if steps > MAX_HALF_WIDTH as f64 {
            return Err(refused(format!(
                "its window of {window:?} is longer than {MAX_HALF_WIDTH} steps of the data"
            )));
        }
        if grid.n_points > 0 && steps < 1.0 {
            return Err(refused(format!(
                "its window of {window:?} is shorter than the step of the data, {:?}, so the \
                 kernel would change nothing",
                grid.step
            )));
        }
        return Ok(steps as usize);
    }
    // The cast saturates.
    let reach = reach.map_or(span, |r| (r / grid.step).ceil() as usize);
    Ok(reach.min(span).clamp(1, MAX_HALF_WIDTH))
}

/// How each operator of a graph from [`resolve_operators`] is evaluated on each dataset.
#[must_use]
pub fn operator_runs(graph: &FitGraphSpec) -> Vec<OperatorRunSpec> {
    let runs = graph.operators.iter().flat_map(|operator| {
        let grids = operator.grids.iter().enumerate();
        grids.map(move |(dataset, grid)| {
            let broaden = operator.kind == OperatorKind::Broaden;
            let kernel_points = if broaden {
                2 * grid.half_width + 1
            } else {
                grid.n_points
            };
            let path = match operator.kind {
                _ if !grid.aligned && grid.lattices == 0 => "pointwise",
                OperatorKind::Shirley => "cumulative",
                OperatorKind::Broaden | OperatorKind::Tougaard
                    if kernel_points <= DIRECT_POINTS =>
                {
                    "direct"
                }
                OperatorKind::Broaden | OperatorKind::Tougaard => "fft",
            };
            OperatorRunSpec {
                operator: operator.id.clone(),
                dataset,
                path: path.to_owned(),
                kernel_points,
                step: grid.step,
                window: broaden.then_some(grid.half_width as f64 * grid.step),
            }
        })
    });
    runs.collect()
}
