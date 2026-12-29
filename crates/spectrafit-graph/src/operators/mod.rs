//! Operators: nodes whose curve is made from the curves of other nodes.
//!
//! A `broaden` operator convolves the sum of its inputs with a kernel and stands in their place in
//! the model. A `shirley` or `tougaard` operator calculates a background from its inputs and is added
//! to them. All three are linear in the curves below them, so a derivative of an input goes
//! through the operator as its curve does; the derivative over a parameter of the operator is
//! another operator on the same sum.
//!
//! The value at a point needs the inputs at other points. The step and the length of the kernel are
//! fixed from the data once ([`resolve_operators`]), and the curve is then defined at any single
//! coordinate:
//!
//! `y(x) = Σ_j w_j · f(x − j·step)`
//!
//! The inputs are evaluated there, also between, beside and beyond the data points. A masked
//! point, a part of the data or one point alone therefore has the value it has among all
//! others. The Fourier transform is a fast way to the same sum for a run of points. On points that are
//! close to an equal grid, a value is interpolated between two such runs ([`almost_even`]); its
//! error is far below the change that their offsets from the grid make, and it depends on the other points
//! within that error.
//!
//! [`pass`] is the one evaluation of a graph with operators. It works on whole datasets, one after
//! the other, and gives the curve and any columns of the Jacobian together.

mod almost_even;
mod background;
mod convolve;
mod grid;
mod kernel;
mod limits;
mod pass;
mod reach;
mod rules;
#[cfg(test)]
mod tests;

pub(crate) use grid::resolve_for_values;
pub use grid::{operator_runs, resolve_operators, values_kept};
pub(crate) use pass::{components, pass, Asked, Columns};
pub use reach::coordinates_read;
pub(crate) use reach::first_refusal;
pub(crate) use rules::{operator_parameters, operator_problems, operator_signature};

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use spectrafit_types::{FitGraphSpec, OperatorGrid, OperatorKind};

use convolve::{KernelCache, Plans};
use kernel::Rule;
use limits::inputs_first;

/// The longest kernel that is summed directly; a longer one goes through the Fourier transform.
pub(crate) const DIRECT_POINTS: usize = 64;

/// The operators of a compiled graph. Their parameters are those of the entries of
/// [`CompiledGraph::nodes`](crate::CompiledGraph::nodes) from `n_kernels` on.
pub(crate) struct Operators {
    /// The number of nodes with a kernel. A source is a node, or an operator after all nodes.
    n_kernels: usize,
    /// Per source the `broaden` that stands in its place in the sum, as an index of `list`.
    replaced_by: Vec<Option<usize>>,
    /// Per source whether an operator reads it.
    is_read: Vec<bool>,
    list: Vec<Operator>,
    /// The positions in `list`, each after those of the operators it reads.
    order: Vec<usize>,
    /// Shared by the kernels of all operators and datasets.
    plans: Plans,
    passes: AtomicUsize,
}

/// One operator, ready for evaluation.
struct Operator {
    id: String,
    rule: Rule,
    /// The sources it acts on, in the order of the request.
    inputs: Vec<usize>,
    grids: Vec<OperatorGrid>,
    /// Per dataset, the kernel at the last parameters.
    caches: Vec<KernelCache>,
}

impl Operators {
    /// The operators of a `graph` that passed [`operator_problems`], `None` without any.
    pub(crate) fn bind(graph: &FitGraphSpec) -> Option<Self> {
        if graph.operators.is_empty() {
            return None;
        }
        // The hidden variables behind them have no curve.
        let n_curves = graph.nodes.len() + graph.operators.len();
        let ids = graph.parameter_sets().map(|(id, _)| id).take(n_curves);
        let sources: HashMap<&str, usize> = ids.enumerate().map(|(i, id)| (id, i)).collect();
        let mut replaced_by = vec![None; sources.len()];
        let mut is_read = vec![false; sources.len()];
        let mut list = Vec::with_capacity(graph.operators.len());
        for (position, spec) in graph.operators.iter().enumerate() {
            let inputs = spec.inputs.iter();
            let inputs: Vec<usize> = inputs
                .filter_map(|id| sources.get(id.as_str()).copied())
                .collect();
            inputs.iter().for_each(|&input| is_read[input] = true);
            if spec.kind == OperatorKind::Broaden {
                for &input in &inputs {
                    replaced_by[input] = Some(position);
                }
            }
            list.push(Operator {
                id: spec.id.clone(),
                rule: Rule::of(spec),
                inputs,
                grids: spec.grids.clone(),
                caches: spec.grids.iter().map(|_| KernelCache::default()).collect(),
            });
        }
        let n_kernels = graph.nodes.len();
        let read = |o: &Operator| {
            let inputs = o.inputs.iter();
            inputs.filter_map(|i| i.checked_sub(n_kernels)).collect()
        };
        let read: Vec<Vec<usize>> = list.iter().map(read).collect();
        Some(Self {
            n_kernels,
            order: inputs_first(&read),
            replaced_by,
            is_read,
            list,
            plans: Plans::default(),
            passes: AtomicUsize::new(0),
        })
    }

    /// Whether `source` is a node that no operator reads.
    fn leaves_alone(&self, source: usize) -> bool {
        source < self.n_kernels && !self.is_read[source]
    }

    /// How often the graph was evaluated, be it for the curve, the residuals or the Jacobian.
    pub(crate) fn passes(&self) -> usize {
        self.passes.load(Ordering::Relaxed)
    }

    /// How many Fourier transforms of a kernel were calculated.
    pub(crate) fn kernel_spectra(&self) -> usize {
        let caches = self.list.iter().flat_map(|o| &o.caches);
        caches.map(KernelCache::spectra).sum()
    }
}
