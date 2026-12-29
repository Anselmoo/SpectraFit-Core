//! The hot path of a fit does not allocate.
//!
//! A counting allocator serves the unit tests of this crate. It counts per thread, so
//! tests that run at the same time do not disturb each other. Each test warms the
//! buffers up once and then counts the allocations of repeated calls.
//!
//! Two kinds of node are left out. `kinetic_ode` is the result of an external solver, which
//! takes its memory for every solve, and a graph with operators works on whole curves.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use faer::Mat;
use spectrafit_graph::CompiledGraph;
use spectrafit_levenberg_marquardt::TrustRegionProblem;
use spectrafit_types::{
    ExprEdge, FitGraphSpec, JacobianMode, MeasurementSpec, ModelNodeSpec, ModelTypeStr,
    ParameterSpec,
};

use crate::jacobian_mode_tests::{fixture, flat_params, kinds, problem, single_node_graph};
use crate::lm_problem::{compile_scoped, WeightedObjective};

thread_local! {
    /// The allocations of this thread so far.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

/// The system allocator, counting every request for new or larger memory.
struct Counting;

// SAFETY: every call goes to `System` unchanged; the counter is a plain cell of the
// thread, which neither allocates nor runs a destructor.
#[allow(unsafe_code)] // an allocator can only be written as an unsafe impl; test build only
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
        // SAFETY: the caller's guarantees for `alloc` are passed on.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` comes from `System` with this layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|n| n.set(n.get() + 1));
        // SAFETY: `ptr` comes from `System` with this layout.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// The allocations `work` makes on this thread.
fn allocations(work: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    work();
    ALLOCATIONS.with(Cell::get) - before
}

/// Three Lorentzians with five ties: affine, a root of a product and a power, quotient, a
/// difference and a chain.
pub(crate) fn five_ties() -> FitGraphSpec {
    let parameter = |value: f64| ParameterSpec {
        value,
        min: f64::NEG_INFINITY,
        max: f64::INFINITY,
        vary: true,
        expr: None,
        scale: None,
    };
    let node = |id: &str, center: f64| ModelNodeSpec {
        shared: Default::default(),
        id: id.into(),
        model_type: ModelTypeStr::Lorentzian,
        dataset_index: None,
        parameters: [("amplitude", 2.0), ("center", center), ("sigma", 0.5)]
            .into_iter()
            .map(|(name, value)| (name.to_string(), parameter(value)))
            .collect(),
        table: None,
    };
    let tie = |node: &str, param: &str, expression: &str| ExprEdge {
        target_node: node.into(),
        target_param: param.into(),
        expression: expression.into(),
    };
    FitGraphSpec {
        relations: Default::default(),
        operators: Default::default(),
        parameters: Default::default(),
        derived: Default::default(),
        schema_version: "0.1".into(),
        nodes: vec![node("a", -1.0), node("b", 0.5), node("c", 2.0)],
        expr_edges: vec![
            tie("b", "amplitude", "0.5 * a.amplitude + 0.1"),
            tie("b", "sigma", "sqrt(a.sigma * a.sigma ^ 3 + 0.25)"),
            tie("c", "sigma", "a.sigma / a.amplitude"),
            tie("c", "center", "b.center - a.center"),
            tie("c", "amplitude", "2 * b.amplitude"),
        ],
    }
}

fn x_grid(n: usize) -> Vec<f64> {
    (0..n).map(|i| 0.05 * i as f64 - 3.0).collect()
}

/// A parameter update with ties and a Jacobian reuse their buffers, also where a tie
/// divides by a free parameter and the point beside it is probed.
#[test]
fn tied_hot_path_allocation_free() {
    let graph = five_ties();
    let cg = CompiledGraph::compile(&graph).expect("compile");
    let values = graph
        .nodes
        .iter()
        .flat_map(|n| {
            n.parameters
                .iter()
                .map(|(p, s)| (format!("{}.{p}", n.id), s.value))
        })
        .collect();
    let n_free = cg.free_keys.len();
    let x = x_grid(120);
    let n = x.len();
    let mut problem = problem(
        &cg,
        &values,
        (
            vec![(f64::NEG_INFINITY, f64::INFINITY); n_free],
            vec![1.0; n_free],
        ),
        (x, vec![0.0; n], vec![1.0; n]),
        JacobianMode::Analytic,
    );
    let start = TrustRegionProblem::params(&problem);
    let mut moved = start.clone();
    let (mut r, mut jac) = (Mat::zeros(n, 1), Mat::zeros(n, n_free));
    let mut step = |i: usize| {
        for (m, s) in moved.iter_mut().zip(&start) {
            *m = s * (1.0 + 1e-3 * (i % 5) as f64);
        }
        problem.set_free_and_tied(&moved);
        problem.residuals_into(r.as_mut()).expect("residuals");
        problem.jacobian_into(jac.as_mut()).expect("jacobian");
    };
    step(0);
    step(1);
    assert_eq!(allocations(|| (0..100).for_each(&mut step)), 0);
}

/// One evaluation of the cost of the global search, with ties, scoped nodes and σ,
/// reuses its buffers.
#[test]
fn global_search_cost_allocation_free() {
    let mut graph = five_ties();
    for scoped in [false, true] {
        graph.nodes[2].dataset_index = scoped.then_some(1);
        let datasets: Vec<MeasurementSpec> = (0..2)
            .map(|k| MeasurementSpec {
                schema_version: None,
                x: vec![x_grid(60)],
                y: vec![0.3; 60],
                sigma: (k == 0).then(|| vec![0.5; 60]),
                label: None,
                mask: None,
                nonfinite: None,
                noise: None,
            })
            .collect();
        let cg = compile_scoped(&graph, &datasets).expect("compile");
        let mut objective = WeightedObjective::new(&cg, &graph, &datasets).expect("objective");
        let mut point = vec![0.7; cg.free_keys.len()];
        assert!(objective.cost(&point).is_finite());
        let count = allocations(|| {
            for i in 0..100 {
                point[0] = 0.7 + 1e-3 * f64::from(i);
                assert!(objective.cost(&point).is_finite());
                assert!(objective.profiled_cost(&point).is_finite());
            }
        });
        assert_eq!(count, 0, "scoped: {scoped}");
    }
}

/// The allocations of 20 cost calls of the global search, after one to warm the buffers up.
fn search_allocations(graph: &FitGraphSpec, datasets: &[MeasurementSpec]) -> usize {
    let cg = compile_scoped(graph, datasets).expect("compile");
    let mut objective = WeightedObjective::new(&cg, graph, datasets).expect("objective");
    let flat = flat_params(graph);
    let start: Vec<f64> = cg.free_keys.iter().map(|key| flat[key]).collect();
    let mut point = start.clone();
    assert!(objective.cost(&point).is_finite());
    allocations(|| {
        for i in 0..20 {
            for (p, s) in point.iter_mut().zip(&start) {
                *p = s * (1.0 + 1e-4 * f64::from(i));
            }
            assert!(objective.cost(&point).is_finite());
            assert!(objective.profiled_cost(&point).is_finite());
        }
    })
}

/// `n_dims` coordinates per point in `x`, point-major, as a dataset.
fn dataset(x: &[f64], n_dims: usize) -> MeasurementSpec {
    let axis = |d: usize| x.iter().skip(d).step_by(n_dims).copied().collect();
    MeasurementSpec {
        schema_version: None,
        x: (0..n_dims).map(axis).collect(),
        y: vec![0.3; x.len() / n_dims],
        sigma: None,
        label: None,
        mask: None,
        nonfinite: None,
        noise: None,
    }
}

/// Three species of `kinetic_species` with a step back, which goes through a general eigenvalue problem.
const LOOP: [(&str, f64); 12] = [
    ("amplitude_0", 1.0),
    ("amplitude_1", 0.4),
    ("amplitude_2", 0.7),
    ("k_0_1", 1.1),
    ("k_1_0", 0.2),
    ("k_1_2", 0.4),
    ("k_2", 0.05),
    ("population_0", 1.0),
    ("population_1", 0.1),
    ("population_2", 0.2),
    ("center", 0.3),
    ("sigma", 0.2),
];

/// The cost of the global search allocates nothing with any kernel, on the whole slice of points and
/// point by point, which a node that belongs to one of two datasets takes.
#[test]
fn global_search_cost_allocation_free_for_every_kernel() {
    let mut found = Vec::new();
    let mut cases: Vec<_> = kinds()
        .map(|kind| (kind, fixture(kind).params, fixture(kind).x))
        .collect();
    cases.push((&ModelTypeStr::KineticSpecies, LOOP.to_vec(), x_grid(120)));
    for (kind, params, x) in cases {
        let mut graph = single_node_graph(kind, &params);
        let n_dims = CompiledGraph::compile(&graph)
            .expect("compile")
            .n_dims()
            .expect("one node");
        let data = dataset(&x, n_dims);
        let whole = search_allocations(&graph, std::slice::from_ref(&data));
        graph.nodes[0].dataset_index = Some(1);
        let scoped = search_allocations(&graph, &[data.clone(), data]);
        if whole + scoped > 0 {
            found.push(format!("{}: {whole} and {scoped}", kind.as_str()));
        }
    }
    assert!(found.is_empty(), "allocations: {found:#?}");
}
