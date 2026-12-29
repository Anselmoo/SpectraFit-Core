//! A chunked fit never holds the Jacobian of all points, nor any other matrix that grows with points times
//! parameters. One test, since the allocator records for the whole process.

#[path = "common/large_allocations.rs"]
mod large_allocations;
#[path = "common/requests.rs"]
mod requests;

use large_allocations::{allocations_over, grown_over};
use requests::{dataset, free, gaussian, graph, grid, node, options, peak, Normal};
use spectrafit_solver::fit;
use spectrafit_types::ModelTypeStr;

const POINTS: usize = 1_000_000;
/// Ten chunks; their whole Jacobian is smaller than the limit.
const FEW_POINTS: usize = 40_960;
const PARAMETERS: usize = 20;
const CHUNK: usize = 4096;

#[test]
fn a_chunked_fit_makes_no_large_allocation() {
    let truth = |k: usize| {
        [
            2.0 + 0.5 * k as f64,
            1.0 + 1.5 * k as f64,
            0.2 + 0.02 * k as f64,
        ]
    };
    let mut nodes: Vec<_> = (0..6)
        .map(|k| {
            let [a, c, s] = truth(k);
            gaussian(&format!("g{k}"), None, [1.05 * a, c + 0.02, 1.05 * s])
        })
        .collect();
    let line = [("slope", free(0.0)), ("intercept", free(0.0))];
    nodes.push(node("line", ModelTypeStr::Linear, None, &line));
    let graph = graph(nodes);

    let mut noise = Normal(11);
    let x = grid(POINTS, 0.0, 10.0);
    let curve = |&x: &f64| 0.3 + 0.1 * x + (0..6).map(|k| peak(x, truth(k))).sum::<f64>();
    let y: Vec<f64> = x.iter().map(|x| curve(x) + 0.05 * noise.draw()).collect();
    let run = |mode: &str, every: usize| {
        let thin = |v: &[f64]| v.iter().step_by(every).copied().collect::<Vec<_>>();
        let (data, options) = (vec![dataset(thin(&x), thin(&y), None)], options("lm", mode));
        let graph = &graph;
        move || fit(graph, data, &options).expect("a fit")
    };

    let word = size_of::<f64>();
    let whole = POINTS * PARAMETERS * word;
    let threads = rayon::current_num_threads();
    let limit = (POINTS * word).max(2 * CHUNK * PARAMETERS * word)
        + PARAMETERS * PARAMETERS * word * threads;
    assert!(limit < whole);
    let every = POINTS.div_ceil(FEW_POINTS);
    assert!(POINTS.div_ceil(every) * PARAMETERS * word <= limit);
    let (grown, result) = grown_over(limit, run("chunked", every), run("chunked", 1));
    assert_eq!(result.covariance_param_order.len(), PARAMETERS);
    assert!(result.success, "{}", result.message);
    assert!(grown.is_empty(), "{grown:?} bytes at once, over {limit}");

    let (dense, _) = allocations_over(limit, run("dense", 1));
    assert!(
        dense.iter().any(|&size| size >= whole),
        "{dense:?} bytes: the allocator does not see the dense Jacobian"
    );
}
