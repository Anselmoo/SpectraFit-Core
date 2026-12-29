//! A joint fit of 200 datasets in blocks holds nothing of the size of the Jacobian. One test, since the allocator
//! records for the whole process.

#[path = "common/large_allocations.rs"]
mod large_allocations;
#[path = "common/requests.rs"]
mod requests;

use large_allocations::grown_over;
use requests::{global_fit, options};
use spectrafit_solver::fit;

#[test]
fn block_arrow_no_nxp_allocation() {
    let (datasets, points) = (200, 1000);
    let p = datasets * 5 + 10;
    let whole = datasets * points * p * size_of::<f64>();
    let run = |datasets| {
        let ((graph, data), options) = (global_fit(datasets, points), options("lm", "block_arrow"));
        move || fit(&graph, data, &options).expect("a fit")
    };
    let few = 20;
    assert!(few * points * (few * 5 + 10) * size_of::<f64>() < whole / 10);
    let (grown, result) = grown_over(whole / 10, run(few), run(datasets));
    assert_eq!(result.covariance_param_order.len(), p);
    assert!(result.success, "{}", result.message);
    assert!(
        grown.is_empty(),
        "{grown:?} bytes at once, the Jacobian has {whole}"
    );
}
