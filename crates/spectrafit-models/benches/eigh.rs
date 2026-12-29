//! Time of the Hermitian eigen-decomposition and of one derivative of its level sums:
//! `cargo bench -p spectrafit-models --bench eigh`.

#[path = "../tests/support/mod.rs"]
mod random;
mod support;

use random::Normal;
use spectrafit_models::eigh::{eigh, EighConfig};
use std::hint::black_box;

fn main() {
    let config = EighConfig::default();
    let sizes = [8, 50, 500].map(|n| {
        let mut rng = Normal(n as u64);
        let (h, dh) = (rng.hermitian(n), rng.hermitian(n));
        let decompose = || eigh(black_box(&h).as_ref(), &config).expect("a Hermitian matrix");
        let levels = decompose();
        serde_json::json!({
            "n": n,
            "eigh_seconds": support::median_seconds(|| {
                black_box(decompose());
            }),
            "derivative_seconds": support::median_seconds(|| {
                black_box(levels.cluster_sum_derivatives(black_box(&dh).as_ref()).ok());
            }),
        })
    });
    support::write(
        "eigh",
        &serde_json::json!({ "median_of": support::repeats(), "sizes": sizes }),
    );
}
