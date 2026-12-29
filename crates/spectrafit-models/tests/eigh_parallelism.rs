//! The eigen-decomposition depends neither on the global parallelism of faer nor on the size of the
//! thread pool it is called from.
//!
//! The setting belongs to the process, so this test has a binary of its own.

mod support;

use faer::{c64, set_global_parallelism, Mat, Par};
use spectrafit_models::eigh::{eigh, EighConfig};
use support::Normal;

/// The bits of the eigenvalues, of the eigenvectors and of a derivative.
fn bits(h: &Mat<c64>, dh: &Mat<c64>) -> Vec<u64> {
    let e = eigh(h.as_ref(), &EighConfig::default()).expect("a Hermitian matrix");
    let n = h.nrows();
    let entries = (0..n * n).map(|k| e.vectors()[(k % n, k / n)]);
    let entries = entries.flat_map(|z| [z.re, z.im]);
    let sums = e.cluster_sum_derivatives(dh.as_ref()).expect("same size");
    let numbers = e.values().iter().copied().chain(entries).chain(sums);
    numbers.map(f64::to_bits).collect()
}

#[test]
fn eigh_par_seq_invariant() {
    for n in [8, 50, 500] {
        let mut rng = Normal(n as u64);
        let (h, dh) = (rng.hermitian(n), rng.hermitian(n));
        set_global_parallelism(Par::Seq);
        let sequential = bits(&h, &dh);
        set_global_parallelism(Par::rayon(8));
        assert!(sequential == bits(&h, &dh), "n = {n}: the bits differ");
        for threads in [1, 8] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
            let inside = pool.build().expect("a pool").install(|| bits(&h, &dh));
            assert!(
                sequential == inside,
                "n = {n}, {threads} threads: the bits differ"
            );
        }
    }
}
