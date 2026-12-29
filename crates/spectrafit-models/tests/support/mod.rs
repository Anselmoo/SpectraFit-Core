//! Seeded random matrices for the tests of the eigen-decomposition.

use faer::{c64, Mat};

/// A seeded generator of standard normal numbers: SplitMix64 and Box-Muller.
pub struct Normal(pub u64);

impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
    }

    pub fn next(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform()).cos()
    }

    /// A Hermitian matrix with normal entries.
    pub fn hermitian(&mut self, n: usize) -> Mat<c64> {
        let z = Mat::from_fn(n, n, |_, _| c64::new(self.next(), self.next()));
        Mat::from_fn(n, n, |i, j| (z[(i, j)] + z[(j, i)].conj()) * 0.5)
    }
}
