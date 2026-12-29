//! Random-number generators of the stochastic solvers, with a draw counter.
//!
//! One algorithm exists today, [`RngAlgorithm::Lcg64MmixV1`]: the 64-bit
//! linear congruential generator `s ← a·s + c (mod 2⁶⁴)` with Knuth's MMIX
//! constants `a = 6364136223846793005`, `c = 1442695040888963407`
//! (D. E. Knuth, *The Art of Computer Programming*, vol. 2, 3rd ed., §3.3.4),
//! mapped to `[0, 1)` from the upper 53 bits of the state.
//! The first value is drawn after one step from the seed. This is the
//! generator the global solver has always used, moved here unchanged so its
//! draws can be counted and recorded on the result.
//!
//! [`make_rng`] matches [`RngAlgorithm`] without a wildcard arm, so a new
//! algorithm cannot be added without its constructor.
//!
//! A stochastic fit whose options carry no seed starts from
//! [`entropy_seed`], a seed drawn from operating-system entropy; the result
//! records it, so the fit replays with that seed.

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

use spectrafit_types::RngAlgorithm;

/// Multiplier of the MMIX linear congruential generator.
const MMIX_MULTIPLIER: u64 = 6_364_136_223_846_793_005;
/// Increment of the MMIX linear congruential generator.
const MMIX_INCREMENT: u64 = 1_442_695_040_888_963_407;

/// The MMIX 64-bit LCG state.
#[derive(Debug, Clone)]
pub(crate) struct Lcg64MmixV1 {
    state: u64,
}

impl Lcg64MmixV1 {
    /// A generator whose first draw is one step after `seed`.
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advance and return a pseudo-random f64 in `[0, 1)` from the upper 53
    /// bits of the new state.
    fn next_f64(&mut self) -> f64 {
        self.state = self
            .state
            .wrapping_mul(MMIX_MULTIPLIER)
            .wrapping_add(MMIX_INCREMENT);
        (self.state >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// A seeded generator of one [`RngAlgorithm`] that counts its draws.
#[derive(Debug, Clone)]
pub(crate) struct Rng {
    engine: Engine,
    draws: u64,
    /// The number of draws, for a test to read while the generator is in use.
    #[cfg(test)]
    pub(crate) watch: std::sync::Arc<AtomicU64>,
}

/// The generator behind an [`Rng`], one variant per [`RngAlgorithm`].
#[derive(Debug, Clone)]
enum Engine {
    Lcg64MmixV1(Lcg64MmixV1),
}

impl Rng {
    /// Next value in `[0, 1)`; counts one draw.
    pub(crate) fn next_f64(&mut self) -> f64 {
        self.draws += 1;
        #[cfg(test)]
        self.watch.store(self.draws, Ordering::SeqCst);
        match &mut self.engine {
            Engine::Lcg64MmixV1(g) => g.next_f64(),
        }
    }

    /// Number of values drawn so far.
    pub(crate) fn draws(&self) -> u64 {
        self.draws
    }
}

/// A fresh generator of `algorithm` seeded with `seed`, with no draws yet.
pub(crate) fn make_rng(algorithm: RngAlgorithm, seed: u64) -> Rng {
    let engine = match algorithm {
        RngAlgorithm::Lcg64MmixV1 => Engine::Lcg64MmixV1(Lcg64MmixV1::new(seed)),
    };
    Rng {
        engine,
        draws: 0,
        #[cfg(test)]
        watch: std::sync::Arc::default(),
    }
}

/// Number of [`entropy_seed`] calls in this process so far.
static ENTROPY_CALLS: AtomicU64 = AtomicU64::new(0);

/// A seed drawn from operating-system entropy, for a stochastic fit whose
/// options carry no seed.
///
/// Standard library only, no extra dependency: every [`RandomState`] carries
/// SipHash keys that the standard library takes from the operating system's
/// random source (once per thread, then a fresh key per `RandomState`), so
/// hashing through a new `RandomState` gives an unpredictable 64-bit value.
/// The input is a process-wide call counter, so two calls in one process hash
/// distinct inputs even where the platform's keys repeated. A forked child has
/// a copy of both, so the id of the process goes in as well. The value is not
/// meant to be secret, only to differ from run to run; the result records it,
/// which is what makes the fit replayable.
pub(crate) fn entropy_seed() -> u64 {
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u64(ENTROPY_CALLS.fetch_add(1, Ordering::Relaxed));
    hasher.write_u32(std::process::id());
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first 1000 draws of seed 42, against values recorded from an
    /// independent re-implementation of the generator: draws 1-3 and 1000,
    /// the XOR fold and the wrapping sum of the 1000 bit patterns.
    #[test]
    fn rng_golden_first_1000() {
        let mut rng = make_rng(RngAlgorithm::Lcg64MmixV1, 42);
        let draws: Vec<f64> = (0..1000).map(|_| rng.next_f64()).collect();
        assert_eq!(draws[0].to_bits(), 0x3fe2_2ef1_5db0_fdcb);
        assert_eq!(draws[1].to_bits(), 0x3fcc_dbfc_52e3_2678);
        assert_eq!(draws[2].to_bits(), 0x3fda_6bf1_697a_22ce);
        assert_eq!(draws[999], 0.204_938_434_525_071_43);
        let xor = draws.iter().fold(0u64, |acc, v| acc ^ v.to_bits());
        let sum = draws
            .iter()
            .fold(0u64, |acc, v| acc.wrapping_add(v.to_bits()));
        assert_eq!(xor, 0x00ae_97f5_35ed_ec78);
        assert_eq!(sum, 0x64ce_79d8_0124_bf36);
        assert_eq!(rng.draws(), 1000);
    }

    #[test]
    fn draws_are_in_the_unit_interval_and_counted() {
        let mut rng = make_rng(RngAlgorithm::Lcg64MmixV1, 7);
        for i in 1..=500u64 {
            let v = rng.next_f64();
            assert!((0.0..1.0).contains(&v), "draw {i} = {v}");
            assert_eq!(rng.draws(), i);
        }
    }

    /// Entropy seeds differ from call to call and are not the old fixed
    /// default: 64 draws, all distinct, none equal to 42.
    #[test]
    fn entropy_seeds_differ_and_are_not_the_old_default() {
        let seeds: std::collections::BTreeSet<u64> = (0..64).map(|_| entropy_seed()).collect();
        assert_eq!(seeds.len(), 64);
        assert!(!seeds.contains(&42));
    }

    #[test]
    fn different_seeds_give_different_streams() {
        let mut a = make_rng(RngAlgorithm::Lcg64MmixV1, 42);
        let mut b = make_rng(RngAlgorithm::Lcg64MmixV1, 43);
        assert_ne!(a.next_f64().to_bits(), b.next_f64().to_bits());
    }
}
