//! The values of `gaussian2d` on a 100 x 100 grid, bit for bit as recorded.
//!
//! The digest was recorded with an earlier version of the kernel, before a second
//! 2-D Gaussian was added beside it. It depends on the exponential function of the system, which picks
//! its code by processor, so it is compared on the recording processor only. Elsewhere the
//! recorded sum of the values has to agree to 1e-13.

#[path = "../../spectrafit-graph/tests/common/bits.rs"]
mod bits;
#[path = "../../spectrafit-levenberg-marquardt/tests/common/recorded.rs"]
mod recorded;

use std::process::Command;

use recorded::{comparison, host_fingerprint, Compared};
use spectrafit_models::model_from_str;

const DIGEST: &str = "88747888aa42afba";
const SUM: f64 = 5188.814085817332;
const HOST: &str = "x86_64 | AMD EPYC Processor (with IBPB) | avx2,fma";

/// `x` and `y` from -3 to 3 in 100 points each, `y` running fastest.
fn values() -> Vec<f64> {
    let kernel = model_from_str("gaussian2d").expect("registered");
    let params = [2.3, 0.4, -0.7, 0.9, 1.6];
    let at = |i: i32| -3.0 + 6.0 * f64::from(i) / 99.0;
    let grid = (0..100).flat_map(|i| (0..100).map(move |j| [at(i), at(j)]));
    grid.map(|x| kernel.eval(&x, &params)).collect()
}

#[test]
fn gaussian2d_repeats_the_recorded_bits() {
    let values = values();
    let sum: f64 = values.iter().sum();
    assert!((sum - SUM).abs() <= 1e-13 * SUM, "{sum:?}");
    if comparison("gaussian2d_repeats_the_recorded_bits", Some(HOST)) == Compared::Bits {
        assert_eq!(bits::digest(values), DIGEST);
    }
}

/// `cargo test` shows which of the two comparisons a passing test made. The test above runs again in
/// a process of its own, whose standard error holds the line without `--nocapture`.
#[test]
fn a_passing_test_says_which_comparison_it_made() {
    let test = "gaussian2d_repeats_the_recorded_bits";
    let run = Command::new(std::env::current_exe().expect("this program"))
        .args(["--exact", test])
        .output()
        .expect("the test runs");
    assert!(run.status.success(), "{run:?}");
    let linux = cfg!(all(target_os = "linux", target_arch = "x86_64"));
    let expected = match (linux, host_fingerprint() == HOST) {
        (true, true) => "compares the recorded bits (",
        (true, false) => "does NOT compare the recorded bits, another processor (",
        (false, _) => "does NOT compare the recorded bits, another platform (",
    };
    let shown = String::from_utf8_lossy(&run.stderr);
    let expected = format!("{test}: {expected}recorded on: {HOST}; here: ");
    assert!(shown.contains(&expected), "no {expected:?} in {shown:?}");
}

/// Off the recording processor the comparison is another one, and its line says so.
#[test]
fn another_processor_is_not_asked_for_equal_bits() {
    let elsewhere = Some("another processor");
    let compared = comparison("another_processor_is_not_asked_for_equal_bits", elsewhere);
    assert_ne!(compared, Compared::Bits);
    for (compared, says) in [
        (Compared::Bits, "t: compares the recorded bits ("),
        (Compared::OtherProcessor, "t: does NOT compare"),
        (Compared::OtherPlatform, "t: does NOT compare"),
    ] {
        let line = compared.line("t", elsewhere);
        assert!(line.starts_with(says), "{line}");
    }
}
