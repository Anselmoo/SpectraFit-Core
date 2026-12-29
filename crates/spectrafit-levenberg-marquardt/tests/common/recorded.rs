//! The one rule for "this is the platform the numbers were recorded on".
//!
//! A recorded bit pattern depends on the exponential function of the operating
//! system and on the processor instructions the matrix routines choose. Tests
//! of several crates include this file, so that they share the rule, and each
//! of them says on standard error which comparison it makes.

use std::collections::BTreeSet;
use std::io::Write;

/// Which comparison with recorded numbers a test can make on this machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Compared {
    /// The numbers have to repeat bit for bit.
    Bits,
    /// Linux on x86-64 as in the recording, but another processor.
    OtherProcessor,
    /// Another operating system or architecture.
    OtherPlatform,
}

impl Compared {
    /// The line that [`comparison`] writes for `test`.
    pub(crate) fn line(self, test: &str, recorded_cpu: Option<&str>) -> String {
        let compares = match self {
            Self::Bits => "compares the recorded bits",
            Self::OtherProcessor => "does NOT compare the recorded bits, another processor",
            Self::OtherPlatform => "does NOT compare the recorded bits, another platform",
        };
        let recorded_on = recorded_cpu.unwrap_or("any Linux on x86_64");
        let here = host_fingerprint();
        format!("{test}: {compares} (recorded on: {recorded_on}; here: {here})")
    }
}

/// The comparison `test` has to make with numbers recorded on Linux on x86-64.
///
/// Without `recorded_cpu` every Linux on x86-64 counts as the same platform,
/// whatever its processor: such a pin holds on all of them. With the
/// [`host_fingerprint`] of the recording the processor must be the same too.
///
/// The answer is also written to standard error, so that a pass without equal bits is not taken for
/// one with them. It goes there directly: `cargo test` keeps back what a passing test prints.
pub(crate) fn comparison(test: &str, recorded_cpu: Option<&str>) -> Compared {
    let compared = if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        Compared::OtherPlatform
    } else if recorded_cpu.is_none_or(|cpu| cpu == host_fingerprint()) {
        Compared::Bits
    } else {
        Compared::OtherProcessor
    };
    // A closed standard error is no reason for a test to fail.
    let _ = writeln!(std::io::stderr(), "{}", compared.line(test, recorded_cpu));
    compared
}

/// CPU model name plus the SIMD flags faer's runtime dispatch depends on.
pub(crate) fn host_fingerprint() -> String {
    let text = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let mut model = "unknown".to_string();
    let mut flags: BTreeSet<String> = BTreeSet::new();
    for line in text.lines() {
        let (key, value) = line.split_once(':').unwrap_or((line, ""));
        match key.trim() {
            "model name" if model == "unknown" => model = value.trim().to_string(),
            "flags" if flags.is_empty() => {
                flags = value.split_whitespace().map(str::to_string).collect();
            }
            _ => {}
        }
    }
    let present: Vec<&str> = ["avx2", "avx512f", "fma"]
        .into_iter()
        .filter(|f| flags.contains(*f))
        .collect();
    format!(
        "{} | {} | {}",
        std::env::consts::ARCH,
        model,
        present.join(",")
    )
}
