//! What has to fail to compile: a model type without a kernel, a kernel without a derivative, and
//! the use of the test kits without the feature `testing`.
//!
//! The cases are the programs in `tests/ui`. As the `trybuild` crate does, this test
//! puts them into a small package of their own that depends on this crate, builds it with
//! the cargo that runs the test, and looks at the errors of each program. A package of its own
//! also gets no feature that other tests of the workspace switch on.
//!
//! A line `// @kernel` in a case stands for the function `kernel` of `src/lib.rs`, copied when the
//! test runs, and `// @kernel without <variant>` for the copy without the arm of this
//! variant. An arm `_ =>` in the original lets the shortened copy compile and
//! fails the test.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

/// A case: the file name and the error, as its code and a part of its text; `None` for one that
/// compiles.
type Case = (&'static str, Option<(&'static str, &'static str)>);

/// The kernels.
const KERNELS: [Case; 5] = [
    ("whole_kernel", None),
    ("missing_arm", Some(("E0004", "ModelTypeStr::Lorentzian"))),
    ("complete_kernel", None),
    ("no_jacobian_into", Some(("E0046", "`jacobian_into`"))),
    ("no_derivative_rule", Some(("E0046", "`derivative_rule`"))),
];

/// The test kits of the two crates without their feature `testing`.
const WITHOUT_TESTING: [Case; 2] = [
    (
        "model_test_kit",
        Some(("E0432", "spectrafit_models::testing")),
    ),
    (
        "graph_test_kit",
        Some(("E0432", "spectrafit_graph::testing")),
    ),
];

/// The same programs with the feature.
const WITH_TESTING: [Case; 2] = [("model_test_kit", None), ("graph_test_kit", None)];

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The source of the function `kernel`, with paths that hold outside of the crate.
fn kernel_source(root: &Path) -> String {
    let lib = read(&root.join("src/lib.rs"));
    let start = lib.find("pub fn kernel(").expect("the function");
    let len = lib[start..].find("\n}\n").expect("its end") + 3;
    lib[start..start + len].replace("crate::", "spectrafit_models::")
}

/// `case` with the function in place of its marker.
fn expand(case: &str, kernel: &str) -> String {
    let mut out = String::new();
    for line in case.lines() {
        let Some(rest) = line.strip_prefix("// @kernel") else {
            writeln!(out, "{line}").expect("a string takes it");
            continue;
        };
        let arm = rest
            .strip_prefix(" without ")
            .map(|variant| format!("ModelTypeStr::{variant} =>"));
        let kept: Vec<&str> = kernel
            .lines()
            .filter(|l| !arm.as_ref().is_some_and(|arm| l.contains(arm)))
            .collect();
        let removed = kernel.lines().count() - kept.len();
        assert_eq!(removed, usize::from(arm.is_some()), "one line is one arm");
        out.push_str(&kept.join("\n"));
        out.push('\n');
    }
    out
}

/// The manifest of the package `ui`, which depends on `crates` (without `spectrafit-`) with
/// `features`.
fn manifest(root: &Path, crates: &[&str], features: &[&str]) -> String {
    let mut out = String::from(
        "[package]\nname = \"ui\"\nversion = \"0.0.0\"\nedition = \"2021\"\n\n[workspace]\n\n\
         [dependencies]\n",
    );
    for name in crates {
        let name = format!("spectrafit-{name}");
        let path = root.with_file_name(&name);
        // The crate of the types has no such feature.
        let features = if name == "spectrafit-types" {
            &[]
        } else {
            features
        };
        writeln!(
            out,
            "{name} = {{ path = {path:?}, features = {features:?} }}"
        )
        .expect("a string takes it");
    }
    out
}

/// Builds the programs `cases` in the package `folder` and compares the errors of each. All packages
/// share one target folder, so that what they depend on is checked once.
fn check(folder: &str, crates: &[&str], features: &[&str], cases: &[Case]) {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let package = Path::new(env!("CARGO_TARGET_TMPDIR")).join(folder);
    let bins = package.join("src/bin");
    std::fs::create_dir_all(&bins).expect("a folder for the cases");
    let kernel = kernel_source(&root);
    for (name, _) in cases {
        let case = read(&root.join("tests/ui").join(name).with_extension("rs"));
        let file = bins.join(name).with_extension("rs");
        std::fs::write(file, expand(&case, &kernel)).expect("write a case");
    }
    let manifest = manifest(&root, crates, features);
    std::fs::write(package.join("Cargo.toml"), manifest).expect("write the manifest");
    // The versions of the workspace, which are on this machine already.
    let lock = root.join("../../Cargo.lock");
    std::fs::copy(lock, package.join("Cargo.lock")).expect("copy the lock file");

    let output = Command::new(env!("CARGO"))
        .args(["check", "--bins", "--keep-going", "--offline"])
        .args(["--message-format", "short", "--color", "never"])
        .env("CARGO_TARGET_DIR", package.with_file_name("ui_target"))
        .current_dir(&package)
        .output()
        .expect("run cargo");
    let log = String::from_utf8_lossy(&output.stderr);

    for (name, expected) in cases {
        let errors: Vec<&str> = log
            .lines()
            .filter(|l| l.contains(&format!("{name}.rs:")) && l.contains(": error"))
            .collect();
        match expected {
            None => assert!(errors.is_empty(), "{name} should compile:\n{log}"),
            Some((code, text)) => assert!(
                errors.len() == 1 && errors[0].contains(code) && errors[0].contains(text),
                "{name} should fail with {code} about {text}:\n{log}"
            ),
        }
    }
    // Cargo reports each failed program, so the good ones were not merely skipped.
    let failed = cases.iter().filter(|(_, error)| error.is_some()).count();
    let reported = log.matches("error: could not compile `ui` (bin ").count();
    assert_eq!(reported, failed, "{log}");
    assert_eq!(output.status.success(), failed == 0, "{log}");
}

#[test]
fn incomplete_kernels_do_not_compile() {
    check("ui", &["models", "types"], &[], &KERNELS);
}

/// `check_jvp` and `check_graph_jvp` are for tests: a crate gets them only when it asks for them.
#[test]
fn the_test_kits_need_the_feature_testing() {
    let crates = ["models", "graph"];
    check("ui_without_testing", &crates, &[], &WITHOUT_TESTING);
    check("ui_with_testing", &crates, &["testing"], &WITH_TESTING);
}
