#!/usr/bin/env bash
# Checks spectrafit-ode, the feature `ode` and the model `kinetic_ode` behind it. The other Rust jobs leave
# the crate out, because no wheel has it and the crates it brings cost compile time.
#
# Where cargo-nextest and .gitlab/nextest.toml are there, the tests leave one JUnit report per crate:
# target/nextest/{ci-ode,ci-ode-models,ci-ode-solver}/junit.xml. Elsewhere, as on GitHub, cargo test runs
# the same tests without a report. nextest runs no doctests, so cargo test runs those in both cases.
set -euo pipefail

# Runs the tests that the arguments after the first select. The first is the nextest profile, which
# names the folder of the report.
run_tests() {
  local profile=$1
  shift
  if [ -f .gitlab/nextest.toml ] && cargo nextest --version >/dev/null 2>&1; then
    cargo nextest run --config-file .gitlab/nextest.toml --profile "$profile" --locked "$@"
  else
    cargo test --locked "$@"
  fi
}

# The bindings must not reach the solver without the feature. The second tree shows that
# the search finds it when it is there.
without_feature=$(cargo tree --locked -p spectrafit-core -e features)
if grep 'diffsol' <<<"$without_feature"; then
  echo "ERROR: spectrafit-core brings diffsol without the feature ode"
  exit 1
fi
with_feature=$(cargo tree --locked -p spectrafit-core -e features --features ode)
grep -q 'diffsol v' <<<"$with_feature" || {
  echo "ERROR: spectrafit-core does not bring diffsol with the feature ode"
  exit 1
}
# A second nalgebra would mean that diffsol and the workspace no longer agree on its version.
copies=$(cargo tree --locked -p spectrafit-ode --prefix none | grep -oE '^nalgebra v[0-9.]+' | sort -u | wc -l)
[ "$copies" -eq 1 ] || {
  echo "ERROR: $copies versions of nalgebra under spectrafit-ode"
  exit 1
}

cargo clippy --locked -p spectrafit-ode --all-targets -- -D warnings
run_tests ci-ode -p spectrafit-ode --tests
cargo test --locked -p spectrafit-ode --doc
# The model on the solver, alone and in fits.
cargo clippy --locked -p spectrafit-models --features ode --all-targets -- -D warnings
run_tests ci-ode-models -p spectrafit-models --features ode --test kinetic_ode
cargo clippy --locked -p spectrafit-solver --features ode --test kinetic_ode -- -D warnings
run_tests ci-ode-solver -p spectrafit-solver --features ode --test kinetic_ode
cargo clippy --locked -p spectrafit-core --features ode -- -D warnings
