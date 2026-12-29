#!/usr/bin/env bash
set -euo pipefail
# install_cargo_mutants.sh — build a pinned, sha256-verified cargo-mutants.
#
# Used by the GitLab job `mutants:plan` (.gitlab/35-mutants.yml), which hands the
# binary to the jobs that test a crate. Built from source, unlike cargo-nextest:
# the only published Linux binary of this release needs glibc 2.39, and the CI image
# has 2.36. `--locked` takes the dependencies of the lock file in the crate archive,
# whose checksums cargo verifies.
#
# Pin source: cargo-mutants 27.1.0 on crates.io. The sha256 below equals the `cksum`
# of the registry index (https://index.crates.io/ca/rg/cargo-mutants) and the sum of
# the downloaded archive. Bump MUTANTS_VERSION and MUTANTS_SHA256 together; a version
# bump alone fails closed at sha256sum. scripts/mutants_summary.py reads the
# outcomes.json of this version and refuses an outcome it does not know.
#
# Inputs (environment, all optional):
#   MUTANTS_ROOT  installation root, the binary goes to its bin/ (default /usr/local)
# Output: $MUTANTS_ROOT/bin/cargo-mutants, then its version.
# Exit codes: 0 installed; non-zero on download failure, checksum mismatch, a failed
# build or a binary that does not run.

MUTANTS_VERSION="27.1.0"
MUTANTS_SHA256="07072e7bcdeb425d5e5fdbfd9f15a2c749e23cb2edf5ef40aee5876760ae1cf9"
MUTANTS_ROOT="${MUTANTS_ROOT:-/usr/local}"

# Global, not local: the EXIT trap runs after main returns, when a local
# would be out of scope and `set -u` would abort the job.
WORK_DIR=""

main() {
  local url
  WORK_DIR="$(mktemp -d)"
  trap 'rm -rf "$WORK_DIR"' EXIT
  url="https://static.crates.io/crates/cargo-mutants/cargo-mutants-${MUTANTS_VERSION}.crate"
  curl -LsSf --retry 3 --retry-delay 5 -o "$WORK_DIR/cargo-mutants.crate" "$url"
  echo "${MUTANTS_SHA256}  $WORK_DIR/cargo-mutants.crate" | sha256sum -c -
  tar -xzf "$WORK_DIR/cargo-mutants.crate" -C "$WORK_DIR"
  CARGO_TARGET_DIR="$WORK_DIR/target" cargo install --locked --no-track --force \
    --root "$MUTANTS_ROOT" --path "$WORK_DIR/cargo-mutants-${MUTANTS_VERSION}"
  "$MUTANTS_ROOT/bin/cargo-mutants" mutants --version
}

main "$@"
