#!/usr/bin/env bash
set -euo pipefail
# install_cargo_nextest.sh — install a pinned, sha256-verified cargo-nextest.
#
# Used by the GitLab jobs `test:rust` and `test:rust:ode` (.gitlab/30-test.yml) until the CI image
# (.gitlab/docker/Dockerfile.ci) bakes nextest in. Same pattern as lint:ci's
# pinned shellcheck: download one release tarball to a file, verify it against
# a pinned sha256, extract the single binary, install it, print its version.
#
# Pin source: GitHub release `cargo-nextest-0.9.152` of nextest-rs/nextest,
# asset cargo-nextest-0.9.152-x86_64-unknown-linux-gnu.tar.gz. The sha256
# below equals both the release API's per-asset `digest` field
# (GET https://api.github.com/repos/nextest-rs/nextest/releases/tags/cargo-nextest-0.9.152)
# and the published `.sha256` sidecar asset. Bump NEXTEST_VERSION and
# NEXTEST_SHA256 together; a version bump alone fails closed at sha256sum.
# The gnu build needs glibc >= 2.27 (nextest docs); the bookworm image has 2.36.
#
# Inputs (environment, all optional):
#   NEXTEST_INSTALL_DIR  target directory for the binary (default /usr/local/bin)
# Output: $NEXTEST_INSTALL_DIR/cargo-nextest, then `cargo nextest --version`.
# Exit codes: 0 installed; non-zero on download failure, checksum mismatch,
# missing binary in the archive or a binary that does not run.

NEXTEST_VERSION="0.9.152"
NEXTEST_SHA256="d039b43c3e0958441b6ad0a39c8884d018b3d2e8fb9928f209074b1100b5e17a"
NEXTEST_INSTALL_DIR="${NEXTEST_INSTALL_DIR:-/usr/local/bin}"

# Global, not local: the EXIT trap runs after main returns, when a local
# would be out of scope and `set -u` would abort the job.
WORK_DIR=""

main() {
  local work url
  work="$(mktemp -d)"
  WORK_DIR="$work"
  trap 'rm -rf "$WORK_DIR"' EXIT
  url="https://github.com/nextest-rs/nextest/releases/download/cargo-nextest-${NEXTEST_VERSION}/cargo-nextest-${NEXTEST_VERSION}-x86_64-unknown-linux-gnu.tar.gz"
  curl -LsSf --retry 3 --retry-delay 5 -o "$work/cargo-nextest.tar.gz" "$url"
  echo "${NEXTEST_SHA256}  $work/cargo-nextest.tar.gz" | sha256sum -c -
  tar -xzf "$work/cargo-nextest.tar.gz" -C "$work" cargo-nextest
  install -m 0755 "$work/cargo-nextest" "$NEXTEST_INSTALL_DIR/cargo-nextest"
  cargo nextest --version
}

main "$@"
