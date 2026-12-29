#!/usr/bin/env bash
# Fail when the dependency tree of the workspace holds a BLAS or LAPACK crate, on Linux
# or on macOS. The lock file alone does not show which features a target switches on.
# Reads metadata only; nothing is compiled.
set -euo pipefail

for target in x86_64-unknown-linux-gnu aarch64-apple-darwin; do
  tree=$(cargo tree --workspace --locked -e normal,build --target "$target")
  # faer is always there, so a tree without it was not read.
  grep -q '\bfaer v' <<<"$tree" || {
    echo "ERROR: no dependency tree for $target"
    exit 1
  }
  if grep -E 'lapack|blas|netlib|accelerate-src' <<<"$tree"; then
    echo "ERROR: the crates above bring a BLAS or LAPACK backend into the build for $target"
    exit 1
  fi
  echo "no BLAS or LAPACK crate for $target"
done
