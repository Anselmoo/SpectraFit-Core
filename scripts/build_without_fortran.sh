#!/usr/bin/env bash
# Build the workspace on a machine that has neither gfortran nor CMake, the two tools a
# LAPACK built from source needs. The tools have to be absent, or the build proves nothing.
set -euo pipefail

for tool in gfortran cmake; do
  if command -v "$tool"; then
    echo "ERROR: '$tool' is installed, so this build cannot show that it is not needed"
    exit 1
  fi
done
cargo build --workspace --locked
