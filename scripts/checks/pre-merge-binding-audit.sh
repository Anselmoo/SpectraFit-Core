#!/bin/bash

################################################################################
# Rust Binding Audit Validator
#
# Purpose: Ensure every PyO3 entrypoint registered in
#          crates/spectrafit-core/src/lib.rs and every Solver:: variant
#          declared in crates/spectrafit-solver/src/dispatch.rs has a
#          one-line description in scripts/binding_audit_notes.toml, and
#          that the notes file has no stale entries left behind by a removed
#          binding. Delegates to scripts/audit_bindings.py — this wrapper
#          exists only to match the other scripts/checks/pre-merge-*.sh.
#
# Fix: uv run poe audit_bindings_regen (also refreshes the optional
#      docs/reference/rust/binding-audit.md human-readable rendering).
#
# Exit codes:
#   0 = binding_audit_notes.toml matches the grepped source surface
#   1 = drift detected (missing or stale entry)
#
# The enforced gate is CI: .gitlab/30-test.yml and .github/workflows/ci.yml run
# `python3 scripts/audit_bindings.py` directly. This hook is a fast local
# convenience where the git hooks of pre-commit are installed.
#
################################################################################

REPO_ROOT=$(git rev-parse --show-toplevel)
python3 "$REPO_ROOT/scripts/audit_bindings.py"
