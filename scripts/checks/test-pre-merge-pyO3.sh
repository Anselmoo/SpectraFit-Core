#!/bin/bash
set -euo pipefail

################################################################################
# Fixture tests for pre-merge-pyO3.sh (allowlist = name -> exact return type)
#
# Each case builds a throwaway git repo holding a single Rust source file, runs the
# hook from there and checks its exit code. Cases:
#   pass : both allowlisted functions with their pinned types; plain String
#   fail : allowlisted name with another return type (both names, incl. the
#          1-D/2-D array swap); unlisted function returning an array; unlisted
#          function returning the pinned tuple type
#
# Usage: bash scripts/checks/test-pre-merge-pyO3.sh
# Exit:  0 all cases behave, 1 otherwise.
################################################################################

HOOK="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/pre-merge-pyO3.sh"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
FAILED=0
SRC_DIR="crates/x/src"
SRC_FILE="lib.$(printf rs)"

FIT_RET="PyResult<(String, Bound<'py, PyArray1<f64>>)>"
JAC_RET="PyResult<(String, Bound<'py, PyArray2<f64>>)>"

pyfn() {
  printf '#[pyfunction]\nfn %s<'"'"'py>(py: Python<'"'"'py>) -> %s {\n}\n' "$1" "$2"
}

run_case() {
  local label="$1" want="$2" source="$3" got=0
  rm -rf "${WORK:?}/repo"
  mkdir -p "$WORK/repo/$SRC_DIR"
  printf '%s\n' "$source" >"$WORK/repo/$SRC_DIR/$SRC_FILE"
  git -C "$WORK/repo" init -q
  (cd "$WORK/repo" && bash "$HOOK" >/dev/null 2>&1) || got=$?
  if [ "$got" -eq "$want" ]; then
    echo "ok   $label (exit $got)"
  else
    echo "FAIL $label: exit $got, wanted $want"
    FAILED=$((FAILED + 1))
  fi
}

run_case "both allowlisted, pinned types" 0 "$(pyfn fit_arrays_numpy "$FIT_RET"; pyfn kernel_jacobian "$JAC_RET")"
run_case "plain String" 0 "$(pyfn solve_json "String")"
run_case "fit_arrays_numpy with JSON String" 1 "$(pyfn fit_arrays_numpy "String")"
run_case "fit_arrays_numpy with 2-D array" 1 "$(pyfn fit_arrays_numpy "$JAC_RET")"
run_case "kernel_jacobian with 1-D array" 1 "$(pyfn kernel_jacobian "$FIT_RET")"
run_case "kernel_jacobian with JSON String" 1 "$(pyfn kernel_jacobian "PyResult<String>")"
run_case "unlisted name, array return" 1 "$(pyfn other_fn "PyResult<Bound<'py, PyArray1<f64>>>")"
run_case "unlisted name, pinned tuple type" 1 "$(pyfn third_fn "$JAC_RET")"

[ "$FAILED" -eq 0 ]
