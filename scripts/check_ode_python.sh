#!/usr/bin/env bash
# Runs the Python tests of the model `kinetic_ode` on bindings with the feature `ode`. The wheel does not
# have it, so the other Python jobs skip these tests. The build replaces the extension module in
# python/spectrafit_core; the environment is a temporary one. The tests leave the JUnit report
# target/pytest-ode/junit.xml, in the form xunit1, which keeps the file of each test.
set -euo pipefail

UV_PROJECT_ENVIRONMENT=$(mktemp -d)/venv
export UV_PROJECT_ENVIRONMENT PYTHONPATH=python
uv sync --frozen --no-install-project --extra benchmark
uv run --no-sync --with maturin maturin develop --release --features pyo3/extension-module,ode

# Without the feature the tests would be skipped and the job green.
uv run --no-sync python -c '
import json
from spectrafit_core import _core
if json.loads(_core.capabilities()).get("ode") is not True:
    raise SystemExit("ERROR: the bindings lack the feature ode")
'
uv run --no-sync pytest -q tests/unit/spectrafit_core/test_kinetic_ode.py \
  tests/unit/spectrafit_core/test_fit.py \
  tests/unit/spectrafit_core/test_jvp_contract.py tests/unit/spectrafit_core/test_check_jvp.py \
  tests/unit/spectrafit_core/test_kernel_jacobian.py tests/parity/test_validation_parity.py \
  --junitxml=target/pytest-ode/junit.xml -o junit_family=xunit1
