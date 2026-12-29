"""The binding gates pass on this checkout, and the batch fit is documented.

``scripts/audit_bindings.py`` requires a note for every ``#[pyfunction]`` and
solver variant; the two hooks check the return types of the bindings and the
wire field names shared by Rust and Python.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_every_binding_has_an_audit_note() -> None:
    script = ROOT / "scripts" / "audit_bindings.py"
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    notes = tomllib.loads((ROOT / "scripts" / "binding_audit_notes.toml").read_text("utf-8"))
    stub = (ROOT / "python" / "spectrafit_core" / "_core.pyi").read_text(encoding="utf-8")
    for name in ("capabilities", "warmup", "check_jvp", "fit_arrays_batch"):
        assert name in notes["pyfunctions"], name
        assert f"def {name}(" in stub, name


@pytest.mark.parametrize("hook", ["pre-merge-pyO3.sh", "pre-merge-schema-sync.sh"])
def test_the_binding_hook_passes(hook: str) -> None:
    path = ROOT / "scripts" / "checks" / hook
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash is not available")
    proc = subprocess.run(
        [bash, str(path)],
        cwd=ROOT,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_the_batch_fit_page_is_in_the_navigation() -> None:
    assert (ROOT / "docs" / "reference" / "batch-fit.md").is_file()
    config = tomllib.loads((ROOT / "zensical.toml").read_text(encoding="utf-8"))
    assert "reference/batch-fit.md" in str(config["nav"])
