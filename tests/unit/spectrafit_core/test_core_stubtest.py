"""mypy's ``stubtest`` compares ``_core.pyi`` with the compiled extension.

It runs here as ``poe stubtest`` does, with an empty allowlist. A copy of the package with one
planted error in the stub has to fail, so that a run that compares nothing is seen.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tomllib
from collections.abc import Callable
from pathlib import Path

import pytest
import spectrafit_core

pytest.importorskip("mypy.stubtest", reason="mypy is installed with the dev group")

_ROOT = Path(__file__).resolve().parents[3]
_PACKAGE = Path(spectrafit_core.__file__).parent
_ALLOWLIST = _ROOT / "scripts" / "stubtest_allowlist.txt"
_FIRST = "def fit(graph_json: str, data_json: str, options_json: str) -> str:"


def _stubtest(package: Path, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run ``stubtest`` on the copy of ``spectrafit_core`` in ``package``."""
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "mypy.stubtest",
            "spectrafit_core._core",
            "--allowlist",
            str(_ALLOWLIST),
        ],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(package), "MYPYPATH": str(package)},
        capture_output=True,
        text=True,
        check=False,
    )


def test_the_allowlist_is_empty() -> None:
    assert _ALLOWLIST.read_bytes() == b""


def test_the_poe_task_uses_the_same_allowlist_and_lint_ci_calls_it() -> None:
    tasks = tomllib.loads((_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["poe"]
    command = tasks["tasks"]["stubtest"]["cmd"]
    assert "mypy.stubtest spectrafit_core._core" in command
    assert command.endswith(f"--allowlist {_ALLOWLIST.relative_to(_ROOT).as_posix()}")
    assert "poe stubtest" in tasks["tasks"]["lint_ci"]["shell"]


@pytest.mark.parametrize(
    ("plant", "said"),
    [
        (lambda stub: stub, None),
        (lambda stub: stub.replace(_FIRST, _FIRST.replace("data_json", "data")), "data_json"),
        (lambda stub: stub.replace('    "eigh",\n', ""), "__all__"),
        (lambda stub: stub.replace("__all__ = [", "_names = ["), "__all__"),
    ],
    ids=["the stub", "renamed argument", "name missing in __all__", "no __all__"],
)
def test_stubtest(tmp_path: Path, plant: Callable[[str], str], said: str | None) -> None:
    """The stub passes; each planted error does not, and is named."""
    shutil.copytree(
        _PACKAGE,
        tmp_path / "spectrafit_core",
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    stub = tmp_path / "spectrafit_core" / "_core.pyi"
    before = stub.read_text(encoding="utf-8")
    planted = plant(before)
    assert (planted != before) == (said is not None)
    stub.write_text(planted, encoding="utf-8")
    done = _stubtest(tmp_path, tmp_path)
    output = done.stdout + done.stderr
    if said is None:
        assert done.returncode == 0, output
        assert "no issues found in 1 module" in output
    else:
        assert done.returncode != 0
        assert said in output
        assert str(tmp_path) in output, "the copy was not the one compared"
