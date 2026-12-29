"""``benchmark/block_arrow_speed.py`` on a problem too small to time.

The run shows that the script works and that every fit converges. It has no target: speed is measured
by hand on a quiet host.
"""

from __future__ import annotations

import importlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[3] / "benchmark/block_arrow_speed.py"


def test_a_small_run_records_both_times_and_no_target(tmp_path: Path) -> None:
    out = tmp_path / "record.json"
    size = ["--datasets", "3", "--points", "200", "--repeats", "1", "--threads", "2"]
    done = subprocess.run(
        [sys.executable, str(_SCRIPT), *size, "--json", str(out)],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["parameters"] == 3 * 5 + 10
    assert record["all_converged"] is True
    assert record["joint_seconds"] >= record["solve_seconds"] > 0.0
    assert record["independent_seconds"] > 0.0
    assert (record["target"], record["met"]) == (None, None)


@pytest.mark.parametrize(("cores", "target"), [(7, None), (8, 2.0)])
def test_the_target_is_that_of_a_machine_with_eight_cores(
    cores: int,
    target: float | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.syspath_prepend(str(_SCRIPT.parent))
    script = importlib.import_module("block_arrow_speed")
    host = script.machine().model_copy(
        update={"physical_cores": cores, "usable_logical_cpus": cores},
    )
    monkeypatch.setattr(script, "machine", lambda: host)
    # A problem of the stated size takes too long for a test.
    for name, value in (("DATASETS", 3), ("POINTS", 200), ("REPEATS", 1)):
        monkeypatch.setattr(script, f"_STATED_{name}", value)
    out = tmp_path / "record.json"
    size = ["--datasets", "3", "--points", "200", "--repeats", "1"]
    monkeypatch.setattr(sys, "argv", [str(_SCRIPT), *size, "--json", str(out)])
    # The script sets it for the whole process.
    monkeypatch.setenv("SPECTRAFIT_PROFILE", "1")
    assert script.main() == 0
    record = json.loads(out.read_text(encoding="utf-8"))
    assert record["target"] == target
    assert (record["met"] is None) == (target is None)
