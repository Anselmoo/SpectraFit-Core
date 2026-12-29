"""The comparison of ``scripts/measure_quick_wall_time.py``, without running a benchmark."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "measure_quick_wall_time.py"
_SPEC = importlib.util.spec_from_file_location("measure_quick_wall_time", _SCRIPT)
assert _SPEC is not None
assert _SPEC.loader is not None
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)


def _time(seconds: list[float], machine: str = "a", arguments: tuple[str, ...] = ()) -> object:
    return script.WallTime(machine=machine, arguments=list(arguments), seconds=seconds)


@pytest.mark.parametrize(
    ("now", "code"),
    [
        (_time([10.4, 99.0, 10.0]), 0),
        (_time([10.6, 10.6, 1.0]), 1),
        (_time([1.0], machine="b"), 2),
        (_time([1.0], arguments=("--backends", "lmfit")), 2),
    ],
    ids=["within", "slower", "another machine", "other arguments"],
)
def test_the_median_is_compared_on_the_same_machine_only(now: object, code: int) -> None:
    """The limit is 1.05 of the recorded median of 10 s."""
    assert script.verdict(now, _time([9.0, 10.0, 30.0]), script.LIMIT)[0] == code


def test_without_a_record_nothing_is_measured(tmp_path: Path) -> None:
    """The missing record is reported before any time is spent."""
    assert script.main(["--baseline", str(tmp_path / "none.json")]) == 2
