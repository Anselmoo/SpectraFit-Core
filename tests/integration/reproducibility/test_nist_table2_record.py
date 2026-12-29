r"""No parameter of the NIST table loses more than one digit against the recorded table.

The recorded tables hold, for every parameter of the 22 datasets and for its standard error, the
log-relative error $\mathrm{LRE} = -\log_{10}(|\hat{b} - b| / |b|)$ against the certified value, from
the second start of NIST. The fits run again here through the functions that wrote the tables. A
value may be better than recorded by any amount, and lower by at most one digit.

The last digits depend on the platform, so each one is compared with its own file. The files
are only read.
"""

from __future__ import annotations

import importlib
import json
import platform
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType

import pytest

FIGURES = Path(__file__).resolve().parents[3] / "reproducibility" / "figures"
RECORDS = {
    "linux-x86_64": FIGURES / "nist_table2.json",
    "macos-arm64": FIGURES / "comparison" / "macos-arm64" / "nist_table2.json",
}
PLATFORM = f"{sys.platform}-{platform.machine()}".replace("darwin", "macos")
KINDS = ("per_param", "sigma_per_param")
MAX_LOSS = 1.0

pytestmark = pytest.mark.skipif(
    not FIGURES.is_dir(),
    reason="reproducibility/ is not part of this checkout",
)

type Digits = dict[tuple[str, str, str], float | None]


def _recorded(path: Path) -> Digits:
    """Digits by dataset, kind of number and parameter; None where the table has no number."""
    datasets = json.loads(path.read_text(encoding="utf-8"))["datasets"]
    return {
        (dataset["name"], kind, name): digits
        for dataset in datasets
        for kind in KINDS
        for name, digits in dataset[kind].items()
    }


def _lost[Key](
    recorded: Mapping[Key, float | None],
    reached: Mapping[Key, float | None],
) -> dict[Key, tuple[float, float | None]]:
    """The entries that are missing or more than one digit lower than recorded."""
    return {
        key: (digits, reached.get(key))
        for key, digits in recorded.items()
        if digits is not None
        and ((now := reached.get(key)) is None or not now >= digits - MAX_LOSS)
    }


@pytest.fixture(scope="module")
def table() -> ModuleType:
    """The script that wrote the tables; it imports lmfit and SciPy at its start."""
    for dependency in ("lmfit", "scipy"):
        pytest.importorskip(dependency, reason=f"nist_table2.py needs {dependency}")
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(FIGURES))
        return importlib.import_module("nist_table2")


def _reached(table: ModuleType) -> Digits:
    """The digits of the engine under test, by the measure of the tables."""
    digits: Digits = {}
    for recipe in table._RECIPES:
        values, stderrs = table.fit_spectrafit(recipe, table.start_values(recipe, "START2"))
        _, of_stderrs, _ = table.sigma_lre(stderrs, recipe)
        for name, (certified, _) in recipe.certified.items():
            digits[recipe.name, "per_param", name] = table.lre(values[name], certified)
            digits[recipe.name, "sigma_per_param", name] = of_stderrs[name]
    return digits


def test_no_parameter_loses_more_than_one_digit(table: ModuleType) -> None:
    path = RECORDS.get(PLATFORM)
    if path is None:
        pytest.skip(f"no recorded table for {PLATFORM}")
    recorded, reached = _recorded(path), _reached(table)
    assert reached.keys() == recorded.keys()
    assert _lost(recorded, reached) == {}


@pytest.mark.parametrize("name", sorted(RECORDS))
def test_the_recorded_table_is_complete(name: str) -> None:
    """Start 2, the tolerance of the script, and 200 numbers: all but two standard errors."""
    path = RECORDS[name]
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["start_point"] == "START2"
    assert record["tolerance"] == {"ftol": 1e-12, "xtol": 1e-12, "gtol": 1e-12}
    digits = _recorded(path)
    without = {key for key, value in digits.items() if value is None}
    assert without == {
        ("Eckerle4", "sigma_per_param", "b1"),
        ("DanWood", "sigma_per_param", "b2"),
    }
    assert len(digits) - len(without) == 200


@pytest.mark.parametrize(
    ("recorded", "reached", "is_lost"),
    [
        (8.0, 8.0, False),
        (8.0, 15.0, False),
        (8.0, 7.000001, False),
        (8.0, 7.0, False),
        (8.0, 6.999999, True),
        (8.0, None, True),
        (8.0, float("nan"), True),
        (None, None, False),
        (None, 3.0, False),
    ],
)
def test_a_loss_is_more_than_one_digit(
    recorded: float | None,
    reached: float | None,
    is_lost: bool,
) -> None:
    assert bool(_lost({"b1": recorded}, {"b1": reached})) is is_lost
    assert bool(_lost({"b1": recorded}, {})) is (recorded is not None)
