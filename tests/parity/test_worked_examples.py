"""The worked examples in the docs find the values their data were made with."""

from __future__ import annotations

import json
import runpy
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

FOLDER = Path(__file__).parents[2] / "docs" / "examples"
EXAMPLES = sorted(page.with_name("example.py") for page in FOLDER.glob("*/index.md"))
"""Those with a page of their own. The others draw the figures of the pages on solvers and noise."""


def test_there_are_examples() -> None:
    """A moved folder must not turn the test below into one that checks nothing."""
    assert len(EXAMPLES) >= 3
    others = {script.parent.name for script in FOLDER.glob("*/example.py")} - {
        script.parent.name for script in EXAMPLES
    }
    assert others == {"noise-choice", "solver-choice"}, "each needs a test of its own below"


@pytest.mark.parametrize("script", EXAMPLES, ids=lambda p: p.parent.name)
def test_the_example_finds_the_true_values(script: Path) -> None:
    """Every fitted value lies within three standard errors of the value behind the data."""
    done = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    answer = json.loads(done.stdout.splitlines()[-1])
    assert answer["true"]
    for name, true in answer["true"].items():
        assert abs(answer["fit"][name] - true) <= 3 * answer["error"][name], name


def _values(result: Any, *names: str) -> list[float]:
    return [result.parameters[name].value for name in names]


def test_the_choice_of_the_solver_changes_what_the_page_says() -> None:
    """The recommended solver finds the true values in each case, and ``"auto"`` fails in two of them."""
    v = runpy.run_path(str(FOLDER / "solver-choice" / "example.py"))

    def of(result: Any, kind: str) -> list[float]:
        return _values(result, *(f"{peak}.{kind}" for peak in "abc"))

    assert v["seen"].success
    np.testing.assert_allclose(of(v["seen"], "center"), [32, 48, 72], atol=0.3)
    np.testing.assert_allclose(of(v["seen"], "amplitude"), [900, 500, 700], rtol=0.05)

    centres = ("a.center", "b.center")
    assert v["place"]["auto"].success, "a wrong minimum is a success all the same"
    assert max(_values(v["place"]["auto"], *centres)) < 40, "the peak at 70 is missed"
    assert v["place"]["global"].success
    np.testing.assert_allclose(sorted(_values(v["place"]["global"], *centres)), [30, 70], atol=0.3)

    robust, plain = (
        v["outliers"][name].parameters["background.c"].value for name in ("irls:bisquare", "auto")
    )
    assert abs(robust - 200) < 15
    assert plain > 270

    np.testing.assert_allclose(of(v["heights"], "amplitude"), [800, 0, 450], atol=15)

    root, _, poisson = np.mean(v["areas"], axis=0)
    assert abs(poisson - 100) < 3
    assert root < 80


def test_a_standard_error_covers_the_truth_as_the_page_says() -> None:
    """Two of three with the right noise, fewer with a ``sigma`` too small or noise that is shared."""
    v = runpy.run_path(str(FOLDER / "noise-choice" / "example.py"))
    given, estimated, half, shared, stated = v["coverage"]
    for right in (given, estimated, stated):
        assert abs(right - 68.3) < 4
    assert half < 45
    assert shared < 58
