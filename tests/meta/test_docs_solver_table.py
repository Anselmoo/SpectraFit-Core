"""The table on the page ``Choosing a solver`` says what the engine takes and refuses."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from spectrafit_core import (
    BandedNoise,
    FitGraph,
    FitOptions,
    MeasurementData,
    SpecError,
    constant,
    fit,
    gaussian,
)

_PAGE = Path(__file__).resolve().parents[2] / "docs/how-to/choosing-a-solver.md"
_X = np.linspace(0, 10, 120)
_CURVE = 5 + sum(a * np.exp(-0.5 * ((_X - c) / 0.6) ** 2) for a, c in ((30, 4), (20, 7)))
_Y = _CURVE + np.random.default_rng(1).normal(0, 0.2, _X.size)
_COUNTS = np.random.default_rng(1).poisson(_CURVE).astype(float)


def _graph(*, linear: bool, tie: tuple[str, str] | None = None) -> FitGraph:
    """Two peaks on a background within bounds; ``linear`` fixes their places and widths."""
    limits = {"amplitude_min": 0, "amplitude_max": 100}
    if not linear:
        limits |= {"center_min": 0, "center_max": 10, "sigma_min": 0.1, "sigma_max": 3}
    start = [("a", 25, 4.0 if linear else 3.8), ("b", 15, 7.0 if linear else 7.2)]
    width = 0.6 if linear else 0.8
    nodes = [gaussian(n, amplitude=a, center=c, sigma=width, **limits) for n, a, c in start]
    raw = FitGraph(nodes=[*nodes, constant("background", c=4)]).model_dump()
    if linear:
        for node in raw["nodes"][:2]:
            for name in ("center", "sigma"):
                node["parameters"][name]["vary"] = False
    if tie:
        raw["nodes"][1]["parameters"][tie[0]]["expr"] = tie[1]
    return FitGraph.model_validate(raw)


def _takes(solver: str, graph: FitGraph, data: MeasurementData, **options: Any) -> bool:
    """Whether the solver fits; an error has to be a refusal of the request."""
    if solver == "global":
        options["seed"] = 1
    try:
        return fit(graph, data, FitOptions(solver=solver, **options)).success
    except SpecError:
        return False


def _rows() -> list[tuple[str, list[str]]]:
    """Each solver of the table with its cells."""
    section = _PAGE.read_text(encoding="utf-8").split("{ #what-each-solver-takes }")[1]
    table = re.findall(r"^\| (`\".*) \|$", section.split("\n## ")[0], re.MULTILINE)
    cells = [row.split(" | ") for row in table]
    return [(name, row[1:]) for row in cells for name in re.findall(r"`\"(.*?)\"`", row[0])]


@pytest.mark.parametrize(("solver", "cells"), _rows())
def test_the_table_agrees_with_the_engine(solver: str, cells: list[str]) -> None:
    linear = solver == "nnls"
    graph = _graph(linear=linear)
    noise = BandedNoise(bandwidth=1, diagonals=[[0.04] * 120, [0.01] * 119])
    plain = MeasurementData(x=_X, y=_Y)
    assert _takes(solver, graph, plain)
    assert _takes(solver, graph, MeasurementData(x=_X, y=_Y, sigma=np.full(_X.size, 0.2)))
    height = _takes(solver, _graph(linear=linear, tie=("amplitude", "0.6 * a.amplitude")), plain)
    width = _takes(solver, _graph(linear=False, tie=("sigma", "a.sigma")), plain)
    ties = {
        (True, True): "yes",
        (False, True): "only two equal shape parameters",
        (True, False): "only linear ones",
    }[height, width]
    others = (
        _takes(solver, graph, MeasurementData(x=_X, y=_COUNTS), objective="poisson"),
        _takes(solver, graph, MeasurementData(x=_X, y=_Y, noise=noise)),
        _takes(solver, graph, plain, jacobian_mode="chunked"),
    )
    assert cells == [ties, *("yes" if taken else "no" for taken in others)]


def test_the_table_names_every_solver() -> None:
    """The names of the solvers are those the options accept, without their aliases."""
    named = {name for name, _ in _rows()}
    assert named == {
        "auto", "lm", "trf", "geodesic", "dogleg", "newton-cg", "lm-legacy", "varpro", "nnls",
        "global", "irls", "irls:bisquare", "irls:cauchy",
    }  # fmt: skip
