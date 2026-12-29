"""The schema versions of the engine and of the Python models are the same ones.

Each side names them once, in ``crates/spectrafit-types/src/schema.rs`` and in
``spectrafit_core.wire``. The engine writes its result version on every result it
returns, and reads a request of either supported version with the same outcome.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from spectrafit_core import FitGraph, FitOptions, MeasurementData, _core
from spectrafit_core.compose import ComposeBuilder
from spectrafit_core.graph import GlobalFitGraph
from spectrafit_core.result import FitResult
from spectrafit_core.wire import (
    INPUT_SCHEMA_VERSION,
    RESULT_SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
)

ROOT = Path(__file__).resolve().parents[2]
SCHEMA_RS = ROOT / "crates" / "spectrafit-types" / "src" / "schema.rs"

X = np.linspace(-3.0, 3.0, 40)
Y = 1.2 * np.exp(-((X - 0.1) ** 2) / 1.8) + 0.01 * np.cos(9.0 * X)
SIGMA = np.full(X.size, 0.01)
SOLVERS = [
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "auto",
    "varpro",
    "global",
    "irls",
]


def _rust(name: str) -> str:
    """The right-hand side of the constant ``name`` in ``schema.rs``."""
    found = re.search(
        rf"^pub const {name}: [^=]+= ([^;]+);",
        SCHEMA_RS.read_text(encoding="utf-8"),
        re.MULTILINE,
    )
    assert found is not None, name
    return found.group(1)


def test_the_versions_of_both_sides_are_equal() -> None:
    assert json.loads(_rust("RESULT_SCHEMA_VERSION")) == RESULT_SCHEMA_VERSION
    assert json.loads(_rust("INPUT_SCHEMA_VERSION")) == INPUT_SCHEMA_VERSION
    assert tuple(json.loads(_rust("SUPPORTED_SCHEMA_VERSIONS")[1:])) == SUPPORTED_SCHEMA_VERSIONS


def test_the_models_write_the_named_versions_by_default() -> None:
    for model in (FitGraph, GlobalFitGraph, MeasurementData, FitOptions, ComposeBuilder):
        default = model.model_fields["schema_version"].default
        assert default == INPUT_SCHEMA_VERSION, model.__name__
    assert FitResult.model_fields["schema_version"].default == RESULT_SCHEMA_VERSION


def _graph(sigma: float = 1.0) -> dict[str, Any]:
    values = {"amplitude": 1.0, "center": 0.0, "sigma": sigma}
    params = {k: {"value": v, "min": None, "max": None, "vary": True} for k, v in values.items()}
    return {
        "schema_version": "0.1",
        "nodes": [{"id": "g", "model_type": "gaussian", "parameters": params}],
        "expr_edges": [],
    }


def _options(solver: str) -> dict[str, Any]:
    return json.loads(
        FitOptions(solver=solver, seed=3 if solver == "global" else None).model_dump_json(),
    )


def _json_fit(graph: str, options: str) -> list[dict[str, Any]]:
    data = {"x": X[:, None].tolist(), "y": Y.tolist(), "sigma": SIGMA.tolist()}
    return [json.loads(_core.fit(graph, json.dumps(data), options))]


def _arrays(graph: str, options: str) -> list[dict[str, Any]]:
    return [json.loads(_core.fit_arrays(graph, X, Y, SIGMA, [X.size], 1, options))]


def _numpy(graph: str, options: str) -> list[dict[str, Any]]:
    return [json.loads(_core.fit_arrays_numpy(graph, X, Y, SIGMA, [X.size], 1, options)[0])]


def _batch(graph: str, options: str) -> list[dict[str, Any]]:
    x, y, s = (np.concatenate([a, a]) for a in (X, Y, SIGMA))
    rows: list[dict[str, Any]] = []
    for compact in (False, True):
        raw = _core.fit_arrays_batch(graph, x, y, s, [X.size] * 2, 1, options, compact=compact)
        rows += [row["result"] for row in json.loads(raw)]
    return rows


def _multistart(graph: str, options: str) -> list[dict[str, Any]]:
    values = [p["value"] for p in json.loads(graph)["nodes"][0]["parameters"].values()]
    starts = np.array([values, values])
    raw = _core.fit_multistart_arrays(graph, starts, X, Y, SIGMA, [X.size], 1, options)
    return [row["result"] for row in json.loads(raw)["rows"]]


@pytest.mark.parametrize("entry", [_json_fit, _arrays, _numpy, _batch, _multistart])
@pytest.mark.parametrize("solver", SOLVERS)
def test_every_result_carries_the_result_version(
    solver: str,
    entry: Callable[[str, str], list[dict[str, Any]]],
) -> None:
    results = entry(json.dumps(_graph()), json.dumps(_options(solver)))
    assert results
    assert {r["schema_version"] for r in results} == {RESULT_SCHEMA_VERSION}


@pytest.mark.parametrize("entry", [_json_fit, _arrays, _numpy, _batch, _multistart])
@pytest.mark.parametrize("solver", ["lm", "varpro"])
def test_a_failed_fit_carries_the_result_version(
    solver: str,
    entry: Callable[[str, str], list[dict[str, Any]]],
) -> None:
    graph = _graph(sigma=0.0)
    # The width is zero on a data point, so the start model is not finite there.
    graph["nodes"][0]["parameters"]["center"]["value"] = float(X[0])
    results = entry(json.dumps(graph), json.dumps(_options(solver)))
    assert {r["success"] for r in results} == {False}
    assert {r["schema_version"] for r in results} == {RESULT_SCHEMA_VERSION}


@pytest.mark.parametrize("which", ["graph", "measurement", "options"])
@pytest.mark.parametrize("solver", ["lm", "varpro"])
def test_a_request_of_either_version_has_the_same_result(solver: str, which: str) -> None:
    def raw(version: str) -> str:
        payloads: dict[str, dict[str, Any]] = {
            "graph": _graph(),
            "measurement": {"x": X[:, None].tolist(), "y": Y.tolist()},
            "options": _options(solver),
        }
        payloads[which]["schema_version"] = version
        model = {"graph": FitGraph, "measurement": MeasurementData, "options": FitOptions}[which]
        assert model.model_validate(payloads[which]).model_dump()["schema_version"] == version
        return _core.fit(*(json.dumps(p) for p in payloads.values()))

    assert raw("0.1") == raw("0.2")
