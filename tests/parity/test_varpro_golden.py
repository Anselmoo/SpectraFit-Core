r"""Variable-projection fits give the same numbers on every platform.

``fixtures/varpro_golden.json`` holds the data of a few well-conditioned peak
fits and what ``solver="varpro"`` computed for them on Linux x86_64. Every
platform fits the same data and compares $\chi^2$, every free parameter and
every standard error to a relative $10^{-12}$. This bound is for these cases,
which amplify rounding very little; the bound for any fit that converges is the
wider one of ``test_cross_platform_golden.py``.

The recorded numbers are checked against SciPy as well, so that the file is not
only compared with the code that wrote it.

To record the file run ``python tests/parity/test_varpro_golden.py`` on Linux
from the repository root.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from spectrafit_core import FitGraph, FitOptions, _core

_GOLDEN = Path(__file__).parent / "fixtures" / "varpro_golden.json"
_RTOL = 1e-12


class _Case(BaseModel):
    """One fit: its request and the recorded values."""

    model_config = ConfigDict(extra="forbid")

    name: str
    graph: FitGraph
    options: FitOptions
    x: list[float]
    y: list[float]
    chi2: float
    values: dict[str, float]
    stderr: dict[str, float]


class _Golden(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cases: list[_Case]


def _cases() -> list[_Case]:
    return _Golden.model_validate_json(_GOLDEN.read_text(encoding="utf-8")).cases


def _fit(case: _Case) -> dict:
    y = np.asarray(case.y)
    raw = _core.fit_arrays(
        case.graph.model_dump_json(),
        np.asarray(case.x),
        y,
        None,
        [y.size],
        1,
        case.options.model_dump_json(),
        threads=1,
    )
    return json.loads(raw)


def _deviations(case: _Case, result: dict) -> dict[str, float]:
    """Return the largest relative difference of each kind of number."""

    def off(found: float, recorded: float) -> float:
        return abs(found - recorded) / abs(recorded)

    parameters = result["parameters"]
    return {
        "chi2": off(result["chi2"], case.chi2),
        "value": max(off(parameters[k]["value"], v) for k, v in case.values.items()),
        "stderr": max(off(parameters[k]["stderr"], v) for k, v in case.stderr.items()),
    }


@pytest.mark.skipif(sys.platform == "win32", reason="the bound is stated for Linux and macOS")
def test_varpro_fits_agree_with_the_recorded_numbers(
    record_property: Callable[[str, object], None],
) -> None:
    worst = {"chi2": 0.0, "value": 0.0, "stderr": 0.0}
    for case in _cases():
        result = _fit(case)
        assert result["success"] is True, case.name
        assert case.options.solver == "varpro", case.name
        assert set(case.values) == set(case.stderr), case.name
        found = _deviations(case, result)
        worst = {key: max(worst[key], found[key]) for key in worst}
    # The report of a test run keeps the numbers, also when the test passes.
    for key, value in worst.items():
        record_property(f"largest_relative_difference_{key}", value)
    message = ", ".join(f"{key} {value:.3e}" for key, value in worst.items())
    sys.stdout.write(f"largest relative difference from {_GOLDEN.name}: {message}\n")
    assert max(worst.values()) <= _RTOL, message


def _peak(kind: str) -> Callable[..., NDArray[np.float64]]:
    match kind:
        case "gaussian":
            return lambda x, a, c, s: a * np.exp(-((x - c) ** 2) / (2.0 * s**2))
        case "lorentzian":
            return lambda x, a, c, s: a / (1.0 + ((x - c) / s) ** 2)
        case _:
            raise ValueError(kind)


def _model(
    graph: FitGraph,
    x: NDArray[np.float64],
    values: dict[str, float],
) -> NDArray[np.float64]:
    total = np.zeros_like(x)
    for node in graph.nodes:
        own = {name: values[f"{node.id}.{name}"] for name in node.parameters}
        match node.model_type.value:
            case "constant":
                total += own["c"]
            case "linear":
                total += own["slope"] * x + own["intercept"]
            case peak:
                total += _peak(peak)(x, own["amplitude"], own["center"], own["sigma"])
    return total


@pytest.mark.parametrize("name", ["lorentzian_on_a_constant", "gaussian_on_a_line", "two_peaks"])
def test_the_recorded_numbers_agree_with_scipy(name: str) -> None:
    scipy_optimize = pytest.importorskip("scipy.optimize")
    (case,) = [c for c in _cases() if c.name == name]
    x, y = np.asarray(case.x), np.asarray(case.y)
    order = list(case.values)

    def residuals(theta: NDArray[np.float64]) -> NDArray[np.float64]:
        return y - _model(case.graph, x, dict(zip(order, theta, strict=True)))

    starts = {node.id: node.parameters for node in case.graph.nodes}
    start = np.array([starts[node][name].value for node, name in (k.split(".") for k in order)])
    found = scipy_optimize.least_squares(
        residuals,
        start,
        method="lm",
        jac="3-point",
        xtol=1e-15,
        ftol=1e-15,
        gtol=1e-15,
    )
    chi2 = float(np.sum(found.fun**2))
    covariance = np.linalg.inv(found.jac.T @ found.jac) * chi2 / (x.size - len(order))
    assert chi2 == pytest.approx(case.chi2, rel=1e-9)
    assert found.x == pytest.approx([case.values[k] for k in order], rel=1e-6)
    assert np.sqrt(np.diag(covariance)) == pytest.approx(
        [case.stderr[k] for k in order],
        rel=1e-4,
    )


def _node(node_id: str, model_type: str, **values: float) -> dict:
    parameters = {
        name: {"value": value, "min": 1e-3 if name == "sigma" else None, "max": None}
        for name, value in values.items()
    }
    return {"id": node_id, "model_type": model_type, "parameters": parameters}


def _requests() -> list[dict]:
    """Return the requests of the golden file; the data are drawn once and stored."""
    rng = np.random.default_rng(2024)
    x = np.linspace(-5.0, 5.0, 101)
    lorentz, gauss = _peak("lorentzian"), _peak("gaussian")
    one = lorentz(x, 4.0, 0.7, 0.6) + 0.5 + 0.03 * rng.standard_normal(x.size)
    two = gauss(x, 3.0, 0.4, 0.8) + 0.3 * x + 1.0 + 0.05 * rng.standard_normal(x.size)
    peaks = gauss(x, 2.0, -1.6, 0.7) + lorentz(x, 1.5, 1.8, 0.5) + 0.8
    peaks = peaks + 0.02 * rng.standard_normal(x.size)
    graphs = {
        "lorentzian_on_a_constant": (
            [
                _node("l", "lorentzian", amplitude=2.0, center=0.3, sigma=1.0),
                _node("bg", "constant", c=0.1),
            ],
            one,
        ),
        "gaussian_on_a_line": (
            [
                _node("g", "gaussian", amplitude=2.0, center=0.1, sigma=1.0),
                _node("bg", "linear", slope=0.1, intercept=0.1),
            ],
            two,
        ),
        "two_peaks": (
            [
                _node("a", "gaussian", amplitude=1.5, center=-1.3, sigma=0.9),
                _node("b", "lorentzian", amplitude=1.0, center=1.5, sigma=0.8),
                _node("bg", "constant", c=0.1),
            ],
            peaks,
        ),
    }
    return [
        {
            "name": name,
            "graph": {"nodes": nodes},
            "options": {"solver": "varpro", "seed": 42},
            "x": x.tolist(),
            "y": y.tolist(),
        }
        for name, (nodes, y) in graphs.items()
    ]


def _record() -> None:
    cases = []
    for request in _requests():
        case = _Case.model_validate({**request, "chi2": 0.0, "values": {}, "stderr": {}})
        result = _fit(case)
        assert result["success"] is True, result["message"]
        free = result["covariance_param_order"]
        recorded = case.model_copy(
            update={
                "chi2": result["chi2"],
                "values": {key: result["parameters"][key]["value"] for key in free},
                "stderr": {key: result["parameters"][key]["stderr"] for key in free},
            },
        )
        cases.append(recorded)
    _GOLDEN.write_text(_Golden(cases=cases).model_dump_json(indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    _record()
