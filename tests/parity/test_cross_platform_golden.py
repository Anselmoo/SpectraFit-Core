r"""Fits agree across platforms within the bound of ARCHITECTURE.md.

Each ``fixtures/golden_fit_<platform>.json`` holds the data of a few
well-conditioned fits and what one platform computed for them. Every platform
that runs this test fits the same data and compares: $\chi^2$ to a relative
$10^{-10}$ and every free parameter to $10^{-3}$ of its recorded standard error.

On the platform that recorded a file the numbers agree far more closely; the
comparison carries weight on the other one. To record the file of the current
platform run ``python tests/parity/test_cross_platform_golden.py`` from the
repository root.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict
from spectrafit_core import FitGraph, FitOptions, _core

_FIXTURES = Path(__file__).parent / "fixtures"
_CHI2_RTOL = 1e-10
_STDERR_FRACTION = 1e-3


class _Case(BaseModel):
    """One fit: its request and the values one platform computed."""

    model_config = ConfigDict(extra="forbid")

    name: str
    graph: FitGraph
    options: FitOptions
    x: list[float]
    y: list[float]
    sigma: list[float] | None
    chi2: float
    values: dict[str, float]
    stderr: dict[str, float]


class _Golden(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cases: list[_Case]


def _fit(case: _Case) -> dict:
    x = np.asarray(case.x)
    y = np.asarray(case.y)
    sigma = None if case.sigma is None else np.asarray(case.sigma)
    raw = _core.fit_arrays(
        case.graph.model_dump_json(),
        x,
        y,
        sigma,
        [y.size],
        1,
        case.options.model_dump_json(),
        threads=1,
    )
    return json.loads(raw)


def _golden_files() -> list[Path]:
    return sorted(_FIXTURES.glob("golden_fit_*.json"))


def test_a_golden_file_is_recorded() -> None:
    assert _FIXTURES / "golden_fit_linux.json" in _golden_files()


@pytest.mark.skipif(sys.platform == "win32", reason="the bound is stated for Linux and macOS")
@pytest.mark.parametrize("path", _golden_files(), ids=lambda path: path.stem)
def test_fits_agree_with_the_recorded_platform(path: Path) -> None:
    golden = _Golden.model_validate_json(path.read_text(encoding="utf-8"))
    chi2_worst = 0.0
    theta_worst = 0.0
    for case in golden.cases:
        result = _fit(case)
        assert result["success"] is True, case.name
        assert set(case.values) == set(case.stderr), case.name
        chi2_off = abs(result["chi2"] - case.chi2) / case.chi2
        theta_off = max(
            abs(result["parameters"][key]["value"] - value) / case.stderr[key]
            for key, value in case.values.items()
        )
        chi2_worst = max(chi2_worst, chi2_off)
        theta_worst = max(theta_worst, theta_off)
    message = (
        f"largest difference from {path.name}: chi2 {chi2_worst:.3e} (bound {_CHI2_RTOL:.0e}), "
        f"parameters {theta_worst:.3e} standard errors (bound {_STDERR_FRACTION:.0e})"
    )
    assert chi2_worst <= _CHI2_RTOL, message
    assert theta_worst <= _STDERR_FRACTION, message


def _node(node_id: str, model_type: str, **values: float) -> dict:
    parameters = {
        name: {"value": value, "min": 1e-3 if name.endswith("sigma") else None, "max": None}
        for name, value in values.items()
    }
    return {"id": node_id, "model_type": model_type, "parameters": parameters}


def _gauss(x: NDArray[np.float64], a: float, c: float, s: float) -> NDArray[np.float64]:
    return a * np.exp(-((x - c) ** 2) / (2.0 * s**2))


def _requests() -> list[dict]:
    """Return the requests of the golden file; the data are drawn once and stored."""
    rng = np.random.default_rng(2024)
    x = np.linspace(-5.0, 5.0, 101)
    one = _gauss(x, 3.0, 0.4, 0.8) + 0.3 * x + 1.0 + 0.05 * rng.standard_normal(x.size)
    two = _gauss(x, 2.0, -1.2, 0.7) + _gauss(x, 1.5, 1.4, 0.9) + 0.02 * rng.standard_normal(x.size)
    peak = 4.0 / (1.0 + ((x - 0.7) / 0.6) ** 2) + 0.5 + 0.03 * rng.standard_normal(x.size)
    return [
        {
            "name": "gaussian_on_a_line_weighted_lm",
            "graph": {
                "nodes": [
                    _node("g", "gaussian", amplitude=2.0, center=0.0, sigma=1.0),
                    _node("bg", "linear", slope=0.0, intercept=0.0),
                ],
            },
            "options": {"solver": "lm", "seed": 42},
            "x": x.tolist(),
            "y": one.tolist(),
            "sigma": [0.05] * x.size,
        },
        {
            "name": "two_gaussians_trf",
            "graph": {
                "nodes": [
                    _node("a", "gaussian", amplitude=1.5, center=-1.0, sigma=0.8),
                    _node("b", "gaussian", amplitude=1.0, center=1.0, sigma=0.8),
                ],
            },
            "options": {"solver": "trf", "seed": 42},
            "x": x.tolist(),
            "y": two.tolist(),
            "sigma": None,
        },
        {
            "name": "lorentzian_on_a_constant_varpro",
            "graph": {
                "nodes": [
                    _node("l", "lorentzian", amplitude=2.0, center=0.0, sigma=1.0),
                    _node("bg", "constant", c=0.0),
                ],
            },
            "options": {"solver": "varpro", "seed": 42},
            "x": x.tolist(),
            "y": peak.tolist(),
            "sigma": None,
        },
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
    name = "macos" if sys.platform == "darwin" else sys.platform
    path = _FIXTURES / f"golden_fit_{name}.json"
    path.write_text(_Golden(cases=cases).model_dump_json(indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    _record()
