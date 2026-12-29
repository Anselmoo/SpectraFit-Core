r"""Height, area and FWHM of a fit against 50-digit values and an independent integral.

``derived_reference.csv`` holds the values and gradients that its generator took
with mpmath from the kernels alone. A fit that starts at the parameters its data
were made with stays there, so its derived quantities are those of the table.
The gradient $\partial q/\partial p$ shows in the standard errors: with $p$ as
the only free parameter, $s_q = |\partial q/\partial p|\, s_p$.
"""

from __future__ import annotations

import ast
import csv
import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import wofz
from spectrafit_core import (
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    Parameter,
    evaluate,
    fit,
)

_DATA = Path(__file__).parents[2] / "crates/spectrafit-models/tests/data"
_NAMES = {
    "gaussian": ("amplitude", "center", "sigma"),
    "lorentzian": ("amplitude", "center", "sigma"),
    "pseudo_voigt": ("amplitude", "center", "sigma", "fraction"),
    "true_voigt": ("amplitude", "center", "sigma", "gamma"),
}
_RELATIVE_NOISE = 1e-9
"""Small, so that no parameter is within its own error of a fold such as a width of 0."""


def _rows() -> dict[tuple[str, str], dict[str, tuple[float, list[float]]]]:
    """``(kernel, parameters) -> quantity -> (value, gradient)``."""
    table: dict[tuple[str, str], dict[str, tuple[float, list[float]]]] = {}
    with (_DATA / "derived_reference.csv").open(encoding="utf-8") as lines:
        for row in csv.DictReader(lines):
            gradient = [float(g) for g in row["gradient"].split(";")]
            quantities = table.setdefault((row["kernel"], row["params"]), {})
            quantities[row["quantity"]] = float(row["value"]), gradient
    return table


_TABLE = _rows()


def _fit_at(kernel: str, values: list[float], free: str) -> FitResult:
    """Fit exact data of ``kernel`` with ``free`` as the only free parameter."""
    names = _NAMES[kernel]
    node = ModelNodeSpec(
        id="p",
        model_type=kernel,
        parameters={
            name: Parameter(value=value, vary=name == free)
            for name, value in zip(names, values, strict=True)
        },
    )
    graph = FitGraph(nodes=[node])
    width = sum(abs(w) for w in values[2:3]) + (abs(values[3]) if kernel == "true_voigt" else 0.0)
    x = values[1] + width * np.linspace(-6.0, 6.0, 121)
    at = {f"p.{name}": value for name, value in zip(names, values, strict=True)}
    y = evaluate(graph, at, MeasurementData(x=x.tolist(), y=np.zeros(x.size).tolist()))
    sigma = _RELATIVE_NOISE * abs(values[0])
    data = MeasurementData(x=x.tolist(), y=y.tolist(), sigma=[sigma] * x.size)
    result = fit(graph, data, FitOptions(solver="lm"))
    assert result.success, result.message
    assert [result.parameters[f"p.{name}"].value for name in names] == values
    return result


def test_the_table_has_five_sets_of_every_kernel() -> None:
    kernels = [kernel for kernel, _ in _TABLE]
    assert {kernel: kernels.count(kernel) for kernel in _NAMES} == dict.fromkeys(_NAMES, 5)
    assert all(set(q) == {"area", "fwhm", "height"} for q in _TABLE.values())


@pytest.mark.parametrize(("kernel", "parameters"), _TABLE)
def test_values_and_gradients_match_the_reference(kernel: str, parameters: str) -> None:
    values = [float(v) for v in parameters.split(";")]
    for position, name in enumerate(_NAMES[kernel]):
        result = _fit_at(kernel, values, name)
        own = result.parameters[f"p.{name}"].stderr
        assert own is not None
        for quantity, (value, gradient) in _TABLE[kernel, parameters].items():
            got = result.derived[f"p.{quantity}"]
            assert got.value == pytest.approx(value, rel=1e-11, abs=0.0), quantity
            slope = abs(gradient[position])
            if slope < 1e-40:  # 0 at the working precision of the table
                assert got.stderr is None or got.stderr == 0.0, (quantity, name)
            else:
                assert got.stderr == pytest.approx(slope * own, rel=1e-8, abs=0.0), (quantity, name)


@pytest.mark.parametrize("ratio", [1e-3, 1.0, 1e3])
def test_the_area_of_a_true_voigt_is_its_integral(ratio: float) -> None:
    r"""Adaptive quadrature over $x = c + w \tan t$ with SciPy's Faddeeva function."""
    amplitude, center, sigma = 1.3, 0.2, 0.7
    gamma = sigma * ratio
    width = sigma + gamma
    peak = wofz(1j * gamma / (sigma * np.sqrt(2.0))).real

    def integrand(t: float) -> float:
        offset = width * np.tan(t)
        curve = wofz((offset + 1j * gamma) / (sigma * np.sqrt(2.0))).real / peak
        return amplitude * curve * width / np.cos(t) ** 2

    half, _ = quad(integrand, 0.0, np.pi / 2, epsabs=0.0, epsrel=1e-13, limit=500)
    result = _fit_at("true_voigt", [amplitude, center, sigma, gamma], "amplitude")
    assert result.derived["p.area"].value == pytest.approx(2.0 * half, rel=1e-10, abs=0.0)


def _generator(monkeypatch: pytest.MonkeyPatch, out: Path) -> ModuleType:
    """The generator with ``out`` as its file, no parameter sets and a stand-in for mpmath.

    mpmath is a dependency of the script alone. Without parameter sets nothing is calculated, and
    ``main`` is the check and the writing of a table that has only its header.
    """
    monkeypatch.setitem(sys.modules, "mpmath", MagicMock())
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    spec = importlib.util.spec_from_file_location("generator", _DATA / "gen_derived_reference.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "OUT", out)
    monkeypatch.setattr(module, "PARAMS", {})
    return module


def test_the_generator_checks_the_area_before_it_writes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A failed check leaves the old table as it is; after a passed one the table is written."""
    out = tmp_path / "table.csv"
    out.write_text("old", encoding="utf-8")
    generator = _generator(monkeypatch, out)
    check = MagicMock(side_effect=AssertionError("area off"))
    monkeypatch.setattr(generator, "check_true_voigt_area", check)
    with pytest.raises(AssertionError, match="area off"):
        generator.main()
    assert out.read_text(encoding="utf-8") == "old"
    check.side_effect = None
    generator.main()
    assert out.read_text(encoding="utf-8") == "kernel,quantity,params,value,gradient\n"


def test_the_area_check_of_the_generator_has_its_limit() -> None:
    """Its one ``assert`` allows a relative error of 1e-10."""
    tree = ast.parse((_DATA / "gen_derived_reference.py").read_text(encoding="utf-8"))
    functions = {f.name: f for f in tree.body if isinstance(f, ast.FunctionDef)}
    checks = [n for n in ast.walk(functions["check_true_voigt_area"]) if isinstance(n, ast.Assert)]
    assert [ast.unparse(c.test) for c in checks] == ["err <= mp.mpf('1e-10')"]
