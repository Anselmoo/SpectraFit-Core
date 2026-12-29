"""Coefficients of the fit functions of Igor Pro and the nodes of this package give the same curve.

Every reference curve below is written out from the published formula of the function, not from the
code of the package. The Voigt curve comes from SciPy and from quadrature.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import pytest
from pydantic import BaseModel
from scipy.integrate import quad
from scipy.optimize import curve_fit
from scipy.special import voigt_profile
from spectrafit_core import FitGraph, MeasurementData, ModelType, compose, evaluate, fit
from spectrafit_core.compose import constant
from spectrafit_core.interop import igor

Array = npt.NDArray[np.float64]

_X = np.linspace(-4.0, 9.0, 131)
_POSITIVE = np.linspace(0.05, 30.0, 137)
_PLANE = np.stack(
    [g.ravel() for g in np.meshgrid(np.linspace(-3, 4, 21), np.linspace(-2, 5, 23))],
    axis=1,
)


class Case(NamedTuple):
    """One row of the table: coefficients, the offset constant, the axis and the published curve."""

    coefficients: tuple[float, ...]
    x0: float | None
    x: Array
    curve: Callable[[Array, tuple[float, ...], float], Array]


def _voigt(x: Array, w: tuple[float, ...], _: float) -> Array:
    y0, area, centre, gauss_fwhm, shape = w
    sigma = gauss_fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return y0 + area * voigt_profile(x - centre, sigma, shape * gauss_fwhm / 2.0)


def _hill(x: Array, w: tuple[float, ...], _: float) -> Array:
    base, top, rate, half = w
    return base + (top - base) / (1.0 + (half / x) ** rate)


def _gauss2d(x: Array, w: tuple[float, ...], _: float) -> Array:
    z0, a, x0, sx, y0, sy, cor = w
    u = (x[:, 0] - x0) / sx
    v = (x[:, 1] - y0) / sy
    return z0 + a * np.exp(-(u**2 + v**2 - 2.0 * cor * u * v) / (2.0 * (1.0 - cor**2)))


def _doniach(x: Array, w: tuple[float, ...], _: float) -> Array:
    amp, pos, sing, fwhm = w
    nom = np.cos(np.pi * sing / 2 + (1 - sing) * np.arctan((x - pos) / fwhm * 2))
    denom = ((x - pos) ** 2 + fwhm**2 / 4) ** ((1 - sing) / 2)
    return amp * nom / denom * fwhm / 2


CASES: dict[str, Case] = {
    "gauss": Case(
        (0.4, 2.5, 1.3, 1.7),
        None,
        _X,
        lambda x, w, _: w[0] + w[1] * np.exp(-(((x - w[2]) / w[3]) ** 2)),
    ),
    "lor": Case(
        (-0.3, 4.2, 0.7, 2.3),
        None,
        _X,
        lambda x, w, _: w[0] + w[1] / ((x - w[2]) ** 2 + w[3]),
    ),
    "Voigt": Case((0.2, 3.1, 1.1, 1.8, 0.9), None, _X, _voigt),
    "exp": Case((0.6, 2.0, 0.35), None, _X, lambda x, w, _: w[0] + w[1] * np.exp(-w[2] * x)),
    "exp_XOffset": Case(
        (0.6, 2.0, 2.5),
        3.0,
        _X,
        lambda x, w, x0: w[0] + w[1] * np.exp(-(x - x0) / w[2]),
    ),
    "dblexp": Case(
        (0.1, 1.5, 0.8, -0.7, 0.15),
        None,
        _X,
        lambda x, w, _: w[0] + w[1] * np.exp(-w[2] * x) + w[3] * np.exp(-w[4] * x),
    ),
    "dblexp_XOffset": Case(
        (0.1, 1.5, 1.2, 0.7, 6.0),
        -2.0,
        _X,
        lambda x, w, x0: w[0] + w[1] * np.exp(-(x - x0) / w[2]) + w[3] * np.exp(-(x - x0) / w[4]),
    ),
    "dblexp_peak": Case(
        (0.3, 2.2, 0.8, 3.0, 1.0),
        None,
        np.linspace(1.0, 12.0, 111),
        lambda x, w, _: w[0] + w[1] * (-np.exp(-(x - w[4]) / w[2]) + np.exp(-(x - w[4]) / w[3])),
    ),
    "sin": Case(
        (0.5, 1.3, 2.1, 0.4),
        None,
        _X,
        lambda x, w, _: w[0] + w[1] * np.sin(w[2] * x + w[3]),
    ),
    "line": Case((1.2, -0.7), None, _X, lambda x, w, _: w[0] + w[1] * x),
    "poly 1": Case((1.7,), None, _X, lambda x, w, _: np.full_like(x, w[0])),
    "poly 2": Case((1.2, -0.7), None, _X, lambda x, w, _: w[0] + w[1] * x),
    "poly 3": Case((1.2, -0.7, 0.09), None, _X, lambda x, w, _: w[0] + w[1] * x + w[2] * x**2),
    "poly 4": Case(
        (1.2, -0.7, 0.09, -0.011),
        None,
        _X,
        lambda x, w, _: w[0] + w[1] * x + w[2] * x**2 + w[3] * x**3,
    ),
    "poly_XOffset 3": Case(
        (1.2, -0.7, 0.09),
        2.5,
        _X,
        lambda x, w, x0: w[0] + w[1] * (x - x0) + w[2] * (x - x0) ** 2,
    ),
    "HillEquation": Case((0.4, 3.0, 2.4, 4.0), None, _POSITIVE, _hill),
    "sigmoid": Case(
        (0.4, 3.0, 2.0, 0.7),
        None,
        _X,
        lambda x, w, _: w[0] + w[1] / (1.0 + np.exp((w[2] - x) / w[3])),
    ),
    "power": Case((0.4, 3.0, 1.6), None, _POSITIVE, lambda x, w, _: w[0] + w[1] * x ** w[2]),
    "log": Case((0.3, 1.7), None, _POSITIVE, lambda x, w, _: w[0] + w[1] * np.log10(x)),
    "lognormal": Case(
        (0.2, 3.0, 4.0, 0.9),
        None,
        _POSITIVE,
        lambda x, w, _: w[0] + w[1] * np.exp(-((np.log(x / w[2]) / w[3]) ** 2)),
    ),
    "gauss2D": Case((0.0, 2.0, 0.5, 1.1, 1.2, 0.8, -0.6), None, _PLANE, _gauss2d),
    "shifted_ln": Case(
        (0.3, 1.7, 5.5),
        None,
        _POSITIVE,
        lambda x, w, _: w[0] + w[1] * np.log(w[2] + x),
    ),
    "DoniachSunjic": Case((2.0, 1.0, 0.2, 1.4), None, _X, _doniach),
}

_SHAPE_IDS = [shape.name for shape in igor.IGOR_SHAPES]


def _free(name: str) -> list[int]:
    """Positions of the coefficients of a row that are not bound to 0."""
    row = next(shape for shape in igor.IGOR_SHAPES if shape.name == name)
    return [k for k, coefficient in enumerate(row.coefficients) if coefficient not in row.zero]


def _covariance(name: str) -> Array:
    """A covariance with correlations and very different sizes, 0 for the bound coefficients."""
    n = len(CASES[name].coefficients)
    rng = np.random.default_rng(5)
    a = rng.normal(size=(n, n + 2))
    size = np.where(np.isin(np.arange(n), _free(name)), np.logspace(-3, -1, n), 0.0)
    return (a @ a.T) * np.outer(size, size)


def _curve(imported: igor.IgorImport, x: Array) -> Array:
    graph = compose(list(imported.nodes)).build()
    data = MeasurementData(x=x, y=np.zeros(len(x)))
    if x.ndim == 1:
        values = {f"{n.id}.{k}": p.value for n in imported.nodes for k, p in n.parameters.items()}
        return np.asarray(evaluate(graph, values, data))
    # `evaluate` takes one coordinate: the curve of a fit with nothing free.
    held = graph.model_dump()
    for node in held["nodes"]:
        for parameter in node["parameters"].values():
            parameter["vary"] = False
    return np.asarray(fit(FitGraph.model_validate(held), data).best_fit)


def _values(imported: igor.IgorImport) -> dict[str, float]:
    return {f"{n.id}.{k}": p.value for n in imported.nodes for k, p in n.parameters.items()}


def test_every_row_of_the_table_has_one_case() -> None:
    assert len(igor.IGOR_SHAPES) == len(CASES)
    assert set(_SHAPE_IDS) == set(CASES)


@pytest.mark.parametrize("name", _SHAPE_IDS)
def test_the_nodes_give_the_curve_of_the_published_formula(name: str) -> None:
    case = CASES[name]
    imported = igor.from_igor(name, "p", case.coefficients, x0=case.x0)
    want = case.curve(case.x, case.coefficients, case.x0 or 0.0)
    assert np.abs(_curve(imported, case.x) - want).max() <= 1e-13 * np.abs(want).max()


@pytest.mark.parametrize("name", _SHAPE_IDS)
def test_the_covariance_follows_the_map(name: str) -> None:
    case = CASES[name]
    cov = _covariance(name)
    imported = igor.from_igor(name, "p", case.coefficients, x0=case.x0, covariance=cov)
    order = imported.param_order
    columns = []
    for k, value in enumerate(case.coefficients):
        if k not in _free(name):
            columns.append(np.zeros(len(order)))
            continue
        step = 6e-6 * max(abs(value), 0.1)
        ends = []
        for sign in (1.0, -1.0):
            moved = list(case.coefficients)
            moved[k] = value + sign * step
            values = _values(igor.from_igor(name, "p", moved, x0=case.x0))
            ends.append(np.array([values[p] for p in order]))
        columns.append((ends[0] - ends[1]) / (2.0 * step))
    jacobian = np.stack(columns, axis=1)
    want = jacobian @ cov @ jacobian.T
    size = np.sqrt(np.outer(np.diag(want), np.diag(want)))
    assert imported.covariance is not None
    assert np.all(np.abs(imported.covariance - want) <= 1e-8 * size)


@pytest.mark.parametrize("name", _SHAPE_IDS)
def test_the_way_back_returns_coefficients_and_covariance(name: str) -> None:
    case = CASES[name]
    cov = _covariance(name)
    imported = igor.from_igor(name, "p", case.coefficients, x0=case.x0, covariance=cov)
    back = igor.to_igor(
        name,
        "p",
        _values(imported),
        x0=case.x0,
        covariance=imported.covariance,
        param_order=imported.param_order,
    )
    assert back.coefficients == pytest.approx(case.coefficients, rel=1e-12, abs=1e-12)
    assert back.covariance is not None
    size = np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    assert np.all(np.abs(back.covariance - cov) <= 1e-9 * size)


def test_a_fit_gives_the_coefficients_and_errors_of_scipy() -> None:
    rng = np.random.default_rng(11)
    x = np.linspace(-6.0, 8.0, 80)
    curve = lambda x, y0, a, c, b: y0 + a / ((x - c) ** 2 + b)
    y = curve(x, -0.3, 4.2, 0.7, 2.3) + rng.normal(0.0, 0.02, x.size)
    start = (0.0, 3.0, 0.3, 3.0)
    want, want_cov = curve_fit(curve, x, y, p0=start, xtol=1e-12, ftol=1e-12)
    imported = igor.from_igor("lor", "p", start)
    result = fit(compose(list(imported.nodes)).build(), MeasurementData(x=x, y=y))
    back = igor.to_igor(
        "lor",
        "p",
        {k: v.value for k, v in result.params.items()},
        covariance=result.covariance,
        param_order=result.covariance_param_order,
    )
    assert back.coefficients == pytest.approx(tuple(want), rel=1e-6)
    assert back.covariance is not None
    assert np.sqrt(np.diag(back.covariance)) == pytest.approx(np.sqrt(np.diag(want_cov)), rel=1e-4)


def test_the_voigt_row_against_quadrature() -> None:
    y0, area, centre, width, shape = CASES["Voigt"].coefficients
    sigma = width / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    gamma = shape * width / 2.0
    imported = igor.from_igor("Voigt", "p", CASES["Voigt"].coefficients)
    x = np.array([centre, centre + 0.7, centre - 2.5])

    def convolution(at: float) -> float:
        def integrand(t: float) -> float:
            normal = np.exp(-0.5 * (t / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi))
            return float(normal * gamma / np.pi / ((at - centre - t) ** 2 + gamma**2))

        return quad(integrand, -12 * sigma, 12 * sigma, epsabs=0, epsrel=1e-13, limit=200)[0]

    want = np.array([y0 + area * convolution(float(at)) for at in x])
    assert np.abs(_curve(imported, x) - want).max() <= 1e-12 * np.abs(want).max()


@pytest.mark.parametrize("shape", [0.0, 0.4, 3.0, 6.0, 25.0, 80.0])
def test_the_voigt_height_at_every_mix_of_widths(shape: float) -> None:
    coefficients = (0.0, 2.0, 0.0, 1.5, shape)
    height = igor.from_igor("Voigt", "p", coefficients).nodes[0].parameters["amplitude"].value
    want = _voigt(np.zeros(1), coefficients, 0.0)[0]
    assert height == pytest.approx(want, rel=2e-14)


def test_below_its_onset_the_double_exponential_peak_differs() -> None:
    case = CASES["dblexp_peak"]
    imported = igor.from_igor("dblexp_peak", "p", case.coefficients)
    below = np.array([0.0, 0.5])
    assert _curve(imported, below) == pytest.approx([case.coefficients[0]] * 2)
    assert np.all(case.curve(below, case.coefficients, 0.0) != case.coefficients[0])


def test_from_igor_never_returns_voigt_and_unmappable_shapes_name_the_reason() -> None:
    forbidden = {ModelType.VOIGT, ModelType.PSEUDO_VOIGT}
    mapped = {
        node.model_type
        for name, case in CASES.items()
        for node in igor.from_igor(name, "p", case.coefficients, x0=case.x0).nodes
    }
    assert not mapped & forbidden
    assert ModelType.TRUE_VOIGT in mapped
    for name in ("poly2D 3", "poly 5", "ExpModGauss", "ExpConvExp", "no_such_function"):
        with pytest.raises(igor.UnmappableIgorShape) as error:
            igor.from_igor(name, "p", (1.0, 2.0, 3.0))
        message = str(error.value)
        assert name in message
        assert error.value.reason in message
        # No reference to a tracker: a reader of the message cannot look one up.
        assert not re.search(r"#\d|\b[A-Za-z]+-\d|\bissue\b", message)


def test_each_new_line_shape_is_in_a_row_or_named_as_without_one() -> None:
    new = {
        "pci_approx",
        "exp_conv_exp",
        "exp_gaussian_left",
        "exp_conv_exp_step",
        "exp_gaussian_step",
        "hill",
        "logarithmic",
        "sinusoid",
        "gaussian2d_corr",
    }
    in_rows = {node.model_type.value for shape in igor.IGOR_SHAPES for node in shape.nodes}
    without = {kind.value for kind in igor.WITHOUT_COUNTERPART}
    assert new <= in_rows | without
    assert not in_rows & without


@pytest.mark.parametrize(
    ("name", "coefficients", "x0"),
    [
        ("gauss", (0.0, 1.0, 0.0), None),
        ("lor", (0.0, 1.0, 0.0, -1.0), None),
        ("Voigt", (0.0, 1.0, 0.0, -1.0, 0.5), None),
        ("exp_XOffset", (0.0, 1.0, 0.0), 1.0),
        ("exp_XOffset", (0.0, 1.0, 1e-4), 1.0),
        ("exp_XOffset", (0.0, 1.0, 2.0), None),
        ("gauss", (0.0, 1.0, 0.0, 1.0), 1.0),
        ("dblexp_peak", (0.0, 1.0, 2.0, 2.0, 0.0), None),
        ("power", (0.0, 1.0, 0.0), None),
        ("gauss2D", (0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0), None),
        ("gauss2D", (0.3, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0), None),
        ("line", (float("nan"), 1.0), None),
    ],
)
def test_coefficients_without_a_curve_are_refused(
    name: str,
    coefficients: tuple[float, ...],
    x0: float | None,
) -> None:
    with pytest.raises(igor.IgorMappingError):
        igor.from_igor(name, "p", coefficients, x0=x0)


def test_a_fitted_value_the_function_has_no_place_for_is_refused() -> None:
    values = _values(igor.from_igor("log", "p", (0.3, 1.7)))
    values["p.x_off"] = 0.5
    with pytest.raises(igor.IgorMappingError, match="x_off"):
        igor.to_igor("log", "p", values)


def test_the_wave_of_the_two_dimensional_gaussian_alternates_centre_and_width() -> None:
    wave = (0.0, 2.0, 0.5, 1.1, 1.2, 0.8, -0.6)
    values = _values(igor.from_igor("gauss2D", "p", wave))
    assert values == {
        "p.amplitude": 2.0,
        "p.center_x": 0.5,
        "p.center_y": 1.2,
        "p.sigma_x": 1.1,
        "p.sigma_y": 0.8,
        "p.rho": -0.6,
    }
    assert igor.to_igor("gauss2D", "p", values).coefficients == wave


@pytest.mark.parametrize("unknown", [None, float("nan"), float("inf")])
def test_an_unknown_variance_stays_unknown(unknown: float | None) -> None:
    imported = igor.from_igor("gauss", "p", (0.4, 2.5, 1.3, 1.7))
    back = igor.to_igor(
        "gauss",
        "p",
        _values(imported),
        covariance=[[1.0, 0.0], [0.0, unknown]],
        param_order=["p.amplitude", "p.center"],
        held=("p.sigma", "p_offset.c"),
    )
    assert back.covariance is not None
    assert back.covariance[1, 1] == 1.0
    # The row and the column of the centre, x0, and nothing else.
    lost = np.zeros((4, 4), dtype=bool)
    lost[2, :] = lost[:, 2] = True
    assert np.array_equal(np.isnan(back.covariance), lost)
    assert np.all(np.isfinite(back.covariance[~lost]))


@pytest.mark.parametrize("unknown", [None, float("nan"), float("-inf")])
def test_an_unknown_covariance_of_two_known_variances_stays_unknown(
    unknown: float | None,
) -> None:
    imported = igor.from_igor("gauss", "p", (0.4, 2.5, 1.3, 1.7))
    back = igor.to_igor(
        "gauss",
        "p",
        _values(imported),
        covariance=[[1.0, unknown], [unknown, 4.0]],
        param_order=["p.amplitude", "p.center"],
        held=("p.sigma", "p_offset.c"),
    )
    assert back.covariance is not None
    lost = np.zeros((4, 4), dtype=bool)
    lost[1, 2] = lost[2, 1] = True  # A with x0
    assert np.array_equal(np.isnan(back.covariance), lost)
    assert (back.covariance[1, 1], back.covariance[2, 2]) == (1.0, 4.0)


def test_a_parameter_the_covariance_does_not_name_is_unknown_unless_held() -> None:
    imported = igor.from_igor("gauss", "p", (0.4, 2.5, 1.3, 1.7))
    values = _values(imported)
    covariance = [[1.0, 0.0], [0.0, 4.0]]
    order = ["p.amplitude", "p.center"]
    silent = igor.to_igor("gauss", "p", values, covariance=covariance, param_order=order)
    assert silent.covariance is not None
    assert np.isnan(np.diag(silent.covariance)).tolist() == [True, False, False, True]
    told = igor.to_igor(
        "gauss",
        "p",
        values,
        covariance=covariance,
        param_order=order,
        held=("p.sigma", "p_offset.c"),
    )
    assert told.covariance is not None
    assert np.diag(told.covariance).tolist() == [0.0, 1.0, 4.0, 0.0]
    with pytest.raises(igor.IgorMappingError, match=r"p\.center"):
        igor.to_igor(
            "gauss",
            "p",
            values,
            covariance=covariance,
            param_order=order,
            held=("p.center",),
        )


@pytest.mark.parametrize("held", ["p.sigma", ("p.sigm",), ("sigma",)])
def test_a_held_name_that_is_no_parameter_is_refused(held: str | tuple[str, ...]) -> None:
    values = _values(igor.from_igor("gauss", "p", (0.4, 2.5, 1.3, 1.7)))
    with pytest.raises(igor.IgorMappingError, match="held"):
        igor.to_igor(
            "gauss",
            "p",
            values,
            covariance=[[1.0, 0.0], [0.0, 4.0]],
            param_order=["p.amplitude", "p.center"],
            held=held,
        )


def test_held_may_name_other_nodes_and_parameters_without_a_coefficient() -> None:
    values = _values(igor.from_igor("poly 3", "p", (1.2, -0.7, 0.09)))
    del values["p.x0"]
    values["other.center"] = 1.0
    back = igor.to_igor(
        "poly 3",
        "p",
        values,
        covariance=np.eye(3),
        param_order=["p.c0", "p.c1", "p.c2"],
        held=("p.x0", "other.center"),
    )
    assert back.covariance is not None
    assert np.array_equal(back.covariance, np.eye(3))


def test_a_tied_parameter_gets_no_error_of_zero() -> None:
    def curve(x: Array, y0: float, a1: float, x1: float, b: float, a2: float, x2: float) -> Array:
        return y0 + a1 / ((x - x1) ** 2 + b) + a2 / ((x - x2) ** 2 + b)

    x = np.linspace(-6.0, 9.0, 120)
    truth = (0.2, 4.0, -1.0, 1.5, 2.5, 3.0)
    y = curve(x, *truth) + np.random.default_rng(3).normal(0.0, 0.02, x.size)
    want, want_cov = curve_fit(curve, x, y, p0=truth, xtol=1e-12, ftol=1e-12)
    errors = np.sqrt(np.diag(want_cov))
    first = igor.from_igor("lor", "a", (0.2, 4.0, -1.0, 1.5))
    second = igor.from_igor("lor", "b", (0.0, 2.5, 3.0, 1.5))
    nodes = [*first.nodes, second.nodes[0], constant("b_offset", c=0.0, c_vary=False)]
    graph = compose(nodes).build()
    tied = graph.model_dump() | {
        "expr_edges": [{"target_node": "b", "target_param": "sigma", "expression": "a.sigma"}],
    }
    result = fit(FitGraph.model_validate(tied), MeasurementData(x=x, y=y))

    def back(peak: str) -> igor.IgorCoefficients:
        return igor.to_igor(
            "lor",
            peak,
            {k: v.value for k, v in result.params.items()},
            covariance=result.covariance,
            param_order=result.covariance_param_order,
            held=("b_offset.c",),
        )

    source, target = back("a"), back("b")
    assert source.coefficients == pytest.approx(tuple(want[:4]), rel=1e-6)
    assert source.covariance is not None
    assert np.sqrt(np.diag(source.covariance)) == pytest.approx(errors[:4], rel=1e-4)
    # A and B of the second peak depend on the tied width: unknown, not exact.
    assert target.covariance is not None
    found = np.sqrt(np.diag(target.covariance))
    assert np.isnan(found).tolist() == [False, True, False, True]
    assert found[0] == 0.0
    assert found[2] == pytest.approx(errors[5], rel=1e-4)


def test_a_shared_width_keeps_the_errors_of_both_functions() -> None:
    def curve(x: Array, y0: float, a1: float, x1: float, b: float, a2: float, x2: float) -> Array:
        return y0 + a1 / ((x - x1) ** 2 + b) + a2 / ((x - x2) ** 2 + b)

    x = np.linspace(-6.0, 9.0, 120)
    truth = (0.2, 4.0, -1.0, 1.5, 2.5, 3.0)
    y = curve(x, *truth) + np.random.default_rng(3).normal(0.0, 0.02, x.size)
    want, want_cov = curve_fit(curve, x, y, p0=truth, xtol=1e-12, ftol=1e-12)
    first = igor.from_igor("lor", "a", (0.2, 4.0, -1.0, 1.5))
    second = igor.from_igor("lor", "b", (0.0, 2.5, 3.0, 1.5))
    graph = compose([*first.nodes, second.nodes[0]]).build().model_dump()
    for node in graph["nodes"]:
        if node["id"] in {"a", "b"}:
            graph["parameters"] = {"width": node["parameters"].pop("sigma")}
            node["shared"] = {"sigma": "width"}
    result = fit(FitGraph.model_validate(graph), MeasurementData(x=x, y=y))
    values = {name: p.value for name, p in result.params.items()} | {"b_offset.c": 0.0}

    # Under the name of the shared parameter alone, the width of the function is missing.
    with pytest.raises(igor.IgorMappingError, match=r"needs a value for a\.sigma"):
        igor.to_igor("lor", "a", values)

    places = {"a": [0, 1, 2, 3], "b": [4, 5, 3]}
    for peak, expected in places.items():
        name = f"{peak}.sigma"
        back = igor.to_igor(
            "lor",
            peak,
            values | {name: values["width"]},
            covariance=result.covariance,
            param_order=[name if p == "width" else p for p in result.covariance_param_order or []],
            held=("b_offset.c",),
        )
        own = [0, 1, 2, 3] if peak == "a" else [1, 2, 3]
        assert np.array(back.coefficients)[own] == pytest.approx(want[expected], rel=1e-6)
        assert back.covariance is not None
        errors = np.sqrt(np.diag(want_cov))
        assert back.covariance[np.ix_(own, own)] == pytest.approx(
            want_cov[np.ix_(expected, expected)],
            rel=1e-4,
            abs=1e-4 * float(errors[expected].min()) ** 2,
        )


def test_a_shared_shift_without_a_coefficient_is_not_taken_as_zero() -> None:
    x = np.linspace(1.0, 20.0, 80)
    graph = compose(list(igor.from_igor("log", "p", (1.0, 2.0)).nodes)).build().model_dump()
    node = next(node for node in graph["nodes"] if node["id"] == "p")
    held = node["parameters"].pop("x_off")
    node["shared"] = {"x_off": "shift"}
    data = MeasurementData(x=x, y=1.0 + 2.0 * np.log10(x + 0.5))

    def values(**shift: float | bool) -> dict[str, float]:
        graph["parameters"] = {"shift": held | shift}
        result = fit(FitGraph.model_validate(graph), data)
        return {name: p.value for name, p in result.params.items()}

    free = values(value=0.1, min=-0.5, max=2.0, vary=True)
    assert free["shift"] == pytest.approx(0.5, rel=1e-6)
    with pytest.raises(igor.IgorMappingError, match=r"p\.x_off.*shared parameters shift"):
        igor.to_igor("log", "p", free)
    with pytest.raises(igor.IgorMappingError, match=r"p\.x_off: it must be 0"):
        igor.to_igor("log", "p", free | {"p.x_off": free["shift"]})
    # Held at 0 it is what the function means.
    zero = values()
    back = igor.to_igor("log", "p", zero | {"p.x_off": zero["shift"]})
    assert back.coefficients[1] == pytest.approx(zero["p.amplitude"] * math.log(10.0))


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_value_that_is_not_finite_is_refused_on_the_way_back(bad: float) -> None:
    values = _values(igor.from_igor("line", "p", (1.2, -0.7)))
    values["p.slope"] = bad
    with pytest.raises(igor.IgorMappingError, match=r"p\.slope"):
        igor.to_igor("line", "p", values)


def test_the_offset_polynomial_with_other_than_three_terms_names_the_reason() -> None:
    for name in ("poly_XOffset 1", "poly_XOffset 2", "poly_XOffset 4"):
        with pytest.raises(igor.UnmappableIgorShape, match="3 terms"):
            igor.from_igor(name, "p", (1.0, 2.0), x0=0.0)


def test_the_logarithm_keeps_the_start_amplitude_of_the_division() -> None:
    for b in np.random.default_rng(2).normal(0.0, 3.0, 200):
        logarithm = igor.log("p", a=0.0, b=float(b))[0]
        assert logarithm.parameters["amplitude"].value == float(b) / math.log(10.0)


@pytest.mark.parametrize("name", [n for n in _SHAPE_IDS if CASES[n].x.ndim == 1])
def test_a_fit_of_the_nodes_keeps_what_the_function_cannot_express(name: str) -> None:
    case = CASES[name]
    y = case.curve(case.x, case.coefficients, case.x0 or 0.0)
    start = [value * 1.01 for value in case.coefficients]
    imported = igor.from_igor(name, "p", start, x0=case.x0)
    result = fit(compose(list(imported.nodes)).build(), MeasurementData(x=case.x, y=y))
    back = igor.to_igor(
        name,
        "p",
        {k: v.value for k, v in result.params.items()},
        x0=case.x0,
    )
    assert back.coefficients == pytest.approx(case.coefficients, rel=1e-6, abs=1e-6)


def test_the_models_are_frozen_and_the_source_has_no_any() -> None:
    models = {
        name: model
        for name, model in vars(igor).items()
        if isinstance(model, type)
        and issubclass(model, BaseModel)
        and model.__module__ == igor.__name__
    }
    assert models.keys() >= {"NodeShape", "IgorShape", "IgorImport", "IgorCoefficients"}
    assert [
        name for name, model in models.items() if model.model_config.get("frozen") is not True
    ] == []
    source = Path(igor.__file__).read_text(encoding="utf-8")
    assert re.findall(r"\bAny\b", source) == []


def test_an_offset_constant_too_far_away_is_refused_on_the_way_back() -> None:
    values = {"p.A1": 1.0, "p.lam1": -2.0, "p_offset.c": 0.0}
    with pytest.raises(igor.IgorMappingError):
        igor.to_igor("exp_XOffset", "p", values, x0=500.0)


@pytest.mark.parametrize(
    ("name", "coefficients"),
    [("lor", (0.0, 1.0, 0.0, 1e-170)), ("lor", (0.0, 1.0, 0.0, 1e300))],
)
def test_values_beyond_the_range_of_a_float_name_the_function(
    name: str,
    coefficients: tuple[float, ...],
) -> None:
    with pytest.raises(igor.IgorMappingError, match=name):
        igor.from_igor(name, "p", coefficients)
