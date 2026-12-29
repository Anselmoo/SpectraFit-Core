"""The Python side of the baselines: settings, results, and what is refused.

The numbers are compared with another program in ``tests/oracles``.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import TypeAdapter, ValidationError
from spectrafit_core import _core
from spectrafit_core.baselines import (
    Airpls,
    Arpls,
    Asls,
    BaselineSpec,
    Modpoly,
    Morphological,
    RollingBall,
    Snip,
    baseline,
)
from spectrafit_core.exceptions import EngineError, ParseError, SpecError

ALL: list[BaselineSpec] = [
    Asls(),
    Airpls(),
    Arpls(),
    Modpoly(),
    Snip(half_window=30),
    RollingBall(half_window=30),
    Morphological(half_window=30),
]
IDS = [spec.method for spec in ALL]


def _spectrum() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A peak of height 10 on a slope with little noise; also the true baseline."""
    x = np.linspace(0.0, 10.0, 400)
    line = 5.0 + 0.2 * x
    peak = 10.0 * np.exp(-0.5 * ((x - 5.0) / 0.2) ** 2)
    return x, line + peak + np.random.default_rng(2).normal(0.0, 0.01, x.size), line


@pytest.mark.parametrize("spec", ALL, ids=IDS)
def test_every_method_goes_below_the_peak(spec: BaselineSpec) -> None:
    """The peak has a height of 10, and at most a tenth of it is left in the baseline."""
    _, y, line = _spectrum()
    found = baseline(y, spec)
    assert found.values.shape == y.shape
    assert found.values.dtype == np.float64
    assert np.abs(found.values - line).max() < 1.0
    direct = spec.method in {"snip", "rolling_ball", "morphological"}
    assert found.stop == ("direct" if direct else "converged")
    assert (found.fits == 0) == direct


@pytest.mark.parametrize("spec", ALL, ids=IDS)
def test_a_spec_survives_its_json(spec: BaselineSpec) -> None:
    adapter: TypeAdapter[BaselineSpec] = TypeAdapter(BaselineSpec)
    assert adapter.validate_json(spec.model_dump_json()) == spec


def test_the_end_of_the_fits_is_reported() -> None:
    _, y, _ = _spectrum()
    once = baseline(y, Arpls(max_iter=0))
    assert (once.fits, once.stop) == (1, "max_iterations")
    few = baseline(y, Modpoly(max_iter=3, tol=1e-15))
    assert (few.fits, few.stop) == (4, "max_iterations")
    flat = baseline(np.zeros(50), Airpls())
    assert (flat.fits, flat.stop) == (1, "no_points_below")


def test_a_smooth_curve_solves_its_dense_equations() -> None:
    """The first fit has weights of 1, so it is the ridge solution with second differences."""
    y = np.random.default_rng(4).normal(3.0, 1.0, 60)
    difference = np.diff(np.eye(60), 2, axis=0)
    expected = np.linalg.solve(np.eye(60) + 100.0 * difference.T @ difference, y)
    found = baseline(y, Arpls(lam=100.0, max_iter=0)).values
    np.testing.assert_allclose(found, expected, rtol=1e-12)


def test_a_polynomial_reads_the_axis() -> None:
    x = np.geomspace(1.0, 50.0, 80)
    y = 3.0 + 0.5 * x - 0.01 * x**2
    np.testing.assert_allclose(baseline(y, Modpoly(degree=2), x=x).values, y, rtol=1e-12)
    assert np.abs(baseline(y, Modpoly(degree=2)).values - y).max() > 0.01
    order = np.random.default_rng(0).permutation(80)
    mixed = baseline(y[order], Modpoly(degree=2), x=x[order]).values
    np.testing.assert_allclose(mixed, y[order], rtol=1e-12)


@pytest.mark.parametrize("spec", ALL, ids=IDS)
def test_a_value_that_is_not_finite_is_refused(spec: BaselineSpec) -> None:
    _, y, _ = _spectrum()
    y[17] = np.nan
    with pytest.raises(SpecError, match="index 17") as caught:
        baseline(y, spec)
    assert caught.value.kind == "non_finite_value"


@pytest.mark.parametrize("spec", [s for s in ALL if s.method != "modpoly"])
def test_an_axis_that_is_not_read_is_refused(spec: BaselineSpec) -> None:
    x, y, _ = _spectrum()
    with pytest.raises(SpecError, match="evenly spaced") as caught:
        baseline(y, spec, x=x)
    assert caught.value.kind == "invalid_option"


def test_shapes_that_do_not_fit_are_refused() -> None:
    x, y, _ = _spectrum()
    with pytest.raises(SpecError, match="399 points") as caught:
        baseline(y, Modpoly(), x=x[1:])
    assert caught.value.kind == "shape_mismatch"
    with pytest.raises(SpecError, match="at least 61 points"):
        baseline(y[:60], Snip(half_window=30))
    with pytest.raises(SpecError, match="different points"):
        baseline(y, Modpoly(degree=3), x=np.repeat([1.0, 2.0], 200))
    with pytest.raises(SpecError, match="one dimension"):
        baseline(y.reshape(2, -1), Asls())


def test_a_masked_point_is_refused() -> None:
    """A mask is not read, so an array with a masked point is an error; an empty mask is none."""
    x, y, _ = _spectrum()
    mask = np.zeros(y.size, dtype=np.bool_)
    empty = np.ma.MaskedArray(y, mask)
    assert np.array_equal(baseline(empty, Arpls()).values, baseline(y, Arpls()).values)
    mask[3] = True
    with pytest.raises(SpecError, match="y has masked points"):
        baseline(np.ma.MaskedArray(y, mask), Arpls())
    with pytest.raises(SpecError, match="x has masked points"):
        baseline(y, Modpoly(), x=np.ma.MaskedArray(x, mask))


def test_equations_that_cannot_be_solved_are_an_engine_error() -> None:
    _, y, _ = _spectrum()
    with pytest.raises(EngineError, match="lam"):
        baseline(y, Asls(lam=1e300))


@pytest.mark.parametrize(
    ("model", "settings"),
    [
        (Asls, {"p": 0.0}),
        (Asls, {"p": 1.0}),
        (Asls, {"lam": 0.0}),
        (Airpls, {"lam": float("inf")}),
        (Arpls, {"tol": 0.0}),
        (Arpls, {"p": 0.1}),
        (Modpoly, {"degree": -1}),
        (Modpoly, {"degree": 101}),
        (Modpoly, {"max_iter": -1}),
        (Snip, {"half_window": 0}),
        (RollingBall, {}),
    ],
)
def test_a_wrong_setting_is_refused(model: type, settings: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        model(**settings)


@pytest.mark.parametrize(
    ("spec", "error"),
    [
        ({"method": "asls", "lam": 1.0, "p": 2.0, "max_iter": 5, "tol": 0.1}, SpecError),
        ({"method": "airpls", "lam": -1.0, "max_iter": 5, "tol": 0.1}, SpecError),
        ({"method": "snip", "half_window": 0}, SpecError),
        ({"method": "snip", "half_window": 3, "lam": 1.0}, ParseError),
        ({"method": "snip"}, ParseError),
        ({"method": "other"}, ParseError),
        (["snip", 3], ParseError),
    ],
)
def test_the_engine_checks_the_settings_itself(spec: object, error: type[Exception]) -> None:
    _, y, _ = _spectrum()
    with pytest.raises(error):
        _core.baseline(None, y, json.dumps(spec))
