r"""A noise level estimated for each dataset without ``sigma``.

The scale of dataset $u$ is $\sqrt{\mathrm{rss}_u/r_u}$ with its redundancy $r_u$, the
points less their leverages. The references come from numpy: a weighted
linear fit repeated until the scales settle, and the unit of a dataset, which must not
matter.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from spectrafit_core import (
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    compose,
    fit,
    fit_fast,
    linear,
)
from spectrafit_core.exceptions import SpecError
from spectrafit_core.graph import ExprEdge
from spectrafit_core.multistart import fit_multistart

_LINE = compose([linear("l", slope=1.0, intercept=0.5)]).build()
_PER_DATASET = FitOptions(noise_scale="per_dataset")


def _line(n: int, size: float, seed: int, sigma: float | None = None) -> MeasurementData:
    x = np.linspace(-3.0, 3.0, n)
    y = 1.0 + 2.0 * x + size * np.random.default_rng(seed).standard_normal(n)
    errors = None if sigma is None else [sigma] * n
    return MeasurementData(x=x.tolist(), y=y.tolist(), sigma=errors)


type _Solution = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _settled(data: list[MeasurementData], level: np.ndarray) -> tuple[float, _Solution]:
    r"""The line and its noise levels from the start ``level``, with the restricted deviance.

    The deviance is $\sum_i (r_i^2/s_i^2 + \ln s_i^2) + \ln\det(J^T W J)$, the function the
    levels are stationary for.
    """
    x = [np.array(d.x, dtype=float).ravel() for d in data]
    y = [np.array(d.y) for d in data]
    given_sigma = np.array([d.sigma is not None for d in data])
    ends = np.cumsum([len(a) for a in x])[:-1]
    while True:
        design = np.vstack([np.c_[np.ones_like(a), a] / s for a, s in zip(x, level, strict=True)])
        target = np.concatenate([b / s for b, s in zip(y, level, strict=True)])
        covariance = np.linalg.inv(design.T @ design)
        at = covariance @ design.T @ target
        leverage = np.einsum("ij,jk,ik->i", design, covariance, design)
        spare = np.array([len(h) - h.sum() for h in np.split(leverage, ends)])
        rss = np.array([((b - at[0] - at[1] * a) ** 2).sum() for a, b in zip(x, y, strict=True)])
        new = np.where(given_sigma, level, np.sqrt(rss / spare))
        if np.allclose(new, level, rtol=1e-12, atol=0):
            each = [
                r / s**2 + 2 * len(a) * math.log(s) for a, r, s in zip(x, rss, new, strict=True)
            ]
            deviance = sum(each) - float(np.linalg.slogdet(covariance)[1])
            return deviance, (at, np.sqrt(np.diag(covariance)), new, spare)
        level = new


def _by_hand(data: list[MeasurementData]) -> _Solution:
    """Parameters, standard errors, noise levels and redundancies of a line, from numpy.

    Few points can have several sets of levels that settle. The starts are the spread of
    each dataset, and that with one of them 30 times smaller or larger; the solution with the
    lowest restricted deviance counts.
    """
    spread = np.array([np.std(d.y) if d.sigma is None else d.sigma[0] for d in data])
    starts = [spread]
    for i, d in enumerate(data):
        if d.sigma is None:
            steps = np.where(np.arange(len(data)) == i, 30.0, 1.0)
            starts += [spread * steps, spread / steps]
    return min((_settled(data, start) for start in starts), key=lambda found: found[0])[1]


def _scales(result: FitResult) -> list[float | None]:
    assert result.dataset_slices is not None
    return [piece.noise_scale for piece in result.dataset_slices]


@settings(max_examples=40, deadline=None)
@given(
    seed=st.integers(0, 2**20),
    sizes=st.lists(st.floats(0.01, 100.0), min_size=2, max_size=4),
    points=st.lists(st.integers(12, 40), min_size=4, max_size=4),
    first_has_sigma=st.booleans(),
)
@example(seed=8, sizes=[4.0, 1.0, 6.0], points=[9, 8, 8, 8], first_has_sigma=False)
@example(seed=8, sizes=[2.0, 1.0, 4.0], points=[9, 10, 8, 8], first_has_sigma=False)
def test_the_scales_are_those_of_a_fit_by_hand(
    seed: int,
    sizes: list[float],
    points: list[int],
    *,
    first_has_sigma: bool,
) -> None:
    """Values, standard errors, noise levels and redundancies, for any sizes of noise.

    The first example has two solutions. The second needs more than 100 passes to settle.
    Drawn datasets have 12 points or more: with fewer, the fit can end at the less likely of two
    solutions, as the documentation says.
    """
    data = [
        _line(n, size, seed + i, sigma=size if i == 0 and first_has_sigma else None)
        for i, (size, n) in enumerate(zip(sizes, points, strict=False))
    ]
    at, errors, level, spare = _by_hand(data)
    result = fit(_LINE, data, _PER_DATASET)
    assert result.success, result.message
    for key, value, error in zip(("l.intercept", "l.slope"), at, errors, strict=True):
        assert result.parameters[key].value == pytest.approx(value, abs=1e-3 * error)
        assert result.parameters[key].stderr == pytest.approx(error, rel=1e-4)
    assert result.dataset_slices is not None
    for i, piece in enumerate(result.dataset_slices):
        assert piece.redundancy == pytest.approx(spare[i], rel=1e-4)
        if data[i].sigma is None:
            assert piece.noise_scale == pytest.approx(level[i], rel=1e-4)
        else:
            assert piece.noise_scale is None
    total = sum(piece.redundancy or 0.0 for piece in result.dataset_slices)
    assert total == pytest.approx(sum(len(d.y) for d in data) - 2, abs=1e-9)


def _peaks(unit: float) -> FitGraph:
    """Peaks ``a`` and ``b`` with one centre and width, ``b`` on a background in ``unit``."""

    def peak(name: str, index: int, height: float) -> ModelNodeSpec:
        free = index == 0
        values = {
            "amplitude": Parameter(value=height),
            "center": Parameter(value=0.1, vary=free),
            "sigma": Parameter(value=1.1, min=1e-3, vary=free),
        }
        return ModelNodeSpec(
            id=name,
            model_type=ModelType.GAUSSIAN,
            dataset_index=index,
            parameters=values,
        )

    level = ModelNodeSpec(
        id="c",
        model_type=ModelType.CONSTANT,
        dataset_index=1,
        parameters={"c": Parameter(value=0.8 * unit)},
    )
    ties = [
        ExprEdge(target_node="b", target_param=name, expression=f"a.{name}")
        for name in ("center", "sigma")
    ]
    return FitGraph(nodes=[peak("a", 0, 9.0), peak("b", 1, 9.0 * unit), level], expr_edges=ties)


def _spectra(
    unit: float,
    n: int = 20,
    sigma: float | None = 0.3,
    seed: int = 3,
) -> list[MeasurementData]:
    rng = np.random.default_rng(seed)
    first, second = np.linspace(-4.0, 4.0, 60), np.linspace(-4.0, 4.0, n)
    a = 10 * np.exp(-0.5 * first**2) + 0.3 * rng.standard_normal(60)
    b = unit * (10 * np.exp(-0.5 * second**2) + 1 + 0.5 * rng.standard_normal(n))
    errors = None if sigma is None else [sigma] * 60
    return [
        MeasurementData(x=first.tolist(), y=a.tolist(), sigma=errors, label="first"),
        MeasurementData(x=second.tolist(), y=b.tolist()),
    ]


@settings(max_examples=25, deadline=None)
@given(
    exponent=st.floats(-6.0, 6.0),
    seed=st.integers(0, 1000),
    with_sigma=st.booleans(),
)
def test_the_unit_of_a_dataset_does_not_matter(
    exponent: float,
    seed: int,
    *,
    with_sigma: bool,
) -> None:
    """The shared parameters keep value and standard error, the others scale with the unit."""
    unit, sigma = 10.0**exponent, 0.3 if with_sigma else None
    one = fit(_peaks(1.0), _spectra(1.0, sigma=sigma, seed=seed), _PER_DATASET)
    other = fit(_peaks(unit), _spectra(unit, sigma=sigma, seed=seed), _PER_DATASET)
    assert one.success, one.message
    assert other.success, other.message
    for key in one.covariance_param_order or []:
        factor = unit if key in ("b.amplitude", "c.c") else 1.0
        before, after = one.parameters[key], other.parameters[key]
        assert before.stderr is not None
        assert after.stderr is not None
        assert after.value / factor == pytest.approx(before.value, abs=1e-3 * before.stderr)
        assert after.stderr / factor == pytest.approx(before.stderr, rel=1e-4)


@pytest.mark.parametrize("entry", ["fit", "fit_fast", "fit_multistart"])
def test_every_entry_point_estimates_the_scale(entry: str) -> None:
    """They give one result; ``fit_fast`` drops the slices and with them the noise levels."""
    data = [_line(20, 0.1, 1, sigma=0.1), _line(15, 4.0, 2)]
    reference = fit(_LINE, data)
    match entry:
        case "fit":
            result = reference
        case "fit_fast":
            result, _ = fit_fast(_LINE, data)
        case _:
            row = fit_multistart(_LINE, [[0.5, 1.0]], data).rows[0]
            assert isinstance(row, FitResult)
            result = row
    assert result.noise_model == "partial_sigma_scaled"
    assert result.aic == reference.aic
    assert result.parameters["l.slope"].stderr == reference.parameters["l.slope"].stderr
    if entry == "fit_fast":
        assert result.dataset_slices is None
    else:
        assert _scales(result)[0] is None
        assert _scales(result)[1] == pytest.approx(4.0, rel=0.5)


def test_chi2_describes_the_datasets_with_sigma() -> None:
    r"""$\chi^2$ and its reduced value leave out the dataset whose noise is estimated."""
    data = [_line(20, 0.1, 1, sigma=0.1), _line(15, 4.0, 2)]
    result = fit(_LINE, data)
    assert result.dataset_slices is not None
    first, second = result.dataset_slices
    assert first.rss is not None
    assert first.redundancy is not None
    assert second.rss is not None
    assert result.chi2 == pytest.approx(first.rss / 0.1**2, rel=1e-12)
    assert result.reduced_chi2 == pytest.approx(result.chi2 / first.redundancy, rel=1e-12)
    assert second.chi2 == pytest.approx(second.redundancy, rel=1e-5)
    deviance = result.chi2 + 15 * math.log(second.rss / 15)
    assert result.aic == pytest.approx(deviance + 4, rel=1e-12)
    assert result.bic == pytest.approx(deviance + 2 * math.log(35), rel=1e-12)


def test_without_sigma_the_option_decides() -> None:
    """One common noise level by default, one for each dataset on request."""
    data = [_line(20, 0.1, 1), _line(15, 4.0, 2)]
    common, each = fit(_LINE, data), fit(_LINE, data, _PER_DATASET)
    assert (common.noise_model, each.noise_model) == ("scale_from_residuals", "scale_per_dataset")
    assert _scales(common) == [None, None]
    assert each.chi2 == each.rss
    narrow, wide = each.parameters["l.slope"].stderr, common.parameters["l.slope"].stderr
    assert narrow is not None
    assert wide is not None
    assert narrow < 0.1 * wide
    with pytest.raises(ValidationError, match="noise_scale"):
        FitOptions.model_validate({"noise_scale": "each"})


def test_a_scale_that_cannot_be_estimated_is_a_typed_error() -> None:
    """Too few spare points and an exact fit have their own kinds."""
    with pytest.raises(SpecError, match=r"dataset 1: .* spare points") as caught:
        fit(_peaks(1.0), _spectra(1.0, n=4))
    assert caught.value.kind == "too_few_spare_points"
    exact = _line(20, 0.0, 1)
    with pytest.raises(SpecError, match=r"dataset 0: .* exactly") as caught:
        fit(_LINE, [exact, _line(20, 0.1, 1, sigma=0.1)])
    assert caught.value.kind == "exact_fit"


def test_few_spare_points_warn_with_the_parameters_of_the_dataset() -> None:
    """The warning names what acts on the dataset, through ties too."""
    result = fit(_peaks(1.0), _spectra(1.0, n=8))
    (warning,) = result.warnings
    assert warning.kind == "noise_scale_uncertain"
    assert warning.parameters == ("a.center", "a.sigma", "b.amplitude", "c.c")
    assert "dataset 1" in warning.message
    assert result.success


def test_explain_tells_an_estimate_from_a_measurement_error() -> None:
    """It says what the reduced chi-squared covers and which noise levels are estimates."""
    mixed = fit(_peaks(1.0), _spectra(1.0)).explain()
    assert "over the datasets with sigma" in mixed
    assert "estimated from the residuals: " in mixed
    assert "for dataset 1" in mixed
    each = fit(_peaks(1.0), _spectra(1.0, sigma=None), _PER_DATASET).explain()
    assert "No goodness-of-fit verdict" in each
    assert "for dataset 0, " in each
    given_sigma = fit(_LINE, _line(20, 0.1, 1, sigma=0.1)).explain()
    assert "Noise level" not in given_sigma


def test_a_result_with_scales_survives_storage() -> None:
    """Round trip, and no ``rss`` guessed from a weighted ``chi2``."""
    result = fit(_peaks(1.0), _spectra(1.0))
    stored = result.model_dump(mode="json")
    assert FitResult.model_validate(stored).model_dump(mode="json") == stored
    del stored["rss"]
    assert math.isnan(FitResult.model_validate(stored).rss)


def _level(index: int) -> ModelNodeSpec:
    """A constant that acts on one dataset only."""
    return ModelNodeSpec(
        id=f"k{index}",
        model_type=ModelType.CONSTANT,
        dataset_index=index,
        parameters={"c": Parameter(value=0.5)},
    )


_GIVEN = MeasurementData(x=[0, 1, 2, 3], y=[-1, 1, -1, 1], sigma=[1.0] * 4)


def test_exactly_two_spare_points_are_enough() -> None:
    """Rounding of the leverages does not turn 2 into a refusal or a smaller number."""
    data = [_GIVEN, MeasurementData(x=[0, 1, 2], y=[-1, 0, 1])]
    result = fit(FitGraph(nodes=[_level(0), _level(1)]), data)
    assert result.success
    assert _scales(result)[1] == pytest.approx(1.0, rel=1e-6)
    (warning,) = result.warnings
    assert "dataset 1 (2.0)" in warning.message


@pytest.mark.parametrize("step", [2.0**-17, 2.0**-24])
def test_two_spare_points_are_enough_on_a_narrow_range_far_from_zero(step: float) -> None:
    """Nearly dependent columns: the line still takes two of four points."""
    line = ModelNodeSpec(
        id="l",
        model_type=ModelType.LINEAR,
        dataset_index=1,
        parameters={"slope": Parameter(value=0.0), "intercept": Parameter(value=0.0)},
    )
    narrow = MeasurementData(x=[1 + i * step for i in range(4)], y=[1, -1, -1, 1])
    result = fit(FitGraph(nodes=[_level(0), line]), [_GIVEN, narrow])
    assert result.dataset_slices is not None
    assert result.dataset_slices[1].redundancy == pytest.approx(2.0, abs=1e-12)


@pytest.mark.parametrize("entry", ["fit", "fit_fast", "fit_multistart"])
def test_a_scale_that_cannot_be_computed_leaves_no_errors(entry: str) -> None:
    """Residuals that overflow: no success, no standard error and no covariance."""
    graph = FitGraph(nodes=[_level(0)])
    data = [_GIVEN, MeasurementData(x=[0, 1, 2, 3], y=[-1e155, 1e155, -1e155, 1e155])]
    match entry:
        case "fit":
            result = fit(graph, data)
        case "fit_fast":
            result, _ = fit_fast(graph, data)
        case _:
            row = fit_multistart(graph, [[0.5]], data).rows[0]
            assert isinstance(row, FitResult)
            result = row
    assert not result.success
    assert result.covariance is None
    assert result.parameters["k0.c"].stderr is None
    assert result.message.startswith("noise_scale_not_computable")
