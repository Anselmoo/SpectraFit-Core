r"""One robust scale for each source of noise in an ``irls`` fit.

A point is weighted by its residual in units of the noise: $r/(\sigma s)$ with $\sigma$, where $s$ is one
robust scale over all datasets with $\sigma$, and $r/s_d$ without, where $s_d$ is the scale of dataset
$d$. The reference is an M-estimator of a linear model written with numpy from the
estimating equations, which shares no code with the engine.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pytest
from spectrafit_core import (
    FitGraph,
    FitOptions,
    FitResult,
    GlobalFitGraph,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    constant,
    describe,
    fit,
    fit_fast,
)
from spectrafit_core.exceptions import SpecError
from spectrafit_core.multistart import fit_multistart

_LOSSES = ("huber", "bisquare", "cauchy")
_CASES = ("sigma", "mixed", "none")
_MAD = 0.6745


def _options(loss: str, case: str = "mixed") -> FitOptions:
    """Ask for a scale per dataset where it is not the default: without any errors."""
    scale = "per_dataset" if case == "none" else "common"
    return FitOptions(solver=f"irls:{loss}", noise_scale=scale)


# The reference: a line through three datasets, the last two with an offset of their own.

_LINE = FitGraph(
    nodes=[
        ModelNodeSpec(
            id="l",
            model_type=ModelType.LINEAR,
            parameters={"slope": Parameter(value=1.0), "intercept": Parameter(value=0.5)},
        ),
        *(
            ModelNodeSpec(
                id=f"c{d}",
                model_type=ModelType.CONSTANT,
                dataset_index=d,
                parameters={"c": Parameter(value=0.1)},
            )
            for d in (1, 2)
        ),
    ],
)
_KEYS = ("l.slope", "l.intercept", "c1.c", "c2.c")


class _Problem(NamedTuple):
    data: list[MeasurementData]
    design: np.ndarray
    y: np.ndarray
    #: The given error of each point, NaN without.
    sigma: np.ndarray
    #: The dataset of each point.
    of: np.ndarray


def _lines(case: str, seed: int) -> _Problem:
    """Three datasets with noise of 0.2, 6 and 0.7, outliers in each, and errors that differ by point."""
    rng = np.random.default_rng(seed)
    points, levels, given = (40, 30, 36), (0.2, 6.0, 0.7), {"sigma": 3, "mixed": 2, "none": 0}[case]
    data, design, sigma = [], [], []
    for d, (n, level) in enumerate(zip(points, levels, strict=True)):
        x = np.linspace(-3.0, 3.0, n)
        errors = level * np.exp(rng.uniform(-1.0, 1.0, n)) if d < given else np.full(n, level)
        y = 1.0 + 2.0 * x + 0.7 * d + errors * rng.standard_normal(n)
        y[3::11] += 12.0 * errors[3::11]
        stated = errors.tolist() if d < given else None
        data.append(MeasurementData(x=x.tolist(), y=y.tolist(), sigma=stated))
        design.append(np.c_[x, np.ones(n), np.full(n, d == 1.0), np.full(n, d == 2.0)])
        sigma.append(errors if d < given else np.full(n, np.nan))
    return _Problem(
        data,
        np.vstack(design),
        np.concatenate([d.y for d in data]),
        np.concatenate(sigma),
        np.repeat(np.arange(3), points),
    )


def _weight(loss: str, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""The weight $\psi(u)/u$ and $\psi'(u)$."""
    match loss:
        case "huber":
            inside = np.abs(u) <= 1.345
            return np.where(inside, 1.0, 1.345 / np.maximum(np.abs(u), 1.345)), inside.astype(float)
        case "bisquare":
            t = np.minimum((u / 4.685) ** 2, 1.0)
            return (1 - t) ** 2, (1 - t) * (1 - 5 * t)
        case _:
            t = (u / 2.385) ** 2
            return 1 / (1 + t), (1 - t) / (1 + t) ** 2


class _Noise(NamedTuple):
    #: What the residual of each point is divided by in the fit.
    level: np.ndarray
    #: The standardised residual the weight is taken at.
    u: np.ndarray
    #: The spare points of each dataset.
    spare: np.ndarray
    scales: list[float]


def _noise(p: _Problem, residuals: np.ndarray, level: np.ndarray) -> _Noise:
    """The scales of ``residuals`` of a fit at the noise levels ``level``."""
    scaled = p.design / level[:, None]
    leverage = np.einsum("ij,ij->i", scaled @ np.linalg.inv(scaled.T @ scaled), scaled)
    n, new, u, scales = np.bincount(p.of), level.copy(), np.empty_like(level), []
    spare = n - np.bincount(p.of, leverage)
    given = ~np.isnan(p.sigma)
    if given.any():
        z = residuals[given] / p.sigma[given]
        u[given] = z / (np.median(np.abs(z)) / _MAD)
    for d in range(3):
        here = p.of == d
        if not given[here].any():
            size = np.median(np.abs(residuals[here])) / _MAD * np.sqrt(n[d] / spare[d])
            new[here], u[here] = size, residuals[here] / size
            scales.append(float(size))
    return _Noise(new, u, spare, scales)


def _errors(p: _Problem, noise: _Noise, loss: str) -> np.ndarray:
    r"""The standard errors: $(J^T W T^{-2} J)^{-1}$ with $\sigma$ everywhere, else $A^{-1} B A^{-1}$.

    A point with $\sigma$ counts in $A$ and $B$ with its weight over the mean weight of such points.
    """
    weight, slope = _weight(loss, noise.u)
    square = noise.level**-2.0
    given = ~np.isnan(p.sigma)
    if given.all():
        return np.sqrt(np.diag(np.linalg.inv((p.design.T * weight * square) @ p.design)))
    a, b = np.empty_like(square), np.empty_like(square)
    sources = [(given, given.sum())] if given.any() else []
    sources += [(p.of == d, noise.spare[d]) for d in range(3) if not given[p.of == d].any()]
    for here, divisor in sources:
        n = here.sum()
        taken = n - sum(noise.spare[d] for d in np.unique(p.of[here]))
        mean = slope[here].mean()
        k = 1 + taken / n * slope[here].var() / mean**2
        a[here] = mean
        b[here] = k**2 * ((weight * noise.u)[here] ** 2).sum() / divisor
    if given.any():
        square[given] *= weight[given] / weight[given].mean()
    outer = np.linalg.inv((p.design.T * a * square) @ p.design)
    return np.sqrt(np.diag(outer @ (p.design.T * b * square) @ p.design @ outer))


def _m_estimate(p: _Problem, loss: str) -> tuple[np.ndarray, np.ndarray, _Noise]:
    """Values, standard errors and noise at the solution of the estimating equations."""
    spread = np.array([np.std(d.y) for d in p.data])[p.of]
    level = np.where(np.isnan(p.sigma), spread, p.sigma)
    weight = np.ones_like(level)
    for _ in range(3000):
        root = np.sqrt(weight) / level
        at = np.linalg.lstsq(p.design * root[:, None], p.y * root, rcond=None)[0]
        noise = _noise(p, p.y - p.design @ at, level)
        new = _weight(loss, noise.u)[0]
        moved = max(np.abs(new - weight).max(), np.abs(noise.level / level - 1).max())
        weight, level = new, noise.level
        if moved < 1e-13:
            return at, _errors(p, noise, loss), noise
    pytest.fail("the reference does not settle")


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("loss", _LOSSES)
def test_values_and_errors_are_those_of_an_independent_m_estimator(
    loss: str,
    case: str,
    seed: int,
) -> None:
    """For errors on every dataset, on two of three and on none."""
    problem = _lines(case, seed)
    at, errors, noise = _m_estimate(problem, loss)
    result = fit(_LINE, problem.data, _options(loss, case))
    assert result.success, result.message
    for key, value, error in zip(_KEYS, at, errors, strict=True):
        assert result.parameters[key].value == pytest.approx(value, abs=1e-3 * error)
        assert result.parameters[key].stderr == pytest.approx(error, rel=1e-3)
    assert result.dataset_slices is not None
    found = [s.noise_scale for s in result.dataset_slices if s.noise_scale is not None]
    assert found == pytest.approx(noise.scales, rel=1e-4)
    if case != "sigma":
        assert [s.redundancy for s in result.dataset_slices] == pytest.approx(noise.spare, rel=1e-4)


@pytest.mark.parametrize("case", ["mixed", "none"])
@pytest.mark.parametrize("loss", _LOSSES)
def test_scales_and_errors_belong_to_the_reported_residuals(loss: str, case: str) -> None:
    """They follow from the residuals of the result to rounding, not from those of the pass before."""
    problem = _lines(case, 5)
    result = fit(_LINE, problem.data, _options(loss, case))
    assert result.dataset_slices is not None
    spare = np.array([s.redundancy for s in result.dataset_slices])
    scales = [s.noise_scale or np.nan for s in result.dataset_slices]
    residuals = np.array(result.residuals)
    level = np.where(np.isnan(problem.sigma), np.array(scales)[problem.of], problem.sigma)
    for d, scale in enumerate(scales):
        if not np.isnan(scale):
            r = residuals[problem.of == d]
            want = np.median(np.abs(r)) / _MAD * np.sqrt(r.size / spare[d])
            assert scale == pytest.approx(want, rel=1e-13)
    given = ~np.isnan(problem.sigma)
    u = residuals / level
    if given.any():
        u[given] /= np.median(np.abs(u[given])) / _MAD
    errors = _errors(problem, _Noise(level, u, spare, []), loss)
    for key, error in zip(_KEYS, errors, strict=True):
        assert result.parameters[key].stderr == pytest.approx(error, rel=1e-9)


# Two peaks with a common centre and width, in units of their own.


def _peaks(units: tuple[float, float]) -> FitGraph:
    def of_dataset(d: int, unit: float) -> list[ModelNodeSpec]:
        peak = ModelNodeSpec(
            id=f"p{d}",
            model_type=ModelType.GAUSSIAN,
            dataset_index=d,
            shared={"center": "x0", "sigma": "width"},
            parameters={"amplitude": Parameter(value=2.0 * unit)},
        )
        level = ModelNodeSpec(
            id=f"c{d}",
            model_type=ModelType.CONSTANT,
            dataset_index=d,
            parameters={"c": Parameter(value=0.1 * unit)},
        )
        return [peak, level]

    return FitGraph(
        nodes=of_dataset(0, units[0]) + of_dataset(1, units[1]),
        parameters={"x0": Parameter(value=0.2), "width": Parameter(value=1.2, min=1e-3)},
    )


def _spectra(
    case: str,
    units: tuple[float, float] = (1.0, 1.0),
    points: int = 60,
    seed: int = 4,
) -> list[MeasurementData]:
    """Peaks at 0 and 0.15 with noise of 0.05 and 0.2 and outliers on one side."""
    rng = np.random.default_rng(seed)
    data = []
    settings = zip((60, points), (0.0, 0.15), (0.05, 0.2), units, strict=True)
    for d, (n, center, level, unit) in enumerate(settings):
        x = np.linspace(-4.0, 4.0, n)
        y = 3.0 * np.exp(-0.5 * (x - center) ** 2) + 0.4 + level * rng.standard_normal(n)
        y[5::12] += 10 * level
        stated = {"sigma": True, "mixed": d == 0, "none": False}[case]
        errors = np.where(np.arange(n) % 3, level, 1.5 * level) * unit
        data.append(
            MeasurementData(
                x=x.tolist(),
                y=(unit * y).tolist(),
                sigma=errors.tolist() if stated else None,
            ),
        )
    return data


@pytest.mark.parametrize("unit", [1e3, 1e-3])
@pytest.mark.parametrize("rescaled", [0, 1])
@pytest.mark.parametrize("case", _CASES)
@pytest.mark.parametrize("loss", _LOSSES)
def test_the_unit_of_a_dataset_does_not_matter(
    loss: str,
    case: str,
    rescaled: int,
    unit: float,
) -> None:
    """Every parameter keeps value and error, those of the rescaled dataset in its own unit."""
    units = (unit, 1.0) if rescaled == 0 else (1.0, unit)
    one = fit(_peaks((1.0, 1.0)), _spectra(case), _options(loss, case))
    other = fit(_peaks(units), _spectra(case, units), _options(loss, case))
    assert one.success, one.message
    assert other.success, other.message
    for key in one.covariance_param_order or []:
        own = key.startswith((f"p{rescaled}.", f"c{rescaled}."))
        factor = unit if own else 1.0
        before, after = one.parameters[key], other.parameters[key]
        assert before.stderr is not None
        assert after.stderr is not None
        assert after.value / factor == pytest.approx(before.value, abs=1e-6 * before.stderr)
        assert after.stderr / factor == pytest.approx(before.stderr, rel=1e-6)


@pytest.mark.parametrize("loss", _LOSSES)
def test_a_common_factor_of_all_errors_leaves_the_weights_alone(loss: str) -> None:
    r"""$\sigma \to c\,\sigma$ keeps the values and multiplies the standard errors by $c$."""
    data = _spectra("sigma")
    wide = [d.model_copy(update={"sigma": [7.0 * s for s in d.sigma or []]}) for d in data]
    one, other = (fit(_peaks((1.0, 1.0)), d, _options(loss)) for d in (data, wide))
    for key in one.covariance_param_order or []:
        before, after = one.parameters[key], other.parameters[key]
        assert before.stderr is not None
        assert after.value == pytest.approx(before.value, abs=1e-6 * before.stderr)
        assert after.stderr == pytest.approx(7.0 * before.stderr, rel=1e-6)


@pytest.mark.parametrize("entry", ["fit", "fit_fast", "fit_multistart"])
@pytest.mark.parametrize(
    ("case", "key"),
    [("sigma", "known_sigma"), ("mixed", "partial_sigma_scaled"), ("none", "scale_per_dataset")],
)
def test_every_entry_point_has_the_same_noise_model(case: str, key: str, entry: str) -> None:
    """And ``describe`` foretells it; a derived quantity takes its error from the same covariance."""
    graph, data, options = _peaks((1.0, 1.0)), _spectra(case), _options("huber", case)
    graph = graph.model_copy(update={"derived": {"ratio": "p0.amplitude / p1.amplitude"}})
    reference = fit(graph, data, options)
    start = [p.value for p in _start(graph, reference)]
    match entry:
        case "fit":
            result = reference
        case "fit_fast":
            result, _ = fit_fast(graph, data, options)
        case _:
            row = fit_multistart(graph, [start], data, options).rows[0]
            assert isinstance(row, FitResult)
            result = row
    has_sigma = [d.sigma is not None for d in data]
    plan = describe(graph, [60, 60], has_sigma=has_sigma, options=options)
    assert (plan.noise_model, result.noise_model) == (key, key)
    assert not plan.problems
    assert result.aic == reference.aic
    assert result.parameters == reference.parameters
    assert result.derived["ratio"] == reference.derived["ratio"]
    assert result.derived["ratio"].stderr is not None
    assert result.warnings == []


#: A constant for each of two datasets.
_LEVELS = FitGraph(
    nodes=[
        ModelNodeSpec(
            id=f"k{d}",
            model_type=ModelType.CONSTANT,
            dataset_index=d,
            parameters={"c": Parameter(value=0.3)},
        )
        for d in (0, 1)
    ],
)


def _start(graph: FitGraph, result: FitResult) -> list[Parameter]:
    """The free parameters of ``graph`` in the order of the starts."""
    of_nodes = {f"{n.id}.{k}": p for n in graph.nodes for k, p in n.parameters.items()}
    every = {**of_nodes, **(graph.parameters or {})}
    return [every[key] for key in result.covariance_param_order or []]


@pytest.mark.parametrize("loss", _LOSSES)
def test_without_errors_one_scale_is_the_default(loss: str) -> None:
    """One dataset has a common scale whatever is asked for, several unless a level each is."""
    data = _spectra("none")
    common = fit(_peaks((1.0, 1.0)), data, FitOptions(solver=f"irls:{loss}"))
    assert common.noise_model == "scale_from_residuals"
    assert common.dataset_slices is not None
    assert [s.noise_scale for s in common.dataset_slices] == [None, None]
    line = FitGraph(nodes=_LINE.nodes[:1])
    alone = _lines("none", 1).data[:1]
    each, one = (
        fit(line, alone, _options(loss, "none")),
        fit(line, alone, FitOptions(solver=f"irls:{loss}")),
    )
    assert each.model_dump() == one.model_dump()


def test_outliers_do_not_make_the_given_errors_look_too_small() -> None:
    r"""The warning goes by the robust scale of $r/\sigma$; $\chi^2$ is large through the outliers."""
    data = _spectra("mixed")
    result = fit(_peaks((1.0, 1.0)), data, _options("bisquare"))
    assert result.reduced_chi2 > 4
    assert result.warnings == []
    first = data[0]
    small = first.model_copy(update={"sigma": [s / 5 for s in first.sigma or []]})
    warned = fit(_peaks((1.0, 1.0)), [small, data[1]], _options("bisquare"))
    (warning,) = warned.warnings
    assert warning.kind == "noise_scale_uncertain"
    assert "sigma too small for the misfit" in warning.message
    assert "p1.amplitude" not in warning.parameters


@pytest.mark.parametrize("wrong", [1, 4])
def test_a_rejected_point_with_a_small_error_leaves_the_standard_errors_alone(wrong: int) -> None:
    """Bisquare gives outliers no weight, so it does not matter what error they state."""
    x = np.linspace(-1.0, 1.0, 60)
    y, other = 0.7 + 0.05 * np.random.default_rng(8).standard_normal((2, 60))
    out = np.arange(7, 60, 15)[:wrong]
    y[out] += 5.0 * np.array([1, -1, 1, -1])[:wrong]
    second = MeasurementData(x=x.tolist(), y=other.tolist())
    results = []
    for stated in (0.05, 0.005):
        sigma = np.full(y.size, 0.05)
        sigma[out] = stated
        data = [MeasurementData(x=x.tolist(), y=y.tolist(), sigma=sigma.tolist()), second]
        results.append(fit(_LEVELS, data, _options("bisquare")))
    right, small = results
    assert right.success, right.message
    assert small.success, small.message
    for key, parameter in right.parameters.items():
        assert parameter.stderr is not None
        assert small.parameters[key].value == pytest.approx(
            parameter.value,
            abs=1e-4 * parameter.stderr,
        )
        assert small.parameters[key].stderr == pytest.approx(parameter.stderr, rel=1e-4)


@pytest.mark.parametrize("loss", _LOSSES)
def test_a_scale_that_cannot_be_estimated_is_refused(loss: str) -> None:
    """Too few spare points, and a fit through more than half of the points of a dataset."""
    graph = _peaks((1.0, 1.0))
    with pytest.raises(SpecError, match=r"dataset 1: .* spare points") as caught:
        fit(graph, _spectra("mixed", points=3), _options(loss))
    assert caught.value.kind == "too_few_spare_points"
    first, second = _spectra("none")
    x = np.array(second.x, dtype=float).ravel()
    flat = MeasurementData(x=x.tolist(), y=np.where(np.arange(60) % 5, 0.0, 5.0 + x).tolist())
    with pytest.raises(SpecError, match=r"dataset 1: .* more than half") as caught:
        fit(_LEVELS, [first, flat], _options(loss, "none"))
    assert caught.value.kind == "exact_fit"


def test_a_scale_that_goes_on_shrinking_is_no_success() -> None:
    """Two thirds of the points at 0: Huber's level halves with each pass and never settles."""
    first, second = _spectra("none")
    x = np.array(second.x, dtype=float).ravel()
    y = np.where(np.arange(60) % 3, 0.0, 1.0 + np.sin(x))
    data = [first, MeasurementData(x=x.tolist(), y=y.tolist())]
    result = fit(_LEVELS, data, _options("huber", "none"))
    assert not result.success
    assert result.message.startswith("noise_scale_not_settled")
    assert result.covariance is None
    assert [p.stderr for p in result.parameters.values()] == [None, None]


def test_few_spare_points_come_with_a_warning() -> None:
    """The warning of the other solvers, with the parameters of the dataset."""
    result = fit(_peaks((1.0, 1.0)), _spectra("mixed", points=10), _options("huber"))
    (warning,) = result.warnings
    assert warning.kind == "noise_scale_uncertain"
    assert "dataset 1" in warning.message
    assert set(warning.parameters) == {"x0", "width", "p1.amplitude", "c1.c"}


def test_noise_free_data_with_errors_keep_the_given_errors() -> None:
    """The robust scale vanishes: one outlier does not count, the others count in full.

    The scale stops at its floor, so a rounding error of the fit costs a weight about 1e-5.
    """
    noisy = _spectra("none")[1]
    exact = MeasurementData(x=noisy.x, y=[0.7] * 59 + [3.0], sigma=[0.1] * 60)
    alone = FitGraph(nodes=[constant("k0", c=0.3)])
    for graph, data in ((alone, [exact]), (_LEVELS, [exact, noisy])):
        result = fit(graph, data, _options("bisquare"))
        assert result.success, result.message
        assert result.parameters["k0.c"].value == pytest.approx(0.7, abs=1e-9)
        assert result.parameters["k0.c"].stderr == pytest.approx(0.1 / 59**0.5, rel=1e-4)


@pytest.mark.parametrize("loss", _LOSSES)
def test_the_slices_of_a_two_stage_fit_carry_no_warning(loss: str) -> None:
    """The first stage estimates the scale that the second data set lacks."""
    peak = ModelNodeSpec(
        id="p",
        model_type=ModelType.GAUSSIAN,
        parameters={
            "amplitude": Parameter(value=2.0),
            "center": Parameter(value=0.2),
            "sigma": Parameter(value=1.2),
        },
    )
    graph = GlobalFitGraph(global_nodes=[peak], local_nodes=[constant("k", c=0.0)], n_slices=2)
    data = _spectra("mixed")
    slices = graph.fit_all_slices(data, FitOptions(solver=f"irls:{loss}"))
    assert [one.warnings for one in slices] == [[], []]
    assert [one.noise_model for one in slices] == ["known_sigma", "scale_from_residuals"]
    joint = graph.fit(data, FitOptions(solver=f"irls:{loss}"))
    assert joint.noise_model == "partial_sigma_scaled"
