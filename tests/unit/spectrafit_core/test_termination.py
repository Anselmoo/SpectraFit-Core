"""Typed termination and the engine's stationarity record.

``FitResult.termination`` is one of a closed set of ten keys for every
solver string, a two-iteration budget gives ``"budget_exhausted"``, and the
``stationarity`` record is present on every solver path, variable projection
included, and consistent with ``success``. ``message`` keeps its own keys.
"""

from __future__ import annotations

import json
from typing import get_args

import numpy as np
import pytest
from spectrafit_core import (
    Budget,
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    ParameterResult,
    Stationarity,
    fit,
)
from spectrafit_core.compose import compose, gaussian
from spectrafit_core.result import Termination

SOLVERS = [
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "irls:huber",
    "irls:bisquare",
    "global",
    "varpro",
    "auto",
]

CLOSED_SET = {
    "converged_gtol",
    "converged_ftol",
    "converged_xtol",
    "residuals_zero",
    "converged_at_floor",
    "budget_exhausted",
    "not_converged",
    "numerical_error",
    "no_improvement",
    "cancelled",
}


def _graph() -> FitGraph:
    return compose([gaussian("g", amplitude=2.5, center=0.1, sigma=0.9)]).build()


def _data() -> MeasurementData:
    x = np.linspace(-4.0, 4.0, 300)
    rng = np.random.default_rng(7)
    y = 3.0 * np.exp(-((x - 0.4) ** 2) / (2.0 * 0.7**2)) + 0.01 * rng.standard_normal(x.size)
    return MeasurementData(x=x.tolist(), y=y.tolist())


def _run(solver: str, max_iterations: int = 200) -> FitResult:
    return fit(
        _graph(),
        _data(),
        FitOptions(
            solver=solver,
            max_iterations=max_iterations,
            seed=42 if solver == "global" else None,
        ),
    )


def _run_far(solver: str, max_iterations: int) -> FitResult:
    """Start far from the optimum, so that two iterations cannot converge."""
    graph = compose([gaussian("g", amplitude=0.5, center=-2.5, sigma=2.5)]).build()
    return fit(
        graph,
        _data(),
        FitOptions(
            solver=solver,
            max_iterations=max_iterations,
            seed=42 if solver == "global" else None,
        ),
    )


def test_termination_literal_is_the_closed_set() -> None:
    assert set(get_args(Termination)) == CLOSED_SET


def test_a_cancelled_result_is_read_and_is_no_success() -> None:
    """A Rust caller can end a run between two steps; its result reads like any other failure."""
    options = FitOptions(solver="lm", budget=Budget(max_iter=2))
    raw = json.loads(fit(_graph(), _data(), options).model_dump_json())
    stopped = FitResult.model_validate(
        raw | {"termination": "cancelled", "message": "user_cancelled"},
    )
    assert (stopped.termination, stopped.success, stopped.n_iter) == ("cancelled", False, 2)
    assert json.loads(stopped.model_dump_json())["termination"] == "cancelled"
    assert "user_cancelled" in stopped.explain()


def test_converged_at_floor_payload_validates_as_a_success() -> None:
    """A bounded fit stopped at the rounding floor round-trips as a success.

    Python does not derive ``success`` from the termination; the engine sets
    it. The mirror must accept the new kind next to ``success=True`` and keep
    it distinct from ``"converged_ftol"``, and ``explain`` reads it as
    converged.
    """
    payload = {
        "schema_version": "0.2",
        "success": True,
        "message": "converged_at_floor",
        "termination": "converged_at_floor",
        "chi2": 0.5,
        "n_iter": 7,
    }
    result = FitResult.model_validate_json(json.dumps(payload))
    assert result.termination == "converged_at_floor"
    assert result.termination != "converged_ftol"
    assert result.success is True
    assert result.explain().startswith("Converged in 7 iterations.")


@pytest.mark.parametrize("solver", SOLVERS)
def test_solver_termination_is_typed(solver: str) -> None:
    result = _run(solver)
    assert result.termination is not None
    assert result.termination in CLOSED_SET - {"cancelled"}


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic"])
def test_two_iteration_budget_is_budget_exhausted(solver: str) -> None:
    result = _run_far(solver, max_iterations=2)
    assert result.termination == "budget_exhausted"
    assert result.message == "max_iterations"
    assert result.success is False


@pytest.mark.parametrize("solver", SOLVERS)
def test_stationarity_record_is_consistent(solver: str) -> None:
    result = _run(solver)
    record = result.stationarity
    assert isinstance(record, Stationarity)
    measure_ok = record.gn_decrease_rel is not None and record.gn_decrease_rel <= record.tolerance
    assert record.stationary == (measure_ok or record.zero_residual)
    if result.success:
        assert record.stationary


def test_varpro_carries_a_stationary_record() -> None:
    record = _run("varpro").stationarity
    assert isinstance(record, Stationarity)
    assert record.stationary


def test_new_fields_on_the_wire_and_strict_mirror() -> None:
    """The Rust JSON carries both keys and the mirror refuses unknown fields."""
    from spectrafit_core import _core

    x = np.linspace(-4.0, 4.0, 50)
    y = 3.0 * np.exp(-((x - 0.4) ** 2) / (2.0 * 0.49))
    raw = json.loads(
        _core.fit_arrays(
            _graph().model_dump_json(),
            x,
            y,
            None,
            [x.size],
            1,
            FitOptions().model_dump_json(),
        ),
    )
    assert raw["termination"] in CLOSED_SET
    assert set(raw["stationarity"]) == {
        "gn_decrease_rel",
        "tolerance",
        "zero_residual",
        "stationary",
    }
    with pytest.raises(ValueError, match="extra"):
        Stationarity.model_validate(
            {"tolerance": 1e-6, "zero_residual": False, "stationary": True, "grad": 0.0},
        )
    with pytest.raises(ValueError, match="termination"):
        FitResult.model_validate({"termination": "max_iterations"})


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic"])
def test_a_fit_stopped_on_the_way_says_why_it_has_no_errors(solver: str) -> None:
    """The reason crosses the boundary, survives a round trip and is in the narrative."""
    result = _run_far(solver, max_iterations=2)
    assert result.stationarity is not None
    assert not result.stationarity.stationary
    assert {p.stderr_reason for p in result.parameters.values()} == {"not_stationary"}
    assert "No standard errors: the fit did not end at a minimum" in result.explain()
    stored = FitResult.model_validate_json(result.model_dump_json())
    assert stored.parameters == result.parameters
    assert stored.explain() == result.explain()

    finished = _run(solver)
    assert all(p.stderr_reason is None for p in finished.parameters.values())
    assert "No standard errors" not in finished.explain()


def test_a_reason_outside_the_closed_set_is_refused() -> None:
    with pytest.raises(ValueError, match="stderr_reason"):
        ParameterResult.model_validate({"value": 1.0, "stderr_reason": "other"})


LOCAL_SOLVERS = [s for s in SOLVERS if s != "global"]


def _peak(center: Parameter, amplitude: float = 2.5, sigma: float = 0.9) -> FitGraph:
    node = ModelNodeSpec(
        id="g",
        model_type=ModelType.GAUSSIAN,
        parameters={
            "amplitude": Parameter(value=amplitude),
            "center": center,
            "sigma": Parameter(value=sigma),
        },
    )
    return FitGraph(nodes=[node])


@pytest.mark.parametrize("start", [20.0, 30.0, 40.0, 1000.0])
@pytest.mark.parametrize("solver", LOCAL_SOLVERS)
def test_a_flat_start_is_not_converged(solver: str, start: float) -> None:
    r"""Far outside the data no parameter moves the model by more than rounding.

    At $20$ the columns are of order $10^{-80}$, from $40$ on they are zero. The box around the
    centre holds the start, so the check for a runaway peak does not apply. Variable
    projection sets the amplitude itself and so still sees the peak at $20$ and $30$.
    """
    if solver == "varpro" and start < 40.0:
        pytest.skip("the projection still sees the peak")
    graph = _peak(Parameter(value=start, min=start - 1.0, max=start + 1.0))
    result = fit(graph, _data(), FitOptions(solver=solver))
    assert result.termination == "not_converged"
    assert result.success is False
    # Variable projection leaves an amplitude of 0, which another check names first. A robust
    # fit whose last pass could not lower the cost is no success before this check either.
    match solver:
        case "varpro":
            assert result.message.startswith("degenerate_fit")
        case "irls:huber" | "irls:bisquare":
            assert "flat_region" in result.message or "no_improvement" in result.message
        case _:
            assert result.message.startswith("flat_region")
    assert result.covariance is None
    assert all(p.stderr is None for p in result.parameters.values())


@pytest.mark.parametrize("solver", LOCAL_SOLVERS)
def test_an_unbounded_flat_start_is_not_converged(solver: str) -> None:
    result = fit(_peak(Parameter(value=100.0)), _data(), FitOptions(solver=solver))
    assert result.termination == "not_converged"
    assert result.success is False


def test_a_flat_start_with_a_mask_or_sigma_is_not_converged() -> None:
    """Points that the fit does not use cannot make a parameter visible."""
    data = _data()
    x = [*(row[0] for row in data.x), 1000.0]
    y = [*data.y, 5.0]
    mask = [False] * len(data.y) + [True]
    graph = _peak(Parameter(value=1000.0, min=999.0, max=1001.0))
    for sigma in (None, [0.01] * len(y)):
        masked = MeasurementData(x=x, y=y, sigma=sigma, mask=mask)
        assert fit(graph, masked).termination == "not_converged"
        assert fit(graph, MeasurementData(x=x, y=y, sigma=sigma)).termination != "not_converged"


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
@pytest.mark.parametrize("solver", LOCAL_SOLVERS)
def test_a_start_at_the_optimum_stays_a_success(solver: str, scale: float) -> None:
    """The misfit is orthogonal to every column at the start, so the start is the optimum."""
    x = np.linspace(-4.0, 4.0, 300)
    a, c, s = 3.0 * scale, 0.4, 0.7
    shape = np.exp(-((x - c) ** 2) / (2.0 * s**2))
    columns = np.stack([shape, a * shape * (x - c) / s**2, a * shape * (x - c) ** 2 / s**3], axis=1)
    noise = 0.01 * scale * np.random.default_rng(3).standard_normal(x.size)
    basis, _ = np.linalg.qr(columns / np.linalg.norm(columns, axis=0))
    y = a * shape + noise - basis @ (basis.T @ noise)
    data = MeasurementData(x=x.tolist(), y=y.tolist())
    result = fit(_peak(Parameter(value=c), amplitude=a, sigma=s), data, FitOptions(solver=solver))
    if solver.startswith("irls"):
        # The robust optimum differs from the start a little.
        assert result.success
        return
    assert result.success, result.message
    assert result.termination != "not_converged"
    for key, expected in {"g.amplitude": a, "g.center": c, "g.sigma": s}.items():
        assert abs(result.parameters[key].value) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("tolerance", [1e-12, 1e-6])
@pytest.mark.parametrize("points", [50, 71, 99, 113, 301])
def test_an_amplitude_that_ends_at_zero_stays_a_success(points: int, tolerance: float) -> None:
    """Odd data hold no even peak: the least-squares amplitude is 0 from any start.

    $r^2$ is then 0 up to rounding and to the tolerance, on either side of 0.
    """
    x = np.linspace(-4.0, 4.0, points)
    data = MeasurementData(x=x.tolist(), y=np.sin(x).tolist())
    node = {
        "center": Parameter(value=0.0, vary=False),
        "sigma": Parameter(value=0.7, vary=False),
    }
    for start in (0.0, 1.0):
        parameters = {"amplitude": Parameter(value=start), **node}
        graph = FitGraph(
            nodes=[ModelNodeSpec(id="g", model_type=ModelType.GAUSSIAN, parameters=parameters)],
        )
        for solver in ("lm", "trf", "geodesic", "dogleg", "newton-cg", "varpro", "irls:huber"):
            result = fit(graph, data, FitOptions(solver=solver, tolerance=tolerance))
            assert result.success, (solver, start, result.message)
            assert result.parameters["g.amplitude"].value == pytest.approx(
                0.0,
                abs=tolerance + 1e-9,
            )


@pytest.mark.parametrize("solver", ["lm", "trf", "varpro", "irls:huber"])
def test_a_missed_peak_is_no_success_when_the_mean_of_the_data_is_zero(solver: str) -> None:
    """With mean 0 a fit without a peak has $r^2$ next to 0, also where it missed a clear one."""
    x = np.linspace(-5.0, 5.0, 201)
    y = 3.0 * np.exp(-0.5 * ((x - 1.0) / 0.5) ** 2)
    data = MeasurementData(x=x.tolist(), y=np.round(y - y.mean(), 3).tolist())
    parameters = {
        "amplitude": Parameter(value=1.0, min=0.0),
        "center": Parameter(value=-3.0),
        "sigma": Parameter(value=0.4, min=1e-3),
    }
    graph = FitGraph(
        nodes=[ModelNodeSpec(id="g", model_type=ModelType.GAUSSIAN, parameters=parameters)],
    )
    result = fit(graph, data, FitOptions(solver=solver))
    assert result.parameters["g.amplitude"].value < 1e-2
    assert not result.success, (result.r_squared, result.message)


def _whole_numbers_of_mean_zero(x: np.ndarray) -> np.ndarray:
    """A peak of height 3 at 1, as whole numbers whose sum is exactly 0 on every platform."""
    counts = np.round(300.0 * np.exp(-0.5 * ((x - 1.0) / 0.5) ** 2))
    return counts * x.size - counts.sum()


def _low_peak(center: Parameter, sigma: Parameter) -> ModelNodeSpec:
    height = Parameter(value=1.0, min=0.0)
    parameters = {"amplitude": height, "center": center, "sigma": sigma}
    return ModelNodeSpec(id="g", model_type=ModelType.GAUSSIAN, parameters=parameters)


@pytest.mark.parametrize("background", [False, True])
@pytest.mark.parametrize("solver", LOCAL_SOLVERS)
def test_a_missed_peak_is_no_success_when_r_squared_is_exactly_zero(
    solver: str,
    background: bool,
) -> None:
    """A height of 0 explains nothing, whatever the rounding of $r^2$ says.

    Where the height is 0 the curve does not react to position and width, so the end point is
    stationary for all of them, and says nothing about the peak elsewhere.
    """
    x = np.linspace(-5.0, 5.0, 201)
    y = _whole_numbers_of_mean_zero(x) / 1e4
    nodes = [_low_peak(Parameter(value=-3.0), Parameter(value=0.4, min=1e-3))]
    if background:
        level = {"c": Parameter(value=0.0)}
        nodes.append(ModelNodeSpec(id="b", model_type=ModelType.CONSTANT, parameters=level))
        y = y + 2.0
    result = fit(FitGraph(nodes=nodes), MeasurementData(x=x, y=y), FitOptions(solver=solver))
    if solver in ("lm", "trf", "varpro"):
        assert result.parameters["g.amplitude"].value < 1e-2
        assert abs(result.r_squared) < 1e-12
        assert not result.success, result.message
    # The others may find the peak or stop on their budget.
    assert not result.success or result.r_squared > 0.99, (result.r_squared, result.message)


@pytest.mark.parametrize("held_height", [False, True])
@pytest.mark.parametrize("solver", LOCAL_SOLVERS)
def test_a_peak_that_is_flat_at_the_samples_is_no_success(solver: str, held_height: bool) -> None:
    """The height looks right and the width ran to zero between two samples.

    The curve is then flat wherever there are data, which explains as little as a height of 0. The
    starts are 4 to 12 sample spacings wide.
    """
    if solver == "varpro" and held_height:
        pytest.skip("it does not take a held height")
    x = np.linspace(-5.0, 5.0, 201)
    y = 3.0 * np.exp(-0.5 * ((x - 1.5) / 0.4) ** 2) + 2.0
    data = MeasurementData(x=x, y=y)
    starts = [(-3.37, 0.49)]
    if solver == "geodesic" or held_height:
        rng = np.random.default_rng(99)
        starts += list(zip(rng.uniform(-4.5, -2.0, 40), rng.uniform(0.2, 0.6, 40), strict=True))
    for center, sigma in starts:
        peak = _low_peak(Parameter(value=center), Parameter(value=sigma, min=1e-3))
        if held_height:
            peak.parameters["amplitude"] = Parameter(value=3.0, vary=False)
        level = {"c": Parameter(value=0.0)}
        background = ModelNodeSpec(id="b", model_type=ModelType.CONSTANT, parameters=level)
        result = fit(FitGraph(nodes=[peak, background]), data, FitOptions(solver=solver))
        seen = np.max(np.abs(result.components["g"])) >= 0.01 * y.max()
        where = (center, sigma, result.r_squared, result.message)
        assert not result.success or (seen and result.r_squared > 1e-6), where
        if solver in ("lm", "trf") and not held_height:
            assert result.message.startswith("degenerate_fit"), where
            assert "adds nothing at the samples" in result.message
            assert abs(result.parameters["g.amplitude"].value) > 0.01 * y.max()


@pytest.mark.parametrize("solver", ["lm", "geodesic", "varpro"])
def test_no_peak_on_constant_data_is_a_success(solver: str) -> None:
    """A curve equal to the data is the best fit; $r^2$ is then a ratio of rounding errors."""
    x = np.linspace(-5.0, 5.0, 101)
    peak = _low_peak(Parameter(value=0.3, min=-5.0, max=5.0), Parameter(value=0.5, min=1e-3, max=5))
    level = {"c": Parameter(value=0.0)}
    background = ModelNodeSpec(id="b", model_type=ModelType.CONSTANT, parameters=level)
    graph = FitGraph(nodes=[peak, background])
    for value in np.random.default_rng(0).uniform(0.1, 10.0, 40):
        data = MeasurementData(x=x, y=np.full(x.size, value))
        result = fit(graph, data, FitOptions(solver=solver))
        assert "degenerate_fit" not in result.message, (value, result.r_squared)
        assert result.success or result.termination == "no_improvement"
        np.testing.assert_allclose(result.best_fit, data.y, rtol=1e-13)


@pytest.mark.parametrize("width", ["held", "tied to a held one"])
@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic", "irls:huber", "nnls"])
def test_no_peak_at_a_fixed_place_stays_a_success(solver: str, width: str) -> None:
    """Only the height moves, so the problem is convex and a height of 0 is the best there is.

    A width that is tied to a held value is held too.
    """
    x = np.linspace(-5.0, 5.0, 201)
    y = _whole_numbers_of_mean_zero(x) / 1e4
    held = Parameter(value=0.4, vary=False)
    sigma = held if width == "held" else Parameter(value=0.4, expr="ruler.sigma * 1")
    ruler = {
        "amplitude": Parameter(value=0.0, vary=False),
        "center": Parameter(value=0.0, vary=False),
        "sigma": held,
    }
    nodes = [
        _low_peak(Parameter(value=-3.0, vary=False), sigma),
        ModelNodeSpec(id="ruler", model_type=ModelType.GAUSSIAN, parameters=ruler),
    ]
    result = fit(FitGraph(nodes=nodes), MeasurementData(x=x, y=y), FitOptions(solver=solver))
    assert result.parameters["g.amplitude"].value == pytest.approx(0.0, abs=1e-9)
    assert result.success, (result.r_squared, result.message)


@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic"])
def test_a_peak_missed_by_another_node_is_no_success(solver: str) -> None:
    """The collapsed height belongs to a peak of fixed shape, the free centre to its neighbour."""
    x = np.linspace(-5.0, 5.0, 201)
    y = 3.0 * np.exp(-0.5 * ((x - 1.0) / 0.5) ** 2)
    data = MeasurementData(x=x.tolist(), y=np.round(y - y.mean(), 3).tolist())
    sigma = Parameter(value=0.4, vary=False)
    fixed = {
        "amplitude": Parameter(value=1.0, min=0.0),
        "center": Parameter(value=-4.0, vary=False),
        "sigma": sigma,
    }
    tied = {
        "amplitude": Parameter(value=0.5, expr="a.amplitude * 0.5"),
        "center": Parameter(value=-3.0),
        "sigma": sigma,
    }
    graph = FitGraph(
        nodes=[
            ModelNodeSpec(id="a", model_type=ModelType.GAUSSIAN, parameters=fixed),
            ModelNodeSpec(id="b", model_type=ModelType.GAUSSIAN, parameters=tied),
        ],
    )
    result = fit(graph, data, FitOptions(solver=solver))
    assert result.parameters["a.amplitude"].value < 1e-2
    assert not result.success, (result.r_squared, result.message)


@pytest.mark.parametrize("solver", ["lm", "trf"])
def test_a_collapsed_height_under_estimated_noise_levels_is_no_success(solver: str) -> None:
    """Two datasets that contradict each other: the likelihood is larger at a height near 2."""
    x = np.linspace(-5.0, 5.0, 101)
    peak, ripple = np.exp(-0.5 * (x / 0.5) ** 2), np.sin(37.0 * x)
    curves = (3.0 * peak + 0.003 * ripple, -2.0 * peak + 0.2 * ripple)
    data = [MeasurementData(x=x.tolist(), y=np.round(y - y.mean(), 3).tolist()) for y in curves]
    parameters = {
        "amplitude": Parameter(value=1.0, min=0.0),
        "center": Parameter(value=0.0, vary=False),
        "sigma": Parameter(value=0.5, vary=False),
    }
    graph = FitGraph(
        nodes=[ModelNodeSpec(id="g", model_type=ModelType.GAUSSIAN, parameters=parameters)],
    )
    result = fit(graph, data, FitOptions(solver=solver, noise_scale="per_dataset"))
    assert result.parameters["g.amplitude"].value < 1e-2
    assert -1e-6 < result.r_squared < 0.0
    assert not result.success, result.message


def _fixed_peak_and_background(height: float, background: Parameter) -> FitGraph:
    peak = {
        "amplitude": Parameter(value=height, vary=False),
        "center": Parameter(value=0.0, vary=False),
        "sigma": Parameter(value=1.0, vary=False),
    }
    return FitGraph(
        nodes=[
            ModelNodeSpec(id="g", model_type=ModelType.GAUSSIAN, parameters=peak),
            ModelNodeSpec(id="b", model_type=ModelType.CONSTANT, parameters={"c": background}),
        ],
    )


@pytest.mark.parametrize("height", [1e-9, 1.0, 1e6, 1e9, 1e15])
@pytest.mark.parametrize("bound", [0.0, 1e-30, 1e-15, 1e-12, 1e-9])
@pytest.mark.parametrize("solver", LOCAL_SOLVERS)
def test_a_tiny_bound_at_the_optimum_stays_a_success(
    solver: str,
    bound: float,
    height: float,
) -> None:
    """The data lie below the peak, so the best background allowed is its lower bound.

    The size of the bound says nothing about whether the model reacts to the background. The
    double dogleg does not stop at such a corner and uses its budget up, also with a bound of 0.
    """
    x = np.linspace(-4.0, 4.0, 201)
    y = height * (np.exp(-(x**2) / 2.0) - 0.1)
    graph = _fixed_peak_and_background(height, Parameter(value=bound, min=bound))
    result = fit(graph, MeasurementData(x=x.tolist(), y=y.tolist()), FitOptions(solver=solver))
    assert result.parameters["b.c"].value == pytest.approx(bound, rel=1e-9, abs=1e-12)
    if solver == "dogleg":
        assert result.termination == "budget_exhausted"
        return
    assert result.success, result.message
    assert result.termination != "not_converged"


def test_a_tiny_bound_beside_data_that_are_zero_stays_a_success() -> None:
    """The residuals give the scale where the data have none; an error per point changes nothing."""
    x = np.linspace(-4.0, 4.0, 201).tolist()
    graph = _fixed_peak_and_background(1e9, Parameter(value=1e-12, min=1e-12))
    for sigma in (None, [1e3] * len(x)):
        data = MeasurementData(x=x, y=[0.0] * len(x), sigma=sigma)
        assert fit(graph, data, FitOptions(solver="lm")).success


@pytest.mark.parametrize("start", [20.0, 40.0])
@pytest.mark.parametrize("solver", ["lm", "trf", "geodesic", "dogleg", "newton-cg", "lm-legacy"])
def test_a_flat_region_with_every_parameter_on_a_bound_is_not_converged(
    solver: str,
    start: float,
) -> None:
    r"""In a closed box a peak out of sight ends in a corner; at $20$ its columns are not zero."""
    parameters = {
        "amplitude": Parameter(value=1.0, min=1.0, max=3.0),
        "center": Parameter(value=start, min=start, max=start + 10.0),
        "sigma": Parameter(value=0.9, min=0.9, max=1.0),
    }
    node = ModelNodeSpec(id="g", model_type=ModelType.GAUSSIAN, parameters=parameters)
    result = fit(FitGraph(nodes=[node]), _data(), FitOptions(solver=solver))
    assert result.termination == "not_converged"
    assert result.success is False
    assert result.message.startswith("flat_region")


def test_a_flat_start_on_data_that_are_zero_is_exact() -> None:
    x = np.linspace(-4.0, 4.0, 50)
    graph = _peak(Parameter(value=1000.0))
    data = MeasurementData(x=x.tolist(), y=[0.0] * x.size)
    result = fit(graph, data)
    assert result.termination == "residuals_zero"


def test_a_blind_second_peak_leaves_the_fit_of_the_first() -> None:
    """One visible parameter is enough: the blind peak is named in a warning."""
    first = _peak(Parameter(value=0.1)).nodes[0]
    second = first.model_copy(
        update={"id": "far", "parameters": {**first.parameters, "center": Parameter(value=1000.0)}},
    )
    result = fit(FitGraph(nodes=[first, second]), _data(), FitOptions(solver="lm"))
    assert result.termination != "not_converged"
    assert [w.kind for w in result.warnings] == ["parameter_unidentified"]


def test_three_ways_to_fail_differ_on_the_wire() -> None:
    """Budget, flat region and overflow each have a termination of their own."""
    y = [1e300] * len(_data().y)
    overflow = MeasurementData(x=_data().x, y=y)
    kinds = [
        _run_far("lm", max_iterations=2).termination,
        fit(_peak(Parameter(value=100.0)), _data()).termination,
        fit(_graph(), overflow).termination,
    ]
    assert kinds == ["budget_exhausted", "not_converged", "numerical_error"]
