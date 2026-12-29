r"""Linear combination fits: fractions, errors and a shared shift that were put into the data."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import norm
from spectrafit_core import (
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    OutOfTableError,
    ReferenceTable,
    SpecError,
    evaluate,
)
from spectrafit_core.lcf import ShiftMode, fit_lcf, lcf_graph, weight_errors

REPLICATES = 1000
GRID = np.linspace(-6.0, 26.0, 321)
X = np.linspace(0.0, 20.0, 201)
SIGMA = 0.02
FRACTIONS = {"a": 0.6, "b": 0.3, "c": 0.1, "d": 0.0}
ONE_SIGMA = norm.cdf(1.0) - norm.cdf(-1.0)


def _edge(position: float, line: float) -> ReferenceTable:
    """An absorption edge: a step, a strong line behind it and a damped oscillation."""
    e = GRID - position
    curve = 0.5 + np.arctan(3.0 * e) / np.pi + line * np.exp(-0.5 * ((e - 0.8) / 0.5) ** 2)
    curve += 0.12 * np.sin(1.3 * e + line) * np.exp(-0.1 * np.abs(e))
    return ReferenceTable(x=GRID.tolist(), y=curve.tolist())


REFERENCES = {
    "a": _edge(4.0, 0.4),
    "b": _edge(6.0, 1.2),
    "c": _edge(8.5, 0.8),
    "d": _edge(11.0, 1.6),
}


def _evaluate(graph: FitGraph) -> np.ndarray:
    """The curve of the engine itself, so that a fit of the shift has no error of the model."""
    params = {f"{n.id}.{name}": p.value for n in graph.nodes for name, p in n.parameters.items()}
    return np.asarray(evaluate(graph, params, MeasurementData(x=X, y=np.zeros(X.size))))


def _curve(shift: float = 0.0) -> np.ndarray:
    start = {f"{name}.amplitude": w for name, w in FRACTIONS.items()}
    return _evaluate(lcf_graph(REFERENCES, start_shift=shift, start=start))


def _curve_of(name: str, shift: float = 0.0) -> np.ndarray:
    start = {f"{name}.amplitude": 1.0}
    return _evaluate(lcf_graph({name: REFERENCES[name]}, start_shift=shift, start=start))


def _data(curve: np.ndarray, seed: int) -> MeasurementData:
    noise = np.random.default_rng(seed).normal(0.0, SIGMA, X.size)
    return MeasurementData(x=X, y=curve + noise, sigma=np.full(X.size, SIGMA))


def _weights(result: FitResult) -> np.ndarray:
    return np.array([result.parameters[f"{name}.amplitude"].value for name in FRACTIONS])


def _binomial_error(share: float, draws: int) -> float:
    return float(np.sqrt(share * (1.0 - share) / draws))


@pytest.mark.parametrize("sum_to_one", [True, False])
def test_fractions_and_their_errors(sum_to_one: bool) -> None:
    """No bias, an absent reference stays absent, and the errors of the present ones hold."""
    curve = _curve()
    truth = np.array(list(FRACTIONS.values()))
    found = np.zeros((REPLICATES, 4))
    inside = np.zeros((REPLICATES, 3), dtype=bool)
    for i in range(REPLICATES):
        result = fit_lcf(_data(curve, i), REFERENCES, sum_to_one=sum_to_one)
        assert result.success
        found[i] = _weights(result)
        # A present reference is never at zero here, so every one of them has an error.
        errors = weight_errors(result)
        for k, name in enumerate("abc"):
            stderr = errors[name]
            assert stderr is not None
            inside[i, k] = abs(found[i, k] - truth[k]) <= stderr
    bias = found.mean(axis=0) - truth
    monte_carlo = found.std(axis=0, ddof=1) / np.sqrt(REPLICATES)
    assert (np.abs(bias) <= np.maximum(3.0 * monte_carlo, 0.005)).all(), bias
    assert np.mean(found[:, 3] <= 0.02) >= 0.95
    coverage = inside.mean(axis=0)
    limit = 3.0 * _binomial_error(ONE_SIGMA, REPLICATES)
    assert (np.abs(coverage - ONE_SIGMA) <= limit).all(), coverage
    if sum_to_one:
        np.testing.assert_allclose(found.sum(axis=1), 1.0, rtol=0.0, atol=1e-9)
        assert found.min() >= -1e-12


def _simplex_by_slsqp(y: np.ndarray) -> np.ndarray:
    """The fractions from a general solver with a bound per weight and the sum as a constraint."""
    columns = np.stack([_curve_of(name) for name in REFERENCES], axis=1)
    solution = minimize(
        lambda w: np.sum((columns @ w - y) ** 2),
        np.full(4, 0.25),
        jac=lambda w: 2.0 * columns.T @ (columns @ w - y),
        bounds=[(0.0, None)] * 4,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda _: np.ones(4)},
        options={"ftol": 1e-15, "maxiter": 500},
    )
    return solution.x


@pytest.mark.parametrize("seed", range(10))
def test_the_sum_and_the_bounds_hold_together(seed: int) -> None:
    """Noise large enough to put several weights to zero, against a constrained solver."""
    rng = np.random.default_rng(100 + seed)
    y = _curve() + rng.normal(0.0, 1.0, X.size)
    result = fit_lcf(MeasurementData(x=X, y=y), REFERENCES)
    np.testing.assert_allclose(_weights(result), _simplex_by_slsqp(y), rtol=0.0, atol=2e-6)
    assert abs(_weights(result).sum() - 1.0) <= 1e-9


@pytest.mark.parametrize(("seed", "at_zero"), [(7, True), (2, False)])
def test_the_errors_hold_with_the_weights_at_zero_left_out(seed: int, at_zero: bool) -> None:
    """Against the constrained covariance of the present references, from the normal equations."""
    result = fit_lcf(_data(_curve(), seed), REFERENCES)
    assert (result.parameters["d.amplitude"].at_bound == "lower") is at_zero
    present = "abc" if at_zero else "abcd"
    columns = np.stack([_curve_of(name) for name in present], axis=1) / SIGMA
    c = np.linalg.inv(columns.T @ columns)
    covariance = c - np.outer(c.sum(axis=1), c.sum(axis=0)) / c.sum()
    errors = weight_errors(result)
    got = [errors[name] for name in present]
    assert None not in got
    np.testing.assert_allclose(np.array(got, dtype=float), np.sqrt(np.diag(covariance)), rtol=1e-8)
    assert (errors["d"] is None) is at_zero
    assert result.parameters["a.amplitude"].expr == "1 - b.amplitude - c.amplitude - d.amplitude"
    assert [n for n in FRACTIONS if result.parameters[f"{n}.amplitude"].expr] == ["a"]


def _peak(position: float, height: float) -> ReferenceTable:
    curve = height * np.exp(-0.5 * ((GRID - position) / 0.5) ** 2)
    return ReferenceTable(x=GRID.tolist(), y=curve.tolist())


def test_references_that_cannot_be_told_apart_give_no_error_of_the_tied_weight() -> None:
    """The tied weight has no error while a weight it depends on is neither at 0 nor determined."""
    twice = {
        "a": REFERENCES["a"],
        "b": REFERENCES["b"],
        "b2": REFERENCES["b"],
        "c": REFERENCES["c"],
    }
    result = fit_lcf(_data(_curve(), 2), twice)
    assert result.parameters["a.amplitude"].expr is not None
    for name in ("b", "b2"):
        assert result.parameters[f"{name}.amplitude"].at_bound is None
        assert result.parameters[f"{name}.amplitude"].stderr is None
    errors = weight_errors(result)
    assert errors["c"] is not None
    assert errors["a"] is None


@pytest.mark.parametrize("solver", ["nnls", "auto", "lm", "trf"])
def test_the_tied_weight_is_exchanged(solver: str) -> None:
    """The largest weight of the first fit is 0 in the answer, so another one has to be tied.

    The peaks do not overlap. `b` and `c` are equally strong and `a` is weak, so with the sum one
    the best weights are 0, 0.6 and 0.4.
    """
    references = {"a": _peak(3.0, 1.0), "b": _peak(9.0, 3.0), "c": _peak(15.0, 3.0)}
    start = {"a.amplitude": 3.0, "b.amplitude": 2.2, "c.amplitude": 2.0}
    data = MeasurementData(x=X, y=_evaluate(lcf_graph(references, start=start)))
    result = fit_lcf(data, references, options=FitOptions(solver=solver))
    weights = [result.parameters[f"{name}.amplitude"].value for name in references]
    np.testing.assert_allclose(weights, [0.0, 0.6, 0.4], rtol=0.0, atol=1e-8)
    tied = [name for name in references if result.parameters[f"{name}.amplitude"].expr]
    assert tied == ["b"]


def test_a_weight_that_is_one_because_the_others_are_zero_has_no_error() -> None:
    """Nothing was fitted that an error could come from."""
    references = {"a": _peak(3.0, 1.0), "b": _peak(9.0, 3.0)}
    start = {"a.amplitude": 3.0, "b.amplitude": 2.0}
    data = MeasurementData(x=X, y=_evaluate(lcf_graph(references, start=start)))
    result = fit_lcf(data, references)
    assert result.parameters["a.amplitude"].at_bound == "lower"
    np.testing.assert_allclose(result.parameters["b.amplitude"].value, 1.0, rtol=0.0, atol=1e-12)
    assert weight_errors(result) == {"a": None, "b": None}


@pytest.mark.parametrize("shift", ["fixed", "shared"])
def test_a_solver_without_ties_says_so(shift: ShiftMode) -> None:
    """The reason of the solver is passed on, not taken for a weight below 0."""
    with pytest.raises(SpecError, match="supports only tied parameters") as caught:
        fit_lcf(_data(_curve(), 0), REFERENCES, shift=shift, options=FitOptions(solver="varpro"))
    assert caught.value.kind == "unsupported_by_solver"


@pytest.mark.parametrize("solver", ["lm", "trf"])
@pytest.mark.parametrize("shift", ["shared", "free"])
def test_the_sum_holds_with_fitted_shifts(solver: str, shift: ShiftMode) -> None:
    """Every weight stays in the result and they add up to one."""
    curve = _curve(0.2)
    for seed in range(20):
        result = fit_lcf(
            _data(curve, seed),
            REFERENCES,
            shift=shift,
            max_shift=2.0,
            options=FitOptions(solver=solver),
        )
        weights = _weights(result)
        assert abs(weights.sum() - 1.0) <= 1e-9
        assert weights.min() >= -1e-12


def test_a_shared_shift_and_its_error() -> None:
    """68.27 % of the shifts lie within one standard error of the true one."""
    curve = _curve(0.2)
    pulls = np.zeros(REPLICATES)
    for i in range(REPLICATES):
        result = fit_lcf(_data(curve, i), REFERENCES, shift="shared")
        assert result.success, result.message
        shift = result.parameters["a.shift"]
        assert shift.stderr is not None
        pulls[i] = (shift.value - 0.2) / shift.stderr
        assert {result.parameters[f"{k}.shift"].value for k in FRACTIONS} == {shift.value}
    coverage = np.mean(np.abs(pulls) <= 1.0)
    assert abs(coverage - ONE_SIGMA) <= 3.0 * _binomial_error(ONE_SIGMA, REPLICATES), coverage


def test_requests_that_cannot_be_fitted() -> None:
    """No reference, an unknown name, and a table that ends inside the data."""
    data = _data(_curve(), 0)
    with pytest.raises(SpecError, match="at least one reference"):
        fit_lcf(data, {})
    with pytest.raises(SpecError, match="no reference 'z'"):
        lcf_graph(REFERENCES, tied="z")
    with pytest.raises(OutOfTableError):
        fit_lcf(data, REFERENCES, start_shift=7.0)


def test_one_reference_has_the_weight_one() -> None:
    """There is nothing left to fit but its shift."""
    data = MeasurementData(x=X, y=_curve_of("a", 0.15))
    result = fit_lcf(data, {"a": REFERENCES["a"]}, shift="free")
    assert result.parameters["a.amplitude"].value == 1.0
    np.testing.assert_allclose(result.parameters["a.shift"].value, 0.15, atol=1e-7)
