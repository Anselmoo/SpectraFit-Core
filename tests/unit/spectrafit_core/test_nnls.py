r"""``solver="nnls"``: weights of known curves against SciPy, with their covariance."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import nnls
from spectrafit_core import (
    ExprEdge,
    FitGraph,
    FitOptions,
    MeasurementData,
    ReferenceTable,
    SpecError,
    describe,
    fit,
    gaussian,
    reference,
)

ROWS = 50
X = np.arange(float(ROWS))
OPTIONS = FitOptions(solver="nnls")


def _graph(a: np.ndarray, *edges: ExprEdge) -> FitGraph:
    """One weight, not negative, for every column of the matrix."""
    nodes = [
        reference(
            f"w{j}",
            table=ReferenceTable(x=X.tolist(), y=column.tolist()),
            amplitude=1.0,
            amplitude_min=0.0,
            shift=0.0,
            shift_vary=False,
        )
        for j, column in enumerate(a.T)
    ]
    return FitGraph(nodes=nodes, expr_edges=list(edges))


def _problem(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.uniform(size=(ROWS, 4 + seed % 5))
    return a, a @ rng.uniform(-0.4, 1.0, a.shape[1]) + rng.normal(0.0, 0.05, ROWS)


@pytest.mark.parametrize("seed", range(20))
def test_weights_and_errors_match_scipy(seed: int) -> None:
    """The errors are those of the free weights with the others kept at zero."""
    a, y = _problem(seed)
    sigma = np.full(ROWS, 0.05)
    result = fit(_graph(a), MeasurementData(x=X, y=y, sigma=sigma), OPTIONS)
    expected, _ = nnls(a, y)
    assert result.success
    weights = [result.parameters[f"w{j}.amplitude"] for j in range(a.shape[1])]
    np.testing.assert_allclose([w.value for w in weights], expected, rtol=1e-10, atol=0.0)

    free = expected > 0.0
    errors = 0.05 * np.sqrt(np.diag(np.linalg.inv(a[:, free].T @ a[:, free])))
    assert [w.at_bound for w in weights] == [None if f else "lower" for f in free]
    assert [w.stderr_reason for w in weights] == [None if f else "at_bound" for f in free]
    got = [w.stderr for w in weights if w.stderr is not None]
    np.testing.assert_allclose(got, errors, rtol=1e-9)


def test_two_hundred_problems_match_scipy() -> None:
    """The residual norm, and the weights where the matrix is not close to singular."""
    with_zero = 0
    for seed in range(200):
        rng = np.random.default_rng([7, seed])
        a = rng.uniform(size=(ROWS, 4 + seed % 5))
        y = a @ rng.uniform(-0.6, 1.4, a.shape[1]) + rng.uniform(-0.1, 0.1, ROWS)
        result = fit(_graph(a), MeasurementData(x=X, y=y), OPTIONS)
        found = np.array([result.parameters[f"w{j}.amplitude"].value for j in range(a.shape[1])])
        expected, _ = nnls(a, y)
        norm = np.linalg.norm(a @ expected - y)
        assert abs(np.linalg.norm(a @ found - y) - norm) <= 1e-12 * norm
        assert np.linalg.cond(a) < 1e6
        np.testing.assert_allclose(found, expected, rtol=1e-10, atol=0.0)
        with_zero += bool((expected == 0.0).any())
    assert with_zero >= 30


def test_a_last_weight_from_the_others_keeps_the_sum() -> None:
    """The reduced problem has a closed form: the last column is taken from all others."""
    rng = np.random.default_rng(5)
    a = rng.uniform(size=(ROWS, 3))
    y = a @ [0.2, 0.3, 0.5] + rng.normal(0.0, 0.01, ROWS)
    tie = ExprEdge(
        target_node="w2",
        target_param="amplitude",
        expression="1 - w0.amplitude - w1.amplitude",
    )
    result = fit(_graph(a, tie), MeasurementData(x=X, y=y), OPTIONS)
    weights = [result.parameters[f"w{j}.amplitude"].value for j in range(3)]
    expected = np.linalg.lstsq(a[:, :2] - a[:, 2:], y - a[:, 2], rcond=None)[0]
    np.testing.assert_allclose(weights[:2], expected, rtol=1e-12)
    assert abs(sum(weights) - 1.0) <= 1e-9


def test_a_free_width_is_refused() -> None:
    """A fit and its description refuse the same request."""
    graph = FitGraph(nodes=[gaussian("p", amplitude=1.0, center=0.0, sigma=1.0)])
    data = MeasurementData(x=X, y=np.exp(-X))
    with pytest.raises(SpecError, match="not linear in") as info:
        fit(graph, data, OPTIONS)
    assert info.value.kind == "unsupported_by_solver"
    assert [p.kind for p in describe(graph, [ROWS], options=OPTIONS).problems] == [
        "unsupported_by_solver",
    ]
