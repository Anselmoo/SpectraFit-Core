"""``FitOptions(jacobian="finite_difference")`` end to end through the PyO3 boundary.

The Rust tests in ``crates/spectrafit-solver/src/jacobian_mode_tests.rs`` prove
the per-kernel switch (every kernel's Jacobian equals an independent
forward-difference reference to 1e-12 relative in the forced mode, and the
analytic mode is the executor Jacobian bit for bit). These tests prove the
option crosses the Python boundary on both entry points (``fit`` and
``fit_fast``) and reaches the solver:

* the forced mode converges to the analytic optimum to finite-difference
  accuracy, while its post-fit standard errors come from the
  finite-difference Jacobian, so it is not bit-identical to the analytic one;
* the default is unchanged: omitting the field and passing ``"analytic"`` give
  bit-identical results;
* ``solver="varpro"`` rejects the forced mode instead of silently running
  analytic derivatives.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from spectrafit_core import (
    ExprEdge,
    FitGraph,
    FitOptions,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    fit,
    fit_fast,
)

_SOLVERS = ("lm", "lm-legacy", "trf", "geodesic", "dogleg", "newton-cg", "irls", "global")


def _data() -> MeasurementData:
    x = np.linspace(-1.0, 5.0, 80)
    y = 5.0 * np.exp(-0.5 * ((x - 2.0) / 0.5) ** 2) + 0.02 * np.sin(7.0 * x)
    return MeasurementData(x=x.tolist(), y=y.tolist())


def _graph() -> FitGraph:
    return FitGraph(
        nodes=[
            ModelNodeSpec(
                id="g",
                model_type=ModelType.GAUSSIAN,
                parameters={
                    "amplitude": Parameter(value=4.0),
                    "center": Parameter(value=1.8),
                    "sigma": Parameter(value=0.6),
                },
            ),
        ],
    )


@pytest.mark.parametrize("solver", _SOLVERS)
def test_forced_fd_converges_to_the_analytic_optimum(solver: str) -> None:
    seed = 42 if solver == "global" else None
    analytic = fit(_graph(), _data(), FitOptions(solver=solver, seed=seed))
    forced = fit(
        _graph(),
        _data(),
        FitOptions(solver=solver, jacobian="finite_difference", seed=seed),
    )
    assert analytic.success
    assert forced.success, forced.message
    stderr_differs = False
    for key, p_an in analytic.parameters.items():
        p_fd = forced.parameters[key]
        assert p_fd.value == pytest.approx(p_an.value, rel=1e-5, abs=1e-8), key
        stderr_differs |= p_fd.stderr != p_an.stderr
    assert stderr_differs, f"{solver}: fd-mode stderr must come from the FD Jacobian"


def test_forced_fd_reaches_fit_fast() -> None:
    """``fit_fast`` (the benchmark's timed entry point) honours the option too."""
    analytic, _ = fit_fast(_graph(), _data(), FitOptions(solver="lm"))
    forced, _ = fit_fast(_graph(), _data(), FitOptions(solver="lm", jacobian="finite_difference"))
    assert forced.success
    assert any(
        forced.parameters[k].stderr != analytic.parameters[k].stderr for k in analytic.parameters
    )


def test_default_is_bit_identical_to_explicit_analytic() -> None:
    implicit = fit(_graph(), _data(), FitOptions(solver="lm"))
    explicit = fit(_graph(), _data(), FitOptions(solver="lm", jacobian="analytic"))
    for key, p in implicit.parameters.items():
        assert p.value == explicit.parameters[key].value
        assert p.stderr == explicit.parameters[key].stderr
    assert implicit.chi2 == explicit.chi2


def test_varpro_rejects_forced_fd() -> None:
    with pytest.raises(ValueError, match="finite_difference"):
        fit(_graph(), _data(), FitOptions(solver="varpro", jacobian="finite_difference"))


def _peak_fit(
    jacobian: str,
    center: float,
    width: float,
    scale: float | None,
    *,
    tied: bool,
    bounded: bool,
) -> Any:
    """A Gaussian on a constant, its position off by a third of a width."""
    x = center + width * np.linspace(-8.0, 8.0, 161)
    noise = 0.02 * np.random.default_rng(5).normal(size=x.size)
    y = 3.0 * np.exp(-0.5 * ((x - center) / width) ** 2) + 0.5 + noise
    position = Parameter(value=center - width / 3, scale=scale)
    if bounded:  # below the optimum, so that the last steps go inwards
        position = Parameter(value=center - width / 3, max=center - width / 50, scale=scale)
    nodes = [
        ModelNodeSpec(
            id="g",
            model_type=ModelType.GAUSSIAN,
            parameters={
                "amplitude": Parameter(value=2.5),
                "center": position,
                "sigma": Parameter(value=1.2 * width, min=0.1 * width),
            },
        ),
        ModelNodeSpec(
            id="b",
            model_type=ModelType.CONSTANT,
            parameters={"c": Parameter(value=0.4)},
        ),
    ]
    edges = []
    if tied:
        y = y + 2.0 * np.exp(-0.5 * ((x - center - 3 * width) / width) ** 2)
        second = {
            "amplitude": Parameter(value=1.5),
            "center": Parameter(value=center, vary=False),
            "sigma": Parameter(value=width, vary=False),
        }
        nodes.append(ModelNodeSpec(id="h", model_type=ModelType.GAUSSIAN, parameters=second))
        edges = [
            ExprEdge(
                target_node="h",
                target_param="center",
                expression=f"g.center + {3 * width!r}",
            ),
            ExprEdge(target_node="h", target_param="sigma", expression="g.sigma"),
        ]
    return fit(
        FitGraph(nodes=nodes, expr_edges=edges),
        MeasurementData(x=x.tolist(), y=y.tolist()),
        FitOptions.model_validate({"solver": "lm", "jacobian": jacobian}),
    )


@pytest.mark.parametrize(
    ("tied", "bounded"),
    [(False, False), (True, False), (False, True)],
    ids=["free", "tie", "bound"],
)
@pytest.mark.parametrize("scale", [None, 100.0])
@pytest.mark.parametrize(("center", "width"), [(0.0, 1.0), (0.0, 1e-4), (7100.0, 0.01)])
def test_the_step_follows_the_width_and_not_the_position(
    center: float,
    width: float,
    scale: float | None,
    *,
    tied: bool,
    bounded: bool,
) -> None:
    r"""The forced mode gives the standard errors of the exact derivatives.

    A step $\sqrt\epsilon\,\max(|\theta|, 1)$ changes them by up to 5e-5 at position 0 with width
    1e-4 and by 1.5e-4 at position 7100 with a tie. There the position of the second peak is
    rounded after the step, which limits the derivative to $\sqrt{\epsilon c/\sigma}$ = 1.3e-5.
    """
    exact = _peak_fit("analytic", center, width, scale, tied=tied, bounded=bounded)
    forced = _peak_fit("finite_difference", center, width, scale, tied=tied, bounded=bounded)
    assert exact.success
    assert forced.success
    limit = 1.3e-5 if tied and center else 1e-6
    for name, p in exact.parameters.items():
        q = forced.parameters[name]
        assert (p.stderr is None) == (q.stderr is None), name
        if p.stderr:
            assert q.stderr == pytest.approx(p.stderr, rel=limit), name
            assert abs(q.value - p.value) <= limit * p.stderr, name


def test_a_large_fit_is_the_same_on_every_number_of_threads() -> None:
    """The columns are shared out over the threads, and no number of the result depends on it."""
    x = np.linspace(-2.0, 20.0, 2000)
    centers = [2.0 * k for k in range(10)]
    y = sum(3.0 * np.exp(-0.5 * ((x - c - 0.05) / 0.5) ** 2) for c in centers)
    y = y + 0.02 * np.sin(7.0 * x)
    graph = FitGraph(
        nodes=[
            ModelNodeSpec(
                id=f"p{k}",
                model_type=ModelType.GAUSSIAN,
                parameters={
                    "amplitude": Parameter(value=2.5, scale=10.0 if k == 0 else None),
                    "center": Parameter(value=c),
                    "sigma": Parameter(value=0.55),
                },
            )
            for k, c in enumerate(centers)
        ],
        expr_edges=[
            ExprEdge(target_node=f"p{k}", target_param="sigma", expression=f"p{k - 5}.sigma")
            for k in range(5, 10)
        ],
    )
    data = MeasurementData(x=x.tolist(), y=y.tolist())
    options = FitOptions(solver="lm", jacobian="finite_difference")
    one, *more = (
        fit(graph, data, options, threads=threads).model_dump_json() for threads in (1, 2, 8)
    )
    assert '"success":true' in one
    assert more == [one, one]
