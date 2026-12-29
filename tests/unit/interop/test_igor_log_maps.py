"""The two logarithmic fit functions of Igor Pro give the same curve as their nodes."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from spectrafit_core import MeasurementData, ModelNodeSpec, compose, evaluate, fit
from spectrafit_core.interop import igor

_X = np.linspace(0.1, 100.0, 50)


def _curve(nodes: tuple[ModelNodeSpec, ...]) -> npt.NDArray[np.float64]:
    values = {f"{n.id}.{k}": p.value for n in nodes for k, p in n.parameters.items()}
    data = MeasurementData(x=_X, y=np.zeros_like(_X))
    return np.asarray(evaluate(compose(list(nodes)).build(), values, data))


@pytest.mark.parametrize(("a", "b"), [(0.3, 1.7), (-2.0, -0.4), (12.0, 250.0)])
def test_log(a: float, b: float) -> None:
    nodes = igor.log("bg", a=a, b=b)
    assert [n.model_type.value for n in nodes] == ["logarithmic", "constant"]
    shift = nodes[0].parameters["x_off"]
    assert (shift.value, shift.vary) == (0.0, False)
    want = a + b * np.log10(_X)
    assert np.abs(_curve(nodes) - want).max() <= 1e-13 * np.abs(want).max()


@pytest.mark.parametrize(
    ("y0", "amplitude", "x_off"),
    [(0.3, 1.7, 0.0), (-2.0, -0.4, 5.5), (12.0, 250.0, -0.05)],
)
def test_shifted_ln(y0: float, amplitude: float, x_off: float) -> None:
    nodes = igor.shifted_ln("bg", y0=y0, amplitude=amplitude, x_off=x_off)
    assert nodes[0].parameters["x_off"].vary
    want = y0 + amplitude * np.log(x_off + _X)
    assert np.abs(_curve(nodes) - want).max() <= 1e-13 * np.abs(want).max()


def test_the_nodes_are_ready_for_a_fit() -> None:
    truth = 0.3 + 1.7 * np.log10(_X)
    result = fit(
        compose(list(igor.log("bg", a=0.0, b=1.0))).build(),
        MeasurementData(x=_X, y=truth),
    )
    assert result.success
    assert result.params["bg.amplitude"].value * np.log(10.0) == pytest.approx(1.7, rel=1e-9)
    assert result.params["bg_offset.c"].value == pytest.approx(0.3, rel=1e-9)
