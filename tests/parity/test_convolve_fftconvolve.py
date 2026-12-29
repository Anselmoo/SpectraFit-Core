"""The convolution of the engine against ``scipy.signal.fftconvolve``.

The reference builds the inputs on the longer axis itself and convolves them with weights that
come from SciPy, mode ``valid``: only points on which the whole kernel lies are kept, which are the points of
the data. The kernels are longer than 64 points, so the engine takes its Fourier transform.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.signal import fftconvolve
from scipy.special import voigt_profile
from spectrafit_core import FitGraph, MeasurementData, ModelNodeSpec, Operator, Parameter

STEP = 0.05
X = np.arange(401) * STEP
SKEWED = [1.0 + (i % 11) + 0.05 * i for i in range(121)]


def _shifts(half: int) -> np.ndarray:
    return np.arange(-half, half + 1) * STEP


#: Kernel, options, parameters, points to each side and the shape by SciPy.
KERNELS = {
    "gaussian": ({"window": 4.0}, {"sigma": 0.4}, 80, np.exp(-0.5 * (_shifts(80) / 0.4) ** 2)),
    "lorentzian": ({}, {"gamma": 0.3}, 400, 1.0 / (1.0 + (_shifts(400) / 0.3) ** 2)),
    "voigt": (
        {"window": 15.0},
        {"sigma": 0.25, "gamma": 0.2},
        300,
        voigt_profile(_shifts(300), 0.25, 0.2),
    ),
    "tabulated": ({"table": SKEWED, "table_step": STEP}, {}, 60, np.array(SKEWED)),
}


def _node(name: str, model: str, **values: float) -> ModelNodeSpec:
    parameters = {key: Parameter(value=value) for key, value in values.items()}
    return ModelNodeSpec(id=name, model_type=model, parameters=parameters)


def _inputs(x: np.ndarray) -> np.ndarray:
    peak = 3.0 * np.exp(-0.5 * ((x - 7.3) / 0.6) ** 2)
    line = 1.5 / (1.0 + ((x - 11.2) / 0.35) ** 2)
    return peak + line + 0.2 + 0.03 * x


@pytest.mark.parametrize("kernel", KERNELS)
def test_valid_mode_matches_scipy(kernel: str) -> None:
    options, values, half, shape = KERNELS[kernel]
    graph = FitGraph(
        nodes=[
            _node("peak", "gaussian", amplitude=3.0, center=7.3, sigma=0.6),
            _node("line", "lorentzian", amplitude=1.5, center=11.2, sigma=0.35),
            _node("bg", "linear", slope=0.03, intercept=0.2),
        ],
        operators=[
            Operator(
                id="resolution",
                kind="broaden",
                inputs=["peak", "line", "bg"],
                kernel=kernel,
                parameters={key: Parameter(value=value) for key, value in values.items()},
                **options,
            ),
        ],
    )
    owners = [*graph.nodes, *graph.operators]
    at = {f"{o.id}.{name}": p.value for o in owners for name, p in o.parameters.items()}
    got = graph.eval(at, MeasurementData(x=X, y=np.zeros_like(X)))

    longer = np.arange(-half, X.size + half) * STEP
    expected = fftconvolve(_inputs(longer), shape / shape.sum(), mode="valid")
    assert got.shape == expected.shape == X.shape
    assert np.max(np.abs(got - expected)) <= 1e-12 * np.max(np.abs(expected))
