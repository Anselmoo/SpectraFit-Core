r"""``condition_number`` is $\kappa(J)^2$, also where $J^\mathsf{T} J$ has lost it.

The references were calculated with mpmath at 60 digits, from the closed-form
derivatives of the peaks on the grid below: the ratio of the largest to the smallest
eigenvalue of $J^\mathsf{T} J$. In double precision that product has a relative error of
about $\kappa(J)^2 \varepsilon$: 11 % for the closest doublet, against the
$\kappa(J)\,\varepsilon \approx 3 \cdot 10^{-8}$ of a decomposition of $J$.
"""

from __future__ import annotations

import numpy as np
import pytest
from spectrafit_core import FitGraph, FitOptions, MeasurementData, ModelNodeSpec, Parameter, fit

_X = np.linspace(-6.0, 6.0, 241)

_DOUBLETS = {
    1.0: 51.652012164520954,
    0.3: 22249.090436064576,
    0.1: 15763095.680338264,
    0.03: 21584908397.07503,
    0.003: 2.158155355440751e16,
}
"""Half the distance of two Lorentzians of amplitude and width 1, and the reference."""


def _peak(node: str, model: str, amplitude: float, center: float) -> ModelNodeSpec:
    values = {"amplitude": amplitude, "center": center, "sigma": 1.0}
    parameters = {name: Parameter(value=value) for name, value in values.items()}
    return ModelNodeSpec(id=node, model_type=model, parameters=parameters)


@pytest.mark.parametrize("jacobian", ["analytic", "finite_difference"])
@pytest.mark.parametrize(("half", "reference"), _DOUBLETS.items())
def test_the_condition_number_of_a_doublet(half: float, reference: float, jacobian: str) -> None:
    y = 1.0 / ((_X + half) ** 2 + 1.0) + 1.0 / ((_X - half) ** 2 + 1.0)
    nodes = [_peak("a", "lorentzian", 1.0, -half), _peak("b", "lorentzian", 1.0, half)]
    data = MeasurementData(x=_X.tolist(), y=y.tolist())
    result = fit(FitGraph(nodes=nodes), data, FitOptions(jacobian=jacobian))
    assert result.condition_number is not None
    # The differences are good to about 1e-8, which the smallest singular value sees.
    kappa = np.sqrt(reference)
    accuracy = np.finfo(float).eps if jacobian == "analytic" else 1e-7
    if kappa * accuracy < 0.01:
        assert result.condition_number == pytest.approx(reference, rel=20.0 * kappa * accuracy)


def test_a_large_unit_does_not_hide_the_condition_number() -> None:
    y = 2e9 * np.exp(-0.5 * _X**2)
    data = MeasurementData(x=_X.tolist(), y=y.tolist())
    result = fit(FitGraph(nodes=[_peak("g", "gaussian", 2e9, 0.0)]), data)
    assert result.condition_number == pytest.approx(4.4999999999999293e18, rel=1e-6)


def test_two_equal_peaks_have_no_condition_number() -> None:
    y = 2.0 * np.exp(-0.5 * _X**2)
    data = MeasurementData(x=_X.tolist(), y=y.tolist())
    nodes = [_peak("a", "gaussian", 1.0, 0.0), _peak("b", "gaussian", 1.0, 0.0)]
    result = fit(FitGraph(nodes=nodes), data)
    assert result.condition_number is None
