"""The ``parameter_unidentified`` result warning through the Python boundary.

A peak the data do not reach has zero Jacobian columns: its parameters have no
standard error and the warning names exactly them, while the other peak keeps
its standard errors (the covariance on the identifiable subspace, with null
rows and columns for the dead peak), on the LM family and on VarPro. A well-determined
fit never carries it, and the typed mirror accepts only the known kinds.
"""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError
from spectrafit_core import FitOptions, MeasurementData, ResultWarning, fit
from spectrafit_core.compose import compose, gaussian

N = 121


def _data() -> MeasurementData:
    x = np.linspace(-5.0, 5.0, N)
    rng = np.random.default_rng(3)
    y = 2.0 * np.exp(-((x - 0.0) ** 2) / (2.0 * 0.8**2)) + 0.01 * rng.standard_normal(N)
    return MeasurementData(x=x.tolist(), y=y.tolist())


@pytest.mark.parametrize("solver", ["lm", "trf", "varpro", "auto"])
def test_a_peak_outside_the_data_is_named(solver: str) -> None:
    graph = compose(
        [
            gaussian("a", amplitude=1.8, center=0.1, sigma=0.9),
            # Centred 1000 units away: zero on every point, so the data do not
            # depend on any of its parameters.
            gaussian("b", amplitude=1.0, center=1000.0, sigma=1.0),
        ],
    ).build()
    result = fit(graph, _data(), FitOptions(solver=solver))
    unidentified = [w for w in result.warnings if w.kind == "parameter_unidentified"]
    assert len(unidentified) == 1, result.warnings
    keys = unidentified[0].message.split(": ", 1)[1].split(";", 1)[0].split(", ")
    assert keys == ["b.amplitude", "b.center", "b.sigma"], keys
    for k, p in result.parameters.items():
        assert (p.stderr is None) == k.startswith("b."), (k, p.stderr)
    order = result.covariance_param_order
    assert result.covariance is not None
    assert order is not None
    for i, k in enumerate(order):
        assert (result.covariance[i][i] is None) == k.startswith("b."), k


def test_a_well_determined_fit_does_not_warn() -> None:
    graph = compose([gaussian("a", amplitude=1.8, center=0.1, sigma=0.9)]).build()
    for solver in ("lm", "trf", "varpro"):
        result = fit(graph, _data(), FitOptions(solver=solver))
        assert result.warnings == [], (solver, result.warnings)
        assert all(p.stderr is not None for p in result.parameters.values())


def test_the_mirror_accepts_the_kind_and_nothing_else() -> None:
    warning = ResultWarning(kind="parameter_unidentified", message="b.center")
    assert warning.kind == "parameter_unidentified"
    with pytest.raises(ValidationError):
        ResultWarning.model_validate({"kind": "collapsed_component", "message": ""})
    with pytest.raises(ValidationError):
        ResultWarning.model_validate({"kind": "parameter_unidentified", "message": "", "keys": []})
