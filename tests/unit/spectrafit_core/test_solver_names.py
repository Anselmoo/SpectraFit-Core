"""A solver name is matched whole."""

from __future__ import annotations

import pytest
from spectrafit_core import FitOptions, MeasurementData, fit
from spectrafit_core.compose import compose, gaussian
from spectrafit_core.exceptions import SpecError


@pytest.mark.parametrize("solver", ["irlsfoo", "irlsfoo:cauchy", "irls_huber", "irls ", "IRLS"])
def test_a_name_that_only_begins_with_irls_is_unknown(solver: str) -> None:
    data = MeasurementData(x=[0.0, 1.0, 2.0, 3.0], y=[2.0, 1.2, 0.3, 0.0])
    graph = compose([gaussian("g", amplitude=2.0, center=0.0, sigma=1.0)]).build()
    options = FitOptions(solver=solver)
    with pytest.raises(SpecError) as info:
        fit(graph, data, options)
    assert info.value.kind == "unrecognised_solver"
    assert f"'{solver}'" in str(info.value)
