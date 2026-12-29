"""Property test: 50 random masks, masked fit == deleted fit, bit for bit.

Parameters, standard errors, chi2 and the covariance of a masked fit equal the
fit of the data with the masked points deleted, compared exactly.
"""

from __future__ import annotations

import numpy as np
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from spectrafit_core import FitGraph, MeasurementData, fit
from spectrafit_core.compose import compose, gaussian

N = 60


def _graph() -> FitGraph:
    return compose([gaussian("g", amplitude=2.5, center=0.2, sigma=0.9)]).build()


_X = np.linspace(-4.0, 4.0, N)
_Y = 3.0 * np.exp(-((_X - 0.4) ** 2) / (2.0 * 0.7**2)) + 0.02 * np.sin(13.0 * _X)
_SIGMA = 0.02 + 0.01 * (np.arange(N) % 4)

# At least n_free + 1 = 4 used points.
_masks = st.lists(st.booleans(), min_size=N, max_size=N).filter(lambda m: m.count(False) >= 4)


@settings(max_examples=50, deadline=None, suppress_health_check=[HealthCheck.filter_too_much])
@given(mask=_masks, with_sigma=st.booleans())
def test_masked_fit_equals_deleted_fit(mask: list[bool], with_sigma: bool) -> None:
    m = np.asarray(mask, dtype=bool)
    keep = ~m
    sigma = _SIGMA.tolist() if with_sigma else None
    masked = fit(
        _graph(),
        MeasurementData(x=_X.tolist(), y=_Y.tolist(), sigma=sigma, mask=mask),
    )
    deleted = fit(
        _graph(),
        MeasurementData(
            x=_X[keep].tolist(),
            y=_Y[keep].tolist(),
            sigma=None if sigma is None else _SIGMA[keep].tolist(),
        ),
    )
    assert masked.chi2 == deleted.chi2
    assert masked.dof == deleted.dof
    assert masked.covariance == deleted.covariance
    for key, p in deleted.parameters.items():
        assert masked.parameters[key].value == p.value
        assert masked.parameters[key].stderr == p.stderr
    assert masked.n_points_used == int(keep.sum())
    assert deleted.n_points == deleted.n_points_used == int(keep.sum())
