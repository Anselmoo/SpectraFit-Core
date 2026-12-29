"""A masked fit is the fit of the deleted data, bit for bit, for generated masks.

Parameters, standard errors, covariance, $\\chi^2$, reduced $\\chi^2$ and the
degrees of freedom are compared through their shortest round-trip decimals,
which are equal exactly when the doubles are, through ``fit`` and through the
JSON entry point ``_core.fit``.
"""

from __future__ import annotations

import json

import numpy as np
import numpy.typing as npt
from hypothesis import given, settings
from hypothesis import strategies as st
from spectrafit_core import FitOptions, FitResult, MeasurementData, _core, fit
from spectrafit_core.compose import compose, gaussian

_N = 60
_X = np.linspace(-4.0, 4.0, _N)
_Y = 3.0 * np.exp(-((_X - 0.4) ** 2) / (2.0 * 0.7**2)) + 0.02 * np.random.default_rng(
    3,
).standard_normal(_N)
_SIGMA = np.asarray(0.02 + 0.01 * (np.arange(_N) % 5), dtype=np.float64)

Mask = npt.NDArray[np.bool_]


def _data(mask: Mask | None, keep: Mask, sigma: npt.NDArray[np.float64] | None) -> MeasurementData:
    return MeasurementData(
        x=_X[keep].tolist(),
        y=_Y[keep].tolist(),
        sigma=None if sigma is None else sigma[keep].tolist(),
        mask=None if mask is None else mask.tolist(),
    )


def _fingerprint(result: FitResult) -> str:
    return json.dumps(
        {
            "parameters": {k: (p.value, p.stderr) for k, p in result.parameters.items()},
            "chi2": result.chi2,
            "reduced_chi2": result.reduced_chi2,
            "dof": result.dof,
            "covariance": result.covariance,
        },
        sort_keys=True,
    )


@settings(max_examples=50, deadline=None, derandomize=True)
@given(
    masked=st.lists(st.integers(0, _N - 1), unique=True, max_size=_N - 4),
    weighted=st.booleans(),
)
def test_masking_equals_deleting(masked: list[int], weighted: bool) -> None:
    mask = np.zeros(_N, dtype=bool)
    mask[masked] = True
    everything = np.ones(_N, dtype=bool)
    sigma = _SIGMA if weighted else None
    graph = compose([gaussian("g", amplitude=2.5, center=0.2, sigma=0.9)]).build()

    with_mask = _data(mask, everything, sigma)
    deleted = _data(None, ~mask, sigma)
    want = _fingerprint(fit(graph, deleted))
    assert _fingerprint(fit(graph, with_mask)) == want
    raw = _core.fit(
        graph.model_dump_json(),
        with_mask.model_dump_json(),
        FitOptions().model_dump_json(),
    )
    assert _fingerprint(FitResult.model_validate_json(raw)) == want


def test_a_large_sigma_is_not_a_deletion() -> None:
    """The comparison sees points that are weighted down to a thousandth instead of removed."""
    mask = np.arange(_N) % 4 == 0
    everything = np.ones(_N, dtype=bool)
    graph = compose([gaussian("g", amplitude=2.5, center=0.2, sigma=0.9)]).build()
    downweighted = _data(None, everything, np.where(mask, 1.0, _SIGMA))
    deleted = _data(None, ~mask, _SIGMA)
    got = json.loads(_fingerprint(fit(graph, downweighted)))
    want = json.loads(_fingerprint(fit(graph, deleted)))
    for name in ("parameters", "chi2", "covariance"):
        assert got[name] != want[name], name
    assert abs(got["chi2"] / want["chi2"] - 1.0) > 1e-9
