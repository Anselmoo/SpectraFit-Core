r"""Standard errors at an active bound: a Monte Carlo of the conditional covariance.

A Gaussian with a linear background, truth amplitude 2.0 with the bound
``amplitude <= 2.0`` (the bound is the truth, so about half of the noise
realisations end on it), 321 points, noise $\sigma = 0.05$, 4000 fixed-seed
realisations fitted with ``solver="lm"`` in one batch call.

For the fits that end on the bound, the engine holds the amplitude: it is
flagged (``at_bound="upper"``), has no standard error (``stderr_reason=
"at_bound"``), and the other standard errors come from the covariance over
the other free parameters, which is their covariance conditional on the
bound. Checked against the sampling distribution of those fits:

* the mean reported standard error of ``p.sigma`` (the parameter most
  correlated with the amplitude) is within 5 % of the empirical standard
  deviation of ``p.sigma`` over the fits on the bound. With about 2000 such
  fits the empirical SD has about 1.6 % Monte Carlo error; the full matrix,
  which keeps the held column, overstates it by about 11 %;
* 68 % coverage of every free parameter not on the bound, over all fits, lies
  in $[0.64, 0.73]$ (a sanity bound; the full matrix also meets it).
"""

from __future__ import annotations

import numpy as np
from spectrafit_core import (
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
)
from spectrafit_core.batch import fit_batch

_X = np.linspace(-8.0, 8.0, 321)
_TRUTH = {"p.amplitude": 2.0, "p.center": 0.5, "p.sigma": 1.0, "b.slope": 0.3, "b.intercept": 1.0}
_N = 4000


def _graph() -> FitGraph:
    """Gaussian with ``amplitude <= 2.0`` plus a free linear background.

    Returns:
        The graph.
    """
    return FitGraph(
        nodes=[
            ModelNodeSpec(
                id="p",
                model_type=ModelType.GAUSSIAN,
                parameters={
                    "amplitude": Parameter(value=1.4, max=2.0),
                    "center": Parameter(value=0.2),
                    "sigma": Parameter(value=1.3),
                },
            ),
            ModelNodeSpec(
                id="b",
                model_type=ModelType.LINEAR,
                parameters={"slope": Parameter(value=0.0), "intercept": Parameter(value=0.0)},
            ),
        ],
    )


def test_conditional_stderr_matches_the_sampling_spread_at_the_bound() -> None:
    """At-bound fits: conditional SE of sigma within 5 % of its empirical SD."""
    rng = np.random.default_rng(20261129)
    clean = 2.0 * np.exp(-((_X - 0.5) ** 2) / 2.0) + 0.3 * _X + 1.0
    data = [
        MeasurementData(x=_X.tolist(), y=(clean + rng.normal(0.0, 0.05, _X.size)).tolist())
        for _ in range(_N)
    ]
    outcomes = fit_batch(_graph(), data, FitOptions(solver="lm"), threads=4, compact=True)
    at_bound_sigma: list[float] = []
    at_bound_se: list[float] = []
    covered = {k: 0 for k in _TRUTH if k != "p.amplitude"}
    counted = dict.fromkeys(covered, 0)
    for r in outcomes:
        assert isinstance(r, FitResult), r
        assert r.success, r.message
        amp = r.parameters["p.amplitude"]
        if amp.at_bound is not None:
            assert amp.at_bound == "upper"
            assert amp.value == 2.0
            assert amp.stderr is None
            assert amp.stderr_reason == "at_bound"
            assert [w.kind for w in r.warnings] == ["parameter_at_bound"]
            at_bound_sigma.append(r.parameters["p.sigma"].value)
            se = r.parameters["p.sigma"].stderr
            assert se is not None
            at_bound_se.append(se)
        else:
            assert amp.stderr is not None
            assert amp.stderr_reason is None
            assert r.warnings == []
        for key in covered:
            p = r.parameters[key]
            assert p.stderr is not None, key
            counted[key] += 1
            covered[key] += abs(p.value - _TRUTH[key]) <= p.stderr
    n_bound = len(at_bound_sigma)
    assert 1500 <= n_bound <= 2500, n_bound
    empirical = float(np.std(at_bound_sigma, ddof=1))
    reported = float(np.mean(at_bound_se))
    assert abs(reported / empirical - 1.0) <= 0.05, (reported, empirical, n_bound)
    for key, n_in in covered.items():
        coverage = n_in / counted[key]
        assert 0.64 <= coverage <= 0.73, (key, coverage)
