"""One pull per independent parameter: tied targets leave the pull pool.

A parameter tied by an ``expr_edges`` expression (``p1.sigma = p0.sigma``,
``p1.center = p0.center + gap``) is not an independent estimate: its pull is an
exact copy of its source's. The pooled pulls of a profile (which feed the
gated ``sigma_calibration`` test and the web pull view) and the sidecar
``true_params`` (which W2b recomputes coverage from) must therefore carry the
source key and drop the target key. A case without ties is unchanged.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from oracles import _engine_profile
from oracles._engine_base import ProfileContext
from oracles._engine_profile import _build_profile, independent_true_params
from oracles.backends import BackendOutcome
from oracles.backends._lmfit import LmfitBackend
from oracles.cases import BenchCase, CaseSpec, GaussianSpec, build_catalog, materialize

_N_MC = 3


def _two_gaussians(edges: list[dict[str, str]]) -> BenchCase:
    """Materialize a two-Gaussian case with the given ``expr_edges``.

    Args:
        edges: Serialised expression edges; ``[]`` for an untied case.

    Returns:
        The materialized case.
    """
    spec = CaseSpec(
        id="tied-pulls-test",
        name="two gaussians (tied-pulls test)",
        category="tied",
        difficulty=0.1,
        components=[
            GaussianSpec(amplitude=2.0, center=-1.0, sigma=0.5),
            GaussianSpec(amplitude=1.5, center=1.0, sigma=0.5),
        ],
        x_min=-4.0,
        x_max=4.0,
        n_points=60,
        noise=0.02,
        expr_edges=edges,
    )
    return materialize(spec)


_SHARED_SIGMA = [{"target_node": "p1", "target_param": "sigma", "expression": "p0.sigma"}]


def _outcome(case: BenchCase) -> BackendOutcome:
    """A converged outcome at the truth, with a stderr for every key.

    Args:
        case: The case whose truth the outcome reproduces.

    Returns:
        A ``BackendOutcome`` carrying a positive stderr for each truth key,
        tied keys included (what lmfit reports for an ``expr=`` parameter).
    """
    truth = case.true_params
    return BackendOutcome(
        backend="lmfit",
        success=True,
        r2=0.99,
        chi2=1.0,
        reduced_chi2=1.0,
        aic=0.0,
        bic=0.0,
        n_iter=5,
        params=dict(truth),
        param_stderr=dict.fromkeys(truth, 0.1),
        best_fit=np.asarray(case.y, dtype=float),
        cost_history=[1.0, 0.5],
        gradient_norm_history=[1.0, 0.1],
        history_source="reconstructed",
        timing_ms=[1.0, 1.1, 1.2],
    )


def _fake_monte_carlo(
    backend: object,
    case: BenchCase,
    n_mc: int,
) -> tuple[
    list[float],
    list[dict[str, float]],
    list[dict[str, float | None]],
    dict[str, list[float]],
]:
    """MC stand-in: shifted estimates with a positive stderr on every key.

    Args:
        backend: Unused; kept for signature parity with ``_monte_carlo``.
        case: The case whose truth the estimates are shifted from.
        n_mc: Number of MC samples to emit.

    Returns:
        The same tuple shape as ``_monte_carlo``.
    """
    del backend
    truth = case.true_params
    ests = [{k: v + 0.01 * (k_mc + 1) for k, v in truth.items()} for k_mc in range(n_mc)]
    ses: list[dict[str, float | None]] = [dict.fromkeys(truth, 0.1) for _ in range(n_mc)]
    series: dict[str, list[float]] = {
        "r2": [0.99] * n_mc,
        "rmse": [0.02] * n_mc,
        "red_chi2": [1.0] * n_mc,
        "iters": [5.0] * n_mc,
        "perr": [1.0] * n_mc,
    }
    return [1.0] * n_mc, ests, ses, series


def _profile_and_sidecar(
    case: BenchCase,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[float], dict[str, Any]]:
    """Run ``_build_profile`` with a stubbed MC and return pulls and sidecar audit.

    Args:
        case: The case to profile.
        monkeypatch: Pytest fixture used to stub the MC and scaling refits.

    Returns:
        The pooled pulls of the profile and the sidecar ``audit`` entry.
    """
    monkeypatch.setattr(_engine_profile, "_monte_carlo", _fake_monte_carlo)
    monkeypatch.setattr(_engine_profile, "_scaling", lambda *_a, **_k: [])
    ctx = ProfileContext(baseline=1.0, min_aic=0.0, min_bic=0.0, ngrid=[], n_mc=_N_MC)
    sink: dict[tuple[str, str], dict[str, Any]] = {}
    prof = _build_profile(
        LmfitBackend(),
        _outcome(case),
        case,
        1.0,
        ctx,
        list(range(case.x.size)),
        raw_sink=sink,
        audit=True,
    )
    return prof.uncertainty.pulls, sink[(case.id, "lmfit")]["audit"]


def test_tied_target_leaves_pull_pool_and_sidecar(monkeypatch: pytest.MonkeyPatch) -> None:
    """Shared-sigma case: ``p1.sigma`` is dropped, ``p0.sigma`` is kept."""
    case = _two_gaussians(_SHARED_SIGMA)
    pulls, audit = _profile_and_sidecar(case, monkeypatch)

    assert all(s["p1.sigma"] is not None and s["p1.sigma"] > 0 for s in audit["mc_ses"])
    assert "p1.sigma" not in audit["true_params"]
    assert "p0.sigma" in audit["true_params"]
    assert set(audit["true_params"]) == set(case.true_params) - {"p1.sigma"}
    assert len(pulls) == _N_MC * (len(case.true_params) - 1)


def test_untied_case_is_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without ties every truth key is pooled and written to the sidecar."""
    case = _two_gaussians([])
    pulls, audit = _profile_and_sidecar(case, monkeypatch)

    assert audit["true_params"] == case.true_params
    assert len(pulls) == _N_MC * len(case.true_params)
    assert independent_true_params(case) == case.true_params


def test_offset_tie_drops_target_center() -> None:
    """``p1.center = p0.center + gap`` drops ``p1.center``; values are untouched."""
    edges = [{"target_node": "p1", "target_param": "center", "expression": "p0.center + 2.0"}]
    case = _two_gaussians(edges)
    out = independent_true_params(case)

    expected = {k: v for k, v in case.true_params.items() if k != "p1.center"}
    assert out == expected


def test_catalog_tied_cases_drop_exactly_their_targets() -> None:
    """Every catalog case with ties loses exactly its edge targets, each a real key."""
    tied = [c for c in build_catalog() if c.spec.expr_edges]
    assert len(tied) >= 4
    for case in tied:
        targets = {f"{e['target_node']}.{e['target_param']}" for e in case.spec.expr_edges}
        assert targets <= set(case.true_params), case.id
        out = independent_true_params(case)
        assert set(out) == set(case.true_params) - targets, case.id
        assert all(out[k] == case.true_params[k] for k in out), case.id


_UNTIED = _two_gaussians([])
_KEYS = sorted(_UNTIED.true_params)


@settings(max_examples=50, deadline=None)
@given(targets=st.sets(st.sampled_from(_KEYS)))
def test_any_target_set_is_removed_and_values_kept(targets: set[str]) -> None:
    """For any set of edge targets the result is truth minus targets, values unchanged."""
    edges = [
        {"target_node": k.split(".")[0], "target_param": k.split(".")[1], "expression": "1.0"}
        for k in sorted(targets)
    ]
    case = _UNTIED.model_copy(
        update={"spec": _UNTIED.spec.model_copy(update={"expr_edges": edges})},
    )
    out = independent_true_params(case)

    assert out == {k: v for k, v in _UNTIED.true_params.items() if k not in targets}
