"""Unit tests for the spectrafit backend κ(J) wiring.

The Rust kernel emits ``FitResult.condition_number`` = κ(JᵀJ) = κ(J)².
The benchmark axis uses κ(J) (what scipy's ``np.linalg.cond(jac)`` returns).
So the adapter must forward √(condition_number) — not the raw value — when
building ``BackendOutcome.jacobian_condition_number``.

This test file pins the ``_jacobian_kappa`` helper that performs the conversion
and the cap, then verifies the end-to-end wire through ``extract()``.
"""

from __future__ import annotations

import numpy as np
import pytest
from oracles.backends._spectrafit import _KAPPA_CAP, SpectraFitBackend, _jacobian_kappa
from oracles.cases import BenchCase, CaseSpec, GaussianSpec
from oracles.engine import run_suite


class TestJacobianKappaHelper:
    """Pure-function tests for ``_jacobian_kappa``."""

    def test_known_value_sqrt(self) -> None:
        """condition_number=16.0 → κ(J)=4.0 (sqrt of Gram condition number)."""
        assert _jacobian_kappa(16.0) == pytest.approx(4.0)

    def test_none_input_returns_none(self) -> None:
        """None condition_number → None jacobian_condition_number."""
        assert _jacobian_kappa(None) is None

    def test_zero_returns_zero(self) -> None:
        """Degenerate 0 condition number → 0.0 (sqrt(0) = 0)."""
        assert _jacobian_kappa(0.0) == pytest.approx(0.0)

    def test_one_returns_one(self) -> None:
        """Perfect conditioning: κ(JᵀJ)=1 → κ(J)=1."""
        assert _jacobian_kappa(1.0) == pytest.approx(1.0)

    def test_large_value_is_capped(self) -> None:
        """Extremely large condition_number is capped at _KAPPA_CAP, not inf."""
        from oracles.backends._spectrafit import _KAPPA_CAP

        result = _jacobian_kappa(float("inf"))
        # inf input → cap applies (sqrt(inf) would be inf; we cap)
        assert result is None or result == pytest.approx(_KAPPA_CAP)

    def test_huge_finite_value_caps_at_kappa_cap(self) -> None:
        """√(1e40) = 1e20 > _KAPPA_CAP=1e16, so result is clamped to 1e16."""
        from oracles.backends._spectrafit import _KAPPA_CAP

        result = _jacobian_kappa(1e40)
        assert result == pytest.approx(_KAPPA_CAP)

    def test_nan_returns_none(self) -> None:
        """Non-finite (NaN) condition_number → None."""
        assert _jacobian_kappa(float("nan")) is None

    def test_negative_returns_none(self) -> None:
        """Negative condition_number (ill-formed) → None, not a complex sqrt."""
        assert _jacobian_kappa(-1.0) is None

    def test_realistic_value(self) -> None:
        """Realistic κ(JᵀJ)=1e8 → κ(J)=1e4 (moderately ill-conditioned)."""
        result = _jacobian_kappa(1e8)
        assert result == pytest.approx(1e4, rel=1e-9)


def _two_peaks(distance: float, solver: str = "lm", unit: float = 1.0) -> BenchCase:
    """Two Gaussians of one shape; at ``distance`` 0 only their sum is determined."""
    half = 0.5 * distance
    peaks = [GaussianSpec(amplitude=2.0 * unit, center=c, sigma=1.0) for c in (-half, half)]
    x = np.linspace(-6.0, 6.0, 121)
    noise = 0.01 * np.random.default_rng(5).standard_normal(x.size)
    y = unit * (sum(2.0 * np.exp(-0.5 * (x - p.center) ** 2) for p in peaks) + noise)
    spec = CaseSpec(
        id="two-peaks",
        name="Two peaks",
        category="edge",
        difficulty=1.0,
        components=peaks,
        x_min=-6.0,
        x_max=6.0,
        n_points=x.size,
        noise=0.01 * unit,
        solver_hint=solver,
    )
    return BenchCase(spec=spec, x=x, y=y, comp_true=peaks, comp_guess=peaks)


class TestIllConditionedInTheSuite:
    """The flag of a real fit, from the engine to ``SuiteMetric``."""

    @pytest.mark.parametrize("solver", ["lm", "trf", "varpro", "auto"])
    def test_a_rank_deficient_fit_is_ill_conditioned(self, solver: str) -> None:
        """Equal peaks have no condition number, and that must not read as "not computed"."""
        backend = SpectraFitBackend()
        case = _two_peaks(0.0, solver)
        outcome = backend.fit(case, 1)
        assert outcome.jacobian_condition_number == _KAPPA_CAP
        (row,) = run_suite([case], [backend], n_reps=1, baseline_solver_id="spectrafit")
        assert row.m["spectrafit"].ill_conditioned is True

    def test_units_beyond_working_precision_are_ill_conditioned(self) -> None:
        """All parameters are determined, but the amplitudes are of order 1e16."""
        case = _two_peaks(4.0, unit=1e16)
        assert SpectraFitBackend().fit(case, 1).jacobian_condition_number == _KAPPA_CAP

    @pytest.mark.parametrize(("solver", "flag"), [("lm", False), ("varpro", None)])
    def test_separate_peaks_are_not(self, solver: str, flag: bool | None) -> None:
        """At full rank ``varpro`` computes no condition number, so its flag stays empty."""
        backend = SpectraFitBackend()
        case = _two_peaks(4.0, solver)
        (row,) = run_suite([case], [backend], n_reps=1, baseline_solver_id="spectrafit")
        assert row.m["spectrafit"].ill_conditioned is flag
