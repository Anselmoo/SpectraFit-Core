"""Wire W2b — 1σ stderr coverage verification.

For a well-conditioned case run over an MC ensemble, the fraction of recovered
parameter values within ±stderr of truth must be ~68%. If a backend over-reports
confidence (small stderr → low coverage), the user is misled even when r² looks
great. This is the deepest verification gap this suite closes.

Coverage check:
  - For each easy/well-conditioned case, run the fit N_TRIALS times with fresh
    MC noise realizations (same truth, different noise).
  - For each backend that reports param_stderr > 0, compute the fraction of
    trials where |estimated - true| ≤ stderr.
  - Assert that coverage ≈ 68% (±10 points).
  - SKIP if no backend exposes stderr (a known gap).
"""

from __future__ import annotations

import numpy as np
import pytest
from oracles.backends import get_backends
from oracles.cases import build_catalog, curve
from oracles.engine import _safe_fit

# Expected share of a normal error inside one standard error.
EXPECTED = 0.6827

# Number of draws and limit, from the binomial distribution: with 400 draws the share scatters
# by sqrt(0.6827 * 0.3173 / 400) = 0.0233, so the limit is 4.3 times that. Fewer draws would need
# a wider limit: 50 of them scatter by 0.066. A stderr that is 20 % too small gives 0.576, which
# the limit finds in about six of ten runs; one that is 30 % too small gives 0.516, found almost always.
N_TRIALS = 400
COVERAGE_TOL = 0.10


@pytest.fixture(scope="module")
def catalog():
    """Load the full benchmark catalog."""
    return build_catalog()


@pytest.fixture(scope="module")
def backends():
    """Load all available backends."""
    return list(get_backends())


def extract_true_params(case) -> dict[str, float]:
    """Extract ground-truth parameter values from a case."""
    true_params = {}
    for i, comp in enumerate(case.comp_true):
        params = comp.to_params()
        for key, val in params.items():
            true_params[f"p{i}.{key}"] = val
    return true_params


def _get_easy_case_ids():
    """Helper to get easy case IDs for parametrize."""
    catalog = build_catalog()
    easy_cases = [c for c in catalog if c.category == "easy" and c.recover]
    return [pytest.param(c.id, id=c.id) for c in easy_cases[:5]]


@pytest.mark.skipif(
    not (list(get_backends()) and build_catalog()),
    reason="bench engine unavailable",
)
@pytest.mark.parametrize("case_id", _get_easy_case_ids())
def test_one_sigma_coverage_well_conditioned(case_id, backends, catalog):
    """For easy/well-conditioned cases, every supported backend must show ≈68% 1σ coverage.

    Run the fit N_TRIALS times with different MC seeds; count how many trials
    have |estimated - true| ≤ stderr for each parameter. Should be ~68%.
    """
    case = next((c for c in catalog if c.id == case_id), None)
    if case is None:
        pytest.skip(f"case {case_id} not found")

    if not case.recover:
        pytest.skip("case has no recoverable parameters")

    true_params = extract_true_params(case)
    if not true_params:
        pytest.skip("case has no true_params")

    inside_counts: dict[str, dict[str, int]] = {}

    # Compute the clean fit once (truth curve)
    base = curve(case.x, case.comp_true)

    # Run the fit N_TRIALS times with fresh MC noise realizations
    for trial in range(N_TRIALS):
        # Generate fresh noise realization
        rng = np.random.default_rng(1000 + trial)
        y = base + rng.normal(0.0, case.spec.noise, case.x.size)

        # Create a new case with the noisy data
        spec = case.spec.model_copy(update={"id": f"{case.id}__mc{trial}"})
        mc_case = case.model_copy(update={"spec": spec, "y": y})

        for backend in backends:
            # Each backend fits the noisy case
            outcome = _safe_fit(backend, mc_case, n_reps=1)
            if outcome is None:
                continue

            params = outcome.params or {}
            stderrs = outcome.param_stderr or {}

            for pname, true_val in true_params.items():
                est = params.get(pname)
                err = stderrs.get(pname)

                # Skip if parameter not fitted or stderr not available
                if est is None or err is None or err <= 0:
                    continue

                # Check if fitted value is within 1σ of truth
                inside = abs(est - true_val) <= err
                inside_counts.setdefault(backend.name, {}).setdefault(pname, 0)
                if inside:
                    inside_counts[backend.name][pname] += 1

    if not inside_counts:
        pytest.skip(
            f"no backend exposed param_stderrs > 0 on {case.id} — "
            "stderr reporting is incomplete (a known gap)",
        )

    # Assert coverage ≈ 68% for each backend/parameter pair
    for backend_name, params in inside_counts.items():
        for pname, count in params.items():
            coverage = count / N_TRIALS
            assert abs(coverage - EXPECTED) < COVERAGE_TOL, (
                f"backend={backend_name} param={pname} case={case.id}: "
                f"coverage={coverage:.2%} (expected {EXPECTED:.1%} ± {COVERAGE_TOL:.0%})"
            )
