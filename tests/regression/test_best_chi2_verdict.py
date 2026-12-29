r"""The four complex cases that fail at a competitive chi2: is there a point to reach?

CX-014, CX-015, CX-017 and CX-020 end with ``success=False`` although no fit in the same
basin has a lower residual sum of squares. Before that verdict can be repaired, a
stationary point must exist inside the bounds. ``best_chi2_references.json`` holds the
minimum of each basin from an independent Newton iteration at 60 digits; the tests here
check it in double precision against numpy models of their own.

**CX-014, CX-015** (skewed Gaussians) **and CX-017** (exponentially modified Gaussians):
the minimum exists and lies *on* the lower bound $\gamma = 10^{-6}$ of one component.
All other gradient components vanish there, the reduced Hessian is positive definite and
the multiplier of the bound is positive, so it is a strict local minimum. For the skewed
Gaussian the shift of the centre absorbs the first order in $\gamma$, the width and the
height the second, so chi2 rises only with $\gamma^3$ and the multiplier is about
$10^{-14}$.

The Gauss-Newton measure does not fade out towards this bound. In exact arithmetic the
scaled column of $\gamma$ stays independent of the others for every $\gamma$ above it, and
the predicted decrease keeps its value ($3 \times 10^{-4}$ to $7 \times 10^{-3}$); on the
bound, with the rest converged, the component is held and the measure is 0. A fit that
ends merely near the bound is therefore not stationary by this measure. (In double
precision the skewed Gaussian's column also counts as dependent, and the measure as 0,
within a few $10^{-6}$ of $\gamma = 0$.)

**CX-020**: there is no stationary point to reach. Two components lose their exponential
tail, $\gamma \to \infty$ without an upper bound. With $\tau = 1/\gamma$, chi2 is
$\chi^2_\infty + a_1 \tau_1^3 + a_2 \tau_2^3$ to leading order, $a_i > 0$: it falls all
the way to the pure Gaussians and the infimum is not attained. The predicted decrease
tends to $7.7 \times 10^{-3}$, not to 0.

"Best" means best in the basin. For CX-017 and CX-020 the file also holds a feasible
point of lower chi2 elsewhere; both use a component of negative amplitude.

**The pin.** Each case fails while it is in ``KNOWN_FAILURES`` and must leave that list
once it succeeds.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
from oracles.backends import get_backends
from oracles.cases import BenchCase, build_catalog
from oracles.known_failures import KNOWN_FAILURES, KnownFailure, stale_entry_message
from scipy.optimize import least_squares
from scipy.special import erf, erfc, erfcx
from spectrafit_core import FitResult, fit
from test_solver_verdict_matrix import GN_TOL, held_at_bound, projected_share

REFERENCES: dict[str, dict[str, Any]] = json.loads(
    Path(__file__).with_name("best_chi2_references.json").read_text(),
)["cases"]
ON_BOUND = ("CX-014", "CX-015", "CX-017")
AT_INFINITY = "CX-020"
NAMES = ("amplitude", "center", "sigma", "gamma")
SHAPE_MIN = 1e-6  # lower bound of every sigma and gamma in the benchmark graphs
# Largest chi2 excess of the solver's end point over the reference, relative.
END_POINT_EXCESS = {"CX-014": 1e-11, "CX-015": 1e-11, "CX-017": 1e-11, "CX-020": 1e-4}

Values = dict[str, float]


class EndPoint(NamedTuple):
    """The default-path fit of one case and its independent measure."""

    result: FitResult
    chi2: float
    gn: float


def _skewed(x: np.ndarray, a: float, c: float, s: float, g: float) -> tuple[np.ndarray, np.ndarray]:
    """Skewed Gaussian and its derivatives by (amplitude, center, sigma, gamma)."""
    z = (x - c) / s
    bell = np.exp(-0.5 * z**2)
    skew = 1.0 + erf(g * z / np.sqrt(2.0))
    slope = 2.0 / np.sqrt(2.0 * np.pi) * np.exp(-0.5 * (g * z) ** 2)
    by_center = a * bell * (z * skew - g * slope) / s
    return a * bell * skew, np.stack(
        [bell * skew, by_center, by_center * z, a * bell * z * slope],
        axis=1,
    )


def _emg(x: np.ndarray, a: float, c: float, s: float, g: float) -> tuple[np.ndarray, np.ndarray]:
    """Exponentially modified Gaussian of area ``a`` and its four derivatives."""
    u = (c + g * s * s - x) / (np.sqrt(2.0) * s)
    bell = np.exp(-0.5 * ((x - c) / s) ** 2)
    tail = np.exp(np.minimum(g * (c - x) + 0.5 * (g * s) ** 2, 0.0)) * erfc(np.minimum(u, 0.0))
    ec = np.where(u >= 0.0, bell * erfcx(np.maximum(u, 0.0)), tail)
    eg = 2.0 / np.sqrt(np.pi) * bell
    half = 0.5 * a * g
    return half * ec, np.stack(
        [
            0.5 * g * ec,
            half * (g * ec - eg / (np.sqrt(2.0) * s)),
            half * (g * g * s * ec - eg * (np.sqrt(2.0) * g - u / s)),
            0.5 * a * ec + half * ((c - x + g * s * s) * ec - eg * s / np.sqrt(2.0)),
        ],
        axis=1,
    )


def _case(case_id: str) -> BenchCase:
    return next(c for c in build_catalog() if c.id == case_id)


def _keys(case: BenchCase) -> list[str]:
    return [f"p{i}.{name}" for i in range(len(case.comp_guess)) for name in NAMES]


def _residual(case: BenchCase, values: Values) -> tuple[np.ndarray, np.ndarray]:
    """``y - model`` and the model Jacobian, columns in the order of ``_keys``."""
    r, columns = case.y.copy(), []
    for i, component in enumerate(case.comp_guess):
        shape = _skewed if component.model == "skewed_gaussian" else _emg
        f, jac = shape(case.x, *(values[f"p{i}.{name}"] for name in NAMES))
        r -= f
        columns.append(jac)
    return r, np.hstack(columns)


def _chi2(case: BenchCase, values: Values) -> float:
    r, _ = _residual(case, values)
    return float(r @ r)


def _gn(case: BenchCase, values: Values) -> float:
    """Relative Gauss-Newton predicted decrease, components on the shape bound held."""
    r, jac = _residual(case, values)
    grad = -2.0 * jac.T @ r
    held = [
        held_at_bound(
            values[key],
            grad[k],
            (SHAPE_MIN if key.endswith(("sigma", "gamma")) else -np.inf, np.inf),
            SHAPE_MIN,
        )
        for k, key in enumerate(_keys(case))
    ]
    return projected_share(jac[:, ~np.array(held)], r)


def _refit(case: BenchCase, values: Values, fixed: set[str]) -> tuple[Values, float]:
    """scipy's MINPACK fit of every parameter not in ``fixed``, from ``values``."""
    keys = _keys(case)
    free = [k for k, key in enumerate(keys) if key not in fixed]

    def full(q: np.ndarray) -> Values:
        return values | {keys[k]: float(v) for k, v in zip(free, q, strict=True)}

    out = least_squares(
        lambda q: -_residual(case, full(q))[0],
        [values[keys[k]] for k in free],
        lambda q: _residual(case, full(q))[1][:, free],
        method="lm",
        x_scale="jac",
        ftol=1e-15,
        xtol=1e-15,
        gtol=1e-15,
        max_nfev=2000,
    )
    return full(out.x), 2.0 * float(out.cost)


def _moved(ref: dict[str, Any], values: Values, gamma: float) -> Values:
    """``values`` with the bound parameter at ``gamma``, along the valley it lies in."""
    key = ref["bound_parameter"]
    moved = values | {key: gamma}
    if "product_kept_with" in ref:
        moved[ref["product_kept_with"]] *= values[key] / gamma
    return moved


def _reference(case_id: str, gamma: float | None = None) -> Values:
    """The reference parameters; with ``gamma``, the free shape parameters set to it.

    On a bound the parameter moves along the valley it is degenerate in: for the
    exponentially modified Gaussian the product of amplitude and ``gamma`` is kept. At
    infinity the mean and the variance of the component are kept.
    """
    ref = REFERENCES[case_id]
    values = {k: float(v) for k, v in ref["parameters"].items() if v is not None}
    if ref["minimum"] == "on_bound":
        return values if gamma is None else _moved(ref, values, gamma)
    assert gamma is not None, "the limit has no finite gamma"
    for node in ref["gaussian_limit"]:
        values[f"{node}.gamma"] = gamma
        values[f"{node}.center"] -= 1.0 / gamma
        values[f"{node}.sigma"] = float(np.sqrt(values[f"{node}.sigma"] ** 2 - gamma**-2))
    return values


def _guess(case: BenchCase) -> Values:
    return {
        f"p{i}.{name}": float(component.to_params()[name])
        for i, component in enumerate(case.comp_guess)
        for name in NAMES
    }


def _end_point(case_id: str) -> EndPoint:
    """The benchmark's default-path fit of ``case_id``."""
    case = _case(case_id)
    backend = next(b for b in get_backends(tolerance_mode="default") if b.name == "spectrafit")
    result = fit(*backend.build(case))
    values = {key: float(result.parameters[key].value) for key in _keys(case)}
    return EndPoint(result, _chi2(case, values), _gn(case, values))


# ------------------------------------------------------------------ the reference minima


@pytest.mark.parametrize("case_id", ON_BOUND)
def test_a_stationary_point_exists_on_the_bound(case_id: str) -> None:
    """The reference reproduces its chi2, lies in the box and is stationary there."""
    case, ref = _case(case_id), REFERENCES[case_id]
    values = _reference(case_id)
    assert values[ref["bound_parameter"]] == SHAPE_MIN
    assert min(v for k, v in values.items() if k.endswith(("sigma", "gamma"))) == SHAPE_MIN
    assert _chi2(case, values) == pytest.approx(float(ref["chi2"]), rel=1e-12)
    assert float(ref["bound_multiplier"]) > 0
    assert float(ref["smallest_scaled_hessian_eigenvalue"]) > 0
    r, jac = _residual(case, values)
    others = [k for k, key in enumerate(_keys(case)) if key != ref["bound_parameter"]]
    assert projected_share(jac[:, others], r) < 1e-12


@pytest.mark.parametrize("case_id", ON_BOUND)
def test_chi2_rises_away_from_the_bound(case_id: str) -> None:
    """The profile over the bound parameter increases, so its multiplier is positive."""
    case, ref = _case(case_id), REFERENCES[case_id]
    profile = [
        _refit(case, _reference(case_id, gamma), {ref["bound_parameter"]})[1]
        for gamma in (SHAPE_MIN, 0.01, 0.03, 0.1)
    ]
    assert profile[0] == pytest.approx(float(ref["chi2"]), rel=1e-12)
    assert np.all(np.diff(profile) > 1e-10), profile


@pytest.mark.parametrize("case_id", ON_BOUND)
def test_the_measure_does_not_vanish_next_to_the_bound(case_id: str) -> None:
    """The valley is not stationary at distances from the bound where the fits stop."""
    case, ref = _case(case_id), REFERENCES[case_id]
    for gamma in (3e-5, 1e-4, 1e-3):
        values, _ = _refit(case, _reference(case_id, gamma), {ref["bound_parameter"]})
        assert _gn(case, values) > 100 * GN_TOL, gamma


@pytest.mark.parametrize("case_id", ON_BOUND)
def test_scipy_reaches_the_reference_from_the_benchmark_guess(case_id: str) -> None:
    """With the parameter on its bound, MINPACK goes from the guess to the same minimum."""
    case, ref = _case(case_id), REFERENCES[case_id]
    start = _moved(ref, _guess(case), SHAPE_MIN)
    _, chi2 = _refit(case, start, {ref["bound_parameter"]})
    assert chi2 == pytest.approx(float(ref["chi2"]), rel=1e-10)


def test_cx020_has_no_minimum_at_finite_gamma() -> None:
    """chi2 falls towards the Gaussian limit and the measure stays far from stationary."""
    case, ref = _case(AT_INFINITY), REFERENCES[AT_INFINITY]
    fixed = {f"{node}.gamma" for node in ref["gaussian_limit"]}
    limit = float(ref["chi2"])
    chi2, gn = [], []
    for gamma in (20.0, 40.0, 100.0, 300.0):
        values, value = _refit(case, _reference(AT_INFINITY, gamma), fixed)
        chi2.append(value)
        gn.append(_gn(case, values))
    assert np.all(np.diff(chi2) < 0), chi2
    assert chi2[-1] > limit
    assert chi2[-1] == pytest.approx(limit, rel=1e-6)
    assert min(gn) > 1000 * GN_TOL, gn
    assert all(float(a) > 0 for a in ref["dchi2_dtau3"].values())


@pytest.mark.parametrize("case_id", ["CX-017", AT_INFINITY])
def test_the_basin_is_not_the_global_minimum(case_id: str) -> None:
    """A feasible point elsewhere has a lower chi2, with a negative amplitude."""
    point = REFERENCES[case_id]["lower_point_elsewhere"]
    assert min(v for k, v in point.items() if k.endswith(("sigma", "gamma"))) >= SHAPE_MIN
    assert min(v for k, v in point.items() if k.endswith("amplitude")) < 0
    assert _chi2(_case(case_id), point) < float(REFERENCES[case_id]["chi2"]) * (1 - 1e-3)


# ------------------------------------------------------------------------------ the pin


def _verdict_problem(
    case_id: str,
    *,
    success: bool,
    gn: float,
    listed: tuple[KnownFailure, ...],
) -> str | None:
    """What contradicts the known-failure list, or ``None``."""
    entry = next((kf for kf in listed if kf.case_id == case_id), None)
    if entry is None:
        return None if success else f"{case_id} is not listed and fails"
    if success:
        return stale_entry_message(entry)
    return None if gn > GN_TOL else f"{case_id} is stationary but refused"


@pytest.mark.parametrize("case_id", sorted(REFERENCES))
def test_the_case_fails_exactly_while_it_is_listed(case_id: str) -> None:
    """The verdict matches the list, and the end point lies in the reference's basin."""
    end = _end_point(case_id)
    problem = _verdict_problem(
        case_id,
        success=end.result.success,
        gn=end.gn,
        listed=KNOWN_FAILURES,
    )
    assert problem is None, problem
    best = float(REFERENCES[case_id]["chi2"])
    assert -1e-12 < end.chi2 / best - 1 < END_POINT_EXCESS[case_id]


def test_a_listed_case_that_succeeds_is_reported() -> None:
    """The pin's own logic, for each combination of listed, success and measure."""
    entry = next(kf for kf in KNOWN_FAILURES if kf.failure_class == "non_stationary_stop")
    name = entry.case_id

    def problem(*, success: bool, gn: float, listed: bool) -> str | None:
        return _verdict_problem(name, success=success, gn=gn, listed=(entry,) if listed else ())

    assert problem(success=False, gn=1.0, listed=True) is None
    assert problem(success=True, gn=0.0, listed=True) == stale_entry_message(entry)
    assert problem(success=True, gn=1.0, listed=True) == stale_entry_message(entry)
    assert problem(success=True, gn=0.0, listed=False) is None
    assert problem(success=False, gn=1.0, listed=False) == f"{name} is not listed and fails"
    assert problem(success=False, gn=GN_TOL, listed=True) == f"{name} is stationary but refused"
    above = float(np.nextafter(GN_TOL, 1.0))
    assert problem(success=False, gn=above, listed=True) is None
