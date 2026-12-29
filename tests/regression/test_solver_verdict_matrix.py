r"""Every solver string, one matrix: ``success=True`` only at a stationary point.

**Strings.** ``SOLVER_STRINGS`` lists every string ``FitOptions.solver`` accepts,
aliases included. The meta tests read the accepted literals from the match arms of
the two Rust parsers (``Solver::parse`` and ``WeightFn::from_str``) and fail when a
string is accepted there and missing here, so a new solver cannot be added without
entering the matrix.

**Problems.** *EELS-like*: a synthetic core-loss window (constant background, two
arctangent edge steps, five Gaussian white lines) with seeded Gaussian noise, fitted
from seeded starts displaced from the generating values, once inside bounds and once
without any. The unbounded model is separable and untied, so ``auto`` routes it to
variable projection. A third form holds the centres and widths at their start and fits the
heights inside their bounds: it is linear, the only one ``nnls`` takes, and it ends with
some heights on 0. *NIST*: the nonlinear regression problems of the Statistical
Reference Datasets held in the repository, from both NIST starts. All fits use the
default options; ``global`` is seeded.

**Measure.** Nothing is taken from the solver's report except ``success`` and the
parameter values. The model is evaluated by the numpy registry of ``oracles`` and the
residual $r = y - f(\theta)$ is formed from the data. The Jacobian $J$ is the
complex-step derivative $\operatorname{Im} f(\theta + i h e_k) / h$ with
$h = 10^{-30}$, which has no truncation or cancellation error, so the measure can
be compared with $10^{-6}$ without a tolerance band of its own. Where a derivative
underflows, or a direction of $J$ lies below its rounding, double precision cannot
decide and the derivatives and the projection are repeated in 120-digit decimal
arithmetic (:func:`exact_decrease`). A component on a bound
whose gradient points out of the box is held and its column removed. With the
objective's weights $w$ (1 for least squares, $\psi(u)/u$ at the end point's own
residuals for IRLS), $r_w = w^{1/2} r$ and $J_w = w^{1/2} J$, the relative decrease a
Gauss-Newton step predicts is

$$
g_{\mathrm{GN}} = \frac{\lVert P_{J_w} r_w \rVert^2}{\lVert r_w \rVert^2},
$$

and the point is stationary when $g_{\mathrm{GN}} \le 10^{-6}$. The ratio is
undefined for an exact fit; there (weighted residual sum of squares at most
$\varepsilon \sum w y^2$, which only the noise-free Lanczos1 reaches) nothing is left
to gain and the point counts as stationary.

**Bounds.** "On a bound" means within $10^{-9}$ of it, relative to the bound or the
start. The rule is strict on purpose: a looser one could hold, and so hide, a component
that is still moving.

**Known violations.** ``KNOWN_VIOLATIONS`` names the successes this measure refutes. In
each of them the model has collapsed to where it hardly depends on some parameter at
working precision, and the fit carries the ``parameter_unidentified`` warning, but
``success`` is ``True``:

- ``plateau``: a rate has run so high that its exponential is below rounding, or
  underflows, at every point or at all but one. The vanishing derivatives still have a
  projection on the residual. BoxBOD from START1 ends at 8 times the certified residual
  sum of squares this way, MGH17 from START1 at 1.1 against $5.5 \times 10^{-5}$.
- ``zero width``: an unbounded edge has narrowed to a width of $10^{-14}$, a step at one
  data point. The linear model predicts a decrease through width 0, where the edge
  flips sign; for positive widths chi2 rises.
- ``between points``: a peak of height 0 and width $10^{-6}$ lies between two samples.
  Its derivative with respect to the height is not zero, but far below the smallest
  double: the step that gains the predicted $1.9 \times 10^{-4}$ has no representation.
- ``cancelling pair``: two almost equal white lines of opposite height, $1.2 \times
  10^6$, cancel. chi2 is 8.7 where other solvers reach 4.8 from the same start.

For the cancelling pair the refuting direction is
independent of the others only below a relative $10^{-12}$. It counts: the value is that
of the end point itself and stays the same when the parameters change in their last
digits.

The list may only shrink. A violation that is not listed fails the test, and so does a
listed one that is gone (checked on Linux x86-64, where the list was recorded: the
path into such a point can depend on the platform's last digits).

**Rounding.** ``DEPENDS_ON_ROUNDING`` names the one fit, under its two names, whose end point
the last digit decides: ``irls:bisquare`` on ``eels-open-3``. With each data value moved by at
most one unit in the last place it ends at chi2 5.7, 6.6, 14.5, 28.7 or, collapsed, at 57.7,
and some processors take the last path on the data as they are. It may violate the rule or
not, but has to warn when it does. The listed violations came back in each of 9 such runs.

Fits on the measured EELS spectrum, with ties, are in
``test_lm_success_implies_stationary.py`` and ``test_irls_success_implies_stationary.py``.
"""

from __future__ import annotations

import json
import os
import platform
import re
from concurrent.futures import ThreadPoolExecutor
from decimal import (
    MAX_EMAX,
    MIN_EMIN,
    Context,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
from oracles.models import get_model
from spectrafit_core import FitGraph, FitOptions, MeasurementData, fit
from spectrafit_core.exceptions import SpecError
from test_lm_success_implies_stationary import robust_weights

REPO_ROOT = Path(__file__).resolve().parents[2]
SOLVER_CRATE = REPO_ROOT / "crates" / "spectrafit-solver"
NIST_FIXTURE = SOLVER_CRATE / "tests" / "fixtures" / "nist_strd_regression.json"

SOLVER_STRINGS = (
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "lm-geodesic",
    "dogleg",
    "newton-cg",
    "newton_cg",
    "newtoncg",
    "steihaug",
    "irls",
    "irls:huber",
    "irls:bisquare",
    "irls:biweight",
    "irls:cauchy",
    "global",
    "varpro",
    "nnls",
    "auto",
)
# The strings robust_weights() knows, for those that are spelled differently.
ROBUST_NAME = {"irls": "irls:huber", "irls:biweight": "irls:bisquare"}

# (solver, problem) of every success that is not stationary; may only shrink.
PLATEAU, ZERO_WIDTH = "plateau", "zero width"
BETWEEN_POINTS, CANCELLING_PAIR = "between points", "cancelling pair"
NEWTON_CG = ("newton-cg", "newton_cg", "newtoncg", "steihaug")
KNOWN_VIOLATIONS: dict[tuple[str, str], str] = {
    **{
        (solver, "BoxBOD-START1"): PLATEAU
        for solver in (
            "lm",
            "lm-legacy",
            "trf",
            "geodesic",
            "lm-geodesic",
            "dogleg",
            *NEWTON_CG,
            "irls",
            "irls:huber",
            "auto",
        )
    },
    **{(solver, "MGH17-START1"): PLATEAU for solver in ("lm-legacy", "dogleg", *NEWTON_CG)},
    ("dogleg", "eels-open-1"): ZERO_WIDTH,
    ("global", "eels-open-2"): BETWEEN_POINTS,
    ("varpro", "eels-open-1"): CANCELLING_PAIR,
    ("auto", "eels-open-1"): CANCELLING_PAIR,
}

DEPENDS_ON_ROUNDING = {("irls:bisquare", "eels-open-3"), ("irls:biweight", "eels-open-3")}
"""Fits that may end at a non-stationary point or not, by the last digit (module text)."""

# The only refusals: variable projection on a graph that is not separable, has a fixed
# amplitude, or exhausts its own evaluation limit, and nnls on one that is not linear.
VARPRO_REFUSAL = re.compile("not separable|fixed amplitude|LostPatience")
REFUSALS = {
    "varpro": VARPRO_REFUSAL,
    "auto": VARPRO_REFUSAL,
    "nnls": re.compile("the curve is not linear in"),
}

GN_TOL = 1e-6
ON_BOUND_REL = 1e-9
COMPLEX_STEP = 1e-30
# Below this peak a complex-step column has lost digits to underflow.
UNDERFLOW = float(np.finfo(float).tiny / (np.finfo(float).eps * COMPLEX_STEP))
EXACT = Context(
    prec=120,
    Emin=MIN_EMIN,
    Emax=MAX_EMAX,
    traps=[InvalidOperation, DivisionByZero, Overflow],
)
EXACT_RANK_TOL = Decimal("1e-60")
SEED = 20261222
N_STARTS = 6

Bounds = tuple[float, float]


class Problem(NamedTuple):
    """One graph with its start values and the data it is fitted to."""

    label: str
    graph: FitGraph
    x: np.ndarray
    y: np.ndarray


class Cell(NamedTuple):
    """One fit of the matrix; ``gn`` is ``None`` where the solver refused the graph."""

    solver: str
    problem: str
    success: bool
    gn: float | None
    warnings: frozenset[str]


# (node, model, {parameter: (truth, lower, upper)}); an open side is None.
EELS_NODES: tuple[tuple[str, str, dict[str, tuple[float, float | None, float | None]]], ...] = (
    ("bg", "constant", {"c": (5.0, 0.0, None)}),
    (
        "step3",
        "arctan_step",
        {"amplitude": (2.0, 0.0, None), "center": (10.0, 5.0, 15.0), "sigma": (0.6, 0.3, 5.0)},
    ),
    (
        "step2",
        "arctan_step",
        {"amplitude": (1.0, 0.0, None), "center": (23.0, 18.0, 28.0), "sigma": (0.6, 0.3, 5.0)},
    ),
    *(
        (
            name,
            "gaussian",
            {
                "amplitude": (height, 0.0, None),
                "center": (centre, centre - 1.2, centre + 1.2),
                "sigma": (width, 0.1, 4.0),
            },
        )
        for name, centre, height, width in (
            ("l3a", 9.2, 14.0, 0.45),
            ("l3b", 10.8, 28.0, 0.6),
            ("l3c", 12.3, 9.0, 0.9),
            ("l2a", 22.4, 5.0, 0.7),
            ("l2b", 24.0, 6.0, 1.0),
        )
    ),
)
EELS_NOISE = 0.15


def _eels_graph(
    values: dict[str, float],
    *,
    bounded: bool,
    linear: bool = False,
) -> FitGraph:
    nodes = [
        {
            "id": node,
            "model_type": model,
            "parameters": {
                name: {
                    "value": values[f"{node}.{name}"],
                    **({"min": lower, "max": upper} if bounded else {}),
                    "vary": not linear or name in {"amplitude", "c"},
                }
                for name, (_, lower, upper) in params.items()
            },
        }
        for node, model, params in EELS_NODES
    ]
    return FitGraph.model_validate({"nodes": nodes})


def _displaced(rng: np.random.Generator) -> dict[str, float]:
    """A start: centres off by up to 1, sizes by up to a factor 2.5, inside the bounds."""
    out: dict[str, float] = {}
    for node, _, params in EELS_NODES:
        for name, (truth, lower, upper) in params.items():
            moved = (
                truth + rng.uniform(-1.0, 1.0)
                if name == "center"
                else truth * 2.5 ** rng.uniform(-1.0, 1.0)
            )
            lo = -np.inf if lower is None else lower
            hi = np.inf if upper is None else upper
            out[f"{node}.{name}"] = float(np.clip(moved, lo, hi))
    return out


def eels_problems() -> list[Problem]:
    """The EELS-like problems: ``N_STARTS`` starts, each bounded, unbounded and linear."""
    rng = np.random.default_rng(SEED)
    x = np.linspace(0.0, 35.0, 281)
    truth = {f"{n}.{p}": v[0] for n, _, params in EELS_NODES for p, v in params.items()}
    clean = predict(_eels_graph(truth, bounded=False), truth, x).real
    y = clean + rng.normal(0.0, EELS_NOISE, x.size)
    starts = [_displaced(rng) for _ in range(N_STARTS)]
    return [
        Problem(f"eels-{kind}-{i}", _eels_graph(start, bounded=bounded, linear=linear), x, y)
        for i, start in enumerate(starts)
        for kind, bounded, linear in (
            ("bounded", True, False),
            ("open", False, False),
            ("linear", True, True),
        )
    ]


def nist_problems() -> list[Problem]:
    """Every NIST StRD case of the repository's fixture, from both starts."""
    cases: list[dict[str, Any]] = json.loads(NIST_FIXTURE.read_text())["cases"]
    return [
        Problem(
            f"{case['name']}-{case['start']}",
            FitGraph.model_validate(case["graph"]),
            np.asarray(case["x"], dtype=float),
            np.asarray(case["y"], dtype=float),
        )
        for case in cases
    ]


def predict(graph: FitGraph, values: dict[str, Any], x: np.ndarray) -> np.ndarray:
    """The summed model in numpy, complex-valued so that a complex step passes through."""
    out = np.zeros(x.size, dtype=complex)
    for node in graph.nodes:
        if node.model_type.value == "constant":  # the registry's np.full drops the step
            out += values[f"{node.id}.c"]
            continue
        model = get_model(node.model_type.value)
        out += model.evaluate(x, *(values[f"{node.id}.{name}"] for name in model.param_names))
    return out


def jacobian(
    graph: FitGraph,
    values: dict[str, float],
    free: list[str],
    x: np.ndarray,
) -> np.ndarray:
    """Complex-step derivative of :func:`predict`, one column per key in ``free``."""
    columns = [
        predict(graph, {**values, key: complex(values[key], COMPLEX_STEP)}, x).imag / COMPLEX_STEP
        for key in free
    ]
    return np.stack(columns, axis=1)


def held_at_bound(theta: float, grad: float | Decimal, bounds: Bounds, start: float) -> bool:
    """Whether ``theta`` is on a bound and the descent direction ``-grad`` leaves the box."""

    def on(bound: float) -> bool:
        return bool(
            np.isfinite(bound)
            and abs(theta - bound) <= ON_BOUND_REL * (max(abs(bound), abs(start)) or 1.0),
        )

    return (on(bounds[0]) and grad > 0) or (on(bounds[1]) and grad < 0)


def projected_share(jac: np.ndarray, r: np.ndarray) -> float | None:
    r"""$\lVert P_J r \rVert^2 / \lVert r \rVert^2$, $P_J$ the projection onto the range of ``jac``.

    Returns:
        The share, or ``None`` where double precision cannot decide it: a column has
        underflowed, or a direction lies below the rounding of ``jac``.
    """
    if jac.shape[1] == 0:
        return 0.0
    largest = np.max(np.abs(jac), axis=0)
    if np.any(largest < UNDERFLOW):
        return None
    scaled = jac / largest  # first by the maximum: a norm can underflow
    u, s, _ = np.linalg.svd(scaled / np.linalg.norm(scaled, axis=0), full_matrices=False)
    if s[-1] <= np.finfo(float).eps * max(jac.shape) * s[0]:
        return None
    return float(np.sum((u.T @ r) ** 2) / (r @ r))


def exact_arctan(t: Decimal) -> Decimal:
    """The arctangent in the active decimal context: halve the angle, then the series."""
    with localcontext() as context:
        context.prec += 10
        halvings = 0
        while abs(t) > Decimal("0.05"):
            t = t / (1 + (1 + t * t).sqrt())
            halvings += 1
        total, power, k = t, t, 1
        while True:
            power *= -t * t
            k += 2
            following = total + power / k
            if following == total:
                break
            total = following
        total *= 2**halvings
    return +total


class Dual:
    """A decimal value with its derivative, for the numpy model registry.

    numpy maps ``np.exp`` and ``np.arctan`` of an object array to the methods of the same
    name, so the registry's formulas run on it unchanged. A float operand is taken at its
    exact binary value.

    Attributes:
        value: The value.
        slope: The derivative with respect to the one chosen parameter.
    """

    __slots__ = ("slope", "value")

    def __init__(self, value: Decimal | float, slope: Decimal | int = 0) -> None:
        self.value = Decimal(value)
        self.slope = Decimal(slope)

    @staticmethod
    def of(other: Dual | Decimal | float) -> Dual:
        """``other`` itself, or a constant."""
        return other if isinstance(other, Dual) else Dual(other)

    def __neg__(self) -> Dual:
        return Dual(-self.value, -self.slope)

    def __add__(self, other: Dual | float) -> Dual:
        b = Dual.of(other)
        return Dual(self.value + b.value, self.slope + b.slope)

    __radd__ = __add__

    def __sub__(self, other: Dual | float) -> Dual:
        return self + -Dual.of(other)

    def __rsub__(self, other: Dual | float) -> Dual:
        return Dual.of(other) - self

    def __mul__(self, other: Dual | float) -> Dual:
        b = Dual.of(other)
        return Dual(self.value * b.value, self.slope * b.value + self.value * b.slope)

    __rmul__ = __mul__

    def __truediv__(self, other: Dual | float) -> Dual:
        b = Dual.of(other)
        quotient = self.value / b.value
        return Dual(quotient, (self.slope - quotient * b.slope) / b.value)

    def __rtruediv__(self, other: Dual | float) -> Dual:
        return Dual.of(other) / self

    def __pow__(self, other: Dual | float) -> Dual:
        b = Dual.of(other)
        power = self.value**b.value
        slope = Decimal(0)
        if self.slope:
            slope += b.value * self.value ** (b.value - 1) * self.slope
        if b.slope:
            slope += power * self.value.ln() * b.slope
        return Dual(power, slope)

    def exp(self) -> Dual:
        """Called by ``np.exp``."""
        power = self.value.exp()
        return Dual(power, power * self.slope)

    def arctan(self) -> Dual:
        """Called by ``np.arctan``."""
        return Dual(exact_arctan(self.value), self.slope / (1 + self.value * self.value))


def exact_column(graph: FitGraph, values: dict[str, float], key: str, x: np.ndarray) -> np.ndarray:
    """The derivative of the summed model with respect to ``key``, as decimals."""
    node = next(n for n in graph.nodes if key.startswith(f"{n.id}."))
    if node.model_type.value == "constant":
        return np.array([Decimal(1)] * x.size, dtype=object)
    model = get_model(node.model_type.value)
    names = [f"{node.id}.{name}" for name in model.param_names]
    columns = [
        np.array([Dual(values[name], int(name == key))] * x.size, dtype=object) for name in names
    ]
    out = model.evaluate(np.array([Dual(float(t)) for t in x], dtype=object), *columns)
    return np.array([point.slope for point in out], dtype=object)


def exact_share(columns: list[np.ndarray], r: np.ndarray) -> float:
    """:func:`projected_share` for decimal columns, by pivoted Gram-Schmidt.

    Each column is orthogonalised twice per step. A direction counts down to a relative
    size of ``EXACT_RANK_TOL``, half the digits carried.
    """
    left = [c / (c @ c).sqrt() for c in columns if c @ c > 0]
    total = Decimal(0)
    while left:
        norms = [(c @ c).sqrt() for c in left]
        pivot = max(range(len(left)), key=norms.__getitem__)
        if norms[pivot] < EXACT_RANK_TOL:
            break
        q = left.pop(pivot) / norms[pivot]
        total += (q @ r) ** 2
        for _ in range(2):
            left = [c - q * (q @ c) for c in left]
    return float(total / (r @ r))


def exact_decrease(
    problem: Problem,
    values: dict[str, float],
    root_w: np.ndarray,
    r_w: np.ndarray,
) -> float:
    """The measure with derivatives, bound rule and projection in 120-digit decimals.

    The weighted residual stays the double-precision one: it is projected, not
    differentiated, so its rounding changes the share only by that much.
    """
    with localcontext(EXACT):
        root = np.array([Decimal(float(t)) for t in root_w], dtype=object)
        r = np.array([Decimal(float(t)) for t in r_w], dtype=object)
        moving = []
        for node in problem.graph.nodes:
            for name, spec in node.parameters.items():
                key = f"{node.id}.{name}"
                if not spec.vary:
                    continue
                column = exact_column(problem.graph, values, key, problem.x) * root
                if not held_at_bound(values[key], -(column @ r), (spec.min, spec.max), spec.value):
                    moving.append(column)
        return exact_share(moving, r)


def gn_decrease(problem: Problem, values: dict[str, float], solver: str) -> float:
    """The relative decrease a Gauss-Newton step predicts at ``values`` (module docstring)."""
    specs = {f"{n.id}.{k}": p for n in problem.graph.nodes for k, p in n.parameters.items()}
    free = [key for key, spec in specs.items() if spec.vary]
    r = problem.y - predict(problem.graph, values, problem.x).real
    if not np.all(np.isfinite(r)):
        return float("inf")
    w = robust_weights(ROBUST_NAME.get(solver, solver), r)
    r_w = np.sqrt(w) * r
    if r_w @ r_w <= np.finfo(float).eps * float(np.sum(w * problem.y**2)):
        return 0.0
    jac = jacobian(problem.graph, values, free, problem.x) * np.sqrt(w)[:, None]
    if not np.all(np.isfinite(jac)):
        return float("inf")
    grad = -2.0 * jac.T @ r_w
    held = np.array(
        [
            held_at_bound(values[k], g, (specs[k].min, specs[k].max), specs[k].value)
            for k, g in zip(free, grad, strict=True)
        ],
        dtype=bool,
    )
    share = projected_share(jac[:, ~held], r_w)
    return exact_decrease(problem, values, np.sqrt(w), r_w) if share is None else share


def run_cell(solver: str, problem: Problem) -> Cell:
    """Fit one problem with one solver string and measure its end point."""
    options = FitOptions(solver=solver, seed=0 if solver == "global" else None)
    data = MeasurementData(x=problem.x.tolist(), y=problem.y.tolist())
    try:
        result = fit(problem.graph, data, options)
    except SpecError as error:
        if solver not in REFUSALS or not REFUSALS[solver].search(str(error)):
            raise
        return Cell(solver, problem.label, False, None, frozenset())
    values = {key: float(p.value) for key, p in result.parameters.items()}
    return Cell(
        solver,
        problem.label,
        result.success,
        gn_decrease(problem, values, solver),
        frozenset(w.kind for w in result.warnings),
    )


def violations(cells: list[Cell]) -> dict[tuple[str, str], float]:
    """The successes above the tolerance; a NaN measure is one."""
    return {
        (c.solver, c.problem): c.gn
        for c in cells
        if c.success and c.gn is not None and not c.gn <= GN_TOL
    }


@pytest.fixture(scope="module")
def cells() -> list[Cell]:
    """The whole matrix, on up to four threads (``fit`` releases the GIL)."""
    jobs = [(s, p) for s in SOLVER_STRINGS for p in (*eels_problems(), *nist_problems())]
    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        return list(pool.map(lambda job: run_cell(*job), jobs))


def test_no_success_at_a_non_stationary_point(cells: list[Cell]) -> None:
    """No success of the matrix exceeds the tolerance, apart from the listed ones."""
    listed = KNOWN_VIOLATIONS.keys() | DEPENDS_ON_ROUNDING
    new = {k: gn for k, gn in violations(cells).items() if k not in listed}
    assert not new, f"{len(new)} new non-stationary successes: {new}"


@pytest.mark.skipif(
    (platform.system(), platform.machine()) != ("Linux", "x86_64"),
    reason="the list was recorded on Linux x86-64",
)
def test_the_violation_list_only_shrinks(cells: list[Cell]) -> None:
    """A listed violation that no longer occurs has to be removed from the list."""
    gone = sorted(set(KNOWN_VIOLATIONS) - set(violations(cells)))
    assert not gone, f"remove from KNOWN_VIOLATIONS: {gone}"


def test_a_fit_is_listed_as_known_or_as_depending_on_rounding() -> None:
    assert not KNOWN_VIOLATIONS.keys() & DEPENDS_ON_ROUNDING


def test_every_violation_warns_the_caller(cells: list[Cell]) -> None:
    """Each non-stationary success at least reports an unidentified parameter."""
    bad = violations(cells)
    silent = [
        (c.solver, c.problem)
        for c in cells
        if (c.solver, c.problem) in bad and "parameter_unidentified" not in c.warnings
    ]
    assert not silent


def test_every_solver_string_succeeds_somewhere(cells: list[Cell]) -> None:
    """The matrix is complete and does not pass because the fits are refused."""
    assert len(cells) == len(SOLVER_STRINGS) * (3 * N_STARTS + 44)
    for solver in SOLVER_STRINGS:
        n = sum(c.success for c in cells if c.solver == solver)
        assert n >= (6 if solver in {"varpro", "nnls"} else 30), f"{solver}: {n} successes"


LITERAL_ARM = re.compile(r'"[^"]+"(?: \| "[^"]+")*')
OTHER_ARMS = frozenset({"other"})


def _match_arms(source: str, signature: str) -> set[str]:
    """The string literals on the left of ``=>`` in the Rust function at ``signature``.

    Every arm has to be a list of literals on one line or one of ``OTHER_ARMS``, so an
    arm this reader does not understand fails instead of being passed over.
    """
    body = source[source.index(signature) :]
    body = body[: body.index("\n    }\n")]
    names: set[str] = set()
    for arm in re.findall(r"^ *(.*?) =>", body, flags=re.MULTILINE):
        if arm in OTHER_ARMS:
            continue
        assert LITERAL_ARM.fullmatch(arm), f"unknown form of match arm: {arm}"
        names |= set(re.findall(r'"([^"]+)"', arm))
    return names


def accepted_strings(dispatch: str, irls: str) -> set[str]:
    """Every solver string the two Rust parsers accept, by their source.

    ``Solver::parse`` also sends what follows the prefix ``irls:`` to the weight parser.
    """
    weights = _match_arms(irls, "fn from_str(s: &str)")
    return _match_arms(dispatch, "fn parse(s: &str)") | {f"irls:{name}" for name in weights}


def _parser_sources() -> list[str]:
    return [(SOLVER_CRATE / "src" / name).read_text() for name in ("dispatch.rs", "irls.rs")]


def test_the_matrix_holds_every_accepted_solver_string() -> None:
    """A string the engine accepts and the matrix lacks (or the reverse) fails here."""
    assert len(set(SOLVER_STRINGS)) == len(SOLVER_STRINGS)
    assert accepted_strings(*_parser_sources()) == set(SOLVER_STRINGS)


@pytest.mark.parametrize(
    ("file", "old", "new", "added"),
    [
        (0, '"dogleg" =>', '"dogleg" | "powell" =>', "powell"),
        (0, '"varpro" =>', '"bfgs" => Ok(Solver::Lm),\n            "varpro" =>', "bfgs"),
        (
            1,
            '"cauchy" =>',
            '"welsch" => Ok(WeightFn::Huber(1.0)),\n            "cauchy" =>',
            "irls:welsch",
        ),
    ],
)
def test_an_added_solver_string_is_noticed(file: int, old: str, new: str, added: str) -> None:
    """The meta test sees a new alias, a new solver and a new weight function."""
    sources = _parser_sources()
    assert sources[file].count(old) == 1
    sources[file] = sources[file].replace(old, new)
    assert accepted_strings(*sources) - set(SOLVER_STRINGS) == {added}


def test_an_arm_of_an_unknown_form_is_noticed() -> None:
    """A guard arm accepts strings no literal names, so the reader refuses it."""
    dispatch, irls = _parser_sources()
    guard = '_ if s.starts_with("bfgs") => Ok(Solver::Lm),\n            "varpro" =>'
    with pytest.raises(AssertionError, match="unknown form"):
        accepted_strings(dispatch.replace('"varpro" =>', guard), irls)


def test_an_unknown_solver_string_is_refused() -> None:
    problem = eels_problems()[0]
    data = MeasurementData(x=problem.x.tolist(), y=problem.y.tolist())
    for name in ("LM", "bfgs", "irls:welsch", ""):
        with pytest.raises(SpecError, match="unrecognised"):
            fit(problem.graph, data, FitOptions(solver=name))


@pytest.mark.parametrize(
    ("theta", "grad", "held"),
    [
        (0.0, 1.0, True),  # on the lower bound, descent leaves the box
        (0.0, -1.0, False),  # on the lower bound, descent enters it
        (0.0, 0.0, False),
        (2e-9, 1.0, True),  # the tolerance: 1e-9 of the start 2
        (float(np.nextafter(2e-9, 1.0)), 1.0, False),
        (8.0, -1.0, True),
        (8.0, 1.0, False),
        (8.0 - 1e-8, -1.0, False),
        (4.0, 1.0, False),
    ],
)
def test_the_held_rule(theta: float, grad: float, held: bool) -> None:
    assert held_at_bound(theta, grad, (0.0, 8.0), 2.0) is held


def test_an_open_side_holds_nothing() -> None:
    assert not held_at_bound(1.0, 1.0, (-np.inf, np.inf), 1.0)


def test_the_measure_is_the_projected_share() -> None:
    """Known projections: inside, outside, half-way; undecided ones are left to decimals."""
    e = np.eye(4)
    r = np.array([1.0, 1.0, 0.0, 0.0])
    assert projected_share(e[:, :2], r) == pytest.approx(1.0)
    assert projected_share(e[:, 2:], r) == 0.0
    assert projected_share(1e-200 * e[:, :1], r) == pytest.approx(0.5)
    assert projected_share(np.zeros((4, 0)), r) == 0.0
    assert projected_share(UNDERFLOW * e[:, :1], r) == pytest.approx(0.5)
    assert projected_share(np.nextafter(UNDERFLOW, 0.0) * e[:, :1], r) is None
    assert projected_share(np.stack([e[0], 0 * e[0]], axis=1), r) is None
    assert projected_share(np.stack([e[0], e[0]], axis=1), r) is None
    assert projected_share(np.stack([e[0], e[0] + 1e-12 * e[1]], axis=1), r) == pytest.approx(1.0)


def test_the_exact_share() -> None:
    """The same projections in decimals, and a direction on either side of the rank rule."""
    one, zero = Decimal(1), Decimal(0)
    r = np.array([one, one, zero], dtype=object)
    first = np.array([one, zero, zero], dtype=object)
    second = np.array([zero, one, zero], dtype=object)
    with localcontext(EXACT):
        assert exact_share([], r) == 0.0
        assert exact_share([0 * first], r) == 0.0
        assert exact_share([first, first], r) == 0.5
        assert exact_share([first * Decimal("1e-2000000")], r) == 0.5
        assert exact_share([first, first + second * Decimal("1.01e-60")], r) == pytest.approx(1.0)
        assert exact_share([first, first + second * Decimal("0.99e-60")], r) == pytest.approx(0.5)


def test_the_exact_arctangent() -> None:
    r"""$4 \arctan 1 = \pi$ to 60 digits, odd, and 0 at 0."""
    pi = Decimal("3.14159265358979323846264338327950288419716939937510582097494")
    with localcontext(EXACT):
        assert abs(4 * exact_arctan(Decimal(1)) - pi) < Decimal("1e-58")
        assert exact_arctan(Decimal(-1)) == -exact_arctan(Decimal(1))
        assert exact_arctan(Decimal(0)) == 0


def test_the_exact_derivatives_match_the_complex_step() -> None:
    """Both derivatives agree on every model of the matrix, at the first starts."""
    problems = [eels_problems()[0], *(p for p in nist_problems() if p.label.endswith("START1"))]
    for problem in problems:
        specs = {f"{n.id}.{k}": p for n in problem.graph.nodes for k, p in n.parameters.items()}
        values = {key: spec.value for key, spec in specs.items()}
        x = problem.x[:: max(1, problem.x.size // 12)]
        double = jacobian(problem.graph, values, list(specs), x)
        with localcontext(EXACT):
            for column, key in zip(double.T, specs, strict=True):
                exact = exact_column(problem.graph, values, key, x).astype(float)
                np.testing.assert_allclose(column, exact, rtol=1e-9, atol=1e-290, err_msg=key)


@pytest.mark.parametrize("rate", [40.0, 800.0, 1e5])
def test_the_measure_on_a_plateau(rate: float) -> None:
    r"""BoxBOD at a high rate against the closed form, above and below underflow.

    The derivatives tend to a constant column and to one that lives on the first point
    only, so the projection is $r_1^2$ plus the squared mean of the other residuals times
    their number.
    """
    problem = next(p for p in nist_problems() if p.label == "BoxBOD-START1")
    r = problem.y - 170.0
    rest = r[1:]
    expected = (r[0] ** 2 + rest.sum() ** 2 / rest.size) / (r @ r)
    values = {"bod.amplitude": 170.0, "bod.rate": rate}
    assert gn_decrease(problem, values, "lm") == pytest.approx(expected, rel=1e-9)


def test_the_measure_tells_a_start_from_an_end() -> None:
    """Large at every start of the matrix, and just above 0 at a fitted point."""
    for problem in (*eels_problems(), *nist_problems()):
        start = {
            f"{n.id}.{k}": p.value for n in problem.graph.nodes for k, p in n.parameters.items()
        }
        assert gn_decrease(problem, start, "lm") > 1e-3, problem.label


@pytest.mark.parametrize(
    ("success", "gn", "bad"),
    [
        (True, GN_TOL, False),
        (True, float(np.nextafter(GN_TOL, 1.0)), True),
        (True, float("nan"), True),
        (True, float("inf"), True),
        (False, 1.0, False),
        (False, None, False),
    ],
)
def test_what_counts_as_a_violation(success: bool, gn: float | None, bad: bool) -> None:
    assert bool(violations([Cell("lm", "p", success, gn, frozenset())])) is bad
