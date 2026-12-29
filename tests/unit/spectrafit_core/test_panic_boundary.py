"""Panic boundary of the PyO3 entrypoints.

A Rust panic that crosses the PyO3 boundary surfaces in Python as
``pyo3_runtime.PanicException`` — a ``BaseException`` subclass that slips past
every ``except Exception`` handler in the Python layer.  ``crates/
spectrafit-core/src/lib.rs`` therefore wraps each solver-invoking entrypoint in
its ``guard`` helper (``std::panic::catch_unwind`` -> ``InternalError``, a
``RuntimeError`` subclass and deliberately not a ``ValueError``: a panic is a bug
in the engine, not an invalid input), so every failure reaches the caller as a
catchable ``Exception`` of the hierarchy that ``_core.pyi`` advertises.

That guard must cover every solver-invoking entrypoint, including the array
entrypoints — which are the ones ``spectrafit_core.fit`` and
``spectrafit_core.fit_fast`` actually call — not just the JSON ones. The
source-level test below is the regression guard for that gap: it fails if a
solver-invoking ``#[pyfunction]`` is added or edited without the boundary.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from pydantic import BaseModel, ConfigDict
from spectrafit_core import _core
from spectrafit_core.exceptions import InternalError, SpectraFitError

_REPO_ROOT = Path(__file__).resolve().parents[3]
_LIB_RS = _REPO_ROOT / "crates" / "spectrafit-core" / "src" / "lib.rs"

# Entrypoints that reach the solver / graph evaluator and must therefore sit
# inside the `guard` panic boundary.
_MUST_BE_GUARDED = frozenset(
    {
        "fit",
        "fit_arrays",
        "fit_arrays_numpy",
        "fit_arrays_batch",
        "fit_multistart_arrays",
        "validate_graph",
        "canonicalize",
        "describe",
        "bands",
        "evaluate",
        "evaluate_components",
        "kernel_jacobian",
        "check_jvp",
        "eigh",
        "deglitch_batch",
        "baseline",
        "warmup",
    },
)

# Entrypoints that are pure Rust-side enumeration with no user-supplied input
# and no kernel invocation, so they carry no panic surface to guard.
_NO_PANIC_SURFACE = frozenset({"model_type_wire_strings", "capabilities"})

# Mirrors the signature match in `scripts/checks/pre-merge-pyO3.sh`: a bare
# ``^fn`` dropped every qualified binding (``pub fn``, ``pub(crate) fn``,
# ``async``/``unsafe``/``const``/``extern`` fns) from the roster, so adding one
# would have silently evaded ``test_pyfunction_roster_is_accounted_for``
# instead of forcing a guarded/no-panic-surface decision. Keep the two in step.
_FN_RE = re.compile(
    r"^[ \t]*(?:(?:pub(?:[ \t]*\([^)]*\))?|async|unsafe|const|extern[^ \n]*)[ \t]+)*"
    r"fn[ \t]+(?P<name>\w+)",
    re.MULTILINE,
)

# Matches a bare ``#[pyfunction]`` or an argument-taking
# ``#[pyfunction(signature = ...)]`` marker. Mirrors the widened marker
# regex in `scripts/checks/pre-merge-pyO3.sh`: a plain ``"#[pyfunction]" in
# text`` substring check silently dropped every pyfunction that took
# attribute arguments from the roster.
_PYFUNCTION_MARKER_RE = re.compile(r"#\[pyfunction[\](]")


def _pyfunction_bodies(source: str) -> dict[str, str]:
    """Map each ``#[pyfunction]``-annotated free function name to its body text.

    The attribute block and the ``fn`` line are always contiguous (no blank
    line between them) in ``lib.rs``, so the paragraph immediately preceding a
    ``fn`` is enough to decide whether it is a PyO3 entrypoint.
    """
    bodies: dict[str, str] = {}
    for match in _FN_RE.finditer(source):
        preceding_paragraph = source[: match.start()].rsplit("\n\n", 1)[-1]
        if not _PYFUNCTION_MARKER_RE.search(preceding_paragraph):
            continue
        end = source.find("\n}\n", match.end())
        bodies[match.group("name")] = source[match.start() : end]
    return bodies


@pytest.fixture(scope="module")
def pyfunction_bodies() -> dict[str, str]:
    """Parse ``crates/spectrafit-core/src/lib.rs`` once per module."""
    if not _LIB_RS.is_file():
        pytest.skip(f"crate source not available at {_LIB_RS}")
    return _pyfunction_bodies(_LIB_RS.read_text(encoding="utf-8"))


def test_pyfunction_roster_is_accounted_for(pyfunction_bodies: dict[str, str]) -> None:
    """Every ``#[pyfunction]`` is classified, so a new binding forces a decision."""
    assert set(pyfunction_bodies) == _MUST_BE_GUARDED | _NO_PANIC_SURFACE


@pytest.mark.parametrize("name", sorted(_MUST_BE_GUARDED))
def test_solver_entrypoints_sit_inside_the_panic_boundary(
    name: str,
    pyfunction_bodies: dict[str, str],
) -> None:
    """Each solver-invoking entrypoint solves inside ``enter_core(...)``.

    ``enter_core`` releases the GIL (``py.detach``) and runs the solve inside
    the ``guard`` panic boundary. ``fit_arrays`` and
    ``fit_arrays_numpy`` additionally decode their NumPy views under
    ``guard(`` before the GIL is released.
    """
    body = pyfunction_bodies[name]
    assert "enter_core(py," in body, (
        f"{name} does not run its solve inside `enter_core` (GIL release + panic boundary)"
    )


# Environment variable that arms the test-only panic probe (``panic_probe`` in
# ``lib.rs``, cargo feature ``panic-probe``).
_PANIC_PROBE_ENV = "SPECTRAFIT_CORE_PANIC_PROBE"

# A valid one-Gaussian graph and its parameters at the true values.
_GAUSSIAN_GRAPH = json.dumps(
    {
        "schema_version": "0.1",
        "expr_edges": [],
        "nodes": [
            {
                "id": "g1",
                "model_type": "gaussian",
                "parameters": {
                    k: {"value": v, "min": None, "max": None, "vary": True}
                    for k, v in {"amplitude": 1.0, "center": 0.0, "sigma": 1.0}.items()
                },
            },
        ],
    },
)
_GAUSSIAN_PARAMS = json.dumps({"g1.amplitude": 1.0, "g1.center": 0.0, "g1.sigma": 1.0})


def _has_panic_probe() -> bool:
    """Whether ``_core`` was built with the test-only cargo feature ``panic-probe``."""
    return json.loads(_core.capabilities()).get("panic_probe") is True


def test_panic_probe_is_built_in_where_required() -> None:
    """CI test builds that enable ``panic-probe`` fail here instead of skipping.

    The panic-boundary tests skip on a build without the feature, so the CI
    jobs that build with it set ``SPECTRAFIT_CORE_REQUIRE_PANIC_PROBE=1``: a
    ``.so`` that lost the feature then fails this test rather than turning
    every panic-boundary test into a silent skip.
    """
    if os.environ.get("SPECTRAFIT_CORE_REQUIRE_PANIC_PROBE") != "1":
        pytest.skip("SPECTRAFIT_CORE_REQUIRE_PANIC_PROBE is not set")
    assert _has_panic_probe(), "_core lacks the panic-probe feature this job builds it with"


def test_panic_probe_is_inert_without_the_feature(monkeypatch: pytest.MonkeyPatch) -> None:
    """A build without ``panic-probe`` ignores the probe variable entirely.

    Wheels are built without the feature, so for them the variable must have
    no effect: a valid call still succeeds while it is set.
    """
    if _has_panic_probe():
        pytest.skip("_core was built with the panic-probe feature")
    data = json.dumps({"x": [[0.0]], "y": [0.0]})
    unarmed = _core.evaluate(_GAUSSIAN_GRAPH, _GAUSSIAN_PARAMS, data)
    monkeypatch.setenv(_PANIC_PROBE_ENV, "1")
    assert _core.evaluate(_GAUSSIAN_GRAPH, _GAUSSIAN_PARAMS, data) == unarmed


@pytest.mark.skipif(
    not _has_panic_probe(),
    reason="needs _core built with the test-only cargo feature panic-probe",
)
def test_fit_arrays_maps_a_rust_panic_to_internal_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """A Rust panic in ``fit_arrays`` reaches Python as ``InternalError``, a ``RuntimeError``.

    It is not a ``ValueError``, so an ``except ValueError`` meant for invalid
    input does not swallow an engine bug, and its message names the bug and
    where to report it. The input this test used to panic on is now refused
    as a typed error, so the panic comes from the probe: with the variable set, a test build
    panics inside ``enter_core``'s guarded closure.
    """
    monkeypatch.setenv(_PANIC_PROBE_ENV, "1")
    x = np.linspace(-3.0, 3.0, 50)
    opts = json.dumps({"solver": "lm", "max_iterations": 50, "tolerance": 1e-8})
    with pytest.raises(RuntimeError, match=r"^internal error \(Rust panic\):") as info:
        _core.fit_arrays(_GAUSSIAN_GRAPH, x, np.exp(-(x**2) / 2.0), None, [x.size], 1, opts)
    assert type(info.value) is InternalError
    assert not isinstance(info.value, ValueError)
    assert info.value.kind == "panic"
    assert "This is a bug in spectrafit-core" in str(info.value)
    assert "https://github.com/Anselmoo/SpectraFit-Core/issues" in str(info.value)


# Values a caller can get wrong: non-finite, zero and negative sigma, huge.
_VALUES = st.one_of(
    st.sampled_from([np.nan, np.inf, -np.inf, 0.0, -0.0, -1.0, 1e308, 5e-324]),
    st.floats(min_value=-4.0, max_value=4.0),
)
# Sizes whose sum wraps around a 64-bit integer, and ordinary ones.
_SIZES = st.one_of(st.integers(0, 8), st.sampled_from([2**62, 2**63, 2**64 - 1]))
_ENTRIES = (
    "fit",
    "fit_arrays",
    "fit_arrays_numpy",
    "fit_arrays_batch",
    "fit_multistart_arrays",
    "evaluate",
)
_SOLVERS = (
    "lm",
    "lm-legacy",
    "trf",
    "geodesic",
    "dogleg",
    "newton-cg",
    "irls:huber",
    "irls:bisquare",
    "global",
    "varpro",
    "nnls",
    "auto",
)
_N_FREE = len(json.loads(_GAUSSIAN_PARAMS))


class _Call(BaseModel):
    """One request with arrays that need not fit together."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    x: list[float]
    y: list[float]
    sigma: list[float] | None
    mask: list[bool] | None
    sizes: list[int]
    n_dims: int
    solver: str = "lm"
    has_sigma: list[bool] | None = None
    # One row per start; the parameters of `evaluate` are the first row.
    starts: list[list[float]] = [[1.0] * _N_FREE] * 2


@st.composite
def _calls(draw: st.DrawFn) -> _Call:
    """Half of the calls have matching lengths, so that they reach the engine."""
    matching = draw(st.booleans())
    if matching:
        n = draw(st.integers(0, 8))
        lengths = {"x": n, "y": n, "sigma": n, "mask": n}
        cut = draw(st.integers(0, n))
        sizes = draw(st.sampled_from([[n], [cut, n - cut]]))
        n_dims = 1
        flags = (len(sizes), len(sizes))
        width = _N_FREE
    else:
        lengths = {name: draw(st.integers(0, 10)) for name in ("x", "y", "sigma", "mask")}
        sizes = draw(st.lists(_SIZES, max_size=3))
        n_dims = draw(st.sampled_from([0, 1, 2, 3, 2**32, 2**63]))
        flags = (0, 3)
        width = draw(st.integers(0, _N_FREE + 1))

    def values(name: str) -> list[float]:
        size = lengths[name]
        return draw(st.lists(_VALUES, min_size=size, max_size=size))

    row = st.lists(_VALUES, min_size=width, max_size=width)
    return _Call(
        x=values("x"),
        y=values("y"),
        sigma=draw(st.none() | st.just(values("sigma"))),
        mask=draw(
            st.none() | st.lists(st.booleans(), min_size=lengths["mask"], max_size=lengths["mask"]),
        ),
        sizes=sizes,
        n_dims=n_dims,
        solver=draw(st.sampled_from(_SOLVERS)),
        has_sigma=draw(st.none() | st.lists(st.booleans(), min_size=flags[0], max_size=flags[1])),
        starts=draw(st.lists(row, min_size=1, max_size=3)),
    )


def _send(entry: str, call: _Call) -> str:
    """Make the request and return the text of the engine's answer."""
    x = np.asarray(call.x, dtype=np.float64)
    y = np.asarray(call.y, dtype=np.float64)
    sigma = None if call.sigma is None else np.asarray(call.sigma, dtype=np.float64)
    mask = None if call.mask is None else np.asarray(call.mask, dtype=np.bool_)
    options = json.dumps({"solver": call.solver, "max_iterations": 3, "tolerance": 1e-8})
    arrays = (x, y, sigma, call.sizes, call.n_dims, options)
    flags = call.has_sigma
    data = {"x": [[v] for v in call.x], "y": call.y, "sigma": call.sigma, "mask": call.mask}
    match entry:
        case "fit":
            return _core.fit(_GAUSSIAN_GRAPH, json.dumps(data), options)
        case "fit_arrays":
            return _core.fit_arrays(_GAUSSIAN_GRAPH, *arrays, mask=mask, has_sigma=flags)
        case "fit_arrays_numpy":
            return _core.fit_arrays_numpy(_GAUSSIAN_GRAPH, *arrays, mask=mask, has_sigma=flags)[0]
        case "fit_arrays_batch":
            return _core.fit_arrays_batch(_GAUSSIAN_GRAPH, *arrays, mask=mask, has_sigma=flags)
        case "fit_multistart_arrays":
            starts = np.ascontiguousarray(call.starts, dtype=np.float64)
            return _core.fit_multistart_arrays(
                _GAUSSIAN_GRAPH,
                starts,
                *arrays,
                mask=mask,
                has_sigma=flags,
            )
        case "evaluate":
            keys = json.loads(_GAUSSIAN_PARAMS)
            params = dict(zip(keys, call.starts[0], strict=False))
            return _core.evaluate(_GAUSSIAN_GRAPH, json.dumps(params), json.dumps(data))
        case _:
            raise AssertionError(entry)


# Sizes whose sum wraps around to the number of points.
_WRAPPING = _Call(
    x=[0.0, 1.0],
    y=[0.0, 1.0],
    sigma=None,
    mask=None,
    sizes=[2**63, 2**63, 2],
    n_dims=1,
)


@given(entry=st.sampled_from(_ENTRIES), call=_calls())
@example(entry="fit_arrays", call=_WRAPPING)
@example(entry="fit_arrays_numpy", call=_WRAPPING)
@example(entry="fit_arrays_batch", call=_WRAPPING)
@example(entry="fit_multistart_arrays", call=_WRAPPING)
@settings(max_examples=1000, deadline=None, suppress_health_check=[HealthCheck.too_slow])
def test_malformed_input_never_panics(entry: str, call: _Call) -> None:
    """Every request is answered or refused with a typed error.

    A panic of the engine arrives as ``InternalError`` (or, unguarded, as a
    ``BaseException``), so either fails the test. Inside a batch item or a
    multi-start row it is caught per item and returned as that item's error
    text, so the text of every answer is searched for it too. Lengths that
    disagree, NaN, infinities, zero and negative sigma and empty data are all
    drawn, with every solver.
    """
    try:
        answer = _send(entry, call)
    except InternalError:
        raise
    except SpectraFitError:
        return
    assert "Rust panic" not in answer
