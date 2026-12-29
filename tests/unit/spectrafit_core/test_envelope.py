"""A payload may come in an envelope that names its schema; a wrong one is refused first.

The graph of ``BROKEN`` cannot be compiled. An entry point that names the envelope instead has not
got as far as compiling it. The Rust test ``crates/spectrafit-graph/tests/envelope.rs`` counts the compilations.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from spectrafit_core import (
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ParseError,
    SpecError,
    WireEnvelope,
    _core,
    fit,
    gaussian,
)

ROOT = Path(__file__).resolve().parents[3]
HASHES = ROOT / "crates" / "spectrafit-types" / "schema" / "hashes.json"
PRESENT: dict[str, str] = json.loads(_core.capabilities())["schema_hashes"]

X = np.linspace(-3.0, 3.0, 40)
Y = 1.2 * np.exp(-((X - 0.1) ** 2) / 1.8) + 0.01 * np.cos(9.0 * X)
VALUES = json.dumps({"g.amplitude": 1.0, "g.center": 0.0, "g.sigma": 1.0})

GRAPH = FitGraph(nodes=[gaussian("g", amplitude=1.0, center=0.0, sigma=1.0)])
DATA = MeasurementData(x=X.tolist(), y=Y.tolist())
OPTIONS = FitOptions(solver="lm")
BARE = tuple(json.loads(m.model_dump_json()) for m in (GRAPH, DATA, OPTIONS))
NAMES = ("FitGraphSpec", "MeasurementInput", "FitOptionsSpec")

#: The same graph without a parameter that its model needs: it is read, but does not compile.
BROKEN = json.loads(json.dumps(BARE[0]))
del BROKEN["nodes"][0]["parameters"]["sigma"]

ENTRY_POINTS: dict[str, Callable[[str, str, str], Any]] = {
    "fit": _core.fit,
    "evaluate": lambda g, d, _: _core.evaluate(g, VALUES, d),
    "evaluate_components": lambda g, d, _: _core.evaluate_components(g, VALUES, d),
    "describe": lambda g, _, o: _core.describe(g, [X.size], [False], 1, o),
    "validate_graph": lambda g, _d, _o: _core.validate_graph(g),
    "canonicalize": lambda g, _d, _o: _core.canonicalize(g),
    "fit_arrays": lambda g, _, o: _core.fit_arrays(g, X, Y, None, [X.size], 1, o),
    "fit_arrays_numpy": lambda g, _, o: _core.fit_arrays_numpy(g, X, Y, None, [X.size], 1, o)[0],
    "fit_arrays_batch": lambda g, _, o: _core.fit_arrays_batch(g, X, Y, None, [X.size], 1, o),
    "fit_multistart_arrays": lambda g, _, o: _core.fit_multistart_arrays(
        g,
        np.array([[1.0, 0.0, 1.0]]),
        X,
        Y,
        None,
        [X.size],
        1,
        o,
    ),
}
READS_DATA = {"fit", "evaluate", "evaluate_components"}
READS_OPTIONS = set(ENTRY_POINTS) - {
    "evaluate",
    "evaluate_components",
    "validate_graph",
    "canonicalize",
}


def _sealed(payload: Any, name: str, **changes: Any) -> dict[str, Any]:
    whole = {"magic": "sfwire", "wire_major": 1, "schema_hash": PRESENT[name], "payload": payload}
    return whole | changes


#: The changes of an envelope that is otherwise right, and the kind each is refused with.
WRONG: dict[str, tuple[Callable[[str], dict[str, Any]], str]] = {
    "magic": (lambda _: {"magic": "other"}, "invalid_envelope"),
    "major": (lambda _: {"wire_major": 99}, "unsupported_wire_major"),
    "unknown hash": (lambda _: {"schema_hash": "0" * 64}, "unknown_schema_hash"),
    "hash without a way": (
        lambda _: {"schema_hash": PRESENT["FitResultSpec"]},
        "unmigratable_schema",
    ),
    "further field": (lambda _: {"note": "x"}, "invalid_envelope"),
}


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_an_envelope_changes_no_result(entry: str) -> None:
    call = ENTRY_POINTS[entry]
    sealed = [json.dumps(_sealed(p, n)) for p, n in zip(BARE, NAMES, strict=True)]
    assert call(*sealed) == call(*(json.dumps(p) for p in BARE))


@pytest.mark.parametrize("wrong", WRONG)
@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_a_wrong_envelope_is_refused_before_the_graph_is_compiled(entry: str, wrong: str) -> None:
    change, kind = WRONG[wrong]
    payloads = [BROKEN, *BARE[1:]]
    read = [True, entry in READS_DATA, entry in READS_OPTIONS]
    for i, name in enumerate(NAMES):
        if not read[i]:
            continue
        request = [json.dumps(p) for p in payloads]
        request[i] = json.dumps(_sealed(payloads[i], name, **change(name)))
        with pytest.raises(SpecError) as caught:
            ENTRY_POINTS[entry](*request)
        assert caught.value.kind == kind, name


@pytest.mark.parametrize("entry", sorted(READS_DATA | {"fit_arrays", "fit_arrays_numpy"}))
def test_the_broken_graph_is_refused_when_it_is_compiled(entry: str) -> None:
    """The control of the test above: in a right envelope the graph is what is wrong."""
    request = [json.dumps(_sealed(p, n)) for p, n in zip([BROKEN, *BARE[1:]], NAMES, strict=True)]
    with pytest.raises(SpecError) as caught:
        ENTRY_POINTS[entry](*request)
    assert caught.value.kind == "missing_parameter"


def test_the_payload_in_an_envelope_is_checked_as_a_bare_one() -> None:
    for change, kind in (
        ({"schema_version": "0.3"}, "unsupported_schema_version"),
        ({"x": 1}, "parse"),
    ):
        for payload in (BARE[0] | change, _sealed(BARE[0] | change, "FitGraphSpec")):
            with pytest.raises(SpecError) as caught:
                _core.validate_graph(json.dumps(payload))
            assert caught.value.kind == kind


def test_several_measurements_are_one_payload() -> None:
    both = json.dumps(_sealed([BARE[1], BARE[1]], "MeasurementInput"))
    bare = json.dumps([BARE[1], BARE[1]])
    rest = json.dumps(BARE[0]), json.dumps(BARE[2])
    assert _core.fit(rest[0], both, rest[1]) == _core.fit(rest[0], bare, rest[1])


def test_capabilities_name_the_wire_format() -> None:
    capabilities = json.loads(_core.capabilities())
    assert type(capabilities["wire_major"]) is int
    assert set(capabilities["schema_hashes"]) == {*NAMES, "FitResultSpec"}
    assert capabilities["schema_hashes"] == json.loads(HASHES.read_text(encoding="utf-8"))


def test_the_model_writes_what_the_engine_reads() -> None:
    result = fit(GRAPH, DATA, OPTIONS)
    sealed = [WireEnvelope.seal(p).model_dump_json() for p in (GRAPH, DATA, OPTIONS)]
    assert json.loads(sealed[0]) == _sealed(BARE[0], "FitGraphSpec")
    assert json.loads(_core.fit(*sealed))["chi2"] == result.chi2
    several = WireEnvelope.seal([DATA, DATA]).model_dump_json()
    assert json.loads(_core.fit(sealed[0], several, sealed[2]))["n_points"] == 2 * X.size

    text = WireEnvelope.seal(result).model_dump_json()
    assert json.loads(text)["schema_hash"] == PRESENT["FitResultSpec"]
    back = WireEnvelope[FitResult].model_validate_json(text).payload
    assert back.model_dump_json() == result.model_dump_json()


@pytest.mark.parametrize(
    "change",
    [
        {"magic": "other"},
        {"wire_major": 2},
        {"wire_major": 1.0},
        {"wire_major": True},
        {"schema_hash": "0" * 64},
        {"note": "x"},
    ],
)
def test_the_model_refuses_a_wrong_envelope(change: dict[str, Any]) -> None:
    WireEnvelope[FitGraph].model_validate(_sealed(BARE[0], "FitGraphSpec"))
    with pytest.raises(ValidationError):
        WireEnvelope[FitGraph].model_validate(_sealed(BARE[0], "FitGraphSpec", **change))


@pytest.mark.parametrize("field", ["magic", "wire_major", "schema_hash", "payload"])
def test_the_model_and_the_engine_refuse_an_envelope_with_a_missing_field(field: str) -> None:
    envelope = _sealed(BARE[0], "FitGraphSpec")
    del envelope[field]
    with pytest.raises(ValidationError, match=field):
        WireEnvelope[FitGraph].model_validate(envelope)
    with pytest.raises((SpecError, ParseError)):
        _core.canonicalize(json.dumps(envelope))
