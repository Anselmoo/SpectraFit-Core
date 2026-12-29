"""Both sides of the wire are strict.

Pydantic (``extra="forbid"``) and Rust serde (``deny_unknown_fields``) both
refuse an unknown field on each of the six input structs, the Rust side with a
``ParseError`` naming the field. Both refuse an unsupported ``schema_version``.
What ``FitGraph``, ``MeasurementData`` and ``FitOptions`` serialise by default
is accepted by Rust unchanged.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from pydantic import BaseModel, ValidationError
from spectrafit_core import FitGraph, FitOptions, MeasurementData, ModelNodeSpec, Parameter, _core
from spectrafit_core.exceptions import ParseError, SpecError
from spectrafit_core.graph import ExprEdge

Json = dict[str, Any]
Payloads = tuple[Json, Json, Json]

BOGUS = "bogus_field"
X = np.linspace(-3.0, 3.0, 40)
Y = np.exp(-(X**2) / 2.0) + 0.5 * np.exp(-((X - 1.0) ** 2) / 2.0)


def _payloads() -> Payloads:
    """Default serialisations of a two-node tied graph, its data and options."""
    params = {
        name: Parameter(value=v)
        for name, v in (("amplitude", 1.0), ("center", 0.0), ("sigma", 1.0))
    }
    graph = FitGraph(
        nodes=[
            ModelNodeSpec(id="g", model_type="gaussian", parameters=params),
            ModelNodeSpec(
                id="h",
                model_type="gaussian",
                parameters={**params, "center": Parameter(value=1.0)},
            ),
        ],
        expr_edges=[ExprEdge(target_node="h", target_param="sigma", expression="g.sigma")],
    )
    data = MeasurementData(x=X, y=Y)
    options = FitOptions(solver="lm", max_iterations=50)
    return (
        json.loads(graph.model_dump_json()),
        json.loads(data.model_dump_json()),
        json.loads(options.model_dump_json()),
    )


def _fit(graph: dict[str, Any], data: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    return json.loads(_core.fit(json.dumps(graph), json.dumps(data), json.dumps(options)))


def test_default_serialisations_are_accepted_by_rust() -> None:
    graph, data, options = _payloads()
    assert {graph["schema_version"], data["schema_version"], options["schema_version"]} == {"0.1"}
    assert _fit(graph, data, options)["success"] is True


# (struct, Pydantic model, path from the payload triple to the struct's dict)
_STRUCTS: list[tuple[str, type[BaseModel], Callable[[Payloads], Json]]] = [
    ("graph", FitGraph, lambda p: p[0]),
    ("node", ModelNodeSpec, lambda p: p[0]["nodes"][0]),
    ("parameter", Parameter, lambda p: p[0]["nodes"][0]["parameters"]["center"]),
    ("edge", ExprEdge, lambda p: p[0]["expr_edges"][0]),
    ("measurement", MeasurementData, lambda p: p[1]),
    ("options", FitOptions, lambda p: p[2]),
]


@pytest.mark.parametrize(("name", "model", "locate"), _STRUCTS, ids=[s[0] for s in _STRUCTS])
def test_unknown_field_rejected_by_pydantic_and_by_rust(
    name: str,
    model: type[BaseModel],
    locate: Callable[[Payloads], Json],
) -> None:
    payloads = _payloads()
    target = locate(payloads)
    with pytest.raises(ValidationError, match=BOGUS):
        model.model_validate({**target, BOGUS: 1})
    target[BOGUS] = 1
    with pytest.raises(ParseError, match=BOGUS) as info:
        _fit(*payloads)
    assert isinstance(info.value, ValueError), name


@pytest.mark.parametrize("version", ["0.3", ""])
@pytest.mark.parametrize("which", [0, 1, 2], ids=["graph", "measurement", "options"])
def test_unsupported_schema_version_rejected_by_pydantic_and_by_rust(
    which: int,
    version: str,
) -> None:
    payloads = _payloads()
    payloads[which]["schema_version"] = version
    model = (FitGraph, MeasurementData, FitOptions)[which]
    with pytest.raises(ValidationError, match="unsupported schema_version"):
        model.model_validate(payloads[which])
    with pytest.raises(SpecError) as info:
        _fit(*payloads)
    assert info.value.kind == "unsupported_schema_version"
    assert f"'{version}'" in str(info.value)


@pytest.mark.parametrize(
    ("version", "kind"),
    [("0.1", "invalid_identifier"), ("0.3", "unsupported_schema_version")],
)
def test_schema_version_is_checked_before_compilation(version: str, kind: str) -> None:
    """A graph that also fails to compile is refused for its version first.

    The node id ``a.b`` is not an identifier, so compilation refuses the graph;
    Pydantic would refuse it earlier, so the dict goes to ``_core.fit`` raw.
    At a supported version that is the error; at ``0.3`` the version is.
    """
    graph, data, options = _payloads()
    graph["schema_version"] = version
    graph["nodes"][1]["id"] = "a.b"
    graph["expr_edges"] = []
    with pytest.raises(SpecError) as info:
        _fit(graph, data, options)
    assert info.value.kind == kind


@pytest.mark.parametrize("which", [1, 2], ids=["measurement", "options"])
def test_absent_optional_schema_version_is_accepted_by_rust(which: int) -> None:
    payloads = _payloads()
    del payloads[which]["schema_version"]
    assert _fit(*payloads)["success"] is True


@pytest.mark.parametrize("which", [0, 1, 2], ids=["graph", "measurement", "options"])
def test_unsupported_version_wins_over_unknown_fields(which: int) -> None:
    """A payload of another version is refused for its version, not its fields.

    A ``0.3`` payload may carry fields this build does not know; the version is
    read before the strict parse, so the error is the version, not the first
    unknown field.
    """
    payloads = _payloads()
    payloads[which]["schema_version"] = "0.3"
    payloads[which][BOGUS] = 1
    with pytest.raises(SpecError) as info:
        _fit(*payloads)
    assert info.value.kind == "unsupported_schema_version"


def test_unsupported_graph_version_wins_over_an_unknown_field_raw() -> None:
    _, data, options = _payloads()
    with pytest.raises(SpecError) as info:
        _fit({"schema_version": "0.3", "nodes": [], "bogus": 1}, data, options)
    assert info.value.kind == "unsupported_schema_version"


def _identifier_and_bounds_graph() -> Json:
    """The default graph with node id ``a-b`` and crossed ``amplitude`` bounds."""
    graph, _, _ = _payloads()
    graph["expr_edges"] = []
    graph["nodes"][1]["id"] = "a-b"
    graph["nodes"][1]["parameters"]["amplitude"].update(value=1.5, min=2.0, max=1.0)
    return graph


@pytest.mark.parametrize("entry", ["fit", "evaluate", "evaluate_components"])
def test_identifiers_are_checked_before_bounds(entry: str) -> None:
    """Every entry point checks the version, then identifiers, then bounds."""
    graph = _identifier_and_bounds_graph()
    _, data, options = _payloads()
    with pytest.raises(SpecError) as info:
        match entry:
            case "fit":
                _fit(graph, data, options)
            case _:
                getattr(_core, entry)(json.dumps(graph), json.dumps({}), json.dumps(data))
    assert info.value.kind == "invalid_identifier"
