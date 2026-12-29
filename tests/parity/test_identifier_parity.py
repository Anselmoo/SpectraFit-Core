r"""The engine refuses an identifier outside ``^[A-Za-z_][A-Za-z0-9_]*$``.

Pydantic refuses it before the engine sees it
(``tests/unit/spectrafit_core/test_graph.py``), so the payloads here go to
``_core`` as raw JSON.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from spectrafit_core import _core
from spectrafit_core.exceptions import SpecError

_NAMES = ("amplitude", "center", "sigma")
_PARAM = {"value": 1.0, "vary": True, "min": None, "max": None}
_DATA = json.dumps({"x": [[0.0]], "y": [0.0]})


def _graph() -> dict[str, Any]:
    return {
        "schema_version": "0.1",
        "nodes": [
            {
                "id": node_id,
                "model_type": "gaussian",
                "parameters": {name: dict(_PARAM) for name in _NAMES},
            }
            for node_id in ("a", "b")
        ],
        "expr_edges": [{"target_node": "b", "target_param": "sigma", "expression": "a.sigma"}],
    }


def _evaluate(graph: dict[str, Any]) -> str:
    flat = {f"{node['id']}.{name}": 1.0 for node in graph["nodes"] for name in _NAMES}
    return _core.evaluate(json.dumps(graph), json.dumps(flat), _DATA)


@pytest.mark.parametrize("bad", ["a-b", "1a", "a b", "", "a.b", "pe\u00e1k"])
@pytest.mark.parametrize("where", ["node_id", "parameter", "target_node", "target_param"])
def test_the_engine_refuses_an_invalid_identifier(where: str, bad: str) -> None:
    graph = _graph()
    match where:
        case "node_id":
            graph["expr_edges"] = []
            graph["nodes"][0]["id"] = bad
        case "parameter":
            graph["expr_edges"] = []
            graph["nodes"][0]["parameters"][bad] = dict(_PARAM)
        case _:
            graph["expr_edges"][0][where] = bad
    with pytest.raises(SpecError) as info:
        _evaluate(graph)
    assert info.value.kind == "invalid_identifier"
    assert f"'{bad}'" in str(info.value)


@settings(max_examples=1000, deadline=None, derandomize=True)
@given(node_id=st.text(alphabet="aZ_09.- \u00e9$", max_size=6))
def test_random_identifiers_never_panic(node_id: str) -> None:
    graph = _graph()
    graph["expr_edges"] = []
    graph["nodes"][0]["id"] = node_id
    valid = re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", node_id) is not None
    try:
        _evaluate(graph)
    except SpecError as error:
        assert error.kind == ("duplicate_node_id" if node_id == "b" else "invalid_identifier")
        assert not valid or node_id == "b"
    else:
        assert valid
