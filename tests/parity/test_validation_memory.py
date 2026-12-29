"""A wrong graph costs about as much memory as it is long.

Every problem repeats names of the graph. An unbounded list of them, or one very
long name, would make the memory grow with the square of the graph, and an allocation that fails ends the process, which
no exception handler can catch. Each case runs in a process of its own.
"""

import json
import subprocess
import sys
from collections.abc import Callable

import pytest
from spectrafit_core import FitGraph, _core

_LIMIT_MIB = 400
_PARAMETER = {"value": 1.0, "min": None, "max": None, "vary": True, "expr": None}

_RUN = """
import json, sys
from spectrafit_core import FitGraph, _core
case = json.load(sys.stdin)
start = held_bytes()
graph = json.dumps(case["graph"])
try:
    match case["call"]:
        case "evaluate":
            _core.evaluate(graph, "{}", json.dumps({"x": [[0.0]], "y": [0.0]}))
        case "validate_graph":
            print(len(_core.validate_graph(graph)))
        case "FitGraph":
            FitGraph.model_validate_json(graph)
except ValueError as error:
    print(type(error).__name__, file=sys.stderr if len(str(error)) > 2**24 else sys.stdout)
print((peak_bytes() - start) // 2**20)
"""


def _graph(nodes: list[dict], ties: list[tuple[str, str, str]]) -> dict:
    edges = [{"target_node": n, "target_param": p, "expression": e} for n, p, e in ties]
    return {"schema_version": "0.1", "nodes": nodes, "expr_edges": edges}


def _cycles(node: str, param: str, count: int) -> dict:
    """Ties in a row, each of which also refers back to the first."""
    key = f"{node}.{param}"
    return _graph([], [(node, f"{param}{i}", f"{key}{i + 1} + {key}0") for i in range(count)])


def _long_name(count: int, **wrong: object) -> dict:
    node = {"id": "n" * 200_000, "model_type": "gaussian"}
    parameter = {**_PARAMETER, **wrong}
    return _graph([{**node, "parameters": {f"p{i}": parameter for i in range(count)}}], [])


def _many_dimensions(count: int) -> dict:
    names = [f"{kind}_{i}" for i in range(count) for kind in ("center", "wrong")]
    node = {"id": "n", "model_type": "gaussian_nd"}
    return _graph([{**node, "parameters": dict.fromkeys(names, _PARAMETER)}], [])


_GRAPHS = {
    "cycles": _cycles("n", "p", 8000),
    "cycles-named-like-the-helper": _cycles("tie", "t", 8000),
    "long-node-id": _long_name(4000),
    "long-node-id-bounds": _long_name(4000, min=2.0, max=1.0),
    "long-node-id-ties": _long_name(4000, expr="1 1"),
    "many-dimensions": _many_dimensions(3000),
}


@pytest.mark.skipif(sys.platform == "win32", reason="needs the resource module")
@pytest.mark.parametrize("call", ["evaluate", "validate_graph", "FitGraph"])
@pytest.mark.parametrize("name", list(_GRAPHS))
def test_a_wrong_graph_needs_little_memory(name: str, call: str, measure_memory: str) -> None:
    """The process ends normally and grows by less than the limit."""
    case = json.dumps({"call": call, "graph": _GRAPHS[name]})
    run = subprocess.run(
        [sys.executable, "-c", measure_memory + _RUN],
        input=case,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-500:]
    outcome, grown = run.stdout.split()
    assert int(grown) < _LIMIT_MIB
    if call == "validate_graph" and outcome != "SpecError":
        assert 2 < int(outcome) < 8 * 2**20
    else:
        assert outcome in {"SpecError", "ValidationError"}


@pytest.mark.parametrize("field", ["id", "name", "target_node", "target_param"])
def test_names_have_at_most_1000_characters(field: str) -> None:
    """Both sides accept 1000 characters and refuse 1001 with the same message."""
    for length in (1000, 1001):
        long = "n" * length
        node, name = (long if field == "id" else "a"), (long if field == "name" else "c")
        parameters = {name: _PARAMETER, "c": _PARAMETER}
        tie = [
            (long if field == k else d) for k, d in (("target_node", "a"), ("target_param", "c"))
        ]
        nodes = [{"id": node, "model_type": "constant", "parameters": parameters}]
        graph = _graph(nodes, [(tie[0], tie[1], "1")] if field.startswith("target") else [])
        with_python = _refusal(lambda graph=graph: FitGraph.model_validate(graph))
        with_engine = _refusal(lambda graph=graph: _core.validate_graph(json.dumps(graph)))
        too_long = f"it has {length} characters, more than 1000"
        assert (too_long in with_python, too_long in with_engine) == (length > 1000,) * 2


def _refusal(call: Callable[[], object]) -> str:
    """The message of the error ``call`` raises, empty without one."""
    try:
        call()
    except ValueError as error:
        return str(error)
    return ""
