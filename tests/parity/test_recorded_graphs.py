"""Stored graphs of format 0.1 stay readable and give the recorded result.

Each file under ``fixtures/graphs_0_1`` holds a graph with its data and options as the engine
reads them, and the result it returned when the file was made. The set covers what a
0.1 graph can say: fixed, bounded and scaled parameters, ties as edges and inside a parameter, nodes
that belong to one dataset, and points with several coordinates. ``fixtures/bare_payload_0_1.json``
is a request whose data and options name no version, with the result of release 0.1.0.

All data are synthetic, none is measured: a formula or the graph's own model at shifted parameters, plus
normally distributed noise from ``numpy.random.default_rng(20261223)``. For ``fe_l23_constrained`` that
is the graph of ``reproducibility/interop`` with noise of 0.4 % of the range of its curve.

The results are no reference for correctness; they show that a change of the format or of
the evaluation moved nothing. Every float is compared exactly on the recording processor, since
the exponential function and the matrix routines choose their code by processor. Elsewhere the
fitted values have to agree within a small part of their standard errors.

Record again (only to add a case, or one case whose kernel gives other last digits on purpose): ``uv run python tests/parity/test_recorded_graphs.py``.
"""

from __future__ import annotations

import hashlib
import json
import platform
from pathlib import Path
from typing import Any

import pytest
from spectrafit_core import FitGraph, FitResult, _core

FIXTURES = Path(__file__).parent / "fixtures"
GRAPHS = sorted((FIXTURES / "graphs_0_1").glob("*.json"))
#: SHA-256 of the parts ``LEFT_OUT``, by the processor that recorded them.
DIGESTS = FIXTURES / "graphs_0_1_digests.json"
BARE = FIXTURES / "bare_payload_0_1.json"

#: Parts of a result that are left out of the files: they repeat the fit step by step.
LEFT_OUT = {"params_history", "cost_history", "init_fit", "components", "message"}


def processor() -> str:
    """The processor with the instructions the numeric code chooses by."""
    info = Path("/proc/cpuinfo")
    lines = info.read_text(encoding="utf-8").splitlines() if info.exists() else []
    fields: dict[str, str] = {}
    for line in lines:
        key, _, value = line.partition(":")
        fields.setdefault(key.strip(), value.strip())
    flags = set(fields.get("flags", "").split()) & {"avx2", "avx512f", "fma"}
    return f"{platform.machine()} | {fields.get('model name')} | {','.join(sorted(flags))}"


def _skip_on_another_processor(recorded_on: str) -> None:
    """End a test of equal bits with a reason; the values have a test of their own."""
    if recorded_on != processor():
        pytest.skip(f"bits not compared: recorded on {recorded_on}, not {processor()}")


def fit(case: dict[str, Any]) -> dict[str, Any]:
    request = (json.dumps(case[k]) for k in ("graph", "measurements", "options"))
    return json.loads(_core.fit(*request))


def digest(result: dict[str, Any]) -> str:
    """One number for the parts of a result that the files leave out, down to the last bit."""
    parts = {key: result.get(key) for key in sorted(LEFT_OUT)}
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _recorded_part(want: Any, got: Any) -> Any:
    """``got`` without the fields that ``want`` does not have: results may gain fields."""
    if isinstance(want, dict) and isinstance(got, dict):
        return {k: _recorded_part(v, got[k]) for k, v in want.items() if k in got}
    if isinstance(want, list) and isinstance(got, list) and len(want) == len(got):
        return [_recorded_part(w, g) for w, g in zip(want, got, strict=True)]
    return got


def _assert_values(want: dict[str, Any], got: dict[str, Any]) -> None:
    """Fitted values agree to 1e-2 of their standard error, or to 1e-6 without one."""
    assert want.keys() == got.keys()
    for key, w in want.items():
        allowed = 1e-2 * (w["stderr"] or 0.0) + 1e-6 * max(abs(w["value"]), 1.0)
        assert abs(got[key]["value"] - w["value"]) <= allowed, key


@pytest.mark.parametrize("path", GRAPHS, ids=lambda p: p.stem)
def test_a_stored_graph_gives_the_recorded_result(path: Path) -> None:
    """The fitted values, on every processor."""
    case = _read(path)
    assert case["graph"]["schema_version"] == "0.1"
    _assert_values(case["result"]["parameters"], fit(case)["parameters"])


@pytest.mark.parametrize("path", GRAPHS, ids=lambda p: p.stem)
def test_a_stored_graph_gives_the_recorded_bits(path: Path) -> None:
    """Everything that the file holds, on the processor of the recording."""
    case = _read(path)
    _skip_on_another_processor(case["processor"])
    assert _recorded_part(case["result"], fit(case)) == case["result"]


@pytest.mark.parametrize("path", GRAPHS, ids=lambda p: p.stem)
def test_a_stored_graph_gives_the_recorded_bytes(path: Path) -> None:
    """Histories, start curve, components and message, which the files themselves leave out."""
    recorded = _read(DIGESTS)
    _skip_on_another_processor(recorded["processor"])
    assert digest(fit(_read(path))) == recorded["digests"][path.stem]


@pytest.mark.parametrize("path", GRAPHS, ids=lambda p: p.stem)
def test_a_stored_graph_is_written_again_as_format_0_1(path: Path) -> None:
    graph = _read(path)["graph"]
    written = FitGraph.model_validate(graph).model_dump(mode="json")
    assert written["schema_version"] == "0.1"
    assert FitGraph.model_validate(written) == FitGraph.model_validate(graph)


def _with_shared_parameters(graph: FitGraph) -> FitGraph:
    """``graph`` with every tie of the form ``node.param`` written as a shared parameter."""
    names: dict[str, str] = {}
    nodes = {node.id: node.model_copy(deep=True) for node in graph.nodes}
    parameters, left = {}, []
    for edge in graph.expr_edges:
        source, _, name = edge.expression.partition(".")
        if source not in nodes or not name.isidentifier():
            left.append(edge)
            continue
        if edge.expression not in names:
            names[edge.expression] = f"{source}_{name}"
            parameters[names[edge.expression]] = nodes[source].parameters.pop(name)
            nodes[source].shared[name] = names[edge.expression]
        del nodes[edge.target_node].parameters[edge.target_param]
        nodes[edge.target_node].shared[edge.target_param] = names[edge.expression]
    return FitGraph(nodes=list(nodes.values()), expr_edges=left, parameters=parameters)


@pytest.mark.parametrize("path", GRAPHS, ids=lambda p: p.stem)
def test_a_stored_graph_moves_to_format_0_2_with_the_same_result(path: Path) -> None:
    case = _read(path)
    graph = FitGraph.model_validate(case["graph"])
    graph.schema_version = "0.2"
    written = json.loads(graph.model_dump_json())
    assert written["schema_version"] == "0.2"
    got, want = fit(case | {"graph": written}), fit(case)
    for key, parameter in want["parameters"].items():
        assert got["parameters"][key]["value"] == pytest.approx(
            parameter["value"],
            rel=1e-12,
            abs=0.0,
        ), key


#: The one graph with a tie to a later node. As a shared parameter it stands at the first of its
#: nodes, which moves its column of the Jacobian; the fit then stops 5e-11 away (relative).
OTHER_COLUMN_ORDER = {"fe_l23_constrained"}


@pytest.mark.parametrize("path", GRAPHS, ids=lambda p: p.stem)
def test_ties_of_a_stored_graph_can_be_shared_parameters(path: Path) -> None:
    """The ties of the form ``node.param`` become shared parameters; the values stay."""
    case = _read(path)
    old = FitGraph.model_validate(case["graph"])
    new = _with_shared_parameters(old)
    if not new.parameters:
        assert not any(e.expression.replace(".", "_").isidentifier() for e in old.expr_edges)
        return
    got = FitResult.model_validate(fit(case | {"graph": json.loads(new.model_dump_json())}))
    want = FitResult.model_validate(fit(case))
    ties = [e for e in old.expr_edges if e not in new.expr_edges]
    assert sum(len(places) - 1 for places in got.shared_parameters.values()) == len(ties)
    with pytest.warns(DeprecationWarning):
        values = got.by_name()
    assert values.keys() == want.parameters.keys()
    rel = 1e-9 if path.stem in OTHER_COLUMN_ORDER else 1e-12
    for key, parameter in want.parameters.items():
        assert values[key].value == pytest.approx(parameter.value, rel=rel, abs=0.0), key


def test_the_stored_graphs_cover_the_format() -> None:
    cases = {p.stem: _read(p) for p in GRAPHS}
    nodes = [n for c in cases.values() for n in c["graph"]["nodes"]]
    parameters = [p for n in nodes for p in n["parameters"].values()]
    assert len(cases) >= 10
    assert any(c["graph"]["expr_edges"] for c in cases.values())
    assert any(p.get("expr") for p in parameters)
    assert any(p.get("scale") for p in parameters)
    assert any(not p["vary"] for p in parameters)
    assert any(p["min"] is not None for p in parameters)
    assert any(n.get("dataset_index") is not None for n in nodes)
    assert {len(c["measurements"]) for c in cases.values()} >= {1, 2, 3}


def test_a_bare_request_gives_the_result_of_release_0_1_0() -> None:
    """Values and standard errors, on every processor."""
    case = _read(BARE)
    got, want = fit(case), case["result"]
    _assert_values(want["parameters"], got["parameters"])
    for key, parameter in want["parameters"].items():
        assert got["parameters"][key]["stderr"] == pytest.approx(parameter["stderr"], rel=1e-9)


def test_a_bare_request_gives_the_bits_of_release_0_1_0() -> None:
    """Sum of squares and values, on the processor of the recording."""
    case = _read(BARE)
    _skip_on_another_processor(case["processor"])
    got, want = fit(case), case["result"]
    assert got["chi2"] == want["chi2"]
    for key, parameter in want["parameters"].items():
        assert got["parameters"][key]["value"] == parameter["value"], key


def test_on_another_processor_only_the_tests_of_bits_are_skipped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The values are compared there too, and the report says that the bits were not."""
    monkeypatch.setitem(globals(), "processor", lambda: "another processor")
    test_a_stored_graph_gives_the_recorded_result(GRAPHS[0])
    test_a_bare_request_gives_the_result_of_release_0_1_0()
    reason = r"bits not compared: .*, not another processor"
    for bits in (
        lambda: test_a_stored_graph_gives_the_recorded_bits(GRAPHS[0]),
        lambda: test_a_stored_graph_gives_the_recorded_bytes(GRAPHS[0]),
        test_a_bare_request_gives_the_bits_of_release_0_1_0,
    ):
        with pytest.raises(pytest.skip.Exception, match=reason):
            bits()


if __name__ == "__main__":
    for file in GRAPHS:
        content = _read(file)
        if "result" in content:
            continue
        result = {k: v for k, v in fit(content).items() if k not in LEFT_OUT}
        content |= {"processor": processor(), "result": result}
        file.write_text(json.dumps(content, separators=(",", ":")) + "\n", encoding="utf-8")
    digests = {file.stem: digest(fit(_read(file))) for file in GRAPHS}
    DIGESTS.write_text(
        json.dumps({"processor": processor(), "digests": digests}, indent=1) + "\n",
        encoding="utf-8",
    )
