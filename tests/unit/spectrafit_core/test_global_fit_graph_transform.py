"""Unit tests for GlobalFitGraph.to_fit_graph() transformation.

Tests the replication of the nodes and the shared parameters in isolation,
without invoking the Rust engine or full fit pipeline.
"""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from spectrafit_core.exceptions import SpecError
from spectrafit_core.graph import FitGraph, GlobalFitGraph
from spectrafit_core.models import ModelNodeSpec, ModelType
from spectrafit_core.parameters import Parameter


def _gaussian(node_id: str, **params: float) -> ModelNodeSpec:
    """Helper: a gaussian ModelNodeSpec with given parameter values."""
    return ModelNodeSpec(
        id=node_id,
        model_type=ModelType.GAUSSIAN,
        parameters={k: Parameter(value=v) for k, v in params.items()},
    )


# ---------------------------------------------------------------------------
# Node count invariants
# ---------------------------------------------------------------------------


def test_global_only_produces_exact_node_count() -> None:
    """N global nodes × 0 local × S slices → N nodes in the flat graph."""
    g = GlobalFitGraph(
        global_nodes=[_gaussian("g0"), _gaussian("g1")],
        local_nodes=[],
        n_slices=3,
    )
    flat = g.to_fit_graph()
    assert len(flat.nodes) == 2
    assert flat.expr_edges == []


def test_local_replication_count() -> None:
    """0 global + L local × S slices → L×S nodes."""
    g = GlobalFitGraph(
        global_nodes=[],
        local_nodes=[_gaussian("bg")],
        n_slices=4,
    )
    flat = g.to_fit_graph()
    assert len(flat.nodes) == 4


def test_mixed_node_count() -> None:
    """G global + L local × S slices → G + L×S nodes."""
    g = GlobalFitGraph(
        global_nodes=[_gaussian("g0"), _gaussian("g1")],
        local_nodes=[_gaussian("l0"), _gaussian("l1")],
        n_slices=3,
    )
    flat = g.to_fit_graph()
    assert len(flat.nodes) == 2 + 2 * 3  # == 8


# ---------------------------------------------------------------------------
# Node-ID and dataset_index correctness
# ---------------------------------------------------------------------------


def test_replicated_node_ids_have_slice_suffix() -> None:
    """Local node 'bg' with n_slices=3 produces ids ['bg_s0', 'bg_s1', 'bg_s2']."""
    g = GlobalFitGraph(
        global_nodes=[],
        local_nodes=[_gaussian("bg")],
        n_slices=3,
    )
    flat = g.to_fit_graph()
    assert [n.id for n in flat.nodes] == ["bg_s0", "bg_s1", "bg_s2"]


def test_replicated_nodes_have_correct_dataset_index() -> None:
    """Each replica has dataset_index equal to its slice index i."""
    g = GlobalFitGraph(
        global_nodes=[],
        local_nodes=[_gaussian("l")],
        n_slices=3,
    )
    flat = g.to_fit_graph()
    for i, node in enumerate(flat.nodes):
        assert node.dataset_index == i


def test_all_node_ids_are_unique() -> None:
    """Replicated + global node IDs must be unique (FitGraph validates this)."""
    g = GlobalFitGraph(
        global_nodes=[_gaussian("g")],
        local_nodes=[_gaussian("l")],
        n_slices=3,
    )
    flat = g.to_fit_graph()
    ids = [n.id for n in flat.nodes]
    assert len(ids) == len(set(ids))


# ---------------------------------------------------------------------------
# shared_local_params → FitGraph.parameters
# ---------------------------------------------------------------------------


def test_a_shared_parameter_is_one_parameter_of_the_graph() -> None:
    """Every replica refers to it; nothing is tied."""
    g = GlobalFitGraph(
        global_nodes=[],
        local_nodes=[_gaussian("p", amplitude=1.5, sigma=0.4)],
        n_slices=3,
        shared_local_params=["amplitude"],
    )
    flat = g.to_fit_graph()
    assert flat.expr_edges == []
    assert flat.parameters == {"p_amplitude": Parameter(value=1.5)}
    assert [n.shared for n in flat.nodes] == [{"amplitude": "p_amplitude"}] * 3
    assert all(list(n.parameters) == ["sigma"] for n in flat.nodes)
    assert flat.schema_version == "0.2"


def test_two_nodes_with_the_same_joined_name_keep_two_parameters() -> None:
    """``a`` with ``lin_slope`` and ``a_lin`` with ``slope`` are written alike."""

    def one(node_id: str, kind: ModelType, name: str, value: float) -> ModelNodeSpec:
        return ModelNodeSpec(
            id=node_id,
            model_type=kind,
            parameters={name: Parameter(value=value)},
        )

    flat = GlobalFitGraph(
        global_nodes=[],
        local_nodes=[
            one("a", ModelType.EXP_OVER_LINEAR, "lin_slope", 1.0),
            one("a_lin", ModelType.LINEAR, "slope", 2.0),
        ],
        n_slices=2,
        shared_local_params=["lin_slope", "slope"],
    ).to_fit_graph()
    assert {name: p.value for name, p in flat.parameters.items()} == {
        "a_lin_slope": 1.0,
        "a_lin_slope_": 2.0,
    }
    assert flat.nodes[1].shared == flat.nodes[3].shared == {"slope": "a_lin_slope_"}


def test_a_missing_shared_parameter_is_ignored() -> None:
    """shared_local_params naming a parameter the node does not have changes nothing."""
    g = GlobalFitGraph(
        global_nodes=[],
        local_nodes=[_gaussian("l")],  # no 'sigma' parameter
        n_slices=3,
        shared_local_params=["sigma"],  # not in local node
    )
    flat = g.to_fit_graph()
    assert flat.expr_edges == []
    assert flat.parameters == {}
    assert flat.schema_version == "0.1"


# ---------------------------------------------------------------------------
# Hypothesis: random slices → always a valid DAG
# ---------------------------------------------------------------------------


@given(n_slices=st.integers(min_value=1, max_value=6))
@settings(max_examples=50)
def test_to_fit_graph_always_produces_valid_dag(n_slices: int) -> None:
    """for any n_slices in [1, 6], shared-param tying never introduces a cycle."""
    g = GlobalFitGraph(
        global_nodes=[_gaussian("g")],
        local_nodes=[_gaussian("l", amplitude=1.0)],
        n_slices=n_slices,
        shared_local_params=["amplitude"],
    )
    flat = g.to_fit_graph()
    assert isinstance(flat, FitGraph)
    # FitGraph validates acyclicity at construction; reaching here means no cycle
    assert len(flat.nodes) == 1 + n_slices  # 1 global + n_slices local replicas


@pytest.mark.parametrize("n_local", [1, 3])
def test_a_graph_of_too_many_nodes_is_refused_before_it_is_made(
    monkeypatch: pytest.MonkeyPatch,
    n_local: int,
) -> None:
    """The limit counts the copies of the local nodes, not the slices."""
    monkeypatch.setattr("spectrafit_core.graph._MAX_LOCAL_COPIES", 12)
    local = [_gaussian(f"l{i}") for i in range(n_local)]
    largest = 12 // n_local
    g = GlobalFitGraph(global_nodes=[_gaussian("g0")], local_nodes=local, n_slices=largest)
    assert len(g.to_fit_graph().nodes) == 13
    g = GlobalFitGraph(global_nodes=[], local_nodes=local, n_slices=largest + 1)
    with pytest.raises(SpecError, match=f"n_slices can be at most {largest};") as refused:
        g.to_fit_graph()
    assert refused.value.kind == "invalid_option"


@pytest.mark.parametrize("n_slices", [2**20 + 1, 10**5000], ids=["one", "digits"])
def test_a_small_request_cannot_ask_for_any_number_of_copies(n_slices: int) -> None:
    g = GlobalFitGraph(global_nodes=[], local_nodes=[_gaussian("bg")], n_slices=n_slices)
    with pytest.raises(SpecError, match="at most 1048576;"):
        g.to_fit_graph()


def test_slices_without_local_nodes_need_no_copy() -> None:
    """There is nothing to replicate, so their number costs nothing and has no limit."""
    g = GlobalFitGraph(global_nodes=[_gaussian("g0")], local_nodes=[], n_slices=10**12)
    assert [node.id for node in g.to_fit_graph().nodes] == ["g0"]
