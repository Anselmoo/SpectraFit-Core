"""Fit-graph contracts: model topology, expression edges, and global fits."""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from collections.abc import Mapping
from importlib import import_module
from numbers import Real
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from .data import MeasurementData, MeasurementInput, dump_measurement_json
from .exceptions import ParseError, SpecificationError
from .models import ModelNodeSpec, _parameter_names
from .operators import Operator
from .parameters import Parameter
from .relations import Relation
from .result import FitResult, ParameterResult
from .wire import (
    EXTENDED_INPUT_SCHEMA_VERSION,
    INPUT_SCHEMA_VERSION,
    check_identifier,
    check_schema_version,
)

if TYPE_CHECKING:
    # Lazy-import cycle break: .options imports nothing from .graph at
    # runtime, but importing it here unconditionally would still tie graph's
    # import order to options' — see the ``from .options import FitOptions``
    # deferred-inside-method-body imports below, which this only annotates.
    from .options import FitOptions

_REFERENCE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)\s*\.\s*([A-Za-z_][A-Za-z0-9_]*)")
"""A ``node.param`` reference; the engine allows blanks around the dot."""

_MAX_LOCAL_COPIES = 2**20
"""The most copies of local nodes that a ``GlobalFitGraph`` makes, some 3 GB for a peak with three
parameters. No joint fit of that size would end in a useful time."""

_LEFT_TO_THE_FIT = frozenset({"missing_parameter", "invalid_option", "empty_graph"})
"""The kinds of problems that a graph may have before it is fitted."""

type _Tie = tuple[str, str]
"""A tie as its target (``node.param``) and its expression."""


def _to_jsonable(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", by_alias=True)
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return [_to_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    return value


def _dump_params_json(params: Mapping[str, object]) -> str:
    """The parameter values of an evaluation as JSON.

    Args:
        params (Mapping[str, object]): For each name a number, or a
            [`ParameterResult`][spectrafit_core.ParameterResult], which stands for its value.

    Returns:
        str: A flat JSON object.

    Raises:
        ParseError: If a value is not a finite number.
    """
    values = {name: v.value if isinstance(v, ParameterResult) else v for name, v in params.items()}
    for name, value in values.items():
        if not _is_finite_number(value):
            msg = (
                f"JSON parse error: the value of {str(name)!r} must be a finite number, got {value!r:.60}; give "
                "{'node.param': number} or the parameters of a FitResult"
            )
            raise ParseError(msg)
    return json.dumps(_to_jsonable(values))


def _is_finite_number(value: object) -> bool:
    """Whether ``value`` is a number, Python's or NumPy's, that a double can hold; a truth value is none."""
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


class ExprEdge(BaseModel):
    """A directed expression edge that constrains one parameter to a formula.

    Attributes:
        target_node (str): ID of the node whose parameter is constrained.
        target_param (str): Name of the parameter to constrain.
        expression (str): Formula referencing other node params as
            ``node_id.param``: numbers, ``+ - * /``, parentheses, ``sqrt(...)`` and
            powers with a constant exponent, written ``^`` or ``**``.

    Note:
        Expression edges are validated for cycles and unknown nodes at
        construction time.  The engine parses them into a dependency-ordered,
        cycle-checked plan (a DAG) and evaluates them per solver iteration, so
        ``fit()`` applies the tie during fitting — they are not rejected.

    """

    target_node: str
    target_param: str
    expression: str

    model_config = ConfigDict(extra="forbid")

    @field_validator("target_node", "target_param")
    @classmethod
    def _targets_are_identifiers(cls, value: str) -> str:
        return check_identifier(value, "expr_edge target")


class FitGraph(BaseModel):
    """A directed acyclic graph specifying the model topology for a fit.

    Attributes:
        schema_version (str): IR schema version string (default ``"0.1"``, and
            ``"0.2"`` for a graph with ``derived``, ``parameters``,
            ``operators``, ``relations`` or a ``table``).
        nodes (list[ModelNodeSpec]): Ordered list of model nodes (each with a
            unique ``id``).
        expr_edges (list[ExprEdge]): Optional parameter-constraint edges.
            Must form a DAG.
        derived (dict[str, str]): Quantities to calculate from the fitted
            parameters, by name: ``{"ratio": "a.amplitude / b.amplitude"}``.
            An expression has the grammar of a tie and can refer to another
            derived quantity by its name. They have no part in the fit. Values
            and standard errors, from the full covariance and through ties, are
            in [`FitResult.derived`][spectrafit_core.FitResult] under the same
            names. An unknown name and a cycle are refused at construction.
        parameters (dict[str, Parameter]): Parameters that several nodes share,
            by name. A node uses one through ``ModelNodeSpec.shared``. The fit
            has one value, one Jacobian column and one standard error for it,
            and the result holds it once, under its name; every other parameter
            is called ``node_id.param``. A name is an identifier, so it has no
            dot. An expression refers to a shared parameter through any node that
            uses it (``"a.sigma"``); a tie of the shared parameter itself is its
            ``expr``. A shared parameter that no node uses is refused.
        operators (list[Operator]): Convolutions with a resolution function, and
            backgrounds that follow the peaks, see
            [`Operator`][spectrafit_core.Operator]. ``FitResult.components`` holds
            the broadened curve of each node and the curve of each background,
            and they add up to the best fit.
        relations (list[Relation]): Limits on the difference or the ratio of two parameters,
            such as the order of two centres, see [`Relation`][spectrafit_core.Relation].

    Note:
        The Rust engine parses ``expr_edges`` into a dependency-ordered,
        cycle-checked plan (``CompiledGraph.tied_plan``) and the LM/TRF solver
        loop applies that plan per iteration, so calling ``fit()`` with
        non-empty ``expr_edges`` evaluates the tied parameters during the fit.
        Per-parameter ``Parameter.expr`` is an equivalent constraint surface:
        both ``expr_edges`` and ``Parameter.expr`` are validated for cycles and
        unknown nodes at construction time and evaluated identically at fit-time.

    """

    schema_version: str = INPUT_SCHEMA_VERSION
    nodes: list[ModelNodeSpec]
    expr_edges: list[ExprEdge] = Field(default_factory=list)
    derived: dict[str, str] = Field(default_factory=dict, exclude_if=lambda names: not names)
    parameters: dict[str, Parameter] = Field(
        default_factory=dict,
        exclude_if=lambda names: not names,
    )
    operators: list[Operator] = Field(default_factory=list, exclude_if=lambda all_: not all_)
    relations: list[Relation] = Field(default_factory=list, exclude_if=lambda all_: not all_)

    model_config = ConfigDict(extra="forbid")

    @field_validator("schema_version")
    @classmethod
    def _schema_version_supported(cls, value: str) -> str:
        return check_schema_version(value, "graph")

    @field_serializer("schema_version")
    def _written_schema_version(self, value: str) -> str:
        """The version for what the graph uses also when it was set after construction."""
        extended = self._is_extended() and value == INPUT_SCHEMA_VERSION
        return EXTENDED_INPUT_SCHEMA_VERSION if extended else value

    def _is_extended(self) -> bool:
        """Whether the graph uses a field that ``INPUT_SCHEMA_VERSION`` does not have."""
        tables = any(node.table is not None for node in self.nodes)
        new = self.derived or self.parameters or self.operators or self.relations
        return bool(new or tables)

    @model_validator(mode="after")
    def _validate_graph(self) -> FitGraph:
        """Refuse what the engine refuses, in its order, at the first problem.

        The values, bounds and scales were checked with each parameter. Duplicate node ids come first, then the form of the ties (expressions
        that do not parse, targets set twice, cycles), then unknown parameters,
        then ties on or to a parameter that does not exist, then the derived quantities. Three refusals stay
        with the engine, because a graph may be built, and evaluated, before it
        can be fitted: a missing parameter, a model constant that is free
        or tied, and a graph without nodes. The engine checks a graph with shared parameters or operators as a whole.
        """
        repeated = [name for name, n in Counter(node.id for node in self.nodes).items() if n > 1]
        if repeated:
            msg = f"node ids must be unique, but {repeated[0]!r} is the id of more than one node"
            raise ValueError(msg)
        if self._is_extended() and self.schema_version == INPUT_SCHEMA_VERSION:
            self.schema_version = EXTENDED_INPUT_SCHEMA_VERSION
        if self.parameters or self.operators or any(node.shared for node in self.nodes):
            _check_by_engine(self, left=_LEFT_TO_THE_FIT)
            return self
        ties = _graph_ties(self)
        _check_tie_form(ties)
        _check_parameter_names(self.nodes)
        _check_tie_names(self.nodes, ties)
        if self.derived or self.relations:
            _check_by_engine(self, left=_LEFT_TO_THE_FIT)
        return self

    def compile(self) -> FitGraph:
        """Return this graph unchanged (validation happens at construction)."""
        return self

    def to_canonical_json(self) -> str:
        """Write the graph in one fixed form, for comparing, storing or hashing.

        Nodes and operators are sorted by id, ties by target and the keys of every object by
        name, and the ``schema_version`` is the lowest that has the fields used.
        Graphs that differ only in such an order have the same text, and
        reading the text and writing it again changes nothing. A fit does not
        use this form: a sum depends on the order of its nodes in the last digits.

        Returns:
            JSON without blanks.

        Raises:
            SpecError: If the graph cannot be compiled, for example because a
                parameter is missing.
        """
        core = import_module("spectrafit_core._core")
        return core.canonicalize(self.model_dump_json())

    def eval(
        self,
        params: Mapping[str, object],
        data: MeasurementInput,
        *,
        dataset: int | None = None,
    ) -> np.ndarray:
        """Evaluate the summed model over ``data`` at the given parameters.

        With [`operators`][spectrafit_core.Operator] in the graph the result depends on
        all points in ``data``: the step, the default window of a kernel and the range that a
        background integrates over are taken from this ``x``, not from the data of a fit. On
        a part of the fitted range, or with another step, the curve is therefore another one,
        without an error. Pass the whole ``x`` of the fitted dataset, masked points
        included, and cut the result.

        Args:
            params (Mapping[str, object]): Parameter values keyed by
                ``"node_id.param_name"`` (dotted notation), a shared parameter by its name;
                ``result.parameters`` of a fit can be given as it is.
            data (MeasurementInput): Exactly one 1-D dataset; only its ``x``
                coordinates are used.
            dataset (int | None): Number of the dataset, counted from 0, whose curve is
                meant. A graph with a ``dataset_index`` needs it, see
                [`evaluate`][spectrafit_core.evaluate].

        Returns:
            A 1-D `numpy.ndarray` of ``float64`` model values, one per data
            point, in the same order as the flattened input ``x``.

        Raises:
            ValueError: If more than one dataset is passed, the
                coordinates are n-D (use [`fit`][spectrafit_core.fit] for
                those), or the graph needs ``dataset`` and it is missing.

        """
        core = import_module("spectrafit_core._core")
        result_json = core.evaluate(
            self.model_dump_json(),
            _dump_params_json(params),
            dump_measurement_json(data),
            dataset=dataset,
        )
        return np.asarray(json.loads(result_json), dtype=float)

    def eval_components(
        self,
        params: Mapping[str, object],
        data: MeasurementInput,
        *,
        dataset: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Evaluate each node separately, returning per-node model arrays.

        With [`operators`][spectrafit_core.Operator] in the graph the result depends on
        all points in ``data``: the step, the default window of a kernel and the range that a
        background integrates over are taken from this ``x``, not from the data of a fit. On
        a part of the fitted range, or with another step, the curve is therefore another one,
        without an error. Pass the whole ``x`` of the fitted dataset, masked points
        included, and cut the result.

        Args:
            params (Mapping[str, object]): Parameter values keyed by
                ``"node_id.param_name"`` (dotted notation), a shared parameter by its name;
                ``result.parameters`` of a fit can be given as it is.
            data (MeasurementInput): Exactly one 1-D dataset; only its ``x``
                coordinates are used.
            dataset (int | None): Number of the dataset, counted from 0, whose curve is
                meant. A graph with a ``dataset_index`` needs it, see
                [`evaluate`][spectrafit_core.evaluate].

        Returns:
            A dict mapping each node's ``id`` to a 1-D `numpy.ndarray` of
            ``float64`` model values for that node alone.

        Raises:
            ValueError: If more than one dataset is passed, the
                coordinates are n-D (use [`fit`][spectrafit_core.fit] for
                those), or the graph needs ``dataset`` and it is missing.

        """
        core = import_module("spectrafit_core._core")
        result_json = core.evaluate_components(
            self.model_dump_json(),
            _dump_params_json(params),
            dump_measurement_json(data),
            dataset=dataset,
        )
        payload = json.loads(result_json)
        return {node_id: np.asarray(values, dtype=float) for node_id, values in payload.items()}


def _graph_ties(graph: FitGraph) -> list[_Tie]:
    """The ties of ``graph``: its ``expr_edges``, then every ``Parameter.expr`` by name."""
    edges = [(f"{e.target_node}.{e.target_param}", e.expression) for e in graph.expr_edges]
    return edges + [
        (f"{node.id}.{name}", param.expr)
        for node in graph.nodes
        for name, param in sorted(node.parameters.items())
        if param.expr is not None
    ]


def _first_unparsable(expressions: list[str]) -> tuple[int, str] | None:
    """Find the first expression the engine's grammar does not parse.

    The engine is asked, so that its parser is the only one. The expressions tie
    the parameters of a graph without nodes, whose other problems do not matter.

    Args:
        expressions (list[str]): The expressions.

    Returns:
        tuple[int, str] | None: The position of the expression and the
        parser's message, ``None`` if all parse.
    """
    if not expressions:
        return None
    edges = [
        {"target_node": "tie", "target_param": f"t{i}", "expression": expression}
        for i, expression in enumerate(expressions)
    ]
    request = json.dumps({"schema_version": INPUT_SCHEMA_VERSION, "nodes": [], "expr_edges": edges})
    core = import_module("spectrafit_core._core")
    unparsable = (
        (int(problem["param"][1:]), problem["message"])
        for problem in json.loads(core.validate_graph(request))
        if problem["kind"] == "invalid_expression"
    )
    return min(unparsable, default=None)


def _check_tie_form(ties: list[_Tie]) -> None:
    """Refuse a tie that does not parse, a target set twice and a cycle.

    Args:
        ties (list[_Tie]): The ties of the graph.

    Raises:
        ValueError: The first problem, naming the target or the cycle's path.
    """
    unparsable, cause = _first_unparsable([expression for _, expression in ties]) or (None, "")
    references: dict[str, list[str]] = {}
    for position, (target, expression) in enumerate(ties):
        if position == unparsable:
            msg = f"the expression of '{target}' does not parse: {cause}"
            raise ValueError(msg)
        if target in references:
            msg = f"two ties set '{target}'"
            raise ValueError(msg)
        references[target] = _references(expression)
    cycle = _first_cycle(references)
    if cycle is not None:
        msg = f"the ties of a FitGraph must be acyclic: {' -> '.join(cycle)}"
        raise ValueError(msg)


def _check_by_engine(graph: FitGraph, left: frozenset[str]) -> None:
    """Refuse a graph the engine refuses, with its message.

    Args:
        graph (FitGraph): The graph.
        left (frozenset[str]): The kinds of problems that a graph may have before it is fitted.

    Raises:
        ValueError: The first other problem.
    """
    core = import_module("spectrafit_core._core")
    for problem in json.loads(core.validate_graph(graph.model_dump_json())):
        if problem["kind"] not in left:
            raise ValueError(problem["message"].removeprefix("evaluation error: "))


def _references(expression: str) -> list[str]:
    """The ``node.param`` keys an expression that parses refers to.

    Examples:
        >>> _references("2.0 * (a.sigma + b . center)")
        ['a.sigma', 'b.center']
    """
    return [f"{node}.{param}" for node, param in _REFERENCE.findall(expression)]


def _first_cycle(references: dict[str, list[str]]) -> list[str] | None:
    """Find a cycle between tied parameters, by the engine's depth-first search.

    Args:
        references (dict[str, list[str]]): For each tied key, the keys its
            expression refers to.

    Returns:
        list[str] | None: The keys along the cycle, each referring to the
        next, the first equal to the last; ``None`` without a cycle.

    Examples:
        >>> _first_cycle({"a.x": ["b.x"], "b.x": ["c.x", "b.x"]})
        ['b.x', 'b.x']
        >>> _first_cycle({"a.x": ["b.x"], "b.x": ["c.x"]})
    """
    done: set[str] = set()
    for start, first in references.items():
        # The keys from ``start`` to the current one, each with its unvisited references.
        path = {} if start in done else {start: iter(first)}
        while path:
            key = next(reversed(path))
            for reference in path[key]:
                if reference in path:
                    keys = list(path)
                    return [*keys[keys.index(reference) :], reference]
                if reference in references and reference not in done:
                    path[reference] = iter(references[reference])
                    break
            else:
                done.add(key)
                path.popitem()
    return None


def _check_parameter_names(nodes: list[ModelNodeSpec]) -> None:
    """Refuse a parameter that the model of its node does not have.

    Args:
        nodes (list[ModelNodeSpec]): The nodes of the graph.

    Raises:
        ValueError: The first such parameter, in graph and name order.
    """
    for node in nodes:
        known = _parameter_names(node)
        name = min(set(node.parameters).difference(known), default=None)
        if name is not None:
            msg = (
                f"unknown parameter '{node.id}.{name}': "
                f"the model '{node.model_type.value}' has {', '.join(known)}; "
                "a constant for a tie belongs in its expression"
            )
            raise ValueError(msg)


def _check_tie_names(nodes: list[ModelNodeSpec], ties: list[_Tie]) -> None:
    """Refuse a tie on, or to, a parameter that does not exist.

    A parameter that a model requires and its node lacks counts as existing:
    the engine reports it as missing.

    Args:
        nodes (list[ModelNodeSpec]): The nodes of the graph.
        ties (list[_Tie]): Its ties.

    Raises:
        ValueError: The first target or reference that does not exist.
    """
    known = {node.id: frozenset(_parameter_names(node)) for node in nodes}

    def problem(key: str, role: str) -> str | None:
        node, param = key.split(".")
        if node not in known:
            return f"unknown {role} node: {node}"
        return None if param in known[node] else f"unknown {role} parameter: {param}"

    for target, expression in ties:
        reason = problem(target, "target")
        if reason is not None:
            msg = f"{reason} (the tie of '{target}')"
            raise ValueError(msg)
        for reference in _references(expression):
            reason = problem(reference, "source")
            if reason is not None:
                msg = f"{reason} (the tie of '{target}' refers to '{reference}')"
                raise ValueError(msg)


def _check_shared_names(names: list[str], known: set[str], owner: str) -> None:
    """Refuse the first of ``names`` that is not ``known``.

    Raises:
        ValueError: If there is one; the message names ``owner``, which has the known ones.
    """
    for name in names:
        if name not in known:
            msg = f"shared_local_params: {name!r} is no parameter of {owner}; known are {sorted(known)}"
            raise ValueError(msg)


def _index_in_a_slice(node: ModelNodeSpec) -> int | None:
    """The ``dataset_index`` of ``node`` in the fit of one slice, whose only dataset has the number 0.

    A node without an index stays without one, because the engine chooses the solver of ``auto``, and what it
    refuses, by whether a node has an index.
    """
    return None if node.dataset_index is None else 0


class GlobalFitGraph(BaseModel):
    """Multi-dataset graph with globally shared and locally free parameters.

    Use this when you have multiple datasets that share the same peak positions
    and widths (globally shared) but have independent amplitudes or other
    per-dataset parameters (locally free).  A typical use case is time-resolved
    spectroscopy: N spectra at different time points, all sharing peak centers
    and widths, with amplitudes that evolve over time.

    ```mermaid
    graph TD
        G["global_nodes<br/>(one copy, shared parameters)"]
        L0["local_nodes<br/>id_s0"]
        L1["local_nodes<br/>id_s1"]
        Ln["local_nodes<br/>id_s(n-1)"]
        D0["slice 0 data"]
        D1["slice 1 data"]
        Dn["slice n-1 data"]
        G --> D0
        G --> D1
        G --> Dn
        L0 --> D0
        L1 --> D1
        Ln --> Dn
    ```

    `to_fit_graph` assembles `global_nodes` plus one `_s{i}`-suffixed replica of
    `local_nodes` per slice into a flat `FitGraph`; `fit` solves that assembled
    graph jointly in one pass, while `fit_all_slices` fits `global_nodes` first
    against all stacked data, then refines each slice's `local_nodes` with the
    global parameters held fixed.

    Attributes:
        global_nodes (list[ModelNodeSpec]): Nodes whose parameters are shared
            across **all** datasets. Each node appears once in the assembled
            ``FitGraph``.
        local_nodes (list[ModelNodeSpec]): Nodes whose parameters are
            **replicated per dataset**. Each local node ``id`` gains a
            slice-index suffix ``"{id}_s{i}"`` (0-based) in the assembled
            graph.
        n_slices (int): Number of dataset slices to replicate local nodes for.
            [`to_fit_graph`][spectrafit_core.GlobalFitGraph.to_fit_graph] and
            [`fit`][spectrafit_core.GlobalFitGraph.fit] refuse more than 1,048,576 copies of local nodes.
        shared_local_params (list[str] | dict[str, list[str]]): Local-node
            parameter names shared (tied) across slices — per-*parameter*
            global analysis. Two forms: a flat ``list[str]`` (applied to
            every local node that has the named params) or a
            ``{local_node_id: [param_names]}`` mapping (per-node control, so
            different local nodes can share different parameters). Defaults
            to an empty list (no sharing). A name that no local node has, or a
            key that is no local node, is refused. The assembled graph and the result
            call such a parameter ``"{local_node_id}_{param}"``.
        schema_version (str): IR schema version string (default ``"0.1"``).

    Example:
        >>> g = GlobalFitGraph(
        ...     global_nodes=[ModelNodeSpec(id="peak", model_type="gaussian",
        ...                                 parameters={"amplitude": Parameter(value=1.0),
        ...                                             "center": Parameter(value=0.0),
        ...                                             "sigma": Parameter(value=1.0)})],
        ...     local_nodes=[ModelNodeSpec(id="bg", model_type="constant",
        ...                                parameters={"c": Parameter(value=0.0)})],
        ...     n_slices=10,
        ... )
        >>> flat = g.to_fit_graph()  # returns a standard FitGraph
        >>> len(flat.nodes)
        11

    """

    schema_version: str = INPUT_SCHEMA_VERSION
    global_nodes: list[ModelNodeSpec]
    local_nodes: list[ModelNodeSpec]
    n_slices: int = Field(ge=1)
    shared_local_params: list[str] | dict[str, list[str]] = Field(default_factory=list)
    """Local-node parameter names **shared across slices** — per-*parameter*
    global analysis (the lmfit ``fit_multi_datasets`` pattern, e.g. ``["sigma"]``
    to share peak width while amplitude/center stay per-dataset).

    Two forms:

    * a flat ``list[str]`` — applied to **every** local node that has the named
      params (e.g. ``["sigma"]``); or
    * a ``{local_node_id: [param_names]}`` mapping — **per-node** control (e.g.
      ``{"peak": ["sigma"], "bg": []}``), so different local nodes can share
      different parameters.

    Each becomes one shared parameter of the assembled graph, ``peak_sigma`` for
    ``sigma`` of the node ``peak``, so its value is optimised jointly over all
    datasets and the result holds it once, under that name.
    A name that no local node has is refused, and so is a key that is no local node and a
    name in its list that this node does not have. A name of a flat list is ignored at the nodes
    without it, and a fixed parameter stays as it is. Use ``global_nodes`` to
    share *every* parameter of a node."""

    model_config = ConfigDict(extra="forbid")

    @field_validator("schema_version")
    @classmethod
    def _schema_version_supported(cls, value: str) -> str:
        return check_schema_version(value, "graph")

    @model_validator(mode="after")
    def _shared_names_exist(self) -> GlobalFitGraph:
        """Refuse a shared name that belongs to no local node, so that a misspelt one is not ignored."""
        known: dict[str, set[str]] = {}
        for node in self.local_nodes:
            known.setdefault(node.id, set()).update(_parameter_names(node))
        shared = self.shared_local_params
        if isinstance(shared, list):
            _check_shared_names(shared, set().union(*known.values()), "any local node")
            return self
        for node_id, names in shared.items():
            if node_id not in known:
                msg = f"shared_local_params: {node_id!r} is no local node; the local nodes are {sorted(known)}"
                raise ValueError(msg)
            _check_shared_names(names, known[node_id], f"the local node {node_id!r}")
        return self

    def to_fit_graph(self) -> FitGraph:
        """Assemble a flat ``FitGraph`` by replicating local nodes per slice.

        Returns:
            A ``FitGraph`` with global nodes followed by ``n_slices`` copies of
            each local node.  Local node ids are suffixed ``"_s{i}"`` (e.g.
            ``"bg_s0"``, ``"bg_s1"`` …), each ``dataset_index``-scoped to its
            slice.  Each of the [`shared_local_params`][spectrafit_core.GlobalFitGraph.shared_local_params] is one entry of
            ``FitGraph.parameters``, named ``"{id}_{param}"``, that the
            replicas of all slices refer to; an underscore follows when two of
            them would have the same name.

        Raises:
            SpecificationError: If the local nodes of all slices are more than 1,048,576. The kind is
                ``"invalid_option"``.

        Note:
            A name in a flat ``shared_local_params`` that a node does not have is
            skipped for that node, and so is a parameter that is fixed (``vary=False``).

        """
        import copy

        n_local = len(self.local_nodes)
        if n_local and self.n_slices > _MAX_LOCAL_COPIES // n_local:
            msg = (
                f"GlobalFitGraph: with {n_local} local node(s), n_slices can be at most "
                f"{_MAX_LOCAL_COPIES // n_local}; fit fewer datasets together"
            )
            raise SpecificationError(msg, kind="invalid_option")

        shared = self.shared_local_params
        parameters: dict[str, Parameter] = {}
        locals_: list[ModelNodeSpec] = []
        for local in self.local_nodes:
            names = shared if isinstance(shared, list) else shared.get(local.id, [])
            own, refers = dict(local.parameters), dict(local.shared)
            for pname in names:
                if pname not in own or not own[pname].vary:
                    continue
                key = f"{local.id}_{pname}"
                while key in parameters:
                    key += "_"
                parameters[key] = own.pop(pname)
                refers[pname] = key
            locals_.append(local.model_copy(update={"parameters": own, "shared": refers}))

        nodes: list[ModelNodeSpec] = list(self.global_nodes)
        for i in range(self.n_slices if locals_ else 0):
            for local in locals_:
                replica = copy.deepcopy(local)
                replica = replica.model_copy(
                    update={"id": f"{local.id}_s{i}", "dataset_index": i},
                )
                nodes.append(replica)

        return FitGraph(
            schema_version=self.schema_version,
            nodes=nodes,
            parameters=parameters,
        )

    def fit(
        self,
        datasets: list[MeasurementData],
        options: FitOptions | None = None,
        *,
        threads: int | None = None,
    ) -> FitResult:
        """Fit all datasets in a single simultaneous (joint) solve.

        The lmfit ``fit_multi_datasets`` pattern.
        Builds one flattened [`FitGraph`][spectrafit_core.FitGraph] via [`to_fit_graph`][spectrafit_core.GlobalFitGraph.to_fit_graph] (global
        nodes + per-dataset local replicas scoped through ``dataset_index``) and
        minimises every shared and local parameter together over the
        concatenated residual. Shared parameters live on the global nodes; each
        dataset's local parameters live on its ``"{id}_s{i}"`` replica and only
        affect that dataset's points.

        Args:
            datasets (list[MeasurementData]): One ``MeasurementData`` per
                slice. Must have
                ``len(datasets) == n_slices``.
            options (FitOptions | None): ``FitOptions`` (or ``None`` for defaults).
            threads (int | None): Worker threads, as for [`fit`][spectrafit_core.fit].

        Returns:
            A single ``FitResult``: global params keyed by ``"{node_id}.{param}"``,
            per-dataset local params by ``"{node_id}_s{i}.{param}"``, those in
            ``shared_local_params`` once by ``"{node_id}_{param}"``, and
            per-dataset diagnostics in ``dataset_slices``.

        Raises:
            SpecificationError: If ``len(datasets) != n_slices``. Subclasses
                ``ValueError``, so ``except ValueError`` still catches it.

        Note:
            [`fit_all_slices`][spectrafit_core.GlobalFitGraph.fit_all_slices] is a
            two-stage approximation of this fit. Its shared values can be biased, and its
            standard errors do not show it; prefer this method.

        """
        from .fit import fit as _fit
        from .options import _as_options

        if len(datasets) != self.n_slices:
            msg = f"GlobalFitGraph.fit expects {self.n_slices} datasets, got {len(datasets)}"
            raise SpecificationError(msg)
        opts = _as_options(options)
        return _fit(self.to_fit_graph(), datasets, opts, threads=threads)

    def fit_all_slices(
        self,
        datasets: list[MeasurementData],
        options: FitOptions | None = None,
        *,
        threads: int | None = None,
    ) -> list[FitResult]:
        """Fit the shared nodes first and then each slice on its own: an approximation.

        Two stages:

        1. Fit ``global_nodes`` alone to the data of all slices together, **without
           the local nodes**.
        2. Per slice, fit the local nodes with the global nodes held at the
           values of the first stage. Every node acts on the slice, whatever its
           ``dataset_index``. Only whether a node has one still counts, as in a joint fit:
           ``solver="auto"`` then runs ``trf``, and what does not take such a node refuses it.

        Prefer [`fit`][spectrafit_core.GlobalFitGraph.fit], the joint fit, unless the
        slices need results of their own. It has none of these problems:

        * **The shared values can be biased.** What the local nodes describe is still in
          the data of the first stage, so the shared nodes take up a part of it,
          and more data does not help.
        * **The standard errors are conditional.** Those of the second stage treat the
          shared values as known exactly: they leave out the uncertainty of these values and
          give no hint of the bias, which can be many times larger. The shared
          parameters themselves have no standard error in the results.
        * **``shared_local_params`` is not used.** Each slice gets values of its own for
          these parameters.

        Args:
            datasets (list[MeasurementData]): One ``MeasurementData`` per
                slice.
            options (FitOptions | None): ``FitOptions`` (or ``None`` for defaults).
            threads (int | None): Worker threads of each fit, as for
                [`fit`][spectrafit_core.fit]. The slices are fitted one after another.

        Returns:
            List of ``FitResult``, one per slice, in dataset order.

        Raises:
            SpecificationError: If ``len(datasets) != n_slices``. Subclasses
                ``ValueError``, so ``except ValueError`` still catches it.
            SpecError: If a fit of either stage is refused. That includes a tied parameter that ends outside
                its ``min`` or ``max``, which the bias of the shared values can cause where the joint fit succeeds.

        """
        import copy

        from .fit import fit as _fit
        from .options import _as_options

        if len(datasets) != self.n_slices:
            msg = f"GlobalFitGraph.fit expects {self.n_slices} datasets, got {len(datasets)}"
            raise SpecificationError(msg)

        opts = _as_options(options)

        if self.global_nodes:
            global_graph = FitGraph(
                schema_version=self.schema_version,
                nodes=list(self.global_nodes),
            )
            global_result = _fit(global_graph, datasets, opts, threads=threads)
            global_fixed: dict[str, dict[str, float]] = {}
            for node in self.global_nodes:
                global_fixed[node.id] = {}
                for pname in node.parameters:
                    key = f"{node.id}.{pname}"
                    if key in global_result.parameters:
                        global_fixed[node.id][pname] = global_result.parameters[key].value
        else:
            global_fixed = {}

        slice_results: list[Any] = []
        for i, ds in enumerate(datasets):
            slice_nodes: list[ModelNodeSpec] = []

            for node in self.global_nodes:
                fixed_node = copy.deepcopy(node)
                fixed_params = global_fixed.get(node.id, {})
                new_params = {}
                for pname, param in node.parameters.items():
                    new_val = fixed_params.get(pname, param.value)
                    new_params[pname] = Parameter(value=new_val, vary=False)
                fixed_node = fixed_node.model_copy(
                    update={"parameters": new_params, "dataset_index": _index_in_a_slice(node)},
                )
                slice_nodes.append(fixed_node)

            for local in self.local_nodes:
                replica = copy.deepcopy(local)
                replica = replica.model_copy(
                    update={"id": f"{local.id}_s{i}", "dataset_index": _index_in_a_slice(local)},
                )
                slice_nodes.append(replica)

            slice_graph = FitGraph(
                schema_version=self.schema_version,
                nodes=slice_nodes,
            )
            slice_result = _fit(slice_graph, [ds], opts, threads=threads)
            slice_results.append(slice_result)

        return slice_results
