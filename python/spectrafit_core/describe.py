"""What a fit would do, worked out before any data exist."""

from __future__ import annotations

import json
import math
import operator
from collections.abc import Mapping, Sequence
from importlib import import_module
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .graph import FitGraph, _to_jsonable
from .options import FitOptions
from .result import NoiseModel
from .wire import INPUT_SCHEMA_VERSION


class RequestProblem(BaseModel):
    """One reason why a request cannot be fitted.

    Attributes:
        kind (str): The kind, as ``SpecError.kind`` of the error a fit raises.
            Only ``global`` raises an ``EngineError`` instead for a
            ``dataset_index`` out of range.
        node (str | None): The id of the node it is about.
        param (str | None): The name of the parameter it is about.
        message (str): What is wrong.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: str
    node: str | None
    param: str | None
    message: str


class FitDescription(BaseModel):
    """What a fit would do, from the graph, the options and the shape of the data.

    If ``problems`` is not empty, the request cannot be fitted and every other
    field is empty or ``None``.

    Attributes:
        problems (tuple[RequestProblem, ...]): Why the request cannot be fitted.
        solver (str | None): The solver that runs; ``auto`` is resolved.
        solver_reason (str | None): Why it runs.
        jacobian_kind (Literal["analytic", "finite_difference"] | None): How the
            Jacobian is computed.
        jacobian_reason (str | None): Why it is computed like that.
        free_order (tuple[str, ...]): The free parameters, in the order of
            ``FitResult.covariance_param_order``.
        dof (int | None): Points less free parameters, at least 1, as
            ``FitResult.dof``.
        n_dims (int | None): Coordinates per point the models read; ``None`` for
            a graph without nodes, which cannot be fitted.
        n_points (int | None): The sum of the sizes given, so points the fit
            uses. ``FitResult.n_points`` counts masked points as well.
        noise_model (NoiseModel | None): What the statistics assume about the
            noise, as ``FitResult.noise_model``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    problems: tuple[RequestProblem, ...] = Field(default_factory=tuple)
    solver: str | None = None
    solver_reason: str | None = None
    jacobian_kind: Literal["analytic", "finite_difference"] | None = None
    jacobian_reason: str | None = None
    free_order: tuple[str, ...] = Field(default_factory=tuple)
    dof: int | None = None
    n_dims: int | None = None
    n_points: int | None = None
    noise_model: NoiseModel | None = None


def describe(
    graph: FitGraph | Mapping[str, object] | str,
    dataset_sizes: Sequence[int],
    *,
    n_dims: int | None = None,
    has_sigma: bool | Sequence[bool] = False,
    has_noise: bool | Sequence[bool] = False,
    options: FitOptions | None = None,
) -> FitDescription:
    """Say what ``fit`` would do, without data.

    The engine answers with the routine that also routes the fit, so the solver
    named here is the one that runs. No model is evaluated: the time does not
    depend on the number of points. Start values at which a node has no value
    wherever its points lie, such as two equal rates in a row, are a problem too.

    A graph with mistakes does not raise. All of them are listed in
    ``FitDescription.problems``, by the position of the node in the graph and
    then by parameter name. A [`FitGraph`][spectrafit_core.FitGraph] is checked
    when it is built, so give the graph as a dictionary or as JSON to get the
    list.

    An empty list does not promise that the fit runs. What only shows in the
    data or during the fit is not found: a value that is not finite, or too few
    spare points of a dataset for a noise level of its own.

    Args:
        graph (FitGraph | Mapping[str, object] | str): The graph, or its form as
            a dictionary or JSON text. Fields with a default may be left out of
            a dictionary.
        dataset_sizes (Sequence[int]): Points per dataset, without masked ones.
        n_dims (int | None): Coordinates per point of the data, to be checked
            against the models. ``None`` leaves this check out.
        has_sigma (bool | Sequence[bool]): Whether the data carry errors, for all
            datasets or one entry per dataset.
        has_noise (bool | Sequence[bool]): Whether the data have correlated noise
            (``MeasurementData.noise``) with a bandwidth of 1 or more, for all datasets or one
            entry per dataset. A dataset has either this or ``sigma``.
        options (FitOptions | None): The options of the fit, ``None`` for the
            defaults.

    Returns:
        FitDescription: What the fit would do, or why it cannot run.

    Raises:
        ParseError: The dictionary or JSON text does not have the form of a graph.
        SpecError: The ``schema_version`` is not supported, or ``has_sigma``
            or ``has_noise`` does not have one entry per dataset.
        ValueError: A dataset size or ``n_dims`` is negative.

    Examples:
        >>> from spectrafit_core import FitGraph, FitOptions, describe, gaussian
        >>> graph = FitGraph(nodes=[gaussian("peak", amplitude=1.0, center=0.0, sigma=1.0)])
        >>> plan = describe(graph, [200], options=FitOptions(solver="auto"))
        >>> plan.solver, plan.dof, plan.free_order
        ('varpro', 197, ('peak.amplitude', 'peak.center', 'peak.sigma'))
    """
    sizes = [operator.index(size) for size in dataset_sizes]
    if any(size < 0 for size in [*sizes, n_dims or 0]):
        msg = f"sizes cannot be negative: dataset_sizes={sizes}, n_dims={n_dims}"
        raise ValueError(msg)
    sigma, noise = (
        [given] * len(sizes) if isinstance(given, bool) else [bool(g) for g in given]
        for given in (has_sigma, has_noise)
    )
    options = FitOptions() if options is None else options
    core = import_module("spectrafit_core._core")
    answer = core.describe(
        _graph_json(graph),
        sizes,
        sigma,
        n_dims,
        options.model_dump_json(),
        has_noise=noise if any(noise) or len(noise) != len(sizes) else None,
    )
    return FitDescription.model_validate_json(answer)


def _graph_json(graph: FitGraph | Mapping[str, object] | str) -> str:
    """The graph as JSON, unchecked if it is not a ``FitGraph`` already."""
    match graph:
        case FitGraph():
            return graph.model_dump_json()
        case str():
            return graph
        case _:
            return json.dumps(_with_defaults(graph))


def _with_defaults(graph: Mapping[str, object]) -> object:
    """Fill in what ``FitGraph`` would, so that only real mistakes are left."""
    raw = _to_jsonable({"schema_version": INPUT_SCHEMA_VERSION, **graph})
    nodes = raw.get("nodes") if isinstance(raw, dict) else None
    for node in nodes if isinstance(nodes, list) else ():
        parameters = node.get("parameters") if isinstance(node, dict) else None
        for spec in parameters.values() if isinstance(parameters, dict) else ():
            if isinstance(spec, dict):
                spec.update({"min": None, "max": None, "vary": True} | spec)
                for side, unbounded in (("min", -math.inf), ("max", math.inf)):
                    if spec[side] == unbounded:
                        spec[side] = None
    return raw
