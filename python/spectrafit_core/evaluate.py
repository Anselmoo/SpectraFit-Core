"""Evaluate helpers exposed at the top-level Python API."""

from __future__ import annotations

import json
from collections.abc import Mapping
from importlib import import_module

import numpy as np

from .data import MeasurementInput, dump_measurement_json
from .graph import FitGraph, _dump_params_json


def evaluate(
    graph: FitGraph,
    params: Mapping[str, object],
    data: MeasurementInput,
    *,
    dataset: int | None = None,
) -> np.ndarray:
    """Evaluate the summed model over ``data`` at fixed parameters (no fit).

    Validates ``graph`` into a [`FitGraph`][spectrafit_core.FitGraph], then
    calls the ``spectrafit_core._core`` PyO3 extension's ``evaluate`` (JSON-in,
    JSON-out): the graph, ``params``, and the measurement data are each
    serialised to JSON strings, the compiled Rust ``CompiledGraph`` sums every
    node's model contribution at the given parameter values (applying any
    ``expr_edges`` / per-parameter ``Parameter.expr`` ties as ``fit`` does: a
    tied parameter takes its expression's value, whatever ``params`` holds
    for it), and the resulting
    per-point vector comes back as a JSON array that is decoded into a NumPy
    array. This is a pure forward evaluation — no solver iterations run.

    With [`operators`][spectrafit_core.Operator] in the graph the result depends on
    all points in ``data``: the step, the default window of a kernel and the range that a
    background integrates over are taken from this ``x``, not from the data of a fit. On
    a part of the fitted range, or with another step, the curve is therefore another one,
    without an error. Pass the whole ``x`` of the fitted dataset, masked points
    included, and cut the result.

    Args:
        graph (FitGraph): Model topology as a
            [`FitGraph`][spectrafit_core.FitGraph] (or anything
            `FitGraph.model_validate` accepts). ``nodes`` must have
            unique ids; ``expr_edges`` and per-parameter ``expr``
            constraints, if present, must form a DAG.
        params (Mapping[str, object]): Parameter values keyed by
            ``"node_id.param_name"`` (dotted notation), e.g.
            ``{"peak1.amplitude": 1.0, "peak1.center": 0.0}``, a shared parameter
            by its name. ``result.parameters`` of a fit can be given as it is.
        data (MeasurementInput): Exactly one 1-D dataset, as a
            [`MeasurementData`][spectrafit_core.MeasurementData]. Only its ``x`` is used;
            ``y`` and ``sigma`` are ignored.
        dataset (int | None): Number of the dataset, counted from 0, whose curve is
            meant: the nodes with this ``dataset_index`` and those without one count. A graph
            with a ``dataset_index``, such as that of a joint fit, needs it; for any other graph it
            changes nothing. A number that no node has is accepted.

    Returns:
        A 1-D `numpy.ndarray` of ``float64`` model values, one per
        data point, in the same order as the flattened input ``x``.

    Raises:
        pydantic.ValidationError: If ``graph`` fails
            [`FitGraph`][spectrafit_core.FitGraph] validation (duplicate
            node ids, unknown nodes/params referenced by an expression edge,
            or a cyclic constraint graph).
        SpecError: Raised by the Rust engine (a ``ValueError`` subclass) if
            ``params`` is missing a parameter required by a node, if a node
            references an undefined model type, if a model reads more than one
            coordinate per point (``kind="dimensionality_mismatch"``; the
            evaluation is 1-D only), or if a tie cannot be
            evaluated at ``params`` (``kind="tie_evaluation_failed"``: a
            division by zero, or a value that is infinite or not a number), or if
            the graph needs ``dataset`` and it is missing (``kind="invalid_option"``);
            ``kind``, ``node`` and ``param`` name the problem.
        ParseError: If a value of ``params`` is not a finite number (a ``SpecError``).

    """
    validated_graph = FitGraph.model_validate(graph)
    core = import_module("spectrafit_core._core")
    payload = core.evaluate(
        validated_graph.model_dump_json(),
        _dump_params_json(params),
        dump_measurement_json(data),
        dataset=dataset,
    )
    return np.asarray(json.loads(payload), dtype=float)


def evaluate_components(
    graph: FitGraph,
    params: Mapping[str, object],
    data: MeasurementInput,
    *,
    dataset: int | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate each model node separately, returning per-node component arrays.

    Identical in spirit to [`evaluate`][spectrafit_core.evaluate], but calls the
    ``spectrafit_core._core`` extension's ``evaluate_components`` instead,
    which evaluates every node's model contribution independently (still
    applying any ``expr_edges`` / ``Parameter.expr`` ties) rather than
    summing them, so the returned components sum to what [`evaluate`][spectrafit_core.evaluate]
    (or [`best_fit`][spectrafit_core.FitResult]) would return.
    Useful for plotting individual peaks/baselines under a shared fit.

    With [`operators`][spectrafit_core.Operator] in the graph the result depends on
    all points in ``data``: the step, the default window of a kernel and the range that a
    background integrates over are taken from this ``x``, not from the data of a fit. On
    a part of the fitted range, or with another step, the curve is therefore another one,
    without an error. Pass the whole ``x`` of the fitted dataset, masked points
    included, and cut the result.

    Args:
        graph (FitGraph): Model topology as a
            [`FitGraph`][spectrafit_core.FitGraph] (or anything
            `FitGraph.model_validate` accepts). ``nodes`` must have
            unique ids; ``expr_edges`` and per-parameter ``expr``
            constraints, if present, must form a DAG.
        params (Mapping[str, object]): Parameter values keyed by
            ``"node_id.param_name"`` (dotted notation), e.g.
            ``{"peak1.amplitude": 1.0, "peak1.center": 0.0}``, a shared parameter
            by its name. ``result.parameters`` of a fit can be given as it is.
        data (MeasurementInput): Exactly one 1-D dataset, as a
            [`MeasurementData`][spectrafit_core.MeasurementData]. Only its ``x`` is used;
            ``y`` and ``sigma`` are ignored.
        dataset (int | None): Number of the dataset, counted from 0, whose curve is
            meant: the nodes with this ``dataset_index`` and those without one count. A graph
            with a ``dataset_index``, such as that of a joint fit, needs it; for any other graph it
            changes nothing. A number that no node has is accepted.

    Returns:
        A dict mapping each node's ``id`` to a 1-D `numpy.ndarray` of
        ``float64`` model values for that node alone, one value per data
        point, in the same order as the flattened input ``x``. The values of a
        node of another dataset are 0.

    Raises:
        pydantic.ValidationError: If ``graph`` fails
            [`FitGraph`][spectrafit_core.FitGraph] validation (duplicate
            node ids, unknown nodes/params referenced by an expression edge,
            or a cyclic constraint graph).
        SpecError: Raised by the Rust engine (a ``ValueError`` subclass) if
            ``params`` is missing a parameter required by a node, if a node
            references an undefined model type, if a model reads more than one
            coordinate per point (``kind="dimensionality_mismatch"``; the
            evaluation is 1-D only), or if a tie cannot be
            evaluated at ``params`` (``kind="tie_evaluation_failed"``: a
            division by zero, or a value that is infinite or not a number), or if
            the graph needs ``dataset`` and it is missing (``kind="invalid_option"``);
            ``kind``, ``node`` and ``param`` name the problem.
        ParseError: If a value of ``params`` is not a finite number (a ``SpecError``).

    """
    validated_graph = FitGraph.model_validate(graph)
    core = import_module("spectrafit_core._core")
    payload = core.evaluate_components(
        validated_graph.model_dump_json(),
        _dump_params_json(params),
        dump_measurement_json(data),
        dataset=dataset,
    )
    raw = json.loads(payload)
    return {key: np.asarray(value, dtype=float) for key, value in raw.items()}
