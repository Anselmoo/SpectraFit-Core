"""Batch fit: one independent fit per spectrum in one native call.

[`fit_batch`][spectrafit_core.batch.fit_batch] is not the joint fit.
``fit(graph, [A, B, C])`` fits one shared model to all datasets at once;
``fit_batch(graph, [A, B, C])`` runs three independent fits and returns three
outcomes in input order. Spectra may have different lengths.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise

import numpy as np
from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, ValidationError
from pydantic_core import to_json

from .data import MeasurementData
from .exceptions import SpecificationError, SpectraFitError
from .fit import (
    _phase_check_threads,
    _phase_has_sigma,
    _phase_load_core,
    _phase_prepare_arrays,
    _phase_prepare_mask,
    _phase_prepare_noise,
    _phase_validate_graph_options,
)
from .graph import FitGraph
from .options import FitOptions
from .result import FitResult, result_from_json


class BatchItemError(BaseModel):
    """One batch item whose fit failed; the other items are unaffected.

    Attributes:
        index (int): Position of the failed spectrum in the input sequence.
        message (str): The engine's error message for that spectrum. A dataset in it
            is counted as in ``index``.
        kind (str | None): The machine-readable kind that the single fit raises,
            such as ``"empty_data"``; ``None`` if the engine gave a result that could not be read.
        node (str | None): Id of the node concerned, if known.
        param (str | None): Name of the parameter concerned, if known.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int
    message: str
    kind: str | None = None
    node: str | None = None
    param: str | None = None


type BatchOutcome = FitResult | BatchItemError
"""Outcome of one batch item: the fit result, or the error of that item."""


class _BatchItemWire(BaseModel):
    """Wire form of one item of ``_core.fit_arrays_batch``'s JSON array.

    ``result`` stays raw JSON here: each item's result is validated on its own
    (see [`_parse_batch`][spectrafit_core.batch._parse_batch]), so one result
    that fails validation cannot discard the others.
    """

    model_config = ConfigDict(extra="forbid")

    index: int
    result: JsonValue = None
    error: str | None = None
    kind: str | None = None
    node: str | None = None
    param: str | None = None


_BATCH_ADAPTER: TypeAdapter[list[_BatchItemWire]] = TypeAdapter(list[_BatchItemWire])


def fit_batch(
    graph: FitGraph,
    datasets: Sequence[MeasurementData],
    options: FitOptions | None = None,
    *,
    threads: int | None = None,
    compact: bool = False,
    align: str | None = None,
) -> list[BatchOutcome]:
    """Fit every spectrum independently with the same graph, in one native call.

    Each outcome equals ``fit(graph, datasets[i], options)`` bit for bit, at any
    thread count. ``solver="global"`` without a seed draws one seed per spectrum,
    recorded in that outcome's ``rng``; the single fit with that seed equals it.
    A spectrum whose fit fails yields a
    [`BatchItemError`][spectrafit_core.batch.BatchItemError] at its position;
    the other spectra are still fitted.

    Args:
        graph (FitGraph): Model topology shared by every fit.
        datasets (Sequence[MeasurementData]): The spectra; lengths may differ,
            the number of x-dimensions must not.
        options (FitOptions | None): Solver configuration; defaults to
            ``FitOptions()``.
        threads (int | None): Worker threads for this call; ``None`` uses the
            engine's default pool. The batch parallelises over spectra; each
            inner fit runs serially.
        compact (bool): Drop ``residuals``, ``init_fit``, ``components`` and
            ``dataset_slices`` from every result (as
            [`fit_fast`][spectrafit_core.fit_fast] does) to cut the transfer
            and validation cost; every remaining field, ``best_fit``
            included, is bitwise that of the full result.
        align (str | None): Id of a ``reference`` node with a free ``shift``. Every spectrum then
            starts at its own shift, the one with the smallest weighted residual sum of the curve of
            the node and the ``constant`` nodes, and not at the one of the graph. No other node is
            looked at: one about as large as the reference can lead to a wrong shift without a
            warning. Only a factor above 0 is looked for when the bounds of ``amplitude``
            allow one. A spectrum that is the reference turned upside down then ends at a wrong
            shift, also with ``success=True``; it is found with ``amplitude_max=0`` or a fixed
            negative ``amplitude``. See [`align_batch`][spectrafit_core.align.align_batch].

    Returns:
        One outcome per spectrum, in input order.

    Raises:
        SpecificationError: If ``threads`` is less than 1 or more than 1024, if the spectra do
            not share one number of x-dimensions, or if the graph, options or
            arrays are rejected (a ``ValueError`` subclass, so
            ``except ValueError`` keeps working). An error the engine raises
            keeps its class (``SpecError`` is ``SpecificationError``) and its
            ``kind``, ``node`` and ``param``.
        EngineError: If the engine cannot run the batch (for example, the
            thread pool cannot be built).
    """
    _phase_check_threads(threads)
    items = list(datasets)
    try:
        validated_graph, validated_options = _phase_validate_graph_options(graph, options)
        if not items:
            return []
        x_arr, y_arr, sigma_arr, sizes, n_dims = _phase_prepare_arrays(items)
        mask = _phase_prepare_mask(items)
        raw = _phase_load_core().fit_arrays_batch(
            validated_graph.model_dump_json(),
            x_arr,
            y_arr,
            sigma_arr,
            sizes,
            n_dims,
            validated_options.model_dump_json(),
            has_sigma=_phase_has_sigma(items),
            threads=threads,
            compact=compact,
            mask=mask,
            align=align,
            noise_json=_phase_prepare_noise(items),
        )
    except SpectraFitError:
        # Already typed (by the engine or by this package): keep kind, node
        # and param.
        raise
    except ValueError as exc:
        raise SpecificationError(str(exc)) from exc
    masks: list[list[bool] | None] | None = None
    if mask is not None:
        offsets = np.cumsum([0, *sizes]).tolist()
        masks = [mask[a:b].tolist() for a, b in pairwise(offsets)]
    return _parse_batch(raw, masks)


def _parse_batch(raw: str, masks: Sequence[list[bool] | None] | None = None) -> list[BatchOutcome]:
    """Turn ``_core.fit_arrays_batch``'s JSON array into typed outcomes.

    Each ``result`` is validated on its own and in JSON mode, as
    [`fit`][spectrafit_core.fit] validates its result string. A result that
    fails validation (e.g. a non-finite value where a number is required)
    becomes a [`BatchItemError`][spectrafit_core.batch.BatchItemError] at its
    index; the other items are kept. ``masks`` holds the request mask of each
    item (by index), against which its result is validated.
    """
    outcomes: list[BatchOutcome] = []
    for item in _BATCH_ADAPTER.validate_json(raw):
        if item.error is not None or item.result is None:
            outcomes.append(
                BatchItemError(
                    index=item.index,
                    message=item.error or "",
                    kind=item.kind,
                    node=item.node,
                    param=item.param,
                ),
            )
            continue
        try:
            item_mask = None if masks is None else masks[item.index]
            outcomes.append(result_from_json(to_json(item.result), item_mask))
        except ValidationError as exc:
            outcomes.append(
                BatchItemError(index=item.index, message=f"result validation failed: {exc}"),
            )
    return outcomes


__all__ = ["BatchItemError", "BatchOutcome", "fit_batch"]
