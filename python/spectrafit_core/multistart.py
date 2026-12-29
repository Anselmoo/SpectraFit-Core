"""Multi-start fit: one graph, one data set, many start points, one native call.

[`fit_multistart`][spectrafit_core.multistart.fit_multistart] substitutes each
row of ``starts`` for the free-parameter values of the graph, in the order of
``free_keys`` (the order of ``FitResult.covariance_param_order``), and fits the
same data from every start. Row ``i`` is start ``i``; rows are never reordered,
and row ``i`` equals the single [`fit`][spectrafit_core.fit] from that start
bit for bit, at any thread count. ``solver="global"`` without a seed draws one
seed per row; the row's ``rng`` record holds it, and the start rerun with
``FitOptions(seed=...)`` set to it equals the row.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError
from pydantic_core import to_json

from .data import MeasurementInput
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


class MultistartRowError(BaseModel):
    """One start whose fit failed; the other rows are unaffected.

    Attributes:
        index (int): Position of the start in ``starts``.
        message (str): The engine's error message for that start.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    index: int
    message: str


type MultistartRow = FitResult | MultistartRowError
"""Outcome of one start: the fit result, or the error of that start."""


class MultistartResult(BaseModel):
    """Result of [`fit_multistart`][spectrafit_core.multistart.fit_multistart].

    Attributes:
        free_keys (list[str]): Free-parameter keys, the column order of
            ``starts``.
        rows (list[MultistartRow]): One outcome per start, in start order.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    free_keys: list[str]
    rows: list[MultistartRow] = Field(default_factory=list)


class _RowWire(BaseModel):
    """Wire form of one row of ``_core.fit_multistart_arrays``."""

    model_config = ConfigDict(extra="forbid")

    index: int
    result: JsonValue = None
    error: str | None = None


class _MultistartWire(BaseModel):
    """Wire form of the ``_core.fit_multistart_arrays`` JSON object."""

    model_config = ConfigDict(extra="forbid")

    free_keys: list[str]
    rows: list[_RowWire]


def _as_starts(starts: NDArray[np.float64] | Sequence[Sequence[float]]) -> NDArray[np.float64]:
    """Return ``starts`` as a C-contiguous 2-D float64 array of finite values.

    Raises:
        SpecificationError: If ``starts`` is not 2-D or holds a non-finite value.
    """
    array = np.ascontiguousarray(np.asarray(starts, dtype=np.float64))
    if array.ndim != 2:
        msg = f"starts must be a 2-D array (n_starts, n_free), got shape {array.shape}"
        raise SpecificationError(msg)
    if not np.isfinite(array).all():
        msg = "starts must be finite (no NaN/inf)"
        raise SpecificationError(msg)
    return array


def fit_multistart(
    graph: FitGraph,
    starts: NDArray[np.float64] | Sequence[Sequence[float]],
    data: MeasurementInput,
    options: FitOptions | None = None,
    *,
    threads: int | None = None,
    compact: bool = False,
) -> MultistartResult:
    """Fit ``data`` once from every start point, in one native call.

    Args:
        graph (FitGraph): Model topology; its free parameters are the columns
            of ``starts``.
        starts (NDArray[np.float64] | Sequence[Sequence[float]]): Array of
            shape ``(n_starts, n_free)``; column ``j`` is ``free_keys[j]`` of
            the result (``covariance_param_order`` of a single fit).
        data (MeasurementInput): One data set (one or more datasets of a joint
            fit), shared by every start.
        options (FitOptions | None): Solver configuration; defaults to
            ``FitOptions()``.
        threads (int | None): Worker threads for this call; ``None`` uses the
            engine's default pool. The call parallelises over starts; each
            inner fit runs serially.
        compact (bool): Drop ``residuals``, ``init_fit``, ``components`` and
            ``dataset_slices`` from every row.

    Returns:
        The free-parameter keys and one outcome per start, in start order. To pick
        the best row compare ``aic``, which ranks them by their likelihood for
        every noise model. ``chi2`` leaves out datasets with an estimated noise level.

    Raises:
        SpecificationError: If ``threads`` is less than 1 or more than 1024, ``starts`` is not a
            finite 2-D array with one column per free parameter (the message
            names ``starts``), or the graph, options or data are rejected (a
            ``ValueError`` subclass, so ``except ValueError`` keeps working).
            An error the engine raises keeps its class and its ``kind``,
            ``node`` and ``param``.
        EngineError: If the engine cannot run the starts (for example, the
            thread pool cannot be built).
    """
    _phase_check_threads(threads)
    start_array = _as_starts(starts)
    try:
        validated_graph, validated_options = _phase_validate_graph_options(graph, options)
        x_arr, y_arr, sigma_arr, sizes, n_dims = _phase_prepare_arrays(data)
        mask = _phase_prepare_mask(data)
        raw = _phase_load_core().fit_multistart_arrays(
            validated_graph.model_dump_json(),
            start_array,
            x_arr,
            y_arr,
            sigma_arr,
            sizes,
            n_dims,
            validated_options.model_dump_json(),
            threads=threads,
            compact=compact,
            mask=mask,
            has_sigma=_phase_has_sigma(data),
            noise_json=_phase_prepare_noise(data),
        )
    except SpectraFitError:
        # Already typed (by the engine or by this package): keep kind, node
        # and param.
        raise
    except ValueError as exc:
        raise SpecificationError(str(exc)) from exc
    return _parse_multistart(raw, None if mask is None else mask.tolist())


def _parse_multistart(raw: str, mask: list[bool] | None = None) -> MultistartResult:
    """Turn ``_core.fit_multistart_arrays``'s JSON into a typed result.

    Each row's ``result`` is validated on its own, against the request
    ``mask`` (every row fits the same data); a result that fails
    validation becomes a [`MultistartRowError`][spectrafit_core.multistart.MultistartRowError]
    at its index and the other rows are kept.
    """
    wire = _MultistartWire.model_validate_json(raw)
    rows: list[MultistartRow] = []
    for item in wire.rows:
        if item.error is not None or item.result is None:
            rows.append(MultistartRowError(index=item.index, message=item.error or ""))
            continue
        try:
            rows.append(result_from_json(to_json(item.result), mask))
        except ValidationError as exc:
            rows.append(
                MultistartRowError(index=item.index, message=f"result validation failed: {exc}"),
            )
    return MultistartResult(free_keys=wire.free_keys, rows=rows)


__all__ = ["MultistartResult", "MultistartRow", "MultistartRowError", "fit_multistart"]
