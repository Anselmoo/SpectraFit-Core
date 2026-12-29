r"""Alignment: how far a spectrum is shifted against a reference.

$$
y(x) = A \, R(x - \delta) + c
$$

The shift $\delta$ is fitted by least squares, so it is not tied to the grid and has a standard
error. The start is the shift with the smallest weighted residual sum
$\sum_i (y_i - A \, R(x_i - \delta) - c)^2 / \sigma_i^2$ among closely spaced ones, with $A$ and $c$ as the
model fits or fixes them at each.

Do not set ``extrapolate=True`` for a measured reference; set ``max_shift`` instead. Outside such a table the
curve follows the noise of its last points. It can fit a spectrum better at a shift far from the right one than at the
right one, and the result is then wrong with ``success=True``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from pydantic import BaseModel, ConfigDict

from .batch import BatchItemError, BatchOutcome, fit_batch
from .compose import constant, reference
from .data import MeasurementData
from .exceptions import EngineError, SpecError
from .fit import fit
from .graph import FitGraph
from .models import ReferenceTable
from .options import FitOptions
from .result import FitResult

NODE = "reference"
"""The id of the node with the shift: the result has ``reference.shift``."""


class AlignModel(BaseModel):
    """What is fitted besides the shift.

    Attributes:
        scale (bool): Whether the factor $A$ on the reference is fitted. It is 1 otherwise.
        offset (bool): Whether a constant $c$ is fitted. It is 0 otherwise.
        max_shift (float | None): The largest shift in either direction. Points of a spectrum
            closer than that to an end of the reference are left out, so that a reference measured on the
            same grid has room to move. ``None`` uses every point, and the shift can go
            as far as the reference reaches beyond the spectrum. In a reference with ``extrapolate=True`` no
            point is left out, and ``max_shift`` only limits the shift.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    scale: bool = True
    offset: bool = False
    max_shift: float | None = None

    def graph(self, table: ReferenceTable) -> FitGraph:
        """Return the graph of the alignment to the reference."""
        limit = math.inf if self.max_shift is None else self.max_shift
        if self.max_shift is not None:
            # Only left-out points are ever outside; the curve needs some value at them.
            table = table.model_copy(update={"extrapolate": True})
        node = reference(
            NODE,
            table=table,
            amplitude=1.0,
            amplitude_vary=self.scale,
            shift=0.0,
            shift_min=-limit,
            shift_max=limit,
        )
        return FitGraph(nodes=[node, constant("offset", c=0.0)] if self.offset else [node])

    def used_part(self, scan: MeasurementData, table: ReferenceTable) -> MeasurementData:
        """Return the spectrum with the points that ``max_shift`` could take off the reference masked."""
        if self.max_shift is None or table.extrapolate:
            return scan
        x = np.asarray(scan.x, dtype=float).ravel()
        if x.size != len(scan.y):
            return scan  # more than one coordinate, which the engine refuses
        outside = (x - self.max_shift < table.x[0]) | (x + self.max_shift > table.x[-1])
        if not outside.any():
            return scan
        if scan.mask is not None:
            outside |= np.asarray(scan.mask, dtype=bool)
        return scan.model_copy(update={"mask": outside.tolist()})


# The fit has few parameters, so the last digits cost one more step.
_OPTIONS = FitOptions(tolerance=1e-12)

_NOT_SEARCHED = "align cannot search"
"""How the engine begins the message about too many shifts, which a fit without the search never has."""


def align(
    scan: MeasurementData,
    table: ReferenceTable,
    model: AlignModel | None = None,
    options: FitOptions | None = None,
) -> FitResult:
    r"""Fit the shift of one spectrum against a reference.

    Args:
        scan (MeasurementData): The spectrum. Its ``sigma`` weights the fit and the search for its
            start, and sets the errors. Masked points count in neither.
        table (ReferenceTable): The reference. It must reach further than the spectrum on both
            sides, or see ``AlignModel.max_shift``. Leave ``extrapolate`` off for a measured one.
        model (AlignModel | None): What is fitted besides the shift; a factor by default.
        options (FitOptions | None): Solver options. The default is ``"lm"`` with a tolerance of
            $10^{-12}$.

    Returns:
        The result. ``parameters["reference.shift"]`` is positive for a spectrum that lies at
        higher $x$ than the reference.

    Raises:
        SpecError: If the request is not valid, for example for a value that is not finite, or if the
            shifts are too many to search them all; a ``max_shift`` then helps.
        EngineError: If the fit could not be run.
    """
    (outcome,) = align_batch([scan], table, model, options, threads=1)
    if isinstance(outcome, FitResult):
        return outcome
    if outcome.message.startswith(_NOT_SEARCHED):
        raise SpecError(outcome.message, kind="invalid_option", node=NODE, param="shift")
    # The same request alone raises the typed error behind the message.
    model = model or AlignModel()
    fit(model.graph(table), model.used_part(scan, table), options or _OPTIONS)
    raise EngineError(outcome.message)


def align_batch(
    scans: Sequence[MeasurementData],
    table: ReferenceTable,
    model: AlignModel | None = None,
    options: FitOptions | None = None,
    *,
    threads: int | None = None,
    compact: bool = False,
) -> list[BatchOutcome]:
    """Fit the shift of every spectrum against one reference, in one native call.

    Each outcome equals ``align(scans[i], table, model, options)`` bit for bit, at any thread
    count. The reference is sent to the engine once.

    Args:
        scans (Sequence[MeasurementData]): The spectra; lengths and grids may differ.
        table (ReferenceTable): The reference.
        model (AlignModel | None): What is fitted besides the shift; a factor by default.
        options (FitOptions | None): Solver options, see [`align`][spectrafit_core.align.align].
        threads (int | None): Worker threads for this call; ``None`` uses the default pool.
        compact (bool): Leave the arrays per point out of the results, as in
            [`fit_batch`][spectrafit_core.batch.fit_batch].

    Returns:
        One outcome per spectrum, in input order. A spectrum that cannot be fitted, or has too many
        shifts to search them all, has a
        [`BatchItemError`][spectrafit_core.batch.BatchItemError] at its place.

    Raises:
        SpecificationError: If the reference, the options or ``threads`` are not valid.
        EngineError: If the engine cannot run the batch.
    """
    model = model or AlignModel()
    return fit_batch(
        model.graph(table),
        [model.used_part(scan, table) for scan in scans],
        options or _OPTIONS,
        threads=threads,
        compact=compact,
        align=NODE,
    )


__all__ = ["NODE", "AlignModel", "BatchItemError", "align", "align_batch"]
