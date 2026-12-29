r"""Find glitches in many spectra with one native call.

[`deglitch_batch`][spectrafit_core.deglitch.deglitch_batch] compares every point with the
median $m_i$ of its neighbours: the usable points within half a window of it on the axis, the point
itself left out. It is flagged when

$$|y_i - m_i| > k \, \max(s \, \mathrm{MAD}_i, f), \qquad s = 1 / \Phi^{-1}(3/4)$$

with the median absolute deviation $\mathrm{MAD}_i$ of the neighbours. The noise floor
$f = s \, \mathrm{MAD}(\Delta y) / \sqrt{2}$ comes from the differences of consecutive
usable points of the whole spectrum, so neighbours that happen to be almost equal do not turn ordinary
noise into glitches. This is the filter of Hampel with a window in units of the axis.

Nothing is changed or removed: the flags say which points to mask in a fit.

The module is part of every wheel and is not re-exported from ``spectrafit_core``;
import it as ``from spectrafit_core.deglitch import deglitch_batch``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from .exceptions import SpecificationError
from .fit import _phase_check_threads, _phase_load_core

__all__ = ["DeglitchError", "DeglitchResult", "DeglitchSpec", "deglitch_batch"]


class DeglitchSpec(BaseModel):
    """The window and the threshold of the search.

    The time grows with the number of points times the number of points in a window, so a window
    over the whole axis of a long spectrum is slow.

    Attributes:
        window_x (float): Full width of the window in units of the axis, not in points. Both ends
            belong to it: 10 steps of an even axis hold five neighbours to each side.
        k_mad (float): Threshold in scaled median absolute deviations.
        min_neighbours (int): Fewest usable neighbours a point needs to be judged; a point
            with fewer is never flagged.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    window_x: float = Field(gt=0.0, allow_inf_nan=False)
    k_mad: float = Field(default=6.0, gt=0.0, allow_inf_nan=False)
    min_neighbours: int = Field(default=3, ge=2)


class DeglitchError(BaseModel):
    """Why one spectrum of a batch could not be searched.

    Attributes:
        kind (Literal): ``shape_mismatch`` for axis, values and mask of different lengths;
            ``invalid_axis`` for an axis that is not finite, not strictly monotonic or
            shorter than two points; ``too_few_points`` for fewer than three usable points;
            ``zero_noise_floor`` when the differences do not scatter beyond
            rounding; ``noise_floor_overflow`` when they are too large to be calculated.
        message (str): The reason in words.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal[
        "shape_mismatch",
        "invalid_axis",
        "too_few_points",
        "zero_noise_floor",
        "noise_floor_overflow",
    ]
    message: str


class DeglitchResult(BaseModel):
    """The outcome for one spectrum: flags and noise floor, or an error.

    Attributes:
        index (int): Position of the spectrum in the batch.
        flags (NDArray[np.bool_] | None): ``True`` at each glitch; ``None`` with an error.
        noise_floor (float | None): The noise floor of the spectrum, in units of its values;
            ``None`` with an error.
        error (DeglitchError | None): Why the spectrum could not be searched.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    index: int = Field(ge=0)
    flags: NDArray[np.bool_] | None = None
    noise_floor: float | None = None
    error: DeglitchError | None = None

    @model_validator(mode="after")
    def _one_outcome(self) -> Self:
        parts = (self.flags is None, self.noise_floor is None, self.error is not None)
        if parts not in {(False, False, False), (True, True, True)}:
            msg = "a result holds either flags and a noise floor or an error"
            raise ValueError(msg)
        return self


class _ItemWire(BaseModel):
    """One element of the JSON array of ``_core.deglitch_batch``."""

    model_config = ConfigDict(extra="forbid")

    index: int
    flagged: list[int] = []
    noise_floor: float | None = None
    error: DeglitchError | None = None


_ITEMS: TypeAdapter[list[_ItemWire]] = TypeAdapter(list[_ItemWire])


def _vectors[T: np.generic](
    arrays: Sequence[ArrayLike],
    dtype: type[T],
    name: str,
) -> list[NDArray[T]]:
    """Every array as a contiguous vector of one type."""
    for index, array in enumerate(arrays):
        if np.ndim(array) != 1:
            msg = f"{name}[{index}] must have one dimension, got shape {np.shape(array)}"
            raise SpecificationError(msg)
        if np.ma.is_masked(array):
            msg = f"{name}[{index}] has masked points; mark them in excluded instead"
            raise SpecificationError(msg)
    return [np.ascontiguousarray(array, dtype=dtype) for array in arrays]


def deglitch_batch(
    axes: Sequence[ArrayLike],
    spectra: Sequence[ArrayLike],
    excluded: Sequence[ArrayLike] | None,
    spec: DeglitchSpec,
    *,
    threads: int | None = None,
) -> list[DeglitchResult]:
    """Find the glitches of every spectrum, each on its own, in one native call.

    Args:
        axes (Sequence[ArrayLike]): The axis of each spectrum, strictly ascending or descending
            in steps of any size.
        spectra (Sequence[ArrayLike]): The values of each spectrum; lengths may differ. A
            value that is not finite is neither flagged nor a neighbour.
        excluded (Sequence[ArrayLike] | None): A bool array for each spectrum, ``True`` at the
            points that do not count, such as those masked already. ``None`` excludes nothing.
        spec (DeglitchSpec): The window and the threshold, shared by all spectra.
        threads (int | None): Worker threads for this call; ``None`` uses the engine's default
            pool. The result is the same to the last bit at any number.

    Returns:
        One result per spectrum, in input order. A spectrum that cannot be searched has an
        ``error``; the others are not affected.

    Raises:
        SpecificationError: If the lists have different lengths, an array has more than one
            dimension or masked points, or ``threads`` is less than 1 or more than
            1024 (a ``ValueError`` subclass).
        EngineError: If the thread pool cannot be built.
    """
    _phase_check_threads(threads)
    values = _vectors(spectra, np.float64, "spectra")
    raw = _phase_load_core().deglitch_batch(
        _vectors(axes, np.float64, "axes"),
        values,
        None if excluded is None else _vectors(excluded, np.bool_, "excluded"),
        spec.model_dump_json(),
        threads=threads,
    )
    results = []
    for item, y in zip(_ITEMS.validate_json(raw), values, strict=True):
        flags = None
        if item.error is None:
            flags = np.zeros(y.size, dtype=np.bool_)
            flags[item.flagged] = True
        results.append(
            DeglitchResult(
                index=item.index,
                flags=flags,
                noise_floor=item.noise_floor,
                error=item.error,
            ),
        )
    return results
