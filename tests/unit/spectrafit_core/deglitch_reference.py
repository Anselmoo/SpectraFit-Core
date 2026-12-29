r"""The NumPy reference of the batch deglitch, written from the definition of the filter.

A point $y_i$ is compared with the median $m_i$ of its neighbours, the usable points within half
a window of it on the axis, itself left out. It is flagged when
$|y_i - m_i| > k \max(s\,\mathrm{MAD}_i, f)$, where $s$ turns the median absolute deviation of
normal noise into its standard deviation and $f$ is the noise floor of the whole spectrum, the same
measure of the differences of consecutive usable points over $\sqrt{2}$.

Nothing here comes from the engine. The arguments ``shift``, ``own_point`` and ``fixed_points`` of
[`flag`][tests.unit.spectrafit_core.deglitch_reference.flag] make wrong versions of it, with which
the tests show that their inputs can tell a wrong window from the right one.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

type Floats = NDArray[np.float64]
type Flags = NDArray[np.bool_]

SIGMA_PER_MAD = 1.482602218505602
"""One over the 0.75 quantile of the standard normal distribution."""

EPS = float(np.finfo(np.float64).eps)


def _middle(ordered: Floats, count: NDArray[np.intp]) -> Floats:
    """The median of the first ``count`` values of each ascending row."""
    rows = np.arange(len(ordered))
    return (ordered[rows, (count - 1) // 2] + ordered[rows, count // 2]) / 2.0


def _median(values: Floats) -> float:
    return float(_middle(np.sort(values)[None, :], np.array([values.size]))[0])


def noise_floor(values: Floats, usable: Flags) -> float:
    """The noise of a spectrum from the differences of consecutive usable points."""
    steps = np.diff(values[usable])
    return float(SIGMA_PER_MAD * _median(np.abs(steps - _median(steps))) / np.sqrt(2.0))


def flag(
    axis: Floats,
    values: Floats,
    excluded: Flags,
    *,
    window_x: float,
    k_mad: float = 6.0,
    min_neighbours: int = 3,
    shift: int = 0,
    own_point: bool = False,
    fixed_points: int | None = None,
) -> tuple[Flags, float]:
    """Flag the glitches of one spectrum; also return its noise floor.

    Args:
        axis: The coordinate of each point, ascending or descending.
        values: The value of each point.
        excluded: True at the points that do not count.
        window_x: Full width of the window in units of the axis.
        k_mad: Threshold in scaled median absolute deviations.
        min_neighbours: Fewest usable neighbours of a point that is judged.
        shift: Wrong on purpose if not 0: the window of the point so many places on.
        own_point: Wrong on purpose if True: a point is its own neighbour.
        fixed_points: Wrong on purpose if given: so many points to each side, whatever the axis.
    """
    usable = np.isfinite(values) & ~excluded
    floor = noise_floor(values, usable)
    # An end point of a window of whole steps belongs to it, whatever its rounding.
    half = window_x / 2.0 + 1e-9 * window_x + 8.0 * EPS * np.abs(axis).max()
    widest = 1
    while widest < axis.size and (np.abs(axis[widest:] - axis[:-widest]) <= half).any():
        widest += 1
    widest = max(widest, fixed_points or 0)

    here = np.arange(axis.size)[:, None]
    centre = np.minimum(here + shift, axis.size - 1)
    there = centre + np.arange(-widest, widest + 1)
    exists = (there >= 0) & (there < axis.size)
    there = there.clip(0, axis.size - 1)
    if fixed_points is None:
        inside = np.abs(axis[there] - axis[centre]) <= half
    else:
        inside = np.abs(there - centre) <= fixed_points
    inside &= exists & usable[there]
    if not own_point:
        inside &= there != here

    count = inside.sum(axis=1)
    judged = usable & (count >= min_neighbours)
    count = count[judged]
    # NaN sorts behind every number, so the neighbours come first in each row.
    near = np.sort(np.where(inside, values[there], np.nan)[judged], axis=1)
    middle = _middle(near, count)
    spread = _middle(np.sort(np.abs(near - middle[:, None]), axis=1), count)
    flags = np.zeros(axis.size, dtype=np.bool_)
    flags[judged] = np.abs(values[judged] - middle) > k_mad * np.maximum(
        SIGMA_PER_MAD * spread,
        floor,
    )
    return flags, floor
