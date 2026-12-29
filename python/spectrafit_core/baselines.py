r"""Baselines of a spectrum that need no model of its peaks.

[`baseline`][spectrafit_core.baselines.baseline] calculates one of seven baselines, chosen by the
type of its settings. A repeated fit of a smooth curve, each time with less regard for the points above
it:

- [`Asls`][spectrafit_core.baselines.Asls], [`Airpls`][spectrafit_core.baselines.Airpls] and
  [`Arpls`][spectrafit_core.baselines.Arpls] minimise
  $\sum_i w_i (y_i - z_i)^2 + \lambda \sum_i (z_i - 2 z_{i+1} + z_{i+2})^2$ with three rules for the
  weights $w_i$;
- [`Modpoly`][spectrafit_core.baselines.Modpoly] fits a polynomial to data that are cut down to the
  last one.

Minima, maxima and means over windows, without a fit:

- [`Snip`][spectrafit_core.baselines.Snip], [`RollingBall`][spectrafit_core.baselines.RollingBall] and
  [`Morphological`][spectrafit_core.baselines.Morphological].

A baseline taken off before a fit is a decision that the standard errors of the fit do not
know. Where the background has a simple form, fit it together with the peaks instead.

The module is part of every wheel and is not re-exported from ``spectrafit_core``;
import it as ``from spectrafit_core.baselines import Arpls, baseline``.
"""

from __future__ import annotations

from typing import Annotated, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, ConfigDict, Field

from .exceptions import SpecificationError
from .fit import _phase_load_core

__all__ = [
    "Airpls",
    "Arpls",
    "Asls",
    "BaselineResult",
    "BaselineSpec",
    "Modpoly",
    "Morphological",
    "RollingBall",
    "Snip",
    "baseline",
]

type _Positive = Annotated[float, Field(gt=0.0, allow_inf_nan=False)]


class _Repeated(BaseModel):
    """What the methods with a repeated fit share."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_iter: int = Field(default=50, ge=0)
    tol: _Positive = 1e-3


class _Windowed(BaseModel):
    """What the methods with windows share."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    half_window: int = Field(ge=1)


class Asls(_Repeated):
    r"""Asymmetric least squares smoothing (Eilers and Boelens, 2005).

    A point above the curve weighs $p$, any other $1 - p$.

    Attributes:
        method (Literal['asls']): Discriminator.
        lam (float): Stiffness $\lambda$; larger is smoother. It goes with the fourth power of the
            width of a structure in points.
        p (float): Weight of a point above the curve, between 0 and 1; small for peaks that
            point up.
        max_iter (int): The most fits after the first one.
        tol (float): Converged when the weights change by less than this, relative to their
            Euclidean length.
    """

    method: Literal["asls"] = "asls"
    lam: _Positive = 1e6
    p: float = Field(default=0.01, gt=0.0, lt=1.0)


class Airpls(_Repeated):
    r"""Adaptive iteratively reweighted penalised least squares (Zhang, Chen and Liang, 2010).

    In fit $t + 1$ a point below the curve weighs $\exp(t\,|d_i| / \sum_j |d_j|)$ with
    the residuals $d$ below the curve, any other point 0.

    Attributes:
        method (Literal['airpls']): Discriminator.
        lam (float): Stiffness $\lambda$; larger is smoother.
        max_iter (int): The most fits after the first one.
        tol (float): Converged when the residuals below the curve add up to less than this part of
            $\sum_i |y_i|$.
    """

    method: Literal["airpls"] = "airpls"
    lam: _Positive = 1e6


class Arpls(_Repeated):
    r"""Asymmetrically reweighted penalised least squares (Baek, Park, Ahn and Choo, 2015).

    The weight of a point is a logistic function of its residual, set by the mean and the standard
    deviation of the residuals below the curve. Noise on both sides of the baseline
    counts alike, so the baseline runs through the middle of the noise.

    Attributes:
        method (Literal['arpls']): Discriminator.
        lam (float): Stiffness $\lambda$; larger is smoother.
        max_iter (int): The most fits after the first one.
        tol (float): Converged when the weights change by less than this, relative to their
            Euclidean length.
    """

    method: Literal["arpls"] = "arpls"
    lam: _Positive = 1e5


class Modpoly(_Repeated):
    """A polynomial below the peaks (Lieber and Mahadevan-Jansen, 2003).

    Every value above the last fit is replaced by the fit before the next one.

    Attributes:
        method (Literal['modpoly']): Discriminator.
        degree (int): Degree of the polynomial, at most 100.
        max_iter (int): The most fits after the first one.
        tol (float): Converged when the fit changes by less than this, relative to its Euclidean
            length.
    """

    method: Literal["modpoly"] = "modpoly"
    degree: int = Field(default=2, ge=0, le=100)
    max_iter: int = Field(default=250, ge=0)


class Snip(_Windowed):
    """Statistics-sensitive clipping of peaks (Ryan et al., 1988; Morhac et al., 1997).

    Each value is cut down to the mean of its two neighbours at distance 1, then 2, up to
    ``half_window``. The counts are not transformed; pass their logarithm or square root if
    they span several orders of magnitude.

    Attributes:
        method (Literal['snip']): Discriminator.
        half_window (int): Largest distance in points, about the width of the widest peak.
    """

    method: Literal["snip"] = "snip"


class RollingBall(_Windowed):
    """The rolling ball (Kneen and Annegarn, 1996).

    The least value of each window, the greatest of those, and their mean.

    Attributes:
        method (Literal['rolling_ball']): Discriminator.
        half_window (int): Points to each side in all three windows; a window has to be wider than a
            peak.
    """

    method: Literal["rolling_ball"] = "rolling_ball"


class Morphological(_Windowed):
    """The morphological opening, cut down to the mean of its dilation and its erosion.

    After Perez-Pueyo, Soneira and Ruiz-Moreno (2010), with a window that you choose.

    Attributes:
        method (Literal['morphological']): Discriminator.
        half_window (int): Points to each side in every window; a window has to be wider than a
            peak.
    """

    method: Literal["morphological"] = "morphological"


type BaselineSpec = Annotated[
    Asls | Airpls | Arpls | Modpoly | Snip | RollingBall | Morphological,
    Field(discriminator="method"),
]
"""The method of a baseline with its settings."""


_METHODS = (Asls, Airpls, Arpls, Modpoly, Snip, RollingBall, Morphological)
"""The classes of ``BaselineSpec``."""


class BaselineResult(BaseModel):
    """A baseline and how it came about.

    Attributes:
        values (NDArray[np.float64]): The baseline at each point.
        fits (int): The number of fits made, the first one included; 0 for a method without a fit.
        stop (Literal): Why the fits ended: ``converged``; ``max_iterations`` if the last allowed
            fit still changed by more than the tolerance; ``no_points_below`` if fewer than two
            points lay below the curve, so that no weights follow from it; ``direct`` for a
            method without a repeated fit.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    values: NDArray[np.float64]
    fits: int = Field(ge=0)
    stop: Literal["converged", "max_iterations", "no_points_below", "direct"]


class _Wire(BaseModel):
    """The JSON object of ``_core.baseline``."""

    model_config = ConfigDict(extra="forbid")

    values: list[float]
    fits: int
    stop: Literal["converged", "max_iterations", "no_points_below", "direct"]


def _vector(array: ArrayLike, name: str) -> NDArray[np.float64]:
    """An array as a contiguous vector of floats."""
    if np.ndim(array) != 1:
        msg = f"{name} must have one dimension, got shape {np.shape(array)}"
        raise SpecificationError(msg)
    if np.ma.is_masked(array):
        msg = f"{name} has masked points, but a baseline takes no mask; fill or cut them before"
        raise SpecificationError(msg)
    return np.ascontiguousarray(array, dtype=np.float64)


def baseline(y: ArrayLike, spec: BaselineSpec, *, x: ArrayLike | None = None) -> BaselineResult:
    """Calculate a baseline of one spectrum.

    Args:
        y (ArrayLike): The values, all finite.
        spec (BaselineSpec): The method with its settings.
        x (ArrayLike | None): The coordinates, in any order and spacing. Only
            [`Modpoly`][spectrafit_core.baselines.Modpoly] reads them; the other methods take the
            points as evenly spaced and refuse them. ``None`` means evenly spaced.

    Returns:
        The baseline. Look at ``stop`` before you use one from a repeated fit.

    Raises:
        SpecificationError: If a value is not finite, the arrays have different lengths or more than
            one dimension, ``spec`` is not the settings of a method, a point is masked, there are too few points for the settings, or ``x`` is given to a method that
            does not read it (a ``ValueError`` subclass).
        EngineError: If ``lam`` is so large that too few digits of the smooth curve are certain, or
            the baseline overflows.
    """
    if not isinstance(spec, _METHODS):
        names = ", ".join(method.__name__ for method in _METHODS)
        msg = f"spec must be the settings of a method, for example Arpls(), got {spec!r}; the methods are {names}"
        raise SpecificationError(msg, kind="invalid_option")
    raw = _phase_load_core().baseline(
        None if x is None else _vector(x, "x"),
        _vector(y, "y"),
        spec.model_dump_json(),
    )
    found = _Wire.model_validate_json(raw)
    return BaselineResult(
        values=np.array(found.values, dtype=np.float64),
        fits=found.fits,
        stop=found.stop,
    )
