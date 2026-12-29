"""Confidence and prediction bands of a fitted curve."""

from __future__ import annotations

from importlib import import_module
from typing import Annotated, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import BaseModel, BeforeValidator, ConfigDict, PlainSerializer

from .graph import FitGraph
from .result import FitResult

type _Array = NDArray[np.float64]


def _floats(values: object) -> _Array:
    """``values`` as doubles, ``None`` as NaN."""
    return np.asarray(values, dtype=np.float64)


def _listed(values: _Array) -> list[float | None]:
    """``values`` for JSON, NaN as ``None``."""
    return [float(v) if np.isfinite(v) else None for v in values]


type _Curve = Annotated[
    _Array,
    BeforeValidator(_floats),
    PlainSerializer(_listed, when_used="json"),
]


class Bands(BaseModel):
    r"""A fitted curve with the standard errors for its bands.

    Attributes:
        level (float): The probability of the band, at each point by itself.
        quantile (Literal["normal", "t"]): The distribution of ``factor``.
        factor (float): The half-width of a band in standard errors: the two-sided quantile at
            ``level``.
        dof (int): Degrees of freedom of the whole fit, those of the t distribution. With a noise level per
            dataset, that of a dataset with few points is less certain than they say. Where these points determine
            the curve, its bands hold less often than ``level``.
        covariance_scaled (bool): Whether the covariance rests on a noise level estimated from the
            residuals. ``False`` when every dataset had ``sigma`` or the fit was one of counts
            (``objective="poisson"``): the bands then say what
            these errors imply, however good or bad the fit is.
        curve (numpy.ndarray): The curve $f(x)$ at each point.
        sigma_f (numpy.ndarray): Its standard error $\sigma_f = \sqrt{J \Sigma J^\mathsf{T}}$, with the
            derivatives $J$ of the curve over the free parameters and the covariance $\Sigma$. NaN
            where it does not exist.
        sigma_prediction (numpy.ndarray | None): The standard error of a new measurement,
            $\sqrt{\sigma_f^2 + s^2}$ with its noise level $s$; ``None`` if $s$ is not known (see ``sigma`` of
            [`bands`][spectrafit_core.bands]).

    """

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    level: float
    quantile: Literal["normal", "t"]
    factor: float
    dof: int
    covariance_scaled: bool
    curve: _Curve
    sigma_f: _Curve
    sigma_prediction: _Curve | None = None

    @property
    def confidence(self) -> tuple[_Array, _Array]:
        """The lower and the upper edge of the band that holds the true curve."""
        half = self.factor * self.sigma_f
        return self.curve - half, self.curve + half

    @property
    def prediction(self) -> tuple[_Array, _Array] | None:
        """The edges of the band that holds a new measurement, ``None`` without its noise level."""
        if self.sigma_prediction is None:
            return None
        half = self.factor * self.sigma_prediction
        return self.curve - half, self.curve + half


def _without_points(result: FitResult) -> str:
    """``result`` as JSON with every array over the points left empty."""
    slices = result.dataset_slices
    bare = {"best_fit": [], "residuals": [], "mask": None}
    update = {
        "best_fit": [],
        "residuals": [],
        "init_fit": [],
        "components": {},
        "mask": None,
        "leverage": None,
        "jacobian": None,
        "dataset_slices": slices and [piece.model_copy(update=bare) for piece in slices],
    }
    return result.model_copy(update=update).model_dump_json()


def bands(
    graph: FitGraph,
    result: FitResult,
    x: ArrayLike,
    *,
    level: float = 0.6827,
    quantile: Literal["normal", "t"] | None = None,
    sigma: ArrayLike | None = None,
    dataset: int | None = None,
) -> Bands:
    r"""The fitted curve at ``x`` with its confidence and prediction bands.

    A band is $f(x) \pm q\,\sigma(x)$. For the confidence band $\sigma$ is the standard error of the
    curve, $\sigma_f = \sqrt{J \Sigma J^\mathsf{T}}$ from the covariance of the result and the exact
    derivatives, ties and shared parameters included. The prediction band is for a new
    measurement and adds the variance of its noise. Both are to first order in the errors of the parameters
    and hold at each point by itself: the whole curve lies in a band of 95 % less often than that.

    The points may differ from the fitted ones and lie outside them, where the band only knows the
    errors of the parameters and not those of the model. With operators in the graph the curve
    depends on all points in ``x``, as in [`evaluate`][spectrafit_core.evaluate]: pass the whole ``x`` of the dataset.

    Args:
        graph (FitGraph): The graph that was fitted, with the same free parameters.
        result (FitResult): The result. One of ``fit_fast`` or of a compact batch will do for the
            confidence band, but it has no ``dataset_slices``: the noise levels per dataset are
            missing, and ``dataset`` can only be checked in part.
        x (ArrayLike): The points: a sequence of numbers, or one row of coordinates per point.
        level (float): The probability of the band, above 0 and below 1. The default is that of one
            standard error of a normal distribution; two are 0.9545.
        quantile (Literal["normal", "t"] | None): The distribution that $q$ comes from. ``None`` takes
            ``"t"`` with the ``dof`` of the result where the noise level was estimated
            (``covariance_scaled``), and ``"normal"`` otherwise. The ``dof`` are those of the whole fit, also
            where each dataset has a noise level of its own: the bands of a dataset with few points
            beside a large one are then too narrow where these points determine the curve. The page on the
            solver says by how much, and what to do.
        sigma (ArrayLike | None): The noise level of a new measurement, one number or one per point.
            ``None`` takes the one estimated from the residuals, that of ``dataset`` if each has its own. There
            is no prediction band without this argument for data with ``sigma``, as a fit
            estimates none for them, and with noise levels per dataset if ``dataset`` is not given
            or the result has no ``dataset_slices``. With ``"irls"`` the estimate includes the outliers.
        dataset (int | None): The dataset whose curve is meant, counted from 0. Needed when a node belongs to one
            dataset only (``dataset_index``) and the fit had several. A fit of one dataset has only 0. A result
            without ``dataset_slices`` does not tell the number of datasets: it is then
            refused above 0, unless a node of this dataset or a later one has a free parameter.

    Returns:
        Bands: The curve and its standard errors, with the edges as ``confidence`` and ``prediction``.

    Raises:
        SpecError: With ``kind="no_covariance"`` when the result has no covariance, or a free
            parameter has no variance in it or is on its bound, or when the noise level behind it is
            unknown: without ``sigma`` and with no more points than free parameters, or in a stored
            result with the ``noise_model`` ``"partial_sigma"``; ``"invalid_option"`` for a wrong
            ``level`` or ``sigma``, a result of another graph or one stored without ``noise_model``, and a missing
            ``dataset``; ``"dataset_index_out_of_range"`` for a ``dataset`` that the
            result does not show; ``"shape_mismatch"`` and
            ``"dimensionality_mismatch"``.

    Examples:
        >>> import numpy as np
        >>> from spectrafit_core import FitGraph, MeasurementData, bands, fit, linear
        >>> graph = FitGraph(nodes=[linear("line", slope=1.0, intercept=0.0)])
        >>> data = MeasurementData(x=[0.0, 1.0, 2.0, 3.0], y=[0.1, 0.9, 2.2, 2.9])
        >>> band = bands(graph, fit(graph, data), [0.0, 1.5, 3.0], level=0.95)
        >>> band.quantile, band.dof
        ('t', 2)
        >>> low, high = band.confidence
        >>> bool(np.all(low < high))
        True

    """
    points = np.asarray(x, dtype=np.float64)
    if points.ndim not in {1, 2}:
        msg = f"x must have one or two dimensions, not {points.ndim}"
        raise ValueError(msg)
    core = import_module("spectrafit_core._core")
    answer = core.bands(
        FitGraph.model_validate(graph).model_dump_json(),
        _without_points(result),
        points.ravel(),
        points.shape[1] if points.ndim == 2 else 1,
        level,
        sigma=None if sigma is None else np.asarray(sigma, dtype=np.float64).ravel(),
        quantile=quantile,
        dataset=dataset,
    )
    return Bands.model_validate_json(answer)
