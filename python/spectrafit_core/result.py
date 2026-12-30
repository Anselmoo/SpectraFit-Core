"""Fit-result contracts: fitted parameters, diagnostics, and per-slice data."""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Final, Literal

import pydantic
from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    field_validator,
    model_validator,
)

from .parameters import ParameterResult
from .relations import RelationResult
from .wire import RESULT_SCHEMA_VERSION, SUPPORTED_SCHEMA_VERSIONS, check_schema_version

_SKIP_FRAMES: Final = (str(Path(__file__).parent), str(Path(pydantic.__file__).parent))
"""Files that are not the caller a warning points at."""

_OLD_MEANING: Final = (
    "this fit result was stored in the older format (schema_version '0.1' or none, and no "
    "noise_model), and is read with the meaning it had there: chi2 is the unweighted residual sum "
    "of squares even if errors were given, and reduced_chi2 follows from it; aic and bic of the "
    "solver 'varpro', and of 'auto' where it chose varpro, are on another scale than those of the "
    "other solvers. The file does not record whether errors were given, so its values are left as "
    "they are. Fit the data again to get them with the present meaning."
)


def _nulls_to_nan(values: object, handler: ValidatorFunctionWrapHandler) -> list[float]:
    """Read a JSON ``null`` in a per-point array as NaN (the engine writes NaN as ``null``).

    The plain ``list[float]`` validation runs first, so an array without
    ``null`` costs nothing extra.
    """
    try:
        return handler(values)
    except ValidationError:
        if isinstance(values, list) and None in values:
            return handler([math.nan if v is None else v for v in values])
        raise


PointValues = Annotated[list[float], WrapValidator(_nulls_to_nan)]
"""One value per data point; ``null`` reads as NaN.

Where a value may be non-finite is checked by [`FitResult`][spectrafit_core.FitResult]:
only at a masked point, unless the fit failed on a non-finite model (``chi2``
is NaN), when any point may be. The history of gradient norms is read by the same
rule and may hold NaN anywhere.
"""


def _null_to_nan(value: object) -> object:
    """Read a JSON ``null`` statistic as NaN (the engine writes NaN as ``null``).

    Returns:
        ``math.nan`` for ``None``, otherwise ``value`` unchanged for the float
        validation that follows.
    """
    return math.nan if value is None else value


Statistic = Annotated[float, BeforeValidator(_null_to_nan)]
"""A fit statistic (``chi2``, ``rss``, ``reduced_chi2``, ``r_squared``, ``aic``, ``bic``).

NaN (``null`` in JSON) when it is not finite: the model is NaN or infinite at a point
the fit used, e.g. a start at which it is not defined
(``termination="numerical_error"``). Such a result has ``success=False``.
"""


_STATISTICS: Final = ("chi2", "reduced_chi2", "aic", "bic", "r_squared", "rss")
"""The statistics ``diagnostics_unavailable`` can name, in its order."""


def _first_unmasked_nonfinite(values: list[float], mask: Sequence[bool] | None) -> int | None:
    """Index of the first non-finite value at a point not in ``mask``, or ``None``.

    ``mask``, when given, has one entry per value.
    """
    if math.isfinite(sum(values)):
        return None
    for i, v in enumerate(values):
        if not math.isfinite(v) and (mask is None or not mask[i]):
            return i
    return None


def _check_points(
    name: str,
    values: list[float],
    mask: Sequence[bool] | None,
    *,
    nonfinite_anywhere: bool = False,
) -> None:
    """Refuse a per-point array whose length or non-finite values do not fit ``mask``.

    With ``nonfinite_anywhere`` (a fit that failed on a non-finite model) only
    the length is checked.
    """
    if not values:
        return
    if mask is not None and len(values) != len(mask):
        msg = f"{name} has {len(values)} values but mask has {len(mask)}"
        raise ValueError(msg)
    if nonfinite_anywhere:
        return
    index = _first_unmasked_nonfinite(values, mask)
    if index is not None:
        msg = (
            f"{name}[{index}] is not finite (null in JSON) at a point the fit used; "
            "non-finite per-point values are accepted at masked points only"
        )
        raise ValueError(msg)


def _check_count(
    name: str,
    values: list[float],
    n_masked: int,
    *,
    nonfinite_anywhere: bool = False,
) -> None:
    """Refuse more non-finite values in ``values`` than there are masked points.

    With ``nonfinite_anywhere`` (a fit that failed on a non-finite model)
    nothing is refused.
    """
    if nonfinite_anywhere or math.isfinite(sum(values)):
        return
    if n_masked == 0:
        _check_points(name, values, None)
        return
    count = sum(not math.isfinite(v) for v in values)
    if count > n_masked:
        msg = (
            f"{name} has {count} non-finite values (null in JSON) but only "
            f"{n_masked} masked points; non-finite per-point values are accepted "
            "at masked points only"
        )
        raise ValueError(msg)


class _MaskContext(BaseModel):
    """Validation context: the flat request mask (``True`` = left out)."""

    mask: list[bool]

    model_config = ConfigDict(extra="forbid")


def _mask_mismatch(external: Sequence[bool], echoed: Sequence[bool]) -> str | None:
    """Describe how ``external`` differs from ``echoed``, or ``None`` when equal."""
    if list(external) == list(echoed):
        return None
    if len(external) != len(echoed):
        return f"the mask passed has {len(external)} entries, the result's mask {len(echoed)}"
    i = next(k for k, (a, b) in enumerate(zip(external, echoed, strict=True)) if a != b)
    return f"they differ first at index {i} (passed {external[i]}, result {echoed[i]})"


def result_from_json(raw: str | bytes, mask: Sequence[bool] | None = None) -> FitResult:
    """Validate an engine result string, optionally against the request mask.

    A result of a masked request carries its mask (``FitResult.mask``), so
    ``mask`` is optional: the echoed mask alone makes the check exact.

    Args:
        raw (str | bytes): A result as returned by the engine.
        mask (Sequence[bool] | None): The flat mask of the request over all
            datasets in order (``True`` = left out), or ``None``. When the
            result also carries a mask, the two must be equal.

    Returns:
        The validated result. With a mask (echoed or passed), a non-finite
        per-point value (``null`` in JSON) is accepted exactly at the masked
        points; with neither, at most ``n_points - n_points_used`` per array
        (a result written before the mask was echoed).

    Raises:
        pydantic.ValidationError: If a non-finite value sits at a point the
            fit used, or the passed mask differs from the echoed one.

    """
    context = None if mask is None else _MaskContext(mask=[bool(m) for m in mask])
    return FitResult.model_validate_json(raw, context=context)


class DatasetSlice(BaseModel):
    r"""Per-dataset diagnostics for multi-dataset global fits.

    Attributes:
        label (str | None): Optional human-readable label for this slice (may
            be ``None``).
        n_points (int): Number of data points in this slice.
        best_fit (list[float]): Model values at the fitted parameters, length
            ``n_points``. At a masked point the model evaluated there, which
            may be NaN (``null`` in JSON) where the model is not defined.
        residuals (list[float]): Signed residuals ``(y_observed - y_fit)``,
            length ``n_points``; NaN where ``best_fit`` is.
        chi2 (float): $\chi^2$ of this slice only, by the rule of
            [`FitResult.chi2`][spectrafit_core.FitResult], so the slices add up
            to it (over the
            used points when the dataset carries a mask). NaN (``null`` in
            JSON) when the model is not finite at a used point of the slice,
            which only a failed fit reports. With
            ``noise_model="partial_sigma_scaled"`` only the slices that carry
            ``sigma`` add up to it; for the others it is ``rss`` over the squared
            ``noise_scale``, which equals ``redundancy`` by construction (with
            ``"irls"`` outliers make it larger) and says nothing about the fit.
        noise_scale (float | None): The noise level of this dataset, estimated
            from its residuals as $\sqrt{\mathrm{rss}/\mathrm{redundancy}}$, in the
            units of ``y``: the $\sigma$ the fit gave each of its points. With ``"irls"``
            the robust $\mathrm{median}|r| / 0.6745 \cdot \sqrt{n/\mathrm{redundancy}}$
            for its $n$ used points.
            ``None`` when the dataset carries ``sigma``, or when the fit estimates
            no scale per dataset (see ``FitResult.noise_model``).
        redundancy (float | None): Spare points of this dataset: its used
            points less the share of the free parameters it determines (the
            leverages of its points in the weighted fit, for ``"irls"`` without the robust
            weights). Over all datasets they
            add up to the used points less the parameters the data determine. A
            parameter on a bound counts like a free one, as in ``dof``.
            Set for every dataset of a fit that estimates scales.
        rss (float | None): $\sum_i (y_i - \hat{y}_i)^2$ over the used points of
            this dataset. Set like ``redundancy``.
        n_points_used (int | None): Points of this slice the fit used
            (``n_points`` minus the masked points; equal to ``n_points``
            without a mask). Set on every slice the engine returns; ``None``
            only in a result stored before it was always set.
        mask (list[bool] | None): The request mask of this dataset, length
            ``n_points`` (``True`` = left out; all ``False`` for a dataset
            without a mask). Set on every slice of a request that masks at
            least one point; ``None`` otherwise.

    """

    label: str | None = None
    n_points: int
    n_points_used: int | None = None
    mask: list[bool] | None = None
    best_fit: PointValues
    residuals: PointValues
    chi2: Statistic
    noise_scale: float | None = None
    redundancy: float | None = None
    rss: float | None = None

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _validate_masked_points(self) -> DatasetSlice:
        """Non-finite values: at the masked points only.

        With ``mask`` the masked indices are checked exactly; without it, at
        most one non-finite value per masked point (none without counts). A
        slice whose ``chi2`` is NaN met a non-finite model at a point the fit
        used (a failed fit), so its values may be non-finite anywhere.
        """
        anywhere = not math.isfinite(self.chi2)
        if self.mask is not None:
            n_masked = sum(self.mask)
            if len(self.mask) != self.n_points or self.n_points_used != self.n_points - n_masked:
                msg = (
                    f"mask ({len(self.mask)} points, {n_masked} masked) does not match "
                    f"n_points={self.n_points}, n_points_used={self.n_points_used}"
                )
                raise ValueError(msg)
            _check_points("best_fit", self.best_fit, self.mask, nonfinite_anywhere=anywhere)
            _check_points("residuals", self.residuals, self.mask, nonfinite_anywhere=anywhere)
            return self
        n_masked = 0 if self.n_points_used is None else self.n_points - self.n_points_used
        _check_count("best_fit", self.best_fit, n_masked, nonfinite_anywhere=anywhere)
        _check_count("residuals", self.residuals, n_masked, nonfinite_anywhere=anywhere)
        return self


StderrReason = Literal[
    "fit_failed",
    "no_covariance",
    "tied_dependency",
    "at_bound",
    "near_fold",
    "no_free_dependency",
    "non_finite_variance",
]
"""Why a derived quantity has no standard error (the wire strings of the engine)."""

FoldPoint = Literal["sigma_zero", "fraction_zero", "fraction_one", "gamma_zero"]
"""A fold point of a peak kernel.

``sigma`` at 0, the pseudo-Voigt ``fraction`` at 0 or 1, the true-Voigt
``gamma`` at 0 (the wire strings of the engine).
"""


class DerivedQuantity(BaseModel):
    r"""A quantity derived from the fitted parameters.

    Computed once after the fit for every ``gaussian``, ``lorentzian``,
    ``pseudo_voigt`` and ``true_voigt`` node: ``height`` (the peak value),
    ``area`` (the integral over the real line) and ``fwhm`` (the exact full
    width at half maximum of the kernel as implemented; for ``pseudo_voigt``
    the Gaussian and Lorentzian parts share one width ``sigma`` and the fraction
    is clamped to $[0, 1]$, for ``true_voigt`` the width is the root of the
    Faddeeva half maximum). The quantities a graph asks for in
    [`FitGraph.derived`][spectrafit_core.FitGraph] are calculated the same way from
    their expressions. Their derivatives go through ties, so ``"tied_dependency"``
    does not occur for them; an expression has no fold, so neither does
    ``"near_fold"``.

    Attributes:
        value (float): Value at the fitted parameters (always finite).
        stderr (float | None): Delta-method standard error
            $\sqrt{\nabla q^\mathsf{T} C \nabla q}$ over the free parameters,
            with ``C`` the returned ``covariance`` including its cross terms.
            ``None`` exactly when ``stderr_reason`` is set.
        stderr_reason (StderrReason | None): Why ``stderr`` is ``None``; the
            first that applies is reported. ``"fit_failed"``: the fit
            reported ``success=False`` (every value is kept). Exempt is a
            fit (not ``"irls"``) that spent its evaluation budget at a
            stationary end point which the off-domain, degenerate-fit,
            finiteness and resolution checks accept: ``stderr`` is kept there
            although ``success`` is ``False``, so check ``success`` as well.
            A result of the restart for an under-resolved peak is not exempt,
            and the reasons below still apply.
            ``"no_covariance"``: the result has no covariance.
            ``"tied_dependency"``: a parameter the quantity depends on is tied
            by an expression. ``"at_bound"``: a free parameter it depends on
            ends on a bound (``ParameterResult.at_bound``). ``"near_fold"``: a free parameter $p$ the
            quantity depends on lies at or beyond a fold point of the kernel,
            or within $k$ of its own standard errors of one,
            $|p - p_\text{fold}| < k\sqrt{C_{pp}}$ (``sigma`` at 0, a
            pseudo-Voigt fraction at 0 or 1, a true-Voigt ``gamma`` at 0),
            where the delta method does not hold; $k = 2.5$ is a declared test
            level, recorded in
            [`FitResult.derived_fold_margin_se`][spectrafit_core.FitResult].
            ``"no_free_dependency"``: no parameter it depends on is free.
            ``"non_finite_variance"``: a needed covariance entry is not finite
            or a variance is negative. ``None`` when ``stderr`` is reported.
        fold (FoldPoint | None): The fold point nearest to the fit among the
            free parameters the quantity depends on that have one
            (``"sigma_zero"``, ``"fraction_zero"``, ``"fraction_one"``,
            ``"gamma_zero"``), reported whether ``stderr`` is kept or
            withheld. ``None`` when the quantity has no free fold parameter
            (``height``), the result has no covariance, or a free fold
            parameter's variance is not a finite positive number; set exactly
            when ``fold_distance_se`` is set.
        fold_distance_se (float | None): Distance of that parameter to its
            fold point in its own standard errors, $d/\sqrt{C_{pp}}$ with $d$
            = $|\sigma|$, $|\gamma|$, or the fraction's distance $\eta$ or
            $1 - \eta$ to the nearer end of $[0, 1]$ (negative only for a
            fraction outside $[0, 1]$), the smallest over the free fold
            parameters; always finite. A report: withholding is
            decided on the distance itself, so a value within one rounding
            step of $k$ can fall on either side.

    """

    value: float
    stderr: float | None = None
    stderr_reason: StderrReason | None = None
    fold: FoldPoint | None = None
    fold_distance_se: float | None = None

    model_config = ConfigDict(extra="forbid")


Termination = Literal[
    "converged_gtol",
    "converged_ftol",
    "converged_xtol",
    "residuals_zero",
    "converged_at_floor",
    "budget_exhausted",
    "not_converged",
    "numerical_error",
    "no_improvement",
    "cancelled",
]
"""Closed set of typed solver stop reasons carried by ``FitResult.termination``.

``"converged_gtol"``, ``"converged_ftol"``, ``"converged_xtol"``,
``"residuals_zero"`` and ``"converged_at_floor"`` are the convergence stops.
``"converged_at_floor"`` means that no step the cost can resolve was left: the
Levenberg-Marquardt driver found no lower cost, and the cost could fall by at
most $16$ units of its rounding from there, as judged by the Jacobian of the fit;
with ``jacobian="finite_difference"`` the true figure can be larger. With some parameter on a finite
bound it can also end after one rejected trial of that size, if the
projected-gradient cosine is within $10$ times ``gtol`` (capped at $10^{-2}$
unless ``gtol`` itself is larger). It is
kept apart from ``"converged_ftol"`` so a caller can tell the two stops apart.
``"cancelled"`` is a run that a Rust caller ended between two steps; no function of this package does so.
"""


NoiseModel = Literal[
    "known_sigma",
    "scale_from_residuals",
    "partial_sigma",
    "partial_sigma_scaled",
    "scale_per_dataset",
    "poisson",
    "banded",
]
r"""What ``chi2``, ``reduced_chi2``, ``aic`` and ``bic`` assume about the noise.

A closed set, decided by the ``sigma`` and the ``noise`` of the request and by
[`FitOptions.noise_scale`][spectrafit_core.FitOptions] and ``FitOptions.objective``, never by the solver:

- ``"known_sigma"``: every dataset carries ``sigma``. $\chi^2$ is the weighted sum
  $\sum_i ((y_i - \hat{y}_i)/\sigma_i)^2$ and the deviance in ``aic`` and ``bic``.
- ``"scale_from_residuals"``: no dataset carries ``sigma``. $\chi^2$ is the residual
  sum of squares, and the noise level is estimated from it, one for all datasets.
- ``"partial_sigma_scaled"``: some datasets carry ``sigma``, and each of the others has a
  noise level of its own, estimated from its residuals (``DatasetSlice.noise_scale``).
  $\chi^2$ and the reduced $\chi^2$ describe the datasets that carry ``sigma`` only. The
  deviance adds $n_u \ln(\mathrm{rss}_u/n_u)$ for each of the others.
- ``"scale_per_dataset"``: no dataset carries ``sigma`` and the options ask for a noise
  level per dataset. $\chi^2$ is the residual sum of squares, and the deviance the sum of
  $n_u \ln(\mathrm{rss}_u/n_u)$ over the datasets.
- ``"poisson"``: the fit had ``objective="poisson"``. The variance of a point is the curve $m_i$ itself.
  $\chi^2$ is the deviance $2 \sum_i (m_i - y_i + y_i \ln(y_i/m_i))$, also in ``aic`` and ``bic``. The
  covariance is the inverse Fisher information $(\sum_i \nabla m_i \nabla m_i^\mathsf{T}/m_i)^{-1}$ at the
  solution, on an absolute scale, and ``success`` and ``stationarity`` judge the deviance.
- ``"banded"``: at least one dataset carries the covariance matrix $\Sigma$ of correlated noise
  (``MeasurementData.noise``) with a bandwidth of 1 or more, and each of the others ``sigma``. $\chi^2$ is
  $r^\mathsf{T} \Sigma^{-1} r$ for the residuals $r$, also in ``aic`` and ``bic``, and the covariance of the
  parameters $(J^\mathsf{T} \Sigma^{-1} J)^{-1}$. With a bandwidth of 0 the points are independent, and the
  result is that of ``"known_sigma"``.
- ``"partial_sigma"``: only in results that a pre-release version stored. For ``"irls"`` with
  ``sigma`` on some datasets it estimated no scale for the others and took 1 in the units of
  ``y``; the statistics are those of ``"scale_from_residuals"``. Such a fit is
  ``"partial_sigma_scaled"`` now.
"""


_FEW_COUNTS: Final = 5.0
"""Below this many counts in a bin the deviance is no longer distributed like a sum of squares."""

_FEW_NAMES: Final = 3
"""How many parameters without a standard error the narrative of a fit names."""


def _rss_of_stored(data: dict[str, object]) -> float:
    """The ``rss`` of a stored result that does not carry one.

    Args:
        data (dict[str, object]): The fields validated before ``rss``.

    Returns:
        ``chi2``, which is the residual sum of squares unless the result says
        its ``chi2`` is something else (``noise_model`` ``"known_sigma"``,
        ``"partial_sigma_scaled"``, ``"poisson"`` or ``"banded"``); NaN in that case.
    """
    chi2 = data.get("chi2")
    weighted = data.get("noise_model") in (
        "known_sigma",
        "partial_sigma_scaled",
        "poisson",
        "banded",
    )
    if weighted or not isinstance(chi2, float):
        return math.nan
    return chi2


class Stationarity(BaseModel):
    r"""The engine's stationarity test of the fit end point, as evaluated.

    The measure is the Gauss-Newton predicted decrease of the weighted RSS
    relative to the RSS, over the parameters not held at an active bound. It
    is the engine's own verdict, reported next to ``success``; a caller's own
    stationarity check stays the caller's.

    Attributes:
        gn_decrease_rel (float | None): Gauss-Newton predicted decrease relative
            to the RSS; ``None`` when it could not be computed (a non-finite
            residual or Jacobian, a shape mismatch or a failed SVD) and when a
            free parameter lies outside its ``[min, max]`` box, which is not
            stationary.
        tolerance (float): The threshold the measure is compared with
            ($10^{-6}$).
        zero_residual (bool): Whether the weighted RSS is at round-off level
            relative to $\sum (y/\sigma)^2$; that counts as stationary
            whatever the measure. Always ``False`` when a free parameter lies
            outside its box: such a point is never stationary.
        stationary (bool): ``gn_decrease_rel <= tolerance`` or
            ``zero_residual``.

    """

    gn_decrease_rel: float | None = None
    tolerance: float
    zero_residual: bool
    stationary: bool

    model_config = ConfigDict(extra="forbid")


class ResultWarning(BaseModel):
    """A typed warning about a fit result.

    Attributes:
        kind (Literal["dof_clamped", "parameter_at_bound",
            "parameter_unidentified", "covariance_ill_conditioned",
            "parameter_poorly_determined", "noise_scale_uncertain",
            "relation_active", "noise_ill_conditioned",
            "dataset_without_model"]): What
            the warning is about. ``"dof_clamped"``: the fit used no more
            points than it has free parameters, so ``dof`` was clamped to 1
            and the reduced statistics are not meaningful.
            ``"parameter_at_bound"``: at least one free parameter ends on a
            bound (``ParameterResult.at_bound``); the bound is binding, those
            parameters have no standard error, and the other uncertainties
            are conditional on them. ``"parameter_unidentified"``: the data
            do not determine at least one free parameter that is not on a
            bound, at working precision (a collapsed peak, a peak whose tail
            barely reaches the data, a shape parameter where the model is
            clipped, two collinear components): its Jacobian column is
            zero, it has a share above rounding level (2**-42 for an
            analytic Jacobian, 2**-26 for a finite-difference one) in a null direction
            of the column-equilibrated Jacobian (singular value at most
            2**10 * p * eps times the largest; for a finite-difference
            Jacobian, squared singular value at most p * eps times the
            largest squared), or its standard error exceeds 2**26 times the largest
            of the magnitudes of its value, its start and its ``scale`` (1
            when unset). In the first two cases it has no standard error and
            a null row and column in the covariance; every other parameter
            keeps its standard error, from the covariance on the
            identifiable subspace. The message names exactly the parameters
            of the three cases.
            ``"covariance_ill_conditioned"``: the covariance cannot be
            computed for a numerical reason: the Jacobian at the solution is
            not finite, the solver stopped with ``numerical_error`` (the
            message then names every free parameter off its bounds), or a
            standard error is missing otherwise (without sigma, a chi2 that is
            not finite; for ``"irls"`` without sigma, an exact fit, whose
            robust (MAD) scale is at most 1e-12 times the spread of y
            (max y - min y) or at most 1e-6 times the root mean square of
            the residuals (the exact-fit property, Rousseeuw and Leroy
            1987), with a message that says so; Huber fits of low-count data
            at about 0.2 background counts per channel can miss it, 110 of
            1 800 in a test design, see the parameter model); the message names the parameters whose
            standard errors are missing or not reliable. A result carries at most one
            of these two kinds.
            ``"parameter_poorly_determined"``: the standard error of at least
            one free parameter that is not on a bound is larger than the
            parameter's own size. The size of a position is the width of its
            feature, that of a width or shape the length the kernel states for it.
            A height, an offset, a slope or another coefficient the curve is
            linear in is measured against the range of the data, never
            against its value, so a background of 0 that is known precisely is not
            named. Its standard error stays reported, unless the fit did not end at
            a stationary point (``FitResult.covariance``), and ``success`` does not depend on
            it. A parameter another warning names is not named again. See the
            parameter model page for the sizes and their limits.
            ``"noise_scale_uncertain"``: the standard errors rest on a noise level
            that is not well known, in a fit that estimates one per dataset.
            Either a dataset without ``sigma`` has fewer than 10 spare points
            (``DatasetSlice.redundancy``), and its scale can come out too small;
            or the ``sigma`` you gave are far too small for the misfit, with a
            ``reduced_chi2`` above 4 (for ``"irls"`` the square of the robust scale of the
            residuals over ``sigma``, since outliers raise ``reduced_chi2``), and the datasets
            that carry them outweigh the others. Each of the two has its own warning, whose
            message names the datasets by their index. The parameters are the free ones off their
            bounds that act on those datasets, directly or through a tie. The
            standard errors stay reported, and ``success`` does not depend on it.
            ``"relation_active"``: at least one relation of the graph ends on its limit
            (``RelationResult.active``). The standard errors are conditional on it.
            ``"noise_ill_conditioned"``: the correlation matrix of the noise (``MeasurementData.noise``) has a
            condition number above $10^8$ (``FitResult.kappa_lower_bound``). Some combinations of neighbouring
            points then count as almost free of noise, and a small error of the covariance, or of the model
            there, changes the fit and its standard errors a lot. Above $10^{12}$ the fit is refused.
            ``"dataset_without_model"``: every node of the graph states another ``dataset_index``, so the curve of
            at least one dataset is 0. Its points tell nothing about any parameter and still count in ``chi2``,
            ``r_squared`` and the other statistics. The message names the datasets by their index.
        message (str): Human-readable detail (counts involved); not a stable
            key.
        parameters (tuple[str, ...]): The parameters the warning names, as keys of
            ``FitResult.parameters`` (``"a.center"``), in the order of the
            message. Empty for a warning about the whole fit
            (such as ``"dof_clamped"``), and for a result stored without this field.

    """

    kind: Literal[
        "dof_clamped",
        "parameter_at_bound",
        "parameter_unidentified",
        "covariance_ill_conditioned",
        "parameter_poorly_determined",
        "noise_scale_uncertain",
        "relation_active",
        "noise_ill_conditioned",
        "dataset_without_model",
    ]
    message: str
    parameters: tuple[str, ...] = ()

    model_config = ConfigDict(extra="forbid")


class RngRecord(BaseModel):
    """The random-number stream of a stochastic fit, enough to reproduce it.

    Attributes:
        algorithm (Literal["lcg64_mmix_v1"]): Generator algorithm: the 64-bit
            linear congruential generator with Knuth's MMIX constants.
        seed (int): Seed the generator started from.
        draws (int): Number of values drawn during the fit.
        seed_drawn (bool): ``True`` when the options carried no seed and
            ``seed`` was drawn from operating-system entropy; ``False`` when
            the options gave it. Either way, ``FitOptions(seed=seed)`` replays
            the fit bit for bit.

    """

    algorithm: Literal["lcg64_mmix_v1"]
    seed: int
    draws: int
    seed_drawn: bool

    model_config = ConfigDict(extra="forbid")


class IterationRecord(BaseModel):
    r"""One accepted step of a Levenberg-Marquardt solve.

    The step goes from the point of the entry with the same index in ``FitResult.cost_history`` to the
    next. The gradient and the step are in the variables of the solver, which are the free parameters
    divided by their ``scale``. A value beyond the range of a float is NaN (``null`` in JSON).

    Attributes:
        cost (float): The cost $\frac{1}{2}\|r\|^2$ at the point the step starts from.
        gradient_norm (float): $\|J^\mathsf{T}r\|_\infty$ there.
        step_norm (float): The Euclidean norm of the step as it was taken, after bounds.
        lambda_ (float): The damping $\lambda$ the step was solved with; ``lambda`` in JSON.
        rho (float): The gain ratio, the decrease of the cost over the one the linear model predicts.
        rejected_trials (int): How often $\lambda$ was raised before, each time for a trial that failed.

    """

    cost: Statistic
    gradient_norm: Statistic
    step_norm: Statistic
    lambda_: Statistic = Field(alias="lambda", serialization_alias="lambda")
    rho: Statistic
    rejected_trials: int = Field(ge=0)

    model_config = ConfigDict(extra="forbid", populate_by_name=True, serialize_by_alias=True)


class SearchMinimum(BaseModel):
    r"""One of the minima that a fit with ``solver="global"`` found.

    Its values are a start for a further fit, which gives everything else about it: in the order of
    ``FitResult.covariance_param_order`` they are a row of ``starts`` of
    ``spectrafit_core.multistart.fit_multistart``.

    Attributes:
        parameters (dict[str, float]): The value of every free parameter, by its key in
            ``FitResult.parameters``.
        chi2 (float): $\chi^2$ there, as ``FitResult.chi2``.

    """

    parameters: dict[str, float]
    chi2: Statistic

    model_config = ConfigDict(extra="forbid")


class OperatorRun(BaseModel):
    """How an operator of the graph was evaluated on one dataset.

    Attributes:
        operator (str): The id of the operator.
        dataset (int): The index of the dataset.
        path (str): ``"direct"`` for a sum over the kernel, ``"fft"`` for the same
            sum by Fourier transform (more than 64 points), ``"cumulative"`` for
            the running integral of a Shirley background, and ``"pointwise"`` when the steps
            of the data are equal within the limit but a point lies more than
            1/256 of a step beside the even grid through the first and the last one,
            so that every point has a sum of its own. For a ``"tougaard"`` it follows from the
            size of the dataset; where a mask leaves only points that need at most
            64 points of the data, these are summed directly also under ``"fft"``.
        kernel_points (int): The number of points of the kernel; that of the
            dataset for a background.
        step (float): The step of the data.
        window (float | None): How far the kernel of a ``"broaden"`` reaches to
            each side, in units of ``x``.

    """

    operator: str
    dataset: int
    path: Literal["direct", "fft", "cumulative", "pointwise"]
    kernel_points: int
    step: float
    window: float | None = None

    model_config = ConfigDict(extra="forbid")


class OdeSolve(BaseModel):
    """The solver behind the curve of a ``kinetic_ode`` node and its tolerances.

    Attributes:
        node (str): The id of the node.
        solver (str): The solver of the equations, ``"diffsol-bdf"``: backward differentiation formulas of
            variable order and step.
        rtol (float): The relative tolerance of a step.
        atol (float): The absolute tolerance of a step, in the unit of a population.

    """

    node: str
    solver: str
    rtol: float
    atol: float

    model_config = ConfigDict(extra="forbid")


class Regularisation(BaseModel):
    r"""The penalty that a fit minimised besides $\chi^2$.

    Attributes:
        ridge (float): The weight $\lambda$ of $\lambda \sum_j c_j^2$, as given in
            ``FitOptions.ridge``.

    Examples:
        >>> Regularisation(ridge=0.1).model_dump()
        {'ridge': 0.1}
    """

    ridge: float

    model_config = ConfigDict(extra="forbid")


class FitResult(BaseModel):
    r"""Result of a single [`fit`][spectrafit_core.fit] call.

    Attributes:
        schema_version (str): Schema version of the result, ``"0.2"`` on
            every result the engine returns. A stored ``"0.1"`` result keeps
            that version. Without ``noise_model`` it has an older meaning
            (``chi2`` is the residual sum of squares even if ``sigma`` was
            given) and reading it raises a ``UserWarning``; so does a result
            that has ``chi2`` but neither ``schema_version`` nor
            ``noise_model``, which is read as ``"0.1"``. Any other version is
            refused.
        parameters (dict[str, ParameterResult]): Fitted parameter values and
            uncertainties, keyed by ``"node_id.param_name"`` (dotted
            notation); a shared parameter of the graph is there once, under its name in
            ``FitGraph.parameters``.
        shared_parameters (dict[str, list[str]]): The places of each shared
            parameter, as ``"node_id.param_name"`` in the order of the nodes:
            ``{"width": ["a.sigma", "b.sigma"]}``. Empty, and left out of the
            JSON, for a graph that shares none.
        operators (list[OperatorRun]): How each operator of the graph was
            evaluated on each dataset. Empty, and left out of the JSON, for a
            graph without operators.
        ode_solves (list[OdeSolve]): The solver and the tolerances of each ``kinetic_ode`` node.
            Empty, and left out of the JSON, for a graph without one.
        relations (list[RelationResult]): The gap or ratio of each relation of the graph, its standard error and
            whether the fit ended on its limit. Empty, and left out of the JSON, for a graph without one.
        regularisation (Regularisation | None): The penalty the fit minimised besides
            $\chi^2$, with ``FitOptions.ridge``. The estimates are then biased towards zero, so there are no
            standard errors and no covariance. ``chi2`` and the statistics from it leave the penalty out, and
            ``dof`` counts every free parameter in full. ``None``, and left out of the JSON,
            for a fit without one.
        covariance (list[list[float | None]] | None): Parameter covariance
            matrix (row/column order matches ``parameters``), computed from a
            thin SVD of the column-equilibrated Jacobian, its rows divided by
            sigma when sigma is given. For ``"irls"`` without sigma it is
            Huber's robust covariance, in data units (with a noise level per
            dataset the form for several sources of noise), and ``None`` when the
            fit is exact (its robust scale vanishes against the spread of y
            or against the root mean square of the residuals);
            with sigma the sigma are taken as the
            noise. For a
            rank-deficient Jacobian it is the covariance on the identifiable
            subspace (the pseudo-inverse without the null directions): the
            row and column of a parameter in the null space, and any entry
            beyond the range of a float, are ``None``. ``None`` as a whole
            when no free parameter has a finite variance. Because ``None`` entries are routine,
            convert with ``np.asarray(result.covariance, dtype=float)``,
            which turns them into ``nan``; without ``dtype=float`` numpy
            builds an object array. When free parameters end on a
            bound (``ParameterResult.at_bound``) it is the covariance
            conditional on them: computed over the other free parameters,
            with zero rows and columns for the parameters on a bound.
            ``None``, like every standard error, when
            ``stationarity.stationary`` is ``False``: both describe a minimum,
            and the fit did not end at one. That includes a fit that
            ``max_iterations`` stopped on the way; fit again from its values to get
            them. A free parameter without another reason then has the
            ``stderr_reason`` ``"not_stationary"``.
        chi2 (float): Total $\chi^2$ over the points the fit used. With
            ``sigma`` on every dataset (``noise_model="known_sigma"``) the
            weighted sum $\sum_i ((y_i - \hat{y}_i)/\sigma_i)^2$; without, the
            residual sum of squares, the same number as ``rss``. With ``sigma``
            on some datasets (``noise_model="partial_sigma_scaled"``) the weighted
            sum over those that carry it, over fewer points than in a fit where
            every dataset has ``sigma``: the two do not compare. For counts
            (``noise_model="poisson"``) their deviance. For correlated noise
            (``noise_model="banded"``) $r^\mathsf{T} \Sigma^{-1} r$ with the covariance matrix you gave. For
            ``"irls"`` $\sigma_i$ is the ``sigma`` you gave, never the robust
            weights. NaN (``null``
            in JSON) when it is not finite: the model is NaN or infinite at a point
            the fit used, e.g. a start at which it is not defined
            (``termination="numerical_error"``); ``reduced_chi2``, ``rss``,
            ``r_squared``, ``aic`` and ``bic`` are then NaN too, ``success``
            is False and the per-point arrays may hold NaN at any point.
        noise_model (NoiseModel | None): What ``chi2``, ``reduced_chi2``,
            ``aic`` and ``bic`` assume about the noise: ``"known_sigma"``,
            ``"scale_from_residuals"``, ``"partial_sigma_scaled"`` (``sigma`` on
            some datasets, an estimated noise level for each of the others),
            ``"scale_per_dataset"`` (an estimated one for each dataset, on
            request), ``"poisson"`` (counts, with ``objective="poisson"``), ``"banded"`` (the covariance matrix of
            correlated noise) or ``"partial_sigma"`` (stored by a pre-release version). Set on every result the
            engine returns; ``None``
            only in a result stored before the field existed, whose
            statistics are unweighted.
        bandwidth (int | None): The bandwidth of the covariance matrix of the noise, the largest one of all
            datasets. ``None``, and left out of the JSON, unless ``noise_model="banded"``.
        kappa_lower_bound (float | None): A lower bound of the condition number of the correlation matrix of the
            noise over the points the fit used, the largest one of all datasets, and usually close to the number
            itself. At least 1. ``None`` as for ``bandwidth``.
        rss (float): Residual sum of squares $\sum_i (y_i - \hat{y}_i)^2$ over
            the points the fit used, in the units of ``y`` squared, with and
            without ``sigma``. For a result stored without it, ``chi2``, which
            was this number then.
        reduced_chi2 (float): ``chi2 / dof``. With
            ``noise_model="known_sigma"`` a value near 1 says that the
            residuals are as large as ``sigma``, and so it does with
            ``"banded"``, and with ``"poisson"`` from about 5 counts in a bin on; with fewer its mean is not 1. Otherwise it estimates the
            variance of the noise in the units of ``y`` squared, and
            nearness to 1 means nothing. With ``"partial_sigma_scaled"`` it
            describes the datasets that carry ``sigma``: their ``chi2`` over the sum
            of their ``DatasetSlice.redundancy`` (at least 1) in place of ``dof``. See *Post-fit statistics* on
            the page *What the numbers of a fit mean*.
        residual_variance (float | None): Variance of the noise estimated from the
            residuals, $\mathrm{rss}/(N - p)$ for $N$ used points and $p$ free
            parameters, in the units of ``y`` squared: the square of the residual
            standard deviation. Set when no dataset carries ``sigma`` or ``noise``, the fit is not one of counts and
            $N > p$, where it equals ``reduced_chi2``; ``None`` otherwise, when
            ``rss`` is not finite, and for a result stored without it.
        r_squared (float): Coefficient of determination
            $R^2 = 1 - \mathrm{rss}/\sum_i (y_i - \bar{y})^2$, unweighted with
            and without ``sigma``. Data that are constant to rounding have no scatter to
            explain: it is then 1 for a curve that meets them to rounding and 0 for any other.
            Data of zeros are met only by a curve that is exactly 0.
        dof (int): Degrees of freedom ``n_points_used − n_free``, clamped to a
            minimum of 1 so the reduced statistics stay finite. When the fit
            is exactly determined or over-parameterised the true value is
            $\le 0$ and ``reduced_chi2`` is not meaningful; the clamp keeps
            it finite rather than undefined.
        aic (float): Akaike information criterion, the deviance $+\,2k$ for $k$
            free parameters. The deviance is $\chi^2$ with
            ``noise_model="known_sigma"``, ``"banded"`` and ``"poisson"`` and $n \ln(\mathrm{rss}/n)$ otherwise,
            from every solver; with a noise level per dataset it is the sum of
            these terms over the datasets, so ``aic`` ranks fits of the same data
            (the rows of a multi-start fit, for one) where ``chi2`` does not. The
            linear parameters of ``"varpro"`` count in $k$. A noise level estimated from the residuals does not count, and
            constants of the data and ``sigma`` are left out, so compare only
            results of the same data and the same ``noise_model``.
        bic (float): Bayesian information criterion, the same deviance
            $+\,k \ln n$ for $n$ used points.
        diagnostics_unavailable (list[str]): The statistics that do not exist for this
            result, in the order ``chi2``, ``reduced_chi2``, ``aic``, ``bic``, ``r_squared``,
            ``rss``: they are NaN here and ``null`` in JSON. Always derived from
            the values, and left out of the JSON when empty.
        n_iter (int): Accepted solver iterations for the faer-native solvers;
            for ``lm-legacy`` the number of function evaluations (that engine
            does not expose iterations). ``varpro`` reports 0 (its engine
            does not expose iterations either).
        n_func_evals (int | None): Number of residual evaluations (``None``
            if unavailable); for ``irls`` those of the last reweighting pass.
        n_jac_evals (int | None): Number of Jacobian evaluations (``None`` if
            unavailable).
        success (bool): For the Levenberg-Marquardt family (``"lm"``,
            ``"lm-legacy"``, ``"trf"``, ``"geodesic"``, ``"dogleg"``,
            ``"newton-cg"``, ``"auto"`` when it does not route to VarPro, and
            the LM refinement of ``"global"`` and ``"irls"``), ``True`` only
            when the solver stopped on a convergence test (the rounding-floor
            stop ``"converged_at_floor"`` included) or on
            ``"no_improvement_possible"`` and the end point is verified as
            stationary: the Gauss-Newton predicted decrease of the weighted
            RSS, over the parameters not held at an active bound, is at most
            $10^{-6}$ of the RSS, or the RSS is at round-off level. A
            ``"max_iterations"`` stop is never a success, and $r^2$ plays no
            part. The off-domain, degenerate-fit and finiteness guards can
            still set it to ``False``. VarPro results pass the same gate. For
            ``"irls"`` the weights are recomputed from the returned residuals
            of the unmasked points, so ``True`` means stationary for the robust
            problem, not only for the last reweighted pass. If the reweighting
            stops at its cap of 100 passes before the weights settle, the end
            point of the pass before the last must be stationary in the same
            sense too, or one more pass from the returned point must end
            stationary as well. A fit refused by either test keeps the ``message`` and
            ``termination`` of its last pass, for example
            ``"converged_ftol"``. The last pass must also be a success by
            itself, at the weights it was solved with; if only that fails,
            ``stationarity.stationary`` can be ``True`` next to ``False``
            here.
        message (str): Stable termination-reason key, not free text — one of
            the strings produced by ``TerminationReason::as_str`` /
            ``faer_termination_str`` (e.g. ``"converged_ftol"``,
            ``"converged_xtol"``, ``"converged_gtol"``, ``"converged"`` for
            lm-legacy, ``"max_iterations"``, ``"no_improvement_possible"``,
            ``"residuals_zero"``, ``"converged_at_floor"``,
            ``"numerical_error"``, ``"user_cancelled"``).
            Three post-fit forms replace the key, the first two
            applied by ``apply_postfit_guards`` in
            ``spectrafit-solver::postfit``:

            - An originally-unbounded free parameter that escaped the
              data-derived domain replaces the key entirely with
              ``"diverged_off_domain (<key>=<val> escaped data domain
              [...])"``, e.g. ``"diverged_off_domain (p1.amplitude=1.234e5
              escaped data domain [-3.900e0, 7.800e0])"``, and downgrades the
              result to ``success=False``. This is checked only where ``r_squared``
              over all points is below 0.5: in a joint fit one well fitted dataset can
              be enough to pass over another whose peak ran away.
            - A post-fit guard that detects a collapsed fit ($r^2 \le 10^{-6}$
              with a near-zero amplitude/height; $r^2 < -10^{-6}$ where the
              model is linear in everything that moves), or a peak below 1 %
              of the data at every sample ($r^2 \le 10^{-6}$), replaces the key with a
              ``"degenerate_fit (…)"`` string carrying the guard's reason,
              e.g. ``"degenerate_fit (r2=-1.234e0 < 0, peak amplitude
              collapsed)"``.
            - In a joint fit each dataset is judged on its own as well. Where the curve of one describes it no better than a
              constant ($r^2 \le 10^{-6}$ within the dataset), its residuals are no noise, and it has a nonlinear
              parameter that no other dataset determines, the key is replaced by ``"lost_dataset (dataset 1 'label': r2=...)"``
              with every such dataset, and ``success`` is ``False``. That takes about 20 points. A lost peak in a
              dataset with a background of its own is mostly not found, since the peak ends as a dip beside its line and
              the curve is better than a constant. A minimum of 0 for the height helps there; look at the residuals too.

            A failed fit in which a tied parameter ends outside its ``min`` or ``max`` has
            ``"; tied_outside_limits (...)"`` appended; a successful one raises ``SpecError`` instead.

            A trial point at which a tie cannot be evaluated costs $+\infty$
            and is rejected; the fit goes on, and the termination states why
            it ended. A budget spent while the last trial was rejected at the
            tie keeps ``termination="budget_exhausted"`` with the message
            ``"max_iterations (the last trial was rejected: the tie of
            '<target>' cannot be evaluated: <cause>)"``. A fit left without an
            evaluable step (the step collapsed with the trials near the
            accepted point failing, or the tie having no derivative there:
            it can be evaluated on neither side of the point, or its derivative
            overflows) ends with ``termination="numerical_error"``
            and the message ``"tie_evaluation_failed: the tie of '<target>'
            cannot be evaluated: <cause>; no evaluable step remained"``, e.g.
            with the cause ``expr division by zero`` or ``its value is
            infinite``. Both have ``success=False``. Every solver reports its last accepted point; only
            ``"lm-legacy"`` can report a rejected trial with finite values when it
            stops with a numerical error.
            When a tie without a division overflows at every trial near the accepted
            point, ``"lm-legacy"`` ends in the same way. The other solvers can end so too, as when the
            parameter is at 0 or with ``jacobian="finite_difference"``, or they can end when the step
            no longer moves a parameter, with ``termination="no_improvement"``, ``success=False`` and
            the message ``"no_improvement_possible; tie_not_evaluable (at least one trial step was
            rejected: the tie of '<target>' cannot be evaluated: <cause>)"``. Both name the tie. The note
            says that a tie had no value at one or more of the steps tried since the last accepted
            one, which need not be the only reason for the end; it names the last such tie and comes
            after any other note. It is added only after the key ``"no_improvement_possible"``.
            An ``"irls"`` fit whose next pass cannot start because of a tie keeps
            the values of the last completed pass, with the message
            ``"tie_evaluation_failed: the tie of '<target>' cannot be evaluated:
            <cause> at the initial values of the next pass; <message of
            that pass>"``. A start that is infinite in its scale gives
            ``"invalid_scale: ..."`` there.

            No $r^2$ rule changes ``success`` or the key: a
            ``"max_iterations"`` stop keeps ``success=False`` at any $r^2$,
            and a ``"no_improvement_possible"`` stop is a success only at a
            stationary end point (see ``success``).

            When the data do not determine all free parameters
            (``numerical_rank``), any of these messages is followed by
            ``"; rank_deficient (numerical rank <r> of <p> free parameters)"``,
            whatever ``success`` is: the key is the text before the first
            ``;``. Not after a ``"numerical_error"``, whose end point says
            nothing about the data.

            Match on the ``"diverged_off_domain"`` / ``"degenerate_fit"`` /
            ``"lost_dataset"`` / ``"tie_evaluation_failed"`` prefix rather than the whole string —
            the rest is diagnostic text, not a stable key.
        best_fit (list[float]): Model values at the fitted parameters, one
            per data point. At a masked point the model evaluated there; it
            is NaN (``null`` in JSON) where the model is not defined at that
            ``x``, e.g. ``power_law_offset`` at
            ``x + offset <= 0``. No scalar of the result reads a masked
            point, so this changes nothing else. At a used point a
            non-finite value is refused.
        residuals (list[float]): Signed residuals ``(y_observed - y_fit)``;
            NaN where ``best_fit`` is.
        init_fit (list[float]): Model values evaluated at the initial-guess
            parameters (NaN allowed at masked points, as for ``best_fit``).
        components (dict[str, list[float]]): Per-node contributions summing
            to ``best_fit`` wherever they are finite (NaN allowed at masked
            points, as for ``best_fit``).
        dataset_slices (list[DatasetSlice] | None): Per-dataset diagnostics
            for multi-dataset fits, ``None`` for single-dataset fits.
        condition_number (float | None): Condition number of $J^\mathsf{T}J$
            at the solution, $\kappa(J)^2$: the square of the ratio of the
            largest to the smallest singular value of the Jacobian, computed
            from $J$ and exact to about $\kappa(J)\,\varepsilon$. Large values
            flag an ill-conditioned, poorly determined fit. ``None`` when $J$
            is rank-deficient at working precision, and for ``"varpro"``.
            Unlike ``numerical_rank`` it depends on the size of the columns
            of $J$, so on the units of the parameters: where the sizes differ
            by a factor of about $10^{14}$ it is ``None`` at full rank too.
        numerical_rank (int | None): Numerical rank of the weighted Jacobian at
            the end point: how many of the free parameters, or combinations of
            them, the data determine. Below the number of free parameters
            ``message`` ends with ``"; rank_deficient (...)"``. Each column is
            scaled to unit length first, so the units of the parameters have no
            part in it; with $k$ columns a singular value of at most
            $2^{10} k \varepsilon$ times the largest one ($\sqrt{k \varepsilon}$
            with ``jacobian="finite_difference"``) counts as zero. A parameter
            that ends on a bound counts as determined, by its bound, and its
            column takes no part. ``None`` without a free parameter, when the
            Jacobian is not finite, and in a result stored without it.
        n_de_generations (int | None): Number of differential-evolution
            generations run before the LM refinement on the
            ``solver="global"`` path. ``None`` for direct LM and other
            solvers. Makes the DE search effort visible, since ``n_iter``
            counts only the post-DE refinement (often 0).
        cost_history (list[float]): Per-iteration cost
            $\frac{1}{2}\|r\|^2$ trajectory from the faer LM / trust-region
            drivers (index 0 = initial point, last = terminal cost). Empty
            for solvers that do not track it (``solver="lm-legacy"`` /
            ``"varpro"``). Every entry is finite: a fit that stops on a
            non-finite cost does not record it, so one that fails at its start
            has an empty history. Observability only — it does not affect the
            fit.
        gradient_norm_history (list[float]): Per-iteration gradient
            infinity-norm $\|J^\mathsf{T}r\|_\infty$ recorded alongside each
            [`cost_history`][spectrafit_core.FitResult] entry. Empty when not tracked.
            Each entry is the gradient *at the most recent point where the
            Jacobian was evaluated* — the start of that outer iteration — not
            at the point whose cost sits at the same index. When the loop
            stopped after an accepted step the terminal entry therefore
            repeats the previous iteration's gradient; the final entry always
            equals the driver's reported final gradient norm
            (``spectrafit_trust_region::Report::gradient_norm``), which
            ``FitResult`` does not mirror as a scalar. An entry beyond the
            range of a float is NaN (``null`` in JSON).
        params_history (list[list[float]]): Per-iteration free-parameter
            vector $\theta$ recorded alongside each [`cost_history`][spectrafit_core.FitResult]
            entry (same length/order). Raw material for the
            convergence-to-truth metric
            $d_k = \|(\theta_k - \theta_{\text{true}})/s\|_2$ on synthetic
            cases. Empty for solvers that do not track it (only the faer LM
            driver records it today). Observability only.
        iterations (list[IterationRecord]): One record per accepted step of ``"lm"``, ``"trf"``, ``"geodesic"``,
            and ``"auto"`` where it takes one of them. Entry ``i`` belongs to step ``i + 1`` and starts at entry
            ``i`` of ``cost_history``. Like that history it is of the last solve, where a fit makes several: the
            final pass of ``"irls"``, the refinement behind the result of ``"global"``, the last round of an
            estimated noise scale. There are as many records as ``n_iter`` counts. Empty for every other
            solver, for ``objective="poisson"`` and for a fit without an accepted step.
        covariance_param_order (list[str] | None): Ordered list of
            free-parameter names that index the rows and columns of
            [`covariance`][spectrafit_core.FitResult]. ``covariance[i][j]`` is the covariance
            between ``covariance_param_order[i]`` and
            ``covariance_param_order[j]``.  Use this to look up cross-terms
            by name rather than relying on [`parameters`][spectrafit_core.FitResult] iteration
            order (key order, which need not be this solver order).
            ``None`` for payloads produced before the schema added this
            field (backwards-compatible default).
        derived (dict[str, DerivedQuantity]): Height, area and FWHM with
            standard errors of every ``gaussian``, ``lorentzian``,
            ``pseudo_voigt`` and ``true_voigt`` node, keyed
            ``"<node_id>.<quantity>"`` (``area``, ``fwhm``, ``height``). A
            quantity that is not finite has no entry; nodes of other kernels
            have none. The quantities of ``FitGraph.derived`` are here too,
            keyed by their names. Empty when the graph has neither.
        derived_fold_margin_se (float | None): The near-fold margin $k$ the
            standard errors in ``derived`` were withheld with (a declared test
            level of the engine, 2.5): a free fold parameter within $k$ of its
            own standard errors of its fold point withholds the quantity's
            standard error (``"near_fold"``). Set exactly when ``derived`` is
            not empty.
        termination (Termination | None): Typed stop reason of the solver run
            behind this result, one of ``"converged_gtol"``,
            ``"converged_ftol"``, ``"converged_xtol"``, ``"residuals_zero"``,
            ``"converged_at_floor"``, ``"budget_exhausted"``,
            ``"not_converged"``, ``"numerical_error"``,
            ``"no_improvement"``, ``"cancelled"``. For ``"irls"`` it is the last outer pass, for
            ``"global"`` the LM refinement. It does not change with the
            post-fit guards or the stationarity test (``message`` and
            ``success`` carry those). ``"not_converged"`` also names a fit that
            stopped where the model reacts to no free parameter, such as a
            peak that starts far outside the data. ``None`` only for payloads produced
            before the field existed.
        stationarity (Stationarity | None): The engine's stationarity test of
            the end point as evaluated for ``success`` on every solver path
            (including the inner fits of ``"irls"`` and ``"global"``, and
            ``"varpro"``). ``None`` for fits without a free parameter. For
            ``"irls"`` it is measured at the weights recomputed from the
            returned residuals of the unmasked points. If the reweighting stopped at its pass cap
            and this end point or the one of the pass before it is not
            stationary, the record is that of the non-stationary one (of
            both, the one with the larger measure), so ``stationary`` is
            then ``False``. A fit that one more pass confirmed keeps the
            record of the returned end point.
        rng (RngRecord | None): The random-number stream of ``"global"``
            (algorithm, seed, draws, whether the seed was drawn); ``None``
            for the deterministic solvers.
        global_algorithm (str | None): The search of ``"global"`` that led to the result: ``"de/rand/1/bin"``,
            differential evolution with a random base, one difference and binomial crossover, or
            ``"de/rand/1/bin;generational"`` with ``FitOptions(de_update="generational")``. Its random
            numbers are those of ``rng``. ``None`` for every other solver, without a free parameter,
            and in a result stored without it.
        minima (list[SearchMinimum]): The distinct minima the refinements of ``"global"`` ended in, at most
            ``FitOptions.de_refine_top_k`` of them, and empty without that option. The first is
            this result, the others follow by what the fit minimises. Two ends are one minimum when no free
            parameter differs by more than a tenth of its standard error (or by $10^{-6}$ of its value, for data
            without noise). Only ends without a warning about a bound or an undetermined parameter are listed
            after the first. Peaks that can exchange their names have a minimum for each naming. A list is no
            proof that there are no others.
        n_points (int | None): Number of data points over all datasets,
            masked points included (the length of the per-point arrays). Set
            on every result the engine returns, masked request or not;
            ``None`` only in a result stored before it was always set.
        n_points_used (int | None): Number of points the fit used
            (``n_points`` minus the masked points; equal to ``n_points``
            without a mask); ``dof``, ``chi2``, ``aic`` and ``bic`` are over
            these points, and ``dof = max(n_points_used − n_free, 1)``. Set
            whenever ``n_points`` is.
        mask (list[bool] | None): The request mask echoed by the engine, over
            all datasets in order (``True`` = left out; ``False`` for every
            point of a dataset without a mask), length ``n_points``. Set only
            when the request masks at least one point; ``None`` for a request
            without a mask or whose masks are all ``False``. A stored result is checked
            against it on reload: a NaN (``null``) is accepted at a masked
            point only.
        leverage (list[float] | None): The leverage $h_i$ of every point over all datasets in order, on
            request (``FitOptions.return_leverage``): the diagonal of
            $J_w (J_w^\mathsf{T} J_w)^{+} J_w^\mathsf{T}$ with ``jacobian`` as $J_w$. It says how far the
            fitted value follows the measured one, from 0 to 1, and a masked point has 0. All of them
            add up to the number $p$ of free parameters, or to the rank if the data do not
            determine all. With the residual $r_i$ and the residual variance $s^2$ Cook's distance is
            $D_i = r_i^2 h_i / (p s^2 (1 - h_i)^2)$; with ``sigma``
            take $r_i / \sigma_i$ and ``reduced_chi2``. ``None`` without the request and where the Jacobian is
            not finite.
        jacobian (list[list[float]] | None): The derivatives
            $(\partial \hat{y}_i / \partial \theta_c) / \sigma_i$ at the solution, on request
            (``FitOptions.return_jacobian``): a row for every point over all datasets in order, a column for
            every name in ``covariance_param_order``, ties included. $\sigma_i$ is the given ``sigma``, else
            the noise level estimated for the dataset, else 1; the robust weights of ``"irls"`` are not
            in it. The derivatives are the analytic ones also with
            ``jacobian="finite_difference"``. The row of a masked point is zero. ``None`` as for ``leverage``.
        warnings (list[ResultWarning]): Typed warnings about the result, e.g.
            ``"dof_clamped"`` when the fit used no more points than free
            parameters, ``"parameter_at_bound"`` when a free parameter ends on
            a bound, ``"parameter_unidentified"`` when the data do not
            determine a free parameter at working precision,
            ``"covariance_ill_conditioned"`` when the covariance cannot be
            computed to working precision otherwise,
            ``"parameter_poorly_determined"`` when the standard error of a free
            parameter is larger than the parameter's own size,
            ``"relation_active"`` when a relation of the graph ends on its limit,
            ``"noise_ill_conditioned"`` when the covariance matrix of the noise is close to a singular one,
            ``"dataset_without_model"`` when no node of the graph describes one of the datasets.
            Empty when there is nothing to report.

    """

    schema_version: str = RESULT_SCHEMA_VERSION
    parameters: dict[str, ParameterResult] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("parameters", "params"),
        serialization_alias="parameters",
    )
    shared_parameters: dict[str, list[str]] = Field(
        default_factory=dict,
        exclude_if=lambda places: not places,
    )
    operators: list[OperatorRun] = Field(default_factory=list, exclude_if=lambda runs: not runs)
    ode_solves: list[OdeSolve] = Field(default_factory=list, exclude_if=lambda solves: not solves)
    relations: list[RelationResult] = Field(default_factory=list, exclude_if=lambda all_: not all_)
    regularisation: Regularisation | None = Field(
        default=None,
        exclude_if=lambda penalty: penalty is None,
    )
    covariance: list[list[float | None]] | None = None
    chi2: Statistic = 0.0
    noise_model: NoiseModel | None = None
    bandwidth: int | None = Field(default=None, exclude_if=lambda width: width is None)
    kappa_lower_bound: float | None = Field(default=None, exclude_if=lambda kappa: kappa is None)
    rss: Statistic = Field(default_factory=_rss_of_stored)
    reduced_chi2: Statistic = 0.0
    residual_variance: float | None = None
    r_squared: Statistic = 0.0
    dof: int = 0
    aic: Statistic = 0.0
    bic: Statistic = 0.0
    diagnostics_unavailable: list[str] = Field(
        default_factory=list,
        exclude_if=lambda names: not names,
    )
    n_iter: int = 0
    n_func_evals: int | None = None
    n_jac_evals: int | None = None
    success: bool = False
    message: str = ""
    best_fit: PointValues = Field(default_factory=list)
    residuals: PointValues = Field(default_factory=list)
    init_fit: PointValues = Field(default_factory=list)
    components: dict[str, PointValues] = Field(default_factory=dict)
    dataset_slices: list[DatasetSlice] | None = None
    condition_number: float | None = None
    numerical_rank: int | None = None
    n_de_generations: int | None = None
    cost_history: list[float] = Field(default_factory=list)
    gradient_norm_history: PointValues = Field(default_factory=list)
    params_history: list[list[float]] = Field(
        default_factory=list,
        description=(
            r"Per-iteration free-parameter vector $\theta$ recorded alongside "
            r"each cost_history entry (same length/order). Raw material for the "
            r"convergence-to-truth metric "
            r"$d_k = \lVert (\theta_k - \theta_{\mathrm{true}})/s \rVert_2$ on synthetic "
            "cases. Empty for solvers that do not track it (only the faer LM "
            "driver records it today). Observability only."
        ),
    )
    iterations: list[IterationRecord] = Field(
        default_factory=list,
        exclude_if=lambda rows: not rows,
    )
    covariance_param_order: list[str] | None = Field(
        default=None,
        description=(
            "Ordered names of the free parameters that index covariance rows/cols. "
            "`covariance[i][j]` is cov(`covariance_param_order[i]`, "
            "`covariance_param_order[j]`). "
            "None for payloads produced before the schema added this field "
            "(backwards-compatible)."
        ),
    )
    derived: dict[str, DerivedQuantity] = Field(default_factory=dict)
    derived_fold_margin_se: float | None = None
    termination: Termination | None = None
    stationarity: Stationarity | None = None
    rng: RngRecord | None = None
    global_algorithm: Literal["de/rand/1/bin", "de/rand/1/bin;generational"] | None = Field(
        default=None,
        exclude_if=lambda name: name is None,
    )
    minima: list[SearchMinimum] = Field(default_factory=list, exclude_if=lambda rows: not rows)
    n_points: int | None = None
    n_points_used: int | None = None
    mask: list[bool] | None = None
    leverage: list[float] | None = Field(default=None, exclude_if=lambda values: values is None)
    jacobian: list[list[float]] | None = Field(
        default=None,
        exclude_if=lambda rows: rows is None,
    )
    warnings: list[ResultWarning] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    @field_validator("schema_version", mode="before")
    @classmethod
    def _schema_version_supported(cls, value: object) -> str:
        try:
            if not isinstance(value, str):
                msg = (
                    f"the schema_version of the result must be a string, not {value!r}: "
                    f"supported are {', '.join(SUPPORTED_SCHEMA_VERSIONS)}"
                )
                raise ValueError(msg)  # noqa: TRY004 - pydantic reports ValueError
            return check_schema_version(value, "result")
        except ValueError as exc:
            msg = (
                f"{exc}. Read it with the version of spectrafit-core that wrote it, "
                "or fit the data again"
            )
            raise ValueError(msg) from None

    @model_validator(mode="after")
    def _validate_masked_points(self, info: ValidationInfo) -> FitResult:
        """Non-finite per-point values: at masked points only.

        The masked indices are checked exactly against the echoed ``mask``, or
        against the request mask passed as validation context (see
        ``result_from_json``); when both are present they must be equal.
        With neither, an array may hold at most ``n_points - n_points_used``
        non-finite values (none when the result reports no point counts). A
        fit whose ``chi2`` is NaN met a non-finite model at a point it used;
        its per-point values may then be non-finite anywhere (such a result
        must have ``success=False``, which ``_validate_value_invariants``
        checks).
        """
        anywhere = not math.isfinite(self.chi2)
        context = info.context
        external = context.mask if isinstance(context, _MaskContext) else None
        if external is not None and self.mask is not None:
            mismatch = _mask_mismatch(external, self.mask)
            if mismatch is not None:
                msg = f"the mask passed does not match the mask the result carries: {mismatch}"
                raise ValueError(msg)
        if self.mask is not None:
            mask: list[bool] | None = self.mask
        else:
            mask = external if external is not None and any(external) else None
        if mask is None:
            if self.dataset_slices is not None:
                for k, piece in enumerate(self.dataset_slices):
                    if piece.mask is not None:
                        msg = f"dataset_slices[{k}] carries a mask but the result does not"
                        raise ValueError(msg)
            n_masked = (
                0
                if self.n_points is None or self.n_points_used is None
                else self.n_points - self.n_points_used
            )
            arrays = [
                ("best_fit", self.best_fit),
                ("residuals", self.residuals),
                ("init_fit", self.init_fit),
                *((f"components[{node!r}]", v) for node, v in self.components.items()),
            ]
            for name, values in arrays:
                _check_count(name, values, n_masked, nonfinite_anywhere=anywhere)
            return self
        n_masked = sum(mask)
        if self.n_points != len(mask) or self.n_points_used != len(mask) - n_masked:
            msg = (
                f"mask ({len(mask)} points, {n_masked} masked) does not match "
                f"n_points={self.n_points}, n_points_used={self.n_points_used}"
            )
            raise ValueError(msg)
        _check_points("best_fit", self.best_fit, mask, nonfinite_anywhere=anywhere)
        _check_points("residuals", self.residuals, mask, nonfinite_anywhere=anywhere)
        _check_points("init_fit", self.init_fit, mask, nonfinite_anywhere=anywhere)
        for node, values in self.components.items():
            _check_points(f"components[{node!r}]", values, mask, nonfinite_anywhere=anywhere)
        if self.dataset_slices is not None:
            if sum(s.n_points for s in self.dataset_slices) != len(mask):
                msg = "dataset_slices do not cover the mask"
                raise ValueError(msg)
            offset = 0
            for k, piece in enumerate(self.dataset_slices):
                part = mask[offset : offset + piece.n_points]
                if (piece.mask is not None or self.mask is not None) and piece.mask != part:
                    msg = f"dataset_slices[{k}].mask is not its part of the result mask"
                    raise ValueError(msg)
                _check_points(
                    f"dataset_slices[{k}].best_fit",
                    piece.best_fit,
                    part,
                    nonfinite_anywhere=anywhere,
                )
                _check_points(
                    f"dataset_slices[{k}].residuals",
                    piece.residuals,
                    part,
                    nonfinite_anywhere=anywhere,
                )
                offset += piece.n_points
        return self

    @model_validator(mode="after")
    def _validate_value_invariants(self) -> FitResult:
        r"""Boundary value guards (Invariant V, V2/V4).

        Reject only the mathematically-impossible and the structurally-inconsistent;
        deliberately tolerant of non-finite ``reduced_chi2`` / ``condition_number``
        (dof $\le$ 0 and non-estimable covariance are legitimate states — see
        [`explain`][spectrafit_core.FitResult.explain]).
        """
        # $R^2 \le 1$ always; a value above 1 is impossible. (Negative $R^2$ — worse than
        # the mean — is a legitimate poor fit and is allowed.)
        if math.isfinite(self.r_squared) and self.r_squared > 1.0 + 1e-9:
            msg = f"r_squared={self.r_squared} exceeds 1 (impossible)"
            raise ValueError(msg)
        # $\chi^2$ is a sum of squared residuals — never negative.
        if math.isfinite(self.chi2) and self.chi2 < 0.0:
            msg = f"chi2={self.chi2} is negative (impossible)"
            raise ValueError(msg)
        if math.isfinite(self.rss) and self.rss < 0.0:
            msg = f"rss={self.rss} is negative (impossible)"
            raise ValueError(msg)
        # A $\chi^2$ that is not finite (NaN, null in JSON) is a failed fit.
        if self.success and not math.isfinite(self.chi2):
            msg = "chi2 is not finite but success is True (a non-finite fit never succeeds)"
            raise ValueError(msg)
        # The per-iteration $\theta$ trajectory is recorded lock-step with cost_history;
        # a length mismatch or ragged entry means the trajectory wire is corrupt.
        if self.params_history:
            if len(self.params_history) != len(self.cost_history):
                msg = (
                    f"params_history length {len(self.params_history)} != "
                    f"cost_history length {len(self.cost_history)} (not lock-step)"
                )
                raise ValueError(msg)
            widths = {len(theta) for theta in self.params_history}
            if len(widths) > 1:
                msg = f"params_history is ragged: differing θ lengths {sorted(widths)}"
                raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _name_missing_statistics(self) -> FitResult:
        """Fill ``diagnostics_unavailable`` from the statistics, so it cannot disagree with them."""
        self.diagnostics_unavailable = [
            name for name in _STATISTICS if not math.isfinite(getattr(self, name))
        ]
        return self

    @model_validator(mode="after")
    def _name_the_old_meaning(self) -> FitResult:
        """Warn about a result with the older meaning of ``chi2`` and mark it ``"0.1"``.

        Such a result carries no ``noise_model``, and either says ``"0.1"`` or has a
        ``chi2`` without a version. Runs last, so a refused result does not warn.
        """
        if self.noise_model is not None:
            return self
        if "schema_version" not in self.model_fields_set and "chi2" in self.model_fields_set:
            self.schema_version = "0.1"
        if self.schema_version == "0.1":
            warnings.warn(_OLD_MEANING, UserWarning, skip_file_prefixes=_SKIP_FRAMES)
        return self

    @property
    def params(self) -> dict[str, ParameterResult]:
        """Alias for [`parameters`][spectrafit_core.FitResult].

        Keyed by dotted parameter name mapping to its fitted result.
        """
        return self.parameters

    def by_name(self) -> dict[str, ParameterResult]:
        """Every parameter by ``"node_id.param_name"``, a shared one at each of its places.

        This is how ``parameters`` was keyed before a shared parameter had a name
        of its own, for code that still looks up every node. Each place of a
        shared parameter has its value, bounds and standard error, with the
        place as ``name``. The other fields are those of the shared parameter
        at every place, also where a tie to the first place had its own:
        ``stderr_method``, ``stderr_reason`` and ``at_bound``.

        Returns:
            The parameters by the name of the node and the parameter.

        Warns:
            DeprecationWarning: On every call. ``by_name`` goes with release 2.0.0; use
                ``parameters``, and ``shared_parameters`` for the places.
        """
        warnings.warn(
            "FitResult.by_name() is deprecated and goes with release 2.0.0: a shared parameter is "
            "in FitResult.parameters under its own name, and FitResult.shared_parameters "
            "lists its places",
            DeprecationWarning,
            stacklevel=2,
        )
        return self._at_places()

    def _at_places(self) -> dict[str, ParameterResult]:
        """``parameters`` with a copy of each shared one at each of its places instead."""
        shared = self.shared_parameters
        entries = {key: entry for key, entry in self.parameters.items() if key not in shared}
        for name, places in shared.items():
            entry = self.parameters.get(name)
            if entry is not None:
                entries |= {key: entry.model_copy(update={"name": key}) for key in places}
        return dict(sorted(entries.items()))

    def _remedy(self) -> str:
        """What to change after a fit that failed, as the end of a sentence; empty if ``message`` does not say."""
        key = re.split(r"[ ;:]", self.message, maxsplit=1)[0]
        match key:
            case "max_iterations":
                return ": raise max_iterations or the limits of the budget, or start closer to the data"
            case "numerical_error":
                return (
                    ": the model was not finite at some point, so check the start values, for example for a width "
                    "of 0, and the bounds"
                )
            case _:
                return ""

    def explain(self) -> str:
        r"""Return a lab-notebook narrative of this fit, of two to eight sentences.

        Deterministic interpretive prose synthesised from existing
        [`FitResult`][spectrafit_core.FitResult] fields — no new state, no I/O. Lines are anchored
        to numerical thresholds for ``reduced_chi2`` and ``condition_number``
        so the reader sees the "what does this number mean" verdict next to
        the value itself. Without ``sigma`` there is no verdict on ``reduced_chi2``,
        because its size then depends on the unit of ``y``. Adds no fields to the model.

        The conditioning line reports $\kappa(J)$, the square root of the
        stored Gram value [`condition_number`][spectrafit_core.FitResult] $= \kappa(J^\mathsf{T}J)$,
        so its thresholds match the ones the benchmark contract uses. When
        ``numerical_rank`` is below the number of free parameters it says so
        instead, with or without a condition number. At full rank without a
        condition number it names the parameters that ``warnings`` calls
        unidentified or poorly determined, if any. A fit whose standard errors
        are withheld because its end point is no minimum says so after that line, and names the
        first of these parameters.

        Returns:
            A multi-sentence English narrative covering convergence,
            goodness-of-fit, the noise levels estimated per dataset (if any),
            conditioning (when available), why there are no standard errors (when
            the end point is no minimum), the dominant amplitude-bearing peak
            (when present), and AIC (when non-zero).

        """
        sentences: list[str] = []

        # ---- 1. Convergence ------------------------------------------------
        if self.success:
            sentences.append(f"Converged in {self.n_iter} iterations.")
        else:
            msg = self.message or "no message reported"
            sentences.append(
                f"Failed to converge after {self.n_iter} iterations (message: {msg}){self._remedy()}.",
            )

        sentences.append(self._goodness_of_fit())
        scales = self._estimated_scales()
        if scales is not None:
            sentences.append(scales)

        # ---- 3. Conditioning (optional) ------------------------------------
        # ``condition_number`` is the *Gram* value κ(JᵀJ) = κ(J)². Every
        # conditioning threshold in this project is stated on the κ(J) axis
        # (``oracles.bench_contract.BackendProfile``, ``oracles.backends.
        # _scipy_ls``), so square-root before comparing — mirroring
        # ``oracles.backends._spectrafit._jacobian_kappa``, which converts the
        # same field for the benchmark axis.
        # A rank below the number of free parameters goes first: there is no κ(J)
        # then, or one of the unweighted Jacobian, which can look harmless.
        gram_kappa = self.condition_number
        rank, free = self.numerical_rank, len(self.covariance_param_order or [])
        if rank is not None and rank < free:
            measured = gram_kappa is not None and math.isfinite(gram_kappa) and gram_kappa >= 0.0
            kappa_clause = f", κ(J) = {math.sqrt(gram_kappa):.3g}" if measured else ""
            sentences.append(
                "Covariance is ill-conditioned — parameters poorly identified "
                f"(numerical rank {rank} of {free}{kappa_clause}).",
            )
        elif gram_kappa is not None and math.isfinite(gram_kappa) and gram_kappa >= 0.0:
            kappa = math.sqrt(gram_kappa)
            match kappa:
                case k if k < 1e3:
                    cond_verdict = "well-conditioned"
                case k if k < 1e6:
                    cond_verdict = "acceptably conditioned"
                case _:
                    cond_verdict = "ill-conditioned — parameters poorly identified"
            sentences.append(f"Covariance is {cond_verdict} (κ(J) = {kappa:.3g}).")
        elif gram_kappa is not None:
            sentences.append(
                f"Covariance condition number is {gram_kappa} "
                "(non-finite or negative — covariance was not estimable).",
            )
        elif unsure := self._poorly_determined():
            sentences.append(
                f"No condition number; the data determine {', '.join(unsure)} poorly or not at all.",
            )

        missing = self._missing_errors()
        if missing is not None:
            sentences.append(missing)

        # ---- 4. Dominant amplitude-bearing peak (optional) -----------------
        dominant = self._dominant_amplitude_peak()
        if dominant is not None:
            amp_name, amp_pr, center_pr = dominant
            center_clause = ""
            if center_pr is not None:
                if center_pr.stderr is not None:
                    center_clause = f" at center {center_pr.value:.3g} ± {center_pr.stderr:.3g}"
                else:
                    center_clause = f" at center {center_pr.value:.3g}"
            stderr_clause = f" ± {amp_pr.stderr:.3g}" if amp_pr.stderr is not None else ""
            sentences.append(
                f"Dominant peak {amp_name} has amplitude "
                f"{amp_pr.value:.3g}{stderr_clause}{center_clause}.",
            )

        # ---- 5. Model-selection / information criterion (optional) ---------
        if self.aic != 0.0:
            sentences.append(f"AIC = {self.aic:.3g}.")

        return " ".join(sentences)

    def _poorly_determined(self) -> list[str]:
        """Parameters a warning calls unidentified or poorly determined."""
        kinds = {"parameter_unidentified", "parameter_poorly_determined"}
        return [name for w in self.warnings if w.kind in kinds for name in w.parameters]

    def _missing_errors(self) -> str | None:
        """Why no parameter has a standard error, for a fit that did not end at a minimum.

        Where the check of the end point gave no measure, for example after an overflow or
        outside the bounds, the sentence says only that a minimum was not shown. A second sentence
        names at most three parameters that a warning calls unidentified or poorly determined, and what
        can help. It speaks of the end point only: another one may determine them.

        Returns:
            The text, or ``None`` when ``stationarity`` is missing or says that the end point is
            stationary, and for a result of an earlier build that has standard errors all the same.
        """
        if self.stationarity is None or self.stationarity.stationary:
            return None
        if any(p.stderr is not None for p in self.parameters.values()):
            return None
        if self.stationarity.gn_decrease_rel is None:
            why = "the end point could not be shown to be a minimum, and they describe one"
        else:
            why = "the fit did not end at a minimum, so they would describe a point that is none"
        text = f"No standard errors: {why}; the values are kept."
        unsure = list(dict.fromkeys(self._poorly_determined()))
        if not unsure:
            return text
        named, others = unsure[:_FEW_NAMES], len(unsure) - _FEW_NAMES
        rest = f" and {others} more" if others > 0 else ""
        return (
            f"{text} At this point the data leave open: {', '.join(named)}{rest}; fixing them, "
            "giving them a bound or removing the component they belong to can help."
        )

    def _goodness_of_fit(self) -> str:
        r"""One sentence on the reduced $\chi^2$, anchored at fixed thresholds.

        Without ``sigma`` the noise level is estimated from the residuals, so there is
        nothing to measure them against: the reduced $\chi^2$ is a variance in the unit of ``y``
        squared, and the sentence gives no verdict. Nor does it for a stored result of an earlier
        version, whose $\chi^2$ is unweighted even if ``sigma`` was given. With
        ``sigma`` on some datasets the sentence says that it speaks of those. The
        deviance of counts has no mean of 1 per degree of freedom where the curve is
        below about 5 counts at a used point, so there it gives no verdict either.
        """
        rchi2 = self.reduced_chi2
        left_out = self.mask or [False] * len(self.best_fit)
        used = (m for m, out in zip(self.best_fit, left_out, strict=True) if not out)
        if self.noise_model == "scale_per_dataset":
            return "No goodness-of-fit verdict: every noise level is estimated from the residuals."
        if not math.isfinite(rchi2):
            return f"Reduced χ² = {rchi2} is undefined (no goodness-of-fit verdict)."
        if self.noise_model == "scale_from_residuals":
            return (
                "No goodness-of-fit verdict without sigma: the noise level is estimated from the "
                "residuals."
            )
        if self.noise_model in {None, "partial_sigma"}:
            return (
                "No goodness-of-fit verdict: the reduced χ² of this stored result is not measured "
                "against sigma."
            )
        if self.noise_model == "poisson" and any(m < _FEW_COUNTS for m in used):
            return (
                f"Deviance per degree of freedom = {rchi2:.3g}; no goodness-of-fit verdict where the "
                f"curve is below {_FEW_COUNTS:g} counts."
            )
        match rchi2:
            case x if x < 0.5:
                verdict = "suggests overfitting or overestimated uncertainties"
            case x if x < 1.5:
                verdict = "is well-scaled, indicating a good fit"
            case x if x < 3.0:
                verdict = "indicates moderate misfit"
            case _:
                verdict = "indicates a poor fit"
        partly = self.noise_model == "partial_sigma_scaled"
        scope = " over the datasets with sigma" if partly else ""
        return f"Reduced χ²{scope} = {rchi2:.3g} {verdict}."

    def _estimated_scales(self) -> str | None:
        """One sentence that gives each noise scale estimated per dataset.

        Returns:
            The sentence, or ``None`` when the fit estimated none or the result
            carries no dataset slices.
        """
        parts = [
            f"{piece.noise_scale:.3g} for {piece.label or f'dataset {index}'}"
            for index, piece in enumerate(self.dataset_slices or [])
            if piece.noise_scale is not None
        ]
        return f"Noise level estimated from the residuals: {', '.join(parts)}." if parts else None

    def _dominant_amplitude_peak(
        self,
    ) -> tuple[str, ParameterResult, ParameterResult | None] | None:
        """Find the largest amplitude-bearing parameter and its center sibling.

        Scans [`parameters`][spectrafit_core.FitResult] for keys ending in ``.amplitude`` or ``.a``
        (after the dotted ``node_id.param`` convention). The one with the
        largest absolute value wins; the sibling ``<node_id>.center`` is
        returned alongside when present.

        Returns:
            ``(amplitude_key, amplitude_result, center_result_or_None)`` or
            ``None`` if no amplitude parameter exists.
        """
        amp_candidates: list[tuple[str, ParameterResult]] = []
        parameters = self._at_places()
        for key, pr in parameters.items():
            tail = key.rsplit(".", 1)[-1] if "." in key else key
            if tail in ("amplitude", "a"):
                amp_candidates.append((key, pr))
        if not amp_candidates:
            return None
        amp_key, amp_pr = max(amp_candidates, key=lambda kv: abs(kv[1].value))
        node_id = amp_key.rsplit(".", 1)[0] if "." in amp_key else None
        center_pr = parameters.get(f"{node_id}.center") if node_id else None
        return amp_key, amp_pr, center_pr
