r"""Linear combination fit: a spectrum as a weighted sum of measured reference spectra.

$$
y(x) = \sum_k w_k \, R_k(x - \delta_k), \qquad w_k \geq 0, \quad \textstyle\sum_k w_k = 1
$$

Every reference is a ``reference`` node with the parameters ``amplitude`` ($w_k$) and ``shift``
($\delta_k$), so the result is an ordinary [`FitResult`][spectrafit_core.FitResult]. The sum is
kept by one weight that is not fitted but tied to the others, ``1 - a.amplitude - b.amplitude``.
[`fit_lcf`][spectrafit_core.lcf.fit_lcf] chooses which one, and the result shows it by its ``expr``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Literal

import numpy as np

from .compose import reference
from .data import MeasurementData
from .exceptions import EngineError, SpecError
from .fit import fit
from .graph import FitGraph
from .models import ModelNodeSpec, ReferenceTable
from .options import FitOptions
from .parameters import Parameter
from .result import FitResult

type ShiftMode = Literal["fixed", "shared", "free"]
"""Whether the shifts stay, move together as one parameter, or move each on its own."""

# Rounding of a sum of weights near one.
_SUM_SLACK = 1e-12


def lcf_graph(
    references: Mapping[str, ReferenceTable],
    *,
    shift: ShiftMode = "fixed",
    start_shift: float = 0.0,
    max_shift: float | None = None,
    tied: str | None = None,
    start: Mapping[str, float] | None = None,
) -> FitGraph:
    """Build the graph of a linear combination fit, with weights that are not negative.

    Args:
        references (Mapping[str, ReferenceTable]): The references by name. A name becomes the id of
            its node.
        shift (ShiftMode): ``"fixed"`` keeps every shift at ``start_shift``, ``"shared"``
            fits the shift of the first reference and ties the others to it, ``"free"`` fits one each.
        start_shift (float): The start, or the fixed value, of the shifts.
        max_shift (float | None): Bound on the distance of a fitted shift from ``start_shift``.
        tied (str | None): The reference whose weight is one minus the others. ``None`` leaves
            the sum free.
        start (Mapping[str, float] | None): Start values by parameter key, such as
            ``"a.amplitude"``. A weight without one starts at the same share as the others.

    Returns:
        The graph, one ``reference`` node per reference.

    Raises:
        SpecError: If there is no reference or ``tied`` is not one of them.
    """
    names = list(references)
    if not names:
        msg = "a linear combination needs at least one reference"
        raise SpecError(msg)
    if tied is not None and tied not in references:
        msg = f"there is no reference {tied!r} whose weight could be tied"
        raise SpecError(msg)
    values = dict(start or {})
    share = 1.0 / len(names)
    others = "".join(f" - {name}.amplitude" for name in names if name != tied)

    def weight(name: str) -> Parameter:
        value = values.get(f"{name}.amplitude", share)
        if name != tied:
            return Parameter(value=value, min=0.0)
        if not others:
            return Parameter(value=1.0, vary=False)
        return Parameter(value=value, min=0.0, expr=f"1{others}")

    def position(name: str) -> Parameter:
        value = values.get(f"{name}.shift", start_shift)
        if shift == "fixed":
            return Parameter(value=start_shift, vary=False)
        if shift == "shared" and name != names[0]:
            return Parameter(value=value, expr=f"{names[0]}.shift")
        if max_shift is None:
            return Parameter(value=value)
        return Parameter(value=value, min=start_shift - max_shift, max=start_shift + max_shift)

    def node(name: str) -> ModelNodeSpec:
        built = reference(name, table=references[name], amplitude=1.0, shift=0.0)
        parameters = {"amplitude": weight(name), "shift": position(name)}
        return built.model_copy(update={"parameters": parameters})

    return FitGraph(nodes=[node(name) for name in names])


def fit_lcf(
    data: MeasurementData,
    references: Mapping[str, ReferenceTable],
    *,
    sum_to_one: bool = True,
    shift: ShiftMode = "fixed",
    start_shift: float = 0.0,
    max_shift: float | None = None,
    options: FitOptions | None = None,
) -> FitResult:
    r"""Fit weights that are not negative, and shifts if asked for, to a spectrum.

    With fixed shifts the default solver is ``"nnls"`` and the answer is the exact minimum. With
    ``sum_to_one`` one weight is tied to the others, and its own bound is not part of the solve.
    A weight that ends above 0 needs no bound, so the fit is repeated with another tied weight, the
    largest first, until it does.

    With fitted shifts the default solver is ``"trf"``. It starts at the weights of the exact fit
    at the start shifts, and a tied weight that ends below 0 is exchanged in the same way.

    **Errors.** A weight at 0 has ``at_bound="lower"`` and no ``stderr``. The errors of the other
    parameters then hold with that reference left out, and are smaller than those of a fit
    in which it is free. The tied weight has no ``stderr`` as soon as another weight is at 0;
    [`weight_errors`][spectrafit_core.lcf.weight_errors] gives its error under the same condition.

    Args:
        data (MeasurementData): The spectrum, normalised as the references are.
        references (Mapping[str, ReferenceTable]): The references by name. A table must cover
            the spectrum, with room for the shift.
        sum_to_one (bool): Whether the weights add up to one.
        shift (ShiftMode): Whether the shifts stay, move together, or move each on its own.
        start_shift (float): The start, or the fixed value, of the shifts.
        max_shift (float | None): Bound on the distance of a fitted shift from ``start_shift``.
            Give one with ``shift="free"``: without it a shift can end in the wrong minimum and
            still count as a success.
        options (FitOptions | None): Solver options, with the solver to use.

    Returns:
        The result with the parameters ``<name>.amplitude`` and ``<name>.shift``.

    Raises:
        SpecError: If the request is not valid. A point outside a table is an
            [`OutOfTableError`][spectrafit_core.OutOfTableError]. ``"varpro"`` takes no tied weight, so
            it needs ``sum_to_one=False``.
        EngineError: If the tied weight ends below 0 whichever weight is tied. With fixed
            shifts and ``"nnls"`` that cannot happen beyond rounding.
    """
    names = list(references)
    exact = FitOptions(solver="nnls")
    chosen = options or (exact if shift == "fixed" else FitOptions(solver="trf"))

    def graph(tied: str | None, start: Mapping[str, float] | None = None) -> FitGraph:
        return lcf_graph(
            references,
            shift=shift,
            start_shift=start_shift,
            max_shift=max_shift,
            tied=tied,
            start=start,
        )

    guess = fit(lcf_graph(references, start_shift=start_shift), data, exact)
    values = _start(guess, names, sum_to_one=sum_to_one)
    if not sum_to_one:
        return fit(graph(None, values), data, chosen)

    for tied in sorted(names, key=lambda name: -values[f"{name}.amplitude"]):
        result = _fit_tied(graph(tied, values), data, chosen, tied)
        if result is not None:
            return result
    msg = "the tied weight ends below 0 whichever weight is tied to the others"
    raise EngineError(msg)


def weight_errors(result: FitResult) -> dict[str, float | None]:
    r"""Return the standard error of every weight, given that the weights at 0 stay there.

    For a fitted weight that is its ``stderr``. The tied weight is one minus the others, so its
    error is $\sqrt{\sum_{ij} C_{ij}}$ over the covariance $C$ of the fitted weights that are not at 0.
    It is ``None`` as soon as one of these has no error, for example because two references cannot be
    told apart, and if all of them are at 0, since no fitted weight is left then.

    Args:
        result (FitResult): A result of [`fit_lcf`][spectrafit_core.lcf.fit_lcf].

    Returns:
        The error by reference name, ``None`` for a weight that has none.
    """
    weights = {k: p for k, p in result.parameters.items() if k.endswith(".amplitude")}
    errors = {k.removesuffix(".amplitude"): p.stderr for k, p in weights.items()}
    keys = result.covariance_param_order
    if result.covariance is None or keys is None:
        return errors
    free = [i for i, k in enumerate(keys) if k in weights and weights[k].at_bound is None]
    if not free or any(weights[keys[i]].stderr is None for i in free):
        return errors
    variance = float(np.asarray(result.covariance, dtype=float)[np.ix_(free, free)].sum())
    for key, parameter in weights.items():
        if parameter.expr is not None and math.isfinite(variance) and variance >= 0.0:
            errors[key.removesuffix(".amplitude")] = math.sqrt(variance)
    return errors


def _start(guess: FitResult, names: Sequence[str], *, sum_to_one: bool) -> dict[str, float]:
    """Return the weights of a first fit as start values, brought to the sum of one."""
    weights = {name: guess.parameters[f"{name}.amplitude"].value for name in names}
    total = sum(weights.values())
    if sum_to_one:
        share = 1.0 / len(names)
        weights = {name: w / total if total > 0.0 else share for name, w in weights.items()}
    return {f"{name}.amplitude": weight for name, weight in weights.items()}


def _fit_tied(
    graph: FitGraph,
    data: MeasurementData,
    options: FitOptions,
    tied: str,
) -> FitResult | None:
    """Fit with one tied weight. ``None`` if that weight ends below 0."""
    try:
        result = fit(graph, data, options)
    except SpecError as exc:
        # A tied weight that ends below its min of 0 is refused. "varpro" has the same kind of
        # error for another reason: it takes no tied weight at all.
        refused = options.solver != "varpro" and exc.kind == "unsupported_by_solver"
        if refused and (exc.node, exc.param) == (tied, "amplitude"):
            return None
        raise
    return result if result.parameters[f"{tied}.amplitude"].value >= -_SUM_SLACK else None


__all__ = ["ShiftMode", "fit_lcf", "lcf_graph", "weight_errors"]
