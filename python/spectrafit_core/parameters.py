"""Parameter and parameter-result contracts for the fitting boundary."""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, WithJsonSchema, field_validator, model_validator

_BOUND_JSON_SCHEMA = WithJsonSchema({"anyOf": [{"type": "number"}, {"type": "null"}]})


class Parameter(BaseModel):
    r"""A single fit parameter: a value, optional bounds, and constraints.

    Attributes:
        value (float): Initial (or fixed) parameter value.
        min (float): Lower bound; defaults to $-\infty$ (unbounded), written as
            ``null`` in JSON and read back from ``null``.
        max (float): Upper bound; defaults to $+\infty$ (unbounded), written as
            ``null`` in JSON and read back from ``null``. ``min`` and ``max`` of a tied parameter are checked where the
            fit ends: a value outside raises ``SpecError``.
        vary (bool): Whether the solver may adjust this parameter.  Ignored
            when ``expr`` is set — the engine always derives the value from
            the expression and excludes the parameter from the free set.
        expr (str | None): Optional symbolic expression tying this parameter
            to others; re-evaluated on every solver iteration
            (dependency-ordered), so the model always sees the current tied
            value. References other parameters as ``node_id.param`` (e.g.
            ``"g1.sigma"``). When set, the parameter is excluded from the
            free set regardless of ``vary``.
        scale (float | None): Positive scale factor for the solver's working
            variable: the optimiser iterates on ``value / scale`` so
            parameters of very different magnitude are conditioned alike.
            Does not change the reported physical value. ``None`` (default)
            disables scaling for this parameter.

    """

    value: float
    min: Annotated[float, _BOUND_JSON_SCHEMA] = Field(
        default=float("-inf"),
        description="Lower bound; null in JSON means unbounded below.",
    )
    max: Annotated[float, _BOUND_JSON_SCHEMA] = Field(
        default=float("inf"),
        description="Upper bound; null in JSON means unbounded above.",
    )
    vary: bool = True
    expr: str | None = None
    scale: float | None = None

    model_config = ConfigDict(extra="forbid")

    @field_validator("min", mode="before")
    @classmethod
    def _null_min_to_neginf(cls, v: float | str | None) -> float:
        r"""Accept JSON null for min; convert to $-\infty$.

        Rust serialises $\pm\infty$ as null.
        """
        if v is None:
            return float("-inf")
        return float(v)

    @field_validator("max", mode="before")
    @classmethod
    def _null_max_to_posinf(cls, v: float | str | None) -> float:
        r"""Accept JSON null for max; convert to $+\infty$.

        Rust serialises $\pm\infty$ as null.
        """
        if v is None:
            return float("inf")
        return float(v)

    @model_validator(mode="after")
    def _validate_numbers(self) -> Parameter:
        """Reject what the engine refuses: bounds, value or scale that cannot be used.

        Bounds need ``min <= max``, neither of them NaN, and a finite value between them. A value outside its
        bounds is accepted, because a fit starts from its projection onto them.
        The value must be finite and the scale positive and finite.
        """
        if not self.min <= self.max:
            msg = f"min ({self.min}) must not exceed max ({self.max})"
            if math.isnan(self.min) or math.isnan(self.max):
                msg = f"min ({self.min}) and max ({self.max}) must be numbers"
            raise ValueError(msg)
        if self.min == math.inf or self.max == -math.inf:
            msg = f"no finite value lies between min ({self.min}) and max ({self.max})"
            raise ValueError(msg)
        if not math.isfinite(self.value):
            msg = f"value ({self.value}) must be finite"
            raise ValueError(msg)
        if self.scale is not None and not 0.0 < self.scale < math.inf:
            msg = f"scale ({self.scale}) must be positive and finite"
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _validate_expr(self) -> Parameter:
        """Validate that ``expr``, if set, is non-empty and not whitespace-only.

        A non-None ``expr`` that is empty or whitespace-only is meaningless and
        is rejected as a construction-time error. Users should pass ``expr=None``
        for "no expression".

        Note: ``vary`` is irrelevant when ``expr`` is set — the engine excludes
        any parameter carrying an ``expr`` from the free set, so ``vary`` has no
        effect on fitting behaviour. The field is preserved as supplied so
        callers can inspect it.
        """
        if self.expr is not None and not self.expr.strip():
            msg = "expr must be a non-empty expression or None"
            raise ValueError(msg)
        return self


ParameterStderrReason = Literal[
    "at_bound",
    "relation_active",
    "not_stationary",
    "tied_no_free_dependency",
    "tied_source_without_stderr",
    "tied_non_finite_variance",
]


class ParameterResult(Parameter):
    r"""Fitted parameter with name and uncertainty.

    Attributes:
        name (str | None): Dotted parameter name (``"node_id.param"``), if
            known.
        stderr (float | None): Estimated standard error, or ``None`` when
            unavailable (for a parameter in a null direction of the fit; the
            others keep theirs). It is reported when finite even if its
            covariance entry is not (a variance beyond the range of a float).
            When a
            free parameter of the fit ends on a bound, the standard errors of
            the others are conditional on that bound. ``None`` for every
            parameter of a fit that did not end at a stationary point
            (``FitResult.covariance``); a free one then states ``"not_stationary"``.
        at_bound (Literal["lower", "upper"] | None): The finite bound a free
            parameter ends on (``min`` or ``max``, within $10^{-12}$ relative,
            at least $10^{-12}$ absolute). ``None`` inside the box and for
            fixed or tied parameters.
        stderr_reason (ParameterStderrReason | None): Why ``stderr`` is
            ``None``, for the reasons a result states: ``"at_bound"`` exactly
            when ``at_bound`` is set (the sampling distribution is cut off at
            the bound, so no symmetric standard error is reported).
            ``"relation_active"``: a relation of the graph to a parameter that does not vary ends on its
            limit and holds this parameter, or cancels the whole error of a tied one.
            ``"not_stationary"``: the parameter is free and has neither of these reasons, and
            ``FitResult.stationarity`` does not show the end point to be a minimum, which a standard
            error would describe; fit again from the values, or from another start. Any other tied
            parameter without a ``stderr`` always states one of three reasons,
            the first that applies in this order. ``"tied_non_finite_variance"``:
            the tie cannot be evaluated at the fitted values.
            ``"tied_no_free_dependency"``: the tie depends on no free parameter
            (or its gradient $g$ is exactly zero), so it is a constant; free a
            source parameter if it should carry an uncertainty.
            ``"tied_source_without_stderr"``: the result has no covariance, or
            a free parameter the tie depends on is on a bound or has no
            standard error; fix that source. ``"tied_non_finite_variance"``:
            $\sigma^2 = g^\top C g$ (a needed entry of $C$, $\sigma^2$ or
            $\sigma$) is not finite or $\sigma^2 < 0$; rewrite the tie or
            rescale its sources. ``None`` whenever ``stderr`` is reported, and
            for a fixed parameter. It is also ``None`` for a free one without a ``stderr`` for
            another cause: ``FitResult.warnings`` then names it as ``parameter_unidentified`` or
            ``covariance_ill_conditioned``, or ``FitResult.regularisation`` is set.
        stderr_method (Literal["delta_method_analytic"] | None): How
            ``stderr`` was obtained when it is not the parameter's own
            covariance entry. ``"delta_method_analytic"`` for a tied parameter:
            its standard error is propagated from the free parameters through
            the exact gradient $g$ of its tie, $\sigma^2 = g^\top C g$ with the
            full covariance $C$, so an identity tie reports its target's
            standard error. ``None`` for a free parameter and whenever
            ``stderr`` is ``None``.

    """

    name: str | None = None
    stderr: float | None = None
    at_bound: Literal["lower", "upper"] | None = None
    stderr_reason: ParameterStderrReason | None = None
    stderr_method: Literal["delta_method_analytic"] | None = None
