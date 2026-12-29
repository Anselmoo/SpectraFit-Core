"""Relations: limits on the difference or on the ratio of two parameters."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from .parameters import _BOUND_JSON_SCHEMA

type RelationKind = Literal["gap", "ratio"]


def _measure(kind: RelationKind, parameter: float, reference: float) -> float:
    """The difference or the ratio; NaN for a ratio to 0."""
    match kind:
        case "gap":
            return parameter - reference
        case "ratio":
            return parameter / reference if reference != 0.0 else math.nan


class Relation(BaseModel):
    r"""A limit on how two parameters stand to each other, listed in ``FitGraph.relations``.

    With the kind ``"gap"`` the limits hold for the difference, with ``"ratio"`` for the ratio:

    $$\min \leq p - r \leq \max \qquad \min \leq p / r \leq \max$$

    where $p$ is ``parameter`` and $r$ is ``reference``. An order is a gap of at least 0. It
    gives two equal peaks fixed names, so that the first centre is the lower one in every result
    ([`ordered`][spectrafit_core.Relation.ordered]).

    Every step of a fit keeps the limits, and so do the bounds of both parameters. A solver
    fits the gap or the ratio in place of one of the two; results, ``params_history``
    and [`describe`][spectrafit_core.describe] speak of the two parameters
    all the same. Only ``FitResult.condition_number`` and
    ``FitResult.gradient_norm_history`` are those of the variables the solver used.

    Attributes:
        kind (Literal["gap", "ratio"]): What is limited.
        parameter (str): ``"node_id.param_name"``, or the name of a shared parameter.
        reference (str): The parameter it is compared with, named the same way.
        min (float): The lower limit, 0 by default. ``-inf`` for none (a gap only), ``null`` in JSON.
        max (float): The upper limit, ``inf`` (none) by default, ``null`` in JSON.

    Note:
        Relations between more than two parameters form a chain or a tree. Refused are, before
        any curve is calculated: a parameter that does not exist, an order that contradicts itself
        (``a < b`` and ``b < a``), two relations between the same parameters, limits
        that leave no value, and a relation that no solver could keep together with the bounds of both
        parameters. The message names what to leave out. A fixed gap or ratio is a tie
        (``Parameter.expr``). ``solver="varpro"`` and ``"nnls"`` refuse a graph with relations.

        A start that breaks an order is sorted; any other start outside the limits is
        moved to the nearest one.

    Examples:
        >>> Relation.ordered("a.center", "b.center").model_dump()
        {'kind': 'gap', 'parameter': 'b.center', 'reference': 'a.center', 'min': 0.0, 'max': inf}
        >>> Relation.ratio("b.amplitude", "a.amplitude", 0.4, 0.6).holds(
        ...     {"a.amplitude": 2.0, "b.amplitude": 1.0}
        ... )
        True
    """

    kind: RelationKind
    parameter: str
    reference: str
    min: Annotated[float, _BOUND_JSON_SCHEMA] = 0.0
    max: Annotated[float, _BOUND_JSON_SCHEMA] = math.inf

    model_config = ConfigDict(extra="forbid")

    @field_validator("min", mode="before")
    @classmethod
    def _no_lower_limit(cls, value: object) -> object:
        return -math.inf if value is None else value

    @field_validator("max", mode="before")
    @classmethod
    def _no_upper_limit(cls, value: object) -> object:
        return math.inf if value is None else value

    @model_validator(mode="after")
    def _limits_leave_a_range(self) -> Self:
        if not self.min < self.max:
            msg = f"min ({self.min}) must be below max ({self.max}); a fixed value is a tie"
            raise ValueError(msg)
        if self.min == math.inf or self.max == -math.inf:
            msg = "there is no finite value between min and max"
            raise ValueError(msg)
        return self

    @classmethod
    def ordered(cls, lower: str, upper: str, gap: float = 0.0) -> Self:
        """The order ``lower <= upper``, or ``lower + gap <= upper``."""
        return cls(kind="gap", parameter=upper, reference=lower, min=gap)

    @classmethod
    def ratio(
        cls,
        parameter: str,
        reference: str,
        min: float = 0.0,
        max: float = math.inf,
    ) -> Self:
        """Limits on ``parameter / reference``."""
        return cls(kind="ratio", parameter=parameter, reference=reference, min=min, max=max)

    def value(self, values: Mapping[str, float]) -> float:
        """The gap or the ratio at ``values``, keyed like ``FitResult.parameters``."""
        return _measure(self.kind, values[self.parameter], values[self.reference])

    def holds(self, values: Mapping[str, float]) -> bool:
        """Whether ``values`` keep the limits, for example as the prior of a sampler."""
        return self.min <= self.value(values) <= self.max


class RelationResult(BaseModel):
    r"""A relation at the end of a fit, listed in ``FitResult.relations``.

    Attributes:
        kind (Literal["gap", "ratio"]): As in [`Relation`][spectrafit_core.Relation].
        parameter (str): As in the relation.
        reference (str): As in the relation.
        min (float | None): The lower limit, ``None`` for none.
        max (float | None): The upper limit, ``None`` for none.
        value (float | None): The fitted gap or ratio. ``None`` for a ratio to 0.
        stderr (float | None): Its standard error $\sqrt{J C J^\top}$ from the covariance $C$ of the
            parameters. ``None`` for an active relation, and where the errors it rests on
            are missing.
        active (Literal["lower", "upper"] | None): The limit the fit ended on. The two
            parameters then have standard errors that are conditional on it: the gap or ratio counts as known.

    """

    kind: RelationKind
    parameter: str
    reference: str
    min: float | None = None
    max: float | None = None
    value: float | None = None
    stderr: float | None = None
    active: Literal["lower", "upper"] | None = None

    model_config = ConfigDict(extra="forbid")
