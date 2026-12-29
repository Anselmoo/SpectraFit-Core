"""Operators: a convolution, or a background that follows the peaks, as part of a graph."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    field_validator,
)

from .models import check_parameter_names, check_shared_names, parameters_named
from .parameters import Parameter
from .wire import check_identifier


class Operator(BaseModel):
    r"""An operator on the summed curve of its inputs, listed in ``FitGraph.operators``.

    ``"broaden"`` convolves the sum with a kernel of area 1 and takes the place of its
    inputs in the model:

    $$y(x) = \sum_j w_j\, f(x - j\,\Delta x), \qquad \sum_j w_j = 1$$

    ``"shirley"`` and ``"tougaard"`` calculate the background of electrons that
    lost energy from the sum, and it is added to the model. With the energy loss
    $T = |x' - x|$ and the integral over all $x'$ of the data on the side of higher
    kinetic energy:

    $$B(x) = k \int f(x')\,dx' \qquad
      B(x) = \int \frac{b\,T}{(c + T^2)^2}\, f(x')\,dx'$$

    The step $\Delta x$ is that of the data, so the points of each dataset have to
    be equally spaced, and the peaks and the kernel have to be wider than it. Steps that
    differ by up to $5 \cdot 10^{-4}$ of their mean are taken. If every point lies
    within 1/256 of a step of the even grid through the first and the last one, as on an
    axis stored as ``float32``, a fit takes about 1.6 times as long. Otherwise every point has a sum of its own, which is
    much slower. Masked points count for the spacing, and
    a mask changes no value elsewhere. The inputs are evaluated also beyond the ends of
    the data, as far as the kernel reaches, and the table of a ``reference`` has to reach that
    far too. Every dataset is treated on its own.
    ``solver="varpro"`` refuses a graph with operators.

    A graph may nest at most 32 operators in a chain and read a curve in at most 1024 ways
    through its operators. The values that all operators read in one evaluation are limited
    too: 32 times those that the graph has at its data points (16 times if the points are
    equally spaced only within the tolerance), or 262,144 if that is more, and never more
    than 400 million on one dataset with those of the kernels of
    all datasets. A chain or ways beyond the limit raise a
    ``ValidationError`` when the graph is built, too many values a ``SpecError`` of kind
    ``invalid_operator`` in the fit or the evaluation. Each names the operator.

    An evaluation takes the step, the default window and the range of the integrals from the
    ``x`` it is given and not from an earlier fit. To get the fitted curve on a part of the
    data, evaluate it at all points of the dataset and cut the result.

    Attributes:
        id (str): Unique name, also among the nodes. The parameters are called
            ``"id.name"`` in ties and results.
        kind (str): ``"broaden"``, ``"shirley"`` or ``"tougaard"``.
        inputs (list[str]): The ids of nodes and other operators. A node with a
            ``dataset_index`` is refused, and a node can be the input of
            one ``"broaden"`` only.
        kernel (str | None): For ``"broaden"``: ``"gaussian"`` with the parameter
            ``sigma`` (the standard deviation), ``"lorentzian"`` with ``gamma`` (the half
            width at half maximum), ``"voigt"`` with both, or ``"tabulated"``.
        table (list[float] | None): The values of a tabulated kernel at equal
            steps: an odd number with the centre in the middle; the later ones shift to
            larger ``x``. They are divided by their sum.
        table_step (float | None): The step of ``table``. It must be that of the data.
        window (float | None): How far a kernel with parameters reaches to
            each side, in units of ``x``. The default is the length of the dataset, or
            $8\sigma$ for a Gaussian whose ``sigma`` is fixed or has finite bounds, if
            that is shorter. It stays the same during a fit. One below the step of the
            data is refused. The part of a Lorentzian
            beyond it is lost and the rest is scaled to area 1.
        energy_axis (str | None): For a background: ``"binding"`` when ``x`` is a binding
            energy, so that the background lies above a line, or ``"kinetic"`` when it
            lies below.
        parameters (dict[str, Parameter]): Those of the kernel, ``k`` for
            ``"shirley"``, ``b`` and ``c`` for ``"tougaard"``.
        shared (dict[str, str]): As ``ModelNodeSpec.shared``.

    Example:
        >>> resolution = Operator(
        ...     id="resolution",
        ...     kind="broaden",
        ...     inputs=["line"],
        ...     kernel="gaussian",
        ...     parameters={"sigma": Parameter(value=0.2, vary=False)},
        ... )

    """

    id: str
    kind: Literal["broaden", "shirley", "tougaard"]
    inputs: list[str]
    kernel: Literal["gaussian", "lorentzian", "voigt", "tabulated"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    table: list[float] | None = Field(default=None, exclude_if=lambda value: value is None)
    table_step: float | None = Field(default=None, exclude_if=lambda value: value is None)
    window: float | None = Field(default=None, exclude_if=lambda value: value is None)
    energy_axis: Literal["kinetic", "binding"] | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    parameters: dict[str, Parameter] = Field(default_factory=dict)
    shared: dict[str, str] = Field(default_factory=dict, exclude_if=lambda names: not names)

    model_config = ConfigDict(extra="forbid")

    @field_validator("id")
    @classmethod
    def _id_is_identifier(cls, value: str) -> str:
        return check_identifier(value, "operator id")

    @field_validator("table", "table_step", "window")
    @classmethod
    def _numbers_are_finite(
        cls,
        value: list[float] | float | None,
        info: ValidationInfo,
    ) -> list[float] | float | None:
        """Refuse what JSON cannot hold here, where the operator still has its name."""
        name = f"{info.data.get('id', 'operator')}.{info.field_name}"
        numbers = value if isinstance(value, list) else [value]
        for number in numbers:
            if number is not None and not math.isfinite(number):
                msg = f"{name} must be finite, got {number}"
                raise ValueError(msg)
        return value

    @field_validator("parameters", mode="wrap")
    @classmethod
    def _refused_parameters_name_the_operator(
        cls,
        value: object,
        handler: ValidatorFunctionWrapHandler,
        info: ValidationInfo,
    ) -> dict[str, Parameter]:
        return parameters_named(value, handler, info)

    @field_validator("parameters")
    @classmethod
    def _parameter_names_are_identifiers(cls, value: dict[str, Parameter]) -> dict[str, Parameter]:
        return check_parameter_names(value)

    @field_validator("shared")
    @classmethod
    def _shared_names_are_identifiers(cls, value: dict[str, str]) -> dict[str, str]:
        return check_shared_names(value)
