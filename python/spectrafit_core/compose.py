"""``compose()`` DSL — sugar for building [`FitGraph`][spectrafit_core.FitGraph].

The [`FitGraph`][spectrafit_core.FitGraph] Pydantic contract is unchanged. This module adds two
layers on top of it:

* **Factory functions** per canonical [`ModelType`][spectrafit_core.ModelType] member
  ([`gaussian`][spectrafit_core.compose.gaussian],
  [`lorentzian`][spectrafit_core.compose.lorentzian],
  [`voigt`][spectrafit_core.compose.voigt], …) that take the model's
  parameters as keyword arguments and return a ready-to-use
  [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec]. Bounds and other
  [`Parameter`][spectrafit_core.Parameter] fields propagate
  via the ``<param>_<field>=`` convention (e.g. ``amplitude_min=0.0``).

  For the ``amplitude / center / sigma`` family — the dominant spectral
  convention — three single-letter shorthands are also accepted:


  | Shorthand  | Canonical     |
  |------------|---------------|
  | ``a``      | ``amplitude`` |
  | ``c``      | ``center``    |
  | ``s``      | ``sigma``     |


  Bound kwargs follow the same shorthand: ``a_min=`` is equivalent to
  ``amplitude_min=``. The shorthand is only accepted on models that actually
  have those canonical params; on e.g. [`constant`][spectrafit_core.compose.constant] (whose only
  parameter is ``c``), ``c=...``
  is itself the canonical kwarg and is **not** treated as a shorthand for
  ``center``.

* [`compose`][spectrafit_core.compose] + [`ComposeBuilder`][spectrafit_core.ComposeBuilder] — a
  chainable helper that gathers
  a list of nodes and optional [`ExprEdge`][spectrafit_core.ExprEdge] constraints, then builds a
  [`FitGraph`][spectrafit_core.FitGraph].  The builder is also iterable, so existing
  ``FitGraph(nodes=[…])`` call-sites work unchanged when fed
  ``compose([…])`` directly.

The output is **byte-identical** to a hand-rolled [`FitGraph`][spectrafit_core.FitGraph]:
``compose(...).build().model_dump_json() == handrolled.model_dump_json()``.
This is asserted in ``tests/test_compose_dsl.py`` for every
[`ModelType`][spectrafit_core.ModelType] member.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from itertools import pairwise
from typing import Final, override

from pydantic import BaseModel, ConfigDict, field_validator

from .exceptions import SpecificationError
from .graph import ExprEdge, FitGraph
from .models import (
    CANONICAL_PARAMS,
    MOST_SPECIES,
    ModelNodeSpec,
    ModelType,
    ReferenceTable,
    bspline_names,
    chebyshev_names,
    kinetic_names,
    kinetic_ode_names,
)
from .parameters import Parameter
from .wire import INPUT_SCHEMA_VERSION, check_schema_version

# Every factory kwarg value feeds exactly one ``Parameter`` field: ``value`` /
# ``min`` / ``max`` / ``scale`` take ``float`` (``min``/``max`` also accept
# ``str``/``None`` via their before-validators), ``vary`` takes ``bool``, and
# ``expr`` takes ``str | None``.  This union is the envelope of all of those;
# ``int`` is included because the numeric fields accept plain int literals
# (``gaussian("g", center=0)``) — pydantic coerces int→float. Validation to
# the exact per-field type happens in ``Parameter``.
type ParamKwarg = float | int | bool | str | None

__all__ = [
    "ComposeBuilder",
    "arctan_step",
    "asym_ir",
    "breit_wigner",
    "bspline",
    "cauchy_dispersion",
    "chebyshev",
    "compose",
    "constant",
    "doniach_sunjic",
    "double_exponential",
    "erfc_step",
    "exp_conv_exp",
    "exp_conv_exp_step",
    "exp_gaussian",
    "exp_gaussian_left",
    "exp_gaussian_step",
    "exp_over_linear",
    "fano",
    "gaussian",
    "gaussian2d",
    "gaussian2d_corr",
    "generalised_logistic",
    "harmonic_ir",
    "hill",
    "irf_exp",
    "kinetic_ode",
    "kinetic_species",
    "kww",
    "linear",
    "log_normal",
    "logarithmic",
    "lorentzian",
    "mgh09_rational",
    "moffat",
    "pci_approx",
    "pearson7",
    "poly2d",
    "polynomial2",
    "power_law_offset",
    "power_saturation",
    "pseudo_voigt",
    "quadratic",
    "rational_cubic",
    "reference",
    "saturating_exponential",
    "sinusoid",
    "skewed_gaussian",
    "split_gaussian",
    "split_pearson7",
    "students_t",
    "tanh_step",
    "tauc",
    "true_voigt",
    "voigt",
]


_SHORTHAND: Final[dict[str, str]] = {
    "a": "amplitude",
    "c": "center",
    "s": "sigma",
}
"""Shorthand: only ever maps these three letters to these three canonical names.
Restricted on purpose — on a model like ``constant`` (``c`` is canonical) the
user-facing ``c=...`` is itself canonical, not a shorthand for ``center``.
"""

_PARAM_FIELD_SUFFIXES: Final[tuple[str, ...]] = ("min", "max", "vary", "expr", "scale")
"""Allowed Parameter field suffixes on a kwarg like ``amplitude_min=0.0``.
"""


# --------------------------------------------------------------------------- #
# Core builder used by every factory
# --------------------------------------------------------------------------- #
_MODEL_CONSTANTS: Final[dict[ModelType, tuple[str, ...]]] = {
    ModelType.POLYNOMIAL2: ("x0",),
    ModelType.POLY2D: ("x_min", "x_max", "y_min", "y_max"),
    ModelType.KINETIC_ODE: ("rtol", "atol"),
}
"""Parameters no fit may vary. A factory sets them fixed, and the engine refuses a free one."""


_DOMAINS: Final[dict[tuple[ModelType, str], tuple[float, float]]] = {
    (ModelType.GAUSSIAN2D_CORR, "rho"): (-1.0 + 1e-6, 1.0 - 1e-6),
}
"""Bounds a factory sets on each side the caller leaves open: beyond them the model does not exist.
The global search of the engine stays inside the same ones.
"""


def _build_node(
    *,
    model_type: ModelType,
    node_id: str,
    user_kwargs: dict[str, ParamKwarg],
    dataset_index: int | None = None,
    table: ReferenceTable | None = None,
    names: tuple[str, ...] | None = None,
    constants: Mapping[str, float] | None = None,
) -> ModelNodeSpec:
    """Translate user kwargs into a [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec].

    Args:
        model_type (ModelType): The canonical [`ModelType`][spectrafit_core.ModelType] member for
            this node.
        node_id (str): Unique identifier for the node inside its graph.
        user_kwargs (dict[str, ParamKwarg]): All keyword arguments passed to
            the factory.  Each is either a canonical parameter name (or its
            accepted shorthand) giving an initial *value*, or a
            ``<param>_<field>`` form (e.g. ``"amplitude_min"``) populating the
            matching [`Parameter`][spectrafit_core.Parameter] field.  Shorthand suffix kwargs
            (``a_min``) are translated the same way as their leading-name
            counterparts.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec].
        table (ReferenceTable | None): Forwarded to
            [`ModelNodeSpec.table`][spectrafit_core.ModelNodeSpec].
        names (tuple[str, ...] | None): The parameters of a model whose number of them
            is not fixed. One without a value starts at 0.
        constants (Mapping[str, float] | None): The values of those that are constants
            of the model.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec].

    Raises:
        TypeError: If a required parameter has no value, or if any kwarg does
            not map to a canonical parameter / accepted suffix.
        ValueError: If a start value lies beyond a bound of the model that the caller left open.
    """
    constants = constants or {}
    canonical = CANONICAL_PARAMS[model_type] if names is None else names
    settable = tuple(name for name in canonical if name not in constants)
    shorthand = {sh: full for sh, full in _SHORTHAND.items() if full in settable}

    # Buckets per canonical param: {name -> {"value"|"min"|"max"|...: kwarg}}
    buckets: dict[str, dict[str, ParamKwarg]] = {name: {} for name in canonical}

    for key, value in user_kwargs.items():
        target_name, field = _resolve_kwarg(key, settable, shorthand)
        # ``_resolve_kwarg`` only returns names already in ``canonical``, so
        # ``target_name`` is always a valid bucket key here.
        if field in buckets[target_name]:
            msg = (
                f"{model_type.value}: duplicate value for "
                f"{target_name!r} (field {field!r}) via {key!r}"
            )
            raise TypeError(msg)
        buckets[target_name][field] = value

    parameters: dict[str, Parameter] = {}
    for name in canonical:
        if name in constants:
            parameters[name] = Parameter(value=constants[name], vary=False)
            continue
        fields = buckets[name]
        if names is not None:
            fields.setdefault("value", 0.0)
        if "value" not in fields:
            raise TypeError(_missing(model_type, name, tied="expr" in fields))
        if name in _MODEL_CONSTANTS.get(model_type, ()):
            fields.setdefault("vary", False)
        bounds = _DOMAINS.get((model_type, name))
        if bounds is not None and "expr" not in fields:
            _check_start(model_type, name, fields, bounds)
            fields = {"min": bounds[0], "max": bounds[1], **fields}
        # ``model_validate`` (not ``Parameter(**fields)``): which Parameter
        # field each ParamKwarg lands in is only known at runtime, so the
        # mapping is validated as a whole — same pydantic validation pipeline,
        # same ValidationErrors, and no per-field static-assignability claim.
        parameters[name] = Parameter.model_validate(fields)

    return ModelNodeSpec(
        id=node_id,
        model_type=model_type,
        parameters=parameters,
        dataset_index=dataset_index,
        table=table,
    )


def _check_start(
    model_type: ModelType,
    name: str,
    fields: dict[str, ParamKwarg],
    bounds: tuple[float, float],
) -> None:
    """Refuse a start value beyond a bound of ``_DOMAINS`` that the caller left open.

    Raises:
        ValueError: If the value lies beyond it, with parameter, value and bounds in the message.
    """
    value = fields["value"]
    if not isinstance(value, int | float):
        return  # left to the validation of `Parameter`
    low, high = bounds
    if ("min" not in fields and value < low) or ("max" not in fields and value > high):
        msg = f"{model_type.value}: {name!r} = {value} is outside its domain, {low} to {high}"
        raise ValueError(msg)


def _resolve_kwarg(
    key: str,
    canonical: tuple[str, ...],
    shorthand: dict[str, str],
) -> tuple[str, str]:
    """Map a user kwarg to ``(canonical_param_name, parameter_field)``.

    Returns ``(param, "value")`` for a leading-name kwarg and ``(param, field)``
    where ``field`` is one of ``min``, ``max``, ``vary``, ``expr``, ``scale``
    when the kwarg ends in ``_<field>``.

    Raises:
        TypeError: If the kwarg cannot be matched to any canonical name or
            shorthand, with or without a suffix.
    """
    # 1) Exact canonical name — value
    if key in canonical:
        return key, "value"
    # 2) Shorthand a/c/s — value
    if key in shorthand:
        return shorthand[key], "value"
    # 3) Suffix form: <name>_<field>
    for suffix in _PARAM_FIELD_SUFFIXES:
        tail = f"_{suffix}"
        if key.endswith(tail):
            head = key[: -len(tail)]
            if head in canonical:
                return head, suffix
            if head in shorthand:
                return shorthand[head], suffix
    msg = (
        f"unexpected keyword {key!r}; expected one of {canonical} "
        f"(or {tuple(shorthand)}) optionally suffixed with "
        f"{_PARAM_FIELD_SUFFIXES}"
    )
    raise TypeError(msg)


# --------------------------------------------------------------------------- #
# Public factories — one per ModelType member
# --------------------------------------------------------------------------- #
def gaussian(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a Gaussian peak node.

    $$
    A \exp\left(-\frac{1}{2}\left(\frac{x-c}{\sigma}\right)^2\right)
    $$

    Required params: ``amplitude`` (or ``a``), ``center`` (or ``c``),
    ``sigma`` (or ``s``).  Bound suffixes (``a_min=``, ``sigma_max=``, …)
    propagate to the underlying [`Parameter`][spectrafit_core.Parameter].

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.GAUSSIAN,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def gaussian2d(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    """Build a 2-D Gaussian node.

    Required params: ``amplitude``, ``center_x``, ``center_y``, ``sigma_x``,
    ``sigma_y``.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center_x``,
            ``center_y``, ``sigma_x``, ``sigma_y``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.GAUSSIAN2D,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def lorentzian(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a Lorentzian peak node.

    $$
    \frac{A}{1 + \left(\frac{x-c}{\sigma}\right)^2}
    $$

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.LORENTZIAN,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def voigt(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    """Build a Voigt node: the pseudo-Voigt formula, with ``fraction`` not cut to 0 to 1.

    Required params: ``amplitude``, ``center``, ``sigma``, ``fraction``.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``,
            ``fraction``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.VOIGT,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def constant(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    """Build a constant background node.

    Required param: ``c`` (the constant value).  Note ``c`` here is the
    canonical param name, *not* a shorthand for ``center``.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``c``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``c_min=0.0``).

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.CONSTANT,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def linear(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a linear background node.

    $$
    \text{slope} \cdot x + \text{intercept}
    $$

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``slope``, ``intercept``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``slope_min=0.0``).

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.LINEAR,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def quadratic(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a quadratic bowl node.

    $$
    A (x-c)^2 + \text{offset}
    $$

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``offset``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.QUADRATIC,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def polynomial2(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a quadratic background node in coefficient form.

    $$
    c_0 + c_1 (x - x_0) + c_2 (x - x_0)^2
    $$

    The model is linear in $c_0$, $c_1$ and $c_2$, so all three stay determined when
    the curvature is 0. In [`quadratic`][spectrafit_core.compose.quadratic] the vertex
    has no effect there.

    $x_0$ is a constant: the node fixes it, it has no default, and a fit refuses a
    free or tied one, because a shift of $x_0$ is the same as a change of $c_0$ and
    $c_1$. Choose the middle of the axis. Far from the data the coefficients are
    almost completely correlated.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``c0``, ``c1``, ``c2``, ``x0``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``c0_min=0.0``).

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted suffix).
    """
    return _build_node(
        model_type=ModelType.POLYNOMIAL2,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def chebyshev(
    id: str,
    *,
    order: int,
    x_min: float,
    x_max: float,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a background node that is a Chebyshev series.

    $$
    \sum_{k=0}^{n} c_k T_k(u), \qquad u = \frac{2x - x_{\min} - x_{\max}}{x_{\max} - x_{\min}}
    $$

    The model is linear in every coefficient. Unlike the powers of $x$ its terms are
    almost independent of each other when the domain is that of the data, so that an order of 10 is no
    problem. The domain is fixed: take the ends of the axis. Outside it the polynomial
    goes on and grows fast.

    $c_0$ is a constant offset. A ``constant`` node beside this one cannot be told from it.

    Args:
        id (str): Unique node identifier within the graph.
        order (int): The order $n$ of the last term; the series has ``order + 1`` coefficients,
            ``c0`` to ``c<order>``.
        x_min (float): Start of the domain.
        x_max (float): End of the domain.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Values of the coefficients ``c0``, ``c1``, …; one that is left
            out starts at 0. Each name also accepts a ``<param>_min`` / ``_max`` /
            ``_vary`` / ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``c0_min=0.0``).

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a kwarg is no coefficient of this order.
        ValueError: If the order is negative or the domain has no length.

    Examples:
        >>> node = chebyshev("bg", order=2, x_min=0.0, x_max=10.0, c0=1.5)
        >>> [f"{name}={p.value}" for name, p in node.parameters.items()]
        ['c0=1.5', 'c1=0.0', 'c2=0.0', 'x_min=0.0', 'x_max=10.0']
    """
    if order < 0:
        msg = f"chebyshev: the order must not be negative, got {order}"
        raise ValueError(msg)
    _check_increasing("chebyshev: x_min and x_max", (x_min, x_max))
    return _build_node(
        model_type=ModelType.CHEBYSHEV,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
        names=chebyshev_names(order + 1),
        constants={"x_min": x_min, "x_max": x_max},
    )


def bspline(
    id: str,
    *,
    knots: Sequence[float],
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a background node that is a cubic spline with fixed knots.

    $$
    \sum_i c_i B_i(x)
    $$

    The $B_i$ are the cubic B-splines on the knots, of which the first and the last count
    four times. They add up to 1 everywhere, and each is 0 outside of four
    neighbouring intervals. The model is linear in every coefficient. Outside
    the knots the cubic of the first or last interval goes on, as in
    ``scipy.interpolate.BSpline``.

    Every interval between two knots needs data. A ``constant`` or ``linear`` node beside this
    one cannot be told from it, and knots closer to each other than the width of a peak
    let the spline take the peak over.

    Args:
        id (str): Unique node identifier within the graph.
        knots (Sequence[float]): The positions of the knots, increasing, at least two: the
            ends of the axis and those between. ``m`` knots give the ``m + 2`` coefficients ``c0``,
            ``c1``, ….
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Values of the coefficients; one that is left out starts at 0. Each
            name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` / ``_expr`` /
            ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``c0_min=0.0``).

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a kwarg is no coefficient of this spline.
        ValueError: If there are fewer than two knots or they do not increase.

    Examples:
        >>> node = bspline("bg", knots=[0.0, 5.0, 10.0], c0=1.5)
        >>> " ".join(node.parameters)
        'c0 c1 c2 c3 c4 t0 t1 t2'
    """
    positions = [float(knot) for knot in knots]
    if len(positions) < 2:
        msg = f"bspline: needs two knots or more, got {len(positions)}"
        raise ValueError(msg)
    _check_increasing("bspline: the knots", positions)
    return _build_node(
        model_type=ModelType.BSPLINE,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
        names=bspline_names(len(positions)),
        constants={f"t{j}": knot for j, knot in enumerate(positions)},
    )


def poly2d(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a background node that is a cubic polynomial surface in two coordinates.

    $$
    \sum_{i+j \le 3} c_{ij} T_i(u) T_j(v), \qquad
    u = \frac{2x - x_{\min} - x_{\max}}{x_{\max} - x_{\min}}, \quad
    v = \frac{2y - y_{\min} - y_{\max}}{y_{\max} - y_{\min}}
    $$

    The $T_i$ are Chebyshev polynomials. Every polynomial of total order 3 has this form,
    and its terms are almost independent of each other when the rectangle is that of the data. For a
    lower order fix the coefficients above it at 0. The page of the models has
    the change of the coefficients from a surface in powers.

    The rectangle is constant: the node fixes its sides, they have no default, and a fit refuses
    a free or tied one.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``c_0_0``, ``c_1_0``, ``c_0_1``,
            ``c_2_0``, ``c_1_1``, ``c_0_2``, ``c_3_0``, ``c_2_1``, ``c_1_2``, ``c_0_3``, the
            coefficient ``c_i_j`` belonging to $T_i(u) T_j(v)$, and for ``x_min``,
            ``x_max``, ``y_min``, ``y_max``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``c_0_0_min=0.0``).

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted suffix).
    """
    return _build_node(
        model_type=ModelType.POLY2D,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def _check_increasing(what: str, values: Sequence[float]) -> None:
    """Refuse ``values`` that do not increase, or with a step that is not finite.

    Raises:
        ValueError: With ``what`` and the first two values out of order.
    """
    for before, after in pairwise(values):
        if not 0.0 < after - before < math.inf:
            msg = f"{what} must increase, got {before} before {after}"
            raise ValueError(msg)


def arctan_step(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build an arctan edge node.

    $$
    A \left(\frac{1}{2} + \frac{1}{\pi} \arctan\left(\frac{x-c}{\sigma}\right)\right)
    $$

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.ARCTAN_STEP,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def tanh_step(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a tanh edge node.

    $$
    \frac{A}{2} \left(1 + \tanh\left(\frac{x-c}{\sigma}\right)\right)
    $$

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.TANH_STEP,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def erfc_step(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build an erfc edge node.

    $$
    \frac{A}{2} \operatorname{erfc}\left(\frac{x-c}{\sigma\sqrt{2}}\right)
    $$

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.ERFC_STEP,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def pseudo_voigt(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a pseudo-Voigt node.

    $$
    \eta \cdot L + (1-\eta) \cdot G, \quad \eta = \text{fraction}
    $$

    The curve takes a ``fraction`` below 0 as 0 and one above 1 as 1, while a fit without bounds can report a
    value outside. Give ``fraction_min=0.0, fraction_max=1.0`` to keep it inside.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``,
            ``fraction``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.PSEUDO_VOIGT,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def fano(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a Fano resonance node.

    $$
    A \frac{(q+\epsilon)^2}{1+\epsilon^2}, \quad \epsilon = \frac{x-c}{\gamma}
    $$

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``gamma``,
            ``q``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.FANO,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def double_exponential(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a bi-exponential decay node.

    $$
    A_1 \exp(-\lambda_1 x) + A_2 \exp(-\lambda_2 x)
    $$

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``A1``, ``lam1``, ``A2``, ``lam2``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``A1_min=0.0``).

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.DOUBLE_EXPONENTIAL,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def true_voigt(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a true Voigt (Faddeeva) node.

    Combines a Gaussian $\sigma$ with a Lorentzian $\gamma$. The curve depends on the absolute value of
    $\gamma$. Give ``gamma_min=0.0``: without it a fit of a nearly Gaussian line can stop at the kink at 0 with
    ``success=False`` and no standard errors.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``,
            ``gamma``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.TRUE_VOIGT,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def skewed_gaussian(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a skewed Gaussian node ($\gamma$ = skew).

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``,
            ``gamma``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.SKEWED_GAUSSIAN,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def exp_gaussian(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    """Build an exponentially-modified Gaussian (EMG) node.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``,
            ``gamma``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.EXP_GAUSSIAN,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def doniach_sunjic(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a Doniach–Šunjić node ($\gamma$ = asymmetry).

    With $\gamma > 0$ the heavier tail lies at low $x$, below the centre: the side of the losses on a
    kinetic-energy axis. On a binding-energy axis, mirror the axis.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``,
            ``gamma``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.DONIACH,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def log_normal(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a log-normal peak node.

    $$
    A \exp\left(-\frac{(\ln(x/c))^2}{2\sigma^2}\right)
    $$

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.LOG_NORMAL,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def pearson7(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    """Build a Pearson VII node (shape exponent ``m``).

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``,
            ``m``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.PEARSON7,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def split_gaussian(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a split-$\sigma$ asymmetric Gaussian node (``sigma_l``, ``sigma_r``).

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma_l``,
            ``sigma_r``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.SPLIT_GAUSSIAN,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def moffat(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a Moffat node.

    $$
    \frac{A}{\left(\left(\frac{x-c}{\sigma}\right)^2+1\right)^\beta}
    $$

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``,
            ``beta``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.MOFFAT,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def students_t(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    """Build a Student's-t node (degrees-of-freedom ``nu``).

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``,
            ``nu``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.STUDENTS_T,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def split_pearson7(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    """Build a split Pearson VII node (split width + exponent each side).

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma_l``,
            ``sigma_r``, ``m_l``, ``m_r``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.SPLIT_PEARSON7,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def breit_wigner(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    """Build a Breit-Wigner-Fano node.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``,
            ``q``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.BREIT_WIGNER,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def asym_ir(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    """Build an asymmetric IR band node (sigmoid asymmetry ``k``).

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``,
            ``k``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.ASYM_IR,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def harmonic_ir(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    """Build a harmonic-oscillator IR band node.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.HARMONIC_IR,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def tauc(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    """Build a Tauc band-gap edge node (``e_gap``, ``exponent``).

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``e_gap``, ``exponent``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.TAUC,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def cauchy_dispersion(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a Cauchy dispersion node.

    $$
    a + \frac{b}{x^2} + \frac{c}{x^4}
    $$

    Note ``a``, ``b``, ``c`` here are the **canonical** Cauchy coefficients,
    not the ``a``/``c`` shorthand (the shorthand only applies to models that
    carry ``amplitude``/``center``/``sigma``).

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``a``, ``b``, ``c``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``a_min=0.0``).

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.CAUCHY_DISPERSION,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def kww(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a KWW stretched-exponential node.

    $$
    A \exp\left(-(x/\tau)^\beta\right)
    $$

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``tau``, ``beta``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.KWW,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def saturating_exponential(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a saturating-exponential node (BoxBOD).

    $$
    \text{amplitude} \left(1 - \exp(-\text{rate} \cdot x)\right)
    $$

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``rate``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.SATURATING_EXPONENTIAL,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def power_saturation(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a power-saturation node (Misra1b).

    $$
    \text{amplitude} \left(1 - \left(1 + \frac{\text{rate} \cdot x}{2}\right)^{-2}\right)
    $$

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``rate``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.POWER_SATURATION,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def power_law_offset(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    """Build a power-law-with-offset node (``amplitude``, ``offset``, ``shape``).

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``offset``, ``shape``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.POWER_LAW_OFFSET,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def mgh09_rational(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    """Build an MGH09 rational node.

    Parameters are ``amplitude``, ``num_lin``, ``den_lin``, and ``den_const``.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``num_lin``, ``den_lin``,
            ``den_const``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.MGH09_RATIONAL,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def rational_cubic(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a rational cubic node (``a0``-``a3`` over ``b1``-``b3``).

    $$
    \frac{a_0 + a_1 x + a_2 x^2 + a_3 x^3}{1 + b_1 x + b_2 x^2 + b_3 x^3}
    $$

    A lower-order rational is this node with the unused coefficients held
    fixed at zero, so a quadratic/quadratic model fixes ``a3`` and ``b3``.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``a0``, ``a1``, ``a2``, ``a3``, ``b1``,
            ``b2``, ``b3``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``a0_min=0.0``).

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.RATIONAL_CUBIC,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def generalised_logistic(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a generalised-logistic node.

    $$
    \frac{\text{amplitude}}{\left(1 + \exp(\text{shift} - \text{rate} \cdot x)\right)
    ^{1/\text{shape}}}
    $$

    Holding ``shape`` fixed at 1 gives the plain logistic.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``shift``, ``rate``,
            ``shape``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.GENERALISED_LOGISTIC,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def exp_over_linear(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build an exponential-over-line node (``rate``, ``lin_const``, ``lin_slope``).

    $$
    \frac{\exp(-\text{rate} \cdot x)}{\text{lin\_const} + \text{lin\_slope} \cdot x}
    $$

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``rate``, ``lin_const``, ``lin_slope``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``rate_min=0.0``).

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.EXP_OVER_LINEAR,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def pci_approx(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a node for a line after post-collision interaction.

    $$
    \frac{A}{\sigma}\,\frac{S}{\sinh(\pi S)}\,\frac{e^{2 S \arctan u}}{1 + u^2},
    \qquad u = \frac{x - c}{\sigma}
    $$

    ``amplitude`` is the area for every asymmetry $S$ (``asymmetry``) and ``center`` the
    position of the undisturbed level; the maximum is at $c + S\sigma$. A positive $S$ moves the
    line to high $x$, and at $S = 0$ it is a Lorentzian of half width $\sigma$. The form holds
    for lines well above their threshold.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``,
            ``asymmetry``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.PCI_APPROX,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def exp_conv_exp(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a node for two convolved exponential decays.

    $$
    A\,\frac{\lambda_1 \lambda_2}{\lambda_2 - \lambda_1}
    \left(e^{-\lambda_1 u} - e^{-\lambda_2 u}\right), \qquad u = x - c \ge 0
    $$

    The curve is 0 before ``center``, which is the onset and not the maximum. ``amplitude`` is the
    area. Exchanging ``lam1`` and ``lam2`` gives the same curve, so start them apart; equal rates
    are allowed.

    The rates of a decay are positive, but no bound is set: with a negative rate the same formula is
    a curve that grows without limit. Set ``lam1_min=0.0`` and ``lam2_min=0.0`` to rule that out.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``lam1``,
            ``lam2``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.EXP_CONV_EXP,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def exp_gaussian_left(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build an exponentially-modified Gaussian node with its tail to low $x$.

    The mirror image of [`exp_gaussian`][spectrafit_core.compose.exp_gaussian] at ``center``:

    $$
    A\,\frac{\gamma}{2}\,\exp\!\left(\gamma (x - c) + \frac{\gamma^2\sigma^2}{2}\right)
    \mathrm{erfc}\!\left(\frac{x - c + \gamma\sigma^2}{\sigma\sqrt{2}}\right)
    $$

    ``amplitude`` is the area and ``gamma`` the rate of the exponential.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``,
            ``gamma``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.EXP_GAUSSIAN_LEFT,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def irf_exp(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build an exponential decay behind a Gaussian instrument response.

    $$
    \frac{A}{2}\,\exp\!\left(\frac{\sigma^2}{2\tau^2} - \frac{t - t_0}{\tau}\right)
    \mathrm{erfc}\!\left(\frac{\sigma/\tau - (t - t_0)/\sigma}{\sqrt{2}}\right)
    $$

    ``amplitude`` is the height of the decay at its start before the convolution, ``center`` the
    time zero $t_0$, ``sigma`` the standard deviation of the response and ``tau`` the
    lifetime. With ``sigma`` 0 it is the bare decay from $t_0$ on.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``,
            ``tau``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.IRF_EXP,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def _stated_names(params: Mapping[str, ParamKwarg]) -> set[str]:
    """The parameters that ``params`` names, and an amplitude of every species that one of them names.

    A species that only a rate or a population names then lacks a value for its amplitude.
    """
    fields = "|".join(_PARAM_FIELD_SUFFIXES)
    stated = {re.sub(rf"_({fields})$", "", key) for key in params}
    numbers = [int(i) for key in stated for i in re.findall(r"(?<=_)[0-9]+(?=_|$)", key)]
    named = [f"amplitude_{i}" for i in range(1 + max(numbers, default=0))]
    return {*stated, *named[:MOST_SPECIES]}


def _with_populations(
    params: Mapping[str, ParamKwarg],
    names: tuple[str, ...],
) -> dict[str, ParamKwarg]:
    """``params`` with the populations it leaves out: 1 for the first species, 0 for the others, all held."""
    given = dict(params)
    for i, name in enumerate(n for n in names if n.startswith("population_")):
        given.setdefault(name, 1.0 if i == 0 else 0.0)
        given.setdefault(f"{name}_vary", False)  # noqa: FBT003
    return given


def _check_all_given(
    model_type: ModelType,
    given: Mapping[str, ParamKwarg],
    names: tuple[str, ...],
) -> None:
    """Raise a ``TypeError`` for the first of ``names`` without a value in ``given``."""
    shorthand = {full: short for short, full in _SHORTHAND.items()}
    for name in names:
        if name not in given and shorthand.get(name) not in given:
            raise TypeError(_missing(model_type, name, tied=f"{name}_expr" in given))


def _missing(model_type: ModelType, name: str, *, tied: bool) -> str:
    """The message for a parameter without a value; one with a tie needs a value too."""
    message = f"{model_type.value}: missing required parameter {name!r}"
    if not tied:
        return message
    return f"{message}: a tie needs a start value too, for example {name}=1.0 next to {name}_expr"


def kinetic_species(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a node of species that turn into each other, behind a Gaussian instrument response.

    $$
    \sum_i A_i\,(n_i \otimes N_\sigma)(t - t_0), \qquad \frac{\mathrm{d}n}{\mathrm{d}t} = K n
    $$

    The names of the rates state the scheme. The species are counted from 0: ``k_0_1`` is the step from
    species 0 to species 1 and ``k_1`` the one from species 1 out of the scheme. ``amplitude_<i>`` is the signal
    of a species per unit of its population, ``population_<i>`` its population at time zero,
    ``center`` the time zero $t_0$ and ``sigma`` the standard deviation of the response, 0 for none.
    Without a response the signal is 0 before $t_0$ and $\sum_i A_i n_i(0)$ at it, so data may start at time zero.

    Without a value ``population_0`` is 1 and the others are 0. All are fixed unless you free
    them with ``population_<i>_vary=True``: free amplitudes and free populations cannot be
    told apart.

    Rates for which the populations are no sum of real decays are refused with the kind
    ``kinetic_not_diagonalisable`` of `SpecError`: the same rate twice
    in a row, or a loop that oscillates.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Keyword values for ``amplitude_<i>`` of every species, for the rates and for
            ``center`` and ``sigma``, all required, and for ``population_<i>``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``k_0_1_min=0.0``).

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg is no parameter of the scheme.

    Examples:
        >>> node = kinetic_species(
        ...     "s", amplitude_0=1.0, amplitude_1=0.4, k_0_1=2.0, k_1=0.1, center=0.0, sigma=0.05
        ... )
        >>> [name for name, p in node.parameters.items() if p.vary]
        ['amplitude_0', 'amplitude_1', 'k_0_1', 'k_1', 'center', 'sigma']
    """
    names = kinetic_names(_stated_names(params))
    given = _with_populations(params, names)
    _check_all_given(ModelType.KINETIC_SPECIES, given, names)
    return _build_node(
        model_type=ModelType.KINETIC_SPECIES,
        node_id=id,
        user_kwargs=given,
        dataset_index=dataset_index,
        names=names,
    )


def kinetic_ode(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a node of species that react with each other, from the numerical solution of their rate equations.

    $$
    \sum_i A_i\,n_i(t - t_0), \qquad
    \frac{\mathrm{d}n}{\mathrm{d}t} = \sum_r (\nu^\mathrm{out}_r - \nu^\mathrm{in}_r)\,k_r \prod_{i \in r} n_i
    $$

    Use it where [`kinetic_species`][spectrafit_core.compose.kinetic_species] does not reach: for a reaction of
    second or third order, and for steps of one species whose rates that model refuses. The
    fit takes its derivatives from the variational equations, which are integrated with the populations.

    The solver of the equations is in no wheel. A fit or an evaluation without it raises a
    `SpecError` of the kind ``feature_not_built``. Build the package from source with
    the cargo feature ``ode``.

    The names of the rate constants state the reactions. The species are counted from 0. ``k_0_1`` is the step from
    species 0 to species 1 and ``k_1`` the one from species 1 out of the scheme. A reaction of
    several species has a ``to`` between what it takes and what it gives, each side in ascending order:
    ``k_0_0_to_1`` for two of species 0 that give one of species 1, ``k_0_1_to`` for two that vanish
    together, ``k_1_1_to_1_2`` for a step that one species makes when it meets its like. Three on a side is the most.
    The speed of a reaction is $k$ times the product of what it takes, so ``k_0_0_to_1`` removes $2 k n_0^2$ of species 0.

    ``amplitude_<i>`` is the signal of a species per unit of its population, ``population_<i>`` its
    population at time zero, and ``center`` the time zero $t_0$. The signal is 0 before $t_0$ and
    $\sum_i A_i n_i(0)$ at it, so data may start at time zero. For an instrument response put a
    ``broaden`` operator on the node and hold ``center`` on a point of the data.

    Without a value ``population_0`` is 1 and the others are 0. All are fixed unless you free them with
    ``population_<i>_vary=True``.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Keyword values for ``amplitude_<i>`` of every species, for the rate constants and for
            ``center``, all required, for ``population_<i>``, and for the tolerances of the solver
            ``rtol`` ($10^{-10}$ without a value) and ``atol``, in the unit of a population (without
            a value ``rtol`` times $10^{-3}$ times the largest starting population). No fit varies the tolerances.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``k_0_1_min=0.0``).

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg is no parameter of the reactions.

    Examples:
        >>> node = kinetic_ode(
        ...     "s", amplitude_0=1.0, amplitude_1=0.4, k_0_0_to_1=2.0, k_1=0.1, center=0.0
        ... )
        >>> [name for name, p in node.parameters.items() if p.vary]
        ['amplitude_0', 'amplitude_1', 'k_0_0_to_1', 'k_1', 'center']
        >>> node.parameters["rtol"].value
        1e-10
    """
    names = kinetic_ode_names(_stated_names(params))
    given = _with_populations(params, names)
    given.setdefault("rtol", 1e-10)
    starts = [given[name] for name in names if name.startswith("population_")]
    largest = max((abs(p) for p in starts if isinstance(p, int | float)), default=0.0) or 1.0
    if "atol" not in given and isinstance(given["rtol"], int | float):
        given["atol"] = 1e-3 * given["rtol"] * largest
    _check_all_given(ModelType.KINETIC_ODE, given, names)
    return _build_node(
        model_type=ModelType.KINETIC_ODE,
        node_id=id,
        user_kwargs=given,
        dataset_index=dataset_index,
        names=names,
    )


def exp_conv_exp_step(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a node for the integral of two convolved exponential decays.

    $$
    A \left[1 - \frac{\lambda_2 e^{-\lambda_1 u} - \lambda_1 e^{-\lambda_2 u}}
    {\lambda_2 - \lambda_1}\right], \qquad u = x - c \ge 0
    $$

    A step from 0 to ``amplitude`` with its onset at ``center``, the integral of
    [`exp_conv_exp`][spectrafit_core.compose.exp_conv_exp]. The rates of a decay are positive, but no
    bound is set: with a negative rate the same formula is a curve that grows without limit. Set
    ``lam1_min=0.0`` and ``lam2_min=0.0`` to rule that out.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``lam1``,
            ``lam2``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.EXP_CONV_EXP_STEP,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def exp_gaussian_step(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a node for the integral of an exponentially-modified Gaussian.

    $$
    A \left[\Phi(v) - e^{a^2/2 - a v}\,\Phi(v - a)\right],
    \qquad v = \frac{x - c}{\sigma}, \quad a = \gamma\sigma
    $$

    with the normal distribution function $\Phi$. A step from 0 to ``amplitude``, the integral of
    [`exp_gaussian`][spectrafit_core.compose.exp_gaussian].

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center``, ``sigma``,
            ``gamma``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.EXP_GAUSSIAN_STEP,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def hill(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a Hill curve node.

    $$
    \frac{A}{1 + (x_{1/2} / x)^n}
    $$

    With a constant for the base this is the Hill equation with four parameters. For $x \le 0$
    the value is the limit for $x \to 0$: 0 for $n > 0$, ``amplitude`` for $n < 0$ and half of it
    for $n = 0$. ``x_half`` has to be positive.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``x_half``, ``n``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.HILL,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def logarithmic(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a node for a shifted natural logarithm.

    $$
    A \ln(x + x_{\mathrm{off}})
    $$

    The domain is $x + x_{\mathrm{off}} > 0$, in code ``x + x_off > 0``. Outside it the value and
    every derivative are NaN. Bound ``x_off`` from below by minus the smallest $x$ of the data.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``x_off``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.LOGARITHMIC,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def reference(
    id: str,
    *,
    table: ReferenceTable,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a node for a measured reference curve, scaled and moved.

    $$
    A \, R(x - \delta)
    $$

    $R$ is the curve of ``table``, a [`ReferenceTable`][spectrafit_core.ReferenceTable], and
    $\delta$ the ``shift``: a positive one moves the curve to high $x$. A point with $x - \delta$
    outside the table is an [`OutOfTableError`][spectrafit_core.OutOfTableError] unless the table
    says that it goes on there. During a fit a step that leads there is rejected, so a shift can only
    be found when the table reaches further than the data on both sides.

    Args:
        id (str): Unique node identifier within the graph.
        table (ReferenceTable): The measured curve.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``shift``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.REFERENCE,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
        table=table,
    )


def sinusoid(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a sine wave node.

    $$
    A \sin(\omega x + \varphi)
    $$

    Not every parameter can be told from the data:

    - $(A, \varphi)$ and $(-A, \varphi + \pi)$, in code ``(A, phi)`` and ``(-A, phi + pi)``, are the
      same curve. So are $(A, \omega, \varphi)$ and $(-A, -\omega, -\varphi)$, in code
      ``(A, omega, phi)`` and ``(-A, -omega, -phi)``. Bound ``amplitude`` and ``omega`` by 0 to
      compare results.
    - For $\omega \to 0$ (``omega`` to 0) the curve is the constant $A \sin\varphi$, so amplitude and
      phase are degenerate.
    - The further the data lie from 0, the stronger ``omega`` and ``phase`` are correlated: centre
      $x$ first, by subtracting its mean.

    The misfit has many minima over ``omega``, about $2\pi$ over the length of the data apart. Start
    closer to the true value than that, for example from the largest peak of a periodogram.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``omega``, ``phase``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
    """
    return _build_node(
        model_type=ModelType.SINUSOID,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


def gaussian2d_corr(
    id: str,
    *,
    dataset_index: int | None = None,
    **params: ParamKwarg,
) -> ModelNodeSpec:
    r"""Build a node for a 2-D Gaussian with correlated axes.

    $$
    A \exp\!\left(-\frac{a^2 - 2\rho a b + b^2}{2 (1 - \rho^2)}\right),
    \qquad a = \frac{x - c_x}{\sigma_x}, \quad b = \frac{y - c_y}{\sigma_y}
    $$

    ``amplitude`` is the value at the centre. ``rho`` is bounded to $\pm(1 - 10^{-6})$ on each
    side without a bound of your own, unless it has an expression; for a size of 1 or more the curve
    is NaN.

    Args:
        id (str): Unique node identifier within the graph.
        dataset_index (int | None): Forwarded to
            [`ModelNodeSpec.dataset_index`][spectrafit_core.ModelNodeSpec]; ``None`` (default)
            marks a global node contributing to every dataset, or an
            integer scopes the node to that dataset.
        **params (ParamKwarg): Required keyword values for ``amplitude``, ``center_x``,
            ``center_y``, ``sigma_x``, ``sigma_y``, ``rho``.
            Each name also accepts a ``<param>_min`` / ``_max`` / ``_vary`` /
            ``_expr`` / ``_scale`` suffix to populate that
            [`Parameter`][spectrafit_core.Parameter] field (e.g. ``amplitude_min=0.0``);
            the ``a``/``c``/``s`` shorthand described in the module
            docstring applies wherever ``amplitude``/``center``/``sigma``
            appear above.

    Returns:
        A validated [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] for this node.

    Raises:
        TypeError: If a required parameter has no value, or a kwarg does not
            map to a canonical parameter name (or accepted shorthand/suffix).
        ValueError: If ``rho`` starts beyond a bound set here.
    """
    return _build_node(
        model_type=ModelType.GAUSSIAN2D_CORR,
        node_id=id,
        user_kwargs=params,
        dataset_index=dataset_index,
    )


# --------------------------------------------------------------------------- #
# Compose builder
# --------------------------------------------------------------------------- #
class ComposeBuilder(BaseModel):
    """Chainable accumulator that turns a list of nodes + ties into a graph.

    Iterating over a [`ComposeBuilder`][spectrafit_core.ComposeBuilder] yields its nodes, so the
    builder can be passed directly into ``FitGraph(nodes=...)`` for backward
    compatibility.  Call [`build`][spectrafit_core.ComposeBuilder.build] to get a fully validated
    [`FitGraph`][spectrafit_core.FitGraph], including any
    [`ExprEdge`][spectrafit_core.ExprEdge] constraints added via
    [`bind`][spectrafit_core.ComposeBuilder.bind].

    Attributes:
        nodes (list[ModelNodeSpec]): The model nodes collected by
            [`compose`][spectrafit_core.compose].
        expr_edges (list[ExprEdge]): Parameter-constraint edges added via
            [`bind`][spectrafit_core.ComposeBuilder.bind].
        schema_version (str): IR schema version forwarded to
            [`FitGraph`][spectrafit_core.FitGraph].
    """

    nodes: list[ModelNodeSpec]
    expr_edges: list[ExprEdge] = []
    schema_version: str = INPUT_SCHEMA_VERSION

    model_config = ConfigDict(extra="forbid")

    @field_validator("schema_version")
    @classmethod
    def _schema_version_supported(cls, value: str) -> str:
        return check_schema_version(value, "graph")

    def bind(self, expression: str, to: str) -> ComposeBuilder:
        """Add an [`ExprEdge`][spectrafit_core.ExprEdge] tying ``to`` to ``expression``.

        Args:
            expression (str): A formula referencing other nodes' parameters
                as ``"node_id.param"``.
            to (str): The target ``"node_id.param"`` whose value is
                constrained. Both positional and keyword forms are accepted,
                so ``bind("g0.sigma", "g1.sigma")`` and
                ``bind("g0.sigma", to="g1.sigma")`` are equivalent.

        Returns:
            ``self``, so calls can be chained.

        Raises:
            SpecificationError: If ``to`` is not in ``"node_id.param"`` form.
                Subclasses ``ValueError``, so ``except ValueError`` still
                catches it.
        """
        if "." not in to:
            msg = f"bind(to=...) must be 'node_id.param', got {to!r}"
            raise SpecificationError(msg)
        target_node, target_param = to.split(".", 1)
        if not target_node or not target_param:
            msg = f"bind(to=...) must be 'node_id.param', got {to!r}"
            raise SpecificationError(msg)
        self.expr_edges.append(
            ExprEdge(
                target_node=target_node,
                target_param=target_param,
                expression=expression,
            ),
        )
        return self

    def build(self) -> FitGraph:
        """Build an immutable [`FitGraph`][spectrafit_core.FitGraph]."""
        return FitGraph(
            schema_version=self.schema_version,
            nodes=list(self.nodes),
            expr_edges=list(self.expr_edges),
        )

    @override
    def __iter__(self) -> Iterator[ModelNodeSpec]:  # ty: ignore[incompatible-method-override]
        """Yield the collected nodes so ``FitGraph(nodes=compose([…]))`` works.

        Overriding the Pydantic-default ``__iter__`` (which yields field
        ``(name, value)`` pairs) with a node iterator is intentional — this is
        the public iteration protocol callers rely on.  Use
        ``self.model_dump()`` if you need the underlying field view.

        Note:
            ``ty`` is this repo's authoritative checker, so one ``ty: ignore``
            suppression is kept above; a matching ``mypy`` suppression was
            dropped since mypy is not a CI gate here.
        """
        return iter(self.nodes)


def compose(nodes: Sequence[ModelNodeSpec]) -> ComposeBuilder:
    """Build a [`ComposeBuilder`][spectrafit_core.ComposeBuilder] from model nodes.

    Args:
        nodes (Sequence[ModelNodeSpec]): Nodes built via the factory
            functions above (or any other
            [`ModelNodeSpec`][spectrafit_core.ModelNodeSpec] instances).

    Returns:
        A fresh [`ComposeBuilder`][spectrafit_core.ComposeBuilder] ready for
        [`ComposeBuilder.bind`][spectrafit_core.ComposeBuilder.bind]
        / [`ComposeBuilder.build`][spectrafit_core.ComposeBuilder.build].
    """
    return ComposeBuilder(nodes=list(nodes))
