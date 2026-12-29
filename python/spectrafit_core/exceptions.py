"""Domain exception types raised by ``spectrafit_core``.

The classes below derive from ``SpectraFitError``. Wrong values given to a Pydantic model
(``MeasurementData``, ``FitGraph``, ``FitOptions``) raise ``pydantic.ValidationError`` instead, which
does not: it has no ``kind``, and names the place in ``errors()``. Errors about the caller's input,
that one included, derive from ``ValueError``, so ``except ValueError`` catches them:

- ``SpecError`` (``ValueError``): the graph, options, data or array layout is
  invalid. ``SpecificationError`` is the same class under its earlier name.
- ``ParseError`` (a ``SpecError``): a JSON argument could not be decoded; it
  adds ``line`` and ``column``.
- ``OutOfTableError`` (a ``SpecError``): a point lies outside the table of a
  ``reference`` node; it adds ``index`` and ``dataset``.
- ``PayloadTooLargeError`` (a ``SpecError``): a result would be too large with all that the
  options ask for; it adds ``bytes`` and ``limit``.
- ``EngineError`` (not a ``ValueError``): the engine could not produce a
  result for a valid request. Retrying with other settings may help; fixing
  the input will not.
- ``InternalError`` (``RuntimeError``, not a ``ValueError``): a Rust panic
  caught at the engine boundary. It is a bug in spectrafit-core, not an
  invalid input, so an ``except ValueError`` written for bad input does not
  catch it; its message says where to report it.

The Rust engine raises these same class objects (it imports them from this
module), so an error from ``spectrafit_core._core`` is caught by
``except SpecError`` exactly like one raised in Python. Not reaching the
optimum is not an exception: the result carries ``success=False``.

Every instance has the attributes ``kind`` (a snake_case string), ``node``
and ``param`` (the node id and parameter name concerned, or ``None``). The
``kind`` values raised by the engine are:

- ``SpecError``: ``missing_parameter``, ``duplicate_node_id``,
  ``unknown_model_type``, ``cycle``, ``duplicate_expr_target``,
  ``dataset_index_out_of_range``, ``dimensionality_mismatch`` (the models of a
  graph read different numbers of coordinates per point, or another number than
  the data have; ``node`` names a model),
  ``unrecognised_solver``, ``invalid_option``, ``unsupported_by_solver``,
  ``shape_mismatch`` (array lengths or dataset sizes that do not agree, ``x``
  and ``y`` of one dataset included), ``non_contiguous_array``, ``invalid_bounds``,
  ``invalid_identifier``, ``unsupported_schema_version``,
  ``tie_evaluation_failed`` (a tie cannot be evaluated at the initial values
  of a fit, at the given values of an evaluation, or wherever a ``"global"``
  search ended: it divides by zero, or its
  value is infinite or not a number; ``node`` and ``param`` name its target), ``unknown_parameter`` (the model has no such parameter),
  ``unknown_tie_target`` and ``unknown_tie_reference`` (a tie sets, or refers
  to, a parameter that does not exist; ``node`` and ``param`` name that
  parameter), ``invalid_expression`` (a tie or a derived quantity does not parse),
  ``unknown_derived_name`` (a derived quantity refers to something that is neither a
  parameter nor a derived quantity; ``node`` and ``param`` name it), ``derived_cycle``
  (derived quantities depend on each other in a circle), ``invalid_scale``
  (a scale that is not positive and finite, or in whose units the start of a
  solver that uses it is infinite),
  ``non_finite_value``, ``unknown_shared_parameter`` (a node refers to a shared
  parameter that the graph does not have), ``invalid_shared_parameter`` (one that no
  node uses, or a place of one that has a value or a tie of its own too),
  ``invalid_table`` (the table of a ``reference`` node is missing or cannot be
  used, or another node has one),
  ``invalid_operator`` (an operator lacks an option, has one it cannot use, or has
  inputs it cannot use; ``node`` holds its id),
  ``unknown_relation_parameter`` (a relation names a parameter that does not exist), ``relation_cycle``
  (relations put a parameter above itself, such as ``a < b`` with ``b < a``), ``invalid_relation`` (its limits
  leave no value, or it cannot be kept together with the bounds, the ties or the other relations),
  ``kinetic_not_diagonalisable`` (the rates of a ``kinetic_species`` node give no sum of real
  decays: the same rate twice in a row, or a loop that oscillates),
  ``ode_not_solved`` (the rate equations of a ``kinetic_ode`` node were not solved up to the last point),
  ``feature_not_built`` (a model needs a part of the engine that this build leaves out; the message says how to
  build it), and for a payload in an envelope (``WireEnvelope``) ``invalid_envelope``
  (a wrong ``magic``, or a field that is missing or unknown), ``unsupported_wire_major``,
  ``unknown_schema_hash`` and ``unmigratable_schema`` (the schema is known, but there is no way from it
  to the present one), ``curve_not_positive`` (with ``objective="poisson"`` neither
  the start nor a least-squares fit from it gives a curve above 0), ``chunked_unsupported_scoped`` and
  ``chunked_unsupported_svd`` (``jacobian_mode="chunked"`` for a graph with a node of one dataset, or with more
  than 40 free parameters), ``block_arrow_unsupported`` (``jacobian_mode="block_arrow"`` for a graph in which some
  free parameter belongs neither to one of several datasets nor to all of them), ``no_covariance`` (a result without a covariance of all its free parameters, or
  with one on an unknown noise level, has no bands), ``empty_graph`` (a graph without nodes is fitted); for the
  measurement data ``empty_data`` (a dataset of a fit has no points), ``non_uniform_grid`` (an operator needs points at equal steps),
  ``non_finite_input``, ``sigma_length_mismatch``,
  ``mask_length_mismatch``, ``non_positive_sigma``, ``not_a_count`` (with ``objective="poisson"``, a ``y``
  below 0 or not whole), ``no_used_points``, ``noise_and_sigma_exclusive`` (a dataset has both),
  ``noise_length_mismatch`` (a diagonal of its ``noise`` is missing or has another length),
  ``noise_missing`` (it has neither, while another dataset has ``noise``), ``not_positive_definite`` (its
  ``noise`` is no covariance matrix of the points used), ``ill_conditioned`` (it is too close to a singular one),
  ``non_finite_mask_unsupported``, ``mask_not_applied``, and from the estimate of
  a noise level per dataset ``too_few_spare_points`` (the fit leaves a dataset without
  ``sigma`` fewer than 2 spare points) and ``exact_fit`` (it reproduces one exactly); and ``eval`` for an engine error not yet classified.
- ``ParseError``: ``parse``.
- ``OutOfTableError``: ``out_of_table``.
- ``PayloadTooLargeError``: ``payload_too_large``.
- ``EngineError``: ``solver``, ``thread_pool``.
- ``InternalError``: ``panic``.

An error raised by this package's own Python code has the class default
(``specification`` for ``SpecError``). New values may be added; existing
values are not renamed without a deprecation.

``FitGraph`` refuses most wrong graphs at construction already, with a
``pydantic.ValidationError`` that names the node and the parameter. The kinds
above reach a caller for what it leaves to the engine (a missing parameter, a
model constant that is free or tied, a graph without nodes) and for JSON passed to the engine directly.

Errors raised *inside* a Pydantic validator are intentionally left as plain
``ValueError``. Pydantic catches them and re-raises a
``pydantic.ValidationError``, discarding the original type, so a domain type
there would carry no information to the caller. Only errors that reach the
caller unwrapped are typed.
"""

from __future__ import annotations


class SpectraFitError(Exception):
    """Base class of the error types that ``spectrafit_core`` defines.

    A ``pydantic.ValidationError`` for wrong values given to a model is not one of them.

    Deliberately *not* a ``ValueError`` subclass, so that
    ``except SpectraFitError`` stays narrow and does not swallow unrelated
    builtin errors.

    Args:
        message: The error message; ``str(error)`` returns it unchanged.
        kind: Machine-readable kind (snake_case).
        node: Id of the graph node concerned, if known.
        param: Name of the parameter concerned, if known.
    """

    kind: str
    node: str | None
    param: str | None

    def __init__(
        self,
        message: str = "",
        kind: str = "error",
        node: str | None = None,
        param: str | None = None,
    ) -> None:
        """Store the message and the attributes (see the class docstring)."""
        super().__init__(message)
        self.kind = kind
        self.node = node
        self.param = param


class SpecError(SpectraFitError, ValueError):
    """A model, graph, parameter, option or dataset specification is invalid.

    Raised when caller-supplied input is wrong (a missing parameter, an
    unknown solver name, inconsistent array shapes, a non-finite value) as
    opposed to a failure of the engine on valid input.

    Args:
        message: The error message; ``str(error)`` returns it unchanged.
        kind: Machine-readable kind (snake_case).
        node: Id of the graph node concerned, if known.
        param: Name of the parameter concerned, if known.
    """

    def __init__(
        self,
        message: str = "",
        kind: str = "specification",
        node: str | None = None,
        param: str | None = None,
    ) -> None:
        """Store the message and the attributes (see the class docstring)."""
        super().__init__(message, kind, node, param)


SpecificationError = SpecError
"""Earlier name of ``SpecError``; the same class object."""


class ParseError(SpecError):
    """A JSON argument could not be decoded.

    Args:
        message: The error message; ``str(error)`` returns it unchanged.
        kind: Machine-readable kind, ``"parse"``.
        node: Always ``None`` for a parse error.
        param: Always ``None`` for a parse error.
        line: 1-based line of the error in the JSON text, if known.
        column: 1-based column of the error in the JSON text, if known.
    """

    line: int | None
    column: int | None

    def __init__(
        self,
        message: str = "",
        kind: str = "parse",
        node: str | None = None,
        param: str | None = None,
        line: int | None = None,
        column: int | None = None,
    ) -> None:
        """Store the message and the attributes (see the class docstring)."""
        super().__init__(message, kind, node, param)
        self.line = line
        self.column = column


class OutOfTableError(SpecError):
    """A point has no value, since it lies outside the table of a ``reference`` node.

    Raised where the model is evaluated and at the start values of a fit. During a fit a
    step that leads there is rejected instead.

    Args:
        message: The error message; ``str(error)`` returns it unchanged.
        kind: Machine-readable kind, ``"out_of_table"``.
        node: Id of the ``reference`` node.
        param: Always ``None``.
        index: The first such point, counted from 0 in its dataset.
        dataset: The dataset, where there are several.
    """

    index: int | None
    dataset: int | None

    def __init__(
        self,
        message: str = "",
        kind: str = "out_of_table",
        node: str | None = None,
        param: str | None = None,
        index: int | None = None,
        dataset: int | None = None,
    ) -> None:
        """Store the message and the attributes (see the class docstring)."""
        super().__init__(message, kind, node, param)
        self.index = index
        self.dataset = dataset


class PayloadTooLargeError(SpecError):
    """A result would be too large with all that the options ask for.

    Raised before the fit for a Jacobian (``FitOptions.return_jacobian``) of too many points and
    free parameters.

    Args:
        message: The error message; ``str(error)`` returns it unchanged.
        kind: Machine-readable kind, ``"payload_too_large"``.
        node: Always ``None``.
        param: Always ``None``.
        bytes: The size that was asked for, 8 bytes for each number.
        limit: The largest size.
    """

    bytes: int | None
    limit: int | None

    def __init__(
        self,
        message: str = "",
        kind: str = "payload_too_large",
        node: str | None = None,
        param: str | None = None,
        bytes: int | None = None,
        limit: int | None = None,
    ) -> None:
        """Store the message and the attributes (see the class docstring)."""
        super().__init__(message, kind, node, param)
        self.bytes = bytes
        self.limit = limit


class EngineError(SpectraFitError):
    """The engine could not produce a result for a valid request.

    Not a ``ValueError``: the input is not at fault. Not reaching the optimum
    is not an ``EngineError``; the result reports it with ``success=False``.

    Args:
        message: The error message; ``str(error)`` returns it unchanged.
        kind: Machine-readable kind (snake_case).
        node: Id of the graph node concerned, if known.
        param: Name of the parameter concerned, if known.
    """

    def __init__(
        self,
        message: str = "",
        kind: str = "solver",
        node: str | None = None,
        param: str | None = None,
    ) -> None:
        """Store the message and the attributes (see the class docstring)."""
        super().__init__(message, kind, node, param)


class InternalError(SpectraFitError, RuntimeError):
    """A Rust panic was caught at the engine boundary: a bug, please report it.

    A ``RuntimeError`` and deliberately not a ``ValueError``: the panic is a
    bug in spectrafit-core, not a fault of the input, so it must not be
    swallowed by an ``except ValueError`` meant for invalid input. The message
    starts with ``internal error (Rust panic):``, carries the panic text and
    ends with where to report the bug.

    Args:
        message: The error message; ``str(error)`` returns it unchanged.
        kind: Machine-readable kind, ``"panic"``.
        node: Always ``None``.
        param: Always ``None``.
    """

    def __init__(
        self,
        message: str = "",
        kind: str = "panic",
        node: str | None = None,
        param: str | None = None,
    ) -> None:
        """Store the message and the attributes (see the class docstring)."""
        super().__init__(message, kind, node, param)
