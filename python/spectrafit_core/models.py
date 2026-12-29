"""Model-node specifications and the supported model-type enumeration."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from enum import StrEnum
from typing import Final, override

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)
from pydantic_core import ErrorDetails, InitErrorDetails, PydanticCustomError

from .parameters import Parameter
from .wire import check_identifier


class ModelType(StrEnum):
    """Supported model kernels, identified by their canonical string name."""

    GAUSSIAN = "gaussian"
    GAUSSIAN2D = "gaussian2d"
    GAUSSIAN_ND = "gaussian_nd"
    LORENTZIAN = "lorentzian"
    VOIGT = "voigt"
    CONSTANT = "constant"
    LINEAR = "linear"
    QUADRATIC = "quadratic"
    POLYNOMIAL2 = "polynomial2"
    CHEBYSHEV = "chebyshev"
    BSPLINE = "bspline"
    POLY2D = "poly2d"
    ARCTAN_STEP = "arctan_step"
    TANH_STEP = "tanh_step"
    ERFC_STEP = "erfc_step"
    PSEUDO_VOIGT = "pseudo_voigt"
    FANO = "fano"
    DOUBLE_EXPONENTIAL = "double_exponential"
    TRUE_VOIGT = "true_voigt"
    SKEWED_GAUSSIAN = "skewed_gaussian"
    EXP_GAUSSIAN = "exp_gaussian"
    DONIACH = "doniach_sunjic"
    LOG_NORMAL = "log_normal"
    PEARSON7 = "pearson7"
    SPLIT_GAUSSIAN = "split_gaussian"
    MOFFAT = "moffat"
    STUDENTS_T = "students_t"
    SPLIT_PEARSON7 = "split_pearson7"
    BREIT_WIGNER = "breit_wigner"
    ASYM_IR = "asym_ir"
    HARMONIC_IR = "harmonic_ir"
    TAUC = "tauc"
    CAUCHY_DISPERSION = "cauchy_dispersion"
    KWW = "kww"
    SATURATING_EXPONENTIAL = "saturating_exponential"
    POWER_SATURATION = "power_saturation"
    POWER_LAW_OFFSET = "power_law_offset"
    MGH09_RATIONAL = "mgh09_rational"
    RATIONAL_CUBIC = "rational_cubic"
    GENERALISED_LOGISTIC = "generalised_logistic"
    EXP_OVER_LINEAR = "exp_over_linear"
    PCI_APPROX = "pci_approx"
    EXP_CONV_EXP = "exp_conv_exp"
    EXP_GAUSSIAN_LEFT = "exp_gaussian_left"
    IRF_EXP = "irf_exp"
    KINETIC_SPECIES = "kinetic_species"
    KINETIC_ODE = "kinetic_ode"
    EXP_CONV_EXP_STEP = "exp_conv_exp_step"
    EXP_GAUSSIAN_STEP = "exp_gaussian_step"
    HILL = "hill"
    LOGARITHMIC = "logarithmic"
    REFERENCE = "reference"
    SINUSOID = "sinusoid"
    GAUSSIAN2D_CORR = "gaussian2d_corr"

    @override
    @classmethod
    def _missing_(cls, value: object) -> ModelType | None:
        if isinstance(value, str):
            lowered = value.lower()
            for member in cls:
                if member.value == lowered:
                    return member
        return None


CANONICAL_PARAMS: Final[dict[ModelType, tuple[str, ...]]] = {
    ModelType.GAUSSIAN: ("amplitude", "center", "sigma"),
    ModelType.GAUSSIAN2D: (
        "amplitude",
        "center_x",
        "center_y",
        "sigma_x",
        "sigma_y",
    ),
    ModelType.LORENTZIAN: ("amplitude", "center", "sigma"),
    ModelType.VOIGT: ("amplitude", "center", "sigma", "fraction"),
    ModelType.CONSTANT: ("c",),
    ModelType.LINEAR: ("slope", "intercept"),
    ModelType.QUADRATIC: ("amplitude", "center", "offset"),
    ModelType.POLYNOMIAL2: ("c0", "c1", "c2", "x0"),
    ModelType.POLY2D: (
        "c_0_0",
        "c_1_0",
        "c_0_1",
        "c_2_0",
        "c_1_1",
        "c_0_2",
        "c_3_0",
        "c_2_1",
        "c_1_2",
        "c_0_3",
        "x_min",
        "x_max",
        "y_min",
        "y_max",
    ),
    ModelType.ARCTAN_STEP: ("amplitude", "center", "sigma"),
    ModelType.TANH_STEP: ("amplitude", "center", "sigma"),
    ModelType.ERFC_STEP: ("amplitude", "center", "sigma"),
    ModelType.PSEUDO_VOIGT: ("amplitude", "center", "sigma", "fraction"),
    ModelType.FANO: ("amplitude", "center", "gamma", "q"),
    ModelType.DOUBLE_EXPONENTIAL: ("A1", "lam1", "A2", "lam2"),
    ModelType.TRUE_VOIGT: ("amplitude", "center", "sigma", "gamma"),
    ModelType.SKEWED_GAUSSIAN: ("amplitude", "center", "sigma", "gamma"),
    ModelType.EXP_GAUSSIAN: ("amplitude", "center", "sigma", "gamma"),
    ModelType.DONIACH: ("amplitude", "center", "sigma", "gamma"),
    ModelType.LOG_NORMAL: ("amplitude", "center", "sigma"),
    ModelType.PEARSON7: ("amplitude", "center", "sigma", "m"),
    ModelType.SPLIT_GAUSSIAN: ("amplitude", "center", "sigma_l", "sigma_r"),
    ModelType.MOFFAT: ("amplitude", "center", "sigma", "beta"),
    ModelType.STUDENTS_T: ("amplitude", "center", "sigma", "nu"),
    ModelType.SPLIT_PEARSON7: (
        "amplitude",
        "center",
        "sigma_l",
        "sigma_r",
        "m_l",
        "m_r",
    ),
    ModelType.BREIT_WIGNER: ("amplitude", "center", "sigma", "q"),
    ModelType.ASYM_IR: ("amplitude", "center", "sigma", "k"),
    ModelType.HARMONIC_IR: ("amplitude", "center", "sigma"),
    ModelType.TAUC: ("amplitude", "e_gap", "exponent"),
    ModelType.CAUCHY_DISPERSION: ("a", "b", "c"),
    ModelType.KWW: ("amplitude", "tau", "beta"),
    ModelType.SATURATING_EXPONENTIAL: ("amplitude", "rate"),
    ModelType.POWER_SATURATION: ("amplitude", "rate"),
    ModelType.POWER_LAW_OFFSET: ("amplitude", "offset", "shape"),
    ModelType.MGH09_RATIONAL: ("amplitude", "num_lin", "den_lin", "den_const"),
    ModelType.RATIONAL_CUBIC: ("a0", "a1", "a2", "a3", "b1", "b2", "b3"),
    ModelType.GENERALISED_LOGISTIC: ("amplitude", "shift", "rate", "shape"),
    ModelType.EXP_OVER_LINEAR: ("rate", "lin_const", "lin_slope"),
    ModelType.PCI_APPROX: ("amplitude", "center", "sigma", "asymmetry"),
    ModelType.EXP_CONV_EXP: ("amplitude", "center", "lam1", "lam2"),
    ModelType.IRF_EXP: ("amplitude", "center", "sigma", "tau"),
    ModelType.EXP_GAUSSIAN_LEFT: ("amplitude", "center", "sigma", "gamma"),
    ModelType.EXP_CONV_EXP_STEP: ("amplitude", "center", "lam1", "lam2"),
    ModelType.EXP_GAUSSIAN_STEP: ("amplitude", "center", "sigma", "gamma"),
    ModelType.HILL: ("amplitude", "x_half", "n"),
    ModelType.LOGARITHMIC: ("amplitude", "x_off"),
    ModelType.REFERENCE: ("amplitude", "shift"),
    ModelType.SINUSOID: ("amplitude", "omega", "phase"),
    ModelType.GAUSSIAN2D_CORR: ("amplitude", "center_x", "center_y", "sigma_x", "sigma_y", "rho"),
}
"""Info:
    Canonical parameter table: single source of truth for the canonical
    parameter names of every ModelType except ``gaussian_nd``, ``chebyshev`` and
    ``bspline``, whose names depend on their number of dimensions, terms or knots
    (see ``_parameter_names``).

Warning:
    Keep in lock-step with:

    - `crates/spectrafit-models/src/*.rs`
    - `python/oracles/models.py` (the parity oracle)
    - the `test_compose_param_names_match_bench_registry` test and
      `tests/parity/test_validation_parity.py`, which pin this
"""


def _placed(error: ErrorDetails, node: str) -> InitErrorDetails:
    """Copy an error of a parameter of ``node``, adding ``node.param`` to a refused value.

    Args:
        error (ErrorDetails): The error; the first item of its location is the
            parameter name.
        node (str): The node id.

    Returns:
        InitErrorDetails: The error to raise again.
    """
    kind, loc, given = error["type"], error["loc"], error["input"]
    if kind != "value_error":
        return InitErrorDetails(type=kind, loc=loc, input=given, ctx=error.get("ctx", {}))
    context = {"reason": error["msg"], "node": node, "param": loc[0]}
    named = PydanticCustomError("value_error", "{reason} (in '{node}.{param}')", context)
    return InitErrorDetails(type=named, loc=loc, input=given)


def _count(names: Iterable[str], prefix: str) -> int:
    """How many of ``names`` are ``prefix`` followed by a number."""
    numbered = re.compile(f"{prefix}[0-9]+")
    return sum(numbered.fullmatch(name) is not None for name in names)


def chebyshev_names(terms: int) -> tuple[str, ...]:
    """The parameters of a ``chebyshev`` with ``terms`` coefficients, at least one."""
    return (*(f"c{k}" for k in range(max(1, terms))), "x_min", "x_max")


def bspline_names(knots: int) -> tuple[str, ...]:
    """The parameters of a ``bspline`` with ``knots`` knots, at least two."""
    knots = max(2, knots)
    return (*(f"c{i}" for i in range(knots + 2)), *(f"t{j}" for j in range(knots)))


def _indices(names: Iterable[str], pattern: str) -> set[tuple[int, ...]]:
    """The numbers in each of ``names`` that ``pattern`` matches as a whole, written without zeros in front."""
    found = (re.fullmatch(pattern.replace("#", "(0|[1-9][0-9]*)"), name) for name in names)
    return {tuple(map(int, match.groups())) for match in found if match}


def kinetic_names(names: Collection[str]) -> tuple[str, ...]:
    """The parameters of a ``kinetic_species`` whose scheme is stated by ``names``.

    An ``amplitude_<i>`` states a species, a ``k_<i>_<j>`` the step between two and a ``k_<i>`` one
    out of the scheme. A step from or to a species that is not there is left out, as in the engine.

    Args:
        names (Collection[str]): The names that a node has.

    Returns:
        tuple[str, ...]: All parameters of this scheme, in model order.

    Examples:
        >>> kinetic_names(["amplitude_1", "k_0_1", "k_1"])[:4]
        ('amplitude_0', 'amplitude_1', 'k_0_1', 'k_1')
    """
    species = 1 + max((i for (i,) in _indices(names, "amplitude_#")), default=0)
    species = min(species, MOST_SPECIES)
    steps = _indices(names, "k_#") | _indices(names, "k_#_#")
    inside = sorted(s for s in steps if max(s) < species and len(set(s)) == len(s))
    return (
        *(f"amplitude_{i}" for i in range(species)),
        *("_".join(["k", *map(str, step)]) for step in inside),
        *(f"population_{i}" for i in range(species)),
        "center",
        "sigma",
    )


MOST_SPECIES: Final = 64
"""The largest number of species of a ``kinetic_species`` or a ``kinetic_ode``."""

MOST_PARTNERS: Final = 3
"""The largest number of species on one side of a reaction of a ``kinetic_ode``."""


def _sides(rate: str) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    """What the reaction of a ``kinetic_ode`` with the rate constant ``rate`` takes and gives.

    ``None`` for a name that is no rate constant, a second spelling of one too.
    """
    number = "(?:0|[1-9][0-9]*)"
    step = re.fullmatch(f"k_({number})(?:_({number}))?", rate)
    if step:
        return (int(step[1]),), (() if step[2] is None else (int(step[2]),))
    some = f"{number}(?:_{number})*"
    reaction = re.fullmatch(f"k_({some})_to(?:_({some}))?", rate)
    if not reaction:
        return None
    takes, gives = (tuple(map(int, side.split("_"))) if side else () for side in reaction.groups())
    # A step of one species has the short name.
    ordered = list(takes) == sorted(takes) and list(gives) == sorted(gives)
    return (takes, gives) if ordered and (len(takes), len(gives)) not in {(1, 0), (1, 1)} else None


def kinetic_ode_names(names: Collection[str]) -> tuple[str, ...]:
    """The parameters of a ``kinetic_ode`` whose reactions are stated by ``names``.

    An ``amplitude_<i>`` states a species. A rate constant names what its reaction takes and what it
    gives: ``k_0_1`` and ``k_1`` as in a ``kinetic_species``, ``k_0_0_to_1`` for two of species 0
    that give species 1. A reaction with a species that is not there, with more than three on a side or
    without an effect is left out, as in the engine.

    Args:
        names (Collection[str]): The names that a node has.

    Returns:
        tuple[str, ...]: All parameters of these reactions, in model order.

    Examples:
        >>> kinetic_ode_names(["amplitude_1", "k_1_1_to", "k_0_1"])[:4]
        ('amplitude_0', 'amplitude_1', 'k_0_1', 'k_1_1_to')
    """
    species = 1 + max((i for (i,) in _indices(names, "amplitude_#")), default=0)
    species = min(species, MOST_SPECIES)
    found = [(sides, name) for name in names if (sides := _sides(name)) is not None]
    rates = (
        name
        for (takes, gives), name in sorted(found)
        if takes != gives
        and max(len(takes), len(gives)) <= MOST_PARTNERS
        and max(*takes, *gives, 0) < species
    )
    return (
        *(f"amplitude_{i}" for i in range(species)),
        *rates,
        *(f"population_{i}" for i in range(species)),
        "center",
        "rtol",
        "atol",
    )


class ReferenceTable(BaseModel):
    r"""A curve known at points: the measured spectrum of a ``reference`` node.

    Between the points it is the monotone cubic interpolant of
    ``scipy.interpolate.PchipInterpolator``: it goes through every point, does not overshoot
    between two of them and has a continuous slope.

    Attributes:
        x (list[float]): The positions, finite and strictly increasing, at least two.
        y (list[float]): The value at each position, finite.
        extrapolate (bool): Whether the curve goes on outside the positions, as the cubic of the first or
            last interval. By default a point there is an error,
            [`OutOfTableError`][spectrafit_core.OutOfTableError].

    Examples:
        >>> ReferenceTable(x=[0.0, 1.0, 2.0], y=[0.0, 1.0, 0.5]).extrapolate
        False
    """

    x: list[float]
    y: list[float]
    extrapolate: bool = Field(default=False, exclude_if=lambda goes_on: not goes_on)

    model_config = ConfigDict(extra="forbid")

    @field_validator("x", "y", mode="before")
    @classmethod
    def _array_as_list(cls, value: object) -> object:
        return value.tolist() if isinstance(value, np.ndarray) else value

    @model_validator(mode="after")
    def _is_a_curve(self) -> ReferenceTable:
        x, y = np.asarray(self.x), np.asarray(self.y)
        if len(x) != len(y):
            msg = f"the table has {len(x)} positions and {len(y)} values"
            raise ValueError(msg)
        if len(x) < 2:
            msg = f"the table needs two points or more, it has {len(x)}"
            raise ValueError(msg)
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            msg = "the table must be finite"
            raise ValueError(msg)
        if not (np.diff(x) > 0).all():
            msg = "the positions of the table must increase"
            raise ValueError(msg)
        return self


def parameters_named(
    value: object,
    handler: ValidatorFunctionWrapHandler,
    info: ValidationInfo,
) -> dict[str, Parameter]:
    """Add ``id.param`` to every error of a parameter, which knows neither name."""
    try:
        return handler(value)
    except ValidationError as exc:
        owner = info.data.get("id")
        if owner is None:
            raise
        errors = [_placed(error, owner) for error in exc.errors(include_url=False)]
        raise ValidationError.from_exception_data(exc.title, errors) from exc


def check_parameter_names(value: dict[str, Parameter]) -> dict[str, Parameter]:
    """Refuse a parameter name that is not an identifier."""
    for name in value:
        check_identifier(name, "parameter name")
    return value


def check_shared_names(value: dict[str, str]) -> dict[str, str]:
    """Refuse a parameter or a shared name that is not an identifier."""
    for name, shared in value.items():
        check_identifier(name, "parameter name")
        check_identifier(shared, "shared parameter")
    return value


class ModelNodeSpec(BaseModel):
    """One model node: a unique ``id``, a ``model_type``, and its parameters.

    Attributes:
        id (str): Unique node identifier within a graph.
        model_type (ModelType): Which model kernel this node evaluates.
        parameters (dict[str, Parameter]): Parameter definitions keyed by
            parameter name.
        dataset_index (int | None): Dataset scope for simultaneous
            multi-dataset ("global analysis") fits. ``None`` (default) =
            global node, contributing to every dataset's points. ``i`` =
            local to dataset ``i``, contributing residuals/Jacobian only to
            that dataset's contiguous point-range.
        shared (dict[str, str]): Parameters of this node that are shared
            parameters of the graph, as parameter name to the name in
            ``FitGraph.parameters``: ``{"sigma": "width"}``. Such a parameter is
            left out of ``parameters``.
        table (ReferenceTable | None): The measured curve of a ``reference`` node, which
            needs one; no other model takes one.

    """

    id: str
    model_type: ModelType
    parameters: dict[str, Parameter]
    dataset_index: int | None = None
    shared: dict[str, str] = Field(default_factory=dict, exclude_if=lambda names: not names)
    table: ReferenceTable | None = Field(default=None, exclude_if=lambda table: table is None)

    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _table_fits_the_model(self) -> ModelNodeSpec:
        needs = self.model_type is ModelType.REFERENCE
        if needs and self.table is None:
            msg = f"node '{self.id}': a 'reference' needs a table"
            raise ValueError(msg)
        if self.table is not None and not needs:
            msg = f"node '{self.id}': the model '{self.model_type}' takes no table"
            raise ValueError(msg)
        return self

    @field_validator("id")
    @classmethod
    def _id_is_identifier(cls, value: str) -> str:
        return check_identifier(value, "node id")

    @field_validator("parameters", mode="wrap")
    @classmethod
    def _refused_parameters_name_the_node(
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

    @field_validator("dataset_index")
    @classmethod
    def _dataset_index_non_negative(cls, v: int | None) -> int | None:
        """Reject a negative dataset_index before it reaches the Rust wire boundary.

        The Rust side deserializes this field as ``Option<usize>``
        (crates/spectrafit-types/src/types.rs), which cannot represent a
        negative value — a negative index must fail fast in Python, not at
        the FFI deserialization boundary.
        """
        if v is not None and v < 0:
            msg = f"dataset_index must be non-negative, got {v}"
            raise ValueError(msg)
        return v


def _parameter_names(node: ModelNodeSpec) -> tuple[str, ...]:
    """The parameters the model of ``node`` has, in model order.

    A ``gaussian_nd`` node has as many dimensions as ``center_<i>`` parameters, a
    ``chebyshev`` as many terms as ``c<k>`` and a ``bspline`` as many knots as ``t<j>``,
    and the rates of a ``kinetic_species`` or ``kinetic_ode`` state its scheme, as in the engine.

    Args:
        node (ModelNodeSpec): The node.

    Returns:
        tuple[str, ...]: The parameter names.

    Examples:
        >>> one = Parameter(value=1.0)
        >>> parameters = {"center_0": one, "center_1": one}
        >>> _parameter_names(ModelNodeSpec(id="p", model_type="gaussian_nd", parameters=parameters))
        ('amplitude', 'center_0', 'center_1', 'sigma_0', 'sigma_1')
    """
    names = [*node.parameters, *node.shared]
    match node.model_type:
        case ModelType.GAUSSIAN_ND:
            n_dims = max(1, _count(names, "center_"))
            axes = [f"{kind}_{i}" for kind in ("center", "sigma") for i in range(n_dims)]
            return ("amplitude", *axes)
        case ModelType.CHEBYSHEV:
            return chebyshev_names(_count(names, "c"))
        case ModelType.BSPLINE:
            return bspline_names(_count(names, "t"))
        case ModelType.KINETIC_SPECIES:
            return kinetic_names(names)
        case ModelType.KINETIC_ODE:
            return kinetic_ode_names(names)
        case _:
            return CANONICAL_PARAMS[node.model_type]
