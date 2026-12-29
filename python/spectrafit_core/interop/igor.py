r"""Fit functions of Igor Pro, written as nodes of a graph, and back.

`IGOR_SHAPES` is the table of the fit functions this module knows: the coefficients of each, its
formula and the kernels of this package that give the same curve. [`from_igor`][spectrafit_core.interop.igor.from_igor]
takes the coefficients, and their covariance if there is one, and returns the nodes whose sum is that
curve, with the coefficients as start values. [`to_igor`][spectrafit_core.interop.igor.to_igor] takes
the values and the covariance of a fit and returns the coefficients. The module converts coefficients that
the caller types in as numbers. It reads no file of the program.

The covariance moves to first order: with $T$ the Jacobian of the map from coefficients to
parameters, the covariance of the parameters is $T C T^{\mathsf T}$. What is unknown stays unknown:
an entry of the result that depends on an entry which is not finite is NaN.

The formulas are those of the public documentation of the program, not of its code. `DoniachSunjic`
is not built into the program; its form is that of a public procedure file. A function without a kernel, or whose coefficients are not documented, is refused with
[`UnmappableIgorShape`][spectrafit_core.interop.igor.UnmappableIgorShape].
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection, Generator, Mapping, Sequence
from contextlib import contextmanager
from typing import Final

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict

from spectrafit_core.compose import (
    constant,
    doniach_sunjic,
    double_exponential,
    exp_conv_exp,
    gaussian,
    gaussian2d_corr,
    hill,
    linear,
    log_normal,
    logarithmic,
    lorentzian,
    polynomial2,
    power_law_offset,
    rational_cubic,
    sinusoid,
    tanh_step,
    true_voigt,
)
from spectrafit_core.models import CANONICAL_PARAMS, ModelNodeSpec, ModelType

_Vector = npt.NDArray[np.float64]
_Matrix = npt.NDArray[np.float64]
_Map = Callable[[_Vector, float], tuple[_Vector, _Matrix]]
"""A map and its Jacobian: (input, offset constant) to (output, matrix of output by input)."""

_FIT_DOCS: Final = "https://docs.wavemetrics.com/igorpro/analysis/curve-fitting"
_COMMAND_DOCS: Final = "https://docs.wavemetrics.com/igorpro/commands/curvefit"
_VOIGT_DOCS: Final = "https://docs.wavemetrics.com/igorpro/commands/voigtpeak"
_PEARL_DOCS: Final = (
    "https://gitea.psi.ch/pearl-public/igor-public/src/branch/distro/pearl/pearl-fitfuncs.ipf"
)

_SQRT_LN2: Final = math.sqrt(math.log(2.0))
_FWHM_PER_SIGMA: Final = 2.0 * math.sqrt(2.0 * math.log(2.0))
_RHO_LIMIT: Final = 1.0 - 1e-6
_ERFCX_SPLIT: Final = 5.0
_LN10: Final = math.log(10.0)


class IgorMappingError(ValueError):
    """Coefficients or parameter values that have no counterpart."""


class UnmappableIgorShape(IgorMappingError):
    """A fit function of Igor Pro that cannot be written as nodes.

    Attributes:
        shape (str): Name of the function, as given.
        reason (str): Why it cannot be written.
    """

    def __init__(self, shape: str, reason: str) -> None:
        """Keep name and reason, and name both in the message."""
        super().__init__(f"Igor Pro fit function {shape!r} cannot be mapped: {reason}")
        self.shape = shape
        self.reason = reason


class NodeShape(BaseModel):
    """One node of a row of the table.

    Attributes:
        suffix (str): What is appended to the identifier the caller gives.
        model_type (ModelType): Kernel of the node.
        factory (Callable[..., ModelNodeSpec]): The factory of that kernel.
        held (tuple[str, ...]): Parameters the function has no coefficient for; no fit varies them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model_type: ModelType
    factory: Callable[..., ModelNodeSpec]
    suffix: str = ""
    held: tuple[str, ...] = ()


class IgorShape(BaseModel):
    r"""One row of the table: a fit function of Igor Pro and the nodes that give its curve.

    Attributes:
        name (str): Name of the function; for ``poly``, followed by the number of terms.
        coefficients (tuple[str, ...]): Coefficients in the order of the coefficient wave.
        formula (str): The function, in LaTeX.
        source (str | None): Public page the formula is taken from; None for a common function
            that has no page of its own.
        nodes (tuple[NodeShape, ...]): The nodes whose sum is the curve.
        forward (Callable): Coefficients to parameters of the nodes, with the Jacobian.
        inverse (Callable): Parameters of the nodes to coefficients, with the Jacobian.
        offset (str | None): Name of the constant of the $x$ offset, which is no coefficient.
        note (str): What to know before using the row.
        zero (tuple[str, ...]): Coefficients that must be 0, because no kernel can carry them.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    coefficients: tuple[str, ...]
    formula: str
    source: str | None
    nodes: tuple[NodeShape, ...]
    forward: _Map
    inverse: _Map
    offset: str | None = None
    note: str = ""
    zero: tuple[str, ...] = ()


class IgorImport(BaseModel):
    """The nodes of one fit function.

    Attributes:
        shape (str): Name of the function.
        nodes (tuple[ModelNodeSpec, ...]): The nodes, with the coefficients as start values.
        param_order (tuple[str, ...]): The free parameters, as ``node.param``; they index the
            covariance.
        covariance (numpy.ndarray | None): Covariance of the free parameters, if one was given.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    shape: str
    nodes: tuple[ModelNodeSpec, ...]
    param_order: tuple[str, ...]
    covariance: _Matrix | None = None


class IgorCoefficients(BaseModel):
    """The coefficients of one fit function.

    Attributes:
        shape (str): Name of the function.
        names (tuple[str, ...]): Names of the coefficients, in the order of the coefficient wave.
        coefficients (tuple[float, ...]): Their values.
        covariance (numpy.ndarray | None): Their covariance, if one was given. A coefficient that
            depends on a parameter of unknown variance has NaN in its row and column, and an
            entry that depends on an unknown covariance of two parameters is NaN.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", arbitrary_types_allowed=True)

    shape: str
    names: tuple[str, ...]
    coefficients: tuple[float, ...]
    covariance: _Matrix | None = None


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise IgorMappingError(message)


@contextmanager
def _in_float_range(shape: str) -> Generator[None]:
    """Name the shape when its formulas leave the range of a float."""
    try:
        yield
    except IgorMappingError:
        raise
    except (ArithmeticError, ValueError) as error:
        msg = f"{shape}: a value is too large or too small to convert ({error})"
        raise IgorMappingError(msg) from error


def _erfcx(y: float) -> float:
    r"""$e^{y^2}\operatorname{erfc} y$ for $y \ge 0$, without overflow."""
    if y <= _ERFCX_SPLIT:
        return math.exp(y * y) * math.erfc(y)
    # Continued fraction of Laplace; 60 terms are far more than y > 5 needs.
    tail = y
    for n in range(60, 0, -1):
        tail = y + 0.5 * n / tail
    return 1.0 / (math.sqrt(math.pi) * tail)


def _matrix(rows: int, columns: int, entries: Mapping[tuple[int, int], float]) -> _Matrix:
    out = np.zeros((rows, columns))
    for index, value in entries.items():
        out[index] = value
    return out


def _linear(matrix: Sequence[Sequence[float]], fixed: Sequence[float]) -> _Map:
    r"""The map $v \mapsto Mv + f$."""
    m = np.array(matrix, dtype=float)
    f = np.array(fixed, dtype=float)

    def apply(values: _Vector, _: float) -> tuple[_Vector, _Matrix]:
        return m @ values + f, m

    return apply


def _pick(size: int, order: Sequence[int | None]) -> _Map:
    """Output $k$ is input ``order[k]``, or 0 where that is None."""
    return _linear(
        [[1.0 if j == i else 0.0 for j in range(size)] for i in order],
        [0.0] * len(order),
    )


def _lor_forward(w: _Vector, _: float) -> tuple[_Vector, _Matrix]:
    y0, a, x0, b = (float(v) for v in w)
    _require(b > 0.0, f"lor: B = {b} must be positive")
    root = math.sqrt(b)
    t = _matrix(
        4,
        4,
        {
            (0, 1): 1.0 / b,
            (0, 3): -a / b**2,
            (1, 2): 1.0,
            (2, 3): 0.5 / root,
            (3, 0): 1.0,
        },
    )
    return np.array([a / b, x0, root, y0]), t


def _lor_inverse(v: _Vector, _: float) -> tuple[_Vector, _Matrix]:
    height, centre, sigma, y0 = (float(u) for u in v)
    s = _matrix(
        4,
        4,
        {
            (0, 3): 1.0,
            (1, 0): sigma**2,
            (1, 2): 2.0 * height * sigma,
            (2, 1): 1.0,
            (3, 2): 2.0 * sigma,
        },
    )
    return np.array([y0, height * sigma**2, centre, sigma**2]), s


def _voigt_forward(w: _Vector, _: float) -> tuple[_Vector, _Matrix]:
    y0, area, x0, width, shape = (float(u) for u in w)
    _require(width > 0.0, f"Voigt: WG = {width} must be positive")
    _require(shape >= 0.0, f"Voigt: Shape = {shape} must not be negative")
    sigma = width / _FWHM_PER_SIGMA
    gamma = shape * width / 2.0
    y = shape * _SQRT_LN2
    scale = sigma * math.sqrt(2.0 * math.pi)
    mix = _erfcx(y)
    height = area * mix / scale
    slope = 2.0 * y * mix - 2.0 / math.sqrt(math.pi)
    t = _matrix(
        5,
        5,
        {
            (0, 1): mix / scale,
            (0, 3): -height / width,
            (0, 4): area * slope * _SQRT_LN2 / scale,
            (1, 2): 1.0,
            (2, 3): 1.0 / _FWHM_PER_SIGMA,
            (3, 3): shape / 2.0,
            (3, 4): width / 2.0,
            (4, 0): 1.0,
        },
    )
    return np.array([height, x0, sigma, gamma, y0]), t


def _voigt_inverse(v: _Vector, _: float) -> tuple[_Vector, _Matrix]:
    height, centre, sigma, gamma, y0 = (float(u) for u in v)
    _require(sigma > 0.0, f"Voigt: sigma = {sigma} must be positive")
    sign = math.copysign(1.0, gamma)
    width = _FWHM_PER_SIGMA * sigma
    shape = 2.0 * abs(gamma) / width
    y = shape * _SQRT_LN2
    scale = sigma * math.sqrt(2.0 * math.pi)
    mix = _erfcx(y)
    area = height * scale / mix
    slope = (2.0 * y * mix - 2.0 / math.sqrt(math.pi)) * _SQRT_LN2 / mix
    d_shape_sigma = -shape / sigma
    d_shape_gamma = 2.0 * sign / width
    s = _matrix(
        5,
        5,
        {
            (0, 4): 1.0,
            (1, 0): scale / mix,
            (1, 2): area / sigma - area * slope * d_shape_sigma,
            (1, 3): -area * slope * d_shape_gamma,
            (2, 1): 1.0,
            (3, 2): _FWHM_PER_SIGMA,
            (4, 2): d_shape_sigma,
            (4, 3): d_shape_gamma,
        },
    )
    return np.array([y0, area, centre, width, shape]), s


def _xoffset_forward(terms: int) -> _Map:
    r"""$A e^{-(x-x_0)/\tau}$ as $A e^{x_0/\tau} e^{-x/\tau}$, for one or two terms."""

    def apply(w: _Vector, x0: float) -> tuple[_Vector, _Matrix]:
        values = np.zeros(5)
        t = np.zeros((5, len(w)))
        values[4], t[4, 0] = w[0], 1.0
        for k in range(terms):
            a, tau = float(w[1 + 2 * k]), float(w[2 + 2 * k])
            _require(tau != 0.0, "a time constant of 0 has no curve")
            _require(x0 / tau < 700.0, f"exp(x0/tau) overflows for x0/tau = {x0 / tau}")
            factor = math.exp(x0 / tau)
            values[2 * k], values[2 * k + 1] = a * factor, 1.0 / tau
            t[2 * k, 1 + 2 * k] = factor
            t[2 * k, 2 + 2 * k] = -a * factor * x0 / tau**2
            t[2 * k + 1, 2 + 2 * k] = -1.0 / tau**2
        return values, t

    return apply


def _xoffset_inverse(terms: int) -> _Map:
    def apply(v: _Vector, x0: float) -> tuple[_Vector, _Matrix]:
        out = np.zeros(1 + 2 * terms)
        s = np.zeros((out.size, 5))
        out[0], s[0, 4] = v[4], 1.0
        for k in range(terms):
            a, rate = float(v[2 * k]), float(v[2 * k + 1])
            _require(rate != 0.0, "a rate of 0 has no time constant")
            _require(-x0 * rate < 700.0, f"exp(-x0 * rate) overflows for x0 * rate = {x0 * rate}")
            factor = math.exp(-x0 * rate)
            out[1 + 2 * k], out[2 + 2 * k] = a * factor, 1.0 / rate
            s[1 + 2 * k, 2 * k] = factor
            s[1 + 2 * k, 2 * k + 1] = -x0 * a * factor
            s[2 + 2 * k, 2 * k + 1] = -1.0 / rate**2
        return out, s

    return apply


def _peak_forward(w: _Vector, _: float) -> tuple[_Vector, _Matrix]:
    y0, a, tau1, tau2, x0 = (float(u) for u in w)
    _require(tau1 != 0.0 and tau2 != 0.0, "a time constant of 0 has no curve")
    _require(tau1 != tau2, "dblexp_peak: with tau1 = tau2 the two terms cancel")
    t = _matrix(
        5,
        5,
        {
            (0, 1): tau2 - tau1,
            (0, 2): -a,
            (0, 3): a,
            (1, 4): 1.0,
            (2, 3): -1.0 / tau2**2,
            (3, 2): -1.0 / tau1**2,
            (4, 0): 1.0,
        },
    )
    return np.array([a * (tau2 - tau1), x0, 1.0 / tau2, 1.0 / tau1, y0]), t


def _peak_inverse(v: _Vector, _: float) -> tuple[_Vector, _Matrix]:
    area, x0, lam1, lam2, y0 = (float(u) for u in v)
    _require(lam1 != 0.0 and lam2 != 0.0, "a rate of 0 has no time constant")
    _require(lam1 != lam2, "dblexp_peak has no counterpart for two equal rates")
    tau1, tau2 = 1.0 / lam2, 1.0 / lam1
    gap = tau2 - tau1
    a = area / gap
    s = _matrix(
        5,
        5,
        {
            (0, 4): 1.0,
            (1, 0): 1.0 / gap,
            (1, 2): a / gap * tau2**2,
            (1, 3): -a / gap * tau1**2,
            (2, 3): -(tau1**2),
            (3, 2): -(tau2**2),
            (4, 1): 1.0,
        },
    )
    return np.array([y0, a, tau1, tau2, x0]), s


def _power_forward(w: _Vector, _: float) -> tuple[_Vector, _Matrix]:
    y0, a, power = (float(u) for u in w)
    _require(power != 0.0, "power: with pow = 0 the curve is a constant")
    t = _matrix(4, 3, {(0, 1): 1.0, (2, 2): 1.0 / power**2, (3, 0): 1.0})
    return np.array([a, 0.0, -1.0 / power, y0]), t


def _power_inverse(v: _Vector, _: float) -> tuple[_Vector, _Matrix]:
    a, _offset, shape, y0 = (float(u) for u in v)
    _require(shape != 0.0, "power: a shape of 0 has no exponent")
    s = _matrix(3, 4, {(0, 3): 1.0, (1, 0): 1.0, (2, 2): 1.0 / shape**2})
    return np.array([y0, a, -1.0 / shape]), s


_HEIGHT_FORWARD: Final = _linear(
    [[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, math.sqrt(0.5)], [1, 0, 0, 0]],
    [0.0] * 4,
)
"""``(y0, A, x0, width)`` to height, centre, width over the root of 2, and the constant."""
_HEIGHT_INVERSE: Final = _linear(
    [[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, math.sqrt(2.0), 0]],
    [0.0] * 4,
)


def _lognormal_forward(w: _Vector, x0: float) -> tuple[_Vector, _Matrix]:
    _require(w[2] > 0.0, f"lognormal: x0 = {w[2]} must be positive")
    _require(w[3] != 0.0, "lognormal: a width of 0 has no curve")
    return _HEIGHT_FORWARD(w, x0)


def _gauss_forward(w: _Vector, x0: float) -> tuple[_Vector, _Matrix]:
    _require(w[3] != 0.0, "gauss: a width of 0 has no curve")
    return _HEIGHT_FORWARD(w, x0)


def _gauss2d_forward(w: _Vector, x0: float) -> tuple[_Vector, _Matrix]:
    _require(w[3] > 0.0 and w[5] > 0.0, "gauss2D: both widths must be positive")
    _require(abs(w[6]) <= _RHO_LIMIT, f"gauss2D: cor = {w[6]} must lie between -1 and 1")
    return _pick(7, (1, 2, 4, 3, 5, 6))(w, x0)


def _doniach_forward(w: _Vector, _: float) -> tuple[_Vector, _Matrix]:
    amp, pos, sing, fwhm = (float(u) for u in w)
    _require(fwhm > 0.0, f"DoniachSunjic: fwhm = {fwhm} must be positive")
    _require(0.0 <= sing < 1.0, f"DoniachSunjic: sing = {sing} must be in [0, 1)")
    half = fwhm / 2.0
    factor = half**sing
    t = _matrix(
        4,
        4,
        {
            (0, 0): factor,
            (0, 2): amp * factor * math.log(half),
            (0, 3): amp * factor * sing / fwhm,
            (1, 1): 1.0,
            (2, 3): 0.5,
            (3, 2): 1.0,
        },
    )
    return np.array([amp * factor, pos, half, sing]), t


def _doniach_inverse(v: _Vector, _: float) -> tuple[_Vector, _Matrix]:
    amplitude, pos, sigma, sing = (float(u) for u in v)
    _require(sigma > 0.0, f"DoniachSunjic: sigma = {sigma} must be positive")
    amp = amplitude * sigma**-sing
    s = _matrix(
        4,
        4,
        {
            (0, 0): sigma**-sing,
            (0, 2): -amp * sing / sigma,
            (0, 3): -amp * math.log(sigma),
            (1, 1): 1.0,
            (2, 3): 1.0,
            (3, 2): 2.0,
        },
    )
    return np.array([amp, pos, sing, 2.0 * sigma]), s


def _constant(suffix: str = "_offset") -> NodeShape:
    return NodeShape(model_type=ModelType.CONSTANT, factory=constant, suffix=suffix)


def _node(
    model_type: ModelType,
    factory: Callable[..., ModelNodeSpec],
    held: tuple[str, ...] = (),
) -> NodeShape:
    return NodeShape(model_type=model_type, factory=factory, held=held)


def _exponentials(held: tuple[str, ...] = ()) -> tuple[NodeShape, NodeShape]:
    kernel = _node(ModelType.DOUBLE_EXPONENTIAL, double_exponential, held)
    return kernel, _constant()


def _polynomial(terms: int, offset: bool = False) -> IgorShape:
    """``poly n`` and ``poly_XOffset n``: n is the number of terms."""
    name = f"poly_XOffset {terms}" if offset else f"poly {terms}"
    base = r"(x - x_0)" if offset else "x"
    powers = ["K_0", f"K_1 {base}", f"K_2 {base}^2", f"K_3 {base}^3"]
    names = tuple(f"K{k}" for k in range(terms))
    note = ""
    match terms:
        case 1:
            node = _node(ModelType.CONSTANT, constant)
            forward = inverse = _pick(1, (0,))
        case 2:
            node = _node(ModelType.LINEAR, linear)
            forward = inverse = _pick(2, (1, 0))
        case 3:
            node = _node(ModelType.POLYNOMIAL2, polynomial2, ("x0",))
            forward = _with_offset(_pick(3, (0, 1, 2, None)), 3)
            inverse = _pick(4, (0, 1, 2))
        case _:
            node = _node(ModelType.RATIONAL_CUBIC, rational_cubic, ("b1", "b2", "b3"))
            forward = _pick(4, (0, 1, 2, 3, None, None, None))
            inverse = _pick(7, (0, 1, 2, 3))
            note = "The cubic is the rational function with its denominator held at 1."
    return IgorShape(
        name=name,
        coefficients=names,
        formula=" + ".join(powers[:terms]),
        source=_FIT_DOCS,
        nodes=(node,),
        forward=forward,
        inverse=inverse,
        offset="x0" if offset else None,
        note=note,
    )


def _with_offset(base: _Map, index: int) -> _Map:
    """Put the offset constant into output ``index``, which no coefficient moves."""

    def apply(w: _Vector, x0: float) -> tuple[_Vector, _Matrix]:
        values, t = base(w, x0)
        values = values.copy()
        values[index] = x0
        return values, t

    return apply


def _log_forward(w: _Vector, _: float) -> tuple[_Vector, _Matrix]:
    a, b = (float(v) for v in w)
    # Divided, not multiplied by the reciprocal, which can differ in the last digit.
    t = _matrix(3, 2, {(0, 1): 1.0 / _LN10, (2, 0): 1.0})
    return np.array([b / _LN10, 0.0, a]), t


IGOR_SHAPES: Final[tuple[IgorShape, ...]] = (
    IgorShape(
        name="gauss",
        coefficients=("y0", "A", "x0", "width"),
        formula=r"y_0 + A \exp\left[-\left(\frac{x - x_0}{\mathrm{width}}\right)^2\right]",
        source=_FIT_DOCS,
        nodes=(_node(ModelType.GAUSSIAN, gaussian), _constant()),
        forward=_gauss_forward,
        inverse=_HEIGHT_INVERSE,
        note="`width` is the standard deviation times the square root of 2.",
    ),
    IgorShape(
        name="lor",
        coefficients=("y0", "A", "x0", "B"),
        formula=r"y_0 + \frac{A}{(x - x_0)^2 + B}",
        source=_FIT_DOCS,
        nodes=(_node(ModelType.LORENTZIAN, lorentzian), _constant()),
        forward=_lor_forward,
        inverse=_lor_inverse,
        note="The height is `A/B` and the half width at half maximum is the root of `B`.",
    ),
    IgorShape(
        name="Voigt",
        coefficients=("y0", "Area", "x0", "WG", "Shape"),
        formula=(
            r"y_0 + \frac{2\,\mathrm{Area}}{W_G}\sqrt{\frac{\ln 2}{\pi}}\;"
            r"K\left(\frac{2\sqrt{\ln 2}}{W_G}(x - x_0),\ \sqrt{\ln 2}\,\mathrm{Shape}\right)"
        ),
        source=_VOIGT_DOCS,
        nodes=(_node(ModelType.TRUE_VOIGT, true_voigt), _constant()),
        forward=_voigt_forward,
        inverse=_voigt_inverse,
        note=(
            "$K(X, Y) = \\mathrm{Re}\\,w(X + iY)$. `WG` is the full width of the Gaussian at half "
            "maximum, `Shape` the ratio of the Lorentzian full width to it. The page on curve "
            "fitting prints the second argument with a factor 2, which contradicts this "
            "definition of `Shape`; the pages on `VoigtPeak` and `VoigtFunc` agree with the form "
            "given here."
        ),
    ),
    IgorShape(
        name="exp",
        coefficients=("y0", "A", "B"),
        formula=r"y_0 + A e^{-Bx}",
        source=_FIT_DOCS,
        nodes=_exponentials(("A2", "lam2")),
        forward=_pick(3, (1, 2, None, None, 0)),
        inverse=_pick(5, (4, 0, 1)),
    ),
    IgorShape(
        name="exp_XOffset",
        coefficients=("y0", "A", "tau"),
        formula=r"y_0 + A e^{-(x - x_0)/\tau}",
        source=_FIT_DOCS,
        nodes=_exponentials(("A2", "lam2")),
        forward=_xoffset_forward(1),
        inverse=_xoffset_inverse(1),
        offset="x0",
        note=(
            "The kernel has no offset, so its amplitude is that at $x = 0$. Far from 0 that number "
            "is very large or very small; subtract `x0` from the axis first and give `x0 = 0`."
        ),
    ),
    IgorShape(
        name="dblexp",
        coefficients=("y0", "A1", "B1", "A2", "B2"),
        formula=r"y_0 + A_1 e^{-B_1 x} + A_2 e^{-B_2 x}",
        source=_FIT_DOCS,
        nodes=_exponentials(),
        forward=_pick(5, (1, 2, 3, 4, 0)),
        inverse=_pick(5, (4, 0, 1, 2, 3)),
    ),
    IgorShape(
        name="dblexp_XOffset",
        coefficients=("y0", "A1", "tau1", "A2", "tau2"),
        formula=r"y_0 + A_1 e^{-(x - x_0)/\tau_1} + A_2 e^{-(x - x_0)/\tau_2}",
        source=_FIT_DOCS,
        nodes=_exponentials(),
        forward=_xoffset_forward(2),
        inverse=_xoffset_inverse(2),
        offset="x0",
        note="As for `exp_XOffset`.",
    ),
    IgorShape(
        name="dblexp_peak",
        coefficients=("y0", "A", "tau1", "tau2", "x0"),
        formula=r"y_0 + A\left(-e^{-(x - x_0)/\tau_1} + e^{-(x - x_0)/\tau_2}\right)",
        source=_FIT_DOCS,
        nodes=(_node(ModelType.EXP_CONV_EXP, exp_conv_exp), _constant()),
        forward=_peak_forward,
        inverse=_peak_inverse,
        note=(
            "The curves agree for $x \\ge x_0$ only. Below the onset the kernel is 0, while the "
            "formula goes on with the other sign. The area of the kernel is $A(\\tau_2 - \\tau_1)$."
        ),
    ),
    IgorShape(
        name="sin",
        coefficients=("y0", "A", "f", "phi"),
        formula=r"y_0 + A\sin(f x + \phi)",
        source=_FIT_DOCS,
        nodes=(_node(ModelType.SINUSOID, sinusoid), _constant()),
        forward=_pick(4, (1, 2, 3, 0)),
        inverse=_pick(4, (3, 0, 1, 2)),
    ),
    IgorShape(
        name="line",
        coefficients=("a", "b"),
        formula=r"a + b x",
        source=_FIT_DOCS,
        nodes=(_node(ModelType.LINEAR, linear),),
        forward=_pick(2, (1, 0)),
        inverse=_pick(2, (1, 0)),
    ),
    _polynomial(1),
    _polynomial(2),
    _polynomial(3),
    _polynomial(4),
    _polynomial(3, offset=True),
    IgorShape(
        name="HillEquation",
        coefficients=("base", "max", "rate", "xhalf"),
        formula=(
            r"\mathrm{base} + \frac{\mathrm{max} - \mathrm{base}}"
            r"{1 + (x_{1/2}/x)^{\mathrm{rate}}}"
        ),
        source=_FIT_DOCS,
        nodes=(_node(ModelType.HILL, hill), _constant()),
        forward=_linear([[-1, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [1, 0, 0, 0]], [0.0] * 4),
        inverse=_linear([[0, 0, 0, 1], [1, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], [0.0] * 4),
        note="Defined for positive $x$.",
    ),
    IgorShape(
        name="sigmoid",
        coefficients=("base", "max", "x0", "rate"),
        formula=r"\mathrm{base} + \frac{\mathrm{max}}{1 + \exp((x_0 - x)/\mathrm{rate})}",
        source=_FIT_DOCS,
        nodes=(_node(ModelType.TANH_STEP, tanh_step), _constant()),
        forward=_linear([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 2], [1, 0, 0, 0]], [0.0] * 4),
        inverse=_linear([[0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0.5, 0]], [0.0] * 4),
        note="The width of the `tanh` step is twice `rate`.",
    ),
    IgorShape(
        name="power",
        coefficients=("y0", "A", "pow"),
        formula=r"y_0 + A x^{\mathrm{pow}}",
        source=_FIT_DOCS,
        nodes=(
            _node(ModelType.POWER_LAW_OFFSET, power_law_offset, ("offset",)),
            _constant(),
        ),
        forward=_power_forward,
        inverse=_power_inverse,
        note="Defined for positive $x$. The kernel writes the exponent as $-1/\\mathrm{shape}$.",
    ),
    IgorShape(
        name="log",
        coefficients=("a", "b"),
        formula=r"a + b \log_{10} x",
        source=_FIT_DOCS,
        nodes=(_node(ModelType.LOGARITHMIC, logarithmic, ("x_off",)), _constant()),
        forward=_log_forward,
        inverse=_linear([[0, 0, 1], [_LN10, 0, 0]], [0.0] * 2),
    ),
    IgorShape(
        name="lognormal",
        coefficients=("y0", "A", "x0", "width"),
        formula=r"y_0 + A \exp\left[-\left(\frac{\ln(x/x_0)}{\mathrm{width}}\right)^2\right]",
        source=_FIT_DOCS,
        nodes=(_node(ModelType.LOG_NORMAL, log_normal), _constant()),
        forward=_lognormal_forward,
        inverse=_HEIGHT_INVERSE,
        note="Defined for positive $x$.",
    ),
    IgorShape(
        name="gauss2D",
        coefficients=("z0", "A", "x0", "xwidth", "y0", "ywidth", "cor"),
        formula=(
            r"z_0 + A \exp\left[\frac{-(u^2 + v^2 - 2\,\mathrm{cor}\,u v)}{2(1 - \mathrm{cor}^2)}"
            r"\right],\ u = \frac{x - x_0}{\mathrm{xwidth}},\ v = \frac{y - y_0}{\mathrm{ywidth}}"
        ),
        source=_COMMAND_DOCS,
        nodes=(_node(ModelType.GAUSSIAN2D_CORR, gaussian2d_corr),),
        forward=_gauss2d_forward,
        inverse=_pick(6, (None, 0, 1, 3, 2, 4, 5)),
        zero=("z0",),
        note=(
            "The widths are standard deviations, unlike that of `gauss`. There is no constant kernel "
            "in two coordinates, so `z0` must be 0: subtract it from the data first."
        ),
    ),
    IgorShape(
        name="shifted_ln",
        coefficients=("y0", "A", "x_off"),
        formula=r"y_0 + A \ln(x_{\mathrm{off}} + x)",
        source=None,
        nodes=(_node(ModelType.LOGARITHMIC, logarithmic), _constant()),
        forward=_pick(3, (1, 2, 0)),
        inverse=_pick(3, (2, 0, 1)),
        note="Not built into the program; a common user-defined fit function.",
    ),
    IgorShape(
        name="DoniachSunjic",
        coefficients=("amp", "pos", "sing", "fwhm"),
        formula=(
            r"\frac{\mathrm{amp}\,\cos\left[\pi\,\mathrm{sing}/2 + (1 - \mathrm{sing})"
            r"\arctan u\right]}{\left((x - \mathrm{pos})^2 + \mathrm{fwhm}^2/4\right)"
            r"^{(1 - \mathrm{sing})/2}} \cdot \frac{\mathrm{fwhm}}{2},"
            r"\ u = \frac{2(x - \mathrm{pos})}{\mathrm{fwhm}}"
        ),
        source=_PEARL_DOCS,
        nodes=(_node(ModelType.DONIACH, doniach_sunjic),),
        forward=_doniach_forward,
        inverse=_doniach_inverse,
        note=(
            "Not built into the program. This is the function of the public PEARL procedures of the "
            "Paul Scherrer Institut; other procedure files may normalise it differently. `amp` is "
            "not the height of the maximum."
        ),
    ),
)
"""The table: one row per fit function."""

WITHOUT_COUNTERPART: Final[tuple[ModelType, ...]] = (
    ModelType.PCI_APPROX,
    ModelType.EXP_GAUSSIAN_LEFT,
    ModelType.EXP_CONV_EXP_STEP,
    ModelType.EXP_GAUSSIAN_STEP,
)
"""Newer line shapes of this package that no row of the table uses."""

UNMAPPABLE: Final[Mapping[str, str]] = {
    "poly2D": "the kernel poly2d has the surface of order 3 in another basis and on a rectangle "
    "that has to be given; the reference page of the models has the change of the coefficients",
    "poly": "there is a polynomial kernel for 1 to 4 terms only",
    "poly_XOffset": "the table has this function with 3 terms only",
    "ExpModGauss": (
        "the documentation of the program does not give its coefficients; the kernels "
        "exp_gaussian and exp_gaussian_left have to be set up by hand"
    ),
    "ExpConvExp": (
        "the documentation of the program does not give its coefficients; the kernel "
        "exp_conv_exp has to be set up by hand"
    ),
}
"""Functions that are refused, by the first word of their name, with the reason."""


def _row(shape: str) -> IgorShape:
    for row in IGOR_SHAPES:
        if row.name == shape:
            return row
    reason = UNMAPPABLE.get(shape.partition(" ")[0], "it is not in the table IGOR_SHAPES")
    raise UnmappableIgorShape(shape, reason)


def _offset(row: IgorShape, x0: float | None) -> float:
    if row.offset is None:
        _require(x0 is None, f"{row.name} has no offset constant; x0 must be None")
        return 0.0
    if x0 is None or not math.isfinite(x0):
        msg = f"{row.name} needs its offset constant x0, got {x0}"
        raise IgorMappingError(msg)
    return float(x0)


def _parameters(row: IgorShape, id: str) -> list[tuple[str, str, bool]]:
    """``(node id, parameter, held)`` in the order of the values of the maps."""
    return [
        (id + node.suffix, name, name in node.held)
        for node in row.nodes
        for name in CANONICAL_PARAMS[node.model_type]
    ]


def _transport(jacobian: _Matrix, covariance: _Matrix) -> _Matrix:
    """$J C J^T$; an entry that depends on an entry of $C$ which is not finite is NaN.

    An output that depends on an input of unknown variance has NaN in its whole row and column.
    """
    unknown = ~np.isfinite(covariance)
    out = jacobian @ np.where(unknown, 0.0, covariance) @ jacobian.T
    uses = (jacobian != 0.0).astype(float)
    out[uses @ (unknown | unknown.T).astype(float) @ uses.T > 0.0] = np.nan
    lost = (jacobian[:, np.diag(unknown)] != 0.0).any(axis=1)
    out[lost, :] = np.nan
    out[:, lost] = np.nan
    return out


def _square(covariance: npt.ArrayLike, size: int) -> _Matrix:
    matrix = np.array(covariance, dtype=float)  # None becomes NaN
    _require(
        matrix.shape == (size, size),
        f"the covariance must be {size} by {size}, got {matrix.shape}",
    )
    return matrix


def from_igor(
    shape: str,
    id: str,
    coefficients: Sequence[float],
    *,
    x0: float | None = None,
    covariance: npt.ArrayLike | None = None,
) -> IgorImport:
    """Write a fit function of Igor Pro as nodes.

    Args:
        shape (str): Name of the function, a ``name`` of `IGOR_SHAPES`.
        id (str): Identifier of the first node; a constant is ``<id>_offset``.
        coefficients (Sequence[float]): The coefficient wave, in the order of the row.
        x0 (float | None): The offset constant, for the functions that have one.
        covariance (numpy.typing.ArrayLike | None): Covariance of the coefficients, in their order.

    Returns:
        The nodes, their free parameters and, if one was given, the covariance of those.

    Raises:
        UnmappableIgorShape: If the function cannot be written as nodes.
        IgorMappingError: If the coefficients do not fit the function.
    """
    row = _row(shape)
    constant = _offset(row, x0)
    w = np.array(coefficients, dtype=float)
    _require(
        w.shape == (len(row.coefficients),) and bool(np.isfinite(w).all()),
        f"{shape} takes the finite coefficients {row.coefficients}",
    )
    for name in row.zero:
        value = w[row.coefficients.index(name)]
        _require(
            value == 0.0,
            f"{shape}: {name} = {value} must be 0, no kernel can carry it; subtract it from the "
            "data first",
        )
    with _in_float_range(shape):
        values, jacobian = row.forward(w, constant)
    _require(bool(np.isfinite(values).all()), f"{shape}: a parameter is not finite")
    parameters = _parameters(row, id)
    nodes = []
    start = 0
    for node in row.nodes:
        names = CANONICAL_PARAMS[node.model_type]
        arguments: dict[str, float | bool] = {}
        for name, value in zip(names, values[start : start + len(names)], strict=True):
            arguments[name] = float(value)
            if name in node.held:
                arguments[f"{name}_vary"] = False
        nodes.append(node.factory(id + node.suffix, **arguments))
        start += len(names)
    free = [k for k, (_, _, held) in enumerate(parameters) if not held]
    moved = None
    if covariance is not None:
        matrix = _square(covariance, len(row.coefficients))
        moved = _transport(jacobian[free], matrix)
    return IgorImport(
        shape=shape,
        nodes=tuple(nodes),
        param_order=tuple(f"{parameters[k][0]}.{parameters[k][1]}" for k in free),
        covariance=moved,
    )


def to_igor(
    shape: str,
    id: str,
    values: Mapping[str, float],
    *,
    x0: float | None = None,
    covariance: npt.ArrayLike | None = None,
    param_order: Sequence[str] | None = None,
    held: Collection[str] = (),
) -> IgorCoefficients:
    """Give the coefficients of a fit function of Igor Pro for the parameters of its nodes.

    For a result of [`fit`][spectrafit_core.fit], give the values of ``result.params``,
    ``result.covariance`` and ``result.covariance_param_order``. Parameters of other nodes in them
    are left out. A shared parameter of the graph stands there under its own name: rename it to
    ``node.param`` of this function, in ``values`` and in ``param_order``.

    Args:
        shape (str): Name of the function, a ``name`` of `IGOR_SHAPES`.
        id (str): The identifier given to [`from_igor`][spectrafit_core.interop.igor.from_igor].
        values (Mapping[str, float]): Parameter values by ``node.param``. A parameter the function
            has no coefficient for may be left out, unless ``values`` has shared parameters.
        x0 (float | None): The offset constant, for the functions that have one.
        covariance (numpy.typing.ArrayLike | None): Covariance of the parameters; an entry that is
            None or not finite is unknown.
        param_order (Sequence[str] | None): The names that index ``covariance``.
        held (Collection[str]): Parameters, as ``node.param``, that the fit held fixed
            (``vary=False``): their variance is 0. A parameter that neither ``param_order`` nor
            ``held`` names has an unknown variance, as a tied one: a result does not say why it
            left a parameter out. Those without a coefficient need no mention. Names of other
            nodes are left out if ``values`` has them; any other name is refused.

    Returns:
        The coefficients and, if a covariance was given, their covariance.

    Raises:
        UnmappableIgorShape: If the function cannot be written as nodes.
        IgorMappingError: If a value is missing, the function cannot express the values, or a
            parameter is in both ``held`` and ``param_order``, or ``held`` is a plain string or
            names no parameter.
    """
    row = _row(shape)
    constant = _offset(row, x0)
    parameters = _parameters(row, id)
    _require(not isinstance(held, str), f"held takes a collection of names, got {held!r}")
    stray = sorted(set(held) - {f"{node}.{name}" for node, name, _ in parameters} - set(values))
    _require(not stray, f"held names no parameter with {', '.join(stray)}")
    vector = np.zeros(len(parameters))
    # The name of a node's parameter has a dot, that of a shared parameter has none.
    shared = sorted(key for key in values if "." not in key)
    for k, (node, name, without_coefficient) in enumerate(parameters):
        key = f"{node}.{name}"
        if without_coefficient:
            _require(
                key in values or not shared,
                f"{shape} has no coefficient for {key}, and it may be one of the shared parameters "
                f"{', '.join(shared)}: give its value",
            )
            # A held parameter is 0, or the offset constant where it is one.
            vector[k] = constant if name == "x0" else 0.0
            _require(
                key not in values or values[key] == vector[k],
                f"{shape} has no coefficient for {key}: it must be {vector[k]}",
            )
        else:
            _require(key in values, f"{shape} needs a value for {key}")
            _require(math.isfinite(values[key]), f"{shape}: {key} = {values[key]} is not finite")
            vector[k] = values[key]
    with _in_float_range(shape):
        out, jacobian = row.inverse(vector, constant)
    moved = None
    if covariance is not None:
        if param_order is None:
            msg = "a covariance needs the param_order that indexes it"
            raise IgorMappingError(msg)
        matrix = _square(covariance, len(param_order))
        place = {name: k for k, name in enumerate(param_order)}
        both = sorted(set(held) & set(place))
        _require(not both, f"held and param_order both name {', '.join(both)}")
        full = np.zeros((len(parameters), len(parameters)))
        own = []
        for k, (node, name, without_coefficient) in enumerate(parameters):
            key = f"{node}.{name}"
            if without_coefficient or key in held:
                continue
            if key in place:
                own.append((k, place[key]))
            else:
                full[k, k] = np.nan
        for i, a in own:
            for j, b in own:
                full[i, j] = matrix[a, b]
        moved = _transport(jacobian, full)
    return IgorCoefficients(
        shape=shape,
        names=row.coefficients,
        coefficients=tuple(float(v) for v in out),
        covariance=moved,
    )


def log(id: str, *, a: float, b: float) -> tuple[ModelNodeSpec, ...]:
    r"""The nodes of the built-in ``log``, $a + b\log_{10} x$.

    The logarithm of the kernel is the natural one, so its amplitude is $b / \ln 10$. The shift of the
    axis is held at 0.

    Args:
        id (str): Identifier of the logarithm; the constant is ``<id>_offset``.
        a (float): Value at $x = 1$.
        b (float): Rise per decade.

    Returns:
        A ``logarithmic`` and a ``constant`` node.
    """
    return from_igor("log", id, (a, b)).nodes


def shifted_ln(
    id: str,
    *,
    y0: float,
    amplitude: float,
    x_off: float,
) -> tuple[ModelNodeSpec, ...]:
    r"""The nodes of $y_0 + A\ln(x_{\mathrm{off}} + x)$, a common user-defined fit function.

    Args:
        id (str): Identifier of the logarithm; the constant is ``<id>_offset``.
        y0 (float): Constant $y_0$.
        amplitude (float): Factor $A$ of the logarithm.
        x_off (float): Shift of the axis, free in a fit.

    Returns:
        A ``logarithmic`` and a ``constant`` node.
    """
    return from_igor("shifted_ln", id, (y0, amplitude, x_off)).nodes
