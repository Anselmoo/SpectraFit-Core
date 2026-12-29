r"""``polynomial2``: a quadratic background in coefficient form about a fixed $x_0$.

$$
f(x) = c_0 + c_1 u + c_2 u^2, \qquad u = x - x_0
$$

$x_0$ is a constant the caller gives. A free one would be redundant with $c_0$ and
$c_1$, so a fit refuses it, and it has no default. Every reference value comes from
outside the library: exact rational arithmetic for the values, the closed form for the Jacobian, a numpy
QR factorisation for the fits.
"""

from __future__ import annotations

import json
from fractions import Fraction

import numpy as np
import pytest
import spectrafit_core as sf
from spectrafit_core import FitOptions, MeasurementData, ModelNodeSpec, ModelType, Parameter, _core
from spectrafit_core.exceptions import SpecError
from spectrafit_core.testing import check_jvp

EPS = float(np.finfo(float).eps)
COEFFICIENTS = ("c0", "c1", "c2")
#: (axis, x0): a centred axis, and an energy axis far from 0.
AXES = {
    "centred": (np.linspace(-5.0, 5.0, 101), 0.0),
    "energy": (np.linspace(7100.0, 7200.0, 201), 7150.0),
    # x - x0 is rounded at many points here (asserted below).
    "inexact": (np.linspace(-5.1, 5.3, 101), 0.1),
}
#: Coefficients per axis, of a size that makes every term matter.
TRUTH = {
    "centred": (2.0, -0.7, 0.35),
    "energy": (120.0, -0.8, 0.013),
    "inexact": (2.0, -0.7, 0.35),
}
NOISE_SEED = 20261219


def _graph(c: tuple[float, float, float], x0: float, **extra: object):
    node = sf.polynomial2("bg", c0=c[0], c1=c[1], c2=c[2], x0=x0, **extra)
    return sf.compose([node]).build()


def _evaluate(graph, x: np.ndarray) -> np.ndarray:
    data = MeasurementData(x=x.tolist(), y=[0.0] * x.size)
    params = {f"{n.id}.{k}": p.value for n in graph.nodes for k, p in n.parameters.items()}
    return np.asarray(sf.evaluate(graph, params, data), dtype=float)


def _qr_reference(
    x: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    x0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least squares by QR: the coefficients and their standard errors."""
    u = x - x0
    design = np.stack([np.ones_like(u), u, u * u], axis=1) / sigma[:, None]
    scale = np.linalg.norm(design, axis=0)
    q, r = np.linalg.qr(design / scale)
    inverse = np.linalg.inv(r)
    c = inverse @ (q.T @ (y / sigma)) / scale
    return c, np.sqrt((inverse**2).sum(axis=1)) / scale


def _data(axis: str, c: tuple[float, float, float]) -> tuple[MeasurementData, np.ndarray]:
    x, x0 = AXES[axis]
    u = x - x0
    clean = c[0] + c[1] * u + c[2] * u * u
    sigma = 0.05 * (1.0 + 0.5 * np.sin(np.arange(x.size)))
    y = clean + sigma * np.random.default_rng(NOISE_SEED).standard_normal(x.size)
    return MeasurementData(x=x.tolist(), y=y.tolist(), sigma=sigma.tolist()), sigma


@pytest.mark.parametrize("axis", AXES)
def test_values_match_exact_arithmetic(axis: str) -> None:
    x, x0 = AXES[axis]
    c = TRUTH[axis]
    got = _evaluate(_graph(c, x0), x)
    for xi, value in zip(x.tolist(), got.tolist(), strict=True):
        u = Fraction(xi) - Fraction(x0)
        terms = [Fraction(c[0]), Fraction(c[1]) * u, Fraction(c[2]) * u * u]
        bound = 4 * Fraction(EPS) * sum(abs(t) for t in terms)
        assert abs(Fraction(value) - sum(terms)) <= bound, (xi, value)


def test_the_inexact_axis_rounds() -> None:
    x, x0 = AXES["inexact"]
    rounded = [Fraction(xi - x0) != Fraction(xi) - Fraction(x0) for xi in x.tolist()]
    assert sum(rounded) >= 20


@pytest.mark.parametrize("axis", AXES)
def test_jacobian_is_the_closed_form(axis: str) -> None:
    x, x0 = AXES[axis]
    c = TRUTH[axis]
    params = dict(zip(COEFFICIENTS, c, strict=True)) | {"x0": x0}
    meta, jacobian = _core.kernel_jacobian("polynomial2", json.dumps(params), x)
    names = json.loads(meta)["param_names"]
    u = x - x0
    closed = {"c0": np.ones_like(u), "c1": u, "c2": u * u, "x0": -(c[1] + 2.0 * c[2] * u)}
    for name in COEFFICIENTS:
        np.testing.assert_array_equal(jacobian[:, names.index(name)], closed[name])
    np.testing.assert_allclose(jacobian[:, names.index("x0")], closed["x0"], rtol=4 * EPS)


@pytest.mark.parametrize("axis", AXES)
def test_check_jvp_accepts_the_jacobian(axis: str) -> None:
    x, x0 = AXES[axis]
    params = dict(zip(COEFFICIENTS, TRUTH[axis], strict=True)) | {"x0": x0}
    report = check_jvp(ModelType.POLYNOMIAL2, params, x[5:-5:10])
    assert report.passed, report


@pytest.mark.parametrize("solver", ["lm", "trf", "auto", "varpro"])
@pytest.mark.parametrize("axis", AXES)
def test_weighted_fit_matches_qr(axis: str, solver: str) -> None:
    x, x0 = AXES[axis]
    truth = TRUTH[axis]
    data, sigma = _data(axis, truth)
    start = (truth[0] * 0.5, truth[1] + 0.3, truth[2] * 1.5)
    result = sf.fit(_graph(start, x0), data, FitOptions(solver=solver))
    c, stderr = _qr_reference(x, np.asarray(data.y), sigma, x0)
    assert result.success, result.message
    for k, name in enumerate(COEFFICIENTS):
        parameter = result.parameters[f"bg.{name}"]
        assert abs(parameter.value - c[k]) <= 1e-6 * stderr[k], name
        assert parameter.stderr == pytest.approx(stderr[k], rel=1e-8, abs=0.0), name
    assert result.parameters["bg.x0"].value == x0


@pytest.mark.parametrize("solver", ["lm", "trf", "auto"])
@pytest.mark.parametrize("axis", AXES)
@pytest.mark.parametrize("flat", [("c2",), ("c1", "c2")])
def test_a_vanishing_curvature_stays_determined(
    axis: str,
    solver: str,
    flat: tuple[str, ...],
) -> None:
    _, x0 = AXES[axis]
    truth = tuple(
        0.0 if name in flat else value
        for name, value in zip(COEFFICIENTS, TRUTH[axis], strict=True)
    )
    data, _ = _data(axis, truth)
    result = sf.fit(_graph(truth, x0), data, FitOptions(solver=solver))
    assert result.success, result.message
    for name in COEFFICIENTS:
        stderr = result.parameters[f"bg.{name}"].stderr
        assert stderr is not None, name
        assert np.isfinite(stderr), name
        assert stderr > 0.0, name
    assert not [w for w in result.warnings if w.kind == "parameter_unidentified"]


@pytest.mark.parametrize("axis", AXES)
def test_same_curve_as_the_vertex_form(axis: str) -> None:
    x, x0 = AXES[axis]
    a, center, offset = 0.013, x0 + 1.25, 3.0
    d = x0 - center
    c = (a * d * d + offset, 2.0 * a * d, a)
    curve = _evaluate(_graph(c, x0), x)
    kernel = _evaluate(
        sf.compose([sf.quadratic("q", amplitude=a, center=center, offset=offset)]).build(),
        x,
    )
    u = x - x0
    bound = 4 * EPS * (abs(c[0]) + np.abs(c[1] * u) + np.abs(c[2] * u * u))
    # The vertex form in exact arithmetic, outside the library.
    exact = [
        Fraction(a) * (Fraction(xi) - Fraction(center)) ** 2 + Fraction(offset) for xi in x.tolist()
    ]
    for value, reference, limit in zip(curve.tolist(), exact, bound.tolist(), strict=True):
        assert abs(Fraction(value) - reference) <= Fraction(limit)
    assert np.all(np.abs(curve - kernel) <= bound)


@pytest.mark.parametrize("solver", ["auto", "varpro"])
def test_a_peak_on_the_background_agrees_between_solvers(solver: str) -> None:
    """Variable projection treats the three coefficients as linear and x0 as a constant."""
    x, x0 = AXES["energy"]
    c = TRUTH["energy"]
    u = x - x0
    peak = 20.0 * np.exp(-0.5 * ((x - 7162.0) / 4.0) ** 2)
    noise = 0.05 * np.random.default_rng(NOISE_SEED).standard_normal(x.size)
    y = c[0] + c[1] * u + c[2] * u * u + peak + noise
    data = MeasurementData(x=x.tolist(), y=y.tolist(), sigma=[0.05] * x.size)
    graph = sf.compose(
        [
            sf.gaussian("g", amplitude=15.0, center=7160.0, sigma=5.0),
            sf.polynomial2("bg", c0=100.0, c1=0.0, c2=0.0, x0=x0),
        ],
    ).build()
    reference = sf.fit(graph, data, FitOptions(solver="lm"))
    result = sf.fit(graph, data, FitOptions(solver=solver))
    assert reference.success, reference.message
    assert result.success, result.message
    for key, parameter in reference.parameters.items():
        if key == "bg.x0":
            assert result.parameters[key].value == x0
            continue
        other = result.parameters[key]
        assert abs(other.value - parameter.value) <= 1e-5 * parameter.stderr, key
        assert other.stderr == pytest.approx(parameter.stderr, rel=1e-5, abs=0.0), key


@pytest.mark.parametrize("solver", ["lm", "auto", "varpro"])
def test_fixed_and_bounded_coefficients(solver: str) -> None:
    """A fixed c1 stays in the model, and a bound on c2 holds."""
    x, x0 = AXES["centred"]
    u = x - x0
    y = 2.0 + 2.0 * u + 0.35 * u * u
    data = MeasurementData(x=x.tolist(), y=y.tolist())
    fixed = sf.fit(
        _graph((1.0, 2.0, 0.1), x0, c1_vary=False),
        data,
        FitOptions(solver=solver),
    ).parameters
    assert fixed["bg.c1"].value == 2.0
    assert fixed["bg.c0"].value == pytest.approx(2.0, rel=1e-9)
    assert fixed["bg.c2"].value == pytest.approx(0.35, rel=1e-9)

    bounded = sf.fit(_graph((1.0, 1.0, 0.05), x0, c2_max=0.1), data, FitOptions(solver=solver))
    c0 = float(np.mean(y - 2.0 * u - 0.1 * u * u))  # u is symmetric, so c1 decouples
    assert bounded.parameters["bg.c2"].value == pytest.approx(0.1, rel=1e-6)
    assert bounded.parameters["bg.c1"].value == pytest.approx(2.0, rel=1e-6)
    assert bounded.parameters["bg.c0"].value == pytest.approx(c0, rel=1e-6)


def test_the_check_covers_a_background_of_the_second_dataset() -> None:
    data, _ = _data("centred", TRUTH["centred"])
    nodes = [
        sf.constant("k", c=1.0, dataset_index=0),
        sf.polynomial2("bg", c0=1.0, c1=0.0, c2=0.0, x0=0.0, x0_vary=True, dataset_index=1),
    ]
    with pytest.raises(SpecError, match=r"bg\.x0") as caught:
        sf.fit(sf.compose(nodes).build(), [data, data], FitOptions())
    assert caught.value.kind == "invalid_option"


def _node(**x0: object) -> ModelNodeSpec:
    parameters = {name: Parameter(value=1.0) for name in COEFFICIENTS}
    if x0:
        parameters["x0"] = Parameter.model_validate(x0)
    return ModelNodeSpec(id="bg", model_type=ModelType.POLYNOMIAL2, parameters=parameters)


_EVERY_ROUTE = pytest.mark.parametrize(
    "solver",
    ["lm", "trf", "auto", "varpro", "global", "irls:huber"],
)


def test_the_factory_needs_x0() -> None:
    with pytest.raises(TypeError, match="missing required parameter 'x0'"):
        sf.polynomial2("bg", c0=1.0, c1=0.0, c2=0.0)


@_EVERY_ROUTE
def test_a_missing_x0_is_refused(solver: str) -> None:
    data, _ = _data("centred", TRUTH["centred"])
    with pytest.raises(SpecError) as caught:
        sf.fit(sf.FitGraph(nodes=[_node()]), data, FitOptions(solver=solver))
    assert caught.value.kind == "missing_parameter"
    assert (caught.value.node, caught.value.param) == ("bg", "x0")


def _assert_refused(graph, solver: str, reason: str) -> None:
    data, _ = _data("centred", TRUTH["centred"])
    with pytest.raises(SpecError, match=rf"'bg\.x0' is a constant .* must not {reason}") as caught:
        sf.fit(graph, data, FitOptions(solver=solver))
    assert caught.value.kind == "invalid_option"
    assert (caught.value.node, caught.value.param) == ("bg", "x0")


@_EVERY_ROUTE
def test_a_varying_x0_is_refused(solver: str) -> None:
    # ``vary`` is true by default on a node built by hand.
    _assert_refused(sf.FitGraph(nodes=[_node(value=0.0)]), solver, "vary")
    _assert_refused(_graph(TRUTH["centred"], 0.0, x0_vary=True), solver, "vary")


@_EVERY_ROUTE
def test_a_tied_x0_is_refused(solver: str) -> None:
    other = sf.constant("k", c=0.5)
    by_expr = sf.polynomial2("bg", c0=1.0, c1=0.0, c2=0.0, x0=0.0, x0_expr="k.c")
    _assert_refused(sf.compose([other, by_expr]).build(), solver, "be tied")
    node = sf.polynomial2("bg", c0=1.0, c1=0.0, c2=0.0, x0=0.0)
    by_edge = sf.compose([other, node]).bind("k.c", to="bg.x0").build()
    _assert_refused(by_edge, solver, "be tied")


def test_the_factory_fixes_x0() -> None:
    node = sf.polynomial2("bg", c0=1.0, c1=2.0, c2=3.0, x0=7150.0)
    assert not node.parameters["x0"].vary
    assert all(node.parameters[name].vary for name in COEFFICIENTS)


def test_centring_removes_the_correlations(record_property) -> None:
    """Shown, with a loose check: why the axis is centred."""
    x, centre = AXES["energy"]

    def worst(x0: float) -> float:
        u = x - x0
        design = np.stack([np.ones_like(u), u, u * u], axis=1)
        r = np.linalg.qr(design / np.linalg.norm(design, axis=0), mode="r")
        covariance = np.linalg.inv(r) @ np.linalg.inv(r).T
        d = np.sqrt(np.diag(covariance))
        correlation = covariance / np.outer(d, d)
        return float(np.abs(correlation[np.triu_indices(3, 1)]).max())

    centred, uncentred = worst(centre), worst(0.0)
    record_property("largest_correlation_centred", centred)
    record_property("largest_correlation_about_zero", uncentred)
    print(f"largest |correlation|: {centred:.4f} at x0 = 7150, {uncentred:.10f} at x0 = 0")
    assert centred < 0.8
    assert uncentred > 0.999
