"""``FitGraph.derived``: quantities a graph asks for, with standard errors.

The reference for value and standard error is the ``uncertainties`` package, which
propagates the fitted values and their full covariance by its own derivatives.
"""

from __future__ import annotations

import json
import math
from importlib import import_module

import numpy as np
import pytest
from pydantic import ValidationError
from spectrafit_core import (
    ExprEdge,
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    Parameter,
    fit,
)
from spectrafit_core.exceptions import SpecificationError

_X = np.linspace(-6.0, 6.0, 121)
_NOISE = 0.02


def _curve(b_sigma: float) -> list[float]:
    y = 3.0 * np.exp(-0.5 * ((_X + 1.0) / 0.9) ** 2)
    y += 1.5 * np.exp(-0.5 * ((_X - 1.2) / b_sigma) ** 2)
    return (y + _NOISE * np.random.default_rng(11).standard_normal(_X.size)).tolist()


_DATA = MeasurementData(x=_X.tolist(), y=_curve(1.8), sigma=[_NOISE] * _X.size)


def _peak(node: str, amplitude: float, center: float, sigma: Parameter) -> ModelNodeSpec:
    parameters = {
        "amplitude": Parameter(value=amplitude),
        "center": Parameter(value=center),
        "sigma": sigma,
    }
    return ModelNodeSpec(id=node, model_type="gaussian", parameters=parameters)


def _graph(
    derived: dict[str, str],
    *,
    tied: bool = False,
    b_sigma: Parameter | None = None,
) -> FitGraph:
    """Two overlapping peaks; ``tied`` sets the width of ``b`` to twice that of ``a``."""
    tie = ExprEdge(target_node="b", target_param="sigma", expression="2 * a.sigma")
    return FitGraph(
        nodes=[
            _peak("a", 2.5, -0.9, Parameter(value=1.0)),
            _peak("b", 1.2, 1.1, b_sigma or Parameter(value=1.6)),
        ],
        expr_edges=[tie] if tied else [],
        derived=derived,
    )


_QUANTITIES = {
    "ratio": "a.amplitude / b.amplitude",
    "distance": "sqrt((b.center - a.center)^2)",
    "share": "part_a / (part_a + b.amplitude * b.sigma)",
    "part_a": "a.amplitude * a.sigma",
    "inverse_square": "1 / a.sigma ** 2",
}


def _expected(result: FitResult, *, tied: bool) -> dict[str, object]:
    uncertainties = pytest.importorskip("uncertainties")
    umath = pytest.importorskip("uncertainties.umath")
    order = result.covariance_param_order
    assert order is not None
    values = [result.parameters[key].value for key in order]
    p = dict(zip(order, uncertainties.correlated_values(values, result.covariance), strict=True))
    if tied:
        p["b.sigma"] = 2.0 * p["a.sigma"]
    part_a = p["a.amplitude"] * p["a.sigma"]
    return {
        "ratio": p["a.amplitude"] / p["b.amplitude"],
        "distance": umath.sqrt((p["b.center"] - p["a.center"]) ** 2),
        "share": part_a / (part_a + p["b.amplitude"] * p["b.sigma"]),
        "part_a": part_a,
        "inverse_square": 1.0 / p["a.sigma"] ** 2,
    }


@pytest.mark.parametrize(
    ("solver", "tied"),
    [("lm", False), ("lm", True), ("trf", True), ("irls", True), ("varpro", False)],
)
def test_values_and_errors_match_an_independent_propagation(solver: str, tied: bool) -> None:
    result = fit(_graph(_QUANTITIES, tied=tied), _DATA, FitOptions(solver=solver))
    assert result.success, result.message
    expected = _expected(result, tied=tied)
    for name, want in expected.items():
        got = result.derived[name]
        assert got.value == pytest.approx(want.nominal_value, rel=1e-13, abs=0.0), name
        assert got.stderr == pytest.approx(want.std_dev, rel=1e-6, abs=0.0), name
        assert (got.stderr_reason, got.fold, got.fold_distance_se) == (None, None, None)


def test_the_cross_terms_of_the_covariance_count() -> None:
    result = fit(_graph(_QUANTITIES), _DATA)
    a, s = (result.parameters[f"a.{k}"] for k in ("amplitude", "sigma"))
    uncorrelated = math.hypot(s.value * a.stderr, a.value * s.stderr)
    assert abs(result.derived["part_a"].stderr / uncorrelated - 1.0) > 0.02


def test_an_expression_for_the_area_is_the_built_in_area() -> None:
    root = repr(math.sqrt(2.0 * math.pi))
    result = fit(_graph({"mine": f"a.amplitude * a.sigma * {root}"}), _DATA)
    mine, area = result.derived["mine"], result.derived["a.area"]
    assert mine.value == pytest.approx(area.value, rel=1e-14)
    assert mine.stderr == pytest.approx(area.stderr, rel=1e-12)


def test_a_copy_of_a_parameter_has_its_standard_error() -> None:
    result = fit(_graph({"width": "a.sigma", "twice": "-2 * a.sigma"}), _DATA)
    sigma = result.parameters["a.sigma"]
    assert (result.derived["width"].value, result.derived["width"].stderr) == (
        sigma.value,
        sigma.stderr,
    )
    assert result.derived["twice"].stderr == 2.0 * sigma.stderr


def test_the_fit_does_not_depend_on_the_quantities() -> None:
    plain = fit(_graph({}), _DATA).model_dump()
    asked = fit(_graph(_QUANTITIES), _DATA).model_dump()
    assert set(asked["derived"]) - set(plain["derived"]) == set(_QUANTITIES)
    for name in _QUANTITIES:
        del asked["derived"][name]
    assert asked == plain


def test_the_reasons_for_no_standard_error() -> None:
    held = Parameter(value=1.0, min=0.5, max=1.2)
    derived = {
        "bounded": "a.sigma / b.sigma",
        "constant": "2 * 3",
        "free": "a.sigma",
        "fails": "1 / (a.sigma - a.sigma)",
        "follows": "fails + 1",
        "root": "sqrt(0 - a.amplitude)",
    }
    result = fit(_graph(derived, b_sigma=held), _DATA)
    assert result.parameters["b.sigma"].at_bound == "upper"
    got = {k: v for k, v in result.derived.items() if "." not in k}
    assert set(got) == {"bounded", "constant", "free"}, "no entry without a finite value"
    assert (got["bounded"].stderr, got["bounded"].stderr_reason) == (None, "at_bound")
    assert (got["constant"].value, got["constant"].stderr_reason) == (6.0, "no_free_dependency")
    assert got["free"].stderr is not None

    mirrored = _DATA.model_copy(update={"y": _DATA.y[::-1]})
    stopped = fit(_graph({"free": "a.sigma"}), mirrored, FitOptions(max_iterations=1))
    assert stopped.success is False
    assert stopped.derived["free"].stderr_reason == "fit_failed"


_REFUSED = {
    "unknown node": ({"r": "a.amplitude / c.amplitude"}, "unknown_derived_name", "'c.amplitude'"),
    "unknown parameter": ({"r": "a.height"}, "unknown_derived_name", "'a.height'"),
    "unknown quantity": ({"r": "a.amplitude / total"}, "unknown_derived_name", "'total'"),
    "cycle": ({"p": "q + 1", "q": "2 * p"}, "derived_cycle", "p -> q -> p"),
    "itself": ({"p": "p"}, "derived_cycle", "p -> p"),
    "syntax": ({"p": "a.sigma +"}, "invalid_expression", "'p' does not parse"),
    "name": ({"a.p": "a.sigma"}, "invalid_identifier", "'a.p'"),
}


@pytest.mark.parametrize(("derived", "kind", "text"), _REFUSED.values(), ids=_REFUSED)
def test_a_wrong_quantity_is_refused_before_there_are_data(
    derived: dict[str, str],
    kind: str,
    text: str,
) -> None:
    with pytest.raises(ValidationError, match=text):
        _graph(derived)
    request = json.loads(_graph({}).model_dump_json()) | {"derived": derived}
    core = import_module("spectrafit_core._core")
    problems = json.loads(core.validate_graph(json.dumps(request)))
    assert [problem["kind"] for problem in problems] == [kind]
    with pytest.raises(SpecificationError, match=text) as refused:
        core.fit(json.dumps(request), _DATA.model_dump_json(), FitOptions().model_dump_json())
    assert refused.value.kind == kind


def test_only_a_graph_with_quantities_is_written_in_the_new_version() -> None:
    plain = json.loads(_graph({}).model_dump_json())
    assert plain["schema_version"] == "0.1"
    assert set(plain) == {"schema_version", "nodes", "expr_edges"}
    asked = _graph(_QUANTITIES)
    written = json.loads(asked.model_dump_json())
    assert (written["schema_version"], written["derived"]) == ("0.2", _QUANTITIES)
    assert FitGraph.model_validate_json(asked.model_dump_json()) == asked


def test_quantities_set_after_construction_are_written_in_the_new_version() -> None:
    copied = _graph({}).model_copy(update={"derived": _QUANTITIES})
    assigned = _graph({})
    assigned.derived = _QUANTITIES
    for graph in (copied, assigned):
        assert json.loads(graph.model_dump_json()) == json.loads(
            _graph(_QUANTITIES).model_dump_json(),
        )
        assert graph.model_dump()["schema_version"] == "0.2"
