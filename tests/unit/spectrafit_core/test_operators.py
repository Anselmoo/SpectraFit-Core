"""Operators in the Python API: building, refusing, storing, fitting."""

from __future__ import annotations

import json
import subprocess
import sys
import time

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.interpolate import PchipInterpolator
from spectrafit_core import (
    Budget,
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    Operator,
    OutOfTableError,
    Parameter,
    ReferenceTable,
    SpecError,
    SpectraFitError,
    describe,
    evaluate,
    evaluate_components,
    fit,
    reference,
)
from spectrafit_core.compose import irf_exp, kinetic_species

X = np.linspace(0.0, 10.0, 201)
SHAPES = {"line": {"amplitude": 2.0, "center": 4.0, "sigma": 0.5}, "bg": {"c": 0.3}}


def _nodes(**line: object) -> list[ModelNodeSpec]:
    parameters = {k: Parameter(value=v) for k, v in SHAPES["line"].items()}
    return [
        ModelNodeSpec(id="line", model_type="gaussian", parameters=parameters, **line),
        ModelNodeSpec(id="bg", model_type="constant", parameters={"c": Parameter(value=0.3)}),
    ]


def _resolution(**changes: object) -> Operator:
    fields = {
        "id": "res",
        "kind": "broaden",
        "inputs": ["line"],
        "kernel": "gaussian",
        "parameters": {"sigma": Parameter(value=0.3, vary=False)},
    }
    return Operator(**(fields | changes))


def _shirley() -> Operator:
    return Operator(
        id="loss",
        kind="shirley",
        inputs=["res"],
        energy_axis="binding",
        parameters={"k": Parameter(value=0.1)},
    )


def _graph() -> FitGraph:
    return FitGraph(nodes=_nodes(), operators=[_resolution(), _shirley()])


def _data() -> MeasurementData:
    width = np.hypot(0.5, 0.3)
    y = 2.0 * 0.5 / width * np.exp(-0.5 * ((X - 4.0) / width) ** 2)
    area = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1])) * (X[1] - X[0])])
    return MeasurementData(x=X, y=y + 0.1 * area + 0.3)


def test_a_fit_names_operators_and_their_parameters() -> None:
    graph = _graph()
    data = _data()
    data.sigma = [0.01] * X.size
    result = fit(graph, data, FitOptions(solver="auto"))
    assert result.success
    assert result.parameters["loss.k"].value == pytest.approx(0.1, rel=1e-6)
    assert result.parameters["line.sigma"].value == pytest.approx(0.5, rel=1e-6)
    assert set(result.components) == {"line", "bg", "loss"}
    total = np.sum([result.components[k] for k in result.components], axis=0)
    np.testing.assert_allclose(total, result.best_fit, atol=1e-13)
    runs = {run.operator: run for run in result.operators}
    # 8 sigma are 48 steps to each side, and more than 64 points are transformed.
    assert (runs["res"].path, runs["res"].kernel_points) == ("fft", 97)
    assert runs["res"].window == pytest.approx(2.4)
    assert runs["loss"].path == "cumulative"
    assert runs["loss"].window is None
    again = FitResult.model_validate_json(result.model_dump_json())
    assert again.operators == result.operators


def test_a_graph_with_operators_is_written_as_format_0_2_and_read_back() -> None:
    graph = _graph()
    written = json.loads(graph.model_dump_json())
    assert written["schema_version"] == "0.2"
    assert "window" not in written["operators"][0]
    assert FitGraph.model_validate(written) == graph
    assert json.loads(graph.to_canonical_json())["operators"][0]["id"] == "loss"


def test_a_graph_without_operators_does_not_mention_them() -> None:
    graph = FitGraph(nodes=_nodes())
    assert "operators" not in json.loads(graph.model_dump_json())
    result = fit(graph, MeasurementData(x=X, y=_data().y), FitOptions())
    assert "operators" not in json.loads(result.model_dump_json())


@pytest.mark.parametrize(
    ("operator", "line", "words"),
    [
        (_resolution(inputs=["nobody"]), {}, "neither a node nor an operator"),
        (_resolution(), {"dataset_index": 0}, "dataset_index"),
        (_resolution(energy_axis="kinetic"), {}, "has no 'energy_axis'"),
        (_resolution(window=-1.0), {}, "window must be positive"),
        (_resolution(id="line"), {}, "duplicate"),
        (_resolution(parameters={"gamma": Parameter(value=1.0)}), {}, "gamma"),
    ],
)
def test_an_unusable_operator_is_refused_at_construction(
    operator: Operator,
    line: dict[str, object],
    words: str,
) -> None:
    with pytest.raises(ValidationError, match=words):
        FitGraph(nodes=_nodes(**line), operators=[operator])


def test_an_operator_refuses_bad_names_and_unknown_fields() -> None:
    with pytest.raises(ValidationError, match="operator id"):
        _resolution(id="a.b")
    with pytest.raises(ValidationError, match="shared parameter"):
        _resolution(shared={"sigma": "a b"})
    with pytest.raises(ValidationError, match=r"res\.sigma"):
        _resolution(parameters={"sigma": {"value": 1.0, "min": 2.0, "max": 1.0}})
    with pytest.raises(ValidationError):
        _resolution(step=0.1)


def test_varpro_and_unequal_steps_are_refused_by_kind() -> None:
    with pytest.raises(SpectraFitError) as refused:
        fit(_graph(), _data(), FitOptions(solver="varpro"))
    assert refused.value.kind == "unsupported_by_solver"
    x = X.copy()
    x[50] += 0.01
    with pytest.raises(SpectraFitError) as refused:
        fit(_graph(), MeasurementData(x=x, y=_data().y), FitOptions())
    assert refused.value.kind == "non_uniform_grid"


def test_describe_names_the_solver_and_the_parameters_of_operators() -> None:
    description = describe(_graph(), [X.size], options=FitOptions(solver="auto"))
    assert description.solver == "trf"
    assert "loss.k" in description.free_order


def test_a_tie_reaches_the_parameter_of_an_operator() -> None:
    nodes = _nodes()
    tied = Parameter(value=0.1, vary=False, expr="2 * res.sigma")
    nodes[0].parameters["sigma"] = tied
    graph = FitGraph(
        nodes=nodes,
        operators=[_resolution(parameters={"sigma": Parameter(value=0.2)})],
    )
    result = fit(graph, _data(), FitOptions())
    values = {k: p.value for k, p in result.parameters.items()}
    assert values["line.sigma"] == pytest.approx(2 * values["res.sigma"], rel=1e-15)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("table", [0.2, float("nan"), 0.2]),
        ("table", [0.2, float("inf"), 0.2]),
        ("table_step", float("nan")),
    ],
)
def test_a_table_that_is_not_finite_is_refused_with_the_name_of_the_operator(
    field: str,
    value: object,
) -> None:
    table = {"table": [0.2, 0.6, 0.2], "table_step": 0.05} | {field: value}
    with pytest.raises(ValidationError, match=rf"res\.{field}.*finite"):
        _resolution(kernel="tabulated", parameters={}, **table)
    with pytest.raises(ValidationError, match=r"res\.window.*finite"):
        _resolution(window=float("inf"))


def test_a_window_shorter_than_a_step_is_refused() -> None:
    graph = FitGraph(nodes=_nodes(), operators=[_resolution(window=0.04)])
    with pytest.raises(SpectraFitError, match=r"'res'.*shorter than the step") as refused:
        fit(graph, _data(), FitOptions())
    assert refused.value.kind == "invalid_operator"


def test_a_single_point_is_refused_as_such() -> None:
    values = {"line.amplitude": 2.0, "line.center": 4.0, "line.sigma": 0.5, "bg.c": 0.3}
    values |= {"res.sigma": 0.3, "loss.k": 0.1}
    with pytest.raises(SpectraFitError, match="it has one point") as refused:
        evaluate(_graph(), values, MeasurementData(x=[1.0], y=[0.0]))
    assert refused.value.kind == "non_uniform_grid"


def test_a_part_of_the_curve_is_cut_from_the_whole_range() -> None:
    """A background counts the points it is given, so a part of them has another curve."""
    graph = _graph()
    result = fit(graph, _data(), FitOptions())
    values = {name: p.value for name, p in result.parameters.items()}
    part = X >= 4.0
    whole = MeasurementData(x=X, y=np.zeros_like(X))
    only_part = MeasurementData(x=X[part], y=np.zeros(part.sum()))
    cut = evaluate(graph, values, whole)[part]
    np.testing.assert_allclose(cut, np.asarray(result.best_fit)[part], rtol=1e-13)
    np.testing.assert_array_equal(graph.eval(values, whole)[part], cut)
    # The area of the line on the left of the part is missing: half of 2.0 * 0.5 * sqrt(2 pi).
    missing = 0.1 * np.sqrt(2.0 * np.pi) / 2.0
    lost = cut - evaluate(graph, values, only_part)
    np.testing.assert_allclose(lost, missing, rtol=1e-6)
    loss = evaluate_components(graph, values, only_part)["loss"]
    np.testing.assert_allclose(result.components["loss"][-1] - loss[-1], missing, rtol=1e-6)


def test_components_can_be_evaluated() -> None:
    values = {"line.amplitude": 2.0, "line.center": 4.0, "line.sigma": 0.5, "bg.c": 0.3}
    values |= {"res.sigma": 0.3, "loss.k": 0.1}
    parts = evaluate_components(_graph(), values, _data())
    width = np.hypot(0.5, 0.3)
    expected = 2.0 * 0.5 / width * np.exp(-0.5 * ((X - 4.0) / width) ** 2)
    np.testing.assert_allclose(parts["line"], expected, atol=1e-12)


def _behind_a_resolution(*, half_width: float, **table: object) -> FitGraph:
    x = np.linspace(-half_width, half_width, 201)
    curve = ReferenceTable(
        x=x,
        y=np.exp(-0.5 * x**2) + 0.4 * np.exp(-2.0 * (x - 1.5) ** 2),
        **table,
    )
    node = reference("line", table=curve, amplitude=1.0, shift=0.1)
    return FitGraph(nodes=[node], operators=[_resolution()])


def test_a_measured_curve_can_be_convolved() -> None:
    """The curve is read where the kernel needs it, as SciPy's interpolant is."""
    graph = _behind_a_resolution(half_width=5.0)
    assert graph.schema_version == "0.2"
    table = graph.nodes[0].table
    curve = PchipInterpolator(table.x, table.y, extrapolate=False)
    x = np.linspace(-2.0, 2.0, 81)
    steps = np.arange(-48, 49) * (x[1] - x[0])
    weights = np.exp(-0.5 * (steps / 0.3) ** 2)
    expected = 2.0 * curve(x[:, None] - steps - 0.2) @ (weights / weights.sum())
    values = {"line.amplitude": 2.0, "line.shift": 0.2, "res.sigma": 0.3}
    data = MeasurementData(x=x, y=expected)
    np.testing.assert_allclose(evaluate(graph, values, data), expected, atol=1e-13)
    result = fit(graph, data, FitOptions())
    assert result.success
    assert result.parameters["line.shift"].value == pytest.approx(0.2, abs=1e-6)


def test_a_table_too_short_for_the_kernel_is_refused() -> None:
    """The points lie on the table, the places the kernel reads for them do not."""
    data = MeasurementData(x=np.linspace(-2.0, 2.0, 81), y=np.zeros(81))
    with pytest.raises(OutOfTableError, match="through an operator") as refused:
        fit(_behind_a_resolution(half_width=3.0), data, FitOptions())
    error = refused.value
    assert (error.kind, error.node, error.index) == ("out_of_table", "line", 0)
    fit(_behind_a_resolution(half_width=3.0, extrapolate=True), data, FitOptions())


def _peak_behind_a_kernel(width: Parameter, **line: Parameter) -> FitGraph:
    """A Gaussian behind a Gaussian kernel of the width ``width``, beside a constant."""
    graph = FitGraph(nodes=_nodes(), operators=[_resolution(parameters={"sigma": width})])
    graph.nodes[0].parameters.update(line)
    return graph


def test_nnls_takes_a_kernel_width_that_is_tied_to_a_held_value() -> None:
    """Such a width does not move, but its own bounds hold for it all the same."""
    held = {"center": Parameter(value=4.0, vary=False), "sigma": Parameter(value=0.4, vary=False)}
    y = 1.5 * np.exp(-0.5 * ((X - 4.0) / 0.5) ** 2) + 0.2
    data = MeasurementData(x=X, y=y)
    graph = _peak_behind_a_kernel(Parameter(value=0.1, expr="line.sigma * 0.75"), **held)
    result = fit(graph, data, FitOptions(solver="nnls"))
    assert result.success, result.message
    assert result.parameters["res.sigma"].value == pytest.approx(0.3, rel=1e-14)
    # The width of the sum is 0.5, and a convolution keeps the area.
    assert result.parameters["line.amplitude"].value == pytest.approx(1.5 * 0.5 / 0.4, rel=1e-10)
    np.testing.assert_allclose(result.best_fit, y, atol=1e-12)

    narrow = Parameter(value=0.1, min=0.0, max=0.1, expr="line.sigma * 0.75")
    with pytest.raises(SpectraFitError, match=r"'res\.sigma' is tied and ends at"):
        fit(_peak_behind_a_kernel(narrow, **held), data, FitOptions(solver="nnls"))
    free = Parameter(value=0.1, expr="line.amplitude * 0.75")
    with pytest.raises(SpectraFitError, match=r"not linear in 'res\.sigma'"):
        fit(_peak_behind_a_kernel(free, **held), data, FitOptions(solver="nnls"))


@pytest.mark.parametrize(
    ("solver", "held_height"),
    [("lm", False), ("trf", False), ("auto", False), ("dogleg", True), ("newton-cg", True)],
)
def test_a_peak_lost_behind_a_kernel_is_no_success(solver: str, held_height: bool) -> None:
    """A fit that explains nothing: the height fell to 0, or the line is flat at the samples."""
    x = np.linspace(-5.0, 5.0, 201)
    y = 3.0 * np.exp(-0.5 * ((x - 1.5) / 0.5) ** 2) + 2.0
    height = Parameter(value=3.0, vary=False) if held_height else Parameter(value=1.0, min=0.0)
    rng = np.random.default_rng(11)
    lost = 0
    for _ in range(40):
        graph = _peak_behind_a_kernel(
            Parameter(value=0.3, min=0.0),
            amplitude=height,
            center=Parameter(value=rng.uniform(-4.5, 4.5)),
            sigma=Parameter(value=rng.uniform(0.2, 0.6), min=1e-3),
        )
        result = fit(graph, MeasurementData(x=x, y=y), FitOptions(solver=solver))
        assert not result.success or result.r_squared > 1e-6, result.message
        lost += result.message.startswith("degenerate_fit")
    assert lost > 0


def _decay(kind: str, sigma: float, rate: float = 1.3) -> ModelNodeSpec:
    if kind == "irf_exp":
        return irf_exp("line", amplitude=2.0, center=2.0, sigma=sigma, tau=1.5)
    shape = {"amplitude_0": 1.0, "amplitude_1": 2.0, "center": 2.0, "sigma": sigma}
    return kinetic_species("line", **shape, k_0_1=rate, k_1=0.6)


@pytest.mark.parametrize("kind", ["irf_exp", "kinetic_species"])
def test_a_kernel_widens_the_response_of_a_decay(kind: str) -> None:
    """Two Gaussians in a row are one, whose variance is the sum of theirs."""
    data = MeasurementData(x=X, y=np.zeros(X.size))

    def curve(graph: FitGraph) -> np.ndarray:
        sets = [*graph.nodes, *graph.operators]
        values = {f"{s.id}.{name}": p.value for s in sets for name, p in s.parameters.items()}
        return np.asarray(evaluate(graph, values, data))

    behind = curve(FitGraph(nodes=[_decay(kind, 0.4)], operators=[_resolution()]))
    np.testing.assert_allclose(behind, curve(FitGraph(nodes=[_decay(kind, 0.5)])), atol=1e-13)


@pytest.mark.parametrize("solver", ["lm", "trf", "auto", "dogleg", "newton-cg", "irls", "global"])
def test_refused_rates_behind_a_kernel_name_their_node(solver: str) -> None:
    graph = FitGraph(nodes=[_decay("kinetic_species", 0.4, rate=0.6)], operators=[_resolution()])
    with pytest.raises(SpecError, match="node 'line'") as refused:
        fit(graph, MeasurementData(x=X, y=np.ones(X.size)), FitOptions(solver=solver))
    assert (refused.value.kind, refused.value.node) == ("kinetic_not_diagonalisable", "line")
    problems = describe(graph, [X.size], options=FitOptions(solver=solver)).problems
    assert [(p.kind, p.node) for p in problems] == [("kinetic_not_diagonalisable", "line")]


def _shirley_on(name: str, inputs: list[str]) -> Operator:
    return Operator(
        id=name,
        kind="shirley",
        inputs=inputs,
        energy_axis="kinetic",
        parameters={"k": Parameter(value=1e-3)},
    )


def _chain(length: int) -> list[Operator]:
    """Backgrounds, each on the one before it."""
    return [_shirley_on(f"o{i}", [f"o{i - 1}" if i else "line"]) for i in range(length)]


def _all_before(count: int) -> list[Operator]:
    """Backgrounds, each on the line and all before it, so $2^n$ ways lead to the line."""
    names = ["line", *(f"o{i}" for i in range(count))]
    return [_shirley_on(f"o{i}", names[: i + 1]) for i in range(count)]


FIVE = MeasurementData(x=np.arange(5.0), y=[0.1, 0.6, 1.0, 0.6, 0.1])


@pytest.mark.parametrize(
    "operators",
    [_chain(32), _all_before(10), [_shirley_on(f"o{i}", ["line"]) for i in range(80)]],
    ids=["chain", "ways", "side-by-side"],
)
def test_operators_up_to_the_limits_are_evaluated(operators: list[Operator]) -> None:
    graph = FitGraph(nodes=_nodes()[:1], operators=operators)
    result = fit(graph, FIVE, FitOptions(solver="trf", budget=Budget(max_nfev=2)))
    assert np.isfinite(result.best_fit).all()
    total = np.sum(list(result.components.values()), axis=0)
    np.testing.assert_allclose(total, result.best_fit, atol=1e-12)


@pytest.mark.parametrize(
    ("operators", "words"),
    [
        (_chain(33), "'o32': it ends a chain of more than 32 operators"),
        ([*_all_before(10), _shirley_on("more", ["line"])], "'line' in more than 1024 ways"),
    ],
    ids=["chain", "ways"],
)
def test_operators_beyond_a_limit_are_refused_at_construction(
    operators: list[Operator],
    words: str,
) -> None:
    with pytest.raises(ValidationError, match=words):
        FitGraph(nodes=_nodes()[:1], operators=operators)


def test_a_window_is_limited_by_the_values_it_reads() -> None:
    """At 5 points the kernel may reach 32,765 steps and not one more, in a fit and an evaluation."""
    values = {"line.amplitude": 1.0, "line.center": 2.0, "line.sigma": 1.0}

    def graph(half: int) -> FitGraph:
        table = [0.0] * half + [1.0] + [0.0] * half
        kernel = {"kernel": "tabulated", "table": table, "table_step": 1.0, "parameters": {}}
        return FitGraph(nodes=_nodes()[:1], operators=[_resolution(**kernel)])

    at_the_limit = graph(32_765)
    expected = np.exp(-0.5 * (np.arange(5.0) - 2.0) ** 2)
    np.testing.assert_allclose(evaluate(at_the_limit, values, FIVE), expected, atol=1e-12)
    assert fit(at_the_limit, FIVE, FitOptions(solver="trf", budget=Budget(max_nfev=1))).best_fit
    beyond = graph(32_766)
    for call in (
        lambda: evaluate(beyond, values, FIVE),
        lambda: evaluate_components(beyond, values, FIVE),
        lambda: fit(beyond, FIVE, FitOptions(solver="trf")),
    ):
        with pytest.raises(SpecError, match=r"'res'.* more than 262144 values") as refused:
            call()
        assert refused.value.kind == "invalid_operator"


def test_no_data_allow_more_than_the_largest_number_of_values() -> None:
    """64 lines with three parameters each, whose kernel reaches one step too far."""
    names = [f"a{i}" for i in range(64)]
    lines = [_nodes()[0].model_copy(update={"id": name}) for name in names]
    kernel = _resolution(inputs=names, window=719_616.0)
    graph = FitGraph(nodes=lines, operators=[kernel])
    x = np.arange(100_000.0)
    with pytest.raises(
        SpecError,
        match=r"more than 400000000 values.* a shorter window",
    ) as refused:
        fit(graph, MeasurementData(x=x, y=np.zeros_like(x)), FitOptions(solver="trf"))
    assert refused.value.kind == "invalid_operator"


def test_a_width_that_grows_in_a_fit_keeps_its_window() -> None:
    """The window is set from the data, so a width far beyond it ends the fit in no error."""
    x = np.linspace(0.0, 10.0, 201)
    wide = MeasurementData(x=x, y=np.exp(-0.5 * ((x - 5.0) / 4.0) ** 2))
    line = ModelNodeSpec(
        id="line",
        model_type="gaussian",
        parameters={
            "amplitude": Parameter(value=1.0),
            "center": Parameter(value=5.0, vary=False),
            "sigma": Parameter(value=0.5, vary=False),
        },
    )
    kernel = _resolution(parameters={"sigma": Parameter(value=0.5, min=0.1, max=1e6)})
    result = fit(FitGraph(nodes=[line], operators=[kernel]), wide, FitOptions(solver="trf"))
    assert result.termination != "numerical_error"
    assert result.parameters["res.sigma"].value > 2.0
    assert result.operators[0].kernel_points == 401


GUARDED = """
import json, sys
import numpy as np
if sys.platform == "win32":  # no resource module: neither a limit nor a measurement
    held_bytes = peak_bytes = lambda: 0
elif sys.platform != "darwin":  # macOS refuses this limit
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))
from spectrafit_core import FitOptions, SpecError, _core
text = sys.stdin.read()
x = np.arange(5.0)
before = held_bytes()
try:
    _core.fit_arrays(text, x, x, None, [5], 1, FitOptions(solver="trf").model_dump_json())
except SpecError as error:
    kind = error.kind
print(json.dumps([kind, peak_bytes() - before]))
"""


def _raw(kind: str, name: str, inputs: list[str], **fields: object) -> dict[str, object]:
    parameter = "k" if kind == "shirley" else "sigma"
    free = {"value": 1e-3, "min": None, "max": None, "vary": True}
    return {"id": name, "kind": kind, "inputs": inputs, "parameters": {parameter: free}, **fields}


def _raw_growing(count: int) -> list[dict[str, object]]:
    """Kernels of doubling length, each with a background on it and on its input."""
    all_, source = [], "line"
    for i in range(count):
        kernel = {"kernel": "gaussian", "window": 2.0**i}
        all_.append(_raw("broaden", f"b{i}", [source], **kernel))
        all_.append(_raw("shirley", f"s{i}", [source, f"b{i}"], energy_axis="kinetic"))
        source = f"s{i}"
    return all_


def _raw_wide(count: int) -> list[dict[str, object]]:
    """Nested kernels that reach $2^{20}$ steps each."""
    kernel = {"kernel": "gaussian", "window": 2.0**20}
    inputs = [["line"], *([f"o{i}"] for i in range(count))]
    return [_raw("broaden", f"o{i}", inputs[i], **kernel) for i in range(count)]


@pytest.mark.parametrize(
    "operators",
    [
        [
            _raw("shirley", f"o{i}", [f"o{i - 1}" if i else "line"], energy_axis="kinetic")
            for i in range(1300)
        ],
        [
            _raw("shirley", f"o{i}", ["line", *(f"o{j}" for j in range(i))], energy_axis="kinetic")
            for i in range(60)
        ],
        _raw_growing(13),
        _raw_growing(30),
        _raw_wide(14),
    ],
    ids=["deep", "all-before", "growing-26", "growing-60", "wide"],
)
def test_a_small_graph_cannot_take_the_process_down(
    operators: list[dict[str, object]],
    measure_memory: str,
) -> None:
    """In a process of its own with a limit of time and memory: a typed refusal, and no memory.

    Windows has no ``resource`` module, so the memory is neither limited nor measured there; the
    refusal and the time are checked on every system.
    """
    line = json.loads(FitGraph(nodes=_nodes()[:1]).model_dump_json())
    text = json.dumps(line | {"schema_version": "0.2", "operators": operators})
    command = [sys.executable, "-c", measure_memory + GUARDED]
    done = subprocess.run(
        command,
        input=text,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-500:]
    kind, grown = json.loads(done.stdout)
    assert kind == "invalid_operator"
    if sys.platform != "win32":
        assert grown < 200 * 2**20


def _single(start: float, step: float, count: int) -> np.ndarray:
    """An even axis as ``float32`` holds it, in double precision."""
    return (start + step * np.arange(count)).astype(np.float32).astype(float)


def _spectrum(x: np.ndarray, lines: int) -> FitGraph:
    """Gaussian lines, a Voigt resolution on their sum, and the Shirley background of that."""
    centers = x[0] + np.ptp(x) * np.arange(1, lines + 1) / (lines + 1)
    nodes = [
        ModelNodeSpec(
            id=f"g{i}",
            model_type="gaussian",
            parameters={
                "amplitude": Parameter(value=1.0),
                "center": Parameter(value=float(center)),
                "sigma": Parameter(value=0.6, min=0.05),
            },
        )
        for i, center in enumerate(centers)
    ]
    resolution = Operator(
        id="res",
        kind="broaden",
        inputs=[node.id for node in nodes],
        kernel="voigt",
        parameters={
            "sigma": Parameter(value=0.3, vary=False),
            "gamma": Parameter(value=0.2, min=0.01),
        },
    )
    background = Operator(
        id="bg",
        kind="shirley",
        inputs=["res"],
        energy_axis="binding",
        parameters={"k": Parameter(value=0.02)},
    )
    return FitGraph(nodes=nodes, operators=[resolution, background])


def _bow(start: float, step: float, count: int, height: float) -> np.ndarray:
    """An axis whose middle lies ``height`` steps beside the even grid through its ends."""
    number = np.arange(count)
    return start + step * (number + height * 4.0 * number * (count - 1 - number) / (count - 1) ** 2)


@pytest.mark.parametrize("axis", ["float32", "shifted", "decimals", "limit"])
def test_an_almost_even_axis_has_the_sums_through_its_points(axis: str) -> None:
    r"""Each point has the sum over the even grid through itself, written out here.

    The allowed distance is 1 % of $\max|d| \max|F'|$, the change that the offsets $d$ of
    the points from the even grid through both ends make.
    """
    count = 160
    x = {
        "float32": _single(280.0, 0.05, count),
        "shifted": _single(280.0, 0.05, count) - 285.0,
        "decimals": np.round(np.arange(count) / 30.0, 5),
        "limit": _bow(-5.0, 0.05, count, 0.999 / 256),
    }[axis]
    step = (x[-1] - x[0]) / (count - 1)
    center = float(x[70])
    line = {"amplitude": 2.0, "center": center, "sigma": 3.0 * step}
    kernel = np.exp(-0.5 * (np.arange(-20, 21) / 2.0) ** 2)
    graph = FitGraph(
        nodes=[
            ModelNodeSpec(
                id="line",
                model_type="gaussian",
                parameters={name: Parameter(value=value) for name, value in line.items()},
            ),
        ],
        operators=[
            _resolution(window=20 * step, parameters={"sigma": Parameter(value=2.0 * step)}),
            _shirley(),
        ],
    )

    def broadened(at: np.ndarray) -> np.ndarray:
        shifted = at[..., None] - step * np.arange(-20, 21)
        values = 2.0 * np.exp(-0.5 * ((shifted - center) / (3.0 * step)) ** 2)
        return values @ (kernel / kernel.sum())

    k = graph.operators[1].parameters["k"].value
    expected = broadened(x)
    for i in range(1, count):
        below = broadened(x[i] - step * np.arange(i + 1))
        expected[i] += k * step * (below.sum() - 0.5 * (below[0] + below[-1]))
    offset = np.abs(x - x[0] - step * np.arange(count)).max()
    allowed = 0.01 * offset * np.abs(np.diff(expected)).max() / step
    assert offset > 1e-6
    values = {f"line.{name}": value for name, value in line.items()}
    values |= {"res.sigma": 2.0 * step, "loss.k": k}
    curve = evaluate(graph, values, MeasurementData(x=x, y=0.0 * x))
    assert np.abs(curve - expected).max() <= allowed


@pytest.mark.parametrize("shift", [0.0, 285.0])
@pytest.mark.parametrize(("lines", "count"), [(3, 400), (5, 1000)])
def test_a_fit_on_a_float32_axis_is_not_slow(lines: int, count: int, shift: float) -> None:
    """A sum for every point takes more than a hundred times as long as the shared grids."""
    x = _single(280.0, 0.05, count) - shift
    graph = _spectrum(x, lines)
    sets = {part.id: part.parameters for part in (*graph.nodes, *graph.operators)}
    true = {f"{key}.{name}": p.value for key, own in sets.items() for name, p in own.items()}
    true |= {f"g{i}.sigma": 0.7 for i in range(lines)}
    y = evaluate(graph, true, MeasurementData(x=x, y=0.0 * x))
    y += 0.01 * np.random.default_rng(1).normal(size=count)
    data = MeasurementData(x=x, y=y)
    began = time.perf_counter()
    result = fit(graph, data)
    taken = time.perf_counter() - began
    assert result.success
    assert {run.path for run in result.operators} == {"fft", "cumulative"}
    assert taken < (1.0 if count == 400 else 5.0)


def test_an_axis_uneven_by_more_than_the_limit_is_evaluated_point_by_point() -> None:
    """The limit is 1/256 of a step beside the even grid through the ends."""
    paths = [
        {
            run.path
            for run in fit(_spectrum(at, 1), MeasurementData(x=at, y=at * 0.0 + 1.0)).operators
        }
        for at in (_bow(-5.0, 0.05, 60, part / 256) for part in (0.99, 1.01))
    ]
    assert paths == [{"fft", "cumulative"}, {"pointwise"}]
