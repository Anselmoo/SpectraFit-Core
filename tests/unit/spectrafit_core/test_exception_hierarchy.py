"""Typed exceptions raised by the Rust engine at the PyO3 boundary.

The engine raises the classes of ``spectrafit_core.exceptions`` (the same
objects), each with ``kind``, ``node`` and ``param`` attributes; parse errors
add ``line`` and ``column``. Specification and parse errors stay
``ValueError`` subclasses, and their message text is unchanged. A caught panic
is an ``InternalError``, a ``RuntimeError`` and not a ``ValueError``.
"""

from __future__ import annotations

import json
import pickle
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import spectrafit_core
import spectrafit_core.batch
import spectrafit_core.multistart
from spectrafit_core import FitGraph, FitOptions, MeasurementData, _core
from spectrafit_core.batch import fit_batch
from spectrafit_core.exceptions import (
    EngineError,
    InternalError,
    ParseError,
    SpecError,
    SpecificationError,
    SpectraFitError,
)
from spectrafit_core.multistart import fit_multistart

OPTS = json.dumps({"solver": "lm", "max_iterations": 50, "tolerance": 1e-8})
X = np.linspace(-3.0, 3.0, 50)
Y = np.exp(-(X**2) / 2.0)


def _graph(params: dict[str, float], node_id: str = "g1") -> str:
    return json.dumps(
        {
            "schema_version": "0.1",
            "expr_edges": [],
            "nodes": [
                {
                    "id": node_id,
                    "model_type": "gaussian",
                    "parameters": {
                        k: {"value": v, "min": None, "max": None, "vary": True}
                        for k, v in params.items()
                    },
                },
            ],
        },
    )


GOOD = {"amplitude": 1.0, "center": 0.0, "sigma": 1.0}

# Arms the test-only panic probe of `_core` (cargo feature `panic-probe`).
_PANIC_PROBE_ENV = "SPECTRAFIT_CORE_PANIC_PROBE"


def _has_panic_probe() -> bool:
    """Whether ``_core`` was built with the test-only cargo feature ``panic-probe``."""
    return json.loads(_core.capabilities()).get("panic_probe") is True


_NEEDS_PANIC_PROBE = pytest.mark.skipif(
    not _has_panic_probe(),
    reason="needs _core built with the test-only cargo feature panic-probe",
)


def _probe_panic() -> None:
    """Drive ``fit_arrays`` into a Rust panic through the armed probe."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(_PANIC_PROBE_ENV, "1")
        _fit(_graph(GOOD))


def _fit(graph_json: str, opts: str = OPTS) -> str:
    return _core.fit_arrays(graph_json, X, Y, None, [X.size], 1, opts)


class TestHierarchy:
    def test_value_error_compatibility(self) -> None:
        assert issubclass(SpecError, SpectraFitError)
        assert issubclass(SpecError, ValueError)
        assert issubclass(ParseError, SpecError)
        assert issubclass(ParseError, ValueError)
        assert issubclass(InternalError, SpectraFitError)
        assert issubclass(InternalError, RuntimeError)
        assert not issubclass(InternalError, ValueError)
        assert issubclass(EngineError, SpectraFitError)
        assert not issubclass(EngineError, ValueError)
        assert not issubclass(SpectraFitError, ValueError)

    def test_specification_error_alias_is_the_same_class(self) -> None:
        assert SpecificationError is SpecError

    def test_exported_from_package_root(self) -> None:
        for cls in (SpecError, ParseError, EngineError, InternalError):
            assert getattr(spectrafit_core, cls.__name__) is cls
            assert cls.__name__ in spectrafit_core.__all__

    def test_python_raised_error_has_default_attributes(self) -> None:
        err = SpecificationError("boom")
        assert str(err) == "boom"
        assert err.args == ("boom",)
        assert (err.kind, err.node, err.param) == ("specification", None, None)
        parse = ParseError("bad")
        assert (parse.kind, parse.line, parse.column) == ("parse", None, None)
        assert EngineError("x").kind == "solver"
        assert InternalError("x").kind == "panic"
        assert SpectraFitError().kind == "error"

    def test_attributes_survive_pickling(self) -> None:
        err = SpecError("m", "missing_parameter", "g1", "amplitude")
        back = pickle.loads(pickle.dumps(err))
        assert type(back) is SpecError
        assert (str(back), back.kind, back.node, back.param) == (
            "m",
            "missing_parameter",
            "g1",
            "amplitude",
        )


class TestEngineRaisesTypedErrors:
    def test_missing_parameter_is_spec_error_with_location(self) -> None:
        with pytest.raises(SpecError) as info:
            _fit(_graph({"amp": 1.0, "center": 0.0, "sigma": 1.0}))
        err = info.value
        assert type(err) is SpecError
        assert isinstance(err, ValueError)
        assert (err.kind, err.node, err.param) == ("missing_parameter", "g1", "amplitude")
        assert str(err) == "evaluation error: node 'g1' is missing required parameter 'amplitude'"

    def test_bad_json_is_parse_error_with_position(self) -> None:
        with pytest.raises(ParseError) as info:
            _fit("{")
        err = info.value
        assert (err.kind, err.node, err.param) == ("parse", None, None)
        assert (err.line, err.column) == (1, 1)
        assert str(err).startswith("JSON parse error: EOF while parsing an object")

    def test_parse_error_position_on_a_later_line(self) -> None:
        with pytest.raises(ParseError) as info:
            _core.fit(_graph(GOOD), '{\n  "x": [[0.0]],\n  "y": [1.0,,]\n}', OPTS)
        assert info.value.line == 3

    def test_parse_error_reports_line_and_column(self) -> None:
        # Line 3 is ' "y",: [1.0]': the stray comma is its 5th character.
        data = '{\n  "x": [[0.0]],\n "y",: [1.0]\n}'
        with pytest.raises(ParseError) as info:
            _core.fit(_graph(GOOD), data, OPTS)
        assert (info.value.line, info.value.column) == (3, 5)

    def test_unknown_solver_is_spec_error(self) -> None:
        opts = json.dumps({"solver": "lmm", "max_iterations": 50, "tolerance": 1e-8})
        with pytest.raises(SpecError) as info:
            _fit(_graph(GOOD), opts)
        assert info.value.kind == "unrecognised_solver"
        assert str(info.value).startswith("evaluation error: unrecognised solver 'lmm'")

    def test_duplicate_node_id_names_the_node(self) -> None:
        graph = json.loads(_graph(GOOD, node_id="dup"))
        graph["nodes"].append(graph["nodes"][0])
        with pytest.raises(SpecError) as info:
            _fit(json.dumps(graph))
        assert (info.value.kind, info.value.node) == ("duplicate_node_id", "dup")

    @pytest.mark.parametrize("node_id", ["a.b", "a-b", "1a", ""])
    def test_invalid_node_id_is_spec_error_not_a_panic(self, node_id: str) -> None:
        # `a.b` used to panic in the free-column layout (InternalError).
        with pytest.raises(SpecError) as info:
            _fit(_graph(GOOD, node_id=node_id))
        assert (info.value.kind, info.value.node) == ("invalid_identifier", node_id)
        assert f"'{node_id}'" in str(info.value)

    def test_unclassified_engine_error_is_spec_error_with_kind_eval(self) -> None:
        params = json.dumps({"g1.amplitude": 1.0, "g1.center": 0.0})
        data = json.dumps({"x": [[0.0], [1.0]], "y": [0.0, 0.0]})
        with pytest.raises(SpecError) as info:
            _core.evaluate(_graph(GOOD), params, data)
        assert (info.value.kind, info.value.node, info.value.param) == ("eval", None, None)
        assert str(info.value).startswith("evaluation error:")

    def test_shape_check_in_the_binding_is_spec_error(self) -> None:
        with pytest.raises(SpecError) as info:
            _core.fit_arrays(_graph(GOOD), X, Y, None, [X.size + 1], 1, OPTS)
        assert info.value.kind == "shape_mismatch"
        assert str(info.value).startswith("dataset_sizes sum")

    def test_non_contiguous_array_is_spec_error(self) -> None:
        with pytest.raises(SpecError) as info:
            _core.fit_arrays(_graph(GOOD), X[::2], Y[::2], None, [25], 1, OPTS)
        assert info.value.kind == "non_contiguous_array"

    def test_zero_threads_is_invalid_option(self) -> None:
        with pytest.raises(SpecError) as info:
            _core.fit_arrays_batch(_graph(GOOD), X, Y, None, [X.size], 1, OPTS, threads=0)
        assert info.value.kind == "invalid_option"

    def test_input_error_carries_its_kind(self) -> None:
        y = Y.copy()
        y[7] = np.nan
        with pytest.raises(SpecificationError) as info:
            _core.fit_arrays(_graph(GOOD), X, y, None, [X.size], 1, OPTS)
        assert info.value.kind == "non_finite_input"

    def test_varpro_capability_error_names_the_node(self) -> None:
        graph = json.loads(_graph(GOOD, node_id="peak"))
        graph["nodes"][0]["parameters"]["amplitude"]["vary"] = False
        opts = json.dumps({"solver": "varpro", "max_iterations": 50, "tolerance": 1e-8})
        with pytest.raises(SpecError) as info:
            _fit(json.dumps(graph), opts)
        assert (info.value.kind, info.value.node) == ("unsupported_by_solver", "peak")

    def test_multistart_row_length_is_spec_error_through_the_wrapper(self) -> None:
        graph = FitGraph.model_validate_json(_graph(GOOD))
        data = MeasurementData(x=[[float(v)] for v in X], y=Y.tolist())
        with pytest.raises(SpecError) as info:
            fit_multistart(graph, [[1.0, 0.0]], data, FitOptions())
        assert info.value.kind == "shape_mismatch"
        assert "starts row 0" in str(info.value)

    def test_solver_failure_is_engine_error_not_value_error(self) -> None:
        # The model is NaN for every candidate in the box (offset + x < 0),
        # so differential evolution has no finite cost to select.
        x = np.linspace(-30.0, -20.0, 30)
        graph = {
            "schema_version": "0.1",
            "expr_edges": [],
            "nodes": [
                {
                    "id": "p",
                    "model_type": "power_law_offset",
                    "parameters": {
                        "amplitude": {"value": 1.0, "min": 0.1, "max": 2.0, "vary": True},
                        "offset": {"value": 1.0, "min": 0.5, "max": 2.0, "vary": True},
                        "shape": {"value": 0.7, "min": 0.6, "max": 0.9, "vary": True},
                    },
                },
            ],
        }
        opts = json.dumps({"solver": "global", "max_iterations": 50, "tolerance": 1e-8})
        with pytest.raises(EngineError) as info:
            _core.fit_arrays(json.dumps(graph), x, np.ones_like(x), None, [x.size], 1, opts)
        err = info.value
        assert not isinstance(err, ValueError)
        assert (err.kind, err.node, err.param) == ("solver", None, None)
        assert str(err).startswith("solver error: global optimisation failed")

    def test_non_convergence_is_a_value_not_an_exception(self) -> None:
        # One iteration from a start far from the data cannot converge.
        opts = json.dumps({"solver": "lm", "max_iterations": 1, "tolerance": 1e-15})
        res = json.loads(_fit(_graph({"amplitude": 0.1, "center": 2.0, "sigma": 0.3}), opts))
        assert res["success"] is False
        assert res["message"] == "max_iterations"

    @_NEEDS_PANIC_PROBE
    @pytest.mark.parametrize("entry", ["fit_arrays", "evaluate"])
    def test_rust_panic_is_internal_error(
        self,
        entry: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The dotted node id this test used to panic on is now refused, so the
        # probe of a `panic-probe` test build panics inside the guarded
        # closure of each entry point instead.
        graph = _graph(GOOD)
        monkeypatch.setenv(_PANIC_PROBE_ENV, "1")
        with pytest.raises(InternalError) as info:
            if entry == "fit_arrays":
                _fit(graph)
            else:
                params = json.dumps({f"g1.{k}": v for k, v in GOOD.items()})
                _core.evaluate(graph, params, json.dumps({"x": [[0.0]], "y": [0.0]}))
        err = info.value
        assert type(err) is InternalError
        assert isinstance(err, RuntimeError)
        assert not isinstance(err, ValueError)
        assert (err.kind, err.node, err.param) == ("panic", None, None)
        assert str(err).startswith("internal error (Rust panic):")
        assert "This is a bug in spectrafit-core" in str(err)
        assert str(err).endswith(
            "Please report it at https://github.com/Anselmoo/SpectraFit-Core/issues"
            " with the call that raised it and spectrafit_core.__version__.",
        )


def test_hierarchy_exists_once() -> None:
    """Each class is defined once, in ``spectrafit_core.exceptions``, and is the
    exact type ``_core`` raises."""
    for cls in (SpectraFitError, SpecError, ParseError, EngineError, InternalError):
        assert cls.__module__ == "spectrafit_core.exceptions"
    nan_box = {
        "schema_version": "0.1",
        "expr_edges": [],
        "nodes": [
            {
                "id": "p",
                "model_type": "power_law_offset",
                "parameters": {
                    "amplitude": {"value": 1.0, "min": 0.1, "max": 2.0, "vary": True},
                    "offset": {"value": 1.0, "min": 0.5, "max": 2.0, "vary": True},
                    "shape": {"value": 0.7, "min": 0.6, "max": 0.9, "vary": True},
                },
            },
        ],
    }
    x_neg = np.linspace(-30.0, -20.0, 30)
    global_opts = json.dumps({"solver": "global", "max_iterations": 50, "tolerance": 1e-8})
    triggers = [
        (SpecError, lambda: _fit(_graph({"amp": 1.0, "center": 0.0, "sigma": 1.0}))),
        (ParseError, lambda: _fit("{")),
        (
            EngineError,
            lambda: _core.fit_arrays(
                json.dumps(nan_box),
                x_neg,
                np.ones_like(x_neg),
                None,
                [30],
                1,
                global_opts,
            ),
        ),
        (
            SpecError,
            lambda: _core.fit_arrays_batch(_graph(GOOD), X, Y, None, [X.size], 1, OPTS, threads=0),
        ),
    ]
    if _has_panic_probe():
        triggers.append((InternalError, _probe_panic))
    for cls, trigger in triggers:
        with pytest.raises(SpectraFitError) as info:
            trigger()
        assert type(info.value) is cls
        assert hasattr(info.value, "kind")
        assert hasattr(info.value, "node")
        assert hasattr(info.value, "param")


def test_no_py_value_error_left_in_the_binding() -> None:
    lib = Path(__file__).resolve().parents[3] / "crates" / "spectrafit-core" / "src" / "lib.rs"
    assert "PyValueError::new_err" not in lib.read_text(encoding="utf-8")


class _RaisingCore:
    """Stands in for ``_core``: every batch entry point raises ``error``."""

    def __init__(self, error: SpectraFitError) -> None:
        self.error = error

    def fit_arrays_batch(self, *_args: object, **_kwargs: object) -> str:
        raise self.error

    def fit_multistart_arrays(self, *_args: object, **_kwargs: object) -> str:
        raise self.error


@pytest.mark.parametrize(
    ("module", "call"),
    [
        (spectrafit_core.batch, "batch"),
        (spectrafit_core.multistart, "multistart"),
    ],
)
@pytest.mark.parametrize(
    "error",
    [
        SpecError("m", "invalid_option", "g1", "sigma"),
        EngineError("m", "thread_pool"),
    ],
)
def test_wrappers_keep_the_engine_error_class_and_fields(
    monkeypatch: pytest.MonkeyPatch,
    module: ModuleType,
    call: str,
    error: SpectraFitError,
) -> None:
    monkeypatch.setattr(module, "_phase_load_core", lambda: _RaisingCore(error))
    graph = FitGraph.model_validate_json(_graph(GOOD))
    data = MeasurementData(x=[[float(v)] for v in X], y=Y.tolist())
    with pytest.raises(type(error)) as info:
        if call == "batch":
            fit_batch(graph, [data], FitOptions())
        else:
            fit_multistart(graph, [[1.0, 0.0, 1.0]], data, FitOptions())
    assert info.value is error


def test_extension_imports_alone_and_raises_the_package_classes() -> None:
    """``import spectrafit_core._core`` first, then raise: the classes resolve."""
    code = (
        "import spectrafit_core._core as c\n"
        "try:\n"
        "    c.fit('{', '{}', '{}')\n"
        "except Exception as e:\n"
        "    import spectrafit_core.exceptions as ex\n"
        "    assert type(e) is ex.ParseError, type(e)\n"
        "    print(e.kind, e.line, e.column)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == "parse 1 1"
