"""Rust <-> Python schema and API-surface parity.

This module enforces that every Pydantic model in :mod:`spectrafit_core`
round-trips field-for-field through the Rust serde boundary exposed by the
``spectrafit_core._core`` extension module, and that the Python high-level API
surface matches the Rust capability set.

Round-trip strategy
-------------------
``_core`` does not expose a generic ``serialize``/``deserialize`` for each type,
so parity is exercised through the *real* boundary functions:

* **Input models** (``Parameter``, ``ModelNodeSpec``, ``FitGraph``,
  ``MeasurementData``, ``FitOptions``, ``ExprEdge``) are serialised by Pydantic
  and deserialised by Rust serde inside ``fit`` / ``evaluate``.  The wire is
  strict on both sides: a missing, renamed or unknown field is refused by Rust
  with a ``ParseError`` naming it (``tests/parity/test_wire_strictness_parity.py``).
* **Output models** (``FitResult``, ``ParameterResult``, ``DatasetSlice``) are
  produced by Rust serde and parsed by Pydantic.  ``extra="forbid"`` on the
  Python side means any unexpected Rust field would raise a
  ``ValidationError``; any missing required field likewise fails.

Any *intentional* asymmetry (e.g. ``±inf`` <-> ``null``) is documented in
``docs/PARITY.md`` and asserted positively here.
"""

from __future__ import annotations

import json
import math
from typing import get_args

import numpy as np
import pytest
import spectrafit_core as sc
from spectrafit_core import (
    DatasetSlice,
    ExprEdge,
    FitGraph,
    FitOptions,
    FitResult,
    MeasurementData,
    ModelNodeSpec,
    ModelType,
    Parameter,
    ParameterResult,
    _core,
    fit,
)
from spectrafit_core.result import NoiseModel

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _gaussian_node(node_id: str = "g1", center: float = 0.0) -> ModelNodeSpec:
    """Build a canonical Gaussian node (amplitude/center/sigma per the model reference)."""
    return ModelNodeSpec(
        id=node_id,
        model_type=ModelType.GAUSSIAN,
        parameters={
            "amplitude": Parameter(value=1.0, min=0.0),
            "center": Parameter(value=center),
            "sigma": Parameter(value=1.0, min=1e-6),
        },
    )


def _gaussian_graph() -> FitGraph:
    return FitGraph(nodes=[_gaussian_node()])


def _gaussian_data() -> MeasurementData:
    x = np.linspace(-3.0, 3.0, 64)
    y = np.exp(-(x**2) / 2.0)
    return MeasurementData(x=x.tolist(), y=y.tolist())


def _run_fit() -> FitResult:
    return fit(_gaussian_graph(), _gaussian_data())


# ---------------------------------------------------------------------------
# Input-side round-trips: Pydantic JSON -> Rust serde (inside fit/evaluate)
# ---------------------------------------------------------------------------


def test_parameter_min_max_inf_serialises_as_null() -> None:
    """Parameter serialises ±inf bounds as JSON null (Rust ser_bound contract)."""
    payload = json.loads(Parameter(value=1.0).model_dump_json())
    assert payload["min"] is None
    assert payload["max"] is None
    assert payload["vary"] is True
    # Field set must match the Rust ParameterSpec field set exactly.
    assert set(payload) == {"value", "min", "max", "vary", "expr", "scale"}


def test_parameter_null_bounds_deserialise_to_inf() -> None:
    """Round-trip: Rust-style null bounds parse back to ±inf in Python."""
    js = '{"value":2.0,"min":null,"max":null,"vary":true,"expr":null,"scale":null}'
    p = Parameter.model_validate_json(js)
    assert p.min == float("-inf")
    assert p.max == float("inf")


def test_fit_graph_accepted_by_rust_boundary() -> None:
    """FitGraph + ModelNodeSpec + Parameter deserialise cleanly in Rust serde."""
    result = _run_fit()
    assert result.success is True
    assert set(result.parameters) == {"g1.amplitude", "g1.center", "g1.sigma"}


def test_measurement_and_options_accepted_by_rust_boundary() -> None:
    """MeasurementData + FitOptions cross the boundary without field drift."""
    opts = FitOptions(solver="lm", max_iterations=100, tolerance=1e-8)
    result = fit(_gaussian_graph(), _gaussian_data(), opts)
    assert result.success is True


def test_model_type_enum_parity() -> None:
    """Python ``ModelType`` is pinned to the Rust canonical model set.

    The Rust side exposes its single source of truth — the
    ``model_manifest!``-generated ``ModelTypeStr::ALL`` — via
    ``_core.model_type_wire_strings()``. Asserting the Python enum's values equal
    that set (rather than a hand-maintained list duplicated here) means adding a
    model to the Rust manifest forces the Python enum to follow, or THIS test
    fails — there is no longer a separate Python-side wire list to drift.
    """
    import spectrafit_core._core as core

    rust_wire = set(json.loads(core.model_type_wire_strings()))
    python_wire = {m.value for m in ModelType}
    assert python_wire == rust_wire, (
        "ModelType drift between Python and Rust (the manifest is the source):\n"
        f"  only in Python: {sorted(python_wire - rust_wire)}\n"
        f"  only in Rust:   {sorted(rust_wire - python_wire)}"
    )


def test_expr_edge_reaches_rust_and_is_applied() -> None:
    """ExprEdge fields round-trip into Rust, which now applies the tie.

    Expression edges are implemented (crates/spectrafit-graph/src/expr.rs:
    tied-parameter planning + cycle detection). A successful fit proves the
    edge deserialised across the boundary, and the enforced tie is asserted
    positively: ``g2.center`` is held at ``g1.center + 1`` at the solution
    (a field mismatch would instead raise a JSON parse error before the
    engine is reached).
    """
    graph = FitGraph(
        nodes=[_gaussian_node("g1", 0.0), _gaussian_node("g2", 1.0)],
        expr_edges=[
            ExprEdge(
                target_node="g2",
                target_param="center",
                expression="g1.center + 1",
            ),
        ],
    )
    result = fit(graph, _gaussian_data())
    assert result.success is True
    g1_center = result.parameters["g1.center"].value
    g2_center = result.parameters["g2.center"].value
    assert g2_center == pytest.approx(g1_center + 1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Output-side round-trips: Rust serde JSON -> Pydantic (extra="forbid")
# ---------------------------------------------------------------------------


def test_fit_result_field_set_matches_rust() -> None:
    """Rust FitResultSpec JSON populates exactly the Python FitResult fields."""
    result = _run_fit()
    expected = {
        "schema_version",
        "parameters",
        "covariance",
        "covariance_param_order",
        "chi2",
        "rss",
        "numerical_rank",
        "noise_model",
        "reduced_chi2",
        "residual_variance",
        "r_squared",
        "dof",
        "aic",
        "bic",
        "n_iter",
        "n_func_evals",
        "n_jac_evals",
        "success",
        "message",
        "best_fit",
        "residuals",
        "init_fit",
        "components",
        "dataset_slices",
        "condition_number",
        "n_de_generations",
        "cost_history",
        "gradient_norm_history",
        "params_history",
        "derived",
        "derived_fold_margin_se",
        "termination",
        "stationarity",
        "rng",
        "n_points",
        "n_points_used",
        "mask",
        "warnings",
    }
    assert set(result.model_dump().keys()) == expected


def test_noise_model_is_the_same_closed_set_on_both_sides() -> None:
    """The engine reports every ``NoiseModel`` string but the one of older results."""
    x, y = [-2.0, -1.0, 0.0, 1.0, 2.0], [0.1, 0.6, 1.0, 0.6, 0.1]
    plain = MeasurementData(x=x, y=y)
    weighted = MeasurementData(x=x, y=y, sigma=[0.1] * 5)
    counts = MeasurementData(x=x, y=[1.0, 6.0, 9.0, 5.0, 2.0])
    noise = sc.BandedNoise(bandwidth=1, diagonals=[[0.01] * 5, [0.004] * 4])
    correlated = MeasurementData(x=x, y=y, noise=noise)
    irls = FitOptions(solver="irls", noise_scale="per_dataset")
    each = FitOptions(noise_scale="per_dataset")
    seen = {
        fit(_gaussian_graph(), data, options).noise_model
        for data, options in (
            ([plain, plain], None),
            ([plain, plain], each),
            ([weighted, plain], None),
            ([plain, plain], irls),
            ([weighted, plain], irls),
            ([weighted, weighted], None),
            ([counts, counts], FitOptions(objective="poisson")),
            ([correlated, weighted], None),
        )
    }
    assert seen == set(get_args(NoiseModel)) - {"partial_sigma"}
    stored = fit(_gaussian_graph(), plain).model_dump()
    older = sc.FitResult.model_validate({**stored, "noise_model": "partial_sigma"})
    assert older.noise_model == "partial_sigma"
    with pytest.raises(ValueError, match="noise_model"):
        sc.FitResult.model_validate({**stored, "noise_model": "other"})


def test_noise_spec_banded() -> None:
    """The covariance of correlated noise crosses the boundary bit for bit, and only in place of ``sigma``."""
    x, y = [0.0, 1.0, 2.0], [0.1, 1.0, 0.2]
    diagonals = [[0.1, 0.2, 0.1 + 0.2], [0.05, 0.1 / 3]]
    noise = sc.BandedNoise(bandwidth=1, diagonals=diagonals)
    data = MeasurementData(x=x, y=y, noise=noise)
    written = json.loads(data.model_dump_json())
    assert written["schema_version"] == "0.2"
    assert written["noise"] == {"kind": "banded", "bandwidth": 1, "diagonals": diagonals}
    assert MeasurementData.model_validate(written) == data
    assert _core_kind(written) is None

    plain = json.loads(MeasurementData(x=x, y=y).model_dump_json())
    assert plain["schema_version"] == "0.1"
    assert "noise" not in plain

    both = {**written, "sigma": [0.1, 0.1, 0.1]}
    assert _core_kind(both) == "noise_and_sigma_exclusive"
    with pytest.raises(ValueError, match="sigma and noise exclude each other"):
        MeasurementData.model_validate(both)

    short = {**written, "noise": {**written["noise"], "diagonals": [diagonals[0], [0.05]]}}
    assert _core_kind(short) == "noise_length_mismatch"
    with pytest.raises(ValueError, match=r"diagonals\[1\] has 1 entries, expected 2"):
        MeasurementData.model_validate(short)
    with pytest.raises(ValueError, match="expected bandwidth"):
        sc.BandedNoise(bandwidth=2, diagonals=diagonals)
    for wrong in ({"kind": "white"}, {"extra": 1}, {"bandwidth": -1}):
        assert _core_kind({**written, "noise": {**written["noise"], **wrong}}) == "parse"


def _core_kind(data: dict[str, object]) -> str | None:
    """The kind of the error with which the engine refuses to fit ``data``, ``None`` if it does not."""
    request = _gaussian_graph().model_dump_json(), json.dumps(data), FitOptions().model_dump_json()
    try:
        _core.fit(*request)
    except sc.SpecError as error:
        return error.kind
    return None


def test_derived_quantities_cross_the_boundary() -> None:
    """Rust ``derived`` entries parse into ``DerivedQuantity`` (extra="forbid")."""
    result = _run_fit()
    assert set(result.derived) == {"g1.area", "g1.fwhm", "g1.height"}
    for entry in result.derived.values():
        assert isinstance(entry, sc.DerivedQuantity)
        assert np.isfinite(entry.value)
    with pytest.raises(ValueError, match="extra"):
        sc.DerivedQuantity.model_validate({"value": 1.0, "stderr": None, "unit": "eV"})


def test_derived_stderr_reason_crosses_the_boundary() -> None:
    """``stderr_reason`` is set exactly when ``stderr`` is None, as a closed set."""
    for entry in _run_fit().derived.values():
        assert entry.stderr is not None
        assert entry.stderr_reason is None
    node = _gaussian_node()
    node.parameters["sigma"] = Parameter(value=1.0, vary=False)
    result = fit(FitGraph(nodes=[node]), _gaussian_data())
    fwhm = result.derived["g1.fwhm"]
    assert fwhm.stderr is None
    assert fwhm.stderr_reason == "no_free_dependency"
    assert result.derived["g1.area"].stderr_reason is None
    with pytest.raises(ValueError, match="stderr_reason"):
        sc.DerivedQuantity.model_validate({"value": 1.0, "stderr": None, "stderr_reason": "other"})


def test_derived_fold_distance_and_margin_cross_the_boundary() -> None:
    """The nearest fold, its distance in standard errors and the margin reach Python."""
    x = np.linspace(-3.0, 3.0, 64)
    y = np.exp(-(x**2) / 2.0) + np.random.default_rng(7).normal(0.0, 0.01, x.size)
    result = fit(_gaussian_graph(), MeasurementData(x=x.tolist(), y=y.tolist()))
    assert result.success is True
    assert result.derived_fold_margin_se == 2.5
    order = result.covariance_param_order
    assert order is not None
    assert result.covariance is not None
    i = order.index("g1.sigma")
    c_pp = result.covariance[i][i]
    assert c_pp is not None
    want = result.parameters["g1.sigma"].value / math.sqrt(c_pp)
    for key in ("g1.area", "g1.fwhm"):
        entry = result.derived[key]
        assert entry.fold == "sigma_zero"
        assert entry.fold_distance_se == pytest.approx(want, rel=1e-12)
        assert entry.stderr is not None
    height = result.derived["g1.height"]
    assert height.fold is None
    assert height.fold_distance_se is None
    with pytest.raises(ValueError, match="fold"):
        sc.DerivedQuantity.model_validate({"value": 1.0, "stderr": 0.1, "fold": "eta_zero"})


def test_derived_is_absent_from_the_wire_without_peak_nodes() -> None:
    """A graph without a peak kernel serialises no ``derived`` key at all."""
    x = np.linspace(0.0, 1.0, 20)
    graph = FitGraph(
        nodes=[
            ModelNodeSpec(
                id="bg",
                model_type=ModelType.LINEAR,
                parameters={"slope": Parameter(value=0.5), "intercept": Parameter(value=0.0)},
            ),
        ],
    )
    raw = sc._core.fit_arrays(
        graph.model_dump_json(),
        x,
        2.0 * x + 1.0,
        None,
        [x.size],
        1,
        FitOptions().model_dump_json(),
    )
    payload = json.loads(raw)
    assert "derived" not in payload
    assert "derived_fold_margin_se" not in payload


def test_parameter_result_field_set_matches_rust() -> None:
    """ParameterResult carries exactly the Rust ParameterResultSpec fields."""
    pr = _run_fit().parameters["g1.amplitude"]
    assert set(pr.model_dump().keys()) == {
        "value",
        "min",
        "max",
        "vary",
        "expr",
        "scale",
        "name",
        "stderr",
        "at_bound",
        "stderr_reason",
        "stderr_method",
    }
    assert pr.name == "g1.amplitude"


def test_fit_result_pydantic_roundtrip_is_lossless() -> None:
    """FitResult -> JSON -> FitResult preserves every scalar field."""
    result = _run_fit()
    restored = FitResult.model_validate_json(result.model_dump_json())
    assert restored.success == result.success
    assert restored.message == result.message
    assert restored.chi2 == result.chi2
    assert restored.dof == result.dof
    assert restored.parameters.keys() == result.parameters.keys()
    for key, pr in result.parameters.items():
        assert restored.parameters[key].value == pr.value


def test_dataset_slice_parity_for_multi_dataset_fit() -> None:
    """Multi-dataset fits emit Rust DatasetSliceSpec -> Python DatasetSlice."""
    data = _gaussian_data()
    x_flat: list[float] = [
        float(row[0])  # ty: ignore[not-subscriptable]  # data.x is (N,D) post-validation (before-validator coerces to list[list[float]])
        for row in data.x
    ]
    other = MeasurementData(
        x=[[v] for v in x_flat],
        y=[v * 0.9 for v in data.y],
    )
    result = fit(_gaussian_graph(), [data, other])
    assert result.dataset_slices is not None
    assert len(result.dataset_slices) == 2
    a_slice = result.dataset_slices[0]
    assert isinstance(a_slice, DatasetSlice)
    assert set(a_slice.model_dump().keys()) == {
        "label",
        "n_points",
        "best_fit",
        "residuals",
        "chi2",
        "n_points_used",
        "mask",
        "noise_scale",
        "redundancy",
        "rss",
    }


def test_result_min_max_bounds_round_trip_finite() -> None:
    """Finite bounds survive the Rust ParameterResultSpec serialise step."""
    result = fit(_gaussian_graph(), _gaussian_data())
    # amplitude has min=0.0 (finite, vary) — must come back finite, not null.
    amp = result.parameters["g1.amplitude"]
    assert amp.min == 0.0


# ---------------------------------------------------------------------------
# API-surface parity: Python high-level names <-> Rust capability set
# ---------------------------------------------------------------------------


def test_core_extension_exposes_expected_capabilities() -> None:
    """The Rust _core module exposes exactly the documented capability set."""
    import spectrafit_core._core as core

    core_fns = {name for name in dir(core) if not name.startswith("_")}
    assert core_fns == {
        "fit",
        "fit_arrays",
        "fit_arrays_numpy",
        "eigh",
        "evaluate",
        "evaluate_components",
        # Canonical model-type enumerator: exposes the manifest-generated
        # ModelTypeStr::ALL so the Python ModelType enum is pinned to the single
        # Rust source (see test_model_type_enum_parity).
        "model_type_wire_strings",
        # Capabilities probe: callers check {"releases_gil": true}
        # instead of comparing versions.
        "capabilities",
        # Native batch fit: one independent fit per dataset.
        "fit_arrays_batch",
        # Native multi-start fit: one fit per start point over one data set.
        "fit_multistart_arrays",
        # Analytic Jacobian of nine kernels, returned as a NumPy array.
        "kernel_jacobian",
        # Test kit: Jacobian check of one built-in kernel (spectrafit_core.testing).
        "check_jvp",
        # Glitches of many spectra (spectrafit_core.deglitch).
        "deglitch_batch",
        # Baselines without a model of the peaks (spectrafit_core.baselines).
        "baseline",
        # Builds the default worker pool ahead of the first fit.
        "validate_graph",
        "canonicalize",
        # What a fit would do, from the shape of its data alone.
        "describe",
        # The curve of a result with the standard errors of its bands.
        "bands",
        "warmup",
    }


def test_python_public_api_matches_capabilities() -> None:
    """The Python public API surfaces the fit/evaluate/graph capability set."""
    # High-level callables that map onto Rust capabilities.
    assert {"fit", "fit_fast", "evaluate", "evaluate_components"} <= set(sc.__all__)
    # Graph carries the evaluate / evaluate_components methods.
    assert hasattr(FitGraph, "eval")
    assert hasattr(FitGraph, "eval_components")
    # Every exported name is importable from the package root.
    for name in sc.__all__:
        assert hasattr(sc, name), f"missing public export: {name}"


def test_no_unfit_drift_is_silently_introduced() -> None:
    """Guard: Python models forbid extras, so unknown Rust fields fail loudly.

    This documents the contract that protects the round-trips above — if a
    future Rust field is added without a Python counterpart, output parsing
    raises rather than silently dropping data.
    """
    for model in (
        Parameter,
        ParameterResult,
        FitResult,
        DatasetSlice,
        MeasurementData,
        FitOptions,
    ):
        assert model.model_config.get("extra") == "forbid", (
            f"{model.__name__} must forbid extras to detect Rust drift"
        )


def test_mask_nonfinite_roundtrip() -> None:
    """``mask`` and ``nonfinite`` cross the boundary; the engine reads them."""
    data = _gaussian_data()
    n = len(data.y)
    mask = [i < 3 for i in range(n)]
    masked = data.model_copy(update={"mask": mask})
    wire = json.loads(masked.model_dump_json())
    assert wire["mask"] == mask
    assert wire["nonfinite"] == "error"
    assert MeasurementData.model_validate(wire) == masked
    raw = json.loads(
        _core.fit(
            _gaussian_graph().model_dump_json(),
            masked.model_dump_json(),
            FitOptions().model_dump_json(),
        ),
    )
    assert raw["n_points"] == n
    assert raw["n_points_used"] == n - 3
    with pytest.raises(ValueError, match="nonfinite"):
        _core.fit(
            _gaussian_graph().model_dump_json(),
            json.dumps(dict(wire, nonfinite="mask")),
            FitOptions().model_dump_json(),
        )
